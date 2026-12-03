#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import warnings
from collections.abc import Sequence

# 3rd party imports
import numpy as np
import xarray as xr
from scipy import constants
from xarray import DataArray, Dataset

# Local imports
from pyrfu._core.frames import _check_frames
from pyrfu._core.time import _seconds, _timedelta
from pyrfu._core.units import _check_units
from pyrfu.pyrf.ebsp import ebsp
from pyrfu.pyrf.norm import norm
from pyrfu.pyrf.resample import resample

# Default parameters of the two kinds of waves: the band in units of the
# electron or proton gyrofrequency, the polarization cuts (a None cut is not
# applied), the background (statistic and window in s, None for the whole
# input), the threshold above it and the grouping in wave periods
_PRESETS = {
    "whistler": {
        "mass": constants.electron_mass,
        "f_range": (0.05, 1.0),
        "planarity": 0.7,
        "dop": 0.7,
        "ellipticity": 0.7,
        "theta_k": None,
        "background": "median",
        "background_window": 10.0,
        "threshold": 2.0,
        "max_gap": 2.0,
        "min_duration": 8.0,
    },
    "emic": {
        "mass": constants.proton_mass,
        "f_range": (0.25, 1.0),
        "planarity": None,
        "dop": None,
        "ellipticity": None,
        "theta_k": None,
        "background": "median",
        "background_window": None,
        "threshold": 10.0,
        "max_gap": 30.0,
        "min_duration": 100.0,
    },
}


def _spectral_peaks(power, background, threshold):
    r"""Spectral peaks of the spectrogram `power` (time, f): the runs of
    contiguous frequencies where power >= threshold * background (f,) or
    (time, f), several per time. NaN power (masked points) and NaN background
    are never in a peak.

    Returns a dict of arrays, one value per peak in the order of time and
    frequency: i_t the time index, i_low and i_high the first and last
    frequency indices of the run, i_peak the frequency index of its maximum
    power and p_max that power."""

    power = np.asarray(power, dtype=np.float64)
    n_t, n_f = power.shape

    with np.errstate(invalid="ignore"):
        above = power >= threshold * np.asarray(background, dtype=np.float64)

    # Runs of True along frequency, a False column on each side so that the
    # runs of different times are separate in the flattened array
    padded = np.zeros((n_t, n_f + 2), dtype=np.int8)
    padded[:, 1:-1] = above
    steps = np.diff(padded.ravel())
    starts = np.flatnonzero(steps == 1) + 1
    ends = np.flatnonzero(steps == -1)
    lengths = ends - starts + 1

    # Frequency of the maximum of each run: the samples of the runs sorted by
    # power within each run, the last one
    run = np.repeat(np.arange(len(starts)), lengths)
    flat = np.repeat(starts - np.cumsum(lengths) + lengths, lengths)
    flat += np.arange(len(run))
    p_flat = np.pad(power, ((0, 0), (1, 1))).ravel()
    order = np.lexsort((p_flat[flat], run))
    i_max = flat[order[np.cumsum(lengths) - 1]]

    out = {
        "i_t": starts // (n_f + 2),
        "i_low": starts % (n_f + 2) - 1,
        "i_high": ends % (n_f + 2) - 1,
        "i_peak": i_max % (n_f + 2) - 1,
        "p_max": p_flat[i_max],
    }

    return out


def _continues(peaks, last, k):
    r"""True if the peak k is later than the peak last and overlaps it in
    frequency (a common frequency bin)."""

    out = (
        peaks["i_t"][last] < peaks["i_t"][k]
        and peaks["i_low"][k] <= peaks["i_high"][last]
        and peaks["i_high"][k] >= peaks["i_low"][last]
    )

    return out


def _group_peaks(peaks, time, freq, max_gap, min_duration):
    r"""Wave packets of the spectral peaks of `_spectral_peaks`, at the times
    (s) and frequencies (Hz) of the spectrogram (Svenningsson et al. 2024,
    Bortnik et al. 2007).

    The peaks are taken in the order of time. A peak joins an open packet when
    it follows the last peak of the packet by less than max_gap wave periods
    1 / f* (f* the frequency of the packet so far, weighted by the peak
    powers), or at the next time, and overlaps it in frequency (a common
    frequency bin), so that simultaneous bands are separate packets; else it
    starts a new packet.
    The packets shorter than min_duration wave periods are left out.

    Returns a dict of arrays, one value per packet: t_start and t_end (s), f
    the frequency weighted by the peak powers, f_low and f_high the extreme
    frequencies of its peaks and p_max their maximum power; and label, the
    packet of each peak (-1 for the peaks left out)."""

    t_peak = np.asarray(time, dtype=np.float64)[peaks["i_t"]]
    freq = np.asarray(freq, dtype=np.float64)
    f_peak = freq[peaks["i_peak"]]
    p_max = peaks["p_max"]

    packets = []
    open_packets = []

    for k, t_k in enumerate(t_peak):
        # Close the packets whose wave periods have passed, tau* = sum(p) /
        # sum(p f); the peaks of consecutive times always continue (spectra
        # sampled slower than the wave periods)
        open_packets = [
            packet
            for packet in open_packets
            if peaks["i_t"][k] - peaks["i_t"][packet["members"][-1]] <= 1
            or t_k - t_peak[packet["members"][-1]]
            < max_gap * packet["power"] / packet["power_freq"]
        ]

        # The first open packet that the peak continues, else a new one
        packet = next(
            (pk for pk in open_packets if _continues(peaks, pk["members"][-1], k)),
            None,
        )

        if packet is None:
            packet = {"members": [], "power": 0.0, "power_freq": 0.0}
            packets.append(packet)
            open_packets.append(packet)

        packet["members"].append(k)
        packet["power"] += p_max[k]
        packet["power_freq"] += p_max[k] * f_peak[k]

    # Packets of at least min_duration wave periods
    label = np.full(len(t_peak), -1, dtype=np.int64)
    out = {key: [] for key in ["t_start", "t_end", "f", "f_low", "f_high", "p_max"]}

    for packet in packets:
        members = np.array(packet["members"])
        f_packet = packet["power_freq"] / packet["power"]
        duration = t_peak[members[-1]] - t_peak[members[0]]

        if duration < min_duration / f_packet:
            continue

        label[members] = len(out["f"])
        f_edges = freq[np.hstack([peaks["i_low"][members], peaks["i_high"][members]])]
        out["t_start"].append(t_peak[members[0]])
        out["t_end"].append(t_peak[members[-1]])
        out["f"].append(f_packet)
        out["f_low"].append(np.min(f_edges))
        out["f_high"].append(np.max(f_edges))
        out["p_max"].append(np.max(p_max[members]))

    out = {key: np.array(value, dtype=np.float64) for key, value in out.items()}
    out["label"] = label

    return out


def _gyrofrequency(b_bgd, ref, mass):
    r"""Gyrofrequency (Hz) of particles of mass `mass` (kg) in the magnetic
    field b_bgd (nT), at the times of `ref`."""

    b_mag = resample(norm(b_bgd), ref).data
    out = constants.elementary_charge * 1e-9 * b_mag / (2 * np.pi * mass)

    return out


def _background(power, t_s, window, statistic):
    r"""Background spectrum: the mean or median of `power` (time, f) over
    windows of `window` seconds from the first time (the whole input for
    None), at the times of the windows, NaN ignored."""

    reduce = {"mean": np.nanmean, "median": np.nanmedian}[statistic]

    if window is None:
        blocks = np.zeros(len(t_s), dtype=np.int64)
    else:
        blocks = np.floor((t_s - t_s[0]) / window).astype(np.int64)

    out = np.full(power.shape, np.nan)

    # All-NaN frequencies (wavelet edges) give NaN, without warning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        for block in np.unique(blocks):
            out[blocks == block] = reduce(power[blocks == block], axis=0)

    return out


def wave_detection(
    b_wave: DataArray,
    b_bgd: DataArray,
    min_psd: float,
    wave: str = "whistler",
    *,
    f_range: Sequence[float] | None = None,
    planarity: float | None = None,
    dop: float | None = None,
    ellipticity: float | None = None,
    theta_k: float | None = None,
    background: str | None = None,
    background_window: float | None = None,
    threshold: float | None = None,
    max_gap: float | None = None,
    min_duration: float | None = None,
    nav: int = 8,
) -> Dataset:
    r"""Detects wave packets in magnetic field fluctuations: whistler waves or
    electromagnetic ion cyclotron (EMIC) waves, from any spacecraft or ground
    magnetometer with three components.

    The wavelet spectra and the polarization of the fluctuations are computed
    in field-aligned coordinates (``pyrf.ebsp``). The points of the
    spectrogram in the frequency band of the wave, above the noise level and
    with the polarization of the wave are kept; the spectral peaks where their
    power exceeds a threshold times the background spectrum are found at each
    time, and grouped into wave packets (Bortnik et al. 2007 [1]_,
    Svenningsson et al. 2024 [2]_).

    Parameters
    ----------
    b_wave : xarray.DataArray
        Time series of the magnetic field fluctuations in nT (e.g. search-coil
        data), uniformly sampled.
    b_bgd : xarray.DataArray
        Time series of the background magnetic field in nT, in the same
        coordinates, for the field-aligned frame and the gyrofrequencies.
    min_psd : float
        Noise level: the points with a trace of the magnetic power spectral
        density below it, in nT^2/Hz, are left out. It depends on the
        instrument (e.g. 1e-7 nT^2/Hz for the MMS search coils, Hartley et al.
        2026; 5e-3 nT^2/Hz for fluxgate EMIC waves, Allen et al. 2015).
    wave : {"whistler", "emic"}, Optional
        Kind of wave, which sets the default of the other parameters (see
        Notes). Default is "whistler".
    f_range : list of float, Optional
        Frequency band in units of the electron (whistler) or proton (emic)
        gyrofrequency.
    planarity, dop : float, Optional
        Minimum planarity and degree of polarization (``pyrf.ebsp``; 0 for no
        cut).
    ellipticity : float, Optional
        Minimum ellipticity, signed: positive for right-handed polarization
        about B (-1 for no cut).
    theta_k : float, Optional
        Maximum angle between the wave vector and B in degrees (90 for no
        cut).
    background : {"mean", "median"}, Optional
        Statistic of the background spectrum, at each frequency.
    background_window : float, Optional
        Duration in s of the windows of the background spectrum (np.inf for
        the whole input).
    threshold : float, Optional
        Spectral peaks where the power is at least threshold times the
        background.
    max_gap : float, Optional
        Largest gap within a packet, in wave periods (the peaks of consecutive
        spectra always continue).
    min_duration : float, Optional
        Shortest packet, in wave periods.
    nav : int, Optional
        Number of wave periods over which the spectral matrices are averaged
        (``pyrf.ebsp``). Default is 8.

    Returns
    -------
    xarray.Dataset
        * t_start, t_end : start and end times of the packets (packet).
        * f : frequency of the packets in Hz, the peak frequencies weighted by
          their power.
        * f_low, f_high : lowest and highest frequencies of their peaks in Hz.
        * theta_k : angle between the wave vector and B in degrees, weighted
          by the power of the peaks where it is defined (``pyrf.ebsp``:
          planarity of 0.5 and absolute ellipticity of 0.2 at least), NaN if
          none.
        * amplitude : amplitude sqrt(2 P_max df) in nT, with P_max the maximum
          power of the peaks and df the frequency bin width.
        * p_max : maximum power of the peaks in nT^2/Hz.
        * power : trace of the magnetic power spectral density (time,
          frequency) in nT^2/Hz.
        * mask : the points kept (time, frequency).

        The parameters used are in the attributes.

    Raises
    ------
    ValueError
        If wave or background is not one of the values above, if the band
        is above the Nyquist frequency of b_wave, or if b_wave and b_bgd are
        in different coordinate systems (``COORDINATE_SYSTEM``).

    See Also
    --------
    pyrfu.pyrf.ebsp, pyrfu.pyrf.wavepolarize_means

    Notes
    -----
    The defaults are those of Svenningsson et al. (2024) [2]_ for whistlers:
    0.05 to 1 times the electron gyrofrequency, planarity, degree of
    polarization and ellipticity above 0.7, peaks twice the median spectrum
    of 10 s windows, gaps of 2 and packets of 8 wave periods at least (the
    median finds the 10 packets of their Fig. 3, the mean, dominated by the
    strongest packet, 6); and of
    Toledo-Redondo et al. (2024) [3]_ for EMIC waves: 0.25 to 1 times the
    proton gyrofrequency, no cut in polarization (they detect without it,
    and keep planarity and degree of polarization above 0.85 for the wave
    properties only; left-handed or linear waves), peaks ten times the median
    spectrum of the whole input, which must be much longer than the waves
    (Bortnik et al. 2007), gaps of 30 wave periods (about 3 minutes at
    0.16 Hz, the skip of Bortnik et al.) and packets of 100 at least.

    The polarization parameters of a noise are not zero when few spectral
    matrices are averaged, and the cuts above depend on ``nav``: with about
    7 averaged matrices, a planarity of 0.8 or more is needed for accurate
    polarization parameters (Taubenschuss and Santolík 2019 [4]_). The
    spectra are sampled every 5 / f_max s, f_max the top of the band, which
    can be several wave periods: the peaks of consecutive spectra always
    continue a packet. The band is a frequency range in units of the local
    gyrofrequency, applied at each time.

    References
    ----------
    .. [1] Bortnik, J., Cutler, J. W., Dunson, C., and Bleier, T. E. (2007),
           An automatic wave detection algorithm applied to Pc1 pulsations,
           J. Geophys. Res., 112, A04204, doi:10.1029/2006JA011900.
    .. [2] Svenningsson, I., Yordanova, E., Khotyaintsev, Y. V., André, M.,
           Cozzani, G., and Steinvall, K. (2024), Whistler waves in the
           quasi-parallel and quasi-perpendicular magnetosheath, J. Geophys.
           Res. Space Physics, 129, e2024JA032661, doi:10.1029/2024JA032661.
    .. [3] Toledo-Redondo, S., et al. (2024), Statistical observations of
           proton-band electromagnetic ion cyclotron waves in the outer
           magnetosphere: full wavevector determination, J. Geophys. Res.
           Space Physics, 129, e2024JA032516, doi:10.1029/2024JA032516.
    .. [4] Taubenschuss, U., and Santolík, O. (2019), Wave polarization
           analyzed by singular value decomposition of the spectral matrix in
           the presence of noise, Surv. Geophys., 40, 39-69,
           doi:10.1007/s10712-018-9496-9.

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Whistler waves in the magnetosheath (Svenningsson et al. 2024, Fig. 3)

    >>> tint = ["2023-03-20T14:55:33", "2023-03-20T14:55:43"]
    >>> b_scm = mms.get_data("b_gse_scm_brst_l2", tint, 1)
    >>> b_fgm = mms.get_data("b_gse_fgm_brst_l2", tint, 1)
    >>> packets = pyrf.wave_detection(b_scm, b_fgm, 1e-7, "whistler")

    """

    if wave not in _PRESETS:
        raise ValueError(f"wave must be 'whistler' or 'emic', not {wave!r}")

    # The wave and background fields in one coordinate system (checked)
    _check_frames({"b_wave": b_wave, "b_bgd": b_bgd})

    options = dict(_PRESETS[wave])
    given = {
        "f_range": f_range,
        "planarity": planarity,
        "dop": dop,
        "ellipticity": ellipticity,
        "theta_k": theta_k,
        "background": background,
        "background_window": background_window,
        "threshold": threshold,
        "max_gap": max_gap,
        "min_duration": min_duration,
    }
    options.update({key: value for key, value in given.items() if value is not None})

    if options["background"] not in ("mean", "median"):
        raise ValueError("background must be 'mean' or 'median'")

    _check_units(b_bgd, "nT", "b_bgd")
    _check_units(b_wave, "nT", "b_wave")

    # Band of the spectra over the whole input
    f_c = _gyrofrequency(b_bgd, b_wave, options["mass"])
    f_nyq = 0.5 / np.median(np.diff(_seconds(b_wave.time.data, b_wave.time.data[0])))
    f_low, f_high = options["f_range"]
    freq_int = [f_low * np.min(f_c), min(f_high * np.max(f_c), f_nyq)]

    if freq_int[0] >= freq_int[1]:
        raise ValueError(
            f"the band of the {wave} waves, from {freq_int[0]:.3g} Hz, is above "
            f"the Nyquist frequency of b_wave, {f_nyq:.3g} Hz"
        )

    res = ebsp(None, b_wave, b_bgd, b_bgd, None, freq_int, polarization=True, nav=nav)
    time = np.asarray(res["t"])
    freq = np.asarray(res["f"])
    t_s = _seconds(time, time[0])
    power = np.real(res["bb_xxyyzzss"].data[..., 3])
    theta = res["k_tp"].data[..., 0]

    # Points in the band, above the noise level, with the polarization
    ref = xr.DataArray(t_s, coords=[time], dims="time")
    f_c = _gyrofrequency(b_bgd, ref, options["mass"])

    with np.errstate(invalid="ignore"):
        mask = (freq >= f_low * f_c[:, None]) & (freq <= f_high * f_c[:, None])
        mask &= power >= min_psd

        if options["planarity"] is not None:
            mask &= res["planarity"].data >= options["planarity"]

        if options["dop"] is not None:
            mask &= res["dop"].data >= options["dop"]

        if options["ellipticity"] is not None:
            mask &= res["ellipticity"].data >= options["ellipticity"]

        if options["theta_k"] is not None:
            mask &= theta <= options["theta_k"]

    # Spectral peaks above the background, grouped into packets
    window = options["background_window"]

    if window is not None and not np.isfinite(window):
        window = None

    back = _background(power, t_s, window, options["background"])
    peaks = _spectral_peaks(np.where(mask, power, np.nan), back, options["threshold"])
    packets = _group_peaks(
        peaks, t_s, freq, options["max_gap"], options["min_duration"]
    )

    # Power-weighted wave normal angle and amplitude of each packet
    n_packets = len(packets["f"])
    theta_peak = theta[peaks["i_t"], peaks["i_peak"]]
    d_f = np.gradient(freq)
    theta_k_out = np.zeros(n_packets)
    amplitude = np.zeros(n_packets)

    for i in range(n_packets):
        members = packets["label"] == i
        weights = peaks["p_max"][members]

        # The peaks with a wave vector (NaN in ebsp where it is not defined)
        defined = np.isfinite(theta_peak[members])

        if np.any(defined):
            theta_k_out[i] = np.average(
                theta_peak[members][defined], weights=weights[defined]
            )
        else:
            theta_k_out[i] = np.nan

        i_max = np.flatnonzero(members)[np.argmax(weights)]
        amplitude[i] = np.sqrt(2 * peaks["p_max"][i_max] * d_f[peaks["i_peak"][i_max]])

    out = xr.Dataset(
        {
            "t_start": (["packet"], time[0] + _timedelta(packets["t_start"])),
            "t_end": (["packet"], time[0] + _timedelta(packets["t_end"])),
            "f": (["packet"], packets["f"], {"UNITS": "Hz"}),
            "f_low": (["packet"], packets["f_low"], {"UNITS": "Hz"}),
            "f_high": (["packet"], packets["f_high"], {"UNITS": "Hz"}),
            "theta_k": (["packet"], theta_k_out, {"UNITS": "deg"}),
            "amplitude": (["packet"], amplitude, {"UNITS": "nT"}),
            "p_max": (["packet"], packets["p_max"], {"UNITS": "nT^2/Hz"}),
            "power": (["time", "frequency"], power, {"UNITS": "nT^2/Hz"}),
            "mask": (["time", "frequency"], mask),
        },
        coords={
            "time": time,
            "frequency": ("frequency", freq, {"UNITS": "Hz"}),
            "packet": np.arange(n_packets),
        },
        attrs={
            "wave": wave,
            "min_psd": min_psd,
            "nav": nav,
            **{k: v for k, v in options.items() if k != "mass" and v is not None},
        },
    )

    return out
