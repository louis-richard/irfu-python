#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import bisect
from typing import Any

# 3rd party imports
import numpy as np
import xarray as xr
from scipy import constants
from xarray import DataArray, Dataset

# Local imports
from pyrfu._core.frames import _check_frames
from pyrfu._core.units import _check_units, _units

from .resample import resample
from .time_clip import time_clip
from .wavelet import wavelet


def _power_map(power, rows, cols, n_rows, num_k):
    r"""Power summed in the bins (rows, cols) of an (n_rows, num_k) map, the
    samples added in their order; those outside the map left out."""

    inside = (rows >= 0) & (rows < n_rows) & (cols >= 0) & (cols < num_k)
    rows = np.clip(rows, 0, n_rows - 1).astype(np.int64)
    cols = np.clip(cols, 0, num_k - 1).astype(np.int64)
    flat = rows * num_k + cols
    weights = np.where(inside, power, 0.0)
    out = np.bincount(flat.ravel(), weights=weights.ravel(), minlength=n_rows * num_k)
    return out.reshape(n_rows, num_k)


def _weighted_mean_std(x, weights):
    r"""Mean and standard deviation of `x` weighted by `weights`, NaN weights
    left out."""

    avg = np.nansum(x * weights) / np.nansum(weights)
    std = np.sqrt(np.nansum((x - avg) ** 2 * weights) / np.nansum(weights))
    return avg, std


def _fk_maps(k_x, k_y, k_z, k_para, power, frequencies, num_k, f_range, k_max=None):
    r"""Power maps of the wave numbers (1/m) and frequencies (Hz): the power
    (time, frequency) summed in num_k bins of k_x, k_y, k_z, |k|, k_para and
    k_perp, normalised to its maximum, with the power-weighted averages and
    standard deviations in the attributes. Shared with
    mms.fk_power_spectrum_4sc."""

    num_f = len(frequencies)
    k_mag = np.linalg.norm(np.array([k_x, k_y, k_z]), axis=0)
    k_perp = np.sqrt(np.maximum(k_mag**2 - k_para**2, 0.0))

    # Points without a wave vector or a power are left out of the maps (their
    # power set to 0)
    valid = np.isfinite(k_mag) & np.isfinite(k_para) & np.isfinite(power)

    if not np.any(valid):
        raise ValueError("no finite wave vector in tints")

    k_x, k_y, k_z, k_mag, k_para, k_perp = [
        np.where(valid, k_, 0.0) for k_ in [k_x, k_y, k_z, k_mag, k_para, k_perp]
    ]
    power = np.where(valid, power, 0.0)

    # The maximum and minimum wave numbers: 1.1 times the largest |k|, or
    # those given
    if k_max is None:
        k_max = np.max(k_mag) * 1.1

    k_max = abs(k_max)
    k_min = -k_max
    dk_mag = k_max / num_k
    dk = 2 * k_max / num_k

    # Centres of the bins of the power maps, num_k of width dk from k_min (of
    # width dk_mag from 0 for |k| and k_perp); irfu-matlab labels them with
    # linspace(k_min, k_max, num_k), up to half a bin off
    k_vec = k_min + (np.arange(num_k) + 0.5) * dk
    k_mag_vec = (np.arange(num_k) + 0.5) * dk_mag

    # Bins of the wave numbers (beyond a given k_max outside the maps)
    i_x, i_y, i_z, i_para = [
        np.floor((k_ - k_min) / dk) for k_ in [k_x, k_y, k_z, k_para]
    ]
    i_mag, i_perp = [np.floor(k_ / dk_mag) for k_ in [k_mag, k_perp]]

    # Sort power into frequency and wave vector
    i_f = np.broadcast_to(np.arange(num_f), power.shape)
    power_k_x_f, power_k_y_f, power_k_z_f, power_k_mag_f = [
        _power_map(power, i_f, i_k, num_f, num_k) for i_k in [i_x, i_y, i_z, i_mag]
    ]

    idx_f = np.arange(num_f)

    if f_range is not None:
        idx_min_freq = bisect.bisect_left(frequencies, np.min(f_range))
        idx_max_freq = bisect.bisect_left(frequencies, np.max(f_range))
        idx_f = idx_f[idx_min_freq:idx_max_freq]

    # Sort power into wave vector space for (k_x, k_y), (k_x, k_z), (k_y,
    # k_z) and (k_perp, k_para), summed over the frequencies of f_range
    power_f = power[:, idx_f]
    power_k_x_k_y, power_k_x_k_z, power_k_y_k_z, power_k_perp_k_para = [
        _power_map(power_f, rows[:, idx_f], cols[:, idx_f], num_k, num_k)
        for rows, cols in [(i_y, i_x), (i_z, i_x), (i_z, i_y), (i_para, i_perp)]
    ]

    maps = [
        power_k_x_f,
        power_k_y_f,
        power_k_z_f,
        power_k_mag_f,
        power_k_x_k_y,
        power_k_x_k_z,
        power_k_y_k_z,
        power_k_perp_k_para,
    ]

    # Normalize power to maximum value, and zero power to NaN, for plotting
    for map_ in maps:
        map_ /= np.max(map_)
        map_[map_ == 0] = np.nan

    # Find the wave numbers and frequencies weighted by power
    stats = {
        # kmag, f
        "f": (frequencies[idx_f], np.nansum(power_k_mag_f[idx_f, :], axis=1)),
        "k_mag": (k_mag_vec, np.nansum(power_k_mag_f[idx_f, :], axis=0)),
        # kpara, kperp
        "k_para": (k_vec, np.nansum(power_k_perp_k_para, axis=1)),
        "k_perp": (k_mag_vec, np.nansum(power_k_perp_k_para, axis=0)),
        # kx, ky, kz
        "k_x": (k_vec, np.nansum(power_k_x_k_y, axis=0)),
        "k_y": (k_vec, np.nansum(power_k_x_k_y, axis=1)),
        "k_z": (k_vec, np.nansum(power_k_x_k_z, axis=1)),
    }

    attrs = {}

    for name, (x, powers) in stats.items():
        attrs[f"{name}_avg"], attrs[f"{name}_std"] = _weighted_mean_std(x, powers)

    out_dict = {
        "k_x_f": (["k_x", "f"], power_k_x_f.T),
        "k_y_f": (["k_y", "f"], power_k_y_f.T),
        "k_z_f": (["k_z", "f"], power_k_z_f.T),
        "k_mag_f": (["k_mag", "f"], power_k_mag_f.T),
        "k_x_k_y": (["k_x", "k_y"], power_k_x_k_y.T),
        "k_x_k_z": (["k_x", "k_z"], power_k_x_k_z.T),
        "k_y_k_z": (["k_y", "k_z"], power_k_y_k_z.T),
        "k_perp_k_para": (["k_perp", "k_para"], power_k_perp_k_para.T),
        "k_x": k_vec,
        "k_y": k_vec,
        "k_z": k_vec,
        "k_mag": k_mag_vec,
        "k_perp": k_mag_vec,
        "k_para": k_vec,
        "f": frequencies,
    }

    out = xr.Dataset(out_dict, attrs=attrs)

    # Normalised powers, wave numbers (2 pi / lambda) in 1/m, as irfu-matlab,
    # and frequencies in Hz
    for var_name in out.data_vars:
        out[var_name].attrs["UNITS"] = ""

    for name in ["k_x", "k_y", "k_z", "k_mag", "k_perp", "k_para"]:
        out[name].attrs["UNITS"] = "1/m"

    out.f.attrs["UNITS"] = "Hz"

    return out


def fk_power_spectrum_ampere(
    j_xyz: DataArray,
    b_xyz: DataArray,
    b_bgd: DataArray,
    tint: list[str],
    *,
    num_k: int = 500,
    num_f: int = 200,
    df: float | None = None,
    w_width: float = 1.0,
    f_range: list[float] | None = None,
    k_max: float | None = None,
    e_xyz: DataArray | None = None,
) -> Dataset:
    r"""Frequency-wave number power spectrum from the current density and the
    magnetic field measured by a single spacecraft, with the wave vector
    from Ampère's law [1]_.

    For a wave :math:`\propto e^{i(\mathbf{k} \cdot \mathbf{x} - \omega
    t)}`, :math:`\mu_0 \mathbf{J} = i \mathbf{k} \times \mathbf{B}` and
    :math:`\mathbf{k} \cdot \mathbf{B} = 0` give

    .. math::

        \mathbf{k} = i \mu_0 \frac{\mathbf{J} \times \mathbf{B}^*}
        {\mathbf{B} \cdot \mathbf{B}^*},

    computed at each time and frequency from the Morlet wavelet transforms
    of J and B (the real part). The power of B (or of E) is then summed in
    bins of the wave numbers and frequencies.

    Parameters
    ----------
    j_xyz : xarray.DataArray
        Time series of the fluctuating current density, in nA/m^2 (or A/m^2,
        from its ``UNITS``), e.g. from the particle moments.
    b_xyz : xarray.DataArray
        Time series of the fluctuating magnetic field (nT), in the coordinate
        system of j_xyz, resampled to its times.
    b_bgd : xarray.DataArray
        Time series of the background magnetic field (nT), giving the
        parallel and perpendicular wave numbers.
    tint : list of str
        Time interval of the spectrum. To avoid edge effects, j_xyz and b_xyz
        should extend beyond it.
    num_k : int, Optional
        Number of wave numbers of the maps. Default is 500.
    num_f : int, Optional
        Number of frequencies (log spacing). Default is 200.
    df : float, Optional
        Linear spacing of the frequencies (Hz) instead. Default is None.
    w_width : float, Optional
        Multiplier of the width of the Morlet wavelet. Default is 1.
    f_range : list of float, Optional
        Frequency range [f_min, f_max] (Hz) of the wave number maps (k-k).
        Default is all frequencies.
    k_max : float, Optional
        Largest wave number of the maps (1/m); larger ones are left out.
        Default is 1.1 times the largest :math:`|k|`, which frequencies with
        little power (where the ratio is noise) can set far above the
        wave numbers of the waves: give k_max then.
    e_xyz : xarray.DataArray, Optional
        Time series whose power is mapped instead of that of B (e.g. the
        electric field), resampled to the times of j_xyz.

    Returns
    -------
    xarray.Dataset
        Power maps as mms.fk_power_spectrum_4sc: against (k_x, f), (k_y,
        f), (k_z, f), (k_mag, f), (k_x, k_y), (k_x, k_z), (k_y, k_z) and
        (k_perp, k_para), normalised to their maximum (NaN without power);
        the wave numbers k = 2 pi / lambda (1/m) in the coordinate system of
        the inputs, k_para positive along b_bgd; the frequencies (Hz); the
        power-weighted averages and standard deviations of the wave numbers
        and frequencies in the attributes.

    Raises
    ------
    ValueError
        If no wave vector in tint is finite, or if the inputs are in
        different coordinate systems (``COORDINATE_SYSTEM``).

    See Also
    --------
    pyrfu.mms.fk_power_spectrum_4sc, pyrfu.pyrf.wavelet

    Notes
    -----
    The method assumes quasi-neutral waves (no displacement current) and a
    single wave vector at each frequency: no standing waves, no waves of the
    same frequency from distinct sources [1]_. It is not limited by the
    spacecraft separation, but needs the current at the frequencies of the
    waves, which, from the particle moments, restricts it to low
    frequencies (e.g. EMIC waves, Toledo-Redondo et al. 2024). The
    frequencies are those of the spacecraft frame; the wave vector is not
    Doppler-shifted, and the plasma-frame frequency is :math:`\omega' +
    \mathbf{k} \cdot \mathbf{V}`, with V the velocity of the spacecraft
    relative to the plasma. The wavelet coefficients at positive
    frequencies are those of :math:`e^{+i \omega t}`, i.e. of
    :math:`-\omega` in the convention above: with :math:`\mathbf{k}(-\omega)
    = -\mathbf{k}(\omega)`, the wave vector is computed as :math:`-i \mu_0
    W_J \times W_B^* / |W_B|^2`, along the propagation of the wave.

    References
    ----------
    .. [1] Bellan, P. M. (2016), Revised single-spacecraft method for
           determining wave vector k and resolving space-time ambiguity, J.
           Geophys. Res. Space Physics, 121, 8589-8599,
           doi:10.1002/2016JA022827.

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    EMIC waves of 29 September 2015 (Toledo-Redondo et al. 2024), the
    current from the curlometer (wavelengths much larger than the spacecraft
    separation)

    >>> tint = ["2015-09-29T14:40:00", "2015-09-29T14:45:00"]
    >>> tint_long = pyrf.extend_tint(tint, [-120, 120])
    >>> ids = range(1, 5)
    >>> b_mms = [mms.get_data("b_gse_fgm_srvy_l2", tint_long, i) for i in ids]
    >>> r_mms = [mms.get_data("r_gse_mec_srvy_l2", tint_long, i) for i in ids]
    >>> j_xyz = pyrf.c_4_j(r_mms, b_mms)[0]
    >>> b_avg = pyrf.avg_4sc(b_mms)
    >>> b_bgd = pyrf.filt(b_avg, 0.0, 0.05, 3)
    >>> b_wave = pyrf.filt(b_avg, 0.05, 0.0, 3)
    >>> spectrum = pyrf.fk_power_spectrum_ampere(j_xyz, b_wave, b_bgd, tint)

    """

    # The current in nA/m^2 (A/m^2 converted), the fields in nT
    if _units(j_xyz) == "A/m^2":
        j_factor = 1e9
    else:
        _check_units(j_xyz, "nA/m^2", "j_xyz")
        j_factor = 1.0

    _check_units(b_xyz, "nT", "b_xyz")
    _check_units(b_bgd, "nT", "b_bgd")

    # The current and the fields in one coordinate system (checked)
    _check_frames({"j_xyz": j_xyz, "b_xyz": b_xyz, "b_bgd": b_bgd})

    # Wavelet transforms on the times of the current
    b_xyz = resample(b_xyz, j_xyz)

    if df is None:
        cwt_options: dict[str, Any] = {"n_freqs": num_f}
    else:
        cwt_options = {"linear": df}

    cwt_options.update(
        {"return_power": False, "wavelet_width": 5.36 * w_width, "cut_edge": False}
    )

    w_j = wavelet(j_xyz, **cwt_options)
    w_b = wavelet(b_xyz, **cwt_options)

    # Times of the interval with coefficients (the wavelet transform leaves
    # the last sample of an odd number out), an even number of them
    times = time_clip(w_j.time, tint)

    if len(times) % 2:
        times = times[:-1]

    frequencies = w_j.frequency.data
    cwt_j = np.stack([w_j[c].sel(time=times).data for c in ["x", "y", "z"]], -1)
    cwt_b = np.stack([w_b[c].sel(time=times).data for c in ["x", "y", "z"]], -1)

    # Power of B, of E if given
    power_b = np.sum(np.real(cwt_b * np.conj(cwt_b)), axis=-1)

    if e_xyz is None:
        power = power_b
    else:
        w_e = wavelet(resample(e_xyz, j_xyz), **cwt_options)
        cwt_e = np.stack([w_e[c].sel(time=times).data for c in ["x", "y", "z"]], -1)
        power = np.sum(np.real(cwt_e * np.conj(cwt_e)), axis=-1)

    # Wave vector (1/m) from J (nA/m^2) and B (nT), -i mu_0 W_J x W_B* / |W_B|^2
    # for the coefficients of exp(+i w t) (Notes), its real part
    with np.errstate(divide="ignore", invalid="ignore"):
        k_xyz = -1j * constants.mu_0 * j_factor * np.cross(cwt_j, np.conj(cwt_b))
        k_xyz = np.real(k_xyz / power_b[..., None])

    # Parallel wave number, along the background field
    b_bgd = resample(b_bgd, times).data
    b_hat = b_bgd / np.linalg.norm(b_bgd, axis=1, keepdims=True)
    k_para = np.einsum("tfi,ti->tf", k_xyz, b_hat)

    out = _fk_maps(
        k_xyz[..., 0],
        k_xyz[..., 1],
        k_xyz[..., 2],
        k_para,
        power,
        frequencies,
        num_k,
        f_range,
        k_max,
    )

    return out
