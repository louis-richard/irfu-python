#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from collections.abc import Sequence
from typing import Any

# 3rd party imports
import numpy as np
import xarray as xr
from xarray import DataArray

# Local imports
from ..pyrf.extend_tint import extend_tint
from ..pyrf.time_clip import time_clip
from ..pyrf.ts_scalar import ts_scalar
from ..pyrf.wavelet import wavelet
from .fk_power_spectrum import _k_bins
from .probe_fields import probe_fields


def _fk_power(w_1, w_2, freq, d_diag: float, n_k: int) -> DataArray:
    r"""Power (f, k) of the wavelet transforms w_1 and w_2 (time, f) of the
    fields of two opposite sides, the wave number positive from the side of
    w_2 to that of w_1, averaged over the times."""

    cross = w_2 * np.conj(w_1)
    k_val = np.arctan2(cross.imag, cross.real) / d_diag
    power = 0.5 * (np.abs(w_1) ** 2 + np.abs(w_2) ** 2) / len(w_1)
    k_vec, f_k_power = _k_bins(k_val, power, np.pi / d_diag, n_k)

    out = xr.DataArray(
        f_k_power.T,
        coords=[freq, k_vec],
        dims=["f", "k"],
        attrs={"UNITS": "(mV/m)^2/Hz", "d_diag": d_diag},
    )
    out.f.attrs["UNITS"] = "Hz"
    out.k.attrs["UNITS"] = "1/m"

    return out


def fk_power_spectrum_e80(
    v6: DataArray,
    tint: Sequence[str],
    *,
    n_k: int = 101,
    n_f: int = 100,
    f: Sequence[float] | None = None,
    wavelet_width: float = 5.36,
    boom_shortening: bool = False,
) -> tuple[DataArray, DataArray]:
    r"""Frequency-wave number power spectra in two orthogonal directions of
    the spin plane, from the diagonal fields of the four spin-plane probes of
    MMS EDP (single-spacecraft interferometry).

    The four spin-plane probes are the corners of a square (side d = 84.9 m,
    the booms its diagonals). The fields along two opposite sides, E14 and
    E32 (E13 and E42), are the same component one side apart along x (y):
    the phase of their cross-spectrum at each time and frequency, over d,
    gives the wave number k_x (k_y), and their mean power is binned in
    frequency and wave number.

    Parameters
    ----------
    v6 : xarray.DataArray
        Time series of the probe-to-spacecraft potentials of the six probes
        (burst, ``v6_edp_brst_l2``), without the timing correction (applied
        here, by a DFT shift, see ``mms.probe_fields``), covering tint and 1 s
        on each side.
    tint : list of str
        Time interval of the spectra, short compared with the spin period (the
        directions x and y turn with the spacecraft, 18 deg/s).
    n_k : int, Optional
        Number of wave numbers. Default is 101.
    n_f : int, Optional
        Number of frequencies (logarithmically spaced). Default is 100.
    f : list of float, Optional
        Frequency range [f_min, f_max] in Hz. Default is [ceil(1 / T), 4000]
        with T the duration of tint in s.
    wavelet_width : float, Optional
        Width of the Morlet wavelet. Default is 5.36.
    boom_shortening : bool, Optional
        Use the effective spin-plane boom length of Pedersen et al. (1998),
        96 m (d = 67.9 m), instead of 120 m. Default is False.

    Returns
    -------
    power_x : xarray.DataArray
        Power (f, k) in (mV/m)^2/Hz, with the frequencies f in Hz and the wave
        numbers k_x = 2 pi / lambda in 1/m (left edges of the bins, between
        -pi / d and pi / d), positive from probe 3 to probe 1: the wavelet
        power of E14 and E32 averaged over the times of tint, so that its sum
        over k is their mean power spectral density.
    power_y : xarray.DataArray
        Same for k_y, positive from probe 4 to probe 1 (E13 and E42).

    Raises
    ------
    ValueError
        If tint holds no sample of v6.

    See Also
    --------
    pyrfu.mms.probe_fields, pyrfu.mms.fk_power_spectrum,
    pyrfu.mms.estimate_phase_speed

    Notes
    -----
    The directions x (from probe 3 to probe 1) and y (from probe 4 to probe
    1) are at 45 deg from the booms and turn with the spacecraft. The two
    probes of a side are at the same position along the other direction, so
    that the phase is exactly k_x d (k_y d), whatever the wavelength, and
    the wave numbers span -pi / d to pi / d (aliased beyond, wavelengths of
    170 m or more). The fields do not depend on the spacecraft potential.

    Each pair measures the field along its side, perpendicular to the
    direction of its wave number: for an electrostatic wave, E14 and E32 are
    proportional to sin(k_y d / 2). A wave with k along x is absent from
    power_x and appears in power_y at k_y = 0, so that wave vectors near the
    x or y directions (45 deg from the booms) are not measured (Steinvall et
    al. 2022 [1]_).

    irfu-matlab ``mms.fk_powerspec_E80`` bins the wave numbers between their
    minimum and maximum, sums the power over the times (no unit) and, unless
    ``expand_t1``, transforms tint alone and leaves out the times affected by
    its edges (more at the lower frequencies); its E80 frame has x and y
    opposite to the wave numbers here.

    References
    ----------
    .. [1] Steinvall, K., Khotyaintsev, Y. V., and Graham, D. B. (2022), On
           the applicability of single-spacecraft interferometry methods using
           electric field probes, J. Geophys. Res. Space Phys., 127,
           e2021JA030143, doi:10.1029/2021JA030143.

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    >>> tint = ["2017-05-05T20:09:50.820", "2017-05-05T20:09:50.920"]
    >>> v6 = mms.get_data("v6_edp_brst_l2", pyrf.extend_tint(tint, [-2, 2]), 1)
    >>> power_x, power_y = mms.fk_power_spectrum_e80(v6, tint)

    """

    # Diagonal fields over tint and 1 s on each side (wavelet edges), the
    # timing correction applied to the whole input
    fields = probe_fields(v6, timing="dft", boom_shortening=boom_shortening)
    fields = time_clip(fields, extend_tint(tint, [-1.0, 1.0]))
    time = fields.time.data
    d_diag = fields.attrs["d_diag"]
    e_13, e_14, e_23, e_24 = fields.e_diag.data.T

    # Samples in tint
    t_0 = np.datetime64(tint[0], "ns")
    t_1 = np.datetime64(tint[1], "ns")
    idx = np.where((time >= t_0) & (time <= t_1))[0]

    if not idx.size:
        raise ValueError("tint holds no sample of v6")

    if f is None:
        duration = (t_1 - t_0) / np.timedelta64(1, "s")
        f = [np.ceil(1 / duration), 4000.0]

    # Wavelet transforms of the fields of opposite sides, E42 = -E24 and
    # E32 = -E23 (the component along the same direction as E13 and E14)
    options: dict[str, Any] = {
        "f": list(f),
        "n_freqs": n_f,
        "wavelet_width": wavelet_width,
        "return_power": False,
        "cut_edge": False,
    }
    signals = [e_14, -e_23, e_13, -e_24]
    transforms = [wavelet(ts_scalar(time, s), **options) for s in signals]
    freq = transforms[0].frequency.data
    w_14, w_32, w_13, w_42 = [w.data[idx] for w in transforms]

    power_x = _fk_power(w_14, w_32, freq, d_diag, n_k)
    power_y = _fk_power(w_13, w_42, freq, d_diag, n_k)

    return power_x, power_y
