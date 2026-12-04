#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import logging
from typing import Any

# 3rd party imports
import numpy as np
import xarray as xr
from scipy import constants

# Local imports
from pyrfu._core.frames import _check_frames
from pyrfu._core.units import _check_units

from ..pyrf.calc_dt import calc_dt
from ..pyrf.convert_fac import convert_fac
from ..pyrf.extend_tint import extend_tint
from ..pyrf.filt import filt
from ..pyrf.resample import resample
from ..pyrf.time_clip import time_clip
from ..pyrf.ts_scalar import ts_scalar
from ..pyrf.ts_vec_xyz import ts_vec_xyz

logger = logging.getLogger(__name__)


def lh_wave_analysis(
    tints,
    e_xyz,
    b_scm,
    b_xyz,
    n_e,
    min_freq: float = 10.0,
    max_freq: float = 0.0,
    lowpass_b_xyz: float = 2.0,
    vmax: float = 2e3,
):
    r"""Calculates lower-hybrid wave properties from MMS data

    Parameters
    ----------
    tints : list of str
        Time interval
    e_xyz : xarray.DataArray
        Time series pf the electric field [mV/m].
    b_scm : xarray.DataArray
        Time series of the fluctuations of the magnetic field [nT].
    b_xyz : xarray.DataArray
        Time series of the background magnetic field [nT].
    n_e : xarray.DataArray
        Time series of the number density [cm^{-3}].
    min_freq : float, Optional
        Minimum frequency in the highpass filter for LH fluctuations.
        Default is 10.
    max_freq : float, Optional
        Maximum frequency in the bandpass filter for LH fluctuations.
        Default is 0 (highpass filter).
    lowpass_b_xyz : float, Optional
         Maximum frequency for low-pass filter of background magnetic
         field (FGM)
    vmax : float, Optional
        Maximum phase speed [km/s] of the search. Default is 2000. A warning
        is logged if v_best = vmax, in which case vmax should be increased.

    Returns
    -------
    phi_eb : xarray.DataArray
        Time series of the potentials [V] from the electric field in the
        best direction at the best speed ("Ebest") and from the magnetic
        field fluctuations parallel to B ("Bs").
    v_best : float
        Best phase speed [km/s].
    dir_best : ndarray
        Best propagation direction (unit vector perpendicular to B).
    thetas : ndarray
        Angles [rad] of the trial directions in the plane perpendicular to B,
        from the component of x perpendicular to B towards B x x (from y
        towards B x y if B is within 0.06 deg of x), as irfu-matlab.
    corrs : ndarray
        Normalised zero-lag cross-correlation of the potentials for each
        trial direction.

    Raises
    ------
    ValueError
        If the inputs are in different coordinate systems
        (``COORDINATE_SYSTEM``).

    Examples
    --------
    >>> from pyrfu.mms import get_data, lh_wave_analysis

    Define time intervals

    >>> tint_long = ["2015-12-14T01:17:39.000", "2015-12-14T01:17:43.000"]
    >>> tint_zoom = ["2015-12-14T01:17:40.200","2015-12-14T01:17:41.500"]

    Load fields and density

    >>> b_gse = get_data("b_gse_fgm_brst_l2", tint_long, 2)
    >>> e_gse = get_data("e_gse_edp_brst_l2", tint_long, 2)
    >>> b_scm = get_data("b_gse_scm_brst_l2", tint_long, 2)
    >>> n_e = get_data("ne_fpi_brst_l2", tint_long, 2)

    Lower Hybrid Waves Analysis

    >>> opt = dict(min_freq=5, max_freq=100, lowpass_b_xyz=5)
    >>> res = lh_wave_analysis(tint_zoom, e_gse, b_scm, b_gse, n_e, **opt)

    """

    # The factors assume E in mV/m, B in nT and n in cm^-3
    for inp, units, name in [
        (e_xyz, "mV/m", "e_xyz"),
        (b_scm, "nT", "b_scm"),
        (b_xyz, "nT", "b_xyz"),
        (n_e, "cm^-3", "n_e"),
    ]:
        _check_units(inp, units, name)

    # The fields in one coordinate system (checked)
    _check_frames({"e_xyz": e_xyz, "b_scm": b_scm, "b_xyz": b_xyz})

    # Bandpass filter data
    b_xyz = filt(b_xyz, 0, lowpass_b_xyz, 5)
    e_xyz = resample(e_xyz, b_scm)
    n_e = resample(n_e, b_scm)
    b_xyz = resample(b_xyz, b_scm)
    # Only the parallel component, finite also where r is along B
    b_scm_par = convert_fac(b_scm, b_xyz, [1, 0, 0])[:, 2]
    b_scm_par = filt(b_scm_par, min_freq, max_freq, 5)
    e_xyz = filt(e_xyz, min_freq, max_freq, 5)

    q_e = constants.elementary_charge
    mu0 = constants.mu_0

    b_mag = np.linalg.norm(b_xyz, axis=1)
    phi_b = b_scm_par.data * b_mag * 1e-18 / (n_e.data * q_e * mu0 * 1e6)
    phi_b = ts_scalar(b_scm_par.time.data, phi_b)

    # short buffer so phi_E does not begin at zero.
    tint = extend_tint(tints, [-0.2, 0.2])

    e_xyz = time_clip(e_xyz, tint)
    phi_bs = time_clip(phi_b, tints)

    # Rotate e_xyz into field-aligned coordinates
    b_xyz_tc = time_clip(b_xyz, tints)
    b_mean = np.mean(b_xyz_tc.data, axis=0)
    b_vec = b_mean / np.linalg.norm(b_mean)
    bxr = np.cross(b_vec, [1.0, 0.0, 0.0])

    # Reference y instead of x if B is (nearly) along x, where B x x vanishes
    # (irfu-matlab gives NaN)
    if np.linalg.norm(bxr) < 1e-3:
        bxr = np.cross(b_vec, [0.0, 1.0, 0.0])

    bxr /= np.linalg.norm(bxr)
    bxrxb = np.cross(bxr, b_vec)

    er1 = e_xyz.data[:, 0] * bxrxb[0]
    er1 += e_xyz.data[:, 1] * bxrxb[1]
    er1 += e_xyz.data[:, 2] * bxrxb[2]

    er2 = e_xyz.data[:, 0] * bxr[0]
    er2 += e_xyz.data[:, 1] * bxr[1]
    er2 += e_xyz.data[:, 2] * bxr[2]

    er3 = e_xyz.data[:, 0] * b_vec[0]
    er3 += e_xyz.data[:, 1] * b_vec[1]
    er3 += e_xyz.data[:, 2] * b_vec[2]

    e_fac = ts_vec_xyz(e_xyz.time.data, np.vstack([er1, er2, er3]).T)

    # Find best direction: the normalised zero-lag cross-correlation
    # (xcorr(x, y, 0, "coeff")) of phi_B with the potential of E along
    # cos(theta) e_1 + sin(theta) e_2. That potential is linear in (cos theta,
    # sin theta), phi_1 cos(theta) + phi_2 sin(theta), so that the
    # correlations of all the directions follow from sums of phi_1, phi_2 and
    # phi_B
    dt_e_fac = calc_dt(e_fac)
    thetas = np.linspace(0, 2 * np.pi, 361)

    phi_1, phi_2 = [
        time_clip(
            ts_scalar(e_xyz.time.data, np.cumsum(e_fac.data[:, k]) * dt_e_fac), tints
        ).data
        for k in range(2)
    ]
    phi_1 = phi_1 - np.mean(phi_1)
    phi_2 = phi_2 - np.mean(phi_2)

    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    corrs = cos_t * np.sum(phi_bs.data * phi_1) + sin_t * np.sum(phi_bs.data * phi_2)
    corrs /= np.sqrt(
        np.sum(phi_bs.data**2)
        * (
            cos_t**2 * np.sum(phi_1**2)
            + 2 * cos_t * sin_t * np.sum(phi_1 * phi_2)
            + sin_t**2 * np.sum(phi_2**2)
        )
    )

    corrpos = np.argmax(corrs)
    e_best = np.cos(thetas[corrpos]) * e_fac.data[:, 0]
    e_best += np.sin(thetas[corrpos]) * e_fac.data[:, 1]
    phi_best = ts_scalar(e_xyz.time.data, np.cumsum(e_best) * dt_e_fac)
    phi_best = time_clip(phi_best, tints)
    phi_best -= np.mean(phi_best)
    theta_best = thetas[corrpos]
    dir_best = bxrxb * np.cos(theta_best) + bxr * np.sin(theta_best)

    # Find best speed
    # Maximum velocity may need to be increased in rare cases
    vph_vec = np.arange(1e1, vmax + 1.0, 1.0)
    # sum(|phi_best * vph - phi_bs|^2) for every vph, expanded
    corr_v = vph_vec**2 * np.sum(phi_best.data**2)
    corr_v -= 2 * vph_vec * np.sum(phi_best.data * phi_bs.data)
    corr_v += np.sum(phi_bs.data**2)

    corr_vpos = np.argmin(corr_v)

    if corr_vpos == len(vph_vec) - 1:
        logger.warning(
            "Wave speed > vmax = %g km/s. Increase search interval using vmax.",
            vmax,
        )

    phi_e_best = phi_best.data * vph_vec[corr_vpos]
    phi_e_best = ts_scalar(phi_bs.time.data, phi_e_best)
    v_best = vph_vec[corr_vpos]

    options: dict[str, Any] = {
        "coords": [phi_bs.time, ["Ebest", "Bs"]],
        "dims": ["time", "comp"],
    }
    phi_eb = xr.DataArray(
        np.vstack([phi_e_best.data, phi_bs.data]).T,
        **options,
        attrs={"UNITS": "V"},
    )

    return phi_eb, v_best, dir_best, thetas, corrs
