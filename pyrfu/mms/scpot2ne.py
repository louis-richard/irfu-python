#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import logging

# 3rd party imports
import numpy as np
import xarray as xr
from scipy import constants, optimize

# Local imports
from pyrfu._core.units import _check_units

from ..pyrf.resample import resample
from ..pyrf.trace import trace
from ..pyrf.ts_scalar import ts_scalar
from ..pyrf.ts_tensor_xyz import ts_tensor_xyz

logger = logging.getLogger(__name__)


def _f_one_pop(x, *args):
    # Misfit of one photoelectron population
    i_e, i_aspoc, sc_pot_r = args
    return np.nansum(np.abs(i_e + i_aspoc - x[0] * np.exp(-sc_pot_r / x[1])))


def _f_two_pop(x, *args):
    # Misfit of two photoelectron populations, the sum of both as in the
    # reconstruction of the density
    i_e, i_aspoc, sc_pot_r = args
    i_ph = x[0] * np.exp(-sc_pot_r / x[1]) + x[2] * np.exp(-sc_pot_r / x[3])
    return np.nansum(np.abs(i_e + i_aspoc - i_ph))


def scpot2ne(sc_pot, n_e, t_e, i_aspoc: xr.DataArray | None = None):
    r"""Compute number density from spacecraft potential. Function uses number
    density and electron temperature to compute electron thermal current. A
    best fit of the photoelectron current to the thermal current is used to
    determine the photoelectron currents and temperatures. These are then used
    to construct a new number density from the spacecraft potential.

    Parameters
    ----------
    sc_pot : xarray.DataArray
        Time series of the spacecraft potential (V).
    n_e : xarray.DataArray
        Time series of the electron number density (cm^-3).
    t_e : xarray.DataArray
        Time series of the electron temperature (eV). Function accepts scalar
        temperature or tensor (scalar temperature is used in either case),
        resampled to the times of `n_e` for the fit.
    i_aspoc : xarray.DataArray, Optional
        Time series of the ion current of ASPOC (:math:`\\mu` A), the sum of
        its emitters, e.g. ``ionc_aspoc_srvy_l2``.

    Returns
    -------
    n_esc : xarray.DataArray
        Time series of the number density estimated from SCpot, at the same
        resolution as ``sc_pot``; NaN where the ASPOC current is at least the
        photoelectron current.
    i_ph0 : float
        Value of the photoelectron currents ( :math:`\\mu` A) of the first
        population.
    t_ph0 : float
        Value of the temperature (eV) of the first population.
    i_ph1 : float
        Value of the photoelectron currents ( :math:`\\mu` A) of the second
        population.
    t_ph1 : float
        Value of the temperature (eV) of the second population.

    Raises
    ------
    ValueError
        If `t_e` is neither a scalar nor a tensor time series.

    Notes
    -----
    The photoelectron current balances the thermal electron current and the
    ion current of ASPOC, :math:`I_{ph}(V) = I_e + I_{ASPOC}`, and the density
    follows from :math:`I_e = I_{ph}(V) - I_{ASPOC}` (eq. 7 of [1]_);
    irfu-matlab mms.scpot2ne leaves the ASPOC current out of the density (not
    of the fit), which multiplies it by :math:`1 + I_{ASPOC} / I_e`.
    Usual assumptions are made for thermal and photoelectron current, vis.,
    planar geometry for photoelectrons and spherical geometry for thermal
    electrons.
    Currently the calculation neglects the ion thermal current, secondary
    electrons, and other sources of current.
    With ASPOC on, the ASPOC current can be much larger than the electron
    current in a tenuous plasma, so that the density is a small difference of
    two currents and follows the errors of the fit and of the ASPOC current
    ([2]_, [3]_).
    The currents are computed in double precision (FPI moments are single
    precision): the two-population fit is loosely constrained, and single
    precision moves its result, e.g. the photoelectron current by 50 %.

    References
    ----------
    .. [1] Torkar, K., et al. (2019), Improved determination of plasma density
           based on spacecraft potential of the Magnetospheric Multiscale
           mission under active potential control, IEEE Trans. Plasma Sci.,
           47(8), 3636-3647, doi: 10.1109/TPS.2019.2911425.
    .. [2] Andriopoulou, M., et al. (2018), Plasma density estimates from
           spacecraft potential using MMS observations in the dayside
           magnetosphere, J. Geophys. Res. Space Physics, 123, 2620-2629,
           doi: 10.1002/2017JA025086.
    .. [3] Laakso, H., et al. (2026), Derivation of ambient electron density
           using spacecraft potential measurements from the MMS and Van Allen
           satellites: Application to the plasmasphere, J. Geophys. Res. Space
           Physics, 131, e2025JA034700, doi: 10.1029/2025JA034700.

    """

    # The inputs in the units of the factors below
    for inp, units, name in [
        (sc_pot, "V", "sc_pot"),
        (n_e, "cm^-3", "n_e"),
        (t_e, "eV", "t_e"),
        (i_aspoc, "uA", "i_aspoc"),
    ]:
        _check_units(inp, units, name)

    # The ASPOC current at the times of the density (fit) and the potential
    if i_aspoc is not None:
        i_aspoc_data = resample(i_aspoc, n_e).data.astype(np.float64)
        i_aspoc_sc = resample(i_aspoc, sc_pot).data.astype(np.float64)
    else:
        i_aspoc_data = np.zeros(len(n_e))
        i_aspoc_sc = np.zeros(len(sc_pot))

    # Scalar electron temperature, from the trace of a tensor
    t_e = t_e.astype(np.float64)

    if t_e.ndim == 3 and t_e.shape[1:] == (3, 3):
        t_e = trace(ts_tensor_xyz(t_e.time.data, t_e.data)) / 3
    elif t_e.ndim != 1:
        raise ValueError(
            "t_e must be a time series of the temperature (scalar or tensor)"
        )

    # Define constants
    m_e = constants.electron_mass
    q_e = constants.elementary_charge
    s_surf = 34

    # The temperature and the potential at the times of the density
    t_e_r = resample(t_e, n_e).data
    sc_pot_r = resample(sc_pot, n_e).data.astype(np.float64)
    v_eth = np.sqrt(2 * q_e * t_e_r / m_e)

    # Thermal current in muA
    i_e = n_e.data.astype(np.float64) * v_eth * (1 + sc_pot_r / t_e_r)
    i_e *= 1e12 * q_e * s_surf / (2 * np.sqrt(np.pi))

    # First a simple fit of Iph to Ie using 1 photoelectron population
    opt_p1 = optimize.fmin(
        _f_one_pop,
        x0=[500.0, 3.0],
        args=(i_e, i_aspoc_data, sc_pot_r),
        maxfun=5000,
        disp=False,
    )

    # Fit of Iph to Ie for two photoelectron populations
    opt_p2 = optimize.fmin(
        _f_two_pop,
        x0=[opt_p1[0], opt_p1[1], 10.0, 10.0],
        args=(i_e, i_aspoc_data, sc_pot_r),
        maxfun=5000,
        disp=False,
    )
    i_ph0, t_ph0, i_ph1, t_ph1 = opt_p2

    t_e = resample(t_e, sc_pot).data
    v_sc = sc_pot.data.astype(np.float64)
    v_eth = np.sqrt(2 * q_e * t_e / m_e)

    # Electron current of the balance, no density where it is not positive
    i_e_sc = i_ph0 * np.exp(-v_sc / t_ph0) + i_ph1 * np.exp(-v_sc / t_ph1)
    i_e_sc -= i_aspoc_sc
    no_current = i_e_sc <= 0

    if np.any(no_current):
        logger.warning(
            "Electron current of the balance (photoelectron - ASPOC) not "
            "positive at %d of %d times: density set to NaN",
            np.sum(no_current),
            len(i_e_sc),
        )
        i_e_sc[no_current] = np.nan

    n_esc = i_e_sc / (s_surf * q_e * v_eth * (1 + v_sc / t_e))
    n_esc *= 2 * np.sqrt(np.pi) * 1e-12
    n_esc = ts_scalar(sc_pot.time.data, n_esc, {"UNITS": "cm^-3"})

    return n_esc, i_ph0, t_ph0, i_ph1, t_ph1
