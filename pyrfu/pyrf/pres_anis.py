#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np
from scipy import constants

# Local imports
from pyrfu._core.frames import _check_frame_is
from pyrfu._core.units import _check_units

from .resample import resample
from .ts_scalar import ts_scalar


def pres_anis(p_fac, b_xyz):
    r"""Compute pressure anisotropy factor:

    .. math::

        \mu_0 \frac{P_\parallel - P_\perp}{|\mathbf{B}|^2}

    Parameters
    ----------
    p_fac : xarray.DataArray
        Time series of the pressure tensor in field-aligned coordinates
        (parallel first), in nPa.
    b_xyz : xarray.DataArray
        Time series of the background magnetic field, in nT.

    Returns
    -------
    p_anis : xarray.DataArray
        Time series of the pressure anisotropy (dimensionless), on the time
        line of p_fac.

    Raises
    ------
    ValueError
        If p_fac is labelled with another coordinate system than
        field-aligned ("fac", ``COORDINATE_SYSTEM``).

    See also
    --------
    pyrfu.mms.rotate_tensor : Rotates pressure or temperature tensor
                                into another coordinate system.

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Time interval

    >>> tint = ["2015-10-30T05:15:20.000", "2015-10-30T05:16:20.000"]

    Spacecraft index

    >>> mms_id = 1

    Load magnetic field, ion/electron temperature and number density

    >>> b_xyz = mms.get_data("B_gse_fgm_srvy_l2", tint, mms_id)
    >>> p_xyz_i = mms.get_data("Pi_gse_fpi_fast_l2", tint, mms_id)

    Transform pressure tensor to field aligned coordinates

    >>> p_fac_i = mms.rotate_tensor(p_xyz_i, "fac", b_xyz)

    Compute pressure anisotropy

    >>> p_anis = pyrf.pres_anis(p_fac_i, b_xyz)

    """

    # The factors assume P in nPa and B in nT
    _check_units(p_fac, "nPa", "p_fac")
    _check_units(b_xyz, "nT", "b_xyz")

    # The pressure in field-aligned coordinates (checked)
    _check_frame_is(p_fac, ["fac"], "p_fac")

    # Get parallel and perpendicular pressure
    p_para = p_fac.data[:, 0, 0]
    p_perp = (p_fac.data[:, 1, 1] + p_fac.data[:, 2, 2]) / 2

    # Compute magnetic pressure
    b_xyz = resample(b_xyz, p_fac)
    b_mag = np.linalg.norm(b_xyz.data, axis=1)
    p_mag = 1e-18 * b_mag**2 / (2 * constants.mu_0)

    # Compute pressure anistropy
    p_anis = (1e-9 * (p_para - p_perp) / 2) / p_mag
    p_anis = ts_scalar(p_fac.time.data, p_anis, {"UNITS": ""})

    return p_anis
