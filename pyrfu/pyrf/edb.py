#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import numbers

# 3rd party imports
import numpy as np
import xarray as xr

# Local imports
from pyrfu._core.frames import _check_frame_is, _check_frames, _frame_attrs

from .resample import resample
from .ts_scalar import ts_scalar
from .ts_vec_xyz import ts_vec_xyz


def _check_method(flag_method):
    default_value = 0
    if flag_method.lower() == "e_perp+nan":
        default_value = np.nan

        flag_method = "e.b=0"

    if flag_method.lower() not in ["e.b=0", "e_par"]:
        raise ValueError(
            f'flag_method must be "E.B=0", "e_par" or "e_perp+nan", not {flag_method!r}'
        )

    return flag_method, default_value


def edb(e_xyz, b_bgd, angle_lim: float = 20.0, flag_method: str = "E.B=0"):
    r"""Compute Ez under assumption :math:`\mathbf{E}.\mathbf{B}=0` or
    :math:`\mathbf{E}.\mathbf{B} \approx 0`

    Parameters
    ----------
    e_xyz : xarray.DataArray
        Time series of the electric field, in the spin-plane coordinates
        (e.g., DSL): Ex and Ey are used, Ez is replaced.
    b_bgd : xarray.DataArray
        Time series of the background magnetic field.
    angle_lim : float, Optional
        Limit on the elevation of B above the spin plane, in degrees. With
        "E.B=0" and "E_perp+NaN", Ez is computed where the elevation is more
        than angle_lim (Bz large enough to divide by), and set to 0 (NaN with
        "E_perp+NaN") elsewhere. With "E_par", Ez is computed where the
        elevation is less than angle_lim, and set to 0 elsewhere. Default is
        20.
    flag_method : {"E.B=0", "E_par", "E_perp+NaN"}, Optional
        Assumption on the measured electric field (case-insensitive):

        * "E.B=0": E perpendicular to B,
          :math:`E_z = -(E_x B_x + E_y B_y) / B_z`. Default.
        * "E_par": the field measured along the projection of B on the spin
          plane is a parallel field,
          :math:`E_z = (E_x B_x + E_y B_y) B_z / (B_x^2 + B_y^2)`.
        * "E_perp+NaN": as "E.B=0", with Ez set to NaN where it is not
          computed.

    Returns
    -------
    ed : xarray.DataArray
        Time series of the electric field with the computed Ez, in the
        coordinate system of the inputs.
    d : xarray.DataArray
        Time series of the elevation of B above the spin plane, in degrees.

    Raises
    ------
    TypeError
        If e_xyz or b_bgd is not a xarray.DataArray, or angle_lim not a real
        number.
    ValueError
        If flag_method is not "E.B=0", "e_par" or "e_perp+nan", if e_xyz and
        b_bgd are in different coordinate systems, or if they are labelled
        with another coordinate system than DSL, DMPA or DBCS (z along the
        spin axis, ``COORDINATE_SYSTEM``).

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Time interval

    >>> tint = ["2019-09-14T07:54:00.000","2019-09-14T08:11:00.000"]

    Spacecraft indices

    >>> mms_id = 1

    Load the magnetic and electric fields in the despun frames (the spin axis
    along z)

    >>> b_xyz = mms.get_data("b_dmpa_fgm_srvy_l2", tint, mms_id)
    >>> e_xyz = mms.get_data("e_dsl_edp_fast_l2", tint, mms_id)

    Compute Ez

    >>> e_z, alpha = pyrf.edb(e_xyz, b_xyz)

    """

    for name, inp in [("e_xyz", e_xyz), ("b_bgd", b_bgd)]:
        if not isinstance(inp, xr.DataArray):
            raise TypeError(f"{name} must be a xarray.DataArray")

    # Any real number, numpy scalars too
    if not isinstance(angle_lim, numbers.Real):
        raise TypeError("angle_lim must be a real number")

    flag_method, default_value = _check_method(flag_method)

    # The common coordinate system of the inputs (checked)
    frame = _check_frames({"e_xyz": e_xyz, "b_bgd": b_bgd})

    # The spin-plane components: a despun frame, z along the spin axis
    _check_frame_is(e_xyz, ["despun"], "e_xyz")
    _check_frame_is(b_bgd, ["despun"], "b_bgd")

    # Make sure that background magnetic field sampling matches the
    # electric field sampling
    b_bgd = resample(b_bgd, e_xyz)

    b_data = b_bgd.data
    e_data = e_xyz.data.copy()  # Ez is overwritten: don't change the caller's E
    # Ez is not read (irfu-matlab): the default value, even for a NaN input
    e_data[:, -1] = default_value

    # Elevation (degrees) of B above the spin plane
    b_angle = np.rad2deg(
        np.arctan2(b_data[:, 2], np.linalg.norm(b_data[:, :2], axis=1))
    )

    # In steps on e_data, rounded to its type
    if flag_method.lower() == "e.b=0":
        # E.B = 0 where B is far enough from the spin plane
        ind = np.abs(b_angle) > angle_lim
        e_data[ind, 2] = -np.sum(e_data[ind, :2] * b_data[ind, :2], axis=1)
        e_data[ind, 2] /= b_data[ind, 2]
    else:
        # Where B is close to the spin plane, the E field along the projection
        # of B is the parallel electric field
        ind = np.abs(b_angle) < angle_lim
        e_data[ind, 2] = np.sum(e_data[ind, :2] * b_data[ind, :2], axis=1)
        e_data[ind, 2] *= b_data[ind, 2]
        e_data[ind, 2] /= np.linalg.norm(b_data[ind, :2], axis=1) ** 2

    b_angle = ts_scalar(e_xyz.time.data, b_angle, {"UNITS": "deg"})
    e_data = ts_vec_xyz(
        e_xyz.time.data,
        e_data,
        {**e_xyz.attrs, **_frame_attrs(frame)},
    )

    return e_data, b_angle
