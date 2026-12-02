#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from typing import cast

# 3rd party imports
import numpy as np
import xarray as xr

# Local imports
from pyrfu._core.frames import _check_frames

from .cross import cross
from .normalize import normalize
from .resample import resample
from .ts_vec_xyz import ts_vec_xyz


def mean(inp, r_xyz, b_xyz, dipole_axis: xr.DataArray | None = None):
    r"""Put inp into mean field coordinates defined by position vector r and
    magnetic field b if earth magnetic dipole axis z is given then  uses
    another algorithm (good for auroral passages).

    The Z axis is along b and X = Y x Z. Without `dipole_axis`, Y is along
    Z x r. With `dipole_axis`, Y is along (z x b) sign(b.r), with the sign
    taken at each time step.

    Parameters
    ----------
    inp : xarray.DataArray
        Input field to put into MF coordinates.
    r_xyz : xarray.DataArray
        Time series of the spacecraft position.
    b_xyz : xarray.DataArray
        Time series of the background magnetic field.
    dipole_axis : xarray.DataArray, Optional
        Earth magnetic dipole axis.

    Returns
    -------
    out : xarray.DataArray
        Input field in mean field coordinates, a field-aligned frame
        (``COORDINATE_SYSTEM`` "fac", as convert_fac).

    Raises
    ------
    TypeError
        If dipole_axis is given and is not a xarray.DataArray.
    ValueError
        If the inputs are in different coordinate systems
        (``COORDINATE_SYSTEM``).

    """

    # The inputs in one coordinate system (checked)
    _check_frames(
        {"inp": inp, "r_xyz": r_xyz, "b_xyz": b_xyz, "dipole_axis": dipole_axis}
    )

    if dipole_axis is not None:
        if not isinstance(dipole_axis, xr.DataArray):
            raise TypeError("dipole_axis must be a xarray.DataArray")

        flag_dipole = True

        dipole_axis = resample(dipole_axis, inp)

    else:
        flag_dipole = False

    # Make sure that spacecraft position and magnetic field sampling matches
    # input sampling
    r_xyz = resample(r_xyz, inp)
    b_xyz = resample(b_xyz, inp)

    b_hat = normalize(b_xyz)

    bxr: xr.DataArray | np.ndarray

    if not flag_dipole:
        bxr = cross(b_hat, r_xyz)
        bxr /= np.linalg.norm(bxr, axis=1)[:, None]
    else:
        b_dot_r = np.sum(b_xyz.data * r_xyz.data, axis=1)
        fact = np.where(b_dot_r > 0, 1.0, -1.0)
        # dipole_axis is given (flag_dipole)
        bxr = np.cross(cast(xr.DataArray, dipole_axis), b_xyz) * fact[:, None]
        bxr /= np.linalg.norm(bxr, axis=1)[:, None]

    bxrxb = np.cross(bxr, b_hat)

    out_data = np.zeros(inp.data.shape)
    out_data[:, 0] = np.sum(bxrxb * inp, axis=1)
    out_data[:, 1] = np.sum(bxr * inp, axis=1)
    out_data[:, 2] = np.sum(b_hat * inp, axis=1)

    # In the field-aligned frame, not in that of inp
    out = ts_vec_xyz(inp.time.data, out_data, {**inp.attrs, "COORDINATE_SYSTEM": "fac"})

    return out
