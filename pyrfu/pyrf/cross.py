#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np
from xarray import DataArray

# Local imports
from pyrfu._core.frames import _check_frames, _frame_attrs
from pyrfu._core.units import _attrs, _product, _units
from pyrfu.pyrf.resample import resample
from pyrfu.pyrf.ts_vec_xyz import ts_vec_xyz


def cross(inp1: DataArray, inp2: DataArray) -> DataArray:
    r"""Compute cross product of two fields.

    Parameters
    ----------
    inp1 : DataArray
        Time series of the first field X.
    inp2 : DataArray
        Time series of the second field Y.

    Returns
    -------
    DataArray
        Time series of the cross product Z = XxY, in the coordinate system of
        the inputs.

    Raises
    ------
    TypeError
        If inp1 or inp2 are not xarray.DataArray.
    ValueError
        If inp1 or inp2 are not vectors timeseries, or if they are in
        different coordinate systems (``COORDINATE_SYSTEM``).

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Define time interval

    >>> tint = ["2019-09-14T07:54:00.000", "2019-09-14T08:11:00.000"]

    Index of the MMS spacecraft

    >>> mms_id = 1

    Load magnetic field and electric field

    >>> b_xyz = mms.get_data("b_gse_fgm_srvy_l2", tint, mms_id)
    >>> e_xyz = mms.get_data("e_gse_edp_fast_l2", tint, mms_id)

    Compute magnitude of the magnetic field

    >>> b_mag = pyrf.norm(b_xyz)

    Compute ExB drift velocity

    >>> v_xyz_exb = pyrf.cross(e_xyz, b_xyz) / b_mag ** 2

    """

    # Check type
    if not isinstance(inp1, DataArray):
        raise TypeError("inp1 must be a xarray.DataArray")

    if not isinstance(inp2, DataArray):
        raise TypeError("inp2 must be a xarray.DataArray")

    # Check inputs are vectors
    if inp1.ndim != 2 or inp1.shape[1] != 3:
        raise ValueError("inp1 must be a vector")

    if inp2.ndim != 2 or inp2.shape[1] != 3:
        raise ValueError("inp2 must be a vector")

    # The common coordinate system of the inputs (checked)
    frame = _check_frames({"inp1": inp1, "inp2": inp2})

    # Resample if the times differ (same length is not enough)
    if not np.array_equal(inp1.time.data, inp2.time.data):
        inp2 = resample(inp2, inp1)

    out_data = np.cross(inp1.data, inp2.data, axis=1)

    # Product of the units, in the coordinate system of the inputs
    units = _product(_units(inp1), _units(inp2))
    out = ts_vec_xyz(inp1.time.data, out_data, attrs=_attrs(_frame_attrs(frame), units))

    return out
