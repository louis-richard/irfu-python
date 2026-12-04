#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from collections.abc import Sequence

# 3rd party imports
import numpy as np
import xarray as xr
from xarray import DataArray

# Local imports
from pyrfu._core.frames import _check_frames, _frame_attrs
from pyrfu._core.units import _check_same_units
from pyrfu.pyrf.calc_fs import calc_fs
from pyrfu.pyrf.resample import resample


def _avg_attrs(attrs, frame):
    r"""Attributes of a spacecraft labelled as the four-spacecraft average,
    in the common coordinate system frame (a copy; avg_4sc, nanavg_4sc)."""

    out = {**attrs, **_frame_attrs(frame)}

    for key in ["probe", "mms", "MMS", "mmsId"]:
        if key in out:
            out[key] = "4sc_avg"

    return out


def avg_4sc(b_list: Sequence[DataArray]) -> DataArray:
    r"""Computes the input quantity at the center of mass of the MMS
    tetrahedron.

    Parameters
    ----------
    b_list : Sequence of DataArray or Dataset
        List of the time series of the quantity for each spacecraft.

    Returns
    -------
    b_avg : DataArray or Dataset
        Time series of the input quantity a the enter of mass of the
        MMS tetrahedron.

    Raises
    ------
    TypeError
        If b_list is not a list of DataArray or Dataset
    ValueError
        If the spacecraft have different UNITS, or if they are in different
        coordinate systems (``COORDINATE_SYSTEM``).

    Notes
    -----
    When averaging a list of Dataset, the function assumes that all
    datasets have the same data variables and coordinates, and
    averages only the "data" variable. Other data variables are
    copied from the first dataset in the list.

    The result is labelled "4sc_avg" (probe, mms, MMS and mmsId), as
    `pyrfu.pyrf.nanavg_4sc`.

    Examples
    --------
    >>> from pyrfu.mms import get_data
    >>> from pyrfu.pyrf import avg_4sc

    Time interval

    >>> tint = ["2019-09-14T07:54:00.000", "2019-09-14T08:11:00.000"]

    Spacecraft indices

    >>> b_mms = [get_data("B_gse_fgm_srvy_l2", tint, i) for i in range(1, 5)]
    >>> b_xyz = avg_4sc(b_mms)

    """

    # Check input type
    if not isinstance(b_list, (list, tuple)):
        raise TypeError("b_list must be a list or a tuple")

    b_list_r = []
    f_sb = calc_fs(b_list[0])
    for b in b_list:
        if isinstance(b, (xr.DataArray, xr.Dataset)):
            b_list_r.append(resample(b, b_list[0], f_s=f_sb))
        else:
            raise TypeError("elements of b_list must be DataArray or Dataset")

    _check_same_units(b_list, "spacecraft")
    frame = _check_frames({"b_list": b_list})

    # Attributes of the first spacecraft, labelled as the average, in the
    # common coordinate system (copy)
    attrs = _avg_attrs(b_list_r[0].attrs, frame)

    b_avg_data = np.zeros(b_list_r[0].data.shape)

    # Average the resamples time series
    if isinstance(b_list_r[0], xr.DataArray):

        for b in b_list_r:
            b_avg_data += b.data

        b_avg = xr.DataArray(
            b_avg_data / len(b_list_r),
            coords=b_list_r[0].coords,
            dims=b_list_r[0].dims,
            attrs=attrs,
        )
    else:
        for b in b_list_r:
            b_avg_data += b.data.data

        # The other variables, the coordinates and the attributes from the
        # first spacecraft, as nanavg_4sc
        b_avg = b_list_r[0].assign(
            data=b_list_r[0]["data"].copy(data=b_avg_data / len(b_list_r))
        )
        b_avg.attrs = attrs

    return b_avg
