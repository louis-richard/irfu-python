#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from typing import Literal

# 3rd party imports
import numpy as np
import xarray as xr

# Local imports
from pyrfu.mms._internal.epd import _spin_reduce

from .eis_spin_avg import _spin_segments


def eis_pad_spin_avg(inp, spin_nums, method: Literal["mean", "sum"] | None = None):
    r"""Calculates spin-averaged Pitch-Angle Distribution (PAD) for the EIS
    instrument.

    .. versionchanged:: 2.6.6
        Renamed from ``eis_pad_spinavg``, deprecated and removed in pyrfu
        3.0.0.

    Parameters
    ----------
    inp : xarray.DataArray
        Pitch-Angle Distribution.
    spin_nums : xarray.DataArray
        Spin #s associated with each measurement.
    method : {"mean", "sum"}, Optional
        Average over each spin, or sum (counts). Default is "sum" for a PAD
        of counts (``method`` attribute "sum" of :func:`pyrfu.mms.eis_pad`),
        "mean" otherwise (also for its "integral" PADs). The samples without
        data (NaN) are left out; a pitch-angle bin without data during the
        whole spin is NaN.

    Returns
    -------
    out : xarray.DataArray
        Spin-averaged PAD, one per complete spin at the time of its first
        sample, with the attributes of `inp`.

    Raises
    ------
    ValueError
        If `spin_nums` is not on the times of `inp`, if the interval has no
        complete spin, or if `method` is not "mean" or "sum".

    Notes
    -----
    The spins are those of :func:`pyrfu.mms.eis_spin_avg`: complete spins
    only, time stamped at their first sample.

    See Also
    --------
    pyrfu.mms.get_eis_allt, pyrfu.mms.eis_pad

    """

    # Sum for counts, mean otherwise (also for the integral PADs)
    if method is None:
        method = "mean"

        if inp.attrs.get("method") == "sum":
            method = "sum"

    if method not in ["mean", "sum"]:
        raise ValueError(f"method must be 'mean' or 'sum', not {method!r}")

    # spin_nums must be on the times of inp
    same_times = len(spin_nums) == len(inp.time)

    if same_times and "time" in getattr(spin_nums, "coords", {}):
        same_times = np.array_equal(spin_nums.time.data, inp.time.data)

    if not same_times:
        raise ValueError("spin_nums must be on the times of inp")

    spin_starts, spin_stops = _spin_segments(spin_nums.data)

    # NaN for the pitch-angle bins empty during the whole spin
    spin_sum_flux = _spin_reduce(inp.data, spin_starts, spin_stops, method).astype(
        np.float64
    )

    out = xr.DataArray(
        spin_sum_flux,
        coords=[inp.time.data[spin_starts], inp.theta.data, inp.energy.data],
        dims=["time", "theta", "energy"],
        attrs={**inp.attrs},
    )
    out.theta.attrs = dict(inp.theta.attrs)
    out.energy.attrs = dict(inp.energy.attrs)

    return out
