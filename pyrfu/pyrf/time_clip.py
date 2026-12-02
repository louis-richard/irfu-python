#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import datetime

# 3rd party imports
import numpy as np
import xarray as xr

# Local imports
from pyrfu._core.time_attrs import _isel_time

from .iso86012datetime64 import iso86012datetime64


def _time_interval(tint):
    if isinstance(tint, xr.DataArray):
        t_start, t_stop = tint.time.data[[0, -1]]
    elif isinstance(tint, (np.ndarray, list, tuple)):
        # datetime64 or datetime.datetime values, or ISO 8601 strings
        if isinstance(tint[0], (np.datetime64, datetime.datetime)):
            t_start, t_stop = [np.datetime64(t_, "ns") for t_ in tint]
        elif isinstance(tint[0], str):
            t_start, t_stop = iso86012datetime64(np.array(tint))
        else:
            raise TypeError("Values must be in datetime64, or str!!")
    else:
        raise TypeError("tint must be a DataArray or array_like!!")

    return t_start, t_stop


def time_clip(inp, tint, *, outside: bool = False):
    r"""Time clip the input (if time interval is TSeries clip between start
    and stop).

    Parameters
    ----------
    inp : xarray.DataArray or xarray.Dataset
        Time series of the quantity to clip.
    tint : xarray.DataArray or ndarray or list or tuple
        Time interval: a time series (its first and last times), or the start
        and stop times as datetime64, datetime.datetime or ISO 8601 strings.
    outside : bool, Optional
        If True, keep the times outside the interval instead, before t_start
        and after t_stop (e.g. to leave out a bad interval, or the event
        from a background). Default is False.

    Returns
    -------
    out : xarray.DataArray or xarray.Dataset
        Time series of the time clipped input, with the times in
        [t_start, t_stop] (inclusive), or outside it (t < t_start or t >
        t_stop) with outside. All the coordinates are kept, and the
        time dependent ones are clipped. For a Dataset, the time dependent
        attributes are clipped too: those of the particle distributions (step
        table, energy, time and azimuthal widths, FEEPS coverage), not their
        energy tables and polar, pitch-angle or gyrophase widths, and the
        other array_like attributes with a first dimension the length of
        time.

    Notes
    -----
    To select times of a distribution, use time_clip rather than
    ``Dataset.isel`` or ``Dataset.sel``, which keep the per-time attributes
    at full length (the energy widths of `pyrfu.mms.vdf_d3v` then do not
    match the times). The times inside and outside the interval are
    complementary; irfu-matlab irf_tlim keeps [t_start, t_stop) inside and
    t < t_start or t > t_stop outside, so that a time at t_stop is in
    neither.

    """

    t_start, t_stop = _time_interval(tint)

    idx_min = np.searchsorted(inp.time.data, t_start, side="left")
    idx_max = np.searchsorted(inp.time.data, t_stop, side="right")

    # The times inside, or those before and after the interval
    if outside:
        index = np.r_[np.arange(idx_min), np.arange(idx_max, len(inp.time))]
    else:
        index = slice(idx_min, idx_max)

    # The time dependent attributes of a Dataset clipped too
    out = _isel_time(inp, index)

    return out
