#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np
import xarray as xr

# Per-time global attributes, shared by time_clip, resample and ts_append.
# The tables follow the MMS attribute names of the distributions
# (pyrf.ts_skymap); any other attribute is per-time when its first dimension
# is the length of time.

# Per-time attributes of the distributions and their number of dimensions:
# step table, time widths, compression indicator and quality flags (time,),
# energy widths and FEEPS coverage (time, energy), azimuthal widths (time,
# phi); the EIS energy widths are per channel, (energy,)
_TIME_ATTRS = {
    "esteptable": 1,
    "compressionloss": 1,
    "errorflags": 1,
    "delta_time_minus": 1,
    "delta_time_plus": 1,
    "delta_energy_minus": 2,
    "delta_energy_plus": 2,
    "delta_phi_minus": 2,
    "delta_phi_plus": 2,
    "coverage": 2,
}

# Per-bin attributes of the distributions, never clipped even when their
# length is that of time (e.g. 32 energy channels and 32 times)
_BIN_ATTRS = (
    "energy0",
    "energy1",
    "delta_theta_minus",
    "delta_theta_plus",
    "delta_pitchangle_minus",
    "delta_pitchangle_plus",
    "delta_gyrophase_minus",
    "delta_gyrophase_plus",
)


def _is_time_attr(key, attr, n_t):
    r"""True if the global attribute `key` of a Dataset of `n_t` times has one
    value (or row) per time: the per-time attributes of the distributions
    with their number of dimensions, never their per-bin ones, else the
    array_like attributes whose first dimension is the length of time."""
    if key in _BIN_ATTRS or not isinstance(attr, np.ndarray) or attr.ndim == 0:
        return False

    if key in _TIME_ATTRS:
        return attr.ndim == _TIME_ATTRS[key] and attr.shape[0] == n_t

    return attr.shape[0] == n_t


def _isel_time(inp, index):
    r"""`inp` at the times `index` (a slice or indices), with the per-time
    attributes of a Dataset selected likewise (Dataset.isel keeps them whole
    and shares the attributes dictionary with inp)."""
    out = inp.isel(time=index)

    if isinstance(inp, xr.Dataset):
        attrs = {}

        for key in sorted(inp.attrs):
            attr = inp.attrs[key]

            if _is_time_attr(key, attr, len(inp.time)):
                attrs[key] = attr[index, ...]
            else:
                attrs[key] = attr

        out.attrs = attrs

    return out


def _append_attrs(attrs0: dict, attrs1: dict, n_0: int, n_1: int) -> dict:
    r"""Attributes of `attrs0` (`n_0` times) followed by `attrs1` (`n_1`
    times): the per-time attributes of both appended, left out when the
    second has none or another shape; the others those of `attrs0`."""
    out = {}

    for k, attr in attrs0.items():
        other = attrs1.get(k)

        if not _is_time_attr(k, attr, n_0):
            out[k] = attr
        elif isinstance(other, np.ndarray) and other.shape == (n_1, *attr.shape[1:]):
            out[k] = np.concatenate([attr, other])

    return out


def _combine_flags(attrs, bounds, n_t):
    r"""Compression indicator and quality flags of the windows [i_l, i_r) of
    `bounds` of a distribution of `n_t` times: lossy if one of its
    distributions is (``compressionloss``), the flags of all of them
    (``errorflags``, bitwise or); those with one value per time only."""
    out = {}

    for key, combine in [
        ("compressionloss", np.max),
        ("errorflags", np.bitwise_or.reduce),
    ]:
        attr = attrs.get(key)

        if _is_time_attr(key, attr, n_t):
            out[key] = np.array([combine(attr[i_l:i_r]) for i_l, i_r in bounds])

    return out
