#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np
import xarray as xr

# Local imports
from pyrfu._core.time_attrs import _append_attrs
from pyrfu._core.units import _check_same_units

from .ts_skymap import ts_skymap


def dist_append(inp0, inp1):
    r"""Concatenate two distribution skymaps along the time axis.

    Parameters
    ----------
    inp0 : xarray.Dataset
        3D skymap distribution at early times.
    inp1 : xarray.Dataset
        3D skymap distribution at late times.

    Returns
    -------
    out : xarray.Dataset
        3D skymap of the concatenated 3D skymaps.

    Raises
    ------
    TypeError
        If inp1, or inp0 when given, is not a xarray.Dataset.
    ValueError
        If the distributions have different units (``UNITS``).

    Notes
    -----
    The time series have to be in the correct time order. The attributes
    with one value or row per time (e.g. the energy and azimuthal widths, the
    half widths of the accumulations, the FPI compression indicator and
    quality flags, the FEEPS coverage) are joined when both inputs have them,
    and left out otherwise; the others are those of `inp0`.

    """

    # Check input type
    if not isinstance(inp1, xr.Dataset):
        raise TypeError("inp1 must be a xarray.Dataset")

    if inp0 is None:
        return inp1

    if not isinstance(inp0, xr.Dataset):
        raise TypeError("inp0 must be a xarray.Dataset")

    _check_same_units([inp0, inp1], "distributions")

    # A skymap without records has no data nor energy tables: keep the other
    # one
    if inp0.sizes["time"] == 0:
        return inp1

    if inp1.sizes["time"] == 0:
        return inp0

    # Stack coordinates
    # time
    time = np.hstack([inp0.time.data, inp1.time.data])

    # Azimuthal angle
    phi = np.vstack([inp0.phi.data, inp1.phi.data])

    # Elevation angle
    theta = inp0.theta.data

    # Coordinates attributes
    coords_attrs = {k: dict(inp0[k].attrs) for k in ["time", "energy", "phi", "theta"]}

    # distribution
    data = np.vstack([inp0.data, inp1.data])
    data_attrs = dict(inp0.data.attrs)

    # Per-time attributes of both joined, the others those of inp0
    glob_attrs = _append_attrs(
        inp0.attrs, inp1.attrs, inp0.sizes["time"], inp1.sizes["time"]
    )

    step_table = np.hstack(
        [inp0.attrs["esteptable"], inp1.attrs["esteptable"]],
    )

    energy = np.vstack([inp0.energy.data, inp1.energy.data])

    out = ts_skymap(
        time,
        data,
        energy,
        phi,
        theta,
        energy0=inp0.energy0,
        energy1=inp0.energy1,
        esteptable=step_table,
        attrs=data_attrs,
        coords_attrs=coords_attrs,
        glob_attrs=glob_attrs,
    )

    return out
