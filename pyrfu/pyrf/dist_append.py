#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np
import xarray as xr

# Local imports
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
    The time series have to be in the correct time order. The energy widths
    (``delta_energy_plus``, ``delta_energy_minus``), the half widths of the
    accumulations (``delta_time_minus``, ``delta_time_plus``), the FPI
    compression indicator (``compressionloss``) and quality flags
    (``errorflags``) are joined when both inputs have them, and left out
    otherwise (``mms.get_dist`` gives None energy widths for files without
    them).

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

    # Global attributes (copy: the stacked delta energies must not overwrite
    # the caller's)
    glob_attrs = dict(inp0.attrs)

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

    # Energy widths (time, energy), half widths of the accumulations (time,)
    # and compression indicator (time,), joined when both have them, left out
    # otherwise
    for key in [
        "delta_energy_plus",
        "delta_energy_minus",
        "delta_time_minus",
        "delta_time_plus",
        "compressionloss",
        "errorflags",
    ]:
        values = [inp0.attrs.get(key), inp1.attrs.get(key)]

        if all(value is not None for value in values):
            glob_attrs[key] = np.concatenate([np.asarray(v) for v in values])
        else:
            glob_attrs.pop(key, None)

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
