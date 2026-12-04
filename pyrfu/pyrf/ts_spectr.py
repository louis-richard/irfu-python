#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from typing import Any

# 3rd party imports
import numpy as np
import xarray as xr
from numpy.typing import NDArray
from xarray import DataArray, Dataset

# Local imports
from pyrfu._core.typing import FloatArray, TimeArray


def ts_spectr(
    time: TimeArray,
    energy: NDArray[np.number[Any]],
    data: FloatArray,
    comp_name: str | None = None,
    attrs: dict[str, Any] | None = None,
    *,
    coords_attrs: dict[str, dict[str, Any]] | None = None,
) -> DataArray | Dataset:
    r"""Create a time series containing a spectrum

    Parameters
    ----------
    time : numpy.ndarray
        Array of times.
    energy : numpy.ndarray
        Y value of the spectrum (energies, frequencies, etc.), (m,) or
        (n, m) if it varies with time.
    data : numpy.ndarray
        Data of the spectrum (n, m).
    comp_name : str, Optional
        Name of the second dimension of the DataArray. Default is "energy".
    attrs : dict, Optional
        Attributes of the spectrum (e.g., its units).
    coords_attrs : dict, Optional
        Attributes of the coordinates (e.g., their units), by name:
        {comp_name: {"UNITS": "eV"}}, or {"energy": ...} if energy varies with
        time.

    Returns
    -------
    out : xarray.DataArray or xarray.Dataset
        Time series of a spectrum, with attrs and TENSOR_ORDER = 0. If energy
        varies with time, a Dataset with the variable data (the spectrum, with
        attrs and TENSOR_ORDER = 0, as the data of ``ts_skymap``) and the
        coordinate energy (time, idx0); comp_name is not used.

    Raises
    ------
    TypeError
        If time, energy or data is not a numpy.ndarray, or if attrs or
        coords_attrs is not a dict.
    ValueError
        If the shapes do not match, or if coords_attrs names a coordinate
        the output does not have.

    """

    # Check input type
    if not isinstance(time, np.ndarray):
        raise TypeError("time must be a numpy.ndarray")

    if not isinstance(energy, np.ndarray):
        raise TypeError("energy must be a numpy.ndarray")

    if not isinstance(data, np.ndarray):
        raise TypeError("data must be a numpy.ndarray")

    # Check input shape must be (n, m, )
    if data.ndim != 2:
        raise ValueError("Input must be a spectrum")

    if energy.ndim > 2:
        raise ValueError("Energy must be 1D or 2D")

    if len(time) != data.shape[0]:
        raise ValueError("Shape mismatch. Time and data must have the same length")

    if energy.shape[-1] != data.shape[1]:
        raise ValueError("Shape mismatch. Energy and data must have the same length")

    if comp_name is None:
        comp_name = "energy"

    # As ts_scalar and ts_vec_xyz: a copy, the caller's dict is unchanged
    if attrs is None:
        attrs = {}
    elif isinstance(attrs, dict):
        attrs = dict(attrs)
    else:
        raise TypeError("attrs must be a dict")

    if coords_attrs is None:
        coords_attrs = {}
    elif not isinstance(coords_attrs, dict):
        raise TypeError("coords_attrs must be a dict")

    is_all_energy_equal: bool | np.bool_

    if energy.ndim == 2:
        is_all_energy_equal = np.all(energy == energy[0, :], axis=0).all()
        if is_all_energy_equal:
            energy = energy[0, :]
    else:
        is_all_energy_equal = True

    if is_all_energy_equal:
        out: DataArray | Dataset = xr.DataArray(
            data, coords=[time, energy], dims=["time", comp_name], attrs=attrs
        )
        out.attrs["TENSOR_ORDER"] = 0
    else:
        # The attributes of the spectrum on its data
        out = xr.Dataset(
            {"data": (["time", "idx0"], data, {**attrs, "TENSOR_ORDER": 0})},
            coords={
                "time": time,
                "idx0": np.arange(energy.shape[1]),
                "energy": (["time", "idx0"], energy),
            },
        )

    for name, coord_attrs in coords_attrs.items():
        if name not in out.coords:
            raise ValueError(
                f"coords_attrs: {name!r} is not a coordinate, "
                f"they are {list(out.coords)}"
            )

        out[name].attrs = dict(coord_attrs)

    return out
