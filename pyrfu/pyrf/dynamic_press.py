#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np
import xarray as xr
from xarray import DataArray

# Local imports
from pyrfu._core.deprecation import deprecated_kwarg
from pyrfu._core.species import _species_mass
from pyrfu._core.units import _check_units
from pyrfu.pyrf.resample import resample
from pyrfu.pyrf.ts_scalar import ts_scalar


@deprecated_kwarg("specie", "2.6.6", "3.0.0", new="species")
def dynamic_press(n_s: DataArray, v_xyz: DataArray, species: str = "ions") -> DataArray:
    r"""Computes dynamic pressure.

    .. math::

        P_{dyn} = n_s m_s |\mathbf{V}_s|^2

    The bulk velocity is resampled to the times of the number density if
    they differ.

    Parameters
    ----------
    n_s : DataArray
        Time series of the number density of the species [cm^{-3}].
    v_xyz : DataArray
        Time series of the bulk velocity of the species [km/s].
    species : str, Optional
        Species, giving the mass: "ions" (protons, default), "electrons",
        "alphas" (He2+), "helium+", "oxygen+" or "oxygen++".

        .. deprecated:: 2.6.6
            Its former name `specie` will be removed in pyrfu 3.0.0.

    Returns
    -------
    DataArray
        Time series of the dynamic pressure of the species [nPa].

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Time interval

    >>> tint = ["2019-09-14T07:54:00.000", "2019-09-14T08:11:00.000"]

    Spacecraft index

    >>> mms_id = 1

    Load ion bulk velocity and remove spintone

    >>> v_xyz_i = mms.get_data("vi_gse_fpi_fast_l2", tint, mms_id)
    >>> st_xyz_i = mms.get_data("sti_gse_fpi_fast_l2", tint, mms_id)
    >>> v_xyz_i = v_xyz_i - st_xyz_i

    Ion number density

    >>> n_i = mms.get_data("ni_fpi_fast_l2", tint, mms_id)

    Compute dynamic pressure

    >>> p = pyrf.dynamic_press(n_i, v_xyz_i, species="ions")

    """

    # The factors assume n in cm^-3 and V in km/s
    _check_units(n_s, "cm^-3", "n_s")
    _check_units(v_xyz, "km/s", "v_xyz")

    # Check input
    if not isinstance(n_s, xr.DataArray):
        raise TypeError("n_s must be a xarray.DataArray")

    if not isinstance(v_xyz, xr.DataArray):
        raise TypeError("v_xyz must be a xarray.DataArray")

    if not isinstance(species, str):
        raise TypeError("species must be a string")

    # Check n_s and v_xyz shapes
    if n_s.ndim != 1:
        raise ValueError("n_s must be a scalar")

    if v_xyz.ndim != 2 or v_xyz.shape[1] != 3:
        raise ValueError("v_xyz must be a vector")

    # Mass of the species (ValueError for an unknown one)
    mass = _species_mass(species)

    # Bulk velocity at the times of the number density
    if not np.array_equal(n_s.time.data, v_xyz.time.data):
        v_xyz = resample(v_xyz, n_s)

    # Get data in SI units
    n_s_data: np.ndarray = 1e6 * n_s.data
    v_xyz_data: np.ndarray = 1e3 * v_xyz.data

    # Compute dynamic pressure in nPa
    p_dyn: np.ndarray = n_s_data * mass * np.linalg.norm(v_xyz_data, axis=1) ** 2
    p_dyn_ts: DataArray = ts_scalar(n_s.time.data, 1e9 * p_dyn, {"UNITS": "nPa"})

    return p_dyn_ts
