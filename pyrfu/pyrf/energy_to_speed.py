#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np
import xarray as xr

# Local imports
from pyrfu._core.kinematics import _energy_to_speed
from pyrfu._core.species import _species_mass
from pyrfu._core.units import _check_units

__all__ = ["energy_to_speed"]


def _signed(func, inp, mass):
    r"""func of |inp| with the sign of inp, as an array (no warning for the
    speeds of at least c)."""

    inp = np.asarray(inp, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.sign(inp) * func(np.abs(inp), mass)

    return out


def _like(inp, out, units):
    r"""out as inp: a DataArray with the coordinates and attributes of inp
    and the given UNITS if inp is one, else the array."""

    if isinstance(inp, xr.DataArray):
        out = inp.copy(data=out, deep=False).assign_attrs(UNITS=units)

    return out


def energy_to_speed(energy, species: str = "electrons"):
    r"""Speed of particles of given kinetic energy, relativistic.

    .. math::

        v = c \frac{\sqrt{\epsilon (2 + \epsilon)}}{1 + \epsilon}, \quad
        \epsilon = \gamma - 1 = \frac{e |E|}{m c^2}

    written without the cancellation of :math:`1 - 1/\gamma^2` at low
    energy. The speed has the sign of the energy (e.g. energies along and
    opposite to a direction).

    Parameters
    ----------
    energy : float, array_like or xarray.DataArray
        Kinetic energy [eV].
    species : str, Optional
        Species, giving the mass: "electrons" (default), "ions" (protons),
        "alphas" (He2+), "helium+", "oxygen+" or "oxygen++".

    Returns
    -------
    numpy.ndarray or xarray.DataArray
        Speed [m/s]; a DataArray with the coordinates and attributes of
        `energy` (UNITS "m/s") if `energy` is one.

    Raises
    ------
    ValueError
        If the species is unknown.

    See Also
    --------
    pyrfu.pyrf.speed_to_energy

    Examples
    --------
    >>> from pyrfu import pyrf

    Speed of 1 keV electrons and protons

    >>> v_e = pyrf.energy_to_speed(1e3)  # 1.873e7 m/s
    >>> v_p = pyrf.energy_to_speed(1e3, species="ions")  # 4.377e5 m/s

    """

    _check_units(energy, "eV", "energy")
    mass = _species_mass(species)

    speed = _signed(_energy_to_speed, energy, mass)
    out = _like(energy, speed, "m/s")

    return out
