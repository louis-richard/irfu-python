#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Local imports
from pyrfu._core.kinematics import _speed_to_energy
from pyrfu._core.species import _species_mass
from pyrfu._core.units import _check_units

from .energy_to_speed import _like, _signed

__all__ = ["speed_to_energy"]


def speed_to_energy(speed, species: str = "electrons"):
    r"""Kinetic energy of particles of given speed, relativistic.

    .. math::

        E = (\gamma - 1) \frac{m c^2}{e}
          = \frac{\beta^2}{s (1 + s)} \frac{m c^2}{e}, \quad
        s = \sqrt{1 - \beta^2}, \quad \beta = \frac{|v|}{c}

    written without the cancellation of :math:`\gamma - 1` at low speed.
    The energy has the sign of the speed (the inverse of
    :func:`energy_to_speed`). It is infinite at :math:`|v| = c` and NaN
    above.

    Parameters
    ----------
    speed : float, array_like or xarray.DataArray
        Speed [m/s] (not km/s, the unit of the FPI bulk velocities).
    species : str, Optional
        Species, giving the mass: "electrons" (default), "ions" (protons),
        "alphas" (He2+), "helium+", "oxygen+" or "oxygen++".

    Returns
    -------
    numpy.ndarray or xarray.DataArray
        Kinetic energy [eV]; a DataArray with the coordinates and attributes
        of `speed` (UNITS "eV") if `speed` is one.

    Raises
    ------
    ValueError
        If the species is unknown.

    See Also
    --------
    pyrfu.pyrf.energy_to_speed

    Examples
    --------
    >>> from pyrfu import pyrf

    Energy of electrons at 10^4 km/s

    >>> e_e = pyrf.speed_to_energy(1e7)  # 284.5 eV

    """

    _check_units(speed, "m/s", "speed")
    mass = _species_mass(species)

    energy = _signed(_speed_to_energy, speed, mass)
    out = _like(speed, energy, "eV")

    return out
