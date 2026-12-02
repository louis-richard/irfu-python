#!/usr/bin/env python
# -*- coding: utf-8 -*-

r"""Masses and charges of the particle species, by name: shared by the
distribution routines of pyrfu.mms and the plasma routines of pyrfu.pyrf."""

# 3rd party imports
from scipy import constants

# Masses of the 4He and 16O atoms (u, AME2020)
_HE_ATOM = 4.00260325413 * constants.atomic_mass
_O_ATOM = 15.99491461957 * constants.atomic_mass


def _ion_mass(atom, charge):
    r"""Mass (kg) of the ion of charge `charge` of an atom of mass `atom`
    (kg)."""

    return atom - charge * constants.electron_mass


# Masses (kg); the alphas (helium) are He2+ ions. Oxygen (EIS) is O+ (that of
# O2+ is 0.003 % lower), and the HPCA species are named as get_hpca_dist. "i"
# and "e" are the species of the FEEPS data (get_feeps_alleyes, feeps_omni).
_MASSES = {
    **dict.fromkeys(
        ["ions", "ion", "i", "protons", "proton", "hydrogen+"], constants.proton_mass
    ),
    **dict.fromkeys(
        ["alphas", "alpha", "helium", "helium++"],
        constants.physical_constants["alpha particle mass"][0],
    ),
    "helium+": _ion_mass(_HE_ATOM, 1),
    **dict.fromkeys(["oxygen", "oxygen+"], _ion_mass(_O_ATOM, 1)),
    "oxygen++": _ion_mass(_O_ATOM, 2),
    **dict.fromkeys(["electrons", "electron", "e"], constants.electron_mass),
}

# Masses in proton masses (those of the FPI products and of the PSD unit
# conversions): 1 for the ions, 3.9726 for the alphas, 15.879 for O+
_MASS_RATIOS = {name: mass / constants.proton_mass for name, mass in _MASSES.items()}

# Charges in elementary charges
_CHARGES = {
    **dict.fromkeys(_MASSES, 1.0),
    **dict.fromkeys(["alphas", "alpha", "helium", "helium++", "oxygen++"], 2.0),
    **dict.fromkeys(["electrons", "electron", "e"], -1.0),
}


def _is_electron(species):
    r"""True for the names of the electrons."""

    return str(species).lower() in ["electrons", "electron", "e"]


def _check_species(species):
    r"""Lower-case name of a species of the table, ValueError otherwise."""

    name = str(species).lower()

    if name not in _MASSES:
        raise ValueError(f"Invalid species {species!r}, not one of {list(_MASSES)}")

    return name


def _species_mass(species):
    r"""Mass (kg) of the species."""

    return _MASSES[_check_species(species)]


def _species_charge(species):
    r"""Charge of the species in elementary charges (signed)."""

    return _CHARGES[_check_species(species)]
