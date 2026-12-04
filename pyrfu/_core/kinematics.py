#!/usr/bin/env python
# -*- coding: utf-8 -*-

r"""Relativistic conversions between kinetic energy and speed, shared by the
distribution routines of pyrfu.mms and by pyrf.energy_to_speed and
pyrf.speed_to_energy."""

# 3rd party imports
import numpy as np
from scipy import constants


def _energy_to_speed(energy, mass):
    r"""Relativistic speed (m/s) of particles of kinetic energy (eV)."""

    # beta^2 = 1 - 1 / gamma^2 without cancellation, gamma = 1 + eps
    eps = constants.elementary_charge * np.asarray(energy, dtype=np.float64)
    eps = eps / (mass * constants.c**2)
    return constants.c * np.sqrt(eps * (2.0 + eps)) / (1.0 + eps)


def _speed_to_energy(speed, mass):
    r"""Kinetic energy (eV) of particles of relativistic speed (m/s)."""

    # gamma - 1 = beta^2 / (s (1 + s)), s = sqrt(1 - beta^2), without
    # cancellation
    beta2 = (np.asarray(speed) / constants.c) ** 2
    root = np.sqrt(1.0 - beta2)
    gamma_1 = beta2 / (root * (1.0 + root))
    return gamma_1 * mass * constants.c**2 / constants.elementary_charge
