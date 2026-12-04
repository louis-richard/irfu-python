#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np

# Local imports
from pyrfu._core.frames import _check_frames
from pyrfu._core.units import _check_same_units

from .dot import dot
from .norm import norm
from .resample import resample


def pvi_4sc(b_mms):
    r"""Compute the Partial Variance of Increments (PVI) using the
    definition in [1]_ as

    .. math::

            PVI_{ij}(t) = \sqrt{\frac{|\Delta B_{ij}(t)|^2}
            {\langle|\Delta B_{ij}|^2\rangle}}

    where :math:`\Delta B_{ij}(t) = B_i(t) - B_j(t)` is the magnetic field
    increments, the average :math:`\langle . \rangle` is taken over the
    whole interval, and :math:`i`, :math:`j` = 1,2,3,4 is the MMS spacecraft
    number.

    In addition, computes, the rotation of the magnetic field between
    two spacecraft, i.e., magnetic field shear angle, as :

    .. math::

        \alpha_{ij}(t) = cos^{-1} \frac{B_i(t) . B_j(t)}{|B_i(t)| |B_j(t)|}


    Parameters
    ----------
    b_mms : list of xarray.DataArray
        List of the time series of the background magnetic field for
        the 4 spacecraft.

    Returns
    -------
    pvi_ij : list of xarray.DataArray
        Time series of the Partial Variance of Increments for the 6
        pairs of spacecraft (12, 13, 14, 23, 24, 34).
    alpha_ij : list of xarray.DataArray
        Time series of the magnetic field shear angle, in radians, for the
        6 pairs of spacecraft.

    Raises
    ------
    ValueError
        If the fields of the spacecraft are in different coordinate systems
        (``COORDINATE_SYSTEM``) or units (``UNITS``).

    References
    ----------
    .. [1] Chasapis, A., Retinó, A., Sahraoui, F., Vaivads, A.,
            Khotyaintsev, Yu. V., Sundkvist, D., et al. (2015)
            Thin current sheets and associated electron heating in
            turbulent space plasma. Astrophys. J. Lett. 804:L1.
            doi: https://doi.org/10.1088/2041-8205/804/1/L1


    """

    # The fields of the spacecraft in one coordinate system (checked)
    _check_frames({"b_mms": b_mms})
    _check_same_units(b_mms, "fields")

    b_mms = [resample(b_xyz, b_mms[0]) for b_xyz in b_mms]

    i_indices = [0, 0, 0, 1, 1, 2]
    j_indices = [1, 2, 3, 2, 3, 3]

    # Compute normalized partial variance of increments
    def normalized_increment(b_i, b_j):
        return np.sqrt(norm(b_i - b_j) ** 2 / np.mean(norm(b_i - b_j) ** 2))

    pvi_ij = [
        normalized_increment(b_mms[i], b_mms[j]) for i, j in zip(i_indices, j_indices)
    ]

    # Compute magnetic field shear angle
    def shear_angle(b_i, b_j):
        # Clip to [-1, 1]: rounding can give cosines just above 1 (arccos NaN)
        cos_ij = dot(b_i, b_j) / (norm(b_i) * norm(b_j))
        return np.arccos(cos_ij.clip(-1.0, 1.0))

    theta_ij = []
    for i, j in zip(i_indices, j_indices):
        theta_ij.append(shear_angle(b_mms[i], b_mms[j]))

    # PVI dimensionless, shear angles in rad
    for pvi_, theta_ in zip(pvi_ij, theta_ij):
        pvi_.attrs["UNITS"], theta_.attrs["UNITS"] = "", "rad"

    return pvi_ij, theta_ij
