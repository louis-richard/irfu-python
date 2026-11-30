#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np

# Local imports
from pyrfu._core.units import _ratio, _units

from .avg_4sc import avg_4sc
from .c_4_grad import c_4_grad
from .gradient import gradient
from .ts_vec_xyz import ts_vec_xyz


def st_diff(r_mms, b_mms, lmn):
    r"""Computes velocity of the structure using spatio-temporal
    derivative method [13]_ [14]_ as

    .. math::

        V_k = - \frac{\partial_t \mathbf{B} \cdot \partial_k
        \mathbf{B}}{\left | \partial_k \mathbf{B} \right |^2},
        \quad \partial_k \mathbf{B} = (\mathbf{k} \cdot \nabla)
        \mathbf{B}, \quad \mathbf{k} = \mathbf{l}, \mathbf{m},
        \mathbf{n}

    with :math:`\partial_t \mathbf{B}` the time derivative of the field at
    the barycentre and :math:`\nabla \mathbf{B}` its gradient
    (``c_4_grad``). This is the solution of :math:`\partial_t \mathbf{B} +
    (\mathbf{V} \cdot \nabla) \mathbf{B} = 0` when the derivatives along
    l, m and n are orthogonal, i.e., in the frame of the minimum directional
    derivative (MDD) [13]_, and only along the directions with a significant
    gradient (the dimensions of the structure).

    Parameters
    ----------
    r_mms : list of xarray.DataArray
        Spacecraft positions.
    b_mms : list of xarray.DataArray
        Background magnetic field.
    lmn : ndarray
        Structure coordinates system: the l, m and n unit vectors as the
        columns, constant (3, 3) or at each time of the field (time, 3, 3),
        e.g., the MDD eigenvectors of ``pyrf.mdd`` at each time (Shi et al.
        2006), ``np.stack([res.n_min, res.n_mid, res.n_max], axis=-1)`` (n the
        normal).

    Returns
    -------
    v_str : xarray.DataArray
        Velocity of the structure along l, m and n (``COORDINATE_SYSTEM``
        "lmn"), in the unit of the positions per second (km/s for MMS).
        Meaningless (large or NaN) along a direction without gradient: it is
        meaningful along n_max for a one-dimensional structure, along n_max
        and n_mid for a two-dimensional one (``pyrf.mdd``).

    Raises
    ------
    ValueError
        If lmn is not (3, 3) or (time, 3, 3) on the times of the field.

    References
    ----------
    .. [13] Shi, Q. Q., Shen, C., Pu, Z. Y., Dunlop, M. W., Zong, Q. G.,
            Zhang, H., et al. (2005), Dimensional analysis of observed
            structures using multipoint magnetic field measurements:
            Application to Cluster. Geophysical Research Letters, 32,
            L12105. doi : https://doi.org/10.1029/2005GL022454.

    .. [14] Shi, Q. Q., Shen, C., Dunlop, M. W., Pu, Z. Y., Zong, Q. G.,
            Liu, Z. X., et al. (2006), Motion of observed structures
            calculated from multi‐point magnetic field measurements:
            Application to Cluster. Geophysical Research Letters, 33,
            L08109. doi : https://doi.org/10.1029/2005GL025073.
    """

    # Compute magnetic field at the center of mass of the tetrahedron
    b_xyz = avg_4sc(b_mms)

    # Gradient of the magnetic field
    grad_b = c_4_grad(r_mms, b_mms)

    # Time derivative of the magnetic field at the center of mass of the
    # tetrahedron
    db_dt = gradient(b_xyz)

    # The frame at each time (time, 3, 3), its vectors as the columns
    lmn = np.asarray(lmn, dtype=np.float64)

    if lmn.shape == (3, 3):
        lmn = np.broadcast_to(lmn, (len(db_dt), 3, 3))
    elif lmn.shape != (len(db_dt), 3, 3):
        raise ValueError("lmn must be (3, 3) or (time, 3, 3) on the times of B")

    # Derivatives of B along l, m and n, d B_j / d k at [time, j, k], and the
    # velocity along each
    k_grad_b = np.matmul(grad_b.data, lmn)
    v_str = np.sum(db_dt.data[:, :, None] * k_grad_b, axis=1)
    v_str /= np.linalg.norm(k_grad_b, axis=1) ** 2

    # To time series, in the LMN coordinates system
    v_str_xyz = ts_vec_xyz(b_xyz.time.data, -v_str, {"COORDINATE_SYSTEM": "lmn"})

    # In the units of the positions per s
    if _units(r_mms[0]) is not None:
        v_str_xyz.attrs["UNITS"] = _ratio(_units(r_mms[0]), "s")

    return v_str_xyz
