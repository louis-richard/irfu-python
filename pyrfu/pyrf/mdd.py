#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from collections.abc import Sequence

# 3rd party imports
import numpy as np
import xarray as xr
from xarray import DataArray, Dataset

# Local imports
from pyrfu._core.frames import _check_frames, _frame_attrs
from pyrfu._core.units import _attrs, _power, _units

from .c_4_grad import c_4_grad
from .eig_ts import eig_ts
from .ts_tensor_xyz import ts_tensor_xyz


def mdd(
    r_mms: Sequence[DataArray],
    b_mms: Sequence[DataArray],
    *,
    ref: Sequence[float] = (1.0, 0.0, 0.0),
) -> Dataset:
    r"""Minimum directional derivative (MDD) analysis of the magnetic field
    measured by four spacecraft: the dimensionality of the structure and its
    characteristic directions at each time [1]_.

    The eigenvalues of :math:`L = G G^T`, with :math:`G = \nabla \mathbf{B}`
    (``c_4_grad``), are the squared directional derivatives
    :math:`|\partial \mathbf{B} / \partial n|^2` of the field along their
    eigenvectors: the largest along :math:`\mathbf{n}_{max}`, the normal of
    a one-dimensional structure, the smallest along :math:`\mathbf{n}_{min}`,
    the invariant axis of a two-dimensional one.

    Parameters
    ----------
    r_mms : list of xarray.DataArray
        Time series of the positions of the four spacecraft.
    b_mms : list of xarray.DataArray
        Time series of the magnetic field at the four spacecraft.
    ref : array_like, Optional
        Reference direction, in the frame of the positions: each eigenvector
        is given the sign that makes its projection on ref positive or zero.
        Default is x (Shi et al. 2019 [3]_).

    Returns
    -------
    xarray.Dataset
        * eig_val : the eigenvalues lambda_max, lambda_mid and lambda_min
          (time, idx), in the units of the gradient squared ((nT/km)^2 for
          MMS).
        * n_max, n_mid, n_min : the unit eigenvectors (time, comp), in the
          coordinate system of the inputs.
        * dim : the dimensionality D1, D2 and D3 (time, idx) of Rezeau et al.
          (2018) [2]_, (lambda_max - lambda_mid) / lambda_max, (lambda_mid -
          lambda_min) / lambda_max and lambda_min / lambda_max, between 0 and
          1 and of sum 1: close to 1 for a one-, two- or three-dimensional
          structure, respectively; NaN where the gradient is zero.

    Raises
    ------
    ValueError
        If the inputs are in different coordinate systems
        (``COORDINATE_SYSTEM``).

    See Also
    --------
    pyrfu.pyrf.c_4_grad, pyrfu.pyrf.st_diff, pyrfu.pyrf.eig_ts

    Notes
    -----
    The gradient is estimated linearly over the tetrahedron (``c_4_grad``),
    so that the structure must be larger than the spacecraft separation. The
    sign of an eigenvector is arbitrary: the reference direction orders them
    for comparison over time (e.g. a model normal of the magnetopause, or
    the velocity of the structure, Shi et al. 2019). The eigenvalues are
    squared gradients, which exaggerate their contrast; their square roots
    are the directional derivatives themselves.

    References
    ----------
    .. [1] Shi, Q. Q., Shen, C., Pu, Z. Y., Dunlop, M. W., Zong, Q.-G.,
           Zhang, H., et al. (2005), Dimensional analysis of observed
           structures using multipoint magnetic field measurements:
           Application to Cluster, Geophys. Res. Lett., 32, L12105,
           doi:10.1029/2005GL022454.
    .. [2] Rezeau, L., Belmont, G., Manuzzo, R., Aunai, N., and Dargent, J.
           (2018), Analyzing the magnetopause internal structure: new
           possibilities offered by MMS tested in a case study, J. Geophys.
           Res. Space Physics, 123, 227-241, doi:10.1002/2017JA024526.
    .. [3] Shi, Q. Q., Tian, A. M., Bai, S. C., Hasegawa, H., Degeling, A. W.,
           Pu, Z. Y., et al. (2019), Dimensionality, coordinate system and
           reference frame for analysis of in-situ space plasma and field
           data, Space Sci. Rev., 215, 35, doi:10.1007/s11214-019-0601-2.

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Magnetopause crossing of 16 October 2015 (Rezeau et al. 2018)

    >>> tint = ["2015-10-16T13:05:30", "2015-10-16T13:06:30"]
    >>> tint_long = pyrf.extend_tint(tint, [-60, 60])
    >>> b_mms = [mms.get_data("b_gse_fgm_brst_l2", tint, i) for i in range(1, 5)]
    >>> r_mms = [mms.get_data("r_gse_mec_srvy_l2", tint_long, i) for i in range(1, 5)]
    >>> res = pyrf.mdd(r_mms, b_mms)

    """

    # L = G G^T, G_ij = d B_j / d x_i (c_4_grad gives d B_j / d x_i at
    # [time, j, i]), made exactly symmetric
    grad_b = c_4_grad(r_mms, b_mms)
    g_mat = np.transpose(grad_b.data, [0, 2, 1])
    l_mat = np.matmul(g_mat, np.transpose(g_mat, [0, 2, 1]))
    l_mat = (l_mat + np.transpose(l_mat, [0, 2, 1])) / 2

    time = grad_b.time.data
    units = _power(_units(grad_b), 2)
    l_ts = ts_tensor_xyz(time, l_mat, _attrs({}, units))
    eig_val, n_max, n_mid, n_min = eig_ts(l_ts)

    # Signs: projection on the reference direction positive or zero
    ref_vec = np.asarray(ref, dtype=np.float64)
    vectors = []

    for vec in [n_max, n_mid, n_min]:
        sign = np.where(vec.data @ ref_vec < 0, -1.0, 1.0)
        vectors.append(vec.data * sign[:, None])

    # Dimensionality (Rezeau et al. 2018)
    lam = eig_val.data

    with np.errstate(divide="ignore", invalid="ignore"):
        dim = (
            np.column_stack([lam[:, 0] - lam[:, 1], lam[:, 1] - lam[:, 2], lam[:, 2]])
            / lam[:, :1]
        )

    # The eigenvectors in the common coordinate system (checked by c_4_grad)
    attrs = _frame_attrs(_check_frames({"r_mms": r_mms, "b_mms": b_mms}))

    out = xr.Dataset(
        {
            "eig_val": (["time", "idx"], lam, _attrs({}, units)),
            "n_max": (["time", "comp"], vectors[0], {**attrs, "UNITS": ""}),
            "n_mid": (["time", "comp"], vectors[1], {**attrs, "UNITS": ""}),
            "n_min": (["time", "comp"], vectors[2], {**attrs, "UNITS": ""}),
            "dim": (["time", "idx"], dim, {"UNITS": ""}),
        },
        coords={"time": time, "idx": np.arange(3), "comp": ["x", "y", "z"]},
    )

    return out
