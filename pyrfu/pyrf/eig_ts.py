#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import logging

# 3rd party imports
import numpy as np
import xarray as xr
from xarray import DataArray

# Local imports
from pyrfu.pyrf.ts_vec_xyz import ts_vec_xyz

logger = logging.getLogger(__name__)


def eig_ts(inp: DataArray) -> tuple[DataArray, DataArray, DataArray, DataArray]:
    r"""Computes the eigenvalues and eigenvectors of a time series of
    symmetric 2nd order tensors.

    Parameters
    ----------
    inp : DataArray
        Time series of the input 2nd order tensor (e.g. a pressure or
        temperature tensor), shape (time, 3, 3).

    Returns
    -------
    eig_val : DataArray
        Time series of the eigenvalues, in decreasing order along ``idx``,
        shape (time, 3), in the units of the input.
    v_1 : DataArray
        Time series of the unit eigenvector of the largest eigenvalue, in the
        coordinate system of the input.
    v_2 : DataArray
        Time series of the unit eigenvector of the intermediate eigenvalue.
    v_3 : DataArray
        Time series of the unit eigenvector of the smallest eigenvalue.

    Raises
    ------
    TypeError
        If inp is not a xarray.DataArray.
    ValueError
        If inp is not a time series of a tensor.

    Notes
    -----
    A non-symmetric tensor is made symmetric, :math:`(T + T^T) / 2`, with a
    warning. The eigenvectors are orthonormal; the sign of each is arbitrary
    and can change from one time to the next. Times with a non-finite
    component give NaN.

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Time interval

    >>> tint = ["2015-10-30T05:15:20.000", "2015-10-30T05:16:20.000"]

    Load the ion pressure tensor

    >>> p_xyz_i = mms.get_data("Pi_gse_fpi_fast_l2", tint, 1)

    Principal pressures and axes

    >>> p_eig, v_1, v_2, v_3 = pyrf.eig_ts(p_xyz_i)

    """

    # Check input type
    if not isinstance(inp, xr.DataArray):
        raise TypeError("inp must be a xarray.DataArray")

    # Check that inp is a tensor
    if inp.ndim != 3 or inp.shape[1] != 3 or inp.shape[2] != 3:
        raise ValueError("inp must be a time series of a tensor")

    tensor = np.asarray(inp.data, dtype=np.float64)
    tensor_t = np.transpose(tensor, [0, 2, 1])

    # Make the tensor symmetric
    if not np.array_equal(tensor, tensor_t, equal_nan=True):
        logger.warning("Tensor not symmetric: made symmetric, (T + T^T) / 2")
        tensor = (tensor + tensor_t) / 2

    # Eigenvalues (increasing) and eigenvectors (columns) of the finite
    # tensors, NaN elsewhere
    finite = np.all(np.isfinite(tensor), axis=(1, 2))
    eig_val = np.full((len(tensor), 3), np.nan)
    eig_vec = np.full((len(tensor), 3, 3), np.nan)
    eig_val[finite], eig_vec[finite] = np.linalg.eigh(tensor[finite])

    # Decreasing order
    eig_val = eig_val[:, ::-1]
    eig_vec = eig_vec[:, :, ::-1]

    time = inp.time.data

    out_val = xr.DataArray(
        eig_val,
        coords=[time, np.arange(3)],
        dims=["time", "idx"],
        attrs={**inp.attrs, "TENSOR_ORDER": 0},
    )

    # The eigenvectors are dimensionless
    attrs = {k: v for k, v in inp.attrs.items() if k != "UNITS"}
    v_1 = ts_vec_xyz(time, eig_vec[:, :, 0], attrs)
    v_2 = ts_vec_xyz(time, eig_vec[:, :, 1], attrs)
    v_3 = ts_vec_xyz(time, eig_vec[:, :, 2], attrs)

    return out_val, v_1, v_2, v_3
