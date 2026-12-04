#!/usr/bin/env python

# 3rd party imports
import numpy as np
import xarray as xr
from xarray import DataArray

# Local imports
from pyrfu._core.frames import _check_frame_is
from pyrfu.pyrf.ts_scalar import ts_scalar


def calc_agyro(p_xyz: DataArray) -> DataArray:
    r"""Compute agyrotropy coefficient as

    .. math::

        \frac{A\Phi}{2} = \frac{|P_{\perp 1} - P_{\perp 2}|}{P_{\perp 1}
        + P_{\perp 2}} = \frac{\sqrt{(P_{22} - P_{33})^2 + 4 P_{23}^2}}
        {P_{22} + P_{33}}

    where :math:`P_{\perp 1}` and :math:`P_{\perp 2}` are the eigenvalues of
    the perpendicular block of the pressure tensor in field-aligned
    coordinates, its diagonal terms with :math:`P_{23} = 0` ("qq" of
    :func:`pyrfu.mms.rotate_tensor`). It does not depend on the choice of the
    perpendicular axes. It is half the :math:`A\Phi` of [1]_.

    Parameters
    ----------
    p_xyz : DataArray
        Time series of the pressure tensor in field-aligned coordinates, the
        parallel direction first (e.g., mms.rotate_tensor(p, "fac", b)), any
        perpendicular axes.

    Returns
    -------
    DataArray
        Time series of the agyrotropy coefficient of the specie.

    Raises
    ------
    TypeError
        If input is not a xarray.DataArray.
    ValueError
        If input is not a time series of a tensor (n_time, 3, 3), or if its
        ``COORDINATE_SYSTEM`` is not field-aligned (FAC).

    References
    ----------
    .. [1] Scudder, J., and W. Daughton (2008), "Illuminating" electron
           diffusion regions of collisionless magnetic reconnection using
           electron agyrotropy, J. Geophys. Res., 113, A06222,
           doi: https://doi.org/10.1029/2008JA013035.

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Time interval

    >>> tint = ["2019-09-14T07:54:00.000","2019-09-14T08:11:00.000"]

    Spacecraft index

    >>> ic = 1

    Load magnetic field and electron pressure tensor

    >>> b_xyz = mms.get_data("b_gse_fgm_srvy_l2", tint, 1)
    >>> p_xyz_e = mms.get_data("pe_gse_fpi_fast_l2", tint, 1)

    Rotate electron pressure tensor to field aligned coordinates

    >>> p_fac_e_qq = mms.rotate_tensor(p_xyz_e, "fac", b_xyz, "qq")

    Compute agyrotropy coefficient

    >>> agyro_e = pyrf.calc_agyro(p_fac_e_qq)

    """

    # Check input type
    if not isinstance(p_xyz, xr.DataArray):
        raise TypeError("p_xyz must be a xarray.DataArray")

    # Check input shape
    if p_xyz.data.ndim != 3 or p_xyz.shape[1] != 3 or p_xyz.shape[2] != 3:
        raise ValueError("p_xyz must be a time series of a tensor")

    # Field-aligned coordinates, the parallel direction first
    _check_frame_is(p_xyz, ["fac"], "p_xyz")

    # Difference of the eigenvalues of the perpendicular block over their sum
    p_22 = p_xyz.data[:, 1, 1]
    p_33 = p_xyz.data[:, 2, 2]
    p_23 = p_xyz.data[:, 1, 2]
    agyrotropy = np.sqrt((p_22 - p_33) ** 2 + 4 * p_23**2) / (p_22 + p_33)

    # Dimensionless (no UNITS)
    agyrotropy = ts_scalar(p_xyz.time.data, agyrotropy, {"UNITS": ""})

    return agyrotropy
