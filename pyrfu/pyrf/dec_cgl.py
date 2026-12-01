#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np
import xarray as xr
from xarray import DataArray

# Local imports
from pyrfu._core.frames import _check_frames, _frame_attrs
from pyrfu._core.units import _attrs, _units
from pyrfu.pyrf.resample import resample
from pyrfu.pyrf.ts_scalar import ts_scalar
from pyrfu.pyrf.ts_tensor_xyz import ts_tensor_xyz


def dec_cgl(
    p_xyz: DataArray, b_xyz: DataArray
) -> tuple[DataArray, DataArray, DataArray]:
    r"""Decomposes a pressure tensor into its gyrotropic (Chew-Goldberger-Low)
    and agyrotropic parts [1]_ [2]_

    .. math::

        \mathbf{P} = p_\perp \mathbf{I} + (p_\parallel - p_\perp)
        \mathbf{b} \mathbf{b} + \mathbf{\Pi},

    with :math:`\mathbf{b} = \mathbf{B} / |\mathbf{B}|`,
    :math:`p_\parallel = \mathbf{b} \cdot \mathbf{P} \cdot \mathbf{b}` and
    :math:`p_\perp = (\mathrm{Tr} \mathbf{P} - p_\parallel) / 2`.

    Parameters
    ----------
    p_xyz : xarray.DataArray
        Time series of the pressure tensor (time, 3, 3), e.g. in nPa.
    b_xyz : xarray.DataArray
        Time series of the magnetic field in the coordinates of p_xyz,
        resampled to the times of p_xyz.

    Returns
    -------
    p_para : xarray.DataArray
        Time series of the parallel pressure, in the units of p_xyz.
    p_perp : xarray.DataArray
        Time series of the perpendicular pressure, in the units of p_xyz.
    p_agyro : xarray.DataArray
        Time series of the agyrotropic pressure tensor, in the coordinate
        system of the inputs and the units of p_xyz: traceless, with
        :math:`\mathbf{b} \cdot \mathbf{\Pi} \cdot \mathbf{b} = 0`.

    Raises
    ------
    TypeError
        If p_xyz or b_xyz is not a xarray.DataArray.
    ValueError
        If p_xyz is not a time series of a tensor, or if p_xyz and b_xyz are
        in different coordinate systems (``COORDINATE_SYSTEM``).

    See Also
    --------
    pyrfu.pyrf.dec_par_perp, pyrfu.pyrf.calc_agyro

    Notes
    -----
    The decomposition is done in the frame of the pressure tensor, without
    rotating it. The agyrotropic part is zero for a gyrotropic distribution;
    its divergence gives the agyrotropic drift of the species (Juno et al.
    2021).

    References
    ----------
    .. [1] Chew, G. F., Goldberger, M. L., and Low, F. E. (1956), The
           Boltzmann equation and the one-fluid hydromagnetic equations in the
           absence of particle collisions, Proc. R. Soc. Lond. A, 236,
           112-118, doi:10.1098/rspa.1956.0116.
    .. [2] Juno, J., Howes, G. G., TenBarge, J. M., Wilson III, L. B.,
           Spitkovsky, A., Caprioli, D., et al. (2021), A field-particle
           correlation analysis of a perpendicular magnetized collisionless
           shock, J. Plasma Phys., 87, 905870316,
           doi:10.1017/S0022377821000623.

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    >>> tint = ["2015-10-16T13:05:30", "2015-10-16T13:06:30"]
    >>> p_xyz_i = mms.get_data("pi_gse_fpi_brst_l2", tint, 1)
    >>> b_xyz = mms.get_data("b_gse_fgm_brst_l2", tint, 1)
    >>> p_para, p_perp, p_agyro = pyrf.dec_cgl(p_xyz_i, b_xyz)

    """

    if not isinstance(p_xyz, xr.DataArray) or not isinstance(b_xyz, xr.DataArray):
        raise TypeError("p_xyz and b_xyz must be xarray.DataArray")

    if p_xyz.ndim != 3 or p_xyz.shape[1:] != (3, 3):
        raise ValueError("p_xyz must be a time series of a tensor")

    # The common coordinate system of the inputs (checked)
    frame = _check_frames({"p_xyz": p_xyz, "b_xyz": b_xyz})

    # Unit vector of the magnetic field at the times of the pressure
    b_data = resample(b_xyz, p_xyz).data[:, :3]
    b_hat = b_data / np.linalg.norm(b_data, axis=1, keepdims=True)

    # Parallel and perpendicular pressures
    pres = np.asarray(p_xyz.data, dtype=np.float64)
    p_para = np.einsum("ti,tij,tj->t", b_hat, pres, b_hat)
    p_perp = (np.trace(pres, axis1=1, axis2=2) - p_para) / 2

    # Agyrotropic part, the pressure minus its gyrotropic (CGL) part
    p_cgl = p_perp[:, None, None] * np.eye(3)
    p_cgl += (p_para - p_perp)[:, None, None] * np.einsum("ti,tj->tij", b_hat, b_hat)

    time = p_xyz.time.data
    units = _attrs({}, _units(p_xyz))
    p_para_ts = ts_scalar(time, p_para, units)
    p_perp_ts = ts_scalar(time, p_perp, units)
    attrs = {**p_xyz.attrs, **_frame_attrs(frame)}
    p_agyro = ts_tensor_xyz(time, pres - p_cgl, attrs)

    return p_para_ts, p_perp_ts, p_agyro
