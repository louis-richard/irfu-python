#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from typing import Literal

# 3rd party imports
import numpy as np
import xarray as xr

# Local imports
from pyrfu.mms._internal.vdf_bins import _mass
from pyrfu.mms.psd_moments_err import (
    _PAIRS,
    _check_error_skymap,
    _derived_moments,
    _moments_cov,
    _resolve,
)
from pyrfu.pyrf.normalize import normalize
from pyrfu.pyrf.resample import resample
from pyrfu.pyrf.ts_scalar import ts_scalar


def _anisotropy_grad(p_pairs, b_hat):
    r"""Anisotropy :math:`A = P_\perp / P_\parallel` (time) and its gradient
    (time, 6) with respect to the six pressure components of _PAIRS:

    .. math::

        P_\parallel = \hat{b}^T P \hat{b}, \qquad
        P_\perp = (\mathrm{tr}\,P - P_\parallel) / 2, \qquad
        \frac{\partial A}{\partial P_{ij}} = \frac{\delta_{ij}}{2 P_\parallel}
        - c_{ij} \hat{b}_i \hat{b}_j \frac{\mathrm{tr}\,P}{2 P_\parallel^2},

    with :math:`c_{ij}` 1 on the diagonal and 2 off it (each off-diagonal
    component stands for two elements of the symmetric tensor).
    """

    diagonal = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    multiplicity = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])

    # c_ij b_i b_j for the six components, (time, 6)
    b_b = np.stack([b_hat[:, i] * b_hat[:, j] for i, j in _PAIRS], axis=1)
    b_b *= multiplicity

    p_par = np.sum(b_b * p_pairs, axis=1)
    trace = np.sum(p_pairs[:, :3], axis=1)
    anisotropy = (trace - p_par) / (2 * p_par)

    grad = diagonal / (2 * p_par[:, np.newaxis])
    grad -= b_b * (trace / (2 * p_par**2))[:, np.newaxis]

    return anisotropy, grad


def psd_anisotropy(
    vdf,
    vdf_err,
    sc_pot,
    b_xyz,
    *,
    energy_range=None,
    en_channels=None,
    no_sc_pot: bool = False,
    partial_moments=None,
    inner_electron: Literal["on", "off"] = "off",
    angle_integration: Literal["midpoint", "exact"] | None = None,
):
    r"""Computes the temperature anisotropy T_perp / T_par of a skymap and
    its counting-statistics error.

    Parameters
    ----------
    vdf : xarray.Dataset
        3D skymap velocity distribution, as for `psd_moments` (e.g. the FPI
        ``dist`` skymap).
    vdf_err : xarray.Dataset
        Skymap of the 1-sigma error of the phase-space density, with the same
        bins and units as `vdf` (e.g. the FPI ``disterr`` skymap).
    sc_pot : xarray.DataArray
        Time series of the spacecraft potential (V), as for `psd_moments`.
    b_xyz : xarray.DataArray
        Time series of the magnetic field in the coordinate system of `vdf`
        (e.g. DMPA for FPI), resampled to the times of `vdf`. Only its
        direction is used.

    Returns
    -------
    t_aniso : xarray.DataArray
        Time series of the temperature anisotropy T_perp / T_par
        (dimensionless).
    t_aniso_err : xarray.DataArray
        Time series of its counting-statistics error (dimensionless).

    Raises
    ------
    TypeError
        If `vdf` or `vdf_err` is not a xarray.Dataset, or `b_xyz` is not a
        xarray.DataArray.
    ValueError
        If `vdf_err` does not have the times, the shape or the units of `vdf`,
        or for the options that `psd_moments` refuses.

    Other Parameters
    ----------------
    energy_range, en_channels, no_sc_pot, partial_moments
        The options of `psd_moments`, with the same meaning and defaults.
    inner_electron : {"on", "off"}, Optional
        As `psd_moments`. Default is "off".
    angle_integration : {"midpoint", "exact"}, Optional
        As `psd_moments`. Default is the ``angle_integration`` attribute of
        `vdf` if any, else "midpoint".

    Notes
    -----
    The pressure tensor P is that of `psd_moments` with the same options, in
    the frame of the bulk velocity. With b the unit vector of the magnetic
    field, P_par = b.P.b and P_perp = (tr P - P_par) / 2, the mean of the two
    perpendicular pressures (the agyrotropy is left out), and

    .. math::

        \frac{T_\perp}{T_\parallel} = \frac{P_\perp}{P_\parallel}
        = \frac{\mathrm{tr}\,P - P_\parallel}{2 P_\parallel},

    the density cancelling. The anisotropy is even in b and in the
    velocities, so that neither the sign of B nor the look directions of the
    skymap change it. It is NaN at the times without moments (see
    `psd_moments`) or without B.

    The error is that of `psd_moments_err` (analytic method, [1]_)
    propagated to the anisotropy: the gradient of T_perp / T_par with
    respect to the six pressure components times their covariance,
    linearised. It is the error of the counting statistics only, with the
    limits of `psd_moments_err`: no uncertainty of the calibration, of the
    spacecraft potential, of the background or of the direction of B, and
    the variance of each bin from its observed counts. On FPI burst
    distributions:

    * in the tenuous plasma sheet (FPI-DIS, about 500 counts per
      distribution, MMS3, 2017-07-11 22:34, relative error about 7 %), the
      errors are 1.06 times (median; 0.96 to 1.12 from the 10th to the 90th
      percentile) the spread of the anisotropy of 300 Poisson draws of the
      counts of each distribution through `psd_moments`, with all the
      channels or from ``partidxi``: unlike those of the temperature, the
      linearised errors of the anisotropy hold with few counts, the density
      cancelling in the ratio;
    * they are lower bounds of the scatter of the measured anisotropy:
      between consecutive distributions of the same energy table in a steady
      tenuous plasma sheet (MMS3, 2017-07-11 22:30:00 to 22:31:10), the
      anisotropy scatters 1.3 to 1.4 times its error for the ions (relative
      error 7 %) and 1.5 to 1.6 times for the electrons (3 %), as the
      moments (see `psd_moments_err`);
    * the anisotropy is within 1 % of that of the FPI moments
      (``tperpi_fpi_brst_l2`` / ``tparai_fpi_brst_l2``, with
      ``en_channels=partidxi`` for the ions and ``inner_electron="on"`` for
      the electrons) in the median, in the magnetosheath (MMS1, 2015-10-16
      13:06) and in the plasma sheet.

    The anisotropy is that of all the particles of the channels used,
    including the background: in the tenuous plasma sheet, the FPI-DIS
    channels below ``partidxi`` hold mostly background counts (see
    `psd_moments`), so that ``en_channels=partidxi`` is the choice for the
    ions there.

    B is resampled to the times of `vdf` by `resample` (averaged over each
    distribution when B is sampled more than twice as fast), as for the
    pitch angles of `psd_moments`.

    See Also
    --------
    pyrfu.mms.psd_moments : the moments.
    pyrfu.mms.psd_moments_err : their errors.
    pyrfu.mms.rotate_tensor : the pressure tensor in field-aligned
        coordinates.

    References
    ----------
    .. [1]  Gershman, D. J., Dorelli, J. C., F.-Viñas, A., and Pollock,
            C. J. (2015), The calculation of moment uncertainties from
            velocity distribution functions with random errors, J. Geophys.
            Res. Space Physics, 120, 6633–6645,
            doi: https://doi.org/10.1002/2014JA020775

    Examples
    --------
    >>> from pyrfu import mms

    Define time interval

    >>> tint_brst = ["2015-10-16T13:06:00.000", "2015-10-16T13:07:00.000"]

    Load the magnetic field, the spacecraft potential, the ion distribution,
    its error and the first energy channel of the FPI moments

    >>> b_dmpa = mms.get_data("b_dmpa_fgm_brst_l2", tint_brst, 1)
    >>> scpot = mms.get_data("V_edp_brst_l2", tint_brst, 1)
    >>> vdf_i = mms.get_data("pdi_fpi_brst_l2", tint_brst, 1)
    >>> vdf_i_err = mms.get_data("pderri_fpi_brst_l2", tint_brst, 1)
    >>> partidxi = mms.get_data("partidxi_fpi_brst_l2", tint_brst, 1)

    Compute the ion temperature anisotropy and its error

    >>> options = dict(en_channels=partidxi)
    >>> t_aniso_i, t_aniso_i_err = mms.psd_anisotropy(
    ...     vdf_i, vdf_i_err, scpot, b_dmpa, **options
    ... )

    """

    _check_error_skymap(vdf, vdf_err)

    if not isinstance(b_xyz, xr.DataArray):
        raise TypeError("b_xyz must be a xarray.DataArray")

    sc_pot, selection = _resolve(
        vdf,
        sc_pot,
        no_sc_pot,
        energy_range=energy_range,
        en_channels=en_channels,
        partial_moments=partial_moments,
        inner_electron=inner_electron,
        angle_integration=angle_integration,
    )

    # Raw moments and covariance of the derived moments (SI units), NaN at
    # the times without moments
    moments, cov = _moments_cov(vdf, vdf_err, sc_pot, selection)

    # Without particles (n = 0) the pressure is NaN (0 / 0, as psd_moments)
    with np.errstate(divide="ignore", invalid="ignore"):
        derived, _ = _derived_moments(moments, _mass(vdf))

    # The six pressure components (Pa) and their covariance (Pa^2)
    p_pairs = derived[:, 4:10]
    p_cov = cov[:, 4:10, 4:10]

    # Unit vector of B at the times of vdf (NaN without B)
    b_hat = normalize(resample(b_xyz, vdf.time)).data

    with np.errstate(divide="ignore", invalid="ignore"):
        t_aniso, grad = _anisotropy_grad(p_pairs, b_hat)

    # Linearised variance g^T Cov g (Cov is a sum over the bins of products
    # of weights, so that g^T Cov g is non-negative up to rounding; NaN
    # propagates)
    t_aniso_var = np.einsum("ti,tij,tj->t", grad, p_cov, grad)
    t_aniso_err = np.sqrt(np.maximum(t_aniso_var, 0.0))

    time = vdf.time.data
    out = (
        ts_scalar(time, t_aniso, {"UNITS": ""}),
        ts_scalar(time, t_aniso_err, {"UNITS": ""}),
    )

    return out
