#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

# 3rd party imports
import numpy as np
import xarray as xr
from scipy import constants

# Local imports
from pyrfu._core.units import _check_units
from pyrfu.mms._internal.vdf_bins import _charge, _charge_sign, _mass
from pyrfu.mms.psd_moments import (
    _angular_kernels,
    _angular_widths,
    _bin_selection,
    _channel_weights,
    _no_moments,
    _psd_si,
)
from pyrfu.pyrf.resample import resample
from pyrfu.pyrf.ts_scalar import ts_scalar
from pyrfu.pyrf.ts_tensor_xyz import ts_tensor_xyz
from pyrfu.pyrf.ts_vec_xyz import ts_vec_xyz

logger = logging.getLogger(__name__)

# The 13 raw moments, in this order: density (n), particle flux (nVx, nVy,
# nVz), momentum flux (Pxx, Pyy, Pzz, Pxy, Pxz, Pyz) and energy flux (Qx, Qy,
# Qz). Each one is the sum over the bins of the phase-space density times an
# angular kernel (index in the output of _angular_kernels) times an energy
# weight (index in the output of _channel_weights).
_KERNEL = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3])
_WEIGHT = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3])


def _bin_weights(energy, angular, i_t):
    # Weights of the 13 raw moments in each bin at the time i_t, (13, energy
    # x phi x theta): the energy weight times the angular kernel of each
    # moment.
    weights = (
        energy[i_t, _WEIGHT][:, :, np.newaxis, np.newaxis]
        * angular[i_t, _KERNEL][:, np.newaxis, :, :]
    )

    return weights.reshape(13, -1)


def _prepare(vdf, vdf_err, sc_pot, selection):
    # The phase-space density and its error in s^3/m^6, (time, energy, phi,
    # theta), 0 for NaN, the times without moments, and the angular kernels
    # and energy weights of the raw moments in SI units (see _bin_weights),
    # with the options of psd_moments in selection (see _resolve).
    p_mass = _mass(vdf)

    # _psd_si is linear in the data, so that the error is converted as the
    # phase-space density.
    psd = _psd_si(vdf)
    psd_err = _psd_si(vdf_err)

    # The bins of partial_moments (the others count as without particles)
    if selection.bins is not None:
        psd = psd * selection.bins
        psd_err = psd_err * selection.bins

    # A NaN error of a measured bin would be propagated as a zero variance
    n_missing = int(np.sum(np.isnan(psd_err) & ~np.isnan(psd)))

    if n_missing:
        logger.warning(
            "%d bins have a NaN error and a finite phase-space density: "
            "their variance is taken as zero",
            n_missing,
        )

    # Times without data in the channels used, or without B for a
    # pitch-angle range: NaN moments and errors, not 0 (as psd_moments)
    no_data = _no_moments(psd, selection.channels, selection.no_b)
    psd[np.isnan(psd)] = 0.0
    psd_err[np.isnan(psd_err)] = 0.0

    # The angular kernels and energy weights of psd_moments, the latter with
    # the particle mass of the momentum and energy fluxes (SI units)
    angular = _angular_kernels(vdf, _angular_widths(vdf), selection)
    energy = _channel_weights(vdf, sc_pot, selection, p_mass)
    energy *= np.array([1.0, 1.0, p_mass, p_mass / 2])[:, np.newaxis]

    return psd, psd_err, no_data, angular, energy


def _moments_cov(vdf, vdf_err, sc_pot, selection):
    r"""Raw moments (time, 13) and covariance matrix (time, 19, 19) of the
    derived moments in SI units, for independent bins:

    .. math::

        M_a = \sum_s w^a_s f_s, \qquad
        \mathrm{Cov}(D_i, D_j) = \sum_s W^i_s W^j_s \sigma_{f, s}^2, \qquad
        W^i_s = \sum_a J_{ia} w^a_s,

    where :math:`s` runs over the (energy, phi, theta) bins, :math:`w^a_s` is
    the angular weight times the energy weight of the raw moment :math:`a`
    (with the options of `psd_moments` in `selection`, see `_resolve`),
    :math:`f_s` the phase-space density, :math:`\sigma_{f, s}` its error
    and :math:`J` the Jacobian of the derived moments :math:`D` with respect
    to the raw moments. :math:`W^i_s` are the weights of the linearised
    derived moments, so that the covariance is summed bin by bin: it is
    :math:`J \Sigma J^T` with :math:`\Sigma` the covariance of the raw
    moments, but without its cancellation of large terms (for a cold beam,
    :math:`J \Sigma J^T` can give negative variances).
    """

    p_mass = _mass(vdf)
    psd, psd_err, no_data, angular, energy = _prepare(vdf, vdf_err, sc_pot, selection)
    psd_var = psd_err**2

    n_t = psd.shape[0]
    moments = np.zeros((n_t, 13))

    # (numpy 2.0 to 2.2 with Apple Accelerate raises spurious floating-point
    # warnings in matmul products of finite arrays, as in psd_moments)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for i_t in range(n_t):
            moments[i_t] = _bin_weights(energy, angular, i_t) @ psd[i_t].ravel()

    # Without particles (n = 0) the errors of the derived moments are NaN
    # (0 / 0, silently, as the moments of psd_moments)
    with np.errstate(divide="ignore", invalid="ignore"):
        _, jacobian = _derived_moments(moments, p_mass)

    covariance = np.zeros((n_t, 19, 19))

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for i_t in range(n_t):
            # Weights of the 19 linearised derived moments in each bin
            weights = jacobian[i_t] @ _bin_weights(energy, angular, i_t)
            covariance[i_t] = (weights * psd_var[i_t].ravel()) @ weights.T

    moments[no_data] = np.nan
    covariance[no_data] = np.nan

    return moments, covariance


def _monte_carlo_cov(vdf, vdf_err, sc_pot, selection, n_mc, rng):
    r"""Covariance matrix (time, 19, 19) of the derived moments in SI units,
    over n_mc draws of the distribution: in each bin, the phase-space density
    of one count :math:`c = \sigma_f^2 / f` times a Poisson draw of the
    counts :math:`N = (f / \sigma_f)^2` (mean :math:`f`, variance
    :math:`\sigma_f^2`), the bins independent. The moments of each draw are
    those of psd_moments (the weights and derived moments of _moments_cov,
    without linearisation).
    """

    p_mass = _mass(vdf)
    psd, psd_err, no_data, angular, energy = _prepare(vdf, vdf_err, sc_pot, selection)

    # The bins drawn; those with an error and a zero phase-space density
    # (e.g. set to zero by a background removal) have no counts to draw
    drawn = (psd != 0.0) & (psd_err > 0.0)
    n_empty = int(np.sum((psd == 0.0) & (psd_err > 0.0)))

    if n_empty:
        logger.warning(
            "%d bins have an error and a zero phase-space density: the Monte "
            "Carlo takes them without counts (zero variance)",
            n_empty,
        )

    def covariance_at(i_t, rng_t):
        weights = _bin_weights(energy, angular, i_t)
        psd_t = psd[i_t].ravel()
        psd_err_t = psd_err[i_t].ravel()
        mask = drawn[i_t].ravel()

        # Counts and phase-space density of one count of the bins drawn
        counts = (psd_t[mask] / psd_err_t[mask]) ** 2
        one_count = psd_err_t[mask] ** 2 / psd_t[mask]

        # Raw moments of the draws (n_mc, 13), the bins not drawn fixed, by
        # blocks of draws of about 2^20 counts
        moments = np.tile(weights[:, ~mask] @ psd_t[~mask], (n_mc, 1))
        n_block = max(1, 2**20 // max(1, len(counts)))

        for i_0 in range(0, n_mc, n_block):
            size = (min(n_block, n_mc - i_0), len(counts))
            draws = one_count * rng_t.poisson(counts, size=size)
            moments[i_0 : i_0 + size[0]] += draws @ weights[:, mask].T

        # A draw without particles (n = 0) has NaN velocity, pressure,
        # temperature and heat flux (0 / 0, as psd_moments), and so have
        # their covariances. (The floating-point state is per thread.)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            derived, _ = _derived_moments(moments, p_mass)
            return np.cov(derived, rowvar=False)

    # One generator per time, so that the draws do not depend on the threads
    # (numpy's Poisson draws release the GIL)
    times = np.flatnonzero(~no_data)
    covariance = np.full((psd.shape[0], 19, 19), np.nan)

    with ThreadPoolExecutor() as executor:
        covariance[times] = list(
            executor.map(covariance_at, times, rng.spawn(len(times)))
        )

    return covariance


def _resolve(vdf, sc_pot, no_sc_pot=False, **options):
    # The potential energy removed from the energies of the channels (zero
    # with no_sc_pot) and the bins of the moments with the other options of
    # psd_moments (_bin_selection)
    sc_pot = _sc_pot_energy(vdf, sc_pot)

    if no_sc_pot:
        sc_pot = np.zeros_like(sc_pot)

    return sc_pot, _bin_selection(vdf, **options)


def _check_error_skymap(vdf, vdf_err):
    # Raises if vdf and vdf_err are not skymaps (xarray.Dataset) with the
    # same times, shape and units.
    for inp, label in [(vdf, "vdf"), (vdf_err, "vdf_err")]:
        if not isinstance(inp, xr.Dataset):
            raise TypeError(f"{label} must be a xarray.Dataset")

    if vdf_err.data.shape != vdf.data.shape:
        raise ValueError(
            f"vdf_err must have the shape of vdf {vdf.data.shape}, "
            f"not {vdf_err.data.shape}"
        )

    if not np.array_equal(vdf_err.time.data, vdf.time.data):
        raise ValueError("vdf_err must have the times of vdf")

    units_vdf, units_err = (inp.data.attrs.get("UNITS") for inp in [vdf, vdf_err])

    if units_vdf != units_err:
        raise ValueError(f"vdf_err must have the units of vdf ({units_vdf!r})")


def _sc_pot_energy(vdf, sc_pot):
    # Potential energy (eV) removed from the energies of the channels, at the
    # times of vdf: the electrons lose e V and the ions of charge q gain q V,
    # as psd_moments.
    _check_units(sc_pot, "V", "sc_pot")
    sc_pot = resample(sc_pot, vdf.time).data

    if _charge_sign(vdf) < 0.0:
        return sc_pot

    return -_charge(vdf) * sc_pot


# The 19 derived moments, in this order: density (n), bulk velocity (Vx, Vy,
# Vz), pressure (Pxx, Pyy, Pzz, Pxy, Pxz, Pyz), temperature (same order) and
# heat flux (Qx, Qy, Qz). The six tensor components are the pairs below, in
# the order of the raw momentum flux.
_PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
_DERIVED = (
    ["n"]
    + [f"V{c}" for c in "xyz"]
    + [f"P{'xyz'[i]}{'xyz'[j]}" for i, j in _PAIRS]
    + [f"T{'xyz'[i]}{'xyz'[j]}" for i, j in _PAIRS]
    + [f"Q{c}" for c in "xyz"]
)


def _derived_moments(moments, p_mass):
    r"""Derived moments (time, 19) and their Jacobian with respect to the raw
    moments (time, 19, 13), in SI units, as the end of psd_moments:

    .. math::

        V_i = F_i / n, \qquad
        P_{ij} = \Pi_{ij} - m F_i F_j / n, \qquad
        T_{ij} = P_{ij} / (k_B n),

        Q_i = E_i - \sum_j F_j \Pi_{ij} / n + m F_i |F|^2 / n^2
        - F_i \,\mathrm{tr}\,\Pi / (2 n),

    with :math:`n` the density, :math:`F` the particle flux, :math:`\Pi`
    the momentum flux and :math:`E` the energy flux (the raw moments). The
    heat flux is written with the raw moments only (the velocity, pressure
    and trace of psd_moments substituted), which is what the derivatives
    use.
    """

    k_b = constants.Boltzmann

    n_t = moments.shape[0]
    n = moments[:, 0]
    flux = moments[:, 1:4]
    pi_raw = moments[:, 4:10]
    e_flux = moments[:, 10:13]

    # The momentum flux as a (time, 3, 3) tensor and its trace
    pi_tensor = np.zeros((n_t, 3, 3))

    for k_, (i, j) in enumerate(_PAIRS):
        pi_tensor[:, i, j] = pi_raw[:, k_]
        pi_tensor[:, j, i] = pi_raw[:, k_]

    trace = np.trace(pi_tensor, axis1=1, axis2=2)

    derived = np.zeros((n_t, 19))
    jacobian = np.zeros((n_t, 19, 13))

    # Density
    derived[:, 0] = n
    jacobian[:, 0, 0] = 1.0

    # Bulk velocity V_i = F_i / n
    velocity = flux / n[:, np.newaxis]
    derived[:, 1:4] = velocity

    for i in range(3):
        jacobian[:, 1 + i, 0] = -velocity[:, i] / n
        jacobian[:, 1 + i, 1 + i] = 1.0 / n

    # Pressure P_ij = Pi_ij - m F_i F_j / n and temperature T_ij = P_ij /
    # (k_B n)
    for k_, (i, j) in enumerate(_PAIRS):
        pressure = pi_raw[:, k_] - p_mass * flux[:, i] * flux[:, j] / n
        derived[:, 4 + k_] = pressure
        derived[:, 10 + k_] = pressure / (k_b * n)

        d_p = jacobian[:, 4 + k_]
        d_p[:, 0] = p_mass * velocity[:, i] * velocity[:, j]
        d_p[:, 1 + i] -= p_mass * velocity[:, j]
        d_p[:, 1 + j] -= p_mass * velocity[:, i]
        d_p[:, 4 + k_] = 1.0

        d_t = jacobian[:, 10 + k_]
        d_t[...] = d_p / (k_b * n[:, np.newaxis])
        d_t[:, 0] -= pressure / (k_b * n**2)

    # Heat flux Q_i = E_i - sum_j F_j Pi_ij / n + m F_i |F|^2 / n^2
    # - F_i tr(Pi) / (2 n)
    v_abs2 = np.sum(velocity**2, axis=1)
    pi_v = np.einsum("tij,tj->ti", pi_tensor, velocity)

    for i in range(3):
        derived[:, 16 + i] = (
            e_flux[:, i]
            - pi_v[:, i]
            + p_mass * n * velocity[:, i] * v_abs2
            - 0.5 * velocity[:, i] * trace
        )

        d_q = jacobian[:, 16 + i]
        d_q[:, 0] = (
            pi_v[:, i]
            - 2 * p_mass * n * velocity[:, i] * v_abs2
            + 0.5 * velocity[:, i] * trace
        ) / n

        for k in range(3):
            d_q[:, 1 + k] = (
                -pi_tensor[:, i, k] / n + 2 * p_mass * velocity[:, i] * velocity[:, k]
            )

        d_q[:, 1 + i] += p_mass * v_abs2 - 0.5 * trace / n

        for k_, (k, l) in enumerate(_PAIRS):
            if k == l:
                d_q[:, 4 + k_] = -0.5 * velocity[:, i]
                if k == i:
                    d_q[:, 4 + k_] -= velocity[:, k]
            else:
                if k == i:
                    d_q[:, 4 + k_] -= velocity[:, l]
                if l == i:
                    d_q[:, 4 + k_] -= velocity[:, k]

        d_q[:, 10 + i] = 1.0

    return derived, jacobian


def psd_moments_err(
    vdf,
    vdf_err,
    sc_pot,
    *,
    energy_range=None,
    en_channels=None,
    no_sc_pot: bool = False,
    partial_moments=None,
    inner_electron: Literal["on", "off"] = "off",
    angle_integration: Literal["midpoint", "exact"] | None = None,
    pitch_angle_range=None,
    b_xyz=None,
    pitch_angle_weight: Literal["centre", "fraction"] = "centre",
    method: Literal["analytic", "monte_carlo"] = "analytic",
    n_mc: int = 1000,
    random_state=None,
):
    r"""Computes the counting-statistics uncertainties of the moments of
    `psd_moments`, from the error of the phase-space density.

    Parameters
    ----------
    vdf : xarray.Dataset
        3D skymap velocity distribution, as for `psd_moments` (e.g. the FPI
        ``dist`` skymap). Give it already corrected (e.g. with
        `remove_edist_background`) to get the errors of the corrected moments.
    vdf_err : xarray.Dataset
        Skymap of the 1-sigma error of the phase-space density, with the same
        bins and units as `vdf` (e.g. the FPI ``disterr`` skymap).
    sc_pot : xarray.DataArray
        Time series of the spacecraft potential, as for `psd_moments`.

    Returns
    -------
    n_err : xarray.DataArray
        Time series of the error of the number density (cm^-3).
    v_err : xarray.DataArray
        Time series of the errors of the bulk velocity components (km/s).
    p_err : xarray.DataArray
        Time series of the errors of the pressure tensor components (nPa).
    t_err : xarray.DataArray
        Time series of the errors of the temperature tensor components (eV).
    q_err : xarray.DataArray
        Time series of the errors of the heat flux components (mW/m^2).
    cov : xarray.DataArray
        Covariance matrix (time, moment, moment) of the 19 moments n, Vx, Vy,
        Vz, Pxx, Pyy, Pzz, Pxy, Pxz, Pyz, Txx, ..., Tyz, Qx, Qy, Qz in the
        units above (the squared errors on its diagonal).

    Raises
    ------
    TypeError
        If `vdf` or `vdf_err` is not a xarray.Dataset.
    ValueError
        If `vdf_err` does not have the times, the shape or the units of `vdf`,
        for the options that `psd_moments` refuses, if `method` is not
        "analytic" or "monte_carlo", or if `n_mc` is less than 2.

    Other Parameters
    ----------------
    energy_range, en_channels, no_sc_pot, partial_moments, pitch_angle_range, b_xyz
        The options of `psd_moments`, with the same meaning and defaults: the
        errors are those of the moments `psd_moments` computes with them.
    inner_electron : {"on", "off"}, Optional
        As `psd_moments`. Default is "off".
    angle_integration : {"midpoint", "exact"}, Optional
        As `psd_moments`. Default is the ``angle_integration`` attribute of
        `vdf` if any, else "midpoint".
    pitch_angle_weight : {"centre", "fraction"}, Optional
        As `psd_moments`. Default is "centre".
    method : {"analytic", "monte_carlo"}, Optional
        Propagation of the errors: linearised ("analytic") or by Poisson
        draws of the counts ("monte_carlo"), see Notes. Default is
        "analytic".
    n_mc : int, Optional
        With "monte_carlo", number of draws of each distribution. Default is
        1000 (a relative error of about 2 % on the errors).
    random_state : int or numpy.random.Generator, Optional
        With "monte_carlo", seed or generator of the draws.

    Notes
    -----
    The errors are those of the moments computed by `psd_moments` from the
    same `vdf` and `sc_pot`, with the same options. Each option selects or
    weights the bins of the sums (the energy channels, the bins of
    `partial_moments`, the angular weights of the pitch-angle range) or
    changes their weights (the spacecraft potential, the angular
    integration), so that the moments remain sums over the bins and their
    errors are propagated in the same way.

    A NaN of `vdf` is a bin without data (as `psd_moments`), and the errors
    of a time without data are NaN (see :ref:`api-mms-vdf-nan`); a NaN of
    `vdf_err` where `vdf` is finite counts as a zero variance, with a
    warning.

    The bins are taken as independent. The 13 raw moments (density,
    particle flux, momentum flux, energy flux) are sums over the bins of the
    phase-space density times weights, and the velocity, pressure,
    temperature and heat flux are linearised around them, so that the
    moments are sums over the bins too, with weights given by the Jacobian;
    their covariance is the sum over the bins of the products of these
    weights times the variance of the phase-space density.

    For particle counting, the variance of the phase-space density of a bin
    is its value times its conversion factor from counts (Poisson
    statistics, [1]_), which is what the FPI ``disterr`` gives. The errors are
    then exact for the density and particle flux, and linearised for the
    bulk velocity, pressure, temperature and heat flux.

    The errors are those of the counting statistics only. They do not
    include the uncertainties of the calibration (geometric factors,
    efficiencies, energy and angular responses), of the spacecraft potential
    and of the background, nor the error of the integration over the bins of
    the instrument.

    The variance of a bin is taken from its observed counts N (the plug-in
    estimate of the Poisson variance): right on average, but zero in a bin
    without counts, even where particles are expected. With few counts, the
    errors of one distribution then vary with its counts, and the
    linearisation of the velocity and temperature fails where single counts
    hold a large part of the density. On FPI-DIS burst distributions,
    compared with the spread of the moments of Poisson draws with the mean
    counts of each bin over 40 distributions:

    * in the magnetosheath (about 13000 counts per distribution, MMS1,
      2015-10-16 13:06), all the errors are within 7 % of the spread;
    * in the tenuous plasma sheet (about 400 counts, MMS3, 2017-07-11 22:34,
      where 93 % of the bins with particles have no count in a given
      distribution and single counts at the lowest energies, 2 to 11 eV,
      hold up to half of the density), the linearised errors of the
      temperature are 22 % below the spread (those of the density and
      velocity within 6 %), and the error of the density of one distribution
      is 0.3 to 1.4 times the spread (10th to 90th percentile; 0.74 in the
      median, right in the mean square).

    For distributions of few counts, the errors of one distribution are then
    an order of magnitude rather than a confidence interval.

    With ``method="monte_carlo"``, the counts of each bin, N =
    (f / delta f)^2 with f the phase-space density and delta f its error
    (see `vdf_counts`), are drawn `n_mc` times from a Poisson distribution,
    each count weighing delta f^2 / f (mean f and variance delta f^2, as the
    linearised errors), and the moments of each draw computed as by
    `psd_moments`. The errors are the standard deviations of these moments
    and `cov` their covariance matrix. It does not linearise the velocity,
    pressure, temperature and heat flux, and so gives their errors with few
    counts, but takes the variances from the observed counts as the
    linearisation: a bin without counts stays without counts, and a bin with
    an error and a zero phase-space density (e.g. after a background
    removal) is taken without counts, with a warning. With so few counts
    that a draw can be without particles, the errors of the moments other
    than the density are NaN. In the tenuous plasma sheet above, its errors
    of the temperature are 1.27 times the linearised ones (median), those of
    the density equal. It takes 0.1 to 0.2 s of processor time per FPI burst
    distribution with 1000 draws, shared out between the threads.

    The errors are lower bounds of the scatter of the measured moments.
    Between consecutive FPI burst distributions of the same energy table in
    a steady tenuous plasma sheet (MMS3, 2017-07-11 22:30:00 to 22:31:10,
    the magnetic field steady to 2 % over 10 s), the moments scatter 1.0 to
    1.5 times their errors for the ions (about 550 counts per distribution)
    and 1.15 to 1.65 times for the electrons (about 20000 counts),
    independently of the time between the distributions (0.06 to 1.5 s). The
    counts of each bin are Poisson, but those of the bins of an energy
    channel are correlated: background counts on several anodes at once
    (ions, see `psd_moments`), or variations of the flux faster than the
    distributions.

    The FPI fast survey distributions are lossy compressed (attribute
    ``compressionloss`` of `get_dist`): their counts are not Poisson where
    they are low, and do not go below a floor of about 2 per bin (Barrie et
    al., 2017; see `get_dist`). The variances of the bins with fewer true
    counts are then wrong; those of the burst distributions, mostly lossless,
    are not.

    See Also
    --------
    pyrfu.mms.psd_moments : the moments.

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

    >>> tint_brst = ["2015-10-30T05:15:20.000", "2015-10-30T05:16:20.000"]

    Load the spacecraft potential, the electron distribution and its error

    >>> scpot = mms.get_data("V_edp_brst_l2", tint_brst, 1)
    >>> vdf_e = mms.get_data("pde_fpi_brst_l2", tint_brst, 1)
    >>> vdf_e_err = mms.get_data("pderre_fpi_brst_l2", tint_brst, 1)

    Compute the moments and their errors

    >>> moments_e = mms.psd_moments(vdf_e, scpot)
    >>> errors_e = mms.psd_moments_err(vdf_e, vdf_e_err, scpot)
    """

    _check_error_skymap(vdf, vdf_err)

    if method not in ("analytic", "monte_carlo"):
        raise ValueError(f"method must be 'analytic' or 'monte_carlo', not {method!r}")

    if method == "monte_carlo" and n_mc < 2:
        raise ValueError(f"n_mc must be at least 2, not {n_mc}")

    sc_pot, selection = _resolve(
        vdf,
        sc_pot,
        no_sc_pot,
        energy_range=energy_range,
        en_channels=en_channels,
        partial_moments=partial_moments,
        inner_electron=inner_electron,
        angle_integration=angle_integration,
        pitch_angle_range=pitch_angle_range,
        b_xyz=b_xyz,
        pitch_angle_weight=pitch_angle_weight,
    )

    # Covariance of the derived moments in SI units
    if method == "analytic":
        _, cov = _moments_cov(vdf, vdf_err, sc_pot, selection)
    else:
        rng = np.random.default_rng(random_state)
        cov = _monte_carlo_cov(vdf, vdf_err, sc_pot, selection, n_mc, rng)

    # In the units of psd_moments: /cc, km/s, nPa, eV and mW/m^2
    scale = np.array(
        [1e-6]
        + [1e-3] * 3
        + [1e9] * 6
        + [constants.Boltzmann / constants.elementary_charge] * 6
        + [1e3] * 3
    )
    cov = cov * scale[:, np.newaxis] * scale[np.newaxis, :]
    errors = np.sqrt(np.einsum("tii->ti", cov))

    # Errors of the tensor components as (time, 3, 3)
    p_err = np.zeros((len(errors), 3, 3))
    t_err = np.zeros((len(errors), 3, 3))

    for k_, (i, j) in enumerate(_PAIRS):
        p_err[:, i, j] = p_err[:, j, i] = errors[:, 4 + k_]
        t_err[:, i, j] = t_err[:, j, i] = errors[:, 10 + k_]

    time = vdf.time.data
    cov = xr.DataArray(
        cov,
        coords=[time, _DERIVED, _DERIVED],
        dims=["time", "moment", "moment_"],
        attrs={"UNITS": "products of cm^-3, km/s, nPa, eV, mW/m^2"},
    )
    return (
        ts_scalar(time, errors[:, 0], {"UNITS": "cm^-3"}),
        ts_vec_xyz(time, errors[:, 1:4], {"UNITS": "km/s"}),
        ts_tensor_xyz(time, p_err, {"UNITS": "nPa"}),
        ts_tensor_xyz(time, t_err, {"UNITS": "eV"}),
        ts_vec_xyz(time, errors[:, 16:19], {"UNITS": "mW/m^2"}),
        cov,
    )
