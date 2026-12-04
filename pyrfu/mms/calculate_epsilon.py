#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np
from xarray import DataArray, Dataset

# Local imports
from pyrfu._core.kinematics import _energy_to_speed
from pyrfu._core.units import _check_units
from pyrfu.mms._internal.psd_units import _is_relativistic, _relativistic_factor
from pyrfu.mms._internal.vdf_bins import (
    _band_solid_angles,
    _charge,
    _energy_edges,
    _mass,
)
from pyrfu.mms.vdf_convert import vdf_convert
from pyrfu.pyrf.resample import resample
from pyrfu.pyrf.ts_scalar import ts_scalar


def _get_si_vdf(vdf: Dataset) -> np.ndarray:
    r"""Relativistic phase-space density of vdf in SI units (s^3 m^-6): that
    of the FPI, HPCA and EIS files (non-relativistic) times 2 gamma^5 /
    (gamma + 1), so that the data and the model are in the same convention.

    Parameters
    ----------
    vdf : Dataset
        Particle distribution (skymap).

    Returns
    -------
    np.ndarray
        Particle distribution in SI units (s^3 m^-6).
    """

    # Any units of vdf_convert (ValueError for the others)
    out = vdf_convert(vdf, "s^3/m^6").data.data

    if not _is_relativistic(vdf):
        out = out * _relativistic_factor(vdf, out)

    return out


def _same_bins(values_1, values_2) -> bool:
    r"""True if the two arrays of bins are equal, a table of each time, e.g.
    phi as (time, phi), being equal to the same table for all times
    (phi,)."""

    try:
        values_1, values_2 = np.broadcast_arrays(values_1, values_2)
    except ValueError:
        return False

    return bool(np.array_equal(values_1, values_2))


def calculate_epsilon(
    vdf: Dataset,
    model_vdf: Dataset,
    n_s: DataArray,
    sc_pot: DataArray,
    en_channels: list[int] | None = None,
) -> DataArray:
    r"""Calculate epsilon parameter using model distribution.

    Parameters
    ----------
    vdf : Dataset
        Observed particle distribution (skymap), in s^3/cm^6, s^3/m^6 or s^3/km^6,
        with phi as (time, phi) or (phi,).
    model_vdf : Dataset
        Model particle distribution (skymap), in s^3/cm^6, s^3/m^6 or s^3/km^6,
        on the grid of `vdf` corrected for the spacecraft potential: its
        energies are those of `vdf` at infinity, E + q V (at least 0) with
        `sc_pot`, at its times, phi and theta, as made by `make_model_vdf` or
        `make_model_kappa` from `vdf` with the same `sc_pot`. The energies of
        `vdf` are corrected here, then the two are compared bin by bin.
    n_s : DataArray
        Time series of the number density in cm^-3 (same times as vdf). It,
        and the moments the model is made from, should be those of the
        distribution corrected for the same spacecraft potential, e.g. from
        ``psd_moments(vdf, sc_pot)``: with other moments (e.g. those of the
        L2 files), the data and the model need not integrate to the same
        density, and epsilon can exceed 1.
    sc_pot : DataArray
        Time series of the spacecraft potential in V. The ions gain q V, with
        q the ``charge`` attribute (by default that of the species, 2 for the
        alphas and O++, 1 for the other ions), and the electrons lose e V, as
        `psd_moments`.
    en_channels : list, Optional
        Energy channels to integrate over, as 0-based indices [start, stop)
        (stop excluded), e.g., [3, 32] for all but the three lowest of 32
        channels. Default is all channels.

    Returns
    -------
    DataArray
        Time series of the epsilon parameter. The bins where `vdf` or
        `model_vdf` is NaN have no data and add nothing; a time without data
        in the channels used is NaN, not 0 (see :ref:`api-mms-vdf-nan`).

    Raises
    ------
    ValueError
        If VDF and n_s have different times, or if the model is not on the
        grid of the VDF corrected for the spacecraft potential: most often a
        model on the measured energies, or made with another spacecraft
        potential.
    TypeError
        If en_channels is not a list.

    Notes
    -----
    The integral is the sum over the bins of :math:`|f - f_{model}| v^2
    \Delta v \, \Delta\Omega`: :math:`\Delta v` from the edges of the energy
    channels (the ``delta_energy_minus/plus`` attributes, else the midpoints
    between the channels) corrected for the spacecraft potential, and
    :math:`\Delta\Omega = \Delta\phi \, \Delta(\cos\theta)` the solid angle
    of each bin, from the ``delta_phi_minus/plus`` and
    ``delta_theta_minus/plus`` attributes (degrees) when present (e.g. the
    uneven polar rings of the FEEPS skymaps), else half the spacing of the
    grid. irfu-matlab weights the bins by :math:`\sin\theta \, \Delta\theta
    \, \Delta\phi` at their centres, 0.16 % more on the 11.25 degree FPI
    grid.

    Examples
    --------
    >>> from pyrfu import mms
    >>> options = {"en_channels": [3, 32]}
    >>> eps = mms.calculate_epsilon(vdf, model_vdf, n_s, sc_pot, **options)

    """

    # The density in cm^-3 and the potential in V (the factors below)
    _check_units(n_s, "cm^-3", "n_s")
    _check_units(sc_pot, "V", "sc_pot")

    # Resample sc_pot
    sc_pot = resample(sc_pot, n_s)

    # The moments, and sc_pot resampled to them, at the times of vdf
    if not np.array_equal(vdf.time.data, n_s.time.data):
        raise ValueError("vdf and moments have different times.")

    # Energies of the data at infinity, E + q V (at least 0): the grid of the
    # model, as make_model_vdf and make_model_kappa compute it
    energy_corrected = vdf.energy.data.astype(np.float64)
    energy_corrected = energy_corrected + _charge(vdf) * sc_pot.data[:, None]
    energy_corrected = np.clip(energy_corrected, 0.0, None)

    # Compared bin by bin: the model must be on the corrected grid of the data
    for name in ["time", "phi", "theta"]:
        if not _same_bins(vdf[name].data, model_vdf[name].data):
            raise ValueError(f"vdf and model_vdf have different {name}")

    if not _same_bins(energy_corrected, model_vdf.energy.data):
        raise ValueError(
            "model_vdf is not on the energies of vdf corrected for the "
            "spacecraft potential, E + q V (at least 0) with this sc_pot: was "
            "it made on the measured energies, or with another potential? "
            "(make_model_vdf and make_model_kappa of vdf with the same sc_pot "
            "give that grid)"
        )

    # Get vdf and model_vdf in SI units (s^3 m^-6)
    vdf_data = _get_si_vdf(vdf)
    model_vdf_data = _get_si_vdf(model_vdf)

    energy = vdf.energy.data.astype(np.float64)

    # NaNs (e.g., fill values) don't contribute to the integral
    vdf_diff = np.abs(vdf_data - model_vdf_data)
    finite = np.isfinite(vdf_diff)
    vdf_diff = np.nan_to_num(vdf_diff, nan=0.0)

    # Mass of the species, from the table of the vdf routines
    m_s = _mass(vdf)
    # Potential energy q V (eV) at the spacecraft: the ions of charge q gain
    # q V, the electrons lose e V
    v_sc = -_charge(vdf) * sc_pot.data.astype(np.float64)

    # Default energy channels used to compute epsilon.
    if en_channels is None:
        energy_range = [0, vdf.energy.shape[1]]
    elif isinstance(en_channels, list):
        energy_range = en_channels
    else:
        raise TypeError("en_channels must be a list.")

    int_energies = np.arange(energy_range[0], energy_range[1])

    # Lower and upper energy edges of the channels (eV)
    energy_lower, energy_upper = _energy_edges(vdf)

    def _speed_corrected(energy_):
        # Relativistic speed after correction for the spacecraft potential;
        # zero below it (as MATLAB's real(sqrt(...)); numpy's sqrt would give
        # NaN and drop the whole channel from the integral)
        energy_corr = np.clip(energy_ - v_sc[:, None], 0.0, None)
        return _energy_to_speed(energy_corr, m_s)

    velocity = _speed_corrected(energy)
    delta_v = _speed_corrected(energy_upper) - _speed_corrected(energy_lower)

    # Weights of the integral over velocity space: v^2 dv (time, energy) and
    # the solid angle of each bin (time, phi, theta)
    w_v = (velocity**2 * delta_v)[:, int_energies]
    w_ang = _band_solid_angles(vdf)

    epsilon = np.einsum("tepk,te,tpk->t", vdf_diff[:, int_energies, ...], w_v, w_ang)

    # Times without data in the channels used: NaN, not 0
    epsilon[~np.any(finite[:, int_energies], axis=(1, 2, 3))] = np.nan

    epsilon /= 1e6 * (n_s.data * 2)

    # Dimensionless (no UNITS)
    out = ts_scalar(vdf.time.data, epsilon, {"UNITS": ""})

    return out
