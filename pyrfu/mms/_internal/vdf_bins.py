#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np
import xarray as xr
from scipy import constants

# Local imports
from pyrfu._core.species import _CHARGES, _is_electron
from pyrfu._core.time_attrs import _TIME_ATTRS
from pyrfu.mms._internal.psd_units import _mass_ratio
from pyrfu.pyrf.resample import resample

# Bins of skymaps and pitch-angle distributions, shared by the vdf_* and pad_*
# functions (irfu-matlab PDist methods)


def _values(inp):
    r"""Values of a distribution (xarray.Dataset, its "data") or of a spectrum
    (xarray.DataArray)."""

    if isinstance(inp, xr.Dataset):
        return inp.data.data
    return inp.data


def _no_data(data):
    r"""Times of a distribution (first axis) without any finite bin: their
    integrals and sums are NaN (no data), not 0 (no particles)."""

    data = np.asarray(data)
    return ~np.any(np.isfinite(data.reshape(len(data), -1)), axis=1)


def _units(inp):
    r"""Units of a distribution (of its "data") or of a spectrum."""
    return (inp.data if isinstance(inp, xr.Dataset) else inp).attrs.get("UNITS")


def _check_same_bins(vdf, other, name, units=False):
    r"""Raises if `vdf` and `other` are not both distributions (xarray.Dataset)
    or both spectra (xarray.DataArray, e.g. the FEEPS omni-directional
    intensity) with the same times and shape (and units, if `units`)."""

    both = [
        all(isinstance(x, kind) for x in (vdf, other))
        for kind in (xr.Dataset, xr.DataArray)
    ]

    if not any(both):
        raise TypeError(
            f"vdf and {name} must both be xarray.Dataset (distributions) or "
            "xarray.DataArray (spectra)"
        )

    shape_vdf, shape_other = (_values(x).shape for x in (vdf, other))

    if shape_other != shape_vdf:
        raise ValueError(
            f"{name} must have the shape of vdf {shape_vdf}, not {shape_other}"
        )

    if not np.array_equal(other.time.data, vdf.time.data):
        raise ValueError(f"{name} must have the times of vdf")

    units_vdf, units_other = (_units(inp) for inp in [vdf, other])

    if units and units_vdf != units_other:
        raise ValueError(f"{name} must have the units of vdf ({units_vdf!r})")


def _like(vdf, data, units):
    r"""Distribution (or spectrum) with the coordinates and attributes of
    `vdf`, the values `data` and the units `units`."""

    if isinstance(vdf, xr.DataArray):
        out = vdf.copy(data=data)
        out.attrs["UNITS"] = units
        return out

    out = vdf.copy()
    out["data"] = vdf.data.copy(data=data)
    out.data.attrs["UNITS"] = units
    return out


def _mass(vdf):
    r"""Mass (kg) of the species of the distribution."""
    return _mass_ratio(vdf) * constants.proton_mass


def _charge_sign(vdf):
    r"""Sign of the charge of the species of the distribution."""
    if _is_electron(vdf.attrs["species"]):
        return -1.0
    return 1.0


def _charge(vdf):
    r"""Charge of the species of the distribution in elementary charges: -1
    for the electrons, else the ``charge`` attribute (2 for the HPCA He++),
    else that of the species (2 for the alphas and O++, 1 otherwise), as
    psd_moments and vdf_projection."""

    if _charge_sign(vdf) < 0:
        return -1.0

    species = str(vdf.attrs["species"]).lower()

    return float(vdf.attrs.get("charge", _CHARGES.get(species, 1.0)))


def _sc_pot(vdf, sc_pot):
    r"""Spacecraft potential (V) at the times of the distribution (time,)."""
    n_t = len(vdf.time)

    if sc_pot is None:
        return np.zeros(n_t)

    if isinstance(sc_pot, xr.DataArray):
        return resample(sc_pot, vdf.time).data.astype(np.float64)

    sc_pot = np.asarray(sc_pot, dtype=np.float64)

    if sc_pot.ndim == 0:
        return np.full(n_t, float(sc_pot))

    if sc_pot.shape != (n_t,):
        raise ValueError("sc_pot must be a scalar, a time series or (time,) values")

    return sc_pot


def _check_time_attrs(vdf):
    r"""Raises if a per-time attribute of the distribution `vdf` (step table,
    time and energy widths, ...) has another number of times than vdf, as
    after `Dataset.isel`, which keeps the attributes of all the times."""

    n_t = len(vdf.time)

    for key, n_dim in _TIME_ATTRS.items():
        attr = vdf.attrs.get(key)

        if isinstance(attr, np.ndarray) and attr.ndim == n_dim and len(attr) != n_t:
            raise ValueError(
                f"The {key} attribute has {len(attr)} times and vdf {n_t}: select "
                "the times of a distribution with pyrfu.pyrf.time_clip (isel "
                "keeps the attributes of all the times)"
            )


def _energy_edges(vdf):
    r"""Lower and upper energy edges (eV) of the channels (time, energy): the
    delta_energy_minus/plus attributes when they match the energies, else the
    midpoints between the channels (extrapolated at both ends)."""

    _check_time_attrs(vdf)

    energy = np.atleast_2d(np.asarray(vdf.energy.data, dtype=np.float64))
    energy = np.broadcast_to(energy, (len(vdf.time), energy.shape[-1]))
    d_minus = vdf.attrs.get("delta_energy_minus")
    d_plus = vdf.attrs.get("delta_energy_plus")

    if d_minus is not None and d_plus is not None:
        d_minus = np.asarray(d_minus)
        d_plus = np.asarray(d_plus)
        same_table = np.all(energy == energy[:1])
        fits = all(
            d.shape == energy.shape or (d.shape == energy.shape[1:] and same_table)
            for d in [d_minus, d_plus]
        )

        if fits:
            return energy - d_minus, energy + d_plus

    padded = np.concatenate(
        [
            2 * energy[:, :1] - energy[:, 1:2],
            energy,
            2 * energy[:, -1:] - energy[:, -2:-1],
        ],
        axis=1,
    )
    half = np.diff(padded, axis=1) / 2
    return energy - half[:, :-1], energy + half[:, 1:]


def _kinetic_energy(vdf, energy, sc_pot):
    r"""Energy (eV) at infinity, corrected for the spacecraft potential (V):
    the ions of charge q gain q V and the electrons lose e V (as psd_moments,
    and irfu-matlab PDist.v for q = 1), at least 0."""

    sc_pot = sc_pot.reshape((-1,) + (1,) * (np.ndim(energy) - 1))
    return np.clip(energy + _charge(vdf) * sc_pot, 0.0, None)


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


def _phi_edges(vdf):
    r"""Lower and upper azimuth edges (degrees) of the bins (time, phi): the
    delta_phi_minus/plus attributes, else half the azimuth spacing."""

    phi = np.asarray(vdf.phi.data, dtype=np.float64)
    phi = np.broadcast_to(phi, (len(vdf.time), phi.shape[-1]))

    if "delta_phi_minus" in vdf.attrs and "delta_phi_plus" in vdf.attrs:
        d_minus = np.asarray(vdf.attrs["delta_phi_minus"], dtype=np.float64)
        d_plus = np.asarray(vdf.attrs["delta_phi_plus"], dtype=np.float64)
    else:
        d_minus = d_plus = np.abs(np.median(np.diff(phi[0]))) / 2

    return phi - d_minus, phi + d_plus


def _polar_edges(angles, attrs, name):
    r"""Lower and upper edges (degrees) of polar bins (theta or pitch angle):
    the delta_{name}_minus/plus attributes, else half the spacing."""

    angles = np.asarray(angles, dtype=np.float64)

    if f"delta_{name}_minus" in attrs and f"delta_{name}_plus" in attrs:
        d_minus = np.asarray(attrs[f"delta_{name}_minus"], dtype=np.float64)
        d_plus = np.asarray(attrs[f"delta_{name}_plus"], dtype=np.float64)
    else:
        d_minus = d_plus = np.abs(np.median(np.diff(angles, axis=-1))) / 2

    return angles - d_minus, angles + d_plus


def _theta_edges(vdf):
    r"""Lower and upper polar edges (degrees) of the bins of a skymap
    (theta,)."""

    return _polar_edges(vdf.theta.data, vdf.attrs, "theta")


def _pitch_angles(pad):
    r"""Pitch angles (degrees) of a pitch-angle distribution (pitch angle,)."""
    pitch = np.asarray(pad.theta.data, dtype=np.float64)
    return pitch[0] if pitch.ndim == 2 else pitch


def _bin_pitch_angles(phi, theta, b_hat):
    r"""Pitch angles (degrees) of the particle velocities (minus the look
    directions phi (time, phi) and theta (theta,), degrees) with respect to
    b_hat (time, 3): (time, phi, theta), independent of energy."""

    phi = np.deg2rad(phi)[:, :, None]
    theta = np.deg2rad(theta)
    cos_pa = -np.cos(phi) * np.sin(theta) * b_hat[:, 0, None, None]
    cos_pa -= np.sin(phi) * np.sin(theta) * b_hat[:, 1, None, None]
    cos_pa -= np.cos(theta) * b_hat[:, 2, None, None]
    return np.rad2deg(np.arccos(np.clip(cos_pa, -1.0, 1.0)))


def _is_skymap(vdf):
    r"""Skymap (time, energy, phi, theta), else pitch-angle distribution
    (time, energy, pitch angle)."""

    if vdf.data.ndim == 4:
        return True

    if vdf.data.ndim == 3 and "theta" in vdf:
        return False

    raise ValueError("vdf must be a skymap or a pitch-angle distribution")


def _band_solid_angles(vdf):
    r"""Solid angle (sr) of each angular bin: (time, phi, theta) for a skymap,
    (pitch angle,) for a pitch-angle distribution (bands of 2 pi)."""

    if _is_skymap(vdf):
        phi_lower, phi_upper = _phi_edges(vdf)
        theta_lower, theta_upper = _theta_edges(vdf)
        d_phi = np.deg2rad(phi_upper - phi_lower)
        d_cos = np.cos(np.deg2rad(theta_lower)) - np.cos(np.deg2rad(theta_upper))
        return d_phi[:, :, np.newaxis] * d_cos[np.newaxis, np.newaxis, :]

    lower, upper = _polar_edges(_pitch_angles(vdf), vdf.attrs, "pitchangle")
    return 2 * np.pi * (np.cos(np.deg2rad(lower)) - np.cos(np.deg2rad(upper)))


def _speed_edges(vdf, sc_pot):
    r"""Lower and upper relativistic speeds (m/s) of the energy channels
    (time, energy), corrected for the spacecraft potential."""

    sc_pot = _sc_pot(vdf, sc_pot)
    mass = _mass(vdf)
    return [
        _energy_to_speed(_kinetic_energy(vdf, edge, sc_pot), mass)
        for edge in _energy_edges(vdf)
    ]


def _broadcast_energy(values, data):
    r"""(time, energy) values shaped to broadcast against the data."""
    return values.reshape(values.shape + (1,) * (data.ndim - 2))


def _broadcast_angles(values, data):
    r"""Solid angles of `_band_solid_angles` shaped to broadcast against the
    data."""

    if data.ndim == 4:
        return values[:, np.newaxis, :, :]

    return values[np.newaxis, np.newaxis, :]


def _source_bins(vdf, sc_pot=None):
    r"""Edges of the bins of a skymap: speeds (m/s, time x energy), azimuths
    (degrees, time x phi) and cosines of the polar angles (theta,)."""

    v_lower, v_upper = _speed_edges(vdf, sc_pot)
    phi_lower, phi_upper = _phi_edges(vdf)
    theta_lower, theta_upper = _theta_edges(vdf)
    return {
        "v_lower": v_lower,
        "v_upper": v_upper,
        "phi_lower": np.asarray(phi_lower),
        "phi_upper": np.asarray(phi_upper),
        "cos_upper": np.cos(np.deg2rad(theta_lower)),
        "cos_lower": np.cos(np.deg2rad(theta_upper)),
    }


def _bins_d3v(bins):
    r"""Velocity-space volume (m^3/s^3) of the bins of `_source_bins` (time,
    energy, phi, theta): the speed shell times the solid angle, as `_d3v`."""

    d_v3 = (bins["v_upper"] ** 3 - bins["v_lower"] ** 3) / 3
    d_phi = np.deg2rad(bins["phi_upper"] - bins["phi_lower"])
    d_cos = bins["cos_upper"] - bins["cos_lower"]
    solid = d_phi[:, np.newaxis, :, np.newaxis] * d_cos[np.newaxis, np.newaxis, :]
    return d_v3[:, :, np.newaxis, np.newaxis] * solid


def _d3v(vdf, sc_pot):
    r"""Velocity-space volume (m^3/s^3) of each bin with the relativistic
    speeds, shaped as the data (that of `_bins_d3v` for a skymap)."""

    data = vdf.data.data

    if _is_skymap(vdf):
        return np.broadcast_to(_bins_d3v(_source_bins(vdf, sc_pot)), data.shape)

    v_lower, v_upper = _speed_edges(vdf, sc_pot)
    d_v3 = _broadcast_energy((v_upper**3 - v_lower**3) / 3, data)
    d3v = d_v3 * _broadcast_angles(_band_solid_angles(vdf), data)
    return np.broadcast_to(d3v, data.shape)
