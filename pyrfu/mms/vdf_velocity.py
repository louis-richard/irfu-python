#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np
import xarray as xr

# Local imports
from pyrfu._core.kinematics import _energy_to_speed
from pyrfu.mms._internal.vdf_bins import _kinetic_energy, _mass, _sc_pot
from pyrfu.pyrf.resample import resample


def _rotation_matrices(rotation, time):
    # (time, 3, 3) rows are the new unit vectors, at the times `time`; a time
    # series of pyrf.xyz_frame (columns) resampled and transposed
    n_t = len(time)

    if rotation is None:
        return np.tile(np.eye(3), (n_t, 1, 1))

    if isinstance(rotation, xr.DataArray) and rotation.attrs.get("xyz") == "columns":
        return np.transpose(resample(rotation, time).data, (0, 2, 1))

    rotation = np.asarray(rotation, dtype=np.float64)

    if rotation.shape == (3, 3):
        return np.tile(rotation, (n_t, 1, 1))

    if rotation.shape == (n_t, 3, 3):
        return rotation

    raise ValueError("rotation must be a 3x3 matrix or (time, 3, 3) matrices")


def _directions(vdf, rotation=None):
    r"""Unit vectors of the particle velocities of the bins of a skymap (time,
    1, phi, theta, 3), minus the look directions, rotated by `rotation`."""

    n_t = len(vdf.time)
    phi = np.deg2rad(np.broadcast_to(vdf.phi.data, (n_t, vdf.data.shape[2])))
    theta = np.deg2rad(np.asarray(vdf.theta.data, dtype=np.float64))
    phi = phi[:, np.newaxis, :, np.newaxis]
    theta = theta[np.newaxis, np.newaxis, :]

    # Particle velocity is minus the look direction
    u_xyz = [
        -np.sin(theta) * np.cos(phi),
        -np.sin(theta) * np.sin(phi),
        -np.cos(theta) * np.ones_like(phi),
    ]
    u_xyz = np.stack(np.broadcast_arrays(*u_xyz), axis=-1)
    return np.einsum("tij,tepqj->tepqi", _rotation_matrices(rotation, vdf.time), u_xyz)


def vdf_velocity(vdf, sc_pot=None, rotation=None):
    r"""Velocity of the particles of each bin of a skymap, as irfu-matlab
    PDist.v.

    Parameters
    ----------
    vdf : xarray.Dataset
        Skymap distribution (time, energy, phi, theta), with the look
        directions phi (time, phi) or (phi,) and theta (theta,) in degrees
        and the energies (time, energy) in eV.
    sc_pot : xarray.DataArray or float or array_like, Optional
        Spacecraft potential (V): a time series, resampled to the times of
        `vdf`, a scalar or (time,) values. The energies are corrected as in
        irfu-matlab PDist.v and `psd_moments`: the ions gain q V, with q the
        ``charge`` attribute (by default that of the species, 2 for the
        alphas, e.g. the HPCA He++, and O++, 1 for the other ions), and the
        electrons lose e V. Default is no correction.
    rotation : array_like, Optional
        3x3 matrix, or (time, 3, 3) matrices, whose rows are the new unit
        vectors in the coordinate system of `vdf`, e.g. [e_perp1, e_perp2, b]
        for field-aligned coordinates. Default is no rotation. A time
        series of `pyrfu.pyrf.xyz_frame` (its unit vectors as columns) is
        resampled to the times of `vdf`.

    Returns
    -------
    out : xarray.Dataset
        Velocities ``vx``, ``vy`` and ``vz`` (time, energy, phi, theta) in
        km/s, at the energies of the bins, with the relativistic speeds. The
        direction of a bin is minus its look direction;
        ``out / numpy.linalg.norm`` gives the unit vectors of
        irfu-matlab PDist.xyz.

    Raises
    ------
    ValueError
        If `sc_pot` or `rotation` have the wrong shape.

    See Also
    --------
    pyrfu.mms.vdf_d3v, pyrfu.mms.vdf_partial_density

    Examples
    --------
    >>> from pyrfu import mms
    >>> tint = ["2017-07-11T22:33:30.000", "2017-07-11T22:34:30.000"]
    >>> vdf_i = mms.get_data("pdi_fpi_brst_l2", tint, 1)
    >>> v_i = mms.vdf_velocity(vdf_i)

    """

    energy = np.broadcast_to(
        np.asarray(vdf.energy.data, dtype=np.float64), vdf.data.shape[:2]
    )
    energy = _kinetic_energy(vdf, energy, _sc_pot(vdf, sc_pot))
    speed = _energy_to_speed(energy, _mass(vdf)) / 1e3
    v_xyz = speed[..., np.newaxis, np.newaxis, np.newaxis] * _directions(vdf, rotation)

    out = xr.Dataset(
        {
            name: (vdf.data.dims, v_xyz[..., i], {"UNITS": "km/s"})
            for i, name in enumerate(["vx", "vy", "vz"])
        },
        coords=vdf.data.coords,
    )
    out.attrs = {"species": vdf.attrs.get("species")}
    return out
