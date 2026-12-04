#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from typing import Literal

# Local imports
from pyrfu.mms._internal.psd_units import _output
from pyrfu.mms._internal.vdf_bins import (
    _band_solid_angles,
    _broadcast_angles,
    _broadcast_energy,
    _d3v,
    _is_skymap,
    _speed_edges,
)

from .vdf_convert import _relativistic_psd
from .vdf_velocity import _directions


def vdf_partial_density(
    vdf,
    component: Literal["x", "y", "z"] | None = None,
    sc_pot=None,
    rotation=None,
):
    r"""Partial density or particle flux of each bin of a distribution, as
    irfu-matlab PDist.dn and PDist.dj.

    Parameters
    ----------
    vdf : xarray.Dataset
        Skymap distribution (time, energy, phi, theta) or, for the density
        only, pitch-angle distribution (time, energy, pitch angle), in any
        units of `vdf_convert`.
    component : {None, "x", "y", "z"}, Optional
        None for the partial density dn = f d3v (cm^-3), else the component of
        the partial particle flux (cm^-2 s^-1): the integral of f v^3 dv over
        the energy channel (as `vdf_flux`) times the solid angle of the bin
        and the component of its direction. Default is None.
    sc_pot : xarray.DataArray or float or array_like, Optional
        Spacecraft potential (V), see `vdf_velocity`. Default is no
        correction.
    rotation : array_like, Optional
        Rotation of the velocities for the particle flux, see
        `vdf_velocity`.

    Returns
    -------
    out : xarray.Dataset
        Copy of `vdf` with the partial densities or fluxes of the bins, with
        the relativistic speeds and the relativistic phase-space density (that
        of the FPI, HPCA and EIS files times 2 gamma^5 / (gamma + 1)). Their
        sum over the energies and angles is the density (particle flux) of
        the distribution, with the powers of v integrated over the speed
        shell of each channel: `psd_moments` takes them at the channel
        energy times the speed width, and its density differs by about
        0.5 % (DES) to 1-2 % (DIS) on the FPI burst grids.

    Raises
    ------
    ValueError
        If `component` is not None, "x", "y" or "z", or is given for a
        pitch-angle distribution.

    Notes
    -----
    irfu-matlab PDist.dj takes f v d3v, with v at the channel energy: its
    fluxes of the bins are 0.07-0.7 % lower on the FPI burst grids.

    See Also
    --------
    pyrfu.mms.vdf_d3v, pyrfu.mms.vdf_velocity, pyrfu.mms.psd_moments

    Examples
    --------
    >>> from pyrfu import mms
    >>> tint = ["2017-07-11T22:33:30.000", "2017-07-11T22:34:30.000"]
    >>> vdf_i = mms.get_data("pdi_fpi_brst_l2", tint, 1)
    >>> dn_i = mms.vdf_partial_density(vdf_i)
    >>> n_i = dn_i.data.sum(dim=["idx0", "idx1", "idx2"])

    """

    if component not in [None, "x", "y", "z"]:
        raise ValueError(f"Invalid component {component}: None, x, y or z")

    if component is not None and not _is_skymap(vdf):
        raise ValueError("The particle flux needs a skymap")

    # Relativistic speeds and phase-space density
    f_si = _relativistic_psd(vdf)

    if component is None:
        d_n = f_si * _d3v(vdf, sc_pot)  # m^-3
        return _output(vdf, d_n / 1e6, "cm^-3")

    # Integral of f v^3 dv over the channel (vdf_flux) through the solid angle
    # of the bin, along its direction
    v_lower, v_upper = _speed_edges(vdf, sc_pot)
    d_v4 = _broadcast_energy((v_upper**4 - v_lower**4) / 4, f_si)
    d_v4 = d_v4 * _broadcast_angles(_band_solid_angles(vdf), f_si)
    direction = _directions(vdf, rotation)[..., "xyz".index(component)]
    d_j = f_si * d_v4 * direction  # m^-2 s^-1
    out = _output(vdf, d_j / 1e4, "1/(cm^2 s)")

    return out
