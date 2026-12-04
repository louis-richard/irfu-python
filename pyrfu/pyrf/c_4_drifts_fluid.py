#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from collections.abc import Sequence

# 3rd party imports
import numpy as np
import xarray as xr
from scipy import constants
from xarray import DataArray, Dataset

# Local imports
from pyrfu._core.frames import _check_frames, _frame_attrs
from pyrfu._core.species import _species_charge, _species_mass
from pyrfu._core.units import _check_units

from .avg_4sc import avg_4sc
from .c_4_ddt import c_4_ddt
from .c_4_grad import c_4_grad
from .dec_cgl import dec_cgl
from .e_vxb import e_vxb
from .resample import resample


def c_4_drifts_fluid(
    r_mms: Sequence[DataArray],
    e_mms: Sequence[DataArray],
    b_mms: Sequence[DataArray],
    n_mms: Sequence[DataArray],
    v_mms: Sequence[DataArray],
    p_mms: Sequence[DataArray],
    species: str,
) -> Dataset:
    r"""Fluid drifts of a species at the barycentre of the four spacecraft:
    the terms of its perpendicular bulk velocity from its momentum equation
    [1]_ [2]_

    .. math::

        \mathbf{u}_\perp = \frac{\mathbf{E} \times \mathbf{B}}{B^2}
        + \frac{\mathbf{B} \times \nabla p_\perp}{q n B^2}
        + \frac{(p_\parallel - p_\perp) \mathbf{B} \times
        \boldsymbol{\kappa}}{q n B^2}
        + \frac{\mathbf{B} \times (\nabla \cdot \mathbf{\Pi})}{q n B^2}
        + \frac{m}{q B^2} \mathbf{B} \times \frac{d \mathbf{u}}{d t},

    the E x B, diamagnetic, curvature, agyrotropic and polarisation drifts,
    with :math:`p_\parallel`, :math:`p_\perp` and :math:`\mathbf{\Pi}` the
    gyrotropic and agyrotropic parts of the pressure tensor (``dec_cgl``),
    :math:`\boldsymbol{\kappa} = (\mathbf{b} \cdot \nabla) \mathbf{b}` the
    curvature of the field and :math:`d \mathbf{u} / d t = \partial_t
    \mathbf{u} + (\mathbf{u} \cdot \nabla) \mathbf{u}` the convective
    derivative of the bulk velocity.

    Parameters
    ----------
    r_mms : list of xarray.DataArray
        Time series of the positions of the four spacecraft (km).
    e_mms : list of xarray.DataArray
        Time series of the electric field at the four spacecraft (mV/m).
    b_mms : list of xarray.DataArray
        Time series of the magnetic field at the four spacecraft (nT).
    n_mms : list of xarray.DataArray
        Time series of the number density of the species at the four
        spacecraft (cm^-3).
    v_mms : list of xarray.DataArray
        Time series of the bulk velocity of the species at the four
        spacecraft (km/s).
    p_mms : list of xarray.DataArray
        Time series of the pressure tensor of the species at the four
        spacecraft (nPa).
    species : str
        Species, giving the charge and the mass: "ions" (protons),
        "electrons", "alphas" (He2+), "helium+", "oxygen+" or "oxygen++".

    Returns
    -------
    xarray.Dataset
        * exb : the E x B drift (time, comp).
        * dia : the diamagnetic drift (time, comp).
        * curv : the curvature drift of the pressure anisotropy (time, comp).
        * agyro : the agyrotropic drift (time, comp).
        * pol : the polarisation (inertial) drift (time, comp).
        * total : the sum of the drifts (time, comp).
        * u_perp : the perpendicular bulk velocity at the barycentre (time,
          comp), to compare with the sum.

        In km/s, in the frame of the measured E and V and in the coordinate
        system of the inputs, on the time line of the density of the first
        spacecraft; the attributes give the species and its charge
        (elementary charges).

    Raises
    ------
    ValueError
        If species is not one of the above, or if the inputs are in different
        coordinate systems (``COORDINATE_SYSTEM``).

    See Also
    --------
    pyrfu.pyrf.c_4_drifts_gc, pyrfu.pyrf.dec_cgl, pyrfu.pyrf.c_4_ddt,
    pyrfu.pyrf.c_4_grad

    Notes
    -----
    The drifts follow from the momentum equation of the species, :math:`m n
    d \mathbf{u} / d t = q n (\mathbf{E} + \mathbf{u} \times \mathbf{B}) -
    \nabla \cdot \mathbf{P}`, crossed with :math:`\mathbf{B}`; collisions are
    neglected. All the inputs are in the same coordinate system; the fields,
    the velocities and the pressure tensors of all the spacecraft are
    resampled to the times of the density of the first spacecraft (the
    fields averaged). The pressure tensor is decomposed at each spacecraft,
    with its own field, and the quantities at the barycentre are the
    averages of the four spacecraft. The gradients, the divergence and the
    curvature are those of fields varying linearly over the tetrahedron
    (``c_4_grad``): the structure must be larger than the spacecraft
    separation, and the sum of the drifts differs from the measured
    :math:`\mathbf{u}_\perp` by the errors of these estimates, of the
    moments and of the time derivative. The convective derivative of the
    bulk velocity is that of ``c_4_ddt``, with the velocities in the frame
    of the positions. Only the E x B drift and :math:`\mathbf{u}_\perp`
    depend on the frame.

    References
    ----------
    .. [1] Juno, J., Howes, G. G., TenBarge, J. M., Wilson III, L. B.,
           Spitkovsky, A., Caprioli, D., et al. (2021), A field-particle
           correlation analysis of a perpendicular magnetized collisionless
           shock, J. Plasma Phys., 87, 905870316,
           doi:10.1017/S0022377821000623.
    .. [2] TenBarge, J. M., Juno, J., and Howes, G. G. (2024), Electron
           energization in reconnection: Eulerian vs Lagrangian
           perspectives, Phys. Plasmas, 31, 022901, doi:10.1063/5.0184710.

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Magnetopause crossing of 16 October 2015

    >>> tint = ["2015-10-16T13:05:30", "2015-10-16T13:06:30"]
    >>> tint_long = pyrf.extend_tint(tint, [-60, 60])
    >>> ids = range(1, 5)
    >>> r_mms = [mms.get_data("r_gse_mec_srvy_l2", tint_long, i) for i in ids]
    >>> b_mms = [mms.get_data("b_gse_fgm_brst_l2", tint, i) for i in ids]
    >>> e_mms = [mms.get_data("e_gse_edp_brst_l2", tint, i) for i in ids]

    Ion moments

    >>> n_mms = [mms.get_data("ni_fpi_brst_l2", tint, i) for i in ids]
    >>> v_mms = [mms.get_data("vi_gse_fpi_brst_l2", tint, i) for i in ids]
    >>> p_mms = [mms.get_data("pi_gse_fpi_brst_l2", tint, i) for i in ids]
    >>> drifts = pyrf.c_4_drifts_fluid(
    ...     r_mms, e_mms, b_mms, n_mms, v_mms, p_mms, "ions"
    ... )

    """

    # Charge (C, signed) and mass (kg), and the common coordinate system of
    # the inputs (checked)
    charge = constants.elementary_charge * _species_charge(species)
    mass = _species_mass(species)
    frame = _check_frames(
        {"r_mms": r_mms, "e_mms": e_mms, "b_mms": b_mms, "v_mms": v_mms, "p_mms": p_mms}
    )

    # The factors assume positions in km, B in nT, n in cm^-3, V in km/s and
    # P in nPa (E in mV/m, checked by e_vxb)
    _check_units(r_mms[0], "km", "r_mms")
    _check_units(b_mms[0], "nT", "b_mms")
    _check_units(n_mms[0], "cm^-3", "n_mms")
    _check_units(v_mms[0], "km/s", "v_mms")
    _check_units(p_mms[0], "nPa", "p_mms")

    # Everything on the time line of the moments of the first spacecraft
    ref = n_mms[0]
    b_mms = [resample(b_xyz, ref) for b_xyz in b_mms]
    e_mms = [resample(e_xyz, ref) for e_xyz in e_mms]
    n_mms = [resample(n_s, ref) for n_s in n_mms]
    v_mms = [resample(v_xyz, ref) for v_xyz in v_mms]
    p_mms = [resample(p_xyz, ref) for p_xyz in p_mms]

    # Gyrotropic and agyrotropic parts of the pressure at each spacecraft
    p_cgl = [dec_cgl(p_xyz, b_xyz) for p_xyz, b_xyz in zip(p_mms, b_mms)]
    p_para = 1e-9 * avg_4sc([p_s[0] for p_s in p_cgl]).data
    p_perp_mms = [p_s[1] for p_s in p_cgl]
    p_perp = 1e-9 * avg_4sc(p_perp_mms).data

    # Field (T), density (m^-3) and bulk velocity (km/s) at the barycentre
    b_avg = 1e-9 * np.asarray(avg_4sc(b_mms).data, dtype=np.float64)
    b_sq = np.sum(b_avg**2, axis=1)[:, None]
    n_avg = 1e6 * np.asarray(avg_4sc(n_mms).data, dtype=np.float64)[:, None]
    v_avg = avg_4sc(v_mms)

    # Gradient of p_perp and divergence of Pi (Pa/m), curvature (1/m)
    grad_p_perp = 1e-12 * c_4_grad(r_mms, p_perp_mms, "grad").data
    div_pi = 1e-12 * c_4_grad(r_mms, [p_s[2] for p_s in p_cgl], "div").data
    curv_b = 1e-3 * c_4_grad(r_mms, b_mms, "curv").data

    # Convective derivative of the bulk velocity (m/s^2)
    du_dt = 1e3 * c_4_ddt(r_mms, v_mms, v_mms, flag="convective").data

    # Drifts in m/s (E x B in km/s)
    _check_units(e_mms[0], "mV/m", "e_mms")
    v_exb = e_vxb(avg_4sc(e_mms), avg_4sc(b_mms), "exb")
    v_dia = np.cross(b_avg, grad_p_perp) / (charge * n_avg * b_sq)
    v_curv = (p_para - p_perp)[:, None] * np.cross(b_avg, curv_b)
    v_curv /= charge * n_avg * b_sq
    v_agyro = np.cross(b_avg, div_pi) / (charge * n_avg * b_sq)
    v_pol = mass * np.cross(b_avg, du_dt) / (charge * b_sq)

    # Perpendicular bulk velocity at the barycentre (km/s)
    b_hat = b_avg / np.sqrt(b_sq)
    u_perp = v_avg.data - np.sum(v_avg.data * b_hat, axis=1)[:, None] * b_hat

    drifts = {
        "exb": np.asarray(v_exb.data, dtype=np.float64),
        "dia": 1e-3 * v_dia,
        "curv": 1e-3 * v_curv,
        "agyro": 1e-3 * v_agyro,
        "pol": 1e-3 * v_pol,
    }
    drifts["total"] = sum(drifts.values())
    drifts["u_perp"] = u_perp

    attrs = {"UNITS": "km/s", **_frame_attrs(frame)}

    out = xr.Dataset(
        {name: (["time", "comp"], data, attrs) for name, data in drifts.items()},
        coords={"time": ref.time.data, "comp": ["x", "y", "z"]},
        attrs={"species": species, "charge": _species_charge(species)},
    )

    return out
