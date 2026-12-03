#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from collections.abc import Sequence

# 3rd party imports
import numpy as np
import xarray as xr
from xarray import DataArray, Dataset

# Local imports
from pyrfu._core.frames import _check_frames, _frame_attrs
from pyrfu._core.species import _species_charge
from pyrfu._core.units import _check_units

from .avg_4sc import avg_4sc
from .c_4_grad import c_4_grad
from .calc_dt import calc_dt
from .e_vxb import e_vxb
from .norm import norm
from .resample import resample


def _energy(w_s, ref, name):
    r"""Energy (eV) at the times of ref, (time, 1) for a time series."""

    if isinstance(w_s, xr.DataArray):
        _check_units(w_s, "eV", name)
        return resample(w_s, ref).data.astype(np.float64)[:, None]

    return float(w_s)


def c_4_drifts_gc(
    r_mms: Sequence[DataArray],
    e_mms: Sequence[DataArray],
    b_mms: Sequence[DataArray],
    species: str,
    *,
    w_perp: float | DataArray = 1e3,
    w_para: float | DataArray = 1e3,
) -> Dataset:
    r"""Guiding-centre drifts of a particle at the barycentre of the four
    spacecraft: the E x B, gradient and curvature drifts [1]_

    .. math::

        \mathbf{v}_E = \frac{\mathbf{E} \times \mathbf{B}}{B^2}, \quad
        \mathbf{v}_{\nabla B} = \frac{W_\perp}{q}
        \frac{\mathbf{B} \times \nabla B}{B^3}, \quad
        \mathbf{v}_\kappa = \frac{2 W_\parallel}{q}
        \frac{\mathbf{B} \times \boldsymbol{\kappa}}{B^2},

    with :math:`W_\perp` and :math:`W_\parallel` the perpendicular and
    parallel kinetic energies of the particle, :math:`q` its charge and
    :math:`\boldsymbol{\kappa} = (\mathbf{b} \cdot \nabla) \mathbf{b}` the
    curvature of the field.

    Parameters
    ----------
    r_mms : list of xarray.DataArray
        Time series of the positions of the four spacecraft (km).
    e_mms : list of xarray.DataArray
        Time series of the electric field at the four spacecraft (mV/m), in
        the coordinate system of the positions.
    b_mms : list of xarray.DataArray
        Time series of the magnetic field at the four spacecraft (nT), in
        the coordinate system of the positions.
    species : str
        Species, giving the charge: "ions" (protons), "electrons", "alphas"
        (He2+), "helium+", "oxygen+" or "oxygen++".
    w_perp : float or xarray.DataArray, Optional
        Perpendicular kinetic energy of the particle (eV), a value or a time
        series. Default is 1 keV.
    w_para : float or xarray.DataArray, Optional
        Parallel kinetic energy of the particle (eV), a value or a time
        series. Default is 1 keV.

    Returns
    -------
    xarray.Dataset
        * exb : the E x B drift (time, comp).
        * grad : the gradient drift (time, comp).
        * curv : the curvature drift (time, comp).

        In km/s, in the coordinate system of the inputs, on the time line of
        the magnetic field of the first spacecraft, or on that of w_perp or
        w_para if sampled more slowly; the attributes give the species and
        its charge (elementary charges).

    Raises
    ------
    ValueError
        If species is not one of the above, or if the inputs are in different
        coordinate systems (``COORDINATE_SYSTEM``).

    See Also
    --------
    pyrfu.pyrf.c_4_grad, pyrfu.pyrf.e_vxb, pyrfu.pyrf.dec_cgl

    Notes
    -----
    The drifts are those of a guiding centre, to first order in the ratio of
    the gyroradius to the scale of the field and of the gyrofrequency to the
    frequency of its variations. The fields are the averages of the four
    spacecraft, and the gradient of :math:`|\mathbf{B}|` and the curvature
    are those of a field varying linearly over the tetrahedron
    (``c_4_grad``): the structure must be larger than the spacecraft
    separation. The gradient and curvature drifts have the sign of the
    charge, the E x B drift does not depend on the species.

    For the mean drifts of a bi-Maxwellian distribution, w_perp is the
    perpendicular temperature and w_para half the parallel one (eV), the
    mean of :math:`W_\perp` and of :math:`W_\parallel` over the
    distribution. A time series slower than the magnetic field (e.g. FPI
    temperatures) sets the time line: the fields are averaged onto it.

    References
    ----------
    .. [1] Northrop, T. G. (1963), Adiabatic charged-particle motion, Rev.
           Geophys., 1, 283-304, doi:10.1029/RG001i003p00283.

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Magnetopause crossing of 16 October 2015

    >>> tint = ["2015-10-16T13:05:30", "2015-10-16T13:06:30"]
    >>> tint_long = pyrf.extend_tint(tint, [-60, 60])
    >>> r_mms = [mms.get_data("r_gse_mec_srvy_l2", tint_long, i) for i in range(1, 5)]
    >>> b_mms = [mms.get_data("b_gse_fgm_brst_l2", tint, i) for i in range(1, 5)]
    >>> e_mms = [mms.get_data("e_gse_edp_brst_l2", tint, i) for i in range(1, 5)]

    Mean drifts of the ions, from the temperatures of MMS1

    >>> t_gse_i = mms.get_data("ti_gse_fpi_brst_l2", tint, 1)
    >>> t_para_i, t_perp_i, _ = pyrf.dec_cgl(t_gse_i, b_mms[0])
    >>> drifts = pyrf.c_4_drifts_gc(
    ...     r_mms, e_mms, b_mms, "ions", w_perp=t_perp_i, w_para=t_para_i / 2
    ... )

    """

    # Charge (elementary charges, signed), and the common coordinate system
    # of the inputs (checked)
    charge = _species_charge(species)
    frame = _check_frames({"r_mms": r_mms, "e_mms": e_mms, "b_mms": b_mms})

    # The factors assume positions in km, E in mV/m and B in nT
    _check_units(r_mms[0], "km", "r_mms")
    _check_units(b_mms[0], "nT", "b_mms")

    # Time line: that of the field, or that of the slowest energy
    ref = b_mms[0]

    for w_s in (w_perp, w_para):
        if isinstance(w_s, xr.DataArray) and calc_dt(w_s) > calc_dt(ref):
            ref = w_s

    b_mms = [resample(b_xyz, ref) for b_xyz in b_mms]
    e_mms = [resample(e_xyz, ref) for e_xyz in e_mms]
    w_perp_data = _energy(w_perp, ref, "w_perp")
    w_para_data = _energy(w_para, ref, "w_para")

    # Field at the barycentre, gradient of its magnitude and curvature
    b_avg = np.asarray(avg_4sc(b_mms).data, dtype=np.float64)
    b_abs = np.linalg.norm(b_avg, axis=1, keepdims=True)
    grad_b = c_4_grad(r_mms, [norm(b_xyz) for b_xyz in b_mms], "grad").data
    curv_b = c_4_grad(r_mms, b_mms, "curv").data

    # E x B drift
    _check_units(e_mms[0], "mV/m", "e_mms")
    v_exb = e_vxb(avg_4sc(e_mms), avg_4sc(b_mms), "exb")

    # W / q in V, B in nT and gradients per km: 1e3 for km/s
    v_grad = 1e3 * (w_perp_data / charge) * np.cross(b_avg, grad_b) / b_abs**3
    v_curv = 1e3 * (2 * w_para_data / charge) * np.cross(b_avg, curv_b) / b_abs**2

    attrs = {"UNITS": "km/s", **_frame_attrs(frame)}

    out = xr.Dataset(
        {
            "exb": (["time", "comp"], v_exb.data, attrs),
            "grad": (["time", "comp"], v_grad, attrs),
            "curv": (["time", "comp"], v_curv, attrs),
        },
        coords={"time": ref.time.data, "comp": ["x", "y", "z"]},
        attrs={"species": species, "charge": charge},
    )

    return out
