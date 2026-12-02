#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from collections.abc import Sequence

# 3rd party imports
import numpy as np
from scipy import constants
from xarray import DataArray

# Local imports
from pyrfu._core.frames import _check_frames, _frame_attrs
from pyrfu._core.units import _check_units
from pyrfu.pyrf.avg_4sc import avg_4sc
from pyrfu.pyrf.c_4_grad import _derivative, _to_ts
from pyrfu.pyrf.c_4_k import c_4_k
from pyrfu.pyrf.cross import cross
from pyrfu.pyrf.resample import resample


def c_4_j(
    r_list: Sequence[DataArray], b_list: Sequence[DataArray]
) -> tuple[DataArray, DataArray, DataArray, DataArray, DataArray, DataArray]:
    r"""Calculate the current density using the four spacecraft technique.

    Computes the current density :math:`J` using the four spacecraft
    technique [1]_, the divergence of the magnetic field
    :math:`\nabla \cdot B`, magnetic field at the center of
    mass of the tetrahedron, :math:`J \times B`
    force, part of the divergence of stress associated with
    curvature :math:`\nabla.T_{shear}` and gradient of
    the magnetic pressure :math:`\nabla P_b`. Where :

    .. math::

        J = \frac{\nabla \times B}{\mu_0}

        J \times B = \nabla.T_{shear} - \nabla P_b

        \nabla.T_{shear} = \frac{(B.\nabla) B}{\mu_0}

        \nabla P_b = \nabla \frac{B^2}{2\mu_0}

    The divergence of the magnetic field is current density units as
    it shows the error on the estimation of the current density [2]_ .

    Parameters
    ----------
    r_list : list of DataArray
        Time series of the spacecraft position [km].
    b_list : list of DataArray
        Time series of the magnetic field [nT].

    Returns
    -------
    j : DataArray
        Time series of the current density [A.m^{-2}], for r_list in km and
        b_list in nT (a warning for other ``UNITS``), as the other outputs.
    div_b : DataArray
        Time series of the divergence of the magnetic field [A.m^{-2}].
    b_avg : DataArray
        Time series of the magnetic field at the center of mass of the
        tetrahedron, sampled at 1st SC time steps [nT].
    jxb : DataArray
        Time series of the :math:`J \times B` force [T A m^{-2}] = [N m^{-3}].
    div_t_shear : DataArray
        Time series of the part of the divergence of stress associated
        with curvature [T A m^{-2}].
    div_pb : DataArray
        Time series of the gradient of the magnetic pressure [T A m^{-2}].

    Raises
    ------
    TypeError
        If r_list or b_list is not a list or a tuple.
    ValueError
        If r_list or b_list doesn't contain the 4 spacecraft, or if the
        inputs are in different coordinate systems (``COORDINATE_SYSTEM``).

    See also
    --------
    pyrfu.pyrf.c_4_k : Calculates reciprocal vectors in barycentric
                            coordinates.
    pyrfu.pyrf.c_4_grad : Calculate gradient of physical field using 4
                            spacecraft technique.

    References
    ----------
    .. [1]	Dunlop, M. W., A. Balogh, K.-H. Glassmeier, and P. Robert
            (2002a), Four-point Cluster application of magnetic field
            analysis tools: The Curl- ometer, J. Geophys. Res.,
            107(A11), 1384, doi : https://doi.org/10.1029/2001JA005088.

    .. [2]	Robert, P., et al. (1998), Accuracy of current determination,
            in Analysis Methods for Multi-Spacecraft Data, edited by G.
            Paschmann and P. W. Daly, pp. 395–418, Int. Space Sci. Inst.,
            Bern. url : https://www.issibern.ch/PDF-Files/analysis_methods_1_1a.pdf

    Examples
    --------
    >>> import numpy as np
    >>> from pyrfu import mms, pyrf

    Time interval

    >>> tint = ["2019-09-14T07:54:00.000", "2019-09-14T08:11:00.000"]

    Spacecraft indices

    >>> mms_list = np.arange(1,5)

    Load magnetic field and spacecraft position

    >>> b_mms = [mms.get_data("b_gse_fgm_srvy_l2", tint, i) for i in mms_list]
    >>> r_mms = [mms.get_data("r_gse_mec_srvy_l2", tint, i) for i in mms_list]

    Compute current density, divergence of b, etc. using curlometer technique

    >>> j_xyz, _, b_xyz, _, _, _ = pyrf.c_4_j(r_mms, b_mms)

    """

    # Check inputs
    for name, inp in [("r_list", r_list), ("b_list", b_list)]:
        if not isinstance(inp, (list, tuple)):
            raise TypeError(f"{name} must be a list or a tuple")

        if len(inp) != 4:
            raise ValueError(f"{name} must contain the 4 spacecraft")

    # Time series of vectors (the errors of c_4_grad)
    if not all(isinstance(inp, DataArray) for inp in [*r_list, *b_list]):
        raise TypeError("All elements of r_list and b_list must be xarray.DataArray")

    if b_list[0].ndim != 2:
        raise ValueError("b_list must be time series of vectors (time, 3)")

    # The common coordinate system of the inputs (checked)
    frame = _check_frames({"r_list": r_list, "b_list": b_list})

    # The factors assume positions in km and fields in nT
    _check_units(r_list[0], "km", "r_list")
    _check_units(b_list[0], "nT", "b_list")

    # Magnetic field at the center of the tetrahedron [nT]
    b_avg = avg_4sc(b_list)

    # Positions and fields at the times of the first field and the reciprocal
    # vectors, once for the three derivatives, as c_4_grad
    r_list = [resample(r, b_list[0]) for r in r_list]
    b_list = [resample(b, b_list[0]) for b in b_list]
    k_s = np.stack([k.data for k in c_4_k(r_list)])
    b_s = np.stack([b.data for b in b_list])
    time = b_list[0].time

    # Estimate divB/mu0. unit is A/m2
    div_b = _to_ts(_derivative(k_s, b_s, "div"), time)
    div_b.data *= 1.0e-3 * 1e-9 / constants.mu_0

    # estimate current j [A/m2]
    j = _to_ts(_derivative(k_s, b_s, "curl"), time)
    j.data *= 1.0e-3 * 1e-9 / constants.mu_0

    # estimate jxB force [T A/m2]
    jxb = cross(j, b_avg)
    jxb.data *= 1e-9

    # estimate divTshear = (1/muo) (B*div)B [T A/m2], with B at the center of
    # mass of the resampled fields, as c_4_grad
    b_avg_s = avg_4sc(b_list).data
    div_t_shear = _to_ts(_derivative(k_s, b_s, "bdivb", b_avg_s), time)
    div_t_shear.data *= 1.0e-3 * 1e-9 * 1e-9 / constants.mu_0

    # estimate divPb = (1/muo) grad (B^2/2) = divTshear-jxB
    div_pb = div_t_shear.copy()
    div_pb.data -= jxb.data

    # SI units, the vectors in the common coordinate system
    div_b.attrs["UNITS"] = "A/m^2"

    for out, units in zip(
        [j, jxb, div_t_shear, div_pb], ["A/m^2", "N/m^3", "N/m^3", "N/m^3"]
    ):
        out.attrs = {"UNITS": units, **_frame_attrs(frame)}

    return j, div_b, b_avg, jxb, div_t_shear, div_pb
