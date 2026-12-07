#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from typing import Literal

# 3rd party imports
import numpy as np
import xarray as xr
from xarray import DataArray, Dataset

# Local imports
from pyrfu._core.frames import _check_frame_is

from ..pyrf.calc_fs import calc_fs
from ..pyrf.cotrans import J2000_UT_UNIX, _triang, cotrans
from ..pyrf.datetime642unix import datetime642unix
from ..pyrf.resample import resample
from ..pyrf.ts_vec_xyz import ts_vec_xyz


def _transformation_matrix(spin_axis: np.ndarray, direction: int) -> np.ndarray:
    r"""Return transformation matrix from DSL to GSE.

    Parameters
    ----------
    spin_axis : numpy.ndarray
        Spin axis.
    direction : {-1, 1}
        Direction of the transformation.

    Returns
    -------
    numpy.ndarray
        Transformation matrix.
        ``COORDINATE_SYSTEM`` is set to "GSE" (direction 1) or "DSL"
        (direction -1).

    Raises
    ------
    ValueError
        If direction is not -1 or 1.

    """

    # The rotation assumes a unit spin axis
    spin_axis = spin_axis / np.linalg.norm(spin_axis, axis=1, keepdims=True)
    r_x, r_y, r_z = [spin_axis[:, i] for i in range(3)]

    fact = 1.0 / np.sqrt(r_y**2 + r_z**2)
    out = np.zeros((len(fact), 3, 3))
    out[:, 0, :] = np.transpose(
        np.stack(
            [
                fact * (r_y**2 + r_z**2),
                -fact * r_x * r_y,
                -fact * r_x * r_z,
            ],
        ),
    )

    out[:, 1, :] = np.transpose(
        np.stack([0.0 * fact, fact * r_z, -fact * r_y]),
    )

    out[:, 2, :] = np.transpose(np.stack([r_x, r_y, r_z]))

    if direction == 1:
        out = np.transpose(out, [0, 2, 1])
    elif direction == -1:
        out = np.transpose(out, [0, 1, 2])
    else:
        raise ValueError("Direction must be either 1 or -1.")

    return out


def _precession_j2000(time: np.ndarray) -> np.ndarray:
    r"""Precession matrices from GEI J2000 to GEI of the mean equinox of date
    (the GEI of cotrans) at the times time: IAU 1976 angles (Lieske et al.
    1977)."""

    # Julian centuries since J2000 (TT - UT, about a minute, is negligible)
    t_c = (datetime642unix(time) - J2000_UT_UNIX) / (86400.0 * 36525.0)

    # Angles zeta_A, z_A and theta_A (deg)
    zeta = (2306.2181 + (0.30188 + 0.017998 * t_c) * t_c) * t_c / 3600.0
    z_a = (2306.2181 + (1.09468 + 0.018203 * t_c) * t_c) * t_c / 3600.0
    theta = (2004.3109 - (0.42665 + 0.041833 * t_c) * t_c) * t_c / 3600.0

    # R3(-z_A) R2(theta_A) R3(-zeta_A), with _triang(a, 1) = R2(-a)
    out = _triang(-z_a, 2) @ _triang(-theta, 1) @ _triang(-zeta, 2)

    return out


def _spin_axis_gei(defatt: Dataset, axis: str) -> DataArray:
    r"""Time series of the spin axis in GEI (of the mean equinox of date, as
    cotrans) from the right ascension and declination of DEFATT (GEI J2000):
    the body z axis (z_ra, z_dec) or the angular momentum (l_ra, l_dec).
    Shared by dsl2gse, dsl2gsm and rotate_tensor."""

    if axis not in ("z", "l"):
        raise ValueError(f'axis must be "z" or "l", not {axis!r}')

    r_a = np.deg2rad(np.asarray(defatt[f"{axis}_ra"].data, dtype=np.float64))
    dec = np.deg2rad(np.asarray(defatt[f"{axis}_dec"].data, dtype=np.float64))
    vec = np.transpose(
        np.vstack([np.cos(dec) * np.cos(r_a), np.cos(dec) * np.sin(r_a), np.sin(dec)])
    )

    # From J2000 to the mean equinox of date
    vec = np.einsum("kij,kj->ki", _precession_j2000(defatt.time.data), vec)

    return ts_vec_xyz(defatt.time.data, vec)


def dsl2gse(
    inp: DataArray,
    defatt: Dataset | np.ndarray,
    direction: Literal[1, -1] = 1,
    *,
    axis: Literal["z", "l"] = "z",
):
    r"""Transform time series from MMS's DSL to GSE.

    Parameters
    ----------
    inp : DataArray
        Input time series to convert.
    defatt : Dataset or numpy.ndarray
        Spacecraft attitude (DEFATT), or the spin axis in GSE as a 3-vector
        (normalised internally).
    direction : {1, -1}, Optional
        Direction of transformation. By convention: +1 DSL -> GSE, -1 GSE -> DSL.
        Default is 1.
    axis : {"z", "l"}, Optional
        Axis of DEFATT taken as the spin axis: the body z axis ("z", z_ra and
        z_dec), as irfu-matlab mms_dsl2gse, or the angular momentum ("l",
        l_ra and l_dec), the z axis of DMPA (MMS CMAD): for a day of FGM
        DMPA survey data of MMS1 (2017-07-06), the median difference from the
        GSE data of the files is 1.2e-3 of B with "z" and 5.8e-5 with "l".
        Default is "z". Not used when `defatt` is a 3-vector.

    Returns
    -------
    out : xarray.DataArray
        Time series of the input field in the new coordinates systems.

    Raises
    ------
    TypeError
        If defatt is not a Dataset or a numpy.ndarray.
    ValueError
        If axis is not "z" or "l", or if inp is labelled with another
        coordinate system than DSL (DMPA, DBCS) for direction 1, or GSE for
        direction -1 (``COORDINATE_SYSTEM``).

    Notes
    -----
    The right ascension and declination of DEFATT are in GEI J2000 (ECI,
    [1]_ sections 3.2-3.4), while the transformations of `pyrfu.pyrf.cotrans`
    hold in GEI of the mean equinox of date [2]_: the spin axis is precessed
    to the mean equinox of date (IAU 1976 [3]_) before the transformation to
    GSE, as in the MEC coordinate transformations, whose ECI to GSE rotations
    agree with those of pyrfu to 4-9e-5 rad (2016-2023). irfu-matlab
    mms_dsl2gse does not precess it: its spin axis is off by the precession
    since 2000 (4.3e-3 rad in 2017) times the sine of the angle between the
    spin axis and the ecliptic pole, about 2e-4 rad (for the day above with
    axis "l", the median difference from the FGM GSE data is 2.2e-4 of B
    without the precession and 5.8e-5 with it).

    DSL has x in the plane of the spin axis and the direction of the Sun,
    here the direction from the Earth (x of GSE), as in irfu-matlab. The FGM
    GSE data use the direction from the spacecraft ([1]_ section 3.4.2),
    which differs by about
    :math:`|r_\perp|/1~\mathrm{AU}` (up to 1e-3 rad at 25 R_E), a rotation
    about the spin axis: for a day of DMPA survey data with axis "l", the
    median difference from the FGM GSE data is 5.8e-5, 4.4e-4 and 1.4e-4 of
    B (MMS1 2017-07-06 at 24 R_E, MMS1 2019-09-14 at 19 R_E, MMS2 2016-01-07
    at 11 R_E), and 2.0e-5, 2.1e-5 and 7.0e-5 with the direction from the
    spacecraft.

    References
    ----------
    .. [1]  Burch, J. L., et al. (2024), Magnetospheric Multiscale (MMS) -
            Calibration and Measurement Algorithms Document (CMAD),
            Revision 4, Space Physics Data Facility,
            doi: https://doi.org/10.48322/VSHD-SV21

    .. [2]  Hapgood, M. A. (1995), Space physics coordinate transformations:
            the role of precession, Annales Geophysicae, 13, 713-716,
            doi: https://doi.org/10.1007/s00585-995-0713-8

    .. [3]  Lieske, J. H., Lederle, T., Fricke, W., & Morando, B. (1977),
            Expressions for the precession quantities based upon the IAU
            (1976) system of astronomical constants, Astronomy and
            Astrophysics, 58, 1-16.

    Examples
    --------
    >>> from pyrfu.mms import get_data, load_ancillary, dsl2gse

    Define time interval

    >>> tint = ["2015-05-09T14:00:000", "2015-05-09T17:59:590"]

    Load magnetic field in spacecraft coordinates

    >>> b_xyz = get_data("b_dmpa_fgm_brst_l2", tint, 1)

    Load spacecraft attitude

    >>> defatt = load_ancillary("defatt", tint, 1)

    Transform magnetic field to GSE

    >>> b_gse = dsl2gse(b_xyz, defatt)

    """

    # The input in the coordinate system of the transformation (checked)
    if direction == 1:
        _check_frame_is(inp, ["despun"], "inp")
    else:
        _check_frame_is(inp, ["gse"], "inp")

    if isinstance(defatt, xr.Dataset):
        sax_gse = cotrans(_spin_axis_gei(defatt, axis), "gei>gse")
        spin_ax_gse = resample(sax_gse, inp, f_s=calc_fs(inp))
        spin_axis = spin_ax_gse.data

    elif isinstance(defatt, np.ndarray) and len(defatt) == 3:
        spin_axis = np.atleast_2d(defatt)

    else:
        raise TypeError("DEFATT/SAX input must be xarray.Dataset or vector")

    # Compute transformation matrix
    transf_mat = _transformation_matrix(spin_axis, direction)

    out_data = np.einsum("kji,ki->kj", transf_mat, inp.data)

    out = inp.copy()
    out.data = out_data

    if direction == 1:
        out.attrs["COORDINATE_SYSTEM"] = "GSE"
    else:
        out.attrs["COORDINATE_SYSTEM"] = "DSL"

    return out
