#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import logging
import os
import warnings

# 3rd party imports
import numba
import numpy as np
import xarray as xr
from scipy import fft

# Local imports
from pyrfu._core.frames import _check_frames
from pyrfu._core.time import _unix
from pyrfu._core.units import _check_same_units, _check_units, _power, _ratio, _units
from pyrfu.pyrf.calc_fs import calc_fs
from pyrfu.pyrf.cart2sph import cart2sph
from pyrfu.pyrf.convert_fac import convert_fac
from pyrfu.pyrf.resample import resample
from pyrfu.pyrf.ts_tensor_xyz import ts_tensor_xyz
from pyrfu.pyrf.ts_time import ts_time
from pyrfu.pyrf.ts_vec_xyz import ts_vec_xyz
from pyrfu.pyrf.unix2datetime64 import unix2datetime64

logger = logging.getLogger(__name__)


def _checksampling(e_xyz, db_xyz, b_xyz, b_bgd, flag_no_resamp):
    # Only with E
    fs_e, fs_b = [calc_fs(e_xyz), calc_fs(db_xyz)]

    resample_b_options = {"f_s": fs_b}

    if flag_no_resamp:
        if fs_e != fs_b:
            raise ValueError(
                "no_resample needs E and delta_b at the same sampling frequency"
            )

        fs_ = fs_e
    elif fs_b > 1.5 * fs_e:
        e_xyz = resample(e_xyz, db_xyz, **resample_b_options)
        b_bgd = resample(b_bgd, db_xyz, **resample_b_options)

        fs_ = fs_b
        logger.info("Interpolating e to b")
    elif fs_e > 1.5 * fs_b:
        db_xyz = resample(db_xyz, e_xyz)
        b_bgd = resample(b_bgd, e_xyz)

        fs_ = fs_e
        logger.info("Interpolating b to e")
    elif fs_e == fs_b and len(e_xyz) == len(db_xyz):
        fs_ = fs_e
    else:
        fs_ = 2 * fs_e
        start_time = np.max([_unix(e_xyz.time.data)[0], _unix(db_xyz.time.data)[0]])
        end_time = np.min([_unix(e_xyz.time.data)[-1], _unix(db_xyz.time.data)[-1]])

        nt = np.floor((end_time - start_time) * fs_).astype(np.int64)

        t = np.linspace(start_time, end_time, nt)

        t = ts_time(t)

        e_xyz = resample(e_xyz, t)
        b_bgd = resample(b_bgd, t)
        b_xyz = resample(b_xyz, t)
        db_xyz = resample(db_xyz, t)

        logger.info("Interpolating b and e to 2x e sampling")

    return e_xyz, db_xyz, b_xyz, b_bgd, fs_


def _freq_int(freq_int, delta_b):
    # Whether freq_int is "pc35" (the only use of the flags of the ranges)
    start_time, end_time = _unix(delta_b.time.data)[[0, -1]]
    is_pc35 = isinstance(freq_int, str) and freq_int.lower() == "pc35"
    freq_int_in = freq_int

    if isinstance(freq_int, str):
        if freq_int.lower() == "pc35":
            freq_int = [0.002, 0.1]

            delta_t = 60  # local
        else:
            freq_int = [0.1, 5.0]

            delta_t = 1  # local

        fs_out = 1 / delta_t
    else:
        if freq_int[1] >= freq_int[0]:
            fs_out = freq_int[1] / 5

            delta_t = 1 / fs_out  # local
        else:
            raise ValueError("FREQ_INT must be [f_min f_max], f_min<f_max")

    if isinstance(freq_int_in, str):
        # MATLAB: tint = round(dB([1 end],1)) (pc12) or round(.../60)*60 (pc35)
        start_time = np.round(start_time / delta_t) * delta_t
        end_time = np.round(end_time / delta_t) * delta_t

    n_steps = int(np.floor((end_time - start_time) / delta_t + 1e-9))

    out_time = start_time + delta_t * np.arange(n_steps + 1, dtype=np.float64)
    out_time += delta_t / 2.0
    out_time = out_time[:-1]

    return is_pc35, freq_int, fs_out, out_time


@numba.jit(cache=True, nogil=True, parallel=True, nopython=True, fastmath=False)
def _average_data(data=None, x=None, y=None, av_window=None):
    # average data with time x to time y using window

    dtx, dty = [np.median(np.diff(x)), np.median(np.diff(y))]

    if av_window is None:
        av_window = dty

    dt2 = av_window / 2

    n_data_out = len(y)

    # Pad data with NaNs from each side
    n_point_to_add = int(np.ceil(dt2 / dtx))
    pad_nan = np.ones((n_point_to_add, data.shape[1]), dtype="complex128") * np.nan
    data_padded = np.vstack((pad_nan, data, pad_nan))

    # MATLAB: padTime = dtx*(1:nPointToAdd); the pad does NOT repeat
    # x(1)/x(end)
    x_pad_pref = x[0] - dtx * np.arange(n_point_to_add, 0, -1)
    x_pad_suff = x[-1] + dtx * np.arange(1, n_point_to_add + 1)
    x_padded = np.hstack((x_pad_pref, x, x_pad_suff))

    out = np.zeros((n_data_out, data.shape[1]), dtype="complex128")

    # MATLAB: x >= y(i)-dt2 & x < y(i)+dt2  -> searchsorted(side="left")
    il = np.searchsorted(x_padded, y - dt2)
    ir = np.searchsorted(x_padded, y + dt2)

    for i in numba.prange(len(y)):
        n_win = ir[i] - il[i]
        for j in range(data.shape[1]):
            n_ok = 0
            for k in range(il[i], ir[i]):
                if not np.isnan(data_padded[k, j]):
                    n_ok += 1
            # MATLAB FastNanMean: m(n < size(xx,1)*0.75) = NaN
            if n_ok == 0 or n_ok < 0.75 * n_win:
                out[i, j] = np.nan
            else:
                out[i, j] = np.nanmean(data_padded[il[i] : ir[i], j])

    return out


@numba.jit(cache=True, nogil=True, parallel=True, nopython=True, fastmath=False)
def _censure_plot(inp, idx_nan, censure, n_data, a_):
    out = inp.copy()

    for i in numba.prange(len(idx_nan) - 1):
        for j in range(len(a_)):
            if idx_nan[i] < idx_nan[i + 1]:
                out[int(max([i - censure[j], 0])) : i + 1, j] = np.nan

            if idx_nan[i] > idx_nan[i + 1]:
                out[i : int(min([i + censure[j] + 1, n_data])), j] = np.nan

    return out


def _censure_gaps(inp, idx_nan, censure):
    r"""_censure_plot of the (time, frequency, ...) array `inp`, the
    components of each frequency with its censure (one call per array)."""

    shape = inp.shape
    n_comp = int(np.prod(shape[2:], dtype=np.int64))
    out = _censure_plot(
        np.ascontiguousarray(inp.reshape(shape[0], -1)),
        idx_nan,
        np.repeat(censure, n_comp),
        shape[0],
        np.repeat(censure, n_comp),
    )
    return out.reshape(shape)


def _average_stacked(inp, in_time, out_time, av_window=None):
    r"""_average_data of the (time, ...) array `inp`, real part (one call per
    array)."""

    out = _average_data(
        np.ascontiguousarray(inp.reshape(inp.shape[0], -1)),
        in_time,
        out_time,
        av_window,
    )
    return out.reshape((len(out_time),) + inp.shape[1:])


def _trace_ratio(s_mat):
    r"""tr(S^2) / tr(S)^2 of the spectral matrices `s_mat` (time, n, n), NaN
    where tr(S) is NaN (the censured times, without warning)."""

    num = np.trace(np.matmul(s_mat, s_mat), axis1=1, axis2=2)
    den = np.trace(s_mat, axis1=1, axis2=2) ** 2
    out = np.full(num.shape, np.nan, dtype=num.dtype)
    np.divide(num, den, out=out, where=np.isfinite(den))
    return out


def _degree_of_polarization(s_mat, a_coef, b_coef):
    r"""sqrt(a tr(S^2) / tr(S)^2 - b), NaN where the ratio is NaN (without
    warning, also on Windows)."""

    ratio = _trace_ratio(s_mat)
    out = np.full(ratio.shape, np.nan, dtype=ratio.dtype)
    np.sqrt(a_coef * ratio - b_coef, out=out, where=np.isfinite(ratio))
    return out


def _polarization(wb, new_freq_mat, in_time, out_time, av_window, censure, matlab):
    r"""Polarization parameters of the magnetic wavelet coefficients `wb`
    (time, 3) at one frequency, averaged on `out_time` and censured at the
    edges: wave-vector polar and azimuthal angles (deg), planarity,
    ellipticity, 3D and 2D degrees of polarization (complex), (time, 6)."""

    n_data_out = len(out_time)
    s_mat = np.zeros((len(in_time), 3, 3), dtype="complex128")

    for i in range(3):
        for j in range(3):
            s_mat[:, i, j] = 2 * np.pi * (wb[:, i] * np.conj(wb[:, j])) / new_freq_mat

    s_mat_avg = _average_stacked(s_mat, in_time, out_time, av_window)

    censure_idx = np.hstack(
        [
            np.arange(np.min([censure, n_data_out])),
            np.arange(np.max([0, n_data_out - censure - 1]), n_data_out),
        ]
    )
    censure_idx = censure_idx.astype(np.int64)

    s_mat_avg[censure_idx, ...] = np.nan

    a_mat = np.zeros((n_data_out, 6, 3))
    w_mat, v_mat = [np.full((3, 3, n_data_out), np.nan) for _ in range(2)]

    a_mat[:, :3, :] = np.real(s_mat_avg)
    a_mat[:, 3:6, :] = -np.imag(s_mat_avg)

    # SVD of the matrices without NaN, all at once; NaN elsewhere
    valid = ~np.any(np.isnan(a_mat), axis=(1, 2))
    _, ww_, vv_ = np.linalg.svd(a_mat[valid], full_matrices=False)
    w_mat[..., valid] = ww_.T[None, ...]
    v_mat[..., valid] = np.transpose(vv_, [2, 1, 0])

    sign_kz = np.sign(v_mat[2, 2, :])
    v_mat[2, 2, :] = v_mat[2, 2, :] * sign_kz
    v_mat[1, 2, :] = v_mat[1, 2, :] * sign_kz
    v_mat[0, 2, :] = v_mat[0, 2, :] * sign_kz

    out = np.zeros((n_data_out, 6), dtype="complex128")

    out[:, 0] = np.rad2deg(
        np.abs(
            np.squeeze(
                np.arctan(
                    np.sqrt(v_mat[0, 2, :] ** 2 + v_mat[1, 2, :] ** 2) / v_mat[2, 2, :]
                )
            )
        )
    )
    out[:, 1] = np.rad2deg(np.squeeze(np.arctan2(v_mat[1, 2, :], v_mat[0, 2, :])))

    planarity = np.squeeze(1 - np.sqrt(w_mat[2, 2, :] / w_mat[0, 0, :]))
    planarity[censure_idx] = np.nan
    out[:, 2] = planarity

    ellipticity = np.squeeze(w_mat[1, 1, :] / w_mat[0, 0, :]) * np.sign(
        np.imag(s_mat_avg[:, 0, 1])
    )
    ellipticity[censure_idx] = np.nan
    out[:, 3] = ellipticity

    dop = _degree_of_polarization(s_mat_avg, 3 / 2, 1 / 2)
    dop[censure_idx] = np.nan
    out[:, 4] = dop

    v_mat_new = np.transpose(v_mat, [2, 0, 1])

    if matlab:
        # irf_ebsp.m: V*S*V' (rows of V, not the polarisation plane)
        s_mat_avg2dim = np.matmul(
            v_mat_new, np.matmul(s_mat_avg, np.transpose(v_mat_new, [0, 2, 1]))
        )
    else:
        # Projection onto the first two singular vectors: V' * S * V
        s_mat_avg2dim = np.matmul(
            np.transpose(v_mat_new, [0, 2, 1]), np.matmul(s_mat_avg, v_mat_new)
        )

    s_mat_avg = s_mat_avg2dim[:, :2, :2]

    dop2dim = _degree_of_polarization(s_mat_avg, 2, 1)
    dop2dim[censure_idx] = np.nan
    out[:, 5] = dop2dim

    return out


def _set_units(res, keys, units):
    r"""Sets UNITS on the outputs `keys` of `res` (none for None)."""
    if units is None:
        return

    for key in keys:
        res[key].attrs["UNITS"] = units


def _spectra_units(e_xyz, db_xyz):
    r"""Units of the B and E spectra (None for E without E). Warns when E is
    not in mV/m or delta_b not in nT, the units the Poynting flux assumes."""

    units_b = _ratio(_power(_units(db_xyz), 2), "Hz")

    if e_xyz is None:
        return units_b, None

    units_e = _ratio(_power(_units(e_xyz), 2), "Hz")
    _check_units(e_xyz, "mV/m", "e_xyz")
    _check_units(db_xyz, "nT", "db_xyz")

    return units_b, units_e


def ebsp(
    e_xyz,
    db_xyz,
    b_xyz,
    b_bgd,
    xyz,
    freq_int,
    *,
    polarization=False,
    no_resample=False,
    fac=True,
    de_dot_b0=False,
    full_b_db=False,
    nav=8,
    fac_matrix=None,
    m_width_coeff=1.0,
    matlab_dop2d=False,
):
    """Calculates wavelet spectra of E&B and Poynting flux using wavelets
    (Morlet wavelet). Also computes polarization parameters of B using SVD
    [7]_. SVD is performed on spectral matrices computed from the time series
    of B using wavelets and then averaged over a number of wave periods.

    Parameters
    ----------
    e_xyz : xarray.DataArray
        Time series of the wave electric field.
    db_xyz : xarray.DataArray
        Time series of the wave magnetic field.
    b_xyz : xarray.DataArray
        Time series of the high resolution background magnetic field used
        for E.B=0, resampled onto the time line of E and delta_b if needed.
    b_bgd : xarray.DataArray
        Time series of the background magnetic field used for field aligned
        coordinates.
    xyz : xarray.DataArray
        Time series of the position time series of spacecraft used for field
        aligned coordinates.
    freq_int : str or array_like
        Frequency interval (the strings case-insensitive, as irfu-matlab):
            * "pc12" : [0.1, 5.0]
            * "pc35" : [2e-3, 0.1]
            * [fmin, fmax] : arbitrary interval [fmin,fmax]

    Returns
    -------
    res : dict
        Dictionary with (None for what is not computed):
            * t : numpy.ndarray
                Times (datetime64[ns]).
            * f : numpy.ndarray
                Frequencies [Hz].
            * flagFac : bool or int
                True if the spectra are in field-aligned coordinates, 0
                otherwise.
            * bb_xxyyzzss : xarray.DataArray
                delta_b power spectrum with :
                    * [...,0] : x
                    * [...,1] : y
                    * [...,2] : z
                    * [...,3] : sum
            * ee_xxyyzzss : xarray.DataArray
                E power spectrum with :
                    * [...,0] : x
                    * [...,1] : y
                    * [...,2] : z
                    * [...,3] : sum
            * ee_ss : xarray.DataArray
                E power spectrum (xx+yy spacecraft coordinates, e.g. ISR2).
            * pf_xyz : xarray.DataArray
                Poynting flux (xyz) [uW/(m^2 Hz), for E in mV/m and delta_b
                in nT; a warning for other ``UNITS``].
            * pf_rtp : xarray.DataArray
                Poynting flux (r, theta, phi) [r in uW/(m^2 Hz), angles in
                degrees: no ``UNITS``, as they differ].
            * dop : xarray.DataArray
                3D degree of polarization.
            * dop2d : xarray.DataArray
                2D degree of polarization in the polarization plane.
            * planarity : xarray.DataArray
                Planarity of polarization.
            * ellipticity : xarray.DataArray
                Ellipticity of polarization ellipse.
            * k_tp : xarray.DataArray
                k-vector (theta, phi FAC) [angles in degrees].
            * full_b, b0, r : xarray.DataArray
                The b_xyz (delta_b with full_b_db), b_bgd and xyz inputs.

    Raises
    ------
    TypeError
        If e_xyz (when given), delta_b, full_b, b0 or xyz is not a DataArray,
        or freq_int not a str or array_like.
    ValueError
        If e_xyz is not a time series of vectors, if freq_int has not two
        elements or is not "pc12" or "pc35", if no_resample is set with E and
        delta_b at different sampling frequencies, or if the fields and the
        position are in different coordinate systems (``COORDINATE_SYSTEM``).

    Other Parameters
    ----------------
    polarization : bool
        Computes polarization parameters. Default False.
    no_resample : bool
        No resampling, E and delta_b are given at the same time line.
        Default False.
    fac : bool
        Uses FAC coordinate system (defined by b0 and optionally xyz),
        otherwise no coordinate system transformation is performed. Default
        True (irfu-matlab irf_ebsp transforms only with its 'fac' flag).
    de_dot_b0 : bool
        Computes dEz from delta_b dot B = 0, uses full_b. Default False.
    full_b_db : bool
        delta_b contains DC field. Default False.
    nav : int
        Number of wave periods to average Default 8.
    fac_matrix : xarray.DataArray or numpy.ndarray
        Rotation matrix to the FAC system, with the unit vectors perp1, perp2
        and par as rows: time series (n, 3, 3), or array on the times of
        delta_b (n, 3, 3), or constant (3, 3). Default None (from b0 and xyz).
    m_width_coeff : int or float
        Specify coefficient to multiple Morlet wavelet width by. Default 1.
    matlab_dop2d : bool
        Compute the 2D degree of polarization as irf_ebsp.m does (V S V^T),
        which is not the projection onto the polarization plane. Default
        False, i.e., V^T S V.

    See also
    --------
    pyrfu.pyrf.convert_fac : Transforms to a field-aligned coordinate.

    Notes
    -----
    The polarization parameters follow the SVD method of Santolík et al.
    (2003) [7]_ for the magnetic field. The spectral matrix S = 2 pi W W^H / f
    of its wavelet coefficients W is averaged over ``nav`` wave periods, and
    the real matrix [Re S; -Im S] (6 x 3) is decomposed into singular values
    w1 >= w2 >= w3:

    * k_tp: the wave normal, the singular vector of w3, with its sign chosen
      so that k_z >= 0 (polar angle theta between 0 and 90 deg, azimuth phi),
      in the frame of the spectra (field-aligned with ``fac``, z along B);
      NaN where it is not defined, planarity below 0.5 or absolute
      ellipticity below 0.2.
    * planarity: 1 - sqrt(w3 / w1), 1 for a polarization in a plane.
    * ellipticity: w2 / w1, the ratio of the axes of the polarization
      ellipse, positive for a rotation from x to y about z (right-handed
      about B with ``fac``, the sense of the electron gyration), negative in
      the other sense.
    * dop: degree of polarization, sqrt(3 / 2 tr(S^2) / tr(S)^2 - 1 / 2),
      and dop2d its 2D form, sqrt(2 tr(S^2) / tr(S)^2 - 1), of S projected
      onto the polarization plane (see ``matlab_dop2d``) (Samson 1973 [8]_).

    The times within the edges of the wavelet transform are NaN.

    This software was developed as part of the MAARBLE (Monitoring, Analyzing
    and Assessing Radiation Belt Energization and Loss) collaborative
    research project which has received funding from the European
    Community's Seventh Framework Programme (FP7-SPACE-2011-1) under grant
    agreement n. 284520.

    References
    ----------
    .. [7] 	Santolík, O., Parrot. M., and  Lefeuvre. F. (2003) Singular value
            decomposition methods for wave propagation analysis,Radio Sci.,
            38(1), 1010, doi : https://doi.org/10.1029/2000RS002523 .
    .. [8] Samson, J. C. (1973), Descriptions of the polarization states of
           vector processes: applications to ULF magnetic fields, Geophys. J.
           R. Astron. Soc., 34, 403-419,
           doi:10.1111/j.1365-246X.1973.tb02404.x.

    Examples
    --------
    >>> from pyrfu import mms, pyrf
    >>> # Time interval
    >>> tint_brst = ["2015-10-30T05:15:42.000", "2015-10-30T05:15:54.000"]
    >>> # Spacecraft index
    >>> mms_id = 3
    >>> # Load spacecraft position
    >>> tint_long = pyrf.extend_tint(tint_brst, [-100, 100])
    >>> r_xyz = mms.get_data("R_gse", tint_long, mms_id)
    >>> # Load background magnetic field, electric field and magnetic field
    fluctuations
    >>> b_xyz = mms.get_data("B_gse_fgm_brst_l2", tint_brst, mms_id)
    >>> e_xyz = mms.get_data("E_gse_edp_brst_l2", tint_brst, mms_id)
    >>> b_scm = mms.get_data("B_gse_scm_brst_l2", tint_brst, mms_id)
    >>> # Polarization analysis
    >>> options = dict(polarization=True, fac=True)
    >>> polarization = pyrf.ebsp(e_xyz, b_scm, b_xyz, b_xyz, r_xyz,
    >>>                          freq_int=[10, 4000], **options)

    """

    # Units of the spectra (the inputs are converted below); the Poynting flux
    # assumes E in mV/m and B in nT (10 / (4 pi) gives uW/m^2)
    units_b, units_e = _spectra_units(e_xyz, db_xyz)

    for name, inp in [("delta_b", db_xyz), ("full_b", b_xyz), ("b0", b_bgd)]:
        if not isinstance(inp, xr.DataArray):
            raise TypeError(f"{name} must be a DataArray")

    # E, if given, as a time series of vectors (2 components with de_dot_b0)
    if e_xyz is not None:
        if not isinstance(e_xyz, xr.DataArray):
            raise TypeError("e_xyz must be a DataArray")

        if e_xyz.ndim != 2:
            raise ValueError("e_xyz must be a time series of vectors")

    if not isinstance(freq_int, (list, np.ndarray, str)):
        raise TypeError("freq_int must be a string or array_like")

    if isinstance(freq_int, (list, np.ndarray)):
        if len(freq_int) != 2:
            raise ValueError("freq_int list must contain two elements")
    elif freq_int.lower() not in ["pc12", "pc35"]:
        raise ValueError("string freq_int must be pc12 or pc35")

    # The fields and the position in one coordinate system (checked)
    _check_frames(
        {"e_xyz": e_xyz, "delta_b": db_xyz, "full_b": b_xyz, "b0": b_bgd, "xyz": xyz}
    )

    # Compute magnetic field fluctuations sampling frequency
    fs_b = calc_fs(db_xyz)

    # Below which we cannot apply E*B=0
    angle_b_elevation_max = 15.0

    want_ee = e_xyz is not None

    res = {
        "t": None,
        "f": None,
        "flagFac": 0,
        "bb_xxyyzzss": None,
        "ee_xxyyzzss": None,
        "ee_ss": None,
        "pf_xyz": None,
        "pf_rtp": None,
        "dop": None,
        "dop2d": None,
        "planarity": None,
        "ellipticity": None,
        "k_tp": None,
        "full_b": b_xyz,
        "b0": b_bgd,
        "r": xyz,
    }

    # The options are keyword-only parameters (a misspelt one raises TypeError)
    want_polarization = polarization

    flag_no_resample = no_resample
    flag_want_fac = fac
    flag_de_dot_b0 = de_dot_b0
    flag_full_b_db = full_b_db

    # Number of wave periods to average
    n_wave_period_to_average = nav

    # An array (constant or on the times of delta_b) as a time series of
    # matrices, as convert_fac takes it
    if fac_matrix is not None and not isinstance(fac_matrix, xr.DataArray):
        fac_matrix = np.asarray(fac_matrix, dtype=np.float64)

        if fac_matrix.shape == (3, 3):
            fac_matrix = np.tile(fac_matrix, (len(db_xyz), 1, 1))

        if fac_matrix.shape != (len(db_xyz), 3, 3):
            raise ValueError(
                "fac_matrix must be (3, 3) or (n, 3, 3) on the times of delta_b"
            )

        fac_matrix = ts_tensor_xyz(db_xyz.time.data, fac_matrix)

    if flag_want_fac and fac_matrix is None:
        if xyz is None:
            logger.info(
                "convert_fac : assuming s/c position [1 0 0] for estimating FAC"
            )
            xyz = [1, 0, 0]
            xyz = ts_vec_xyz(db_xyz.time.data, np.tile(xyz, (len(db_xyz), 1)))
        elif not isinstance(xyz, xr.DataArray):
            raise TypeError("xyz must be a DataArray")

        xyz = resample(xyz, db_xyz, **{"f_s": fs_b})

    b_bgd = resample(b_bgd, db_xyz, **{"f_s": fs_b})

    if flag_full_b_db:
        _check_same_units([db_xyz, b_bgd], "full field and background field")
        b_xyz = db_xyz
        res["full_b"] = b_xyz
        db_xyz = db_xyz - b_bgd

    is_pc35, freq_int, out_sampling, out_time = _freq_int(freq_int, db_xyz)

    if want_ee:
        # Check the sampling rate
        temp_ = _checksampling(e_xyz, db_xyz, b_xyz, b_bgd, flag_no_resample)
        e_xyz, db_xyz, b_xyz, b_bgd, in_sampling = temp_

    else:
        in_sampling = calc_fs(db_xyz)

        e_xyz = None

    if in_sampling / 2 < freq_int[1]:
        raise ValueError("F_MAX must be lower than the Nyquist frequency")

    if want_ee and e_xyz.shape[1] < 3 and not flag_de_dot_b0:
        raise TypeError(
            "E must have all 3 components or flag de_dot_db=0 must be given"
        )

    if len(db_xyz) % 2:
        db_xyz = db_xyz[:-1, :]
        b_bgd = b_bgd[:-1, :]

        if fac_matrix is not None:
            fac_matrix = fac_matrix[:-1, ...]
        elif xyz is not None:
            xyz = xyz[:-1, :]

        if want_ee:
            e_xyz = e_xyz[:-1, :]

    in_time = _unix(db_xyz.time.data)

    if flag_de_dot_b0:
        # Full B onto the final time line of E and delta_b (after the
        # resampling and the even-length trim): it may come at another cadence
        if not np.array_equal(b_xyz.time.data, db_xyz.time.data):
            b_xyz = resample(b_xyz, db_xyz)

        b_x, b_y, b_z = [b_xyz.data[:, i] for i in range(3)]

        # B within angle_b_elevation_max of the spin plane: Ez from dE.B = 0
        # undefined
        angle_b_elevation = np.rad2deg(np.arctan(b_z / np.sqrt(b_x**2 + b_y**2)))
        idx_b_par_spin_plane = np.abs(angle_b_elevation) < angle_b_elevation_max

    if flag_want_fac:
        res["flagFac"] = True

        # Times of B0 for the E rotated to FAC with Ez from dE.B = 0
        time_b0 = b_bgd.time.data

        if want_ee and not flag_de_dot_b0:
            eisr2 = e_xyz[:, :2]
            idx_nan_e = np.isnan(e_xyz.data)
            idx_nan_eisr2 = np.isnan(eisr2.data)

            if fac_matrix is None:
                e_xyz = convert_fac(e_xyz, b_bgd, xyz)
            else:
                e_xyz = convert_fac(e_xyz, fac_matrix)

        else:
            if want_ee:
                idx_nan_e = np.isnan(e_xyz.data)
            else:
                idx_nan_e = np.full((len(in_time), 3), False)

            eisr2 = None
            idx_nan_eisr2 = np.full((len(in_time), 2), False)

        if fac_matrix is None:
            db_xyz = convert_fac(db_xyz, b_bgd, xyz)
        else:
            db_xyz = convert_fac(db_xyz, fac_matrix)
    else:
        if want_ee:
            idx_nan_e = np.isnan(e_xyz.data)
        else:
            idx_nan_e = np.full((len(in_time), 3), False)

        eisr2 = None
        idx_nan_eisr2 = np.full((len(in_time), 2), False)

    # Find the frequencies for an FFT of all data and set important parameters
    nd2 = len(in_time) / 2

    freq = in_sampling * np.arange(1, int(nd2) + 1) / nd2 * 0.5

    # The frequencies corresponding to FFT
    w_ = np.hstack([0, freq, -np.flip(freq[:-1])])

    morlet_width = 5.36 * m_width_coeff

    # to get proper overlap for Morlet
    freq_number = np.ceil(
        (np.log10(freq_int[1]) - np.log10(freq_int[0])) * 12 * m_width_coeff
    )

    a_min, a_max = [
        np.log10(0.5 * in_sampling / freq_int[1]),
        np.log10(0.5 * in_sampling / freq_int[0]),
    ]

    a_number = freq_number
    a_ = np.logspace(a_min, a_max, int(a_number))

    # Maximum frequency
    w_0 = in_sampling / 2

    # Width of the Morlet wavelet
    sigma = morlet_width / w_0

    # Make the FFT of all data
    idx_nan_b = np.isnan(db_xyz.data)

    db_data = np.where(idx_nan_b, 0.0, db_xyz.data)

    swb = fft.fft(db_data, axis=0, workers=os.cpu_count())

    sw_e, sw_eisr2 = [None, None]

    if want_ee:
        logger.info("ebsp ... calculate E and B wavelet transform ... ")
        e_data = np.where(idx_nan_e, 0.0, e_xyz.data)

        sw_e = fft.fft(e_data, axis=0, workers=os.cpu_count())

        if flag_want_fac and not flag_de_dot_b0:
            eisr2_data = np.where(idx_nan_eisr2, 0.0, eisr2.data)

            sw_eisr2 = fft.fft(eisr2_data, axis=0, workers=os.cpu_count())
    else:
        logger.info("ebsp ... calculate B wavelet transform ....")

    # Power of B and E (time, frequency, xx yy zz ss), of E in the spin plane
    # (or of E when not rotated) and Poynting flux (time, frequency, xyz);
    # polarization parameters (averaged times, frequency, see _polarization)
    n_data, n_freq, n_data_out = [len(in_time), len(a_), len(out_time)]

    power_b = np.zeros((n_data, n_freq, 4), dtype="complex128")
    power_e = np.zeros((n_data, n_freq, 4), dtype="complex128")
    power_e_isr2 = np.zeros((n_data, n_freq), dtype="complex128")
    poynting = np.zeros((n_data, n_freq, 3))
    pol_params = np.zeros((n_data_out, n_freq, 6), dtype="complex128")

    # Get the correct frequencies for the wavelet transform
    frequency_vec = w_0 / a_

    censure = np.floor(2 * a_ * out_sampling / in_sampling * n_wave_period_to_average)

    for ind_a, a_0 in enumerate(a_):
        new_freq_mat = w_0 / a_0

        if frequency_vec[ind_a] / n_wave_period_to_average > out_sampling:
            av_window = 1 / out_sampling
        else:
            av_window = n_wave_period_to_average / frequency_vec[ind_a]

        # Get the wavelet transform by backward FFT
        w_exp_mat = np.exp(-sigma * sigma * ((a_0 * w_ - w_0) ** 2) / 2)
        w_exp_mat2 = np.tile(w_exp_mat[:, np.newaxis], (1, 2))
        w_exp_mat = np.tile(w_exp_mat[:, np.newaxis], (1, 3))

        wb = fft.ifft(swb * w_exp_mat, axis=0, workers=os.cpu_count())
        wb[idx_nan_b] = np.nan

        if want_ee:
            if sw_e.shape[1] == 2:
                w_exp_e = w_exp_mat2
            else:
                w_exp_e = w_exp_mat

            we = fft.ifft(sw_e * w_exp_e, axis=0, workers=os.cpu_count())
            we[idx_nan_e] = np.nan

            if flag_want_fac and not flag_de_dot_b0:
                w_eisr2 = fft.ifft(
                    sw_eisr2 * w_exp_mat2, axis=0, workers=os.cpu_count()
                )
                w_eisr2[idx_nan_eisr2] = np.nan

                power_e_isr2[:, ind_a] = np.sum(
                    2 * np.pi * (w_eisr2 * np.conj(w_eisr2)) / new_freq_mat, axis=1
                )
            else:
                power_e_isr2[:, ind_a] = np.sum(
                    2 * np.pi * (we * np.conj(we)) / new_freq_mat, axis=1
                )

            # Compute Ez from dE * B = 0
            if flag_de_dot_b0:
                we_re, we_im = [np.real(we), np.imag(we)]

                we_z = (
                    -(we_re[:, 0] * b_x + we_re[:, 1] * b_y) / b_z
                    - 1j * (we_im[:, 0] * b_x + we_im[:, 1] * b_y) / b_z
                )
                we_z[idx_b_par_spin_plane] = np.nan
                we = np.transpose(
                    np.vstack([np.transpose(we[:, :2]), np.transpose(we_z)])
                )

                if flag_want_fac:
                    arg_ = ts_vec_xyz(time_b0, we)
                    if fac_matrix is None:
                        we = convert_fac(arg_, b_bgd, xyz)
                    else:
                        we = convert_fac(arg_, fac_matrix)

            power_e_a = 2 * np.pi * (we * np.conj(we)) / new_freq_mat
            power_e[:, ind_a] = np.vstack([power_e_a.T, np.sum(power_e_a, axis=1)]).T

            # Poynting flux, component c from the components i = c + 1 and
            # j = c + 2 (cyclic) of E and B
            coeff_poynting = 10 / 4 / np.pi * (1 / 4) * (4 * np.pi)

            we = np.asarray(we)
            wb_ = wb

            for c_ in range(3):
                i = (c_ + 1) % 3
                j = (c_ + 2) % 3
                poynting[:, ind_a, c_] = (
                    coeff_poynting
                    * np.real(
                        we[:, i] * np.conj(wb_[:, j])
                        + np.conj(we[:, i]) * wb_[:, j]
                        - we[:, j] * np.conj(wb_[:, i])
                        - np.conj(we[:, j]) * wb_[:, i]
                    )
                    / new_freq_mat
                )

        # Power spectrum of B
        power_b_a = 2 * np.pi * (wb * np.conj(wb)) / new_freq_mat
        power_b[:, ind_a] = np.vstack([power_b_a.T, np.sum(power_b_a, axis=1)]).T

        # Polarization parameters
        if want_polarization:
            pol_params[:, ind_a] = _polarization(
                wb,
                new_freq_mat,
                in_time,
                out_time,
                av_window,
                censure[ind_a],
                matlab_dop2d,
            )

    # set data gaps to NaN and remove edge effects
    censure = np.floor(2 * a_)

    for ind_a in range(len(a_)):
        censure_idx = np.hstack(
            [
                np.arange(np.min([censure[ind_a], len(in_time)])),
                np.arange(np.max([0, len(in_time) - censure[ind_a] - 1]), len(in_time)),
            ]
        )

        censure_idx = censure_idx.astype(np.int64)

        for out in [power_b, power_e, power_e_isr2, poynting]:
            out[censure_idx, ind_a] = np.nan

    # remove edge effects from data gaps
    idx_nan_e = np.sum(idx_nan_e, axis=1) > 0
    idx_nan_b = np.sum(idx_nan_b, axis=1) > 0
    idx_nan_eisr2 = np.sum(idx_nan_eisr2, axis=1) > 0

    censure3 = np.floor((0.4 if is_pc35 else 1.8) * a_)

    power_b = _censure_gaps(power_b, idx_nan_b, censure3)
    power_e = _censure_gaps(power_e, idx_nan_e, censure3)
    power_e_isr2 = _censure_gaps(power_e_isr2, idx_nan_e, censure3)
    power_e_isr2 = _censure_gaps(power_e_isr2, idx_nan_eisr2, censure3)
    poynting = _censure_gaps(poynting, idx_nan_b, censure3)
    poynting = _censure_gaps(poynting, idx_nan_e, censure3)

    bb_xxyyzzss = np.real(_average_stacked(power_b, in_time, out_time))

    # Output
    res["t"] = unix2datetime64(out_time)
    res["f"] = frequency_vec[::-1]
    res["bb_xxyyzzss"] = xr.DataArray(
        bb_xxyyzzss[:, ::-1, ...],
        coords=[res["t"], res["f"], ["xx", "yy", "zz", "ss"]],
        dims=["time", "frequency", "comp"],
    )
    _set_units(res, ["bb_xxyyzzss"], units_b)

    if want_ee:
        power_2e_isr2_plot = np.real(_average_stacked(power_e_isr2, in_time, out_time))
        ee_xxyyzzss = np.real(_average_stacked(power_e, in_time, out_time))
        poynting_xyz = np.real(_average_stacked(poynting, in_time, out_time))

        # pyrfu.pyrf.cart2sph returns the polar angle (colatitude), unlike
        # MATLAB's cart2sph (elevation), so no pi/2 - ... here
        s_azimuth, s_elevation, s_r = cart2sph(*np.moveaxis(poynting_xyz, -1, 0))
        poynting_r_th_ph = np.stack(
            [s_r, s_elevation * 180 / np.pi, s_azimuth * 180 / np.pi], axis=-1
        )

        res["ee_ss"] = xr.DataArray(
            power_2e_isr2_plot[:, ::-1].astype(np.float64),
            coords=[res["t"], res["f"]],
            dims=["time", "frequency"],
        )

        res["ee_xxyyzzss"] = xr.DataArray(
            ee_xxyyzzss[:, ::-1, ...],
            coords=[res["t"], res["f"], ["xx", "yy", "zz", "ss"]],
            dims=["time", "frequency", "comp"],
        )

        res["pf_xyz"] = xr.DataArray(
            poynting_xyz[:, ::-1, ...],
            coords=[res["t"], res["f"], ["x", "y", "z"]],
            dims=["time", "frequency", "comp"],
        )

        res["pf_rtp"] = xr.DataArray(
            poynting_r_th_ph[:, ::-1, ...],
            coords=[res["t"], res["f"], ["rho", "theta", "phi"]],
            dims=["time", "frequency", "comp"],
        )

        # pf_rtp has no UNITS (rho in uW/(m^2 Hz), the angles in deg)
        _set_units(res, ["ee_ss", "ee_xxyyzzss"], units_e)

        _set_units(res, ["pf_xyz"], "uW/(m^2 Hz)")

    if want_polarization:
        the_svd_fac, phi_svd_fac, planarity, ellipticity = [
            np.real(pol_params[..., i]) for i in range(4)
        ]
        dop_3d = pol_params[..., 4]
        dop_2d = pol_params[..., 5]

        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=RuntimeWarning)
            ind_low_planarity = planarity < 0.5
            ind_low_ellipticity = np.abs(ellipticity) < 0.2

        the_svd_fac[ind_low_planarity] = np.nan
        phi_svd_fac[ind_low_planarity] = np.nan

        the_svd_fac[ind_low_ellipticity] = np.nan
        phi_svd_fac[ind_low_ellipticity] = np.nan

        k_th_ph_svd_fac = np.zeros((the_svd_fac.shape[0], the_svd_fac.shape[1], 2))
        k_th_ph_svd_fac[..., 0] = the_svd_fac
        k_th_ph_svd_fac[..., 1] = phi_svd_fac

        res["dop"] = xr.DataArray(
            np.real(dop_3d[:, ::-1]),
            coords=[res["t"], res["f"]],
            dims=["time", "frequency"],
        )

        res["dop2d"] = xr.DataArray(
            np.real(dop_2d[:, ::-1]),
            coords=[res["t"], res["f"]],
            dims=["time", "frequency"],
        )

        res["planarity"] = xr.DataArray(
            planarity[:, ::-1], coords=[res["t"], res["f"]], dims=["time", "frequency"]
        )

        res["ellipticity"] = xr.DataArray(
            ellipticity[:, ::-1],
            coords=[res["t"], res["f"]],
            dims=["time", "frequency"],
        )

        res["k_tp"] = xr.DataArray(
            k_th_ph_svd_fac[:, ::-1, ...],
            coords=[res["t"], res["f"], ["theta", "phi"]],
            dims=["time", "frequency", "comp"],
        )

        _set_units(res, ["dop", "dop2d", "planarity", "ellipticity"], "")

        _set_units(res, ["k_tp"], "deg")

    # The frequency axis of the spectra
    for value in res.values():
        if isinstance(value, xr.DataArray) and "frequency" in value.coords:
            value["frequency"].attrs["UNITS"] = "Hz"

    return res
