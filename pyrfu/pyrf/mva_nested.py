#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np
import xarray as xr

# Local imports
from .mva import _oriented, _variance_frame


def mva_nested(inp, t_center):
    r"""Minimum variance analysis (MVA) on nested segments centred on a time,
    to check the stationarity of a current sheet [1]_.

    The smallest segment is the sample closest to t_center and two samples on
    each side; each larger one adds a sample at each end, until one end of the
    time series. For a stationary structure, the normal and the normal
    component of the field are the same for all the segments: they form a
    plateau over a range of segment widths, between the shortest segments
    (noise) and the longest (other structures).

    Parameters
    ----------
    inp : xarray.DataArray
        Time series of a vector (time, 3), e.g. the magnetic field, clipped to
        the largest segment to consider.
    t_center : str or numpy.datetime64
        Centre of the current sheet (ISO 8601 format for a str).

    Returns
    -------
    out : xarray.Dataset
        Results for each segment, along width (the duration of the segment, in
        s), with the number of samples n_samples as a coordinate:

        * lamb (width, eig): variances along L, M and N (decreasing), in the
          units of inp squared.
        * lmn (width, comp, eig): L, M and N as the columns (as
          `pyrfu.pyrf.mva`), in the coordinate system of inp.
        * b_n (width): average of inp along N, <B>.N, in the units of inp.
        * b_n_err (width): its statistical error, eq. 8.24 of [1]_.
        * dphi_31, dphi_32 (width): statistical errors of the direction of N,
          towards L and M, eq. 8.23 of [1]_, in degrees.

    Raises
    ------
    TypeError
        If inp is not a xarray.DataArray.
    ValueError
        If inp is not a time series of 3D vectors, or if t_center is outside
        of it or has less than 2 samples on one side.

    See Also
    --------
    pyrfu.pyrf.mva, pyrfu.pyrf.mva_gui

    Notes
    -----
    * The frames are right-handed and their signs consistent from one segment
      to the next: L and M along those of the previous segment, the smallest
      segment with the largest component of L and of M positive, and
      N = L x M.
    * The smallest segment has 5 samples rather than 3 as in [1]_: 3 samples
      are in a plane, with a zero minimum variance and zero errors.
    * The errors assume stationary, isotropic and uncorrelated noise: they
      decrease as the inverse square root of the number of samples and
      underestimate the uncertainties of data at high time resolution, whose
      samples are correlated [1]_.
    * The samples with a NaN component are left out (and not counted).

    References
    ----------
    .. [1] Sonnerup, B. U. Ö., and Scheible, M. (1998), Minimum and maximum
           variance analysis, in Analysis Methods for Multi-Spacecraft Data,
           ISSI Scientific Report SR-001, 185-220, Sections 8.3.1 and 8.3.4.

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Magnetic field across the magnetopause

    >>> tint = ["2015-10-16T13:05:30.000", "2015-10-16T13:06:00.000"]
    >>> b_xyz = mms.get_data("b_gse_fgm_brst_l2", tint, 1)

    Nested MVA centred on the current sheet

    >>> nests = pyrf.mva_nested(b_xyz, "2015-10-16T13:05:45.000")

    Normal of the segments of 5 to 7 s

    >>> nests.lmn.sel(eig="n", width=slice(5, 7))

    """

    if not isinstance(inp, xr.DataArray):
        raise TypeError("inp must be a xarray.DataArray")

    if inp.ndim != 2 or inp.shape[1] != 3:
        raise ValueError("inp must be a time series of 3D vectors (time, 3)")

    times = inp.time.data
    t_center = np.datetime64(t_center, "ns")

    if t_center < times[0] or t_center > times[-1]:
        raise ValueError("t_center is outside of inp")

    i_c = int(np.argmin(np.abs(times - t_center)))
    half_widths = np.arange(2, min(i_c, len(times) - 1 - i_c) + 1)

    if not half_widths.size:
        raise ValueError("inp must have at least 2 samples on each side of t_center")

    lamb = np.empty((len(half_widths), 3))
    lmn = np.empty((len(half_widths), 3, 3))
    b_mean = np.empty((len(half_widths), 3))
    n_samples = np.empty(len(half_widths), dtype=int)

    for i, j in enumerate(half_widths):
        # Without the samples with a NaN component: the variance matrix of
        # the averages over the finite values of each pair of components (as
        # pyrfu.pyrf.mva) can have a negative eigenvalue
        data = inp.data[i_c - j : i_c + j + 1]
        data = data[np.all(np.isfinite(data), axis=1)]
        lamb[i], frame = _variance_frame(data)

        if i == 0:
            lmn[i] = _oriented(frame)
        else:
            lmn[i] = _oriented(frame, lmn[i - 1])

        b_mean[i] = np.mean(data, axis=0)
        n_samples[i] = len(data)

    # Averages along L, M and N, <B>.x_i
    b_lmn = np.einsum("ki,kij->kj", b_mean, lmn)

    # Statistical errors (Sonnerup and Scheible, 1998, eqs. 8.23 and 8.24)
    noise = lamb[:, 2] / (n_samples - 1)
    dphi_31 = np.sqrt(noise * lamb[:, 0] / (lamb[:, 0] - lamb[:, 2]) ** 2)
    dphi_32 = np.sqrt(noise * lamb[:, 1] / (lamb[:, 1] - lamb[:, 2]) ** 2)
    b_n_err = np.sqrt(
        noise + (dphi_32 * b_lmn[:, 1]) ** 2 + (dphi_31 * b_lmn[:, 0]) ** 2
    )

    width = (times[i_c + half_widths] - times[i_c - half_widths]) / np.timedelta64(
        1, "s"
    )

    # Units and coordinate system of inp, if it has them
    attrs = {"lamb": {}, "lmn": {}, "b_n": {}}

    if inp.attrs.get("UNITS"):
        attrs["lamb"]["UNITS"] = f"({inp.attrs['UNITS']})^2"
        attrs["b_n"]["UNITS"] = inp.attrs["UNITS"]

    if inp.attrs.get("COORDINATE_SYSTEM"):
        attrs["lmn"]["COORDINATE_SYSTEM"] = inp.attrs["COORDINATE_SYSTEM"]

    out = xr.Dataset(
        {
            "lamb": (["width", "eig"], lamb, attrs["lamb"]),
            "lmn": (["width", "comp", "eig"], lmn, attrs["lmn"]),
            "b_n": (["width"], b_lmn[:, 2], attrs["b_n"]),
            "b_n_err": (["width"], b_n_err, attrs["b_n"]),
            "dphi_31": (["width"], np.rad2deg(dphi_31), {"UNITS": "deg"}),
            "dphi_32": (["width"], np.rad2deg(dphi_32), {"UNITS": "deg"}),
        },
        coords={
            "width": ("width", width, {"UNITS": "s"}),
            "n_samples": ("width", n_samples),
            "comp": ["x", "y", "z"],
            "eig": ["l", "m", "n"],
        },
        attrs={"t_center": str(times[i_c])},
    )

    return out
