#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np

# Local imports
from pyrfu._core.units import _COUNTS, _check_units, _units
from pyrfu.mms._internal.vdf_bins import _check_same_bins, _like, _values


def vdf_one_count(vdf, counts, *, n: float = 1.0):
    r"""One-count level of a distribution: the distribution of one count in
    each bin, f / N, or of `n` counts, n f / N.

    For a measured distribution, it equals delta f^2 / f (irfu-matlab
    Example_MMS_ePSD_1count_level). For the time average of M distributions
    (``pyrf.average_vdf``) with their counts summed (``method="sum"``), it is
    the level of one count recorded in the window: the mean of the
    distributions of one count of the samples weighted by their counts,
    divided by M.

    Parameters
    ----------
    vdf : xarray.Dataset or xarray.DataArray
        Skymap distribution (or its time average), its pitch-angle
        distribution (`get_pitch_angle_dist`), or a spectrum, e.g. the FEEPS
        omni-directional intensity (`pyrfu.mms.feeps_omni`).
    counts : xarray.Dataset or xarray.DataArray
        Its counts (``vdf_counts``, or their sum over the same windows; for
        FEEPS, the "counts" of `pyrfu.mms.feeps_omni`), at the same times.
    n : float, Optional
        Number of counts of the level, positive. Default is 1, the one-count
        level; e.g. 2 for the floor of about 2 counts per bin of the FPI fast
        survey distributions (`get_dist`).

    Returns
    -------
    one_count : xarray.Dataset or xarray.DataArray
        One-count level (n-count level), as `vdf` and in its units; NaN where
        there are no counts.

    Raises
    ------
    TypeError
        If `vdf` and `counts` are not both xarray.Dataset or both
        xarray.DataArray.
    ValueError
        If `counts` does not have the times and the shape of `vdf`, or if `n`
        is not positive and finite.

    See Also
    --------
    pyrfu.mms.vdf_counts, pyrfu.mms.vdf_error, pyrfu.pyrf.average_vdf

    Notes
    -----
    The one-count level of a bin changes with the bin and the time (by about
    25 % for DES and 10 % for DIS at a given energy, 2017-07-11); it is defined
    only where there are counts. Averaged over the angles, it is within 1 % of
    the DIS ``avgf1counts`` of the FPI L2 files and 0.75 of the DES one
    (v3.4.0, 2023-04-24, at every energy).

    The FPI fast survey distributions are lossy compressed (attribute
    ``compressionloss`` of `get_dist`): their counts are not Poisson where
    they are low, and do not go below a floor of about 2 per bin (Barrie et
    al., 2017; see `get_dist`). The one-count levels of the bins with fewer
    true counts are then wrong; those of the burst distributions, mostly
    lossless, are not.
    A fast survey spectrum whose true counts are below about 2 per bin and
    sample stays at about twice its one-count level per bin and sample.

    Examples
    --------
    >>> from pyrfu import mms, pyrf
    >>> tint = ["2017-07-11T22:33:30.000", "2017-07-11T22:34:30.000"]
    >>> vdf_i = mms.get_data("pdi_fpi_brst_l2", tint, 1)
    >>> err_i = mms.get_data("pderri_fpi_brst_l2", tint, 1)
    >>> counts_i = mms.vdf_counts(vdf_i, err_i)
    >>> one_count_i = mms.vdf_one_count(vdf_i, counts_i)

    One-count level of the average of 5 distributions

    >>> vdf_avg = pyrf.average_vdf(vdf_i, 5)
    >>> counts_sum = pyrf.average_vdf(counts_i, 5, method="sum")
    >>> one_count_avg = mms.vdf_one_count(vdf_avg, counts_sum)

    One-count level of the pitch-angle distribution: the distribution
    averaged over the directions of each pitch-angle bin, and their counts
    summed

    >>> b_dmpa = mms.get_data("b_dmpa_fgm_brst_l2", tint, 1)
    >>> pad_i = mms.get_pitch_angle_dist(vdf_i, b_dmpa, angles=12)
    >>> counts_pad = mms.get_pitch_angle_dist(
    ...     counts_i, b_dmpa, angles=12, meanorsum="sum"
    ... )
    >>> one_count_pad = mms.vdf_one_count(pad_i, counts_pad)

    Level of 2 counts per bin, the floor of the fast survey distributions

    >>> vdf_e = mms.get_data("pde_fpi_fast_l2", tint, 1)
    >>> err_e = mms.get_data("pderre_fpi_fast_l2", tint, 1)
    >>> floor_e = mms.vdf_one_count(vdf_e, mms.vdf_counts(vdf_e, err_e), n=2)

    One-count level of the FEEPS omni-directional ion intensity

    >>> flux = mms.get_feeps_omni("fluxi_srvy_l2", tint, 1)
    >>> counts = mms.get_feeps_omni("countsi_srvy_l2", tint, 1)
    >>> one_count_feeps = mms.vdf_one_count(flux, counts)

    """

    if not np.isfinite(n) or n <= 0:
        raise ValueError(f"n must be positive and finite, not {n}")

    _check_same_bins(vdf, counts, "counts")
    _check_units(counts, _COUNTS, "counts")

    f_data = np.asarray(_values(vdf), dtype=np.float64)
    n_counts = np.asarray(_values(counts), dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        one_count = np.where(n_counts > 0.0, n * f_data / n_counts, np.nan)

    out = _like(vdf, one_count, _units(vdf))

    return out
