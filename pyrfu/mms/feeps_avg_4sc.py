#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Contributed by Apostolos Kolokotronis."""

# Built-in imports
from collections.abc import Sequence
from copy import deepcopy
from typing import Literal

# 3rd party imports
import numpy as np
import xarray as xr
from xarray import DataArray

# Local imports
from pyrfu._core.units import _check_same_units

from ..pyrf.calc_fs import calc_fs
from ..pyrf.nanavg_4sc import _valid_count, _without_gaps
from ..pyrf.resample import resample
from .feeps_omni import _DEFAULT_METHODS


def feeps_avg_4sc(
    b_list: Sequence[DataArray],
    flag: str = "omni",
    combined_energies: dict | None = None,
    *,
    method: Literal["mean", "sum", "quadrature"] | None = None,
) -> DataArray:
    r"""Average data from 4 spacecrafts while ignoring NaN values.
    Computes the input quantity at the center of mass of the MMS
    tetrahedron. When averaging, NaN values are ignored by counting the number of
    non-NaN values at each time step.

    Parameters
    ----------
    b_list : Sequence of DataArray
        List of the time series of the quantity for each spacecraft.

    flag : str, optional
        Type of data to be averaged (omnidirectional or
        pitch-angle distribution). The default is "omni".

    combined_energies : dict, optional
        Used only if flag is "omni". Energy channels of each spacecraft to combine
        into each output channel: ``{i: [ch_1, ch_2, ch_3, ch_4]}``, where ``i`` is
        the output channel (0-based, one key per channel of the first spacecraft)
        and ``ch_k`` the channel of MMS k (1-based, as in pyspedas), or None to
        leave MMS k out of that channel. The spacecraft are identified by their
        ``mmsId`` attribute. The energy of each output channel is the average of
        the combined channels. The default is None, which averages the channels
        with the same index on all spacecraft, even if their energies differ.

    method : {"mean", "sum", "quadrature"}, optional
        Combination of the spacecraft: the mean (intensities, count rates),
        the sum (counts) or the square root of the sum of the squares divided
        by the number of spacecraft (errors of the mean). The default is from
        the units of the first spacecraft (``units_name`` of
        `pyrfu.mms.feeps_omni` or `pyrfu.mms.feeps_pad`): "sum" for "counts",
        "quadrature" for "fluxerr", "mean" otherwise.

    Returns
    -------
    b_avg : DataArray
        Time series of the input quantity at the center of mass of the
        MMS tetrahedron.

    Raises
    ------
    TypeError
        If b_list is not a list (or tuple) of DataArray, or combined_energies
        is not a dict.
    ValueError
        If flag is not "omni" or "pad", if the spacecraft have different
        ``UNITS``, with "pad" different pitch-angle bins, or if `method` is
        not one of the above.

    Notes
    -----
    The spacecraft are resampled to the times of the first one. A spacecraft
    is left out of the average where it has no data: in its data gaps (two
    samples more than 1.5 sampling periods apart), and before the start and
    after the end of its data (beyond half a sampling period). Times where the
    quantity is NaN on all the spacecraft give NaN.

    The counts and the errors are resampled as the intensities: on other
    times than their own, the counts are interpolated (not integers) and the
    errors are those of the interpolated values only approximately.

    """

    # Check input type
    if not isinstance(b_list, (list, tuple)):
        raise TypeError("b_list must be a list or a tuple")

    if flag not in ["omni", "pad"]:
        raise ValueError("flag must be 'omni' or 'pad'")

    b_list_r = []

    for b in b_list:
        if isinstance(b, xr.DataArray):
            # On the times of the first spacecraft, NaN where a spacecraft has
            # no data (resample fills the gaps and extrapolates past the ends)
            b_r = resample(b, b_list[0], f_s=calc_fs(b_list[0]))
            b_list_r.append(_without_gaps(b, b_r))
        else:
            raise TypeError("elements of b_list must be DataArray")

    # Same units on all the spacecraft
    _check_same_units(b_list, "spacecraft")

    combine = method or _DEFAULT_METHODS.get(
        b_list[0].attrs.get("units_name", ""), "mean"
    )

    if combine not in ["mean", "sum", "quadrature"]:
        raise ValueError(f"method must be mean, sum or quadrature, not {combine!r}")

    # Same pitch-angle bins, as the PADs are averaged by bin index
    if flag == "pad" and not all(
        np.array_equal(b.theta.data, b_list[0].theta.data) for b in b_list
    ):
        raise ValueError("The PADs of the spacecraft have different pitch-angle bins")

    b_list_count_nans = deepcopy(b_list_r)
    b_list_r = [xr.where(np.isnan(b), 0, b) for b in b_list_r]

    if combine == "quadrature":
        # The squares are summed
        b_list_r = [b**2 for b in b_list_r]
    b_avg_data = np.zeros(b_list_r[0].shape)
    b_nan_denom = np.zeros(b_list_r[0].shape)

    if flag == "omni" and combined_energies is not None:
        if not isinstance(combined_energies, dict):
            raise TypeError("combined_energies must be a dict")

        energy = np.zeros(len(b_list_r[0].energy.data))

        for ien_bin in range(len(b_list_r[0].energy.data)):
            non_none_sc_ch = 0
            for i, b, b_count_nan in zip(
                range(len(b_list_r)), b_list_r, b_list_count_nans
            ):
                mms_id = b_list[i].attrs["mmsId"] - 1
                if combined_energies[ien_bin][mms_id] is None:
                    continue
                non_none_sc_ch += 1
                b_avg_data[:, ien_bin] += b.data[
                    :, combined_energies[ien_bin][mms_id] - 1
                ]
                b_nan_denom[:, ien_bin] += _valid_count(
                    b_count_nan.data[:, combined_energies[ien_bin][mms_id] - 1]
                )
                energy[ien_bin] += b.energy.data[combined_energies[ien_bin][mms_id] - 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                energy[ien_bin] /= non_none_sc_ch
    else:

        for b, b_count_nan in zip(b_list_r, b_list_count_nans):

            b_avg_data += b.data
            b_nan_denom += _valid_count(b_count_nan)

    coords = {}
    if flag == "omni":
        if combined_energies is None:
            energy = b_list[0].energy.data
        # The energies with the attributes (units) of those of the spacecraft
        energy_coord = xr.DataArray(
            energy, dims="energy", attrs=dict(b_list[0].energy.attrs)
        )
        coords = {"time": b_list_r[0].time, "energy": energy_coord}
    else:
        coords = {"time": b_list_r[0].time, "theta": b_list_r[0].theta}

    # NaN (without warning) where no spacecraft has data
    with np.errstate(divide="ignore", invalid="ignore"):
        if combine == "mean":
            b_avg_data = b_avg_data / b_nan_denom
        elif combine == "sum":
            b_avg_data = np.where(b_nan_denom > 0, b_avg_data, np.nan)
        else:
            b_avg_data = np.sqrt(b_avg_data) / b_nan_denom

    b_avg = xr.DataArray(
        b_avg_data,
        coords=coords,
        dims=b_list_r[0].dims,
        attrs=b_list[0].attrs,
    )

    if "probe" in b_avg.attrs.keys():
        b_avg.attrs["probe"] = "4sc_avg"
    if "mms" in b_avg.attrs.keys():
        b_avg.attrs["mms"] = "4sc_avg"
    if "MMS" in b_avg.attrs.keys():
        b_avg.attrs["MMS"] = "4sc_avg"
    if "mmsId" in b_avg.attrs.keys():
        b_avg.attrs["mmsId"] = "4sc_avg"

    return b_avg
