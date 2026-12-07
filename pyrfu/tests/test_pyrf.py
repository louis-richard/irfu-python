#!/usr/bin/env python
# -*- coding: utf-8 -*-

import builtins
import datetime

# Built-in imports
import inspect
import itertools
import logging
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
import warnings
from unittest import mock

# 3rd party imports
import matplotlib.pyplot as plt
import numba
import numpy as np
import pycdfpp
import pytest
import xarray as xr
from ddt import data, ddt, idata, unpack
from matplotlib import dates
from matplotlib.backend_bases import MouseEvent
from scipy import constants, interpolate, signal, stats

from pyrfu._core.kinematics import _energy_to_speed, _speed_to_energy
from pyrfu._core.time import _seconds
from pyrfu._core.units import (
    _attrs,
    _check_same_units,
    _check_units,
    _power,
    _product,
    _ratio,
    _units,
)
from pyrfu.pyrf.wave_detection import _group_peaks, _spectral_peaks

# Local imports
from .. import pyrf
from ..constants import R_E
from ..pyrf.c_4_v_xcorr import _BandLimited as _C4VXcorrBandLimited
from ..pyrf.c_4_v_xcorr import _corr_h as _c_4_v_xcorr_corr_h
from ..pyrf.c_4_v_xcorr import _get_disc_vel as _c_4_v_xcorr_get_disc_vel
from ..pyrf.compress_cwt import _compress_cwt_1d
from ..pyrf.ebsp import _average_data, _censure_plot, _freq_int
from ..pyrf.int_sph_dist import (
    _mc_particles,
    _mc_project,
    _speed_bin_edges,
    _uniform_step,
)
from ..pyrf.shock_normal import _shock_angle
from ..pyrf.wavelet import _power_c, _power_r, _ww
from . import generate_data, generate_timeline, generate_ts, generate_vdf

# No seed for the Monte-Carlo kernel of int_sph_dist (numba's generator as it is)
_NO_SEEDS = np.zeros(0, dtype=np.int64)

# No azimuths of a 2d polar grid (the other grids), for the kernel
_NO_POLAR = (np.zeros(0), 0.0)


class AngTestCase(unittest.TestCase):
    def test_ang_vectors(self):
        # 0, 90 and 180 degrees, and a small angle of 1e-9 rad, which the
        # arccosine of the dot product (irfu-matlab) gives as 0
        x_hat = [1.0, 0.0, 0.0]
        self.assertEqual(pyrf.ang(x_hat, [2.0, 0.0, 0.0]), 0.0)
        self.assertEqual(pyrf.ang(x_hat, [0.0, 3.0, 0.0]), 90.0)
        self.assertEqual(pyrf.ang(x_hat, [-1.0, 0.0, 0.0]), 180.0)
        np.testing.assert_allclose(
            pyrf.ang(x_hat, [1.0, 1e-9, 0.0]), np.rad2deg(1e-9), rtol=1e-12
        )

        # Arrays of vectors, a zero vector without angle
        result = pyrf.ang([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]], [0.0, 1.0, 0.0])
        np.testing.assert_allclose(result, [45.0, np.nan])

    def test_ang_time_series(self):
        # The second time series resampled to the times of the first; a vector
        # and a time series in either order give a time series
        time = generate_timeline(1.0, 5)
        k = np.arange(1.0, 6.0)
        inp1 = pyrf.ts_vec_xyz(time, np.column_stack([k, 0 * k, 0 * k]))
        inp2 = pyrf.ts_vec_xyz(
            time + np.timedelta64(300, "ms"), np.tile([1.0, 0.0, 1.0], (5, 1))
        )

        result = pyrf.ang(inp1, inp2)
        self.assertIsInstance(result, xr.DataArray)
        np.testing.assert_array_equal(result.time.data, time)
        np.testing.assert_allclose(result.data, 45.0)
        self.assertEqual(result.attrs["UNITS"], "deg")

        for args in [(inp1, [0.0, 1.0, 0.0]), ([0.0, 1.0, 0.0], inp1)]:
            result = pyrf.ang(*args)
            np.testing.assert_array_equal(result.time.data, time)
            np.testing.assert_allclose(result.data, 90.0)

    def test_ang_shape(self):
        with self.assertRaises(ValueError):
            pyrf.ang([1.0, 0.0], [0.0, 1.0])


@ddt
class AnisotropyThresholdsTestCase(unittest.TestCase):
    # Ion coefficients for gamma = 0.01 (a, b, beta0)
    COEFFS_I = {
        "proton cyclotron": (0.649, 0.400, 0.0),
        "mirror mode": (1.040, 0.633, -0.012),
        "parallel firehose": (-0.647, 0.583, 0.713),
        "oblique firehose": (-1.447, 1.000, -0.148),
    }

    def test_anisotropy_thresholds_ions(self):
        # Each threshold depends only on beta_para: the oblique firehose is
        # defined below the parallel firehose beta0 (0.713)
        beta = np.array([0.1, 0.5, 1.0, 2.0])
        result = pyrf.anisotropy_thresholds(beta)

        self.assertListEqual(list(result), list(self.COEFFS_I))

        for name, (a, b, beta0) in self.COEFFS_I.items():
            expected = [1 + a / (x - beta0) ** b if x > beta0 else np.nan for x in beta]
            np.testing.assert_allclose(result[name], expected, rtol=1e-12)

        np.testing.assert_allclose(
            result["oblique firehose"], [-4.835, -1.233, -0.260, 0.326], atol=1e-3
        )

    def test_anisotropy_thresholds_electrons(self):
        # NaN where beta_para ** -alpha is undefined (beta_para <= 0)
        beta = np.array([-1.0, 0.0, 0.5, 2.0])

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pyrf.anisotropy_thresholds(beta, species="e", gamma=0.1)

        expected = {"firehose": (-1.32, 0.61), "whistler": (1.0, 0.49)}

        for name, (s_coeff, alpha) in expected.items():
            values = 1 + s_coeff * beta[2:] ** -alpha
            np.testing.assert_allclose(result[name], [np.nan, np.nan, *values])

    @data(np.array, xr.DataArray)
    def test_anisotropy_thresholds_input_unchanged(self, wrap):
        beta = np.array([-0.5, 0.1, 0.5, 1.0, 2.0])
        inp = wrap(beta.copy())
        pyrf.anisotropy_thresholds(inp)
        pyrf.anisotropy_thresholds(inp, species="e")

        np.testing.assert_array_equal(np.asarray(inp), beta)

    @data(
        (1.0, float),
        (np.array([1, 2, 3]), np.ndarray),  # integers
        ([0.5, 1.0], np.ndarray),
    )
    @unpack
    def test_anisotropy_thresholds_input_types(self, inp, out_type):
        result = pyrf.anisotropy_thresholds(inp)
        expected = pyrf.anisotropy_thresholds(np.atleast_1d(inp).astype(float))

        for name, value in result.items():
            self.assertIsInstance(value, out_type)
            np.testing.assert_allclose(np.atleast_1d(value), expected[name])

    def test_anisotropy_thresholds_dataarray(self):
        # Time series in, time series out (with the same coordinates)
        beta = generate_ts(64.0, 100, tensor_order=0)
        beta.data = np.abs(beta.data) + 0.1
        result = pyrf.anisotropy_thresholds(beta)

        for name, value in result.items():
            self.assertIsInstance(value, xr.DataArray)
            self.assertEqual(value.name, name)
            np.testing.assert_array_equal(value.time.data, beta.time.data)
            np.testing.assert_allclose(
                value.data, pyrf.anisotropy_thresholds(beta.data)[name]
            )

    @data(("p", 0.01), ("i", 0.5), ("e", 0.001))
    @unpack
    def test_anisotropy_thresholds_input_values(self, species, gamma):
        with self.assertRaises(ValueError):
            pyrf.anisotropy_thresholds(1.0, species=species, gamma=gamma)

    def test_anisotropy_thresholds_specie(self):
        # species, formerly specie (deprecated since 2.6.6)
        beta = np.array([0.5, 2.0])

        with self.assertWarnsRegex(FutureWarning, "'specie' of anisotropy"):
            old = pyrf.anisotropy_thresholds(beta, specie="e", gamma=0.1)

        result = pyrf.anisotropy_thresholds(beta, species="e", gamma=0.1)
        np.testing.assert_equal(old, result)


@ddt
class AutoCorrTestCase(unittest.TestCase):

    def test_autocorr_input_type(self):
        with self.assertRaises(TypeError):
            pyrf.autocorr(generate_data(100, 3))

    @data(
        (generate_ts(64.0, 100, tensor_order=2), None, True),
        (generate_ts(64.0, 100, tensor_order=0), 100, True),
    )
    @unpack
    def test_autocorr_input_value(self, inp, maxlags, normed):
        with self.assertRaises(ValueError):
            pyrf.autocorr(inp, maxlags, normed)

    def test_autocorr_output_type(self):
        self.assertIsInstance(
            pyrf.autocorr(generate_ts(64.0, 100, tensor_order=0)), xr.DataArray
        )
        self.assertIsInstance(
            pyrf.autocorr(generate_ts(64.0, 100, tensor_order=1)), xr.DataArray
        )

    def test_autocorr_output_value(self):
        result = pyrf.autocorr(generate_ts(64.0, 100, tensor_order=0))
        self.assertEqual(result.ndim, 1)
        self.assertEqual(result.shape[0], 100)

        result = pyrf.autocorr(generate_ts(64.0, 100, tensor_order=0), 25)
        self.assertEqual(result.ndim, 1)
        self.assertEqual(result.shape[0], 26)

        result = pyrf.autocorr(generate_ts(64.0, 100, tensor_order=1))
        self.assertEqual(result.ndim, 2)
        self.assertEqual(result.shape[0], 100)
        self.assertEqual(result.shape[1], 3)

    def test_autocorr_values(self):
        # sum_k x[k] x[k + lag], normalised by the lag 0, at the lags in s; in
        # double precision
        inp = generate_ts(64.0, 2000, tensor_order=1)
        data = inp.data.astype(np.float64)
        result = pyrf.autocorr(inp, 25)
        expected = [
            [data[: len(data) - lag, i] @ data[lag:, i] for i in range(3)]
            for lag in range(26)
        ]

        np.testing.assert_allclose(result.data, expected / np.sum(data**2, axis=0))
        np.testing.assert_allclose(result.lag.data, np.arange(26) / 64.0)

        result = pyrf.autocorr(inp, 25, normed=False)
        np.testing.assert_allclose(result.data, expected, rtol=1e-12)

        # Integers
        inp = xr.DataArray(np.arange(1, 5), coords=[inp.time.data[:4]], dims=["time"])
        expected = np.array([30, 20, 11, 4]) / 30
        np.testing.assert_allclose(pyrf.autocorr(inp).data, expected)

    def test_autocorr_one_component(self):
        # A (n, 1) vector stays a vector
        inp = generate_ts(64.0, 100, tensor_order=0)
        vec = xr.DataArray(
            inp.data[:, None], coords=[inp.time.data, ["x"]], dims=["time", "comp"]
        )
        result = pyrf.autocorr(vec, 10)

        self.assertTupleEqual(result.dims, ("lag", "comp"))
        np.testing.assert_allclose(result.data[:, 0], pyrf.autocorr(inp, 10).data)

        # One lag: the lag axis kept
        self.assertTupleEqual(pyrf.autocorr(inp, 1).shape, (2,))


@ddt
class AverageVDFTestCase(unittest.TestCase):
    @data(
        (0, 3),
        (np.random.random((100, 32, 32, 16)), 3),
        (generate_vdf(64.0, 100, [32, 32, 16]), [3, 5]),
    )
    @unpack
    def test_average_vdf_input_type(self, vdf, n_pts):
        with self.assertRaises(TypeError):
            pyrf.average_vdf(vdf, n_pts)

    def test_average_vdf_values(self):
        with self.assertRaises(ValueError):
            pyrf.average_vdf(generate_vdf(64.0, 100, [32, 32, 16]), 2)

    def test_average_vdf_energy_tables(self):
        # Distributions on different energies (alternating tables) in a
        # window refused; a window of one distribution keeps its energies
        vdf = generate_vdf(64.0, 9, [32, 32, 16], energy01=True)

        for n_pts in [3, None]:
            with self.subTest(n_pts=n_pts):
                with self.assertRaisesRegex(ValueError, "vdf_einterp"):
                    pyrf.average_vdf(vdf, n_pts)

        result = pyrf.average_vdf(vdf, 1)
        np.testing.assert_array_equal(result.energy.data, vdf.energy.data)

        # A channel without energy (NaN at all times) is on one table
        vdf = generate_vdf(64.0, 9, [32, 32, 16])
        vdf.energy.data[:, 0] = np.nan
        self.assertEqual(len(pyrf.average_vdf(vdf, 3).time), 3)

    def test_average_vdf_method_value(self):
        with self.assertRaises(ValueError):
            pyrf.average_vdf(
                generate_vdf(64.0, 100, [32, 32, 16]), 3, method="bazinga!"
            )

    @data("mean", "sum")
    def test_average_vdf_output_type(self, method):
        result = pyrf.average_vdf(
            generate_vdf(64.0, 100, [32, 32, 16]), 3, method=method
        )
        self.assertIsInstance(result, xr.Dataset)

    def test_average_vdf_no_data(self):
        # A bin without data in a window is NaN, also for "sum" (it was 0);
        # the NaN samples are left out of the others
        vdf = generate_vdf(64.0, 6, [4, 4, 2])
        vdf.data.data[:] = 1.0
        vdf.data.data[:3, 0] = np.nan
        vdf.data.data[3, 1] = np.nan

        for method, full, part in [("mean", 1.0, 1.0), ("sum", 3.0, 2.0)]:
            with self.subTest(method=method):
                result = pyrf.average_vdf(vdf, 3, method=method).data.data
                self.assertTrue(np.all(np.isnan(result[0, 0])))
                np.testing.assert_array_equal(result[1, 0], full)
                np.testing.assert_array_equal(result[1, 1], part)

    def test_average_vdf_counts(self):
        # Bins with fewer than 2 counts in the window set to 0 (irfu-matlab
        # PDist.movmean RemoveOneCounts), NaN counts as 0, a bin without data
        # left NaN; the counts must match vdf
        vdf = generate_vdf(64.0, 6, [4, 4, 2])
        vdf.data.data[:] = 1.0
        vdf.data.data[:3, 3] = np.nan
        counts = vdf.copy(deep=True)
        counts.data.data[:] = 0.0
        counts.data.data[0, 1] = 1.0005
        counts.data.data[:2, 2] = 1.0005
        counts.data.data[1, 0] = np.nan

        result = pyrf.average_vdf(vdf, 3, counts=counts).data.data
        np.testing.assert_array_equal(result[0, :3, 0, 0], [0.0, 0.0, 1.0])
        self.assertTrue(np.all(np.isnan(result[0, 3])))
        np.testing.assert_array_equal(result[1], 0.0)

        whole = pyrf.average_vdf(vdf, None, method="sum", counts=counts).data.data
        np.testing.assert_array_equal(whole[0, :3, 0, 0], [0.0, 0.0, 6.0])

        with self.assertRaises(TypeError):
            pyrf.average_vdf(vdf, 3, counts=counts.data)

        with self.assertRaises(ValueError):
            pyrf.average_vdf(vdf, 3, counts=counts.isel(time=slice(0, 5)))

    def test_average_vdf_output_meta(self):
        avg_inds = np.arange(1, 99, 3, dtype=int)
        result = pyrf.average_vdf(generate_vdf(64.0, 100, [32, 32, 16]), 3)

        self.assertIsInstance(result.attrs["delta_energy_plus"], np.ndarray)
        self.assertEqual(result.attrs["delta_energy_plus"].ndim, 2)
        self.assertEqual(len(result.attrs["delta_energy_plus"]), len(avg_inds))

        self.assertIsInstance(result.attrs["delta_energy_minus"], np.ndarray)
        self.assertEqual(result.attrs["delta_energy_minus"].ndim, 2)
        self.assertEqual(len(result.attrs["delta_energy_minus"]), len(avg_inds))

    def test_average_vdf_compressionloss(self):
        # An average is lossy if one of its distributions is
        vdf = generate_vdf(64.0, 9, [32, 32, 16])
        vdf.attrs["compressionloss"] = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0])

        result = pyrf.average_vdf(vdf, 3)
        np.testing.assert_array_equal(result.attrs["compressionloss"], [0, 1, 0])

        result = pyrf.average_vdf(vdf, None)
        np.testing.assert_array_equal(result.attrs["compressionloss"], [1])

        # time_clip keeps the indicator of its times (both ends included)
        result = pyrf.time_clip(vdf, [vdf.time.data[2], vdf.time.data[5]])
        np.testing.assert_array_equal(result.attrs["compressionloss"], [0, 0, 1, 0])

    def test_average_vdf_errorflags(self):
        # An average has the quality flags of each of its distributions
        # (bitwise or), kept by time_clip
        vdf = generate_vdf(64.0, 9, [32, 32, 16])
        vdf.attrs["errorflags"] = np.array([0, 1, 0, 2, 4, 0, 0, 0, 0], np.uint32)

        result = pyrf.average_vdf(vdf, 3)
        np.testing.assert_array_equal(result.attrs["errorflags"], [1, 6, 0])

        result = pyrf.average_vdf(vdf, None)
        np.testing.assert_array_equal(result.attrs["errorflags"], [7])

        result = pyrf.time_clip(vdf, [vdf.time.data[2], vdf.time.data[5]])
        np.testing.assert_array_equal(result.attrs["errorflags"], [0, 2, 4, 0])

    def test_average_vdf_energy_widths(self):
        # Without energy widths (get_dist leaves them out) or with None: the
        # average without them; widths per channel (energy,) kept
        vdf = generate_vdf(64.0, 100, [32, 32, 16])
        expected = pyrf.average_vdf(vdf, 3)

        for widths in ["missing", None, np.arange(32.0)]:
            other = vdf.copy()
            other.attrs = {
                k: v for k, v in vdf.attrs.items() if not k.startswith("delta_e")
            }
            if not isinstance(widths, str):
                other.attrs["delta_energy_minus"] = widths
                other.attrs["delta_energy_plus"] = widths

            with self.subTest(widths=str(widths)[:10]):
                result = pyrf.average_vdf(other, 3)
                np.testing.assert_array_equal(result.data.data, expected.data.data)

                for key in ["delta_energy_minus", "delta_energy_plus"]:
                    if isinstance(widths, str):
                        self.assertNotIn(key, result.attrs)
                    elif widths is None:
                        self.assertIsNone(result.attrs[key])
                    else:
                        np.testing.assert_array_equal(result.attrs[key], widths)

    def test_average_vdf_delta_time(self):
        # A window spans its accumulations: n_pts times the sampling period
        vdf = generate_vdf(64.0, 100, [32, 32, 16])
        vdf.attrs["delta_time_minus"] = np.full(100, 0.5 / 64.0)
        vdf.attrs["delta_time_plus"] = np.full(100, 0.5 / 64.0)

        result = pyrf.average_vdf(vdf, 3)
        for key in ["delta_time_minus", "delta_time_plus"]:
            self.assertEqual(len(result.attrs[key]), len(result.time))
            np.testing.assert_allclose(result.attrs[key], 1.5 / 64.0, rtol=1e-6)

        # The whole interval, time tag at the middle
        result = pyrf.average_vdf(vdf, None)
        total = result.attrs["delta_time_minus"] + result.attrs["delta_time_plus"]
        np.testing.assert_allclose(total, 100 / 64.0, rtol=1e-6)

    def test_average_vdf_delta_time_rounded(self):
        # The widths in ns are rounded, not truncated (0.0157 s stays 0.0157 s)
        vdf = generate_vdf(64.0, 10, [32, 32, 16])
        vdf.attrs["delta_time_minus"] = np.full(10, 0.0157)
        vdf.attrs["delta_time_plus"] = np.full(10, 0.0157)

        result = pyrf.average_vdf(vdf, 1)
        for key in ["delta_time_minus", "delta_time_plus"]:
            np.testing.assert_array_equal(result.attrs[key], np.full(10, 0.0157))

    def test_average_vdf_n_pts_range(self):
        # More points than distributions or fewer than 1: ValueError; True is
        # not an integer
        vdf = generate_vdf(64.0, 10, [32, 32, 16])

        for n_pts in [11, -1]:
            with self.assertRaisesRegex(ValueError, "between 1 and"):
                pyrf.average_vdf(vdf, n_pts)

        with self.assertRaises(TypeError):
            pyrf.average_vdf(vdf, True)

        self.assertEqual(len(pyrf.average_vdf(vdf, 9).time), 1)


@ddt
class Avg4SCTestCase(unittest.TestCase):
    @data(
        (generate_ts(64.0, 100) for _ in range(4)),
        [generate_data(100) for _ in range(4)],
    )
    def test_avg_4sc_input(self, value):

        with self.assertRaises(TypeError):
            pyrf.avg_4sc(value)

    @idata(range(3))
    def test_avg_4sc_output(self, tensor_order):
        result = pyrf.avg_4sc(
            [
                generate_ts(64.0, 100, tensor_order=tensor_order),
                generate_ts(64.0, 100, tensor_order=tensor_order),
                generate_ts(64.0, 100, tensor_order=tensor_order),
                generate_ts(64.0, 100, tensor_order=tensor_order),
            ]
        )

        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, *[3] * tensor_order])

    def test_avg_4sc_tuple(self):
        # A tuple of spacecraft, as a list
        b_mms = [generate_ts(64.0, 100, tensor_order=1) for _ in range(4)]
        xr.testing.assert_identical(pyrf.avg_4sc(tuple(b_mms)), pyrf.avg_4sc(b_mms))

    def test_avg_4sc_labels_units(self):
        # Labelled as the average, as nanavg_4sc and mms.feeps_avg_4sc, the
        # caller's attributes unchanged; different UNITS raise
        time = generate_timeline(1.0, 5)
        b_list = [
            pyrf.ts_vec_xyz(
                time, np.ones((5, 3)), attrs={"mmsId": i + 1, "UNITS": "nT"}
            )
            for i in range(4)
        ]

        result = pyrf.avg_4sc(b_list)
        self.assertEqual(result.attrs["mmsId"], "4sc_avg")
        self.assertEqual(result.attrs["UNITS"], "nT")
        self.assertEqual(b_list[0].attrs["mmsId"], 1)

        vdfs = [generate_vdf(64.0, 4, [32, 32, 16]) for _ in range(4)]
        for i, vdf in enumerate(vdfs):
            vdf.attrs["mmsId"] = i + 1
        self.assertEqual(pyrf.avg_4sc(vdfs).attrs["mmsId"], "4sc_avg")

        b_list[3].attrs["UNITS"] = "T"
        with self.assertRaisesRegex(ValueError, "different UNITS"):
            pyrf.avg_4sc(b_list)

    def test_avg_4sc_element_type(self):
        b_mms = [generate_ts(64.0, 100, tensor_order=1) for _ in range(3)]

        with self.assertRaisesRegex(TypeError, "elements of b_list"):
            pyrf.avg_4sc([*b_mms, generate_data(100, tensor_order=1)])

    def test_avg_4sc_dataset_scalar_coordinate(self):
        # A Dataset with a scalar coordinate (e.g. left by sel): its variables
        # keep their dimensions
        vdfs = [
            generate_vdf(64.0, 10, [32, 32, 16]).assign_coords(sc=f"mms{i}")
            for i in range(1, 5)
        ]
        result = pyrf.avg_4sc(vdfs)

        np.testing.assert_allclose(
            result.data.data, np.mean([vdf.data.data for vdf in vdfs], axis=0)
        )
        for name in ["energy", "phi", "theta"]:
            xr.testing.assert_identical(result[name], vdfs[0][name])
        self.assertListEqual(list(result.attrs), list(vdfs[0].attrs))


class NanAvg4SCTestCase(unittest.TestCase):
    def test_nanavg_4sc_values(self):
        # MMS1-3 at 2, MMS4 missing: the average is 2 (not 1.5: NaNs do not
        # count as 0), and NaN where no spacecraft has data
        time = generate_timeline(1.0, 5)
        b_list = [
            pyrf.ts_vec_xyz(time, np.full((5, 3), value), attrs={"mmsId": i + 1})
            for i, value in enumerate([2.0, 2.0, 2.0, np.nan])
        ]
        for b_xyz in b_list[:3]:
            b_xyz.data[2] = np.nan

        result = pyrf.nanavg_4sc(b_list)

        expected = np.full((5, 3), 2.0)
        expected[2] = np.nan
        np.testing.assert_array_equal(result.data, expected)
        self.assertEqual(result.attrs["mmsId"], "4sc_avg")

        # The caller's attributes are unchanged
        self.assertEqual(b_list[0].attrs["mmsId"], 1)

    def test_nanavg_4sc_valid_count(self):
        # The count of the valid samples is an int numpy.ndarray for arrays and
        # time series (mms.feeps_avg_4sc takes its .data)
        module = sys.modules["pyrfu.pyrf.nanavg_4sc"]
        values = np.array([[1.0, np.nan], [np.nan, 2.0]])

        for inp in [values, xr.DataArray(values)]:
            result = module._valid_count(inp)
            self.assertIsInstance(result, np.ndarray)
            self.assertEqual(result.dtype.kind, "i")
            np.testing.assert_array_equal(result, [[1, 0], [0, 1]])

        feeps = sys.modules["pyrfu.mms.feeps_avg_4sc"]
        self.assertIs(feeps._valid_count, module._valid_count)

    def test_nanavg_4sc_skymaps(self):
        # Datasets (skymaps): the "data" variable is averaged ignoring NaN, the
        # others are those of the first spacecraft
        vdfs = [generate_vdf(64.0, 10, [32, 32, 16]) for _ in range(4)]
        for i, vdf in enumerate(vdfs):
            vdf["data"] = vdf.data.copy(data=np.full(vdf.data.shape, float(i + 1)))
            vdf.attrs["mmsId"] = i + 1
        vdfs[3]["data"].data[0] = np.nan  # MMS4 missing in the first sample
        data_0 = vdfs[0].data.data.copy()

        result = pyrf.nanavg_4sc(vdfs)

        self.assertIsInstance(result, xr.Dataset)
        expected = np.full(vdfs[0].data.shape, 2.5)
        expected[0] = 2.0
        np.testing.assert_allclose(result.data.data, expected)
        xr.testing.assert_identical(result.energy, vdfs[0].energy)
        self.assertEqual(result.attrs["mmsId"], "4sc_avg")
        self.assertEqual(vdfs[0].attrs["mmsId"], 1)
        np.testing.assert_array_equal(vdfs[0].data.data, data_0)

    def test_nanavg_4sc_input(self):
        # A tuple, as avg_4sc and mms.feeps_avg_4sc
        b_mms = tuple(generate_ts(64.0, 100) for _ in range(4))
        np.testing.assert_array_equal(
            pyrf.nanavg_4sc(b_mms).data, pyrf.nanavg_4sc(list(b_mms)).data
        )

        with self.assertRaises(TypeError):
            pyrf.nanavg_4sc(b_mms[0])

    def test_nanavg_4sc_units(self):
        # Different UNITS raise, as mms.feeps_avg_4sc
        time = generate_timeline(1.0, 5)
        b_list = [
            pyrf.ts_vec_xyz(time, np.ones((5, 3)), attrs={"UNITS": units})
            for units in ["nT", "nT", "nT", "T"]
        ]

        with self.assertRaisesRegex(ValueError, "different UNITS"):
            pyrf.nanavg_4sc(b_list)

    def test_nanavg_4sc_gaps(self):
        # A spacecraft without data in an interval (a gap, or ending early) is
        # left out there, as mms.feeps_avg_4sc, not filled by the resampling
        time = generate_timeline(1.0, 20)
        b_list = [pyrf.ts_scalar(time, np.full(20, float(i))) for i in range(4)]
        keep = np.r_[0:5, 10:20]
        b_list[3] = pyrf.ts_scalar(time[keep], np.full(len(keep), 3.0))
        b_list[2] = pyrf.ts_scalar(time[:15], np.full(15, 2.0))

        result = pyrf.nanavg_4sc(b_list).data

        np.testing.assert_allclose(result[:5], 1.5)
        np.testing.assert_allclose(result[5:10], 1.0)
        np.testing.assert_allclose(result[10:15], 1.5)
        np.testing.assert_allclose(result[15:], 4.0 / 3.0)

    def test_nanavg_4sc_element_type(self):
        b_mms = [generate_ts(64.0, 100, tensor_order=1) for _ in range(3)]

        with self.assertRaisesRegex(TypeError, "elements of b_list"):
            pyrf.nanavg_4sc([*b_mms, generate_data(100, tensor_order=1)])


class C4VTestCase(unittest.TestCase):
    @staticmethod
    def _plane_crossing():
        # Plane discontinuity with normal (1, 2, 2) / 3 moving at 50 km/s past a
        # tetrahedron that is not aligned with the axes (positions in km)
        time = generate_timeline(1.0, 20)
        r_0 = np.array([60000.0, 20000.0, 5000.0])
        offsets = np.array(
            [[0, 0, 0], [30, 5, 10], [-10, 40, 15], [5, -12, 35]], dtype=float
        )
        r_xyz = [pyrf.ts_vec_xyz(time, np.tile(r_0 + o, (20, 1))) for o in offsets]
        velocity = 50.0 * np.array([1.0, 2.0, 2.0]) / 3.0
        delta_t = offsets @ velocity / np.linalg.norm(velocity) ** 2
        t_cross = time[5] + (delta_t * 1e9).astype("timedelta64[ns]")
        return r_xyz, t_cross, velocity, delta_t

    def test_c_4_v_velocity_from_times(self):
        # Velocity from the crossing times, as datetime64 or as seconds
        r_xyz, t_cross, velocity, _ = self._plane_crossing()
        np.testing.assert_allclose(pyrf.c_4_v(r_xyz, t_cross), velocity, rtol=1e-6)

        t_sec = t_cross.astype(np.int64) * 1e-9
        np.testing.assert_allclose(pyrf.c_4_v(r_xyz, list(t_sec)), velocity, rtol=1e-6)

        # The caller's list of positions is unchanged
        self.assertTrue(all(isinstance(r, xr.DataArray) for r in r_xyz))

    def test_c_4_v_velocity_from_ms_delays(self):
        # A structure at 8000 km/s past a 7 km tetrahedron: sub-ms delays,
        # which float seconds since 1970 (~0.24 us resolution) would distort
        time = generate_timeline(8192.0, 100)
        offsets = np.array(
            [[0, 0, 0], [7.0, 0, 0], [3.5, 6.1, 0], [3.5, 2.0, 5.7]], dtype=float
        )
        r_xyz = [pyrf.ts_vec_xyz(time, np.tile(o, (100, 1))) for o in offsets]
        velocity = np.array([-7500.0, 600.0, 900.0])
        delta_t = offsets @ velocity / np.linalg.norm(velocity) ** 2
        t_cross = time[50] + np.round(delta_t * 1e9).astype("timedelta64[ns]")
        np.testing.assert_allclose(pyrf.c_4_v(r_xyz, t_cross), velocity, rtol=1e-5)

    def test_c_4_v_times_from_velocity(self):
        r_xyz, t_cross, velocity, delta_t = self._plane_crossing()
        result = pyrf.c_4_v(r_xyz, [t_cross[0], *velocity])
        np.testing.assert_allclose(result, delta_t, atol=1e-9)

    @staticmethod
    def _moving_crossing(drift):
        # A plane moving at 7.6 km/s (in the frame of the positions) past a
        # formation drifting at drift (km/s): exact crossing times
        time = generate_timeline(1.0, 30)
        t_s = np.arange(30.0)
        offsets = np.array(
            [[0, 0, 0], [20, 0, 0], [10, 17, 0], [10, 6, 16]], dtype=float
        )
        r_xyz = [pyrf.ts_vec_xyz(time, o + np.outer(t_s, drift)) for o in offsets]
        velocity = np.array([-6.0, 2.5, 4.0])
        speed = np.linalg.norm(velocity)
        n_hat = velocity / np.linalg.norm(velocity)
        # n.(r_a(t)) = n.(r_1(10)) + speed (t - 10)
        r_1 = offsets[0] + 10.0 * np.asarray(drift)
        t_cross = (offsets @ n_hat - r_1 @ n_hat + 10.0 * speed) / (
            speed - np.asarray(drift) @ n_hat
        )
        t_cross = time[0] + np.round(t_cross * 1e9).astype("timedelta64[ns]")
        return r_xyz, t_cross, velocity

    def test_c_4_v_frames(self):
        # Moving spacecraft: in the frame of the positions (irfu-matlab), the
        # velocity of the plane; relative to the spacecraft (default), the
        # speed differs by the velocity of the spacecraft along the normal
        drift = np.array([2.0, -1.5, 1.0])
        r_xyz, t_cross, velocity = self._moving_crossing(drift)
        n_hat = velocity / np.linalg.norm(velocity)
        v_rel = velocity - (drift @ n_hat) * n_hat

        np.testing.assert_allclose(
            pyrf.c_4_v(r_xyz, t_cross, frame="positions"), velocity, rtol=1e-6
        )
        np.testing.assert_allclose(pyrf.c_4_v(r_xyz, t_cross), v_rel, rtol=1e-6)

        # From the velocity, the time shifts (to the ns rounding)
        delta_t = (t_cross - t_cross[0]).astype(np.int64) * 1e-9
        result = pyrf.c_4_v(r_xyz, [t_cross[0], *velocity], frame="positions")
        np.testing.assert_allclose(result, delta_t, atol=1e-8)
        result = pyrf.c_4_v(r_xyz, [t_cross[0], *v_rel])
        np.testing.assert_allclose(result, delta_t, atol=1e-8)

        with self.assertRaisesRegex(ValueError, "frame must be"):
            pyrf.c_4_v(r_xyz, t_cross, frame="gse")

        # Spacecraft faster than the plane along its normal: no crossing
        with self.assertRaisesRegex(ValueError, "no crossing times"):
            pyrf.c_4_v(r_xyz, [t_cross[0], *(0.1 * n_hat)], frame="positions")

    def test_c_4_v_relative_times(self):
        # Crossing times relative to MMS1 are not read as a velocity
        r_xyz = [generate_ts(1.0, 100, tensor_order=1) for _ in range(4)]

        for time in [[0.0, 0.1, 0.2, 0.3], [0, 400.0, 0.0, 0.0]]:
            with self.assertRaisesRegex(ValueError, "relative to MMS1"):
                pyrf.c_4_v(r_xyz, time)


def _assert_warnings(test, patterns, call):
    # Each UserWarning of the call matches one of the patterns, and each pattern
    # one warning (unittest's assertWarns drops the other warnings of its block
    # up to Python 3.14 and passes them on from 3.15)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()

    messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    test.assertEqual(len(messages), len(patterns), messages)

    for pattern in patterns:
        test.assertTrue(
            any(re.search(pattern, m) for m in messages), (pattern, messages)
        )

    return result


class C4VGuiTestCase(unittest.TestCase):
    # Tetrahedron of ~100 km, boundary moving at V_XYZ (km/s), B at 128 Hz
    R_XYZ = np.array(
        [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [50.0, 86.6, 0.0], [50.0, 28.9, 81.6]]
    )
    V_XYZ = np.array([-300.0, 150.0, 100.0])
    T_0 = np.datetime64("2019-01-01T00:00:00", "ns")

    def _crossing_times(self):
        # Crossing times: the boundary through the first spacecraft at 4 s
        slowness = self.V_XYZ / np.dot(self.V_XYZ, self.V_XYZ)
        t_s = 4.0 + (self.R_XYZ - self.R_XYZ[0]) @ slowness
        out = self.T_0 + np.round(t_s * 1e9).astype("timedelta64[ns]")
        return out

    def _gui(self, **kwargs):
        times = self._crossing_times()
        t_s = np.arange(1024) / 128.0
        time = self.T_0 + np.round(t_s * 1e9).astype("timedelta64[ns]")
        b_mms, r_mms = [], []

        for i in range(4):
            t_c = (times[i] - self.T_0) / np.timedelta64(1, "s")
            b_z = 20 * np.tanh((t_s - t_c) / 0.3)
            b_data = np.stack([5 + 0 * t_s, -3 + 0 * t_s, b_z], axis=1)
            b_mms.append(pyrf.ts_vec_xyz(time, b_data, attrs={"UNITS": "nT"}))
            r_mms.append(pyrf.ts_vec_xyz(time[[0, -1]], np.tile(self.R_XYZ[i], (2, 1))))

        gui = pyrf.c_4_v_gui(b_mms, r_mms, **kwargs)
        self.addCleanup(plt.close, gui.fig)
        return gui, times

    def test_c_4_v_gui_select(self):
        # The velocity of the crossing times, the shifted signals
        gui, times = self._gui(component=2)
        self.assertIsNone(gui.v)

        gui.select([str(t) for t in times])

        np.testing.assert_allclose(gui.v, self.V_XYZ, rtol=1e-6)
        np.testing.assert_allclose(gui.speed, np.linalg.norm(self.V_XYZ), rtol=1e-6)
        np.testing.assert_allclose(gui.normal, self.V_XYZ / gui.speed, rtol=1e-6)
        np.testing.assert_allclose(gui.dt, (times - times[0]) / np.timedelta64(1, "s"))
        self.assertEqual(len(gui.fig.axes[1].lines), 4)
        self.assertIn("|V|", gui.fig.axes[2].texts[0].get_text())
        self.assertEqual(gui.fig.axes[0].get_ylabel(), "[nT]")

    def test_c_4_v_gui_clicks(self):
        # Clicks set the times of MMS1 to MMS4 in turn, then MMS1 again
        gui, times = self._gui(component=[0.0, 0.0, 2.0])
        canvas = gui.fig.canvas

        def click(time, axis=gui.fig.axes[0]):
            x_pix, y_pix = axis.transData.transform((dates.date2num(time), 0.0))
            event = MouseEvent("button_press_event", canvas, x_pix, y_pix, button=1)
            canvas.callbacks.process("button_press_event", event)

        for i in range(3):
            click(times[i])
            self.assertEqual(gui.index, i + 1)
            self.assertIsNone(gui.v)

        click(times[2], axis=gui.fig.axes[1])
        self.assertEqual(gui.index, 3)

        click(times[3])
        self.assertEqual(gui.index, 0)
        np.testing.assert_allclose(gui.v, self.V_XYZ, rtol=1e-2)

        click(times[0] + np.timedelta64(50, "ms"))
        self.assertEqual(gui.index, 1)
        self.assertGreater(
            abs(gui.dt[1] - (times[1] - times[0]) / np.timedelta64(1, "s")), 0.04
        )

    def test_c_4_v_gui_refine(self):
        # From delays off by up to 30 ms, the cross-correlation on the visible
        # interval gives the delays back, with errors
        gui, times = self._gui(component=2)
        gui.refine()
        self.assertIn("set the four", gui.fig.axes[2].texts[0].get_text())

        offsets = np.array([0, 30, -20, 10], dtype="timedelta64[ms]")
        gui.select(list(times + offsets))
        gui.fig.axes[0].set_xlim(
            dates.date2num(times[[0, 0]] + np.array([-2, 2], dtype="timedelta64[s]"))
        )
        gui.refine()

        dt_true = (times - times[0]) / np.timedelta64(1, "s")
        np.testing.assert_allclose(gui.dt, dt_true, atol=2e-3)
        np.testing.assert_allclose(gui.v, self.V_XYZ, rtol=2e-2)
        self.assertIsNotNone(gui.d_speed)
        self.assertEqual(gui.d_theta.shape, (2,))
        self.assertIn("errors", gui.fig.axes[2].texts[0].get_text())

        # An interval the signals do not cover: the error is shown
        gui.fig.axes[0].set_xlim(
            dates.date2num(times[[0, 0]] + np.array([-60, 60], dtype="timedelta64[s]"))
        )
        gui.refine()
        self.assertIn("Refine:", gui.fig.axes[2].texts[0].get_text())

    def test_c_4_v_gui_reset(self):
        # A click on Reset clears the times and the results
        gui, times = self._gui(component=2)
        gui.select(list(times))
        canvas = gui.fig.canvas
        x_pix, y_pix = gui.resetbutton.ax.transAxes.transform((0.5, 0.5))

        for name in ["button_press_event", "button_release_event"]:
            event = MouseEvent(name, canvas, x_pix, y_pix, button=1)
            canvas.callbacks.process(name, event)

        self.assertListEqual(gui.times, [None] * 4)
        self.assertIsNone(gui.v)
        self.assertFalse(gui.fig.axes[1].lines)

    def test_c_4_v_gui_scalar(self):
        # Scalar signals (without units) give the same velocity
        gui, times = self._gui(component=2)
        s_mms = [s.copy(data=s.data) for s in gui.s_mms]

        for s_sc in s_mms:
            s_sc.attrs = {}

        gui_s = pyrf.c_4_v_gui(s_mms, gui.r_mms)
        self.addCleanup(plt.close, gui_s.fig)
        gui_s.select(list(times))
        np.testing.assert_allclose(gui_s.v, self.V_XYZ, rtol=1e-6)
        self.assertEqual(gui_s.fig.axes[0].get_ylabel(), "")

    def test_c_4_v_gui_zoom(self):
        # No time set while zooming or panning with the toolbar
        gui, times = self._gui(component=2)
        canvas = gui.fig.canvas
        canvas.toolbar = mock.Mock(mode="zoom rect")
        x_pix, y_pix = gui.fig.axes[0].transData.transform(
            (dates.date2num(times[0]), 0.0)
        )
        event = MouseEvent("button_press_event", canvas, x_pix, y_pix, button=1)
        canvas.callbacks.process("button_press_event", event)
        self.assertIsNone(gui.times[0])

    def test_c_4_v_gui_refine_edge(self):
        # A delay at the edge of the search window: the times are kept
        gui, times = self._gui(component=2)
        gui.select(list(times))
        module = sys.modules["pyrfu.pyrf.c_4_v_gui"]
        result = {"tau": np.array([0.0, np.nan, 0.1, 0.2])}

        with mock.patch.object(module, "c_4_v_xcorr", return_value=result):
            gui.refine()

        self.assertIn("edge", gui.fig.axes[2].texts[0].get_text())
        self.assertListEqual(gui.times, list(times))

    def test_c_4_v_gui_input(self):
        gui, times = self._gui(component=2)
        b_mms = gui.s_mms

        for args, kwargs in [
            ((b_mms[:3], gui.r_mms), {}),
            ((b_mms, gui.r_mms), {"frame": "gse"}),
        ]:
            with self.assertRaises(ValueError):
                pyrf.c_4_v_gui(*args, **kwargs)

        b_xyz = [generate_ts(64.0, 100, tensor_order=1) for _ in range(4)]

        for component in [3, [1.0, 0.0], [0.0, 0.0, 0.0], [np.nan, 0.0, 1.0]]:
            with self.assertRaises(ValueError):
                pyrf.c_4_v_gui(b_xyz, gui.r_mms, component=component)

        with self.assertRaises(TypeError):
            pyrf.c_4_v_gui([b.data for b in b_xyz], gui.r_mms)

        # Fields or positions of the four spacecraft in different coordinate
        # systems (the signals would compare components of different frames)
        for i, b_sc in enumerate(b_xyz):
            b_sc.attrs["COORDINATE_SYSTEM"] = ["gse", "gsm", "gse", "gse"][i]

        with self.assertRaisesRegex(ValueError, "same coordinate system"):
            pyrf.c_4_v_gui(b_xyz, gui.r_mms, component=2)

        r_mms = [r.copy() for r in gui.r_mms]
        r_mms[3].attrs["COORDINATE_SYSTEM"] = "gsm"
        r_mms[0].attrs["COORDINATE_SYSTEM"] = "gse"

        with self.assertRaisesRegex(ValueError, "same coordinate system"):
            pyrf.c_4_v_gui(gui.s_mms, r_mms)

        with self.assertRaises(ValueError):
            gui.select(list(times[:3]))


class C4VXcorrTestCase(unittest.TestCase):
    # Tetrahedron of ~10 km and velocity of the structure
    R_XYZ = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 8.66, 0.0], [5.0, 2.89, 8.16]]
    ) + [20000.0, 5000.0, -3000.0]
    V_XYZ = np.array([400.0, -250.0, 150.0])
    F_S = 8192.0
    T_0 = np.datetime64("2019-01-01T00:00:00", "ns")

    @staticmethod
    def _hole(t_s, width=2 / 8192):
        # Bipolar pulse (the parallel field of an electron hole), ~4 samples
        # peak to peak
        return -t_s / width * np.exp(-0.5 * (t_s / width) ** 2)

    @staticmethod
    def _boundary(t_s):
        return np.tanh(t_s / (3 / 8192))

    def _train(self, t_s):
        # Train of holes spaced by 3 peak-to-peak times
        return sum(self._hole(t_s - k * 12 / self.F_S) for k in range(-3, 4))

    def _crossings(self):
        slowness = self.V_XYZ / np.dot(self.V_XYZ, self.V_XYZ)
        return (self.R_XYZ - np.mean(self.R_XYZ, axis=0)) @ slowness

    def _synthetic(self, profile, noise=0.0, rng=None, vector=False, cadence=None):
        # The structure crosses the centre of the tetrahedron at 0.125 s; each
        # spacecraft samples at its own times (and cadence)
        t_cross = self._crossings()

        if cadence is None:
            cadence = np.ones(4)
        else:
            cadence = np.asarray(cadence)

        s_mms = []
        r_mms = []

        for i, offset in enumerate([0.0, 0.31, 0.62, 0.87]):
            t_s = (np.arange(2048) + offset) / (self.F_S * cadence[i])
            data = profile(t_s - 0.125 - t_cross[i])

            if vector:
                data = np.outer(data, [1.0, 0.5, -0.2])

            if noise:
                data = data + noise * rng.standard_normal(data.shape)

            time = self.T_0 + np.round(t_s * 1e9).astype("timedelta64[ns]")
            s_mms.append(
                pyrf.ts_vec_xyz(time, data) if vector else pyrf.ts_scalar(time, data)
            )
            t_r = self.T_0 + np.array([-60, 0, 60, 120], dtype="timedelta64[s]")
            r_mms.append(pyrf.ts_vec_xyz(t_r, np.tile(self.R_XYZ[i], (4, 1))))

        return s_mms, r_mms, t_cross - t_cross[0]

    def _tint(self, half_width):
        # Around the crossing of MMS1
        t_c1 = 0.125 + self._crossings()[0]
        times = self.T_0 + np.round(
            np.array([t_c1 - half_width, t_c1 + half_width]) * 1e9
        ).astype("timedelta64[ns]")
        return list(pyrf.datetime642iso8601(times))

    def _check_velocity(self, res, rtol):
        np.testing.assert_allclose(res["v"], self.V_XYZ, rtol=rtol)
        self.assertAlmostEqual(res["speed"], np.linalg.norm(self.V_XYZ), delta=1e-3)
        np.testing.assert_allclose(res["n"] / res["speed"], res["m"], rtol=1e-12)

    def test_c_4_v_xcorr_hole(self):
        # Delays within 0.3 sample (exit criterion): within 1e-3 sample, scalar
        # or vector, and the same velocity as c_4_v from the crossing times
        for vector in [False, True]:
            s_mms, r_mms, tau_true = self._synthetic(self._hole, vector=vector)
            res = pyrf.c_4_v_xcorr(self._tint(0.002), s_mms, r_mms, max_lag=0.03)

            np.testing.assert_allclose(res["tau"], tau_true, atol=1e-3 / self.F_S)
            self._check_velocity(res, 1e-5)
            np.testing.assert_allclose(res["corr"], 1.0, atol=1e-9)
            self.assertFalse(np.any(res["flags"]))
            self.assertEqual(res["pattern"].dims, s_mms[0].dims)

            t_cross = np.datetime64("2019-01-01T00:00:00.125") + np.round(
                res["tau"] * 1e9
            ).astype("timedelta64[ns]")
            np.testing.assert_allclose(
                pyrf.c_4_v(r_mms, list(t_cross)), res["v"], rtol=1e-6
            )

    def test_c_4_v_xcorr_boundary(self):
        # Planar boundary: the speed within 1 % (exit criterion), here 1e-5;
        # the default max_lag (all the data allow) and no errors
        s_mms, r_mms, tau_true = self._synthetic(self._boundary)
        res = pyrf.c_4_v_xcorr(self._tint(0.002), s_mms, r_mms, errors=False)

        np.testing.assert_allclose(res["tau"], tau_true, atol=1e-3 / self.F_S)
        self._check_velocity(res, 1e-5)
        for k in ["dtau2", "dm2", "d_speed", "d_theta", "e_theta"]:
            self.assertIsNone(res[k])

    def test_c_4_v_xcorr_cadence(self):
        # Clocks a few ppm apart (fast path) or a cadence 0.5 % off (exact
        # interpolant)
        for cadence in [[1.0, 1 + 2e-6, 1.0, 1 - 2e-6], [1.0, 1.005, 1.0, 1.0]]:
            s_mms, r_mms, tau_true = self._synthetic(self._hole, cadence=cadence)
            res = pyrf.c_4_v_xcorr(self._tint(0.002), s_mms, r_mms, max_lag=0.03)

            np.testing.assert_allclose(res["tau"], tau_true, atol=1e-3 / self.F_S)

    def test_c_4_v_xcorr_train(self):
        # Train of holes 12 samples apart: around picked delays (0.4 sample
        # off), a max_lag of one peak-to-peak time keeps each delay on the same
        # hole; the delays found far away are on another hole
        s_mms, r_mms, tau_true = self._synthetic(self._train)
        tint = self._tint(0.0006)
        picked = tau_true + 0.4 / self.F_S
        res = pyrf.c_4_v_xcorr(tint, s_mms, r_mms, max_lag=4 / self.F_S, tau=picked)
        np.testing.assert_allclose(res["tau"], tau_true, atol=1e-3 / self.F_S)

        res = pyrf.c_4_v_xcorr(tint, s_mms, r_mms, max_lag=0.03)
        jumps = (res["tau"] - tau_true) * self.F_S / 12
        self.assertTrue(np.any(np.abs(jumps) > 0.5))
        np.testing.assert_allclose(jumps, np.round(jumps), atol=0.05)

    def test_c_4_v_xcorr_monte_carlo(self):
        # The spread of the delays over noise draws agrees with the reported
        # errors within x1.5 (exit criterion), and that of the speed and the
        # direction within x1.15: from dm2, with the anti-correlation of the
        # delays to the pattern (irfu-matlab's scalar time error gave 1.23
        # and 1.26)
        rng = np.random.default_rng(0)
        tau = []
        d_tau = []
        speed = []
        d_speed = []
        normal = []
        d_theta = []

        for _ in range(100):
            s_mms, r_mms, _ = self._synthetic(self._hole, noise=0.05, rng=rng)
            res = pyrf.c_4_v_xcorr(self._tint(0.002), s_mms, r_mms, max_lag=0.03)
            dtau2 = res["dtau2"]
            tau.append(res["tau"])
            d_tau.append(
                [np.sqrt(dtau2[i, i] + dtau2[0, 0] - 2 * dtau2[0, i]) for i in range(4)]
            )
            speed.append(res["speed"])
            d_speed.append(res["d_speed"])
            normal.append(res["n"])
            d_theta.append(res["d_theta"])

        ratio = np.std(tau, axis=0)[1:] / np.mean(d_tau, axis=0)[1:]
        self.assertTrue(np.all((ratio > 1 / 1.5) & (ratio < 1.5)), ratio)
        ratio = np.std(speed) / np.mean(d_speed)
        self.assertTrue(1 / 1.15 < ratio < 1.15, ratio)

        # Rms angle of the direction, and the rms of the error ellipse
        n_true = self.V_XYZ / np.linalg.norm(self.V_XYZ)
        rms_angle = np.sqrt(np.mean(np.sum((np.array(normal) - n_true) ** 2, axis=1)))
        ratio = rms_angle / np.sqrt(np.mean(np.sum(np.square(d_theta), axis=1)))
        self.assertTrue(1 / 1.15 < ratio < 1.15, ratio)

    def test_c_4_v_xcorr_pattern(self):
        # The pattern of a call gives the same delays; on other times (exact
        # interpolant) too
        s_mms, r_mms, tau_true = self._synthetic(self._hole)
        tint = self._tint(0.002)
        res = pyrf.c_4_v_xcorr(tint, s_mms, r_mms, max_lag=0.03)

        for pattern in [res["pattern"], s_mms[0][::2]]:
            res_p = pyrf.c_4_v_xcorr(tint, s_mms, r_mms, max_lag=0.03, pattern=pattern)
            np.testing.assert_allclose(res_p["tau"], tau_true, atol=1e-3 / self.F_S)

    def test_c_4_v_xcorr_edge(self):
        # The boundary of MMS2 (16.3 ms) just beyond the search window (the
        # mean square difference decreases towards it): NaN, flagged, warned
        s_mms, r_mms, _ = self._synthetic(self._boundary)

        with self.assertWarnsRegex(UserWarning, "edge of the search window"):
            res = pyrf.c_4_v_xcorr(self._tint(0.002), s_mms, r_mms, max_lag=0.015)

        np.testing.assert_array_equal(res["flags"], [False, True, False, False])
        self.assertTrue(np.isnan(res["tau"][1]) and np.isnan(res["speed"]))
        self.assertTrue(np.all(np.isnan(res["v"])) and res["dtau2"] is None)

    def test_c_4_v_xcorr_outside_window(self):
        # A hole just beyond the search window (MMS2 at 16.3 ms): with a
        # fitted scale, its best fit is at the edge, flagged; unscaled, an
        # interior minimum of a flat mean square difference, found by its
        # correlation with the pattern
        s_mms, r_mms, _ = self._synthetic(self._hole)

        # (an inverted lobe of the hole fits better inside the window)
        res = _assert_warnings(
            self,
            ["MMS2 is at the edge", "MMS2 fits an inverted pattern"],
            lambda: pyrf.c_4_v_xcorr(
                self._tint(0.002), s_mms, r_mms, max_lag=0.016, fit="scale"
            ),
        )

        np.testing.assert_array_equal(res["flags"], [False, True, False, False])
        self.assertTrue(np.isnan(res["tau"][1]))

        with self.assertWarnsRegex(UserWarning, "MMS2 correlates poorly"):
            res = pyrf.c_4_v_xcorr(self._tint(0.002), s_mms, r_mms, max_lag=0.016)

        self.assertLess(res["corr"][1], 0.7)

    def test_c_4_v_xcorr_poor_correlation(self):
        # A spacecraft that sees only noise: a fit anywhere, found by its
        # correlation with the pattern
        s_mms, r_mms, _ = self._synthetic(self._hole)
        rng = np.random.default_rng(5)
        s_mms[1] = s_mms[1].copy(data=0.1 * rng.standard_normal(len(s_mms[1])))

        with self.assertWarnsRegex(UserWarning, "MMS2 correlates poorly"):
            res = pyrf.c_4_v_xcorr(self._tint(0.002), s_mms, r_mms, max_lag=0.016)

        self.assertLess(res["corr"][1], 0.7)

    def test_c_4_v_xcorr_amplitudes(self):
        # The structure seen with different amplitudes (an electron hole
        # crossed at different distances from its centre): with a fitted
        # scale, the delays are exact and the scales are the amplitudes
        # relative to MMS1
        for fit, factor in itertools.product(["scale", "scale_offset"], [0.3, 2.5, 4]):
            s_mms, r_mms, tau_true = self._synthetic(self._hole)
            s_mms[1] = s_mms[1] * factor
            res = pyrf.c_4_v_xcorr(
                self._tint(0.002), s_mms, r_mms, max_lag=0.03, fit=fit
            )

            np.testing.assert_allclose(res["tau"], tau_true, atol=1e-3 / self.F_S)
            np.testing.assert_allclose(res["scale"], [1.0, factor, 1.0, 1.0])
            np.testing.assert_allclose(res["offset"], 0.0, atol=1e-9)
            self.assertFalse(np.any(res["inverted"]))

        # Unscaled (irfu-matlab), MMS2 x 2.5 is 257 samples off, with a poor
        # correlation suggesting the scale
        with self.assertWarnsRegex(UserWarning, 'MMS2 correlates.*fit="scale"'):
            res = pyrf.c_4_v_xcorr(self._tint(0.002), s_mms, r_mms, max_lag=0.03)

        np.testing.assert_array_equal(res["scale"], 1.0)
        np.testing.assert_array_equal(res["offset"], 0.0)
        self.assertFalse(np.any(res["inverted"]))

    def test_c_4_v_xcorr_inverted(self):
        # An inverted signal (sign error) is flagged, with a warning; its
        # delay is that of the best positive fit (one lobe of the hole)
        s_mms, r_mms, _ = self._synthetic(self._hole)
        s_mms[3] = -s_mms[3]

        # (and it correlates poorly with the positive pattern)
        res = _assert_warnings(
            self,
            ["MMS4 fits an inverted pattern", "MMS4 correlates poorly"],
            lambda: pyrf.c_4_v_xcorr(
                self._tint(0.002), s_mms, r_mms, max_lag=0.03, fit="scale"
            ),
        )

        np.testing.assert_array_equal(res["inverted"], [False, False, False, True])

    def test_c_4_v_xcorr_offset(self):
        # An offset on one spacecraft (calibration) leaves the delays exact
        # (unscaled, an offset of 1 on a step of 2 moved MMS2 by 10 samples)
        s_mms, r_mms, tau_true = self._synthetic(self._boundary)
        s_mms[1] = s_mms[1] + 1.0
        res = pyrf.c_4_v_xcorr(
            self._tint(0.002), s_mms, r_mms, errors=False, fit="scale_offset"
        )

        np.testing.assert_allclose(res["tau"], tau_true, atol=1e-3 / self.F_S)
        np.testing.assert_allclose(res["offset"], [0.0, 1.0, 0.0, 0.0], atol=1e-7)

    def test_c_4_v_xcorr_scale_offset_invariance(self):
        # Noisy signals: offsets on any spacecraft and a common scale change
        # neither the delays nor their errors
        rng = np.random.default_rng(3)
        s_mms, r_mms, _ = self._synthetic(self._hole, noise=0.05, rng=rng)
        options = {"max_lag": 0.03, "fit": "scale_offset"}
        res = pyrf.c_4_v_xcorr(self._tint(0.002), s_mms, r_mms, **options)
        s_new = [5.0 * s_sc + off for s_sc, off in zip(s_mms, [0.0, 2.0, -1.0, 0.3])]
        res_new = pyrf.c_4_v_xcorr(self._tint(0.002), s_new, r_mms, **options)

        np.testing.assert_allclose(res_new["tau"], res["tau"], atol=1e-6 / self.F_S)
        np.testing.assert_allclose(res_new["dtau2"], res["dtau2"], rtol=1e-6)
        np.testing.assert_allclose(res_new["scale"], res["scale"], rtol=1e-9)

    def test_c_4_v_xcorr_frame(self):
        # A formation drifting at d (km/s) past the hole (delays to the
        # positions at the middle of tint): relative to the spacecraft
        # (default) the velocity of the hole, in the frame of the positions
        # the speed along the normal plus d.n
        s_mms, _, tau_true = self._synthetic(self._hole)
        tint = self._tint(0.002)
        t_mid = (
            np.datetime64(tint[0])
            + (np.datetime64(tint[1]) - np.datetime64(tint[0])) / 2
        )
        t_r = self.T_0 + np.array([-60, 0, 60, 120], dtype="timedelta64[s]")
        d_t = (t_r - t_mid).astype(np.int64) * 1e-9
        drift = np.array([50.0, -30.0, 20.0])
        r_mms = [pyrf.ts_vec_xyz(t_r, r_a + np.outer(d_t, drift)) for r_a in self.R_XYZ]
        n_hat = self.V_XYZ / np.linalg.norm(self.V_XYZ)
        speed = np.linalg.norm(self.V_XYZ)

        res = pyrf.c_4_v_xcorr(tint, s_mms, r_mms, max_lag=0.03)
        np.testing.assert_allclose(res["v"], self.V_XYZ, rtol=1e-5)

        res = pyrf.c_4_v_xcorr(tint, s_mms, r_mms, max_lag=0.03, frame="positions")
        np.testing.assert_allclose(res["tau"], tau_true, atol=1e-3 / self.F_S)
        np.testing.assert_allclose(res["v"], (speed + drift @ n_hat) * n_hat, rtol=1e-5)

        with self.assertRaisesRegex(ValueError, "frame must be"):
            pyrf.c_4_v_xcorr(tint, s_mms, r_mms, frame="gse")

    def test_c_4_v_xcorr_fit_invalid(self):
        s_mms, r_mms, _ = self._synthetic(self._hole)

        with self.assertRaisesRegex(ValueError, "fit must be"):
            pyrf.c_4_v_xcorr(self._tint(0.002), s_mms, r_mms, fit="offset")

    def test_c_4_v_xcorr_f_max(self):
        # The same low-pass for the four signals (and a given pattern) leaves
        # the delays unchanged
        for profile, max_lag in [(self._hole, 0.03), (self._boundary, None)]:
            s_mms, r_mms, tau_true = self._synthetic(profile)
            options = {"max_lag": max_lag, "f_max": 0.1 * self.F_S}
            res = pyrf.c_4_v_xcorr(self._tint(0.002), s_mms, r_mms, **options)
            np.testing.assert_allclose(res["tau"], tau_true, atol=1e-4 / self.F_S)

            res = pyrf.c_4_v_xcorr(
                self._tint(0.002), s_mms, r_mms, pattern=res["pattern"], **options
            )
            np.testing.assert_allclose(res["tau"], tau_true, atol=1e-4 / self.F_S)

        with self.assertRaisesRegex(ValueError, "f_max must be positive"):
            pyrf.c_4_v_xcorr(self._tint(0.002), s_mms, r_mms, f_max=0.0)

    def test_c_4_v_xcorr_f_max_background(self):
        # A boundary on a broadband background, convected with it (the delays
        # of the whole signals are exact): the low-pass leaves the delays
        # unchanged (a sharp cut-off would filter the segments of the
        # spacecraft differently, 0.02 sample off)
        rng = np.random.default_rng(3)
        freqs = rng.uniform(0.0, 0.4 * self.F_S, 80)
        phases = rng.uniform(0.0, 2 * np.pi, 80)
        amplitudes = rng.normal(size=80) / 20

        def profile(t_s):
            waves = amplitudes[:, None] * np.cos(
                2 * np.pi * freqs[:, None] * t_s[None, :] + phases[:, None]
            )
            return self._boundary(t_s) + np.sum(waves, axis=0)

        s_mms, r_mms, tau_true = self._synthetic(profile)

        for f_max in [0.1, 0.25]:
            res = pyrf.c_4_v_xcorr(
                self._tint(33 / self.F_S),
                s_mms,
                r_mms,
                max_lag=0.03,
                f_max=f_max * self.F_S,
            )
            np.testing.assert_allclose(res["tau"], tau_true, atol=1e-3 / self.F_S)

    def test_c_4_v_xcorr_f_max_monte_carlo(self):
        # Noisy pattern (12 % noise in +-40 samples): without f_max, the spread
        # of the delays is 1.7-1.8 times the errors; with f_max at the top of
        # the band of the hole, within x1.4 (exit criterion)
        rng = np.random.default_rng(0)
        tau = []
        d_tau = []

        for _ in range(100):
            s_mms, r_mms, _ = self._synthetic(self._hole, noise=0.12, rng=rng)
            res = pyrf.c_4_v_xcorr(
                self._tint(40 / self.F_S),
                s_mms,
                r_mms,
                max_lag=0.03,
                fit="scale",
                f_max=0.2 * self.F_S,
            )
            dtau2 = res["dtau2"]
            tau.append(res["tau"])
            d_tau.append(
                [np.sqrt(dtau2[i, i] + dtau2[0, 0] - 2 * dtau2[0, i]) for i in range(4)]
            )

        ratio = np.std(tau, axis=0)[1:] / np.mean(d_tau, axis=0)[1:]
        self.assertTrue(np.all((ratio > 1 / 1.4) & (ratio < 1.4)), ratio)

    def test_c_4_v_xcorr_matlab(self):
        # Velocity and slowness covariance from the delays and their covariance
        # of irf_4_v_xcorr_errors (irfu-matlab, R2024a, noisy synthetic hole):
        # get_disc_vel to round-off. Its speed and direction errors, from the
        # scalar time error trace(sqrt(dtau2)) / 4 (Vogt et al. 2011, eqs.
        # 32-33, for uncorrelated and identical errors), are those of
        # uncorrelated delays with that error (its direction errors scan 10^4
        # directions); with the covariance of the delays, from dm2 (eqs.
        # 19-20)
        r_xyz = np.array(
            [
                [19995.0, 4997.1125, -3002.04],
                [20005.0, 4997.1125, -3002.04],
                [20000.0, 5005.7725, -3002.04],
                [20000.0, 5000.0025, -2993.88],
            ]
        )
        tau = np.array(
            [1.0e-09, 1.6326530612244899e-02, -6.9030612244882822e-04,
             1.0210204081633157e-02]
        )  # fmt: skip
        dtau2 = np.array(
            [
                [3.9617399384055356e-11, -3.6372212120332508e-12,
                 -2.5154268415536643e-11, -1.3456239866786820e-11],
                [-3.7897740896298421e-12, 1.8173456124429292e-11,
                 -6.2395711851240417e-12, -7.5495220718242649e-12],
                [-2.4817184563706896e-11, -6.5655354298413145e-12,
                 5.1825590480969800e-11, -1.9203846937616876e-12],
                [-1.3673323827609315e-11, -7.5776133056350031e-12,
                 -1.6758739333873071e-12, 2.8176030298823655e-11],
            ]
        )  # fmt: skip
        d_t = np.trace(np.sqrt(np.abs(dtau2))) / 4
        v, n, m, rms_v, d_th, e_th, _ = _c_4_v_xcorr_get_disc_vel(
            r_xyz, tau - tau[0], d_t**2 * np.eye(4)
        )

        self.assertAlmostEqual(v, 494.68305700334247, places=9)
        np.testing.assert_allclose(
            n, [0.8076457578840902, -0.5057404188250221, 0.30320778113123176]
        )
        np.testing.assert_allclose(
            m, [0.00163265296122449, -0.00102235241669416, 0.0006129334264407262]
        )
        self.assertAlmostEqual(rms_v, 0.19957475080942916, places=12)
        np.testing.assert_allclose(
            d_th, [0.000403377150588889, 0.0004036068623278077], rtol=1e-9
        )
        np.testing.assert_allclose(
            np.abs(e_th @ np.array(
                [[0.43096853207755365, 0.8572189680414665, 0.281854155883574],
                 [-0.4025281982701901, -0.09709996490283254, 0.910243179822416]]
            ).T),
            np.eye(2),
            atol=1e-3,
        )  # fmt: skip

        v, n, _, rms_v, d_th, e_th, dm2 = _c_4_v_xcorr_get_disc_vel(
            r_xyz, tau - tau[0], dtau2
        )
        self.assertAlmostEqual(rms_v, v**2 * np.sqrt(n @ dm2 @ n), places=12)
        np.testing.assert_allclose(
            d_th**2, [v**2 * e @ dm2 @ e for e in e_th], rtol=1e-9
        )
        np.testing.assert_allclose(e_th @ n, 0.0, atol=1e-12)
        np.testing.assert_allclose(
            dm2,
            [
                [
                    6.5217850810147750e-13,
                    3.4310560391483180e-13,
                    8.3201150863202964e-14,
                ],
                [
                    3.3368757880924718e-13,
                    1.2774727494650736e-12,
                    6.9241608846005905e-14,
                ],
                [
                    8.6983268203478874e-14,
                    7.4515152992623926e-14,
                    7.1840811339498245e-13,
                ],
            ],
        )

    def test_c_4_v_xcorr_band_limited(self):
        # Exact on a band-limited signal with a trend at other times and
        # cadence (even and odd number of samples), and the variance of white
        # noise kept at half a sample
        def wave(time):
            return (
                np.exp(-(((time - 1.6) / 0.4) ** 2)) * np.sin(6 * np.pi * time) + time
            )

        for n_t in [200, 201]:
            time = np.arange(n_t) / 64.0
            shifter = _C4VXcorrBandLimited(time, wave(time), time[0], time[-1], "s")
            grid = (10.3 / 64.0, 1.37 / 64.0, 100)
            expected = wave(grid[0] + grid[1] * np.arange(100))
            np.testing.assert_allclose(shifter(grid, 0.0)[0], expected, atol=1e-9)

        rng = np.random.default_rng(0)
        time = np.arange(4000) / 64.0
        shifter = _C4VXcorrBandLimited(
            time, rng.standard_normal(4000), time[500], time[3500], "s"
        )
        grid = (time[500], 1 / 64.0, 3000)
        variances = np.var(shifter(grid, [0.0, 0.5 / 64.0]), axis=1)
        self.assertAlmostEqual(variances[1] / variances[0], 1.0, delta=0.02)

    def test_c_4_v_xcorr_corr_h(self):
        # H (eq. 50) normalised by the rms of the residuals: 0 (not 0/0) for a
        # perfect fit
        h_res = np.array([1.0, -1.0, 2.0, 0.5, -0.5])
        np.testing.assert_allclose(_c_4_v_xcorr_corr_h(h_res, h_res)[4], 1.0)
        np.testing.assert_array_equal(
            _c_4_v_xcorr_corr_h(np.zeros(5), h_res), np.zeros(9)
        )

    def test_c_4_v_xcorr_input(self):
        s_mms, r_mms, _ = self._synthetic(self._hole)
        tint = self._tint(0.002)

        for s_in, r_in in [
            (s_mms[:3], r_mms),
            (s_mms, r_mms[0]),
            ([s_mms[0].data, *s_mms[1:]], r_mms),
        ]:
            with self.assertRaises(TypeError):
                pyrf.c_4_v_xcorr(tint, s_in, r_in)

        s_nan = [s_mms[0], s_mms[1].copy(), *s_mms[2:]]
        s_nan[1].data[1024] = np.nan
        s_gap = [s_mms[0], s_mms[1].drop_isel(time=1024), *s_mms[2:]]
        r_far = [r[:1] for r in r_mms]
        s_flat = [s_mms[0].copy(data=np.ones(len(s_mms[0]))), *s_mms[1:]]
        for kwargs, message in [
            ({"tau": [0.0, 0.0]}, "tau"),
            ({"max_lag": 1e-4}, "extend beyond tint"),
            ({"max_lag": 0.2}, "does not cover"),
            ({"s_mms": s_nan}, "NaN"),
            ({"s_mms": s_gap}, "gap"),
            ({"r_mms": r_far}, "middle of tint"),
            ({"tint": self._tint(1e-4)}, "5 samples"),
            ({"pattern": s_mms[0][1100:1110]}, "pattern"),
            # A constant pattern, given or MMS1 in tint: no timing information
            ({"pattern": s_mms[0] * 0.0, "fit": "scale"}, "constant"),
            ({"pattern": s_mms[0] * 0.0 + 1.0, "fit": "scale"}, "constant"),
            ({"s_mms": s_flat}, "constant"),
        ]:
            inputs = {"tint": tint, "s_mms": s_mms, "r_mms": r_mms, "max_lag": 0.03}
            inputs.update(kwargs)

            with self.assertRaisesRegex(ValueError, message):
                pyrf.c_4_v_xcorr(**inputs)

    def test_c_4_v_xcorr_no_positive_fit(self):
        # A spacecraft whose fit at its delay has no positive scale (a guard:
        # the delay is that of the best positive fit) is left out of the mean
        # pattern, and has no residuals (no errors)
        module = sys.modules["pyrfu.pyrf.c_4_v_xcorr"]
        msd_ts = module._msd_ts  # noqa

        def no_scale(taus, *args):
            misfit, (scale, offset, h_res) = msd_ts(taus, *args)
            return misfit, (
                (0.0, offset, None) if len(taus) == 1 else (scale, offset, h_res)
            )

        s_mms, r_mms, _ = self._synthetic(self._hole)
        tint = self._tint(0.002)
        res_0 = pyrf.c_4_v_xcorr(tint, s_mms, r_mms, max_lag=0.03, fit="scale")

        with mock.patch.object(module, "_msd_ts", no_scale):
            res = pyrf.c_4_v_xcorr(tint, s_mms, r_mms, max_lag=0.03, fit="scale")

        np.testing.assert_array_equal(res["scale"], 0.0)
        self.assertIsNone(res["dtau2"])
        self.assertIsNotNone(res_0["dtau2"])
        # The pattern of MMS1 alone
        mms_1 = pyrf.c_4_v_xcorr(
            tint, s_mms, r_mms, max_lag=0.03, fit="scale", pattern=s_mms[0]
        )
        np.testing.assert_allclose(res["tau"], mms_1["tau"], atol=1e-9)

    def test_c_4_v_xcorr_zero_fits(self):
        # The guards against 0/0: a zero pattern fits with a zero scale, no
        # residuals and the misfit 1; a constant signal correlates 0
        module = sys.modules["pyrfu.pyrf.c_4_v_xcorr"]
        time = np.arange(256) / self.F_S
        s_sc = module._BandLimited(
            time, np.sin(2 * np.pi * 300.0 * time), time[0], time[-1], "s"
        )
        grid = (time[100], 1 / self.F_S, 32)

        for fit in ["scale", "scale_offset"]:
            misfit, (scale, _, h_res) = module._msd_ts(
                np.zeros(1), s_sc, np.zeros(32), grid, fit
            )
            np.testing.assert_array_equal(misfit, 1.0)
            self.assertEqual(scale, 0.0)
            self.assertIsNone(h_res)

        self.assertEqual(module._corr(np.ones(32), np.arange(32.0)), 0.0)

    def test_c_4_v_xcorr_round_structure(self):
        # A round structure (Gaussian potential, E = -grad phi) moving at
        # 500 km/s oblique to B = z through a ~10 km tetrahedron, of scale 6
        # km: each spacecraft sees |E| symmetric about its crossing time, so
        # the timing of |E| gives the direction; E parallel adds the
        # unipolar (p . b) exp(-s^2 / 2 l^2) of the offset p of the spacecraft
        # from the path, different for each, which biases the delays (8 and 21
        # degrees here)
        r_xyz = self.R_XYZ - np.mean(self.R_XYZ, axis=0)
        t_r = self.T_0 + np.array([-60, 0, 60, 120], dtype="timedelta64[s]")
        r_mms = [pyrf.ts_vec_xyz(t_r, np.tile(r_sc, (4, 1))) for r_sc in self.R_XYZ]
        tint = list(
            pyrf.datetime642iso8601(self.T_0 + np.array([77, 173], "timedelta64[ms]"))
        )

        for theta, error_par in [(12.5, 8.0), (30.0, 20.0)]:
            angle = np.deg2rad(theta)
            n_vec = [
                np.sin(angle) * np.cos(0.7),
                np.sin(angle) * np.sin(0.7),
                np.cos(angle),
            ]
            e_abs = []
            e_par = []

            for r_sc, offset in zip(r_xyz, [0.0, 0.31, 0.62, 0.87]):
                t_s = (np.arange(2048) + offset) / self.F_S
                rel = r_sc - np.outer(500.0 * (t_s - 0.125), n_vec)
                e_xyz = rel * np.exp(-0.5 * np.sum(rel**2, axis=1) / 36.0)[:, None]
                time = self.T_0 + np.round(t_s * 1e9).astype("timedelta64[ns]")
                e_abs.append(pyrf.ts_scalar(time, np.linalg.norm(e_xyz, axis=1)))
                e_par.append(pyrf.ts_scalar(time, e_xyz[:, 2]))

            for e_sc, low, high in [(e_abs, 0.0, 0.01), (e_par, error_par, 90.0)]:
                res = pyrf.c_4_v_xcorr(tint, e_sc, r_mms, max_lag=0.03, fit="scale")
                error = np.rad2deg(np.arccos(min(res["n"] @ n_vec, 1.0)))
                self.assertTrue(low <= error < high, f"{theta}: {error}")


class UnitsTestCase(unittest.TestCase):
    def test_units_strings(self):
        # Products, ratios and powers in the notation of the MMS files, composed
        # (not simplified), None without units
        self.assertEqual(_product("mV/m", "nT"), "(mV/m) nT")
        self.assertEqual(_product("nT", "nT"), "nT^2")
        self.assertEqual(_product("nT", "", "s"), "nT s")
        self.assertIsNone(_product("nT", None))
        self.assertEqual(_ratio("nT", "km"), "nT/km")
        self.assertEqual(_ratio("km/s", "km"), "(km/s)/km")
        self.assertEqual(_ratio("nT^2", "Hz"), "nT^2/Hz")
        self.assertEqual(_ratio("", "s"), "1/s")
        self.assertEqual(_ratio("nT", "cm^2 s"), "nT/(cm^2 s)")
        self.assertEqual(_ratio("nT", ""), "nT")
        self.assertEqual(_power("mV/m", 2), "(mV/m)^2")
        self.assertEqual(_power("nT^2", 2), "(nT^2)^2")
        self.assertEqual(_power("Hz", 0.5), "Hz^0.5")
        self.assertEqual(_power("", 2), "")
        self.assertIsNone(_power(None, 2))

        # Separators inside parentheses don't make a unit compound
        self.assertEqual(_ratio(_power("mV/m", 2), "Hz"), "(mV/m)^2/Hz")
        self.assertEqual(_product("(mV/m)^2", "s"), "(mV/m)^2 s")
        self.assertEqual(_ratio("1/(cm^2 s sr keV)", "s"), "(1/(cm^2 s sr keV))/s")

    def test_units_attrs_check(self):
        inp = pyrf.ts_scalar(generate_timeline(1.0, 3), np.ones(3), {"UNITS": "nT"})
        self.assertEqual(_units(inp), "nT")
        self.assertDictEqual(_attrs(inp.attrs, None), {"TENSOR_ORDER": 0})
        self.assertEqual(_attrs(inp.attrs, "nT/s")["UNITS"], "nT/s")

        with self.assertWarnsRegex(UserWarning, "assumed in km"):
            _check_units(inp, "km", "r")

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _check_units(inp, ["nT", "nt"], "B")
            inp.attrs = {}
            _check_units(inp, "km", "r")

    def test_units_spellings(self):
        # Compared without the spaces around them and the braces of the powers
        # (" nT^{2}/Hz" of the DSP SCM spectra is nT^2/Hz); other units differ
        time = generate_timeline(1.0, 3)
        dsp, psd = (
            pyrf.ts_scalar(time, np.ones(3), {"UNITS": units})
            for units in [" nT^{2}/Hz", "nT^2/Hz"]
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _check_units(dsp, "nT^2/Hz", "b2")
            _check_same_units([dsp, psd], "spectra")

        psd.attrs["UNITS"] = "nT^3/Hz"

        with self.assertRaisesRegex(ValueError, "different UNITS"):
            _check_same_units([dsp, psd], "spectra")


class UnitsSpectraTestCase(unittest.TestCase):
    # UNITS of the derivatives and spectra, converted from the input's
    def setUp(self):
        rng = np.random.default_rng(0)
        self.time = generate_timeline(64.0, 1024)
        self.b_xyz = pyrf.ts_vec_xyz(
            self.time, rng.normal(size=(1024, 3)), {"UNITS": "nT"}
        )
        self.e_xyz = pyrf.ts_vec_xyz(
            self.time, rng.normal(size=(1024, 3)), {"UNITS": "mV/m"}
        )

    def test_units_derivatives_spectra(self):
        b_x = self.b_xyz[:, 0]
        e_x = self.e_xyz[:, 0]
        cases = [
            (pyrf.sliding_derivative(self.b_xyz), "nT/s"),
            (pyrf.psd(b_x), "nT^2/Hz"),
            (pyrf.psd(b_x, scaling="spectrum"), "nT^2"),
            (pyrf.autocorr(b_x), ""),
            (pyrf.autocorr(b_x, normed=False), "nT^2"),
            (pyrf.struct_func(self.b_xyz, None, 3), "nT^3"),
            (pyrf.histogram(b_x), "1/nT"),
            (pyrf.histogram(b_x, density=False), ""),
            (pyrf.histogram2d(b_x, e_x), "1/(nT (mV/m))"),
            (pyrf.histogram2d(b_x, e_x, density=False), ""),
            (pyrf.wavelet(b_x, f=[1, 10]), "nT^2/Hz"),
            (pyrf.wavelet(b_x, f=[1, 10], return_power=False), "nT/Hz^0.5"),
            (pyrf.wavelet(self.e_xyz, f=[1, 10]).y, "(mV/m)^2/Hz"),
        ]

        for i, (out, units) in enumerate(cases):
            with self.subTest(i=i, units=units):
                self.assertEqual(out.attrs["UNITS"], units)

        # Other attributes kept, coordinates in the input units
        self.assertEqual(pyrf.sliding_derivative(self.b_xyz).attrs["TENSOR_ORDER"], 1)
        self.assertEqual(pyrf.struct_func(self.b_xyz, None, 3).attrs["order"], 3)
        self.assertEqual(pyrf.histogram(b_x).bins.attrs["UNITS"], "nT")
        self.assertEqual(pyrf.histogram2d(b_x, e_x).y_bins.attrs["UNITS"], "mV/m")

        # No UNITS without input UNITS (but normed is dimensionless)
        bare = pyrf.ts_scalar(self.time, b_x.data)
        self.assertNotIn("UNITS", pyrf.psd(bare).attrs)
        self.assertNotIn("UNITS", pyrf.wavelet(bare, f=[1, 10]).attrs)
        self.assertEqual(pyrf.autocorr(bare).attrs["UNITS"], "")

    def test_units_wavepolarize_means(self):
        _, _, b_wave, b_bgd = _polarized_wave(4096, 0.0, 1e-3)
        b_wave.attrs["UNITS"] = "nT"
        outs = pyrf.wavepolarize_means(b_wave, b_bgd)

        for out, units in zip(outs, ["nT^2/Hz", "deg", "", "", ""]):
            self.assertEqual(out.attrs["UNITS"], units)
            self.assertEqual(out.frequency.attrs["UNITS"], "Hz")

    def test_units_coordinates(self):
        # The frequency axis of psd (with its confidence interval) in Hz, the
        # lag of autocorr in s
        b_x = self.b_xyz[:, 0]
        p_xx, p_ci = pyrf.psd(b_x, confidence=0.9)

        self.assertEqual(pyrf.psd(b_x).f.attrs["UNITS"], "Hz")
        self.assertEqual(p_xx.f.attrs["UNITS"], "Hz")
        self.assertEqual(p_ci.f.attrs["UNITS"], "Hz")
        self.assertEqual(pyrf.autocorr(b_x).lag.attrs["UNITS"], "s")

    def test_units_ebsp(self):
        t_sec = np.arange(1024) / 64.0
        b_0 = pyrf.ts_vec_xyz(self.time, np.tile([10.0, 0.0, 5.0], (1024, 1)))
        wave = np.stack([np.cos(8 * np.pi * t_sec), -np.sin(8 * np.pi * t_sec)], 1)
        d_b = pyrf.ts_vec_xyz(
            self.time,
            0.01 * np.hstack([wave[:, ::-1], 0 * wave[:, :1]]),
            {"UNITS": "nT"},
        )
        e_xyz = pyrf.ts_vec_xyz(
            self.time, np.hstack([wave, 0 * wave[:, :1]]), {"UNITS": "mV/m"}
        )
        res = pyrf.ebsp(
            e_xyz, d_b, b_0 + d_b, b_0, None, [1.0, 10.0], polarization=True
        )

        for key, units in [
            ("bb_xxyyzzss", "nT^2/Hz"),
            ("ee_xxyyzzss", "(mV/m)^2/Hz"),
            ("ee_ss", "(mV/m)^2/Hz"),
            ("pf_xyz", "uW/(m^2 Hz)"),
            ("dop", ""),
            ("planarity", ""),
            ("k_tp", "deg"),
        ]:
            self.assertEqual(res[key].attrs["UNITS"], units)

        self.assertNotIn("UNITS", res["pf_rtp"].attrs)

        # The frequency axis in Hz on every spectrum
        for key in ["bb_xxyyzzss", "ee_ss", "pf_xyz", "dop", "k_tp"]:
            self.assertEqual(res[key].frequency.attrs["UNITS"], "Hz")

        # The full field and the background field subtracted: same units
        with self.assertRaisesRegex(ValueError, "different UNITS"):
            pyrf.ebsp(
                e_xyz,
                d_b,
                d_b,
                b_0.assign_attrs(UNITS="T"),
                None,
                [1.0, 10.0],
                full_b_db=True,
            )

        # The Poynting flux assumes mV/m and nT
        e_xyz.attrs["UNITS"] = "V/m"
        with self.assertWarnsRegex(UserWarning, "e_xyz is assumed in mV/m"):
            pyrf.ebsp(e_xyz, d_b, b_0 + d_b, b_0, None, [1.0, 10.0])


class UnitsVectorTestCase(unittest.TestCase):
    # UNITS of the vector algebra: products of the input units, dimensionless
    # unit vectors and matrices, components in the input units
    def setUp(self):
        rng = np.random.default_rng(0)
        self.time = generate_timeline(64.0, 64)
        self.b_xyz = pyrf.ts_vec_xyz(
            self.time, rng.normal(size=(64, 3)) + [5, 1, 1], {"UNITS": "nT"}
        )
        self.e_xyz = pyrf.ts_vec_xyz(
            self.time, rng.normal(size=(64, 3)), {"UNITS": "mV/m"}
        )

    def test_units_dec_par_perp_floor(self):
        # |B| is floored at 1e-3 nT: B in nT
        b_t = self.b_xyz.assign_attrs(UNITS="T")

        with self.assertWarnsRegex(UserWarning, "b_bgd is assumed in nT"):
            pyrf.dec_par_perp(self.e_xyz, b_t)

    def test_units_vector_algebra(self):
        n_s = pyrf.ts_scalar(self.time, np.ones(64), {"UNITS": "cm^-3"})
        r_xyz = pyrf.ts_vec_xyz(self.time, np.tile([1.0, 0.0, 0.0], (64, 1)))
        cases = [
            (pyrf.dot(self.e_xyz, self.b_xyz), "(mV/m) nT"),
            (pyrf.dot(self.b_xyz, self.b_xyz), "nT^2"),
            (pyrf.cross(self.e_xyz, self.b_xyz), "(mV/m) nT"),
            (pyrf.normalize(self.b_xyz), ""),
            (pyrf.convert_fac(n_s, self.b_xyz, r_xyz), "cm^-3"),
            (pyrf.cotrans(self.b_xyz[:, 0], "gse>gsm"), ""),
            (pyrf.cotrans(self.b_xyz, "dipoledirectiongse"), ""),
        ]
        a_para, a_perp, alpha = pyrf.dec_par_perp(self.e_xyz, self.b_xyz)
        cases += [(a_para, "mV/m"), (a_perp, "mV/m"), (alpha, "rad")]
        tensor = pyrf.ts_tensor_xyz(
            self.time, np.tile(np.diag([3.0, 2.0, 1.0]), (64, 1, 1)), {"UNITS": "nPa"}
        )
        cases += [(v, "") for v in pyrf.eig_ts(tensor)[1:]]
        cases += [(pyrf.xyz_frame(self.b_xyz, self.e_xyz), "")]

        for i, (out, units) in enumerate(cases):
            with self.subTest(i=i, units=units):
                self.assertEqual(out.attrs["UNITS"], units)

        # No UNITS without input UNITS
        bare = pyrf.ts_vec_xyz(self.time, self.b_xyz.data)
        self.assertNotIn("UNITS", pyrf.dot(self.e_xyz, bare).attrs)

    def test_units_cart2sph_ts(self):
        # [r, theta, phi] without UNITS, [x, y, z] in the units of r
        v_xyz = pyrf.ts_vec_xyz(self.time, self.b_xyz.data, {"UNITS": "km/s"})
        r_tp = pyrf.cart2sph_ts(v_xyz)
        self.assertNotIn("UNITS", r_tp.attrs)

        r_tp.attrs["UNITS"] = "km/s"
        self.assertEqual(pyrf.cart2sph_ts(r_tp, -1).attrs["UNITS"], "km/s")


class UnitsFourSpacecraftTestCase(unittest.TestCase):
    # UNITS of the four-spacecraft derivatives: the field per the positions,
    # SI for c_4_j, PVI dimensionless and shear angles in rad
    def setUp(self):
        rng = np.random.default_rng(0)
        self.time = generate_timeline(4.0, 16)
        tetrahedron = 30.0 * np.array(
            [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float
        )
        self.r_mms = [
            pyrf.ts_vec_xyz(self.time, np.tile(r, (16, 1)), {"UNITS": "km"})
            for r in tetrahedron
        ]
        self.b_mms = [
            pyrf.ts_vec_xyz(
                self.time, rng.normal(size=(16, 3)) + [10, 2, 1], {"UNITS": "nT"}
            )
            for _ in range(4)
        ]

    def test_units_c_4(self):
        r_mms = self.r_mms
        b_mms = self.b_mms
        p_mms = [
            pyrf.ts_tensor_xyz(
                self.time, np.tile(np.eye(3), (16, 1, 1)) * (1 + i), {"UNITS": "nPa"}
            )
            for i in range(4)
        ]
        v_mms = [
            pyrf.ts_vec_xyz(self.time, b.data * 10, {"UNITS": "km/s"}) for b in b_mms
        ]
        cases = [
            (pyrf.c_4_grad(r_mms, b_mms), "nT/km"),
            (pyrf.c_4_grad(r_mms, b_mms, "div"), "nT/km"),
            (pyrf.c_4_grad(r_mms, b_mms, "curl"), "nT/km"),
            (pyrf.c_4_grad(r_mms, b_mms, "bdivb"), "nT^2/km"),
            (pyrf.c_4_grad(r_mms, b_mms, "curv"), "1/km"),
            (pyrf.c_4_grad(r_mms, p_mms, "div"), "nPa/km"),
            (pyrf.c_4_k(r_mms)[0], "1/km"),
        ]
        j, div_b, b_avg, jxb, div_t_shear, div_pb = pyrf.c_4_j(r_mms, b_mms)
        cases += [
            (j, "A/m^2"),
            (div_b, "A/m^2"),
            (b_avg, "nT"),
            (jxb, "N/m^3"),
            (div_t_shear, "N/m^3"),
            (div_pb, "N/m^3"),
        ]
        d_xyz, pi_xyz, ptheta, pid = pyrf.pid_4sc(r_mms, v_mms, p_mms)
        cases += [
            (d_xyz, "(km/s)/km"),
            (pi_xyz, "nPa"),
            (ptheta, "nPa ((km/s)/km)"),
            (pid, "nPa ((km/s)/km)"),
        ]
        pvi_ij, theta_ij = pyrf.pvi_4sc(b_mms)
        cases += [(pvi_ij[0], ""), (theta_ij[0], "rad")]
        cases += [(pyrf.st_diff(r_mms, b_mms, np.eye(3)), "km/s")]

        for i, (out, units) in enumerate(cases):
            with self.subTest(i=i, units=units):
                self.assertEqual(out.attrs["UNITS"], units)

        # c_4_j assumes km and nT
        b_si = [
            pyrf.ts_vec_xyz(self.time, b.data * 1e-9, {"UNITS": "T"}) for b in b_mms
        ]
        with self.assertWarnsRegex(UserWarning, "b_list is assumed in nT"):
            pyrf.c_4_j(r_mms, b_si)

        # No UNITS without input UNITS
        bare = [pyrf.ts_vec_xyz(self.time, b.data) for b in b_mms]
        self.assertNotIn("UNITS", pyrf.c_4_grad(r_mms, bare).attrs)

    def test_units_avg_4sc_distributions(self):
        # Data and coordinate attributes of the first skymap
        vdfs = [generate_vdf(64.0, 10, (8, 8, 4), False, "ions", "s^3/cm^6")] * 4
        vdfs[0].energy.attrs["UNITS"] = "eV"
        result = pyrf.avg_4sc(vdfs)

        self.assertEqual(result.data.attrs["UNITS"], "s^3/cm^6")
        self.assertEqual(result.energy.attrs["UNITS"], "eV")


class UnitsMeansTestCase(unittest.TestCase):
    # The means and evaluations keep the input UNITS
    def test_units_means(self):
        rng = np.random.default_rng(0)
        time = generate_timeline(64.0, 256)
        b_xyz = pyrf.ts_vec_xyz(time, rng.normal(size=(256, 3)), {"UNITS": "nT"})
        n_s = pyrf.ts_scalar(time, rng.normal(size=256), {"UNITS": "cm^-3"})
        b_mean, b_wave = pyrf.mean_field(b_xyz, 3)
        stats = pyrf.mean_bins(b_xyz[:, 0], n_s, 5)
        cases = [
            (b_mean, "nT"),
            (b_wave, "nT"),
            (pyrf.t_eval(b_xyz, time[10:20]), "nT"),
            (pyrf.t_eval(n_s, time[10:20]), "cm^-3"),
            (stats.data, "cm^-3"),
            (stats.sigma, "cm^-3"),
            (stats.bins, "nT"),
            (pyrf.median_bins(b_xyz[:, 0], n_s, 5).data, "cm^-3"),
        ]

        for i, (out, units) in enumerate(cases):
            with self.subTest(i=i, units=units):
                self.assertEqual(out.attrs["UNITS"], units)


class UnitsPlasmaTestCase(unittest.TestCase):
    # UNITS of the plasma parameters, and a warning when an input is not in
    # the units the factors assume
    def setUp(self):
        self.time = generate_timeline(1.0, 8)
        self.b_xyz = pyrf.ts_vec_xyz(
            self.time, np.tile([10.0, 2.0, 1.0], (8, 1)), {"UNITS": "nT"}
        )
        self.e_xyz = pyrf.ts_vec_xyz(
            self.time, np.tile([1.0, 0.5, 0.0], (8, 1)), {"UNITS": "mV/m"}
        )
        p_xyz = np.tile(np.diag([1.0, 0.8, 0.6]), (8, 1, 1))
        p_xyz[:, 0, 1] = p_xyz[:, 1, 0] = 0.1
        self.p_xyz = pyrf.ts_tensor_xyz(self.time, p_xyz, {"UNITS": "nPa"})

    def test_units_plasma(self):
        n_s = pyrf.ts_scalar(self.time, np.full(8, 1.0), {"UNITS": "cm^-3"})
        t_s = pyrf.ts_scalar(self.time, np.full(8, 1e3), {"UNITS": "eV"})
        params = pyrf.plasma_calc(self.b_xyz, t_s, t_s, n_s, n_s)
        thresholds = pyrf.anisotropy_thresholds(xr.DataArray(np.array([0.5, 1.0])))
        counts, _ = pyrf.brazil(
            np.geomspace(0.1, 10.0, 200), np.geomspace(0.5, 2.0, 200)
        )
        cases = [
            (params.w_pe, "rad/s"),
            (params.f_lh, "Hz"),
            (params.v_a, "m/s"),
            (params.l_i, "m"),
            (params.rho_s, "m"),
            (params.gamma_e, ""),
            (params.n_d, ""),
            (pyrf.plasma_beta(self.b_xyz, self.p_xyz), ""),
            (pyrf.pres_anis(self.p_xyz, self.b_xyz), ""),
            (pyrf.calc_ag(self.p_xyz), ""),
            (pyrf.calc_agyro(self.p_xyz), ""),
            (pyrf.calc_dng(self.p_xyz), ""),
            (pyrf.calc_sqrtq(self.p_xyz), ""),
            (pyrf.edb(self.e_xyz, self.b_xyz)[1], "deg"),
            (pyrf.pvi(self.b_xyz[:, 0], 2), ""),
            (thresholds["mirror mode"], ""),
            (counts, ""),
        ]

        for i, (out, units) in enumerate(cases):
            with self.subTest(i=i, units=units):
                self.assertEqual(out.attrs["UNITS"], units)

        self.assertNotIn("units", pyrf.pvi(self.b_xyz[:, 0], 2).attrs)

    def test_units_assumed_inputs(self):
        # The factors assume nT, nPa, mV/m, km/s, cm^-3 and eV
        b_si = pyrf.ts_vec_xyz(self.time, self.b_xyz.data * 1e-9, {"UNITS": "T"})
        v_xyz = pyrf.ts_vec_xyz(self.time, self.e_xyz.data, {"UNITS": "m/s"})
        n_si = pyrf.ts_scalar(self.time, np.full(8, 1e6), {"UNITS": "m^-3"})
        v_kms = pyrf.ts_vec_xyz(self.time, self.e_xyz.data, {"UNITS": "km/s"})
        calls = [
            (lambda: pyrf.plasma_beta(b_si, self.p_xyz), "b_xyz is assumed in nT"),
            (lambda: pyrf.pres_anis(self.p_xyz, b_si), "b_xyz is assumed in nT"),
            (lambda: pyrf.e_vxb(v_xyz, self.b_xyz), "v_xyz is assumed in km/s"),
            (lambda: pyrf.dynamic_press(n_si, v_kms), "n_s is assumed in cm"),
            (lambda: pyrf.poynting_flux(self.e_xyz, b_si), "b_xyz is assumed in nT"),
        ]

        for i, (call, message) in enumerate(calls):
            with self.subTest(i=i), self.assertWarnsRegex(UserWarning, message):
                call()


class C4GradTestCase(unittest.TestCase):
    def test_c_4_grad_input(self):
        # One call per check
        r_mms = [generate_ts(64.0, 100, tensor_order=1) for _ in range(4)]
        b_mms = [generate_ts(64.0, 100, tensor_order=1) for _ in range(4)]
        data_mms = [generate_data(100, tensor_order=1) for _ in range(4)]

        for args in [(r_mms[0], b_mms[0]), (data_mms, b_mms), (r_mms, data_mms)]:
            with self.assertRaises(TypeError):
                pyrf.c_4_grad(*args)

        for args in [([], []), (r_mms, b_mms, "bazinga")]:
            with self.assertRaises(ValueError):
                pyrf.c_4_grad(*args)

    def test_c_4_grad_scalar(self):
        # A scalar field has only its gradient
        r_mms = [generate_ts(64.0, 3, tensor_order=1) for _ in range(4)]
        n_mms = [generate_ts(64.0, 3, tensor_order=0) for _ in range(4)]

        for method in ["div", "curl", "bdivb", "curv"]:
            with self.assertRaisesRegex(ValueError, "scalar field"):
                pyrf.c_4_grad(r_mms, n_mms, method)

        self.assertTupleEqual(pyrf.c_4_grad(r_mms, n_mms).shape, (3, 3))

    def test_c_4_grad_output(self):
        r_mms = [generate_ts(64.0, 100, tensor_order=1) for _ in range(4)]
        b_mms = [generate_ts(64.0, 100, tensor_order=1) for _ in range(4)]
        n_mms = [generate_ts(64.0, 100, tensor_order=0) for _ in range(4)]

        result = pyrf.c_4_grad(r_mms, b_mms, "grad")
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3, 3])

        result = pyrf.c_4_grad(r_mms, b_mms, "div")
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(
            list(result.shape),
            [
                100,
            ],
        )

        result = pyrf.c_4_grad(r_mms, b_mms, "curl")
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3])

        result = pyrf.c_4_grad(r_mms, b_mms, "bdivb")
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3])

        result = pyrf.c_4_grad(r_mms, b_mms, "curv")
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3])

        result = pyrf.c_4_grad(r_mms, n_mms, "grad")
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3])

    def test_c_4_grad_tensor_divergence(self):
        # Linear tensor field T_ij(r) = T0_ij + A_ijk r_k: the divergence
        # d T_ij / d x_i is sum_i A_iji (exact for a linear field), the
        # divergence of each column; the other methods raise ValueError
        rng = np.random.default_rng(0)
        time = generate_timeline(1.0, 4)
        tetrahedron = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
        tetrahedron = 30.0 * tetrahedron + rng.normal(0.0, 5.0, (4, 3))
        t_0 = rng.normal(size=(3, 3))
        a_ijk = rng.normal(size=(3, 3, 3))
        r_mms = [pyrf.ts_vec_xyz(time, np.tile(r, (4, 1))) for r in tetrahedron]
        t_mms = [
            pyrf.ts_tensor_xyz(time, np.tile(t_0 + a_ijk @ r, (4, 1, 1)))
            for r in tetrahedron
        ]
        result = pyrf.c_4_grad(r_mms, t_mms, "div")

        self.assertTupleEqual(result.dims, ("time", "comp"))
        np.testing.assert_allclose(
            result.data, np.tile(np.einsum("iji->j", a_ijk), (4, 1))
        )

        for j in range(3):
            column = [pyrf.ts_vec_xyz(time, t.data[:, :, j]) for t in t_mms]
            np.testing.assert_allclose(
                result.data[:, j], pyrf.c_4_grad(r_mms, column, "div").data
            )

        for method in ["grad", "curl", "bdivb", "curv"]:
            with self.assertRaisesRegex(ValueError, "divergence"):
                pyrf.c_4_grad(r_mms, t_mms, method)

    def test_c_4_grad_curvature(self):
        # Circular field lines of radius R_c about z: the curvature is 1 / R_c
        # towards the centre, the average of the four unit vectors not
        # normalised (as irfu-matlab): 0.997 / R_c at L / R_c = 0.3
        time = generate_timeline(1.0, 4)
        tetrahedron = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
        r_c = 1000.0

        for size, ratio in [(10.0, 1.0), (300.0, 0.99731)]:
            pos = [r_c, 0.0, 0.0] + size * tetrahedron / np.sqrt(3)
            b_hat = np.column_stack([-pos[:, 1], pos[:, 0], 0 * pos[:, 0]])
            b_hat /= np.linalg.norm(b_hat, axis=1, keepdims=True)
            r_mms = [pyrf.ts_vec_xyz(time, np.tile(p, (4, 1))) for p in pos]
            b_mms = [pyrf.ts_vec_xyz(time, np.tile(20 * b, (4, 1))) for b in b_hat]
            curv = pyrf.c_4_grad(r_mms, b_mms, "curv").data[0]

            np.testing.assert_allclose(curv * r_c, [-ratio, 0.0, 0.0], atol=1e-4)

    def test_c_4_k_input(self):
        with self.assertRaises(ValueError):
            pyrf.c_4_k([generate_ts(64.0, 10, tensor_order=1) for _ in range(3)])

    def test_c_4_k_time_lines(self):
        # Positions on other time lines (100 ms later): resampled to the first
        time = generate_timeline(1.0, 10)
        r_mean = np.array(
            [[0, 0, 0], [20, 0, 0], [10, 17, 0], [10, 6, 16]], dtype=float
        )
        r_mms = [pyrf.ts_vec_xyz(time, np.tile(r, (10, 1))) for r in r_mean]
        k_ref = pyrf.c_4_k(r_mms)

        r_shifted = [r_mms[0]] + [
            r.assign_coords(time=r.time.data + np.timedelta64(100, "ms"))
            for r in r_mms[1:]
        ]
        k_mms = pyrf.c_4_k(r_shifted)

        for k, k_0 in zip(k_mms, k_ref):
            np.testing.assert_array_equal(k.time.data, time)
            np.testing.assert_allclose(k.data, k_0.data, rtol=1e-12)


class C4RTestCase(unittest.TestCase):
    def test_c_4_r(self):
        # Regular tetrahedron of vertices (+-1, +-1, +-1): R = I, L = 2,
        # E = P = 0; stretched by 2 along x, E = 1/2; flattened along z, P = 1
        vertices = np.array(
            [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float
        )
        time = generate_timeline(1.0, 3)
        scales = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [2.0, 1.0, 0.0]])
        r_mms = [
            pyrf.ts_vec_xyz(time, 100.0 + vertex * scales, {"UNITS": "km"})
            for vertex in vertices
        ]

        r_tensor, size, elongation, planarity = pyrf.c_4_r(r_mms)
        np.testing.assert_allclose(r_tensor.data[0], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(r_tensor.data[1], np.diag([4.0, 1, 1]), atol=1e-12)
        np.testing.assert_allclose(size.data, [2.0, 4.0, 4.0])
        np.testing.assert_allclose(elongation.data, [0.0, 0.5, 0.5], atol=1e-12)
        np.testing.assert_allclose(planarity.data, [0.0, 0.0, 1.0], atol=1e-12)
        self.assertEqual(r_tensor.attrs["UNITS"], "km^2")
        self.assertEqual(size.attrs["UNITS"], "km")
        self.assertEqual(planarity.attrs["UNITS"], "")

    def test_c_4_r_nan_and_times(self):
        # A NaN position gives NaN; positions on other time lines are
        # resampled to the first; four spacecraft needed
        vertices = np.array([[0, 0, 0], [20, 0, 0], [10, 17, 0], [10, 6, 16.0]])
        time = generate_timeline(1.0, 4)
        r_mms = [pyrf.ts_vec_xyz(time, np.tile(r, (4, 1))) for r in vertices]
        r_mms[2].data[1] = np.nan
        r_tensor, size, _, planarity = pyrf.c_4_r(r_mms)
        self.assertTrue(np.all(np.isnan(r_tensor.data[1])))
        self.assertTrue(np.isnan(size.data[1]) and np.isnan(planarity.data[1]))
        self.assertNotIn("UNITS", r_tensor.attrs)

        r_shifted = [r_mms[0]] + [
            r.assign_coords(time=r.time.data + np.timedelta64(100, "ms"))
            for r in r_mms[1:]
        ]
        result = pyrf.c_4_r(r_shifted)
        np.testing.assert_array_equal(result[0].time.data, time)
        np.testing.assert_allclose(result[1].data[3], size.data[3])

        with self.assertRaises(ValueError):
            pyrf.c_4_r(r_mms[:3])


class C4JTestCase(unittest.TestCase):
    def test_c_4_j_input(self):
        # TypeError and ValueError (AssertionError), one call per check
        vec = generate_ts(64.0, 100, tensor_order=1)

        with self.assertRaises(TypeError):
            pyrf.c_4_j(vec, [vec] * 4)

        with self.assertRaises(TypeError):
            pyrf.c_4_j([vec] * 4, vec)

        with self.assertRaises(ValueError):
            pyrf.c_4_j([], [])

    def test_c_4_j_geometry_once(self):
        # One resampling and one c_4_k for the three derivatives, with the
        # outputs of c_4_grad; the errors of c_4_grad for other fields
        r_mms = [generate_ts(64.0, 100, tensor_order=1) for _ in range(4)]
        b_mms = [generate_ts(64.0, 100, tensor_order=1) for _ in range(4)]
        c_4_k = sys.modules["pyrfu.pyrf.c_4_k"].c_4_k
        with (
            mock.patch.object(
                sys.modules["pyrfu.pyrf.c_4_j"], "c_4_k", wraps=c_4_k, create=True
            ) as in_c_4_j,
            mock.patch.object(
                sys.modules["pyrfu.pyrf.c_4_grad"], "c_4_k", wraps=c_4_k
            ) as in_c_4_grad,
        ):
            j, div_b, _, _, div_t_shear, _ = pyrf.c_4_j(r_mms, b_mms)

        self.assertEqual(in_c_4_j.call_count + in_c_4_grad.call_count, 1)
        factor = 1.0e-3 * 1e-9 / constants.mu_0
        for out, method, scale in [
            (div_b, "div", factor),
            (j, "curl", factor),
            (div_t_shear, "bdivb", 1.0e-3 * 1e-9 * 1e-9 / constants.mu_0),
        ]:
            with self.subTest(method=method):
                np.testing.assert_array_equal(
                    out.data, pyrf.c_4_grad(r_mms, b_mms, method).data * scale
                )

        scalar = [pyrf.norm(b) for b in b_mms]
        tensor = [generate_ts(64.0, 100, tensor_order=2) for _ in range(4)]
        for b_list in [scalar, tensor]:
            with self.assertRaises(ValueError):
                pyrf.c_4_j(r_mms, b_list)

        with self.assertRaises(TypeError):
            pyrf.c_4_j(r_mms, [b.data for b in b_mms])

    def test_c_4_j_output(self):
        r_mms = [generate_ts(64.0, 100, tensor_order=1) for _ in range(4)]
        b_mms = [generate_ts(64.0, 100, tensor_order=1) for _ in range(4)]
        j, div_b, b_avg, jxb, div_t_shear, div_pb = pyrf.c_4_j(r_mms, b_mms)

        self.assertIsInstance(j, xr.DataArray)
        self.assertListEqual(list(j.shape), [100, 3])

        self.assertIsInstance(div_b, xr.DataArray)
        self.assertListEqual(
            list(div_b.shape),
            [
                100,
            ],
        )

        self.assertIsInstance(b_avg, xr.DataArray)
        self.assertListEqual(list(b_avg.shape), [100, 3])

        self.assertIsInstance(jxb, xr.DataArray)
        self.assertListEqual(list(jxb.shape), [100, 3])

        self.assertIsInstance(div_t_shear, xr.DataArray)
        self.assertListEqual(list(div_t_shear.shape), [100, 3])

        self.assertIsInstance(div_pb, xr.DataArray)
        self.assertListEqual(list(div_pb.shape), [100, 3])

    def test_c_4_j_linear_field(self):
        # B = (c z, 0, b_0 + a x) nT with x, z in km is reproduced exactly
        a = 1.0
        b_0 = 20.0
        c = 0.5
        r_sc = 10.0 * np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.5, np.sqrt(3) / 2, 0.0],
                [0.5, np.sqrt(3) / 6, np.sqrt(2 / 3)],
            ]
        )
        time = generate_timeline(1.0, 3)
        r_mms = [pyrf.ts_vec_xyz(time, np.tile(r, (3, 1))) for r in r_sc]
        b_mms = [
            pyrf.ts_vec_xyz(time, np.tile([c * r[2], 0.0, b_0 + a * r[0]], (3, 1)))
            for r in r_sc
        ]
        j, div_b, b_avg, jxb, div_t_shear, div_pb = pyrf.c_4_j(r_mms, b_mms)

        # B at the center of the tetrahedron [nT]
        b_x = c * np.mean(r_sc[:, 2])
        b_z = b_0 + a * np.mean(r_sc[:, 0])
        # nT/km -> T/m and nT^2/km -> T^2/m
        j_y = (c - a) * 1e-12 / constants.mu_0

        np.testing.assert_allclose(b_avg.data, [[b_x, 0.0, b_z]] * 3, rtol=1e-12)
        np.testing.assert_allclose(j.data, [[0.0, j_y, 0.0]] * 3, rtol=1e-9)
        np.testing.assert_allclose(div_b.data, 0.0, atol=1e-18)
        np.testing.assert_allclose(
            jxb.data, [[j_y * b_z * 1e-9, 0.0, -j_y * b_x * 1e-9]] * 3, rtol=1e-9
        )
        np.testing.assert_allclose(
            div_t_shear.data,
            [[b_z * c * 1e-21 / constants.mu_0, 0.0, b_x * a * 1e-21 / constants.mu_0]]
            * 3,
            rtol=1e-9,
            atol=1e-30,
        )
        # grad(B^2 / 2) / mu_0 = (b_z a, 0, b_x c) and J x B = div T - grad Pb
        np.testing.assert_allclose(
            div_pb.data,
            [[b_z * a * 1e-21 / constants.mu_0, 0.0, b_x * c * 1e-21 / constants.mu_0]]
            * 3,
            rtol=1e-9,
            atol=1e-30,
        )

    def test_c_4_j_and_c_4_grad_tuples(self):
        # Tuples of spacecraft are accepted
        r_sc = 10.0 * np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.5, np.sqrt(3) / 2, 0.0],
                [0.5, np.sqrt(3) / 6, np.sqrt(2 / 3)],
            ]
        )
        time = generate_timeline(1.0, 3)
        r_mms = [pyrf.ts_vec_xyz(time, np.tile(r, (3, 1))) for r in r_sc]
        b_mms = [
            pyrf.ts_vec_xyz(time, np.tile([0.5 * r[2], 0.0, 20.0 + r[0]], (3, 1)))
            for r in r_sc
        ]

        for res_tuple, res_list in zip(
            pyrf.c_4_j(tuple(r_mms), tuple(b_mms)), pyrf.c_4_j(r_mms, b_mms)
        ):
            xr.testing.assert_identical(res_tuple, res_list)

        xr.testing.assert_identical(
            pyrf.c_4_grad(tuple(r_mms), tuple(b_mms)), pyrf.c_4_grad(r_mms, b_mms)
        )


def _rotated_about_b(n_angles=7):
    # A pressure tensor in field-aligned coordinates (B first) with unequal
    # perpendicular diagonals and off-diagonal terms, its perpendicular axes
    # rotated about B by angles in [0, pi]
    p_fac = np.array([[1.0, 0.1, 0.05], [0.1, 0.8, 0.0], [0.05, 0.0, 0.6]])
    angles = np.linspace(0.0, np.pi, n_angles)
    rot = np.zeros((n_angles, 3, 3))
    rot[:, 0, 0] = 1.0
    rot[:, 1, 1], rot[:, 1, 2] = np.cos(angles), -np.sin(angles)
    rot[:, 2, 1], rot[:, 2, 2] = np.sin(angles), np.cos(angles)
    p_rot = np.einsum("nij,jk,nlk->nil", rot, p_fac, rot)
    return pyrf.ts_tensor_xyz(generate_timeline(1.0, n_angles), p_rot)


@ddt
class CalcAgTestCase(unittest.TestCase):
    @data(0.0, generate_data(100))
    def test_calc_ag_input_type(self, inp):
        with self.assertRaises(TypeError):
            pyrf.calc_ag(inp)

    @data(
        generate_ts(64.0, 100, tensor_order=0), generate_ts(64.0, 100, tensor_order=1)
    )
    def test_calc_ag_input_value(self, inp):
        with self.assertRaises(ValueError):
            pyrf.calc_ag(inp)

    def test_calc_ag_output_type(self):
        result = pyrf.calc_ag(generate_ts(64.0, 100, tensor_order=2))

        # Output must be a xarray
        self.assertIsInstance(result, xr.DataArray)

    def test_calc_ag_output_value(self):
        result = pyrf.calc_ag(generate_ts(64.0, 100, tensor_order=2))
        self.assertEqual(result.ndim, 1)
        self.assertEqual(len(result), 100)
        self.assertListEqual(list(result.dims), ["time"])
        self.assertEqual(result.attrs["TENSOR_ORDER"], 0)

    def test_calc_ag_unequal_perp(self):
        # det P = 0.472 and det G = 1 * ((0.8 + 0.6) / 2) ** 2 = 0.49
        p_fac = np.array([[1.0, 0.1, 0.05], [0.1, 0.8, 0.0], [0.05, 0.0, 0.6]])
        result = pyrf.calc_ag(
            pyrf.ts_tensor_xyz(generate_timeline(1.0, 1), p_fac[None])
        )
        self.assertAlmostEqual(result.data[0], 0.018 / 0.962, places=12)

    def test_calc_ag_perp_rotation_invariant(self):
        # Rotating the perpendicular axes about B (first axis) must not change AG
        result = pyrf.calc_ag(_rotated_about_b())
        np.testing.assert_allclose(result.data, 0.018 / 0.962, rtol=1e-12)

    def test_agyrotropy_frame(self):
        # The four measures need field-aligned coordinates: a tensor labelled
        # in another frame raises, one labelled FAC or not labelled passes
        p_fac = _rotated_about_b()

        for func in [pyrf.calc_ag, pyrf.calc_agyro, pyrf.calc_dng, pyrf.calc_sqrtq]:
            with self.subTest(func=func.__name__):
                p_gse = p_fac.assign_attrs(COORDINATE_SYSTEM="GSE")

                with self.assertRaisesRegex(ValueError, "fac coordinates, not GSE"):
                    func(p_gse)

                func(p_fac.assign_attrs(COORDINATE_SYSTEM="FAC"))

    def test_calc_ag_nan(self):
        p_fac = np.tile(np.eye(3), (3, 1, 1))
        p_fac[1, 0, 1] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pyrf.calc_ag(pyrf.ts_tensor_xyz(generate_timeline(1.0, 3), p_fac))
        np.testing.assert_array_equal(result.data, [0.0, np.nan, 0.0])


class CalcAgyroTestCase(unittest.TestCase):
    def test_calc_agyro_input_type(self):
        self.assertIsNotNone(pyrf.calc_agyro(generate_ts(64.0, 100, tensor_order=2)))

        with self.assertRaises(TypeError):
            # Raises error if input is not a xarray
            pyrf.calc_agyro(0.0)
            pyrf.calc_agyro(generate_data(100))

    def test_calc_agyro_output_type(self):
        result = pyrf.calc_agyro(generate_ts(64.0, 100, tensor_order=2))

        # Output must be a xarray
        self.assertIsInstance(result, xr.DataArray)

    def test_calc_agyro_output_value(self):
        result = pyrf.calc_agyro(generate_ts(64.0, 100, tensor_order=2))
        self.assertEqual(result.ndim, 1)
        self.assertEqual(len(result), 100)
        self.assertListEqual(list(result.dims), ["time"])
        self.assertEqual(result.attrs["TENSOR_ORDER"], 0)

    def test_calc_agyro_input_shape(self):
        with self.assertRaises(ValueError):
            pyrf.calc_agyro(generate_ts(64.0, 100, tensor_order=1))

    def test_calc_agyro_perp_rotation_invariant(self):
        # The difference of the eigenvalues of the perpendicular block (0.8
        # and 0.6) over their sum, for any perpendicular axes, among them
        # those of "pp" (P22 = P33) and "qq" (P23 = 0)
        result = pyrf.calc_agyro(_rotated_about_b())
        np.testing.assert_allclose(result.data, 0.2 / 1.4, rtol=1e-12)


class CalcDngTestCase(unittest.TestCase):
    def test_calc_dng_input_type(self):
        self.assertIsNotNone(pyrf.calc_dng(generate_ts(64.0, 100, tensor_order=2)))

        with self.assertRaises(TypeError):
            # Raises error if input is not a xarray
            pyrf.calc_dng(0.0)
            pyrf.calc_dng(generate_data(100))

    def test_calc_dng_output_type(self):
        result = pyrf.calc_dng(generate_ts(64.0, 100, tensor_order=2))

        # Output must be a xarray
        self.assertIsInstance(result, xr.DataArray)

    def test_calc_dng_output_value(self):
        result = pyrf.calc_dng(generate_ts(64.0, 100, tensor_order=2))
        self.assertEqual(result.ndim, 1)
        self.assertEqual(len(result), 100)
        self.assertListEqual(list(result.dims), ["time"])
        self.assertEqual(result.attrs["TENSOR_ORDER"], 0)

    def test_calc_dng_input_shape(self):
        with self.assertRaises(ValueError):
            pyrf.calc_dng(generate_ts(64.0, 100, tensor_order=1))

    def test_calc_dng_perp_rotation_invariant(self):
        # 2 |N| / tr(P) with N = P - G, G = diag(1, 0.7, 0.7): off-diagonal
        # terms 0.1, 0.05, 0 and diagonal 0, 0.1, -0.1 (Aunai et al. 2013)
        result = pyrf.calc_dng(_rotated_about_b())
        expected = 2 * np.sqrt(2 * (0.1**2 + 0.05**2) + 2 * 0.1**2) / 2.4
        np.testing.assert_allclose(result.data, expected, rtol=1e-12)


@ddt
class CalcDtTestCase(unittest.TestCase):
    @data(0, generate_data(100))
    def test_calc_dt_input_type(self, value):
        with self.assertRaises(TypeError):
            # Raises error if input is not a xarray
            pyrf.calc_dt(value)

    @data(
        generate_ts(64.0, 100, tensor_order=0),
        generate_ts(64.0, 100, tensor_order=1),
        generate_ts(64.0, 100, tensor_order=2),
    )
    def test_calc_dt_output_type(self, value):
        result = pyrf.calc_dt(value)
        self.assertIsInstance(result, float)

    def test_calc_dt_values(self):
        self.assertAlmostEqual(pyrf.calc_dt(generate_ts(64.0, 100)), 1 / 64.0)

    def test_calc_dt_float_times(self):
        # Times in seconds raise TypeError (they would be read as nanoseconds)
        inp = xr.DataArray(np.arange(10.0), coords=[np.arange(10) * 0.5], dims=["time"])

        for func in [pyrf.calc_dt, pyrf.calc_fs]:
            with self.subTest(func=func.__name__):
                with self.assertRaisesRegex(TypeError, "datetime64"):
                    func(inp)

    @data(0, 1)
    def test_calc_dt_fewer_than_two_samples(self, n_samples):
        # NaN (undefined), without the RuntimeWarnings of the median of nothing
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pyrf.calc_dt(generate_ts(64.0, 100)[:n_samples])

        self.assertTrue(np.isnan(result))


@ddt
class CalcFsTestCase(unittest.TestCase):
    @data(0, generate_data(100))
    def test_calc_fs_input_type(self, value):
        with self.assertRaises(TypeError):
            # Raises error if input is not a xarray
            pyrf.calc_fs(value)

    def test_calc_fs_output_type(self):
        self.assertIsInstance(pyrf.calc_fs(generate_ts(64.0, 100)), float)

    @data("datetime64[ns]", "datetime64[us]", "datetime64[ms]")
    def test_calc_fs_time_unit(self, dtype):
        # Times in ns, us or ms (not assumed in ns)
        time = generate_timeline(100.0, 50).astype(dtype)
        inp = xr.DataArray(np.zeros(len(time)), coords=[time], dims=["time"])
        self.assertAlmostEqual(pyrf.calc_fs(inp), 100.0, places=9)
        self.assertAlmostEqual(pyrf.calc_fs(inp.to_dataset(name="x")), 100.0)

    @data(0, 1)
    def test_calc_fs_fewer_than_two_samples(self, n_samples):
        # NaN (undefined), without the RuntimeWarnings of the median of nothing
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pyrf.calc_fs(generate_ts(64.0, 100)[:n_samples])

        self.assertTrue(np.isnan(result))

    def test_calc_fs_one_sample_series_still_averaged(self):
        # The NaN is kept rather than an error: single-sample series (averaged
        # over an interval) go through avg_4sc and resample
        one = [generate_ts(64.0, 100, tensor_order=1)[:1] for _ in range(4)]
        result = pyrf.avg_4sc(one)
        expected = np.mean([o.data for o in one], axis=0)
        np.testing.assert_allclose(result.data, expected)

    def test_calc_fs_inverse_of_calc_dt(self):
        # The same median step as calc_dt (to the last digit)
        steps = np.random.default_rng(1).integers(7_800_000, 7_830_000, 1000)
        time = np.datetime64("2019-01-01", "ns") + np.cumsum(steps).astype(
            "timedelta64[ns]"
        )
        inp = xr.DataArray(np.zeros(len(time)), coords=[time], dims=["time"])
        self.assertEqual(pyrf.calc_fs(inp), 1 / pyrf.calc_dt(inp))


@ddt
class CalcSqrtQTestCase(unittest.TestCase):
    @data(0, generate_data(100))
    def test_calc_sqrtq_input_type(self, inp):
        with self.assertRaises(TypeError):
            # Raises error if input is not a xarray
            pyrf.calc_sqrtq(inp)

    @data(
        generate_ts(64.0, 100, tensor_order=0), generate_ts(64.0, 100, tensor_order=1)
    )
    def test_calc_sqrtq_input_value(self, inp):
        with self.assertRaises(ValueError):
            # Raises error if input is not a xarray
            pyrf.calc_sqrtq(inp)

    def test_calc_sqrtq_output_type(self):
        result = pyrf.calc_sqrtq(generate_ts(64.0, 100, tensor_order=2))
        self.assertIsInstance(result, xr.DataArray)

    def test_calc_sqrtq_output_value(self):
        result = pyrf.calc_sqrtq(generate_ts(64.0, 100, tensor_order=2))
        self.assertEqual(result.ndim, 1)
        self.assertEqual(len(result), 100)
        self.assertListEqual(list(result.dims), ["time"])
        self.assertEqual(result.attrs["TENSOR_ORDER"], 0)

    def test_calc_sqrtq_perp_rotation_invariant(self):
        # Q = 1 - 4 I2 / ((I1 - P_par) (I1 + 3 P_par)) from the invariants of P
        # (Swisdak 2016), for any perpendicular axes
        p_fac = _rotated_about_b()
        i_1 = 2.4
        i_2 = 0.8 + 0.6 + 0.48 - 0.1**2 - 0.05**2
        expected = np.sqrt(1 - 4 * i_2 / ((i_1 - 1.0) * (i_1 + 3.0)))
        np.testing.assert_allclose(pyrf.calc_sqrtq(p_fac).data, expected, rtol=1e-12)


class Cart2SphTestCase(unittest.TestCase):
    def test_cart2sph_output(self):
        result = pyrf.cart2sph(1.0, 1.0, 1.0)
        self.assertIsInstance(result[0], np.float64)
        self.assertIsInstance(result[1], np.float64)
        self.assertIsInstance(result[2], np.float64)

        result = pyrf.cart2sph(
            np.random.random(100), np.random.random(100), np.random.random(100)
        )
        self.assertIsInstance(result[0], np.ndarray)
        self.assertListEqual(
            list(result[0].shape),
            [
                100,
            ],
        )
        self.assertIsInstance(result[1], np.ndarray)
        self.assertListEqual(
            list(result[1].shape),
            [
                100,
            ],
        )
        self.assertIsInstance(result[2], np.ndarray)
        self.assertListEqual(
            list(result[2].shape),
            [
                100,
            ],
        )

    def test_cart2sph_angles(self):
        # Azimuth in (-pi, pi] (atan2), polar angle from the z axis
        x_cart = np.array([0.0, -1.0])
        y_cart = np.array([-1.0, 0.0])
        alpha, beta, r = pyrf.cart2sph(x_cart, y_cart, 0.0)

        np.testing.assert_allclose(alpha, [-np.pi / 2, np.pi])
        np.testing.assert_allclose(beta, np.pi / 2)
        np.testing.assert_allclose(r, 1.0)


class Cart2SphTsTestCase(unittest.TestCase):
    def test_cart2sph_ts_input(self):
        # TypeError and ValueError (AssertionError), one call per check
        for inp in [0.0, generate_data(100, tensor_order=1)]:
            with self.assertRaises(TypeError):
                pyrf.cart2sph_ts(inp)

        with self.assertRaisesRegex(ValueError, "vector"):
            pyrf.cart2sph_ts(generate_ts(64.0, 100, tensor_order=0))

        with self.assertRaisesRegex(ValueError, "direction_flag"):
            pyrf.cart2sph_ts(generate_ts(64.0, 100, tensor_order=1), 2)

    def test_cart2sph_ts_output(self):
        result = pyrf.cart2sph_ts(generate_ts(64.0, 100, tensor_order=1), 1)
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3])

        result = pyrf.cart2sph_ts(generate_ts(64.0, 100, tensor_order=1), -1)
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3])


class CdfEpoch2Datetime64TestCase(unittest.TestCase):
    def test_cdfepoch2datetime64_input_type(self):
        ref_time = 599572869184000000
        self.assertIsNotNone(pyrf.cdfepoch2datetime64(ref_time))
        time_line = np.arange(ref_time, int(ref_time + 100))
        self.assertIsNotNone(pyrf.cdfepoch2datetime64(time_line))
        self.assertIsNotNone(pyrf.cdfepoch2datetime64(list(time_line)))

    def test_cdfepoch2datetime64_output_type(self):
        ref_time = 599572869184000000
        self.assertIsInstance(pyrf.cdfepoch2datetime64(ref_time), np.ndarray)
        time_line = np.arange(ref_time, int(ref_time + 100))
        self.assertIsInstance(pyrf.cdfepoch2datetime64(time_line), np.ndarray)
        self.assertIsInstance(pyrf.cdfepoch2datetime64(list(time_line)), np.ndarray)

    def test_cdfepoch2datetime64_output_shape(self):
        ref_time = 599572869184000000
        self.assertEqual(len(pyrf.cdfepoch2datetime64(ref_time)), 1)
        time_line = np.arange(ref_time, int(ref_time + 100))
        self.assertEqual(len(pyrf.cdfepoch2datetime64(time_line)), 100)
        self.assertEqual(len(pyrf.cdfepoch2datetime64(list(time_line))), 100)

    def test_cdfepoch2datetime64_tt2000_values(self):
        result = pyrf.cdfepoch2datetime64([0, 631108869184000000])
        expected = np.array(
            ["2000-01-01T11:58:55.816", "2020-01-01T00:00:00"], dtype="datetime64[ns]"
        )
        np.testing.assert_array_equal(result, expected)

    def test_cdfepoch2datetime64_epoch_values(self):
        # CDF_EPOCH: milliseconds since 0000-01-01, sub-millisecond part kept
        result = pyrf.cdfepoch2datetime64(
            np.array([63745056000123.0, 63745056000123.5, 62167219200000.0])
        )
        expected = np.array(
            [
                "2020-01-01T00:00:00.123",
                "2020-01-01T00:00:00.1235",
                "1970-01-01T00:00:00",
            ],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(result.dtype, np.dtype("datetime64[ns]"))

    def test_cdfepoch2datetime64_epoch16_values(self):
        # CDF_EPOCH16: seconds since 0000-01-01 and picoseconds
        result = pyrf.cdfepoch2datetime64(
            np.array([63745056000 + 1002003004j, 62167219200 + 999j])
        )
        expected = np.array(
            ["2020-01-01T00:00:00.001002003", "1970-01-01T00:00:00"],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(result, expected)

    def test_cdfepoch2datetime64_invalid_type(self):
        with self.assertRaises(TypeError):
            pyrf.cdfepoch2datetime64(["2020-01-01"])

    def test_cdfepoch2datetime64_epoch_nat(self):
        # Fill (-1e31), pad (0.0, year 0), NaN and year 3000 are outside the
        # datetime64[ns] range: NaT (no wrap around)
        epochs = np.array([-1e31, 0.0, np.nan, 95649120000000.0, 63745056000123.0])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pyrf.cdfepoch2datetime64(epochs)
        expected = np.array(
            ["NaT", "NaT", "NaT", "NaT", "2020-01-01T00:00:00.123"],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(result, expected)

    def test_cdfepoch2datetime64_epoch16_nat(self):
        # Fill, pad, and picoseconds outside [0, 1e12)
        epochs = np.array(
            [
                -1e31 - 1e31j,
                0j,
                63745056000 - 1j,
                63745056000 + 1e12j,
                63745056000 + 1002003004j,
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pyrf.cdfepoch2datetime64(epochs)
        expected = np.array(
            ["NaT", "NaT", "NaT", "NaT", "2020-01-01T00:00:00.001002003"],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(result, expected)


@ddt
class CompressCwtTestCase(unittest.TestCase):
    @data(([], 10), (np.random.random((100, 100)), 100))
    @unpack
    def test_compress_cwt_input(self, cwt, nc):
        # TypeError (AssertionError)
        with self.assertRaises(TypeError):
            pyrf.compress_cwt(cwt, nc)

    def test_compress_cwt_output(self):
        times = generate_timeline(64.0, 1000)
        freqs = np.logspace(0, 3, 100)
        cwt_x = xr.DataArray(
            np.random.random((1000, 100)), coords=[times, freqs], dims=["time", "f"]
        )
        cwt_y = xr.DataArray(
            np.random.random((1000, 100)), coords=[times, freqs], dims=["time", "f"]
        )
        cwt_z = xr.DataArray(
            np.random.random((1000, 100)), coords=[times, freqs], dims=["time", "f"]
        )
        cwt = xr.Dataset({"x": cwt_x, "y": cwt_y, "z": cwt_z})
        result = pyrf.compress_cwt(cwt, 10)
        self.assertIsInstance(result[0], np.ndarray)

        self.assertIsInstance(result[1], np.ndarray)
        self.assertIsInstance(result[2], np.ndarray)

    def test_compress_cwt_1d(self):
        n_c = random.randint(2, 100)
        result = _compress_cwt_1d.__wrapped__(
            np.random.random((1000, 100)),
            np.arange(1000 // n_c) * n_c,
            n_c,
        )
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, (1000 // n_c, 100))

    @staticmethod
    def _cwt(data):
        times = generate_timeline(1.0, len(data))
        coords = {"time": times, "f": np.arange(data.shape[1], dtype=float)}
        return xr.Dataset({c: (["time", "f"], data.copy()) for c in "xyz"}, coords)

    def test_compress_cwt_nan(self):
        data = np.ones((100, 2))
        data[3, 0] = np.nan
        data[10:20, 1] = np.nan
        _, cwt_x, _, _ = pyrf.compress_cwt(self._cwt(data), 10)

        # NaNs are ignored in the averages; only all-NaN blocks are NaN
        self.assertEqual(cwt_x[0, 0], 1.0)
        self.assertTrue(np.isnan(cwt_x[1, 1]))
        self.assertEqual(np.sum(np.isnan(cwt_x)), 1)

    @data(5, 10, 7)
    def test_compress_cwt_blocks(self, n_c):
        data = np.tile(np.arange(100, dtype=float)[:, None], (1, 2))
        cwt = self._cwt(data)
        cwt_t, cwt_x, _, _ = pyrf.compress_cwt(cwt, n_c)

        # All the full blocks of nc points, stamped at their centre
        n_b = 100 // n_c
        expected = np.arange(n_b) * n_c + (n_c - 1) / 2
        self.assertEqual(cwt_x.shape, (n_b, 2))
        np.testing.assert_array_almost_equal(cwt_x[:, 0], expected)

        d_t = (cwt_t - cwt.time.data[0]) / np.timedelta64(1, "s")
        np.testing.assert_array_almost_equal(d_t, expected)


@ddt
class ConvertFACTestCase(unittest.TestCase):
    @data(
        (
            generate_data(100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            [1, 0, 0],
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_data(100, tensor_order=1),
            [1, 0, 0],
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            0,
        ),
    )
    @unpack
    def test_convert_fac_input_type(self, inp, b_bgd, r_xyz):
        with self.assertRaises(TypeError):
            pyrf.convert_fac(inp, b_bgd, r_xyz)

    @data(
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=0),
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=1),
        ),
        (
            generate_ts(64.0, 100, tensor_order=2),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
        ),
    )
    @unpack
    def test_convert_fac_input_shape(self, inp, b_bgd, r_xyz):
        with self.assertRaises(ValueError):
            pyrf.convert_fac(inp, b_bgd, r_xyz)

    @data(
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            None,
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 98, tensor_order=1),
            None,
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            np.random.random(3),
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 97, tensor_order=1),
        ),
        (
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
        ),
    )
    @unpack
    def test_convert_fac_output(self, inp, b_bgd, r_xyz):
        result = pyrf.convert_fac(inp, b_bgd, r_xyz)
        self.assertIsInstance(result, xr.DataArray)

    def test_convert_fac_values(self):
        time = generate_timeline(100.0, 10)
        k = np.arange(10.0)
        b_xyz = np.stack([0 * k + 1.0, 0.1 * k, 0 * k + 2.0], axis=1)
        b_bgd = pyrf.ts_vec_xyz(time, b_xyz)

        # Integer input is not truncated
        inp = pyrf.ts_vec_xyz(time, np.tile([1, 2, 3], (10, 1)))
        result = pyrf.convert_fac(inp, b_bgd)
        self.assertTrue(np.issubdtype(result.dtype, np.floating))
        expected = pyrf.convert_fac(inp.astype(np.float64), b_bgd)
        np.testing.assert_allclose(result.data, expected.data)
        b_hat = b_xyz / np.linalg.norm(b_xyz, axis=1, keepdims=True)
        np.testing.assert_allclose(result.data[:, 2], b_hat @ [1.0, 2.0, 3.0])

        # Same length on grids offset by 5 ms: the samples were paired by index
        b_off = pyrf.ts_vec_xyz(
            time + np.timedelta64(5, "ms"),
            np.stack([0 * k + 1.0, 0.1 * (k + 0.5), 0 * k + 2.0], axis=1),
        )
        result = pyrf.convert_fac(inp, b_off)
        np.testing.assert_allclose(result.data, expected.data, atol=1e-9)

    def test_convert_fac_frame(self):
        # The output is in the field-aligned frame, not in the frame of inp:
        # cotrans refuses it instead of rotating it as GSE
        time = generate_timeline(100.0, 10)
        b_bgd = pyrf.ts_vec_xyz(time, np.tile([1.0, 0.2, 2.0], (10, 1)))
        inp = pyrf.ts_vec_xyz(
            time, np.tile([1.0, 2.0, 3.0], (10, 1)), {"COORDINATE_SYSTEM": "GSE"}
        )
        result = pyrf.convert_fac(inp, b_bgd)
        self.assertEqual(result.attrs["COORDINATE_SYSTEM"], "fac")
        self.assertEqual(inp.attrs["COORDINATE_SYSTEM"], "GSE")
        with self.assertRaises(ValueError):
            pyrf.cotrans(result, "gsm")


@ddt
class CorrDerivTestCase(unittest.TestCase):
    @data(False, True)
    def test_corr_deriv_values(self, flag):
        # 1 Hz sines, the second 30 ms later, with no sample on a zero:
        # extrema at 0.25 + k / 2 s, inflections and zero crossings at k / 2 s
        t_sec = 0.0037 + np.arange(300) / 100
        t_0 = np.datetime64("2019-01-01T00:00:00", "ns")
        time = t_0 + (t_sec * 1e9).astype("timedelta64[ns]")
        inp0 = pyrf.ts_scalar(time, np.sin(2 * np.pi * t_sec))
        inp1 = pyrf.ts_scalar(time, np.sin(2 * np.pi * (t_sec - 0.03)))

        t1_d, t2_d, t1_dd, t2_dd = pyrf.corr_deriv(inp0, inp1, flag)

        def seconds(times):
            return (times - t_0) / np.timedelta64(1, "s")

        extrema = 0.25 + np.arange(6) / 2
        zeros = 0.5 + np.arange(5) / 2
        np.testing.assert_allclose(seconds(t1_d), extrema, atol=1e-3)
        np.testing.assert_allclose(seconds(t2_d), extrema + 0.03, atol=1e-3)
        np.testing.assert_allclose(seconds(t1_dd), zeros, atol=1e-3)
        np.testing.assert_allclose(seconds(t2_dd), zeros + 0.03, atol=1e-3)
        self.assertEqual(t1_d.dtype, np.dtype("datetime64[ns]"))


@ddt
class CotransTestCase(unittest.TestCase):
    def test_cotrans_same_frame_copy(self):
        # Same frame: a copy of the input, not the input object itself
        b_xyz = generate_ts(64.0, 10, tensor_order=1)
        b_xyz.attrs["COORDINATE_SYSTEM"] = "GSE"
        data = b_xyz.data.copy()
        for flag in ["gse>gse", "gse"]:
            result = pyrf.cotrans(b_xyz, flag)
            xr.testing.assert_identical(result, b_xyz)
            result.data[0, 0] = 999.0
            np.testing.assert_array_equal(b_xyz.data, data)

    @data(
        (0.0, "gse>gsm", True, TypeError, "must be a xarray.DataArray"),
        (generate_data(100), "gse>gsm", True, TypeError, "must be a xarray.DataArray"),
        (
            generate_ts(64.0, 100, tensor_order=1),
            "gsm",
            True,
            ValueError,
            "Transformation gsm is unknown",
        ),
        (
            generate_ts(64.0, 100, tensor_order=2),
            "gse>gsm",
            True,
            ValueError,
            "scalar or vector",
        ),
        (
            generate_ts(64.0, 100, tensor_order=1, attrs={"COORDINATE_SYSTEM": "gse"}),
            "gsm>sm",
            True,
            ValueError,
            "differ",
        ),
    )
    @unpack
    def test_cotrans_input(self, inp, flag, hapgood, error, message):
        with self.assertRaisesRegex(error, message):
            pyrf.cotrans(inp, flag, hapgood)

    @idata(itertools.product(["gei", "geo", "gse", "gsm", "mag", "sm"], repeat=2))
    def test_cotrans_output_trans(self, value):
        transf = f"{value[0]}>{value[1]}"

        inp = generate_ts(64.0, 100, tensor_order=1)
        result = pyrf.cotrans(inp, transf, hapgood=True)
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3])

        result = pyrf.cotrans(inp, transf, hapgood=False)
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3])

        inp.attrs["COORDINATE_SYSTEM"] = value[0]
        result = pyrf.cotrans(inp, transf, hapgood=False)
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3])

        result = pyrf.cotrans(inp, value[1], hapgood=False)
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3])

        result = pyrf.cotrans(inp, value[1], hapgood=True)
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3])

    def test_cotrans_output_exot(self):
        inp = generate_ts(64.0, 100, tensor_order=0)
        result = pyrf.cotrans(inp, "gse>gsm", hapgood=True)
        self.assertIsInstance(result, xr.DataArray)
        result = pyrf.cotrans(inp, "dipoledirectiongse", hapgood=True)
        self.assertIsInstance(result, xr.DataArray)

    def test_cotrans_flag_case(self):
        time = generate_timeline(1.0, 10)
        data_ = np.tile([1.0, 2.0, 3.0], (10, 1))
        inp = pyrf.ts_vec_xyz(time, data_)
        expected = pyrf.cotrans(inp, "gse>gsm")

        # Upper-case flags
        result = pyrf.cotrans(inp, "GSE>GSM")
        np.testing.assert_allclose(result.data, expected.data)
        self.assertEqual(result.attrs["COORDINATE_SYSTEM"], "GSM")

        # ... also if inp has a COORDINATE_SYSTEM attribute
        inp = pyrf.ts_vec_xyz(time, data_, attrs={"COORDINATE_SYSTEM": "GSE"})
        np.testing.assert_allclose(pyrf.cotrans(inp, "GSE>GSM").data, expected.data)
        np.testing.assert_allclose(pyrf.cotrans(inp, "Gsm").data, expected.data)

        # The dipole direction, also if inp has a COORDINATE_SYSTEM attribute
        expected = pyrf.cotrans(pyrf.ts_vec_xyz(time, data_), "dipoledirectiongse")
        result = pyrf.cotrans(inp, "DipoleDirectionGSE")
        np.testing.assert_allclose(result.data, expected.data)

    def test_cotrans_errors(self):
        inp = pyrf.ts_vec_xyz(
            generate_timeline(1.0, 10),
            np.tile([1.0, 2.0, 3.0], (10, 1)),
            attrs={"COORDINATE_SYSTEM": "gse"},
        )

        # Input frame in flag and in the attributes differ
        with self.assertRaises(ValueError):
            pyrf.cotrans(inp, "gsm>sm")

        # Unknown transformation
        with self.assertRaises(ValueError):
            pyrf.cotrans(inp, "gse>lmn")

        # No input frame
        with self.assertRaises(ValueError):
            pyrf.cotrans(pyrf.ts_vec_xyz(inp.time.data, inp.data), "gsm")

    @data(True, False)
    def test_cotrans_time_unit(self, hapgood):
        # A time coordinate in us (not assumed in ns)
        time = generate_timeline(1.0, 10)
        data_ = np.tile([1.0, 2.0, 3.0], (10, 1))
        expected = pyrf.cotrans(pyrf.ts_vec_xyz(time, data_), "gei>gsm", hapgood)

        inp = xr.DataArray(
            data_,
            coords=[time.astype("datetime64[us]"), ["x", "y", "z"]],
            dims=["time", "comp"],
        )
        result = pyrf.cotrans(inp, "gei>gsm", hapgood)
        np.testing.assert_allclose(result.data, expected.data, rtol=1e-12)

    @data(True, False)
    def test_cotrans_sidereal_time(self, hapgood):
        # GEI to GEO is a rotation by the Greenwich mean sidereal time (IAU 1982)
        time = np.array(
            [
                "2000-01-01T12:00:00",
                "2008-06-01T03:00:00",
                "2019-09-14T07:54:00",
                "2026-10-02T23:30:00",
            ],
            dtype="datetime64[ns]",
        )
        du = (time - np.datetime64("2000-01-01T12:00:00", "ns")) / np.timedelta64(
            1, "D"
        )
        du0 = np.floor(du - 0.5) + 0.5
        tu = du0 / 36525
        gmst = 24110.54841 + 8640184.812866 * tu + 0.093104 * tu**2 - 6.2e-6 * tu**3
        gmst = (gmst + 1.002737909350795 * (du - du0) * 86400) / 240

        inp = pyrf.ts_vec_xyz(time, np.tile([1.0, 0.0, 0.0], (len(time), 1)))
        result = pyrf.cotrans(inp, "gei>geo", hapgood=hapgood)
        theta = np.rad2deg(np.arctan2(-result.data[:, 1], result.data[:, 0]))

        # The USNO formula with UT, not TT (TT gives GEO 0.29 deg off)
        np.testing.assert_allclose((theta - gmst + 180) % 360 - 180, 0, atol=1e-3)
        self.assertAlmostEqual(theta[0] % 360, 280.46061837, delta=1e-3)

    @data(("gse>sm", 1), ("mag>sm", 1), ("sm>geo", 1), ("gse>gei", 0))
    @unpack
    def test_cotrans_dipole_once(self, flag, n_calls):
        # The dipole direction is computed once per call, with the same result
        module = sys.modules["pyrfu.pyrf.cotrans"]
        time = generate_timeline(1.0, 10)
        inp = pyrf.ts_vec_xyz(time, np.tile([1.0, 2.0, 3.0], (10, 1)))
        direct = module._dipole_direction_gse

        with mock.patch.object(module, "_dipole_direction_gse", wraps=direct) as dipole:
            result = pyrf.cotrans(inp, flag)

        self.assertEqual(dipole.call_count, n_calls)
        np.testing.assert_allclose(
            np.linalg.norm(result.data, axis=1), np.sqrt(14.0), rtol=1e-12
        )


@ddt
class CrossTestCase(unittest.TestCase):
    @data(
        (generate_data(100, tensor_order=1), generate_ts(64.0, 100, tensor_order=1)),
        (generate_ts(64.0, 100, tensor_order=1), generate_data(100, tensor_order=1)),
    )
    @unpack
    def test_cross_input_type(self, inp0, inp1):
        with self.assertRaises(TypeError):
            pyrf.cross(inp0, inp1)

    @data(
        (
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=0),
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=0),
        ),
        (
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=1),
        ),
    )
    @unpack
    def test_cross_input_shape(self, inp0, inp1):
        with self.assertRaises(ValueError):
            pyrf.cross(inp0, inp1)

    def test_cross_time_alignment(self):
        # Same length on grids offset by 5 ms: the samples were paired by index
        time = generate_timeline(100.0, 10)
        k = np.arange(10.0)
        e_xyz = pyrf.ts_vec_xyz(time, np.tile([1.0, 0.0, 0.0], (10, 1)))
        b_xyz = pyrf.ts_vec_xyz(
            time + np.timedelta64(5, "ms"), np.stack([0 * k, 0 * k, k], axis=1)
        )

        result = pyrf.cross(e_xyz, b_xyz)
        np.testing.assert_array_equal(result.time.data, time)
        np.testing.assert_allclose(result.data[:, 1], -(k - 0.5), atol=1e-9)

        # Same times: no resampling
        result = pyrf.cross(e_xyz, pyrf.ts_vec_xyz(time, b_xyz.data))
        np.testing.assert_array_equal(result.data[:, 1], -k)

    def test_cross_output(self):
        result = pyrf.cross(
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
        )
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3])

        result = pyrf.cross(
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 97, tensor_order=1),
        )
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3])

    def test_dot_input(self):
        # A vector and a scalar are not broadcast
        vec = generate_ts(64.0, 3, tensor_order=1)

        with self.assertRaises(TypeError):
            pyrf.dot(vec, vec.data)

        for other in [generate_ts(64.0, 3, tensor_order=0), vec[:, :2]]:
            with self.assertRaisesRegex(ValueError, "vectors of the same size"):
                pyrf.dot(vec, other)

        np.testing.assert_allclose(
            pyrf.dot(vec, vec).data, np.sum(vec.data**2, axis=1), rtol=1e-12
        )


class ProductsFramesTestCase(unittest.TestCase):
    # Products and projections of vectors: the inputs in one coordinate
    # system, the vector outputs labelled with it (mean: field-aligned)
    @staticmethod
    def _vec(values, frame):
        attrs = {}
        if frame is not None:
            attrs["COORDINATE_SYSTEM"] = frame
        data = np.tile(values, (10, 1)) + 0.01 * np.arange(10)[:, None]
        return pyrf.ts_vec_xyz(generate_timeline(1.0, 10), data, attrs)

    def test_products_frames_labels(self):
        e_xyz = self._vec([1.0, 2.0, 0.0], "GSE")
        b_xyz = self._vec([0.0, 0.0, 20.0], None)
        r_xyz = self._vec([1e4, 0.0, 0.0], None)
        s_xyz, int_s = pyrf.poynting_flux(e_xyz, b_xyz)

        for out in [
            pyrf.cross(e_xyz, b_xyz),
            s_xyz,
            int_s,
            pyrf.dec_par_perp(e_xyz, b_xyz)[1],
        ]:
            self.assertEqual(out.attrs["COORDINATE_SYSTEM"], "GSE")

        result = pyrf.mean(e_xyz, r_xyz, b_xyz)
        self.assertEqual(result.attrs["COORDINATE_SYSTEM"], "fac")
        np.testing.assert_allclose(
            result.data, pyrf.convert_fac(e_xyz, b_xyz, r_xyz).data, atol=1e-12
        )

    def test_products_frames_mismatch(self):
        e_xyz = self._vec([1.0, 2.0, 0.0], "GSE")
        b_xyz = self._vec([0.0, 0.0, 20.0], "GSM")
        r_xyz = self._vec([1e4, 0.0, 0.0], "GSE")

        for name, func in [
            ("cross", lambda: pyrf.cross(e_xyz, b_xyz)),
            ("dot", lambda: pyrf.dot(e_xyz, b_xyz)),
            ("ang", lambda: pyrf.ang(e_xyz, b_xyz)),
            ("poynting_flux", lambda: pyrf.poynting_flux(e_xyz, b_xyz)),
            ("dec_par_perp", lambda: pyrf.dec_par_perp(e_xyz, b_xyz)),
            ("convert_fac", lambda: pyrf.convert_fac(e_xyz, b_xyz)),
            ("lmn", lambda: pyrf.lmn(e_xyz, b_xyz, [1.0, 0.0, 0.0])),
            ("eb_nrf", lambda: pyrf.eb_nrf(e_xyz, b_xyz, [300.0, 0.0, 0.0])),
            ("mean", lambda: pyrf.mean(e_xyz, r_xyz, b_xyz)),
        ]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "same coordinate system"):
                    func()

    def test_physics_frames(self):
        # vht, walen, jz and edb: the vector outputs in the coordinate system
        # of the inputs (that of E or V when B has none); inputs in different
        # ones refused
        e_xyz = self._vec([1.0, 2.0, 0.5], "GSE")
        v_xyz = self._vec([-300.0, 50.0, 20.0], "GSE")
        b_xyz = self._vec([5.0, -3.0, 20.0], None)
        n_i = pyrf.ts_scalar(e_xyz.time.data, np.full(10, 10.0))
        b_t = b_xyz + self._vec([0.0, 1.0, 0.0], None) * np.arange(10)[:, None]

        _, e_ht, _ = pyrf.vht(e_xyz, b_xyz)
        _, _, _, v_tht, v_a = pyrf.walen(v_xyz, b_xyz, n_i, [-300.0, 0.0, 0.0])
        j_b = pyrf.jz(v_xyz, b_t)[0]
        n_j = pyrf.jz(v_xyz, b_t, method="A")[2]
        e_dsl = self._vec([1.0, 2.0, 0.0], "DSL")
        e_z = pyrf.edb(e_dsl, b_xyz.assign_attrs(COORDINATE_SYSTEM="DMPA"))[0]

        for out in [e_ht, v_tht, v_a, j_b, n_j]:
            self.assertEqual(out.attrs["COORDINATE_SYSTEM"], "GSE")

        self.assertEqual(e_z.attrs["COORDINATE_SYSTEM"], "DSL")

        b_gsm = b_xyz.assign_attrs(COORDINATE_SYSTEM="GSM")
        for name, func in [
            ("vht", lambda: pyrf.vht(e_xyz, b_gsm)),
            ("walen", lambda: pyrf.walen(v_xyz, b_gsm, n_i, [0.0, 0.0, 0.0])),
            ("jz", lambda: pyrf.jz(v_xyz, b_gsm)),
            ("edb", lambda: pyrf.edb(e_dsl, b_gsm)),
        ]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "same coordinate system"):
                    func()

    def test_spin_plane_frames(self):
        # edb, and vht with no_ez, use the spin-plane components: inputs in a
        # despun frame (DSL, DMPA, DBCS) or unlabelled, GSE refused
        e_dsl = self._vec([1.0, 2.0, 0.0], "DSL")
        b_dmpa = self._vec([5.0, -3.0, 20.0], "DMPA")
        e_gse = self._vec([1.0, 2.0, 0.0], "GSE")
        b_gse = self._vec([5.0, -3.0, 20.0], "GSE")

        pyrf.edb(e_dsl, b_dmpa)
        pyrf.vht(e_dsl, b_dmpa, no_ez=True)
        pyrf.vht(e_gse, b_gse)

        with self.assertRaisesRegex(ValueError, "despun coordinates, not GSE"):
            pyrf.edb(e_gse, b_gse)

        with self.assertRaisesRegex(ValueError, "despun coordinates, not GSE"):
            pyrf.vht(e_gse, b_gse, no_ez=True)

    def test_waves_frames(self):
        # ebsp, wave_detection, wavepolarize_means and match_phibe_dir: the
        # wave and background fields in one coordinate system
        e_xyz = self._vec([1.0, 2.0, 0.5], "GSE")
        b_gsm = self._vec([5.0, -3.0, 20.0], "GSM")

        for name, func in [
            ("ebsp", lambda: pyrf.ebsp(e_xyz, e_xyz, b_gsm, b_gsm, None, "pc12")),
            ("wave_detection", lambda: pyrf.wave_detection(e_xyz, b_gsm, 1e-7)),
            ("wavepolarize_means", lambda: pyrf.wavepolarize_means(e_xyz, b_gsm)),
            ("match_phibe_dir", lambda: pyrf.match_phibe_dir(b_gsm, e_xyz)),
        ]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "same coordinate system"):
                    func()


@ddt
class DateStrTestCase(unittest.TestCase):
    def test_date_str_input(self):
        # TypeError and ValueError (AssertionError)
        with self.assertRaises(TypeError):
            pyrf.date_str("2019-01-01T00:00:00")

        with self.assertRaises(TypeError):
            pyrf.date_str([np.datetime64("2019-01-01T00:00:00"), "2019-01-01T00:10:00"])

        with self.assertRaisesRegex(ValueError, "two elements"):
            pyrf.date_str(["2019-01-01T00:00:00"])

        tint = ["2019-01-01T00:00:00.000000000", "2019-01-01T00:10:00.000000000"]
        for fmt in [0, 5]:
            with self.assertRaisesRegex(ValueError, "fmt"):
                pyrf.date_str(tint, fmt)

        with self.assertRaises(ValueError):
            pyrf.date_str(["2019-01-01 noon", "2019-01-01T00:10:00"])

    @data(
        "2019-09-14T07:54:00",
        "2019-09-14T07:54:00.000",
        "2019-09-14T07:54:00.000000",
        "2019-09-14T07:54:00.000000000",
    )
    def test_date_str_precisions(self, start):
        # All the precisions, including the standard tint format ("...00.000")
        tint = [start, start.replace("07:54", "08:11")]
        expected = [
            "20190914_0754",
            "190914075400",
            "20190914_075400_081100",
            "20190914_075400_20190914_081100",
        ]
        self.assertListEqual(
            [pyrf.date_str(tint, fmt) for fmt in range(1, 5)], expected
        )

    def test_date_str_truncates_seconds(self):
        tint = ["2019-09-14T07:54:00.999999999", "2019-09-14T08:11:59.999999999"]
        self.assertEqual(pyrf.date_str(tint, 3), "20190914_075400_081159")

    @idata(range(1, 5))
    def test_date_str_output(self, value):
        tint = ["2019-01-01T00:00:00.000000000", "2019-01-01T00:10:00.000000000"]
        result = pyrf.date_str(tint, value)
        self.assertIsInstance(result, str)


class Datetime2Iso8601TestCase(unittest.TestCase):
    def test_datetime2iso8601_input_type(self):
        ref_time = datetime.datetime(2019, 1, 1, 0, 0, 0, 0)
        time_line = [ref_time + datetime.timedelta(seconds=i) for i in range(10)]
        self.assertIsNotNone(pyrf.datetime2iso8601(ref_time))
        self.assertIsNotNone(pyrf.datetime2iso8601(time_line))

    def test_datetime2iso8601_output_type(self):
        ref_time = datetime.datetime(2019, 1, 1, 0, 0, 0, 0)
        time_line = [ref_time + datetime.timedelta(seconds=i) for i in range(10)]
        self.assertIsInstance(pyrf.datetime2iso8601(ref_time), str)
        self.assertIsInstance(pyrf.datetime2iso8601(time_line), list)

    def test_datetime2iso8601_output_shape(self):
        ref_time = datetime.datetime(2019, 1, 1, 0, 0, 0, 0)
        time_line = [ref_time + datetime.timedelta(seconds=i) for i in range(10)]

        # ISO8601 contains 29 characters (nanosecond precision)
        self.assertEqual(len(pyrf.datetime2iso8601(ref_time)), 29)
        self.assertEqual(len(pyrf.datetime2iso8601(time_line)), 10)

    def test_datetime2iso8601_datetime64(self):
        # numpy.datetime64 times, as those of a time series
        time = np.array(
            ["2019-01-01T00:00:00.123456789", "2019-01-01T00:00:01"],
            dtype="datetime64[ns]",
        )
        expected = ["2019-01-01T00:00:00.123456789", "2019-01-01T00:00:01.000000000"]
        self.assertListEqual(pyrf.datetime2iso8601(time), expected)
        self.assertListEqual(pyrf.datetime2iso8601(list(time)), expected)
        self.assertEqual(pyrf.datetime2iso8601(time[0]), expected[0])
        self.assertIs(type(pyrf.datetime2iso8601(time)[0]), str)

    def test_datetime2iso8601_datetime_unchanged(self):
        time = datetime.datetime(2019, 1, 1, 0, 0, 0, 123456)
        self.assertEqual(pyrf.datetime2iso8601(time), "2019-01-01T00:00:00.123456000")

    def test_datetime2iso8601_datetime_microseconds(self):
        # Microseconds and the wall time of an aware datetime, as with pandas
        naive = datetime.datetime(2019, 1, 1, 12, 30, 15, 123456)
        aware = naive.replace(tzinfo=datetime.timezone(datetime.timedelta(hours=2)))
        for time in [naive, aware]:
            self.assertEqual(
                pyrf.datetime2iso8601(time), "2019-01-01T12:30:15.123456000"
            )

    def test_datetime2iso8601_invalid(self):
        with self.assertRaises(TypeError):
            pyrf.datetime2iso8601("2019-01-01T00:00:00")


@ddt
class Datetime642Iso8601TestCase(unittest.TestCase):
    @data(
        datetime.datetime(2019, 1, 1, 0, 0, 0),
        "2019-01-01T00:00:00.000000000",
    )
    def test_datetime642iso8601_input(self, value):
        with self.assertRaises(TypeError):
            pyrf.datetime642iso8601(value)

    @data(np.datetime64("2019-01-01T00:00:00.000000000"), generate_timeline(64.0, 100))
    def test_datetime642iso8601_output(self, value):
        self.assertIsInstance(pyrf.datetime642iso8601(value), np.ndarray)


@ddt
class Datetime642TtnsTestCase(unittest.TestCase):
    @data(
        datetime.datetime(2019, 1, 1, 0, 0, 0),
        "2019-01-01T00:00:00.000000000",
    )
    def test_datetime642ttns_input(self, value):
        with self.assertRaises(TypeError):
            pyrf.datetime642ttns(value)

    @data(np.datetime64("2019-01-01T00:00:00.000000000"), generate_timeline(64.0, 100))
    def test_datetime642ttns_output(self, value):
        self.assertIsInstance(pyrf.datetime642ttns(value), np.ndarray)

    def test_datetime642ttns_values(self):
        time = np.array(
            [
                "2000-01-01T11:58:55.816",
                "2016-12-31T23:59:59",
                "2017-01-01T00:00:00",
                "2020-01-01T00:00:00",
                "NaT",
            ],
            dtype="datetime64[ns]",
        )
        time_copy = time.copy()
        result = pyrf.datetime642ttns(time)
        # The 2016-12-31 leap second makes the last day of 2016 one second
        # longer, and NaT maps to the CDF_TT2000 fill value
        expected = [
            0,
            536500867184000000,
            536500869184000000,
            631108869184000000,
            np.iinfo(np.int64).min,
        ]
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(result.dtype, np.int64)
        np.testing.assert_array_equal(time, time_copy)

    def test_datetime642ttns_units(self):
        time = np.datetime64("2020-01-01T00:00:00.123456", "us")
        np.testing.assert_array_equal(pyrf.datetime642ttns(time), [631108869307456000])

    def test_datetime642ttns_round_trip(self):
        time = generate_timeline(64.0, 100)
        np.testing.assert_array_equal(
            pyrf.ttns2datetime64(pyrf.datetime642ttns(time)), time
        )

    def test_datetime642ttns_range(self):
        # First and last times that both datetime64[ns] and CDF_TT2000 hold,
        # and NaT in a coarse unit
        time = np.array(
            ["1707-09-22T12:12:10.961224194", "2262-04-11T23:47:16.854775807"],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(
            pyrf.datetime642ttns(time),
            [np.iinfo(np.int64).min + 2, 8276644106038775807],
        )
        np.testing.assert_array_equal(
            pyrf.datetime642ttns(
                np.array(["2020-01-01", "NaT"], dtype="datetime64[D]")
            ),
            [631108869184000000, np.iinfo(np.int64).min],
        )

    @data(
        np.datetime64("3000-01-01", "us"),
        np.datetime64("1600-01-01", "s"),
        np.datetime64("1700-01-01", "ns"),
        np.array(["2020-01-01", "2262-04-12"], dtype="datetime64[D]"),
    )
    def test_datetime642ttns_out_of_range(self, value):
        # Out of the datetime64[ns] or pycdfpp range: ValueError, no wrap
        with self.assertRaises(ValueError):
            pyrf.datetime642ttns(value)


@ddt
class Datetime642UnixTestCase(unittest.TestCase):
    @data(
        datetime.datetime(2019, 1, 1, 0, 0, 0),
        "2019-01-01T00:00:00.000000000",
        np.datetime64("2019-01-01T00:00:00.000000000"),
    )
    def test_datetime642unix_input(self, value):
        with self.assertRaises(TypeError):
            pyrf.datetime642unix(value)

    @data(
        [np.datetime64("2019-01-01T00:00:00.000000000")], generate_timeline(64.0, 100)
    )
    def test_datetime642unix_output(self, value):
        self.assertIsInstance(pyrf.datetime642unix(value), np.ndarray)

    def test_datetime642unix_empty_and_types(self):
        # An empty input gives an empty array; the type
        # is that of the elements: object arrays of datetime64 are accepted,
        # strings and datetime objects are not
        for value in [[], np.array([], dtype="datetime64[ns]")]:
            result = pyrf.datetime642unix(value)
            self.assertEqual(result.shape, (0,))
            self.assertEqual(result.dtype, np.float64)

        time = np.array([np.datetime64("2019-01-01T00:00:00.5")], dtype=object)
        np.testing.assert_array_equal(pyrf.datetime642unix(time), [1546300800.5])

        for value in [["2019-01-01T00:00:00"], [datetime.datetime(2019, 1, 1)]]:
            with self.assertRaises(TypeError):
                pyrf.datetime642unix(value)


class TimeUnitsTestCase(unittest.TestCase):
    def test_datetime642iso8601_units(self):
        # Any datetime64 unit (s, min, h, D), so also datetime2iso8601 of a
        # scalar in s or D and the tint of get_ts
        expected = "2019-01-01T00:00:00.000000000"
        for unit in ["ns", "us", "ms", "s", "m", "h", "D"]:
            time = np.array(["2019-01-01"], dtype=f"datetime64[{unit}]")
            self.assertEqual(pyrf.datetime642iso8601(time)[0], expected)

        self.assertEqual(pyrf.datetime2iso8601(np.datetime64("2019-01-01")), expected)
        self.assertEqual(
            pyrf.datetime2iso8601(np.datetime64("2019-01-01T00:00:00")), expected
        )

    def test_datetime642unix_nat(self):
        # NaN for NaT, as iso86012unix
        time = np.array(["NaT", "2019-01-01"], dtype="datetime64[ns]")
        np.testing.assert_array_equal(
            pyrf.datetime642unix(time), [np.nan, 1546300800.0]
        )


class Unix2Datetime64TestCase(unittest.TestCase):
    def test_unix2datetime64_input(self):
        with self.assertRaises(TypeError):
            pyrf.unix2datetime64(1.0)

    def test_unix2datetime64_values(self):
        # Rounded to the nearest ns (65 us * 1e9 = 64999.99999999999)
        result = pyrf.unix2datetime64([6.5e-5, 1.29e-4, 1.5])
        expected = np.array([65000, 129000, 1500000000], dtype="datetime64[ns]")
        np.testing.assert_array_equal(result, expected)

        # Round trip at the float64 resolution of Unix seconds (256 ns in 2026)
        time = np.datetime64("2026-09-29T12:34:56.123456", "ns") + np.arange(10)
        round_trip = pyrf.unix2datetime64(pyrf.datetime642unix(time))
        np.testing.assert_array_less(np.abs((round_trip - time).astype(np.int64)), 129)

    def test_unix2datetime64_nan(self):
        # NaN gives NaT, without warning (not the cast of NaN to int64,
        # 1970-01-01 on arm64)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pyrf.unix2datetime64([np.nan, 1.5])

        self.assertTrue(np.isnat(result[0]))
        self.assertEqual(result[1], np.datetime64("1970-01-01T00:00:01.5", "ns"))


@ddt
class DecParPerpTestCase(unittest.TestCase):
    @data(
        (
            generate_data(100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            False,
            TypeError,
            "must be xarray.DataArray",
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_data(100, tensor_order=1),
            False,
            TypeError,
            "must be xarray.DataArray",
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            0,
            TypeError,
            "flag_spin_plane must be a bool",
        ),
        (
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=1),
            False,
            ValueError,
            "inp must be a vector",
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=0),
            False,
            ValueError,
            "b_bgd must be a vector",
        ),
    )
    @unpack
    def test_dec_par_perp_input(self, inp, b_bgd, flag_spin_plane, error, message):
        with self.assertRaisesRegex(error, message):
            pyrf.dec_par_perp(inp, b_bgd, flag_spin_plane)

    def test_dec_par_perp_components(self):
        # 3 components, or 2 for inp in the spin plane (only x and y used)
        b_xyz = generate_ts(64.0, 100, tensor_order=1)
        e_xyz = generate_ts(64.0, 100, tensor_order=1)
        e_xy = e_xyz[:, :2]

        with self.assertRaisesRegex(ValueError, "inp must be a vector of 3"):
            pyrf.dec_par_perp(e_xy, b_xyz)

        with self.assertRaisesRegex(ValueError, "b_bgd must be a vector of 3"):
            pyrf.dec_par_perp(e_xyz, b_xyz[:, :2], True)

        for a_xy, a_xyz in zip(
            pyrf.dec_par_perp(e_xy, b_xyz, True), pyrf.dec_par_perp(e_xyz, b_xyz, True)
        ):
            np.testing.assert_array_equal(a_xy.data, a_xyz.data)

    @data(
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            False,
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1) * 1e-4,
            False,
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            True,
        ),
    )
    @unpack
    def test_dec_par_perp_output(self, inp, b_bgd, flag_spin_plane):
        a_para, a_perp, alpha = pyrf.dec_par_perp(inp, b_bgd, flag_spin_plane)
        self.assertIsInstance(a_para, xr.DataArray)
        self.assertIsInstance(a_perp, xr.DataArray)


@ddt
class DistAppendTestCase(unittest.TestCase):
    @data(
        (None, generate_vdf(64.0, 100, [32, 32, 16])),
        (generate_vdf(64.0, 100, [32, 32, 16]), generate_vdf(64.0, 100, [32, 32, 16])),
    )
    @unpack
    def test_dist_append_output(self, inp0, inp1):
        result = pyrf.dist_append(inp0, inp1)
        self.assertIsInstance(result, xr.Dataset)

    def test_dist_append_attrs_unchanged(self):
        # The stacked delta energies are not written into the first VDF's attrs
        inp0 = generate_vdf(64.0, 10, [32, 32, 16])
        inp1 = generate_vdf(64.0, 10, [32, 32, 16])
        attrs = {k: np.array(v, copy=True) for k, v in inp0.attrs.items()}

        result = pyrf.dist_append(inp0, inp1)

        self.assertListEqual(list(inp0.attrs), list(attrs))
        for key, value in attrs.items():
            np.testing.assert_array_equal(inp0.attrs[key], value)
        self.assertTupleEqual(result.attrs["delta_energy_plus"].shape, (20, 32))

    def test_dist_append_delta_time(self):
        inp0 = generate_vdf(64.0, 10, [32, 32, 16])
        inp1 = generate_vdf(64.0, 5, [32, 32, 16])
        for i, inp in enumerate([inp0, inp1]):
            inp.attrs["delta_time_minus"] = np.full(len(inp.time), 0.1 * (i + 1))
            inp.attrs["delta_time_plus"] = np.full(len(inp.time), 0.2 * (i + 1))

        result = pyrf.dist_append(inp0, inp1)
        np.testing.assert_array_equal(
            result.attrs["delta_time_minus"], np.hstack([[0.1] * 10, [0.2] * 5])
        )
        np.testing.assert_array_equal(
            result.attrs["delta_time_plus"], np.hstack([[0.2] * 10, [0.4] * 5])
        )

    def test_dist_append_compressionloss(self):
        # The compression indicators of the two files joined, left out if one
        # has none
        inp0 = generate_vdf(64.0, 4, [32, 32, 16])
        inp1 = generate_vdf(64.0, 3, [32, 32, 16])
        inp0.attrs["compressionloss"] = np.zeros(4, dtype=np.uint8)
        inp1.attrs["compressionloss"] = np.ones(3, dtype=np.uint8)

        result = pyrf.dist_append(inp0, inp1)
        np.testing.assert_array_equal(
            result.attrs["compressionloss"], [0, 0, 0, 0, 1, 1, 1]
        )

        inp1.attrs.pop("compressionloss")
        self.assertNotIn("compressionloss", pyrf.dist_append(inp0, inp1).attrs)

    def test_dist_append_errorflags(self):
        # The quality flags of the two files joined, left out if one has none
        inp0 = generate_vdf(64.0, 4, [32, 32, 16])
        inp1 = generate_vdf(64.0, 3, [32, 32, 16])
        inp0.attrs["errorflags"] = np.zeros(4, dtype=np.uint32)
        inp1.attrs["errorflags"] = np.full(3, 2, dtype=np.uint32)

        result = pyrf.dist_append(inp0, inp1)
        np.testing.assert_array_equal(result.attrs["errorflags"], [0, 0, 0, 0, 2, 2, 2])

        inp1.attrs.pop("errorflags")
        self.assertNotIn("errorflags", pyrf.dist_append(inp0, inp1).attrs)

    def test_dist_append_phi_widths(self):
        # The azimuthal widths and the coverage (time, phi) of HPCA, FEEPS
        # and vdf_shift skymaps joined as the other per-time attributes
        inp0 = generate_vdf(64.0, 5, [32, 32, 16])
        inp1 = generate_vdf(64.0, 3, [32, 32, 16])

        for i, inp in enumerate([inp0, inp1]):
            for key in ["delta_phi_minus", "delta_phi_plus", "coverage"]:
                inp.attrs[key] = np.full((len(inp.time), 32), i + 1.0)

        result = pyrf.dist_append(inp0, inp1)

        for key in ["delta_phi_minus", "delta_phi_plus", "coverage"]:
            expected = np.vstack([np.ones((5, 32)), np.full((3, 32), 2.0)])
            np.testing.assert_array_equal(result.attrs[key], expected)

    def test_dist_append_missing_widths(self):
        # Energy widths missing or None as get_dist gives for files without
        # them, half widths in inp0 only: left out
        for missing in [{}, {"delta_energy_plus": None, "delta_energy_minus": None}]:
            inp0 = generate_vdf(64.0, 4, [32, 32, 16])
            inp1 = generate_vdf(64.0, 3, [32, 32, 16])
            inp0.attrs["delta_time_minus"] = np.full(4, 0.1)

            for key in ["delta_energy_plus", "delta_energy_minus"]:
                inp1.attrs.pop(key)

            inp1.attrs.update(missing)
            result = pyrf.dist_append(inp0, inp1)

            self.assertEqual(len(result.time), 7)

            for key in ["delta_energy_plus", "delta_energy_minus", "delta_time_minus"]:
                self.assertNotIn(key, result.attrs)

    def test_dist_append_input(self):
        # TypeError (AssertionError)
        vdf = generate_vdf(64.0, 10, [32, 32, 16])

        with self.assertRaisesRegex(TypeError, "inp1"):
            pyrf.dist_append(vdf, vdf.data)

        with self.assertRaisesRegex(TypeError, "inp0"):
            pyrf.dist_append(vdf.data, vdf)

        # Distributions in different units (labelled with the first ones)
        vdf_m = vdf.copy(deep=True)
        vdf_m.data.attrs["UNITS"] = "s^3/m^6"

        with self.assertRaisesRegex(ValueError, "different UNITS"):
            pyrf.dist_append(vdf, vdf_m)


@ddt
class DynamicPressTestCase(unittest.TestCase):
    @data(
        (
            generate_data(100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=1),
            random.choice(["ions", "electrons"]),
        ),
        (
            generate_ts(64.0, 100, tensor_order=0),
            generate_data(100, tensor_order=1),
            random.choice(["ions", "electrons"]),
        ),
        (
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=1),
            42,
        ),
    )
    @unpack
    def test_dynamic_press_input_type(self, n_s, v_xyz, specie):
        with self.assertRaises(TypeError):
            pyrf.dynamic_press(n_s, v_xyz, specie)

    @data(
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            random.choice(["ions", "electrons"]),
        ),
        (
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=0),
            random.choice(["ions", "electrons"]),
        ),
        (
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=1),
            "I AM GROOT!!",
        ),
    )
    @unpack
    def test_dynamic_press_input_value(self, n_s, v_xyz, specie):
        with self.assertRaises(ValueError):
            pyrf.dynamic_press(n_s, v_xyz, specie)

    @data("ions", "electrons")
    def test_dynamic_press_output(self, value):
        result = pyrf.dynamic_press(
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=1),
            value,
        )
        self.assertIsInstance(result, xr.DataArray)
        self.assertEqual(result.ndim, 1)

    def test_dynamic_press_values(self):
        # 5 cm^-3 at 400 km/s: 5e6 * m_p * (4e5) ** 2 = 1.338 nPa
        time = generate_timeline(1.0, 4)
        n_s = pyrf.ts_scalar(time, np.full(4, 5.0))
        v_xyz = pyrf.ts_vec_xyz(time, np.tile([0.0, -400.0, 0.0], (4, 1)))

        result = pyrf.dynamic_press(n_s, v_xyz, "ions")
        p_ion = 5e6 * constants.m_p * 4e5**2 * 1e9
        np.testing.assert_allclose(result.data, p_ion, rtol=1e-12)
        self.assertAlmostEqual(p_ion, 1.338, places=3)
        self.assertEqual(result.attrs["UNITS"], "nPa")

        # Any species of the table: alphas (He2+) are 3.97 times heavier
        result = pyrf.dynamic_press(n_s, v_xyz, "alphas")
        m_alpha = constants.physical_constants["alpha particle mass"][0]
        np.testing.assert_allclose(result.data, p_ion * m_alpha / constants.m_p)

        result = pyrf.dynamic_press(n_s, v_xyz, "electrons")
        p_ele = p_ion * constants.m_e / constants.m_p
        np.testing.assert_allclose(result.data, p_ele, rtol=1e-12)

    def test_dynamic_press_time_alignment(self):
        # V_x = 400 + 10 t km/s sampled half a second later than n
        time = generate_timeline(1.0, 6)
        n_s = pyrf.ts_scalar(time, np.full(6, 2.0))
        t_v = np.arange(6) + 0.5
        v_xyz = pyrf.ts_vec_xyz(
            time + np.timedelta64(500, "ms"),
            np.column_stack([400.0 + 10 * t_v, np.zeros(6), np.zeros(6)]),
        )

        result = pyrf.dynamic_press(n_s, v_xyz)
        v_x = 400.0 + 10 * np.arange(6)
        expected = 2e6 * constants.m_p * (1e3 * v_x) ** 2 * 1e9
        np.testing.assert_allclose(result.data, expected, rtol=1e-9)
        np.testing.assert_array_equal(result.time.data, time)

    def test_dynamic_press_specie(self):
        # species, formerly specie (deprecated since 2.6.6)
        n_s = generate_ts(64.0, 100, tensor_order=0)
        v_xyz = generate_ts(64.0, 100, tensor_order=1)

        with self.assertWarnsRegex(FutureWarning, "'specie' of dynamic_press"):
            old = pyrf.dynamic_press(n_s, v_xyz, specie="alphas")

        result = pyrf.dynamic_press(n_s, v_xyz, species="alphas")
        xr.testing.assert_identical(old, result)


@ddt
class EnergyToSpeedTestCase(unittest.TestCase):
    def test_energy_to_speed_limits(self):
        # Low energy: v = sqrt(2 e E / m) (1 - 3 eps / 4), eps = e E / (m c^2),
        # to O(eps^2), with no cancellation at 1 meV (eps = 2e-9)
        energy = np.array([1e-3, 1e-1, 1.0])
        eps = constants.e * energy / (constants.m_e * constants.c**2)
        v_low = np.sqrt(2 * constants.e * energy / constants.m_e) * (1 - 0.75 * eps)
        np.testing.assert_allclose(pyrf.energy_to_speed(energy), v_low, rtol=1e-11)

        # High energy (1 MeV): v = c sqrt(1 - 1 / gamma^2), no cancellation
        gamma = 1 + 1e6 / (constants.m_e * constants.c**2 / constants.e)
        v_high = constants.c * np.sqrt(1 - 1 / gamma**2)
        np.testing.assert_allclose(pyrf.energy_to_speed(1e6), v_high, rtol=1e-12)

        # 1 keV electrons and protons
        np.testing.assert_allclose(pyrf.energy_to_speed(1e3), 1.87279e7, rtol=1e-5)
        np.testing.assert_allclose(
            pyrf.energy_to_speed(1e3, "ions"), 4.37695e5, rtol=1e-5
        )

    def test_speed_to_energy_limits(self):
        # Low speed: E = m v^2 / 2 (1 + 3 beta^2 / 4) / e, to O(beta^4)
        speed = np.array([1e2, 1e4, 1e5])
        beta2 = (speed / constants.c) ** 2
        e_low = constants.m_e * speed**2 / 2 * (1 + 0.75 * beta2) / constants.e
        np.testing.assert_allclose(pyrf.speed_to_energy(speed), e_low, rtol=1e-11)

        # v = c / 2: gamma = 2 / sqrt(3)
        e_half = (2 / np.sqrt(3) - 1) * constants.m_e * constants.c**2 / constants.e
        e_half_c = pyrf.speed_to_energy(constants.c / 2)
        np.testing.assert_allclose(e_half_c, e_half, rtol=1e-12)

    @data("electrons", "ions", "alphas", "oxygen+")
    def test_energy_speed_round_trip(self, species):
        energy = np.logspace(-3, 7, 41)
        speed = pyrf.energy_to_speed(energy, species)
        self.assertTrue(np.all(np.diff(speed) > 0))
        self.assertTrue(np.all(speed < constants.c))
        result = pyrf.speed_to_energy(speed, species)
        np.testing.assert_allclose(result, energy, rtol=1e-9)

    def test_energy_speed_species(self):
        # Same energy: v scales as 1 / sqrt(m) at low energy
        m_alpha = constants.physical_constants["alpha particle mass"][0]
        ratio = pyrf.energy_to_speed(1.0, "ions") / pyrf.energy_to_speed(1.0, "alphas")
        np.testing.assert_allclose(ratio, np.sqrt(m_alpha / constants.m_p), rtol=1e-9)

        with self.assertRaises(ValueError):
            pyrf.energy_to_speed(1.0, "I AM GROOT!!")

        with self.assertRaises(ValueError):
            pyrf.speed_to_energy(1.0, "I AM GROOT!!")

    def test_energy_speed_sign(self):
        # Odd functions: energies and speeds along and opposite to a direction
        energy = np.array([-1e3, -1.0, 0.0, 1.0, 1e3])
        speed = pyrf.energy_to_speed(energy)
        np.testing.assert_array_equal(speed, -speed[::-1])
        self.assertEqual(speed[2], 0.0)
        np.testing.assert_allclose(pyrf.speed_to_energy(speed), energy, rtol=1e-12)

    def test_speed_to_energy_above_c(self):
        # Infinite at c, NaN above, no warning
        speed = np.array([-1.5, -1.0, 0.5, 1.0, 1.5]) * constants.c
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pyrf.speed_to_energy(speed)

        np.testing.assert_array_equal(result[[1, 3]], [-np.inf, np.inf])
        self.assertTrue(np.all(np.isnan(result[[0, 4]])))
        self.assertTrue(np.isfinite(result[2]))

    def test_energy_speed_dataarray(self):
        time = generate_timeline(1.0, 4)
        energy = pyrf.ts_scalar(time, np.array([1.0, 10.0, 100.0, 1e3]))
        energy.attrs["UNITS"] = "eV"
        energy.attrs["FIELDNAM"] = "Energy"

        speed = pyrf.energy_to_speed(energy)
        self.assertIsInstance(speed, xr.DataArray)
        xr.testing.assert_identical(speed.time, energy.time)
        self.assertEqual(speed.attrs["UNITS"], "m/s")
        self.assertEqual(speed.attrs["FIELDNAM"], "Energy")
        self.assertEqual(energy.attrs["UNITS"], "eV")  # input unchanged
        np.testing.assert_allclose(speed.data, pyrf.energy_to_speed(energy.data))

        result = pyrf.speed_to_energy(speed)
        self.assertEqual(result.attrs["UNITS"], "eV")
        np.testing.assert_allclose(result.data, energy.data, rtol=1e-12)

        # Speeds are in m/s, not km/s (the FPI bulk velocities)
        speed_kms = speed.assign_attrs(UNITS="km/s")
        with self.assertWarnsRegex(UserWarning, "speed is assumed in m/s"):
            pyrf.speed_to_energy(speed_kms)

    def test_energy_speed_private_helpers(self):
        # The helpers of the distribution routines are unchanged (positive
        # energies and speeds)
        energy = np.logspace(-3, 7, 11)
        np.testing.assert_array_equal(
            pyrf.energy_to_speed(energy), _energy_to_speed(energy, constants.m_e)
        )
        speed = _energy_to_speed(energy, constants.m_p)
        np.testing.assert_array_equal(
            pyrf.speed_to_energy(speed, "ions"),
            _speed_to_energy(speed, constants.m_p),
        )


@ddt
class EVxBTestCase(unittest.TestCase):
    @data(
        (
            generate_data(100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            "vxb",
            TypeError,
            "v_xyz must be",
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_data(100, tensor_order=1),
            "vxb",
            TypeError,
            "b_xyz must be",
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            "bazinga",
            ValueError,
            "flag must be",
        ),
    )
    @unpack
    def test_e_vxb_input(self, v_xyz, b_xyz, flag, error, message):
        with self.assertRaisesRegex(error, message):
            pyrf.e_vxb(v_xyz, b_xyz, flag)

    @data(
        (generate_ts(64.0, 100, tensor_order=1), "vxb"),
        (generate_ts(64.0, 100, tensor_order=1), "exb"),
    )
    @unpack
    def test_e_vxb_output(self, v_xyz, flag):
        result = pyrf.e_vxb(v_xyz, generate_ts(64.0, 100, tensor_order=1), flag)
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100, 3])

    def test_e_vxb_values(self):
        # V = -400 km/s x, B = 5 nT z: E = -V x B = -2 mV/m y, and the E x B
        # drift of that field gives back V
        time = generate_timeline(1.0, 10)
        v_xyz = pyrf.ts_vec_xyz(time, np.tile([-400.0, 0.0, 0.0], (10, 1)))
        b_xyz = pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 5.0], (10, 1)))

        e_xyz = pyrf.e_vxb(v_xyz, b_xyz)
        np.testing.assert_allclose(e_xyz.data, np.tile([0.0, -2.0, 0.0], (10, 1)))
        self.assertEqual(e_xyz.attrs["UNITS"], "mV/m")

        v_exb = pyrf.e_vxb(e_xyz, b_xyz, "exb")
        np.testing.assert_allclose(v_exb.data, v_xyz.data)
        self.assertEqual(v_exb.attrs["UNITS"], "km/s")

    def test_e_vxb_frames(self):
        # The inputs in one frame (the despun frames as one), the output
        # labelled with it; different frames refused; no check without labels
        time = generate_timeline(1.0, 10)

        def vector(values, frame):
            attrs = {}
            if frame is not None:
                attrs["COORDINATE_SYSTEM"] = frame
            return pyrf.ts_vec_xyz(time, np.tile(values, (10, 1)), attrs)

        for frame_e, frame_b, expected in [
            ("GSE", "gse", "GSE"),
            ("GSE>Geocentric Solar Ecliptic", "GSE", "GSE>Geocentric Solar Ecliptic"),
            ("DSL", "DMPA>Despun Major Principal Axis", "DSL"),
            (
                "DBCS>Despun Body Coordinate System",
                "DMPA",
                "DBCS>Despun Body Coordinate System",
            ),
            (None, "GSM", "GSM"),
            (None, None, None),
        ]:
            with self.subTest(e=frame_e, b=frame_b):
                e_xyz = vector([0.0, 2.0, 0.0], frame_e)
                b_xyz = vector([0.0, 0.0, 5.0], frame_b)
                v_exb = pyrf.e_vxb(e_xyz, b_xyz, "exb")
                self.assertEqual(v_exb.attrs.get("COORDINATE_SYSTEM"), expected)

        with self.assertRaisesRegex(ValueError, "same coordinate system"):
            pyrf.e_vxb(vector([0.0, 2.0, 0.0], "DSL"), vector([0.0, 0.0, 5.0], "GSE"))


@ddt
class EbNRFTestCase(unittest.TestCase):
    def test_eb_nrf_coordinate_system(self):
        # The output in LMN does not keep COORDINATE_SYSTEM="GSE" (a later
        # cotrans would rotate it as GSE); the caller's attributes unchanged
        e_xyz = generate_ts(64.0, 100, tensor_order=1)
        e_xyz.attrs.update({"COORDINATE_SYSTEM": "GSE", "UNITS": "mV/m"})
        b_xyz = generate_ts(64.0, 100, tensor_order=1)
        result = pyrf.eb_nrf(e_xyz, b_xyz, np.array([0.0, 0.0, 1.0]))
        self.assertEqual(result.attrs["COORDINATE_SYSTEM"], "lmn")
        self.assertEqual(result.attrs["UNITS"], "mV/m")
        self.assertEqual(e_xyz.attrs["COORDINATE_SYSTEM"], "GSE")

    @data("a", "b", np.random.random(3))
    def test_eb_nrf_output(self, value):
        result = pyrf.eb_nrf(
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            value,
        )
        self.assertIsInstance(result, xr.DataArray)

    def test_eb_nrf_values(self):
        time = generate_timeline(1.0, 4)
        e_xyz = pyrf.ts_vec_xyz(time, np.tile([1.0, 2.0, 3.0], (4, 1)))
        v_xyz = pyrf.ts_vec_xyz(time, np.tile([1.0, 0.0, 0.0], (4, 1)))

        # "a": L along B = y, N closest to v = x, M = N x L = z
        b_xyz = pyrf.ts_vec_xyz(time, np.tile([0.0, 2.0, 0.0], (4, 1)))
        for flag in ["a", "A"]:
            result = pyrf.eb_nrf(e_xyz, b_xyz, v_xyz, flag)
            np.testing.assert_allclose(result.data, [[2.0, 3.0, 1.0]] * 4, atol=1e-12)

        # Default flag is "a", constant normal vector
        result = pyrf.eb_nrf(e_xyz, b_xyz, [2.0, 0.0, 0.0])
        np.testing.assert_allclose(result.data, [[2.0, 3.0, 1.0]] * 4, atol=1e-12)

        # "b": N along v, L along the mean B (y) perpendicular to N
        b_xyz = pyrf.ts_vec_xyz(
            time, np.column_stack([np.zeros(4), np.ones(4), [0.5, -0.5, 0.5, -0.5]])
        )
        result = pyrf.eb_nrf(e_xyz, b_xyz, v_xyz, "b")
        np.testing.assert_allclose(result.data, [[2.0, 3.0, 1.0]] * 4, atol=1e-12)

        # L closest to (0, 1, 1): M = (0, -1, 1) / sqrt(2), L = (0, 1, 1) / sqrt(2)
        result = pyrf.eb_nrf(e_xyz, b_xyz, v_xyz, np.array([0.0, 1.0, 1.0]))
        h = 1.0 / np.sqrt(2.0)
        np.testing.assert_allclose(result.data, [[5 * h, h, 1.0]] * 4, atol=1e-12)

    def test_eb_nrf_v_resampled(self):
        # v on a coarser grid is resampled to the times of e
        e_xyz = pyrf.ts_vec_xyz(
            generate_timeline(4.0, 16), np.tile([1.0, 2.0, 3.0], (16, 1))
        )
        b_xyz = pyrf.ts_vec_xyz(
            generate_timeline(4.0, 16), np.tile([0.0, 1.0, 0.0], (16, 1))
        )
        v_xyz = pyrf.ts_vec_xyz(
            generate_timeline(1.0, 4), np.tile([1.0, 0.0, 0.0], (4, 1))
        )
        result = pyrf.eb_nrf(e_xyz, b_xyz, v_xyz, "a")
        np.testing.assert_allclose(result.data, [[2.0, 3.0, 1.0]] * 16, atol=1e-12)
        np.testing.assert_array_equal(result.time.data, e_xyz.time.data)

    def test_eb_nrf_b_nan(self):
        # "b": one NaN sample of B leaves L and M finite elsewhere
        time = generate_timeline(1.0, 5)
        e_xyz = pyrf.ts_vec_xyz(time, np.tile([1.0, 2.0, 3.0], (5, 1)))
        b_data = np.column_stack([np.zeros(5), np.ones(5), [0.5, 0, -0.5, 0.5, -0.5]])
        b_data[1] = np.nan
        result = pyrf.eb_nrf(e_xyz, pyrf.ts_vec_xyz(time, b_data), [1.0, 0.0, 0.0], "b")
        np.testing.assert_allclose(result.data, [[2.0, 3.0, 1.0]] * 5, atol=1e-12)

    def test_eb_nrf_input(self):
        # TypeError and ValueError (AssertionError)
        vec = generate_ts(64.0, 10, tensor_order=1)
        scalar = generate_ts(64.0, 10, tensor_order=0)

        for e_xyz, b_xyz, v_xyz, flag, error in [
            (vec.data, vec, vec, "a", TypeError),
            (vec, vec.data, vec, "a", TypeError),
            (scalar, vec, vec, "a", ValueError),
            (vec, scalar, vec, "a", ValueError),
            (vec, vec, scalar, "a", ValueError),
            (vec, vec, [1.0, 0.0], "a", ValueError),
            (vec, vec, vec, 1, TypeError),
            (vec, vec, vec, "c", ValueError),
            (vec, vec, vec, [1.0, 0.0], ValueError),
        ]:
            with self.assertRaises(error):
                pyrf.eb_nrf(e_xyz, b_xyz, v_xyz, flag)


@ddt
class EdbTestCase(unittest.TestCase):
    @data("e.b=0", "e_perp+nan", "e_par")
    def test_edb_output(self, value):
        pyrf.edb(
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            random.random() * 90,
            value,
        )

    @data("e.b=0", "e_perp+nan", "e_par")
    def test_edb_input_unchanged(self, value):
        # Ez is recomputed in a copy: the caller's E (data and attrs) is unchanged
        e_xyz = generate_ts(64.0, 100, tensor_order=1)
        e_data = e_xyz.data.copy()
        e_attrs = dict(e_xyz.attrs)
        b_bgd = generate_ts(64.0, 100, tensor_order=1)

        e_out, _ = pyrf.edb(e_xyz, b_bgd, 0.0 if value == "e.b=0" else 90.0, value)

        np.testing.assert_array_equal(e_xyz.data, e_data)
        self.assertDictEqual(e_xyz.attrs, e_attrs)
        self.assertFalse(np.array_equal(e_out.data[:, 2], e_data[:, 2], equal_nan=True))

    def test_edb_nan_ez(self):
        # Ez is not read: a NaN input Ez is the default value, 0
        time = generate_timeline(1.0, 3)
        e_xyz = pyrf.ts_vec_xyz(time, np.array([[1.0, 2.0, np.nan]] * 3))
        b_bgd = pyrf.ts_vec_xyz(time, np.array([[1.0, 0.0, 0.1]] * 3))

        for method in ["e.b=0", "e_par"]:
            e_out, _ = pyrf.edb(
                e_xyz, b_bgd, 20.0 if method == "e.b=0" else 1.0, method
            )
            np.testing.assert_array_equal(e_out.data[:, 2], 0.0)

        e_out, _ = pyrf.edb(e_xyz, b_bgd, 20.0, "e_perp+nan")
        np.testing.assert_array_equal(e_out.data[:, 2], np.nan)

    def test_edb_e_par_steep(self):
        # "e_par" with B steeper than angle_lim everywhere: Ez stays 0
        time = generate_timeline(1.0, 3)
        e_xyz = pyrf.ts_vec_xyz(time, np.array([[1.0, 2.0, 3.0]] * 3))
        b_bgd = pyrf.ts_vec_xyz(time, np.array([[1.0, 0.0, 10.0]] * 3))
        e_out, b_angle = pyrf.edb(e_xyz, b_bgd, 20.0, "e_par")

        np.testing.assert_array_equal(e_out.data, [[1.0, 2.0, 0.0]] * 3)
        np.testing.assert_allclose(b_angle.data, np.rad2deg(np.arctan(10.0)))

    def test_edb_input(self):
        # TypeError and ValueError (AssertionError); a numpy angle is a real
        # number
        vec = generate_ts(64.0, 10, tensor_order=1)

        for e_xyz, b_bgd, angle_lim, method, error in [
            (vec.data, vec, 20.0, "e.b=0", TypeError),
            (vec, vec.data, 20.0, "e.b=0", TypeError),
            (vec, vec, "20", "e.b=0", TypeError),
            (vec, vec, 20.0, "e_perp", ValueError),
        ]:
            with self.assertRaises(error):
                pyrf.edb(e_xyz, b_bgd, angle_lim, method)

        xr.testing.assert_identical(
            pyrf.edb(vec, vec, np.float32(20.0))[0], pyrf.edb(vec, vec, 20.0)[0]
        )


class KeywordOnlyOptionsTestCase(unittest.TestCase):
    # The options of ebsp and int_sph_dist are keyword-only parameters: a
    # misspelt one raises TypeError

    def test_misspelt_option(self):
        for func, n_args, option in [
            (pyrf.ebsp, 6, "polarisation"),
            (pyrf.int_sph_dist, 6, "nmc"),
        ]:
            with self.subTest(func=func.__name__, option=option):
                with self.assertRaisesRegex(TypeError, f"keyword argument '{option}'"):
                    func(*[None] * n_args, **{option: True})

    def test_options_keyword_only(self):
        for func in [pyrf.ebsp, pyrf.int_sph_dist]:
            with self.subTest(func=func.__name__):
                kinds = [p_.kind for p_ in inspect.signature(func).parameters.values()]
                self.assertNotIn(inspect.Parameter.VAR_KEYWORD, kinds)
                self.assertTrue(
                    all(k_ == inspect.Parameter.KEYWORD_ONLY for k_ in kinds[6:])
                )

    def test_new_options_keyword_only(self):
        # The options added in 2.6.6 are keyword-only from the start: the
        # data inputs are positional, the options can't be given by position
        for func, n_positional in [
            (pyrf.c_4_ddt, 3),
            (pyrf.c_4_drifts_gc, 4),
            (pyrf.fk_power_spectrum_ampere, 4),
            (pyrf.instantaneous_frequency, 1),
            (pyrf.mdd, 2),
            (pyrf.psd, 6),
            (pyrf.time_clip, 2),
        ]:
            with self.subTest(func=func.__name__):
                kinds = [p_.kind for p_ in inspect.signature(func).parameters.values()]
                self.assertNotIn(inspect.Parameter.KEYWORD_ONLY, kinds[:n_positional])
                self.assertTrue(
                    all(
                        k_ == inspect.Parameter.KEYWORD_ONLY
                        for k_ in kinds[n_positional:]
                    )
                )
                self.assertGreater(len(kinds), n_positional)


@ddt
class EbspTestCase(unittest.TestCase):
    @data(
        (
            None,
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            [1e0, 1e1],
            {},
        ),
        (
            generate_ts(64.0, 97, tensor_order=1),
            generate_ts(64.0, 98, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 120, tensor_order=1),
            [1e0, 1e1],
            {},
        ),
        (
            generate_ts(99.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            [1e0, 1e1],
            {},
        ),
        (
            generate_ts(40.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(40.0, 100, tensor_order=1),
            generate_ts(40.0, 100, tensor_order=1),
            generate_ts(40.0, 100, tensor_order=1),
            [1e0, 1e1],
            {},
        ),
        (
            generate_ts(64.0, 97, tensor_order=1),
            generate_ts(64.0, 97, tensor_order=1),
            generate_ts(64.0, 97, tensor_order=1),
            generate_ts(64.0, 97, tensor_order=1),
            generate_ts(64.0, 97, tensor_order=1),
            [1e0, 1e1],
            {},
        ),
        (
            generate_ts(64.0, 97, tensor_order=1),
            generate_ts(64.0, 97, tensor_order=1),
            generate_ts(64.0, 97, tensor_order=1),
            generate_ts(64.0, 97, tensor_order=1),
            generate_ts(64.0, 97, tensor_order=1),
            [1e0, 1e1],
            {"fac_matrix": generate_ts(64.0, 100, tensor_order=2)},
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            None,
            [1e0, 1e1],
            {},
        ),
    )
    @unpack
    def test_ebsp_input_pass(self, e_xyz, db_xyz, b_xyz, b_bgd, xyz, freq_int, options):
        result = pyrf.ebsp(e_xyz, db_xyz, b_xyz, b_bgd, xyz, freq_int, **options)
        self.assertIsInstance(result, dict)

    @data(
        (
            generate_ts(64.0, 100, tensor_order=1),
            None,
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            [1e0, 1e1],
            TypeError,
            "delta_b must be",
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            None,
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            [1e0, 1e1],
            TypeError,
            "full_b must be",
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            None,
            generate_ts(64.0, 100, tensor_order=1),
            [1e0, 1e1],
            TypeError,
            "b0 must be",
        ),
        (
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            [1e0, 1e1],
            ValueError,
            "e_xyz must be a time series of vectors",
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            [1e1, 1e0],
            ValueError,
            "FREQ_INT must be",
        ),
        (
            generate_ts(64.0, 100, tensor_order=1)[:, :2],
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            [1e0, 1e1],
            TypeError,
            "all 3 components",
        ),
        (
            generate_data(100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            [1e0, 1e1],
            TypeError,
            "e_xyz must be a DataArray",
        ),
    )
    @unpack
    def test_ebsp_input_fail(
        self, e_xyz, db_xyz, b_xyz, b_bgd, xyz, freq_int, error, message
    ):
        # One error per case: the inputs (e_xyz a time series of vectors, if
        # given), the frequency interval, E with two components without
        # de_dot_b0
        with self.assertRaisesRegex(error, message):
            pyrf.ebsp(e_xyz, db_xyz, b_xyz, b_bgd, xyz, freq_int)

    @data(
        {
            "polarization": False,
            "no_resample": False,
            "fac": True,
            "de_dot_b0": False,
            "full_b_db": False,
            "nav": 8,
            "fac_matrix": None,
            "m_width_coeff": 1,
        },
        {
            "polarization": True,
            "no_resample": False,
            "fac": True,
            "de_dot_b0": False,
            "full_b_db": False,
            "nav": 8,
            "fac_matrix": None,
            "m_width_coeff": 1,
        },
        {
            "polarization": False,
            "no_resample": True,
            "fac": True,
            "de_dot_b0": False,
            "full_b_db": False,
            "nav": 8,
            "fac_matrix": None,
            "m_width_coeff": 1,
        },
        {
            "polarization": False,
            "no_resample": False,
            "fac": False,
            "de_dot_b0": False,
            "full_b_db": False,
            "nav": 8,
            "fac_matrix": None,
            "m_width_coeff": 1,
        },
        {
            "polarization": False,
            "no_resample": False,
            "fac": False,
            "de_dot_b0": True,
            "full_b_db": False,
            "nav": 8,
            "fac_matrix": None,
            "m_width_coeff": 1,
        },
        {
            "polarization": False,
            "no_resample": False,
            "fac": True,
            "de_dot_b0": True,
            "full_b_db": False,
            "nav": 8,
            "fac_matrix": None,
            "m_width_coeff": 1,
        },
        {
            "polarization": False,
            "no_resample": False,
            "fac": True,
            "de_dot_b0": False,
            "full_b_db": True,
            "nav": 8,
            "fac_matrix": None,
            "m_width_coeff": 1,
        },
        {
            "polarization": False,
            "no_resample": False,
            "fac": True,
            "de_dot_b0": False,
            "full_b_db": False,
            "nav": random.randint(2, 50),
            "fac_matrix": None,
            "m_width_coeff": 1,
        },
        {
            "polarization": False,
            "no_resample": False,
            "fac": True,
            "de_dot_b0": True,
            "full_b_db": False,
            "nav": 8,
            "fac_matrix": generate_ts(64.0, 100, tensor_order=2),
            "m_width_coeff": 1,
        },
        {
            "polarization": False,
            "no_resample": False,
            "fac": True,
            "de_dot_b0": False,
            "full_b_db": False,
            "nav": 8,
            "fac_matrix": generate_ts(64.0, 100, tensor_order=2),
            "m_width_coeff": 1,
        },
        {
            "polarization": False,
            "no_resample": False,
            "fac": True,
            "de_dot_b0": False,
            "full_b_db": False,
            "nav": 8,
            "fac_matrix": None,
            "m_width_coeff": random.random(),
        },
    )
    def test_ebsp_options(self, value):
        result = pyrf.ebsp(
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            [1e0, 1e1],
            **value,
        )

        self.assertIsInstance(result, dict)
        self.assertIsInstance(result["bb_xxyyzzss"], xr.DataArray)

    @data("pc12", "pc35", [1e0, 1e1])
    def test_ebsp_freq_int_pass(self, value):
        self.assertIsNotNone(
            pyrf.ebsp(
                generate_ts(64.0, 100000, tensor_order=1),
                generate_ts(64.0, 100000, tensor_order=1),
                generate_ts(64.0, 100000, tensor_order=1),
                generate_ts(64.0, 100000, tensor_order=1),
                generate_ts(64.0, 100000, tensor_order=1),
                value,
            )
        )

    def test_ebsp_freq_int_case(self):
        # Case-insensitive, as irfu-matlab irf_ebsp (lower); another string
        # raises. The same computation, to
        # the rounding (two runs are not bit-identical on every platform:
        # pf_xyz differed in the last bits on the Linux lowest-dependency CI)
        inputs = [generate_ts(64.0, 4096, tensor_order=1) for _ in range(5)]
        expected = pyrf.ebsp(*inputs, "pc12")
        result = pyrf.ebsp(*inputs, "PC12")

        self.assertEqual(result.keys(), expected.keys())
        for key, value in expected.items():
            if isinstance(value, xr.DataArray):
                xr.testing.assert_allclose(result[key], value, rtol=1e-12, atol=0)
                self.assertDictEqual(result[key].attrs, value.attrs)

        with self.assertRaisesRegex(ValueError, "pc12 or pc35"):
            pyrf.ebsp(*inputs, "PC13")

    @data(
        (random.random(), TypeError, "string or array_like"),
        (np.random.random(3), ValueError, "two elements"),
        ("bazinga", ValueError, "pc12 or pc35"),
        ([1, 100], ValueError, "Nyquist"),
    )
    @unpack
    def test_ebsp_freq_int_fail(self, value, error, message):
        with self.assertRaisesRegex(error, message):
            pyrf.ebsp(
                generate_ts(64.0, 10000, tensor_order=1),
                generate_ts(64.0, 10000, tensor_order=1),
                generate_ts(64.0, 10000, tensor_order=1),
                generate_ts(64.0, 10000, tensor_order=1),
                generate_ts(64.0, 10000, tensor_order=1),
                value,
            )

    @data(([0.32, 3.2], generate_ts(64.0, 100000, tensor_order=1)))
    @unpack
    def test_average_data(self, freq_int, data):
        _, _, _, out_time = _freq_int(freq_int, data)
        in_time = data.time.data.astype(np.float64) / 1e9

        result = _average_data.__wrapped__(data.data, in_time, out_time, None)
        self.assertIsInstance(result, np.ndarray)
        self.assertListEqual(list(result.shape), [len(out_time), 3])

    @data(([0.32, 3.2], generate_ts(64.0, 100000, tensor_order=1)))
    @unpack
    def test_censure_plot(self, freq_int, data):
        _, _, out_sampling, out_time = _freq_int(freq_int, data)
        a_ = np.logspace(1, 2, 12)
        idx_nan = np.full(len(data), False)
        idx_nan[np.random.randint(100000, size=100)] = True
        censure = np.floor(2 * a_ * out_sampling / 64.0 * 8)
        result = _censure_plot.__wrapped__(
            np.random.random((len(out_time), len(a_))),
            idx_nan,
            censure,
            len(data),
            a_,
        )
        self.assertIsInstance(result, np.ndarray)
        self.assertListEqual(list(result.shape), [len(out_time), len(a_)])

    def test_ebsp_de_dot_b0_fac_rotating_b0(self):
        # E perpendicular to a B0 rotating by 90 deg, with Ez from dE.B = 0: no
        # power along B0 in FAC (B0 resampled to the times of E; irf_ebsp.m
        # agrees to 1e-15)
        t_sec = np.arange(1024) / 64.0
        time = generate_timeline(64.0, 1024)
        angle = np.pi / 2 * t_sec / t_sec[-1]
        b_0 = pyrf.ts_vec_xyz(
            time, np.stack([10 * np.cos(angle), 10 * np.sin(angle), 5 + 0 * t_sec], 1)
        )
        wave = np.stack([np.cos(8 * np.pi * t_sec), -np.sin(8 * np.pi * t_sec)], 1)
        d_b = pyrf.ts_vec_xyz(time, 0.01 * np.hstack([wave[:, ::-1], 0 * wave[:, :1]]))
        e_xyz = pyrf.ts_vec_xyz(time, np.hstack([wave, 0 * wave[:, :1]]))

        result = pyrf.ebsp(
            e_xyz, d_b, b_0 + d_b, b_0, None, [1.0, 10.0], de_dot_b0=True
        )

        e_power = result["ee_xxyyzzss"].data
        self.assertTrue(np.isfinite(e_power).any())
        self.assertLess(
            np.nanmax(e_power[..., 2]),
            1e-5 * np.nanmax(e_power[..., 0] + e_power[..., 1]),
        )

    def test_ebsp_fac_matrix_array(self):
        # The FAC matrices as an array: as the matrices from B0 and
        # r = [1, 0, 0]; a constant identity as no FAC
        t_sec = np.arange(512) / 64.0
        time = generate_timeline(64.0, 512)
        angle = np.pi / 2 * t_sec / t_sec[-1]
        b_0 = np.stack([10 * np.cos(angle), 10 * np.sin(angle), 5 + 0 * t_sec], 1)
        b_hat = b_0 / np.linalg.norm(b_0, axis=1, keepdims=True)
        perp_y = np.cross(b_hat, [1.0, 0.0, 0.0])
        perp_y /= np.linalg.norm(perp_y, axis=1, keepdims=True)
        perp_x = np.cross(perp_y, b_hat)
        fac_matrix = np.stack([perp_x, perp_y, b_hat], 1)

        rng = np.random.default_rng(0)
        e_xyz = pyrf.ts_vec_xyz(time, rng.standard_normal((512, 3)))
        d_b = pyrf.ts_vec_xyz(time, rng.standard_normal((512, 3)))
        b_0 = pyrf.ts_vec_xyz(time, b_0)

        def run(**kwargs):
            return pyrf.ebsp(e_xyz, d_b, b_0 + d_b, b_0, None, [1.0, 10.0], **kwargs)

        keys = ["bb_xxyyzzss", "ee_xxyyzzss", "pf_xyz"]
        ref = run()
        for matrix in [fac_matrix, pyrf.ts_tensor_xyz(time, fac_matrix)]:
            result = run(fac_matrix=matrix)

            for k in keys:
                np.testing.assert_allclose(result[k].data, ref[k].data, rtol=1e-10)

        result = run(fac_matrix=np.eye(3).tolist())
        ref = run(fac=False)
        for k in keys:
            np.testing.assert_allclose(result[k].data, ref[k].data, rtol=1e-12)

        with self.assertRaises(ValueError):
            run(fac_matrix=fac_matrix[:-1])

    def test_ebsp_odd_no_fac(self):
        # An odd number of samples, without E and without FAC: delta_b and b0
        # lose their last sample
        db_xyz, b_xyz, b_bgd = [generate_ts(64.0, 97, tensor_order=1) for _ in range(3)]
        result = pyrf.ebsp(None, db_xyz, b_xyz, b_bgd, None, [1e0, 1e1], fac=False)

        self.assertEqual(result["flagFac"], 0)
        self.assertIsNone(result["ee_xxyyzzss"])
        self.assertEqual(result["bb_xxyyzzss"].shape[1:], (len(result["f"]), 4))

    def test_ebsp_stacked_powers(self):
        # One gap censure per array and gap (6: B, E, E spin plane twice,
        # Poynting twice) and one average per array (4: B, E, E spin plane,
        # Poynting); the components as computed each on its own
        module = sys.modules["pyrfu.pyrf.ebsp"]
        args = [generate_ts(64.0, 1000, tensor_order=1) for _ in range(5)]

        with (
            mock.patch.object(
                module, "_censure_plot", wraps=module._censure_plot
            ) as censure_plot,
            mock.patch.object(
                module, "_average_data", wraps=module._average_data
            ) as average_data,
        ):
            result = pyrf.ebsp(*args, [1e0, 1e1])

        self.assertEqual(censure_plot.call_count, 6)
        self.assertEqual(average_data.call_count, 4)

        power = result["ee_xxyyzzss"].data
        self.assertEqual(power.shape[2], 4)
        np.testing.assert_allclose(
            power[..., 3], np.sum(power[..., :3], axis=2), rtol=1e-12
        )
        self.assertEqual(result["pf_xyz"].dtype, np.float64)

    def test_ebsp_freq_int_pc35_flag(self):
        # One flag, whether freq_int is "pc35"
        data = generate_ts(64.0, 100000, tensor_order=1)
        for freq_int, expected in [("pc35", True), ("pc12", False), ([1, 2], False)]:
            self.assertIs(_freq_int(freq_int, data)[0], expected)

    def test_ebsp_short_average(self):
        # nav=1: the high frequencies averaged over the output step (1 /
        # out_sampling) rather than over nav wave periods
        args = [generate_ts(64.0, 1000, tensor_order=1) for _ in range(5)]
        result_1 = pyrf.ebsp(*args, [1e0, 1e1], nav=1)
        result_8 = pyrf.ebsp(*args, [1e0, 1e1])

        self.assertEqual(result_1["bb_xxyyzzss"].shape, result_8["bb_xxyyzzss"].shape)
        self.assertFalse(
            np.allclose(result_1["bb_xxyyzzss"].data, result_8["bb_xxyyzzss"].data)
        )

    def test_ebsp_matlab_dop2d(self):
        # The 2D degree of polarization as irf_ebsp.m (V S V^T): dop2d only
        args = [generate_ts(64.0, 1000, tensor_order=1) for _ in range(5)]
        result = pyrf.ebsp(*args, [1e0, 1e1], polarization=True)
        result_m = pyrf.ebsp(*args, [1e0, 1e1], polarization=True, matlab_dop2d=True)

        xr.testing.assert_allclose(result_m["dop"], result["dop"])
        self.assertFalse(
            np.allclose(result_m["dop2d"], result["dop2d"], equal_nan=True)
        )

    def test_average_data_nan(self):
        # NaN where less than 75 % of the window has data, as FastNanMean
        x = np.arange(100.0)
        data = np.arange(200.0).reshape(100, 2).astype("complex128")
        data[[9, 10], 0] = np.nan
        data[9, 1] = np.nan
        result = _average_data.__wrapped__(data, x, np.array([10.5, 50.5]), 4.0)

        self.assertTrue(np.isnan(result[0, 0]))
        np.testing.assert_allclose(result[0, 1], np.mean(data[10:13, 1]))
        np.testing.assert_allclose(result[1], np.mean(data[49:53], axis=0))

    def test_ebsp_no_resample_xyz(self):
        # no_resample with E and delta_b at different sampling frequencies, and
        # xyz that is not a DataArray: ValueError and TypeError (AssertionError)
        args = [generate_ts(64.0, 1000, tensor_order=1) for _ in range(4)]

        with self.assertRaisesRegex(ValueError, "no_resample"):
            pyrf.ebsp(
                generate_ts(32.0, 500, tensor_order=1),
                *args[:3],
                None,
                [1e0, 1e1],
                no_resample=True,
            )

        with self.assertRaisesRegex(TypeError, "xyz"):
            pyrf.ebsp(*args, np.ones((1000, 3)), [1e0, 1e1])


class MicrosecondTimesTestCase(unittest.TestCase):
    # xarray keeps datetime64[us] time coordinates (from datetime objects,
    # pandas 3), not read as ns: the sampling frequencies (psd, wave_fft),
    # start and end, and the times of ebsp
    @staticmethod
    def _series(unit, n_comp=None, n_t=2048, f_s=64.0):
        rng = np.random.default_rng(0)
        time = np.datetime64("2019-01-01T00:00:00", "ns")
        time = time + (np.arange(n_t) / f_s * 1e9).astype("timedelta64[ns]")

        if n_comp is None:
            shape = (n_t,)
            dims = ["time"]
            coords = [time]
        else:
            shape = (n_t, n_comp)
            dims = ["time", "comp"]
            coords = [time, ["x", "y", "z"]]

        out = xr.DataArray(rng.standard_normal(shape), coords=coords, dims=dims)
        return out.assign_coords(time=time.astype(f"datetime64[{unit}]"))

    def test_psd_wave_fft(self):
        ref = self._series("ns")
        inp = self._series("us")
        xr.testing.assert_identical(pyrf.psd(inp, n_fft=256), pyrf.psd(ref, n_fft=256))

        for out, expected in zip(
            pyrf.wave_fft(inp, "hann", frame_overlap=1, frame_length=2),
            pyrf.wave_fft(ref, "hann", frame_overlap=1, frame_length=2),
        ):
            np.testing.assert_array_equal(out, expected)

    def test_start_end(self):
        ref = self._series("ns")
        inp = self._series("us")
        self.assertEqual(pyrf.start(inp), pyrf.start(ref))
        self.assertEqual(pyrf.end(inp), pyrf.end(ref))
        self.assertEqual(pyrf.start(ref), 1546300800.0)

    def test_ebsp(self):
        ref = [self._series("ns", 3) for _ in range(3)]
        inp = [self._series("us", 3) for _ in range(3)]
        out = pyrf.ebsp(None, inp[0], inp[1], inp[2], None, [1, 10], fac=True)
        expected = pyrf.ebsp(None, ref[0], ref[1], ref[2], None, [1, 10], fac=True)

        np.testing.assert_array_equal(
            out["bb_xxyyzzss"].data, expected["bb_xxyyzzss"].data
        )
        np.testing.assert_array_equal(out["t"], expected["t"])


class EndTestCase(unittest.TestCase):
    def test_end_input(self):
        # TypeError (AssertionError)
        with self.assertRaises(TypeError):
            pyrf.end(generate_timeline(64.0, 100))

    def test_end_output(self):
        pyrf.end(generate_ts(64.0, 100))


@ddt
class EstimateTestCase(unittest.TestCase):
    @data(
        ("bazinga", random.random(), None),
        ("capacitance_wire", 0, random.random()),
        ("capacitance_wire", random.randint(1, 9), random.randint(1, 9)),
        ("capacitance_cylinder", random.randint(20, 100), random.randint(1, 9)),
    )
    @unpack
    def test_estimate_input(self, what_to_estimate, radius, length):
        with self.assertRaises(ValueError):
            pyrf.estimate(what_to_estimate, radius, length)

    @data(
        ("capacitance_disk", random.random(), None),
        ("capacitance_sphere", random.random(), None),
        ("capacitance_wire", random.random(), random.randint(10, 100)),
        ("capacitance_cylinder", random.randint(1, 9), random.randint(40, 100)),
        ("capacitance_cylinder", random.randint(1, 9), random.randint(5, 26)),
    )
    @unpack
    def test_estimate_output(self, what_to_estimate, radius, length):
        result = pyrf.estimate(what_to_estimate, radius, length)
        self.assertIsInstance(result, float)

    @data(
        # Half length / radius, C / (4 pi eps0 radius) from a boundary element
        # solution (converged to 5 digits), relative tolerance
        (0.51, 0.9689, 0.03),
        (1.0, 1.1915, 0.03),
        (2.0, 1.5730, 0.03),
        (3.99, 2.2137, 0.03),
        (4.0, 2.2166, 0.08),
        (6.0, 2.7857, 0.03),
        (10.0, 3.8128, 0.03),
        (50.0, 11.8727, 0.03),
    )
    @unpack
    def test_estimate_capacitance_cylinder(self, h_a, c_bem, rtol):
        radius = 0.2
        result = pyrf.estimate("capacitance_cylinder", radius, h_a * radius)
        c_ref = 4 * np.pi * constants.epsilon_0 * radius * c_bem
        np.testing.assert_allclose(result, c_ref, rtol=rtol)

        # Bounded below by the inscribed disk and sphere
        self.assertGreater(result, pyrf.estimate("capacitance_disk", radius))
        if h_a >= 1:
            self.assertGreater(result, pyrf.estimate("capacitance_sphere", radius))

    def test_estimate_cylinder_no_length(self):
        # Without the half length: ValueError
        with self.assertRaisesRegex(ValueError, "half length"):
            pyrf.estimate("capacitance_cylinder", 1.0)


@ddt
class ExtendTintTestCase(unittest.TestCase):
    def test_extend_tint_input(self):
        with self.assertRaises(TypeError):
            pyrf.extend_tint([0, 0], None)

        # TypeError and ValueError (AssertionError)
        tint = ["2019-01-01T00:00:00", "2019-01-01T00:10:00"]
        for args, error in [
            (("2019-01-01T00:00:00", [-1, 1]), TypeError),
            ((tint[:1], [-1, 1]), ValueError),
            ((tint, 1.0), TypeError),
            ((tint, [1.0]), ValueError),
        ]:
            with self.assertRaises(error):
                pyrf.extend_tint(*args)

    @data(
        (
            ["2019-01-01T00:00:00.000000000", "2019-01-01T00:10:00.000000000"],
            [-random.random(), random.random()],
        ),
        (["2019-01-01T00:00:00.000000000", "2019-01-01T00:10:00.000000000"], None),
        (
            [
                np.datetime64("2019-01-01T00:00:00.000000000"),
                np.datetime64("2019-01-01T00:10:00.000000000"),
            ],
            None,
        ),
    )
    @unpack
    def test_extend_tint_ouput(self, tint, ext):
        pyrf.extend_tint(tint, ext)

    def test_extend_tint_values(self):
        # Rounded to the ns (0.0157 * 1e9 = 15699999.999999998)
        tint = ["2019-01-01T00:00:00", "2019-01-01T00:00:01"]
        result = pyrf.extend_tint(tint, [-0.0157, 0.0157])
        self.assertListEqual(
            result,
            ["2018-12-31T23:59:59.984300000", "2019-01-01T00:00:01.015700000"],
        )

    def test_extend_tint_str(self):
        # numpy.str_ items, documented as str
        result = pyrf.extend_tint(["2019-01-01T00:00:00", "2019-01-01T00:00:01"])
        self.assertTrue(all(type(t_) is str for t_ in result))
        self.assertListEqual(
            result, ["2018-12-31T23:59:00.000000000", "2019-01-01T00:01:01.000000000"]
        )


@ddt
class FiltTestCase(unittest.TestCase):
    def test_filt_numpy_scalars(self):
        # numpy scalar cut-offs (e.g. taken from arrays)
        inp = generate_ts(64.0, 1000)
        expected = pyrf.filt(inp, 4, 10, 3)
        for f_min, f_max, order in [
            (np.int64(4), np.float32(10.0), np.int64(3)),
            (np.float64(4.0), np.int32(10), 3),
        ]:
            result = pyrf.filt(inp, f_min, f_max, order)
            np.testing.assert_allclose(result.data, expected.data)

    @data(
        (generate_data(100), 0, random.randint(1, 22), random.choice(range(1, 10, 2))),
        (
            generate_ts(64.0, 100),
            "bazinga",
            random.randint(1, 22),
            random.choice(range(1, 10, 2)),
        ),
        (
            generate_ts(64.0, 100),
            random.randint(1, 22),
            "bazinga",
            random.choice(range(1, 10, 2)),
        ),
        (generate_ts(64.0, 100), 0, random.randint(1, 22), "ORDEEERRRR"),
    )
    @unpack
    def test_filt_input(self, inp, f_min, f_max, order):
        # TypeError (AssertionError)
        with self.assertRaises(TypeError):
            pyrf.filt(inp, f_min, f_max, order)

    @data(
        (
            generate_ts(64.0, 100, tensor_order=0),
            0,
            1,
            -1,
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            0,
            1,
            -1,
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            0,
            random.randint(2, 22),
            -1,
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            0,
            random.randint(2, 22),
            random.choice(range(1, 10, 2)),
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            random.randint(2, 22),
            0,
            -1,
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            random.randint(2, 22),
            0,
            random.choice(range(1, 10, 2)),
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            random.randint(2, 11),
            random.randint(12, 22),
            -1,
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            random.randint(2, 11),
            random.randint(12, 22),
            random.choice(range(1, 10, 2)),
        ),
    )
    @unpack
    def test_filt_output(self, inp, f_min, f_max, order):
        result = pyrf.filt(inp, f_min, f_max, order)
        self.assertIsInstance(result, xr.DataArray)

    @data(0.5, 4.0)
    def test_filt_default_high_pass(self, f_min):
        # The default f_max is 0, a high-pass, without warning
        inp = generate_ts(64.0, 1000)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pyrf.filt(inp, f_min)

        xr.testing.assert_identical(result, pyrf.filt(inp, f_min, 0.0))

    def test_filt_frequencies(self):
        inp = generate_ts(64.0, 1000)

        for f_min, f_max, message in [
            (0.0, 0.0, "both"),
            (32.0, 0.0, "Nyquist"),
            (0.0, 40.0, "does nothing"),
            (4.0, 1.0, "f_min must be smaller than f_max"),
            (2.0, 2.0, "f_min must be smaller than f_max"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                pyrf.filt(inp, f_min, f_max)

        # Both defaults: nothing to filter
        with self.assertRaisesRegex(ValueError, "both"):
            pyrf.filt(inp)

        # f_max at or above the Nyquist frequency: a high-pass
        xr.testing.assert_allclose(pyrf.filt(inp, 4.0, 40.0), pyrf.filt(inp, 4.0, 0.0))

    def test_filt_not_finite(self):
        # One NaN or infinity spreads to the whole output (forward-backward
        # filtering): refused, as in lowpass
        for value in [np.nan, np.inf]:
            with self.subTest(value=value):
                inp = generate_ts(32.0, 2000)
                inp.data[1000] = value

                with self.assertRaisesRegex(ValueError, "NaN or infinite"):
                    pyrf.filt(inp, 1.0, 0.0, 5)

    def test_filt_tensor(self):
        # A tensor filtered component by component; 4 dimensions are refused
        inp = generate_ts(64.0, 1000, tensor_order=2)
        result = pyrf.filt(inp, 0.0, 4.0)

        self.assertTupleEqual(result.shape, inp.shape)
        xr.testing.assert_allclose(
            result[:, 0, 1], pyrf.filt(inp[:, 0, 1], 0.0, 4.0), rtol=1e-12
        )

        inp_4d = xr.DataArray(
            np.random.rand(1000, 2, 2, 2),
            coords={"time": inp.time.data},
            dims=["time", "a", "b", "c"],
        )
        with self.assertRaisesRegex(ValueError, "1D, 2D or 3D"):
            pyrf.filt(inp_4d, 0.0, 4.0)


class FindClosestTestCase(unittest.TestCase):
    def test_find_closest_drop_t1(self):
        t_1, t_2, ind_1, ind_2 = pyrf.find_closest(
            np.arange(10.0), np.arange(0.0, 10.0, 3.0) + 0.1
        )
        np.testing.assert_array_equal(t_1, [0.0, 3.0, 6.0, 9.0])
        np.testing.assert_array_equal(t_2, [0.1, 3.1, 6.1, 9.1])
        np.testing.assert_array_equal(ind_1, [0, 3, 6, 9])
        np.testing.assert_array_equal(ind_2, [0, 1, 2, 3])
        self.assertTrue(np.issubdtype(ind_1.dtype, np.integer))

    def test_find_closest_drop_t2(self):
        # Every t1 is the nearest of some t2, but t2 = 1 is nobody's nearest
        t_1, t_2, ind_1, ind_2 = pyrf.find_closest(
            np.array([0.0, 10.0]), np.array([0.2, 1.0, 9.5])
        )
        np.testing.assert_array_equal(t_1, [0.0, 10.0])
        np.testing.assert_array_equal(t_2, [0.2, 9.5])
        np.testing.assert_array_equal(ind_1, [0, 1])
        np.testing.assert_array_equal(ind_2, [0, 2])

    def test_find_closest_datetime64(self):
        t_1 = np.datetime64("2020-01-01", "ns") + np.arange(5) * np.timedelta64(1, "s")
        t_2 = t_1[[1, 3]] + np.timedelta64(100, "ms")
        t_1_new, t_2_new, ind_1, ind_2 = pyrf.find_closest(t_1, t_2)
        np.testing.assert_array_equal(t_1_new, t_1[[1, 3]])
        np.testing.assert_array_equal(t_2_new, t_2)
        np.testing.assert_array_equal(ind_1, [1, 3])
        np.testing.assert_array_equal(ind_2, [0, 1])

    def test_find_closest_empty(self):
        t_1, t_2, ind_1, ind_2 = pyrf.find_closest(np.arange(3.0), np.array([]))
        for result in [t_1, t_2, ind_1, ind_2]:
            self.assertEqual(len(result), 0)

    def test_find_closest_one_time(self):
        # A single time in inp1: the nearest of all the times of inp2
        t_1, t_2, ind_1, ind_2 = pyrf.find_closest(
            np.array([5.0]), np.array([1.0, 4.8, 9.0])
        )
        np.testing.assert_array_equal(t_1, [5.0])
        np.testing.assert_array_equal(t_2, [4.8])
        np.testing.assert_array_equal(ind_1, [0])
        np.testing.assert_array_equal(ind_2, [1])


def _omni_response(header, rows, n_vars):
    # OMNIWeb listing (as returned by nx1.cgi), mocked for urllib.request.urlopen
    params = "".join(f" {i + 1} variable {i + 1}\n" for i in range(n_vars))
    lines = "\n".join(rows)
    text = (
        "<B>Listing for omni data</B><hr><pre>Selected parameters:\n"
        f"{params}\n{header}\n{lines}\n</pre><hr><HR>"
    )
    response = mock.MagicMock()
    response.__enter__.return_value.read.return_value = text.encode()
    return response


@ddt
class GetOmniDataTestCase(unittest.TestCase):
    # 2019-09-14 (day 257) and 2019-09-15 (day 258), hourly: b, v, ae; with fill
    # values for b (999.9) and v (9999.) at 05:00, and a valid AE of 999 nT
    HOURS = [
        f"2019 {257 + h // 24} {h % 24:2d}"
        + (
            "  999.9  9999.   999"
            if h == 5
            else f"   {3 + h / 10:.1f}  {500 - h}.    {h}"
        )
        for h in range(48)
    ]

    def _get(self, rows, variables, tint, database="omni_hour", n_vars=None):
        if database == "omni_min":
            header = "YYYY DOY HR MN"
        else:
            header = "YEAR DOY HR"

        if n_vars is None:
            n_vars = len(variables)

        response = _omni_response(f"{header} 1 2 3", rows, n_vars)

        with mock.patch("urllib.request.urlopen", return_value=response) as urlopen:
            out = pyrf.get_omni_data(variables, tint, database=database)

        return out, urlopen.call_args.args[0]

    @data(
        # Hours overlapping tint (each one averages [t, t + 1 h))
        (["2019-09-14T07:30:00", "2019-09-14T10:30:00"], [7, 8, 9, 10]),
        (["2019-09-14T00:00:00", "2019-09-15T00:00:00"], list(range(25))),
        (["2019-09-14T07:54:00", "2019-09-14T08:11:00"], [7, 8]),
    )
    @unpack
    def test_get_omni_data_hourly_times(self, tint, hours):
        tint_in = list(tint)
        out, url = self._get(self.HOURS, ["b", "v", "ae"], tint)

        expected = np.datetime64("2019-09-14T00:00", "ns") + np.array(
            hours, dtype="timedelta64[h]"
        )
        np.testing.assert_array_equal(out.time.data, expected)
        # In ns, as the other time series (pandas 3 gives us)
        self.assertEqual(out.time.dtype, np.dtype("datetime64[ns]"))
        self.assertListEqual(tint, tint_in)  # not modified
        self.assertIn("spacecraft=omni2&start_date=20190914&end_date=2019091", url)
        self.assertTrue(url.endswith("&vars=8&vars=24&vars=41"))

    def test_get_omni_data_fill_values(self):
        tint = ["2019-09-14T00:00:00", "2019-09-14T23:00:00"]
        out, _ = self._get(self.HOURS, ["b", "v", "ae"], tint)

        self.assertTrue(np.isnan(out.b.data[5]) and np.isnan(out.v.data[5]))
        self.assertEqual(out.ae.data[5], 999.0)  # AE fill value is 9999
        self.assertEqual(int(np.isnan(out.to_array()).sum()), 2)
        self.assertAlmostEqual(float(out.b.data[4]), 3.4)

        # Units of each variable
        for var, units in [("b", "nT"), ("v", "km/s"), ("ae", "nT")]:
            self.assertEqual(out[var].attrs["UNITS"], units)

    def test_get_omni_data_minute(self):
        # 1-minute data: minute codes, "YYYY DOY HR MN" header, minute times
        rows = [
            f"2019 257  {7 + m // 60} {m % 60:2d}   -1.{m:02d}   1.5"
            for m in range(120)
        ]
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]
        out, url = self._get(rows, ["bzgsm", "bx", "bxgse"], tint, "omni_min", n_vars=2)

        self.assertEqual(out.sizes["time"], 18)
        self.assertEqual(out.time.data[0], np.datetime64("2019-09-14T07:54", "ns"))
        self.assertIn(
            "spacecraft=omni_min&start_date=2019091407&end_date=2019091408", url
        )
        self.assertTrue(url.endswith("&vars=18&vars=14"))  # bx and bxgse: same code
        np.testing.assert_array_equal(out.bx.data, out.bxgse.data)
        self.assertAlmostEqual(float(out.bzgsm.data[0]), -1.54)

    @data(
        (["b"], "omni_sec"),  # database
        (["vx"], "omni_hour"),  # not available hourly
        (["dst"], "omni_min"),  # not available in 1-minute data
        (["bmag"], "omni_hour"),  # unknown
    )
    @unpack
    def test_get_omni_data_input(self, variables, database):
        with self.assertRaises(ValueError):
            pyrf.get_omni_data(variables, ["2019-09-14", "2019-09-15"], database)

    def test_get_omni_data_no_data(self):
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = b"<html>Error: no data"

        with mock.patch("urllib.request.urlopen", return_value=response):
            with self.assertRaises(ValueError):
                pyrf.get_omni_data(["b"], ["2019-09-14", "2019-09-15"])

    @pytest.mark.network
    @unittest.skipUnless(
        os.environ.get("PYRFU_NETWORK_TESTS"), "set PYRFU_NETWORK_TESTS=1 to run"
    )
    def test_get_omni_data_omniweb(self):
        out = pyrf.get_omni_data(
            ["b", "bzgsm", "v"], ["2019-09-14T00:00:00", "2019-09-15T00:00:00"]
        )
        self.assertEqual(out.sizes["time"], 25)
        np.testing.assert_allclose(out.to_array().data[:, 0], [3.4, 1.6, 506.0])

    def test_get_omni_data_fill_mask(self):
        # Each variable with its own fill value: 999.9 is a fill for b, not
        # for v (9999.) or ae (9999)
        rows = ["2019 257  0    999.9  999.9   999.9", "2019 257  1    3.0  500.   12"]
        tint = ["2019-09-14T00:00:00", "2019-09-14T01:00:00"]
        out, _ = self._get(rows, ["b", "v", "ae"], tint)

        np.testing.assert_array_equal(out.b.data, [np.nan, 3.0])
        np.testing.assert_array_equal(out.v.data, [999.9, 500.0])
        np.testing.assert_array_equal(out.ae.data, [999.9, 12.0])


@ddt
class GradientTestCase(unittest.TestCase):
    @data(
        generate_ts(64.0, 100, tensor_order=0),
        generate_ts(64.0, 100, tensor_order=1),
        generate_ts(64.0, 100, tensor_order=2),
    )
    def test_gradient_output(self, value):
        value.attrs = {"UNITS": "bazinga"}
        result = pyrf.gradient(value)
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), list(value.shape))

    def test_gradient_time_steps(self):
        # 128 Hz with a 1 s gap and +-1 ms jitter: the actual time steps, not the
        # median one (65 times the slope next to the gap, 15 % with the jitter),
        # and each segment differentiated separately
        rng = np.random.default_rng(0)
        off = np.concatenate([np.arange(50), np.arange(50) + 178]) * 7812500
        off += rng.integers(-1_000_000, 1_000_000, 100)
        t_sec = off * 1e-9
        time = np.datetime64("2019-01-01T00:00:00", "ns") + off.astype(
            "timedelta64[ns]"
        )
        inp = pyrf.ts_vec_xyz(
            time, np.outer(3.0 * t_sec + t_sec**2, [1.0, -2.0, 0.5]), {"UNITS": "nT"}
        )
        result = pyrf.gradient(inp)

        # Exact inside the segments (second order), first order at their ends
        inside = np.r_[1:49, 51:99]
        np.testing.assert_allclose(
            result.data[inside],
            np.outer(3.0 + 2.0 * t_sec[inside], [1.0, -2.0, 0.5]),
            rtol=1e-9,
        )

        for i_end, i_next in [(49, 48), (50, 51)]:
            slope = (inp.data[i_next] - inp.data[i_end]) / (
                t_sec[i_next] - t_sec[i_end]
            )
            np.testing.assert_allclose(result.data[i_end], slope, rtol=1e-9)
        np.testing.assert_array_equal(result.time.data, time)
        np.testing.assert_array_equal(result.comp.data, inp.comp.data)
        self.assertEqual(result.attrs["UNITS"], "nT/s")
        self.assertEqual(inp.attrs["UNITS"], "nT")

        # Compound and dimensionless units ("mV/m/s" and "/s")
        for units, expected in [("mV/m", "(mV/m)/s"), ("", "1/s")]:
            inp.attrs["UNITS"] = units
            self.assertEqual(pyrf.gradient(inp).attrs["UNITS"], expected)

    def test_gradient_gaps(self):
        # Segments between gaps (steps over 3 time_step) differentiated
        # separately, as irf_gradient; a single sample between gaps is NaN; a
        # larger time_step joins them
        t_sec = np.r_[np.arange(10.0), 20.0, np.arange(30.0, 40.0)]
        time = np.datetime64("2019-01-01T00:00:00", "ns") + (t_sec * 1e9).astype(
            "timedelta64[ns]"
        )
        inp = pyrf.ts_scalar(time, t_sec**2)
        result = pyrf.gradient(inp)

        segments = [slice(0, 10), slice(11, 21)]
        expected = np.hstack([np.gradient(t_sec[s] ** 2, t_sec[s]) for s in segments])
        np.testing.assert_allclose(np.delete(result.data, 10), expected)
        self.assertTrue(np.isnan(result.data[10]))

        np.testing.assert_allclose(
            pyrf.gradient(inp, time_step=5.0).data, np.gradient(t_sec**2, t_sec)
        )

    def test_gradient_regular(self):
        # Evenly sampled: np.gradient divided by the time step
        inp = generate_ts(64.0, 100, tensor_order=1)
        result = pyrf.gradient(inp)

        np.testing.assert_allclose(
            result.data, np.gradient(inp.data, axis=0) * 64.0, rtol=1e-6
        )


@ddt
class Gse2GsmTestCase(unittest.TestCase):
    @data(
        (generate_data(100, tensor_order=1), "gse>gsm", TypeError),
        (generate_ts(64.0, 100, tensor_order=0), "gse>gsm", ValueError),
        (generate_ts(64.0, 100, tensor_order=1), "bazinga", ValueError),
        (generate_ts(64.0, 100, tensor_order=1), 1, ValueError),
    )
    @unpack
    def test_gse2gsm_input(self, inp, flag, error):
        # TypeError and ValueError (AssertionError)
        with self.assertRaises(error):
            pyrf.gse2gsm(inp, flag)

    @data(
        (generate_ts(64.0, 100, tensor_order=1), "gse>gsm"),
        (generate_ts(64.0, 100, tensor_order=1), "gsm>gse"),
    )
    @unpack
    def test_gse2gsm_output(self, inp, flag):
        pyrf.gse2gsm(inp, flag)

    @data("GSE>GSM", "Gse>Gsm")
    def test_gse2gsm_flag_case(self, flag):
        # Upper-case flags are accepted
        inp = pyrf.ts_vec_xyz(
            generate_timeline(1.0, 10),
            np.tile([1.0, 2.0, 3.0], (10, 1)),
            attrs={"COORDINATE_SYSTEM": "gse"},
        )
        expected = pyrf.gse2gsm(inp, "gse>gsm")
        np.testing.assert_allclose(pyrf.gse2gsm(inp, flag).data, expected.data)

        # Round trip back to GSE
        np.testing.assert_allclose(
            pyrf.gse2gsm(expected, "GSM>GSE").data, inp.data, atol=1e-12
        )


@ddt
class HistogramTestCase(unittest.TestCase):
    @data(
        (random.randint(2, 100), None, None, None),
        (np.sort(np.random.random(10)), None, None, None),
        ("fd", None, None, None),
        ("auto", np.sort(np.random.random(2)), None, None),
        (100, None, np.random.random(1000), None),
        ("auto", None, None, True),
    )
    @unpack
    def test_histogram_output(self, bins, y_range, weights, density):
        result = pyrf.histogram(
            generate_ts(64.0, 1000), bins, y_range, weights, density
        )
        self.assertIsInstance(result, xr.DataArray)

    def _series(self, *bad):
        # 1000 normal samples, with NaN or inf at the given indices
        rng = np.random.default_rng(0)
        values = rng.standard_normal(1000)

        for i, value in bad:
            values[i] = value

        return pyrf.ts_scalar(generate_timeline(16.0, 1000), values)

    @data(None, (-4.0, 4.0))
    def test_histogram_non_finite(self, y_range):
        # NaN and inf samples are ignored: the histogram of the finite ones,
        # with or without a range
        inp = self._series((10, np.nan), (20, np.inf), (30, -np.inf))
        finite = np.isfinite(inp.data)
        result = pyrf.histogram(inp, 50, y_range, density=False)
        expected, edges = np.histogram(inp.data[finite], 50, range=y_range)

        np.testing.assert_array_equal(result.data, expected)
        np.testing.assert_allclose(result.bins.data, (edges[1:] + edges[:-1]) / 2)
        self.assertEqual(result.data.sum(), 997)

        # With density, normalised over the finite samples
        density = pyrf.histogram(inp, 50, y_range)
        self.assertAlmostEqual(float(np.sum(density.data) * np.diff(edges)[0]), 1.0)

    def test_histogram_non_finite_weights(self):
        # The weights of the ignored samples are ignored too
        inp = self._series((10, np.nan))
        weights = np.arange(1000.0)
        result = pyrf.histogram(inp, 20, weights=weights, density=False)
        self.assertAlmostEqual(float(result.data.sum()), weights.sum() - 10.0)

    def test_histogram_no_finite_value(self):
        inp = pyrf.ts_scalar(generate_timeline(16.0, 100), np.full(100, np.nan))

        with self.assertRaises(ValueError):
            pyrf.histogram(inp)

    def test_histogram_finite_unchanged(self):
        # Without NaN or inf, as numpy.histogram
        inp = self._series()
        expected, _ = np.histogram(inp.data, 30, density=True)
        np.testing.assert_array_equal(pyrf.histogram(inp, 30).data, expected)

    def test_histogram_input(self):
        # TypeError and ValueError (AssertionError)
        with self.assertRaises(TypeError):
            pyrf.histogram(np.ones(10))

        with self.assertRaisesRegex(ValueError, "scalar"):
            pyrf.histogram(generate_ts(64.0, 100, tensor_order=1))


@ddt
class Histogram2DTestCase(unittest.TestCase):
    @data(
        (random.randint(2, 100), None, None, None),
        (np.sort(np.random.random(100)), None, None, None),
        (np.random.randint(2, 100, size=(2,)), None, None, None),
        ([np.sort(np.random.random(100)) for _ in range(2)], None, None, None),
        (100, np.sort(np.random.random((2, 2)), axis=1), None, None),
        (100, None, np.random.random(1000), None),
        (100, None, None, True),
    )
    @unpack
    def test_histogram2d_output(self, bins, y_range, weights, density):
        result = pyrf.histogram2d(
            generate_ts(64.0, 1000),
            generate_ts(64.0, 900),
            bins,
            y_range,
            weights,
            density,
        )
        self.assertIsInstance(result, xr.DataArray)
        result = pyrf.histogram2d(
            generate_ts(64.0, 1000),
            generate_ts(64.0, 1000),
            bins,
            y_range,
            weights,
            density,
        )
        self.assertIsInstance(result, xr.DataArray)

    @data(
        (30, (30, 30)),
        (np.int64(30), (30, 30)),
        (np.array(30), (30, 30)),
        ([20, 50], (20, 50)),
        ((20, 50), (20, 50)),
        (np.array([20, 50]), (20, 50)),
        (np.array([50, 20]), (50, 20)),
        (np.linspace(0, 1, 11), (10, 10)),
        ([np.linspace(0, 1, 11), np.linspace(0, 1, 6)], (10, 5)),
        (np.array([np.linspace(0, 1, 11)] * 2), (10, 10)),
    )
    @unpack
    def test_histogram2d_bins_shape(self, bins, shape):
        # A numpy array [nx, ny] gives nx by ny bins, not the edges of one bin
        result = pyrf.histogram2d(
            generate_ts(64.0, 1000), generate_ts(64.0, 1000), bins
        )
        self.assertTupleEqual(result.shape, shape)

    @data("linlin", "loglog")
    def test_histogram2d_constant_data(self, scale):
        # Constant data along x: one unit (decade) around the value (no
        # zero-width bins, no infinite density)
        time = generate_timeline(1.0, 1000)
        y_data = np.random.default_rng(0).random(1000) + 0.1
        result = pyrf.histogram2d(
            pyrf.ts_scalar(time, 2.0 * np.ones(1000)),
            pyrf.ts_scalar(time, y_data),
            bins=10,
            scale=scale,
        )

        x_edges, y_edges = [result.attrs["x_edges"], result.attrs["y_edges"]]
        if scale == "linlin":
            np.testing.assert_allclose(x_edges[[0, -1]], [1.5, 2.5])
        else:
            np.testing.assert_allclose(
                x_edges[[0, -1]], [2 / np.sqrt(10), 2 * np.sqrt(10)]
            )

        self.assertEqual(len(np.unique(result.x_bins.data)), 10)
        self.assertTrue(np.all(np.isfinite(result.data)))
        area = np.outer(np.diff(x_edges), np.diff(y_edges))
        self.assertAlmostEqual(float(np.sum(result.data * area)), 1.0, places=12)

    def test_histogram2d_errors(self):
        time = generate_timeline(1.0, 100)
        x_neg = pyrf.ts_scalar(time, -np.ones(100))
        y_data = pyrf.ts_scalar(time, np.random.default_rng(0).random(100) + 0.1)

        # No positive sample along a log dimension
        with self.assertRaises(ValueError):
            pyrf.histogram2d(x_neg, y_data, bins=10, scale="loglin")

        # Non-positive log range
        with self.assertRaises(ValueError):
            pyrf.histogram2d(
                y_data, y_data, bins=10, y_range=[[0, 5], [0.1, 2]], scale="loglin"
            )

    def test_histogram2d_scale(self):
        # ValueError (AssertionError)
        x = generate_ts(64.0, 100)
        y = generate_ts(64.0, 100)
        with self.assertRaisesRegex(ValueError, "scale"):
            pyrf.histogram2d(x, y, scale="lin")


class BrazilTestCase(unittest.TestCase):
    @staticmethod
    def _samples():
        rng = np.random.default_rng(0)
        beta_para = 10 ** rng.normal(0.0, 0.6, 5000)
        p_aniso = 10 ** rng.normal(0.0, 0.2, 5000)
        beta_para[:20] = np.nan  # invalid samples are discarded
        p_aniso[20:30] = -1.0
        return beta_para, p_aniso

    def test_brazil_counts_and_pdf(self):
        # Counts and PDF, the inputs unchanged
        beta_para, p_aniso = self._samples()
        beta_para_0 = beta_para.copy()
        p_aniso_0 = p_aniso.copy()
        n, h = pyrf.brazil(beta_para, p_aniso, bins=[20, 25], threshold=9)

        self.assertIsInstance(n, xr.DataArray)
        self.assertTupleEqual(n.shape, (20, 25))
        self.assertTupleEqual(h.shape, (20, 25))
        self.assertEqual(np.nansum(n.data), 4970)
        np.testing.assert_array_equal(beta_para, beta_para_0)
        np.testing.assert_array_equal(p_aniso, p_aniso_0)

        # Counts in log bins, empty bins NaN
        counts, x_edges, y_edges = np.histogram2d(
            np.log10(beta_para[30:]), np.log10(p_aniso[30:]), bins=[20, 25]
        )
        np.testing.assert_array_equal(np.nan_to_num(n.data), counts)
        self.assertTrue(np.all(np.isnan(n.data[counts == 0])))
        np.testing.assert_allclose(n.x_bins, 10 ** ((x_edges[:-1] + x_edges[1:]) / 2))

        # PDF per unit beta and anisotropy, NaN below the threshold and in the
        # empty bins
        area = np.outer(np.diff(10**x_edges), np.diff(10**y_edges))
        kept = counts >= 9
        np.testing.assert_allclose(h.data[kept], counts[kept] / 4970 / area[kept])
        self.assertTrue(np.all(np.isnan(h.data[~kept])))

        _, h_1 = pyrf.brazil(beta_para, p_aniso, bins=[20, 25], threshold=1)
        self.assertAlmostEqual(float(np.nansum(h_1.data * area)), 1.0, places=12)

    def test_brazil_input_types(self):
        beta_para, p_aniso = self._samples()
        n_ref, h_ref = pyrf.brazil(beta_para, p_aniso, bins=15)
        time = generate_timeline(1.0, len(beta_para))
        for inp1, inp2 in [
            (list(beta_para), list(p_aniso)),
            (pyrf.ts_scalar(time, beta_para), pyrf.ts_scalar(time, p_aniso)),
        ]:
            n, h = pyrf.brazil(inp1, inp2, bins=15)
            xr.testing.assert_identical(n, n_ref)
            xr.testing.assert_identical(h, h_ref)

        with self.assertRaises(ValueError):
            pyrf.brazil(beta_para, p_aniso[:-1], bins=15)


class InstantaneousFrequencyTestCase(unittest.TestCase):
    def test_instantaneous_frequency_chirp(self):
        # Chirp f(t) = 10 + 2 t Hz, sampled at 256 Hz: the frequency of the
        # phase derivative away from the ends (the Hilbert transform of a
        # finite signal, periodic for the FFT, is wrong near them), per
        # component, to 0.1 Hz
        time = generate_timeline(256.0, 2048)
        t_s = np.arange(2048) / 256.0
        phase = 2 * np.pi * (10.0 * t_s + t_s**2)
        inp = pyrf.ts_vec_xyz(
            time, np.column_stack([np.cos(phase), np.sin(phase), np.cos(phase)])
        )
        result = pyrf.instantaneous_frequency(inp)

        for i_c in range(3):
            np.testing.assert_allclose(
                result.data[256:-256, i_c], 10.0 + 2 * t_s[256:-256], atol=0.1
            )
        np.testing.assert_array_equal(result.time.data, time)
        self.assertEqual(result.attrs["UNITS"], "Hz")

    def test_instantaneous_frequency_options(self):
        # A 20 Hz wave in noise: the band-pass filter and the moving median
        # (or mean) give 20 Hz; another method refused
        time = generate_timeline(256.0, 4096)
        t_s = np.arange(4096) / 256.0
        rng = np.random.default_rng(0)
        data = np.sin(2 * np.pi * 20.0 * t_s) + 0.5 * rng.normal(size=4096)
        inp = pyrf.ts_scalar(time, data, {"UNITS": "mV/m"})

        for method in ["median", "mean"]:
            result = pyrf.instantaneous_frequency(
                inp, f_range=[15.0, 25.0], n_av=129, method=method
            )
            np.testing.assert_allclose(result.data[512:-512], 20.0, atol=0.5)
            self.assertEqual(result.attrs["UNITS"], "Hz")

        raw = pyrf.instantaneous_frequency(inp)
        self.assertGreater(np.std(raw.data[512:-512]), 10.0)

        with self.assertRaisesRegex(ValueError, "method"):
            pyrf.instantaneous_frequency(inp, n_av=5, method="mode")


@ddt
class IncrementsTestCase(unittest.TestCase):
    @data(
        generate_ts(64.0, 100, tensor_order=0),
        generate_ts(64.0, 100, tensor_order=1),
        generate_ts(64.0, 100, tensor_order=2),
    )
    def test_increments_output(self, value):
        result = pyrf.increments(value, random.randint(1, 50))
        self.assertIsInstance(result[0], np.ndarray)
        self.assertIsInstance(result[1], xr.DataArray)

    def test_increments_values(self):
        # Increments 1, -1, 1, -1, 2, -2: m2 = 2, m4 = 6, Pearson kurtosis 1.5
        time = generate_timeline(1.0, 8)
        inp = pyrf.ts_scalar(time, np.array([0, 1, 0, 1, 0, 2, 0, np.nan]))
        kurt, result = pyrf.increments(inp, 1)
        np.testing.assert_allclose(kurt, [1.5])
        np.testing.assert_array_equal(result.data, [1, -1, 1, -1, 2, -2, np.nan])
        np.testing.assert_array_equal(result.time.data, time[:7])

    def test_increments_vector(self):
        time = generate_timeline(1.0, 7)
        x_inp = np.array([0, 1, 0, 1, 0, 2, 0], dtype=float)
        inp = pyrf.ts_vec_xyz(time, np.column_stack([x_inp, 2 * x_inp, -x_inp]))
        kurt, result = pyrf.increments(inp, 1)
        np.testing.assert_allclose(kurt, [1.5, 1.5, 1.5])
        self.assertListEqual(list(result.shape), [6, 3])
        self.assertTupleEqual(result.dims, inp.dims)

    def test_increments_single(self):
        # One increment left: the time dimension must be kept
        inp = pyrf.ts_scalar(generate_timeline(1.0, 3), np.array([0.0, 1.0, 3.0]))
        _, result = pyrf.increments(inp, 2)
        np.testing.assert_array_equal(result.data, [3.0])
        self.assertTupleEqual(result.dims, ("time",))

    def test_increments_scale(self):
        inp = pyrf.ts_scalar(generate_timeline(1.0, 5), np.arange(5.0))
        for scale in [0, -1, 1.5]:
            with self.assertRaises(ValueError):
                pyrf.increments(inp, scale)

    def test_increments_input(self):
        # TypeError and ValueError (AssertionError)
        with self.assertRaises(TypeError):
            pyrf.increments(np.ones(10))

        inp = xr.DataArray(
            np.ones((10, 2, 2, 2)),
            coords={"time": generate_timeline(64.0, 10)},
            dims=["time", "a", "b", "c"],
        )
        with self.assertRaisesRegex(ValueError, "scalar, vector or tensor"):
            pyrf.increments(inp)


@ddt
class IntSphDistTestCase(unittest.TestCase):
    @data(
        {"projection_base": "pol", "projection_dim": "3d"},
        {"projection_base": "polar", "projection_dim": "1d"},
    )
    def test_int_sph_dist_input(self, value):
        vdf = np.random.random((51, 32, 16))
        speed = np.linspace(0, 1, 51)
        phi = np.arange(32)
        theta = np.arange(16)
        speed_grid = np.linspace(-1, 1, 101)
        phi_grid = np.arange(-180.0, 180.0, 42)

        with self.assertRaisesRegex(NotImplementedError, "not ready yet"):
            pyrf.int_sph_dist(vdf, speed, phi, theta, speed_grid, phi_grid, **value)

    @data(
        {"projection_base": "pol", "projection_dim": "1d"},
        {"projection_base": "cart", "projection_dim": "2d"},
    )
    def test_int_sph_dist_no_data(self, value):
        # Without any finite value: NaN (no data), not 0
        args = (
            np.full((20, 8, 4), np.nan),
            np.linspace(1, 2, 20),
            np.arange(8.0) * np.pi / 4,
            (np.arange(4.0) - 1.5) * np.pi / 8,
            np.linspace(-2, 2, 41),
            np.linspace(0, 2 * np.pi, 8, endpoint=False),
        )
        result = pyrf.int_sph_dist(*args, n_mc=2, seed=11, **value)["f"]
        self.assertTrue(np.all(np.isnan(result)))

    def test_int_sph_dist_boundary_particle(self):
        # A particle perpendicular to the projection axis, whose transverse
        # speed rounds above its speed (ratio 1 + 2.2e-16): counted, not
        # dropped. One particle at the centre of a single bin
        speed = 1.5
        theta = -1.393
        args = (
            np.ones((1, 1, 1)),
            np.array([speed]),
            np.array([np.pi / 2]),
            np.array([theta]),
            np.linspace(-1, 1, 21),
            None,
        )
        options = {
            "n_mc": 1,
            "d_v_m": np.array([0.1]),
            "d_v_p": np.array([0.1]),
            "d_phi": np.array([0.2]),
            "d_theta": np.array([0.1]),
        }
        result = pyrf.int_sph_dist(*args, **options)["f"]

        # The integral over the grid (0.1 wide bins) is the bin's volume
        volume = speed**2 * np.cos(theta) * 0.2 * 0.2 * 0.1
        np.testing.assert_allclose(result.sum() * 0.1, volume, rtol=1e-12)

    @data(
        {"projection_base": "pol", "projection_dim": "1d"},
        {"projection_base": "cart", "projection_dim": "2d"},
    )
    def test_int_sph_dist_seed(self, value):
        # The same seed gives the same result, bit for bit (random.seed and
        # np.random.seed do not reach the numba generator); another seed or
        # none, another draw
        rng = np.random.default_rng(5)
        args = (
            rng.random((20, 8, 4)),
            np.linspace(1, 2, 20),
            np.arange(8.0) * np.pi / 4,
            (np.arange(4.0) - 1.5) * np.pi / 8,
            np.linspace(-2, 2, 41),
            np.linspace(0, 2 * np.pi, 8, endpoint=False),
        )
        options = {"n_mc": 20, **value}
        result = pyrf.int_sph_dist(*args, seed=11, **options)["f"]

        np.testing.assert_array_equal(
            pyrf.int_sph_dist(*args, seed=11, **options)["f"], result
        )
        for other in [12, None]:
            with self.subTest(seed=other):
                self.assertFalse(
                    np.array_equal(
                        pyrf.int_sph_dist(*args, seed=other, **options)["f"], result
                    )
                )

        for seed in [-1, 1.5, True]:
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "seed"):
                pyrf.int_sph_dist(*args, seed=seed, **options)

    @data(
        {},
        {"weight": "lin"},
        {"weight": "log"},
        {"velocity_edges": np.linspace(0.99, 2.01, 52)},  # brackets the speeds
        {"velocity_grid_edges": np.linspace(-1.01, 1.01, 102)},
        {"projection_base": "cart", "projection_dim": "2d"},
        {"projection_base": "cart", "projection_dim": "3d"},
    )
    def test_int_sph_dist_output(self, value):
        vdf = np.random.random((51, 32, 16))
        speed = np.linspace(1, 2, 51)
        phi = np.arange(32)
        theta = np.arange(16)
        speed_grid = np.linspace(-1, 1, 101)
        d_phi_g = 2 * np.pi / 32
        phi_grid = np.linspace(0, 2 * np.pi - d_phi_g, 32) + d_phi_g / 2

        result = pyrf.int_sph_dist(
            vdf, speed, phi, theta, speed_grid, phi_grid, **value
        )
        self.assertIsInstance(result, dict)

    @staticmethod
    def _kernel_args(n_dim):
        # Skymap and grid of the kernel: d_a the speed widths of the 1d polar
        # grid, the bin volume of the cartesian ones
        rng = np.random.default_rng(0)
        vdf = rng.random((51, 32, 16))
        vdf[vdf < 1e-2] = 0
        edges = np.linspace(-1.01, 1.01, 102)

        if n_dim == 1:
            d_a = np.ones(101) * 0.02
        else:
            d_a = np.full(1, 0.02**n_dim)

        args = (
            np.linspace(0, 1, 51),
            np.arange(32),
            np.arange(16),
            np.ones(51) * 0.02,
            np.ones(51) * 0.01,
            np.ones(32),
            np.ones(16),
            edges,
            d_a,
            np.array([-np.inf, np.inf]),
            np.array([-np.pi, np.pi]),
            np.ones((51, 32, 16), dtype=np.int64) * 10,
            np.eye(3),
        )
        return vdf, args, edges

    @data(1, 2, 3)
    def test_mc_project(self, n_dim):
        # One kernel for the 1d polar and the 2d and 3d cartesian projections,
        # the bins flattened
        vdf, args, edges = self._kernel_args(n_dim)

        if n_dim > 1:
            v_step = _uniform_step(edges)
        else:
            v_step = 0.0

        result = _mc_project(
            vdf, *args, v_step, n_dim, _NO_SEEDS, numba.get_num_threads(), *_NO_POLAR
        )
        self.assertEqual(result.shape, (101**n_dim,))
        self.assertGreater(np.count_nonzero(result), 0)

        # With seeds (one per speed), the same particles whatever the thread
        # (the pure-Python kernel, as the jitted one)
        seeds = np.arange(len(vdf), dtype=np.int64) + 7
        seeded = [
            _mc_project.__wrapped__(
                vdf, *args, v_step, n_dim, seeds, n_chunks, *_NO_POLAR
            )
            for n_chunks in [1, 3]
        ]
        np.testing.assert_allclose(seeded[1], seeded[0], rtol=1e-12)

    def test_mc_project_polar(self):
        # The 2d polar grid (azimuth, speed) flattened, the pure-Python
        # kernel as the jitted one (one particle per bin, at its centre: no
        # random draws); the particles beyond the grid (above 0.8, azimuths
        # of the second half turn) dropped
        vdf, args, _ = self._kernel_args(1)
        edges = np.linspace(0.0, 0.8, 41)
        phig_edges = np.linspace(0.0, np.pi, 5)
        d_a = 0.5 * np.diff(edges**2) * np.pi / 4
        n_mc = np.ones(vdf.shape, dtype=np.int64)
        args = args[:7] + (edges, d_a) + args[9:11] + (n_mc,) + args[12:]
        polar = (phig_edges, np.pi / 4)

        results = [
            func(vdf, *args, _uniform_step(edges), 2, _NO_SEEDS, 1, *polar)
            for func in [_mc_project.__wrapped__, _mc_project]
        ]
        self.assertEqual(results[0].shape, (4 * 40,))
        np.testing.assert_allclose(results[1], results[0], rtol=1e-12)
        self.assertGreater(np.count_nonzero(results[0]), 0)

    def test_grid_index(self):
        # MATLAB's discretize: an interior edge in the upper bin, the last
        # edge in the last bin; the computed index (v_step > 0) corrected to
        # the edges in both directions, as the search (v_step = 0)
        # (the computed index of points on and next to the edges is one bin
        # too low for the first grid, one too high for the second)
        module = sys.modules["pyrfu.pyrf.int_sph_dist"]

        for edges in [np.linspace(-1.01, 1.01, 102), np.linspace(-1.0, 1.0, 11)]:
            n_g = len(edges) - 1
            step = _uniform_step(edges)
            values = np.hstack(
                [edges, np.nextafter(edges, -2.0)[1:], np.nextafter(edges, 2.0)[:-1]]
            )
            expected = np.searchsorted(edges, values, side="right") - 1
            expected = np.minimum(expected, n_g - 1)

            for v_step in [step, 0.0]:
                result = [module._grid_index.py_func(v, edges, v_step) for v in values]
                np.testing.assert_array_equal(result, expected)

            self.assertEqual(module._grid_index.py_func(edges[3], edges, step), 3)
            self.assertEqual(
                module._grid_index.py_func(edges[-1], edges, step), n_g - 1
            )

    @data(2, 3)
    def test_mc_cart_fast_index_matches_searchsorted(self, n_dim):
        # v_step > 0 indexes the grid arithmetically, v_step = 0 falls back to
        # np.searchsorted; with the same random draws both must give the same bins.
        vdf, args, edges = self._kernel_args(n_dim)
        results = []
        for v_step in [_uniform_step(edges), 0.0]:
            random.seed(0)
            results.append(
                _mc_project.__wrapped__(
                    vdf, *args, v_step, n_dim, _NO_SEEDS, 1, *_NO_POLAR
                )
            )

        self.assertGreater(_uniform_step(edges), 0.0)
        self.assertGreater(np.count_nonzero(results[0]), 0)
        np.testing.assert_array_equal(results[0], results[1])

    def test_int_sph_dist_single_bin(self):
        # One azimuth or polar bin: no spacing for its width (ValueError); with
        # the width given, the profile
        speed = np.linspace(1e5, 1e6, 8)
        phi = np.deg2rad(np.arange(16) * 22.5)
        theta = np.deg2rad(np.arange(8) * 22.5 - 78.75)
        v_grid = np.linspace(-1e6, 1e6, 21)

        for name, angles in [("phi", (phi[:1], theta)), ("theta", (phi, theta[:1]))]:
            vdf = np.ones((8, len(angles[0]), len(angles[1])))
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, f"give its width d_{name}"):
                    pyrf.int_sph_dist(vdf, speed, *angles, v_grid, None, n_mc=5)

                widths = {f"d_{name}": np.full(1, np.deg2rad(22.5))}
                result = pyrf.int_sph_dist(
                    vdf, speed, *angles, v_grid, None, n_mc=5, **widths
                )
                self.assertTrue(np.all(np.isfinite(result["f"])))
                self.assertGreater(result["f"].max(), 0.0)

    def test_int_sph_dist_projections(self):
        # 1d polar (also with an azimuthal grid and projection_dim "1d") and
        # cartesian, 2d polar (azimuth, speed) and cartesian, 3d cartesian;
        # the 3d polar raises NotImplementedError
        rng = np.random.default_rng(1)
        vdf = rng.random((8, 8, 4))
        speed = np.geomspace(1e5, 3e6, 8)
        phi = np.deg2rad(22.5 + 45 * np.arange(8))
        theta = np.deg2rad(-67.5 + 45 * np.arange(4))
        grid = np.linspace(-3e6, 3e6, 13)
        phi_grid = np.deg2rad(22.5 + 45 * np.arange(8))

        for kwargs, shape in [
            ({}, (13,)),
            ({"projection_dim": "1d"}, (13,)),
            ({"projection_base": "cart", "projection_dim": "1d"}, (13,)),
            ({"projection_dim": "2d"}, (8, 13)),
            ({"projection_base": "cart", "projection_dim": "2d"}, (13, 13)),
            ({"projection_base": "cart", "projection_dim": "3d"}, (13, 13, 13)),
        ]:
            out = pyrf.int_sph_dist(vdf, speed, phi, theta, grid, phi_grid, **kwargs)
            self.assertEqual(out["f"].shape, shape)

        with self.assertRaises(NotImplementedError):
            pyrf.int_sph_dist(
                vdf, speed, phi, theta, grid, phi_grid, projection_dim="3d"
            )

    def test_int_sph_dist_polar_2d(self):
        # Density and bulk velocity of a drifting Maxwellian on the 2d polar
        # grid, the areas (v_2^2 - v_1^2) dphi / 2 of its bins; the
        # projection conserves sum(f dtau) exactly on a grid covering all the
        # particles, also centred on 0 (azimuths wrapped from the first edge)
        # and with a lower edge below 0 (the area from 0)
        v_d = np.array([300e3, -200e3, 100e3])
        vdf, _, speed, phi, theta = self._maxwellian(v_d)
        d_phi_g = 2 * np.pi / 32
        v_edges = _speed_bin_edges(speed)
        dtau = speed[:, None, None] ** 2 * np.diff(v_edges)[:, None, None]
        dtau = dtau * np.cos(theta) * np.deg2rad(11.25) ** 2

        for phi_grid, edges in [
            (d_phi_g * (np.arange(32) + 0.5), np.linspace(0.0, 1500e3, 151)),
            (d_phi_g * np.arange(32), np.linspace(-5e3, 1.01 * v_edges[-1], 151)),
        ]:
            out = pyrf.int_sph_dist(
                vdf,
                speed,
                phi,
                theta,
                None,
                phi_grid,
                projection_dim="2d",
                velocity_grid_edges=edges,
                n_mc=20,
                seed=1,
            )
            self.assertEqual(out["f"].shape, (32, 150))
            np.testing.assert_allclose(
                out["phi_edges"][[0, -1]] - phi_grid[0],
                [-d_phi_g / 2, 2 * np.pi - d_phi_g / 2],
            )
            area = 0.5 * np.diff(np.clip(edges, 0.0, None) ** 2) * d_phi_g
            n = np.sum(out["f"] * area)

            if edges[0] < 0:
                self.assertAlmostEqual(n / np.sum(vdf * dtau), 1.0, delta=1e-9)
            else:
                self.assertAlmostEqual(n / 1e6, 1.0, delta=0.01)
                v_xy = [np.sum(out[k] * out["f"] * area) / n for k in ["vx", "vy"]]
                np.testing.assert_allclose(
                    np.array(v_xy) / 1e3, v_d[:2] / 1e3, atol=3.0
                )

    def test_int_sph_dist_cart_1d(self):
        # The 1d projection on a cartesian grid is that on the same polar grid
        vdf, _, speed, phi, theta = self._maxwellian()
        edges = np.linspace(-1500e3, 1500e3, 151)
        out = [
            pyrf.int_sph_dist(
                vdf,
                speed,
                phi,
                theta,
                None,
                None,
                projection_base=base,
                velocity_grid_edges=edges,
                n_mc=5,
                seed=2,
            )
            for base in ["cart", "pol"]
        ]
        np.testing.assert_array_equal(out[0]["f"], out[1]["f"])
        self.assertGreater(out[0]["f"].max(), 0.0)

    @data(
        np.deg2rad([0.0, 10.0, 30.0]),  # not equally spaced
        np.deg2rad([30.0, 20.0, 10.0]),  # decreasing
        np.linspace(0, 2 * np.pi, 33),  # more than a turn
    )
    def test_int_sph_dist_polar_2d_phi_grid(self, phi_grid):
        vdf, _, speed, phi, theta = self._maxwellian()
        with self.assertRaisesRegex(ValueError, "phi_grid"):
            pyrf.int_sph_dist(
                vdf, speed, phi, theta, speed, phi_grid, projection_dim="2d"
            )

    def test_int_sph_dist_polar_2d_one_azimuth(self):
        # A single azimuth is a turn: the projection onto the speed in the plane
        vdf, _, speed, phi, theta = self._maxwellian()
        out = pyrf.int_sph_dist(
            vdf,
            speed,
            phi,
            theta,
            speed,
            np.array([np.pi]),
            projection_dim="2d",
            n_mc=2,
        )
        self.assertEqual(out["f"].shape, (1, len(speed)))
        np.testing.assert_allclose(out["phi_edges"], [0.0, 2 * np.pi])

    @staticmethod
    def _maxwellian(v_d=(300e3, -200e3, 100e3), t_ev=1000.0):
        # Drifting proton Maxwellian (n = 1 cm^-3) on FPI-like bins: 32
        # log-spaced energies (10 eV - 30 keV), 32 azimuths, 16 elevations.
        q_e = 1.602176634e-19
        m_p = 1.67262192369e-27
        energy = 10.0 * 3000.0 ** (np.arange(32) / 31)
        speed = np.sqrt(2 * q_e * energy / m_p)
        phi = np.deg2rad(5.625 + 11.25 * np.arange(32))
        theta = np.deg2rad(-84.375 + 11.25 * np.arange(16))
        v_x = speed[:, None, None] * np.cos(theta) * np.cos(phi)[:, None]
        v_y = speed[:, None, None] * np.cos(theta) * np.sin(phi)[:, None]
        v_z = speed[:, None, None] * np.sin(theta) * np.ones_like(phi)[:, None]
        v_th2 = 2 * q_e * t_ev / m_p
        dv2 = (v_x - v_d[0]) ** 2 + (v_y - v_d[1]) ** 2 + (v_z - v_d[2]) ** 2
        vdf = 1e6 / (np.pi * v_th2) ** 1.5 * np.exp(-dv2 / v_th2)  # s^3/m^6
        return vdf, energy, speed, phi, theta

    @staticmethod
    def _moments(out, n_dim):
        # Density and bulk velocity of the projected distribution
        edges = out["vx_edges"]
        d_v = np.diff(edges)
        v_c = edges[:-1] + d_v / 2
        vol = np.prod(np.meshgrid(*[d_v] * n_dim, indexing="ij"), axis=0)
        n = np.sum(out["f"] * vol)
        v = []
        for axis in range(n_dim):
            shape = [1] * n_dim
            shape[axis] = -1
            v.append(np.sum(out["f"] * v_c.reshape(shape) * vol) / n)

        return n, np.array(v)

    @data(
        ("pol", "1d", 20, None),
        ("pol", "1d", 20, "lin"),
        ("pol", "1d", 20, "log"),
        ("cart", "2d", 20, None),
        ("cart", "3d", 5, None),
    )
    @unpack
    def test_int_sph_dist_drifting_maxwellian(self, base, dim, n_mc, weight):
        # Density and bulk velocity of a drifting Maxwellian; irfu-matlab's
        # irf_int_sph_dist draws the speeds in [v - 1.5 dv, v - 0.5 dv] with
        # the spacing to the lower channel as width: n 6 % and V 7 % too low
        v_d = np.array([300e3, -200e3, 100e3])
        vdf, _, speed, phi, theta = self._maxwellian(v_d)
        d_phi_g = 2 * np.pi / 32
        phi_grid = np.linspace(0, 2 * np.pi - d_phi_g, 32) + d_phi_g / 2
        n_grid = {"1d": 301, "2d": 101, "3d": 31}[dim]
        edges = np.linspace(-1500e3, 1500e3, n_grid + 1)

        random.seed(0)
        out = pyrf.int_sph_dist(
            vdf,
            speed,
            phi,
            theta,
            None,
            phi_grid,
            projection_base=base,
            projection_dim=dim,
            velocity_grid_edges=edges,
            n_mc=n_mc,
            weight=weight,
        )
        n_dim = int(dim[0])
        n, v = self._moments(out, n_dim)
        self.assertAlmostEqual(n / 1e6, 1.0, delta=0.01)
        np.testing.assert_allclose(v / 1e3, v_d[:n_dim] / 1e3, atol=3.0)

    def test_int_sph_dist_speed_widths(self):
        # Explicit speed widths from the true (geometric) channel edges give the
        # same result as the default edges, and as the equivalent velocity_edges.
        # The jitted kernels' random numbers can't be seeded from Python, so
        # compare the moments: n is set by the bin volumes, V agrees within noise.
        v_d = np.array([300e3, -200e3, 100e3])
        vdf, _, speed, phi, theta = self._maxwellian(v_d)
        e_edges = 10.0 * 3000.0 ** ((np.arange(33) - 0.5) / 31)
        v_edges = np.sqrt(2 * 1.602176634e-19 * e_edges / 1.67262192369e-27)
        np.testing.assert_allclose(_speed_bin_edges(speed), v_edges, rtol=1e-12)

        grid = np.linspace(-1500e3, 1500e3, 301)
        for options in [
            {},
            {"velocity_edges": v_edges},
            {"d_v_m": speed - v_edges[:-1], "d_v_p": v_edges[1:] - speed},
        ]:
            out = pyrf.int_sph_dist(
                vdf, speed, phi, theta, grid, None, n_mc=20, **options
            )
            n, v = self._moments(out, 1)
            self.assertAlmostEqual(n / 1e6, 1.0, delta=0.01)
            self.assertAlmostEqual(v[0] / 1e3, v_d[0] / 1e3, delta=3.0)

    def test_speed_bin_edges(self):
        # Geometric midpoints for log-spaced speeds
        edges = _speed_bin_edges(np.array([1.0, 2.0, 4.0]))
        np.testing.assert_allclose(edges, np.sqrt(2) * np.array([0.5, 1, 2, 4]))

        # Arithmetic midpoints (lower edge clipped at 0) with a zero speed
        edges = _speed_bin_edges(np.array([0.0, 1.0, 2.0]))
        np.testing.assert_allclose(edges, [0.0, 0.5, 1.5, 2.5])

        with self.assertRaises(ValueError):
            _speed_bin_edges(np.array([1.0]))

    def test_uniform_step(self):
        self.assertAlmostEqual(_uniform_step(np.linspace(-1.0, 1.0, 11)), 0.2)
        self.assertEqual(_uniform_step(np.array([1.0])), 0.0)  # no bin
        self.assertEqual(_uniform_step(np.array([0.0, 0.0, 1.0])), 0.0)  # zero step
        self.assertEqual(_uniform_step(np.array([0.0, 1.0, 3.0])), 0.0)  # non-uniform

    @staticmethod
    def _mc_kernel_args(n_dim, speed, phi, theta, edges, v_lim, a_lim):
        # f = 1 in every instrument bin, with unit widths and a single
        # Monte-Carlo particle, which is at the bin centre (no random draws), so
        # that each bin carries dtau = speed ** 2 * cos(theta) to a known point.
        n_v = len(speed)
        n_ph = len(phi)
        n_th = len(theta)

        if n_dim == 1:
            d_a_grid = np.ones(len(edges) - 1)
        else:
            d_a_grid = np.ones(1)

        return (
            np.ones((n_v, n_ph, n_th)),
            np.array(speed, dtype=np.float64),
            np.array(phi, dtype=np.float64),
            np.array(theta, dtype=np.float64),
            np.ones(n_v),
            np.full(n_v, 0.5),
            np.ones(n_ph),
            np.ones(n_th),
            edges,
            d_a_grid,
            np.array(v_lim, dtype=np.float64),
            np.array(a_lim, dtype=np.float64),
            np.ones((n_v, n_ph, n_th), dtype=np.int64),
            np.eye(3),
        )

    def _mc_kernel_runs(self, n_dim, *args, v_lim=(-np.inf, np.inf), a_lim=None):
        # Run the kernel as Python and jitted, and for the cartesian grids with
        # both the arithmetic (fast) and the np.searchsorted bin index; with no
        # random draws, all must be identical.
        # (one accumulator row per thread, indexed by numba.get_thread_id())
        if a_lim is None:
            a_lim = (-np.pi, np.pi)

        k_args = self._mc_kernel_args(n_dim, *args, v_lim=v_lim, a_lim=a_lim)
        n_threads = numba.get_num_threads()

        steps = [0.0]

        if n_dim > 1:
            steps = [_uniform_step(k_args[8]), 0.0]
            self.assertGreater(steps[0], 0.0)

        shape = (len(k_args[8]) - 1,) * n_dim
        results = [
            func(*k_args, step, n_dim, _NO_SEEDS, n_threads, *_NO_POLAR).reshape(shape)
            for func in [_mc_project.__wrapped__, _mc_project]
            for step in steps
        ]

        # Same bins; jitted values can differ by round-off, as the threads add
        # the particles landing in the same bin in a different order.
        for result in results[1:]:
            np.testing.assert_array_equal(result != 0, results[0] != 0)
            np.testing.assert_allclose(result, results[0], rtol=1e-12)

        if n_dim != 1:
            np.testing.assert_array_equal(results[0], results[1])
            np.testing.assert_array_equal(results[2], results[3])

        return results[0]

    @data(
        # speed, phi, theta, bin index (None if outside the grid)
        (1, 0.05, 0.0, 0.0, None),
        (1, 0.1, 0.0, 0.0, (0,)),  # on the first edge
        (1, 0.25, 0.0, 0.0, (1,)),  # on an interior edge: upper bin
        (1, 0.3, 0.0, 0.0, (1,)),
        (1, 1.0, 0.0, 0.0, (2,)),  # on the last edge: last bin
        (1, 1.5, 0.0, 0.0, None),
        (2, 1.0, 0.0, 0.0, (7, 4)),
        (2, 1.0, np.pi, 0.0, (0, 4)),
        (2, 0.25, 0.0, 0.0, (5, 4)),
        (2, 0.25, np.pi, 0.0, (3, 4)),
        (2, 0.1, 0.0, 0.0, (4, 4)),
        (2, 1.0, np.pi / 2, 0.0, (4, 7)),
        (2, 1.5, 0.0, 0.0, None),  # vx outside
        (2, 1.5, np.pi / 2, 0.0, None),  # vy outside
        (3, 1.0, 0.0, 0.0, (7, 4, 4)),
        (3, 1.0, np.pi, 0.0, (0, 4, 4)),
        (3, 0.25, np.pi, 0.0, (3, 4, 4)),
        (3, 1.0, np.pi / 2, 0.0, (4, 7, 4)),
        (3, 1.0, 0.0, np.pi / 2, (4, 4, 7)),
        (3, 1.5, 0.0, 0.0, None),  # vx outside
        (3, 1.5, np.pi / 2, 0.0, None),  # vy outside
        (3, 1.5, 0.0, np.pi / 2, None),  # vz outside
    )
    @unpack
    def test_mc_kernels_bin_edges(self, n_dim, speed, phi, theta, expected):
        # Bins are closed on the left and open on the right (MATLAB discretize),
        # except the last one, which is closed on both ends.
        if n_dim == 1:
            edges = np.array([0.1, 0.25, 0.5, 1.0])
        else:
            edges = np.arange(-1.0, 1.01, 0.25)  # exact, with an edge at 0

        result = self._mc_kernel_runs(n_dim, [speed], [phi], [theta], edges)

        if expected is None:
            np.testing.assert_array_equal(result, 0.0)
        else:
            self.assertListEqual(np.argwhere(result).tolist(), [list(expected)])
            self.assertAlmostEqual(result[expected], speed**2 * np.cos(theta))

    @data(
        (2, np.linspace(-1.01, 1.01, 102)),
        (2, np.linspace(-1.0, 1.0, 11)),
        (3, np.linspace(-1.01, 1.01, 102)),
        (3, np.linspace(-1.0, 1.0, 11)),
    )
    @unpack
    def test_mc_cart_fast_index_on_edges(self, n_dim, edges):
        # (edge - edges[0]) / step truncates to one bin too low or too high for
        # many edges of these grids: the fast index must still match
        # np.searchsorted for points on and next to every edge, in each direction.
        v_abs = np.unique(np.abs(edges[edges != 0]))
        speed = np.hstack([v_abs, np.nextafter(v_abs, 0), np.nextafter(v_abs, 2)])
        speed = np.sort(speed)
        phi = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]

        if n_dim == 3:
            theta = [0.0, np.pi / 2]
        else:
            theta = [0.0]

        result = self._mc_kernel_runs(n_dim, speed, phi, theta, edges)

        # Every particle within the grid is kept (none past the outer edges)
        v_in = speed[speed <= edges[-1]]
        expected = np.sum(v_in**2) * len(phi) * np.sum(np.cos(theta))
        np.testing.assert_allclose(np.sum(result), expected, rtol=1e-12)

    @data(
        # phi, theta, v_lim, a_lim, kept
        (1, np.pi / 2, 0.0, (-np.inf, 0.5), None, False),
        (1, np.pi / 2, 0.0, (0.5, np.inf), None, True),
        (1, np.pi / 2, 0.0, None, (0.0, np.pi / 4), False),
        (1, np.pi / 2, 0.0, None, (np.pi / 4, np.pi), True),
        (2, 0.0, np.pi / 6, (-0.25, 0.25), None, False),
        (2, 0.0, np.pi / 6, (0.25, 1.0), None, True),
        (2, 0.0, np.pi / 6, None, (-np.pi / 12, np.pi / 12), False),
        (2, 0.0, np.pi / 6, None, (np.pi / 12, np.pi / 4), True),
        (3, 0.0, np.pi / 6, (-0.25, 0.25), None, False),
        (3, 0.0, np.pi / 6, None, (np.pi / 12, np.pi / 4), True),
    )
    @unpack
    def test_mc_kernels_limits(self, n_dim, phi, theta, v_lim, a_lim, kept):
        # v_lim/a_lim bound the transverse speed and its angle (1d), or the
        # out-of-plane speed and elevation (2d, 3d). Particle of unit speed.
        edges = np.arange(-1.0, 1.01, 0.25)

        if v_lim is None:
            v_lim = (-np.inf, np.inf)

        result = self._mc_kernel_runs(
            n_dim, [1.0], [phi], [theta], edges, v_lim=v_lim, a_lim=a_lim
        )

        self.assertAlmostEqual(np.sum(result), np.cos(theta) if kept else 0.0)

    def test_int_sph_dist_log_weight(self):
        # "log" is logarithmic whatever the units of f: the same allocation
        # in s^3/m^6 and s^3/km^6. irfu-matlab's log10(1 + f) is "lin" for
        # SI phase-space densities (f << 1), which starves the tails
        vdf, *_ = self._maxwellian()
        vdf[0, :4, :2] = 0.0  # a few empty bins
        n_si = _mc_particles(vdf, 10, "log")
        n_km = _mc_particles(vdf * 1e18, 10, "log")
        n_lin = _mc_particles(vdf, 10, "lin")

        np.testing.assert_array_equal(n_si, n_km)
        self.assertFalse(np.array_equal(n_si, n_lin))

        # Particles in the tails (f < 1e-4 of the peak): 10.3 % against
        # 1.6 % for "lin" (Claude outputs/int_sph_dist-log-weighting.md)
        tail = (vdf > 0) & (vdf < 1e-4 * vdf.max())
        self.assertGreater(n_si[tail].sum() / n_si.sum(), 0.05)
        self.assertLess(n_lin[tail].sum() / n_lin.sum(), 0.02)

        # At least one particle per bin with data, none in empty bins, and
        # n_mc per bin on average (ceil adds less than one particle per bin)
        self.assertTrue(np.all(n_si[vdf > 0] >= 1))
        self.assertTrue(np.all(n_si[vdf == 0] == 0))
        ratio = n_si.sum() / (10 * np.sum(vdf > 0))
        self.assertTrue(1.0 <= ratio < 1.1)

    def test_int_sph_dist_log_weight_empty(self):
        np.testing.assert_array_equal(_mc_particles(np.zeros((2, 3, 4)), 10, "log"), 0)

    @data(
        ("pol", "1d", None, False),
        ("pol", "1d", "lin", False),
        ("pol", "1d", "log", False),
        ("cart", "2d", None, False),
        ("cart", "3d", None, False),
        ("pol", "1d", None, True),
        ("pol", "1d", "lin", True),
        ("pol", "1d", "log", True),
        ("cart", "2d", None, True),
    )
    @unpack
    def test_int_sph_dist_conservation(self, base, dim, weight, with_nan):
        # With a grid covering all the Monte-Carlo particles and no limits, the
        # projected distribution integrates to sum(f * dtau) over the instrument
        # bins, whatever the random draws and the weighting. NaNs are empty
        # bins, and log weighting gives every bin particles (log10(f + 1) is 0
        # for f < 1e-16 s^3/m^6).
        vdf, _, speed, phi, theta = self._maxwellian()

        if with_nan:
            vdf_nan = vdf.copy()
            vdf_nan[[5, 12, 20], [3, 10, 30], [2, 8, 15]] = np.nan
            vdf = np.where(np.isnan(vdf_nan), 0.0, vdf)
        else:
            vdf_nan = vdf

        v_edges = _speed_bin_edges(speed)
        d_angle = np.deg2rad(11.25)
        dtau = speed[:, None, None] ** 2 * np.diff(v_edges)[:, None, None]
        dtau = dtau * np.cos(theta) * d_angle**2
        v_max = 1.01 * v_edges[-1]
        n_grid = {"1d": 200, "2d": 50, "3d": 20}[dim]
        d_phi_g = 2 * np.pi / 32
        phi_grid = np.linspace(0, 2 * np.pi - d_phi_g, 32) + d_phi_g / 2

        out = pyrf.int_sph_dist(
            vdf_nan,
            speed,
            phi,
            theta,
            None,
            phi_grid,
            projection_base=base,
            projection_dim=dim,
            velocity_grid_edges=np.linspace(-v_max, v_max, n_grid + 1),
            n_mc=5,
            weight=weight,
        )
        self.assertTrue(np.all(np.isfinite(out["f"])))
        n, _ = self._moments(out, int(dim[0]))
        self.assertAlmostEqual(n / np.sum(vdf * dtau), 1.0, delta=1e-9)

    @data(
        ("cart", "2d", None),  # phi_grid is not used by cartesian projections
        ("cart", "3d", None),
        ("CART", "2D", np.linspace(0, 2 * np.pi, 32, endpoint=False)),
        ("Pol", "1D", None),
    )
    @unpack
    def test_int_sph_dist_projection_options(self, base, dim, phi_grid):
        vdf, _, speed, phi, theta = self._maxwellian()
        grid = np.linspace(-1500e3, 1500e3, 21)
        out = pyrf.int_sph_dist(
            vdf,
            speed,
            phi,
            theta,
            grid,
            phi_grid,
            projection_base=base,
            projection_dim=dim,
            n_mc=2,
        )
        self.assertTupleEqual(out["f"].shape, (21,) * int(dim[0]))

    @data(
        # 200 bins of 125 km/s, one of them split in two (missed by a one-sided
        # check)
        np.sort(np.hstack([np.linspace(-1500e3, 1500e3, 201), 7.5e3])),
        np.geomspace(1e3, 1500e3, 50),
    )
    def test_int_sph_dist_non_uniform_cart_grid(self, grid_edges):
        vdf, _, speed, phi, theta = self._maxwellian()
        with self.assertRaises(ValueError):
            pyrf.int_sph_dist(
                vdf,
                speed,
                phi,
                theta,
                None,
                phi,
                projection_base="cart",
                projection_dim="2d",
                velocity_grid_edges=grid_edges,
            )

    @data(
        # Below zero speed (Monte-Carlo particles reversed), negative widths,
        # wrong numbers of values
        lambda v: {"d_v_m": 2 * v, "d_v_p": 0.1 * v},
        lambda v: {"d_v_m": 0.1 * v, "d_v_p": -0.1 * v},
        lambda v: {"d_v_m": 0.1 * v[:-1], "d_v_p": 0.1 * v[:-1]},
        lambda v: {"velocity_edges": np.hstack([-1.0, v])},
        lambda v: {"velocity_edges": v},
    )
    def test_int_sph_dist_speed_widths_input(self, make_options):
        vdf, _, speed, phi, theta = self._maxwellian()
        options = make_options(speed)
        grid = np.linspace(-1500e3, 1500e3, 21)
        with self.assertRaises(ValueError):
            pyrf.int_sph_dist(vdf, speed, phi, theta, grid, None, **options)

    def test_int_sph_dist_partial_grid(self):
        # Particles outside the grid are dropped: the density is the fraction of
        # the Maxwellian with |vx| < 500 km/s.
        v_d = np.array([300e3, -200e3, 100e3])
        vdf, _, speed, phi, theta = self._maxwellian(v_d)
        v_th = np.sqrt(2 * 1.602176634e-19 * 1000.0 / 1.67262192369e-27)
        edges = np.linspace(-500e3, 500e3, 101)

        out = pyrf.int_sph_dist(
            vdf, speed, phi, theta, None, None, velocity_grid_edges=edges, n_mc=20
        )
        n, _ = self._moments(out, 1)
        fraction = 0.5 * (
            math.erf((500e3 - v_d[0]) / v_th) - math.erf((-500e3 - v_d[0]) / v_th)
        )
        self.assertAlmostEqual(n / 1e6, fraction, delta=0.01)

    def test_int_sph_dist_rotation(self):
        # Projection plane (x', y') = (y, z): the bulk velocity is (Vy, Vz)
        v_d = np.array([300e3, -200e3, 100e3])
        vdf, _, speed, phi, theta = self._maxwellian(v_d)
        d_phi_g = 2 * np.pi / 32
        phi_grid = np.linspace(0, 2 * np.pi - d_phi_g, 32) + d_phi_g / 2
        xyz = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

        out = pyrf.int_sph_dist(
            vdf,
            speed,
            phi,
            theta,
            None,
            phi_grid,
            projection_base="cart",
            projection_dim="2d",
            velocity_grid_edges=np.linspace(-1500e3, 1500e3, 102),
            n_mc=20,
            xyz=xyz,
        )
        n, v = self._moments(out, 2)
        self.assertAlmostEqual(n / 1e6, 1.0, delta=0.01)
        np.testing.assert_allclose(v / 1e3, v_d[[1, 2]] / 1e3, atol=3.0)

    def test_int_sph_dist_options(self):
        # An unknown weight, and d_v_m or d_v_p alone, raise ValueError
        vdf = np.random.random((51, 32, 16))
        speed = np.linspace(0.1, 1, 51)
        phi = np.linspace(0, 360, 32)
        theta = np.linspace(0, 180, 16)
        grid = np.linspace(-1, 1, 21)
        args = (vdf, speed, phi, theta, grid, None)

        with self.assertRaisesRegex(ValueError, "weight"):
            pyrf.int_sph_dist(*args, weight="linear")

        for key in ["d_v_m", "d_v_p"]:
            with self.assertRaisesRegex(ValueError, "together"):
                pyrf.int_sph_dist(*args, **{key: np.full(51, 0.005)})


@ddt
class IntegrateTestCase(unittest.TestCase):
    @data(
        generate_ts(64.0, 100, tensor_order=0), generate_ts(64.0, 100, tensor_order=1)
    )
    def test_integrate_output(self, value):
        result = pyrf.integrate(value)
        self.assertIsInstance(result, xr.DataArray)

    @staticmethod
    def _time(t_s):
        t_0 = np.datetime64("2019-01-01T00:00:00", "ns")
        return t_0 + np.round(np.asarray(t_s) * 1e9).astype("timedelta64[ns]")

    def test_integrate_values(self):
        # Sum of x(t_i) (t_i - t_(i-1)), exact to the ns at 2019 epochs (not
        # rounded to 256 ns: 6e-5 of a 256 Hz step)
        t_s = np.arange(2561) / 256.0
        values = np.cos(2 * np.pi * 3.0 * t_s)
        result = pyrf.integrate(pyrf.ts_scalar(self._time(t_s), values))

        expected = np.cumsum(values * np.r_[0.0, np.full(2560, 1 / 256.0)])
        np.testing.assert_allclose(result.data, expected, rtol=0, atol=1e-14)

    def test_integrate_gaps_nan(self):
        # A step over 3 time_step is a gap (not integrated); a NaN sample is
        # NaN and not integrated, nor its step
        t_s = np.array([0.0, 1.0, 2.0, 3.0, 10.0, 11.0])
        values = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
        result = pyrf.integrate(pyrf.ts_scalar(self._time(t_s), values))
        np.testing.assert_allclose(result.data, [0, 2, np.nan, 6, 6, 12])

        # A given time_step: the 7 s step is no gap with 3 s
        result = pyrf.integrate(pyrf.ts_scalar(self._time(t_s), values), 3.0)
        np.testing.assert_allclose(result.data, [0, 2, np.nan, 6, 41, 47])

    def test_integrate_shapes(self):
        # Two samples, a (time, 1) array and a tensor, the units times s
        time = self._time([0.0, 0.5, 1.0])
        result = pyrf.integrate(pyrf.ts_scalar(time[:2], np.array([2.0, 4.0])))
        np.testing.assert_allclose(result.data, [0.0, 2.0])

        inp = xr.DataArray(np.ones((3, 1)), coords=[time, [0]], dims=["time", "c"])
        np.testing.assert_allclose(pyrf.integrate(inp).data, [[0.0], [0.5], [1.0]])

        inp = pyrf.ts_tensor_xyz(time, np.ones((3, 3, 3)))
        np.testing.assert_allclose(pyrf.integrate(inp).data[:, 1, 2], [0.0, 0.5, 1.0])

        inp = pyrf.ts_vec_xyz(time, np.ones((3, 3)), attrs={"UNITS": "mV/m"})
        self.assertEqual(pyrf.integrate(inp).attrs["UNITS"], "(mV/m) s")

        with self.assertRaises(TypeError):
            pyrf.integrate(inp.data)


class IPlasmaCalcTestCase(unittest.TestCase):
    def test_iplasma_calc_output(self):
        with mock.patch.object(builtins, "input", lambda _: random.randint(10, 100)):
            result = pyrf.iplasma_calc(True, True)
            self.assertIsInstance(result, dict)

            result = pyrf.iplasma_calc(False, False)
            self.assertIsNone(result)

    def test_iplasma_calc_defaults(self):
        # Empty answers use the defaults in the prompts: 10 nT, 1 cc, 100 eV, 1000 eV
        with mock.patch.object(builtins, "input", lambda _: ""):
            result = pyrf.iplasma_calc(True, False)

        gamma = 100.0 * constants.e / (constants.m_e * constants.c**2) + 1
        v_te = constants.c * np.sqrt(1 - 1 / gamma**2)
        self.assertAlmostEqual(result["v_te"] / v_te, 1.0, places=12)
        self.assertAlmostEqual(result["w_ce"], constants.e * 1e-8 / constants.m_e)
        self.assertAlmostEqual(
            result["w_pp"] ** 2 / (1e6 * constants.e**2),
            1 / (constants.m_p * constants.epsilon_0),
        )

        expected = pyrf.iplasma_calc(True, False, 10.0, 1.0, 100.0, 1000.0)
        for key, value in expected.items():
            self.assertAlmostEqual(result[key] / value, 1.0, places=12, msg=key)

    def test_iplasma_calc_values(self):
        def fail_input(_):
            raise AssertionError("input must not be called")

        with mock.patch.object(builtins, "input", fail_input):
            result = pyrf.iplasma_calc(True, False, 10.0, 1.0, 100.0, 1000.0)

        q_e = constants.e
        m_e = constants.m_e
        ep0 = constants.epsilon_0
        gamma = 100.0 * q_e / (m_e * constants.c**2) + 1
        v_te = constants.c * np.sqrt(1 - 1 / gamma**2)
        self.assertAlmostEqual(result["v_te"] / v_te, 1.0, places=12)

        # e-/ion collision frequency n e^4 / (16 pi eps0^2 me^2 Vte^3)
        f_col = 1e6 * q_e**4 / (16 * np.pi * ep0**2 * m_e**2 * v_te**3)
        self.assertAlmostEqual(result["f_col"] / f_col, 1.0, places=12)
        self.assertAlmostEqual(f_col, 9.66e-10, delta=1e-12)

        self.assertAlmostEqual(result["p_mag"], 1e-18 / (2 * constants.mu_0))

        # Electrons in the Debye sphere, (4 pi / 3) n l_d^3, and the Spitzer
        # resistivity with the Coulomb logarithm ln(8 pi n l_d^3)
        n_e = 1e6
        n_d = 4 * np.pi / 3 * n_e * result["l_d"] ** 3
        self.assertAlmostEqual(result["n_d"] / n_d, 1.0, places=12)
        eta = np.pi * q_e**2 * np.sqrt(m_e)
        eta /= (4 * np.pi * ep0) ** 2 * (100.0 * q_e) ** 1.5
        eta *= np.log(8 * np.pi * n_e * result["l_d"] ** 3)
        self.assertAlmostEqual(result["eta"] / eta, 1.0, places=12)


@ddt
class Iso86012DatetimeTestCase(unittest.TestCase):
    @data(
        ["2019-01-01T00:00:00.000000000", "2019-01-01T00:10:00.000000000"],
        np.array(["2019-01-01T00:00:00.000000000", "2019-01-01T00:10:00.000000000"]),
    )
    def test_iso86012datetime(self, value):
        result = pyrf.iso86012datetime(value)
        self.assertIsInstance(result, list)

    def test_iso86012datetime_values(self):
        # Truncated to microseconds, also before 1970; tuples and datetime64
        time = (
            "1969-12-31T23:59:59.999999999",
            "2019-09-14T07:54:00.123456789",
        )
        expected = [
            datetime.datetime(1969, 12, 31, 23, 59, 59, 999999),
            datetime.datetime(2019, 9, 14, 7, 54, 0, 123456),
        ]

        for value in [time, np.array(time, dtype="datetime64[ns]")]:
            self.assertListEqual(pyrf.iso86012datetime(value), expected)

    def test_iso86012datetime_utc_designator(self):
        # A trailing "Z", as iso86012datetime64, without a numpy warning
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pyrf.iso86012datetime(["2019-01-01T00:00:00.5Z"])

        self.assertListEqual(result, [datetime.datetime(2019, 1, 1, 0, 0, 0, 500000)])

    def test_iso86012datetime_errors(self):
        with self.assertRaises(TypeError):
            pyrf.iso86012datetime("2019-01-01T00:00:00")

        with self.assertRaisesRegex(ValueError, "NaT"):
            pyrf.iso86012datetime(["2019-01-01T00:00:00", "NaT"])


@ddt
class Iso86012Datetime64TestCase(unittest.TestCase):
    @data(
        ["2019-01-01T00:00:00.000", "2019-01-01T00:10:00"],
        ("2019-01-01T00:00:00.000", "2019-01-01T00:10:00"),
        np.array(["2019-01-01T00:00:00.000", "2019-01-01T00:10:00"]),
    )
    def test_iso86012datetime64_array_like(self, value):
        # Lists, tuples and arrays
        result = pyrf.iso86012datetime64(value)
        expected = np.array(
            ["2019-01-01T00:00:00", "2019-01-01T00:10:00"], dtype="datetime64[ns]"
        )
        np.testing.assert_array_equal(result, expected)

    def test_iso86012datetime64_str(self):
        # A single str gives a 1-D array, as documented
        result = pyrf.iso86012datetime64("2019-01-01T00:00:00.123456789")
        np.testing.assert_array_equal(
            result, np.array(["2019-01-01T00:00:00.123456789"], dtype="datetime64[ns]")
        )

    def test_iso86012datetime64_utc_designator(self):
        # A trailing "Z" (UTC) without a numpy warning (time zones deprecated)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pyrf.iso86012datetime64(["2019-01-01T00:00:00Z"])

        np.testing.assert_array_equal(
            result, np.array(["2019-01-01T00:00:00"], dtype="datetime64[ns]")
        )

    def test_iso86012datetime64_invalid(self):
        with self.assertRaises(TypeError):
            pyrf.iso86012datetime64(1.0)

    def test_iso86012datetime64_datetime64(self):
        # datetime64 in another unit: converted to ns (no "Z" to strip)
        time = np.array(["2019-01-01T00:00:01"], dtype="datetime64[s]")
        result = pyrf.iso86012datetime64(time)
        self.assertEqual(result.dtype, np.dtype("datetime64[ns]"))
        np.testing.assert_array_equal(result, time)


@ddt
class Iso86012Unix(unittest.TestCase):
    @data(
        "2019-01-01T00:00:00.000000000",
        ["2019-01-01T00:00:00.000000000", "2019-01-01T00:10:00.000000000"],
        np.array(["2019-01-01T00:00:00.000000000", "2019-01-01T00:10:00.000000000"]),
    )
    def test_iso86012unix_output(self, value):
        result = pyrf.iso86012unix(value)
        self.assertIsInstance(result, np.ndarray)

    def test_iso86012unix_values(self):
        # Seconds since 1970, not datetime64[ns]
        time = [
            "1970-01-01T00:00:00.000",
            "2019-01-01T00:00:00.5",
            "1969-12-31T23:59:59",
        ]
        result = pyrf.iso86012unix(time)
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_array_equal(result, [0.0, 1546300800.5, -1.0])

    def test_iso86012unix_single_str(self):
        result = pyrf.iso86012unix("2019-01-01T00:00:00")
        np.testing.assert_array_equal(result, [1546300800.0])

    def test_iso86012unix_nat(self):
        result = pyrf.iso86012unix(["NaT", "2019-01-01T00:00:00"])
        np.testing.assert_array_equal(result, [np.nan, 1546300800.0])

    def test_iso86012unix_matches_datetime642unix(self):
        time = np.array(
            ["2019-09-14T07:54:00.123456789", "2019-09-14T08:11:00.000000000"]
        )
        np.testing.assert_array_equal(
            pyrf.iso86012unix(time),
            pyrf.datetime642unix(time.astype("datetime64[ns]")),
        )

    def test_iso86012unix_tuple_and_utc_designator(self):
        # Tuples and a trailing "Z" (without a numpy warning), as
        # iso86012datetime64
        expected = pyrf.iso86012unix(["2019-01-01T00:00:00.5"])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for time in [("2019-01-01T00:00:00.5",), ["2019-01-01T00:00:00.5Z"]]:
                np.testing.assert_array_equal(pyrf.iso86012unix(time), expected)

    def test_iso86012unix_input(self):
        # A float raises TypeError
        with self.assertRaises(TypeError):
            pyrf.iso86012unix(1.0)


@ddt
class Iso86012TimeVec(unittest.TestCase):
    @data(
        "2019-01-01T00:00:00.000000000",
        ["2019-01-01T00:00:00.000000000", "2019-01-01T00:10:00.000000000"],
        np.array(["2019-01-01T00:00:00.000000000", "2019-01-01T00:10:00.000000000"]),
    )
    def test_iso86012timevec_output(self, value):
        result = pyrf.iso86012timevec(value)
        self.assertIsInstance(result, np.ndarray)

    @data(
        ("2019-09-14T07:54:00", [2019, 9, 14, 7, 54, 0, 0, 0, 0]),
        ("2019-09-14T07:54:00.000", [2019, 9, 14, 7, 54, 0, 0, 0, 0]),
        ("2019-09-14T07:54:00.5", [2019, 9, 14, 7, 54, 0, 500, 0, 0]),
        ("2019-09-14T07:54:00.123456", [2019, 9, 14, 7, 54, 0, 123, 456, 0]),
        ("2019-09-14T07:54:00.123456789", [2019, 9, 14, 7, 54, 0, 123, 456, 789]),
    )
    @unpack
    def test_iso86012timevec_precisions(self, time, expected):
        # Any number of fractional digits up to 9
        result = pyrf.iso86012timevec(time)
        np.testing.assert_array_equal(result, [expected])

    def test_iso86012timevec_round_trip(self):
        time = ["2019-01-01T00:00:00.123456789", "2019-09-14T07:54:00.000000000"]
        result = pyrf.timevec2iso8601(pyrf.iso86012timevec(time))
        self.assertListEqual(list(result), time)

    @data(
        "2019-09-14T07:54:00Z",
        "2019-09-14T07:54:00.1234567891",
        "2019-09-14 07:54:00",
        "2019-09-14T07:54:00x123456789",
    )
    def test_iso86012timevec_invalid(self, time):
        with self.assertRaises(ValueError):
            pyrf.iso86012timevec(time)


@ddt
class LowPassTestCase(unittest.TestCase):
    @data(
        generate_ts(64.0, 10000, tensor_order=0),
        generate_ts(64.0, 10000, tensor_order=1),
        generate_ts(64.0, 10000, tensor_order=2),
    )
    def test_lowpass_output(self, value):
        pyrf.lowpass(value, random.random(), 64.0)

    @staticmethod
    def _signal(f_s, n_pts, f_low, n_comp=1):
        # A slow sine, white noise and a trend
        t_s = np.arange(n_pts) / f_s
        noise = np.random.default_rng(0).normal(size=(n_pts, n_comp))
        slow = np.sin(2 * np.pi * f_low * t_s)[:, None] + 0.01 * t_s[:, None]
        time = generate_timeline(f_s, n_pts)

        if n_comp == 1:
            return pyrf.ts_scalar(time, (slow + noise)[:, 0]), slow[:, 0]

        return pyrf.ts_vec_xyz(time, slow + noise, {"UNITS": "mV/m"}), slow

    def test_lowpass_matlab(self):
        # irf_lowpass: detrend, elliptic filter (4, 0.1 dB, 60 dB), filtfilt
        # with MATLAB's padding of 12 samples (scipy's default is 15, which
        # changes the first and last samples), trend added back
        inp, _ = self._signal(64.0, 2000, 0.1, 3)
        result = pyrf.lowpass(inp, 1.0, 64.0)

        b_coeffs, a_coeffs = signal.ellip(4, 0.1, 60, 1.0 / 32.0)
        detrended = signal.detrend(inp.data, axis=0)
        expected = signal.filtfilt(b_coeffs, a_coeffs, detrended, axis=0, padlen=12)
        expected += inp.data - detrended
        np.testing.assert_allclose(result.data, expected, atol=1e-10)
        self.assertEqual(result.attrs["UNITS"], "mV/m")

    def test_lowpass_low_cutoff(self):
        # 0.1 Hz at 8192 Hz: stable, unlike the (b, a) form of the filter
        # (outputs of 40 for an input of about 1 over 16 s)
        inp, _ = self._signal(8192.0, 2**17, 0.01)
        result = pyrf.lowpass(inp, 0.1, 8192.0)

        self.assertLess(np.max(np.abs(result.data)), 2.0)

    def test_lowpass_errors(self):
        inp, _ = self._signal(64.0, 100, 0.1)

        with self.assertRaises(TypeError):
            pyrf.lowpass(inp.data, 1.0, 64.0)

        for f_cut in [0.0, 32.0, 40.0]:
            with self.assertRaisesRegex(ValueError, "f_cut must be"):
                pyrf.lowpass(inp, f_cut, 64.0)

        with self.assertRaisesRegex(ValueError, "more than 12 samples"):
            pyrf.lowpass(inp[:12], 1.0, 64.0)

        inp.data[50] = np.nan

        with self.assertRaisesRegex(ValueError, "NaN"):
            pyrf.lowpass(inp, 1.0, 64.0)

    def test_lowpass_f_s(self):
        # f_s, as resample and wavelet, by default from the time series; fhz
        # (its former name) still accepted with a FutureWarning
        inp, _ = self._signal(64.0, 500, 0.1)
        expected = pyrf.lowpass(inp, 1.0, 64.0)

        xr.testing.assert_allclose(pyrf.lowpass(inp, 1.0), expected)
        xr.testing.assert_allclose(pyrf.lowpass(inp, 1.0, f_s=64.0), expected)

        with self.assertWarnsRegex(
            FutureWarning,
            r"^argument 'fhz' of lowpass is deprecated since pyrfu 2\.5\.7 and will "
            r"be removed in pyrfu 3\.0\.0\. Use f_s instead\.$",
        ) as context:
            xr.testing.assert_allclose(pyrf.lowpass(inp, 1.0, fhz=64.0), expected)
        self.assertEqual(context.filename, __file__)

        with self.assertRaisesRegex(ValueError, "f_s only"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                pyrf.lowpass(inp, 1.0, f_s=64.0, fhz=64.0)


def _sheet(n_pts=401):
    # Spacecraft crossing at 30 km/s along x a sheet tanh(x / L) of a field
    # component along y (L = 100 km), sampled at 16 Hz
    time = generate_timeline(16.0, n_pts)
    s_x = (np.arange(n_pts) - n_pts // 2) / 16.0 * 30.0
    return time, s_x, 100.0


class JzTestCase(unittest.TestCase):
    def test_jz_b(self):
        # B = 10 tanh(x / L) y: J = (1 / mu0) dBy/dx z = 10 sech^2(x / L) /
        # (mu0 L) (nT/km), along B x v for z (B along y, v along x)
        time, s_x, l_s = _sheet()
        b_y = 10.0 * np.tanh(s_x / l_s)
        b_xyz = pyrf.ts_vec_xyz(
            time, np.column_stack([0 * s_x, b_y, 0 * s_x + 1e-3]), {"UNITS": "nT"}
        )
        v_xyz = pyrf.ts_vec_xyz(time, np.tile([30.0, 0.0, 0.0], (len(time), 1)))
        expected = 1e-12 * 10.0 / np.cosh(s_x / l_s) ** 2 / l_s / constants.mu_0

        j_xyz, j_par, j_perp = pyrf.jz(v_xyz, b_xyz)
        np.testing.assert_allclose(j_xyz.data[1:-1, 2], expected[1:-1], rtol=1e-3)
        np.testing.assert_allclose(j_xyz.data[:, :2], 0.0, atol=1e-15)

        # Where B is along +-y: J along -+(B x v) = z; along B, J_z b_z
        along_y = np.abs(b_y) > 1.0
        np.testing.assert_allclose(
            j_perp.data[along_y],
            -np.sign(b_y[along_y]) * j_xyz.data[along_y, 2],
            rtol=1e-6,
        )
        b_mag = np.sqrt(b_y**2 + 1e-6)
        np.testing.assert_allclose(j_par.data, j_xyz.data[:, 2] * 1e-3 / b_mag)
        self.assertEqual(j_xyz.attrs["UNITS"], "A/m^2")

        # A constant velocity as 3 values; the disturbance field given
        result = pyrf.jz([30.0, 0.0, 0.0], b_xyz, b_xyz)[0]
        np.testing.assert_allclose(result.data, j_xyz.data)

    def test_jz_a(self):
        # Auroral-like sheet: B = 20000 z + 50 tanh(x / L) y, v = (30, 5, 3):
        # J_par = (1 / mu0) dBy/dx (b . z), normal along x, and J_perp from the
        # change of |B|, (1 / mu0) dBy/dx |By| / |B|
        time, s_x, l_s = _sheet()
        b_xyz = np.column_stack([0 * s_x, 50.0 * np.tanh(s_x / l_s), 0 * s_x + 2e4])
        b_ts = pyrf.ts_vec_xyz(time, b_xyz, {"UNITS": "nT"})
        b_mag = np.linalg.norm(b_xyz, axis=1)
        expected = 1e-12 * 50.0 / np.cosh(s_x / l_s) ** 2 / l_s / constants.mu_0
        expected *= 2e4 / b_mag

        j_par, j_perp, n_j, angle = pyrf.jz([30.0, 5.0, 3.0], b_ts, method="A")
        inner = slice(1, -1)
        np.testing.assert_allclose(j_par.data[inner], expected[inner], rtol=1e-3)
        np.testing.assert_allclose(
            j_perp.data[inner],
            (expected * np.abs(b_xyz[:, 1]) / 2e4)[inner],
            rtol=1e-3,
            atol=1e-15,
        )
        np.testing.assert_allclose(np.abs(n_j.data[inner, 0]), 1.0, atol=1e-5)

        # Angle of the normal (x) from the velocity perpendicular to B, (30, 5)
        np.testing.assert_allclose(angle.data[200], np.rad2deg(np.arctan(5 / 30)))
        self.assertEqual(angle.attrs["UNITS"], "deg")

        # A velocity within deg_z of B, or within deg_p of the sheet: NaN
        for v_xyz in [[1.0, 0.0, 30.0], [1.0, 30.0, 0.0]]:
            with self.subTest(v_xyz=v_xyz):
                j_par = pyrf.jz(v_xyz, b_ts, method="A")[0]
                self.assertTrue(np.all(np.isnan(j_par.data)))

    def test_jz_n_av(self):
        # The low-pass filter of n_av leaves a sheet much wider than the
        # sampling unchanged; errors for the other inputs
        time, s_x, l_s = _sheet()
        b_xyz = pyrf.ts_vec_xyz(
            time,
            np.column_stack([0 * s_x, 10.0 * np.tanh(s_x / (20 * l_s)), 0 * s_x]),
            {"UNITS": "nT"},
        )
        direct = pyrf.jz([30.0, 0.0, 0.0], b_xyz)[0].data[50:-50, 2]
        filtered = pyrf.jz([30.0, 0.0, 0.0], b_xyz, n_av=4)[0].data[50:-50, 2]
        self.assertEqual(len(direct), 301)
        np.testing.assert_allclose(filtered, direct, rtol=1e-3)

        for kwargs in [{"method": "C"}, {"n_av": 1}]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    pyrf.jz([30.0, 0.0, 0.0], b_xyz, **kwargs)

        with self.assertRaises(ValueError):
            pyrf.jz([30.0, 0.0], b_xyz)


class LmnTestCase(unittest.TestCase):
    def test_lmn_l(self):
        # "L": L along B, N along the part of n perpendicular to B, M = N x L
        time = generate_timeline(1.0, 2)
        inp = pyrf.ts_vec_xyz(time, np.tile([1.0, 2.0, 3.0], (2, 1)), {"UNITS": "mV/m"})
        b_xyz = pyrf.ts_vec_xyz(time, np.array([[5.0, 0, 0], [0, 5.0, 0]]))

        # B along x: N along z; B along y: N along n, M = (-1, 0, 0.3) / |n|
        result = pyrf.lmn(inp, b_xyz, [0.3, 0.0, 1.0])
        expected = [[1.0, 2.0, 3.0], [2.0, -0.1 / np.sqrt(1.09), 3.3 / np.sqrt(1.09)]]
        np.testing.assert_allclose(result.data, expected, atol=1e-12)
        self.assertEqual(result.attrs["COORDINATE_SYSTEM"], "lmn")
        self.assertEqual(result.attrs["UNITS"], "mV/m")
        self.assertNotIn("COORDINATE_SYSTEM", inp.attrs)

    def test_lmn_n(self):
        # "N": N along n, L along the mean B (perpendicular to n), M = N x L;
        # B in its own frame has B_L > 0, B_M = 0 (irfu-matlab: B_L < 0)
        time = generate_timeline(1.0, 3)
        b_xyz = pyrf.ts_vec_xyz(
            time, np.array([[1.0, 1.0, 0.5], [1.0, -1.0, 0.5], [np.nan] * 3])
        )
        inp = pyrf.ts_vec_xyz(time, np.tile([1.0, 2.0, 3.0], (3, 1)))

        result = pyrf.lmn(inp, b_xyz, [0.0, 0.0, 2.0], "N")
        np.testing.assert_allclose(result.data, np.tile([1.0, 2.0, 3.0], (3, 1)))
        b_lmn = pyrf.lmn(b_xyz, b_xyz, [0.0, 0.0, 1.0], "N")
        np.testing.assert_allclose(np.nanmean(b_lmn.data, axis=0), [1.0, 0, 0.5])

    def test_lmn_errors(self):
        inp = generate_ts(1.0, 5, tensor_order=1)

        with self.assertRaises(ValueError):
            pyrf.lmn(inp, inp, [0.0, 1.0])

        with self.assertRaises(ValueError):
            pyrf.lmn(inp, inp, [0.0, 0.0, 1.0], "M")


@ddt
class LShellTestCase(unittest.TestCase):
    @data("gei", "geo", "gse", "gsm", "mag", "sm")
    def test_l_shell_output(self, value):
        result = pyrf.l_shell(
            generate_ts(64.0, 100, tensor_order=1, attrs={"COORDINATE_SYSTEM": value})
        )
        self.assertIsInstance(result, xr.DataArray)

    def test_l_shell_values(self):
        # 3 R_E on the SM equator -> L = 3; 2 R_E at 60 deg latitude -> L = 8
        lat = np.deg2rad(60.0)
        r_sm = np.array(
            [
                [3 * R_E, 0.0, 0.0],
                [0.0, -3 * R_E, 0.0],
                [2 * R_E * np.cos(lat), 0.0, 2 * R_E * np.sin(lat)],
                [0.0, -2 * R_E * np.cos(lat), -2 * R_E * np.sin(lat)],
            ]
        )
        r_xyz = pyrf.ts_vec_xyz(
            generate_timeline(1.0, 4), r_sm, {"COORDINATE_SYSTEM": "sm"}
        )
        result = pyrf.l_shell(r_xyz)
        np.testing.assert_allclose(result.data, [3.0, 3.0, 8.0, 8.0], rtol=1e-12)
        self.assertTupleEqual(result.dims, ("time",))
        self.assertListEqual(list(result.coords), ["time"])
        self.assertEqual(result.attrs["UNITS"], "R_E")

    def test_l_shell_units(self):
        # A position in R_E gives a warning (r_xyz is taken in km)
        time = generate_timeline(1.0, 3)
        r_xyz = pyrf.ts_vec_xyz(
            time, np.tile([5.0, 0.0, 0.0], (3, 1)), {"COORDINATE_SYSTEM": "gsm"}
        )
        r_xyz.attrs["UNITS"] = "R_E"

        with self.assertWarnsRegex(UserWarning, "r_xyz is assumed in km"):
            pyrf.l_shell(r_xyz)


class MatchPhibeTestCase(unittest.TestCase):
    # Potential phi(x - v t) along k perpendicular to B = 40 nT z, with
    # E.k = (dphi / dt) / v, dB_par = phi n e mu0 / B and an unrelated E along
    # z x k. For B along z, k = cos(theta) (-y) + sin(theta) x.
    b_0 = 40.0
    n_0 = 10.0
    v_ph = 300.0
    theta = np.deg2rad(31.0)

    def setUp(self):
        t_sec = np.arange(4096) / 1024.0
        time = generate_timeline(1024.0, 4096)
        window = np.hanning(len(t_sec))
        phi = 50.0 * np.sin(2 * np.pi * 40.0 * t_sec) * window
        e_k = np.gradient(phi, t_sec) / self.v_ph
        e_n = np.max(np.abs(e_k)) * np.sin(2 * np.pi * 25.0 * t_sec) * window
        self.k_vec = np.array([np.sin(self.theta), -np.cos(self.theta), 0.0])
        n_vec = np.cross([0.0, 0.0, 1.0], self.k_vec)
        d_b = phi * self.n_0 * 1e6 * constants.e * constants.mu_0 / self.b_0 * 1e18
        self.e_xyz = pyrf.ts_vec_xyz(
            time, np.outer(e_k, self.k_vec) + np.outer(e_n, n_vec)
        )
        self.b_xyz = pyrf.ts_vec_xyz(
            time, np.outer(d_b, [0.0, 0.0, 1.0]) + [0, 0, self.b_0]
        )

    def test_match_phibe_dir_units(self):
        # B in nT and E in mV/m, as match_phibe_v
        with self.assertWarnsRegex(UserWarning, "b_xyz is assumed in nT"):
            pyrf.match_phibe_dir(self.b_xyz.assign_attrs(UNITS="T"), self.e_xyz)

        with self.assertWarnsRegex(UserWarning, "e_xyz is assumed in mV/m"):
            pyrf.match_phibe_dir(self.b_xyz, self.e_xyz.assign_attrs(UNITS="V/m"))

    def test_match_phibe_dir_values(self):
        b_data = self.b_xyz.data.copy()
        x_, _, z_, corr_vec, int_e_dt, b_z, b_0, *_ = pyrf.match_phibe_dir(
            self.b_xyz, self.e_xyz, f=10.0
        )
        k_best = np.argmax(corr_vec)
        self.assertEqual(np.arange(1, 360, 3)[k_best], 31)
        np.testing.assert_allclose(x_[k_best], self.k_vec, atol=1e-6)
        np.testing.assert_allclose(z_[0], [0.0, 0.0, 1.0], atol=1e-6)
        self.assertGreater(corr_vec[k_best], 0.99)
        self.assertAlmostEqual(b_0, self.b_0, places=6)
        self.assertListEqual(list(int_e_dt.shape), [4096, 120])
        self.assertListEqual(list(b_z.shape), [4096])
        np.testing.assert_array_equal(self.b_xyz.data, b_data)

        # Given angles are used
        x_, *_ = pyrf.match_phibe_dir(self.b_xyz, self.e_xyz, [31.0], 10.0)
        np.testing.assert_allclose(x_[0], self.k_vec, atol=1e-6)

    def test_match_phibe_v_values(self):
        _, _, _, corr_vec, int_e_dt, b_z, b_0, *_ = pyrf.match_phibe_dir(
            self.b_xyz, self.e_xyz, f=10.0
        )
        k_best = np.argmax(corr_vec)
        sl_ = slice(1024, 3072)
        n_e = np.array([5.0, 10.0, 20.0])
        v_ph = np.array([100.0, 300.0, 1000.0])

        corr_mat, phi_b, phi_e = pyrf.match_phibe_v(
            b_0, b_z[sl_], int_e_dt[sl_, k_best], n_e, v_ph
        )

        # Best amplitude match at the true density and speed, n unchanged
        self.assertTupleEqual(
            np.unravel_index(np.argmin(np.abs(corr_mat)), (3, 3)), (1, 1)
        )
        self.assertListEqual(list(phi_b.shape), [2048, 3])
        self.assertListEqual(list(phi_e.shape), [2048, 3])
        np.testing.assert_array_equal(n_e, [5.0, 10.0, 20.0])

    def test_match_phibe_v_separable(self):
        # The sum over time of log10 |phi_e / phi_b| equal to the direct sum,
        # with a peak memory far below the (time, n, v) array (4096 x 50 x 50
        # floats, 82 MB); a zero of b_z gives +inf everywhere
        rng = np.random.default_rng(0)
        b_z = rng.normal(size=4096)
        int_e_dt = 1e-3 * rng.normal(size=4096)
        n_e = np.linspace(1.0, 50.0, 50)
        v_ph = np.linspace(50.0, 2500.0, 50)

        # (from the memory in use at the call, also when traced already)
        tracemalloc.start()
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        corr_mat, phi_b, phi_e = pyrf.match_phibe_v(20.0, b_z, int_e_dt, n_e, v_ph)
        peak = tracemalloc.get_traced_memory()[1] - before
        tracemalloc.stop()
        self.assertLess(peak, 20e6)

        for i, j in [(0, 0), (17, 33), (49, 49)]:
            expected = np.sum(np.log10(np.abs(phi_e[:, j] / phi_b[:, i])))
            np.testing.assert_allclose(corr_mat[i, j], expected, rtol=1e-12)

        b_z[3] = 0.0
        corr_mat, *_ = pyrf.match_phibe_v(20.0, b_z, int_e_dt, n_e, v_ph)
        self.assertTrue(np.all(np.isposinf(corr_mat)))

    def test_match_phibe_dir_unfiltered(self):
        # f=None: the fields are taken as filtered (dE_k is E_k)
        out = pyrf.match_phibe_dir(self.b_xyz, self.e_xyz, [31.0])
        de_k, de_n, e_k, e_n = out[7:]

        np.testing.assert_array_equal(de_k, e_k)
        np.testing.assert_array_equal(de_n, e_n)


@ddt
class MeanTestCase(unittest.TestCase):
    @data(None, generate_ts(64.0, 100, tensor_order=1))
    def test_mean_output(self, value):
        result = pyrf.mean(
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            value,
        )
        self.assertIsInstance(result, xr.DataArray)

    def test_mean_dipole_sign_per_sample(self):
        # B.r > 0 for the first three samples and < 0 for the last three, so
        # the sign of Y = (z x b) sign(b.r) must flip in the middle.
        time = generate_timeline(1.0, 6)
        r_xyz = pyrf.ts_vec_xyz(time, np.tile([1.0, 0.0, 0.0], (6, 1)))
        b_x = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
        b_xyz = pyrf.ts_vec_xyz(time, np.column_stack([b_x, np.ones(6), np.zeros(6)]))
        z_dip = pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 1.0], (6, 1)))
        inp = pyrf.ts_vec_xyz(time, np.tile([1.0, 0.0, 1.0], (6, 1)))

        result = pyrf.mean(inp, r_xyz, b_xyz, z_dip)

        h = 1.0 / np.sqrt(2.0)
        expected = np.array([[-1.0, -h, h]] * 3 + [[1.0, h, -h]] * 3)
        np.testing.assert_allclose(result.data, expected, atol=1e-12)

    def test_mean_dipole_axis_type(self):
        # A dipole axis that is not a time series raises TypeError
        vec = generate_ts(64.0, 100, tensor_order=1)
        with self.assertRaisesRegex(TypeError, "dipole_axis"):
            pyrf.mean(vec, vec, vec, vec.data)


class MagnetosphereTestCase(unittest.TestCase):
    @staticmethod
    def _r_zero(d_p, b_z):
        # Subsolar magnetopause distance of Shue et al. (1998), in R_E
        return (10.22 + 1.29 * np.tanh(0.184 * (b_z + 8.14))) * d_p ** (-1 / 6.6)

    @staticmethod
    def _standoff(r_zero, m_a, gamma=5 / 3):
        # Bow shock standoff distance of Farris and Russell (1994), in R_E
        ratio = ((gamma - 1) * m_a**2 + 2) / ((gamma + 1) * (m_a**2 - 1))
        return r_zero * (1 + 1.1 * ratio)

    def test_magnetosphere_default(self):
        x_mp, y_mp = pyrf.magnetosphere("mp_shue1998")
        x_bs, y_bs = pyrf.magnetosphere("bs")
        r_zero = self._r_zero(1.7389104, 0.012695087)

        self.assertAlmostEqual(x_mp[0], r_zero)
        self.assertAlmostEqual(y_mp[0], 0.0)
        self.assertAlmostEqual(x_bs[0], self._standoff(r_zero, 4.0))
        self.assertAlmostEqual(y_bs[0], 0.0)
        self.assertTrue(np.all(np.abs(x_mp) < 100))

    def test_magnetosphere_omni_once(self):
        # The bow shock downloads the OMNI data once, also for the
        # magnetopause standoff distance
        time = np.datetime64("2019-09-14T07:00:00", "ns") + np.arange(
            3
        ) * np.timedelta64(1, "h")
        omni = xr.Dataset(
            {
                "p": (["time"], np.full(3, 2.0)),
                "bzgsm": (["time"], np.zeros(3)),
                "ma": (["time"], np.full(3, 8.0)),
            },
            coords={"time": time},
        )
        module = sys.modules["pyrfu.pyrf.magnetosphere"]
        tint = ["2019-09-14T07:00:00", "2019-09-14T10:00:00"]

        with mock.patch.object(module, "get_omni_data", return_value=omni) as omni_get:
            x_bs, _ = pyrf.magnetosphere("bs", tint)

        omni_get.assert_called_once()
        self.assertAlmostEqual(x_bs[0], self._standoff(self._r_zero(2.0, 0.0), 8.0))

    def test_magnetosphere_unknown_model(self):
        with self.assertRaises(ValueError):
            pyrf.magnetosphere("mp_bazinga")

    def test_magnetosphere_solar_wind(self):
        # Given solar wind, as irf_magnetosphere(model, Dp, Bz) (M = 4); the
        # magnetopause at 0, 0.1, ..., 3.1 rad as irfu-matlab, up to
        # abs(x) = 100 R_E
        x_mp, y_mp = pyrf.magnetosphere("mp_shue1998", d_p=10.0, b_z=-2.0)
        x_bs, _ = pyrf.magnetosphere("BS", d_p=10.0, b_z=-2.0)
        r_zero = self._r_zero(10.0, -2.0)

        self.assertAlmostEqual(x_mp[0], r_zero)
        np.testing.assert_allclose(
            np.arctan2(y_mp, x_mp), 0.1 * np.arange(len(x_mp)), atol=1e-12
        )
        self.assertEqual(len(pyrf.magnetosphere("mp_shue1998")[0]), 29)
        self.assertAlmostEqual(x_bs[0], self._standoff(r_zero, 4.0))

        x_bs, _ = pyrf.magnetosphere("bs", d_p=10.0, b_z=-2.0, m_a=8.0)
        self.assertAlmostEqual(x_bs[0], self._standoff(r_zero, 8.0))

    def test_magnetosphere_errors(self):
        tint = ["2019-09-14T07:00:00", "2019-09-14T10:00:00"]

        with self.assertRaisesRegex(ValueError, "either tint"):
            pyrf.magnetosphere("mp_shue1998", tint, d_p=2.0)

        with self.assertRaisesRegex(ValueError, "dynamic pressure"):
            pyrf.magnetosphere("mp_shue1998", d_p=0.0)

        with self.assertRaisesRegex(ValueError, "dynamic pressure"):
            pyrf.magnetosphere("mp_shue1998", b_z=np.nan)

        with self.assertRaisesRegex(ValueError, "Mach number"):
            pyrf.magnetosphere("bs", m_a=1.0)


def _xy_series(x, y):
    time = np.datetime64("2019-09-14T07:54:00", "ns")
    time = time + np.arange(len(x)).astype("timedelta64[s]")
    return pyrf.ts_scalar(time, np.array(x, float)), pyrf.ts_scalar(
        time, np.array(y, float)
    )


class MeanBinsTestCase(unittest.TestCase):
    def test_mean_bins_output(self):
        result = pyrf.mean_bins(
            generate_ts(64.0, 100), generate_ts(64.0, 100), random.randint(2, 20)
        )
        self.assertIsInstance(result, xr.Dataset)

    def test_mean_bins_edges(self):
        # The samples on the bin edges, min(x) and max(x) included, are kept
        x = np.repeat(np.arange(10.0), 10)
        result = pyrf.mean_bins(*_xy_series(x, 2 * x))
        np.testing.assert_array_equal(result.data.data, 2 * np.arange(10.0))
        np.testing.assert_array_equal(result.sigma.data, np.zeros(10))
        np.testing.assert_allclose(result.bins.data, 0.45 + 0.9 * np.arange(10))

    def test_mean_bins_matches_histogram(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=1000)
        y = rng.normal(size=1000)
        result = pyrf.mean_bins(*_xy_series(x, y), 12)
        counts, _ = np.histogram(x, 12)
        sums, _ = np.histogram(x, 12, weights=y)
        np.testing.assert_allclose(result.data.data, sums / counts, rtol=1e-12)

    def test_mean_bins_non_finite(self):
        # Pairs with a NaN or an inf are left out
        x = np.repeat(np.arange(10.0), 10)
        y = np.arange(100.0)
        x_nan = x.copy()
        y_inf = y.copy()
        x_nan[3], y_inf[57] = np.nan, np.inf
        result = pyrf.mean_bins(*_xy_series(x_nan, y_inf))
        keep = np.isfinite(x_nan) & np.isfinite(y_inf)
        expected = pyrf.mean_bins(*_xy_series(x[keep], y[keep]))
        xr.testing.assert_identical(result, expected)

    def test_mean_bins_no_finite_pair(self):
        with self.assertRaises(ValueError):
            pyrf.mean_bins(*_xy_series([np.nan, 1.0], [1.0, np.nan]))

    def test_mean_bins_constant_x(self):
        # Constant x: numpy.histogram's range min(x) +/- 0.5
        result = pyrf.mean_bins(*_xy_series(np.ones(10), np.arange(10.0)), 4)
        np.testing.assert_array_equal(result.data.data, [np.nan, np.nan, 4.5, np.nan])
        np.testing.assert_allclose(result.bins.data, [0.625, 0.875, 1.125, 1.375])

    def test_mean_bins_input(self):
        # TypeError for arrays, ValueError for vectors
        x = generate_ts(64.0, 100)

        for inp0, inp1, error in [
            (x.data, x, TypeError),
            (x, x.data, TypeError),
            (generate_ts(64.0, 100, tensor_order=1), x, ValueError),
            (x, generate_ts(64.0, 100, tensor_order=1), ValueError),
        ]:
            with self.assertRaises(error):
                pyrf.mean_bins(inp0, inp1)


class MedianBinsTestCase(unittest.TestCase):
    def test_median_bins_output(self):
        result = pyrf.median_bins(
            generate_ts(64.0, 100), generate_ts(64.0, 100), random.randint(2, 20)
        )
        self.assertIsInstance(result, xr.Dataset)

    def test_median_bins_edges(self):
        # One outlier per bin: the median ignores it, the mean wouldn't
        x = np.repeat(np.arange(10.0), 10)
        y = 2 * x + np.tile([0.0] * 9 + [100.0], 10)
        result = pyrf.median_bins(*_xy_series(x, y))
        np.testing.assert_array_equal(result.data.data, 2 * np.arange(10.0))

    def test_median_bins_non_finite(self):
        x = np.repeat(np.arange(10.0), 10)
        y = np.arange(100.0)
        x[3], y[57] = np.nan, np.inf
        result = pyrf.median_bins(*_xy_series(x, y))
        self.assertFalse(np.isnan(result.data.data).any())

    def test_median_bins_no_finite_pair(self):
        with self.assertRaises(ValueError):
            pyrf.median_bins(*_xy_series([np.nan], [1.0]))

    def test_median_bins_input(self):
        # TypeError for arrays, ValueError for vectors
        x = generate_ts(64.0, 100)

        for inp0, inp1, error in [
            (x.data, x, TypeError),
            (x, x.data, TypeError),
            (generate_ts(64.0, 100, tensor_order=1), x, ValueError),
            (x, generate_ts(64.0, 100, tensor_order=1), ValueError),
        ]:
            with self.assertRaises(error):
                pyrf.median_bins(inp0, inp1)


@ddt
class MvaGuiTestCase(unittest.TestCase):
    def _gui(self, **kwargs):
        gui = pyrf.mva_gui(generate_ts(64.0, 100, tensor_order=1), **kwargs)
        self.addCleanup(plt.close, gui.fig)
        return gui

    def test_mva_gui_reset(self):
        # A click on Reset, through the events of the figure, clears the
        # selection, its frame and its results
        gui = self._gui()
        gui.update_onselect(*dates.date2num(gui.t[[10, 60]]))
        self.assertTrue(gui.fig.axes[1].lines and gui.fig.axes[2].lines)

        canvas = gui.fig.canvas
        x_pix, y_pix = gui.resetbutton.ax.transAxes.transform((0.5, 0.5))

        for name in ["button_press_event", "button_release_event"]:
            event = MouseEvent(name, canvas, x_pix, y_pix, button=1)
            canvas.callbacks.process(name, event)

        for axis in gui.fig.axes[1:4]:
            self.assertFalse(axis.lines)

        self.assertFalse(gui.fig.axes[4].texts)
        self.assertIsNone(gui.lmn)

    @data("mvar", "<bn>=0", "td")
    def test_mva_gui_results(self, flag):
        # The MVA of the selection, with the constraint; L and M with their
        # largest component positive, N = L x M
        gui = self._gui(flag=flag)
        gui.update_onselect(*dates.date2num(gui.t[[10, 60]]))

        np.testing.assert_array_equal(gui.tint, gui.t[[10, 60]])
        _, lamb, lmn = pyrf.mva(pyrf.time_clip(gui.b, list(gui.t[[10, 60]])), flag)
        np.testing.assert_allclose(gui.lamb, lamb)
        np.testing.assert_allclose(np.abs(gui.lmn), np.abs(lmn), atol=1e-12)

        for i in range(2):
            self.assertGreater(gui.lmn[np.argmax(np.abs(gui.lmn[:, i])), i], 0)

        np.testing.assert_allclose(
            gui.lmn[:, 2], np.cross(gui.lmn[:, 0], gui.lmn[:, 1]), atol=1e-12
        )
        np.testing.assert_array_equal(gui.get_minvar(), gui.lmn[:, 2])

    def test_mva_gui_minvar(self):
        # The normal of the selection; none after Reset and before any
        # selection
        gui = self._gui()

        with self.assertRaisesRegex(RuntimeError, "not been calculated"):
            gui.get_minvar()

        gui.update_onselect(*dates.date2num(gui.t[[10, 60]]))
        _, _, frame = pyrf.mva(pyrf.time_clip(gui.b, list(gui.t[[10, 60]])))
        np.testing.assert_allclose(np.abs(gui.get_minvar()), np.abs(frame[:, 2]))

        gui.reset_selection()
        with self.assertRaisesRegex(RuntimeError, "not been calculated"):
            gui.get_minvar()

        # A selection of less than 4 samples (in a plane) is ignored
        gui.update_onselect(*dates.date2num(gui.t[[10, 12]]))
        with self.assertRaisesRegex(RuntimeError, "not been calculated"):
            gui.get_minvar()

    def test_mva_gui_time_axis(self):
        # The time axis of the time series, not extended by the span selector;
        # the units of the input
        b_xyz = generate_ts(64.0, 100, tensor_order=1)
        b_xyz.attrs["UNITS"] = "nT"
        gui = pyrf.mva_gui(b_xyz)
        self.addCleanup(plt.close, gui.fig)
        self.assertEqual(gui.fig.axes[0].get_ylabel(), "[nT]")
        x_min, x_max = gui.fig.axes[0].get_xlim()
        self.assertGreaterEqual(x_min, dates.date2num(gui.t[0]) - 1)
        self.assertLessEqual(x_max, dates.date2num(gui.t[-1]) + 1)

    def test_mva_gui_select(self):
        # A time interval selected from the code, as with the mouse
        gui = self._gui()
        gui.select([str(gui.t[10]), str(gui.t[60])])

        np.testing.assert_array_equal(gui.tint, gui.t[[10, 60]])
        np.testing.assert_allclose(gui.span.extents, dates.date2num(gui.t[[10, 60]]))
        self.assertTrue(gui.span.get_visible())

    def test_mva_gui_input(self):
        with self.assertRaises(ValueError):
            pyrf.mva_gui(generate_ts(64.0, 100, tensor_order=1), flag="bn")


class MvaNestedTestCase(unittest.TestCase):
    @staticmethod
    def _sheet(seed, n_t=201, noise=1.0, attrs=None):
        # Rotational discontinuity along a random frame, B_n = 2 nT, 8 Hz
        rng = np.random.default_rng(seed)
        frame = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        frame[:, 2] = np.cross(frame[:, 0], frame[:, 1])
        s_n = (np.arange(n_t) - n_t // 2) / 20.0
        b_lmn = np.stack([20 * np.tanh(s_n), 8 + 10 / np.cosh(s_n), 2 + 0 * s_n], 1)
        b_xyz = pyrf.ts_vec_xyz(
            generate_timeline(8.0, n_t),
            (b_lmn + noise * rng.normal(size=(n_t, 3))) @ frame.T,
            attrs=attrs,
        )
        return b_xyz, frame

    def test_mva_nested(self):
        # Each segment is pyrf.mva on 2 j + 1 samples centred on t_center,
        # right-handed and with the signs of the previous segment
        b_xyz, _ = self._sheet(0, attrs={"UNITS": "nT", "COORDINATE_SYSTEM": "GSE"})
        result = pyrf.mva_nested(b_xyz, b_xyz.time.data[100])

        np.testing.assert_array_equal(result.n_samples, np.arange(5, 202, 2))
        np.testing.assert_allclose(result.width, (result.n_samples - 1) / 8.0)

        for k in [0, 30, 97]:
            j = (int(result.n_samples[k]) - 1) // 2
            _, lamb, lmn = pyrf.mva(b_xyz[100 - j : 101 + j])
            np.testing.assert_allclose(result.lamb[k], lamb)
            np.testing.assert_allclose(np.abs(result.lmn[k]), np.abs(lmn), atol=1e-12)

        lmn = result.lmn.data
        np.testing.assert_allclose(np.linalg.det(lmn), 1.0)
        self.assertTrue(np.all(np.einsum("kij,kij->kj", lmn[1:], lmn[:-1]) > 0))

        # Errors, eqs. 8.23 and 8.24 of Sonnerup and Scheible (1998)
        lamb = result.lamb.data[50]
        b_mean = np.mean(b_xyz.data[100 - 52 : 101 + 52], axis=0) @ lmn[50]
        dphi = np.sqrt(lamb[2] / 104 * lamb[:2] / (lamb[:2] - lamb[2]) ** 2)
        np.testing.assert_allclose(result.dphi_31[50], np.rad2deg(dphi[0]))
        np.testing.assert_allclose(result.dphi_32[50], np.rad2deg(dphi[1]))
        np.testing.assert_allclose(result.b_n[50], b_mean[2])
        np.testing.assert_allclose(
            result.b_n_err[50],
            np.sqrt(lamb[2] / 104 + np.sum((dphi * b_mean[:2]) ** 2)),
        )

        self.assertEqual(result.lamb.attrs["UNITS"], "nT^2")
        self.assertEqual(result.lmn.attrs["UNITS"], "")
        self.assertEqual(result.b_n_err.attrs["UNITS"], "nT")
        self.assertEqual(result.lmn.attrs["COORDINATE_SYSTEM"], "GSE")
        self.assertEqual(result.attrs["t_center"], str(b_xyz.time.data[100]))

    def test_mva_nested_errors(self):
        # The errors against the spread of 200 noise realisations, for the
        # largest segment (151 samples, the current sheet and the regions
        # around it)
        b_clean, frame = self._sheet(0, n_t=151, noise=0.0)
        normals, b_n, errors = [], [], []

        for seed in range(200):
            noise = np.random.default_rng(seed).normal(size=(151, 3))
            b_xyz = b_clean.copy(data=b_clean.data + noise)
            result = pyrf.mva_nested(b_xyz, b_xyz.time.data[75]).isel(width=-1)
            sign = np.sign(np.dot(result.lmn.data[:, 2], frame[:, 2]))
            normal = sign * result.lmn.data[:, 2]
            normals.append([np.dot(normal, frame[:, 0]), np.dot(normal, frame[:, 1])])
            b_n.append(sign * float(result.b_n))
            errors.append([result.dphi_31, result.dphi_32, result.b_n_err])

        errors = np.mean(errors, axis=0)
        np.testing.assert_allclose(
            np.rad2deg(np.std(normals, axis=0)), errors[:2], rtol=0.2
        )
        np.testing.assert_allclose(np.std(b_n), errors[2], rtol=0.2)
        np.testing.assert_allclose(np.mean(b_n), 2.0, atol=3 * errors[2] / np.sqrt(200))

    def test_mva_nested_nan(self):
        # The samples with a NaN component are left out (the averages over the
        # finite values of each pair of components gave a negative variance
        # and NaN errors); no attributes without units or coordinate system
        b_xyz, _ = self._sheet(1)
        b_xyz.data[99, 0] = np.nan
        result = pyrf.mva_nested(b_xyz, b_xyz.time.data[100])

        np.testing.assert_array_equal(result.n_samples[:3], [4, 6, 8])
        _, lamb, _ = pyrf.mva(b_xyz[[98, 100, 101, 102]])
        np.testing.assert_allclose(result.lamb[0], lamb)
        self.assertTrue(np.all(result.lamb > 0))
        self.assertTrue(np.all(np.isfinite(result.b_n_err)))
        self.assertDictEqual(result.lamb.attrs, {})
        self.assertDictEqual(result.lmn.attrs, {"UNITS": ""})

    def test_mva_nested_input(self):
        b_xyz, _ = self._sheet(2)
        t_c = b_xyz.time.data[100]

        with self.assertRaises(TypeError):
            pyrf.mva_nested(b_xyz.data, t_c)

        for inp, t_center in [
            (b_xyz[:, :2], t_c),
            (b_xyz, b_xyz.time.data[0] - np.timedelta64(1, "s")),
            (b_xyz, b_xyz.time.data[-1] + np.timedelta64(1, "s")),
            (b_xyz, b_xyz.time.data[1]),
        ]:
            with self.assertRaises(ValueError):
                pyrf.mva_nested(inp, t_center)


@ddt
class MvaTestCase(unittest.TestCase):
    @data("mvar", "<bn>=0", "td")
    def test_mva_output(self, method):
        result = pyrf.mva(generate_ts(64.0, 100, tensor_order=1), method)
        self.assertIsInstance(result[0], xr.DataArray)
        self.assertIsInstance(result[1], np.ndarray)
        self.assertIsInstance(result[2], np.ndarray)

    @staticmethod
    def _field(seed=0):
        # Variances 25, 4 and 1 along a random right-handed frame, plus a mean
        rng = np.random.default_rng(seed)
        basis = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        basis[:, 2] = np.cross(basis[:, 0], basis[:, 1])
        b_data = (rng.normal(size=(2000, 3)) * [5.0, 2.0, 1.0]) @ basis.T
        b_data += [3.0, -2.0, 10.0]
        b_xyz = pyrf.ts_vec_xyz(
            generate_timeline(16.0, 2000),
            b_data,
            attrs={"COORDINATE_SYSTEM": "GSE", "UNITS": "nT"},
        )
        return b_xyz, basis

    def test_mva_values(self):
        b_xyz, basis = self._field()
        b_lmn, lamb, lmn = pyrf.mva(b_xyz)

        np.testing.assert_allclose(lamb, [25.0, 4.0, 1.0], rtol=0.05)
        np.testing.assert_allclose(np.abs(np.sum(lmn * basis, axis=0)), 1, atol=1e-3)

        # Output keeps the attributes, in LMN coordinates
        self.assertEqual(b_lmn.attrs["COORDINATE_SYSTEM"], "lmn")
        self.assertEqual(b_lmn.attrs["UNITS"], "nT")
        np.testing.assert_allclose(b_lmn.data, b_xyz.data @ lmn)

    def test_mva_flag_case(self):
        # Flags are case-insensitive
        b_xyz, _ = self._field()
        for lower, upper in [("mvar", "MVAR"), ("<bn>=0", "<BN>=0"), ("td", "TD")]:
            np.testing.assert_allclose(
                pyrf.mva(b_xyz, upper)[1], pyrf.mva(b_xyz, lower)[1]
            )

    @data("mvar", "<bn>=0", "td")
    def test_mva_real_output(self, flag):
        # np.linalg.eig returns complex arrays with NumPy >= 2.5: the frame, the
        # eigenvalues and the rotated field must stay real
        b_xyz = generate_ts(64.0, 100, tensor_order=1)
        b_lmn, lamb, lmn = pyrf.mva(b_xyz, flag)

        for value in [b_lmn.data, lamb, lmn]:
            self.assertTrue(np.isrealobj(value))

    @data("mvar", "<bn>=0", "td")
    def test_mva_right_handed(self, flag):
        # Right-handed frames, also with "<bn>=0"
        for seed in range(10):
            _, _, lmn = pyrf.mva(self._field(seed)[0], flag)
            handedness = np.dot(np.cross(lmn[:, 0], lmn[:, 1]), lmn[:, 2])
            self.assertAlmostEqual(handedness, 1.0, places=6)

    def test_mva_bn0_eigenvalue(self):
        # With "<bn>=0", l[2] is the constrained minimum variance n.M.n (from
        # M n = l n + mu <B> and <B>.n = 0), above the unconstrained one
        b_xyz, _ = self._field()
        b_lmn, lamb, lmn = pyrf.mva(b_xyz, "<bn>=0")
        cov = np.cov(b_xyz.data.T, bias=True)

        self.assertAlmostEqual(np.mean(b_lmn.data[:, 2]), 0.0, places=10)
        self.assertAlmostEqual(lamb[2], lmn[:, 2] @ cov @ lmn[:, 2], places=10)
        self.assertGreater(lamb[2], pyrf.mva(b_xyz)[1][2])

    @data("mvar", "<bn>=0", "td")
    def test_mva_nan(self, flag):
        # NaN samples are ignored, as irf_minvar
        b_xyz, _ = self._field()
        b_nan = b_xyz.copy()
        b_nan.data[[10, 500, 1500]] = np.nan
        b_lmn, lamb, lmn = pyrf.mva(b_nan, flag)
        _, lamb_ref, lmn_ref = pyrf.mva(b_xyz.drop_isel(time=[10, 500, 1500]), flag)

        np.testing.assert_allclose(lamb, lamb_ref, rtol=1e-10)
        np.testing.assert_allclose(lmn, lmn_ref, atol=1e-10)
        self.assertTrue(np.all(np.isnan(b_lmn.data[[10, 500, 1500]])))

    @data("mvar", "<bn>=0", "td")
    def test_mva_nan_component(self, flag):
        # A sample with a NaN component is left out (the averages over the
        # finite values of each pair of components gave other eigenvalues,
        # possibly negative)
        b_xyz, _ = self._field()
        b_nan = b_xyz.copy()
        b_nan.data[[10, 500, 1500], 0] = np.nan
        b_nan.data[[20, 600], 2] = np.nan
        _, lamb, lmn = pyrf.mva(b_nan, flag)
        rows = [10, 20, 500, 600, 1500]
        _, lamb_ref, lmn_ref = pyrf.mva(b_xyz.drop_isel(time=rows), flag)

        np.testing.assert_allclose(lamb, lamb_ref, rtol=1e-12)
        np.testing.assert_allclose(lmn, lmn_ref, atol=1e-12)

    def test_mva_errors(self):
        b_xyz, _ = self._field()

        with self.assertRaises(TypeError):
            pyrf.mva(b_xyz.data)

        with self.assertRaisesRegex(ValueError, "3D vectors"):
            pyrf.mva(b_xyz[:, :2])

        with self.assertRaisesRegex(ValueError, "flag must be"):
            pyrf.mva(b_xyz, "minvar")


@ddt
class NewXyzTestCase(unittest.TestCase):
    @data(
        generate_ts(64.0, 100, tensor_order=1), generate_ts(64.0, 100, tensor_order=2)
    )
    def test_new_xyz_output(self, inp):
        result = pyrf.new_xyz(inp, np.random.random((3, 3)))
        self.assertIsInstance(result, xr.DataArray)
        self.assertEqual(result.ndim, inp.ndim)

    def test_new_xyz_coordinate_system(self):
        # New frame with unit vectors (y, z, x) of the original one as columns
        time = generate_timeline(1.0, 5)
        inp = pyrf.ts_vec_xyz(
            time, np.tile([1.0, 2.0, 3.0], (5, 1)), attrs={"COORDINATE_SYSTEM": "GSE"}
        )
        trans_mat = np.eye(3)[:, [1, 2, 0]]

        result = pyrf.new_xyz(inp, trans_mat, "lmn")
        np.testing.assert_allclose(result.data, np.tile([2.0, 3.0, 1.0], (5, 1)))
        self.assertEqual(result.attrs["COORDINATE_SYSTEM"], "lmn")

        # Default: the original label is removed, so that cotrans does not
        # treat the rotated data as GSE
        result = pyrf.new_xyz(inp, trans_mat)
        self.assertNotIn("COORDINATE_SYSTEM", result.attrs)
        with self.assertRaises(ValueError):
            pyrf.cotrans(result, "gsm")

        # The caller's attributes are unchanged
        self.assertEqual(inp.attrs["COORDINATE_SYSTEM"], "GSE")

        with self.assertRaises(TypeError):
            pyrf.new_xyz(inp, trans_mat, 1)

    def test_new_xyz_list(self):
        # A list matrix as an array
        inp = generate_ts(64.0, 10, tensor_order=1)
        mat = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        xr.testing.assert_identical(
            pyrf.new_xyz(inp, mat), pyrf.new_xyz(inp, np.array(mat))
        )


class NormTestCase(unittest.TestCase):
    def test_norm_output(self):
        result = pyrf.norm(generate_ts(64.0, 100, tensor_order=1))
        self.assertIsInstance(result, xr.DataArray)
        self.assertEqual(result.ndim, 1)
        self.assertEqual(len(result), 100)

    def test_norm_scalar_tensor(self):
        # A scalar is its absolute value; a tensor raises
        scalar = pyrf.ts_scalar(generate_timeline(1.0, 3), np.array([-2.0, 0.0, 3.0]))
        np.testing.assert_array_equal(pyrf.norm(scalar).data, [2.0, 0.0, 3.0])

        with self.assertRaisesRegex(ValueError, "scalar or a vector"):
            pyrf.norm(generate_ts(64.0, 10, tensor_order=2))

        with self.assertRaises(TypeError):
            pyrf.norm(np.ones((3, 3)))


@ddt
class PlasmaBetaTestCase(unittest.TestCase):
    @data(
        (generate_ts(64.0, 100, tensor_order=1), generate_ts(64.0, 100, tensor_order=2))
    )
    @unpack
    def test_plasma_beta_output(self, b_xyz, p_xyz):
        result = pyrf.plasma_beta(b_xyz, p_xyz)
        self.assertIsInstance(result, xr.DataArray)

    @data([6.0, 0.0, 8.0], [10.0, 0.0, 0.0])
    def test_plasma_beta_values(self, b_vec):
        # |B| = 10 nT -> P_b = 0.0397887 nPa. The trace of P is 3 x 0.0398
        # nPa, so beta = 1.000283
        time = generate_timeline(1.0, 10)
        b_xyz = pyrf.ts_vec_xyz(time, np.tile(b_vec, (10, 1)))
        p_mat = np.array([[0.06, 0.01, 0.0], [0.01, 0.03, 0.0], [0.0, 0.0, 0.0294]])
        p_xyz = pyrf.ts_tensor_xyz(time, np.tile(p_mat, (10, 1, 1)))
        result = pyrf.plasma_beta(b_xyz, p_xyz)
        np.testing.assert_allclose(result.data, 1.000283, rtol=1e-6)


@ddt
class StructFuncTestCase(unittest.TestCase):
    @data(
        (generate_ts(64.0, 100, tensor_order=0), None, random.randint(1, 100)),
        (generate_ts(64.0, 100, tensor_order=1), None, random.randint(1, 100)),
        (generate_ts(64.0, 100, tensor_order=2), None, random.randint(1, 100)),
        (
            generate_ts(64.0, 100, tensor_order=1),
            np.random.randint([1] * 50, [50] * 50),
            1,
        ),
    )
    @unpack
    def test_struct_func_output(self, inp, scales, order):
        result = pyrf.struct_func(inp, scales, order)
        self.assertIsInstance(result, xr.DataArray)

    def test_struct_func_short(self):
        # The default scales (1 to len(inp) // 2 - 1) need 4 samples
        for n_t in [2, 3]:
            with self.assertRaisesRegex(ValueError, "4 samples"):
                pyrf.struct_func(generate_ts(64.0, n_t, tensor_order=0), None, 2)

    def test_struct_func_values(self):
        # Ramps of slopes a: |x_i - x_(i+s)|^o = (s |a|)^o at every i; a
        # single scale, list or int, keeps the scales dimension
        slopes = np.array([0.5, -2.0, 1.0])
        inp = pyrf.ts_vec_xyz(
            generate_timeline(64.0, 100), np.arange(100.0)[:, None] * slopes
        )

        result = pyrf.struct_func(inp, [1, 3], 2)
        np.testing.assert_allclose(result.data, (np.outer([1, 3], np.abs(slopes))) ** 2)
        self.assertEqual(result.attrs["order"], 2)

        for scales in [[3], 3]:
            result = pyrf.struct_func(inp, scales, 3)
            self.assertEqual(result.dims, ("scales", "comp"))
            np.testing.assert_allclose(result.data, [(3 * np.abs(slopes)) ** 3])

        result = pyrf.struct_func(inp[:, 0], [3], 1)
        self.assertEqual(result.shape, (1,))
        np.testing.assert_allclose(result.data, [1.5])

        for scales in [[0, 3], [100], [1.5], []]:
            with self.assertRaisesRegex(ValueError, "scales must be integers"):
                pyrf.struct_func(inp, scales, 2)


class TraceTestCase(unittest.TestCase):
    def test_trace_input_type(self):
        with self.assertRaises(TypeError):
            pyrf.trace(generate_data(100, tensor_order=2))

    def test_trace_input_value(self):
        with self.assertRaises(ValueError):
            pyrf.trace(generate_ts(64.0, 100, tensor_order=random.randint(0, 1)))

    def test_trace_output(self):
        result = pyrf.trace(generate_ts(64.0, 100, tensor_order=2))
        self.assertIsInstance(result, xr.DataArray)
        self.assertListEqual(list(result.shape), [100])

    def test_trace_input_unchanged(self):
        # The output has a copy of the input's attrs: the input is unchanged
        inp = generate_ts(64.0, 100, tensor_order=2)
        attrs = dict(inp.attrs)
        result = pyrf.trace(inp)

        self.assertDictEqual(inp.attrs, attrs)
        self.assertEqual(result.attrs["TENSOR_ORDER"], 0)


class EigTsTestCase(unittest.TestCase):
    def _tensor(self, eig_val, rot, attrs=None):
        # Symmetric tensors R diag(eig_val) R^T, one per time
        data = np.einsum("tij,tj,tkj->tik", rot, eig_val, rot)
        time = generate_timeline(64.0, len(data))
        return pyrf.ts_tensor_xyz(time, data, attrs)

    def _rotations(self, n_t):
        # Random right-handed orthonormal frames, one per time
        rng = np.random.default_rng(0)
        rot, _ = np.linalg.qr(rng.standard_normal((n_t, 3, 3)))
        rot[np.linalg.det(rot) < 0, :, 2] *= -1
        return rot

    def test_eig_ts_input_type(self):
        with self.assertRaises(TypeError):
            pyrf.eig_ts(generate_data(100, tensor_order=2))

    def test_eig_ts_input_value(self):
        with self.assertRaises(ValueError):
            pyrf.eig_ts(generate_ts(64.0, 100, tensor_order=1))

    def test_eig_ts_output(self):
        # Eigenvalues in decreasing order and eigenvectors (up to a sign) of
        # tensors with known principal axes
        rot = self._rotations(50)
        eig_val = np.tile([5.0, 3.0, 1.0], (50, 1))
        attrs = {"UNITS": "nPa", "COORDINATE_SYSTEM": "gse"}
        inp = self._tensor(eig_val, rot, attrs)
        result = pyrf.eig_ts(inp)

        np.testing.assert_allclose(result[0].data, eig_val)
        for i, v_i in enumerate(result[1:]):
            dot = np.sum(v_i.data * rot[:, :, i], axis=1)
            np.testing.assert_allclose(np.abs(dot), 1.0)

        self.assertListEqual(list(result[0].dims), ["time", "idx"])
        self.assertEqual(result[0].attrs["UNITS"], "nPa")
        self.assertEqual(result[1].attrs["UNITS"], "")
        self.assertEqual(result[1].attrs["COORDINATE_SYSTEM"], "gse")
        self.assertDictEqual(inp.attrs, {**attrs, "TENSOR_ORDER": 2})

    def test_eig_ts_gyrotropic(self):
        # Gyrotropic tensor: the parallel axis is the eigenvector of the
        # distinct eigenvalue
        rot = self._rotations(10)
        eig_val = np.tile([1.0, 4.0, 4.0], (10, 1))
        result = pyrf.eig_ts(self._tensor(eig_val, rot))

        np.testing.assert_allclose(result[0].data, eig_val[:, ::-1])
        dot = np.sum(result[3].data * rot[:, :, 0], axis=1)
        np.testing.assert_allclose(np.abs(dot), 1.0)

    def test_eig_ts_single_time(self):
        rot = self._rotations(1)
        result = pyrf.eig_ts(self._tensor(np.array([[3.0, 2.0, 1.0]]), rot))

        np.testing.assert_allclose(result[0].data, [[3.0, 2.0, 1.0]])
        self.assertListEqual(list(result[1].shape), [1, 3])

    def test_eig_ts_not_symmetric(self):
        # The symmetric part is used, with a warning
        inp = self._tensor(np.tile([5.0, 3.0, 1.0], (10, 1)), self._rotations(10))
        skew = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        inp_skew = inp + skew

        with self.assertLogs("pyrfu.pyrf.eig_ts", level="WARNING"):
            result = pyrf.eig_ts(inp_skew)

        np.testing.assert_allclose(result[0].data, pyrf.eig_ts(inp)[0].data)

    def test_eig_ts_nan(self):
        # A non-finite time gives NaN, the others are computed
        inp = self._tensor(np.tile([5.0, 3.0, 1.0], (10, 1)), self._rotations(10))
        inp.data[3, 0, 1] = np.nan
        inp.data[3, 1, 0] = np.nan
        result = pyrf.eig_ts(inp)

        self.assertTrue(np.all(np.isnan(result[0].data[3])))
        self.assertTrue(np.all(np.isnan(result[1].data[3])))
        np.testing.assert_allclose(
            np.delete(result[0].data, 3, axis=0), np.tile([5.0, 3.0, 1.0], (9, 1))
        )


class WaveDetectionPeaksTestCase(unittest.TestCase):
    # Spectral peaks of pyrfu/pyrf/wave_detection.py (Bortnik et al. 2007)
    def test_spectral_peaks(self):
        # Several runs per time, at the edges of the band, the threshold
        # inclusive (2 x 1 = 2 is in), in the order of time and frequency
        power = np.array(
            [
                [3.0, 5.0, 1.0, 1.0, 2.0, 4.0],
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                [1.0, 2.0, 7.0, 2.0, 1.9, 1.0],
            ]
        )
        result = _spectral_peaks(power, np.ones(6), 2.0)

        np.testing.assert_array_equal(result["i_t"], [0, 0, 2])
        np.testing.assert_array_equal(result["i_low"], [0, 4, 1])
        np.testing.assert_array_equal(result["i_high"], [1, 5, 3])
        np.testing.assert_array_equal(result["i_peak"], [1, 5, 2])
        np.testing.assert_array_equal(result["p_max"], [5.0, 4.0, 7.0])

    def test_spectral_peaks_background(self):
        # Background per time and frequency; NaN power (masked) and NaN
        # background split or remove runs
        power = np.array([[4.0, 4.0, np.nan, 4.0], [4.0, 4.0, 4.0, 4.0]])
        background = np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 3.0, np.nan, 1.0]])
        result = _spectral_peaks(power, background, 2.0)

        np.testing.assert_array_equal(result["i_t"], [0, 0, 1, 1])
        np.testing.assert_array_equal(result["i_low"], [0, 3, 0, 3])
        np.testing.assert_array_equal(result["i_high"], [1, 3, 0, 3])

    def test_spectral_peaks_none(self):
        result = _spectral_peaks(np.ones((3, 4)), np.ones(4), 2.0)

        for key in ["i_t", "i_low", "i_high", "i_peak", "p_max"]:
            self.assertEqual(len(result[key]), 0)

    def test_group_peaks(self):
        # 100 samples/s, bands at 10 Hz (0-1 s with a gap of 0.15 s < 2
        # periods, and 1.3-2.3 s after a gap of 0.3 s), 40 Hz (0-1 s,
        # simultaneous, no common bin) and 160 Hz (0-0.03 s, shorter than 8
        # periods)
        time = np.arange(240) / 100.0
        freq = np.array([5.0, 10.0, 20.0, 40.0, 80.0, 160.0])
        power = np.ones((240, 6))
        power[:101, 1] = 10.0
        power[50:65, 1] = 1.0
        power[130:231, 1] = 10.0
        power[:101, 3] = 10.0
        power[:4, 5] = 10.0
        peaks = _spectral_peaks(power, np.ones(6), 2.0)
        result = _group_peaks(peaks, time, freq, 2.0, 8.0)

        np.testing.assert_allclose(result["t_start"], [0.0, 0.0, 1.3])
        np.testing.assert_allclose(result["t_end"], [1.0, 1.0, 2.3])
        np.testing.assert_allclose(result["f"], [10.0, 40.0, 10.0])
        np.testing.assert_allclose(result["f_low"], [10.0, 40.0, 10.0])
        np.testing.assert_allclose(result["p_max"], [10.0, 10.0, 10.0])
        labels = result["label"][peaks["i_peak"] == 5]
        np.testing.assert_array_equal(labels, np.full(4, -1))
        np.testing.assert_array_equal(np.unique(result["label"]), [-1, 0, 1, 2])

    def test_group_peaks_frequency(self):
        # Frequency of the packet weighted by the peak powers, extreme
        # frequencies of its peaks
        peaks = {
            "i_t": np.arange(10),
            "i_low": np.ones(10, dtype=int),
            "i_high": np.full(10, 2),
            "i_peak": np.tile([1, 2], 5),
            "p_max": np.tile([1.0, 3.0], 5),
        }
        result = _group_peaks(peaks, np.arange(10) / 100.0, [5.0, 10.0, 20.0], 2, 0)

        np.testing.assert_allclose(result["f"], [17.5])
        np.testing.assert_allclose(result["f_low"], [10.0])
        np.testing.assert_allclose(result["f_high"], [20.0])
        np.testing.assert_array_equal(result["label"], np.zeros(10))

    def test_group_peaks_none(self):
        peaks = _spectral_peaks(np.ones((3, 4)), np.ones(4), 2.0)
        result = _group_peaks(peaks, np.arange(3.0), np.arange(1.0, 5.0), 2, 8)

        for key in ["t_start", "t_end", "f", "f_low", "f_high", "p_max", "label"]:
            self.assertEqual(len(result[key]), 0)

    def test_group_peaks_consecutive(self):
        # Peaks of consecutive spectra continue a packet even when the spectra
        # are sampled slower than max_gap wave periods (0.1 s >> 2 / 100 Hz)
        peaks = {
            "i_t": np.arange(10),
            "i_low": np.zeros(10, dtype=int),
            "i_high": np.zeros(10, dtype=int),
            "i_peak": np.zeros(10, dtype=int),
            "p_max": np.ones(10),
        }
        result = _group_peaks(peaks, np.arange(10) / 10.0, [100.0], 2, 8)

        np.testing.assert_allclose(result["t_end"] - result["t_start"], [0.9])


class WaveDetectionTestCase(unittest.TestCase):
    @staticmethod
    def _series(f_s, duration, b_0, wave, noise):
        # Background field b_0 (nT) along z and fluctuations: noise (nT) and a
        # circularly polarized wave (frequency, amplitude, sense of rotation
        # about z, start, end) with a Hann envelope
        n_t = int(duration * f_s)
        time = generate_timeline(f_s, n_t)
        t_s = np.arange(n_t) / f_s
        f_0, amp, sense, t_0, t_1 = wave
        envelope = np.where(
            (t_s >= t_0) & (t_s < t_1), np.sin(np.pi * (t_s - t_0) / (t_1 - t_0)), 0.0
        )
        delta_b = noise * np.random.default_rng(0).standard_normal((n_t, 3))
        delta_b[:, 0] += amp * envelope * np.cos(2 * np.pi * f_0 * t_s)
        delta_b[:, 1] += sense * amp * envelope * np.sin(2 * np.pi * f_0 * t_s)
        b_wave = pyrf.ts_vec_xyz(time, delta_b, {"UNITS": "nT"})
        b_bgd = pyrf.ts_vec_xyz(
            time, np.tile([0.0, 0.0, b_0], (n_t, 1)), {"UNITS": "nT"}
        )
        return b_wave, b_bgd

    def test_wave_detection_whistler(self):
        # Right-handed wave at 0.2 fce (B = 10 nT, fce = 280 Hz) from 1 to 3 s:
        # one packet at its frequency (within a frequency bin), along B, over
        # the envelope (the median of the 4 s, half of it noise, is the noise
        # level), within the averaging of nav / f = 0.14 s
        b_wave, b_bgd = self._series(2048.0, 4.0, 10.0, (56.0, 0.1, 1, 1.0, 3.0), 1e-3)
        result = pyrf.wave_detection(b_wave, b_bgd, 1e-7)
        t_0 = b_wave.time.data[0]

        self.assertEqual(len(result.packet), 1)
        self.assertLess(abs(result.f.data[0] / 56.0 - 1), 0.2)
        self.assertLess(result.f_low.data[0], 56.0)
        self.assertGreater(result.f_high.data[0], 56.0)
        self.assertLess(result.theta_k.data[0], 5.0)
        self.assertLess(abs(result.amplitude.data[0] / 0.1 - 1), 0.3)
        self.assertLess(abs(_seconds(result.t_start.data[0], t_0) - 1.0), 0.14)
        self.assertLess(abs(_seconds(result.t_end.data[0], t_0) - 3.0), 0.14)
        self.assertEqual(result.mask.dims, ("time", "frequency"))
        self.assertEqual(result.power.attrs["UNITS"], "nT^2/Hz")
        self.assertEqual(result.attrs["threshold"], 2.0)

    def test_wave_detection_units(self):
        # The frequency axis in Hz; the noise levels (nT^2/Hz) assume B in nT
        b_wave, b_bgd = self._series(2048.0, 4.0, 10.0, (56.0, 0.1, 1, 1.0, 3.0), 1e-3)
        result = pyrf.wave_detection(b_wave, b_bgd, 1e-7)
        self.assertEqual(result.frequency.attrs["UNITS"], "Hz")

        with self.assertWarnsRegex(UserWarning, "b_wave is assumed in nT"):
            pyrf.wave_detection(b_wave.assign_attrs(UNITS="pT"), b_bgd, 1e-7)

    def test_wave_detection_polarization(self):
        # Left-handed: not a whistler, unless the ellipticity cut is removed
        # (along B: within 30 deg); the background of the whole input instead
        # of 10 s windows
        b_wave, b_bgd = self._series(2048.0, 4.0, 10.0, (56.0, 0.1, -1, 1.0, 3.0), 1e-3)

        self.assertEqual(len(pyrf.wave_detection(b_wave, b_bgd, 1e-7).packet), 0)

        result = pyrf.wave_detection(
            b_wave, b_bgd, 1e-7, ellipticity=-1, theta_k=30, background_window=np.inf
        )
        self.assertEqual(len(result.packet), 1)
        self.assertEqual(result.attrs["background_window"], np.inf)

    def test_wave_detection_emic(self):
        # Left-handed wave at 0.5 fcp (B = 100 nT, fcp = 1.52 Hz) from 600 to
        # 1200 s of 2400 s sampled at 16 Hz; none above a noise level of
        # 10 nT^2/Hz
        b_wave, b_bgd = self._series(
            16.0, 2400.0, 100.0, (0.76, 1.0, -1, 600.0, 1200.0), 0.01
        )
        result = pyrf.wave_detection(b_wave, b_bgd, 5e-3, "emic")
        t_0 = b_wave.time.data[0]

        self.assertEqual(len(result.packet), 1)
        self.assertLess(abs(result.f.data[0] / 0.76 - 1), 0.2)
        self.assertTrue(600.0 <= _seconds(result.t_start.data[0], t_0) < 700.0)
        self.assertTrue(1100.0 < _seconds(result.t_end.data[0], t_0) <= 1200.0)
        self.assertEqual(
            len(pyrf.wave_detection(b_wave, b_bgd, 10.0, "emic").packet), 0
        )

    def test_wave_detection_emic_noise(self):
        # Left-handed wave in noise of 0.4 nT (planarity ~0.87 at the wave
        # frequency) with a dropout of 30 s (23 periods): one packet across the
        # dropout (no polarization cut, gaps of 30 periods)
        b_wave, b_bgd = self._series(
            16.0, 2400.0, 100.0, (0.76, 1.0, -1, 600.0, 1200.0), 0.4
        )
        t_0 = b_wave.time.data[0]
        dropout = np.abs(_seconds(b_wave.time.data, t_0) - 900.0) < 15.0
        rng = np.random.default_rng(1)
        b_wave.data[dropout] = 0.4 * rng.standard_normal((np.sum(dropout), 3))
        result = pyrf.wave_detection(b_wave, b_bgd, 5e-3, "emic")

        self.assertEqual(len(result.packet), 1)
        self.assertLess(_seconds(result.t_start.data[0], t_0), 885.0)
        self.assertGreater(_seconds(result.t_end.data[0], t_0), 915.0)
        self.assertNotIn("planarity", result.attrs)

    def test_wave_detection_theta_k(self):
        # Circular wave from 600 to 900 s, linear (no wave vector, ebsp) from
        # 900 to 1200 s: theta_k of the circular part from its peaks where it
        # is defined; NaN for a linear wave
        b_wave, b_bgd = self._series(
            16.0, 2400.0, 100.0, (0.76, 1.0, -1, 600.0, 1200.0), 0.01
        )
        b_linear, _ = self._series(
            16.0, 2400.0, 100.0, (0.76, 1.0, 0, 600.0, 1200.0), 0.01
        )
        linear = _seconds(b_wave.time.data, b_wave.time.data[0]) >= 900.0
        b_wave.data[linear] = b_linear.data[linear]
        options = {"planarity": 0, "dop": 0, "max_gap": 30}
        result = pyrf.wave_detection(b_wave, b_bgd, 5e-3, "emic", **options)

        self.assertLess(result.theta_k.data[0], 5.0)

        result = pyrf.wave_detection(b_linear, b_bgd, 5e-3, "emic")
        self.assertEqual(len(result.packet), 1)
        self.assertTrue(np.isnan(result.theta_k.data[0]))

    def test_wave_detection_errors(self):
        b_wave, b_bgd = self._series(16.0, 100.0, 100.0, (0.76, 1.0, -1, 0, 0), 0.01)

        with self.assertRaisesRegex(ValueError, "wave must be"):
            pyrf.wave_detection(b_wave, b_bgd, 1e-7, "chorus")

        with self.assertRaisesRegex(ValueError, "background must be"):
            pyrf.wave_detection(b_wave, b_bgd, 1e-7, "emic", background="max")

        # The whistler band (from 0.05 fce = 140 Hz) above 8 Hz
        with self.assertRaisesRegex(ValueError, "Nyquist"):
            pyrf.wave_detection(b_wave, b_bgd, 1e-7, "whistler")


class OptimizeNbins1DTestCase(unittest.TestCase):
    def test_optimize_nbins_1d(self):
        result = pyrf.optimize_nbins_1d(
            generate_ts(64.0, 1000),
            n_min=random.randint(2, 10),
            n_max=random.randint(20, 100),
        )

        self.assertIsInstance(result, int)

    def test_optimize_nbins_1d_values(self):
        # Minimum of the cost function of the numpy.histogram counts, n_max
        # included, NaN samples left out
        data = np.random.default_rng(0).standard_normal(2000)

        def cost(n_bins):
            counts = np.histogram(data, bins=n_bins)[0]
            return (2 * counts.mean() - counts.var()) * (n_bins / np.ptp(data)) ** 2

        expected = 2 + int(np.argmin([cost(n_bins) for n_bins in range(2, 31)]))
        x = xr.DataArray(np.hstack([data, np.nan]))

        self.assertEqual(pyrf.optimize_nbins_1d(x, 2, 30), expected)
        self.assertEqual(pyrf.optimize_nbins_1d(x, 5, 5), 5)

        with self.assertRaises(ValueError):
            pyrf.optimize_nbins_1d(xr.DataArray(np.ones(10)))


class OptimizeNbins2DTestCase(unittest.TestCase):
    def test_optimize_nbins_2d(self):
        result = pyrf.optimize_nbins_2d(
            generate_ts(64.0, 1000),
            generate_ts(64.0, 1000),
            n_min=[random.randint(2, 10), random.randint(2, 10)],
            n_max=[random.randint(20, 100), random.randint(20, 100)],
        )
        self.assertIsInstance(result[0], int)
        self.assertIsInstance(result[1], int)

    def test_optimize_nbins_2d_values(self):
        # Minimum of the cost function of the numpy.histogram2d counts, n_max
        # included, samples with NaN left out
        rng = np.random.default_rng(1)
        x_data = rng.standard_normal(2000)
        y_data = rng.gamma(2.0, size=2000) + 0.5 * x_data

        def cost(n_x, n_y):
            counts = np.histogram2d(x_data, y_data, bins=(n_x, n_y))[0]
            d_xy = np.ptp(x_data) * np.ptp(y_data) / (n_x * n_y)
            return (2 * counts.mean() - counts.var()) / d_xy**2

        costs = [[cost(n_x, n_y) for n_y in range(3, 16)] for n_x in range(2, 13)]
        i_min, j_min = np.unravel_index(np.argmin(costs), np.shape(costs))
        x = xr.DataArray(np.hstack([x_data, 1.0]))
        y = xr.DataArray(np.hstack([y_data, np.nan]))

        self.assertTupleEqual(
            pyrf.optimize_nbins_2d(x, y, [2, 3], [12, 15]), (2 + i_min, 3 + j_min)
        )
        self.assertTupleEqual(pyrf.optimize_nbins_2d(x, y, [4, 6], [4, 6]), (4, 6))

        with self.assertRaises(ValueError):
            pyrf.optimize_nbins_2d(x, y[:-1])

        with self.assertRaises(ValueError):
            pyrf.optimize_nbins_2d(x, xr.DataArray(np.ones(len(x))))

    def test_optimize_nbins_2d_array_bounds(self):
        # Arrays as bounds, as lists
        x, y = [generate_ts(64.0, 1000) for _ in range(2)]
        result = pyrf.optimize_nbins_2d(x, y, np.array([2, 2]), np.array([10, 10]))
        self.assertTupleEqual(result, pyrf.optimize_nbins_2d(x, y, [2, 2], [10, 10]))


@ddt
class Pid4SCTestCase(unittest.TestCase):
    def test_pid_4sc_output(self):
        result = pyrf.pid_4sc(
            [generate_ts(64.0, 100, tensor_order=1) for _ in range(4)],
            [generate_ts(64.0, 100, tensor_order=1) for _ in range(4)],
            [generate_ts(64.0, 100, tensor_order=2) for _ in range(4)],
        )
        self.assertIsInstance(result[0], xr.DataArray)
        self.assertIsInstance(result[1], xr.DataArray)

    def test_pid_4sc_values(self):
        # u = (S z, C y, 0) and P = diag(p + a, p - a, p) with P_xz = P_zx = pi,
        # measured by a regular tetrahedron (positions in km, u in km/s, P in nPa)
        s_shear = 0.5
        c_comp = 0.2
        p_iso = 0.5
        a_anis = 0.1
        pi_xz = 0.05
        time = generate_timeline(64.0, 10)
        dr_mms = 20.0 * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])

        p_data = np.diag([p_iso + a_anis, p_iso - a_anis, p_iso])
        p_data[0, 2] = p_data[2, 0] = pi_xz

        r_mms = []
        v_mms = []
        p_mms = []

        for dr in dr_mms:
            r_mms.append(pyrf.ts_vec_xyz(time, np.tile(dr + [6.4e4, 0, 0], (10, 1))))
            v_data = [s_shear * dr[2], c_comp * dr[1], 0.0]
            v_mms.append(pyrf.ts_vec_xyz(time, np.tile(v_data, (10, 1))))
            p_mms.append(pyrf.ts_tensor_xyz(time, np.tile(p_data, (10, 1, 1))))

        d_xyz, pi_xyz, ptheta, pid = pyrf.pid_4sc(r_mms, v_mms, p_mms)

        d_true = np.diag([-c_comp / 3, 2 * c_comp / 3, -c_comp / 3])
        d_true[0, 2] = d_true[2, 0] = s_shear / 2
        pi_true = p_data - p_iso * np.eye(3)

        np.testing.assert_allclose(d_xyz.data, np.tile(d_true, (10, 1, 1)), atol=1e-12)
        np.testing.assert_allclose(
            pi_xyz.data, np.tile(pi_true, (10, 1, 1)), atol=1e-12
        )
        np.testing.assert_allclose(ptheta.data, p_iso * c_comp)
        np.testing.assert_allclose(pid.data, a_anis * c_comp - pi_xz * s_shear)

        # Pressure-strain interaction -(P.grad).u = -p theta + Pi-D
        p_strain = -(pi_xz * s_shear + (p_iso - a_anis) * c_comp)
        np.testing.assert_allclose(-ptheta.data + pid.data, p_strain)

    @staticmethod
    def _pid_case(p_data, p_time=None, p_slope=0.0):
        # u = (S z, C y, 0) on a regular tetrahedron; P = p_data (1 + p_slope t)
        time = generate_timeline(64.0, 10)

        if p_time is None:
            p_time = time

        p_t = (p_time - time[0]) / np.timedelta64(1, "s")
        dr_mms = 20.0 * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])

        r_mms = []
        v_mms = []
        p_mms = []

        for dr in dr_mms:
            r_mms.append(pyrf.ts_vec_xyz(time, np.tile(dr + [6.4e4, 0, 0], (10, 1))))
            v_data = [0.5 * dr[2], 0.2 * dr[1], 0.0]
            v_mms.append(pyrf.ts_vec_xyz(time, np.tile(v_data, (10, 1))))
            p_ts = p_data * (1 + p_slope * p_t)[:, np.newaxis, np.newaxis]
            p_mms.append(pyrf.ts_tensor_xyz(p_time, p_ts))

        return time, r_mms, v_mms, p_mms

    @data(
        generate_timeline(32.0, 5),
        generate_timeline(64.0, 10) + np.timedelta64(7812500, "ns"),
    )
    def test_pid_4sc_p_time_base(self, p_time):
        # P at half the cadence of V, or on a shifted grid of the same length,
        # resampled to the times of V. P linear in time: resampling is exact
        p_data = np.diag([0.6, 0.4, 0.5])
        p_data[0, 2] = p_data[2, 0] = 0.05
        time, r_mms, v_mms, p_mms = self._pid_case(p_data, p_time, p_slope=0.5)
        pid = pyrf.pid_4sc(r_mms, v_mms, p_mms)[3]
        t_s = (time - time[0]) / np.timedelta64(1, "s")
        expected = (0.1 * 0.2 - 0.05 * 0.5) * (1 + 0.5 * t_s)
        np.testing.assert_allclose(pid.data, expected, rtol=1e-12)
        np.testing.assert_array_equal(pid.time.data, time)

    def test_pid_4sc_err_isotropic(self):
        # Pi = 0: no NaN from relative errors; only sigma_Pi contributes:
        # sigma = sigma_P / 2 * sqrt(4 C^2 / 9 + S^2), sigma_P / 2 at the centre
        time, r_mms, v_mms, p_mms = self._pid_case(0.5 * np.eye(3))
        errv = [pyrf.ts_vec_xyz(time, np.zeros((10, 3))) for _ in range(4)]
        errp = [pyrf.ts_tensor_xyz(time, 0.02 * np.ones((10, 3, 3))) for _ in range(4)]
        sigma = pyrf.pid_4sc_err(r_mms, v_mms, p_mms, errv, errp)
        expected = 0.01 * np.sqrt(4 * 0.2**2 / 9 + 0.5**2)
        np.testing.assert_allclose(sigma.data, expected, rtol=1e-12)

    def test_pid_4sc_err_velocity(self):
        # Regular tetrahedron of half side a = 20 km: sum_alpha k_alpha,i^2 =
        # 1 / (4 a^2), so sigma(du_j / dx_i) = sigma_v / 40 for all i, j and
        # sigma = sigma_v / 40 * sqrt(4 A^2 / 3 + 2 Pi_xz^2)
        p_data = np.diag([0.6, 0.4, 0.5])
        p_data[0, 2] = p_data[2, 0] = 0.05
        time, r_mms, v_mms, p_mms = self._pid_case(p_data)
        errv = [pyrf.ts_vec_xyz(time, 3.0 * np.ones((10, 3))) for _ in range(4)]
        errp = [pyrf.ts_tensor_xyz(time, np.zeros((10, 3, 3))) for _ in range(4)]
        sigma = pyrf.pid_4sc_err(r_mms, v_mms, p_mms, errv, errp)
        expected = 3.0 / 40 * np.sqrt(4 * 0.1**2 / 3 + 2 * 0.05**2)
        np.testing.assert_allclose(sigma.data, expected, rtol=1e-12)

        # Errors at half the cadence: resampled onto the time base of V
        time_h = generate_timeline(32.0, 5)
        errv_h = [pyrf.ts_vec_xyz(time_h, 3.0 * np.ones((5, 3))) for _ in range(4)]
        errp_h = [pyrf.ts_tensor_xyz(time_h, np.zeros((5, 3, 3))) for _ in range(4)]
        sigma_h = pyrf.pid_4sc_err(r_mms, v_mms, p_mms, errv_h, errp_h)
        np.testing.assert_allclose(sigma_h.data, expected, rtol=1e-12)
        np.testing.assert_array_equal(sigma_h.time.data, time)


class PlasmaCalcTestCase(unittest.TestCase):
    def test_plasma_calc_output(self):
        result = pyrf.plasma_calc(
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=0),
        )
        self.assertIsInstance(result, xr.Dataset)

    def test_plasma_calc_debye(self):
        # Debye length sqrt(eps0 k T_e / (n e^2)) and the number of electrons
        # in the Debye sphere (4 pi / 3) n l_d^3 (magnetosheath: 1.9e11)
        time = generate_timeline(1.0, 3)
        b_xyz = pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 30.0], (3, 1)))
        b_xyz.attrs["UNITS"] = "nT"
        t_s = pyrf.ts_scalar(time, np.full(3, 50.0), {"UNITS": "eV"})
        n_s = pyrf.ts_scalar(time, np.full(3, 10.0), {"UNITS": "cm^-3"})
        result = pyrf.plasma_calc(b_xyz, t_s, t_s, n_s, n_s)

        # Relativistic thermal speed: 1 - 3 T / (4 m c^2) = 1 - 7e-5 at 50 eV
        l_d = np.sqrt(constants.epsilon_0 * 50.0 / (1e7 * constants.e))
        np.testing.assert_allclose(result.l_d.data, l_d, rtol=1e-4)
        n_d = 4 * np.pi / 3 * 1e7 * result.l_d.data**3
        np.testing.assert_allclose(result.n_d.data, n_d, rtol=1e-12)


def _repeated_times():
    # Samples 1 and 2 are identical, sample 4 is 50 ns after sample 3 and
    # sample 6 is exactly 100 ns after sample 5 (not a repeat)
    t_0 = np.datetime64("2019-01-01T00:00:00", "ns")
    offsets = np.array([0, 10**9, 10**9, 2 * 10**9, 2 * 10**9 + 50, 3 * 10**9])
    offsets = np.r_[offsets, offsets[-1] + 100]
    return t_0 + offsets.astype("timedelta64[ns]")


@ddt
class RemoveRepeatedPointsTestCase(unittest.TestCase):
    @data(0, 1, 2)
    def test_remove_repeated_points_dataarray(self, tensor_order):
        time = _repeated_times()
        data_ = np.arange(len(time) * 3**tensor_order, dtype=float)
        data_ = data_.reshape([len(time)] + [3] * tensor_order)
        inp = generate_ts(1.0, len(time), tensor_order=tensor_order)
        inp = inp.copy(data=data_).assign_coords(time=time)
        inp.attrs["UNITS"] = "nT"

        result = pyrf.remove_repeated_points(inp)

        # The later point of each repeated pair is kept
        keep = [0, 2, 4, 5, 6]
        np.testing.assert_array_equal(result.time.data, time[keep])
        np.testing.assert_array_equal(result.data, data_[keep])
        self.assertTupleEqual(result.dims, inp.dims)
        self.assertEqual(result.attrs["UNITS"], "nT")

    def test_remove_repeated_points_dataset(self):
        time = _repeated_times()
        inp = xr.Dataset(
            {"z_ra": ("time", np.arange(7.0)), "z_dec": ("time", -np.arange(7.0))},
            coords={"time": time},
        )
        result = pyrf.remove_repeated_points(inp)
        np.testing.assert_array_equal(result.z_ra.data, [0.0, 2.0, 4.0, 5.0, 6.0])
        np.testing.assert_array_equal(result.time.data, time[[0, 2, 4, 5, 6]])

    def test_remove_repeated_points_skymap(self):
        # The per-time attributes of a distribution follow its times: the
        # energy table and widths of each kept distribution
        vdf = generate_vdf(64.0, 7, [32, 32, 16])
        vdf = vdf.assign_coords(time=_repeated_times())
        vdf.attrs["esteptable"] = np.array([0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)
        vdf.attrs["delta_energy_plus"] = np.arange(7.0)[:, None] * np.ones(32)

        result = pyrf.remove_repeated_points(vdf)

        keep = [0, 2, 4, 5, 6]
        np.testing.assert_array_equal(result.attrs["esteptable"], [0, 0, 0, 1, 0])
        np.testing.assert_array_equal(
            result.attrs["delta_energy_plus"], vdf.attrs["delta_energy_plus"][keep]
        )
        self.assertEqual(len(vdf.attrs["esteptable"]), 7)

    def test_remove_repeated_points_dict(self):
        time = _repeated_times()
        inp = {"time": time, "data": np.arange(14.0).reshape(7, 2)}
        result = pyrf.remove_repeated_points(inp)
        np.testing.assert_array_equal(result["time"], time[[0, 2, 4, 5, 6]])
        np.testing.assert_array_equal(result["data"][:, 0], [0, 4, 8, 10, 12])

        # int64 time in ns, and the caller's dict is unchanged
        inp = {"time": time.astype(np.int64), "data": np.arange(7.0)}
        result = pyrf.remove_repeated_points(inp)
        np.testing.assert_array_equal(result["data"], [0.0, 2.0, 4.0, 5.0, 6.0])
        self.assertEqual(len(inp["data"]), 7)

    def test_remove_repeated_points_other(self):
        # Empty time lines, and other inputs returned unchanged
        empty = {"time": np.array([], dtype="datetime64[ns]"), "x": np.array([])}
        result = pyrf.remove_repeated_points(empty)
        self.assertEqual(len(result["time"]), 0)

        values = [1.0, 2.0]
        self.assertIs(pyrf.remove_repeated_points(values), values)


class ReadCdfTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name

    def test_read_cdf_missing_file(self):
        # pycdfpp returns None for a missing file: FileNotFoundError
        with self.assertRaisesRegex(FileNotFoundError, "missing.cdf"):
            pyrf.read_cdf(os.path.join(self.directory, "missing.cdf"))

    def test_read_cdf_not_a_cdf(self):
        path = os.path.join(self.directory, "not_a_cdf.cdf")
        with open(path, "w", encoding="utf-8") as file:
            file.write("not a CDF file")

        with self.assertRaises(FileNotFoundError):
            pyrf.read_cdf(path)

    def test_read_cdf_pycdfpp_versions(self):
        # pycdfpp returns None (< 0.18) or raises (ValueError for a file that
        # is not a CDF, 0.18): FileNotFoundError with any version
        path = os.path.join(self.directory, "test.cdf")
        for kwargs in [{"return_value": None}, {"side_effect": ValueError("bad")}]:
            with mock.patch("pyrfu.pyrf.read_cdf.pycdfpp.load", **kwargs):
                with self.assertRaisesRegex(FileNotFoundError, "test.cdf"):
                    pyrf.read_cdf(path)

    def test_read_cdf_values(self):
        # Lower-case names, the epochs as stored (TT2000), size-1 dims removed
        time = np.datetime64("2023-01-01T00:00:00", "ns")
        time = time + np.arange(3) * np.timedelta64(1, "s")
        cdf = pycdfpp.CDF()
        cdf.add_variable("Epoch", time)
        # A string attribute: pycdfpp 0.9 (the lowest supported) can't store a
        # list of strings
        cdf.add_variable(
            "DENSITY", np.array([[1.0], [2.0], [3.0]]), attributes={"UNITS": "cm^-3"}
        )
        path = os.path.join(self.directory, "density.cdf")
        pycdfpp.save(cdf, path)

        result = pyrf.read_cdf(path)

        self.assertListEqual(sorted(result), ["density", "epoch"])
        self.assertEqual(result["density"].attrs["UNITS"], "cm^-3")
        np.testing.assert_array_equal(result["density"].data, [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(pycdfpp.to_datetime64(result["epoch"].data), time)

    def test_read_cdf_decode_epochs_squeeze(self):
        # decode_epochs: the times as datetime64[ns]; squeeze=False: the shape
        # as stored; the defaults (TT2000, size-1 dims removed)
        time = np.datetime64("2023-01-01T00:00:00", "ns")
        time = time + np.arange(3) * np.timedelta64(1, "s")
        cdf = pycdfpp.CDF()
        cdf.add_variable("Epoch", time)
        cdf.add_variable("DENSITY", np.array([[1.0], [2.0], [3.0]]))
        path = os.path.join(self.directory, "density.cdf")
        pycdfpp.save(cdf, path)

        result = pyrf.read_cdf(path, decode_epochs=True, squeeze=False)

        self.assertEqual(result["epoch"].dtype, np.dtype("datetime64[ns]"))
        np.testing.assert_array_equal(result["epoch"].data, time)
        np.testing.assert_array_equal(result["density"].data, [[1.0], [2.0], [3.0]])

        result = pyrf.read_cdf(path)
        self.assertNotEqual(result["epoch"].dtype.kind, "M")
        self.assertTupleEqual(result["density"].shape, (3,))


class ResampleAverageTestCase(unittest.TestCase):
    def test_resample_one_sample(self):
        # One sample: held at every reference time, or with extrapolate=False
        # at the reference time whose window holds it; no warning
        ref = generate_ts(64.0, 5)
        inp = pyrf.ts_scalar(
            ref.time.data[2:3] + np.timedelta64(2, "ms"), np.array([3.0])
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            held = pyrf.resample(inp, ref)
            alone = pyrf.resample(inp, ref, extrapolate=False)
            given = pyrf.resample(inp, ref, f_s=64.0, extrapolate=False)

        np.testing.assert_array_equal(held.data, np.full(5, 3.0))
        np.testing.assert_array_equal(alone.data, [np.nan, np.nan, 3.0, np.nan, np.nan])
        np.testing.assert_array_equal(held.time.data, ref.time.data)
        np.testing.assert_array_equal(given.data, alone.data)

    def test_resample_pchip(self):
        # Shape preserving (no overshoot of a step, unlike "cubic"), as scipy
        # PchipInterpolator; NaN samples skipped; NaN outside without
        # extrapolate
        time = generate_timeline(1.0, 8)
        step = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        inp = pyrf.ts_scalar(time, step)
        ref = pyrf.ts_scalar(time[:-1] + np.timedelta64(500, "ms"), np.zeros(7))

        result = pyrf.resample(inp, ref, method="pchip")
        expected = interpolate.PchipInterpolator(np.arange(8.0), step)(
            np.arange(7) + 0.5
        )
        np.testing.assert_allclose(result.data, expected)
        self.assertTrue(np.all((result.data >= 0) & (result.data <= 1)))
        cubic = pyrf.resample(inp, ref, method="cubic").data
        self.assertTrue(np.any((cubic < 0) | (cubic > 1)))

        with_nan = inp.copy(data=np.where(np.arange(8) == 5, np.nan, step))
        np.testing.assert_allclose(
            pyrf.resample(with_nan, ref, method="pchip").data[[0, 6]], [0.0, 1.0]
        )

        later = pyrf.ts_scalar(time + np.timedelta64(2, "s"), step)
        out = pyrf.resample(later, ref, method="pchip", extrapolate=False).data
        self.assertTrue(np.all(np.isnan(out[:2])) and np.all(np.isfinite(out[2:])))

    def test_resample_median_max(self):
        # Windows of 4 samples (8 Hz to 2 Hz): median and max of each, a NaN
        # giving NaN; averaged also when the sampling is not twice higher
        time = generate_timeline(8.0, 16)
        values = np.array([1, 2, 3, 10, 4, 4, 5, 6, 0, 0, 1, 9, 7, 7, 7, 7.0])
        values[9] = np.nan
        inp = pyrf.ts_scalar(time, values)
        ref = pyrf.ts_scalar(time[2::4] - np.timedelta64(62500, "us"), np.zeros(4))

        median = pyrf.resample(inp, ref, average="median").data
        np.testing.assert_array_equal(median[[0, 1, 3]], [2.5, 4.5, 7.0])
        self.assertTrue(np.isnan(median[2]))
        maximum = pyrf.resample(inp, ref, average="max").data
        np.testing.assert_array_equal(maximum[[0, 1, 3]], [10.0, 6.0, 7.0])
        self.assertTrue(np.isnan(maximum[2]))

        # thresh: 10 is beyond 1 std of the first window, left out
        median = pyrf.resample(inp, ref, thresh=1.0, average="median").data
        np.testing.assert_array_equal(median[0], 2.0)

        # The same sampling: averaged anyway (one sample per window)
        same = pyrf.resample(inp, inp, average="max").data
        np.testing.assert_array_equal(same, values)

        for kwargs in [{"average": "min"}, {"average": "max", "method": "linear"}]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    pyrf.resample(inp, ref, **kwargs)

    def test_resample_max_dataset(self):
        # A distribution: the max of the data, the mean of the energies
        vdf = generate_vdf(8.0, 8, [2, 2, 2])
        vdf.data.data[:] = np.arange(8.0)[:, None, None, None]
        vdf.energy.data[:] = np.arange(8.0)[:, None]
        ref = pyrf.ts_scalar(
            vdf.time.data[1::4] + np.timedelta64(62500, "us"), np.zeros(2)
        )

        result = pyrf.resample(vdf, ref, average="max")
        np.testing.assert_array_equal(result.data.data[:, 0, 0, 0], [3.0, 7.0])
        np.testing.assert_array_equal(result.energy.data[:, 0], [1.5, 5.5])


@ddt
class ResampleTestCase(unittest.TestCase):
    @data(
        (generate_ts(64.0, 100), generate_ts(640.0, 1000)),
        (generate_ts(640.0, 1000), generate_ts(64.0, 100)),
        (generate_vdf(64.0, 100, [32, 32, 16]), generate_ts(640.0, 1000)),
        (generate_ts(64.0, 100), generate_ts(640.0, 2)),
        (generate_ts(64.0, 100), generate_ts(640.0, 1)),
    )
    @unpack
    def test_resample_output(self, inp, ref):
        result = pyrf.resample(inp, ref)
        self.assertIsInstance(result, type(inp))

    T_0 = np.datetime64("2019-09-14T07:54:00", "ns")

    def test_resample_distribution_attrs(self):
        # The per-time attributes of a distribution are resampled, its per-bin
        # ones are not, as in time_clip, also with 32 times and 32 energy
        # channels; a 0-d array attribute is kept
        vdf = generate_vdf(64.0, 32, (32, 32, 16), energy01=True)
        vdf.attrs = {
            **vdf.attrs,
            "delta_energy_minus": np.ones((32, 32)),
            "delta_time_plus": np.full(32, 0.5 / 64.0),
            "delta_theta_minus": np.full(32, 5.625),
            "label": np.arange(32.0),
        }
        result = pyrf.resample(vdf, generate_ts(16.0, 8))
        self.assertEqual(len(result.time), 8)

        for key in ["energy0", "energy1", "delta_theta_minus"]:
            np.testing.assert_array_equal(result.attrs[key], vdf.attrs[key])

        self.assertEqual(result.attrs["delta_energy_minus"].shape, (8, 32))
        np.testing.assert_allclose(result.attrs["delta_time_plus"], 0.5 / 64.0)

        # Other attributes: by their length, as before
        self.assertEqual(result.attrs["label"].shape, (8,))

        vdf.attrs["scalar"] = np.array(1.0)
        result = pyrf.resample(vdf, generate_ts(16.0, 8))
        self.assertEqual(result.attrs["scalar"], 1.0)

    def test_resample_errorflags(self):
        # The quality flags (bits) are neither averaged nor interpolated: left
        # out, the other per-time attributes resampled
        vdf = generate_vdf(64.0, 32, (32, 32, 16))
        vdf.attrs["errorflags"] = np.arange(32, dtype=np.uint32) % 3
        vdf.attrs["compressionloss"] = np.zeros(32, dtype=np.uint8)

        for ref in [generate_ts(16.0, 8), generate_ts(128.0, 64)]:
            result = pyrf.resample(vdf, ref)
            self.assertNotIn("errorflags", result.attrs)
            self.assertEqual(len(result.attrs["compressionloss"]), len(ref))

    def _ts(self, t_s, data):
        times = self.T_0 + np.round(np.asarray(t_s) * 1e9).astype("timedelta64[ns]")
        return pyrf.ts_scalar(times, np.asarray(data, dtype=np.float64))

    @staticmethod
    def _matlab_average(data, centres, half, thresh=0.0):
        # irf_resamp: samples in (t - dt/2, t + dt/2], points farther than
        # thresh * std (N - 1) from the mean disregarded
        idx = np.arange(len(data))
        out = []
        for i in centres:
            window = data[(idx > i - half) & (idx <= i + half)]
            if thresh:
                keep = np.abs(window - window.mean()) <= thresh * window.std(ddof=1)
                window = window[keep]
            out.append(window.mean())
        return np.array(out)

    def test_resample_extrapolate(self):
        # extrapolate=False: NaN at the reference times outside the time range
        # of the samples, the same values inside; True (default) extrapolates
        # with the interpolant, as irf_resamp
        time = np.datetime64("2019-09-14T07:54:00", "ns") + np.arange(
            10
        ) * np.timedelta64(1, "s")
        inp = pyrf.ts_vec_xyz(time[2:8], np.tile(np.arange(6.0)[:, None], (1, 3)))
        inp.data[3, 1] = np.nan
        ref = pyrf.ts_scalar(time + np.timedelta64(500, "ms"), np.zeros(10))
        outside = np.arange(10) < 2
        outside[7:] = True

        for method in ["linear", "cubic"]:
            with self.subTest(method=method):
                extrap = pyrf.resample(inp, ref, method=method)
                result = pyrf.resample(inp, ref, method=method, extrapolate=False)
                self.assertTrue(np.all(np.isfinite(extrap.data[outside, 0])))
                self.assertTrue(np.all(np.isnan(result.data[outside])))
                np.testing.assert_array_equal(
                    result.data[~outside], extrap.data[~outside]
                )

        # The distributions (Dataset) as their data
        vdf = generate_vdf(64.0, 10, (4, 4, 2), energy01=False)
        ref = pyrf.ts_scalar(vdf.time.data - np.timedelta64(1, "s"), np.zeros(10))
        result = pyrf.resample(vdf, ref, method="linear", extrapolate=False)
        self.assertTrue(np.all(np.isnan(result.data.data[:64])))

    def test_resample_average_window(self):
        # 128 Hz ramp to 32 Hz with samples on the window edges: each sample is
        # in one window, whatever the round-off
        inp = self._ts(np.arange(1280) / 128.0, np.arange(1280.0))
        ref = self._ts(np.arange(4, 316) / 32.0, np.zeros(312))
        result = pyrf.resample(inp, ref)

        expected = self._matlab_average(np.arange(1280.0), np.arange(4, 316) * 4, 2)
        np.testing.assert_allclose(result.data, expected)

    def test_resample_average_nan(self):
        # A NaN only affects its window; windows without samples are NaN
        data = np.arange(1280.0)
        data[400] = np.nan
        inp = self._ts(np.arange(1280) / 128.0, data)
        ref = self._ts(np.arange(4, 330) / 32.0, np.zeros(326))
        result = pyrf.resample(inp, ref)

        # Window j holds samples 4 (j + 4) - 1 .. 4 (j + 4) + 2; the last
        # sample (1279) is in window 316
        self.assertTrue(np.isnan(result.data[96]))  # window of sample 400
        self.assertTrue(np.all(np.isnan(result.data[317:])))  # after the data
        self.assertEqual(int(np.isnan(result.data[:317]).sum()), 1)

    def test_resample_thresh(self):
        # Points farther than thresh * std are disregarded as in irf_resamp (32
        # samples per window)
        data = np.random.default_rng(1).standard_normal(1280)
        data[[10, 500, 501]] = [50.0, -40.0, 60.0]
        inp = self._ts(np.arange(1280) / 128.0, data)
        ref = self._ts(np.arange(1, 39) / 4.0, np.zeros(38))
        result = pyrf.resample(inp, ref, thresh=2.0)

        expected = self._matlab_average(data, np.arange(1, 39) * 32, 16, thresh=2.0)
        np.testing.assert_allclose(result.data, expected)
        self.assertLess(abs(result.data[0]), 1.0)  # the 50 outlier is removed

    def test_resample_irregular_first_interval(self):
        # The sampling frequency is not guessed from the first interval
        inp = self._ts(np.arange(1280) / 128.0, np.arange(1280.0))
        ref = self._ts(np.r_[0.0, 0.0375 + np.arange(1, 300) / 32.0], np.zeros(300))
        result = pyrf.resample(inp, ref)

        np.testing.assert_allclose(result.data[1:4], [8.5, 12.5, 16.5])

    def test_resample_float_time(self):
        # Numeric times are seconds
        inp = xr.DataArray(
            np.arange(1280.0), coords=[np.arange(1280) / 128.0], dims=["time"]
        )
        ref = xr.DataArray(
            np.zeros(312), coords=[np.arange(4, 316) / 32.0], dims=["time"]
        )
        result = pyrf.resample(inp, ref)

        expected = self._matlab_average(np.arange(1280.0), np.arange(4, 316) * 4, 2)
        np.testing.assert_allclose(result.data, expected)

        with self.assertRaises(TypeError):
            pyrf.resample(inp, self._ts(np.arange(10) / 32.0, np.zeros(10)))

        # The other way round (numeric times of ref), with any method
        for method in ["", "linear", "nearest"]:
            with self.subTest(method=method):
                with self.assertRaisesRegex(TypeError, "both have datetime64"):
                    pyrf.resample(
                        self._ts(np.arange(10) / 32.0, np.arange(10.0)),
                        ref,
                        method=method,
                    )

    def test_resample_extrapolation(self):
        # Linear extrapolation outside the time range of inp (as irf_resamp)
        inp = self._ts(np.arange(10.0), np.arange(10.0))
        ref = self._ts(np.arange(-2.0, 12.0, 0.5), np.zeros(28))
        result = pyrf.resample(inp, ref)

        np.testing.assert_allclose(result.data, np.arange(-2.0, 12.0, 0.5))

    def test_resample_methods(self):
        # The kinds of scipy interp1d ("cubic" is the not-a-knot cubic spline,
        # MATLAB "spline"); other names are refused with a clear error
        t_s = np.arange(64) / 64.0
        t_q = t_s + 0.3 / 64.0
        values = np.sin(2 * np.pi * 3 * t_s) + 0.5 * np.cos(2 * np.pi * 7 * t_s)
        inp = self._ts(t_s, values)
        ref = self._ts(t_q, np.zeros(64))
        expected = {
            "linear": np.interp(t_q[:-1], t_s, values),
            "cubic": interpolate.CubicSpline(t_s, values)(t_q[:-1]),
        }

        for method, values_q in expected.items():
            result = pyrf.resample(inp, ref, method=method)
            np.testing.assert_allclose(result.data[:-1], values_q, atol=1e-12)

        with self.assertRaisesRegex(ValueError, 'MATLAB "spline" is "cubic"'):
            pyrf.resample(inp, ref, method="spline")

        with self.assertRaisesRegex(ValueError, "method must be one of"):
            pyrf.resample(inp, ref, method="akima")

        # NaN, as MATLAB interp1 (R2024a): next to it with "linear"; skipped
        # by "cubic", each component through its finite samples, also at the
        # ends
        values_2 = np.column_stack([values, np.cos(2 * np.pi * 5 * t_s)])
        values_2[[0, 10], 0] = np.nan
        inp = pyrf.ts_vec_xyz(inp.time.data, np.column_stack([values_2, values]))

        self.assertEqual(np.isnan(pyrf.resample(inp, ref).data).sum(), 3)

        result = pyrf.resample(inp, ref, method="cubic").data
        finite = np.isfinite(values_2[:, 0])
        np.testing.assert_allclose(
            result[:, 0],
            interpolate.CubicSpline(t_s[finite], values_2[finite, 0])(t_q),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            result[:, 1],
            interpolate.CubicSpline(t_s, values_2[:, 1])(t_q),
            atol=1e-12,
        )

    def test_resample_no_coordinate(self):
        # A dimension without coordinate (dims ["time", "comp"], coords time
        # only), for the same times and for interpolation
        inp = generate_ts(64.0, 100, tensor_order=1)
        bare = xr.DataArray(
            inp.data, coords={"time": inp.time.data}, dims=["time", "c"]
        )

        for ref in [inp, generate_ts(32.0, 30)]:
            result = pyrf.resample(bare, ref)
            self.assertTupleEqual(result.dims, ("time", "c"))
            self.assertNotIn("c", result.coords)
            np.testing.assert_allclose(result.data, pyrf.resample(inp, ref).data)

    def test_resample_edges(self):
        inp = generate_ts(64.0, 100, tensor_order=1)

        # Reference times not increasing: no sampling frequency
        ref = pyrf.ts_scalar(np.full(3, inp.time.data[0]), np.zeros(3))
        with self.assertRaisesRegex(RuntimeError, "sampling frequency"):
            pyrf.resample(inp, ref)

        # Times neither datetime64 nor numbers
        odd = inp.assign_coords(time=inp.time.data.astype(str))
        with self.assertRaisesRegex(TypeError, "datetime64 or numeric"):
            pyrf.resample(odd, odd)

        # A window as the sampling period of ref, and a window without samples
        # with thresh (NaN)
        ref = generate_ts(4.0, 10)
        sparse = inp.isel(time=np.r_[0:20, 60:100])
        result = pyrf.resample(sparse, ref, window=0.25, thresh=2)
        np.testing.assert_allclose(
            result.data, pyrf.resample(sparse, ref, f_s=4.0, thresh=2).data
        )
        self.assertTrue(np.all(np.isnan(result.data[2])))

        # Cubic interpolation of a component without finite value: NaN
        data = inp.data.copy()
        data[:, 1] = np.nan
        data[5, 0] = np.nan
        result = pyrf.resample(inp.copy(data=data), generate_ts(128.0, 50), "cubic")
        self.assertTrue(np.all(np.isnan(result.data[:, 1])))
        self.assertTrue(np.all(np.isfinite(result.data[:, [0, 2]])))

    def test_resample_input_type(self):
        # An array raises TypeError
        with self.assertRaises(TypeError):
            pyrf.resample(np.ones(10), generate_ts(64.0, 10))


@ddt
class PoyntingFluxTestCase(unittest.TestCase):
    @data(
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
        ),
        (
            generate_ts(128.0, 200, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(128.0, 200, tensor_order=1),
        ),
    )
    @unpack
    def test_poynting_flux_output(self, e_xyz, b_xyz):
        result = pyrf.poynting_flux(e_xyz, b_xyz, None)
        self.assertIsInstance(result[0], xr.DataArray)
        self.assertIsInstance(result[1], xr.DataArray)

        result = pyrf.poynting_flux(
            e_xyz, b_xyz, generate_ts(64.0, 100, tensor_order=1)
        )
        self.assertIsInstance(result[0], xr.DataArray)
        self.assertIsInstance(result[1], xr.DataArray)
        self.assertIsInstance(result[2], xr.DataArray)

    # S for E = 1 mV/m and B = 1 nT (E perpendicular to B), in mW/m^2
    S_UNIT = 1e-9 / (4 * np.pi * 1e-7)

    @staticmethod
    def _fields(n_pts=100, f_s=10.0):
        # Constant E = (0, 0, 1) mV/m and B = (1, 1, 0) nT: S = (-1, 1, 0) S_UNIT
        times = pyrf.unix2datetime64(np.arange(n_pts) / f_s)
        e_xyz = pyrf.ts_vec_xyz(times, np.tile([0.0, 0.0, 1.0], (n_pts, 1)))
        b_xyz = pyrf.ts_vec_xyz(times, np.tile([1.0, 1.0, 0.0], (n_pts, 1)))
        return e_xyz, b_xyz

    def test_poynting_flux_integral(self):
        # Integral of each component:
        # S * (k + 1) / f_s after k + 1 samples
        e_xyz, b_xyz = self._fields()
        s_xyz, int_s = pyrf.poynting_flux(e_xyz, b_xyz)

        np.testing.assert_allclose(
            s_xyz.data, np.tile([-1, 1, 0], (100, 1)) * self.S_UNIT
        )
        self.assertTupleEqual(int_s.dims, ("time", "comp"))
        np.testing.assert_array_equal(int_s.time.data, e_xyz.time.data)
        expected = np.arange(1, 101)[:, None] / 10.0 * np.array([-1, 1, 0])
        np.testing.assert_allclose(int_s.data, expected * self.S_UNIT, atol=1e-15)
        self.assertEqual(int_s.attrs["UNITS"], "mW s/m^2")

    def test_poynting_flux_nan(self):
        # NaNs count as zero in the integrals only; the returned S and S_z keep
        # them, and the valid components of S at that time
        e_xyz, b_xyz = self._fields()
        e_xyz.data[10, 0] = np.nan  # S = (-1, nan, nan)
        b_hat = pyrf.ts_vec_xyz(e_xyz.time.data, np.tile([-1.0, 1.0, 0.0], (100, 1)))

        s_xyz, int_s = pyrf.poynting_flux(e_xyz, b_xyz)
        np.testing.assert_allclose(s_xyz.data[10], [-self.S_UNIT, np.nan, np.nan])
        np.testing.assert_allclose(
            int_s.data[-1], np.array([-10.0, 9.9, 0.0]) * self.S_UNIT, atol=1e-15
        )

        s_xyz, s_z, int_s_z = pyrf.poynting_flux(e_xyz, b_xyz, b_hat)
        self.assertTrue(np.isnan(s_z.data[10]))
        np.testing.assert_allclose(s_z.data[11], np.sqrt(2) * self.S_UNIT)
        self.assertAlmostEqual(
            float(int_s_z.data[-1]) / (np.sqrt(2) * self.S_UNIT), 9.9, places=10
        )

    def test_poynting_flux_same_length_shifted(self):
        # Same number of samples but times shifted by half a sample: B is
        # resampled to the times of E. With Bx = 1 + t, Sy = (1 + t) S_UNIT at
        # the times t of E (the samples of B are 50 ms later).
        n_pts = 100
        f_s = 10.0
        t_e = np.arange(n_pts) / f_s
        t_b = t_e + 0.05
        e_xyz = pyrf.ts_vec_xyz(
            pyrf.unix2datetime64(t_e), np.tile([0.0, 0.0, 1.0], (n_pts, 1))
        )
        b_data = np.stack([1 + t_b, np.ones(n_pts), np.zeros(n_pts)], axis=1)
        b_xyz = pyrf.ts_vec_xyz(pyrf.unix2datetime64(t_b), b_data)

        s_xyz, _ = pyrf.poynting_flux(e_xyz, b_xyz)

        t_s = (s_xyz.time.data - e_xyz.time.data[0]) / np.timedelta64(1, "s")
        self.assertTrue(np.all(np.isin(s_xyz.time.data, e_xyz.time.data)))
        np.testing.assert_allclose(s_xyz.data[:, 1], (1 + t_s) * self.S_UNIT)


class PsdTestCase(unittest.TestCase):
    F_S = 64.0

    def _sines(self, amplitudes, freqs, n_pts=8192):
        # Sum of sines, one column per component (bin-centred frequencies)
        t = np.arange(n_pts) / self.F_S
        data = np.stack(
            [a * np.sin(2 * np.pi * f * t) for a, f in zip(amplitudes, freqs)],
            axis=1,
        )
        return generate_timeline(self.F_S, n_pts), data

    def test_psd_scalar(self):
        # Peak at the sine frequency, and Parseval: int PSD df = variance
        time, data = self._sines([2.0], [5.0])
        result = pyrf.psd(pyrf.ts_scalar(time, data[:, 0]))

        self.assertTupleEqual(result.dims, ("f",))
        self.assertAlmostEqual(float(result.f[np.argmax(result.data)]), 5.0)
        power = np.sum(result.data) * float(result.f[1] - result.f[0])
        self.assertAlmostEqual(power, 2.0**2 / 2, delta=0.02)

    def test_psd_vector(self):
        # One spectrum per component
        amplitudes = [1.0, 2.0, 3.0]
        freqs = [2.5, 5.0, 10.0]
        time, data = self._sines(amplitudes, freqs)
        result = pyrf.psd(pyrf.ts_vec_xyz(time, data))

        self.assertTupleEqual(result.dims, ("f", "comp"))
        self.assertListEqual(list(result.comp.data), ["x", "y", "z"])
        d_f = float(result.f[1] - result.f[0])
        for i, (amplitude, freq) in enumerate(zip(amplitudes, freqs)):
            spectrum = result.data[:, i]
            self.assertAlmostEqual(float(result.f[np.argmax(spectrum)]), freq)
            self.assertAlmostEqual(
                np.sum(spectrum) * d_f, amplitude**2 / 2, delta=0.02 * amplitude**2
            )

    def test_psd_confidence_coverage(self):
        # White noise (variance 1, true density 2 / f_s): the 90 % interval
        # contains the true density 90 % of the time with the equivalent
        # degrees of freedom of the overlapping segments (Welch 1967; 2K
        # without the overlap would give 88 %)
        time = generate_timeline(self.F_S, 4096)
        rng = np.random.default_rng(0)
        inside = []

        for _ in range(200):
            noise = pyrf.ts_scalar(time, rng.normal(size=4096))
            _, result = pyrf.psd(noise, confidence=0.9)
            lower, upper = result.data[1:-1, 0], result.data[1:-1, 1]
            inside.append(np.mean((lower <= 2 / self.F_S) & (2 / self.F_S <= upper)))

        self.assertAlmostEqual(np.mean(inside), 0.9, delta=0.005)

    def test_psd_confidence_values(self):
        # The equivalent degrees of freedom of the Hamming segments half
        # overlapping (K = 31), halved at f = 0 and at the Nyquist frequency;
        # the bounds in the units of the spectrum, around it; one interval per
        # component
        time, data = self._sines([1.0, 2.0, 3.0], [2.5, 5.0, 10.0], n_pts=4096)
        inp = pyrf.ts_vec_xyz(time, data, {"UNITS": "nT"})
        result, conf = pyrf.psd(inp, confidence=0.95)

        window = signal.get_window("hamming", 256)
        rho = np.sum(window[:128] * window[128:]) ** 2 / np.sum(window**2) ** 2
        edf = 62 / (1 + 2 * (30 / 31) * rho)
        self.assertAlmostEqual(conf.attrs["edf"], edf, places=12)
        self.assertAlmostEqual(conf.attrs["confidence"], 0.95)

        ratio = conf.data[:, 0, 1] / conf.data[:, 0, 0]
        for i_f, nu in [(0, edf / 2), (64, edf), (128, edf / 2)]:
            expected = stats.chi2.ppf(0.975, nu) / stats.chi2.ppf(0.025, nu)
            self.assertAlmostEqual(ratio[i_f] / expected, 1.0, places=12)

        self.assertTupleEqual(conf.dims, ("f", "comp", "bound"))
        self.assertListEqual(list(conf.bound.data), ["lower", "upper"])
        self.assertEqual(conf.attrs["UNITS"], "nT^2/Hz")
        self.assertTrue(np.all(conf.data[..., 0] <= result.data))
        self.assertTrue(np.all(result.data <= conf.data[..., 1]))

        # An odd n_fft: the last frequency below Nyquist, not halved
        _, conf = pyrf.psd(inp[:, 0], n_fft=257, confidence=0.95)
        expected = stats.chi2.ppf(0.975, edf) / stats.chi2.ppf(0.025, edf)
        self.assertAlmostEqual(
            float(conf[-1, 1] / conf[-1, 0]) / expected, 1.0, places=12
        )

        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            pyrf.psd(inp, confidence=1.5)

    def test_psd_confidence_short(self):
        # An input shorter than a segment (100 or 200 < 256 samples, also
        # below the 128-sample overlap): a single periodogram of the whole
        # input, without warning, whose interval has 2 degrees of freedom (1
        # at f = 0 and at the Nyquist frequency)
        for n_pts in [100, 200]:
            with self.subTest(n_pts=n_pts):
                time, data = self._sines([1.0], [5.0], n_pts=n_pts)
                inp = pyrf.ts_scalar(time, data[:, 0])

                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    result, conf = pyrf.psd(inp, confidence=0.9)

                _, expected = signal.periodogram(
                    data[:, 0], self.F_S, window="hamming", nfft=256
                )
                np.testing.assert_allclose(result.data, expected, rtol=1e-12)

                self.assertEqual(conf.attrs["edf"], 2.0)
                self.assertTrue(np.all(np.isfinite(conf.data)))
                ratio = conf.data[:, 1] / conf.data[:, 0]
                for i_f, nu in [(0, 1.0), (64, 2.0), (128, 1.0)]:
                    width = stats.chi2.ppf(0.95, nu) / stats.chi2.ppf(0.05, nu)
                    self.assertAlmostEqual(ratio[i_f] / width, 1.0, places=12)

    def test_psd_tensor_and_options(self):
        time, data = self._sines([1.0] * 9, [5.0] * 9, n_pts=2048)
        result = pyrf.psd(pyrf.ts_tensor_xyz(time, data.reshape(-1, 3, 3)))
        self.assertEqual(result.shape[1:], (3, 3))

        # n_overlap=None: 256-point segments
        result = pyrf.psd(pyrf.ts_scalar(time, data[:, 0]), n_overlap=None)
        self.assertEqual(len(result.f), 129)

    def test_psd_short_n_fft(self):
        # n_fft shorter than the segments: set to their length
        time, data = self._sines([1.0], [4.0])
        inp = pyrf.ts_scalar(time, data[:, 0])

        with self.assertLogs("pyrfu.pyrf.psd", "WARNING"):
            result = pyrf.psd(inp, n_fft=64)

        xr.testing.assert_identical(result, pyrf.psd(inp, n_fft=256))

    def test_wave_fft_f_s(self):
        inp = generate_ts(64.0, 1024)
        result = pyrf.wave_fft(inp, "hann", 0.5, 1.0, f_s=64.0)
        reference = pyrf.wave_fft(inp, "hann", 0.5, 1.0)

        for value, ref in zip(result, reference):
            np.testing.assert_allclose(value, ref, rtol=1e-6, atol=1e-7)

        # Its former name f_sampling, deprecated since 2.6.0: the same result
        with self.assertWarnsRegex(
            FutureWarning,
            r"^argument 'f_sampling' of wave_fft is deprecated since pyrfu 2\.6\.0 "
            r"and will be removed in pyrfu 3\.0\.0; use 'f_s' instead\.$",
        ) as context:
            old = pyrf.wave_fft(inp, "hann", 0.5, 1.0, f_sampling=64.0)

        self.assertEqual(context.filename, __file__)
        for value, ref in zip(old, result):
            np.testing.assert_array_equal(value, ref)

        with self.assertWarns(FutureWarning):
            with self.assertRaisesRegex(TypeError, "give 'f_s' only"):
                pyrf.wave_fft(inp, "hann", 0.5, 1.0, f_s=64.0, f_sampling=64.0)

    def test_wave_fft_no_detrend(self):
        # Each frame transformed as it is, as irf_wavefft: the FFT of the
        # windowed samples, scaled by sqrt(1 / (fs sum(w^2))); the mean of each
        # frame is kept (the offset in the lowest bins)
        time = generate_timeline(64.0, 256)
        x = 3.0 + np.sin(2 * np.pi * 5.0 * np.arange(256) / 64.0)
        window = np.hamming(64)
        _, _, spec = pyrf.wave_fft(pyrf.ts_scalar(time, x), window, 0.5, 1.0)

        scale = np.sqrt(1.0 / (64.0 * np.sum(window**2)))
        frames = [x[i : i + 64] * window for i in range(0, 256 - 64 + 1, 32)]
        expected = np.fft.rfft(frames, axis=1).T * scale
        np.testing.assert_allclose(spec, expected, rtol=1e-12, atol=1e-12)

    def test_wave_fft_unscaled(self):
        # scaled=False: irf_wavefft's convention, the raw FFT of the frames with
        # the symmetric window, rows 1:round(n / 2) and times round(n / 2)
        # samples after the frame start; even and odd frame lengths
        x = 3.0 + np.sin(2 * np.pi * 5.0 * np.arange(256) / 64.0)
        inp = pyrf.ts_scalar(generate_timeline(64.0, 256), x)

        for n_seg, n_step in [(64, 32), (63, 21)]:
            freqs, times, spec = pyrf.wave_fft(
                inp, "hamming", (n_seg - n_step) / 64.0, n_seg / 64.0, scaled=False
            )

            n_rows = int(np.floor(n_seg / 2 + 0.5))
            frames = [
                x[i : i + n_seg] * np.hamming(n_seg)
                for i in range(0, 256 - n_seg + 1, n_step)
            ]
            expected = np.fft.fft(frames, axis=1).T[:n_rows]
            np.testing.assert_allclose(spec, expected, rtol=1e-12, atol=1e-11)
            np.testing.assert_allclose(freqs, np.arange(n_rows) / n_seg * 64.0)
            np.testing.assert_allclose(
                times, (n_rows + n_step * np.arange(len(frames))) / 64.0
            )

        # A window given as an array is used as it is (here the symmetric one)
        result = pyrf.wave_fft(inp, np.hamming(64), 0.5, 1.0, scaled=False)
        expected = pyrf.wave_fft(inp, "hamming", 0.5, 1.0, scaled=False)
        for value, ref in zip(result, expected):
            np.testing.assert_allclose(value, ref, rtol=1e-12, atol=1e-12)


def _pads(values, theta):
    # The same pitch-angle distribution (time, energy, pitch angle) as a
    # Dataset (get_pitch_angle_dist) and as a DataArray with theta (eis_pad)
    n_t, n_e, _ = values.shape
    time = generate_timeline(1.0, n_t)
    dataset = xr.Dataset(
        {
            "data": (["time", "idx0", "idx1"], values, {"UNITS": "s^3/cm^6"}),
            "energy": (["time", "idx0"], np.tile(np.arange(1.0, n_e + 1), (n_t, 1))),
            "theta": (["time", "idx1"], np.tile(theta, (n_t, 1))),
            "time": time,
            "idx0": np.arange(n_e),
            "idx1": np.arange(len(theta)),
        },
        attrs={"species": "electrons"},
    )
    data_array = xr.DataArray(
        np.transpose(values, (0, 2, 1)),
        coords=[time, theta, np.arange(1.0, n_e + 1)],
        dims=["time", "theta", "energy"],
        attrs={"UNITS": "cm^-2 s^-1 sr^-1 keV^-1"},
    )
    return dataset, data_array


class PitchAngleAverageTestCase(unittest.TestCase):
    def test_pitch_angle_average(self):
        # Solid-angle weights 2 pi (cos a- - cos a+); the NaN bins left out
        # with their weights, a time without data NaN; bounds included
        theta = 7.5 + 15.0 * np.arange(12)
        values = np.tile(np.arange(1.0, 13.0), (3, 2, 1))
        values[1, 0, 1] = np.nan
        values[2] = np.nan
        dataset, data_array = _pads(values, theta)
        edges = np.deg2rad(np.arange(0.0, 181.0, 15.0))
        solid = np.cos(edges[:-1]) - np.cos(edges[1:])

        expected = np.sum(np.arange(1.0, 13.0) * solid) / np.sum(solid)
        expected_nan = np.sum(np.delete(np.arange(1.0, 13.0) * solid, 1))
        expected_nan /= np.sum(np.delete(solid, 1))
        expected_par = (1 * solid[0] + 2 * solid[1]) / (solid[0] + solid[1])

        result = pyrf.pitch_angle_average(data_array)
        self.assertTupleEqual(result.dims, ("time", "energy"))
        np.testing.assert_allclose(result.data[0], expected)
        np.testing.assert_allclose(result.data[1], [expected_nan, expected])
        self.assertTrue(np.all(np.isnan(result.data[2])))
        self.assertEqual(result.attrs["UNITS"], "cm^-2 s^-1 sr^-1 keV^-1")

        result = pyrf.pitch_angle_average(dataset, [7.5, 22.5])
        self.assertTupleEqual(result.data.shape, (3, 2, 1))
        np.testing.assert_allclose(result.data.data[0, :, 0], expected_par)
        np.testing.assert_allclose(result.theta.data[:, 0], 15.0)
        np.testing.assert_array_equal(result.attrs["delta_pitchangle_plus"], 15.0)
        self.assertEqual(result.data.attrs["UNITS"], "s^3/cm^6")

        # Bins of the attributes: one bin of 0 to 90 degrees and one of 90 to
        # 180 degrees, equal solid angles
        dataset, _ = _pads(values[:, :, :2], np.array([45.0, 135.0]))
        dataset.attrs["delta_pitchangle_minus"] = np.array([45.0, 45.0])
        dataset.attrs["delta_pitchangle_plus"] = np.array([45.0, 45.0])
        result = pyrf.pitch_angle_average(dataset)
        np.testing.assert_allclose(result.data.data[0, :, 0], 1.5)

    def test_pitch_angle_average_errors(self):
        theta = 7.5 + 15.0 * np.arange(12)
        dataset, data_array = _pads(np.ones((2, 2, 12)), theta)

        with self.assertRaises(TypeError):
            pyrf.pitch_angle_average(dataset.data.data)

        for pad, angles in [
            (data_array.rename(theta="pitch"), None),
            (dataset, [0.0, 5.0]),
            (dataset, [0.0, 90.0, 180.0]),
            (dataset.isel(idx1=[0]), None),
        ]:
            with self.subTest(angles=angles):
                with self.assertRaises(ValueError):
                    pyrf.pitch_angle_average(pad, angles)


class PresAnisTestCase(unittest.TestCase):
    def test_pres_anis_output(self):
        result = pyrf.pres_anis(
            generate_ts(64.0, 100, tensor_order=2),
            generate_ts(64.0, 100, tensor_order=1),
        )
        self.assertIsInstance(result, xr.DataArray)

    def test_pres_anis_frames(self):
        # The pressure in field-aligned coordinates ("FAC" of rotate_tensor):
        # a tensor labelled GSE refused, as walen with it
        p_fac = generate_ts(64.0, 100, tensor_order=2)
        b_xyz = generate_ts(64.0, 100, tensor_order=1)
        p_fac.attrs["COORDINATE_SYSTEM"] = "FAC"
        pyrf.pres_anis(p_fac, b_xyz)

        p_fac.attrs["COORDINATE_SYSTEM"] = "GSE"
        with self.assertRaisesRegex(ValueError, "fac coordinates, not GSE"):
            pyrf.pres_anis(p_fac, b_xyz)


class PviTestCase(unittest.TestCase):
    def test_pvi_scalar(self):
        # Increments 1, 2, 3, 4 and <|dx|^2> = 7.5
        time = generate_timeline(1.0, 5)
        inp = pyrf.ts_scalar(time, np.array([0.0, 1.0, 3.0, 6.0, 10.0]))
        result = pyrf.pvi(inp, 1)
        np.testing.assert_allclose(result.data, np.arange(1, 5) / np.sqrt(7.5))
        np.testing.assert_array_equal(result.time.data, time[:4])

    def test_pvi_vector(self):
        # Constant increments give PVI = 1, labelled at the first sample
        time = generate_timeline(1.0, 6)
        steps = np.arange(6.0)
        inp = pyrf.ts_vec_xyz(
            time, np.column_stack([steps, 2 * steps, 0 * steps]), {"UNITS": "nT"}
        )
        result = pyrf.pvi(inp, 2)
        np.testing.assert_allclose(result.data, np.ones(4))
        np.testing.assert_array_equal(result.time.data, time[:4])
        self.assertEqual(result.attrs["UNITS"], "")
        self.assertEqual(result.attrs["TENSOR_ORDER"], 0)
        self.assertEqual(inp.attrs["UNITS"], "nT")

    def test_pvi_nan(self):
        # Increments 1, 2, NaN, NaN, 5 and <|dx|^2> = 10 over the valid ones
        time = generate_timeline(1.0, 6)
        inp = pyrf.ts_scalar(time, np.array([0.0, 1.0, 3.0, np.nan, 10.0, 15.0]))
        result = pyrf.pvi(inp, 1)
        expected = np.array([1.0, 2.0, np.nan, np.nan, 5.0]) / np.sqrt(10.0)
        np.testing.assert_allclose(result.data, expected)

    def test_pvi_scale(self):
        inp = pyrf.ts_scalar(generate_timeline(1.0, 5), np.arange(5.0))
        for scale in [0, -1, 1.5]:
            with self.assertRaises(ValueError):
                pyrf.pvi(inp, scale)


class Pvi4scTestCase(unittest.TestCase):
    @staticmethod
    def _fields(directions, n_pts=200):
        # Fields of fixed directions and a common varying magnitude
        rng = np.random.default_rng(0)
        time = generate_timeline(1.0, n_pts)
        scale = 10.0 + rng.random(n_pts)
        return [
            pyrf.ts_vec_xyz(time, scale[:, np.newaxis] * np.array(d, dtype=float))
            for d in directions
        ]

    def test_pvi_4sc_shear_angles(self):
        # Pairs 12, 13, 14, 23, 24, 34, in radians
        b_mms = self._fields([[1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]])
        _, theta = pyrf.pvi_4sc(b_mms)
        expected = [np.pi / 2, np.pi / 4, 0.0, np.pi / 4, np.pi / 2, np.pi / 4]

        for theta_ij, value in zip(theta, expected):
            np.testing.assert_allclose(theta_ij.data, value, atol=1e-7)

    def test_pvi_4sc_parallel_fields(self):
        # Cosines just above 1 by rounding give 0, not NaN
        rng = np.random.default_rng(1)
        time = generate_timeline(1.0, 600)
        b_data = rng.normal(size=(600, 3)) * [3, 5, 7] + [10, -20, 30]
        b_mms = [pyrf.ts_vec_xyz(time, b_data.copy()) for _ in range(4)]
        _, theta = pyrf.pvi_4sc(b_mms)

        for theta_ij in theta:
            self.assertFalse(np.isnan(theta_ij.data).any())
            np.testing.assert_allclose(theta_ij.data, 0.0, atol=1e-7)

    def test_pvi_4sc_constant_increment(self):
        # A constant increment is its own mean: PVI = 1
        b_mms = self._fields([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1]])
        b_mms = [
            b_xyz.copy(data=np.ones((200, 3)) * k) for k, b_xyz in enumerate(b_mms)
        ]
        pvi, _ = pyrf.pvi_4sc(b_mms)

        for pvi_ij in pvi:
            np.testing.assert_allclose(pvi_ij.data, 1.0)


@ddt
class ShockNormalTestCase(unittest.TestCase):
    def test_shock_normal_lists(self):
        # Lists as arrays; the caller's dict is unchanged
        spec = {
            "b_u": [5.0, 3.0, -2.0],
            "b_d": [12.0, 15.0, -8.0],
            "v_u": [-450.0, 20.0, 10.0],
            "v_d": [-180.0, 40.0, 25.0],
            "n_u": 5.0,
            "n_d": 18.0,
        }
        spec_arrays = {k: np.array(v) for k, v in spec.items()}
        keys = list(spec)

        result = pyrf.shock_normal(spec)
        expected = pyrf.shock_normal(spec_arrays)

        self.assertListEqual(list(spec), keys)
        self.assertListEqual(list(spec_arrays), keys)
        for method in ["mc", "vc", "mx_1", "mx_2", "mx_3"]:
            np.testing.assert_array_equal(result["n"][method], expected["n"][method])
            self.assertAlmostEqual(np.linalg.norm(result["n"][method]), 1.0)

    def test_shock_normal_parallel(self):
        # Parallel upstream and downstream fields and velocities have a shear
        # angle of 0, not NaN (the cosine rounds to 1 + 2e-16)
        spec = {
            "b_u": np.array([5.0, 3.0, -2.0]),
            "b_d": np.array([10.0, 6.0, -4.0]),
            "v_u": np.array([-450.0, 20.0, 10.0]),
            "v_d": np.array([-900.0, 40.0, 20.0]),
            "n_u": 5.0,
            "n_d": 18.0,
        }

        with warnings.catch_warnings():
            # The coplanarity normals of parallel fields are undefined
            warnings.simplefilter("ignore", RuntimeWarning)
            result = pyrf.shock_normal(spec)

        self.assertEqual(result["info"]["msh"], 0.0)
        self.assertEqual(result["info"]["vsh"], 0.0)

    def test_shock_normal_units(self):
        # The position in km (Earth radii from km)
        spec = {
            "b_u": np.array([5.0, 3.0, -2.0]),
            "b_d": np.array([12.0, 15.0, -8.0]),
            "v_u": np.array([-450.0, 20.0, 10.0]),
            "v_d": np.array([-180.0, 40.0, 25.0]),
            "n_u": 5.0,
            "n_d": 18.0,
            "r_xyz": pyrf.ts_vec_xyz(
                generate_timeline(1.0, 2),
                np.tile(np.array([12.0, 3.0, 1.0]) * 6.371e6, (2, 1)),
                {"UNITS": "m"},
            ),
        }

        with self.assertWarnsRegex(UserWarning, "r_xyz is assumed in km"):
            pyrf.shock_normal(spec)

    def test_shock_normal_models_read_once(self):
        # shock_models_parameters.json is read once, and the Slavin-Holzer
        # alpha of each call (from v_u) doesn't change the cache
        module = sys.modules["pyrfu.pyrf.shock_normal"]
        module._shock_models_parameters.cache_clear()
        spec = {
            "b_u": np.array([5.0, 3.0, -2.0]),
            "b_d": np.array([12.0, 15.0, -8.0]),
            "v_u": np.array([-450.0, 20.0, 10.0]),
            "v_d": np.array([-180.0, 40.0, 25.0]),
            "n_u": 5.0,
            "n_d": 18.0,
            "r_xyz": np.array([12.0, 3.0, 1.0]) * 6371.0,
        }

        with mock.patch.object(module.json, "load", wraps=module.json.load) as load:
            alphas = []
            for v_y in [20.0, -60.0]:
                spec["v_u"] = np.array([-450.0, v_y, 10.0])
                info = pyrf.shock_normal(spec)["info"]
                alphas.append(info["alpha"]["slavin_holzer"])

        self.assertEqual(load.call_count, 1)
        np.testing.assert_allclose(
            alphas, -np.rad2deg(np.arctan(np.array([20.0, -60.0]) / -450.0))
        )
        self.assertNotIn(
            module._shock_models_parameters()["slavin_holzer"]["alpha"], alphas
        )

    def test_shock_normal_input(self):
        # TypeError for a list and for a scalar r_xyz
        with self.assertRaisesRegex(TypeError, "dictionary"):
            pyrf.shock_normal([])

        with self.assertRaises(TypeError):
            pyrf.shock_normal(
                {
                    "b_u": np.random.random(3),
                    "b_d": np.random.random(3),
                    "v_u": np.random.random(3),
                    "v_d": np.random.random(3),
                    "n_u": random.random(),
                    "n_d": random.random(),
                    "r_xyz": random.random(),
                }
            )

    @data(
        {
            "b_u": np.random.random(3),
            "b_d": np.random.random(3),
            "v_u": np.random.random(3),
            "v_d": np.random.random(3),
            "n_u": random.random(),
            "n_d": random.random(),
        },
        {
            "b_u": np.random.random((2, 3)),
            "b_d": np.random.random((2, 3)),
            "v_u": np.random.random((2, 3)),
            "v_d": np.random.random((2, 3)),
            "n_u": np.random.random((2, 1)),
            "n_d": np.random.random((2, 1)),
        },
        {
            "b_u": np.random.random(3),
            "b_d": np.random.random(3),
            "v_u": np.random.random(3),
            "v_d": np.random.random(3),
            "n_u": random.random(),
            "n_d": random.random(),
            "r_xyz": np.random.random(3),
        },
        {
            "b_u": np.random.random(3),
            "b_d": np.random.random(3),
            "v_u": np.random.random(3),
            "v_d": np.random.random(3),
            "n_u": random.random(),
            "n_d": random.random(),
            "r_xyz": generate_ts(64.0, 100, tensor_order=1),
        },
        {
            "b_u": np.random.random(3),
            "b_d": np.random.random(3),
            "v_u": np.random.random(3),
            "v_d": np.random.random(3),
            "n_u": random.random(),
            "n_d": random.random(),
            "r_xyz": generate_ts(64.0, 100, tensor_order=1),
            "d2u": random.choice([-1, 1]),
            "dt_f": random.random(),
            "f_cp": random.random(),
        },
    )
    def test_shock_normal_ouput(self, value):
        result = pyrf.shock_normal(value)
        self.assertIsInstance(result, dict)
        self.assertIsInstance(result["v_sh"], dict)

    def test_shock_normal_model_on_bow_shock(self):
        # Spacecraft at the nose of the Farris et al. (1991) bow shock model
        # (eps = 0.81, L = 24.8 R_E, aberration 3.8 deg): sigma = 1 and the
        # model normal is the aberrated x axis
        eps = 0.81
        l_bs = 24.8
        alpha = np.deg2rad(3.8)
        rot = np.array(
            [
                [np.cos(alpha), -np.sin(alpha), 0.0],
                [np.sin(alpha), np.cos(alpha), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        r_xyz = rot.T @ np.array([l_bs / (1 + eps), 0.0, 0.0]) * R_E
        spec = {
            "b_u": np.array([2.0, 3.0, 1.0]),
            "b_d": np.array([4.0, 12.0, 3.0]),
            "v_u": np.array([-400.0, 10.0, 0.0]),
            "v_d": np.array([-100.0, 5.0, 0.0]),
            "n_u": 5.0,
            "n_d": 15.0,
            "r_xyz": list(r_xyz),
        }
        result = pyrf.shock_normal(spec)

        self.assertAlmostEqual(result["info"]["sig"]["farris"], 1.0, delta=1e-3)
        n_expected = rot.T @ np.array([1.0, 0.0, 0.0])
        self.assertAlmostEqual(
            abs(float(np.dot(result["n"]["farris"], n_expected))), 1.0, delta=1e-4
        )

    def test_shock_normal_leq90(self):
        # 120 deg folds to 60 deg (not 90 - 120 = -30 deg)
        n_vec = {"x": np.array([1.0, 0.0, 0.0])}
        b_u = np.array([np.cos(np.deg2rad(120.0)), np.sin(np.deg2rad(120.0)), 0.0])
        self.assertAlmostEqual(_shock_angle({"b_u": b_u}, n_vec, "b", True)["x"], 60.0)
        self.assertAlmostEqual(
            _shock_angle({"b_u": b_u}, n_vec, "b", False)["x"], 120.0
        )

    @staticmethod
    def _series(n_u=20, n_d=30, seed=1):
        # Noisy up- and downstream samples around the irfu-matlab example
        rng = np.random.default_rng(seed)
        return {
            "b_u": [0.1, -0.02, 3] + 0.05 * rng.standard_normal((n_u, 3)),
            "b_d": [1, 0.05, 9] + 0.2 * rng.standard_normal((n_d, 3)),
            "v_u": [-300, 5, -2] + 5 * rng.standard_normal((n_u, 3)),
            "v_d": [-100, 5, -2] + 10 * rng.standard_normal((n_d, 3)),
            "n_u": 5 + 0.1 * rng.standard_normal(n_u),
            "n_d": 15 + 0.5 * rng.standard_normal(n_d),
        }

    def test_shock_normal_time_series_draws(self):
        # Each draw is the single-value calculation at the interpolated up-
        # and downstream points, also with unequal sides
        spec = {**self._series(), "n": 7, "random_state": 3}
        out = pyrf.shock_normal(spec)

        rng = np.random.default_rng(3)
        position = {side: rng.random(7) for side in ["u", "d"]}

        for i in [0, 6]:
            single = {}

            for side in ["u", "d"]:
                grid = np.linspace(0, 1, len(spec[f"b_{side}"]))

                for q in ["b", "v", "n"]:
                    values = np.asarray(spec[f"{q}_{side}"])
                    single[f"{q}_{side}"] = interpolate.interp1d(grid, values, axis=0)(
                        position[side][i]
                    )

            expected = pyrf.shock_normal(single)

            for k in expected["n"]:
                np.testing.assert_allclose(out["n"][k][i], expected["n"][k])
                self.assertAlmostEqual(out["theta_bn"][k][i], expected["theta_bn"][k])
                self.assertAlmostEqual(
                    out["v_sh"]["mf"][k][i], expected["v_sh"]["mf"][k]
                )

            self.assertAlmostEqual(out["info"]["msh"][i], expected["info"]["msh"])

    def test_shock_normal_time_series_shapes(self):
        # Every field stacked over the draws, default 100 draws as documented;
        # one side may be a single value
        out = pyrf.shock_normal({**self._series(), "random_state": 0})
        self.assertEqual(out["n"]["mc"].shape, (100, 3))
        self.assertEqual(out["theta_bn"]["mc"].shape, (100,))
        self.assertEqual(out["v_sh"]["sb"]["vc"].shape, (100,))
        self.assertEqual(out["info"]["cmat"].shape, (100, 5, 5))

        spec = {**self._series(), "n": 4}
        spec.update(b_u=[0.1, -0.02, 3], v_u=[-300, 5, -2], n_u=5)
        out = pyrf.shock_normal(spec)
        self.assertEqual(out["n"]["vc"].shape, (4, 3))

    def test_shock_normal_time_series_models_once(self):
        # The five models with fixed parameters fitted once for all the
        # draws, Slavin-Holzer (rotated by the upstream velocity) for each
        # draw; each draw as its single-value calculation, and the shared
        # normals not turned in place
        module = sys.modules["pyrfu.pyrf.shock_normal"]
        spec = {**self._series(), "n": 6, "random_state": 4}
        spec["r_xyz"] = np.array([13.5, 5.0, 1.0]) * 6371.0

        with mock.patch.object(
            module, "_shock_model", wraps=module._shock_model
        ) as shock_model:
            out = pyrf.shock_normal(spec)

        self.assertEqual(shock_model.call_count, 5 + 6)

        rng = np.random.default_rng(4)
        position = {side: rng.random(6) for side in ["u", "d"]}
        for i in range(6):
            single = {"r_xyz": spec["r_xyz"]}

            for side in ["u", "d"]:
                grid = np.linspace(0, 1, len(spec[f"b_{side}"]))

                for q in ["b", "v", "n"]:
                    values = np.asarray(spec[f"{q}_{side}"])
                    single[f"{q}_{side}"] = interpolate.interp1d(grid, values, axis=0)(
                        position[side][i]
                    )

            expected = pyrf.shock_normal(single)

            for k in ["farris", "slavin_holzer", "formisano_unnorm"]:
                with self.subTest(draw=i, model=k):
                    np.testing.assert_array_equal(out["n"][k][i], expected["n"][k])
                    self.assertEqual(
                        out["info"]["sig"][k][i], expected["info"]["sig"][k]
                    )

    def test_shock_normal_time_series_reproducible(self):
        spec = {**self._series(), "n": 5, "random_state": 2}
        out_1 = pyrf.shock_normal(spec)
        out_2 = pyrf.shock_normal(spec)
        np.testing.assert_array_equal(out_1["n"]["mx_3"], out_2["n"]["mx_3"])

    def test_shock_normal_time_series_lengths(self):
        spec = self._series()
        spec["n_u"] = spec["n_u"][:-1]

        with self.assertRaises(ValueError):
            pyrf.shock_normal(spec)

    def test_shock_normal_irfu_matlab(self):
        # irfu-matlab irf_shock_normal on its docstring example
        spec = {
            "b_u": [0.1, -0.02, 3],
            "b_d": [1, 0.05, 9],
            "v_u": [-300, 5, -2],
            "v_d": [-100, 5, -2],
            "n_u": 5,
            "n_d": 15,
        }
        expected = {
            "mc": (
                [0.976679367207427, 0.155243818215456, -0.148313082960294],
                83.2968902632152,
            ),
            "vc": ([1.0, 0.0, 0.0], 88.0908899598051),
            "mx_1": (
                [0.988934176459199, 0.00098901109954472, -0.148351664931708],
                83.3775038439101,
            ),
            "mx_2": (
                [0.988937427415258, -0.000824061111477711, -0.148331000065988],
                83.3793981541223,
            ),
            "mx_3": (
                [0.988937833656664, -0.00173040568145919, -0.148320486982216],
                83.3803533040341,
            ),
        }
        out = pyrf.shock_normal(spec)

        for k, (n_vec, theta_bn) in expected.items():
            np.testing.assert_allclose(out["n"][k], n_vec, atol=1e-14)
            self.assertAlmostEqual(out["theta_bn"][k], theta_bn, places=10)


@ddt
class ShockParametersTestCase(unittest.TestCase):
    def test_shock_parameters_input(self):
        # An unknown ref_sys raises ValueError
        with self.assertRaisesRegex(ValueError, "ref_sys"):
            pyrf.shock_parameters(
                {
                    "b": np.random.random(3),
                    "n": random.random(),
                    "v": np.random.random(3),
                    "t_i": random.random(),
                    "t_e": random.random(),
                    "v_sh": random.random(),
                    "nvec": np.random.random(3),
                    "ref_sys": "bazinga",
                }
            )

    @data(
        {
            "b": np.random.random(3),
            "n": random.random(),
            "v": np.random.random(3),
            "t_i": random.random(),
            "t_e": random.random(),
            "ref_sys": "nif",
        },
        {
            "b": np.random.random(3),
            "n": random.random(),
            "v": np.random.random(3),
            "t_i": random.random(),
            "t_e": random.random(),
            "v_sh": random.random(),
            "nvec": np.random.random(3),
            "ref_sys": "nif",
        },
        {
            "b": np.random.random(3),
            "n": random.random(),
            "v": np.random.random(3),
            "t_i": random.random(),
            "t_e": random.random(),
            "v_sh": random.random(),
            "nvec": np.random.random(3),
            "ref_sys": "sc",
        },
    )
    def test_shock_parameters_output(self, value):
        pyrf.shock_parameters(value)

    def test_shock_parameters_values(self):
        # Default (spacecraft) frame without v_sh, and r_cp with v in km/s
        # (converted to m/s)
        spec = {
            "b_u": np.array([0.0, 0.0, 5.0]),
            "b_d": np.array([0.0, 0.0, 15.0]),
            "n_u": 5.0,
            "n_d": 15.0,
            "v_u": np.array([-400.0, 0.0, 0.0]),
            "v_d": np.array([-133.0, 0.0, 0.0]),
        }
        spec_ref = dict(spec)
        result = pyrf.shock_parameters(spec)

        # r = m_p v / (e B) = 835 km for 400 km/s in 5 nT (in m)
        self.assertAlmostEqual(result["r_cp_u"], 835.2e3, delta=1e3)
        # V_A = 48.8 km/s for 5 nT and 5 cm^-3
        self.assertAlmostEqual(result["m_a_u"], 400e3 / result["v_a_u"], places=6)
        self.assertAlmostEqual(result["v_a_u"], 48.77e3, delta=0.1e3)

        # The caller's dict is unchanged
        self.assertListEqual(sorted(spec), sorted(spec_ref))

    def test_shock_parameters_single_region(self):
        # A single region (upstream only)
        spec = {
            "b_u": np.array([0.0, 0.0, 5.0]),
            "n_u": 5.0,
            "v_u": np.array([-400.0, 0.0, 0.0]),
        }
        result = pyrf.shock_parameters(spec)
        self.assertListEqual(
            sorted(result), ["f_cp_u", "l_i_u", "m_a_u", "r_cp_u", "v_a_u"]
        )

    def test_shock_parameters_lists(self):
        # Lists of components as arrays; with b alone, the gyrofrequency only
        spec = {"b": [0.0, 0.0, 5.0], "n": 5.0, "v": [-400.0, 0.0, 0.0]}
        result = pyrf.shock_parameters(spec)
        expected = pyrf.shock_parameters({k: np.asarray(v) for k, v in spec.items()})

        self.assertListEqual(list(result), list(expected))
        for key in result:
            np.testing.assert_allclose(result[key], expected[key])

        self.assertListEqual(
            list(pyrf.shock_parameters({"b": [0.0, 0.0, 5.0]})), ["f_cp"]
        )

    def test_shock_parameters_nif_given(self):
        # nvec and v_sh given in the normal incidence frame: no defaults
        spec = {
            "b": np.array([3.0, 0.0, 4.0]),
            "n": 5.0,
            "v": np.array([-400.0, 0.0, 0.0]),
            "nvec": np.array([1.0, 0.0, 0.0]),
            "v_sh": 50.0,
            "ref_sys": "nif",
        }

        with self.assertNoLogs("pyrfu.pyrf.shock_parameters"):
            result = pyrf.shock_parameters(spec)

        self.assertAlmostEqual(result["m_a"], 450e3 / result["v_a"])


class SlidingDerivativeTestCase(unittest.TestCase):
    def setUp(self):
        # 8192 Hz, quadratic in time: the central differences are exact
        self.time = np.datetime64("2019-01-01T00:00:00", "ns") + np.arange(
            100
        ) * np.timedelta64(122070, "ns")
        self.t_sec = np.arange(100) * 122070e-9
        self.slope = 2.0 + 6.0 * self.t_sec

    def test_sliding_derivative_methods(self):
        inp = pyrf.ts_scalar(self.time, 2.0 * self.t_sec + 3.0 * self.t_sec**2)

        # Case-insensitive, NaN where the window or stencil is incomplete
        for method, window_size, n_edge in [
            ("window", 3, 1),
            ("Window", 7, 3),
            ("5PS", 3, 2),
            ("9ps", 3, 4),
        ]:
            result = pyrf.sliding_derivative(
                inp, window_size=window_size, method=method
            )

            self.assertIsInstance(result, xr.DataArray)
            np.testing.assert_array_equal(result.time.data, self.time)
            self.assertEqual(result.attrs["TENSOR_ORDER"], 0)
            self.assertTrue(np.isnan(result.data[:n_edge]).all())
            self.assertTrue(np.isnan(result.data[-n_edge:]).all())
            # Exact time differences (as float64 epochs, 1e-3 at 8192 Hz)
            np.testing.assert_allclose(
                result.data[n_edge:-n_edge], self.slope[n_edge:-n_edge], rtol=1e-10
            )

    def test_sliding_derivative_vector(self):
        inp = pyrf.ts_vec_xyz(self.time, np.outer(self.t_sec, [1.0, -2.0, 3.0]))
        result = pyrf.sliding_derivative(inp, method="5ps")

        self.assertEqual(result.dims, inp.dims)
        np.testing.assert_array_equal(result.comp.data, inp.comp.data)
        self.assertEqual(result.attrs["TENSOR_ORDER"], 1)
        np.testing.assert_allclose(
            result.data[2:-2], np.tile([1.0, -2.0, 3.0], (96, 1)), rtol=1e-10
        )

    def test_sliding_derivative_t_units(self):
        # datetime64 times are in seconds whatever t_units
        inp = pyrf.ts_scalar(self.time, 2.0 * self.t_sec)
        result = pyrf.sliding_derivative(inp, t_units="s")
        np.testing.assert_allclose(result.data[1:-1], 2.0, rtol=1e-10)

        # Numeric times in the given units
        for t_units, scale in [("ns", 1e9), ("S", 1.0)]:
            inp = xr.DataArray(
                2.0 * self.t_sec, coords=[self.t_sec * scale], dims=["time"]
            )
            result = pyrf.sliding_derivative(inp, t_units=t_units)
            np.testing.assert_allclose(result.data[1:-1], 2.0, rtol=1e-10)

    def test_sliding_derivative_options(self):
        inp = pyrf.ts_scalar(self.time, self.t_sec)

        with self.assertRaises(ValueError):
            pyrf.sliding_derivative(inp, t_units="ms")

        with self.assertRaises(ValueError):
            pyrf.sliding_derivative(inp, method="7ps")

    def test_sliding_derivative_nan_centre(self):
        # A NaN where the stencil has no weight (the centre of "5ps" and
        # "9ps") is not taken (0 * NaN is NaN); a NaN with a weight still
        # gives NaN, and the short series are NaN
        data = 2.0 * self.t_sec + 3.0 * self.t_sec**2
        data[50] = np.nan
        inp = pyrf.ts_scalar(self.time, data)

        for method, half in [("5ps", 2), ("9ps", 4)]:
            result = pyrf.sliding_derivative(inp, method=method).data

            np.testing.assert_allclose(result[50], self.slope[50], rtol=1e-10)
            others = [50 + k for k in range(-half, half + 1) if k != 0]
            self.assertTrue(np.isnan(result[others]).all())

            short = pyrf.ts_scalar(self.time[: 2 * half], self.t_sec[: 2 * half])
            self.assertTrue(
                np.isnan(pyrf.sliding_derivative(short, method=method)).all()
            )

        # A window longer than the series
        short = pyrf.ts_scalar(self.time[:5], self.t_sec[:5])
        self.assertTrue(np.isnan(pyrf.sliding_derivative(short, window_size=7)).all())


@ddt
class SolidAngleTestCase(unittest.TestCase):
    @data(
        tuple(np.random.random(3) for _ in range(3)),
        tuple(generate_data(100, tensor_order=1) for _ in range(3)),
        tuple(generate_ts(64.0, 100, tensor_order=1) for _ in range(3)),
    )
    @unpack
    def test_solid_angle_ouput(self, inp0, inp1, inp2):
        result = pyrf.solid_angle(inp0, inp1, inp2)
        self.assertIsInstance(result, np.ndarray)

    def test_solid_angle_values(self):
        x_hat, y_hat, z_hat = np.eye(3)

        # Octant, with the sign of (inp2 x inp1) . inp0; any lengths
        np.testing.assert_allclose(pyrf.solid_angle(x_hat, y_hat, z_hat), -np.pi / 2)
        np.testing.assert_allclose(pyrf.solid_angle(x_hat, z_hat, y_hat), np.pi / 2)
        inp = [[1.0, 0.2, 0.1], [0.1, 1.0, 0.3], [0.2, 0.1, 1.0]]
        np.testing.assert_allclose(
            pyrf.solid_angle(*[2 * np.array(v) for v in inp]),
            pyrf.solid_angle(*[np.array(v) / np.linalg.norm(v) for v in inp]),
        )

        # Small and large triangles, against a 50-digit evaluation of the
        # spherical excess (the law of cosines gives +7.5e-11 sr for the small
        # one with unit vectors, NaN with these, and -6.2507 for the large)
        eps = 1e-5
        np.testing.assert_allclose(
            pyrf.solid_angle(z_hat, [eps, 0, 1], [0, eps, 1]),
            -4.999999999750001e-11,
            rtol=1e-9,
        )
        np.testing.assert_allclose(
            pyrf.solid_angle(x_hat, [-0.5, 0.866, 0], [-0.5, -0.866, 0.01]),
            -6.2485455149282565,
            rtol=1e-12,
        )

        # Degenerate triangle: 0, not NaN
        self.assertEqual(pyrf.solid_angle(x_hat, x_hat, y_hat)[0], 0.0)

    def test_solid_angle_errors(self):
        with self.assertRaises(TypeError):
            pyrf.solid_angle(1.0, [0, 1, 0], [0, 0, 1])

        with self.assertRaisesRegex(ValueError, "inp1 must be a vector"):
            pyrf.solid_angle([1, 0, 0], [0, 1], [0, 0, 1])


@ddt
class Sph2CartTestCase(unittest.TestCase):
    @data(
        tuple(generate_data(100, tensor_order=0) for _ in range(3)),
        tuple(generate_ts(64.0, 100, tensor_order=0) for _ in range(3)),
    )
    @unpack
    def test_sph2cart_output(self, azimuth, elevation, r):
        self.assertIsNotNone(pyrf.sph2cart(azimuth, elevation, r))

    def test_sph2cart_colatitude(self):
        # The second angle is the colatitude, as returned by cart2sph
        np.testing.assert_allclose(pyrf.sph2cart(0.0, 0.0, 2.0), [0.0, 0.0, 2.0])
        np.testing.assert_allclose(
            pyrf.sph2cart(np.pi / 2, np.pi / 2, 1.0), [0.0, 1.0, 0.0], atol=1e-15
        )
        xyz = np.random.default_rng(0).normal(size=(3, 50))
        np.testing.assert_allclose(pyrf.sph2cart(*pyrf.cart2sph(*xyz)), xyz)


class DecCglTestCase(unittest.TestCase):
    @staticmethod
    def _inputs(pi_fac):
        # Pressure tensor (nPa) of parallel and perpendicular pressures 2 and 1,
        # plus pi_fac (field-aligned, b along the first axis), in random frames
        # with b along a random direction at each time
        rng = np.random.default_rng(0)
        rot = np.linalg.qr(rng.normal(size=(6, 3, 3)))[0]
        p_fac = np.diag([2.0, 1.0, 1.0]) + pi_fac
        pres = np.einsum("tij,jk,tlk->til", rot, p_fac, rot)
        time = generate_timeline(1.0, 6)
        attrs = {"UNITS": "nPa", "COORDINATE_SYSTEM": "gse"}
        p_xyz = pyrf.ts_tensor_xyz(time, pres, attrs)
        b_xyz = pyrf.ts_vec_xyz(time, 20.0 * rot[:, :, 0], {"UNITS": "nT"})
        return p_xyz, b_xyz, rot

    def test_dec_cgl_gyrotropic(self):
        p_xyz, b_xyz, _ = self._inputs(np.zeros((3, 3)))
        p_para, p_perp, p_agyro = pyrf.dec_cgl(p_xyz, b_xyz)

        np.testing.assert_allclose(p_para.data, 2.0)
        np.testing.assert_allclose(p_perp.data, 1.0)
        np.testing.assert_allclose(p_agyro.data, 0.0, atol=1e-14)
        self.assertEqual(p_para.attrs["UNITS"], "nPa")
        self.assertEqual(p_agyro.attrs["COORDINATE_SYSTEM"], "gse")

    def test_dec_cgl_agyrotropic(self):
        # Traceless agyrotropic part with b . Pi . b = 0, returned in the frame
        # of the pressure tensor; the gyrotropic pressures unchanged
        pi_fac = np.array([[0.0, 0.1, -0.2], [0.1, 0.3, 0.05], [-0.2, 0.05, -0.3]])
        p_xyz, b_xyz, rot = self._inputs(pi_fac)
        p_para, p_perp, p_agyro = pyrf.dec_cgl(p_xyz, b_xyz)

        expected = np.einsum("tij,jk,tlk->til", rot, pi_fac, rot)
        np.testing.assert_allclose(p_agyro.data, expected, atol=1e-14)
        np.testing.assert_allclose(p_para.data, 2.0)
        np.testing.assert_allclose(p_perp.data, 1.0)

    def test_dec_cgl_resample(self):
        # Magnetic field on another time line, resampled to the pressure
        p_xyz, _, rot = self._inputs(np.zeros((3, 3)))
        time = generate_timeline(10.0, 60)
        b_xyz = pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 20.0], (60, 1)))
        p_para, _, _ = pyrf.dec_cgl(p_xyz, b_xyz)

        expected = np.einsum("i,tij,j->t", [0, 0, 1.0], p_xyz.data, [0, 0, 1.0])
        np.testing.assert_allclose(p_para.data, expected)
        np.testing.assert_array_equal(p_para.time.data, p_xyz.time.data)

    def test_dec_cgl_errors(self):
        p_xyz, b_xyz, _ = self._inputs(np.zeros((3, 3)))

        with self.assertRaises(TypeError):
            pyrf.dec_cgl(p_xyz.data, b_xyz)

        with self.assertRaisesRegex(ValueError, "tensor"):
            pyrf.dec_cgl(b_xyz, b_xyz)

    def test_dec_cgl_frames(self):
        # P and B in different coordinate systems refused; the agyrotropic
        # part in the coordinate system of B when P has none
        p_xyz, b_xyz, _ = self._inputs(np.zeros((3, 3)))

        with self.assertRaisesRegex(ValueError, "same coordinate system"):
            pyrf.dec_cgl(p_xyz, b_xyz.assign_attrs(COORDINATE_SYSTEM="gsm"))

        p_xyz.attrs.pop("COORDINATE_SYSTEM")
        _, _, p_agyro = pyrf.dec_cgl(p_xyz, b_xyz.assign_attrs(COORDINATE_SYSTEM="gse"))
        self.assertEqual(p_agyro.attrs["COORDINATE_SYSTEM"], "gse")


class MddTestCase(unittest.TestCase):
    @staticmethod
    def _linear(a_mat, b_0=(5.0, -3.0, 20.0), n_t=5):
        # Linear field B = B0 + A r (nT, r in km) at the four spacecraft:
        # d B_j / d x_i = A_ji
        rng = np.random.default_rng(0)
        r_sc = 10.0 * rng.normal(size=(4, 3))
        time = generate_timeline(1.0, n_t)
        b_0 = np.array(b_0)
        attrs = {"UNITS": "km", "COORDINATE_SYSTEM": "gse"}
        r_mms = [pyrf.ts_vec_xyz(time, np.tile(r, (n_t, 1)), attrs) for r in r_sc]
        b_mms = [
            pyrf.ts_vec_xyz(time, np.tile(b_0 + a_mat @ r, (n_t, 1)), {"UNITS": "nT"})
            for r in r_sc
        ]
        return r_mms, b_mms

    def test_mdd_values(self):
        # Symmetric gradient R diag(a) R^T: eigenvalues a^2 (decreasing),
        # eigenvectors the columns of R (projection on x positive), D1, D2, D3
        rng = np.random.default_rng(1)
        rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        a_diag = np.array([0.5, 0.2, 0.05])
        result = pyrf.mdd(*self._linear(rot @ np.diag(a_diag) @ rot.T))

        np.testing.assert_allclose(result.eig_val.data, np.tile(a_diag**2, (5, 1)))
        for name, col in zip(["n_max", "n_mid", "n_min"], rot.T):
            expected = col * np.sign(col[0])
            np.testing.assert_allclose(result[name].data, np.tile(expected, (5, 1)))
            self.assertEqual(result[name].attrs["COORDINATE_SYSTEM"], "gse")

        d_1, d_2, d_3 = (0.25 - 0.04) / 0.25, (0.04 - 0.0025) / 0.25, 0.0025 / 0.25
        np.testing.assert_allclose(result.dim.data, np.tile([d_1, d_2, d_3], (5, 1)))
        self.assertEqual(result.eig_val.attrs["UNITS"], "(nT/km)^2")

    def test_mdd_one_dimensional(self):
        # B varying only along n (d B_j / d x_i = u_j n_i): lambda_max = |u|^2,
        # n_max = n with the sign of the reference, D1 = 1
        n_vec = np.array([0.6, 0.0, -0.8])
        u_vec = np.array([0.3, 0.4, 0.0])
        r_mms, b_mms = self._linear(np.outer(u_vec, n_vec))
        result = pyrf.mdd(r_mms, b_mms, ref=[0.0, 0.0, 1.0])

        np.testing.assert_allclose(result.eig_val.data[:, 0], 0.25)
        np.testing.assert_allclose(result.eig_val.data[:, 1:], 0.0, atol=1e-12)
        np.testing.assert_allclose(
            result.n_max.data, np.tile(-n_vec, (5, 1)), atol=1e-12
        )
        np.testing.assert_allclose(result.dim.data[:, 0], 1.0)

    def test_mdd_no_gradient(self):
        # No field, no gradient (exactly): the dimensionality is NaN
        r_mms, b_mms = self._linear(np.zeros((3, 3)), b_0=(0.0, 0.0, 0.0))
        result = pyrf.mdd(r_mms, b_mms)

        np.testing.assert_allclose(result.eig_val.data, 0.0)
        self.assertTrue(np.all(np.isnan(result.dim.data)))


class C4DdtTestCase(unittest.TestCase):
    @staticmethod
    def _fields(f_func, w_b=(0.0, 0.0, 0.0), n_t=40):
        # Field f_func(r, t) at 8 Hz at the four spacecraft (tetrahedron of
        # ~10 km), moving at w_b (km/s, positions at 1 Hz); flow velocity
        # u = (100, -50, 20) km/s at 8 Hz
        rng = np.random.default_rng(0)
        r_sc = 10.0 * rng.normal(size=(4, 3))
        t_r = generate_timeline(1.0, n_t // 8 + 1)
        t_f = generate_timeline(8.0, n_t)
        s_r = np.arange(len(t_r))[:, None]
        s_f = np.arange(n_t)[:, None] / 8.0
        r_attrs = {"UNITS": "km"}
        r_mms = [pyrf.ts_vec_xyz(t_r, r + s_r * np.array(w_b), r_attrs) for r in r_sc]
        f_mms = [
            pyrf.ts_vec_xyz(t_f, f_func(r + s_f * np.array(w_b), s_f), {"UNITS": "nT"})
            for r in r_sc
        ]
        v_data = np.tile([100.0, -50.0, 20.0], (n_t, 1))
        v_mms = [pyrf.ts_vec_xyz(t_f, v_data, {"UNITS": "km/s"}) for _ in r_sc]
        return r_mms, f_mms, v_mms

    def test_c_4_ddt_vector(self):
        # f = B0 + A r + C t (nT): partial C, convective C + A u (nT/s)
        rng = np.random.default_rng(1)
        a_mat = 0.1 * rng.normal(size=(3, 3))
        c_vec = np.array([0.5, -0.2, 0.1])
        u_vec = np.array([100.0, -50.0, 20.0])

        def f_func(r_xyz, t_s):
            return np.array([5.0, -3.0, 20.0]) + r_xyz @ a_mat.T + t_s * c_vec

        r_mms, f_mms, v_mms = self._fields(f_func)
        partial = pyrf.c_4_ddt(r_mms, f_mms, flag="partial")
        convective = pyrf.c_4_ddt(r_mms, f_mms, v_mms)

        np.testing.assert_allclose(partial.data, np.tile(c_vec, (40, 1)), atol=1e-9)
        np.testing.assert_allclose(
            convective.data, np.tile(c_vec + a_mat @ u_vec, (40, 1)), rtol=1e-9
        )
        np.testing.assert_array_equal(convective.time.data, f_mms[0].time.data)
        self.assertEqual(convective.attrs["UNITS"], "nT/s")

    def test_c_4_ddt_moving_barycentre(self):
        # Static scalar f = g . r seen by spacecraft moving at w_b = (3, 1, -2)
        # km/s: the average changes at g . w_b, the partial derivative is
        # zero and the convective one u . g (nT/s)
        g_vec = np.array([0.2, -0.1, 0.3])
        w_b = (3.0, 1.0, -2.0)
        r_mms, f_mms, v_mms = self._fields(
            lambda r, t: (r @ g_vec)[:, None] * np.ones((1, 3)), w_b
        )
        f_mms = [pyrf.ts_scalar(f_s.time.data, f_s.data[:, 0]) for f_s in f_mms]

        np.testing.assert_allclose(
            pyrf.gradient(pyrf.avg_4sc(f_mms)).data, g_vec @ w_b, rtol=1e-9
        )
        partial = pyrf.c_4_ddt(r_mms, f_mms, v_mms, flag="partial")
        np.testing.assert_allclose(partial.data, 0.0, atol=1e-9)
        convective = pyrf.c_4_ddt(r_mms, f_mms, v_mms)
        np.testing.assert_allclose(
            convective.data, g_vec @ [100.0, -50.0, 20.0], rtol=1e-9
        )

    def test_c_4_ddt_input_errors(self):
        r_mms, f_mms, v_mms = self._fields(lambda r, t: r + 0.0 * t)

        with self.assertRaisesRegex(ValueError, "flag"):
            pyrf.c_4_ddt(r_mms, f_mms, v_mms, flag="total")

        with self.assertRaisesRegex(ValueError, "v_mms"):
            pyrf.c_4_ddt(r_mms, f_mms)

        t_f = f_mms[0].time.data
        tensors = [pyrf.ts_tensor_xyz(t_f, np.zeros((len(t_f), 3, 3)))] * 4
        with self.assertRaisesRegex(ValueError, "scalar or a vector"):
            pyrf.c_4_ddt(r_mms, tensors, v_mms)

    def test_c_4_ddt_frames(self):
        # The derivative of a vector in the coordinate system of the inputs
        # (here of the positions only); inputs in different ones refused
        r_mms, f_mms, v_mms = self._fields(lambda r, t: r + 0.0 * t)
        r_mms = [r_xyz.assign_attrs(COORDINATE_SYSTEM="gse") for r_xyz in r_mms]

        self.assertEqual(
            pyrf.c_4_ddt(r_mms, f_mms, v_mms).attrs["COORDINATE_SYSTEM"], "gse"
        )

        v_mms[0] = v_mms[0].assign_attrs(COORDINATE_SYSTEM="gsm")
        with self.assertRaisesRegex(ValueError, r"v_mms\[0\] \(gsm\)"):
            pyrf.c_4_ddt(r_mms, f_mms, v_mms)


class C4DriftsGcTestCase(unittest.TestCase):
    @staticmethod
    def _fields(b_func, f_s=8.0, n_t=16):
        # Static fields at the four spacecraft (tetrahedron of ~10 km, its
        # barycentre at the origin), E = 1 mV/m along x
        rng = np.random.default_rng(0)
        r_sc = 10.0 * rng.normal(size=(4, 3))
        r_sc -= np.mean(r_sc, axis=0)
        time = generate_timeline(f_s, n_t)
        r_attrs = {"UNITS": "km", "COORDINATE_SYSTEM": "gse"}
        r_mms = [pyrf.ts_vec_xyz(time, np.tile(r, (n_t, 1)), r_attrs) for r in r_sc]
        b_attrs = {"UNITS": "nT", "COORDINATE_SYSTEM": "gse"}
        b_mms = [
            pyrf.ts_vec_xyz(time, np.tile(b_func(r), (n_t, 1)), b_attrs) for r in r_sc
        ]
        e_attrs = {"UNITS": "mV/m", "COORDINATE_SYSTEM": "gse"}
        e_mms = [
            pyrf.ts_vec_xyz(time, np.tile([1.0, 0.0, 0.0], (n_t, 1)), e_attrs)
            for _ in r_sc
        ]
        return r_mms, e_mms, b_mms

    def test_c_4_drifts_gc_units(self):
        # E in mV/m (the E x B drift in km/s)
        r_mms, e_mms, b_mms = self._fields(lambda r: [0.0, 0.0, 20.0])
        e_v = [e_xyz.assign_attrs(UNITS="V/m") for e_xyz in e_mms]

        with self.assertWarnsRegex(UserWarning, "e_mms is assumed in mV/m"):
            pyrf.c_4_drifts_gc(r_mms, e_v, b_mms, "ions")

    def test_c_4_drifts_gc_gradient(self):
        # B = (B0 + g x) z: E x B = -E / B0 y (50 km/s), gradient drift
        # W g / (q B0^2) y (250 km/s for 1 keV protons, g = 0.1 nT/km, B0 =
        # 20 nT), opposite for electrons and halved for alphas, no curvature
        fields = self._fields(lambda r: [0.0, 0.0, 20.0 + 0.1 * r[0]])
        result = pyrf.c_4_drifts_gc(*fields, "ions")

        np.testing.assert_allclose(result.exb.data, np.tile([0.0, -50.0, 0.0], (16, 1)))
        np.testing.assert_allclose(
            result.grad.data, np.tile([0.0, 250.0, 0.0], (16, 1)), atol=1e-9
        )
        np.testing.assert_allclose(result.curv.data, 0.0, atol=1e-9)
        self.assertEqual(result.grad.attrs["UNITS"], "km/s")
        self.assertEqual(result.grad.attrs["COORDINATE_SYSTEM"], "gse")
        self.assertEqual(result.attrs["charge"], 1.0)

        electrons = pyrf.c_4_drifts_gc(*fields, "electrons")
        np.testing.assert_allclose(electrons.exb.data, result.exb.data)
        np.testing.assert_allclose(electrons.grad.data, -result.grad.data)
        alphas = pyrf.c_4_drifts_gc(*fields, "alphas", w_perp=500.0)
        np.testing.assert_allclose(alphas.grad.data, result.grad.data / 4)

        with self.assertRaisesRegex(ValueError, "Invalid species"):
            pyrf.c_4_drifts_gc(*fields, "bazinga")

    def test_c_4_drifts_gc_curvature(self):
        # Circular field lines of radius R = 10^4 km about an axis along z
        # through (-R, 0, 0), B0 = 20 nT: no gradient of |B|, curvature -x / R,
        # curvature drift 2 W / (q B0 R) z (10 km/s for 1 keV protons), to the
        # accuracy of the linear estimate over an irregular tetrahedron, of
        # order L / R ~ 1e-3
        def b_func(r_xyz):
            x_c, y_c = r_xyz[0] + 1e4, r_xyz[1]
            return 20.0 * np.array([-y_c, x_c, 0.0]) / np.hypot(x_c, y_c)

        result = pyrf.c_4_drifts_gc(*self._fields(b_func), "ions")

        np.testing.assert_allclose(result.grad.data, 0.0, atol=1e-6)
        np.testing.assert_allclose(
            result.curv.data, np.tile([0.0, 0.0, 10.0], (16, 1)), rtol=2e-3, atol=1e-6
        )

    def test_c_4_drifts_gc_time_line(self):
        # Energies as time series: on the time line of the field (8 Hz) if
        # faster, else on theirs (1 Hz), the field averaged onto it; the
        # drifts proportional to the energies at each time
        fields = self._fields(lambda r: [0.0, 0.0, 20.0 + 0.1 * r[0]], n_t=80)
        ref = pyrf.c_4_drifts_gc(*fields, "ions")

        t_slow = generate_timeline(1.0, 10)
        w_slow = pyrf.ts_scalar(t_slow, 1e3 * np.arange(1.0, 11.0), {"UNITS": "eV"})
        result = pyrf.c_4_drifts_gc(*fields, "ions", w_perp=w_slow)

        np.testing.assert_array_equal(result.time.data, t_slow)
        np.testing.assert_allclose(
            result.grad.data[:, 1], 250.0 * np.arange(1.0, 11.0), rtol=1e-12
        )
        np.testing.assert_allclose(result.curv.data, 0.0, atol=1e-9)

        t_fast = generate_timeline(32.0, 320)
        w_fast = pyrf.ts_scalar(t_fast, np.full(320, 1e3), {"UNITS": "eV"})
        result = pyrf.c_4_drifts_gc(*fields, "ions", w_para=w_fast)

        np.testing.assert_array_equal(result.time.data, ref.time.data)
        np.testing.assert_allclose(result.grad.data, ref.grad.data)

    def test_c_4_drifts_gc_frames(self):
        # Positions and fields of all the spacecraft in one coordinate
        # system, the drifts labelled with it (with the fields unlabelled,
        # that of the positions); another one at any spacecraft refused
        r_mms, e_mms, b_mms = self._fields(lambda r: [0.0, 0.0, 20.0 + 0.1 * r[0]])
        unlabelled = [b_xyz.assign_attrs(COORDINATE_SYSTEM="") for b_xyz in b_mms]
        e_none = [e_xyz.assign_attrs(COORDINATE_SYSTEM="") for e_xyz in e_mms]
        result = pyrf.c_4_drifts_gc(r_mms, e_none, unlabelled, "ions")

        for name in ["exb", "grad", "curv"]:
            self.assertEqual(result[name].attrs["COORDINATE_SYSTEM"], "gse")

        b_mms[2] = b_mms[2].assign_attrs(COORDINATE_SYSTEM="gsm")
        with self.assertRaisesRegex(ValueError, r"b_mms\[2\] \(gsm\)"):
            pyrf.c_4_drifts_gc(r_mms, e_mms, b_mms, "ions")


class C4DriftsFluidTestCase(unittest.TestCase):
    @staticmethod
    def _inputs(b_func, p_func, v_func, n_t=16):
        # Fields at 16 Hz (E = 1 mV/m along y), moments at 4 Hz (n = 10
        # cm^-3) at the four spacecraft (tetrahedron of ~10 km, barycentre at
        # the origin); P = p_func(r, b) and V = v_func(r, t)
        rng = np.random.default_rng(0)
        r_sc = 10.0 * rng.normal(size=(4, 3))
        r_sc -= np.mean(r_sc, axis=0)
        t_mom = generate_timeline(4.0, n_t)
        t_fld = generate_timeline(16.0, 4 * n_t)
        t_s = np.arange(n_t) / 4.0
        attrs = {"COORDINATE_SYSTEM": "gse"}
        r_mms, e_mms, b_mms, n_mms, v_mms, p_mms = [], [], [], [], [], []

        for r_xyz in r_sc:
            b_xyz = np.asarray(b_func(r_xyz), dtype=np.float64)
            b_hat = b_xyz / np.linalg.norm(b_xyz)
            r_mms.append(
                pyrf.ts_vec_xyz(t_mom, np.tile(r_xyz, (n_t, 1)), {"UNITS": "km"})
            )
            e_data = np.tile([0.0, 1.0, 0.0], (4 * n_t, 1))
            e_mms.append(pyrf.ts_vec_xyz(t_fld, e_data, {"UNITS": "mV/m", **attrs}))
            b_data = np.tile(b_xyz, (4 * n_t, 1))
            b_mms.append(pyrf.ts_vec_xyz(t_fld, b_data, {"UNITS": "nT", **attrs}))
            n_mms.append(pyrf.ts_scalar(t_mom, np.full(n_t, 10.0), {"UNITS": "cm^-3"}))
            v_data = np.array([v_func(r_xyz, t) for t in t_s])
            v_mms.append(pyrf.ts_vec_xyz(t_mom, v_data, {"UNITS": "km/s", **attrs}))
            p_data = np.tile(p_func(r_xyz, b_hat), (n_t, 1, 1))
            p_mms.append(pyrf.ts_tensor_xyz(t_mom, p_data, {"UNITS": "nPa"}))

        return r_mms, e_mms, b_mms, n_mms, v_mms, p_mms

    @staticmethod
    def _gyrotropic(p_para, p_perp):
        return lambda r, b: p_perp * np.eye(3) + (p_para - p_perp) * np.outer(b, b)

    def test_c_4_drifts_fluid_units(self):
        # E in mV/m (the E x B drift in km/s)
        inputs = list(
            self._inputs(
                lambda r: [0.0, 0.0, 20.0],
                lambda r, b: 0.1 * np.eye(3),
                lambda r, t: [100.0, 0.0, 50.0],
            )
        )
        inputs[1] = [e_xyz.assign_attrs(UNITS="V/m") for e_xyz in inputs[1]]

        with self.assertWarnsRegex(UserWarning, "e_mms is assumed in mV/m"):
            pyrf.c_4_drifts_fluid(*inputs, "ions")

    def test_c_4_drifts_fluid_diamagnetic(self):
        # B = 20 nT z, p = 0.1 + 1e-3 x nPa (isotropic), V = (100, 0, 50)
        # km/s: E x B = 50 km/s along x, diamagnetic drift g / (q n B0) y
        # (31.2 km/s for the ions, opposite for the electrons), no other
        # drift, u_perp = (100, 0, 0) km/s, on the time line of the moments
        g_si = 1e-3 * 1e-9 / 1e3
        v_dia = 1e-3 * g_si / (constants.e * 1e7 * 20e-9)
        inputs = self._inputs(
            lambda r: [0.0, 0.0, 20.0],
            lambda r, b: (0.1 + 1e-3 * r[0]) * np.eye(3),
            lambda r, t: [100.0, 0.0, 50.0],
        )
        result = pyrf.c_4_drifts_fluid(*inputs, "ions")

        np.testing.assert_array_equal(result.time.data, inputs[3][0].time.data)
        np.testing.assert_allclose(result.exb.data, np.tile([50.0, 0.0, 0.0], (16, 1)))
        np.testing.assert_allclose(
            result.dia.data, np.tile([0.0, v_dia, 0.0], (16, 1)), atol=1e-9
        )
        for name in ["curv", "agyro", "pol"]:
            np.testing.assert_allclose(result[name].data, 0.0, atol=1e-9)

        np.testing.assert_allclose(
            result.total.data, result.exb.data + result.dia.data, atol=1e-9
        )
        np.testing.assert_allclose(
            result.u_perp.data, np.tile([100.0, 0.0, 0.0], (16, 1)), atol=1e-9
        )
        self.assertEqual(result.dia.attrs["UNITS"], "km/s")
        self.assertEqual(result.dia.attrs["COORDINATE_SYSTEM"], "gse")
        self.assertEqual(result.attrs["charge"], 1.0)

        electrons = pyrf.c_4_drifts_fluid(*inputs, "electrons")
        np.testing.assert_allclose(electrons.exb.data, result.exb.data)
        np.testing.assert_allclose(electrons.dia.data, -result.dia.data)

        with self.assertRaisesRegex(ValueError, "Invalid species"):
            pyrf.c_4_drifts_fluid(*inputs, "bazinga")

    def test_c_4_drifts_fluid_curvature(self):
        # Circular field lines of radius R = 10^4 km about an axis along z
        # through (-R, 0, 0), B0 = 20 nT, gyrotropic pressure p_para = 0.3,
        # p_perp = 0.2 nPa: curvature drift (p_para - p_perp) / (q n B0 R) z
        # (0.312 km/s), to the linear estimate (order L / R ~ 1e-3)
        def b_func(r_xyz):
            x_c, y_c = r_xyz[0] + 1e4, r_xyz[1]
            return 20.0 * np.array([-y_c, x_c, 0.0]) / np.hypot(x_c, y_c)

        v_curv = 1e-3 * 0.1e-9 / (constants.e * 1e7 * 20e-9 * 1e7)
        inputs = self._inputs(
            b_func, self._gyrotropic(0.3, 0.2), lambda r, t: [0.0, 0.0, 0.0]
        )
        result = pyrf.c_4_drifts_fluid(*inputs, "ions")

        np.testing.assert_allclose(
            result.curv.data, np.tile([0.0, 0.0, v_curv], (16, 1)), rtol=2e-3, atol=1e-9
        )
        for name in ["dia", "agyro", "pol"]:
            np.testing.assert_allclose(result[name].data, 0.0, atol=1e-9)

    def test_c_4_drifts_fluid_agyrotropic(self):
        # B = 20 nT z, P = 0.1 I + Pi with Pi_xy = Pi_yx = 1e-3 x nPa:
        # div Pi = 1e-3 nPa/km y, agyrotropic drift -h / (q n B0) x
        # (-31.2 km/s), no diamagnetic or curvature drift
        def p_func(r_xyz, _):
            p_xyz = 0.1 * np.eye(3)
            p_xyz[0, 1] = p_xyz[1, 0] = 1e-3 * r_xyz[0]
            return p_xyz

        v_agyro = 1e-3 * 1e-15 / (constants.e * 1e7 * 20e-9)
        inputs = self._inputs(
            lambda r: [0.0, 0.0, 20.0], p_func, lambda r, t: [0.0, 0.0, 0.0]
        )
        result = pyrf.c_4_drifts_fluid(*inputs, "ions")

        np.testing.assert_allclose(
            result.agyro.data, np.tile([-v_agyro, 0.0, 0.0], (16, 1)), atol=1e-9
        )
        for name in ["dia", "curv"]:
            np.testing.assert_allclose(result[name].data, 0.0, atol=1e-9)

    def test_c_4_drifts_fluid_polarisation(self):
        # B = 20 nT z, V = a t (1 + k x) x (a = 1 km/s^2, k = 0.01 /km):
        # du/dt = a + (a t) (a t k) = a (1 + a k t^2) x at the barycentre,
        # polarisation drift m du/dt / (q B0) y, proportional to m / q (O+
        # 15.88, alphas 1.99)
        a_acc, k_x = 1.0, 0.01
        t_s = np.arange(16) / 4.0
        inputs = self._inputs(
            lambda r: [0.0, 0.0, 20.0],
            self._gyrotropic(0.1, 0.1),
            lambda r, t: [a_acc * t * (1.0 + k_x * r[0]), 0.0, 0.0],
        )
        result = pyrf.c_4_drifts_fluid(*inputs, "ions")
        du_dt = 1e3 * a_acc * (1.0 + a_acc * k_x * t_s**2)
        v_pol = 1e-3 * constants.m_p * du_dt / (constants.e * 20e-9)

        np.testing.assert_allclose(result.pol.data[:, 1], v_pol, rtol=1e-9)
        np.testing.assert_allclose(result.pol.data[:, [0, 2]], 0.0, atol=1e-12)

        oxygen = pyrf.c_4_drifts_fluid(*inputs, "oxygen+")
        ratio = (15.99491461957 * constants.atomic_mass - constants.m_e) / constants.m_p
        np.testing.assert_allclose(oxygen.pol.data, ratio * result.pol.data)
        alphas = pyrf.c_4_drifts_fluid(*inputs, "alphas")
        m_alpha = constants.physical_constants["alpha particle mass"][0]
        np.testing.assert_allclose(
            alphas.pol.data, m_alpha / constants.m_p / 2 * result.pol.data
        )

    def test_c_4_drifts_fluid_frames(self):
        # A pressure tensor in another coordinate system refused
        inputs = list(
            self._inputs(
                lambda r: [0.0, 0.0, 20.0],
                self._gyrotropic(0.1, 0.1),
                lambda r, t: [0.0, 0.0, 0.0],
            )
        )
        inputs[5][3] = inputs[5][3].assign_attrs(COORDINATE_SYSTEM="gsm")

        with self.assertRaisesRegex(ValueError, r"p_mms\[3\] \(gsm\)"):
            pyrf.c_4_drifts_fluid(*inputs, "ions")


class FourScFramesTestCase(unittest.TestCase):
    # Four-spacecraft routines: the positions and fields of all the
    # spacecraft in one coordinate system, the vector and tensor outputs
    # labelled with it
    @staticmethod
    def _inputs(n_t=8):
        # Linear field B0 + A r (nT) on a tetrahedron of ~10 km, positions in
        # GSE, fields unlabelled; velocities and pressures (FPI-like)
        rng = np.random.default_rng(0)
        r_sc = 10.0 * rng.normal(size=(4, 3))
        a_mat = 0.1 * rng.normal(size=(3, 3))
        time = generate_timeline(1.0, n_t)
        jitter = 0.01 * np.arange(n_t)[:, None]
        r_mms = [
            pyrf.ts_vec_xyz(
                time, np.tile(r, (n_t, 1)), {"UNITS": "km", "COORDINATE_SYSTEM": "GSE"}
            )
            for r in r_sc
        ]
        b_mms = [
            pyrf.ts_vec_xyz(
                time, [5.0, -3.0, 20.0] + a_mat @ r + jitter, {"UNITS": "nT"}
            )
            for r in r_sc
        ]
        v_mms = [
            pyrf.ts_vec_xyz(time, [-300.0, 50.0, 0.0] + a_mat @ r + jitter)
            for r in r_sc
        ]
        p_mms = [
            pyrf.ts_tensor_xyz(time, np.tile(np.eye(3), (n_t, 1, 1)) * (1.0 + r[0]))
            for r in r_sc
        ]
        return r_mms, b_mms, v_mms, p_mms

    def test_four_sc_frames_labels(self):
        r_mms, b_mms, v_mms, p_mms = self._inputs()
        b_gse = [b_xyz.assign_attrs(COORDINATE_SYSTEM="GSE") for b_xyz in b_mms]
        j_xyz, div_b, _, jxb, _, _ = pyrf.c_4_j(r_mms, b_mms)
        d_xyz, pi_xyz, _, _ = pyrf.pid_4sc(r_mms, v_mms, p_mms)

        for out in [
            pyrf.c_4_grad(r_mms, b_mms, "curl"),
            pyrf.c_4_grad(r_mms, b_mms, "grad"),
            pyrf.c_4_k(r_mms)[0],
            pyrf.c_4_r(r_mms)[0],
            pyrf.avg_4sc([b_mms[0], *b_gse[1:]]),
            pyrf.nanavg_4sc([b_mms[0], *b_gse[1:]]),
            j_xyz,
            jxb,
            d_xyz,
            pi_xyz,
            pyrf.mdd(r_mms, b_mms).n_max,
        ]:
            self.assertEqual(out.attrs["COORDINATE_SYSTEM"], "GSE")

        # Scalars without coordinate system
        self.assertNotIn("COORDINATE_SYSTEM", pyrf.c_4_grad(r_mms, b_mms, "div").attrs)
        self.assertNotIn("COORDINATE_SYSTEM", div_b.attrs)

    def test_four_sc_frames_mismatch(self):
        r_mms, b_mms, v_mms, p_mms = self._inputs()
        b_gsm = [b_xyz.assign_attrs(COORDINATE_SYSTEM="GSE") for b_xyz in b_mms]
        b_gsm[2] = b_gsm[2].assign_attrs(COORDINATE_SYSTEM="GSM")
        r_gsm = [*r_mms[:3], r_mms[3].assign_attrs(COORDINATE_SYSTEM="GSM")]
        tint = [str(r_mms[0].time.data[0]), str(r_mms[0].time.data[-1])]

        for name, func in [
            ("c_4_grad", lambda: pyrf.c_4_grad(r_mms, b_gsm)),
            ("c_4_j", lambda: pyrf.c_4_j(r_mms, b_gsm)),
            ("c_4_k", lambda: pyrf.c_4_k(r_gsm)),
            ("c_4_r", lambda: pyrf.c_4_r(r_gsm)),
            ("avg_4sc", lambda: pyrf.avg_4sc(b_gsm)),
            ("nanavg_4sc", lambda: pyrf.nanavg_4sc(b_gsm)),
            ("mdd", lambda: pyrf.mdd(r_mms, b_gsm)),
            ("pid_4sc", lambda: pyrf.pid_4sc(r_mms, b_gsm, p_mms)),
            ("pvi_4sc", lambda: pyrf.pvi_4sc(b_gsm)),
            ("c_4_v", lambda: pyrf.c_4_v(r_gsm, list(r_mms[0].time.data[:4]))),
            ("c_4_v_xcorr", lambda: pyrf.c_4_v_xcorr(tint, b_gsm, r_mms)),
        ]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "same coordinate system"):
                    func()

    def test_four_sc_units_mismatch(self):
        # Positions in km and m, fields in nT and pT, errors not in the units
        # of their quantities: refused (they were accepted and labelled from
        # MMS1)
        r_mms, b_mms, v_mms, p_mms = self._inputs()
        r_m = [*r_mms[:3], (1e3 * r_mms[3]).assign_attrs(r_mms[3].attrs, UNITS="m")]
        b_pt = [*b_mms[:2], (1e3 * b_mms[2]).assign_attrs(UNITS="pT"), b_mms[3]]
        v_kms = [v.assign_attrs(UNITS="km/s") for v in v_mms]
        p_npa = [p.assign_attrs(UNITS="nPa") for p in p_mms]
        err_v = [v.assign_attrs(UNITS="m/s") for v in v_kms]
        tint = [str(r_mms[0].time.data[0]), str(r_mms[0].time.data[-1])]

        for name, func in [
            ("c_4_k", lambda: pyrf.c_4_k(r_m)),
            ("c_4_r", lambda: pyrf.c_4_r(r_m)),
            ("c_4_grad", lambda: pyrf.c_4_grad(r_mms, b_pt)),
            ("c_4_j", lambda: pyrf.c_4_j(r_m, b_mms)),
            ("pvi_4sc", lambda: pyrf.pvi_4sc(b_pt)),
            (
                "pid_4sc_err",
                lambda: pyrf.pid_4sc_err(r_mms, v_kms, p_npa, err_v, p_npa),
            ),
            ("c_4_v", lambda: pyrf.c_4_v(r_m, list(r_mms[0].time.data[:4]))),
            ("c_4_v_xcorr", lambda: pyrf.c_4_v_xcorr(tint, b_pt, r_mms)),
            ("c_4_v_xcorr r", lambda: pyrf.c_4_v_xcorr(tint, b_mms, r_m)),
        ]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "different UNITS"):
                    func()

    def test_four_sc_units_km(self):
        # c_4_v and c_4_v_xcorr give km/s for positions in km
        r_mms, b_mms, _, _ = self._inputs()
        r_m = [(1e3 * r).assign_attrs(r.attrs, UNITS="m") for r in r_mms]
        times = list(r_mms[0].time.data[:4])

        with self.assertWarnsRegex(UserWarning, "r_xyz is assumed in km"):
            pyrf.c_4_v(r_m, times)

        tint = [str(r_mms[0].time.data[2]), str(r_mms[0].time.data[5])]

        # The units checked first, before the interval (4 samples) is refused
        with self.assertWarnsRegex(UserWarning, "r_mms is assumed in km"):
            with self.assertRaisesRegex(ValueError, "at least 5 samples"):
                pyrf.c_4_v_xcorr(tint, b_mms, r_m, max_lag=0.0)


class FkPowerSpectrumAmpereTestCase(unittest.TestCase):
    @staticmethod
    def _plane_wave(k_xyz, a_1, a_2, f_w=1.0, n_t=2048, f_s=32.0):
        # B = A1 cos(phi) + A2 sin(phi) (nT), phi = k . x - w t, at x = 0, and
        # mu0 J = curl B = k x (-A1 sin(phi) + A2 cos(phi)) (k in 1/m, J in
        # nA/m^2); background field along z
        time = generate_timeline(f_s, n_t)
        phi = -2 * np.pi * f_w * np.arange(n_t) / f_s
        a_1, a_2, k_xyz = [np.asarray(x, dtype=np.float64) for x in [a_1, a_2, k_xyz]]
        b_data = np.outer(np.cos(phi), a_1) + np.outer(np.sin(phi), a_2)
        j_data = np.outer(-np.sin(phi), np.cross(k_xyz, a_1))
        j_data += np.outer(np.cos(phi), np.cross(k_xyz, a_2))
        j_data /= constants.mu_0
        attrs = {"COORDINATE_SYSTEM": "gse"}
        b_xyz = pyrf.ts_vec_xyz(time, b_data, {"UNITS": "nT", **attrs})
        j_xyz = pyrf.ts_vec_xyz(time, j_data, {"UNITS": "nA/m^2", **attrs})
        b_bgd = pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 20.0], (n_t, 1)), attrs)
        tint = [str(time[n_t // 4]), str(time[3 * n_t // 4 - 1])]
        return j_xyz, b_xyz, b_bgd, tint

    def test_fk_power_spectrum_ampere_values(self):
        # Linearly and circularly polarised waves along k = 2e-6 (0.6, -0.48,
        # 0.64) 1/m and along -k: the power-weighted wave vector is k (its
        # direction from Ampere's law, its sign that of the propagation),
        # k_para its z component, at the frequency of the wave (1 Hz), to the
        # bin width (2e-8 1/m with k_max = 4e-6 1/m and 400 bins)
        k_xyz = 2e-6 * np.array([0.6, -0.48, 0.64])
        a_1 = np.array([0.8, 1.0, 0.0])
        a_2 = np.cross(k_xyz, a_1) / np.linalg.norm(k_xyz)

        for sign, amp_2 in [(1.0, 0.0), (-1.0, 0.0), (1.0, 1.0)]:
            with self.subTest(sign=sign, circular=amp_2):
                inputs = self._plane_wave(sign * k_xyz, a_1, amp_2 * a_2)
                result = pyrf.fk_power_spectrum_ampere(*inputs, num_k=400, k_max=4e-6)
                k_avg = [result.attrs[f"k_{c}_avg"] for c in "xyz"]

                np.testing.assert_allclose(k_avg, sign * k_xyz, atol=2e-8)
                self.assertAlmostEqual(
                    result.attrs["k_para_avg"], sign * k_xyz[2], delta=2e-8
                )
                self.assertAlmostEqual(result.attrs["f_avg"], 1.0, delta=0.05)
                self.assertEqual(result.k_x.attrs["UNITS"], "1/m")

    def test_fk_power_spectrum_ampere_options(self):
        # The current in A/m^2 gives the same spectrum; the power of E (here
        # 2 B) instead of B the same maps; a k_max below |k| leaves the wave
        # out of the wave-number maps;
        # B and J in different coordinate systems refused; no wave, no map
        # (a given k_max: the frequencies without power give large |k|); 201
        # bins, so that the wave is not on an edge of the bins, where rounding
        # moves it to the next bin
        k_xyz = 2e-6 * np.array([0.6, -0.48, 0.64])
        j_xyz, b_xyz, b_bgd, tint = self._plane_wave(k_xyz, [0.8, 1.0, 0.0], [0.0] * 3)
        options = {"num_k": 201, "k_max": 1e-5}
        ref = pyrf.fk_power_spectrum_ampere(j_xyz, b_xyz, b_bgd, tint, **options)

        # The current in A/m^2: the same power-weighted averages
        j_si = (1e-9 * j_xyz).assign_attrs(UNITS="A/m^2")
        result = pyrf.fk_power_spectrum_ampere(j_si, b_xyz, b_bgd, tint, **options)

        for name, value in ref.attrs.items():
            self.assertAlmostEqual(result.attrs[name], value, delta=1e-12 * abs(value))

        result = pyrf.fk_power_spectrum_ampere(
            j_xyz, b_xyz, b_bgd, tint, e_xyz=2.0 * b_xyz, **options
        )
        np.testing.assert_allclose(
            np.nan_to_num(result.k_x_f.data), np.nan_to_num(ref.k_x_f.data), rtol=1e-12
        )

        # (an odd number of times in the interval: the last left out)
        tint_odd = [tint[0], str(j_xyz.time.data[3 * len(j_xyz) // 4])]
        result = pyrf.fk_power_spectrum_ampere(
            j_xyz, b_xyz, b_bgd, tint_odd, num_k=200, k_max=1e-6, df=0.25
        )
        self.assertTrue(np.all(np.isnan(result.k_mag_f.sel(f=1.0).data)))
        self.assertAlmostEqual(float(result.k_mag[-1]), 1e-6 * (1 - 0.5 / 200))

        with self.assertRaisesRegex(ValueError, "same coordinate system"):
            pyrf.fk_power_spectrum_ampere(
                j_xyz, b_xyz.assign_attrs(COORDINATE_SYSTEM="gsm"), b_bgd, tint
            )

        with self.assertRaisesRegex(ValueError, "no finite wave vector"):
            pyrf.fk_power_spectrum_ampere(j_xyz, 0.0 * b_xyz, b_bgd, tint)

    def test_fk_power_spectrum_ampere_odd_length(self):
        # An odd number of samples (the wavelet transform leaves the last
        # out) and an interval of an even number of times ending on the last:
        # the spectrum of the interval ending a sample earlier, to rounding
        # (the wavelet transforms of two calls can differ in the last bits)
        k_xyz = 2e-6 * np.array([0.6, -0.48, 0.64])
        j_xyz, b_xyz, b_bgd, _ = self._plane_wave(
            k_xyz, [0.8, 1.0, 0.0], [0.0] * 3, n_t=1001
        )
        time = j_xyz.time.data
        options = {"num_k": 201, "k_max": 1e-5}
        result = pyrf.fk_power_spectrum_ampere(
            j_xyz, b_xyz, b_bgd, [str(time[251]), str(time[-1])], **options
        )
        expected = pyrf.fk_power_spectrum_ampere(
            j_xyz, b_xyz, b_bgd, [str(time[251]), str(time[-2])], **options
        )
        xr.testing.assert_allclose(result, expected, rtol=1e-12)

        for name, value in expected.attrs.items():
            self.assertAlmostEqual(result.attrs[name], value, delta=1e-12 * abs(value))


class StDiffTestCase(unittest.TestCase):
    def test_st_diff_values(self):
        # Field B0 + A (r - V t), with A symmetric of eigenvectors l, m, n
        # (the MDD frame): the velocity along l, m and n is that of V; for a
        # one-dimensional structure (gradient along n only), along n
        rng = np.random.default_rng(0)
        lmn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        lmn[:, 2] = np.cross(lmn[:, 0], lmn[:, 1])
        v_xyz = np.array([100.0, -50.0, 20.0])
        b_0 = np.array([5.0, -3.0, 20.0])
        r_sc = 10.0 * rng.normal(size=(4, 3))
        time = generate_timeline(1.0, 10)
        t_s = np.arange(10.0)

        for g_lmn, comps in [([0.3, 0.1, 0.5], [0, 1, 2]), ([0.0, 0.0, 0.5], [2])]:
            a_mat = lmn @ np.diag(g_lmn) @ lmn.T
            r_mms = [pyrf.ts_vec_xyz(time, np.tile(r, (10, 1))) for r in r_sc]
            b_mms = [
                pyrf.ts_vec_xyz(time, b_0 + (r - t_s[:, None] * v_xyz) @ a_mat.T)
                for r in r_sc
            ]

            v_str = pyrf.st_diff(r_mms, b_mms, lmn)

            np.testing.assert_allclose(
                v_str.data[:, comps], np.tile(lmn.T @ v_xyz, (10, 1))[:, comps]
            )
            self.assertEqual(v_str.attrs["COORDINATE_SYSTEM"], "lmn")

    def test_st_diff_frame_per_time(self):
        # Frame at each time (time, 3, 3): the velocity along its columns at
        # each time, here the frame of the structure with its columns permuted
        # and of opposite signs from one time to the next
        rng = np.random.default_rng(0)
        lmn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        lmn[:, 2] = np.cross(lmn[:, 0], lmn[:, 1])
        v_xyz = np.array([100.0, -50.0, 20.0])
        r_sc = 10.0 * rng.normal(size=(4, 3))
        time = generate_timeline(1.0, 10)
        t_s = np.arange(10.0)
        a_mat = lmn @ np.diag([0.3, 0.1, 0.5]) @ lmn.T
        r_mms = [pyrf.ts_vec_xyz(time, np.tile(r, (10, 1))) for r in r_sc]
        b_mms = [
            pyrf.ts_vec_xyz(time, (r - t_s[:, None] * v_xyz) @ a_mat.T) for r in r_sc
        ]
        frames = np.stack(
            [lmn[:, np.roll([0, 1, 2], i)] * (-1) ** i for i in range(10)]
        )

        v_str = pyrf.st_diff(r_mms, b_mms, frames)

        np.testing.assert_allclose(v_str.data, np.einsum("tik,i->tk", frames, v_xyz))

        with self.assertRaisesRegex(ValueError, "lmn must be"):
            pyrf.st_diff(r_mms, b_mms, frames[:5])


class StartTestCase(unittest.TestCase):
    def test_start_input_type(self):
        self.assertIsNotNone(pyrf.start(generate_ts(64.0, 100, tensor_order=0)))
        self.assertIsNotNone(pyrf.start(generate_ts(64.0, 100, tensor_order=1)))
        self.assertIsNotNone(pyrf.start(generate_ts(64.0, 100, tensor_order=2)))

        # TypeError and ValueError, one call per check
        with self.assertRaises(TypeError):
            pyrf.start(0)

        with self.assertRaises(TypeError):
            pyrf.start(generate_timeline(64.0, 100))

        not_time = xr.DataArray(np.ones(3), coords=[np.arange(3.0)], dims=["x"])
        with self.assertRaisesRegex(ValueError, "time series"):
            pyrf.start(not_time)

    def test_start_output(self):
        result = pyrf.start(generate_ts(64.0, 100, tensor_order=0))
        self.assertIsInstance(result, np.float64)
        self.assertEqual(
            np.datetime64(int(result * 1e9), "ns"),
            np.datetime64("2019-01-01T00:00:00.000"),
        )

    def test_start_end_unix(self):
        # start and end are the unix times of datetime642unix (ns / 1e9, not
        # ns * 1e-9: different in the last digit for about 40 % of the times),
        # and start takes a Dataset as end
        rng = np.random.default_rng(7)
        t_0 = np.datetime64("2015-09-01T00:00:00", "ns")
        offsets = rng.integers(0, 10 * 365 * 86400 * 10**9, 200)

        for offset in offsets:
            time = t_0 + np.array([offset, offset + 10**9]).astype("timedelta64[ns]")
            inp = xr.DataArray(np.zeros(2), coords=[time], dims=["time"])
            self.assertEqual(pyrf.start(inp), pyrf.datetime642unix(time)[0])
            self.assertEqual(pyrf.end(inp), pyrf.datetime642unix(time)[1])

        vdf = generate_vdf(64.0, 10, [32, 32, 16])
        unix = pyrf.datetime642unix(vdf.time.data)
        self.assertEqual(pyrf.start(vdf), unix[0])
        self.assertEqual(pyrf.end(vdf), unix[-1])


class TimeHelpersTestCase(unittest.TestCase):
    # The time conversions of pyrfu/_core/time.py
    @property
    def module(self):
        return sys.modules["pyrfu._core.time"]

    def test_seconds_exact(self):
        # The exact steps in ns divided by 1e9 (correctly rounded): * 1e-9
        # differs in the last digit for some steps
        rng = np.random.default_rng(3)
        t_0 = np.datetime64("2019-01-01", "ns")
        steps = rng.integers(0, 10**12, 1000)
        time = t_0 + steps.astype("timedelta64[ns]")
        np.testing.assert_array_equal(self.module._seconds(time, t_0), steps / 1e9)
        self.assertTrue(np.any(steps * 1e-9 != steps / 1e9))

        # Any unit, str, NaT
        time_us = time.astype("datetime64[us]")
        np.testing.assert_array_equal(
            self.module._seconds(time_us, "2019-01-01"),
            (time_us - t_0) / np.timedelta64(1, "s"),
        )
        self.assertTrue(np.isnan(self.module._seconds(np.datetime64("NaT", "ns"), t_0)))

    def test_unix_and_ns(self):
        time = np.array(["1970-01-01T00:00:01.5", "NaT"], dtype="datetime64[ms]")
        np.testing.assert_array_equal(self.module._unix(time), [1.5, np.nan])
        self.assertEqual(self.module._ns(time[:1])[0], 1_500_000_000)

    def test_timedelta_and_datetime64(self):
        # To the nearest ns (0.0157 s: 15700000, not 15699999), NaT for NaN
        result = self.module._timedelta([0.0157, -0.0157, np.nan])
        self.assertEqual(result[0], np.timedelta64(15_700_000, "ns"))
        self.assertEqual(result[1], np.timedelta64(-15_700_000, "ns"))
        self.assertTrue(np.isnat(result[2]))
        self.assertEqual(self.module._timedelta(6.5e-5), np.timedelta64(65, "us"))
        self.assertEqual(
            self.module._datetime64(1.5), np.datetime64("1970-01-01T00:00:01.5", "ns")
        )


class TEvalTestCase(unittest.TestCase):
    def test_t_eval(self):
        # The first sample at or after each target time, with any dimensions
        # (e.g. the FGM represent_vec_tot, a tensor) and the coordinates and
        # attributes of the input
        time = generate_timeline(1.0, 10)
        targets = time[[0, 2]] + np.timedelta64(500, "ms")
        vector = xr.DataArray(
            np.arange(30.0).reshape(10, 3),
            coords=[time, ["x", "y", "z"]],
            dims=["time", "represent_vec_tot"],
            attrs={"UNITS": "nT"},
        )
        tensor = pyrf.ts_tensor_xyz(time, np.arange(90.0).reshape(10, 3, 3))

        result = pyrf.t_eval(vector, targets)
        np.testing.assert_array_equal(result.time.data, targets)
        np.testing.assert_array_equal(result.data, vector.data[[1, 3]])
        self.assertTupleEqual(result.dims, vector.dims)
        np.testing.assert_array_equal(result.represent_vec_tot.data, ["x", "y", "z"])
        self.assertDictEqual(result.attrs, {"UNITS": "nT"})

        result = pyrf.t_eval(tensor, list(time[[0, 9]]))
        np.testing.assert_array_equal(result.data, tensor.data[[0, 9]])

        with self.assertRaisesRegex(IndexError, "after the last sample"):
            pyrf.t_eval(vector, time[[9]] + np.timedelta64(1, "s"))


@ddt
class TsAppendTestCase(unittest.TestCase):
    def test_ts_append_units(self):
        # Time series in different units (labelled with the first ones): an
        # empty input or None is still accepted
        time = generate_timeline(64.0, 6)
        b_nt = pyrf.ts_scalar(time[:3], np.ones(3), attrs={"UNITS": "nT"})
        b_t = pyrf.ts_scalar(time[3:], 1e-9 * np.ones(3), attrs={"UNITS": "T"})

        with self.assertRaisesRegex(ValueError, "different UNITS"):
            pyrf.ts_append(b_nt, b_t)

        self.assertIs(pyrf.ts_append(None, b_t), b_t)

    def test_ts_append_skymap(self):
        # Skymaps refused, with the routine that appends them
        vdf = generate_vdf(64.0, 4, [32, 32, 16])

        with self.assertRaisesRegex(TypeError, r"pyrf\.dist_append"):
            pyrf.ts_append(vdf, vdf)

    def test_ts_append_spectra(self):
        # Spectra with different energies: each time keeps its energies, as
        # pyrf.ts_spectr
        time = generate_timeline(64.0, 6)
        energy = 10.0 * 1.3 ** np.arange(4)
        data = np.arange(24.0).reshape(6, 4)
        attrs = {"UNITS": "keV/(cm^2 s sr keV)", "DELTA": np.arange(3.0)}
        spec0 = pyrf.ts_spectr(time[:3], energy, data[:3], attrs=attrs)
        spec1 = pyrf.ts_spectr(time[3:], energy + 0.5, data[3:], attrs=attrs)
        spec0.energy.attrs = {"UNITS": "eV"}

        result = pyrf.ts_append(spec0, spec1)
        self.assertIsInstance(result, xr.Dataset)
        np.testing.assert_array_equal(result.data.data, data)
        np.testing.assert_array_equal(result.time.data, time)
        np.testing.assert_allclose(result.energy.data[:, 0], [10.0] * 3 + [10.5] * 3)
        self.assertEqual(result.energy.attrs, {"UNITS": "eV"})
        self.assertEqual(result.data.attrs["UNITS"], attrs["UNITS"])

        # A ts_spectr Dataset appended to a spectrum, and back to one table
        alternating = np.tile(energy, (6, 1))
        alternating[1::2] += 0.5
        dataset = pyrf.ts_spectr(time, alternating, data)
        result = pyrf.ts_append(
            dataset, pyrf.ts_spectr(time + np.timedelta64(1, "s"), energy, data)
        )
        self.assertIsInstance(result, xr.Dataset)
        self.assertEqual(result.energy.shape, (12, 4))
        np.testing.assert_allclose(result.energy.data[6:], np.tile(energy, (6, 1)))

        # A Dataset whose times all have the table of the other input: back to
        # a DataArray
        table_a = dataset.isel(time=[0, 2, 4])
        result = pyrf.ts_append(
            table_a, pyrf.ts_spectr(time + np.timedelta64(1, "s"), energy, data)
        )
        self.assertIsInstance(result, xr.DataArray)
        np.testing.assert_allclose(result.energy.data, energy)
        self.assertEqual(result.shape, (9, 4))

        same = pyrf.ts_spectr(time[:3], energy + 0.5, data[:3], attrs=attrs)
        result = pyrf.ts_append(same, spec1)
        self.assertIsInstance(result, xr.DataArray)
        np.testing.assert_allclose(result.energy.data, energy + 0.5)

        # Identical axes, and non-numeric ones: unchanged (first input's)
        vec0 = generate_ts(64.0, 3, tensor_order=1)
        vec1 = generate_ts(64.0, 3, tensor_order=1)
        vec1 = vec1.assign_coords(time=vec1.time.data + np.timedelta64(1, "s"))
        result = pyrf.ts_append(vec0, vec1)
        self.assertIsInstance(result, xr.DataArray)
        np.testing.assert_array_equal(
            result[result.dims[1]].data, vec0[vec0.dims[1]].data
        )

    @data(
        generate_ts(64.0, 100, tensor_order=0),
        generate_ts(64.0, 100, tensor_order=1),
        generate_ts(64.0, 100, tensor_order=2),
    )
    def test_ts_append_output(self, value):
        value.attrs = {
            "bazinga": "This is my spot!!",
            "I AM GROOT": "I AM STEVE ROGERS",
            "random": np.random.random(100),
        }
        value.time.attrs = {
            "bazinga": "This is my spot!!",
            "I AM GROOT": "I AM STEVE ROGERS",
            "random": np.random.random(100),
        }

        result = pyrf.ts_append(None, value)
        self.assertIsInstance(result, xr.DataArray)
        self.assertEqual(result.ndim, value.ndim)

        result = pyrf.ts_append(value, value)
        self.assertIsInstance(result, xr.DataArray)
        self.assertEqual(result.ndim, value.ndim)

    @staticmethod
    def _series(start, n_t):
        time = np.datetime64(start, "ns") + np.arange(n_t) * np.timedelta64(1, "s")
        inp = pyrf.ts_scalar(
            time,
            np.arange(n_t, dtype=np.float64),
            attrs={
                "delta": np.full((n_t, 2), float(n_t)),
                "vec": np.arange(n_t) + 10 * n_t,
                "scalar": np.array(1.0),
                "table": np.arange(4.0),
                "name": "test",
            },
        )
        inp.time.attrs = {"delta": np.full(n_t, n_t), "UNITS": "ns"}
        return inp

    def test_ts_append_attrs(self):
        # Time-dependent array attributes appended along the time (also 2-D
        # ones), the others kept
        for n_1 in [5, 3]:
            inp0 = self._series("2019-01-01T00:00:00", 5)
            inp1 = self._series("2019-01-01T00:00:05", n_1)
            result = pyrf.ts_append(inp0, inp1)

            self.assertEqual(len(result.time), 5 + n_1)
            np.testing.assert_array_equal(
                result.attrs["delta"],
                np.vstack([np.full((5, 2), 5.0), np.full((n_1, 2), float(n_1))]),
            )
            np.testing.assert_array_equal(
                result.attrs["vec"],
                np.hstack([np.arange(5) + 50, np.arange(n_1) + 10 * n_1]),
            )
            self.assertEqual(result.attrs["scalar"].shape, ())
            np.testing.assert_array_equal(result.attrs["table"], np.arange(4.0))
            self.assertEqual(result.attrs["name"], "test")
            np.testing.assert_array_equal(
                result.time.attrs["delta"],
                np.hstack([np.full(5, 5), np.full(n_1, n_1)]),
            )
            self.assertEqual(result.time.attrs["UNITS"], "ns")

    def test_ts_append_bin_attrs(self):
        # The per-bin attributes are kept whatever their length (4 channels and
        # 4 times here), as in time_clip
        inp0 = self._series("2019-01-01T00:00:00", 4)
        inp1 = self._series("2019-01-01T00:00:04", 4)

        for inp in [inp0, inp1]:
            inp.attrs["energy0"] = np.arange(4.0)
            inp.attrs["delta_energy_minus"] = np.ones(4)

        result = pyrf.ts_append(inp0, inp1)
        for key in ["energy0", "delta_energy_minus"]:
            np.testing.assert_array_equal(result.attrs[key], inp0.attrs[key])

        self.assertEqual(result.attrs["vec"].shape, (8,))

    def test_ts_append_attrs_missing(self):
        # A per-time attribute only in the first input, or with other times
        # in the second, is left out (as dist_append), not kept at the length
        # of the first input; the per-bin attributes are kept
        inp0 = self._series("2019-01-01T00:00:00", 5)
        inp1 = self._series("2019-01-01T00:00:05", 3)
        del inp1.attrs["vec"]
        inp1.attrs["delta"] = np.ones((4, 2))
        result = pyrf.ts_append(inp0, inp1)

        self.assertNotIn("vec", result.attrs)
        self.assertNotIn("delta", result.attrs)
        np.testing.assert_array_equal(result.attrs["table"], np.arange(4.0))
        self.assertEqual(len(inp0.attrs["vec"]), 5)

    def test_ts_append_none(self):
        # None for two None (the start of an accumulation loop), as documented
        inp = self._series("2019-01-01T00:00:00", 5)

        self.assertIsNone(pyrf.ts_append(None, None))
        self.assertIs(pyrf.ts_append(None, inp), inp)
        self.assertIs(pyrf.ts_append(inp, None), inp)


@ddt
class TimeClipTestCase(unittest.TestCase):
    @data("2019-01-01T00:00:00.312", [1.0, 2.0])
    def test_time_clip_input(self, value):
        with self.assertRaises(TypeError):
            pyrf.time_clip(generate_ts(64.0, 100), value)

    @data(generate_ts(64.0, 100), generate_vdf(64.0, 100, (32, 32, 16)))
    def test_time_clip_output(self, value):
        result = pyrf.time_clip(
            value, ["2019-01-01T00:00:00.312", "2019-01-01T00:00:00.468"]
        )
        self.assertIsInstance(result, type(value))

        result = pyrf.time_clip(
            value,
            [
                np.datetime64("2019-01-01T00:00:00.312"),
                np.datetime64("2019-01-01T00:00:00.468"),
            ],
        )
        self.assertIsInstance(result, type(value))

        result = pyrf.time_clip(value, generate_ts(64.0, 20))
        self.assertIsInstance(result, type(value))

    def test_time_clip_values(self):
        time = generate_timeline(10.0, 20)
        data_ = np.arange(60.0).reshape(20, 3)
        tint = time[[5, 12]]

        # Dimension without coordinate
        inp = xr.DataArray(data_, coords={"time": time}, dims=["time", "comp"])
        result = pyrf.time_clip(inp, tint)
        np.testing.assert_array_equal(result.data, data_[5:13])
        np.testing.assert_array_equal(result.time.data, time[5:13])

        # Non-dimension coordinates are kept and clipped
        inp = inp.assign_coords(
            comp=["x", "y", "z"],
            r_xyz=(("time", "comp"), -data_),
            label=("comp", ["a", "b", "c"]),
        )
        inp.time.attrs["UNITS"] = "ns"
        result = pyrf.time_clip(inp, tint)
        np.testing.assert_array_equal(result.r_xyz.data, -data_[5:13])
        np.testing.assert_array_equal(result.label.data, ["a", "b", "c"])
        np.testing.assert_array_equal(result.comp.data, ["x", "y", "z"])
        self.assertEqual(result.time.attrs["UNITS"], "ns")

        # Time is not the first dimension
        result = pyrf.time_clip(inp.transpose("comp", "time"), tint)
        np.testing.assert_array_equal(result.data, data_[5:13].T)

        # Strings and time series intervals
        result = pyrf.time_clip(inp, [str(t) for t in tint])
        np.testing.assert_array_equal(result.data, data_[5:13])
        result = pyrf.time_clip(inp, inp[5:13])
        np.testing.assert_array_equal(result.data, data_[5:13])

    def test_time_clip_outside(self):
        # The times before and after the interval (its ends excluded), the
        # complement of the clip; the per-time attributes of a distribution
        # selected likewise, its per-bin ones not
        time = generate_timeline(10.0, 20)
        data_ = np.arange(60.0).reshape(20, 3)
        inp = pyrf.ts_vec_xyz(time, data_)
        tint = time[[5, 12]]

        result = pyrf.time_clip(inp, tint, outside=True)
        np.testing.assert_array_equal(result.time.data, time[np.r_[0:5, 13:20]])
        np.testing.assert_array_equal(result.data, data_[np.r_[0:5, 13:20]])
        inside = pyrf.time_clip(inp, tint)
        self.assertEqual(len(result.time) + len(inside.time), 20)

        vdf = generate_vdf(64.0, 32, (32, 32, 16), energy01=True)
        vdf.attrs["delta_theta_minus"] = np.full(32, 5.625)
        result = pyrf.time_clip(vdf, vdf.time.data[[3, 10]], outside=True)
        keep = np.r_[0:3, 11:32]
        np.testing.assert_array_equal(result.time.data, vdf.time.data[keep])
        np.testing.assert_array_equal(
            result.attrs["esteptable"], vdf.attrs["esteptable"][keep]
        )
        np.testing.assert_array_equal(
            result.attrs["delta_theta_minus"], np.full(32, 5.625)
        )

    def test_time_clip_dataset(self):
        time = generate_timeline(10.0, 20)
        energy = np.arange(4.0)
        data_ = np.arange(80.0).reshape(20, 4)
        delta = np.arange(40.0).reshape(20, 2)

        # A non-dimension coordinate
        inp = xr.Dataset(
            {"x": (("time", "energy"), data_), "y": ("energy", -energy)},
            coords={"energy": energy, "time": time, "r": ("time", -data_[:, 0])},
            attrs={"delta": delta, "scalar": np.array(1.0), "name": "test"},
        )
        result = pyrf.time_clip(inp, time[[5, 12]])
        np.testing.assert_array_equal(result.time.data, time[5:13])
        np.testing.assert_array_equal(result.energy.data, energy)
        np.testing.assert_array_equal(result.r.data, -data_[5:13, 0])
        np.testing.assert_array_equal(result.x.data, data_[5:13])
        np.testing.assert_array_equal(result.y.data, -energy)

        # Time dependent attributes are clipped, the caller's are unchanged
        np.testing.assert_array_equal(result.attrs["delta"], delta[5:13])
        self.assertEqual(result.attrs["scalar"], 1.0)
        self.assertEqual(result.attrs["name"], "test")
        self.assertEqual(inp.attrs["delta"].shape, (20, 2))

    def test_time_clip_distribution_attrs(self):
        # The per-time attributes of a distribution are clipped, its per-bin
        # ones are not, whatever their length: 32 times, 32 energy channels
        # and per-bin widths of 32
        vdf = generate_vdf(64.0, 32, (32, 32, 16), energy01=True)
        widths = np.random.random((32, 32))
        vdf.attrs = {
            **vdf.attrs,
            "delta_energy_minus": widths,
            "delta_time_plus": np.arange(32.0),
            "delta_phi_minus": np.ones((32, 32)),
            "delta_theta_minus": np.full(32, 5.625),
            "delta_pitchangle_minus": np.full(32, 7.5),
            "label": np.arange(32.0),
        }
        result = pyrf.time_clip(vdf, vdf.time.data[[3, 10]])
        self.assertEqual(len(result.time), 8)

        for key in ["esteptable", "delta_energy_minus", "delta_time_plus"]:
            np.testing.assert_array_equal(result.attrs[key], vdf.attrs[key][3:11])

        self.assertEqual(result.attrs["delta_phi_minus"].shape, (8, 32))

        for key in [
            "energy0",
            "energy1",
            "delta_theta_minus",
            "delta_pitchangle_minus",
        ]:
            np.testing.assert_array_equal(result.attrs[key], vdf.attrs[key])

        # Other attributes: by their length, as before
        np.testing.assert_array_equal(result.attrs["label"], np.arange(3.0, 11.0))

        # Energy widths per channel (EIS, (energy,)) are not clipped
        vdf.attrs["delta_energy_minus"] = np.arange(32.0)
        result = pyrf.time_clip(vdf, vdf.time.data[[3, 10]])
        np.testing.assert_array_equal(
            result.attrs["delta_energy_minus"], np.arange(32.0)
        )

    def test_time_clip_tuple_datetime(self):
        # A tuple, and datetime.datetime values, as a list of datetime64
        inp = generate_ts(64.0, 100)
        start, stop = inp.time.data[[10, 20]]
        expected = pyrf.time_clip(inp, [start, stop])

        for tint in [
            (start, stop),
            [
                t.astype("datetime64[us]").astype(datetime.datetime)
                for t in [start, stop]
            ],
            tuple(pyrf.datetime642iso8601(np.array([start, stop]))),
        ]:
            xr.testing.assert_identical(pyrf.time_clip(inp, tint), expected)


class TsConvolveTestCase(unittest.TestCase):
    def setUp(self):
        self.time = generate_timeline(1.0, 6)
        self.kernel = np.ones(3) / 3
        # Moving average of 0, 1, 0, 1, 0, 1 with the edges extended
        self.average = np.array([1.0, 1.0, 2.0, 1.0, 2.0, 2.0]) / 3

    def test_ts_convolve_scalar(self):
        for dtype in [np.int64, np.float64]:
            inp = pyrf.ts_scalar(
                self.time, np.array([0, 1, 0, 1, 0, 1], dtype=dtype), {"UNITS": "1"}
            )
            result = pyrf.ts_convolve(inp, self.kernel)

            # Integers are not truncated
            self.assertEqual(result.dtype, np.float64)
            np.testing.assert_allclose(result.data, self.average)
            np.testing.assert_array_equal(result.time.data, self.time)
            self.assertEqual(result.attrs["UNITS"], "1")

        # The precision of floats is kept
        result = pyrf.ts_convolve(inp.astype(np.float32), self.kernel)
        self.assertEqual(result.dtype, np.float32)

    def test_ts_convolve_vector(self):
        data = np.outer([0, 1, 0, 1, 0, 1], [1, 2, -3])
        inp = pyrf.ts_vec_xyz(self.time, data)
        result = pyrf.ts_convolve(inp, self.kernel)

        np.testing.assert_array_equal(result.comp.data, inp.comp.data)
        np.testing.assert_allclose(result.data, np.outer(self.average, [1, 2, -3]))

    def test_ts_convolve_mode(self):
        inp = pyrf.ts_scalar(self.time, np.array([0, 1, 0, 1, 0, 1]))
        result = pyrf.ts_convolve(inp, self.kernel, mode="constant")

        np.testing.assert_allclose(result.data[[0, -1]], [1.0 / 3, 1.0 / 3])

    def test_ts_convolve_input(self):
        with self.assertRaises(TypeError):
            pyrf.ts_convolve(np.arange(6.0), self.kernel)

        with self.assertRaises(ValueError):
            pyrf.ts_convolve(xr.DataArray(np.arange(6.0), dims=["x"]), self.kernel)

        with self.assertRaises(ValueError):
            pyrf.ts_convolve(generate_ts(1.0, 6, tensor_order=2), self.kernel)


@ddt
class TsTimeTestCase(unittest.TestCase):
    def test_ts_skymap_input_type(self):
        # A single datetime64 raises TypeError
        with self.assertRaises(TypeError):
            pyrf.ts_time(np.datetime64("1789-07-14T00:00:00.000000000"), {})

    @data(generate_timeline(64.0, 100, dtype=np.int64))
    def test_ts_time_inpu_datatype(self, timeline):
        with self.assertRaises(TypeError):
            pyrf.ts_time(timeline, {})

    @data(
        generate_timeline(64.0, 100, dtype=np.float64) / 1e9,
        generate_timeline(64.0, 100, dtype=np.datetime64),
    )
    def test_ts_time_output(self, timeline):
        result = pyrf.ts_time(timeline, {})
        self.assertIsInstance(result, xr.DataArray)

    def test_ts_time_rounded(self):
        # Rounded to the ns: 6.5e-5 * 1e9 = 64999.99999999999 gives 65 000 ns
        result = pyrf.ts_time(np.array([6.5e-5, 1.1]))
        expected = np.array([65000, 1_100_000_000]).astype("datetime64[ns]")
        np.testing.assert_array_equal(result.data, expected)

    @data(np.float32, np.float16)
    def test_ts_time_float_types(self, dtype):
        # Float types other than float64
        result = pyrf.ts_time(np.array([1.5, 2.0], dtype=dtype))
        np.testing.assert_array_equal(
            result.data,
            np.array([1_500_000_000, 2_000_000_000]).astype("datetime64[ns]"),
        )

    @data("datetime64[us]", "datetime64[ms]", "datetime64[s]")
    def test_ts_time_datetime64_units(self, dtype):
        # datetime64 in another unit than ns: converted to ns
        time = np.array(["2019-01-01T00:00:01", "2019-01-01T00:00:02"], dtype=dtype)
        result = pyrf.ts_time(time)
        self.assertEqual(result.dtype, np.dtype("datetime64[ns]"))
        np.testing.assert_array_equal(result.data, time.astype("datetime64[ns]"))


@ddt
class TsSkymapTestCase(unittest.TestCase):
    @data(
        (
            0,
            np.random.random((100, 32, 32, 16)),
            np.random.random((100, 32)),
            np.random.random((100, 32)),
            np.random.random(16),
        ),
        (
            generate_timeline(64.0, 100),
            0,
            np.random.random((100, 32)),
            np.random.random((100, 32)),
            np.random.random(16),
        ),
        (
            generate_timeline(64.0, 100),
            np.random.random((100, 32, 32, 16)),
            0,
            np.random.random((100, 32)),
            np.random.random(16),
        ),
        (
            generate_timeline(64.0, 100),
            np.random.random((100, 32, 32, 16)),
            np.random.random((100, 32)),
            0,
            np.random.random(16),
        ),
        (
            generate_timeline(64.0, 100),
            np.random.random((100, 32, 32, 16)),
            np.random.random((100, 32)),
            np.random.random((100, 32)),
            0,
        ),
    )
    @unpack
    def test_ts_skymap_input_type(self, time, data, energy, phi, theta):
        with self.assertRaises(TypeError):
            pyrf.ts_skymap(time, data, energy, phi, theta)

    @data(
        (0, np.random.random(32), np.zeros(100)),
        (np.random.random(32), 0, np.zeros(100)),
        (np.random.random(32), np.random.random(32), 0),
    )
    @unpack
    def test_ts_skymap_input_optionals(self, energy0, energy1, esteptable):
        with self.assertRaises(TypeError):
            pyrf.ts_skymap(
                generate_timeline(64.0, 100),
                np.random.random((100, 32, 32, 16)),
                np.random.random((100, 32)),
                np.random.random((100, 32)),
                np.random.random(16),
                energy0=energy0,
                energy1=energy1,
                esteptable=esteptable,
            )

    @data((0, None, None), (None, 0, None), (None, None, 0))
    @unpack
    def test_ts_skymap_input_attrs(self, attrs, glob_attrs, coords_attrs):
        with self.assertRaises(TypeError):
            pyrf.ts_skymap(
                generate_timeline(64.0, 100),
                np.random.random((100, 32, 32, 16)),
                np.random.random((100, 32)),
                np.random.random((100, 32)),
                np.random.random(16),
                attrs=attrs,
                glob_attrs=glob_attrs,
                coords_attrs=coords_attrs,
            )

    def test_ts_skymap_output_type(self):
        result = pyrf.ts_skymap(
            generate_timeline(64.0, 100),
            np.random.random((100, 32, 32, 16)),
            np.random.random((100, 32)),
            np.random.random((100, 32)),
            np.random.random(16),
        )
        self.assertIsInstance(result, xr.Dataset)

    def test_ts_skymap_output_shape(self):
        result = pyrf.ts_skymap(
            generate_timeline(64.0, 100),
            np.random.random((100, 32, 32, 16)),
            np.random.random((100, 32)),
            np.random.random((100, 32)),
            np.random.random(16),
        )
        self.assertEqual(result.data.ndim, 4)
        self.assertListEqual(list(result.data.shape), [100, 32, 32, 16])
        self.assertEqual(result.energy.ndim, 2)
        self.assertListEqual(list(result.energy.shape), [100, 32])
        self.assertEqual(result.phi.ndim, 2)
        self.assertListEqual(list(result.phi.shape), [100, 32])
        self.assertEqual(result.theta.ndim, 1)
        self.assertListEqual(list(result.theta.shape), [16])

    def test_ts_skymap_output_meta(self):
        result = pyrf.ts_skymap(
            generate_timeline(64.0, 100),
            np.random.random((100, 32, 32, 16)),
            np.random.random((100, 32)),
            np.random.random((100, 32)),
            np.random.random(16),
        )
        self.assertListEqual(
            list(result.attrs.keys()), ["energy0", "energy1", "esteptable"]
        )
        self.assertListEqual(
            list(result.attrs["energy0"].shape),
            [
                32,
            ],
        )
        self.assertListEqual(
            list(result.attrs["energy1"].shape),
            [
                32,
            ],
        )
        self.assertListEqual(
            list(result.attrs["esteptable"].shape),
            [
                100,
            ],
        )

        for k in result:
            self.assertEqual(result[k].attrs, {})

    def test_ts_skymap_phi_1d(self):
        # phi as (phi,): the same at all times, as (time, phi)
        time = generate_timeline(64.0, 5)
        args = (np.random.random((5, 32, 32, 16)), np.tile(np.arange(32.0), (5, 1)))
        phi = 5.625 + 11.25 * np.arange(32)
        result = pyrf.ts_skymap(time, *args, phi, np.arange(16.0))
        expected = pyrf.ts_skymap(time, *args, np.tile(phi, (5, 1)), np.arange(16.0))

        self.assertEqual(result.phi.dims, ("time", "idx1"))
        xr.testing.assert_identical(result, expected)

    def test_ts_skymap_energy_tables_step_one_first(self):
        # A step table starting with 1: the default tables are those of the
        # first time of each step
        energy = np.vstack([np.arange(1.0, 33.0), np.arange(2.0, 34.0)])
        result = pyrf.ts_skymap(
            generate_timeline(64.0, 2),
            np.random.random((2, 32, 32, 16)),
            energy,
            np.ones((2, 32)),
            np.arange(16.0),
            esteptable=np.array([1, 0], dtype=np.uint8),
        )
        np.testing.assert_array_equal(result.attrs["energy0"], energy[1])
        np.testing.assert_array_equal(result.attrs["energy1"], energy[0])

    def test_ts_skymap_energy_tables(self):
        energy = np.vstack([np.arange(1.0, 33.0), np.arange(2.0, 34.0)])
        args = (np.random.random((2, 32, 32, 16)), energy, np.ones((2, 32)))
        result = pyrf.ts_skymap(generate_timeline(64.0, 2), *args, np.arange(16.0))
        np.testing.assert_array_equal(result.attrs["energy0"], energy[0])
        np.testing.assert_array_equal(result.attrs["energy1"], energy[1])

        # A single time: one table
        result = pyrf.ts_skymap(
            generate_timeline(64.0, 1),
            *[arg[:1] for arg in args],
            np.arange(16.0),
        )
        self.assertEqual(result.data.shape, (1, 32, 32, 16))
        np.testing.assert_array_equal(result.attrs["energy0"], energy[0])
        np.testing.assert_array_equal(result.attrs["energy1"], energy[0])

        with self.assertRaisesRegex(TypeError, "energy1"):
            pyrf.ts_skymap(
                generate_timeline(64.0, 2), *args, np.arange(16.0), energy1=[1.0]
            )


@ddt
class TsScalarTestCase(unittest.TestCase):
    @data(
        (0.0, generate_data(100, tensor_order=0), {}),
        (generate_data(100, tensor_order=0), 0.0, {}),
        (
            generate_data(100, tensor_order=0),
            generate_data(100, tensor_order=0),
            "bazinga!!",
        ),
    )
    @unpack
    def test_ts_scalar_input_type(self, time, data, attrs):
        with self.assertRaises(TypeError):
            pyrf.ts_scalar(time, data, attrs=attrs)

    @data(
        generate_data(99, tensor_order=0),
        generate_data(100, tensor_order=random.randint(1, 3)),
    )
    def test_ts_scalar_input_shape(self, data):
        with self.assertRaises(ValueError):
            pyrf.ts_scalar(generate_timeline(64.0, 100), data)

    def test_ts_scalar_output_type(self):
        result = pyrf.ts_scalar(
            generate_timeline(64.0, 100), generate_data(100, tensor_order=0)
        )
        self.assertIsInstance(result, xr.DataArray)

    def test_ts_scalar_output_shape(self):
        result = pyrf.ts_scalar(
            generate_timeline(64.0, 100), generate_data(100, tensor_order=0)
        )
        self.assertEqual(result.ndim, 1)
        self.assertEqual(len(result), 100)

    def test_ts_scalar_dims(self):
        result = pyrf.ts_scalar(
            generate_timeline(64.0, 100), generate_data(100, tensor_order=0)
        )
        self.assertListEqual(list(result.dims), ["time"])

    def test_ts_scalar_meta(self):
        result = pyrf.ts_scalar(
            generate_timeline(64.0, 100), generate_data(100, tensor_order=0)
        )
        self.assertEqual(result.attrs["TENSOR_ORDER"], 0)

    def test_ts_scalar_attrs_unchanged(self):
        # TENSOR_ORDER is set in a copy of attrs: the caller's dict is unchanged
        attrs = {"UNITS": "nT"}
        out = pyrf.ts_scalar(generate_timeline(64.0, 100), np.ones((100,)), attrs=attrs)

        self.assertDictEqual(attrs, {"UNITS": "nT"})
        self.assertDictEqual(out.attrs, {"UNITS": "nT", "TENSOR_ORDER": 0})


@ddt
class TsSpectrTestCase(unittest.TestCase):
    @data(
        (0, np.random.random(10), np.random.random((100, 10)), "energy", None),
        (generate_timeline(64.0, 100), 0, np.random.random((100, 10)), "energy", None),
        (generate_timeline(64.0, 100), np.random.random(10), 0, "energy", None),
    )
    @unpack
    def test_ts_spectr_input_type(self, time, ener, data, comp_name, attrs):
        with self.assertRaises(TypeError):
            pyrf.ts_spectr(time, ener, data, comp_name, attrs)

    @data(
        (
            generate_timeline(64.0, 100),
            np.random.random(10),
            np.random.random(100),
            "energy",
            None,
        ),
        (
            generate_timeline(64.0, 100),
            np.random.random(10),
            np.random.random((98, 10)),
            "energy",
            None,
        ),
        (
            generate_timeline(64.0, 100),
            np.random.random((98, 10)),
            np.random.random((98, 10)),
            "energy",
            None,
        ),
        (
            generate_timeline(64.0, 100),
            np.random.random(10),
            np.random.random((100, 9)),
            "energy",
            None,
        ),
    )
    @unpack
    def test_ts_spectr_input_value(self, time, ener, data, comp_name, attrs):
        with self.assertRaises(ValueError):
            pyrf.ts_spectr(time, ener, data, comp_name, attrs)

    def test_ts_spectr_output(self):
        result = pyrf.ts_spectr(
            generate_timeline(64.0, 100),
            np.random.random(10),
            np.random.random((100, 10)),
        )
        self.assertIsInstance(result, xr.DataArray)

    def test_ts_spectr_time_varying_energy(self):
        # Energies varying with time: a Dataset with the attributes and
        # TENSOR_ORDER on its data, the spectrum, as ts_skymap; the caller's
        # attributes unchanged
        energy = np.tile(np.arange(1.0, 11.0), (100, 1))
        energy[::2] *= 1.1
        attrs = {"UNITS": "keV/(cm^2 s sr keV)"}
        result = pyrf.ts_spectr(
            generate_timeline(64.0, 100),
            energy,
            np.random.random((100, 10)),
            None,
            attrs,
        )

        self.assertIsInstance(result, xr.Dataset)
        np.testing.assert_array_equal(result.energy.data, energy)

        self.assertDictEqual(
            result.data.attrs, {"UNITS": "keV/(cm^2 s sr keV)", "TENSOR_ORDER": 0}
        )
        self.assertDictEqual(result.energy.attrs, {})

        self.assertDictEqual(attrs, {"UNITS": "keV/(cm^2 s sr keV)"})

    def test_ts_spectr_coords_attrs(self):
        # The units of the axis, with one energy table or energies varying
        # with time; the caller's dict unchanged
        time = generate_timeline(64.0, 10)
        energy = np.tile(np.arange(1.0, 3.0), (10, 1))
        coords_attrs = {"frequency": {"UNITS": "Hz"}}

        result = pyrf.ts_spectr(
            time, energy[0], np.ones((10, 2)), "frequency", coords_attrs=coords_attrs
        )
        self.assertDictEqual(result.frequency.attrs, {"UNITS": "Hz"})

        result.frequency.attrs["UNITS"] = "kHz"
        self.assertDictEqual(coords_attrs, {"frequency": {"UNITS": "Hz"}})

        energy[::2] *= 1.1
        result = pyrf.ts_spectr(
            time, energy, np.ones((10, 2)), coords_attrs={"energy": {"UNITS": "eV"}}
        )
        self.assertDictEqual(result.energy.attrs, {"UNITS": "eV"})

        with self.assertRaisesRegex(ValueError, "'freq' is not a coordinate"):
            pyrf.ts_spectr(time, energy[0], np.ones((10, 2)), coords_attrs={"freq": {}})

        with self.assertRaisesRegex(TypeError, "coords_attrs must be a dict"):
            pyrf.ts_spectr(time, energy[0], np.ones((10, 2)), coords_attrs="Hz")

    def test_ts_spectr_checks(self):
        time = generate_timeline(64.0, 10)

        with self.assertRaisesRegex(TypeError, "energy must be"):
            pyrf.ts_spectr(time, [1.0, 2.0], np.ones((10, 2)))

        with self.assertRaisesRegex(ValueError, "1D or 2D"):
            pyrf.ts_spectr(time, np.ones((10, 2, 1)), np.ones((10, 2)))

        # Attributes that are not a dict raise TypeError; a dict is copied
        with self.assertRaisesRegex(TypeError, "attrs must be a dict"):
            pyrf.ts_spectr(time, np.arange(2.0), np.ones((10, 2)), attrs="energy")

        attrs = {"UNITS": "keV"}
        out = pyrf.ts_spectr(time, np.arange(2.0), np.ones((10, 2)), attrs=attrs)
        self.assertDictEqual(attrs, {"UNITS": "keV"})
        self.assertDictEqual(out.attrs, {"UNITS": "keV", "TENSOR_ORDER": 0})


@ddt
class TsVecXYZTestCase(unittest.TestCase):
    @data(
        (list(generate_timeline(64.0, 100)), generate_data(100, 1), {}),
        (generate_timeline(64.0, 100), list(generate_data(100, 1)), {}),
        (generate_timeline(64.0, 100), generate_data(100, 1), "bazinga!"),
    )
    @unpack
    def test_ts_vec_xyz_input_type(self, time, data, attrs):
        with self.assertRaises(TypeError):
            pyrf.ts_vec_xyz(time, data, attrs)

    @data(
        generate_data(99, tensor_order=1),
        generate_data(100, tensor_order=random.randint(2, 3)),
    )
    def test_ts_vec_xyz_input_shape(self, data):
        with self.assertRaises(ValueError):
            pyrf.ts_vec_xyz(generate_timeline(64.0, 100), data)

    def test_ts_vec_xyz_output_type(self):
        result = pyrf.ts_vec_xyz(
            generate_timeline(64.0, 100), generate_data(100, tensor_order=1)
        )
        self.assertIsInstance(result, xr.DataArray)

    def test_ts_vec_xyz_output_shape(self):
        result = pyrf.ts_vec_xyz(
            generate_timeline(64.0, 100), generate_data(100, tensor_order=1)
        )
        self.assertEqual(result.ndim, 2)
        self.assertEqual(result.shape[0], 100)
        self.assertEqual(result.shape[1], 3)

    def test_ts_vec_xyz_dims(self):
        result = pyrf.ts_vec_xyz(
            generate_timeline(64.0, 100), generate_data(100, tensor_order=1)
        )
        self.assertListEqual(list(result.dims), ["time", "comp"])

    def test_ts_vec_xyz_meta(self):
        result = pyrf.ts_vec_xyz(
            generate_timeline(64.0, 100), generate_data(100, tensor_order=1)
        )
        self.assertEqual(result.attrs["TENSOR_ORDER"], 1)

    def test_ts_vec_xyz_attrs_unchanged(self):
        # TENSOR_ORDER is set in a copy of attrs: the caller's dict is unchanged
        attrs = {"UNITS": "nT"}
        out = pyrf.ts_vec_xyz(
            generate_timeline(64.0, 100), np.ones((100, 3)), attrs=attrs
        )

        self.assertDictEqual(attrs, {"UNITS": "nT"})
        self.assertDictEqual(out.attrs, {"UNITS": "nT", "TENSOR_ORDER": 1})


@ddt
class TsTensorXYZTestCase(unittest.TestCase):
    @data(
        (0.0, generate_data(100, tensor_order=0)),
        (generate_timeline(64.0, 100), 0.0),
    )
    @unpack
    def test_ts_tensor_xyz_input_type(self, time, data):
        with self.assertRaises(TypeError):
            pyrf.ts_tensor_xyz(time, data)

    @data(
        (generate_timeline(64.0, 101), generate_data(100, tensor_order=2)),
        (generate_timeline(64.0, 100), generate_data(100, tensor_order=0)),
        (generate_timeline(64.0, 100), generate_data(100, tensor_order=1)),
    )
    @unpack
    def test_ts_tensor_xyz_input_value(self, time, data):
        with self.assertRaises(ValueError):
            # Raises error if data and timeline don't have the same size
            pyrf.ts_tensor_xyz(time, data)

    def test_ts_tensor_xyz_output(self):
        result = pyrf.ts_tensor_xyz(
            generate_timeline(64.0, 100), generate_data(100, tensor_order=2)
        )
        # Check if the output is a DataArray
        self.assertIsInstance(result, xr.DataArray)

        # Check that the output has the correct shape
        self.assertEqual(result.ndim, 3)
        self.assertEqual(result.shape[0], 100)
        self.assertEqual(result.shape[1], 3)
        self.assertEqual(result.shape[2], 3)

        # Check that the output has the correct dimensions
        self.assertListEqual(list(result.dims), ["time", "rcomp", "ccomp"])

        # Check that the output has the correct metadata
        self.assertEqual(result.attrs["TENSOR_ORDER"], 2)

    def test_ts_tensor_xyz_attrs(self):
        # Attributes that are not a dict raise TypeError
        with self.assertRaisesRegex(TypeError, "attrs must be a dict"):
            pyrf.ts_tensor_xyz(generate_timeline(64.0, 10), np.ones((10, 3, 3)), "nPa")


@ddt
class Ttns2Datetime64TestCase(unittest.TestCase):
    @data(
        int(random.random() * 1e12),
        [int(random.random() * 1e12), int(random.random() * 1e12)],
        np.array([int(random.random() * 1e12), int(random.random() * 1e12)]),
    )
    def test_ttns2datetime64_output(self, value):
        result = pyrf.ttns2datetime64(value)
        self.assertIsInstance(result, np.ndarray)

    def test_ttns2datetime64_values(self):
        time = np.array(
            [
                0,
                631108869184000000,
                # cdflib's breakdown gave minute = 60 here
                -6098335069357537,
                np.iinfo(np.int64).min,
                np.iinfo(np.int64).min + 1,
            ]
        )
        result = pyrf.ttns2datetime64(time)
        expected = np.array(
            [
                "2000-01-01T11:58:55.816",
                "2020-01-01T00:00:00",
                "1999-10-22T22:00:00.746642463",
                "NaT",
                "NaT",
            ],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(result.dtype, np.dtype("datetime64[ns]"))

    def test_ttns2datetime64_leap_second(self):
        # 2016-12-31T23:59:59, 23:59:60, 23:59:60.5 and 2017-01-01T00:00:00:
        # datetime64 has no 60th second, so the leap second maps to the next
        # day
        time = 536500867184000000 + np.array([0, 1, 1.5, 2]) * 10**9
        result = pyrf.ttns2datetime64(time.astype(np.int64))
        expected = np.array(
            [
                "2016-12-31T23:59:59",
                "2017-01-01T00:00:00",
                "2017-01-01T00:00:00.5",
                "2017-01-01T00:00:00",
            ],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(result, expected)

    def test_ttns2datetime64_invalid_type(self):
        with self.assertRaises(TypeError):
            pyrf.ttns2datetime64("2020-01-01")

    def test_ttns2datetime64_range(self):
        # CDF_TT2000 runs to 2292, beyond the end of datetime64[ns] in 2262:
        # NaT there, not wrapped around to 1707
        time = np.array(
            [
                8276644106038775807,
                8276644106038775808,
                np.iinfo(np.int64).max,
                np.iinfo(np.int64).min + 2,
            ]
        )
        result = pyrf.ttns2datetime64(time)
        expected = np.array(
            [
                "2262-04-11T23:47:16.854775807",
                "NaT",
                "NaT",
                "1707-09-22T12:12:10.961224194",
            ],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(result, expected)


def _polarized_wave(n_t, handedness, noise, seed=1):
    # 10 Hz wave sampled at 128 Hz, k at 30 deg from B0 = 50 nT z, with
    # magnetic field along e1 (cos) and handedness * e2 (sin), e1, e2 and k
    # orthogonal
    t_sec = np.arange(n_t) / 128.0
    time = np.datetime64("2019-01-01", "ns") + (t_sec * 1e9).astype("timedelta64[ns]")
    k_vec = np.array([np.sin(np.pi / 6), 0.0, np.cos(np.pi / 6)])
    e_1 = np.array([0.0, 1.0, 0.0])
    e_2 = np.cross(k_vec, e_1)
    b_wave = np.outer(np.cos(2 * np.pi * 10 * t_sec), e_1)
    b_wave += handedness * np.outer(np.sin(2 * np.pi * 10 * t_sec), e_2)
    b_wave += noise * np.random.default_rng(seed).normal(size=b_wave.shape)
    b_bgd = pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 50.0], (n_t, 1)))
    return t_sec, time, pyrf.ts_vec_xyz(time, b_wave), b_bgd


class WavepolarizeMeansTestCase(unittest.TestCase):
    def test_wavepolarize_means_reference(self):
        # Elliptical 10 Hz wave, a linear 23 Hz wave and noise. Reference
        # values from pyspedas wavpol on the same field-aligned data
        t_sec, time, b_wave, b_bgd = _polarized_wave(2048, 0.6, 0.0)
        b_data = b_wave.data + np.outer(
            0.5 * np.cos(2 * np.pi * 23 * t_sec + 0.3), [0.2, 0.9, -0.4]
        )
        b_data += 0.2 * np.random.default_rng(3).normal(size=b_data.shape)
        b_wave = pyrf.ts_vec_xyz(time, b_data)

        b_psd, w_angle, d_pol, ellip, helic = pyrf.wavepolarize_means(b_wave, b_bgd)

        # (window, frequency bin): psd, degree of polarisation, angle,
        # ellipticity, helicity
        reference = {
            (0, 20): [
                0.4066767055037068,
                0.9927861043082531,
                28.48805546728425,
                0.3533645228094897,
                0.5725592206977934,
            ],
            (5, 20): [
                0.38490466666872014,
                0.9955906827006095,
                33.70314235711083,
                0.38439650244607604,
                0.6488630214422174,
            ],
            (7, 46): [
                0.06892592570024066,
                0.9341075803742708,
                46.39664243767692,
                -0.0816395614664542,
                0.08619929362653933,
            ],
            (10, 60): [
                0.002195843273374672,
                0.7149421118520578,
                85.42127758864247,
                -0.1584516456325216,
                0.30051531111223917,
            ],
        }
        for (j, i), expected in reference.items():
            result = [out.data[j, i] for out in [b_psd, d_pol, w_angle, ellip, helic]]
            np.testing.assert_allclose(result, expected, rtol=1e-9)

        # 15 windows of 256 points every 128 points, centred, FFT frequencies
        self.assertTupleEqual(b_psd.dims, ("time", "frequency"))
        self.assertListEqual(list(b_psd.shape), [15, 128])
        np.testing.assert_allclose(b_psd.frequency.data, 0.5 * np.arange(128))
        np.testing.assert_array_equal(
            b_psd.time.data, time[0] + np.arange(1, 16) * np.timedelta64(1, "s")
        )

    def test_wavepolarize_means_circular(self):
        ellipticities = []
        for handedness in [1.0, -1.0]:
            _, _, b_wave, b_bgd = _polarized_wave(4096, handedness, 1e-3)
            _, w_angle, d_pol, ellip, helic = pyrf.wavepolarize_means(b_wave, b_bgd)
            np.testing.assert_allclose(w_angle.data[:, 20], 30.0, atol=0.1)
            np.testing.assert_allclose(d_pol.data[:, 20], 1.0, atol=1e-3)
            np.testing.assert_allclose(helic.data[:, 20], 1.0, atol=1e-3)
            ellipticities.append(ellip.data[:, 20])

        self.assertTrue(np.all(ellipticities[0] > 0.5))
        self.assertTrue(np.all(ellipticities[1] < -0.5))

    def test_wavepolarize_means_min_psd(self):
        # White noise of 0.01 nT per component at 8192 Hz: b_psd (trace) of
        # 3 * 2 sigma^2 / fs = 7.3e-8 nT^2/Hz. The default removes nothing;
        # min_psd = 1e-7 nT^2/Hz sets the polarization to NaN exactly where
        # b_psd is below it, b_psd being kept
        time = generate_timeline(8192.0, 8192)
        rng = np.random.default_rng(0)
        b_wave = pyrf.ts_vec_xyz(time, rng.normal(0.0, 0.01, (8192, 3)))
        b_bgd = pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 50.0], (8192, 1)))
        default = pyrf.wavepolarize_means(b_wave, b_bgd)
        b_psd = default[0].data
        np.testing.assert_allclose(np.nanmean(b_psd), 7.3e-8, rtol=0.05)

        for out in default[1:]:
            np.testing.assert_array_equal(np.isnan(out.data), np.isnan(b_psd))

        cut = pyrf.wavepolarize_means(b_wave, b_bgd, 1e-7)
        weak = b_psd < 1e-7
        self.assertTrue(0.5 < np.mean(weak[~np.isnan(b_psd)]) < 1.0)
        np.testing.assert_array_equal(cut[0].data, b_psd)

        for out in cut[1:]:
            np.testing.assert_array_equal(np.isnan(out.data), np.isnan(b_psd) | weak)

    def test_wavepolarize_means_linear(self):
        _, _, b_wave, b_bgd = _polarized_wave(4096, 0.0, 1e-3)
        _, _, d_pol, _, helic = pyrf.wavepolarize_means(b_wave, b_bgd)
        np.testing.assert_allclose(d_pol.data[:, 20], 1.0, atol=1e-3)
        np.testing.assert_allclose(helic.data[:, 20], 0.0, atol=1e-2)

    def test_wavepolarize_means_input(self):
        _, _, b_wave, b_bgd = _polarized_wave(128, 1.0, 0.0)

        with self.assertRaisesRegex(ValueError, "longer than nop_fft"):
            pyrf.wavepolarize_means(b_wave, b_bgd, nop_fft=256)

        # A change of sampling is reported
        time = b_wave.time.data.copy()
        time[-1] += np.timedelta64(10, "ms")
        b_wave = b_wave.assign_coords(time=time)
        with self.assertLogs("pyrfu.pyrf.wavepolarize_means", "WARNING"):
            pyrf.wavepolarize_means(b_wave, b_bgd, nop_fft=64)


def _waverage_loops(t_sec, data, n_pts):
    # Literal port of the irf_waverage.m loops (one column)
    weights = {
        5: np.array([0.1, 0.25, 0.3, 0.25, 0.1]),
        7: np.array([0.07, 0.15, 0.18, 0.2, 0.18, 0.15, 0.07]),
    }[n_pts]
    f_s = 1 / (t_sec[1] - t_sec[0])
    n_data = int(round((t_sec[-1] - t_sec[0]) * f_s))
    d_t = (t_sec[-1] - t_sec[0]) / n_data
    out = np.zeros(n_data + 1)
    ind = np.round((t_sec - t_sec[0]) / d_t).astype(int)
    out[ind] = data
    out[np.isnan(out)] = 0
    pad = np.r_[np.zeros(n_pts // 2), out, np.zeros(n_pts // 2)]
    for j in range(n_data + 1):
        x_ = pad[j : j + n_pts]
        cor = np.sum(weights[x_ == 0])

        if np.isclose(cor, 1):
            out[j] = 0
        else:
            out[j] = np.sum(x_ * weights) / (1 - cor)
    return out[ind]


@ddt
class WaverageTestCase(unittest.TestCase):
    @data(5, 7)
    def test_waverage_loops(self, n_pts):
        # Random data with a gap (samples 20-22 missing) and a NaN
        rng = np.random.default_rng(0)
        keep = np.r_[0:20, 23:60]
        t_sec = np.arange(60)[keep] / 16.0
        time = np.datetime64("2019-01-01", "ns") + (t_sec * 1e9).astype(
            "timedelta64[ns]"
        )
        data_ = rng.normal(size=(len(t_sec), 3))
        data_[30, 1] = np.nan
        inp = pyrf.ts_vec_xyz(time, data_)

        result = pyrf.waverage(inp, n_pts=n_pts)

        self.assertTupleEqual(result.shape, inp.shape)
        np.testing.assert_array_equal(result.time.data, time)
        for col in range(3):
            expected = _waverage_loops(t_sec, data_[:, col], n_pts)
            np.testing.assert_allclose(result.data[:, col], expected, atol=1e-12)

    def test_waverage_constant(self):
        # A constant is unchanged, including at the edges and around a gap
        time = generate_timeline(32.0, 50)
        time = np.delete(time, [10, 11])
        inp = pyrf.ts_scalar(time, np.full(len(time), 2.5))
        result = pyrf.waverage(inp, 32.0, 5)
        np.testing.assert_allclose(result.data, 2.5)
        self.assertTupleEqual(result.dims, ("time",))

    def test_waverage_f_s(self):
        # f_s by keyword; its former name f_sampl, deprecated since 2.6.0
        inp = generate_ts(32.0, 50)
        expected = pyrf.waverage(inp, 32.0, 5)
        xr.testing.assert_identical(pyrf.waverage(inp, f_s=32.0, n_pts=5), expected)

        with self.assertWarnsRegex(
            FutureWarning,
            r"^argument 'f_sampl' of waverage is deprecated since pyrfu 2\.6\.0 "
            r"and will be removed in pyrfu 3\.0\.0; use 'f_s' instead\.$",
        ) as context:
            result = pyrf.waverage(inp, f_sampl=32.0, n_pts=5)

        self.assertEqual(context.filename, __file__)
        xr.testing.assert_identical(result, expected)

    def test_waverage_input(self):
        inp = generate_ts(32.0, 50)

        with self.assertRaisesRegex(ValueError, "5 or 7"):
            pyrf.waverage(inp, 32.0, 3)

        # One sample: unchanged (a copy)
        result = pyrf.waverage(inp[:1])
        xr.testing.assert_identical(result, inp[:1])
        self.assertIsNot(result, inp[:1])


@ddt
class WaveletTestCase(unittest.TestCase):
    def test_wavelet_f_min(self):
        # Log-spaced frequencies from a positive f_min; f_min unused with a
        # linear spacing
        inp = generate_ts(64.0, 1024, tensor_order=0)

        for f_min in [0.0, -1.0]:
            with self.assertRaisesRegex(ValueError, "f_min"):
                pyrf.wavelet(inp, f=[f_min, 10.0])

        result = pyrf.wavelet(inp, f=[0.0, 10.0], linear=1.0)
        self.assertTrue(np.isfinite(result.data).any())

    def test_wavelet_nan(self):
        # As irf_wavelet, the gap is set to 0 for the FFT and NaN in the output
        # (inf too)
        t_s = np.arange(1024) / 64.0
        time = np.datetime64("2019-01-01", "ns") + (t_s * 1e9).astype("timedelta64[ns]")
        x_gap = np.sin(2 * np.pi * 4.0 * t_s)
        x_gap[300:320], x_gap[500] = np.nan, np.inf
        x_zero = np.where(np.isfinite(x_gap), x_gap, 0.0)
        inp = pyrf.ts_scalar(time, x_gap)
        inp_copy = inp.copy()

        options = dict(n_freqs=50, cut_edge=False, return_power=False)
        result = pyrf.wavelet(inp, **options)
        result_zero = pyrf.wavelet(pyrf.ts_scalar(time, x_zero), **options)

        gap = ~np.isfinite(x_gap)
        self.assertTrue(np.isnan(result.data[gap]).all())
        np.testing.assert_array_equal(result.data[~gap], result_zero.data[~gap])
        xr.testing.assert_identical(inp, inp_copy)

    def test_wavelet_nan_vector(self):
        # Only the rows of the component with the gap are NaN
        t_s = np.arange(1024) / 64.0
        time = np.datetime64("2019-01-01", "ns") + (t_s * 1e9).astype("timedelta64[ns]")
        data = np.tile(np.sin(2 * np.pi * 4.0 * t_s)[:, np.newaxis], (1, 3))
        data[300:320, 1] = np.nan
        result = pyrf.wavelet(pyrf.ts_vec_xyz(time, data), n_freqs=50, cut_edge=False)
        n_nan_rows = {
            k: int(np.isnan(result[k].data).any(axis=1).sum()) for k in result
        }
        self.assertDictEqual(n_nan_rows, {"x": 0, "y": 20, "z": 0})

    def test_wavelet_get_data_vector(self):
        # A vector with the component dimension of get_data (represent_vec_tot)
        # as one with comp
        vec = generate_ts(64.0, 1024, tensor_order=1)
        vec_get_data = vec.rename({"comp": "represent_vec_tot"})
        result = pyrf.wavelet(vec_get_data)
        expected = pyrf.wavelet(vec)
        self.assertListEqual(list(result.data_vars), ["x", "y", "z"])
        for comp in ["x", "y", "z"]:
            np.testing.assert_array_equal(result[comp].data, expected[comp].data)

    def test_wavelet_linear_frequencies(self):
        # The linear spacing within f: f=[1, 10] with 1 Hz gives 1 to 10 Hz
        time = generate_timeline(128.0, 1024)
        inp = pyrf.ts_scalar(time, np.sin(2 * np.pi * 5.0 * np.arange(1024) / 128))
        for f, linear, expected in [
            ([1.0, 10.0], 1.0, np.arange(1.0, 11.0)),
            ([2.0, 10.0], 0.5, np.arange(0.5, 10.5, 0.5)),
            (None, 4.0, np.arange(4.0, 68.0, 4.0)),
        ]:
            result = pyrf.wavelet(inp, f=f, linear=linear)
            np.testing.assert_allclose(np.sort(result.frequency.data), expected)

        with self.assertRaisesRegex(ValueError, "highest frequency"):
            pyrf.wavelet(inp, f=[1.0, 10.0], linear=20.0)

    @data(
        (generate_data(100, tensor_order=1), {}),
        (generate_ts(64.0, 100, tensor_order=1), {"linear": [random.randint(10, 100)]}),
    )
    @unpack
    def test_wavelet_input_type(self, inp, options):
        with self.assertRaises(TypeError):
            pyrf.wavelet(inp, **options)

    @data(
        (generate_ts(64.0, 100, tensor_order=2), {}),
    )
    @unpack
    def test_wavelet_input_value(self, inp, options):
        with self.assertRaises(ValueError):
            pyrf.wavelet(inp, **options)

    @data(
        (generate_ts(64.0, 100, tensor_order=0), None, True, None),
        (generate_ts(64.0, 101, tensor_order=0), None, True, None),
        (generate_ts(64.0, 100, tensor_order=1), None, True, None),
        (
            generate_ts(64.0, 100, tensor_order=0),
            [random.random(), random.random()],
            True,
            None,
        ),
        (generate_ts(64.0, 100, tensor_order=0), None, False, None),
        (generate_ts(1024.0, 100, tensor_order=0), None, True, True),
        (generate_ts(64.0, 100, tensor_order=0), None, True, False),
        (generate_ts(64.0, 100, tensor_order=0), None, True, random.uniform(1, 30)),
    )
    @unpack
    def test_wavelet_output(self, inp, f, return_power, linear):
        self.assertIsNotNone(
            pyrf.wavelet(inp, f=f, return_power=return_power, linear=linear)
        )

    @staticmethod
    def _sine(f_s=128.0, n_pts=4096, f_0=20.0):
        time = generate_timeline(f_s, n_pts)
        return pyrf.ts_scalar(time, np.sin(2 * np.pi * f_0 * np.arange(n_pts) / f_s))

    def test_wavelet_default_frequencies(self):
        # Default range from Nyquist / 100 to Nyquist
        result = pyrf.wavelet(self._sine())
        self.assertAlmostEqual(result.frequency.data.max(), 64.0)
        self.assertAlmostEqual(result.frequency.data.min(), 0.64)
        power = np.nanmean(result.data, axis=0)
        self.assertAlmostEqual(result.frequency.data[np.argmax(power)], 20.0, delta=1.0)

    def test_wavelet_f_max_clipped_to_nyquist(self):
        result = pyrf.wavelet(self._sine(), f=[1.0, 200.0])
        self.assertAlmostEqual(result.frequency.data.max(), 64.0)

    def test_wavelet_linear_values(self):
        # bool is a subclass of int: True gives the default 100 Hz spacing,
        # False the logarithmic one (200 frequencies)
        inp = self._sine(f_s=1024.0)
        freqs = pyrf.wavelet(inp, linear=True).frequency.data
        np.testing.assert_allclose(np.abs(np.diff(freqs)), 100.0)
        self.assertEqual(len(pyrf.wavelet(inp, linear=False).frequency), 200)
        freqs = pyrf.wavelet(inp, linear=16).frequency.data
        np.testing.assert_allclose(np.abs(np.diff(freqs)), 16.0)

    @data(True, 100.0, 0, -1.0)
    def test_wavelet_linear_invalid(self, linear):
        # 100 Hz spacing is larger than the 64 Hz Nyquist frequency
        with self.assertRaises(ValueError):
            pyrf.wavelet(self._sine(), linear=linear)

    @data(
        (
            np.random.random((100, 1)),
            np.random.random((1, 200)),
            random.random(),
            np.random.random((100, 1)),
            random.randint(16, 96),
        )
    )
    @unpack
    def test_ww(self, s_ww, scales_mat, sigma, frequencies_mat, f_nyq):
        self.assertIsNotNone(
            _ww.__wrapped__(s_ww, scales_mat, sigma, frequencies_mat, f_nyq)
        )

    def test_power(self):
        # 2 pi |power|^2 / f and sqrt(2 pi / f) power, with the frequencies of
        # the columns broadcast along time (as wavelet calls them), jitted and
        # not
        power = np.random.random((100, 3)) + np.random.random((100, 3)) * 1j
        frequencies = np.array([1.0, 2.0, 4.0])

        for power_r, power_c in [
            (_power_r, _power_c),
            (_power_r.__wrapped__, _power_c.__wrapped__),
        ]:
            np.testing.assert_allclose(
                power_r(power, frequencies),
                2 * np.pi * np.abs(power) ** 2 / frequencies,
                rtol=1e-12,
            )
            np.testing.assert_allclose(
                power_c(power, frequencies),
                np.sqrt(2 * np.pi / frequencies) * power,
                rtol=1e-12,
            )

    def test_wavelet_f_s(self):
        # The sampling frequency given is used (not from the times)
        inp = generate_ts(64.0, 512)
        result = pyrf.wavelet(inp, f_s=128.0, n_freqs=20)
        reference = pyrf.wavelet(inp, n_freqs=20)
        np.testing.assert_allclose(result.frequency.data, 2 * reference.frequency.data)


@ddt
class VhtTestCase(unittest.TestCase):
    @data(
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            True,
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 103, tensor_order=1),
            True,
        ),
        (
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=1),
            False,
        ),
    )
    @unpack
    def test_vht_output(self, e, b, no_ez):
        result = pyrf.vht(e, b, no_ez)

        self.assertIsInstance(result[0], np.ndarray)
        self.assertIsInstance(result[1], xr.DataArray)
        self.assertIsInstance(result[2], np.ndarray)

    @data(True, False)
    def test_vht_time_alignment(self, no_ez):
        # Same length on grids offset by 5 ms: the samples are not paired by
        # index
        time = generate_timeline(100.0, 50)
        k = np.arange(50.0)
        e = pyrf.ts_vec_xyz(time, np.stack([np.sin(k), np.cos(k), 0.1 * k], axis=1))
        b_xyz = np.stack([0 * k + 10.0, 0.2 * k, 5.0 - 0.1 * k], axis=1)
        b_on_e = pyrf.ts_vec_xyz(time, b_xyz)
        b_off = pyrf.ts_vec_xyz(
            time + np.timedelta64(5, "ms"), b_xyz + 0.5 * np.array([0, 0.2, -0.1])
        )

        expected = pyrf.vht(e, b_on_e, no_ez)
        result = pyrf.vht(e, b_off, no_ez)
        np.testing.assert_allclose(result[0], expected[0], rtol=1e-9)
        np.testing.assert_allclose(result[1].data, expected[1].data, atol=1e-9)

    @data(True, False)
    def test_vht_input_unchanged(self, no_ez):
        # Ez is set to 0 in a copy with no_ez: the caller's E is unchanged, and the
        # result equals that of E with Ez = 0 given explicitly
        e = generate_ts(64.0, 100, tensor_order=1)
        b = generate_ts(64.0, 100, tensor_order=1)
        e_data = e.data.copy()

        v_ht, _, _ = pyrf.vht(e, b, no_ez)

        np.testing.assert_array_equal(e.data, e_data)

        if no_ez:
            e_0 = e.copy(deep=True)
            e_0.data[:, 2] = 0.0
            np.testing.assert_allclose(v_ht, pyrf.vht(e_0, b, True)[0])


def _ht_frame(n_pts=1000):
    # B mostly along (1, 1, 1) with smaller variations, as in a typical
    # de Hoffmann-Teller interval, so that K has large off-diagonal terms
    # (the error estimate then differs from dividing element-wise by K by a
    # factor 2.4), and E = -v_ht x B
    time = generate_timeline(32.0, n_pts)
    phase = 2 * np.pi * np.arange(n_pts) / n_pts
    e_par = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
    e_1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    e_2 = np.cross(e_par, e_1)
    b_xyz = np.outer(40 + 5 * np.sin(2 * phase), e_par)
    b_xyz += np.outer(8 * np.cos(phase), e_1)
    b_xyz += np.outer(8 * np.sin(phase) + 3 * np.sin(3 * phase), e_2)
    v_ht = np.array([-300.0, 100.0, 50.0])
    return time, b_xyz, v_ht, -1e-3 * np.cross(v_ht, b_xyz)


@ddt
class VhtValuesTestCase(unittest.TestCase):
    @data(False, True)
    def test_vht_exact(self, no_ez):
        time, b_xyz, v_ht, e_xyz = _ht_frame()
        result, e_ht, dv_ht = pyrf.vht(
            pyrf.ts_vec_xyz(time, e_xyz), pyrf.ts_vec_xyz(time, b_xyz), no_ez
        )
        np.testing.assert_allclose(result, v_ht, rtol=1e-12)
        np.testing.assert_allclose(e_ht.data, e_xyz, atol=1e-12)
        np.testing.assert_allclose(dv_ht, 0.0, atol=1e-9)

    @data(False, True)
    def test_vht_fit(self, no_ez):
        # Slope 1, offset 0 and correlation coefficient 1 for an exact frame;
        # with noise, the fit of the measured components only (Ex and Ey with
        # no_ez, not the zeroed Ez)
        time, b_xyz, _, e_xyz = _ht_frame()
        e_ts, b_ts = pyrf.ts_vec_xyz(time, e_xyz), pyrf.ts_vec_xyz(time, b_xyz)
        _, e_ht, _ = pyrf.vht(e_ts, b_ts, no_ez)

        self.assertAlmostEqual(e_ht.attrs["slope"], 1.0, places=12)
        self.assertAlmostEqual(e_ht.attrs["offset"], 0.0, places=12)
        self.assertAlmostEqual(e_ht.attrs["cc"], 1.0, places=12)
        self.assertEqual(e_ht.attrs["UNITS"], "mV/m")

        rng = np.random.default_rng(0)
        e_noisy = pyrf.ts_vec_xyz(time, e_xyz + rng.normal(0.0, 0.5, e_xyz.shape))
        _, e_ht, _ = pyrf.vht(e_noisy, b_ts, no_ez)
        n_comp = 3 - int(no_ez)
        x_fit = e_ht.data[:, :n_comp].ravel()
        y_fit = e_noisy.data[:, :n_comp].ravel()

        slope, offset = np.polyfit(x_fit, y_fit, 1)
        self.assertAlmostEqual(e_ht.attrs["slope"], slope, places=12)
        self.assertAlmostEqual(e_ht.attrs["offset"], offset, places=12)
        self.assertAlmostEqual(
            e_ht.attrs["cc"], np.corrcoef(x_fit, y_fit)[0, 1], places=12
        )

    def test_vht_gaps(self):
        # Gaps in E or B do not bias v_ht
        time, b_xyz, v_ht, e_xyz = _ht_frame()
        e_gap = e_xyz.copy()
        b_gap = b_xyz.copy()
        e_gap[100:200] = np.nan
        b_gap[500:520] = np.nan

        for e_, b_ in [(e_gap, b_xyz), (e_xyz, b_gap)]:
            result, _, _ = pyrf.vht(
                pyrf.ts_vec_xyz(time, e_), pyrf.ts_vec_xyz(time, b_)
            )
            np.testing.assert_allclose(result, v_ht, rtol=1e-12)

    def test_vht_logs(self):
        # The summary goes to the module logger, under the pyrfu logger
        time, b_xyz, _, e_xyz = _ht_frame()

        with self.assertLogs("pyrfu.pyrf.vht", level="INFO") as logs:
            pyrf.vht(pyrf.ts_vec_xyz(time, e_xyz), pyrf.ts_vec_xyz(time, b_xyz))

        self.assertEqual(len(logs.records), 3)
        self.assertTrue(logs.records[1].getMessage().startswith("slope = "))

    def test_vht_error_estimate(self):
        # With white noise of variance sigma^2 in each component perpendicular to
        # B, v_ht = K^-1 <E x B> has covariance sigma^2 / M K^-1, which the
        # error estimate D / (2M - 3) K^-1 reproduces (Khrabrov and Sonnerup,
        # 1998), and which matches the scatter of v_ht over noise realisations
        time, b_xyz, _, e_xyz = _ht_frame()
        b_hat = b_xyz / np.linalg.norm(b_xyz, axis=1, keepdims=True)
        b_ij = b_xyz.T @ b_xyz / len(b_xyz)
        k_mat = np.trace(b_ij) * np.eye(3) - b_ij
        sigma = 0.5
        expected = 1e3 * sigma * np.sqrt(np.diag(np.linalg.inv(k_mat)) / len(b_xyz))

        rng = np.random.default_rng(0)
        v_hts = []
        dv_hts = []

        for _ in range(500):
            noise = rng.normal(scale=sigma, size=b_xyz.shape)
            noise -= np.sum(noise * b_hat, axis=1, keepdims=True) * b_hat
            v_ht, _, dv_ht = pyrf.vht(
                pyrf.ts_vec_xyz(time, e_xyz + noise), pyrf.ts_vec_xyz(time, b_xyz)
            )
            v_hts.append(v_ht)
            dv_hts.append(dv_ht)

        np.testing.assert_allclose(np.mean(dv_hts, axis=0), expected, rtol=0.05)
        np.testing.assert_allclose(np.std(v_hts, axis=0), expected, rtol=0.15)


def _walen_interval(n_pts=40):
    # B rotating about x across the interval (a rotational discontinuity), a
    # varying density, and the Alfven velocity B / sqrt(mu0 n m_p) in km/s
    time = generate_timeline(1.0, n_pts)
    phase = np.linspace(0.0, np.pi, n_pts)
    b_xyz = np.column_stack(
        [5.0 + 0.0 * phase, 30.0 * np.cos(phase), 30.0 * np.sin(phase)]
    )
    n_i = 10.0 + 5.0 * np.sin(phase)
    rho = 1e6 * n_i * constants.proton_mass
    v_a = 1e-12 * b_xyz / np.sqrt(constants.mu_0 * rho)[:, None]
    return time, b_xyz, n_i, v_a, np.array([-200.0, 50.0, 10.0])


def _walen_inputs(time, b_xyz, n_i, v_xyz):
    return (
        pyrf.ts_vec_xyz(time, v_xyz, {"UNITS": "km/s"}),
        pyrf.ts_vec_xyz(time, b_xyz, {"UNITS": "nT"}),
        pyrf.ts_scalar(time, n_i, {"UNITS": "cm^-3"}),
    )


class WalenTestCase(unittest.TestCase):
    def test_walen_alfvenic(self):
        # V - V_HT = +-V_A: slope and correlation +-1, no offset; 21.8 km/s
        # for 1 nT and 1 cm^-3 (irfu-matlab 22)
        time, b_xyz, n_i, v_a, v_ht = _walen_interval()

        for sign in [1.0, -1.0]:
            with self.subTest(sign=sign):
                inputs = _walen_inputs(time, b_xyz, n_i, v_ht + sign * v_a)
                slope, offset, cc, v_tht, v_a_ts = pyrf.walen(*inputs, v_ht)
                self.assertAlmostEqual(slope, sign, places=12)
                self.assertAlmostEqual(offset, 0.0, places=9)
                self.assertAlmostEqual(cc, sign, places=12)
                np.testing.assert_allclose(v_a_ts.data, v_a, rtol=1e-12)
                np.testing.assert_allclose(v_tht.data, sign * v_a, atol=1e-9)
                np.testing.assert_array_equal(v_tht.time.data, time)
                self.assertEqual(v_a_ts.attrs["UNITS"], "km/s")

        b_1, n_1, v_1 = np.eye(3)[:2], np.ones(2), np.eye(3)[:2]
        inputs = _walen_inputs(time[:2], b_1, n_1, v_1)
        _, _, _, _, v_a_1 = pyrf.walen(*inputs, [0.0, 0.0, 0.0])
        np.testing.assert_allclose(v_a_1.data[0, 0], 21.812, rtol=1e-4)

    def test_walen_anisotropy(self):
        # alpha = mu0 (P_par - P_perp) / B^2 = 0.36: V - V_HT = 0.8 V_A has
        # slope 1 with the pressure tensor, 0.8 without
        time, b_xyz, n_i, v_a, v_ht = _walen_interval()
        b_2 = np.sum(b_xyz**2, axis=1)
        p_perp = 0.1 + 0.0 * b_2
        p_para = p_perp + 1e-9 * 0.36 * b_2 / constants.mu_0
        p_fac = np.zeros((len(time), 3, 3))
        p_fac[:, 0, 0] = p_para
        p_fac[:, 1, 1] = p_perp
        p_fac[:, 2, 2] = p_perp
        p_fac = pyrf.ts_tensor_xyz(time, p_fac, {"UNITS": "nPa"})
        inputs = _walen_inputs(time, b_xyz, n_i, v_ht + 0.8 * v_a)

        slope, _, cc, _, v_a_ts = pyrf.walen(*inputs, v_ht, p_fac)
        self.assertAlmostEqual(slope, 1.0, places=12)
        self.assertAlmostEqual(cc, 1.0, places=12)
        np.testing.assert_allclose(v_a_ts.data, 0.8 * v_a, rtol=1e-12)
        self.assertAlmostEqual(pyrf.walen(*inputs, v_ht)[0], 0.8, places=12)

    def test_walen_excluded(self):
        # The samples without velocity or with alpha >= 1 (no Alfven velocity)
        # are left out of the fit; B and n resampled to the times of V
        time, b_xyz, n_i, v_a, v_ht = _walen_interval()
        v_xyz = v_ht + v_a
        v_xyz[3] = np.nan
        v_xyz[10] += 1e3
        b_2 = np.sum(b_xyz**2, axis=1)
        p_fac = np.zeros((len(time), 3, 3))
        p_fac[10, 0, 0] = 1e-9 * 2.0 * b_2[10] / constants.mu_0
        p_fac = pyrf.ts_tensor_xyz(time, p_fac, {"UNITS": "nPa"})
        v_xyz, b_ts, n_ts = _walen_inputs(time, b_xyz, n_i, v_xyz)
        b_ts = b_ts.assign_coords(time=time + np.timedelta64(1, "us"))

        slope, offset, cc, _, v_a_ts = pyrf.walen(v_xyz, b_ts, n_ts, v_ht, p_fac)
        self.assertAlmostEqual(slope, 1.0, places=6)
        self.assertAlmostEqual(cc, 1.0, places=9)
        self.assertAlmostEqual(offset, 0.0, places=3)
        self.assertTrue(np.all(np.isnan(v_a_ts.data[10])))

    def test_walen_errors(self):
        time, b_xyz, n_i, v_a, v_ht = _walen_interval()
        inputs = _walen_inputs(time, b_xyz, n_i, v_ht + v_a)

        with self.assertRaisesRegex(ValueError, "v_ht"):
            pyrf.walen(*inputs, v_ht[:2])

        inputs = _walen_inputs(time, b_xyz, n_i, np.full_like(v_a, np.nan))
        with self.assertRaisesRegex(ValueError, "no sample"):
            pyrf.walen(*inputs, v_ht)


class PyrfuLoggingTestCase(unittest.TestCase):
    def test_import_leaves_root_logger_and_warnings(self):
        # In a fresh interpreter, as the test runner configures logging itself
        code = "\n".join(
            [
                "import logging, warnings",
                "show_warning = warnings.showwarning",
                "import pyrfu",
                "root, logger = logging.getLogger(), logging.getLogger('pyrfu')",
                "print(len(root.handlers), root.level)",
                "print(warnings.showwarning is show_warning)",
                "print(len(logger.handlers), logger.level, logger.propagate)",
            ],
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            check=True,
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            text=True,
        )
        lines = result.stdout.splitlines()[-3:]

        self.assertEqual(lines[0], f"0 {logging.WARNING}")
        self.assertEqual(lines[1], "True")
        self.assertEqual(lines[2], f"1 {logging.INFO} False")


class NormalizeTestCase(unittest.TestCase):
    def test_normalize_input_type(self):
        with self.assertRaises(TypeError):
            pyrf.normalize(np.random.random((100, 3)))

    def test_normalize_input_shape(self):
        with self.assertRaises(ValueError):
            pyrf.normalize(generate_ts(64.0, 100, tensor_order=0))

    def test_normalize_output(self):
        result = pyrf.normalize(generate_ts(64.0, 100, tensor_order=1))
        self.assertIsInstance(result, xr.DataArray)


@ddt
class MeanFieldTestCase(unittest.TestCase):
    @data((generate_data(100, tensor_order=1), random.randint(0, 5)))
    @unpack
    def test_mean_field_input_type(self, inp, deg):
        with self.assertRaises(TypeError):
            pyrf.mean_field(inp, deg)

    @data((generate_ts(64.0, 100, tensor_order=1), random.randint(0, 5)))
    @unpack
    def test_mean_field_output(self, inp, deg):
        result = pyrf.mean_field(inp, deg)
        self.assertIsInstance(result[0], xr.DataArray)
        self.assertIsInstance(result[1], xr.DataArray)

    @staticmethod
    def _field(t_sec, data):
        time = np.datetime64("2020-01-01T00:00:00", "ns") + np.round(
            t_sec * 1e9
        ).astype("timedelta64[ns]")
        return pyrf.ts_vec_xyz(time, data)

    def test_mean_field_long_series(self):
        # More than 65 535 samples (uint16 index overflow)
        n_pts = 70000
        t_sec = np.arange(n_pts) / 128.0
        trend = np.stack([10.0 + 2.0 * t_sec, -t_sec, 0.5 * t_sec**2 / 500.0], 1)
        wave = np.sin(2 * np.pi * 20.0 * t_sec)[:, None] * np.ones(3)
        b_mean, b_wave = pyrf.mean_field(self._field(t_sec, trend + wave), 2)

        np.testing.assert_allclose(b_mean.data, trend, atol=1e-3)
        np.testing.assert_allclose(b_wave.data, wave, atol=1e-3)

    def test_mean_field_nan_and_uneven_sampling(self):
        # The fit uses the sample times, and ignores NaNs
        t_sec = np.sort(np.random.default_rng(0).uniform(0.0, 100.0, 1000))
        trend = np.stack([1.0 + 0.2 * t_sec, 3.0 - 0.1 * t_sec, 0.0 * t_sec], 1)
        data = trend.copy()
        data[10, 0] = np.nan
        b_mean, b_wave = pyrf.mean_field(self._field(t_sec, data), 1)

        np.testing.assert_allclose(b_mean.data, trend, atol=1e-6)
        self.assertEqual(np.sum(np.isnan(b_wave.data)), 1)
        self.assertTrue(np.isnan(b_wave.data[10, 0]))

    def test_mean_field_scalar_tensor(self):
        # A scalar and a tensor: each component of any time series fitted
        time = generate_timeline(1.0, 50)
        t_sec = np.arange(50.0)
        scalar = pyrf.ts_scalar(
            time, 2.0 + 0.1 * t_sec + np.sin(t_sec), {"UNITS": "nT"}
        )
        mean, wave = pyrf.mean_field(scalar, 1)

        self.assertTupleEqual(mean.dims, ("time",))
        self.assertDictEqual(mean.attrs, scalar.attrs)
        np.testing.assert_allclose(mean.data + wave.data, scalar.data)

        tensor = generate_ts(1.0, 50, tensor_order=2)
        mean, _ = pyrf.mean_field(tensor, 2)
        self.assertTupleEqual(mean.shape, (50, 3, 3))
        expected, _ = pyrf.mean_field(pyrf.ts_scalar(time, tensor.data[:, 0, 1]), 2)
        np.testing.assert_allclose(mean.data[:, 0, 1], expected.data)

        # Too few finite samples for the degree: NaN
        data = np.full(50, np.nan)
        data[:2] = 1.0
        mean, _ = pyrf.mean_field(pyrf.ts_scalar(time, data), 3)
        self.assertTrue(np.all(np.isnan(mean.data)))


@ddt
class MedfiltTestCase(unittest.TestCase):
    @data(
        (generate_data(100, tensor_order=1), None),
    )
    @unpack
    def test_medfilt_input_type(self, inp, kernel_size):
        with self.assertRaises(TypeError):
            pyrf.medfilt(inp, kernel_size)

    @data(
        (generate_ts(64.0, 100, tensor_order=0), None),
        (generate_ts(64.0, 100, tensor_order=0), random.randint(0, 99)),
        (generate_ts(64.0, 100, tensor_order=1), random.randint(0, 99)),
        (generate_ts(64.0, 100, tensor_order=2), random.randint(0, 99)),
    )
    @unpack
    def test_medfilt_output(self, inp, kernel_size):
        result = pyrf.medfilt(inp, kernel_size)
        self.assertIsInstance(result, xr.DataArray)

    def test_medfilt_values(self):
        # The median of scipy.signal.medfilt for each component, in double
        # precision (float32 is 0.031 off for values of 1e6)
        rng = np.random.default_rng(0)
        time = generate_timeline(16.0, 200)
        values = 1e6 + rng.standard_normal((200, 3))
        result = pyrf.medfilt(pyrf.ts_vec_xyz(time, values), 5)

        self.assertEqual(result.dtype, np.float64)

        for i in range(3):
            np.testing.assert_array_equal(
                result.data[:, i], signal.medfilt(values[:, i], 5)
            )

    @data((200, 9), (200, 1), (200, 2, 3, 4))
    def test_medfilt_shapes(self, shape):
        # Any number of components, with the dims and attrs of the input, also
        # (time, 9) and (time, 1)
        rng = np.random.default_rng(1)
        dims = ["time"] + [f"d{i}" for i in range(len(shape) - 1)]
        inp = xr.DataArray(
            rng.standard_normal(shape),
            coords={"time": generate_timeline(16.0, shape[0])},
            dims=dims,
            attrs={"UNITS": "nT"},
        )
        inp_copy = inp.copy(deep=True)
        result = pyrf.medfilt(inp, 3)

        self.assertEqual(result.dims, inp.dims)
        self.assertEqual(result.shape, shape)
        self.assertEqual(result.attrs, {"UNITS": "nT"})
        last = inp.data.reshape(shape[0], -1)[:, -1]
        np.testing.assert_array_equal(
            result.data.reshape(shape[0], -1)[:, -1], signal.medfilt(last, 3)
        )
        xr.testing.assert_identical(inp, inp_copy)

    def test_medfilt_float_kernel_size(self):
        # A float kernel size (the sampling frequency in the docstring
        # example) is rounded, then made odd
        inp = generate_ts(16.0, 200, tensor_order=1)
        np.testing.assert_array_equal(
            pyrf.medfilt(inp, 16.0).data, pyrf.medfilt(inp, 17).data
        )


@ddt
class MovmeanTestCase(unittest.TestCase):
    @data((generate_data(100, tensor_order=1), random.randint(2, 99)))
    @unpack
    def test_movmean_input_type(self, inp, window_size):
        with self.assertRaises(TypeError):
            pyrf.movmean(inp, window_size)

    @data(
        (generate_ts(64.0, 100, tensor_order=1), random.randint(0, 1)),
        (generate_ts(64.0, 100, tensor_order=1), random.randint(101, 666)),
    )
    @unpack
    def test_movmean_input_value(self, inp, window_size):
        with self.assertRaises(ValueError):
            pyrf.movmean(inp, window_size)

    @data(
        (generate_ts(64.0, 100, tensor_order=0), None),
        (generate_ts(64.0, 100, tensor_order=0), random.randint(2, 100)),
        (generate_ts(64.0, 100, tensor_order=1), random.randint(2, 100)),
        (generate_ts(64.0, 100, tensor_order=2), random.randint(2, 100)),
        (generate_ts(64.0, 100, tensor_order=3), random.randint(2, 100)),
    )
    @unpack
    def test_movmean_output(self, inp, window_size):
        result = pyrf.movmean(inp, window_size)
        self.assertIsInstance(result, xr.DataArray)

    def test_movmean_one_sample(self):
        # The default window (2 samples) is checked as a given one
        with self.assertRaisesRegex(ValueError, "Window size"):
            pyrf.movmean(generate_ts(64.0, 1, tensor_order=1))

    @data(2, 5, 10, 11)
    def test_movmean_values(self, window_size):
        inp = generate_ts(64.0, 100, tensor_order=1)
        result = pyrf.movmean(inp, window_size)
        data = inp.data.astype(np.float64)

        # Window of window_size points around each time (one more after than
        # before for even windows), at the times with a full window
        i_start = (window_size - 1) // 2
        expected = [
            np.mean(data[i - i_start : i - i_start + window_size], axis=0)
            for i in range(i_start, 100 - window_size // 2)
        ]
        np.testing.assert_allclose(result.data, expected, rtol=1e-12)
        np.testing.assert_array_equal(
            result.time.data, inp.time.data[i_start : 100 - window_size // 2]
        )
        self.assertEqual(result.dtype, np.float64)

    def test_movmean_nan(self):
        inp = pyrf.ts_scalar(generate_timeline(64.0, 100), np.ones(100))
        inp.data[10] = np.nan
        inp.data[20:30] = np.nan
        result = pyrf.movmean(inp, 5)

        # NaNs are ignored; only the windows with no finite value are NaN
        self.assertEqual(np.sum(np.isnan(result.data)), 6)
        self.assertTrue(np.all(np.isnan(result.data[20:26])))
        np.testing.assert_array_equal(result.data[:20], 1.0)
        np.testing.assert_array_equal(result.data[26:], 1.0)


class EbspPhysicsTestCase(unittest.TestCase):
    """Value-level checks of ebsp against a synthetic circularly polarised
    wave with known propagation and Poynting directions (theta=40, phi=30)."""

    @staticmethod
    def _wave(f_s=64.0, duration=128.0, f_0=2.0, noise_n=0.0):
        rng = np.random.default_rng(0)
        t = np.arange(int(f_s * duration)) / f_s
        th = np.deg2rad(40.0)
        ph = np.deg2rad(30.0)
        n = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        e1 = np.cross(n, [0.0, 0.0, 1.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        w = 2 * np.pi * f_0
        b = np.outer(np.cos(w * t), e1) + np.outer(np.sin(w * t), e2)
        b += 0.01 * rng.standard_normal(b.shape)
        b += noise_n * np.outer(rng.standard_normal(len(t)), n)
        e = 10 * np.cross(b, n)
        time = np.datetime64("2020-01-01T00:00:00", "ns") + (t * 1e9).astype(
            "timedelta64[ns]"
        )
        b0 = pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 50.0], (len(t), 1)))
        return pyrf.ts_vec_xyz(time, e), pyrf.ts_vec_xyz(time, b), b0

    def test_ebsp_circular_wave(self):
        e, b, b0 = self._wave()
        res = pyrf.ebsp(e, b, b0, b0, None, [0.5, 8], polarization=True, fac=False)
        sel = dict(frequency=2.0, method="nearest")

        def med(x):
            return float(np.nanmedian(x.sel(**sel).data, axis=0).ravel()[0])

        self.assertAlmostEqual(med(res["k_tp"][..., 0]), 40.0, delta=0.5)
        self.assertAlmostEqual(med(res["k_tp"][..., 1]), 30.0, delta=0.5)
        self.assertAlmostEqual(med(res["pf_rtp"][..., 1]), 40.0, delta=0.5)
        self.assertAlmostEqual(med(res["pf_rtp"][..., 2]), 30.0, delta=0.5)
        self.assertAlmostEqual(med(res["ellipticity"]), 1.0, delta=0.01)
        self.assertAlmostEqual(med(res["planarity"]), 1.0, delta=0.01)
        dt = np.diff(res["t"]).astype(np.int64) / 1e9
        np.testing.assert_allclose(dt, 1 / (8 / 5), rtol=1e-6)
        # Inputs must not be modified
        self.assertFalse(np.isnan(b.data).any())

    def test_ebsp_polarization_no_warning(self):
        # The degrees of polarisation at the censured times (spectral matrix
        # NaN): no "invalid value encountered in divide" (complex division by
        # NaN), NaN there
        e, b, b0 = self._wave()
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res = pyrf.ebsp(e, b, b0, b0, None, [0.5, 8], polarization=True, fac=False)

        for key in ["dop", "dop2d"]:
            with self.subTest(key=key):
                self.assertTrue(np.isnan(res[key].data[0]).all())

    def test_ebsp_dop2d_in_polarisation_plane(self):
        e, b, b0 = self._wave(noise_n=4.0)  # compressional noise along k only
        res = pyrf.ebsp(e, b, b0, b0, None, [0.5, 8], polarization=True, fac=False)
        sel = dict(frequency=2.0, method="nearest")
        dop = float(np.nanmedian(res["dop"].sel(**sel)))
        dop2d = float(np.nanmedian(res["dop2d"].sel(**sel)))
        self.assertLess(dop, 0.9)
        self.assertGreater(dop2d, 0.95)

    def test_ebsp_peak_frequency_short_record(self):
        e, b, b0 = self._wave(duration=16.0, f_0=0.6)
        res = pyrf.ebsp(e, b, b0, b0, None, [0.3, 8], fac=False)
        spec = np.nanmean(res["bb_xxyyzzss"][..., 3].data, axis=0)
        f = res["f"]
        # 0.6 Hz lies between the 0.536 and 0.650 Hz bins; with a correct FFT
        # frequency vector their power ratio is ~1.07 (MATLAB), not ~0.38
        i_lo, i_hi = np.argsort(np.abs(f - 0.6))[:2][
            np.argsort(f[np.argsort(np.abs(f - 0.6))[:2]])
        ]
        self.assertTrue(0.9 < spec[i_hi] / spec[i_lo] < 1.25)

    def test_ebsp_e_gap_no_fac(self):
        e, b, b0 = self._wave()
        e.data[5000:5100] = np.nan
        res = pyrf.ebsp(e, b, b0, b0, None, [0.5, 8], polarization=True, fac=False)
        self.assertLess(float(np.isnan(res["pf_xyz"].data).mean()), 0.2)

    def test_ebsp_de_dot_b0_full_b_cadence(self):
        # Full B at a quarter of the cadence of E and dB: a constant B
        # resamples to the same values, to rounding (7e-15 with numpy 2.0 on
        # Linux x86)
        e, b, b0 = self._wave()
        time = e.time.data
        b_full, b_full_16 = [
            pyrf.ts_vec_xyz(t_, np.tile([10.0, 5.0, 50.0], (len(t_), 1)))
            for t_ in [time, time[::4]]
        ]
        options = dict(fac=False, de_dot_b0=True)
        res = pyrf.ebsp(e, b, b_full, b0, None, [0.5, 8], **options)
        res_16 = pyrf.ebsp(e, b, b_full_16, b0, None, [0.5, 8], **options)

        # Same values and NaN masks
        for k in ["bb_xxyyzzss", "ee_xxyyzzss", "ee_ss", "pf_xyz", "pf_rtp"]:
            np.testing.assert_allclose(res_16[k].data, res[k].data, rtol=1e-12)

    def test_ebsp_de_dot_b0_recovers_ez(self):
        # E perpendicular to a tilted full B: Ez from E.B = 0 and (Ex, Ey) gives
        # the spectra of the full E
        e, b, b0 = self._wave()
        time = e.time.data
        b_dir = np.array([10.0, 5.0, 50.0])
        b_hat = b_dir / np.linalg.norm(b_dir)
        e_perp = e.data - np.outer(e.data @ b_hat, b_hat)
        b_full = pyrf.ts_vec_xyz(time[::4], np.tile(b_dir, (len(time[::4]), 1)))
        e_xy = xr.DataArray(
            e_perp[:, :2], coords=[time, ["x", "y"]], dims=["time", "comp"]
        )
        e_perp = pyrf.ts_vec_xyz(time, e_perp)

        res = pyrf.ebsp(e_xy, b, b_full, b0, None, [0.5, 8], fac=False, de_dot_b0=True)
        ref = pyrf.ebsp(e_perp, b, b_full, b0, None, [0.5, 8], fac=False)

        ee = res["ee_xxyyzzss"].data
        ee_ref = ref["ee_xxyyzzss"].data
        np.testing.assert_allclose(ee, ee_ref, rtol=0, atol=1e-12 * np.nanmax(ee_ref))


@ddt
class XyzFrameTestCase(unittest.TestCase):
    def test_xyz_frame(self):
        # x along x, y along the part of y perpendicular to x, z = x cross y:
        # orthonormal and direct, the unit vectors as columns, at the times of
        # x (y resampled), marked for vdf_shift and vdf_projection
        b_xyz = generate_ts(64.0, 42, tensor_order=1)
        e_xyz = generate_ts(16.0, 12, tensor_order=1)
        out = pyrf.xyz_frame(b_xyz, e_xyz)

        np.testing.assert_array_equal(out.time.data, b_xyz.time.data)
        self.assertEqual(out.shape, (42, 3, 3))
        self.assertEqual(out.attrs["xyz"], "columns")
        mat = out.data
        np.testing.assert_allclose(
            np.einsum("tki,tkj->tij", mat, mat),
            np.tile(np.eye(3), (42, 1, 1)),
            atol=1e-12,
        )
        np.testing.assert_allclose(np.linalg.det(mat), 1.0)
        b_res = pyrf.resample(b_xyz, b_xyz).data.astype(np.float64)
        b_hat = b_res / np.linalg.norm(b_res, axis=1, keepdims=True)
        np.testing.assert_allclose(mat[:, :, 0], b_hat)
        e_res = pyrf.resample(e_xyz, b_xyz).data.astype(np.float64)
        e_perp = e_res - np.sum(e_res * b_hat, axis=1, keepdims=True) * b_hat
        np.testing.assert_allclose(
            np.sum(mat[:, :, 1] * e_perp, axis=1), np.linalg.norm(e_perp, axis=1)
        )

    def test_xyz_frame_vectors(self):
        # 3-vectors: at the times of the time series or of `time` (a
        # distribution); y along x: NaN (no plane)
        b_xyz = generate_ts(64.0, 5, tensor_order=1)
        out = pyrf.xyz_frame([0.0, 0.0, 2.0], b_xyz)
        np.testing.assert_array_equal(out.time.data, b_xyz.time.data)
        np.testing.assert_allclose(out.data[:, :, 0], np.tile([0.0, 0.0, 1.0], (5, 1)))

        vdf = generate_vdf(64.0, 3, [4, 4, 2], energy01=False, species="ions")
        out = pyrf.xyz_frame([1.0, 0.0, 0.0], [1.0, 1.0, 0.0], time=vdf)
        np.testing.assert_array_equal(out.time.data, vdf.time.data)
        np.testing.assert_allclose(out.data[0], np.eye(3), atol=1e-15)

        b_xyz.data[2] = [0.0, 0.0, 3.0]
        out = pyrf.xyz_frame([0.0, 0.0, 1.0], b_xyz)
        self.assertTrue(np.all(np.isnan(out.data[2, :, 1:])))
        self.assertTrue(np.all(np.isfinite(out.data[[0, 1, 3, 4]])))

    @data(
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], {}),  # no time series nor time
        ([0.0, 1.0], [1.0, 0.0, 0.0], {"time": generate_ts(64.0, 5)}),
        (generate_ts(64.0, 5), [1.0, 0.0, 0.0], {}),  # scalar series
    )
    @unpack
    def test_xyz_frame_input(self, x, y, options):
        with self.assertRaises(ValueError):
            pyrf.xyz_frame(x, y, **options)


def _spin_epoch_reference(time, pha_deg, data, n_spins):
    # Literal irf_spin_epoch: interp1 NaN outside, rem, movmedian of n_spins
    # (n // 2 before, (n - 1) // 2 after, omitnan), linear extrapolation
    pha = np.rad2deg(np.unwrap(np.deg2rad(pha_deg)))
    for i_gap in np.flatnonzero(np.diff(pha) < 0):
        pha[i_gap + 1 :] += 360.0
    start = pha[0] - np.fmod(pha[0], 360.0)
    stop = pha[-1] - np.fmod(pha[-1], 360.0) + 360.0
    grid = np.arange(start, stop + 0.25, 0.5)[:-1]
    t_grid = interpolate.interp1d(pha, time, bounds_error=False)(grid)
    f_grid = interpolate.interp1d(time, data, axis=0, bounds_error=False)(t_grid)
    n_sp = len(grid) // 720
    out = np.zeros_like(data)
    ok = np.isfinite(t_grid)
    for i_c in range(data.shape[1]):
        f_c = f_grid[:, i_c].reshape(720, n_sp, order="F")
        model = np.empty_like(f_c)
        for k in range(n_sp):
            i_0 = max(0, k - n_spins // 2)
            i_1 = min(n_sp, k + (n_spins - 1) // 2 + 1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                model[:, k] = np.nanmedian(f_c[:, i_0:i_1], axis=1)
        model = model.reshape(-1, order="F")
        out[:, i_c] = interpolate.interp1d(
            t_grid[ok], model[ok], fill_value="extrapolate"
        )(time)
    return out


@ddt
class SpinEpochTestCase(unittest.TestCase):
    @staticmethod
    def _signal(n_spin=40, f_s=8.0, noise=0.05):
        # Vector signal: spikes at 90 and 270 deg of a 20 s spin (slowly
        # drifting), a slow variation and noise; a NaN block and a gap
        rng = np.random.default_rng(3)
        time = np.arange(0.0, 20.0 * n_spin, 1 / f_s)
        period = 20.0 * (1.0 + 0.002 * np.sin(2 * np.pi * time / 600.0))
        pha = (np.cumsum(360.0 / period / f_s) + 37.0) % 360.0

        def spike(p_0, width):
            return np.exp(-0.5 * (((pha - p_0 + 180.0) % 360.0 - 180.0) / width) ** 2)

        periodic = -2.0 * spike(90.0, 6.0) + 1.5 * spike(270.0, 8.0)
        slow = 0.5 * np.sin(2 * np.pi * time / 400.0)[:, None] * [1.0, -0.5, 0.2]
        data = periodic[:, None] * [1.0, 0.6, -0.3] + slow
        data += noise * rng.standard_normal(data.shape)
        data[1000:1030] = np.nan
        keep = np.ones(len(time), dtype=bool)
        keep[4000:4100] = False
        times = generate_timeline(f_s, len(time))[keep]
        inp = pyrf.ts_vec_xyz(times, data[keep])
        phase = pyrf.ts_scalar(times, pha[keep])
        return inp, phase, time[keep], periodic[keep]

    @data(31, 30, 5)
    def test_spin_epoch_reference(self, n_spins):
        # As irf_spin_epoch: the ends NaN on the phase grid (not the first and
        # last samples repeated), the window of n_spins spins, NaN left out
        inp, phase, time, _ = self._signal()
        result = pyrf.spin_epoch(inp, phase, n_spins=n_spins)
        expected = _spin_epoch_reference(time, phase.data, inp.data, n_spins)
        np.testing.assert_allclose(result.data, expected, rtol=0, atol=1e-12)
        self.assertTrue(np.all(np.isfinite(result.data)))
        xr.testing.assert_identical(result.time, inp.time)

    def test_spin_epoch_units(self):
        # The phase in degrees
        inp, phase, _, _ = self._signal()

        with self.assertWarnsRegex(UserWarning, "phase is assumed in deg"):
            pyrf.spin_epoch(inp, phase.assign_attrs(UNITS="rad"))

    def test_spin_epoch_periodic(self):
        # A signal synchronous with the spin is its own model (to the
        # interpolation onto the 0.5 deg grid, 0.56 deg per sample at 32 Hz);
        # a scalar stays a scalar
        inp, phase, _, periodic = self._signal(f_s=32.0, noise=0.0)
        scalar = pyrf.ts_scalar(inp.time.data, periodic, attrs={"UNITS": "mV/m"})
        result = pyrf.spin_epoch(scalar, phase)
        self.assertEqual(result.shape, scalar.shape)
        self.assertEqual(result.attrs, scalar.attrs)
        np.testing.assert_allclose(result.data, periodic, atol=5e-3)

    def test_spin_epoch_phase_times(self):
        # The phase on its own times (0.4 s, covering inp), as at the times
        # of inp; NaN beyond the times of a phase that ends before inp (the
        # unwrapped phase with a turn over the gap, 227 deg in 12.6 s)
        inp, phase, time, _ = self._signal()
        unwrapped = np.rad2deg(np.unwrap(np.deg2rad(phase.data)))
        unwrapped += 360.0 * np.concatenate([[0], np.cumsum(np.diff(unwrapped) < 0)])
        t_pha = np.arange(0.0, time[-1] + 0.4, 0.4)
        pha = np.interp(t_pha, time, unwrapped)
        pha[-1] = 2 * pha[-2] - pha[-3]
        times = inp.time.data[0] + (t_pha * 1e9).astype("timedelta64[ns]")
        result = pyrf.spin_epoch(inp, pyrf.ts_scalar(times, pha % 360.0))
        expected = pyrf.spin_epoch(inp, phase)
        # (the last sample extrapolated with the phase at the times of inp)
        np.testing.assert_allclose(result.data[:-1], expected.data[:-1], atol=1e-4)

        short = pyrf.ts_scalar(times[:1000], pha[:1000] % 360.0)
        result = pyrf.spin_epoch(inp, short)
        inside = inp.time.data <= times[999]
        self.assertTrue(np.all(np.isnan(result.data[~inside])))
        self.assertTrue(np.all(np.isfinite(result.data[inside])))

    def test_spin_epoch_f_cut(self):
        # The high-pass filter of inp first
        inp, phase, _, _ = self._signal()
        inp = inp.fillna(0.0)
        result = pyrf.spin_epoch(inp, phase, f_cut=0.01)
        expected = pyrf.spin_epoch(pyrf.filt(inp, 0.01, 0.0, 5), phase)
        np.testing.assert_allclose(result.data, expected.data)

    @data(
        (
            [1.0, 2.0],
            None,
            {},
            TypeError,
            "must be xarray.DataArray",
        ),  # not a time series
        (None, [1.0, 2.0], {}, TypeError, "must be xarray.DataArray"),
        (
            generate_ts(8.0, 50, tensor_order=2),
            None,
            {},
            ValueError,
            "scalar or vector",
        ),  # a tensor
        (
            None,
            generate_ts(8.0, 50, tensor_order=1),
            {},
            ValueError,
            "phase must be a scalar",
        ),  # a vector phase
        (None, None, {"n_spins": 0}, ValueError, "n_spins"),
        (None, None, {"n_spins": 2.5}, ValueError, "n_spins"),
        (None, None, {"nan_phase": True}, ValueError, "finite values"),
    )
    @unpack
    def test_spin_epoch_input(self, inp, phase, options, error, message):
        default_inp, default_phase, _, _ = self._signal(n_spin=3)
        inp = default_inp if inp is None else inp
        phase = default_phase.copy() if phase is None else phase
        if options.pop("nan_phase", False):
            phase.data[3] = np.nan
        with self.assertRaisesRegex(error, message):
            pyrf.spin_epoch(inp, phase, **options)

    def test_moving_nanmedian(self):
        # MATLAB movmedian(a, n, 'omitnan') along the first axis, with and
        # without NaN, windows longer than the series, ties; the running
        # median jitted and in Python (the jitted kernel is not covered)
        rng = np.random.default_rng(1)
        clean = rng.standard_normal((50, 4, 2))
        with_nan = clean.copy()
        with_nan[rng.random(with_nan.shape) < 0.2] = np.nan
        with_nan[:, 0, 0] = np.nan
        ties = np.round(clean, 0)
        module = sys.modules["pyrfu.pyrf.spin_epoch"]

        for arr, n_pts in itertools.product([with_nan, clean, ties], [1, 4, 7, 60]):
            expected = np.empty_like(arr)
            for k in range(50):
                window = arr[max(0, k - n_pts // 2) : k + (n_pts - 1) // 2 + 1]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    expected[k] = np.nanmedian(window, axis=0)

            np.testing.assert_allclose(module._moving_nanmedian(arr, n_pts), expected)
            flat = arr.reshape(50, -1)
            np.testing.assert_allclose(
                module._running_nanmedian.py_func(flat, n_pts),
                expected.reshape(50, -1),
            )


if __name__ == "__main__":
    unittest.main()
