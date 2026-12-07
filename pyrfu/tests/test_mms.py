#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import contextlib
import datetime
import importlib
import inspect
import io
import itertools
import json
import logging
import os
import random
import re
import string
import sys
import tempfile
import time
import types
import unittest
import urllib.parse
import warnings
from contextlib import nullcontext
from unittest import mock

# 3rd party imports
import keyring
import keyring.credentials
import keyring.errors
import numpy as np
import pycdfpp
import pytest
import requests
import xarray as xr
from botocore import UNSIGNED
from botocore.exceptions import (
    ClientError,
    IncompleteReadError,
    ReadTimeoutError,
    ResponseStreamingError,
)
from ddt import data, ddt, idata, unpack
from s3transfer.exceptions import RetriesExceededError
from scipy import constants
from scipy.special import gammainc

# Local imports
from .. import mms, pyrf
from ..mms.feeps_flat_field_corrections import g_corr
from ..mms.get_ts import get_ts
from ..mms.tokenize import _DEPRECATED_KEYS
from . import (
    generate_data,
    generate_defatt,
    generate_spectr,
    generate_timeline,
    generate_ts,
    generate_vdf,
)

# Module (pyrfu.mms.list_files_aws is also the name of the function)
list_files_aws_module = importlib.import_module("..mms.list_files_aws", __package__)

TEST_TINT = ["2019-01-01T00:00:00.000000000", "2019-01-01T00:10:00.000000000"]


def _tint_forms(tint):
    r"""The time interval `tint` (two ISO 8601 str) in the forms of
    pyrf.time_clip, which the readers accept."""

    t64 = np.array(tint, dtype="datetime64[ns]")
    return {
        "tuple": tuple(tint),
        "Z": [f"{t_}Z" for t_ in tint],
        "array": np.array(tint),
        "datetime64": list(t64),
        "datetime64 array": t64,
        "datetime": list(t64.astype("datetime64[us]").astype(datetime.datetime)),
        "time series": xr.DataArray(np.zeros(2), coords=[t64], dims=["time"]),
    }


data_units_keys = {
    "flux": "1/(cm^2 s sr keV)",
    "counts": "counts",
    "cps": "1/s",
    "mask": "sector_mask",
}


def _rel_speed(energy, mass=constants.proton_mass):
    # Relativistic speed (m/s) of a particle of kinetic energy energy (eV)
    eps = constants.elementary_charge * np.asarray(energy, dtype=np.float64)
    eps = eps / (mass * constants.c**2)
    return constants.c * np.sqrt(eps * (2.0 + eps)) / (1.0 + eps)


def _rel_factor(energy, mass=constants.proton_mass):
    # Relativistic over classical phase-space density at the same energy flux
    energy = np.asarray(energy, dtype=np.float64)
    gamma = 1.0 + constants.elementary_charge * energy / (mass * constants.c**2)
    return 2.0 * gamma**5 / (gamma + 1.0)


def generate_feeps(f_s, n_pts, data_rate, dtype, lev, units_name, mms_id):

    units_key = data_units_keys[units_name.lower()]

    var = {
        "tmmode": data_rate,
        "dtype": dtype,
        "lev": lev,
        "units_name": units_name,
        "species": dtype[0],
        "mmsId": mms_id,
    }

    eyes = mms.feeps_active_eyes(var, TEST_TINT, mms_id)
    keys = [f"{k}-{eyes[k][i]}" for k in eyes for i in range(len(eyes[k]))]
    feeps_dict = {
        k: generate_spectr(f_s, n_pts, 16, dict(sensor=f"energy-{k}", UNITS=units_key))
        for k in keys
    }

    feeps_dict["spinsectnum"] = pyrf.ts_scalar(
        generate_timeline(f_s, n_pts), np.tile(np.arange(12), n_pts // 12 + 1)[:n_pts]
    )

    feeps_alle = xr.Dataset(feeps_dict)
    feeps_alle.attrs = {**var}

    return feeps_alle


def generate_eis(f_s, n_pts, data_rate, dtype, lev, specie, data_unit, mms_id):
    pref = f"mms{mms_id:d}_epd_eis"
    pref = f"{pref}_{data_rate}_{lev}_{dtype}"

    if data_rate == "brst":
        pref = f"{pref}_{data_rate}_{dtype}"
    else:
        pref = f"{pref}_{dtype}"

    suf = f"{specie}_P1_{data_unit.lower()}_t"

    keys = [f"{pref}_{suf}{t:d}" for t in range(6)]

    spin_nums = pyrf.ts_scalar(
        generate_timeline(f_s, n_pts),
        np.sort(np.tile(np.arange(n_pts // 12 + 1), (12,)))[1 : n_pts + 1],
    )
    sectors = pyrf.ts_scalar(
        generate_timeline(f_s, n_pts),
        np.tile(np.arange(12), n_pts // 12 + 1)[1 : n_pts + 1],
    )

    if dtype.lower() == "extof":
        energies = np.array(
            [
                47.645324,
                54.928681,
                62.419454,
                70.833554,
                80.315371,
                91.00098,
                103.018894,
                116.554129,
                131.801143,
                148.970297,
                168.295534,
                190.060874,
                214.590996,
                242.245343,
                273.466432,
                308.768669,
                348.73539,
                394.035378,
                445.404668,
                503.597543,
                569.429005,
                643.764143,
                727.683404,
                822.660211,
                930.654627,
            ]
        )
    else:
        energies = np.array(
            [
                10.51516,
                11.509144,
                12.612351,
                13.817409,
                15.111664,
                16.55435,
                18.134081,
                19.857029,
                21.774935,
                23.807037,
                26.021971,
                28.526016,
                31.215776,
                34.228877,
                37.604494,
                41.116729,
                45.29041,
                51.412368,
                58.570702,
                65.951929,
                75.09237,
            ]
        )

    eis_dict = {"spin": spin_nums, "sector": sectors}

    for i, k in enumerate(keys):
        eis_dict[f"t{i:d}"] = generate_spectr(f_s, n_pts, len(energies))
        eis_dict[f"look_t{i:d}"] = generate_ts(f_s, n_pts, tensor_order=1)
        eis_dict[f"pitch_angle_t{i:d}"] = pyrf.ts_scalar(
            generate_timeline(f_s, n_pts), np.linspace(0.0, 180.0, n_pts)
        )

    eis_dict["quality"] = pyrf.ts_scalar(
        generate_timeline(f_s, n_pts), np.zeros(n_pts, dtype=np.uint32)
    )

    # glob_attrs = {**outdict["spin"].attrs["GLOBAL"], **var}
    glob_attrs = {
        "delta_energy_plus": 0.5 * np.ones(len(energies)),
        "delta_energy_minus": 0.5 * np.ones(len(energies)),
        "species": specie,
        "randattrs": "".join(random.choice(string.ascii_lowercase) for _ in range(10)),
    }

    # Build Dataset
    eis = xr.Dataset(eis_dict, attrs=glob_attrs)
    eis = eis.assign_coords(energy=energies)

    return eis


def _mms_keys():
    test_path = os.path.dirname(os.path.abspath(__file__))

    root_path = os.path.join(os.path.split(test_path)[0], "mms")

    with open(
        os.sep.join([root_path, "mms_keys.json"]), "r", encoding="utf-8"
    ) as json_file:
        keys_ = json.load(json_file)

    # The deprecated keys left out (they warn; tested on their own)
    all_keys = [
        key
        for instrument in keys_.values()
        for key in instrument
        if key not in _DEPRECATED_KEYS
    ]
    return all_keys


@ddt
class CalcEpsilonTestCase(unittest.TestCase):
    @data(
        (
            generate_vdf(64.0, 100, (32, 16, 16), energy01=False, species="bazinga"),
            generate_vdf(64.0, 100, (32, 16, 16), energy01=False, species="bazinga"),
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=0),
        ),
        (
            generate_vdf(64.0, 100, (32, 16, 16), energy01=False, species="ions"),
            generate_vdf(64.0, 100, (32, 16, 16), energy01=False, species="ions"),
            generate_ts(32.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=0),
        ),
    )
    @unpack
    def test_calc_epsilon_input(self, vdf, model_vdf, n_s, sc_pot):
        with self.assertRaises(ValueError):
            mms.calculate_epsilon(vdf, model_vdf, n_s, sc_pot)

    @data(
        (
            generate_vdf(
                64.0,
                100,
                (32, 16, 16),
                energy01=False,
                species="ions",
                units="s^3/cm^6",
            ),
            generate_vdf(
                64.0,
                100,
                (32, 16, 16),
                energy01=False,
                species="ions",
                units="s^3/cm^6",
            ),
            {},
        ),
        (
            generate_vdf(
                64.0, 100, (32, 16, 16), energy01=False, species="ions", units="s^3/m^6"
            ),
            generate_vdf(
                64.0,
                100,
                (32, 16, 16),
                energy01=False,
                species="ions",
                units="s^3/km^6",
            ),
            {},
        ),
        (
            generate_vdf(64.0, 100, (32, 16, 16), energy01=False, species="electrons"),
            generate_vdf(64.0, 100, (32, 16, 16), energy01=False, species="electrons"),
            {},
        ),
        (
            generate_vdf(64.0, 100, (32, 16, 16), energy01=True, species="ions"),
            generate_vdf(64.0, 100, (32, 16, 16), energy01=True, species="ions"),
            {},
        ),
    )
    @unpack
    def test_calc_epsilon_output(self, vdf, model_vdf, kwargs):
        sc_pot = generate_ts(64.0, 100, tensor_order=0)
        mms.calculate_epsilon(
            vdf,
            self._on_grid(model_vdf, vdf, sc_pot),
            generate_ts(64.0, 100, tensor_order=0),
            sc_pot,
            **kwargs,
        )

    @staticmethod
    def _on_grid(model, vdf, sc_pot):
        # The model on the grid of vdf corrected for sc_pot, E + q V (at least
        # 0), as make_model_vdf and make_model_kappa make it
        module = sys.modules["pyrfu.mms.calculate_epsilon"]
        energy = vdf.energy.data.astype(np.float64)
        energy = energy + module._charge(vdf) * pyrf.resample(sc_pot, vdf).data[:, None]
        out = model.copy(deep=True)
        out["energy"] = vdf.energy.copy(data=np.clip(energy, 0.0, None))
        return out

    @staticmethod
    def _maxwellian(widths="attrs", alternating=False):
        # FPI-like skymap of a drifting proton Maxwellian (n = 1 cm^-3)
        energy1 = None
        if alternating:
            energy1 = 10.0 * 3000.0 ** ((np.arange(32) + 0.5) / 31)

        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(
            1.0, 1000.0, [200.0, 0.0, 0.0], n_t=4, energy1=energy1
        )
        vdf.data.attrs["UNITS"] = "s^3/cm^6"

        if widths == "missing":
            del vdf.attrs["delta_energy_minus"], vdf.attrs["delta_energy_plus"]
        elif widths == "None":
            # get_dist sets missing widths to None
            vdf.attrs["delta_energy_minus"] = vdf.attrs["delta_energy_plus"] = None

        n_s = pyrf.ts_scalar(vdf.time.data, np.ones(4))
        return vdf, n_s

    @data(
        ("attrs", False),
        ("missing", False),
        ("None", False),
        ("missing", True),
    )
    @unpack
    def test_calc_epsilon_values(self, widths, alternating):
        # epsilon = int |f - f_model| d3v / (2 n): 0 for identical distributions
        # and 1/2 for a zero model, also with a single energy table, without
        # energy widths or with widths set to None
        vdf, n_s = self._maxwellian(widths, alternating)
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(4))

        eps = mms.calculate_epsilon(vdf, vdf.copy(deep=True), n_s, sc_pot)
        np.testing.assert_allclose(eps.data, 0.0, atol=1e-12)
        self.assertEqual(eps.attrs["UNITS"], "")

        model = vdf.copy(deep=True)
        model.data.data[...] = 0.0
        eps = mms.calculate_epsilon(vdf, model, n_s, sc_pot)
        np.testing.assert_allclose(eps.data, 0.5, rtol=0.01)

    def test_calc_epsilon_feeps_rings(self):
        # Uneven polar bins (the four FEEPS rings, 0-35, 35-90, 90-145 and
        # 145-180 deg): the solid angles of the delta_theta widths, so that a
        # zero model gives 1/2 with the density of psd_moments
        sky = mms.feeps_skymap(_feeps_skymap_case("brst", 256))
        sky = pyrf.time_clip(sky, [sky.time.data[0], sky.time.data[0]])
        sc_pot = pyrf.ts_scalar(sky.time.data, np.zeros(1), {"UNITS": "V"})
        n_s = mms.psd_moments(sky, sc_pot)[0]
        model = sky.copy(deep=True)
        model.data.data[...] = 0.0

        eps = mms.calculate_epsilon(sky, model, n_s, sc_pot)
        np.testing.assert_allclose(eps.data, 0.5, rtol=1e-10)

    def test_calc_epsilon_no_data(self):
        # A time without data: NaN, not 0
        vdf, n_s = self._maxwellian("attrs", False)
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(4))
        model = vdf.copy(deep=True)
        model.data.data[...] = 0.0
        vdf.data.data[1] = np.nan

        eps = mms.calculate_epsilon(vdf, model, n_s, sc_pot)
        self.assertTrue(np.isnan(eps.data[1]))
        np.testing.assert_allclose(eps.data[[0, 2, 3]], 0.5, rtol=0.01)

    def test_calc_epsilon_charge(self):
        # Ions of charge q gain q V, as in psd_moments
        vdf, n_s = self._maxwellian("attrs", False)
        vdf.attrs["species"] = "helium++"
        model = vdf.copy(deep=True)
        model.data.data[...] = 0.0

        def eps(charge, potential):
            sc_pot = pyrf.ts_scalar(vdf.time.data, np.full(4, potential))
            ions = vdf.assign_attrs(charge=charge)
            on_grid = self._on_grid(model, ions, sc_pot)
            return mms.calculate_epsilon(ions, on_grid, n_s, sc_pot).data

        np.testing.assert_allclose(eps(2, 5.0), eps(1, 10.0), rtol=1e-12)
        self.assertGreater(np.max(np.abs(eps(1, 10.0) - eps(1, 5.0))), 1e-6)

    def test_calc_epsilon_units_and_channels(self):
        # The same in any units of vdf_convert (ValueError for others), e.g.
        # the HPCA spelling or a differential energy flux; fewer channels,
        # less difference; a relativistic phase-space density as it is (FPI
        # ones converted: 1e-4 for 1 keV protons)
        vdf, n_s = self._maxwellian()
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(4))
        model = vdf.copy(deep=True)
        model.data.data[...] = 0.0
        expected = mms.calculate_epsilon(vdf, model, n_s, sc_pot).data

        vdf_def = mms.vdf_convert(vdf, "keV/(cm^2 s sr keV)")
        eps = mms.calculate_epsilon(vdf_def, model, n_s, sc_pot)
        np.testing.assert_allclose(eps.data, expected, rtol=1e-12)

        for units, scale in [("s^3/m^6", 1e12), ("s^3/km^6", 1e30), ("cm^-6 s^3", 1)]:
            vdf_u = vdf.copy(deep=True)
            model_u = model.copy(deep=True)
            vdf_u.data.data[...] *= scale
            for inp in [vdf_u, model_u]:
                inp.data.attrs["UNITS"] = units
            eps = mms.calculate_epsilon(vdf_u, model_u, n_s, sc_pot)
            np.testing.assert_allclose(eps.data, expected, rtol=1e-12)

        model.data.attrs["UNITS"] = "counts"
        with self.assertRaisesRegex(ValueError, "Units not supported"):
            mms.calculate_epsilon(vdf, model, n_s, sc_pot)
        model.data.attrs["UNITS"] = "s^3/cm^6"

        eps = mms.calculate_epsilon(vdf, model, n_s, sc_pot, en_channels=[0, 16])
        self.assertTrue(np.all((eps.data > 0) & (eps.data < expected)))
        with self.assertRaises(TypeError):
            mms.calculate_epsilon(vdf, model, n_s, sc_pot, en_channels=(0, 16))

        for inp in [vdf, model]:
            inp.attrs["relativistic"] = True
        eps = mms.calculate_epsilon(vdf, model, n_s, sc_pot)
        self.assertFalse(np.allclose(eps.data, expected, rtol=1e-6, atol=0.0))
        np.testing.assert_allclose(eps.data, expected, rtol=1e-3)

    def test_calc_epsilon_units(self):
        # The moments and the potential in the units of the factors of
        # make_model_kappa and calculate_epsilon: others warn
        vdf, n_s = self._maxwellian()
        time = vdf.time.data
        v_xyz = pyrf.ts_vec_xyz(time, np.tile([200.0, 0.0, 0.0], (4, 1)))
        t_s = pyrf.ts_scalar(time, np.full(4, 1000.0))
        sc_pot = pyrf.ts_scalar(time, np.full(4, 8.0))
        model = mms.make_model_kappa(vdf, n_s, v_xyz, t_s, 30.0, sc_pot=sc_pot)

        for inp, name, units in [
            (n_s, "n_s", "m^-3"),
            (sc_pot, "sc_pot", "mV"),
            (v_xyz, "v_xyz_s", "m/s"),
            (t_s, "t_s", "K"),
        ]:
            inp.attrs["UNITS"] = units

            with self.assertWarnsRegex(UserWarning, f"{name} is assumed"):
                mms.make_model_kappa(vdf, n_s, v_xyz, t_s, 30.0, sc_pot=sc_pot)

            if name in ["n_s", "sc_pot"]:
                with self.assertWarnsRegex(UserWarning, f"{name} is assumed"):
                    mms.calculate_epsilon(vdf, model, n_s, sc_pot)

            del inp.attrs["UNITS"]

    def test_calc_epsilon_corrected_grid(self):
        # The energies of vdf are corrected for sc_pot (E + q V), then checked
        # against those of the model: a model of make_model_kappa with the
        # same potential passes; one on the measured energies, or made with
        # another potential, raises
        vdf, n_s = self._maxwellian()
        time = vdf.time.data
        v_xyz = pyrf.ts_vec_xyz(time, np.tile([200.0, 0.0, 0.0], (4, 1)))
        t_s = pyrf.ts_scalar(time, np.full(4, 1000.0))
        sc_pot = pyrf.ts_scalar(time, np.full(4, 8.0))

        model = mms.make_model_kappa(vdf, n_s, v_xyz, t_s, 30.0, sc_pot=sc_pot)
        eps = mms.calculate_epsilon(vdf, model, n_s, sc_pot)
        self.assertTrue(np.all(eps.data < 0.1))

        measured = mms.make_model_kappa(vdf, n_s, v_xyz, t_s, 30.0)
        other = mms.make_model_kappa(vdf, n_s, v_xyz, t_s, 30.0, sc_pot=sc_pot * 2)

        for wrong in [measured, other]:
            with self.assertRaisesRegex(ValueError, "corrected for the spacecraft"):
                mms.calculate_epsilon(vdf, wrong, n_s, sc_pot)

    def test_calc_epsilon_model_bins(self):
        # Times and angles of the model must be those of the data
        vdf, n_s = self._maxwellian()
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(len(vdf.time)))
        later = vdf.assign_coords(time=vdf.time.data + np.timedelta64(1, "s"))
        turned = vdf.assign_coords(phi=vdf.phi + 1.0)
        fewer = vdf.isel(idx2=slice(0, 8))

        for model, name in [(later, "time"), (turned, "phi"), (fewer, "theta")]:
            with self.assertRaisesRegex(ValueError, f"different {name}"):
                mms.calculate_epsilon(vdf, model, n_s, sc_pot)

    def test_calc_epsilon_phi_1d(self):
        # phi as (phi,): as with phi as (time, phi)
        vdf, n_s = self._maxwellian()
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(4))
        model = vdf.copy(deep=True)
        model.data.data[...] = 0.0
        expected = mms.calculate_epsilon(vdf, model, n_s, sc_pot)

        vdf["phi"] = ("idx1", vdf.phi.data[0])
        eps = mms.calculate_epsilon(vdf, model, n_s, sc_pot)
        np.testing.assert_allclose(eps.data, expected.data, rtol=1e-12)

    def test_calc_epsilon_straddling_sc_pot(self):
        # Channels whose lower edge is below the spacecraft potential are kept
        # (no sqrt of a negative energy); compare with a direct sum
        vdf, n_s = self._maxwellian()
        v_sc = -25.0  # ions: the corrected energy is E + V = E - 25 eV
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.full(4, v_sc))
        model = self._on_grid(vdf, vdf, sc_pot)
        model.data.data[...] = 0.0
        eps = mms.calculate_epsilon(vdf, model, n_s, sc_pot)

        energy = vdf.energy.data[0]
        e_minus = vdf.attrs["delta_energy_minus"][0]
        e_plus = vdf.attrs["delta_energy_plus"][0]
        self.assertTrue(np.any((energy - e_minus < 25.0) & (energy + e_plus > 25.0)))

        def speed(e_kin):
            return _rel_speed(np.clip(e_kin - 25.0, 0.0, None))

        w_v = speed(energy) ** 2 * (speed(energy + e_plus) - speed(energy - e_minus))
        # Solid angles of the 11.25 deg bins, dphi dcos(theta)
        theta = np.deg2rad(vdf.theta.data)
        half = np.deg2rad(11.25) / 2
        w_ang = np.deg2rad(11.25) * (np.cos(theta - half) - np.cos(theta + half))
        # The classical phase-space density, as relativistic (speeds and volumes)
        f_si = vdf.data.data[0] * 1e12 * _rel_factor(energy)[:, None, None]
        expected = np.sum(f_si * w_v[:, None, None] * w_ang[None, None, :]) / 2e6
        np.testing.assert_allclose(eps.data, expected, rtol=1e-10)


class CorrectEdpProbeTimingTestCase(unittest.TestCase):
    def test_correct_edp_probe_timing_values(self):
        # Probe potentials linear in time, sampled as in the EDP processing:
        # V3 and V5 7.629 and 15.259 us late, V2, V4, V6 reconstructed from
        # E12, E34, E56 sampled 26.703, 30.518 and 34.332 us late
        time = generate_timeline(8192.0, 100)
        t_sec = (time - time[0]) / np.timedelta64(1, "s")
        offset = np.array([1.0, 1.5, -2.0, 0.5, 3.0, 2.5])
        rate = np.array([1e3, -2e3, 3e3, 1e3, -1e3, 4e3])

        def pot(i, delay=0.0):
            return offset[i] + rate[i] * (t_sec + delay)

        v_odd = [pot(0), pot(2, 7.629e-6), pot(4, 15.259e-6)]
        v_l2 = []
        for i, (delay, length) in enumerate(
            zip([26.703e-6, 30.518e-6, 34.332e-6], [0.120, 0.120, 0.0292])
        ):
            e_meas = (pot(2 * i, delay) - pot(2 * i + 1, delay)) / length
            v_l2 += [v_odd[i], v_odd[i] - e_meas * length]

        sc_pot = xr.DataArray(
            np.column_stack(v_l2),
            coords=[time, np.arange(1, 7)],
            dims=["time", "probe"],
            attrs={"UNITS": "V"},
        )
        sc_pot_data = sc_pot.data.copy()

        result = mms.correct_edp_probe_timing(sc_pot)

        expected = np.column_stack([pot(i) for i in range(6)])
        np.testing.assert_allclose(result.data, expected, atol=1e-9)
        self.assertTupleEqual(result.dims, ("time", "probe"))
        np.testing.assert_array_equal(result.probe.data, np.arange(1, 7))
        self.assertEqual(result.attrs["UNITS"], "V")
        np.testing.assert_array_equal(sc_pot.data, sc_pot_data)


class ConfigCacheTestCase(unittest.TestCase):
    # The configuration and the SDC session are cached until the configuration
    # file changes (e.g., mms.db_init)

    @staticmethod
    def _write_config(path, default, rights="public", mtime_ns=None):
        config = {
            "default": default,
            "local": ".",
            "sdc": {"rights": rights, "username": "u"},
            "aws": "",
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(config, file)
        if mtime_ns is not None:
            os.utime(path, ns=(mtime_ns, mtime_ns))

    def test_read_config_refresh(self):
        # Read once until the file changes, as a copy (the readers of
        # list_files_aws, list_files_sdc, copy_files and db_get_ts read the file
        # themselves, without the default settings)
        module = importlib.import_module("pyrfu.mms.db_init")
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "config.json")
            self._write_config(path, "local", mtime_ns=10**18)
            with (
                mock.patch.object(module, "MMS_CFG_PATH", path),
                mock.patch.object(
                    module, "read_config", wraps=module.read_config
                ) as read,
            ):
                module._read_config_cached.cache_clear()
                config = module._read_config()
                config["default"] = "changed by the caller"
                self.assertEqual(module._read_config()["default"], "local")
                self.assertEqual(read.call_count, 1)

                self._write_config(path, "aws", mtime_ns=10**18 + 10**9)
                self.assertEqual(module._read_config()["default"], "aws")
                self.assertEqual(read.call_count, 2)
                module._read_config_cached.cache_clear()

    def test_read_config_not_a_dict(self):
        # A configuration file that is not a JSON object: the default settings
        module = importlib.import_module("pyrfu.mms.db_init")
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "config.json")
            with open(path, "w", encoding="utf-8") as file:
                json.dump(["aws"], file)

            with mock.patch.object(module, "MMS_CFG_PATH", path):
                self.assertDictEqual(module._read_config(), module._DEFAULT_CONFIG)

    def test_read_config_other_path(self):
        # Another configuration file with the same modification time is read
        module = importlib.import_module("pyrfu.mms.db_init")
        with tempfile.TemporaryDirectory() as root:
            module._read_config_cached.cache_clear()
            for default in ["local", "aws"]:
                path = os.path.join(root, f"config_{default}.json")
                self._write_config(path, default, mtime_ns=10**18)
                with mock.patch.object(module, "MMS_CFG_PATH", path):
                    self.assertEqual(module._read_config()["default"], default)
            module._read_config_cached.cache_clear()

    def test_read_config_every_reader(self):
        # Every reader reads the configuration of db_init (db_get_ts and
        # list_files_aws read the file of their own MMS_CFG_PATH), completed
        # with the default settings
        db_get_ts = importlib.import_module("pyrfu.mms.db_get_ts")
        aws = importlib.import_module("pyrfu.mms.list_files_aws")
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "config.json")
            for config, default, bucket in [
                ({"default": "aws", "aws": "my-bucket/x"}, "aws", "my-bucket"),
                ({"local": root}, "local", "gov-nasa-hdrl-data1"),
            ]:
                with open(path, "w", encoding="utf-8") as file:
                    json.dump(config, file)

                with mock.patch.object(
                    sys.modules["pyrfu.mms.db_init"], "MMS_CFG_PATH", path
                ):
                    self.assertEqual(db_get_ts._resolve_source("default"), default)
                    self.assertEqual(aws._bucket_and_prefix()[0], bucket)

    def test_login_lasp_refresh(self):
        module = importlib.import_module("pyrfu.mms.list_files_sdc")
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "config.json")
            self._write_config(path, "sdc", mtime_ns=10**18)
            with (
                mock.patch.object(
                    sys.modules["pyrfu.mms.db_init"], "MMS_CFG_PATH", path
                ),
                mock.patch.object(module.requests, "Session") as session_cls,
                mock.patch.object(module, "_get_credential", return_value=None),
            ):
                module._login_lasp_cached.cache_clear()
                first = module._login_lasp()
                self.assertIs(module._login_lasp()[0], first[0])
                self.assertEqual(session_cls.call_count, 1)

                self._write_config(path, "sdc", mtime_ns=10**18 + 10**9)
                module._login_lasp()
                self.assertEqual(session_cls.call_count, 2)
                module._login_lasp_cached.cache_clear()


class LoginLaspCredentialsTestCase(unittest.TestCase):
    # The SDC credentials are only read and sent for the SITL access

    def _login(self, rights, credential):
        module = importlib.import_module("pyrfu.mms.list_files_sdc")
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "config.json")
            ConfigCacheTestCase._write_config(path, "sdc", rights=rights)
            with (
                mock.patch.object(
                    sys.modules["pyrfu.mms.db_init"], "MMS_CFG_PATH", path
                ),
                mock.patch.object(module.requests, "Session") as session_cls,
                mock.patch.object(
                    module, "_get_credential", return_value=credential
                ) as get_credential,
            ):
                module._login_lasp_cached.cache_clear()
                try:
                    _, _, lasp_url = module._login_lasp()
                finally:
                    module._login_lasp_cached.cache_clear()

        return session_cls.return_value, get_credential, lasp_url

    def test_login_lasp_public(self):
        # The SITL password is not sent with public requests
        credential = keyring.credentials.SimpleCredential("u", "secret")
        session, get_credential, lasp_url = self._login("public", credential)
        get_credential.assert_not_called()
        self.assertNotIsInstance(session.auth, tuple)
        self.assertIn("/public/", lasp_url)

    def test_login_lasp_sitl(self):
        credential = keyring.credentials.SimpleCredential("u", "secret")
        session, get_credential, lasp_url = self._login("sitl", credential)
        get_credential.assert_called_once_with("u")
        self.assertTupleEqual(session.auth, ("u", "secret"))
        self.assertIn("/sitl/", lasp_url)

        with self.assertRaises(OSError):
            self._login("sitl", None)

    def test_login_lasp_invalid_rights(self):
        # Rights of a configuration written by hand (db_init checks them)
        with self.assertRaisesRegex(ValueError, "'team'"):
            self._login("team", None)


class _MemoryKeyring:
    # In-memory keyring backend with a given priority (>= 1: system keyring)
    def __init__(self, priority):
        self.priority = priority
        self.passwords = {}
        self.file_path = "/nowhere/keyring_pass.cfg"

    def get_credential(self, service, username):
        password = self.passwords.get((service, username))

        if password:
            return keyring.credentials.SimpleCredential(username, password)
        return None

    def set_password(self, service, username, password):
        self.passwords[(service, username)] = password

    def delete_password(self, service, username):
        if self.passwords.pop((service, username), None) is None:
            raise keyring.errors.PasswordDeleteError("not found")


class DbInitCredentialsTestCase(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module("pyrfu.mms.db_init")
        self.plaintext = _MemoryKeyring(0.5)

    def _db_init(self, system, **kwargs):
        with tempfile.TemporaryDirectory() as root:
            with (
                mock.patch.object(
                    self.module, "MMS_CFG_PATH", os.path.join(root, "c.json")
                ),
                mock.patch.object(
                    self.module.keyring, "get_keyring", return_value=system
                ),
                mock.patch.object(
                    self.module, "PlaintextKeyring", return_value=self.plaintext
                ),
                mock.patch.object(self.module.keyring, "set_keyring") as set_keyring,
            ):
                self.module.db_init(local=root, sdc="sitl", **kwargs)
                credential = self.module._get_credential(kwargs["sdc_username"])

        set_keyring.assert_not_called()  # the process keyring is not changed
        return credential

    def test_db_init_system_keyring(self):
        # Saved in the system keyring, and the old plaintext copy is removed
        system = _MemoryKeyring(5)
        self.plaintext.set_password("mms-sdc", "louis", "old")

        credential = self._db_init(system, sdc_username="louis", sdc_password="new")

        self.assertEqual(credential.password, "new")
        self.assertDictEqual(system.passwords, {("mms-sdc", "louis"): "new"})
        self.assertDictEqual(self.plaintext.passwords, {})

    def test_db_init_system_keyring_first_password(self):
        # Saved in the system keyring when there is no plaintext copy to
        # remove (the deletion raises PasswordDeleteError, which is ignored)
        system = _MemoryKeyring(5)

        credential = self._db_init(system, sdc_username="louis", sdc_password="pw")

        self.assertEqual(credential.password, "pw")
        self.assertDictEqual(system.passwords, {("mms-sdc", "louis"): "pw"})
        self.assertDictEqual(self.plaintext.passwords, {})

    def test_db_init_first_configuration(self):
        # Without a configuration file nor local path, the current directory,
        # saved as an absolute path (not ".")
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as root:
            os.chdir(root)
            try:
                with contextlib.ExitStack() as stack:
                    for patch in self._patched(root, _MemoryKeyring(5)):
                        stack.enter_context(patch)
                    self.module.db_init(default="aws")
                    config = self._config(root)
                expected = os.getcwd()
            finally:
                os.chdir(cwd)

        self.assertEqual(config["default"], "aws")
        self.assertEqual(config["local"], expected)

    def test_db_init_no_system_keyring(self):
        # Without system keyring, saved in plain text with a warning
        system = _MemoryKeyring(0)
        with self.assertLogs("pyrfu", level="WARNING"):
            credential = self._db_init(system, sdc_username="louis", sdc_password="pw")

        self.assertEqual(credential.password, "pw")
        self.assertDictEqual(system.passwords, {})
        self.assertDictEqual(self.plaintext.passwords, {("mms-sdc", "louis"): "pw"})

    def _patched(self, root, system):
        # Temporary configuration file and in-memory keyrings
        return [
            mock.patch.object(
                self.module, "MMS_CFG_PATH", os.path.join(root, "c.json")
            ),
            mock.patch.object(self.module.keyring, "get_keyring", return_value=system),
            mock.patch.object(
                self.module, "PlaintextKeyring", return_value=self.plaintext
            ),
        ]

    def _config(self, root):
        with open(os.path.join(root, "c.json"), encoding="utf-8") as file:
            return json.load(file)

    def test_db_init_keeps_other_settings(self):
        # Only the given settings change
        system = _MemoryKeyring(5)
        system.set_password("mms-sdc", "louis", "secret")
        with tempfile.TemporaryDirectory() as root:
            other = os.path.join(root, "other")
            os.makedirs(other)
            with contextlib.ExitStack() as stack:
                for patch in self._patched(root, system):
                    stack.enter_context(patch)
                self.module.db_init("aws", root, "sitl", "louis", aws="b/p")
                self.module.db_init(local=other)
                self.module.db_init(default="local")
                config = self._config(root)

        self.assertDictEqual(
            config,
            {
                "default": "local",
                "local": other,
                "sdc": {"rights": "sitl", "username": "louis"},
                "aws": "b/p",
                "cache": {"enabled": True, "size": 1e9, "max_age": 4.0, "dir": ""},
            },
        )

    def test_db_init_keyring_untouched_without_password(self):
        # No placeholder is stored, and an existing credential is kept
        system = _MemoryKeyring(5)
        system.set_password("mms-sdc", "louis", "secret")
        with tempfile.TemporaryDirectory() as root:
            with contextlib.ExitStack() as stack:
                for patch in self._patched(root, system):
                    stack.enter_context(patch)
                self.module.db_init(local=root)
                self.module.db_init(sdc_username="louis")
                self.assertDictEqual(system.passwords, {("mms-sdc", "louis"): "secret"})
                self.assertDictEqual(self.plaintext.passwords, {})

                # SITL rights without credentials: a warning
                with self.assertLogs("pyrfu", level="WARNING"):
                    self.module.db_init(sdc="sitl", sdc_username="nobody")
                with self.assertRaises(ValueError):
                    self.module.db_init(sdc_password="pw")

        self.assertDictEqual(system.passwords, {("mms-sdc", "louis"): "secret"})
        self.assertDictEqual(self.plaintext.passwords, {})

    def test_db_init_reset(self):
        system = _MemoryKeyring(5)
        system.set_password("mms-sdc", "louis", "secret")
        with tempfile.TemporaryDirectory() as root:
            with contextlib.ExitStack() as stack:
                for patch in self._patched(root, system):
                    stack.enter_context(patch)
                self.module.db_init("aws", root, "sitl", "louis", aws="b/p")
                self.module.db_init(local=root, reset=True)
                config = self._config(root)

        self.assertDictEqual(
            config,
            {
                "default": "local",
                "local": root,
                "sdc": {"rights": "public", "username": "username"},
                "aws": "",
                "cache": {"enabled": True, "size": 1e9, "max_age": 4.0, "dir": ""},
            },
        )
        self.assertDictEqual(system.passwords, {("mms-sdc", "louis"): "secret"})

    def test_get_credential_previous_versions(self):
        # Credentials saved in plain text by previous versions are still found
        self.plaintext.set_password("mms-sdc", "louis", "old")
        with (
            mock.patch.object(
                self.module.keyring, "get_keyring", return_value=_MemoryKeyring(5)
            ),
            mock.patch.object(
                self.module, "PlaintextKeyring", return_value=self.plaintext
            ),
        ):
            self.assertEqual(self.module._get_credential("louis").password, "old")


class MmsConfigPathTestCase(unittest.TestCase):
    # The MMS configuration lives in the user configuration directory, created
    # from the package configuration the first time
    def setUp(self):
        self.module = importlib.import_module("pyrfu.mms.db_init")
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_dir.cleanup)
        self.package = os.path.join(self.tmp_dir.name, "package_config.json")
        with open(self.package, "w", encoding="utf-8") as file:
            json.dump({"default": "aws"}, file)
        self.user_dir = os.path.join(self.tmp_dir.name, "user", "pyrfu")

        for patch in [
            mock.patch.object(self.module, "_PACKAGE_CFG_PATH", self.package),
            mock.patch(
                "pyrfu._core.user_config.platformdirs.user_config_dir",
                return_value=self.user_dir,
            ),
        ]:
            patch.start()
            self.addCleanup(patch.stop)

    def test_config_path_migration(self):
        # Created from the package configuration the first time, then kept
        path = self.module._user_config_path()
        self.assertEqual(path, os.path.join(self.user_dir, "mms_config.json"))
        with open(path, encoding="utf-8") as file:
            self.assertDictEqual(json.load(file), {"default": "aws"})

        with open(path, "w", encoding="utf-8") as file:
            json.dump({"default": "sdc"}, file)
        self.assertEqual(self.module._user_config_path(), path)
        with open(path, encoding="utf-8") as file:
            self.assertDictEqual(json.load(file), {"default": "sdc"})

    def test_config_path_not_writable(self):
        # The package configuration is used if the user directory is not writable
        with mock.patch("pyrfu._core.user_config.shutil.copyfile", side_effect=OSError):
            self.assertEqual(self.module._user_config_path(), self.package)

    def test_db_init_write_at_once(self):
        # Write at once: a failed write leaves the previous configuration
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "c.json")
            with open(path, "w", encoding="utf-8") as file:
                json.dump({"default": "aws", "local": root}, file)

            with mock.patch.object(self.module, "MMS_CFG_PATH", path):
                with self.assertRaises(TypeError):
                    self.module.db_init(aws=object())

                with open(path, encoding="utf-8") as file:
                    self.assertEqual(json.load(file)["default"], "aws")
                self.assertListEqual(os.listdir(root), ["c.json"])


class DbGetTsTestCase(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module("pyrfu.mms.db_get_ts")

    def _ts(self, i_file, value):
        # 3 samples per file, 1 s apart, starting 10 s after each other
        times = generate_timeline(
            1.0, 3, ref_time=f"2019-01-01T00:00:{10 * i_file:02d}"
        )
        return pyrf.ts_scalar(times, np.full(3, value, dtype=float))

    def test_db_get_ts_dict_one_read_per_file(self):
        # All the variables are read from each file once (one download from the
        # SDC or AWS), and appended in time
        session = mock.Mock()
        sources = (["file0", "file1"], session, {})
        names = ["var_a", "var_b", "var_c"]

        def get_ts(content, cdf_name, tint):
            return self._ts(int(content[-1:]), names.index(cdf_name))

        with mock.patch.object(
            self.module, "_list_files_sources", return_value=sources
        ):
            with mock.patch.object(
                self.module,
                "_get_file_content_sources",
                side_effect=lambda r, f, *_: f.encode(),
            ) as download:
                with mock.patch.object(self.module, "get_ts", side_effect=get_ts):
                    out = self.module._db_get_ts_dict(
                        "mms1_feeps_brst_l2_electron",
                        names,
                        ["a", "b"],
                        False,
                        "",
                        "SDC",
                    )

        self.assertEqual(download.call_count, 2)
        self.assertEqual(download.call_args_list[0].args[:2], ("sdc", "file0"))
        session.close.assert_not_called()  # shared, cached session

        for value, name in enumerate(names):
            self.assertEqual(len(out[name]), 6)
            np.testing.assert_array_equal(out[name].data, value)

    def test_db_get_ts_dict_support(self):
        # Non-record-varying support variables: the first record of the first
        # file that has them, without time; missing ones are left out
        sources = (["file0", "file1"], mock.Mock(), {})
        cdfs = {
            b"file0": {"var_s": types.SimpleNamespace(values=np.array([[1, 2, 3]]))},
            b"file1": {
                "var_s": types.SimpleNamespace(values=np.array([[9, 9, 9]])),
                "var_t": types.SimpleNamespace(values=np.array([[4, 5]])),
            },
        }

        with mock.patch.object(
            self.module, "_list_files_sources", return_value=sources
        ):
            with mock.patch.object(
                self.module,
                "_get_file_content_sources",
                side_effect=lambda r, f, *_: f.encode(),
            ):
                with mock.patch.object(self.module, "load", side_effect=cdfs.get):
                    with mock.patch.object(
                        self.module, "get_ts", return_value=self._ts(0, 1.0)
                    ):
                        out = self.module._db_get_ts_dict(
                            "mms1_feeps_brst_l2_electron",
                            ["var_a"],
                            ["a", "b"],
                            False,
                            "",
                            "sdc",
                            support_names=["var_s", "var_t", "var_u"],
                        )

        np.testing.assert_array_equal(out["var_s"], [1, 2, 3])
        np.testing.assert_array_equal(out["var_t"], [4, 5])
        self.assertNotIn("var_u", out)
        self.assertIsInstance(out["var_a"], xr.DataArray)

    def test_db_get_ts_no_file(self):
        session = mock.Mock()

        with mock.patch.object(
            self.module, "_list_files_sources", return_value=([], session, {})
        ):
            with self.assertRaises(FileNotFoundError):
                mms.db_get_ts("mms1_fgm_srvy_l2", "b", ["a", "b"], source="sdc")

        session.close.assert_not_called()  # shared, cached session

    def test_db_get_ts_value_verbose(self):
        # The time series of the variable, the loading logged when verbose
        ts = self._ts(0, 1.0)
        with mock.patch.object(
            self.module, "_list_files_sources", return_value=(["file"], None, {})
        ):
            with mock.patch.object(
                self.module, "_get_file_content_sources", return_value=b"cdf"
            ):
                with mock.patch.object(self.module, "get_ts", return_value=ts):
                    with self.assertLogs("pyrfu", level="INFO") as logs:
                        out = mms.db_get_ts(
                            "mms1_fgm_srvy_l2", "b", ["a", "b"], verbose=True
                        )

        xr.testing.assert_identical(out, ts)
        self.assertTrue(any("Loading b" in line for line in logs.output))

    def test_db_get_ts_read_error(self):
        # A variable that cannot be read is logged with its file and re-raised
        with mock.patch.object(
            self.module, "_list_files_sources", return_value=(["file.cdf"], None, {})
        ):
            with mock.patch.object(
                self.module, "_get_file_content_sources", return_value=b"cdf"
            ):
                with mock.patch.object(
                    self.module, "get_ts", side_effect=KeyError("b")
                ):
                    with self.assertLogs("pyrfu", level="ERROR") as logs:
                        with self.assertRaises(KeyError):
                            mms.db_get_ts(
                                "mms1_fgm_srvy_l2", "b", ["a", "b"], verbose=False
                            )

        self.assertTrue(any("file.cdf" in line for line in logs.output))

    def test_resolve_source(self):
        # _resolve_source lives in get_data (shared by the readers)
        with mock.patch.object(
            sys.modules["pyrfu.mms.get_data"],
            "_read_config",
            return_value={"default": "local"},
        ):
            self.assertEqual(self.module._resolve_source(""), "local")
            self.assertEqual(self.module._resolve_source(None), "local")
            self.assertEqual(self.module._resolve_source("Default"), "local")

        self.assertEqual(self.module._resolve_source("AWS"), "aws")

        with self.assertRaises(ValueError):
            self.module._resolve_source("cdaweb")

    def test_split_dataset_name_no_dtype(self):
        mms_id, var = self.module._split_dataset_name("mms1_fgm_srvy_l2")
        self.assertEqual(mms_id, "1")
        self.assertDictEqual(
            var, {"inst": "fgm", "tmmode": "srvy", "lev": "l2", "dtype": ""}
        )


class DbGetVariableTestCase(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module("pyrfu.mms.db_get_variable")

    def test_db_get_variable_source(self):
        # Read from the first file of the resource, the session is kept
        session = mock.Mock()
        sources = (["file0", "file1"], session, {})

        with mock.patch.object(
            self.module, "_list_files_sources", return_value=sources
        ) as list_files:
            with mock.patch.object(
                self.module, "_get_file_content_sources", return_value=b"cdf"
            ) as download:
                with mock.patch.object(self.module, "get_variable") as get_variable:
                    mms.db_get_variable(
                        "mms2_feeps_brst_l2_electron",
                        "sensor_ids",
                        ["a", "b"],
                        verbose=False,
                        source="aws",
                    )

        self.assertEqual(list_files.call_args.args[0], "aws")
        self.assertEqual(list_files.call_args.args[3]["dtype"], "electron")
        download.assert_called_once()
        self.assertEqual(download.call_args.args[:2], ("aws", "file0"))
        get_variable.assert_called_once_with(b"cdf", "sensor_ids")
        session.close.assert_not_called()  # shared, cached session

    def test_db_get_variable_verbose(self):
        # The variable read is logged (INFO) with verbose (the default)
        with (
            mock.patch.object(
                self.module, "_list_files_sources", return_value=(["file0"], None, {})
            ),
            mock.patch.object(
                self.module, "_get_file_content_sources", return_value=b"cdf"
            ),
            mock.patch.object(self.module, "get_variable"),
        ):
            with self.assertLogs("pyrfu", level="INFO") as logs:
                mms.db_get_variable(
                    "mms1_fgm_srvy_l2", "label_b_gse", ["a", "b"], source="sdc"
                )

        self.assertTrue(any("Loading label_b_gse" in line for line in logs.output))

    def test_db_get_variable_no_file(self):
        session = mock.Mock()

        with mock.patch.object(
            self.module, "_list_files_sources", return_value=([], session, {})
        ):
            with self.assertRaises(FileNotFoundError):
                mms.db_get_variable(
                    "mms1_fgm_srvy_l2", "label", ["a", "b"], source="sdc"
                )

        session.close.assert_not_called()  # shared, cached session

    def test_get_variable_ndim(self):
        # N-D variables: dims x, y, ...
        module = importlib.import_module("pyrfu.mms.get_variable")
        variable = mock.Mock(values=np.arange(12).reshape(1, 12), attributes={})

        with mock.patch.object(module, "load", return_value={"ids": variable}):
            out = module.get_variable(b"cdf", "ids")

        self.assertTupleEqual(out.dims, ("x", "y"))
        np.testing.assert_array_equal(out.data, variable.values)

    def test_get_variable_attributes(self):
        # Attributes of one entry as their value (a list for several values,
        # e.g. VALIDMIN of the FGM vectors),
        # datetime64 for times, the entries of the global attributes of several
        times = np.array(["2019-09-14T07:54:00", "2019-09-14T08:11:00"], "<M8[ns]")
        cdf = pycdfpp.CDF()
        cdf.add_attribute("Logical_source", ["mms1_fgm_srvy_l2"])
        cdf.add_attribute("Mods", ["v1", "v2"])
        cdf.add_variable("b", values=np.ones((3, 4)))
        for key, value, data_type in [
            ("UNITS", "nT", None),
            ("VALIDMIN", np.array([-17000.0, -17000.0, -17000.0, 0.0]), None),
            ("FILLVAL", np.array([-1e31]), None),
            ("T_START", times[:1], pycdfpp.DataType.CDF_TIME_TT2000),
            ("T_RANGE", times, pycdfpp.DataType.CDF_TIME_TT2000),
        ]:
            if data_type is None:
                cdf["b"].add_attribute(key, value)
            else:
                cdf["b"].add_attribute(key, value, data_type)
        content = bytes(pycdfpp.save(cdf))

        out = mms.get_variable(content, "b")
        self.assertEqual(out.attrs["UNITS"], "nT")
        self.assertListEqual(out.attrs["VALIDMIN"], [-17000.0, -17000.0, -17000.0, 0.0])
        self.assertListEqual(out.attrs["FILLVAL"], [-1e31])
        self.assertEqual(out.attrs["T_START"], times[0])
        self.assertEqual(out.attrs["T_START"].dtype, np.dtype("<M8[ns]"))
        np.testing.assert_array_equal(out.attrs["T_RANGE"], times)
        self.assertTupleEqual(out.dims, ("x", "y"))

        # The loaded file is kept: pycdfpp 0.9 frees the attributes with it
        module = importlib.import_module("pyrfu.mms.get_variable")
        file = pycdfpp.load(content)
        glob_attrs = module._pycdfpp_attributes_to_dict(file.attributes)
        self.assertDictEqual(
            glob_attrs, {"Logical_source": "mms1_fgm_srvy_l2", "Mods": ["v1", "v2"]}
        )


class DbInitTestCase(unittest.TestCase):
    # db_init writes to a temporary configuration file and in-memory keyrings,
    # never to the user's configuration or keyring
    def setUp(self):
        module = importlib.import_module("pyrfu.mms.db_init")
        self.tmp_dir = tempfile.TemporaryDirectory()
        patches = [
            mock.patch.object(
                module, "MMS_CFG_PATH", os.path.join(self.tmp_dir.name, "c.json")
            ),
            mock.patch.object(
                module.keyring, "get_keyring", return_value=_MemoryKeyring(5)
            ),
            mock.patch.object(
                module, "PlaintextKeyring", return_value=_MemoryKeyring(0.5)
            ),
            mock.patch.object(module.keyring, "set_keyring"),
            mock.patch.object(module.keyring, "get_credential", return_value=None),
            mock.patch.object(module.keyring, "set_password"),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.tmp_dir.cleanup)

    def test_db_init_input(self):
        with self.assertRaises(ValueError):
            mms.db_init(default="bazinga!", local=os.getcwd(), sdc="public")

        with self.assertRaises(FileNotFoundError):
            mms.db_init(default="local", local="bazinga!", sdc="public")

        with self.assertRaises(ValueError):
            mms.db_init(default="sdc", local=os.getcwd(), sdc="bazinga!")

    def test_db_init_output(self):
        self.assertIsNone(mms.db_init(local=os.getcwd()))

    def test_db_init_log_without_home(self):
        # The configuration path in the log with the home directory as ~, so
        # that saved outputs show no user name
        home = self.tmp_dir.name

        def expanduser(path):
            # A leading ~ only, as os.path.expanduser (the Windows short
            # names of the temporary directories, e.g. RUNNER~1, have one)
            if path == "~" or path.startswith(("~/", "~" + os.sep)):
                return home + path[1:]
            return path

        with mock.patch("os.path.expanduser", side_effect=expanduser):
            with self.assertLogs("pyrfu.mms.db_init", "INFO") as logs:
                mms.db_init(local=os.getcwd())

        message = [line for line in logs.output if "Updating" in line][0]
        self.assertIn(os.path.join("~", "c.json"), message)
        self.assertNotIn(home, message)

    def _config(self):
        with open(os.path.join(self.tmp_dir.name, "c.json"), encoding="utf-8") as file:
            return json.load(file)

    def test_db_init_cache(self):
        # On by default (1 GB, 4 h, the user cache directory); the given
        # settings only are changed; checked
        module = importlib.import_module("pyrfu.mms.db_init")
        mms.db_init(local=os.getcwd())
        self.assertDictEqual(
            self._config()["cache"],
            {"enabled": True, "size": 1e9, "max_age": 4.0, "dir": ""},
        )

        # A directory of the test (an absolute path, saved as is)
        cache_dir = os.path.join(self.tmp_dir.name, "c")
        mms.db_init(cache=False, cache_size=5e9, cache_max_age=24, cache_dir=cache_dir)
        mms.db_init(cache_size=2e9)
        cache_dir = os.path.normpath(os.path.abspath(cache_dir))
        self.assertDictEqual(
            self._config()["cache"],
            {"enabled": False, "size": 2e9, "max_age": 24.0, "dir": cache_dir},
        )

        for kwargs in [
            {"cache_size": 0},
            {"cache_max_age": -1.0},
            {"cache_size": float("nan")},
        ]:
            with self.assertRaisesRegex(ValueError, "must be positive"):
                mms.db_init(**kwargs)

        # Types: TypeError for a str or bool number, a non-bool cache or a
        # non-str directory
        for kwargs in [
            {"cache": "False"},
            {"cache": 1},
            {"cache_size": True},
            {"cache_max_age": "4"},
            {"cache_dir": 5},
        ]:
            with self.assertRaises(TypeError):
                mms.db_init(**kwargs)

        # The directory as an absolute path, ~ expanded (a relative one would
        # be a different cache in each working directory); the local path too
        # (~ is USERPROFILE on Windows; the working directory as the OS gives
        # it, which abspath uses: /private/var on macOS, short names on Windows)
        home = os.path.join(self.tmp_dir.name, "home")
        os.makedirs(os.path.join(home, "data"))
        with (
            mock.patch.dict(os.environ, {"HOME": home, "USERPROFILE": home}),
            contextlib.chdir(self.tmp_dir.name),
        ):
            mms.db_init(local="~/data", cache_dir="cache")
            self.assertEqual(self._config()["local"], os.path.join(home, "data"))
            self.assertEqual(
                self._config()["cache"]["dir"], os.path.join(os.getcwd(), "cache")
            )
            mms.db_init(cache_dir="~/c")
            self.assertEqual(self._config()["cache"]["dir"], os.path.join(home, "c"))

        mms.db_init(cache_dir="")
        self.assertEqual(self._config()["cache"]["dir"], "")

        mms.db_init(reset=True)
        self.assertTrue(self._config()["cache"]["enabled"])

        # A configuration of an earlier version (no cache, or part of it)
        for cache, expected in [(None, True), ({"enabled": False, "x": 1}, False)]:
            if cache is None:
                config = {"default": "aws"}
            else:
                config = {"cache": cache}

            with open(module.MMS_CFG_PATH, "w", encoding="utf-8") as file:
                json.dump(config, file)

            self.assertDictEqual(
                module._read_config()["cache"],
                {"enabled": expected, "size": 1e9, "max_age": 4.0, "dir": ""},
            )


@ddt
class Def2PsdTestCase(unittest.TestCase):
    @data(np.random.random((100, 32, 32, 16)))
    def test_def2psd_input(self, value):
        with self.assertRaises(TypeError):
            mms.def2psd(value)

    @data(generate_vdf(64.0, 100, (32, 32, 16), False, "I AM GROOT!!", "s^3/cm^6"))
    def test_def2psd_input_mass_ratio(self, value):
        with self.assertRaises(ValueError):
            mms.def2psd(value)

    @data(generate_vdf(64.0, 100, (32, 32, 16), False, "ions", "bazinga"))
    def test_def2psd_input_convert(self, value):
        with self.assertRaises(ValueError):
            mms.def2psd(value)

    @idata(
        itertools.product(
            [
                "ions",
                "ion",
                "protons",
                "proton",
                "alphas",
                "alpha",
                "helium",
                "electrons",
                "e",
            ],
            ["keV/(cm^2 s sr keV)", "eV/(cm^2 s sr eV)", "1/(cm^2 s sr)"],
        )
    )
    @unpack
    def test_def2psd_output(self, species, units):
        vdf = generate_vdf(64.0, 100, (32, 32, 16), False, species, units)
        result = mms.def2psd(vdf)
        self.assertIsInstance(result, xr.Dataset)

        spectr = generate_spectr(64.0, 100, 32, {"species": species, "UNITS": units})
        result = mms.def2psd(spectr)
        self.assertIsInstance(result, xr.DataArray)


class UnitConversionsTestCase(unittest.TestCase):
    def setUp(self):
        # Energies 10 to 41 eV (generate_vdf starts at 0 eV)
        vdf = generate_vdf(64.0, 5, [32, 32, 16], species="ions", units="s^3/m^6")
        self.vdf = vdf.assign(energy=vdf.energy + 10.0)
        self.energy = self.vdf.energy.data

    def _inputs(self):
        # Skymap with one time step, spectrum with (time, energy) energies and
        # pitch-angle distribution (time, energy, angle)
        attrs = {"species": "ions", "UNITS": "s^3/m^6"}
        spectr = xr.DataArray(
            np.random.random((5, 32)),
            coords={
                "time": self.vdf.time.data,
                "energy": (("time", "idx"), self.energy),
            },
            dims=["time", "idx"],
            attrs=attrs,
        )
        pad = xr.Dataset(
            {
                "data": (
                    ("time", "idx0", "idx1"),
                    np.random.random((5, 32, 12)),
                    {"UNITS": "s^3/m^6"},
                ),
                "energy": (("time", "idx0"), self.energy),
            },
            coords={"time": self.vdf.time.data},
            attrs={"species": "ions"},
        )
        return [self.vdf.isel(time=[0]), spectr, pad]

    @staticmethod
    def _values(inp):
        if isinstance(inp, xr.Dataset):
            return inp.data.data
        return inp.data

    def test_unit_conversions_round_trip(self):
        for inp in self._inputs():
            for forward, backward in [
                (mms.psd2def, mms.def2psd),
                (mms.psd2dpf, mms.dpf2psd),
            ]:
                result = backward(forward(inp))
                self.assertEqual(self._values(result).shape, self._values(inp).shape)
                np.testing.assert_allclose(self._values(result), self._values(inp))

    def test_unit_conversions_values(self):
        # 1 s^3/km^6 of protons at E: DEF = E^2 / (1e6 k) and DPF = 1e3 E /
        # (1e6 k), k = 1e16 m_p^2 / (2 e^2) = 0.54494 with the proton mass, as
        # FPI (0.53707 with the atomic mass unit)
        k = 1e16 * constants.m_p**2 / (2 * constants.e**2)
        self.assertAlmostEqual(k, 0.54494, places=5)
        vdf = self.vdf.copy()
        vdf["data"] = vdf.data.copy(data=np.ones(vdf.data.shape))
        vdf.data.attrs = {"UNITS": "s^3/km^6"}
        e_mat = self.energy[:, :, None, None]
        np.testing.assert_allclose(
            mms.psd2def(vdf).data.data,
            np.broadcast_to(e_mat**2 / (1e6 * k), vdf.data.shape),
        )
        np.testing.assert_allclose(
            mms.psd2dpf(vdf).data.data,
            np.broadcast_to(1e3 * e_mat / (1e6 * k), vdf.data.shape),
        )

    def test_unit_conversions_species(self):
        # DEF scales as 1 / m^2, for any spelling of the species; He2+ for the
        # alphas
        def_p = mms.psd2def(self.vdf).data.data
        m_e = constants.electron_mass / constants.proton_mass
        m_a = 3.97259968

        for species, mass in [
            ("electron", m_e),
            ("Electrons", m_e),
            ("ion", 1.0),
            ("alpha", m_a),
            ("helium", m_a),
        ]:
            vdf = self.vdf.copy()
            vdf.attrs = {**self.vdf.attrs, "species": species}

            for func in [mms.psd2def, mms.psd2dpf]:
                func(vdf)

            np.testing.assert_allclose(mms.psd2def(vdf).data.data, def_p / mass**2)

    def test_unit_conversions_input_unchanged(self):
        values = self.vdf.data.data.copy()

        for func in [mms.psd2def, mms.psd2dpf]:
            func(self.vdf)

        np.testing.assert_array_equal(self.vdf.data.data, values)
        self.assertEqual(self.vdf.data.attrs["UNITS"], "s^3/m^6")


@ddt
class DftTimeShiftTestCase(unittest.TestCase):
    @staticmethod
    def _signal(n_pts, f_s=8192.0):
        # Sine and cosine periodic in the window, on a time line in ns
        time = np.datetime64("2016-10-07T12:00:00", "ns")
        time = time + np.round(np.arange(n_pts) / f_s * 1e9).astype("timedelta64[ns]")

        def sig(s):
            return np.sin(2 * np.pi * 5 * s / n_pts) + 0.3 * np.cos(
                2 * np.pi * 17 * s / n_pts + 0.4
            )

        return pyrf.ts_scalar(time, sig(np.arange(n_pts))), sig

    @data(
        (128, -7.629e-6),
        (128, 2.5 / 8192),
        (127, -26.703e-6),
        (127, 2.5 / 8192),
    )
    @unpack
    def test_dft_time_shift_values(self, n_pts, tau):
        # The output at t + tau is the input at t + tau, for fractions of a
        # sample, as irfu-matlab (2e-15 against mms.dft_timeshift); a real
        # signal stays real
        inp, sig = self._signal(n_pts)
        result = mms.dft_time_shift(inp, tau, f_s=8192.0)
        expected = sig(np.arange(n_pts) + tau * 8192.0)
        self.assertFalse(np.iscomplexobj(result.data))
        np.testing.assert_allclose(result.data, expected, atol=1e-12)
        d_t = (result.time.data - inp.time.data) / np.timedelta64(1, "ns")
        np.testing.assert_array_equal(d_t, np.round(tau * 1e9))

    def test_dft_time_shift_default_f_s(self):
        # Default sampling frequency from the mean time step
        inp, sig = self._signal(8192)
        result = mms.dft_time_shift(inp, 2.5 / 8192)
        np.testing.assert_allclose(result.data, sig(np.arange(8192) + 2.5), atol=1e-8)

    def test_dft_time_shift_complex(self):
        # A complex signal stays complex: exp(2i pi 5 s / n) a quarter of a
        # sample later
        inp, _ = self._signal(128)
        phase = 2j * np.pi * 5 * np.arange(128) / 128
        inp = inp.copy(data=np.exp(phase))
        result = mms.dft_time_shift(inp, 0.25 / 8192, f_s=8192.0)
        self.assertTrue(np.iscomplexobj(result.data))
        np.testing.assert_allclose(
            result.data, np.exp(phase + 2j * np.pi * 5 * 0.25 / 128), atol=1e-12
        )

    def test_dft_time_shift_vector(self):
        # Each component is shifted as a scalar; the input is unchanged and
        # the attributes are kept
        inp, _ = self._signal(128)
        vec = pyrf.ts_vec_xyz(
            inp.time.data,
            np.stack([inp.data, 2 * inp.data, -inp.data], axis=1),
            attrs={"UNITS": "mV/m"},
        )
        vec_copy = vec.copy(deep=True)
        result = mms.dft_time_shift(vec, 0.3 / 8192, f_s=8192.0)
        scalar = mms.dft_time_shift(inp, 0.3 / 8192, f_s=8192.0)
        np.testing.assert_allclose(result.data[:, 0], scalar.data, atol=1e-13)
        np.testing.assert_allclose(result.data[:, 1], 2 * scalar.data, atol=1e-13)
        self.assertEqual(result.dims, vec.dims)
        self.assertEqual(result.attrs["UNITS"], "mV/m")
        xr.testing.assert_identical(vec, vec_copy)


@ddt
class Dpf2PsdTestCase(unittest.TestCase):
    @data(
        ("I AM GROOT!!", "s^3/cm^6"),
        ("ions", "bazinga"),
    )
    @unpack
    def test_dpf2psd_input(self, species, units):
        with self.assertRaises(ValueError):
            mms.dpf2psd(generate_vdf(64.0, 100, (32, 32, 16), False, species, units))

    @idata(
        itertools.product(
            [
                "ions",
                "ion",
                "protons",
                "proton",
                "alphas",
                "alpha",
                "helium",
                "electrons",
                "e",
            ],
            ["1/(cm^2 s sr keV)", "1/(cm^2 s sr eV)"],
        )
    )
    @unpack
    def test_dpf2psd_output(self, species, units):
        vdf = generate_vdf(64.0, 100, (32, 32, 16), False, species, units)
        result = mms.dpf2psd(vdf)
        self.assertIsInstance(result, xr.Dataset)

        spectr = generate_spectr(64.0, 100, 32, {"species": species, "UNITS": units})
        result = mms.dpf2psd(spectr)
        self.assertIsInstance(result, xr.DataArray)

    def test_dpf2psd_lablaxis(self):
        # Label of the flux dropped with its units ("Intensity" for the PSD)
        attrs = {
            "species": "ions",
            "UNITS": "1/(cm^2 s sr keV)",
            "LABLAXIS": "Intensity",
        }
        spectr = generate_spectr(64.0, 100, 32, attrs)
        result = mms.dpf2psd(spectr)

        self.assertEqual(result.attrs["UNITS"], "s^3/m^6")
        self.assertNotIn("LABLAXIS", result.attrs)
        self.assertEqual(spectr.attrs["LABLAXIS"], "Intensity")

        vdf = generate_vdf(64.0, 100, (32, 32, 16), False, "ions", attrs["UNITS"])
        vdf.data.attrs["LABLAXIS"] = "Intensity"
        self.assertNotIn("LABLAXIS", mms.dpf2psd(vdf).data.attrs)

    def test_dpf2psd_relativistic(self):
        # f = gamma^3 m J / v^2 with the relativistic speed: 2 gamma^5 /
        # (gamma + 1) times the non-relativistic f = m J / v^2
        energy = np.array([1e3, 5e4, 5e5])  # eV
        attrs = {"species": "electrons", "UNITS": "1/(cm^2 s sr keV)"}
        spectr = pyrf.ts_spectr(generate_timeline(1.0, 2), energy, np.ones((2, 3)))

        def ratio_of(inp):
            # The relativistic attribute sets the convention
            rel = inp.copy()
            rel.attrs = {**inp.attrs, "relativistic": True}
            return mms.dpf2psd(rel).data / mms.dpf2psd(inp).data

        spectr.attrs = attrs
        ratio = ratio_of(spectr)
        np.testing.assert_allclose(ratio[0], [1.0098, 1.5205, 20.36], rtol=1e-3)

        gamma = 1 + energy / 510998.95
        np.testing.assert_allclose(ratio[0], 2 * gamma**5 / (gamma + 1), rtol=1e-6)

        # Protons: 4.9 % at 10 MeV
        spectr.attrs = {**attrs, "species": "ions"}
        spectr = spectr.assign_coords(energy=energy * 20)
        ratio = ratio_of(spectr)
        self.assertAlmostEqual(float(ratio[0, -1]), 1.0488, delta=1e-4)

        # No relativistic argument (the attribute sets the convention)
        with self.assertRaises(TypeError):
            mms.dpf2psd(spectr, relativistic=True)


@ddt
class Dsl2GseTestCase(unittest.TestCase):
    def test_dsl2gse_input(self):
        with self.assertRaises(TypeError):
            mms.dsl2gse(
                generate_ts(64.0, 42, tensor_order=1), np.random.random((42, 3)), 1
            )

    def test_dsl2gse_direction(self):
        with self.assertRaises(ValueError):
            mms.dsl2gse(generate_ts(64.0, 42, tensor_order=1), np.ones(3), 2)

    @data(
        xr.Dataset({"z_dec": generate_ts(64.0, 42), "z_ra": generate_ts(64.0, 42)}),
        np.random.random(3),
    )
    def test_dsl2gse_output(self, value):
        result = mms.dsl2gse(generate_ts(64.0, 42, tensor_order=1), value, 1)
        self.assertIsInstance(result, xr.DataArray)
        result = mms.dsl2gse(generate_ts(64.0, 42, tensor_order=1), value, -1)
        self.assertIsInstance(result, xr.DataArray)


@ddt
class Dsl2GsmTestCase(unittest.TestCase):
    def test_dsl2gsm_input(self):
        with self.assertRaises(TypeError):
            mms.dsl2gsm(
                generate_ts(64.0, 42, tensor_order=1), np.random.random((42, 3)), 1
            )

    @data(
        xr.Dataset({"z_dec": generate_ts(64.0, 42), "z_ra": generate_ts(64.0, 42)}),
        np.random.random(3),
    )
    def test_dsl2gsm_output(self, value):
        result = mms.dsl2gsm(generate_ts(64.0, 42, tensor_order=1), value, 1)
        self.assertIsInstance(result, xr.DataArray)
        result = mms.dsl2gsm(generate_ts(64.0, 42, tensor_order=1), value, -1)
        self.assertIsInstance(result, xr.DataArray)


class DslFramesTestCase(unittest.TestCase):
    # dsl2gse, dsl2gsm and rotate_tensor transform from the despun frame (to
    # it for direction -1): an input labelled with another coordinate system
    # refused (it would be rotated twice); remove_imoms_background with V and
    # P in different ones refused
    @staticmethod
    def _vec(frame):
        time = generate_timeline(1.0, 5)
        return pyrf.ts_vec_xyz(
            time, np.tile([1.0, 2.0, 3.0], (5, 1)), {"COORDINATE_SYSTEM": frame}
        )

    def test_dsl_frames(self):
        spin_axis = np.array([0.0, 0.1, 1.0])

        for func, target in [(mms.dsl2gse, "GSE"), (mms.dsl2gsm, "GSM")]:
            with self.subTest(target=target):
                out = func(self._vec("DMPA>Despun Major Principal Axis"), spin_axis)
                self.assertEqual(out.attrs["COORDINATE_SYSTEM"], target)
                back = func(out, spin_axis, -1)
                self.assertEqual(back.attrs["COORDINATE_SYSTEM"], "DSL")

                with self.assertRaisesRegex(ValueError, "despun coordinates"):
                    func(self._vec(target), spin_axis)

                with self.assertRaisesRegex(ValueError, "coordinates, not DSL"):
                    func(self._vec("DSL"), spin_axis, -1)

    def test_spin_axis_precession(self):
        # The RA and Dec of DEFATT are in GEI J2000, cotrans takes GEI of the
        # mean equinox of date: the J2000 equinox (RA 0, Dec 0) is at the
        # ecliptic longitude p_A (IAU 1976) of date, 4.3e-3 rad in mid-2017
        dsl2gse_module = sys.modules["pyrfu.mms.dsl2gse"]
        t_c = np.array([0.0, 0.175])  # Julian centuries since J2000
        time = pyrf.unix2datetime64(946728000.0 + t_c * 36525 * 86400)
        defatt = xr.Dataset(
            {"l_ra": ("time", np.zeros(2)), "l_dec": ("time", np.zeros(2))},
            coords={"time": time},
        )

        out = dsl2gse_module._spin_axis_gei(defatt, "l").data

        eps = np.deg2rad(23.4392911 - 46.8150 / 3600 * t_c)
        lon = np.arctan2(out[:, 1] * np.cos(eps) + out[:, 2] * np.sin(eps), out[:, 0])
        p_a = np.deg2rad((5029.0966 * t_c + 1.11113 * t_c**2) / 3600)
        np.testing.assert_allclose(lon, p_a, rtol=0, atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-15)

    def test_rotate_tensor_frames(self):
        time = generate_timeline(1.0, 5)
        p_gse = pyrf.ts_tensor_xyz(
            time, np.tile(np.eye(3), (5, 1, 1)), {"COORDINATE_SYSTEM": "GSE"}
        )

        with self.assertRaisesRegex(ValueError, "despun coordinates, not GSE"):
            mms.rotate_tensor(p_gse, "gse", np.zeros(3))

        with self.assertRaisesRegex(ValueError, "same coordinate system"):
            mms.rotate_tensor(p_gse, "fac", self._vec("GSM"))

        v_gse = self._vec("GSE")
        n_i = pyrf.ts_scalar(time, np.ones(5))
        p_gsm = p_gse.assign_attrs(COORDINATE_SYSTEM="GSM")

        with self.assertRaisesRegex(ValueError, "same coordinate system"):
            mms.remove_imoms_background(n_i, v_gse, p_gsm, 0.1 * n_i, 0.01 * n_i)


class DslSpinAxisTestCase(unittest.TestCase):
    # The spin axis from the body z axis (default, as irfu-matlab) or from
    # the angular momentum L of DEFATT (the z axis of DMPA)

    def test_dsl_spin_axis(self):
        rng = np.random.default_rng(3)
        time = generate_timeline(1.0, 5)
        b_xyz = pyrf.ts_vec_xyz(time, rng.normal(size=(5, 3)))
        angles = rng.uniform(
            [0.0, -90.0, 0.0, -90.0], [360.0, 90.0, 360.0, 90.0], (5, 4)
        )
        defatt = xr.Dataset(
            {
                name: pyrf.ts_scalar(time, angles[:, i])
                for i, name in enumerate(["z_ra", "z_dec", "l_ra", "l_dec"])
            }
        )
        # The L angles as the z ones
        defatt_l = xr.Dataset(
            {
                "z_ra": defatt.l_ra,
                "z_dec": defatt.l_dec,
                "l_ra": defatt.l_ra,
                "l_dec": defatt.l_dec,
            }
        )

        for func in [mms.dsl2gse, mms.dsl2gsm]:
            with self.subTest(func=func.__name__):
                xr.testing.assert_identical(
                    func(b_xyz, defatt), func(b_xyz, defatt, axis="z")
                )
                xr.testing.assert_identical(
                    func(b_xyz, defatt, axis="l"), func(b_xyz, defatt_l)
                )
                self.assertFalse(
                    np.allclose(
                        func(b_xyz, defatt, axis="l").data, func(b_xyz, defatt).data
                    )
                )
                with self.assertRaises(ValueError):
                    func(b_xyz, defatt, axis="x")


@ddt
class DslTransformationValuesTestCase(unittest.TestCase):
    @data((mms.dsl2gse, "GSE"), (mms.dsl2gsm, "GSM"))
    @unpack
    def test_dsl_transformation_values(self, func, frame):
        b_xyz = pyrf.ts_vec_xyz(
            generate_timeline(1.0, 5), np.tile([1.0, 2.0, 3.0], (5, 1))
        )

        # Spin axis along z: DSL and the target frame coincide
        np.testing.assert_allclose(
            func(b_xyz, np.array([0.0, 0.0, 1.0])).data, b_xyz.data, atol=1e-12
        )

        spin_axis = np.array([0.1, -0.2, 0.97])
        forward = func(b_xyz, spin_axis / np.linalg.norm(spin_axis))
        backward = func(forward, spin_axis / np.linalg.norm(spin_axis), -1)
        np.testing.assert_allclose(backward.data, b_xyz.data)

        # Output labelled with its frame (GSE/GSM forward, DSL backward)
        self.assertEqual(forward.attrs["COORDINATE_SYSTEM"], frame)
        self.assertEqual(backward.attrs["COORDINATE_SYSTEM"], "DSL")

        # A spin axis that isn't a unit vector gives the same rotation
        np.testing.assert_allclose(func(b_xyz, 3.0 * spin_axis).data, forward.data)
        np.testing.assert_allclose(
            np.linalg.norm(forward.data, axis=1), np.linalg.norm(b_xyz.data, axis=1)
        )


@ddt
class EisCombineProtonPadTestCase(unittest.TestCase):
    @idata(
        itertools.product(
            ["srvy", "brst"],
            ["proton", "alpha", "oxygen"],
            ["flux", "cps", "counts"],
        )
    )
    @unpack
    def test_eis_combine_proton_pad_output(self, tmmode, specie, unit):
        mms_id = random.randint(1, 5)
        phxtof_allt = generate_eis(
            64.0, 100, tmmode, "phxtof", "l2", specie, unit, mms_id
        )
        extof_allt = generate_eis(
            64.0, 100, tmmode, "extof", "l2", specie, unit, mms_id
        )
        result = mms.eis_combine_proton_pad(phxtof_allt, extof_allt, [0, 0, 1])
        self.assertIsInstance(result, xr.DataArray)

    @idata(itertools.product([99, 100], repeat=2))
    @unpack
    def test_eis_combine_proton_pad_input(self, n_phxtof, n_extof):
        phxtof_allt = generate_eis(
            64.0, n_phxtof, "brst", "phxtof", "l2", "proton", "flux", 1
        )
        extof_allt = generate_eis(
            64.0, n_extof, "brst", "extof", "l2", "proton", "flux", 1
        )
        result = mms.eis_combine_proton_pad(phxtof_allt, extof_allt, [0, 0, 1])
        self.assertIsInstance(result, xr.DataArray)

    @data([1, 0, 0], generate_ts(64.0, 10, tensor_order=1))
    def test_eis_combine_proton_pad_vec(self, vec):
        phxtof_allt = generate_eis(
            64.0, 100, "brst", "phxtof", "l2", "proton", "flux", 1
        )
        extof_allt = generate_eis(64.0, 100, "brst", "extof", "l2", "proton", "flux", 1)
        result = mms.eis_combine_proton_pad(phxtof_allt, extof_allt, vec)
        self.assertIsInstance(result, xr.DataArray)

    def test_eis_combine_proton_pad_options(self):
        phxtof_allt = generate_eis(
            64.0, 100, "brst", "phxtof", "l2", "proton", "flux", 1
        )
        extof_allt = generate_eis(64.0, 100, "brst", "extof", "l2", "proton", "flux", 1)
        result = mms.eis_combine_proton_pad(
            phxtof_allt, extof_allt, [0, 0, 1], despin=True
        )
        self.assertIsInstance(result, xr.DataArray)

    @staticmethod
    def _allt(energy, factor, n_t=12):
        # 6 telescopes looking in different directions, flux factor * time
        # index + channel index, spins of 4 samples, widths 0.1 E and 0.2 E
        time = generate_timeline(1.0, n_t)
        flux = factor * np.arange(n_t, dtype=float)[:, None] + np.arange(len(energy))
        look = [[0, 0, -1], [0, 0, 1], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]
        allt = {}
        for i in range(6):
            allt[f"t{i:d}"] = xr.DataArray(
                flux * (i + 1), coords=[time, energy], dims=["time", "energy"]
            )
            allt[f"look_t{i:d}"] = pyrf.ts_vec_xyz(time, np.tile(look[i], (n_t, 1)))
        allt["spin"] = pyrf.ts_scalar(time, np.arange(n_t) // 4)
        attrs = {"delta_energy_minus": 0.1 * energy, "delta_energy_plus": 0.2 * energy}
        return xr.Dataset(allt, attrs=attrs)

    def test_eis_combine_proton_pad_channels(self):
        # The PADs of the combined spectra, labelled with their energies (on
        # the 2021 tables)
        e_phx = np.array([11.9, 17.1, 23.4, 30.7, 40.5, 53.0, 68.4])
        e_ex = np.array([56.3, 81.9, 118.0, 180.7, 294.5, 480.2, 783.3])
        phx = self._allt(e_phx, 100)
        ext = self._allt(e_ex, 1000)
        result = mms.eis_combine_proton_pad(phx, ext, [0, 0, 1])

        np.testing.assert_array_equal(result.energy.data, np.hstack([e_phx, e_ex[1:]]))
        np.testing.assert_array_equal(
            result.data[..., :7], mms.eis_pad(phx, [0, 0, 1]).data
        )
        np.testing.assert_array_equal(
            result.data[..., 7:], mms.eis_pad(ext, [0, 0, 1]).data[..., 1:]
        )

        # Spin average of all the complete spins
        despun = mms.eis_combine_proton_pad(phx, ext, [0, 0, 1], despin=True)
        np.testing.assert_array_equal(despun.time.data, phx.time.data[[0, 4, 8]])
        xr.testing.assert_identical(despun, mms.eis_pad_spin_avg(result, ext.spin))


@ddt
class EisCombineProtonSpecTestCase(unittest.TestCase):
    @idata(
        itertools.product(
            ["srvy", "brst"],
            ["proton", "alpha", "oxygen"],
            ["flux", "cps", "counts"],
        )
    )
    @unpack
    def test_eis_combine_proton_spec_output(self, tmmode, specie, unit):
        mms_id = random.randint(1, 5)
        phxtof_allt = generate_eis(
            64.0, 100, tmmode, "phxtof", "l2", specie, unit, mms_id
        )
        extof_allt = generate_eis(
            64.0, 100, tmmode, "extof", "l2", specie, unit, mms_id
        )
        result = mms.eis_combine_proton_spec(phxtof_allt, extof_allt)
        self.assertIsInstance(result, xr.Dataset)

    @idata(itertools.product([99, 100], repeat=2))
    @unpack
    def test_eis_combine_proton_spec_ctimes(self, n_phxtof, n_extof):
        phxtof_allt = generate_eis(
            64.0, n_phxtof, "brst", "phxtof", "l2", "proton", "flux", 1
        )
        extof_allt = generate_eis(
            64.0, n_extof, "brst", "extof", "l2", "proton", "flux", 1
        )
        result = mms.eis_combine_proton_spec(phxtof_allt, extof_allt)
        self.assertIsInstance(result, xr.Dataset)

    @staticmethod
    def _allt(energy, seconds, factor):
        # 6 telescopes with flux factor * second + channel index, widths 0.1 E
        # below and 0.2 E above
        time = np.datetime64("2021-07-11T00:00:00", "ns") + (
            np.asarray(seconds) * 1e9
        ).astype("timedelta64[ns]")
        flux = factor * np.asarray(seconds, dtype=float)[:, None] + np.arange(
            len(energy)
        )
        allt = {
            f"t{i:d}": xr.DataArray(
                flux, coords=[time, energy], dims=["time", "energy"]
            )
            for i in range(6)
        }
        allt["spin"] = pyrf.ts_scalar(time, np.zeros(len(time)))
        attrs = {"delta_energy_minus": 0.1 * energy, "delta_energy_plus": 0.2 * energy}
        return xr.Dataset(allt, attrs=attrs)

    def test_eis_combine_proton_spec_channels(self):
        # Channels of IDL 6.1 on the 2021 tables: all the PHxTOF channels and
        # the ExTOF ones but the lowest, with their widths
        e_phx = np.array([11.9, 17.1, 23.4, 30.7, 40.5, 53.0, 68.4])
        e_ex = np.array([56.3, 81.9, 118.0, 180.7, 294.5, 480.2, 783.3])
        phx = self._allt(e_phx, [0, 1, 2], 100)
        ext = self._allt(e_ex, [0, 1, 2], 1000)
        result = mms.eis_combine_proton_spec(phx, ext)

        energy = np.hstack([e_phx, e_ex[1:]])
        np.testing.assert_array_equal(result.energy.data, energy)
        np.testing.assert_allclose(result.attrs["delta_energy_minus"], 0.1 * energy)
        np.testing.assert_allclose(result.attrs["delta_energy_plus"], 0.2 * energy)
        np.testing.assert_array_equal(result.t3.data[:, :7], phx.t3.data)
        np.testing.assert_array_equal(result.t3.data[:, 7:], ext.t3.data[:, 1:])

    def test_eis_combine_proton_spec_attrs(self):
        # Cross-over channels that don't pair: ValueError; the GLOBAL
        # attributes merged key by key
        phx = self._allt(np.array([10.0, 20.0, 60.0, 70.0]), [0, 1], 100)
        ext = self._allt(np.array([5.0, 50.0, 100.0, 200.0]), [0, 1], 1000)
        with self.assertRaisesRegex(ValueError, "don't pair"):
            mms.eis_combine_proton_spec(phx, ext)

        e_phx = np.array([11.9, 17.1, 23.4, 30.7, 40.5, 53.0, 68.4])
        e_ex = np.array([56.3, 81.9, 118.0, 180.7, 294.5, 480.2, 783.3])
        phx = self._allt(e_phx, [0, 1], 100)
        ext = self._allt(e_ex, [0, 1], 1000)
        phx.attrs["GLOBAL"] = {"Mission_group": "MMS", "Data_version": "v4.6.100"}
        ext.attrs["GLOBAL"] = {"Mission_group": "MMS", "Data_version": "v4.6.101"}
        result = mms.eis_combine_proton_spec(phx, ext)

        self.assertDictEqual(
            result.attrs["GLOBAL"],
            {"Mission_group": "MMS", "Data_version": ["v4.6.100", "v4.6.101"]},
        )

        # A telescope labelled as a flux and the others without UNITS
        phx.t0.attrs["UNITS"] = "1/(cm^2 s sr keV)"
        with self.assertRaisesRegex(ValueError, "different UNITS"):
            mms.eis_combine_proton_spec(phx, ext)

    def test_eis_combine_proton_spec_array_attrs(self):
        # Array attributes compared as arrays: kept when equal, both when not
        e_phx = np.array([11.9, 17.1, 23.4, 30.7, 40.5, 53.0, 68.4])
        e_ex = np.array([56.3, 81.9, 118.0, 180.7, 294.5, 480.2, 783.3])
        phx = self._allt(e_phx, [0, 1], 100)
        ext = self._allt(e_ex, [0, 1], 1000)
        phx.attrs["VALIDMIN"], ext.attrs["VALIDMIN"] = np.zeros(2), np.zeros(2)
        phx.attrs["VALIDMAX"], ext.attrs["VALIDMAX"] = np.ones(2), np.full(2, 2.0)
        for allt in [phx, ext]:
            allt.attrs["FILLVAL"] = np.nan
            allt.time.attrs["FILLVAL"] = np.array("NaT", dtype="datetime64[ns]")
        result = mms.eis_combine_proton_spec(phx, ext)

        # NaN and NaT fill values are equal
        self.assertTrue(np.isnan(result.attrs["FILLVAL"]))
        self.assertTrue(np.isnat(result.time.attrs["FILLVAL"]))
        np.testing.assert_array_equal(result.attrs["VALIDMIN"], np.zeros(2))
        np.testing.assert_array_equal(result.attrs["VALIDMAX"][0], np.ones(2))
        np.testing.assert_array_equal(result.attrs["VALIDMAX"][1], np.full(2, 2.0))

    def test_eis_combine_proton_spec_units(self):
        # Fluxes only, in the same units, as IDL
        e_phx = np.array([11.9, 17.1, 23.4, 30.7, 40.5, 53.0, 68.4])
        e_ex = np.array([56.3, 81.9, 118.0, 180.7, 294.5, 480.2, 783.3])
        flux = "1/(cm^2 s sr keV)"

        for units in [("1/s", "1/s"), (" ", " "), (flux, "1/s")]:
            phx = self._allt(e_phx, [0, 1, 2], 100)
            ext = self._allt(e_ex, [0, 1, 2], 1000)

            for i in range(6):
                phx[f"t{i:d}"].attrs["UNITS"] = units[0]
                ext[f"t{i:d}"].attrs["UNITS"] = units[1]

            with self.subTest(units=units), self.assertRaises(ValueError):
                mms.eis_combine_proton_spec(phx, ext)

        for i in range(6):
            ext[f"t{i:d}"].attrs["UNITS"] = flux

        result = mms.eis_combine_proton_spec(phx, ext)
        self.assertEqual(result.t0.attrs["UNITS"], flux)

    def test_eis_combine_proton_spec_cross_over(self):
        # PHxTOF channels above the second ExTOF one averaged with the ExTOF
        # ones below the top PHxTOF one, at the geometric mean of their edges
        e_phx = np.array([20.0, 40.0, 60.0, 80.0])
        e_ex = np.array([45.0, 50.0, 70.0, 120.0])
        phx = self._allt(e_phx, [0, 1], 100)
        ext = self._allt(e_ex, [0, 1], 1000)
        result = mms.eis_combine_proton_spec(phx, ext)

        low = [min(0.9 * 60.0, 0.9 * 50.0), min(0.9 * 80.0, 0.9 * 70.0)]
        high = [max(1.2 * 60.0, 1.2 * 50.0), max(1.2 * 80.0, 1.2 * 70.0)]
        np.testing.assert_allclose(
            result.energy.data, [20.0, 40.0, *np.sqrt(np.multiply(low, high)), 120.0]
        )
        np.testing.assert_allclose(
            result.t0.data[:, 2:4],
            (phx.t0.data[:, 2:4] + ext.t0.data[:, 1:3]) / 2,
        )
        np.testing.assert_allclose(
            result.attrs["delta_energy_minus"][2:4], result.energy.data[2:4] - low
        )

    def test_eis_combine_proton_spec_times(self):
        # Only the times of both instruments, paired by time
        e_phx = np.array([20.0, 40.0])
        e_ex = np.array([45.0, 50.0, 120.0])
        phx = self._allt(e_phx, [0, 1, 2, 3, 5], 100)
        ext = self._allt(e_ex, [1, 2, 3, 4, 5], 1000)
        result = mms.eis_combine_proton_spec(phx, ext)

        np.testing.assert_array_equal(result.time.data, ext.time.data[[0, 1, 2, 4]])
        np.testing.assert_array_equal(result.t0.data[:, 0], [100, 200, 300, 500])
        np.testing.assert_array_equal(result.t0.data[:, 2], [1001, 2001, 3001, 5001])
        self.assertEqual(len(result.spin), 4)

        with self.assertRaises(ValueError):
            mms.eis_combine_proton_spec(phx.drop_vars("t5"), ext)


@ddt
class EisMomentsTestCase(unittest.TestCase):
    @staticmethod
    def _maxwellian_flux(mass, n_cc=1.0, kt_kev=10.0, n_t=3):
        # Omni-directional differential flux (1/(cm^2 s sr keV)) of an isotropic
        # Maxwellian, on a wide energy grid (keV) so the partial moments are full
        energy = np.geomspace(0.01, 2000.0, 400)
        k_t = kt_kev * 1e3 * constants.e
        e_j = energy * 1e3 * constants.e
        vdf = n_cc * 1e6 * (mass / (2 * np.pi * k_t)) ** 1.5 * np.exp(-e_j / k_t)
        flux = 2 * e_j / mass**2 * vdf * 1e3 * constants.e / 1e4
        times = generate_timeline(1.0, n_t)
        flux = np.tile(flux, (n_t, 1))
        # Channel widths: to the geometric means of the neighbouring energies
        edges = np.sqrt(energy[1:] * energy[:-1])
        edges = np.hstack(
            [energy[0] ** 2 / edges[0], edges, energy[-1] ** 2 / edges[-1]]
        )
        attrs = {
            "delta_energy_minus": energy - edges[:-1],
            "delta_energy_plus": edges[1:] - energy,
        }
        return xr.DataArray(
            flux, coords=[times, energy], dims=["time", "energy"], attrs=attrs
        )

    @data(
        ("proton", constants.proton_mass),
        ("alpha", constants.physical_constants["alpha particle mass"][0]),
        ("helium", constants.physical_constants["alpha particle mass"][0]),
        ("oxygen", 15.99491461957 * constants.atomic_mass - constants.electron_mass),
    )
    @unpack
    def test_eis_moments_maxwellian(self, specie, mass):
        # n = 1 cm^-3, kT = 10 keV: P = n kT = 1.602 nPa (the 2nd order integral
        # is the energy density, 1.5 times larger), <|v|> = sqrt(8 kT / (pi m)),
        # with the He2+ and O+ masses
        n_i, v_i, p_i, t_i = mms.eis_moments(self._maxwellian_flux(mass), specie)
        k_t = 1e4 * constants.e

        np.testing.assert_allclose(n_i.data, 1.0, rtol=1e-4)
        np.testing.assert_allclose(p_i.data, 1e15 * k_t, rtol=1e-4)
        np.testing.assert_allclose(t_i.data, 1e4, rtol=1e-4)
        np.testing.assert_allclose(
            v_i.data, np.sqrt(8 * k_t / (np.pi * mass)) / 1e3, rtol=1e-4
        )

    def test_eis_moments_nan_channel(self):
        flux = self._maxwellian_flux(constants.proton_mass)
        flux.data[1, 10] = np.nan
        n_i, _, p_i, _ = mms.eis_moments(flux)

        self.assertTrue(np.isnan(n_i.data[1]) and np.isnan(p_i.data[1]))
        np.testing.assert_allclose(n_i.data[[0, 2]], 1.0, rtol=1e-4)

    def test_eis_moments_input(self):
        flux = self._maxwellian_flux(constants.proton_mass)

        with self.assertRaises(ValueError):
            mms.eis_moments(flux, "electron")

        flux.attrs = {}
        with self.assertRaisesRegex(ValueError, "energy widths"):
            mms.eis_moments(flux)

    def test_eis_moments_units(self):
        # Differential particle fluxes per keV only (not counts, count rates,
        # energy fluxes or fluxes per eV), with the energies in keV
        flux = self._maxwellian_flux(constants.proton_mass)

        for units in ["1/s", " ", "keV/(cm^2 s sr keV)", "1/(cm^2 s sr eV)"]:
            flux.attrs["UNITS"] = units

            with self.subTest(units=units), self.assertRaisesRegex(ValueError, "flux"):
                mms.eis_moments(flux)

        flux.attrs["UNITS"] = "1/(cm^2 s sr keV)"
        np.testing.assert_allclose(mms.eis_moments(flux)[0].data, 1.0, rtol=1e-4)

        flux.energy.attrs["UNITS"] = "eV"

        with self.assertWarnsRegex(UserWarning, "energy is assumed in keV"):
            mms.eis_moments(flux)

    def test_eis_moments_channel_sum(self):
        # Sums over the channels and their widths (Simpson's rule between the
        # channel centres leaves out the half channels at both ends)
        energy = np.array([50.0, 80.0, 120.0])
        attrs = {
            "delta_energy_minus": np.array([10.0, 15.0, 20.0]),
            "delta_energy_plus": np.array([15.0, 20.0, 30.0]),
        }
        flux = xr.DataArray(
            np.array([[3.0, 2.0, 1.0]]),
            coords=[generate_timeline(1.0, 1), energy],
            dims=["time", "energy"],
            attrs=attrs,
        )
        n_i, v_i, p_i, t_i = mms.eis_moments(flux)

        # Relativistic speeds v and momenta gamma m v
        kev = 1e3 * constants.e
        w_j = np.array([25.0, 35.0, 50.0]) * kev
        j_si = 1e4 * flux.data[0] / kev
        speed = _rel_speed(energy * 1e3)
        gamma = 1 + energy * kev / (constants.proton_mass * constants.c**2)
        n_si = 4 * np.pi * np.sum(j_si / speed * w_j)
        momentum = gamma * constants.proton_mass * speed
        p_si = 4 * np.pi / 3 * np.sum(j_si * momentum * w_j)

        np.testing.assert_allclose(n_i.data, 1e-6 * n_si, rtol=1e-12)
        np.testing.assert_allclose(p_i.data, 1e9 * p_si, rtol=1e-12)
        np.testing.assert_allclose(t_i.data, p_si / (n_si * constants.e), rtol=1e-12)
        np.testing.assert_allclose(
            v_i.data, 1e-3 * 4 * np.pi * np.sum(j_si * w_j) / n_si, rtol=1e-12
        )

        # Classical to 1e-4 at 120 keV
        fact = 4 * np.pi * np.sqrt(constants.proton_mass / 2)
        n_cl = fact * np.sum(j_si / np.sqrt(energy * kev) * w_j)
        np.testing.assert_allclose(n_i.data, 1e-6 * n_cl, rtol=1e-4)
        self.assertNotEqual(float(n_i.data[0]), 1e-6 * n_cl)

    def test_eis_moments_background(self):
        # n - n_bg and P - p_bg, T from them
        flux = self._maxwellian_flux(constants.proton_mass)
        n_bg = pyrf.ts_scalar(flux.time.data, np.full(len(flux.time), 0.2))
        p_bg = pyrf.ts_scalar(flux.time.data, np.full(len(flux.time), 0.4))
        n_0, _, p_0, _ = mms.eis_moments(flux)

        # Deprecated since 2.6.0 (no EIS background product), both warn
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            n_i, _, p_i, t_i = mms.eis_moments(flux, n_bg=n_bg, p_bg=p_bg)

        self.assertListEqual(
            sorted(str(w.message).split(" of ")[0] for w in record),
            ["argument 'n_bg'", "argument 'p_bg'"],
        )
        for w in record:
            self.assertIs(w.category, FutureWarning)
            self.assertRegex(
                str(w.message),
                r"of eis_moments is deprecated since pyrfu 2\.6\.0 and will be "
                r"removed in pyrfu 3\.0\.0\. The EIS files have no background",
            )
            self.assertEqual(w.filename, __file__)

        np.testing.assert_allclose(n_i.data, n_0.data - 0.2)
        np.testing.assert_allclose(p_i.data, p_0.data - 0.4)
        np.testing.assert_allclose(
            t_i.data, 1e-9 * p_i.data / (1e6 * n_i.data * constants.e)
        )

    def test_eis_moments_specie(self):
        # species, formerly specie (deprecated since 2.6.6)
        flux = self._maxwellian_flux(constants.proton_mass)

        with self.assertWarnsRegex(FutureWarning, "'specie' of eis_moments"):
            old = mms.eis_moments(flux, specie="alpha")

        for value, ref in zip(old, mms.eis_moments(flux, species="alpha")):
            xr.testing.assert_identical(value, ref)

    def test_eis_moments_units_attrs(self):
        # Units of the moments in UNITS (none), kept with a background
        flux = self._maxwellian_flux(constants.proton_mass)
        n_bg = pyrf.ts_scalar(flux.time.data, np.full(len(flux.time), 0.2))
        units = ["cm^-3", "km/s", "nPa", "eV"]

        for kwargs in [{}, {"n_bg": n_bg, "p_bg": 2 * n_bg}]:
            with warnings.catch_warnings():
                # n_bg and p_bg are deprecated
                warnings.simplefilter("ignore", FutureWarning)
                result = mms.eis_moments(flux, **kwargs)

            with self.subTest(background=bool(kwargs)):
                self.assertListEqual([r.attrs["UNITS"] for r in result], units)


@ddt
class EisOmniTestCase(unittest.TestCase):
    @idata(
        itertools.product(
            ["srvy", "brst"],
            ["extof", "phxtof"],
            ["proton", "alpha", "oxygen"],
            ["flux", "cps", "counts"],
        )
    )
    @unpack
    def test_eis_omni_output(self, tmmode, dtype, specie, unit):
        eis = generate_eis(
            64.0, 100, tmmode, dtype, "l2", specie, unit, random.randint(1, 4)
        )
        result = mms.eis_omni(eis, "mean")
        self.assertIsInstance(result, xr.DataArray)

    def test_eis_omni_sum_bare(self):
        # Sum of the telescopes; a Dataset without widths, species, spin numbers
        # or sectors gives none
        eis = generate_eis(64.0, 100, "srvy", "extof", "l2", "proton", "flux", 2)
        result = mms.eis_omni(eis, "sum")
        np.testing.assert_allclose(
            result.data, np.sum([eis[f"t{i:d}"].data for i in range(6)], axis=0)
        )

        bare = eis.drop_vars(["spin", "sector"])
        bare.attrs = {}
        result = mms.eis_omni(bare)

        self.assertNotIn("species", result.attrs)
        self.assertNotIn("spin", result.coords)

    def test_eis_omni_spin_sector_attrs(self):
        # The spin numbers and sectors as coordinates and the energy widths and
        # species in the attributes (needed by eis_spec_combine_sc)
        eis = generate_eis(64.0, 100, "srvy", "extof", "l2", "proton", "flux", 2)
        result = mms.eis_omni(eis)

        np.testing.assert_array_equal(result.spin.data, eis.spin.data)
        np.testing.assert_array_equal(result.sector.data, eis.sector.data)
        np.testing.assert_array_equal(
            result.attrs["delta_energy_plus"], eis.attrs["delta_energy_plus"]
        )
        self.assertEqual(result.attrs["species"], "proton")

        # Attributes not shared with the telescope
        result.attrs["new"] = 1
        self.assertNotIn("new", eis.t0.attrs)

        # ValueError for another method
        with self.assertRaises(ValueError):
            mms.eis_omni(eis, "median")

    def test_eis_omni_telescope_attrs(self):
        # Attributes of the omni flux: those common to the telescopes, its own
        # name, energies and display maximum (as the data: mean or sum)
        eis = generate_eis(64.0, 100, "srvy", "extof", "l2", "proton", "flux", 2)
        pref = "mms2_epd_eis_srvy_l2_extof_proton"
        for i in range(6):
            eis[f"t{i:d}"].attrs = {
                "CATDESC": "MMS2 ExTOF-S",
                "UNITS": "1/(cm^2 s sr keV)",
                "FILLVAL": np.array([-1e31]),
                "FIELDNAM": f"{pref}_P4_flux_t{i:d}",
                "DEPEND_1": f"{pref}_t{i:d}_energy",
                "LABL_PTR_1": f"{pref}_flux_t{i:d}_channel_names",
                "SCALEMAX": np.array([1000.0 * (i + 1)]),
            }

        for method, scale_max in [("mean", 3500.0), ("sum", 21000.0)]:
            result = mms.eis_omni(eis, method)
            self.assertEqual(result.attrs["CATDESC"], "MMS2 ExTOF-S")
            self.assertEqual(result.attrs["UNITS"], "1/(cm^2 s sr keV)")
            np.testing.assert_array_equal(result.attrs["FILLVAL"], [-1e31])
            self.assertEqual(result.attrs["FIELDNAM"], f"{pref}_P4_flux_omni")
            self.assertEqual(result.attrs["DEPEND_1"], "energy")
            self.assertIn(result.attrs["DEPEND_1"], result.coords)
            self.assertNotIn("LABL_PTR_1", result.attrs)
            np.testing.assert_allclose(result.attrs["SCALEMAX"], [scale_max])

        # Without SCALEMAX or with a name without telescope: left out
        for i in range(6):
            del eis[f"t{i:d}"].attrs["SCALEMAX"]
            eis[f"t{i:d}"].attrs["FIELDNAM"] = f"name{i:d}"

        result = mms.eis_omni(eis)
        self.assertNotIn("SCALEMAX", result.attrs)
        self.assertNotIn("FIELDNAM", result.attrs)


class EisAngAngTestCase(unittest.TestCase):
    # Telescope polar angles (degrees from +z) and 8 samples per spin, the
    # look direction turning by 45 degrees per sample (sectors 0, 4, ..., 28)
    POLAR = np.array([28.9, 55.5, 81.0, 110.0, 135.6, 162.2])

    def _allt(self, n_spins=3):
        n_t = 8 * n_spins
        time = generate_timeline(2.5, n_t)
        azimuth = np.deg2rad(22.5 + 45.0 * (np.arange(n_t) % 8))
        energy = np.array([60.0, 120.0])
        allt = {}
        for i, polar in enumerate(np.deg2rad(self.POLAR)):
            look = np.stack(
                [
                    np.sin(polar) * np.cos(azimuth),
                    np.sin(polar) * np.sin(azimuth),
                    np.full(n_t, np.cos(polar)),
                ],
                axis=1,
            )
            allt[f"look_t{i:d}"] = pyrf.ts_vec_xyz(time, look)
            flux = np.tile([[10.0 * (i + 1), 1.0]], (n_t, 1))
            allt[f"t{i:d}"] = xr.DataArray(
                flux, coords=[time, energy], dims=["time", "energy"]
            )
        allt["spin"] = pyrf.ts_scalar(time, np.arange(n_t) // 8)
        allt["sector"] = pyrf.ts_scalar(time, 4 * (np.arange(n_t) % 8))
        attrs = {
            "species": "proton",
            "delta_energy_minus": np.array([5.0, 10.0]),
            "delta_energy_plus": np.array([6.0, 12.0]),
        }
        return xr.Dataset(allt, attrs=attrs)

    def test_eis_ang_ang_look_directions(self):
        # Every sample in the cell of its look direction (azimuth in [0, 360),
        # polar angle): all cells filled
        result = mms.eis_ang_ang(self._allt(), frame="gse")

        self.assertTupleEqual(result.shape, (3, 2, 8, 6))
        np.testing.assert_allclose(result.phi.data, 22.5 + 45.0 * np.arange(8))
        np.testing.assert_allclose(
            result.theta.data, 10.0 + 160.0 / 6 * (np.arange(6) + 0.5)
        )
        np.testing.assert_allclose(
            result.data[:, 0], np.broadcast_to(10.0 * np.arange(1, 7), (3, 8, 6))
        )
        self.assertEqual(result.phi.attrs["COORDINATE_SYSTEM"], "GSE")
        np.testing.assert_array_equal(result.time.data, self._allt().time.data[::8])

    def test_eis_ang_ang_mean_and_channels(self):
        # Two telescopes in the same cell: their mean; empty cells NaN; widths
        # of the channels used
        allt = self._allt()
        allt["look_t1"] = allt["look_t0"].copy()
        result = mms.eis_ang_ang(allt, en_chan=[0], frame="gse")

        np.testing.assert_allclose(result.data[:, 0, :, 0], 15.0)
        self.assertTrue(np.all(np.isnan(result.data[:, 0, :, 1])))
        np.testing.assert_array_equal(result.attrs["delta_energy_minus"], [5.0])

    def test_eis_ang_ang_dbcs(self):
        # DBCS: the GSE look directions rotated with the attitude
        allt = self._allt()
        time = allt.time.data
        defatt = xr.Dataset(
            {
                "z_ra": pyrf.ts_scalar(time, np.linspace(268.0, 272.0, len(time))),
                "z_dec": pyrf.ts_scalar(time, np.linspace(65.0, 67.0, len(time))),
            }
        )
        result = mms.eis_ang_ang(allt, defatt=defatt)

        rotated = allt.copy()
        for i in range(6):
            rotated[f"look_t{i:d}"] = mms.dsl2gse(allt[f"look_t{i:d}"], defatt, -1)
        expected = mms.eis_ang_ang(rotated, frame="gse")

        np.testing.assert_array_equal(result.data, expected.data)
        self.assertEqual(result.theta.attrs["COORDINATE_SYSTEM"], "DBCS")

        with self.assertRaisesRegex(ValueError, "defatt"):
            mms.eis_ang_ang(allt)

        with self.assertRaises(ValueError):
            mms.eis_ang_ang(allt, frame="gsm")

    def test_eis_ang_ang_attrs(self):
        # Attributes of the telescopes kept where they are the same in all
        allt = self._allt()
        for i in range(6):
            allt[f"t{i:d}"].attrs = {
                "UNITS": "1/(cm^2 s sr keV)",
                "FIELDNAM": f"t{i:d}",
            }
        result = mms.eis_ang_ang(allt, frame="gse")

        self.assertEqual(result.attrs["UNITS"], "1/(cm^2 s sr keV)")
        self.assertNotIn("FIELDNAM", result.attrs)

    def test_eis_ang_ang_array_attrs(self):
        # Array attributes kept when equal on all the telescopes, else dropped
        allt = self._allt()
        for i in range(6):
            allt[f"t{i:d}"].attrs = {
                "VALIDMIN": np.array([0.0, 1.0]),
                "VALIDMAX": np.array([i, 1.0]),
                "LABL_PTR_1": ["flux", np.array([1.0, 2.0])],
                "LABL_PTR_2": np.array(["flux", None], dtype=object),
            }
        result = mms.eis_ang_ang(allt, frame="gse")

        np.testing.assert_array_equal(result.attrs["VALIDMIN"], [0.0, 1.0])
        self.assertNotIn("VALIDMAX", result.attrs)
        self.assertEqual(result.attrs["LABL_PTR_1"][0], "flux")
        self.assertEqual(result.attrs["LABL_PTR_2"][0], "flux")

    def test_eis_combine_proton_skymap(self):
        # The skymap of the angle-angle distribution of the combined spectra
        phx = self._allt().assign_coords(energy=[20.0, 40.0])
        ext = self._allt().assign_coords(energy=[30.0, 60.0])
        for allt in [phx, ext]:
            for i in range(6):
                allt[f"t{i:d}"].attrs = {"GLOBAL": {}}
        result = mms.eis_combine_proton_skymap(phx, ext, frame="gse", to_psd=False)
        combined = mms.eis_combine_proton_spec(phx, ext)
        expected = mms.eis_skymap(mms.eis_ang_ang(combined, frame="gse"), to_psd=False)

        np.testing.assert_array_equal(result.energy.data[0], [2e4, 4e4, 6e4])
        np.testing.assert_array_equal(result.data.data, expected.data.data)


class EisSkymapTestCase(unittest.TestCase):
    @staticmethod
    def _ang_ang(seconds, value=1.0, units="1/(cm^2 s sr keV)"):
        # Angle-angle distributions at the given times (one per spin), 2
        # energies (keV) with their widths, 8 azimuths and 6 polar angles
        time = np.datetime64("2017-07-11T22:00:00", "ns") + (
            np.asarray(seconds) * 1e9
        ).astype("timedelta64[ns]")
        energy = np.array([60.0, 120.0])
        out = xr.DataArray(
            np.full((len(time), 2, 8, 6), float(value)),
            coords=[
                time,
                energy,
                22.5 + 45.0 * np.arange(8),
                23.3 + 26.7 * np.arange(6),
            ],
            dims=["time", "energy", "phi", "theta"],
            attrs={
                "species": "proton",
                "delta_energy_minus": np.array([5.0, 10.0]),
                "delta_energy_plus": np.array([6.0, 12.0]),
                "UNITS": units,
                "GLOBAL": {},
            },
        )
        out.energy.attrs = {"UNITS": "keV"}
        return out

    def test_eis_skymap_energy_units(self):
        # The energies are assumed in keV (made eV): others warn
        ang_ang = self._ang_ang([0.0])
        ang_ang.energy.attrs["UNITS"] = "eV"

        with self.assertWarnsRegex(UserWarning, "energy is assumed in keV"):
            mms.eis_skymap(ang_ang, to_psd=False)

    def test_eis_skymap_units(self):
        # Energies and widths in eV; a single time
        result = mms.eis_skymap(self._ang_ang([0.0]), to_psd=False)

        np.testing.assert_array_equal(result.energy.data[0], [6e4, 1.2e5])
        self.assertEqual(result.energy.attrs["UNITS"], "eV")
        np.testing.assert_array_equal(result.attrs["delta_energy_minus"], [5e3, 1e4])
        np.testing.assert_array_equal(result.attrs["delta_energy_plus"], [6e3, 1.2e4])

    def test_eis_skymap_psd(self):
        # Phase-space density of the flux, without the label of the flux
        ang_ang = self._ang_ang([0.0, 20.0])
        ang_ang.attrs["LABLAXIS"] = "Intensity"
        flux = mms.eis_skymap(ang_ang, to_psd=False)
        result = mms.eis_skymap(ang_ang)

        # In s^3/cm^6, as FPI and feeps_skymap (s^3/m^6)
        np.testing.assert_allclose(
            result.data.data, mms.vdf_convert(flux, "s^3/cm^6").data.data
        )
        self.assertEqual(result.data.attrs["UNITS"], "s^3/cm^6")
        self.assertNotIn("LABLAXIS", result.data.attrs)

    def test_eis_skymap_inputs(self):
        # Without global attributes; the phase-space density of differential
        # particle fluxes only (ValueError without UNITS or for counts)
        ang_ang = self._ang_ang([0.0, 20.0])
        del ang_ang.attrs["GLOBAL"]
        result = mms.eis_skymap(ang_ang)
        self.assertEqual(result.data.attrs["UNITS"], "s^3/cm^6")

        for units in [None, "counts"]:
            ang_ang = self._ang_ang([0.0, 20.0], units=units)
            if units is None:
                del ang_ang.attrs["UNITS"]
            with self.assertRaisesRegex(ValueError, "differential particle"):
                mms.eis_skymap(ang_ang)
            mms.eis_skymap(ang_ang, to_psd=False)

    def test_eis_skymap_angle_widths(self):
        # Half the 45 degree azimuthal sectors and the 26.7 degree polar
        # bands of eis_ang_ang, one value per bin (not per time)
        result = mms.eis_skymap(self._ang_ang([0.0, 20.0]), to_psd=False)

        for key in ["delta_phi_minus", "delta_phi_plus"]:
            np.testing.assert_array_equal(result.attrs[key], np.full(8, 22.5))

        for key in ["delta_theta_minus", "delta_theta_plus"]:
            np.testing.assert_allclose(result.attrs[key], np.full(6, 40.0 / 3.0))

    def test_eis_skymap_reduce_widths(self):
        # reduce takes the azimuthal widths per bin as per (time, bin)
        vdf = mms.eis_skymap(self._ang_ang([0.0, 20.0]))
        options = {"n_mc": 20, "verbose": False, "seed": 0}
        result = mms.reduce(vdf, np.eye(3), "1d", **options)

        for key in ["delta_phi_minus", "delta_phi_plus"]:
            vdf.attrs[key] = np.tile(vdf.attrs[key], (2, 1))

        expected = mms.reduce(vdf, np.eye(3), "1d", **options)
        np.testing.assert_array_equal(result.data, expected.data)

    def test_eis_skymap_combine_sc_attrs(self):
        # Attributes kept where they are the same on all the spacecraft
        # (different values and arrays dropped)
        ref = mms.eis_skymap(self._ang_ang([0, 20]), to_psd=False)
        other = mms.eis_skymap(self._ang_ang([1, 21]), to_psd=False)
        ref.data.attrs["VALIDMIN"] = np.array([1.0, 0.0])
        other.data.attrs["VALIDMIN"] = np.array([2.0, 0.0])
        ref.data.attrs["FIELDNAM"], other.data.attrs["FIELDNAM"] = "mms2", "mms3"
        result = mms.eis_skymap_combine_sc([ref, other])

        self.assertEqual(result.data.attrs["UNITS"], "1/(cm^2 s sr keV)")
        self.assertNotIn("VALIDMIN", result.data.attrs)
        self.assertNotIn("FIELDNAM", result.data.attrs)

    def test_eis_skymap_combine_sc_array_attrs(self):
        # Array attributes equal on all the spacecraft are kept
        ref = mms.eis_skymap(self._ang_ang([0, 20]), to_psd=False)
        other = mms.eis_skymap(self._ang_ang([1, 21]), to_psd=False)
        for skymap in [ref, other]:
            skymap.data.attrs["VALIDMIN"] = np.array([1.0, 0.0])
        result = mms.eis_skymap_combine_sc([ref, other])

        np.testing.assert_array_equal(result.data.attrs["VALIDMIN"], [1.0, 0.0])

    def test_eis_skymap_combine_sc(self):
        # Combined at the nearest spin (not by index), with the widths per
        # channel (repeated for every time) and NaN where no spacecraft has
        # data
        ref = mms.eis_skymap(self._ang_ang([0, 20, 40, 60]), to_psd=False)
        other = self._ang_ang([1, 21, 41, 61, 81], value=3.0)
        other.data[3:] = 5.0
        other = mms.eis_skymap(other.drop_isel(time=2), to_psd=False)
        ref.data.data[0, 0, 0, 0] = np.nan
        other.data.data[0, 0, 0, 0] = np.nan
        result = mms.eis_skymap_combine_sc([ref, other])

        np.testing.assert_array_equal(result.time.data, ref.time.data)
        np.testing.assert_allclose(result.data.data[1, 1], 2.0)
        np.testing.assert_allclose(result.data.data[2, 1], 1.0)
        np.testing.assert_allclose(result.data.data[3, 1], 3.0)
        np.testing.assert_array_equal(result.attrs["delta_energy_plus"], [6e3, 1.2e4])

        summed = mms.eis_skymap_combine_sc([ref, other], "sum")
        self.assertTrue(np.isnan(summed.data.data[0, 0, 0, 0]))
        np.testing.assert_allclose(summed.data.data[1, 1], 4.0)

        with self.assertRaises(ValueError):
            mms.eis_skymap_combine_sc([ref, other], "median")

        psd = mms.eis_skymap(self._ang_ang([0, 20], units="s^3/cm^6"), to_psd=False)
        with self.assertRaisesRegex(ValueError, "UNITS"):
            mms.eis_skymap_combine_sc([ref, psd])


class UnitsEisTestCase(unittest.TestCase):
    def test_units_eis(self):
        # eis_pad without units gives none ("") and pitch angles in deg;
        # eis_proton_correction keeps the attributes of a Dataset;
        # spacecraft in different units can't be combined
        eis = generate_eis(64.0, 100, "brst", "extof", "l2", "proton", "flux", 1)
        pad = mms.eis_pad(eis, [1, 0, 0])
        self.assertNotIn("UNITS", pad.attrs)
        self.assertEqual(pad.theta.attrs["UNITS"], "deg")

        corrected = mms.eis_proton_correction(eis)
        self.assertDictEqual(corrected.attrs, eis.attrs)
        mms.eis_moments(mms.eis_omni(corrected))  # the widths (ValueError)

        omni = mms.eis_omni(eis)
        omni_cps = mms.eis_omni(eis)
        omni.attrs["UNITS"], omni_cps.attrs["UNITS"] = "1/(cm^2 s sr keV)", "1/s"
        with self.assertRaisesRegex(ValueError, "different UNITS"):
            mms.eis_spec_combine_sc([omni, omni_cps])

        pad_cps = pad.copy()
        pad.attrs["UNITS"], pad_cps.attrs["UNITS"] = "1/(cm^2 s sr keV)", "1/s"
        with self.assertRaisesRegex(ValueError, "different UNITS"):
            mms.eis_pad_combine_sc([pad, pad_cps])


class EisPadCombineScTestCase(unittest.TestCase):
    @staticmethod
    def _pad(t_0, n_pts, value, energies=(50.0, 80.0, 120.0)):
        # PADs at 2.5 s, 12 pitch angle bins, value at every bin and energy
        time = np.datetime64(t_0, "ns") + (np.arange(n_pts) * 2.5e9).astype(
            "timedelta64[ns]"
        )
        theta = 7.5 + 15.0 * np.arange(12)
        data = np.full((n_pts, 12, len(energies)), float(value))
        return xr.DataArray(
            data,
            coords=[time, theta, np.asarray(energies)],
            dims=["time", "theta", "energy"],
        )

    def test_eis_pad_combine_sc_channels(self):
        # Different numbers of channels, in both directions: at the closest
        # channels, on the energies of the spacecraft with the fewest
        ref = self._pad("2017-07-11T22:00:00", 10, 1.0)
        more = self._pad(
            "2017-07-11T22:00:00", 12, 3.0, energies=(48.0, 60.0, 81.0, 119.0)
        )
        more.data[..., 1] = np.nan  # 60 keV: not a closest channel

        for pads in [[ref, more], [more, ref]]:
            result = mms.eis_pad_combine_sc(pads)
            np.testing.assert_array_equal(result.energy.data, [50.0, 80.0, 120.0])
            np.testing.assert_array_equal(result.time.data, ref.time.data)
            np.testing.assert_allclose(result.data, 2.0)

    def test_eis_pad_combine_sc_times(self):
        # At the nearest time (not by index); none within half a step: left out
        ref = self._pad("2017-07-11T22:00:00", 10, 1.0)
        late = self._pad("2017-07-11T22:00:02.6", 10, 3.0)
        late.data[:] = 3.0 + np.arange(10)[:, None, None]
        result = mms.eis_pad_combine_sc([ref, late])

        np.testing.assert_allclose(result.data[0], 1.0)
        np.testing.assert_allclose(
            result.data[1:, 0, 0], (1.0 + late.data[:9, 0, 0]) / 2
        )

        with self.assertRaises(ValueError):
            mms.eis_pad_combine_sc([ref, ref.assign_coords(theta=ref.theta + 1)])

    def test_eis_pad_combine_sc_attrs(self):
        # The energy widths and energy attributes of the spacecraft of the
        # energies; different species or methods raise ValueError
        ref = self._pad("2017-07-11T22:00:00", 10, 1.0)
        more = self._pad(
            "2017-07-11T22:00:00", 12, 3.0, energies=(48.0, 60.0, 81.0, 119.0)
        )
        for pad_ in [ref, more]:
            pad_.attrs = {
                "species": "proton",
                "method": "mean",
                "delta_energy_minus": 0.1 * pad_.energy.data,
                "delta_energy_plus": 0.2 * pad_.energy.data,
            }
            pad_.energy.attrs = {"UNITS": "keV", "FIELDNAM": len(pad_.energy)}

        # ref has the fewest channels, more the fewest times
        more = more.isel(time=slice(0, 8))
        result = mms.eis_pad_combine_sc([ref, more])
        np.testing.assert_array_equal(result.time.data, more.time.data)
        np.testing.assert_array_equal(result.energy.data, ref.energy.data)

        for key in ["delta_energy_minus", "delta_energy_plus"]:
            np.testing.assert_array_equal(result.attrs[key], ref.attrs[key])

        self.assertDictEqual(result.energy.attrs, ref.energy.attrs)

        for key, value in [("species", "helium"), ("method", "sum")]:
            other = ref.copy()
            other.attrs = {**ref.attrs, key: value}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                mms.eis_pad_combine_sc([other, more])


class EisSpecCombineScTestCase(unittest.TestCase):
    @staticmethod
    def _omni(t_0, n_pts, first_sector, value, energies=None, spin_avg=False):
        # Survey-like omni spectrum: a sample every 2.5 s, 8 sectors per spin
        # (0, 4, ..., 28), flux value(sector) at every energy
        if energies is None:
            energies = np.array([50.0, 80.0, 120.0])

        time = np.datetime64(t_0, "ns") + (
            np.arange(n_pts) * 2.5e9 * (8 if spin_avg else 1)
        ).astype("timedelta64[ns]")
        sector = (first_sector + 4 * np.arange(n_pts)) % 32
        flux = np.tile(value(sector)[:, None], (1, len(energies)))
        out = xr.DataArray(
            flux,
            coords=[time, energies],
            dims=["time", "energy"],
            attrs={"delta_energy_plus": energies / 10, "UNITS": "1/(cm^2 s sr keV)"},
        )
        out.energy.attrs = {"UNITS": "keV"}

        if spin_avg:
            return out
        return out.assign_coords(sector=("time", sector))

    def test_eis_spec_combine_sc_attributes(self):
        # Attributes of the combination (MMS2-4, 2017-07-23): those common to
        # the spacecraft, the combined name (mmsx, as SPEDAS) and SCALEMAX
        omnis = []
        for mms_id, n_pts in [(2, 16), (3, 16), (4, 12)]:
            omni = self._omni("2017-07-23T16:10:00", n_pts, 0, np.ones_like)
            omni.attrs = {
                **omni.attrs,
                "species": "proton",
                "CATDESC": f"MMS{mms_id} ExTOF-S",
                "FIELDNAM": f"mms{mms_id}_epd_eis_srvy_l2_extof_proton_P4_flux_omni",
                "SCALEMAX": np.array([100.0 * mms_id]),
                "GLOBAL": {"Project": "STP>MMS", "Source_name": f"MMS{mms_id}>"},
            }
            omnis.append(omni)

        for method, scale_max in [("mean", 300.0), ("sum", 900.0)]:
            with self.subTest(method=method):
                result = mms.eis_spec_combine_sc(omnis, method=method)
                self.assertEqual(result.attrs["CATDESC"], "MMSX ExTOF-S")
                self.assertEqual(
                    result.attrs["FIELDNAM"],
                    "mmsx_epd_eis_srvy_l2_extof_proton_P4_flux_omni",
                )
                np.testing.assert_array_equal(result.attrs["SCALEMAX"], [scale_max])
                self.assertDictEqual(result.attrs["GLOBAL"], {"Project": "STP>MMS"})
                self.assertEqual(result.attrs["UNITS"], omnis[0].attrs["UNITS"])
                self.assertEqual(result.attrs["species"], "proton")
                self.assertEqual(result.energy.attrs["UNITS"], "keV")

        # Names that differ by more than the spacecraft: none
        omnis[0].attrs["FIELDNAM"] = "mms2_epd_eis_brst_l2_extof_proton_P4_flux_omni"
        self.assertNotIn("FIELDNAM", mms.eis_spec_combine_sc(omnis).attrs)

    def test_eis_spec_combine_sc_species(self):
        # Spectra of different species raise ValueError
        one = self._omni("2017-07-11T22:00:00", 16, 0, lambda x: np.ones(len(x)))
        two = one.copy()
        one.attrs = {**one.attrs, "species": "proton"}
        two.attrs = {**two.attrs, "species": "oxygen"}

        with self.assertRaisesRegex(ValueError, "species"):
            mms.eis_spec_combine_sc([one, two])

        two.attrs["species"] = "proton"
        result = mms.eis_spec_combine_sc([one, two])
        np.testing.assert_array_equal(result.time.data, one.time.data)

    def test_eis_spec_combine_sc_documented_chain(self):
        # The documented chain get_eis_allt -> eis_omni -> eis_spec_combine_sc
        omnis = [
            mms.eis_omni(
                generate_eis(64.0, 100, "srvy", "extof", "l2", "proton", "flux", ic)
            )
            for ic in range(2, 5)
        ]
        result = mms.eis_spec_combine_sc(omnis)

        np.testing.assert_allclose(
            result.data, np.mean([o.data for o in omnis], axis=0), rtol=1e-12
        )
        self.assertIn("delta_energy_minus", result.attrs)

    def test_eis_spec_combine_sc_sectors(self):
        # Paired at the same sector (look direction), not by index: a flux that
        # depends on the sector only gives back the value of each sector
        def value(sector):
            return 1.0 + sector.astype(float)

        ref = self._omni("2017-07-11T22:00:01.0", 40, 4, value)
        other = self._omni("2017-07-11T22:00:00.1", 41, 28, value)
        result = mms.eis_spec_combine_sc([ref, other])

        np.testing.assert_array_equal(result.time.data, ref.time.data)
        np.testing.assert_array_equal(result.sector.data, ref.sector.data)
        np.testing.assert_allclose(result.data, ref.data)

        result = mms.eis_spec_combine_sc([ref, other], "sum")
        np.testing.assert_allclose(result.data[2:-2], 2 * ref.data[2:-2])

    def test_eis_spec_combine_sc_spin_averages(self):
        # Spin averages paired by time (not by index): a spin missing on one
        # spacecraft is left out there
        ref = self._omni(
            "2017-07-11T22:00:00", 10, 0, lambda s: 0 * s + 1.0, spin_avg=True
        )
        other = self._omni(
            "2017-07-11T22:00:00.5", 11, 0, lambda s: 0 * s + 3.0, spin_avg=True
        )
        other.data[np.arange(11) > 4] = 5.0
        other = other.drop_isel(time=4)
        result = mms.eis_spec_combine_sc([ref, other])

        np.testing.assert_allclose(result.data[:4], 2.0)
        np.testing.assert_allclose(result.data[4], 1.0)
        np.testing.assert_allclose(result.data[5:], 3.0)

    def test_eis_spec_combine_sc_energies_method(self):
        # Energies of the spacecraft with the fewest channels, the others at
        # their closest channels; ValueError for an unknown method
        ref = self._omni("2017-07-11T22:00:00", 16, 0, lambda s: 0 * s + 1.0)
        other = self._omni(
            "2017-07-11T22:00:00",
            16,
            0,
            lambda s: 0 * s + 3.0,
            energies=np.array([48.0, 60.0, 81.0, 119.0]),
        )
        result = mms.eis_spec_combine_sc([other, ref])

        np.testing.assert_array_equal(result.energy.data, ref.energy.data)
        np.testing.assert_array_equal(
            result.attrs["delta_energy_plus"], ref.attrs["delta_energy_plus"]
        )
        np.testing.assert_allclose(result.data, 2.0)

        with self.assertRaises(ValueError):
            mms.eis_spec_combine_sc([ref, other], "median")

    def test_eis_spec_combine_sc_missing_sector(self):
        # A sector without samples on a spacecraft: left out there
        ref = self._omni("2017-07-11T22:00:00", 16, 0, lambda s: 0 * s + 1.0)
        other = self._omni("2017-07-11T22:00:00", 24, 0, lambda s: 0 * s + 3.0)
        other = other.isel(time=np.flatnonzero(other.sector.data != 4))
        result = mms.eis_spec_combine_sc([ref, other])
        at_4 = ref.sector.data == 4

        np.testing.assert_allclose(result.data[at_4], 1.0)
        np.testing.assert_allclose(result.data[~at_4], 2.0)

    def test_eis_spec_combine_sc_sum_without_data(self):
        # NaN where no spacecraft has data, as the mean
        ref = self._omni("2017-07-11T22:00:00", 16, 0, lambda s: 0 * s + 1.0)
        other = self._omni("2017-07-11T22:00:00", 16, 0, lambda s: 0 * s + 3.0)
        ref.data[0], other.data[0] = np.nan, np.nan
        result = mms.eis_spec_combine_sc([ref, other], "sum")

        self.assertTrue(np.all(np.isnan(result.data[0])))
        np.testing.assert_allclose(result.data[1:], 4.0)


@ddt
class EisPadTestCase(unittest.TestCase):
    @data([1, 0, 0], np.array([1, 0, 0]), generate_ts(64.0, 10, tensor_order=1))
    def test_eis_pad_output(self, vec):
        # Directions as a list, a NumPy array or a time series
        eis = generate_eis(64.0, 100, "brst", "extof", "l2", "proton", "flux", 1)
        result = mms.eis_pad(eis, vec)
        self.assertIsInstance(result, xr.DataArray)

    @staticmethod
    def _eis(flux, look, energies, delta_minus, delta_plus):
        # Telescope fluxes flux[telescope] (time x energy) and look directions
        time = generate_timeline(1.0, flux.shape[1])
        eis = {}
        for i in range(6):
            eis[f"t{i:d}"] = xr.DataArray(
                flux[i], coords=[time, energies], dims=["time", "energy"]
            )
            eis[f"look_t{i:d}"] = pyrf.ts_vec_xyz(
                time, np.tile(look[i], (flux.shape[1], 1))
            )
        attrs = {"delta_energy_minus": delta_minus, "delta_energy_plus": delta_plus}
        return xr.Dataset(eis, attrs=attrs)

    def test_eis_pad_values(self):
        # B along z: telescopes looking along -z (pitch angle 0), +z (180) and
        # x (90); the zeros are averaged, as IDL and pySPEDAS
        look = np.array(
            [[0, 0, -1], [0, 0, -1], [0, 0, 1], [1, 0, 0], [1, 0, 0], [1, 0, 0]]
        )
        flux = np.zeros((6, 3, 2))
        flux[0], flux[3] = 4.0, 6.0
        eis = self._eis(flux, look, np.array([100.0, 200.0]), 10.0, 10.0)
        result = mms.eis_pad(eis, [0, 0, 1])

        np.testing.assert_array_equal(result.theta.data[[0, 6, 11]], [7.5, 97.5, 172.5])
        np.testing.assert_allclose(result.data[:, 0, :], 2.0)
        np.testing.assert_allclose(result.data[:, 6, :], 2.0)
        np.testing.assert_allclose(result.data[:, 11, :], 0.0)
        self.assertTrue(np.all(np.isnan(result.data[:, 3, :])))

    def test_eis_pad_range_in_channel(self):
        # An energy range inside a channel (90-110 keV around 100 keV): that
        # channel, as for a range across its lower edge
        look = np.array(
            [[0, 0, -1], [0, 0, -1], [0, 0, 1], [1, 0, 0], [1, 0, 0], [1, 0, 0]]
        )
        flux = np.zeros((6, 3, 2))
        flux[0], flux[3] = 4.0, 6.0
        eis = self._eis(flux, look, np.array([100.0, 200.0]), 10.0, 10.0)
        result = mms.eis_pad(eis, [0, 0, 1], energy=[95.0, 105.0])
        expected = mms.eis_pad(eis, [0, 0, 1], energy=[85.0, 105.0])

        np.testing.assert_array_equal(result.energy.data, [100.0])
        np.testing.assert_array_equal(result.data, expected.data)

    def test_eis_pad_parallel(self):
        # Telescopes looking along -B and +B are at 0 and 180 degrees, even
        # when the cosine rounds beyond 1
        b_dir = np.array([-6.0, -6.0, -5.0])
        b_hat = b_dir / np.linalg.norm(b_dir)
        look = np.vstack([np.tile(-b_hat, (3, 1)), np.tile(b_hat, (3, 1))])
        flux = np.zeros((6, 3, 2))
        flux[:3] = 4.0
        eis = self._eis(flux, look, np.array([100.0, 200.0]), 10.0, 10.0)
        result = mms.eis_pad(eis, list(b_dir))

        np.testing.assert_allclose(result.data[:, 0, :], 4.0)
        np.testing.assert_allclose(result.data[:, 11, :], 0.0)

    def test_eis_pad_b_coverage(self):
        # No pitch angle (NaN) outside the time range of B and in its gaps, as
        # feeps_pitch_angles; elsewhere as with B constant
        look = np.array(
            [[0, 0, -1], [0, 0, -1], [0, 0, 1], [1, 0, 0], [1, 0, 0], [1, 0, 0]]
        )
        eis = self._eis(np.ones((6, 10, 2)), look, np.array([100.0, 200.0]), 10.0, 10.0)
        # B at the rate of the data (interpolated, not averaged, onto its times)
        t_b = eis.time.data[[0, 1, 2, 6, 7]]
        b_xyz = pyrf.ts_vec_xyz(t_b, np.tile([0.0, 0.0, 1.0], (5, 1)))

        result = mms.eis_pad(eis, b_xyz)
        expected = mms.eis_pad(eis, [0, 0, 1])

        covered = np.array([0, 1, 2, 6, 7])
        np.testing.assert_array_equal(result.data[covered], expected.data[covered])
        self.assertTrue(np.all(np.isnan(result.data[[3, 4, 5, 8, 9]])))

    def test_eis_pad_sum(self):
        # B along z: two telescopes at pitch angle 0, one at 180 and three at
        # 90 (on the edge of bins 5 and 6: in bin 6 only). Each telescope is
        # in the bin of its centre, so the bins hold all the counts once (the
        # mean puts a telescope in up to three bins); NaN data are left out,
        # a bin without telescope or with NaN only is NaN
        look = np.array(
            [[0, 0, -1], [0, 0, -1], [0, 0, 1], [1, 0, 0], [1, 0, 0], [1, 0, 0]]
        )
        flux = np.zeros((6, 3, 2))
        flux[:, :, 0] = np.array([4.0, 1.0, 2.0, 1.0, 1.0, np.nan])[:, None]
        flux[:, :, 1] = np.array([1.0, 1.0, np.nan, 3.0, 0.0, 0.0])[:, None]
        eis = self._eis(flux, look, np.array([100.0, 200.0]), 10.0, 10.0)
        result = mms.eis_pad(eis, [0, 0, 1], method="sum")

        self.assertEqual(result.attrs["method"], "sum")
        np.testing.assert_array_equal(result.data[0, 0], [5.0, 2.0])
        np.testing.assert_array_equal(result.data[0, 6], [2.0, 3.0])
        np.testing.assert_array_equal(result.data[0, 11], [2.0, np.nan])
        empty = np.setdiff1d(np.arange(12), [0, 6, 11])
        self.assertTrue(np.all(np.isnan(result.data[:, empty])))
        np.testing.assert_array_equal(np.nansum(result.data[0], axis=0), [9.0, 5.0])
        self.assertEqual(mms.eis_pad(eis, [0, 0, 1]).attrs["method"], "mean")

        # Pitch angles that can't be computed (no field): NaN
        vec = pyrf.ts_vec_xyz(eis.time.data, np.tile([0.0, 0.0, 1.0], (3, 1)))
        vec.data[1] = np.nan
        result = mms.eis_pad(eis, vec, method="sum")
        self.assertTrue(np.all(np.isnan(result.data[1])))
        np.testing.assert_array_equal(result.data[2, 0], [5.0, 2.0])

    def test_eis_pad_energy_edges(self):
        # Channels with a lower (E - delta_minus) or upper edge in the range
        look = np.tile([0, 0, -1], (6, 1))
        eis = self._eis(np.ones((6, 3, 2)), look, np.array([100.0, 200.0]), 40.0, 5.0)
        result = mms.eis_pad(eis, [0, 0, 1], energy=[150, 180])

        np.testing.assert_array_equal(result.energy.data, [200.0])
        np.testing.assert_array_equal(
            mms.eis_pad(eis, [0, 0, 1]).energy.data, [100.0, 200.0]
        )

    def test_eis_pad_integral(self):
        # B along z: t0 and t1 at pitch angle 0, t2 at 180, t3-t5 at 90 (bins
        # 5 and 6); channels 100 and 200 keV, 20 and 50 keV wide. Integral
        # of each telescope (zeros count, NaN with a NaN channel), then the
        # mean of the telescopes, in the units of the flux times keV
        look = np.array(
            [[0, 0, -1], [0, 0, -1], [0, 0, 1], [1, 0, 0], [1, 0, 0], [1, 0, 0]]
        )
        flux = np.zeros((6, 3, 2))
        flux[0] = [1.0, 2.0]  # 120
        flux[2] = [1.0, np.nan]  # NaN
        flux[3] = [1.0, 1.0]  # 70
        flux[5] = [2.0, 0.0]  # 40
        eis = self._eis(
            flux, look, np.array([100.0, 200.0]), [10.0, 20.0], [10.0, 30.0]
        )
        for i in range(6):
            eis[f"t{i:d}"].attrs["UNITS"] = "1/(cm^2 s sr keV)"

        result = mms.eis_pad(eis, [0, 0, 1], method="integral")

        # One channel from 90 to 230 keV
        self.assertEqual(result.attrs["UNITS"], "1/(cm^2 s sr)")
        np.testing.assert_array_equal(result.energy.data, [160.0])
        np.testing.assert_array_equal(result.attrs["delta_energy_minus"], [70.0])
        np.testing.assert_array_equal(result.attrs["delta_energy_plus"], [70.0])
        np.testing.assert_allclose(result.data[:, 0, 0], 60.0)
        np.testing.assert_allclose(result.data[:, [5, 6], 0], 110.0 / 3.0)
        self.assertTrue(np.all(np.isnan(result.data[:, 11, 0])))

        # Spin average as the mean (one complete spin, the second sample)
        spin = xr.DataArray([0, 1, 2], coords=[eis.time.data], dims=["time"])
        spin_avg = mms.eis_pad_spin_avg(result, spin)
        np.testing.assert_allclose(spin_avg.data[0, 0, 0], 60.0)

        # Without NaN, the channels of the mean PAD times their widths
        flux[2, :, 1] = 0.0
        eis["t2"].data[:] = flux[2]
        mean_pad = mms.eis_pad(eis, [0, 0, 1])
        np.testing.assert_allclose(
            mms.eis_pad(eis, [0, 0, 1], method="integral").data[..., 0],
            (mean_pad * xr.DataArray([20.0, 50.0], dims="energy")).sum(
                "energy", skipna=False
            ),
        )

        # Counts or no units: no integral
        for units in ["counts", None]:
            eis["t0"].attrs["UNITS"] = units
            with self.assertRaisesRegex(ValueError, "flux per keV"):
                mms.eis_pad(eis, [0, 0, 1], method="integral")

    def test_eis_pad_errors(self):
        eis = generate_eis(64.0, 100, "brst", "extof", "l2", "proton", "flux", 1)

        with self.assertRaisesRegex(ValueError, "magnetic field"):
            mms.eis_pad(eis)

        with self.assertRaises(ValueError):
            mms.eis_pad(eis, [1, 0])

        with self.assertRaisesRegex(ValueError, "No energy channel"):
            mms.eis_pad(eis, [1, 0, 0], energy=[5000, 6000])

        # Bins with gaps for a width that doesn't divide 180
        with self.assertRaisesRegex(ValueError, "pa_width"):
            mms.eis_pad(eis, [1, 0, 0], pa_width=25)

        with self.assertRaisesRegex(ValueError, "method"):
            mms.eis_pad(eis, [1, 0, 0], method="median")

    def test_eis_pad_attrs(self):
        # Units, species, widths of the channels used and bin width
        eis = generate_eis(64.0, 100, "brst", "extof", "l2", "proton", "flux", 1)
        eis["t0"].attrs["UNITS"] = "1/(cm^2 s sr keV)"
        eis["t0"].attrs["LABLAXIS"] = "Intensity"
        result = mms.eis_pad(eis, [1, 0, 0], energy=[100, 200])
        i_e = np.flatnonzero(np.isin(eis.energy.data, result.energy.data))

        self.assertEqual(result.attrs["UNITS"], "1/(cm^2 s sr keV)")
        self.assertEqual(result.attrs["LABLAXIS"], "Intensity")
        self.assertEqual(result.attrs["species"], "proton")
        self.assertEqual(result.attrs["pa_width"], 15)
        np.testing.assert_array_equal(
            result.attrs["delta_energy_minus"], eis.attrs["delta_energy_minus"][i_e]
        )


@ddt
class EisPadSpinAvgTestCase(unittest.TestCase):
    @idata(
        itertools.product(
            ["srvy", "brst"],
            ["extof", "phxtof"],
            ["proton", "alpha", "oxygen"],
            ["flux", "cps", "counts"],
        )
    )
    @unpack
    def test_eis_pad_spin_avg_output(self, tmmode, dtype, specie, unit):
        eis = generate_eis(
            64.0, 100, tmmode, dtype, "l2", specie, unit, random.randint(1, 4)
        )
        eis_pad = mms.eis_pad(eis, [0, 0, 1])
        result = mms.eis_pad_spin_avg(eis_pad, eis.spin)
        self.assertIsInstance(result, xr.DataArray)
        self.assertEqual(result.theta.attrs["UNITS"], "deg")
        self.assertDictEqual(result.energy.attrs, eis_pad.energy.attrs)


@ddt
class EisProtonCorrectionTestCase(unittest.TestCase):
    def test_eis_proton_correction_type(self):
        # TypeError for a NumPy array
        with self.assertRaises(TypeError):
            mms.eis_proton_correction(np.ones((3, 16)))

    def test_eis_proton_correction_units(self):
        # Fluxes only
        eis = generate_eis(64.0, 100, "srvy", "extof", "l2", "proton", "cps", 1)

        for i in range(6):
            eis[f"t{i:d}"].attrs["UNITS"] = "1/s"

        with self.assertRaisesRegex(ValueError, "flux"):
            mms.eis_proton_correction(eis)

        with self.assertRaisesRegex(ValueError, "flux"):
            mms.eis_proton_correction(mms.eis_omni(eis))

        for i in range(6):
            eis[f"t{i:d}"].attrs["UNITS"] = "1/(cm^2 s sr keV)"

        self.assertIsInstance(mms.eis_proton_correction(eis), xr.Dataset)

    def test_eis_proton_correction_dataarray(self):
        flux_eis = generate_spectr(64, 100, 16)
        result = mms.eis_proton_correction(flux_eis)
        self.assertIsInstance(result, xr.DataArray)

    @idata(
        itertools.product(
            ["srvy", "brst"],
            ["extof", "phxtof"],
            ["proton", "alpha", "oxygen"],
            ["flux", "cps", "counts"],
        )
    )
    @unpack
    def test_eis_proton_correction_dataset(self, tmmode, dtype, specie, unit):
        flux_eis = generate_eis(
            64.0, 100, tmmode, dtype, "l2", specie, unit, random.randint(1, 4)
        )
        result = mms.eis_proton_correction(flux_eis)
        self.assertIsInstance(result, xr.Dataset)


@ddt
class EisSpinAvgTestCase(unittest.TestCase):
    @idata(
        itertools.product(
            ["mean", "sum"],
            ["srvy", "brst"],
            ["extof", "phxtof"],
            ["proton", "alpha", "oxygen"],
            ["flux", "cps", "counts"],
        )
    )
    @unpack
    def test_eis_spin_avg_output(self, method, tmmode, dtype, specie, unit):
        eis_allt = generate_eis(
            64.0, 100, tmmode, dtype, "l2", specie, unit, random.randint(1, 4)
        )
        result = mms.eis_spin_avg(eis_allt, method)
        self.assertIsInstance(result, xr.Dataset)

    @staticmethod
    def _eis(spin):
        # One telescope with flux = sample index, at 1 s, with the spin numbers
        time = generate_timeline(1.0, len(spin))
        flux = np.tile(np.arange(len(spin), dtype=float)[:, None], (1, 2))
        eis = {
            "t0": xr.DataArray(
                flux, coords=[time, [50.0, 80.0]], dims=["time", "energy"]
            ),
            "spin": pyrf.ts_scalar(time, np.asarray(spin, dtype=np.uint16)),
        }
        return xr.Dataset(eis)

    def test_eis_spin_avg_complete_spins(self):
        # Complete spins only (4 samples), stamped at their first sample: the
        # partial first and last spins and the spin cut by a gap are left out
        spin = [10] * 2 + [11] * 4 + [12] * 4 + [13] * 2 + [14] * 4 + [15] * 3
        eis = self._eis(spin)
        result = mms.eis_spin_avg(eis)

        np.testing.assert_array_equal(result.time.data, eis.time.data[[2, 6, 12]])
        np.testing.assert_array_equal(result.spin.data, [11, 12, 14])
        np.testing.assert_allclose(result.t0.data[:, 0], [3.5, 7.5, 13.5])
        np.testing.assert_allclose(
            mms.eis_spin_avg(eis, "sum").t0.data[:, 0], [14, 30, 54]
        )

    def test_eis_spin_avg_nan(self):
        # The samples without data are left out; a spin without data is NaN
        spin = [11] * 4 + [12] * 4 + [13] * 4
        eis = self._eis(spin)
        for scope in [k for k in eis if k.startswith("t")]:
            eis[scope].data[4:8] = np.nan
            eis[scope].data[9] = np.nan

        for method, expected in [
            ("sum", [6.0, np.nan, 29.0]),
            ("mean", [1.5, np.nan, 29.0 / 3.0]),
        ]:
            result = mms.eis_spin_avg(eis, method)
            np.testing.assert_allclose(result.t0.data[:, 0], expected)

    def test_eis_spin_avg_counter_wrap(self):
        # The spins in time order across the wrap of the uint16 counter
        spin = [65533] * 2 + [65534] * 4 + [65535] * 4 + [0] * 4 + [1] * 4 + [2]
        result = mms.eis_spin_avg(self._eis(spin))

        np.testing.assert_array_equal(result.spin.data, [65534, 65535, 0, 1])
        self.assertTrue(np.all(np.diff(result.time.data) > np.timedelta64(0, "ns")))

    def test_eis_spin_avg_errors(self):
        with self.assertRaisesRegex(ValueError, "no complete spin"):
            mms.eis_spin_avg(self._eis([3] * 5 + [4] * 2))

        with self.assertRaises(ValueError):
            mms.eis_spin_avg(self._eis([1] * 2 + [2] * 4 + [3]), "median")

    def test_eis_pad_spin_avg_spins(self):
        # Same spins as eis_spin_avg, stamped at their first sample
        spin = [10] * 2 + [11] * 4 + [12] * 4 + [13] * 3
        eis = self._eis(spin)
        pad = xr.DataArray(
            np.tile(np.arange(13.0)[:, None, None], (1, 12, 2)),
            coords=[eis.time.data, 7.5 + 15 * np.arange(12), [50.0, 80.0]],
            dims=["time", "theta", "energy"],
            attrs={"UNITS": "1/s", "LABLAXIS": "CPS", "pa_width": 15},
        )
        result = mms.eis_pad_spin_avg(pad, eis.spin)

        # Its former name, deprecated since 2.6.6
        with self.assertWarnsRegex(FutureWarning, "^eis_pad_spinavg is deprecated"):
            xr.testing.assert_identical(mms.eis_pad_spinavg(pad, eis.spin), result)

        # Attributes of the PAD kept
        self.assertDictEqual(result.attrs, pad.attrs)
        np.testing.assert_array_equal(result.time.data, eis.time.data[[2, 6]])
        np.testing.assert_allclose(result.data[:, 0, 0], [3.5, 7.5])

        with self.assertRaises(ValueError):
            mms.eis_pad_spin_avg(pad, eis.spin[:-1])

        # A counts PAD (method "sum" of eis_pad) summed over each spin; NaN for
        # a bin without data
        counts = pad.copy(data=pad.data.copy())
        counts.attrs["method"] = "sum"
        counts.data[6:10, 1] = np.nan
        counts.data[3, 2] = np.nan
        result = mms.eis_pad_spin_avg(counts, eis.spin)
        np.testing.assert_allclose(result.data[:, 0, 0], [14.0, 30.0])
        np.testing.assert_allclose(result.data[:, 2, 0], [11.0, 30.0])
        self.assertTrue(np.all(np.isnan(result.data[1, 1])))
        self.assertEqual(result.attrs["method"], "sum")

        # Or as asked; ValueError for another method
        result = mms.eis_pad_spin_avg(counts, eis.spin, method="mean")
        np.testing.assert_allclose(result.data[:, 0, 0], [3.5, 7.5])
        with self.assertRaisesRegex(ValueError, "method"):
            mms.eis_pad_spin_avg(counts, eis.spin, method="median")

        # Spin numbers of other times: ValueError
        shifted = eis.spin.assign_coords(
            time=eis.spin.time.data + np.timedelta64(1, "s")
        )
        with self.assertRaisesRegex(ValueError, "times of inp"):
            mms.eis_pad_spin_avg(pad, shifted)


def _lh_wave(v_ph, theta, f_s=1024.0, f_w=40.0):
    # Potential phi(x - v t) along d (perpendicular to B = 40 nT z): at the
    # spacecraft E.d = (dphi / dt) / v and dB_par = phi n e mu0 / B, so that
    # phi_E = v int(E.d) dt = phi_B = phi. An unrelated E along z x d picks
    # out the direction.
    n_t = int(4 * f_s)
    t_sec = np.arange(n_t) / f_s
    time = np.datetime64("2019-01-01T00:00:00", "ns")
    time = time + (t_sec * 1e9).astype("timedelta64[ns]")
    b_0 = 40.0
    n_0 = 10.0
    window = np.hanning(n_t)

    phi = 50.0 * np.sin(2 * np.pi * f_w * t_sec) * window  # V
    e_d = np.gradient(phi, t_sec) / v_ph  # mV/m
    e_p = np.max(np.abs(e_d)) * np.sin(2 * np.pi * 25.0 * t_sec) * window
    d_vec = np.array([np.cos(theta), np.sin(theta), 0.0])
    d_perp = np.array([-np.sin(theta), np.cos(theta), 0.0])
    d_b = phi * n_0 * 1e6 * constants.e * constants.mu_0 / (b_0 * 1e-18)  # nT

    e_xyz = pyrf.ts_vec_xyz(time, np.outer(e_d, d_vec) + np.outer(e_p, d_perp))
    b_scm = pyrf.ts_vec_xyz(time, np.outer(d_b, [0.0, 0.0, 1.0]))
    b_xyz = pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, b_0], (n_t, 1)))
    n_e = pyrf.ts_scalar(time, np.full(n_t, n_0))
    tints = ["2019-01-01T00:00:01.300", "2019-01-01T00:00:02.700"]

    return tints, e_xyz, b_scm, b_xyz, n_e, d_vec


@ddt
class LhWaveAnalysisTestCase(unittest.TestCase):
    @data(300.0, 1200.0)
    def test_lh_wave_analysis_values(self, v_ph):
        tints, e_xyz, b_scm, b_xyz, n_e, d_vec = _lh_wave(v_ph, np.deg2rad(30.0))
        phi_eb, v_best, dir_best, thetas, corrs = mms.lh_wave_analysis(
            tints, e_xyz, b_scm, b_xyz, n_e, min_freq=10.0
        )

        self.assertAlmostEqual(np.rad2deg(thetas[np.argmax(corrs)]), 30.0)
        np.testing.assert_allclose(dir_best, d_vec, atol=1e-6)
        self.assertAlmostEqual(v_best, v_ph, delta=1.0)
        self.assertGreater(np.max(corrs), 0.99)
        self.assertListEqual(list(phi_eb.comp.data), ["Ebest", "Bs"])
        self.assertEqual(phi_eb.attrs["UNITS"], "V")

    @data([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0])
    def test_lh_wave_analysis_b_along_x(self, b_hat):
        # The wave of _lh_wave with B along +x or -x (axes permuted, z to x,
        # x reversed for -x): B x x vanishes, so the angles are from y towards
        # B x y
        tints, e_xyz, b_scm, b_xyz, n_e, d_vec = _lh_wave(300.0, np.deg2rad(30.0))
        sign = b_hat[0]
        e_xyz, b_scm, b_xyz = [
            pyrf.ts_vec_xyz(inp.time.data, inp.data[:, [2, 0, 1]] * [sign, 1, 1])
            for inp in [e_xyz, b_scm, b_xyz]
        ]
        phi_eb, v_best, dir_best, _, corrs = mms.lh_wave_analysis(
            tints, e_xyz, b_scm, b_xyz, n_e, min_freq=10.0
        )

        np.testing.assert_allclose(dir_best, d_vec[[2, 0, 1]], atol=1e-6)
        self.assertAlmostEqual(v_best, 300.0, delta=1.0)
        self.assertGreater(np.max(corrs), 0.99)
        self.assertFalse(np.any(np.isnan(phi_eb.data)))

    def test_lh_wave_analysis_frames(self):
        # E, delta B and B in one coordinate system: B in GSM refused
        tints, e_xyz, b_scm, b_xyz, n_e, _ = _lh_wave(300.0, np.deg2rad(30.0))
        e_xyz.attrs["COORDINATE_SYSTEM"] = "GSE"
        b_xyz.attrs["COORDINATE_SYSTEM"] = "GSM"

        with self.assertRaisesRegex(ValueError, r"b_xyz \(GSM\)"):
            mms.lh_wave_analysis(tints, e_xyz, b_scm, b_xyz, n_e, min_freq=10.0)

    def test_lh_wave_analysis_vmax(self):
        tints, e_xyz, b_scm, b_xyz, n_e, _ = _lh_wave(1200.0, np.deg2rad(30.0))
        with self.assertLogs("pyrfu", level="WARNING"):
            _, v_best, _, _, _ = mms.lh_wave_analysis(
                tints, e_xyz, b_scm, b_xyz, n_e, min_freq=10.0, vmax=500.0
            )
        self.assertEqual(v_best, 500.0)


def _brst_segments_response(rows, status_code=200):
    header = (
        "DATASEGMENTID,TAISTARTTIME (TAI seconds since 1958-01-01),"
        "TAIENDTIME (TAI seconds since 1958-01-01),PARAMETERSETID,FOM,ISPENDING,"
        "INPLAYLIST,STATUS,NUMEVALCYCLES,SOURCEID,CREATETIME,FINISHTIME,DISCUSSION"
    )
    lines = [
        f'{i},{start},{end},p,1.0,0,0,{status},1,eva,t,t,"Bow shock, maybe"'
        for i, (start, end, status) in enumerate(rows)
    ]
    response = mock.MagicMock(status_code=status_code)
    response.text = "\n".join([header, *lines]) + "\n"
    if status_code != 200:
        response.raise_for_status.side_effect = requests.HTTPError("404")
    return response


class LoadBrstSegmentsTestCase(unittest.TestCase):
    # TAI 1829005990 s is 2015-12-17T01:12:34 UTC (36 leap seconds)
    tint = ["2015-12-17T01:13:00", "2015-12-17T01:20:00"]

    def test_load_brst_segments_values(self):
        rows = [
            (1829006400, 1829006500, "COMPLETE+FINISHED"),  # unsorted, kept
            (1829005990, 1829006120, "COMPLETE+FINISHED"),  # straddles tint[0]
            (1829006200, 1829006300, "DERELICT+FINISHED"),  # incomplete
            (1829005800, 1829005900, "COMPLETE+FINISHED"),  # ends before tint
            (1829006700, 1829006800, "COMPLETE+FINISHED"),  # starts after tint
        ]
        with mock.patch.object(
            requests, "get", return_value=_brst_segments_response(rows)
        ) as get:
            result = mms.load_brst_segments(self.tint)

        # End times get 10 s more
        expected = [
            ["2015-12-17T01:12:34.000000000", "2015-12-17T01:14:54.000000000"],
            ["2015-12-17T01:19:24.000000000", "2015-12-17T01:21:14.000000000"],
        ]
        self.assertListEqual(result, expected)

        # Server-side selection of the segments overlapping tint
        url = get.call_args.args[0]
        self.assertTrue(url.startswith("https://lasp.colorado.edu/mms/sdc/"))
        self.assertIn("TAISTARTTIME<=1829006436", url)
        self.assertIn("TAIENDTIME>=1829006006", url)

    def test_load_brst_segments_tint_forms(self):
        # The forms of time_clip: the same query and segments
        rows = [(1829005990, 1829006120, "COMPLETE+FINISHED")]
        with mock.patch.object(
            requests, "get", return_value=_brst_segments_response(rows)
        ) as get:
            expected = mms.load_brst_segments(self.tint)
            for name, form in _tint_forms(self.tint).items():
                with self.subTest(form=name):
                    self.assertListEqual(mms.load_brst_segments(form), expected)

        self.assertEqual(len({call.args[0] for call in get.call_args_list}), 1)

    def test_load_brst_segments_empty(self):
        with mock.patch.object(
            requests, "get", return_value=_brst_segments_response([])
        ):
            self.assertListEqual(mms.load_brst_segments(self.tint), [])

    def test_load_brst_segments_http_error(self):
        response = _brst_segments_response([], status_code=404)
        with mock.patch.object(requests, "get", return_value=response):
            with self.assertRaises(requests.HTTPError):
                mms.load_brst_segments(self.tint)

    def test_load_brst_segments_deprecated_args(self):
        # Each of the deprecated arguments (ignored) warns; the path is not
        # used, so it needs not exist (no hard-coded /tmp)
        with mock.patch.object(
            requests, "get", return_value=_brst_segments_response([])
        ):
            for kwargs in [{"data_path": "mms_data"}, {"download": True}]:
                (name,) = kwargs
                with self.assertWarnsRegex(
                    FutureWarning,
                    rf"^argument '{name}' of load_brst_segments is deprecated since "
                    r"pyrfu 2\.5\.0 and will be removed in pyrfu 3\.0\.0\. It is "
                    r"ignored",
                ) as context:
                    mms.load_brst_segments(self.tint, **kwargs)
                self.assertEqual(context.filename, __file__)


@ddt
class MakeModelVDFTestCase(unittest.TestCase):
    def test_make_model_vdf_units(self):
        # The moments and the potential in the units of the factors: others
        # warn (the field gives only the directions)
        vdf = generate_vdf(64.0, 100, (32, 16, 16), species="ions")
        names = [(1, "sc_pot", "mV"), (2, "n_s", "m^-3"), (3, "v_xyz", "m/s")]

        for i, name, units in names + [(4, "t_xyz", "K")]:
            inps = [generate_ts(64.0, 100, tensor_order=k) for k in [1, 0, 0, 1, 2]]
            inps[i].attrs["UNITS"] = units

            with self.assertWarnsRegex(UserWarning, f"{name} is assumed"):
                mms.make_model_vdf(vdf, *inps)

    @data(
        (generate_vdf(64.0, 100, (32, 16, 16), species="ions"), False),
        (generate_vdf(64.0, 100, (32, 16, 16), species="electrons"), False),
        (generate_vdf(64.0, 100, (32, 16, 16), species="ions"), True),
    )
    @unpack
    def test_make_Model_vdf_output(self, vdf, isotropic):
        result = mms.make_model_vdf(
            vdf,
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=1),
            generate_ts(64.0, 100, tensor_order=2),
            isotropic,
        )
        self.assertIsInstance(result, xr.Dataset)

    @staticmethod
    def _skymap(species, e_min, e_max, n_t=3):
        # FPI-like skymap: 32 log-spaced energies, 32 phi, 16 theta
        energy = np.tile(np.geomspace(e_min, e_max, 32), (n_t, 1))
        phi = np.tile(5.625 + 11.25 * np.arange(32), (n_t, 1))
        theta = 5.625 + 11.25 * np.arange(16)
        time = generate_timeline(1 / 0.15, n_t)
        return pyrf.ts_skymap(
            time,
            np.ones((n_t, 32, 32, 16)),
            energy,
            phi,
            theta,
            energy0=energy[0],
            energy1=energy[0],
            esteptable=np.zeros(n_t),
            attrs={"UNITS": "s^3/cm^6"},
            glob_attrs={"species": species},
        )

    @staticmethod
    def _moments(time, n_cc, v_kms, t_par, t_perp):
        # B along z, so that T = diag(T_perp, T_perp, T_par) in xyz
        n_t = len(time)
        t_xyz = np.zeros((n_t, 3, 3))
        t_xyz[:, 0, 0], t_xyz[:, 1, 1], t_xyz[:, 2, 2] = t_perp, t_perp, t_par
        return (
            pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 10.0], (n_t, 1))),
            pyrf.ts_scalar(time, np.full(n_t, n_cc)),
            pyrf.ts_vec_xyz(time, np.tile(v_kms, (n_t, 1))),
            pyrf.ts_tensor_xyz(time, t_xyz),
        )

    @staticmethod
    def _analytic(vdf, mass, sc_pot, n_cc, v_kms, t_par, t_perp):
        # Bi-Maxwellian (s^3/km^6) at the particle velocities (minus the look
        # directions, relativistic speeds) with B along z, as the classical
        # phase-space density of the energies at infinity (the grid of the
        # model, E + q V = E - sc_pot here)
        q_e = constants.elementary_charge
        speed = _rel_speed(vdf.energy.data - sc_pot, mass)[..., None, None]
        phi = np.deg2rad(vdf.phi.data)[:, None, :, None]
        theta = np.deg2rad(vdf.theta.data)[None, None, None, :]
        v_x = -speed * np.sin(theta) * np.cos(phi)
        v_y = -speed * np.sin(theta) * np.sin(phi)
        v_z = -speed * np.cos(theta)
        v_d = np.array(v_kms) * 1e3
        vth_par2, vth_perp2 = [2 * q_e * t_ / mass for t_ in [t_par, t_perp]]
        f_ = n_cc * 1e6 / (np.pi**1.5 * np.sqrt(vth_par2) * vth_perp2)
        f_ = f_ * np.exp(
            -((v_x - v_d[0]) ** 2 + (v_y - v_d[1]) ** 2) / vth_perp2
            - (v_z - v_d[2]) ** 2 / vth_par2
        )
        energy = np.clip(vdf.energy.data - sc_pot, 0.0, None)
        return f_ * 1e18 / _rel_factor(energy, mass)[..., None, None]

    def test_make_model_vdf_phi_1d(self):
        # phi as (phi,): as with phi as (time, phi), phi unchanged
        vdf = self._skymap("ions", 10.0, 3e4)
        b_xyz, n_s, v_xyz, t_xyz = self._moments(
            vdf.time.data, 2.0, [100.0, 0.0, 0.0], 1000.0, 500.0
        )
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(3))
        expected = mms.make_model_vdf(vdf, b_xyz, sc_pot, n_s, v_xyz, t_xyz)

        vdf["phi"] = ("idx1", vdf.phi.data[0])
        result = mms.make_model_vdf(vdf, b_xyz, sc_pot, n_s, v_xyz, t_xyz)
        np.testing.assert_allclose(result.data.data, expected.data.data, rtol=1e-12)
        self.assertEqual(result.phi.dims, ("idx1",))

    def test_make_model_vdf_b_along_x(self):
        # B exactly along x: a finite model; an isotropic Maxwellian doesn't
        # depend on the direction of B
        vdf = self._skymap("ions", 10.0, 3e4)
        b_z, n_s, v_xyz, t_xyz = self._moments(
            vdf.time.data, 2.0, [100.0, 0.0, 0.0], 1000.0, 1000.0
        )
        b_x = pyrf.ts_vec_xyz(vdf.time.data, np.tile([10.0, 0.0, 0.0], (3, 1)))
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(3))
        result = mms.make_model_vdf(vdf, b_x, sc_pot, n_s, v_xyz, t_xyz)
        expected = mms.make_model_vdf(vdf, b_z, sc_pot, n_s, v_xyz, t_xyz)
        self.assertTrue(np.any(np.isfinite(result.data.data)))
        np.testing.assert_allclose(result.data.data, expected.data.data, rtol=1e-10)

    def _check(self, species, mass, e_range, sc_pot, v_kms, t_par, t_perp, isotropic):
        vdf = self._skymap(species, *e_range)
        b_xyz, n_s, v_xyz, t_xyz = self._moments(
            vdf.time.data, 2.0, v_kms, t_par, t_perp
        )
        sc_pot_ts = pyrf.ts_scalar(vdf.time.data, np.full(len(vdf.time), sc_pot))

        # No warning (sqrt of negative energies, rotate_tensor "pp" 0/0 for a
        # gyrotropic tensor)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = mms.make_model_vdf(
                vdf, b_xyz, sc_pot_ts, n_s, v_xyz, t_xyz, isotropic
            )

        self.assertEqual(result.data.attrs["UNITS"], "s^3/km^6")
        self.assertEqual(vdf.data.attrs["UNITS"], "s^3/cm^6")

        if isotropic:
            t_par = t_perp = (t_par + 2 * t_perp) / 3

        # Ions: the potential is subtracted with the opposite sign
        if species != "electrons":
            sc_pot = -sc_pot

        expected = self._analytic(vdf, mass, sc_pot, 2.0, v_kms, t_par, t_perp)
        above = (vdf.energy.data - sc_pot) >= 0
        np.testing.assert_allclose(result.data.data[above], expected[above], rtol=1e-10)

        return result, above

    def test_make_model_vdf_maxwellian(self):
        self._check(
            "ions",
            constants.proton_mass,
            (10.0, 3e4),
            0.0,
            [200.0, -100.0, 300.0],
            1000.0,
            1000.0,
            False,
        )

    def test_make_model_vdf_bi_maxwellian(self):
        for isotropic in [False, True]:
            self._check(
                "ions",
                constants.proton_mass,
                (10.0, 3e4),
                0.0,
                [200.0, -100.0, 300.0],
                2000.0,
                500.0,
                isotropic,
            )

    def test_make_model_vdf_velocity_along_b(self):
        # v_perp = 0 (0 / 0): a finite model
        for v_kms in [[0.0, 0.0, 300.0], [0.0, 0.0, 0.0]]:
            result, _ = self._check(
                "ions",
                constants.proton_mass,
                (10.0, 3e4),
                0.0,
                v_kms,
                2000.0,
                500.0,
                False,
            )
            self.assertTrue(np.all(np.isfinite(result.data.data)))

    def test_make_model_vdf_below_sc_pot(self):
        # Electrons with a 5 V potential: NaN below 5 eV (no velocity), without
        # warnings, and no effect on epsilon (zero weight in v^2 dv)
        result, above = self._check(
            "electrons",
            constants.electron_mass,
            (1.0, 1e3),
            5.0,
            [100.0, 0.0, 50.0],
            100.0,
            100.0,
            False,
        )
        self.assertTrue(np.all(np.isnan(result.data.data[~above])))
        self.assertTrue(np.any(~above))

        # Data equal to the model above the potential, anything below it, on
        # the measured energies (the model is on the corrected ones)
        vdf = result.copy()
        vdf["energy"] = self._skymap("electrons", 1.0, 1e3).energy
        # The same distribution as the model, in the convention of the measured
        # energies (that of the files), the model's being that of its energies
        ratio = _rel_factor(result.energy.data, constants.electron_mass)
        ratio /= _rel_factor(vdf.energy.data, constants.electron_mass)
        data = result.data.data * ratio[..., None, None]
        data[~above] = 1e3 * np.nanmax(data)
        vdf["data"] = result.data.copy(data=data)
        n_s = pyrf.ts_scalar(vdf.time.data, np.full(len(vdf.time), 2.0))
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.full(len(vdf.time), 5.0))
        eps = mms.calculate_epsilon(vdf, result, n_s, sc_pot)
        np.testing.assert_allclose(eps.data, 0.0, atol=1e-12)

    def test_make_model_vdf_invalid(self):
        vdf = self._skymap("bazinga", 10.0, 3e4)
        b_xyz, n_s, v_xyz, t_xyz = self._moments(
            vdf.time.data, 2.0, [0.0] * 3, 1e3, 1e3
        )
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(len(vdf.time)))

        with self.assertRaises(ValueError):
            mms.make_model_vdf(vdf, b_xyz, sc_pot, n_s, v_xyz, t_xyz)

        vdf.attrs["species"] = "ions"
        with self.assertRaises(ValueError):
            mms.make_model_vdf(vdf, b_xyz, sc_pot, n_s[:2], v_xyz, t_xyz)

    def test_make_model_vdf_moment_times(self):
        # The moments must be at the times of the VDF: n_s, v_xyz and t_xyz
        # shifted by a constant (1 h) raise ValueError
        vdf = self._skymap("ions", 10.0, 3e4)
        moments = self._moments(vdf.time.data, 2.0, [0.0] * 3, 1e3, 1e3)
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(len(vdf.time)))
        hour = np.timedelta64(3600, "s")

        for i, name in zip([1, 2, 3], ["n_s", "v_xyz", "t_xyz"]):
            shifted = list(moments)
            shifted[i] = shifted[i].assign_coords(time=vdf.time.data + hour)

            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                mms.make_model_vdf(vdf, shifted[0], sc_pot, *shifted[1:])

        # B and the spacecraft potential are resampled
        b_xyz = moments[0].assign_coords(time=vdf.time.data + np.timedelta64(1, "s"))
        model = mms.make_model_vdf(vdf, b_xyz, sc_pot, *moments[1:])
        np.testing.assert_array_equal(model.time.data, vdf.time.data)


def _gyro_skymap(values=None, n_t=2):
    # FPI-like skymap (2 energies, 32 phi, 16 theta) of the look directions,
    # filled with values(phi, theta) of the look directions (degrees)
    phi = 5.625 + 11.25 * np.arange(32)
    theta = 5.625 + 11.25 * np.arange(16)
    data = np.ones((n_t, 2, 32, 16))
    if values is not None:
        data *= values(phi[:, None], theta[None, :])[None, None]
    time = generate_timeline(1.0, n_t)
    vdf = pyrf.ts_skymap(
        time,
        data,
        np.tile([100.0, 200.0], (n_t, 1)),
        np.tile(phi, (n_t, 1)),
        theta,
        attrs={"UNITS": "s^3/cm^6"},
        glob_attrs={"species": "ions"},
    )
    return vdf


def _b_const(b_xyz, n_t=2):
    return pyrf.ts_vec_xyz(generate_timeline(1.0, n_t), np.tile(b_xyz, (n_t, 1)))


class UnitsDistributionsTestCase(unittest.TestCase):
    # The distributions keep the attributes of the input data, angles in deg,
    # no invented UNITS
    def setUp(self):
        self.vdf = _gyro_skymap(lambda p, t: 1.0 + np.cos(np.deg2rad(t)) ** 2 + 0 * p)
        self.vdf.data.attrs = {"UNITS": "s^3/cm^6", "LABLAXIS": "f", "FIELDNAM": "f"}
        self.vdf.attrs["species"] = "ions"
        self.b_z = _b_const([0.0, 0.0, 10.0])

    def test_units_pad_gyrophase(self):
        pad = mms.get_pitch_angle_dist(self.vdf, self.b_z, angles=12, verbose=False)
        gpd = mms.get_gyrophase_dist(self.vdf, self.b_z)

        for out in [pad, gpd]:
            self.assertDictEqual(out.data.attrs, self.vdf.data.attrs)

        self.assertEqual(pad.theta.attrs["UNITS"], "deg")
        self.assertEqual(gpd.gyrophase.attrs["UNITS"], "deg")

        # pad_diffusion: the units of the PAD per s
        df_dt = mms.pad_diffusion(pad, 1e-2)
        self.assertEqual(df_dt.data.attrs["UNITS"], "(s^3/cm^6)/s")

        # No UNITS without input UNITS
        self.vdf.data.attrs = {}
        pad = mms.get_pitch_angle_dist(self.vdf, self.b_z, angles=12, verbose=False)
        gpd = mms.get_gyrophase_dist(self.vdf, self.b_z)

        for out in [pad, gpd, mms.pad_diffusion(pad, 1e-2)]:
            self.assertNotIn("UNITS", out.data.attrs)

    def test_units_shift_rebin_models(self):
        # vdf_shift and vdf_rebin keep LABLAXIS and the coordinate attributes,
        # the models drop the label of other units
        self.vdf.energy.attrs["UNITS"] = "eV"
        shifted = mms.vdf_shift(self.vdf, [10.0, 0.0, 0.0], n_mc=2, random_state=0)
        self.assertDictEqual(shifted.data.attrs, self.vdf.data.attrs)
        self.assertEqual(shifted.energy.attrs["UNITS"], "eV")

        grid = [np.linspace(-500.0, 500.0, 5)] * 3
        cart = mms.vdf_rebin(self.vdf, grid, "cart", n_mc=2, random_state=0)
        self.assertEqual(cart.data.attrs["FIELDNAM"], "f")

        time = self.vdf.time.data
        n_s = pyrf.ts_scalar(time, np.ones(len(time)))
        v_xyz = pyrf.ts_vec_xyz(time, np.zeros((len(time), 3)))
        t_s = pyrf.ts_scalar(time, np.full(len(time), 100.0))
        self.vdf.data.attrs = {"UNITS": "keV/(cm^2 s sr keV)", "LABLAXIS": "DEF"}
        model = mms.make_model_kappa(self.vdf, n_s, v_xyz, t_s)
        self.assertEqual(model.data.attrs["UNITS"], "s^3/m^6")
        self.assertNotIn("LABLAXIS", model.data.attrs)


class GetGyrophaseDistTestCase(unittest.TestCase):
    def test_get_gyrophase_dist_gyrotropic(self):
        # f(pitch angle) with B along z: the same in every gyrophase bin. The
        # particle velocity is minus the look direction: pitch = 180 - theta
        vdf = _gyro_skymap(lambda p, t: 1.0 + np.cos(np.deg2rad(t)) ** 2 + 0 * p)
        result = mms.get_gyrophase_dist(vdf, _b_const([0.0, 0.0, 10.0]))

        self.assertTupleEqual(result.data.shape, (2, 2, 24))
        np.testing.assert_allclose(result.gyrophase.data[0], 7.5 + 15.0 * np.arange(24))
        flat = np.broadcast_to(result.data.data[..., :1], result.data.shape)
        np.testing.assert_allclose(result.data.data, flat)
        self.assertGreater(result.data.data[0, 0, 0], 1.0)

    def test_get_gyrophase_dist_sense(self):
        # A particle moving close to +y (look direction phi = 275.6, theta =
        # 95.6) has a gyrophase of 95.6 degrees right-handed about B along +z
        # from x (bin 6), and 264.4 degrees about B along -z (bin 17)
        def beam(p, t):
            return ((np.abs(p - 275.625) < 1) & (np.abs(t - 95.625) < 1)) * 1.0

        vdf = _gyro_skymap(beam)
        for b_z, i_bin in [(10.0, 6), (-10.0, 17)]:
            result = mms.get_gyrophase_dist(vdf, _b_const([0.0, 0.0, b_z]))
            nonzero = np.flatnonzero(result.data.data[0, 0] > 0)
            self.assertListEqual(nonzero.tolist(), [i_bin])

        # Reference along y: the gyrophase is rotated by -90 degrees, also
        # with a time series reference
        r_xyz = _b_const([0.0, 1.0, 0.0])
        for ref in [[0.0, 1.0, 0.0], r_xyz]:
            result = mms.get_gyrophase_dist(vdf, _b_const([0.0, 0.0, 10.0]), r_xyz=ref)
            self.assertListEqual(np.flatnonzero(result.data.data[0, 0]).tolist(), [0])

    def test_get_gyrophase_dist_convert_fac(self):
        # Oblique B: the bin of a beam is that of the gyrophase of its velocity
        # in the field-aligned coordinates of convert_fac
        def beam(p, t):
            return ((np.abs(p - 140.625) < 1) & (np.abs(t - 61.875) < 1)) * 1.0

        b_xyz = _b_const([3.0, -4.0, 5.0])
        result = mms.get_gyrophase_dist(_gyro_skymap(beam), b_xyz, angles=36)

        look = np.deg2rad([140.625, 61.875])
        u_xyz = -np.array(
            [
                np.cos(look[0]) * np.sin(look[1]),
                np.sin(look[0]) * np.sin(look[1]),
                np.cos(look[1]),
            ]
        )
        u_fac = pyrf.convert_fac(_b_const(u_xyz), b_xyz, [1, 0, 0]).data[0]
        gyrophase = np.rad2deg(np.arctan2(u_fac[1], u_fac[0])) % 360.0
        nonzero = np.flatnonzero(result.data.data[0, 0] > 0)
        self.assertListEqual(nonzero.tolist(), [int(gyrophase // 10)])

    def test_get_gyrophase_dist_pitch_angle_range(self):
        # Beams at pitch angles 95 and 30 degrees (theta 84.375 and 151.875)
        def beams(p, t):
            perp = (np.abs(p - 5.625) < 1) & (np.abs(t - 84.375) < 1)
            obl = (np.abs(p - 95.625) < 1) & (np.abs(t - 151.875) < 1)
            return perp * 1.0 + obl * 2.0

        vdf = _gyro_skymap(beams)
        b_z = _b_const([0.0, 0.0, 10.0])
        all_pa = mms.get_gyrophase_dist(vdf, b_z, angles=12)
        perp = mms.get_gyrophase_dist(vdf, b_z, angles=12, pitch_angle_range=[80, 100])

        # Look phi 5.625 -> velocity at 185.6 (bin 6), 95.625 -> 275.6 (bin 9)
        self.assertListEqual(np.flatnonzero(all_pa.data.data[0, 0]).tolist(), [6, 9])
        self.assertListEqual(np.flatnonzero(perp.data.data[0, 0] > 0).tolist(), [6])
        np.testing.assert_array_equal(perp.attrs["pitch_angle_range"], [80, 100])

    def test_get_gyrophase_dist_input(self):
        vdf = _gyro_skymap()

        # Reference along B: no gyrophase
        result = mms.get_gyrophase_dist(
            vdf, _b_const([10.0, 0.0, 0.0]), r_xyz=[1.0, 0.0, 0.0]
        )
        self.assertTrue(np.isnan(result.data.data).all())

        for kwargs in [
            {"angles": "15"},
            {"pitch_angle_range": [0.0]},
            {"r_xyz": [1.0, 0.0]},
        ]:
            with self.assertRaises(ValueError):
                mms.get_gyrophase_dist(vdf, _b_const([0.0, 0.0, 10.0]), **kwargs)

    def test_get_gyrophase_dist_options(self):
        # Bin edges as an array, azimuths without time, and a time interval
        def beam(p, t):
            return ((np.abs(p - 275.625) < 1) & (np.abs(t - 95.625) < 1)) * 1.0

        vdf = _gyro_skymap(beam, n_t=4)
        b_z = _b_const([0.0, 0.0, 10.0], n_t=4)
        expected = mms.get_gyrophase_dist(vdf, b_z, angles=12)

        result = mms.get_gyrophase_dist(vdf, b_z, angles=np.linspace(0, 360, 13))
        np.testing.assert_array_equal(result.data.data, expected.data.data)

        vdf_1d = vdf.assign(phi=(["idx1"], vdf.phi.data[0]))
        result = mms.get_gyrophase_dist(vdf_1d, b_z, angles=12)
        np.testing.assert_array_equal(result.data.data, expected.data.data)

        tint = list(pyrf.datetime642iso8601(vdf.time.data[[1, 2]]))
        result = mms.get_gyrophase_dist(vdf, b_z, tint=tint, angles=12)
        np.testing.assert_array_equal(result.time.data, vdf.time.data[1:3])
        np.testing.assert_array_equal(result.data.data, expected.data.data[1:3])

    def test_get_gyrophase_dist_feeps(self):
        # FEEPS skymap (4 rings with angular widths in the attributes)
        feeps_alle = _feeps_skymap_case("brst", 128)
        sky = mms.feeps_skymap(feeps_alle, to_psd=False)
        b_z = pyrf.ts_vec_xyz(sky.time.data, np.tile([0.0, 0.0, 10.0], (2, 1)))

        result = mms.get_gyrophase_dist(sky, b_z, angles=8)
        np.testing.assert_allclose(result.data.data, 2.0)


class GetPitchAngleDistTestCase(unittest.TestCase):
    def test_get_pitch_angle_dist_angles_types(self):
        # A NumPy number of bins and a tuple of edges, as an int and a list
        vdf = generate_vdf(64.0, 4, [32, 32, 16])
        b_xyz = generate_ts(64.0, 4, tensor_order=1)

        for angles, same in [(np.int64(12), 12), ((0.0, 90.0, 180.0), [0, 90, 180])]:
            with self.subTest(angles=angles):
                xr.testing.assert_identical(
                    mms.get_pitch_angle_dist(vdf, b_xyz, angles=angles),
                    mms.get_pitch_angle_dist(vdf, b_xyz, angles=same),
                )

    def setUp(self):
        # f = (i_energy + 1) (i_theta + 1) on FPI-like angles with B along z:
        # the velocity (minus the look direction) has pitch angle 180 - theta
        self.vdf = generate_vdf(64.0, 4, [32, 32, 16], units="s^3/cm^6")
        self.vdf["phi"] = 5.625 + 11.25 * self.vdf.phi
        self.vdf["theta"] = 5.625 + 11.25 * self.vdf.theta
        e_idx = np.arange(32.0)[:, None, None]
        t_idx = np.arange(16.0)[None, None, :]
        self.vdf.data.data[:] = (e_idx + 1) * (t_idx + 1) * np.ones((32, 32, 16))
        self.b_xyz = pyrf.ts_vec_xyz(
            self.vdf.time.data, np.tile([0.0, 0.0, 10.0], (4, 1))
        )

        # Default bins: [0, 15], [15, 30], ..., [165, 180] degrees
        self.pitch = 180.0 - self.vdf.theta.data
        self.in_bin = [
            (self.pitch >= lo) & (self.pitch <= lo + 15) for lo in range(0, 180, 15)
        ]

    def _expected(self, method):
        g_theta = np.arange(16.0) + 1
        sin_t = np.sin(np.deg2rad(self.vdf.theta.data))
        per_bin = {
            "mean": [np.mean(g_theta[m]) for m in self.in_bin],
            "sum": [32 * np.sum(g_theta[m]) for m in self.in_bin],
            "sum_weighted": [
                np.sum(g_theta[m] * sin_t[m]) / np.sum(sin_t[m]) for m in self.in_bin
            ],
        }[method]
        return (np.arange(32.0) + 1)[:, None] * np.array(per_bin)[None, :]

    def test_get_pitch_angle_dist_angles(self):
        # Bin edges as a list or an array: the default edges give the default
        # bins; a number of bins; both logged with verbose
        default = mms.get_pitch_angle_dist(self.vdf, self.b_xyz, verbose=False)

        for angles, n_pa in [(list(range(0, 181, 15)), 12), (12, 12), (4.0, 4)]:
            with self.assertLogs("pyrfu.mms.get_pitch_angle_dist", "INFO") as logs:
                pad = mms.get_pitch_angle_dist(
                    self.vdf, self.b_xyz, angles=angles, verbose=True
                )

            self.assertIn("User defined", "".join(logs.output))
            self.assertEqual(pad.data.shape, (4, 32, n_pa))
            if n_pa == 12:
                np.testing.assert_allclose(pad.data.data, default.data.data)

        pad = mms.get_pitch_angle_dist(
            self.vdf, self.b_xyz, angles=np.array([0.0, 90.0, 180.0]), verbose=False
        )
        np.testing.assert_allclose(pad.theta.data, [[45.0, 135.0]] * 4)

    def test_get_pitch_angle_dist_values(self):
        for method in ["mean", "sum", "sum_weighted"]:
            pad = mms.get_pitch_angle_dist(
                self.vdf, self.b_xyz, verbose=False, meanorsum=method
            )

            self.assertEqual(pad.data.shape, (4, 32, 12))
            np.testing.assert_allclose(
                pad.data.data, np.broadcast_to(self._expected(method), (4, 32, 12))
            )
            np.testing.assert_allclose(pad.theta.data[0], np.arange(7.5, 180, 15))
            self.assertEqual(pad.attrs["mean_or_sum"], method)

        self.assertNotIn("mean_or_sum", self.vdf.attrs)

    def test_get_pitch_angle_dist_1d_phi(self):
        # 1-D phi gives the same PAD
        vdf = self.vdf.copy()
        vdf["phi"] = xr.DataArray(self.vdf.phi.data[0], dims=["idx1"])
        pad = mms.get_pitch_angle_dist(vdf, self.b_xyz, verbose=False)
        np.testing.assert_allclose(pad.data.data[0], self._expected("mean"))

    def test_get_pitch_angle_dist_one_time(self):
        # A single time keeps the time dimension
        tint = list(pyrf.datetime642iso8601(self.vdf.time.data[[1, 1]]))
        for vdf, tint_ in [(self.vdf.isel(time=[0]), None), (self.vdf, tint)]:
            pad = mms.get_pitch_angle_dist(vdf, self.b_xyz, tint_, verbose=False)
            self.assertEqual(pad.data.shape, (1, 32, 12))
            np.testing.assert_allclose(pad.data.data[0], self._expected("mean"))

    def test_get_pitch_angle_dist_energy_tables(self):
        # Each time step keeps its energy table
        vdf = generate_vdf(64.0, 4, [32, 32, 16], energy01=True, units="s^3/cm^6")
        vdf["phi"], vdf["theta"] = self.vdf.phi, self.vdf.theta
        pad = mms.get_pitch_angle_dist(vdf, self.b_xyz, verbose=False)
        np.testing.assert_array_equal(pad.energy.data, vdf.energy.data)

    def test_get_pitch_angle_dist_tint_attrs(self):
        # With tint, the per-time attributes are those of the times kept, also
        # for get_gyrophase_dist; 32 times and 32 energy channels: the energy
        # tables are kept
        n_t = 32
        vdf = generate_vdf(64.0, n_t, [32, 32, 16], energy01=True, units="s^3/cm^6")
        vdf = vdf.assign(energy=10.0 * 1.25**vdf.energy)
        vdf["phi"], vdf["theta"] = self.vdf.phi[0], self.vdf.theta
        for key in ["energy0", "energy1"]:
            vdf.attrs[key] = 10.0 * 1.25 ** vdf.attrs[key]
        vdf.attrs["delta_energy_minus"] = 0.1 * vdf.energy.data
        vdf.attrs["delta_energy_plus"] = 0.2 * vdf.energy.data
        for key in ["delta_time_minus", "delta_time_plus"]:
            vdf.attrs[key] = np.full(n_t, 0.01)
        b_xyz = pyrf.ts_vec_xyz(vdf.time.data, np.tile([0.0, 0.0, 10.0], (n_t, 1)))
        tint = list(pyrf.datetime642iso8601(vdf.time.data[[3, 10]]))

        for func in [mms.get_pitch_angle_dist, mms.get_gyrophase_dist]:
            with self.subTest(func=func.__name__):
                full = func(vdf, b_xyz)
                result = func(vdf, b_xyz, tint)
                self.assertEqual(len(result.time), 8)

                for key in ["esteptable", "delta_energy_minus", "delta_time_plus"]:
                    np.testing.assert_array_equal(
                        result.attrs[key], np.asarray(vdf.attrs[key])[3:11]
                    )

                for key in ["energy0", "energy1"]:
                    np.testing.assert_array_equal(result.attrs[key], vdf.attrs[key])

                # The energy edges of the widths, as without tint
                edges = sys.modules["pyrfu.mms._internal.vdf_bins"]._energy_edges
                for edge, edge_full in zip(edges(result), edges(full)):
                    np.testing.assert_array_equal(edge, edge_full[3:11])

        pad = mms.get_pitch_angle_dist(vdf, b_xyz, tint)
        np.testing.assert_array_equal(
            mms.vdf_d3v(pad).data.data,
            mms.vdf_d3v(mms.get_pitch_angle_dist(vdf, b_xyz)).data.data[3:11],
        )

        # The attributes of vdf are unchanged
        self.assertEqual(len(vdf.attrs["esteptable"]), n_t)

    def test_get_pitch_angle_dist_invalid(self):
        with self.assertRaises(ValueError):
            mms.get_pitch_angle_dist(self.vdf, self.b_xyz, meanorsum="bazinga")

        with self.assertRaises(ValueError):
            mms.get_pitch_angle_dist(self.vdf, self.b_xyz, angles="bazinga")


class HpcaEnergiesTestCase(unittest.TestCase):
    def test_hpca_energies_output(self):
        result = mms.hpca_energies()
        self.assertIsInstance(result, list)


@ddt
class HpcaPadTestCase(unittest.TestCase):
    N_AZ = 16
    N_PO = 16
    N_EN = 4
    D_T = 0.625

    def _inputs(self, aze_deg, n_spins=2, centred=True, b_dir=None):
        # vdf = 1 at 16 samples per half-spin (start azimuths 0..15), all anodes
        # at 90 deg (equatorial), and aze records at the start or centre of the
        # half-spins (pyrfu.mms.get_data centres the times: 7.5 samples later)
        n_ti = n_spins * self.N_AZ
        t_0 = np.datetime64("2019-09-14T07:54:00", "ns")
        times = t_0 + (np.arange(n_ti) * self.D_T * 1e9).astype("timedelta64[ns]")
        energy = np.arange(1.0, self.N_EN + 1)
        vdf = xr.DataArray(
            np.ones((n_ti, self.N_PO, self.N_EN)),
            coords=[times, np.arange(self.N_PO), energy],
            dims=["time", "rcomp", "ccomp"],
        )
        saz = xr.DataArray(np.arange(n_ti) % self.N_AZ, coords=[times], dims=["time"])

        if centred:
            offset = 7.5 * self.D_T * 1e9
        else:
            offset = 0.0

        t_aze = times[:: self.N_AZ] + np.timedelta64(int(offset), "ns")
        aze = xr.DataArray(
            np.broadcast_to(
                aze_deg[..., None, None], (n_spins, self.N_AZ, self.N_PO, self.N_EN)
            ).copy(),
            coords=[t_aze, np.arange(self.N_AZ), np.arange(self.N_PO), energy],
            dims=["time", "az", "po", "en"],
        )

        # B at 128 Hz, along b_dir(t) (default +x)
        t_b = generate_timeline(
            128.0, int(n_ti * self.D_T * 128) + 256, ref_time="2019-09-14T07:53:59"
        )
        t_s = (t_b - t_0) / np.timedelta64(1, "s")

        if b_dir is not None:
            b_data = b_dir(t_s)
        else:
            b_data = np.tile([1.0, 0.0, 0.0], (len(t_b), 1))

        b_xyz = pyrf.ts_vec_xyz(t_b, b_data)

        return vdf, saz, aze, b_xyz

    def _pad(self, *args, **kwargs):
        return mms.hpca_pad(*args, elevation=np.full(self.N_PO, 90.0), **kwargs)

    @data(True, False)
    def test_hpca_pad_particle_direction_and_pairing(self, centred):
        # Particles along +x (azimuth 360) with B along +x: pitch angle 0;
        # along -x (azimuth 180): 180. The direction alternates with the
        # azimuth step in half-spin 0 and is -x in half-spin 1, so each sample
        # must get the azimuths of its own half-spin and step. (360, not 0: a
        # half-spin with zero azimuths has none, as IDL SPEDAS.)
        aze_deg = np.full((2, self.N_AZ), 180.0)
        aze_deg[0, ::2] = 360.0
        vdf, saz, aze, b_xyz = self._inputs(aze_deg, centred=centred)
        vdf.attrs["UNITS"] = "cm^-6 s^3"
        pad = self._pad(vdf, saz, aze, b_xyz)

        # Units of vdf and pitch angles in deg
        self.assertEqual(pad.attrs["UNITS"], "cm^-6 s^3")
        self.assertEqual(pad.theta.attrs["UNITS"], "deg")

        # hpca_calc_anodes keeps the attributes of vdf and its energies
        vdf.ccomp.attrs["UNITS"] = "eV"
        spec = mms.hpca_calc_anodes(vdf)
        self.assertEqual(spec.attrs["UNITS"], "cm^-6 s^3")
        self.assertEqual(spec.energy.attrs["UNITS"], "eV")

        # Field of view of 0-90 deg: the anodes 2 to 5 (78.75 to 11.25 deg),
        # averaged or summed
        anodes = vdf.copy(data=np.broadcast_to(np.arange(16.0)[:, None], vdf.shape))
        for method, expected in [("mean", 3.5), ("sum", 14.0)]:
            spec = mms.hpca_calc_anodes(anodes, fov=[0.0, 90.0], method=method)
            np.testing.assert_array_equal(spec.data, expected)

        # ValueError for another method
        with self.assertRaisesRegex(ValueError, "method"):
            mms.hpca_calc_anodes(anodes, method="median")

        # An anode without data is left out; NaN without warning where no anode
        # has data
        anodes = anodes.copy(data=anodes.data.copy())
        anodes.data[:, 3] = np.nan
        anodes.data[0, 2:6] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for method, expected in [("mean", 11.0 / 3.0), ("sum", 11.0)]:
                spec = mms.hpca_calc_anodes(anodes, fov=[0.0, 90.0], method=method)
                np.testing.assert_allclose(spec.data[1:], expected)
                self.assertTrue(np.all(np.isnan(spec.data[0])))

        is_par = np.zeros(32, dtype=bool)
        is_par[0:16:2] = True
        np.testing.assert_array_equal(pad.data[is_par, 0], 1.0)
        self.assertTrue(np.all(np.isnan(pad.data[is_par, 1:])))
        np.testing.assert_array_equal(pad.data[~is_par, -1], 1.0)
        self.assertTrue(np.all(np.isnan(pad.data[~is_par, :-1])))

    def test_hpca_pad_as_hpca_skymap(self):
        # One bin with particles (azimuth 63.75 deg, polar angle 56.25 deg,
        # pitch angle 68.5 deg with B along +x): the same pitch angle bin with
        # hpca_pad and with get_pitch_angle_dist of hpca_skymap, the angles of
        # the files being the particle directions in both. Two fans 180 deg
        # apart with the same 8 polar angles (the second in reverse order)
        polar = np.arange(11.25, 180.0, 22.5)
        polar = np.hstack([polar, polar[::-1]])
        vdf, saz, aze, b_xyz = self._inputs(
            30.0 + 11.25 * np.tile(np.arange(self.N_AZ), (2, 1))
        )
        aze.data[:, :, 8:] = (aze.data[:, :, 8:] + 180.0) % 360.0
        vdf.data[...] = 0.0
        vdf.data[3, 2] = 1.0
        vdf.attrs.update({"FIELDNAM": "Hydrogen+ Flux", "UNITS": "1/(cm^2 s sr eV)"})

        pad = mms.hpca_pad(vdf, saz, aze, b_xyz, elevation=polar)
        np.testing.assert_array_equal(np.flatnonzero(pad.data[3] > 0), [4])

        skymap = mms.hpca_skymap(vdf, aze, elevation=polar, to_psd=False)
        pad_skymap = mms.get_pitch_angle_dist(skymap, b_xyz, verbose=False)
        pad_skymap = np.nansum(pad_skymap.data.data[0], axis=0)
        np.testing.assert_array_equal(np.flatnonzero(pad_skymap > 0), [4])

    def test_hpca_pad_b_coverage(self):
        # No pitch angle (NaN) after the end of B, as feeps_pitch_angles;
        # before as with B to the end
        aze_deg = np.full((2, self.N_AZ), 360.0)
        vdf, saz, aze, b_xyz = self._inputs(aze_deg)
        expected = self._pad(vdf, saz, aze, b_xyz)

        end = vdf.time.data[self.N_AZ]
        result = self._pad(vdf, saz, aze, b_xyz[b_xyz.time.data < end])

        np.testing.assert_array_equal(
            result.data[: self.N_AZ - 1], expected.data[: self.N_AZ - 1]
        )
        self.assertTrue(np.all(np.isnan(result.data[self.N_AZ + 1 :])))
        self.assertTrue(np.all(np.isfinite(expected.data[self.N_AZ + 1 :, 0])))

    @data((0.0, 1.0, 0), (180.0, 1.0, -1), (0.0, -1.0, -1))
    @unpack
    def test_hpca_pad_polar_angle(self, polar, b_z, pa_bin):
        # The elevations are the polar angles of the particle velocities, as
        # the azimuths their azimuths: polar 0 with B along +z is pitch angle 0
        def b_dir(t_s):
            return np.stack([0 * t_s, 0 * t_s, b_z + 0 * t_s], axis=1)

        inputs = self._inputs(np.full((2, self.N_AZ), 37.0), b_dir=b_dir)
        pad = mms.hpca_pad(*inputs, elevation=np.full(self.N_PO, polar))

        np.testing.assert_array_equal(pad.data[:, pa_bin], 1.0)

    def test_hpca_pad_b_time(self):
        # B along +x in half-spin 0 and -x in half-spin 1, particles along +x:
        # pitch angle 0 then 180
        def b_dir(t_s):
            sign = np.where(t_s < 16 * self.D_T, 1.0, -1.0)
            return np.stack([sign, np.zeros_like(t_s), np.zeros_like(t_s)], axis=1)

        aze_deg = np.full((2, self.N_AZ), 360.0)
        pad = self._pad(*self._inputs(aze_deg, b_dir=b_dir))

        np.testing.assert_array_equal(pad.data[1:15, 0], 1.0)
        np.testing.assert_array_equal(pad.data[17:31, -1], 1.0)
        self.assertTrue(np.all(np.isnan(pad.data[1:15, -1])))

    def test_hpca_pad_energy_range(self):
        # Both ends of elim are included
        vdf, saz, aze, b_xyz = self._inputs(np.full((2, self.N_AZ), 360.0))
        vdf.data[...] = vdf.ccomp.data  # value = energy
        pad = self._pad(vdf, saz, aze, b_xyz, elim=[2.0, 3.0])

        np.testing.assert_allclose(pad.data[:, 0], 2.5)

    def test_hpca_pad_mismatch(self):
        vdf, saz, aze, b_xyz = self._inputs(np.full((2, self.N_AZ), 360.0))

        # aze shifted by 3 samples: not the start nor the centre of a half-spin
        aze_shifted = aze.assign_coords(
            time=aze.time.data + np.timedelta64(int(3 * self.D_T * 1e9), "ns")
        )
        with self.assertRaises(ValueError):
            self._pad(vdf, saz, aze_shifted, b_xyz)

        # Start azimuths of a half-spin not 0..15: that half-spin is NaN; all
        # of them: ValueError
        saz_bad = saz.copy()
        saz_bad.data[20] = 7
        pad = self._pad(vdf, saz_bad, aze, b_xyz)
        np.testing.assert_array_equal(pad.data[:16, 0], 1.0)
        self.assertTrue(np.all(np.isnan(pad.data[16:])))

        saz_bad.data[4] = 7
        with self.assertRaisesRegex(ValueError, "no half-spin"):
            self._pad(vdf, saz_bad, aze, b_xyz)

        # saz not at the times of vdf
        with self.assertRaisesRegex(ValueError, "same times"):
            self._pad(vdf, saz.isel(time=slice(1, None)), aze, b_xyz)

    @data(True, False)
    def test_hpca_pad_half_spins_by_time(self, centred):
        # Particles along +x with B along +x: pitch angle 0 (bin 0). Each
        # half-spin is matched with its samples by time, as get_hpca_dist:
        # - half-spin 1 without azimuths (zeros): NaN, as IDL SPEDAS;
        # - aze record 1 missing: half-spin 1 NaN, half-spin 2 with its own
        #   record;
        # - a gap in vdf (3 samples of half-spin 1): half-spin 1 NaN
        aze_deg = np.full((3, self.N_AZ), 360.0)
        aze_deg[2] = 180.0  # half-spin 2 particles along -x: bin 11
        vdf, saz, aze, b_xyz = self._inputs(aze_deg, n_spins=3, centred=centred)

        zeros = aze.copy()
        zeros.data[1] = 0.0
        missing = aze.isel(time=[0, 2])
        keep = np.r_[0:20, 23:48]

        for case_aze, case_vdf, case_saz in [
            (zeros, vdf, saz),
            (missing, vdf, saz),
            (aze, vdf.isel(time=keep), saz.isel(time=keep)),
        ]:
            pad = self._pad(case_vdf, case_saz, case_aze, b_xyz)
            n_1 = len(case_vdf) - 32  # samples of half-spin 1 in vdf

            self.assertEqual(len(pad.time), len(case_vdf))
            np.testing.assert_array_equal(pad.data[:16, 0], 1.0)
            self.assertTrue(np.all(np.isnan(pad.data[16 : 16 + n_1])))
            np.testing.assert_array_equal(pad.data[16 + n_1 :, -1], 1.0)
            self.assertTrue(np.all(np.isnan(pad.data[16 + n_1 :, :-1])))

    def test_hpca_pad_elevation_from_file(self):
        # mms?_hpca_centroid_elevation_angle read from the dataset of vdf (by
        # _hpca_elevations, in mms._internal.epd)
        module = importlib.import_module("pyrfu.mms._internal.epd")
        vdf, saz, aze, b_xyz = self._inputs(np.full((2, self.N_AZ), 360.0))
        vdf.attrs["GLOBAL"] = {"Logical_source": "mms1_hpca_brst_l2_ion"}
        elevation = xr.DataArray(np.full((1, self.N_PO), 90.0), dims=["x", "y"])

        with mock.patch.object(
            module, "db_get_variable", return_value=elevation
        ) as read:
            pad = mms.hpca_pad(vdf, saz, aze, b_xyz, source="aws")

        self.assertEqual(
            read.call_args.args[:2],
            ("mms1_hpca_brst_l2_ion", "mms1_hpca_centroid_elevation_angle"),
        )
        self.assertEqual(read.call_args.kwargs["source"], "aws")
        np.testing.assert_array_equal(pad.data[:, 0], 1.0)

        del vdf.attrs["GLOBAL"]
        with self.assertRaises(ValueError):
            mms.hpca_pad(vdf, saz, aze, b_xyz)


@ddt
class GetHpcaDistTestCase(unittest.TestCase):
    # 4 azimuth steps per half-spin, 3 anodes, 2 energies, 1 s samples
    N_AZ = 4
    N_PO = 3
    N_EN = 2
    ELEVATION = np.array([123.75, 101.25, 78.75])

    def _inputs(self, centred=True):
        # 20 samples, half-spins from samples 2, 6, 10, 14 and 18 (incomplete),
        # without azimuths in half-spin 2; value 100 * sample + 10 * anode +
        # energy, azimuth 90 * step + half-spin + 1
        t_0 = np.datetime64("2019-09-14T07:54:00", "ns")
        offset = 0.5 if centred else 0.0  # middle of the accumulations
        t_vdf = t_0 + ((np.arange(20) + offset) * 1e9).astype("timedelta64[ns]")
        sample, anode, energy = np.meshgrid(
            np.arange(20), np.arange(self.N_PO), np.arange(self.N_EN), indexing="ij"
        )
        vdf = xr.DataArray(
            100.0 * sample + 10 * anode + energy,
            coords=[t_vdf, np.arange(self.N_PO), [1.0, 2.0]],
            dims=["time", "rcomp", "ccomp"],
            attrs={"FIELDNAM": "Hydrogen+ Phase Space Density", "UNITS": "cm^-6 s^3"},
        )

        # Half-spin centres (1.5 samples after the first one) or starts
        if centred:
            offset = 1.5
        else:
            offset = 0.0

        t_aze = t_vdf[2::4] + np.timedelta64(int(offset * 1e9), "ns")
        aze_deg = 90.0 * np.arange(self.N_AZ)[None, :] + np.arange(1, 6)[:, None]
        aze_deg[2] = 0.0
        aze = xr.DataArray(
            np.broadcast_to(
                aze_deg[..., None, None], (5, self.N_AZ, self.N_PO, self.N_EN)
            ).copy(),
            coords=[t_aze, np.arange(self.N_AZ), np.arange(self.N_PO), [0, 1]],
            dims=["time", "az", "po", "en"],
        )

        return vdf, aze

    @data(True, False)
    def test_get_hpca_dist_half_spins(self, centred):
        # The data of a half-spin are the samples from its first one; NaN
        # without azimuths or not complete in vdf
        vdf, aze = self._inputs(centred)
        out = mms.get_hpca_dist(vdf, aze, elevation=self.ELEVATION)

        self.assertEqual(out["n_times"], 5)
        np.testing.assert_array_equal(out["time"], aze.time.data)

        for i, i_start in zip([0, 1, 3], [2, 6, 14]):
            np.testing.assert_array_equal(
                out["data"][i], np.transpose(vdf.data[i_start : i_start + 4], [2, 0, 1])
            )
            np.testing.assert_array_equal(
                out["phi"][i, 0, :, 0], 90.0 * np.arange(self.N_AZ) + i + 1
            )

        np.testing.assert_array_equal(out["dphi"][[0, 1, 3]], 90.0)

        for key in ["data", "phi", "dphi"]:
            self.assertEqual(out[key].shape, (5, self.N_EN, self.N_AZ, self.N_PO))
            self.assertTrue(np.all(np.isnan(out[key][[2, 4]])))

    def test_get_hpca_dist_angles(self):
        # Elevations of the anodes, with the dimensions of a distribution
        # (energy, azimuth, elevation)
        vdf, aze = self._inputs()
        out = mms.get_hpca_dist(vdf, aze, elevation=self.ELEVATION)
        dim = (self.N_EN, self.N_AZ, self.N_PO)

        for key in ["theta", "energy", "dtheta", "bins", "denergy"]:
            self.assertEqual(out[key].shape, dim)

        np.testing.assert_array_equal(out["theta"][0, 0], [-33.75, -11.25, 11.25])
        np.testing.assert_array_equal(out["energy"][:, 0, 0], [1.0, 2.0])
        np.testing.assert_array_equal(out["bins"], 1.0)
        self.assertEqual((out["species"], out["charge"]), ("hydrogen+", 1))

        # Units name from the UNITS of vdf, as IDL SPEDAS
        self.assertEqual(out["units_name"], "df_cm")
        vdf.attrs["UNITS"] = "1/(cm^2 s sr eV)"
        out = mms.get_hpca_dist(vdf, aze, elevation=self.ELEVATION)
        self.assertEqual(out["units_name"], "flux")

    def test_get_hpca_dist_elevation_from_file(self):
        module = importlib.import_module("pyrfu.mms.get_hpca_dist")
        vdf, aze = self._inputs()

        with mock.patch.object(
            module, "_hpca_elevations", return_value=self.ELEVATION
        ) as read:
            out = mms.get_hpca_dist(vdf, aze, source="aws")

        self.assertIs(read.call_args.args[0], vdf)
        self.assertEqual(read.call_args.args[1:], ("aws", None))
        np.testing.assert_array_equal(out["theta"][0, 0], [-33.75, -11.25, 11.25])

    def test_get_hpca_dist_errors(self):
        vdf, aze = self._inputs()

        # Not monotonic
        aze_bad = aze.assign_coords(time=aze.time.data[[1, 0, 2, 3, 4]])
        with self.assertRaisesRegex(ValueError, "non-monotonic"):
            mms.get_hpca_dist(vdf, aze_bad, elevation=self.ELEVATION)

        # Without azimuths
        with self.assertRaisesRegex(ValueError, "no complete half-spin"):
            mms.get_hpca_dist(vdf, aze * 0, elevation=self.ELEVATION)

        # Times out of vdf
        aze_bad = aze.assign_coords(time=aze.time.data + np.timedelta64(100, "s"))
        with self.assertRaisesRegex(ValueError, "no complete half-spin"):
            mms.get_hpca_dist(vdf, aze_bad, elevation=self.ELEVATION)


class HpcaSkymapTestCase(unittest.TestCase):
    # 4 azimuths per half-spin, 4 anodes (two sides 180 degrees apart, two
    # polar angles each), 2 energies, 1 s samples
    ELEVATION = np.array([45.0, 135.0, 135.0, 45.0])

    def _inputs(self, fieldnam="Helium++ Flux"):
        # 10 samples, half-spins from samples 0, 4 and 8 (incomplete); value
        # 100 * sample + 10 * anode + energy; azimuths of the particles
        # 45 * step + 2 * half-spin (side A, anodes 0 and 1) and 180 more
        # (side B), drifting by 2 degrees over the energies
        t_vdf = np.datetime64("2019-09-14T07:54:00", "ns")
        t_vdf += ((np.arange(10) + 0.5) * 1e9).astype("timedelta64[ns]")
        sample, anode, energy = np.meshgrid(
            np.arange(10), np.arange(4), np.arange(2), indexing="ij"
        )
        vdf = xr.DataArray(
            100.0 * sample + 10 * anode + energy,
            coords=[t_vdf, np.arange(4), [1.0, 2.0]],
            dims=["time", "rcomp", "ccomp"],
            attrs={"FIELDNAM": fieldnam, "UNITS": "1/(cm^2 s sr eV)"},
        )

        t_aze = t_vdf[0::4] + np.timedelta64(1500, "ms")
        phi = 45.0 * np.arange(4)[None, :] + 2.0 * np.arange(3)[:, None]
        phi = phi[:, :, None, None] + np.array([0.0, 0.0, 180.0, 180.0])[:, None]
        phi = (phi + np.array([0.0, 2.0]) - 1.0) % 360.0
        aze = xr.DataArray(
            phi,
            coords=[t_aze, np.arange(4), np.arange(4), [0, 1]],
            dims=["time", "az", "po", "en"],
            attrs={"COORDINATE_SYSTEM": "DBCS"},
        )

        return vdf, aze

    def test_hpca_skymap_units(self):
        # A flux per unit E/q (divided by the charge): a phase-space density
        # (the "cm^-6 s^3" of the files) or no UNITS raise ValueError
        vdf, aze = self._inputs()

        for units in ["cm^-6 s^3", None]:
            vdf.attrs["UNITS"] = units

            with self.assertRaisesRegex(ValueError, "differential particle flux"):
                mms.hpca_skymap(vdf, aze, elevation=self.ELEVATION, to_psd=False)

    def test_hpca_skymap_bins(self):
        # Look directions (opposite to the particles), 8 azimuths and 2 polar
        # angles; kinetic energies and fluxes per unit kinetic energy (q = 2)
        vdf, aze = self._inputs()
        out = mms.hpca_skymap(vdf, aze, elevation=self.ELEVATION, to_psd=False)

        self.assertEqual(out.data.shape, (3, 2, 8, 2))
        self.assertEqual((out.attrs["species"], out.attrs["charge"]), ("helium++", 2))
        self.assertEqual(out.data.attrs["UNITS"], "1/(cm^2 s sr eV)")
        self.assertEqual(out.data.attrs["COORDINATE_SYSTEM"], "DBCS")
        np.testing.assert_array_equal(out.energy.data, [[2.0, 4.0]] * 3)
        np.testing.assert_array_equal(out.theta.data, [45.0, 135.0])

        for i in range(2):
            # Side B looks at 45 * step + 2 i, side A at 180 more (the
            # circular mean over the energies)
            np.testing.assert_allclose(
                out.phi.data[i], np.arange(8) * 45.0 + 2.0 * i, atol=1e-12
            )
            # Look phi 45 * step (side B, anodes 2 and 3), theta 45 (particle
            # polar angle 135: anode 2)
            for step in range(4):
                np.testing.assert_array_equal(
                    out.data.data[i, :, step, 0],
                    (100.0 * (4 * i + step) + 20.0 + np.arange(2)) / 2.0,
                )
                np.testing.assert_array_equal(
                    out.data.data[i, :, step + 4, 1],
                    (100.0 * (4 * i + step) + 0.0 + np.arange(2)) / 2.0,
                )

        self.assertTrue(np.all(np.isnan(out.data.data[2])))
        np.testing.assert_allclose(out.attrs["delta_phi_minus"][:2], 22.5)
        np.testing.assert_array_equal(out.attrs["delta_theta_plus"], 11.25)

    def test_hpca_skymap_global_attrs(self):
        # The global attributes of the file are kept, under the species,
        # charge and angular widths of the skymap
        vdf, aze = self._inputs()
        vdf.attrs["GLOBAL"] = {"Mission_group": "MMS", "species": "file"}
        out = mms.hpca_skymap(vdf, aze, elevation=self.ELEVATION, to_psd=False)

        self.assertEqual(out.attrs["Mission_group"], "MMS")
        self.assertEqual(out.attrs["species"], "helium++")
        self.assertIn("delta_phi_minus", out.attrs)
        self.assertNotIn("GLOBAL", out.data.attrs)

    def test_hpca_skymap_velocities(self):
        # Particles of anode 0, side A, step 0 at half-spin 0 move along
        # (phi 0, polar angle 45): positive vx and vz, vy 0
        vdf, aze = self._inputs("Oxygen+ Flux")
        vdf.data[:] = 0.0
        vdf.data[0, 0, :] = 1.0
        aze.data[0, 0, [0, 1]] = 0.0
        aze.data[0, 0, [2, 3]] = 180.0
        out = mms.hpca_skymap(vdf, aze, elevation=self.ELEVATION)

        self.assertEqual(out.data.attrs["UNITS"], "s^3/cm^6")
        self.assertEqual(out.attrs["species"], "oxygen+")
        flux = [np.nansum(mms.vdf_partial_density(out, c).data.data[0]) for c in "xyz"]
        self.assertGreater(flux[0], 0.0)
        self.assertAlmostEqual(flux[1] / flux[0], 0.0, places=6)
        self.assertAlmostEqual(flux[2] / flux[0], 1.0, places=6)

        # The phase-space densities of the fluxes, with the oxygen mass
        flux_sky = mms.hpca_skymap(vdf, aze, elevation=self.ELEVATION, to_psd=False)
        np.testing.assert_allclose(
            out.data.data,
            mms.vdf_convert(flux_sky, "s^3/cm^6").data.data,
            rtol=1e-12,
        )

    def test_hpca_skymap_sides(self):
        # The two sides must have the same polar angles
        vdf, aze = self._inputs()

        with self.assertRaisesRegex(ValueError, "different anode elevations"):
            mms.hpca_skymap(vdf, aze, elevation=[45.0, 135.0, 135.0, 90.0])


@ddt
class MakeModelKappaTestCase(unittest.TestCase):
    @staticmethod
    def _moments(vdf, n_s, v_kms, t_ev):
        # Constant moments on the times of vdf
        time = vdf.time.data
        n_t = len(time)
        return (
            pyrf.ts_scalar(time, np.full(n_t, n_s)),
            pyrf.ts_vec_xyz(time, np.tile(np.asarray(v_kms, dtype=float), (n_t, 1))),
            pyrf.ts_scalar(time, np.full(n_t, t_ev)),
        )

    @data(("bazinga", 7.0), ("ions", 1.5), ("ions", 1.0))
    @unpack
    def test_make_model_kappa_input(self, species, kappa):
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 500.0, [0.0] * 3)
        vdf.attrs["species"] = species

        with self.assertRaises(ValueError):
            mms.make_model_kappa(vdf, *self._moments(vdf, 1.0, [0.0] * 3, 500.0), kappa)

    @data(5.0, 20.0)
    def test_make_model_kappa_moments(self, kappa):
        # psd_moments of the model gives back n, V and T
        v_kms = [100.0, -50.0, 200.0]
        vdf, sc_pot = PsdMomentsTestCase._drifting_maxwellian(1.0, 500.0, [0.0] * 3)
        moments = self._moments(vdf, 2.0, v_kms, 500.0)
        model = mms.make_model_kappa(vdf, *moments, kappa)
        self.assertEqual(model.data.attrs["UNITS"], "s^3/m^6")

        n, v, _, _, t, _ = mms.psd_moments(model, sc_pot)
        np.testing.assert_allclose(n.data, 2.0, rtol=0.01)
        np.testing.assert_allclose(v.data, moments[1].data, atol=2.0)
        np.testing.assert_allclose(
            np.trace(t.data, axis1=1, axis2=2) / 3, 500.0, rtol=0.01
        )

    def test_make_model_charge_mass(self):
        # He++ (charge 2, the alpha mass): the speeds of the energies E + 2 V,
        # so that the models with a potential V are those without it on the
        # energies raised by 2 V, and psd_moments, with the same mass, gives
        # back the density and temperature
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 500.0, [0.0] * 3)
        vdf.attrs.update(species="helium++", charge=2)
        time = vdf.time.data
        n_t = len(time)
        n_s, v_xyz, t_s = self._moments(vdf, 2.0, [100.0, 0.0, 0.0], 500.0)
        sc_pot = pyrf.ts_scalar(time, np.full(n_t, 5.0))
        zero = pyrf.ts_scalar(time, np.zeros(n_t))
        shifted = vdf.copy(deep=True)
        shifted["energy"].data[:] += 10.0

        # To 1e-8: the models are in the convention of the input, whose
        # relativistic factor (1 + 1e-8 here) is at the energies of its table
        model = mms.make_model_kappa(vdf, n_s, v_xyz, t_s, 7.0, sc_pot=sc_pot)
        expected = mms.make_model_kappa(shifted, n_s, v_xyz, t_s, 7.0)
        np.testing.assert_allclose(model.data.data, expected.data.data, rtol=1e-7)

        b_xyz = pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 10.0], (n_t, 1)))
        t_xyz = pyrf.ts_tensor_xyz(time, np.tile(np.eye(3) * 500.0, (n_t, 1, 1)))
        model = mms.make_model_vdf(vdf, b_xyz, sc_pot, n_s, v_xyz, t_xyz)
        expected = mms.make_model_vdf(shifted, b_xyz, zero, n_s, v_xyz, t_xyz)
        np.testing.assert_allclose(model.data.data, expected.data.data, rtol=1e-7)

        model = mms.make_model_kappa(vdf, n_s, v_xyz, t_s, 20.0)
        n, _, _, _, t, _ = mms.psd_moments(model, zero)
        np.testing.assert_allclose(n.data, 2.0, rtol=0.01)
        np.testing.assert_allclose(
            np.trace(t.data, axis1=1, axis2=2) / 3, 500.0, rtol=0.01
        )

    def test_make_model_kappa_maxwellian_limit(self):
        # As kappa -> infinity, the model tends to the Maxwellian of
        # make_model_vdf, as 1 / kappa (2e-4 at kappa = 1e4)
        v_kms = [100.0, -50.0, 200.0]
        vdf, sc_pot = PsdMomentsTestCase._drifting_maxwellian(1.0, 500.0, [0.0] * 3)
        n_s, v_xyz, t_s = self._moments(vdf, 2.0, v_kms, 500.0)
        time = vdf.time.data
        b_xyz = pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 10.0], (len(time), 1)))
        t_xyz = pyrf.ts_tensor_xyz(time, np.tile(np.eye(3) * 500.0, (len(time), 1, 1)))
        maxwellian = mms.make_model_vdf(
            vdf, b_xyz, sc_pot, n_s, v_xyz, t_xyz, isotropic=True
        )
        f_max = maxwellian.data.data * 1e-18  # s^3/km^6 -> s^3/m^6

        model = mms.make_model_kappa(vdf, n_s, v_xyz, t_s, kappa=1e4)
        error = np.nanmax(np.abs(model.data.data - f_max)) / np.nanmax(f_max)
        self.assertLess(error, 1e-3)

    def test_make_model_kappa_phi_per_time(self):
        # Each time uses its own azimuths (FPI burst)
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 500.0, [0.0] * 3)
        vdf.phi.data[1] += 5.0
        moments = self._moments(vdf, 2.0, [300.0, 0.0, 0.0], 500.0)
        model = mms.make_model_kappa(vdf, *moments)

        swapped = vdf.isel(time=[1, 0]).assign_coords(time=vdf.time.data)
        model_swapped = mms.make_model_kappa(swapped, *moments)
        np.testing.assert_allclose(model.data.data[1], model_swapped.data.data[0])
        change = np.abs(model.data.data[0] - model.data.data[1])
        self.assertGreater(np.max(change) / np.max(model.data.data[0]), 0.01)

    @data(("electrons", 1.0), ("ions", -1.0))
    @unpack
    def test_make_model_kappa_sc_pot(self, species, sign):
        # The energies are corrected as in make_model_vdf (electrons lose,
        # ions gain e V); the electron channels below the potential are NaN
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 50.0, [0.0] * 3)
        vdf.attrs["species"] = species
        time = vdf.time.data
        sc_pot = pyrf.ts_scalar(time, np.full(len(time), 20.0))
        moments = self._moments(vdf, 2.0, [0.0] * 3, 50.0)
        model = mms.make_model_kappa(vdf, *moments, sc_pot=sc_pot)

        shifted = vdf.copy(deep=True)
        shifted.energy.data[:] = vdf.energy.data - sign * 20.0
        valid = shifted.energy.data[0] >= 0
        shifted.energy.data[:] = np.clip(shifted.energy.data, 0.0, None)
        expected = mms.make_model_kappa(shifted, *moments)

        # On the corrected grid (energies E + q V), the model of those energies
        np.testing.assert_array_equal(model.energy.data, shifted.energy.data)
        np.testing.assert_allclose(
            model.data.data[:, valid], expected.data.data[:, valid], rtol=1e-12
        )
        self.assertTrue(np.all(np.isnan(model.data.data[:, ~valid])))
        self.assertEqual(np.any(~valid), sign > 0)


class Mms4DisplacementTestCase(unittest.TestCase):
    # Tetrahedron (km) and B along z: R_par is the z separation
    offsets = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 2.0], [3.0, 8.0, -4.0], [-5.0, 6.0, 7.0]]
    )

    def _constant(self, time, value):
        return pyrf.ts_vec_xyz(time, np.tile(value, (len(time), 1)))

    def test_mms4_displacement_values(self):
        time = generate_timeline(16.0, 32)
        b_mms = [self._constant(time, [0.0, 0.0, 20.0]) for _ in range(4)]
        r_mms = [self._constant(time, o) for o in self.offsets]

        r_par, r_perp, theta_br = mms.mms4_displacement(b_mms, r_mms)

        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        r_ij = np.array([self.offsets[i] - self.offsets[j] for i, j in pairs])
        np.testing.assert_allclose(r_par.data[0], r_ij[:, 2])
        np.testing.assert_allclose(r_perp.data[0], np.hypot(r_ij[:, 0], r_ij[:, 1]))
        np.testing.assert_allclose(
            theta_br.data[0],
            np.rad2deg(np.arccos(r_ij[:, 2] / np.linalg.norm(r_ij, axis=1))),
        )
        self.assertListEqual(
            list(r_par.pair.data), ["12", "13", "14", "23", "24", "34"]
        )
        np.testing.assert_array_equal(r_par.time.data, time)
        self.assertEqual(r_par.attrs["UNITS"], "km")
        self.assertEqual(theta_br.attrs["UNITS"], "deg")

    def test_mms4_displacement_pair_average_field(self):
        # MMS1 B along z and MMS2 B along x: pair 12 uses B along (1, 0, 1)
        time = generate_timeline(16.0, 32)
        b_mms = [self._constant(time, [0.0, 0.0, 20.0]) for _ in range(4)]
        b_mms[1] = self._constant(time, [20.0, 0.0, 0.0])
        r_mms = [self._constant(time, o) for o in self.offsets]

        r_par, r_perp, _ = mms.mms4_displacement(b_mms, r_mms)

        r_12 = self.offsets[0] - self.offsets[1]
        b_hat = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
        np.testing.assert_allclose(r_par.data[:, 0], r_12 @ b_hat)
        np.testing.assert_allclose(
            r_perp.data[:, 0], np.linalg.norm(r_12 - (r_12 @ b_hat) * b_hat)
        )

    def test_mms4_displacement_frames(self):
        # Positions and fields of the spacecraft in one coordinate system:
        # one position in GSM refused (as fk_power_spectrum_4sc)
        time = generate_timeline(16.0, 32)
        b_mms = [self._constant(time, [0.0, 0.0, 20.0]) for _ in range(4)]
        r_mms = [self._constant(time, o) for o in self.offsets]
        for r_xyz in r_mms[:3]:
            r_xyz.attrs["COORDINATE_SYSTEM"] = "GSE"
        r_mms[3].attrs["COORDINATE_SYSTEM"] = "GSM"
        tint = [str(time[0]), str(time[-1])]

        with self.assertRaisesRegex(ValueError, r"r_mms\[3\] \(GSM\)"):
            mms.mms4_displacement(b_mms, r_mms)

        with self.assertRaisesRegex(ValueError, r"r\[3\] \(GSM\)"):
            mms.fk_power_spectrum_4sc(b_mms, r_mms, b_mms, tint)

        e_mms = [b_xyz.assign_attrs(COORDINATE_SYSTEM="GSE") for b_xyz in b_mms]
        e_mms[1] = e_mms[1].assign_attrs(COORDINATE_SYSTEM="GSM")
        with self.assertRaisesRegex(ValueError, r"e\[1\] \(GSM\)"):
            mms.fk_power_spectrum_4sc(e_mms, [r_mms[0]] * 4, b_mms, tint)

    def test_mms4_displacement_units(self):
        # The separations in the units of the positions (they were labelled
        # km); positions or fields of the spacecraft in different units
        # refused (as fk_power_spectrum_4sc)
        time = generate_timeline(16.0, 32)
        b_mms = [self._constant(time, [0.0, 0.0, 20.0]) for _ in range(4)]
        r_m = [self._constant(time, 1e3 * np.asarray(o)) for o in self.offsets]

        for r_xyz in r_m:
            r_xyz.attrs["UNITS"] = "m"

        r_par, r_perp, _ = mms.mms4_displacement(b_mms, r_m)
        self.assertEqual(r_par.attrs["UNITS"], "m")
        self.assertEqual(r_perp.attrs["UNITS"], "m")

        r_mixed = [*r_m[:3], r_m[3].assign_attrs(UNITS="km")]
        tint = [str(time[0]), str(time[-1])]

        with self.assertRaisesRegex(ValueError, "different UNITS"):
            mms.mms4_displacement(b_mms, r_mixed)

        with self.assertRaisesRegex(ValueError, "different UNITS"):
            mms.fk_power_spectrum_4sc(b_mms, r_mixed, b_mms, tint)

        e_mms = [b_xyz.assign_attrs(UNITS="mV/m") for b_xyz in b_mms]
        e_mms[1] = e_mms[1].assign_attrs(UNITS="V/m")

        with self.assertRaisesRegex(ValueError, "different UNITS"):
            mms.fk_power_spectrum_4sc(e_mms, [r_mixed[3]] * 4, b_mms, tint)

        b_pt = [*b_mms[:3], b_mms[3].assign_attrs(UNITS="pT")]

        with self.assertRaisesRegex(ValueError, "different UNITS"):
            mms.mms4_displacement(b_pt, r_m)

    def test_mms4_displacement_resamples_to_mms1_field(self):
        # Positions at 1 Hz drifting along z at 2 km/s, B at 16 Hz: R is
        # interpolated to the B times of MMS1
        time_r = generate_timeline(1.0, 10)
        time_b = generate_timeline(16.0, 64)
        t_r = (time_r - time_r[0]).astype(np.int64) * 1e-9
        r_mms = [
            pyrf.ts_vec_xyz(time_r, o + np.outer(t_r * (k + 1), [0.0, 0.0, 2.0]))
            for k, o in enumerate(self.offsets)
        ]
        b_mms = [self._constant(time_b, [0.0, 0.0, 20.0]) for _ in range(4)]

        r_par, _, _ = mms.mms4_displacement(b_mms, r_mms)

        t_b = (time_b - time_r[0]).astype(np.int64) * 1e-9
        expected_12 = self.offsets[0, 2] - self.offsets[1, 2] + 2.0 * t_b * (1 - 2)
        np.testing.assert_allclose(r_par.data[:, 0], expected_12, atol=1e-9)
        np.testing.assert_array_equal(r_par.time.data, time_b)

    def test_mms4_displacement_input(self):
        time = generate_timeline(16.0, 32)
        b_mms = [self._constant(time, [0.0, 0.0, 20.0]) for _ in range(3)]
        r_mms = [self._constant(time, o) for o in self.offsets[:3]]
        with self.assertRaises(ValueError):
            mms.mms4_displacement(b_mms, r_mms)


@ddt
class PadPalimTestCase(unittest.TestCase):
    def test_pad_palim(self):
        data = np.random.random((3, 2, 12))
        data[0, 0, 5] = np.nan
        pad = _pad_case(data)

        # Range: strictly inside
        result = mms.pad_palim(pad, [30.0, 90.0])
        np.testing.assert_array_equal(result.theta.data[0], [37.5, 52.5, 67.5, 82.5])
        np.testing.assert_array_equal(result.data.data, data[..., 2:6])
        np.testing.assert_array_equal(result.attrs["delta_pitchangle_minus"], 7.5)

        # 90: 82.5 and 97.5 are equally close, averaged (NaN-mean)
        result = mms.pad_palim(pad, 90.0)
        self.assertEqual(result.data.shape, (3, 2, 1))
        np.testing.assert_array_equal(result.theta.data, 90.0)
        expected = np.nanmean(data[..., 5:7], axis=2)
        np.testing.assert_allclose(result.data.data[..., 0], expected)
        self.assertEqual(result.attrs["delta_pitchangle_minus"][0], 15.0)
        self.assertEqual(result.attrs["delta_pitchangle_plus"][0], 15.0)

        # Without averaging (irfu-matlab "noav"), and the closest bin
        result = mms.pad_palim(pad, 90.0, average=False)
        np.testing.assert_array_equal(result.theta.data[0], [82.5, 97.5])
        result = mms.pad_palim(pad, 50.0)
        np.testing.assert_array_equal(result.theta.data, 52.5)
        np.testing.assert_array_equal(result.data.data[..., 0], data[..., 3])

        with self.assertRaises(ValueError):
            mms.pad_palim(pad, [10.0, 20.0, 30.0])

        vdf = generate_vdf(64.0, 4, (32, 32, 16), False, "ions", "s^3/cm^6")

        with self.assertRaises(ValueError):
            mms.pad_palim(vdf, 90.0)


def _edi_amb(n_records=4, energy=(500.0, 250.0), delta=True):
    # EDI burst amb-pm2 Dataset as get_data gives it: the fluxes of the four
    # channels at 0 and 180 degrees (10 * channel, + 1 at 180 degrees), their
    # errors (a tenth) and the energy of the GDUs on its own time base
    time = np.datetime64("2017-01-01T01:51:40", "ns") + np.arange(
        n_records
    ) * np.timedelta64(250, "ms")
    out = {}
    for channel in range(1, 5):
        for angle, offset in [(0, 0.0), (180, 1.0)]:
            values = np.full(n_records, 10.0 * channel + offset)
            name = f"flux{channel:d}_{angle:d}"
            out[name] = pyrf.ts_scalar(time, values, attrs={"UNITS": "cm^-2 s^-1"})
            if delta:
                out[f"{name}_delta"] = pyrf.ts_scalar(time, values / 10.0)
    time_tag = time[0] + np.array([-1, 375], dtype="timedelta64[ms]")
    for gdu in [1, 2]:
        energy_ts = pyrf.ts_scalar(time_tag, np.asarray(energy))
        out[f"energy_gdu{gdu:d}"] = energy_ts.rename({"time": "time_timetag"})
    return xr.Dataset(out)


class EdiAmbPadTestCase(unittest.TestCase):
    def test_edi_amb_pad(self):
        # The 8 pitch-angle bins of irfu-matlab Flux-amb-pm2: channels 1 to 4
        # at 0 to 45 degrees, 4 to 1 at 135 to 180 degrees; the energy of the
        # GDU at its last record before each time
        pad = mms.edi_amb_pad(_edi_amb())

        self.assertTupleEqual(pad.data.shape, (4, 1, 8))
        np.testing.assert_array_equal(
            pad.data.data[0, 0], [10, 20, 30, 40, 41, 31, 21, 11]
        )
        np.testing.assert_allclose(
            pad.theta.data[0],
            np.array([0.5, 1.5, 2.5, 3.5, 12.5, 13.5, 14.5, 15.5]) * 11.25,
        )
        np.testing.assert_array_equal(pad.energy.data[:, 0], [500, 500, 250, 250])
        np.testing.assert_array_equal(
            pad.attrs["delta_energy_minus"][:, 0], [25, 25, 12.5, 12.5]
        )
        np.testing.assert_array_equal(pad.attrs["delta_pitchangle_plus"], 5.625)
        self.assertEqual(pad.data.attrs["UNITS"], "cm^-2 s^-1")
        self.assertEqual(pad.attrs["species"], "electrons")

        # The errors (irfu-matlab Flux-err-amb-pm2), and pad_palim on the result
        pad_err = mms.edi_amb_pad(_edi_amb(), error=True)
        np.testing.assert_allclose(pad_err.data.data, pad.data.data / 10.0)
        np.testing.assert_array_equal(
            mms.pad_palim(pad, [0.0, 50.0]).data.data[0, 0], [10, 20, 30, 40]
        )

    def test_edi_amb_pad_no_units(self):
        # Fluxes without UNITS: no UNITS (not None)
        amb = _edi_amb()

        for name in amb.data_vars:
            amb[name].attrs.pop("UNITS", None)

        self.assertNotIn("UNITS", mms.edi_amb_pad(amb).data.attrs)

    def test_edi_amb_pad_missing(self):
        # Without the four channels, their errors or the energy: ValueError
        amb = _edi_amb()
        for name in ["flux4_180", "energy_gdu1"]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name):
                    mms.edi_amb_pad(amb.drop_vars(name))

        with self.assertRaisesRegex(ValueError, "flux1_0_delta"):
            mms.edi_amb_pad(_edi_amb(delta=False), error=True)


@ddt
class PadDiffusionTestCase(unittest.TestCase):
    def test_pad_diffusion_legendre(self):
        # f = cos(a), constant D: df/dt = -2 D cos(a), and with the central
        # differences on a grid of step h: -2 D cos(a) sin(h)/h sin(2h)/(2h)
        alpha = np.deg2rad(7.5 + 15.0 * np.arange(12))
        pad = _pad_case(np.tile(np.cos(alpha), (2, 3, 1)))
        result = mms.pad_diffusion(pad, 0.1)
        self.assertEqual(result.data.attrs["UNITS"], "(s^3/cm^6)/s")

        step = np.deg2rad(15.0)
        factor = np.sin(step) / step * np.sin(2 * step) / (2 * step)
        expected = -0.2 * np.cos(alpha[2:-2]) * factor
        np.testing.assert_allclose(
            result.data.data[..., 2:-2], np.broadcast_to(expected, (2, 3, 8))
        )

        # f = P2(cos(a)) on a fine grid: -6 D f
        pitch = 0.25 + 0.5 * np.arange(360)
        p_2 = (3 * np.cos(np.deg2rad(pitch)) ** 2 - 1) / 2
        pad = _pad_case(np.tile(p_2, (2, 3, 1)), pitch=pitch)
        result = mms.pad_diffusion(pad, 0.1).data.data[..., 10:-10]
        np.testing.assert_allclose(
            result, np.broadcast_to(-0.6 * p_2[10:-10], result.shape), atol=2e-4
        )

    def test_pad_diffusion_coefficient(self):
        # D (energy, pitch angle), linear in D, irfu-matlab edges
        alpha = np.deg2rad(7.5 + 15.0 * np.arange(12))
        pad = _pad_case(np.tile(np.cos(alpha), (2, 3, 1)))
        d_aa = np.array([0.1, 0.2, 0.3])[:, None] * np.ones(12)
        result = mms.pad_diffusion(pad, d_aa).data.data
        np.testing.assert_allclose(
            result[:, 2], 3 * mms.pad_diffusion(pad, 0.1).data.data[:, 0]
        )

        f_0, f_1 = np.cos(alpha[:2])
        flux_0 = 0.1 * np.sin(alpha[0]) * (f_1 - f_0) / (alpha[1] - alpha[0])
        flux_1 = (
            0.1
            * np.sin(alpha[1])
            * (np.cos(alpha[2]) - f_0)
            / (2 * (alpha[1] - alpha[0]))
        )
        expected = (flux_1 - flux_0) / (alpha[1] - alpha[0]) / np.sin(alpha[0])
        np.testing.assert_allclose(result[:, 0, 0], expected)

        vdf = generate_vdf(64.0, 4, (32, 32, 16), False, "ions", "s^3/cm^6")

        with self.assertRaises(ValueError):
            mms.pad_diffusion(vdf, 0.1)


class ProbeFieldsTestCase(unittest.TestCase):
    # Probes 1-4 60 m from the centre along +x, -x, +y, -y, probes 5 and 6
    # 14.6 m along +z and -z (the frame of the probes)
    R_PROBES = np.array(
        [[60, 0, 0], [-60, 0, 0], [0, 60, 0], [0, -60, 0], [0, 0, 14.6], [0, 0, -14.6]]
    )

    @staticmethod
    def _v6(time, pot):
        return xr.DataArray(pot, coords=[time, np.arange(1, 7)], dims=["time", "probe"])

    def test_probe_fields_uniform_field(self):
        # In a uniform field E (V/m) with the spacecraft at -10 V, each field
        # Eij is the component of E along the direction from probe i to j
        rng = np.random.default_rng(0)
        e_xyz = rng.normal(size=(50, 3)) * 1e-3
        pot = -10.0 - e_xyz @ self.R_PROBES.T
        out = mms.probe_fields(
            self._v6(generate_timeline(8192.0, 50), pot), timing=None
        )

        np.testing.assert_allclose(out.v.data, pot)
        np.testing.assert_allclose(out.v_sc.data, -10.0)

        def along(i, j):
            unit = self.R_PROBES[j - 1] - self.R_PROBES[i - 1]
            return e_xyz @ (unit / np.linalg.norm(unit)) * 1e3

        expected = {
            "e_probe": [along(1, 2)] * 2 + [along(3, 4)] * 2 + [along(5, 6)] * 2,
            "e_diag": [along(1, 3), along(1, 4), along(2, 3), along(2, 4)],
            "e_pair": [along(1, 2), along(3, 4), along(5, 6)],
        }

        for name, columns in expected.items():
            np.testing.assert_allclose(out[name].data, np.transpose(columns))

        self.assertEqual(out.e_probe.attrs["UNITS"], "mV/m")
        self.assertEqual((out.l_spin, out.l_axial), (120.0, 29.2))
        self.assertAlmostEqual(out.d_diag, 60.0 * np.sqrt(2))

    def test_probe_fields_units(self):
        # The probe potentials are assumed in V: others warn
        pot = np.random.default_rng(1).normal(size=(20, 6))
        v6 = self._v6(generate_timeline(8192.0, 20), pot)
        v6.attrs["UNITS"] = "mV"

        with self.assertWarnsRegex(UserWarning, "v6 is assumed in V"):
            mms.probe_fields(v6, timing=None)

    def test_probe_fields_boom_shortening(self):
        # Effective lengths 96 m and 14.5 m (Pedersen et al. 1998)
        pot = np.random.default_rng(1).normal(size=(20, 6))
        v6 = self._v6(generate_timeline(8192.0, 20), pot)
        out = mms.probe_fields(v6, timing=None, boom_shortening=True)

        self.assertEqual((out.l_spin, out.l_axial), (96.0, 14.5))
        np.testing.assert_allclose(
            out.e_pair.sel(boom="12").data, (pot[:, 0] - pot[:, 1]) / 96.0 * 1e3
        )

    def test_probe_fields_timing(self):
        # Potentials sampled with the channel delays of the burst mode: the
        # DFT shift gives them at the times of V1 (exact for periodic
        # band-limited signals), the interpolation is that of
        # correct_edp_probe_timing
        n_t = 256
        f_s = 8192.0
        t_s = np.arange(n_t) / f_s

        def true(t_k):
            # Potential of probe k at the times t_k: periodic on the window
            freqs = np.array([3, 17, 40, 90]) * f_s / n_t
            phases = np.arange(6)[:, None] * 0.7
            return np.sum(
                np.cos(2 * np.pi * freqs[None, :, None] * t_k + phases[:, :, None]),
                axis=1,
            )

        def at(delay_us):
            return true(t_s + delay_us * 1e-6)

        p_0 = at(0.0)
        p_3 = at(7.629)
        p_5 = at(15.259)
        p_12 = at(26.703)
        p_34 = at(30.518)
        p_56 = at(34.332)
        sampled = np.column_stack(
            [
                p_0[0],
                p_0[0] - (p_12[0] - p_12[1]),
                p_3[2],
                p_3[2] - (p_34[2] - p_34[3]),
                p_5[4],
                p_5[4] - (p_56[4] - p_56[5]),
            ]
        )
        v6 = self._v6(generate_timeline(f_s, n_t), sampled)

        # To the rounding of the time tags to the ns (at 8192 Hz)
        out = mms.probe_fields(v6)
        np.testing.assert_allclose(out.v.data, p_0.T, atol=1e-7)
        self.assertEqual(out.timing, "dft")

        out = mms.probe_fields(v6, timing="resample")
        np.testing.assert_array_equal(out.v.data, mms.correct_edp_probe_timing(v6).data)

    def test_probe_fields_errors(self):
        v6 = self._v6(generate_timeline(8192.0, 20), np.zeros((20, 6)))

        with self.assertRaises(TypeError):
            mms.probe_fields(v6.data)

        with self.assertRaisesRegex(ValueError, "six probes"):
            mms.probe_fields(v6[:, :4])

        with self.assertRaisesRegex(ValueError, "timing must be"):
            mms.probe_fields(v6, timing="linear")

        v6.data[3, 2] = np.nan

        with self.assertRaisesRegex(ValueError, "NaN"):
            mms.probe_fields(v6)


class ProbeAlignTimesTestCase(unittest.TestCase):
    def test_probe_align_times_values(self):
        # 20 s spin (18 deg/s), B along x in the spin plane except for
        # 30 s <= t < 40 s where B is along z. Probe 1 (phase + 30 deg) is
        # within 25 deg of +-B for phase mod 180 in [125, 175] deg, i.e.
        # t mod 10 s in [6.94, 9.72] s, probe 3 (phase + 120 deg) for phase
        # mod 180 in [35, 85] deg, i.e. t mod 10 s in [1.94, 4.72] s.
        t_0 = np.datetime64("2019-01-01T00:00:00", "ns")

        def timeline(f_s, duration=60.0):
            t_sec = np.arange(0.0, duration, 1.0 / f_s)
            return t_sec, t_0 + (t_sec * 1e9).astype("timedelta64[ns]")

        t_pot, time_pot = timeline(32.0)
        sc_pot = xr.DataArray(
            np.tile([5.0, 4.0, 5.5, 4.5, 6.0, 6.5], (len(t_pot), 1)),
            coords=[time_pot, np.arange(1, 7)],
            dims=["time", "probe"],
        )
        t_b, time_b = timeline(16.0, 80.0)
        time_b = time_b - np.timedelta64(10, "s")
        b_data = np.tile([30.0, 0.0, 2.0], (len(t_b), 1))
        b_data[(t_b - 10 >= 30) & (t_b - 10 < 40)] = [2.0, 0.0, 30.0]
        b_xyz = pyrf.ts_vec_xyz(time_b, b_data)
        t_ph, time_ph = timeline(4.0, 80.0)
        z_phase = pyrf.ts_scalar(
            time_ph - np.timedelta64(10, "s"), np.mod(18.0 * (t_ph - 10), 360.0)
        )
        inputs = [inp.data.copy() for inp in [sc_pot, b_xyz, z_phase]]

        start1, end1, start3, end3 = mms.probe_align_times(None, b_xyz, sc_pot, z_phase)

        def seconds(times):
            return (times - t_0) / np.timedelta64(1, "s")

        spins = np.array([0, 1, 2, 4, 5]) * 10.0
        dt_pot = 1.0 / 32.0
        for start, end, (t_l, t_r) in [
            (start1, end1, (125 / 18, 175 / 18)),
            (start3, end3, (35 / 18, 85 / 18)),
        ]:
            np.testing.assert_allclose(seconds(start), spins + t_l, atol=dt_pot)
            np.testing.assert_allclose(seconds(end), spins + t_r, atol=dt_pot)

        for inp, data_ in zip([sc_pot, b_xyz, z_phase], inputs):
            np.testing.assert_array_equal(inp.data, data_)


@ddt
class Psd2DefTestCase(unittest.TestCase):
    @data(
        ("I AM GROOT!!", "s^3/cm^6"),
        ("ions", "bazinga"),
    )
    @unpack
    def test_psd2def_input(self, species, units):
        with self.assertRaises(ValueError):
            mms.psd2def(generate_vdf(64.0, 100, (32, 32, 16), False, species, units))

    @idata(
        itertools.product(
            [
                "ions",
                "ion",
                "protons",
                "proton",
                "alphas",
                "alpha",
                "helium",
                "electrons",
                "e",
            ],
            ["s^3/cm^6", "s^3/m^6", "s^3/km^6"],
        )
    )
    @unpack
    def test_psd2def_output(self, species, units):
        vdf = generate_vdf(64.0, 100, (32, 32, 16), False, species, units)
        result = mms.psd2def(vdf)
        self.assertIsInstance(result, xr.Dataset)

        spectr = generate_spectr(64.0, 100, 32, {"species": species, "UNITS": units})
        result = mms.psd2def(spectr)
        self.assertIsInstance(result, xr.DataArray)


@ddt
class Psd2DpfTestCase(unittest.TestCase):
    @data(
        ("I AM GROOT!!", "s^3/cm^6"),
        ("ions", "bazinga"),
    )
    @unpack
    def test_psd2dpf_input(self, species, units):
        with self.assertRaises(ValueError):
            mms.psd2dpf(generate_vdf(64.0, 100, (32, 32, 16), False, species, units))

    @idata(
        itertools.product(
            [
                "ions",
                "ion",
                "protons",
                "proton",
                "alphas",
                "alpha",
                "helium",
                "electrons",
                "e",
            ],
            ["s^3/cm^6", "s^3/m^6", "s^3/km^6"],
        )
    )
    @unpack
    def test_psd2dpf_output(self, species, units):
        vdf = generate_vdf(64.0, 100, (32, 32, 16), False, species, units)
        result = mms.psd2dpf(vdf)
        self.assertIsInstance(result, xr.Dataset)

        spectr = generate_spectr(64.0, 100, 32, {"species": species, "UNITS": units})
        result = mms.psd2dpf(spectr)
        self.assertIsInstance(result, xr.DataArray)

    def test_psd2dpf_relativistic(self):
        # Inverse of dpf2psd, also for the relativistic phase-space density
        vdf = generate_vdf(64.0, 10, (32, 32, 16), False, "electrons")
        vdf.data.attrs["UNITS"] = "1/(cm^2 s sr keV)"
        vdf = vdf.assign(energy=(vdf.energy + 1.0) * 1e3)

        for relativistic in [False, True]:
            vdf.attrs["relativistic"] = relativistic
            result = mms.psd2dpf(mms.dpf2psd(vdf))
            np.testing.assert_allclose(result.data.data, vdf.data.data, rtol=1e-12)

        # The convention is that of the attribute
        psd = mms.dpf2psd(vdf)
        psd.attrs["relativistic"] = False
        self.assertTrue(np.all(mms.psd2dpf(psd).data.data > vdf.data.data))

        with self.assertRaises(TypeError):
            mms.psd2dpf(psd, relativistic=True)


class KeywordOnlyOptionsTestCase(unittest.TestCase):
    # The options of psd_moments, reduce, get_pitch_angle_dist and
    # fk_power_spectrum_e80 are keyword-only parameters: a misspelt one raises
    # TypeError, and they can't be given by position

    def test_misspelt_option(self):
        for func, args, option in [
            (mms.psd_moments, (None, None), "energy_rnage"),
            (mms.reduce, (None, None), "n_mcc"),
            (mms.reduce, (None, None), "projection_dim"),
            (mms.get_pitch_angle_dist, (None, None), "angle"),
        ]:
            with self.subTest(func=func.__name__, option=option):
                with self.assertRaisesRegex(TypeError, f"keyword argument '{option}'"):
                    func(*args, **{option: 1})

    def test_options_keyword_only(self):
        for func, n_positional in [
            (mms.psd_moments, 2),
            (mms.reduce, 4),
            (mms.get_pitch_angle_dist, 4),
            (mms.fk_power_spectrum_e80, 2),
        ]:
            with self.subTest(func=func.__name__):
                parameters = list(inspect.signature(func).parameters.values())
                kinds = [p_.kind for p_ in parameters]
                self.assertNotIn(inspect.Parameter.VAR_KEYWORD, kinds)
                self.assertTrue(
                    all(
                        k_ == inspect.Parameter.KEYWORD_ONLY
                        for k_ in kinds[n_positional:]
                    )
                )
                self.assertGreater(len(kinds), n_positional)


def _assert_close_to_scale(actual, desired, rtol):
    # Relative to the largest value of the moment: its elements that are zero
    # (e.g. P_xz of a drift in the xy plane) are rounding, at 1e-17 of the
    # scale, and differ with the BLAS when the matrix products have different
    # shapes (OpenBLAS, but not Apple Accelerate)
    desired = np.asarray(desired)
    scale = np.max(np.abs(desired[np.isfinite(desired)]), initial=0.0)
    np.testing.assert_allclose(actual, desired, rtol=rtol, atol=rtol * scale)


@ddt
class PsdMomentsTestCase(unittest.TestCase):
    @data(
        (generate_vdf(64.0, 100, (32, 32, 16)), "brst"),
        (generate_vdf(64.0, 100, (32, 32, 16), species="electrons"), "brst"),
        (generate_vdf(64.0, 100, (32, 32, 16), energy01=False), "brst"),
        (generate_vdf(64.0, 100, (32, 32, 16), energy01=False), "fast"),
        (generate_vdf(64.0, 100, (32, 32, 16), energy01=True), "brst"),
    )
    @unpack
    def test_psd_moments_input(self, vdf, data_rate):
        delta_theta = 0.5 * np.ones(vdf.data.shape[3])
        vdf.attrs["delta_theta_minus"] = delta_theta
        vdf.attrs["delta_theta_plus"] = delta_theta

        delta_phi = 0.5 * np.ones((vdf.data.shape[0], vdf.data.shape[2]))
        vdf.attrs["delta_phi_minus"] = delta_phi
        vdf.attrs["delta_phi_plus"] = delta_phi
        vdf.data.attrs["FIELDNAM"] = f"MMS1 FPI/DIS {data_rate}SkyMap dist"
        mms.psd_moments(vdf, generate_ts(64.0, 100, tensor_order=0))

    @data({"energy_range": [1, 1000]}, {"no_sc_pot": True})
    def test_psd_moments_options(self, options):
        vdf = generate_vdf(64.0, 100, (32, 32, 16))
        vdf.data.attrs["FIELDNAM"] = "MMS1 FPI/DIS brstSkyMap dist"
        mms.psd_moments(vdf, generate_ts(64.0, 100, tensor_order=0), **options)

    def test_midpoint_kernels(self):
        # The kernels at the centres of the bins, and the exact kernels of
        # small bins over their solid angle
        module = sys.modules["pyrfu.mms.psd_moments"]
        rng = np.random.default_rng(0)
        phi = rng.uniform(0, 360, (3, 8)).astype(np.float32)
        theta = rng.uniform(5, 175, 6)
        ph = np.deg2rad(phi.astype(np.float64))[:, :, None]
        th = np.deg2rad(theta)[None, None, :]
        s_t = np.sin(th)
        c_t = np.cos(th)
        s_p = np.sin(ph)
        c_p = np.cos(ph)
        expected = [
            s_t + 0 * ph,
            -c_p * s_t**2,
            -s_p * s_t**2,
            -s_t * c_t + 0 * ph,
            c_p**2 * s_t**3,
            s_p**2 * s_t**3,
            s_t * c_t**2 + 0 * ph,
            c_p * s_p * s_t**3,
            c_p * s_t**2 * c_t,
            s_p * s_t**2 * c_t,
        ]
        result = module._midpoint_kernels(phi, theta)
        self.assertEqual(result.shape, (3, 10, 8, 6))
        np.testing.assert_allclose(result, np.stack(expected, axis=1), rtol=1e-14)

        half = 1e-3
        exact = module._exact_kernels(
            phi.astype(np.float64), theta, half, half, half, half
        )
        solid_angle = np.deg2rad(2 * half) ** 2
        np.testing.assert_allclose(exact / solid_angle, result, atol=1e-8)

    def test_psd_moments_channels_and_nan(self):
        # NaN points count as zeros (as np.nansum), and the channels not used
        # as channels of zeros
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, 0.0])
        vdf_nan = vdf.copy(deep=True)
        vdf_zero = vdf.copy(deep=True)
        vdf_nan.data.data[0, 20, 3, 4] = np.nan
        vdf_zero.data.data[0, 20, 3, 4] = 0.0
        vdf_zero.data.data[:, :4] = 0.0

        result = mms.psd_moments(vdf_nan, sc_pot, en_channels=[4, 32])
        expected = mms.psd_moments(vdf_zero, sc_pot)
        self._assert_moments_equal(
            [res.data for res in result], [exp.data for exp in expected]
        )

    def test_psd_moments_time_blocks(self):
        # The angular integrals by blocks of 256 times: the moments of each
        # time as those of its own distribution (to rounding: the matrix
        # products of 256 times and of one are summed in different orders by
        # some BLAS, 1e-11 on the particle flux, a difference of large terms)
        vdf, sc_pot = self._drifting_maxwellian(
            1.0, 1000.0, [200.0, 150.0, 0.0], n_t=300
        )
        result = mms.psd_moments(vdf, sc_pot)
        for i in [0, 255, 256, 299]:
            single = mms.psd_moments(pyrf.time_clip(vdf, vdf.time.data[[i, i]]), sc_pot)
            for res, exp in zip(result, single):
                _assert_close_to_scale(res.data[i], exp.data[0], 1e-10)

    def test_psd_moments_isel_subset(self):
        # A distribution cut with isel keeps the per-time attributes of all
        # the times: a clear error pointing to time_clip, in psd_moments,
        # psd_moments_err and reduce (and in the bin edges of the others),
        # instead of a broadcast error or widths silently not used
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, 0.0], n_t=6)
        subset = vdf.isel(time=slice(0, 3))
        sc_sub = sc_pot.isel(time=slice(0, 3))
        calls = [
            lambda: mms.psd_moments(subset, sc_sub),
            lambda: mms.psd_moments_err(subset, subset, sc_sub),
            lambda: mms.reduce(subset, np.eye(3), "1d", n_mc=2, verbose=False),
            lambda: sys.modules["pyrfu.mms._internal.vdf_bins"]._energy_edges(subset),
        ]
        for call in calls:
            with self.assertRaisesRegex(ValueError, "time_clip"):
                call()

        clipped = pyrf.time_clip(vdf, vdf.time.data[[0, 2]])
        self.assertEqual(len(mms.psd_moments(clipped, sc_pot)[0]), 3)

    def test_energy_edges_channel_widths_two_tables(self):
        # Widths per channel (energy,) cannot serve two alternating tables:
        # the edges are the midpoints between the channels of each table
        ratio = (3e4 / 10.0) ** (1 / 31)
        energy1 = 10.0 * ratio ** (np.arange(32) + 0.5)
        vdf, _ = self._drifting_maxwellian(
            1.0, 1000.0, [0.0, 0.0, 0.0], n_t=4, energy1=energy1
        )
        vdf.attrs["delta_energy_minus"] = np.full(32, 1.0)
        vdf.attrs["delta_energy_plus"] = np.full(32, 1.0)
        lower, upper = sys.modules["pyrfu.mms._internal.vdf_bins"]._energy_edges(vdf)

        energy = vdf.energy.data
        middle = (energy[:, 1:] + energy[:, :-1]) / 2
        np.testing.assert_allclose(upper[:, :-1], middle)
        np.testing.assert_allclose(lower[:, 1:], middle)

    def test_energy_to_speed_round_trip(self):
        # Relativistic speed of a kinetic energy and back, from 1 meV to 1 GeV
        # (beta from 2e-7 to 1 for electrons); 0 eV is at rest; at 1 eV the
        # non-relativistic speed sqrt(2 E / m)
        vdf_bins = sys.modules["pyrfu._core.kinematics"]
        energy = np.logspace(-3, 9, 49)

        for mass in [constants.electron_mass, constants.proton_mass]:
            speed = vdf_bins._energy_to_speed(energy, mass)

            self.assertTrue(np.all(np.diff(speed) > 0))
            self.assertTrue(np.all(speed < constants.c))
            np.testing.assert_allclose(
                vdf_bins._speed_to_energy(speed, mass), energy, rtol=1e-9
            )

        self.assertEqual(vdf_bins._energy_to_speed(0.0, constants.electron_mass), 0.0)
        np.testing.assert_allclose(
            vdf_bins._energy_to_speed(1.0, constants.proton_mass),
            np.sqrt(2 * constants.elementary_charge / constants.proton_mass),
            rtol=1e-9,
        )

    @staticmethod
    def _drifting_maxwellian(n, t_ev, v_kms, n_t=2, energy1=None):
        # Isotropic proton Maxwellian on an FPI-like burst skymap (32
        # log-spaced energies, 32 phi, 16 theta). One energy table unless
        # energy1 is given, in which case samples alternate energy0/energy1.
        m_p = constants.proton_mass
        q_e = constants.elementary_charge
        ratio = (3e4 / 10.0) ** (1 / 31)
        energy0 = 10.0 * ratio ** np.arange(32)

        if energy1 is None:
            energy1 = energy0

        phi = 5.625 + 11.25 * np.arange(32)
        theta = 5.625 + 11.25 * np.arange(16)

        step_table = np.zeros(n_t, dtype=np.uint8)
        if energy1 is not energy0:
            step_table = np.arange(n_t, dtype=np.uint8) % 2

        energy = np.where(step_table[:, None] == 1, energy1, energy0)

        # Particle velocity is minus the FPI look direction
        speed = np.sqrt(2 * q_e * energy / m_p)[..., None, None]
        ph = np.deg2rad(phi)[:, None]
        th = np.deg2rad(theta)[None, :]
        v_x = -speed * np.sin(th) * np.cos(ph)
        v_y = -speed * np.sin(th) * np.sin(ph)
        v_z = -speed * np.cos(th) * np.ones_like(ph)

        v_d = np.array(v_kms) * 1e3
        v_th2 = 2 * q_e * t_ev / m_p
        dv2 = (v_x - v_d[0]) ** 2 + (v_y - v_d[1]) ** 2 + (v_z - v_d[2]) ** 2
        vdf = n * 1e-6 / (np.pi * v_th2) ** 1.5 * np.exp(-dv2 / v_th2)  # s^3/cm^6

        time = generate_timeline(1 / 0.15, n_t)
        vdf = pyrf.ts_skymap(
            time,
            vdf,
            energy,
            np.tile(phi, (n_t, 1)),
            theta,
            energy0=energy0,
            energy1=energy1,
            esteptable=step_table,
            attrs={"FIELDNAM": "MMS1 FPI/DIS brstSkyMap dist", "UNITS": "s^3/cm^6"},
            glob_attrs={
                "species": "ions",
                "delta_energy_plus": energy * (np.sqrt(ratio) - 1),
                "delta_energy_minus": energy * (1 - 1 / np.sqrt(ratio)),
            },
        )
        return vdf, pyrf.ts_scalar(time, np.zeros(n_t))

    def test_psd_moments_model_two_tables(self):
        # A model at the energies at infinity E + q V (make_model_vdf), with
        # 0 V, gives the moments of the same values at the measured energies
        # with V: the edges of the channels follow their energies, also with
        # two energy tables (energy0 and energy1 stay the measured ones); to
        # 1e-6, the relativistic factor 2 gamma^5 / (gamma + 1) of the
        # density being taken at the energies of each (gamma - 1 ~ 1e-7)
        energy1 = 10.0 * (3e4 / 10.0) ** ((np.arange(32) + 0.5) / 31)
        vdf, _ = self._drifting_maxwellian(1.0, 100.0, [0.0, 0.0, 0.0], 4, energy1)
        time = vdf.time.data
        sc_pot = pyrf.ts_scalar(time, np.full(4, 10.0), {"UNITS": "V"})
        t_xyz = np.tile(100 * np.eye(3), (4, 1, 1))
        model = mms.make_model_vdf(
            vdf,
            pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 10.0], (4, 1)), {"UNITS": "nT"}),
            sc_pot,
            pyrf.ts_scalar(time, np.ones(4), {"UNITS": "cm^-3"}),
            pyrf.ts_vec_xyz(time, np.zeros((4, 3)), {"UNITS": "km/s"}),
            pyrf.ts_tensor_xyz(time, t_xyz, {"UNITS": "eV"}),
        )
        measured = model.assign(energy=vdf.energy)

        result = mms.psd_moments(model, sc_pot * 0)
        expected = mms.psd_moments(measured, sc_pot)

        for res, exp in zip(result, expected):
            np.testing.assert_allclose(res.data, exp.data, rtol=1e-6, atol=1e-12)

    def test_psd_moments_drifting_maxwellian(self):
        v_kms = [200.0, 150.0, -250.0]
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, v_kms)
        n, v, _, p2, t, _ = mms.psd_moments(vdf, sc_pot)

        self.assertAlmostEqual(float(n.data[0]), 1.0, delta=0.01)
        np.testing.assert_allclose(v.data[0], v_kms, atol=2.0)
        np.testing.assert_allclose(np.diag(t.data[0]), 1000.0, rtol=0.01)

        # Off-diagonal elements, Pxz and Pyz included: T is isotropic (0) and
        # the full second moment p2 reduces to m n Vi Vj (nPa)
        i_row = [0, 0, 1]
        i_col = [1, 2, 2]
        np.testing.assert_allclose(t.data[0][i_row, i_col], 0.0, atol=5.0)
        v_d = np.array(v_kms) * 1e3
        p2_expected = constants.proton_mass * 1e6 * np.outer(v_d, v_d) * 1e9
        np.testing.assert_allclose(
            p2.data[0][i_row, i_col], p2_expected[i_row, i_col], rtol=0.02
        )

    def test_psd_moments_species_mass(self):
        # O+ Maxwellian with the speeds of the proton one: same n and V, T
        # times the mass ratio (the mass of the species is used)
        v_kms = [200.0, 150.0, -250.0]
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, v_kms)
        m_o = 15.99491461957 * constants.atomic_mass - constants.electron_mass
        ratio = m_o / constants.proton_mass
        vdf = vdf.assign(energy=vdf.energy * ratio)
        for key in ["energy0", "energy1", "delta_energy_plus", "delta_energy_minus"]:
            vdf.attrs[key] = vdf.attrs[key] * ratio

        vdf.attrs["species"] = "oxygen+"
        n, v, _, _, t, _ = mms.psd_moments(vdf, sc_pot)

        self.assertAlmostEqual(float(n.data[0]), 1.0, delta=0.01)
        np.testing.assert_allclose(v.data[0], v_kms, atol=2.0)
        np.testing.assert_allclose(np.diag(t.data[0]), 1000.0 * ratio, rtol=0.01)

    def test_psd_moments_charge(self):
        # Ions of charge q gain q V: He++ (charge 2) at V is charge 1 at 2 V;
        # without the charge attribute, that of the species (2 for He++)
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [0.0] * 3)
        vdf.attrs["species"] = "helium++"
        sc_pot.data[:] = 20.0
        vdf_2 = vdf.copy()
        vdf_2.attrs = {**vdf.attrs, "charge": 2}
        vdf_1 = vdf.copy()
        vdf_1.attrs = {**vdf.attrs, "charge": 1}
        n_2 = mms.psd_moments(vdf_2, sc_pot)[0]
        n_1 = mms.psd_moments(vdf_1, 2.0 * sc_pot)[0]

        np.testing.assert_allclose(n_2.data, n_1.data, rtol=1e-12)
        np.testing.assert_allclose(
            mms.psd_moments(vdf, sc_pot)[0].data, n_2.data, rtol=1e-12
        )
        self.assertFalse(
            np.allclose(n_2.data, mms.psd_moments(vdf_1, sc_pot)[0].data, rtol=1e-6)
        )

        vdf.attrs["species"] = "bazinga"
        with self.assertRaisesRegex(ValueError, "Invalid species"):
            mms.psd_moments(vdf, sc_pot)

    def test_psd_moments_no_warnings(self):
        # Electrons with V_sc above the lowest channel, and a time without
        # particles: n = 0 and NaN bulk velocity, pressure, temperature and
        # heat flux, without RuntimeWarning
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, -250.0])
        vdf.attrs["species"] = "electrons"
        vdf.data.data[1] = 0.0
        sc_pot.data[:] = 15.0

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            n, v, p, p2, t, h = mms.psd_moments(vdf, sc_pot)

        self.assertGreater(n.data[0], 0.0)
        self.assertEqual(n.data[1], 0.0)
        np.testing.assert_array_equal(p2.data[1], 0.0)

        for moment in [v, p, t, h]:
            self.assertTrue(np.all(np.isfinite(moment.data[0])))
            self.assertTrue(np.all(np.isnan(moment.data[1])))

    @data(("s^3/cm^6", 1.0), ("s^3/m^6", 1e12), ("S^3/KM^6", 1e30))
    @unpack
    def test_psd_moments_units(self, units, scale):
        # The same Maxwellian in other units gives the same moments
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, -250.0])
        expected = mms.psd_moments(vdf, sc_pot)

        vdf.data.data *= scale
        vdf.data.attrs["UNITS"] = units

        for result, reference in zip(mms.psd_moments(vdf, sc_pot), expected):
            atol = 1e-10 * np.max(np.abs(reference.data))
            np.testing.assert_allclose(
                result.data, reference.data, rtol=1e-10, atol=atol
            )

    def test_psd_moments_no_units(self):
        # Without UNITS: ValueError (it was taken in s^3/cm^6)
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [0.0, 0.0, 0.0])
        del vdf.data.attrs["UNITS"]

        with self.assertRaisesRegex(ValueError, "no UNITS"):
            mms.psd_moments(vdf, sc_pot)

    def test_psd_moments_sc_pot_units(self):
        # The potential is assumed in V: other units warn, in psd_moments,
        # psd_moments_err (and psd_anisotropy), reduce and the routines of
        # the bins (vdf_velocity, vdf_flux, ...)
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [0.0, 0.0, 0.0])
        sc_pot.attrs["UNITS"] = "mV"
        calls = [
            (mms.psd_moments, (vdf, sc_pot), {}),
            (mms.psd_moments_err, (vdf, vdf, sc_pot), {}),
            (mms.reduce, (vdf, np.eye(3), "1d", "pol"), {"sc_pot": sc_pot}),
            (mms.vdf_velocity, (vdf,), {"sc_pot": sc_pot}),
        ]

        for func, args, kwargs in calls:
            with self.assertWarnsRegex(UserWarning, "sc_pot is assumed in V"):
                func(*args, **kwargs)

        sc_pot.attrs["UNITS"] = "V"

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mms.psd_moments(vdf, sc_pot)

    @data("keV/(cm^2 s sr keV)", "1/(cm^2 s sr eV)")
    def test_psd_moments_units_flux(self, units):
        # Fluxes are converted to phase-space densities (vdf_convert), as
        # irfu-matlab
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, -250.0])
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        expected = mms.psd_moments(vdf, sc_pot)

        flux = mms.vdf_convert(vdf, units)
        for result, reference in zip(mms.psd_moments(flux, sc_pot), expected):
            atol = 1e-10 * np.max(np.abs(reference.data))
            np.testing.assert_allclose(
                result.data, reference.data, rtol=1e-10, atol=atol
            )

        flux.data.attrs["UNITS"] = "counts"

        with self.assertRaises(ValueError):
            mms.psd_moments(flux, sc_pot)

    def test_psd_moments_model_vdf(self):
        # Moments of a model distribution (make_model_vdf, in s^3/km^6)
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [0.0, 0.0, 0.0])
        time = vdf.time.data
        n_s = pyrf.ts_scalar(time, np.full(len(time), 2.0))
        v_xyz = pyrf.ts_vec_xyz(time, np.tile([100.0, -50.0, 200.0], (len(time), 1)))
        t_xyz = pyrf.ts_tensor_xyz(time, np.tile(np.eye(3) * 800.0, (len(time), 1, 1)))
        b_xyz = pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 10.0], (len(time), 1)))
        model = mms.make_model_vdf(vdf, b_xyz, sc_pot, n_s, v_xyz, t_xyz)

        n, v, _, _, t, _ = mms.psd_moments(model, sc_pot)
        np.testing.assert_allclose(n.data, 2.0, rtol=0.01)
        np.testing.assert_allclose(v.data, v_xyz.data, atol=2.0)
        np.testing.assert_allclose(
            np.trace(t.data, axis1=1, axis2=2) / 3, 800.0, rtol=0.01
        )

    def test_psd_moments_alternating_widths(self):
        # The speed widths from the delta_energy_* widths with alternating
        # tables too (as vdf_d3v): each time has the moments of the same
        # distribution on one table
        ratio = (3e4 / 10.0) ** (1 / 31)
        energy1 = 10.0 * ratio ** (np.arange(32) + 0.5)
        v_kms = [200.0, 150.0, -250.0]
        vdf_alt, sc_pot = self._drifting_maxwellian(
            1.0, 1000.0, v_kms, n_t=2, energy1=energy1
        )
        vdf_one, _ = self._drifting_maxwellian(1.0, 1000.0, v_kms, n_t=2)

        result = [res[0] for res in self._moments(vdf_alt, sc_pot)]
        expected = [exp[0] for exp in self._moments(vdf_one, sc_pot)]
        self._assert_moments_equal(result, expected)

    def test_psd_moments_non_contiguous(self):
        # get_dist returns the data as a transposed float32 view (not
        # C-contiguous)
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, 0.0])
        data = vdf.data.data.astype(np.float32)
        data_t = np.ascontiguousarray(data.transpose(0, 3, 2, 1)).transpose(0, 3, 2, 1)
        self.assertFalse(data_t.flags["C_CONTIGUOUS"])

        vdf_c = vdf.copy()
        vdf_c["data"] = vdf.data.copy(data=data)
        vdf_t = vdf.copy()
        vdf_t["data"] = vdf.data.copy(data=data_t)
        self.assertFalse(vdf_t.data.data.flags["C_CONTIGUOUS"])

        result = self._moments(vdf_t, sc_pot)
        self._assert_moments_equal(result, self._moments(vdf_c, sc_pot))
        self.assertAlmostEqual(float(result[0][0]), 1.0, delta=0.01)

        # The caller's data is left unchanged
        np.testing.assert_array_equal(vdf_t.data.data, data)

    def test_psd_moments_clipped_tables(self):
        # Fewer than 32 channels (vdf_elim output), also with alternating
        # tables and in fast mode. The clipped VDF gives the same moments as
        # the same channels of the full one, to rounding (the delta_energy
        # widths, clipped with the channels).
        ratio = (3e4 / 10.0) ** (1 / 31)
        energy1 = 10.0 * ratio ** (np.arange(32) + 0.5)
        vdf_alt, sc_pot_alt = self._drifting_maxwellian(
            1.0, 1000.0, [200.0, 150.0, 0.0], n_t=4, energy1=energy1
        )
        vdf_fast, sc_pot_fast = self._drifting_maxwellian(
            1.0, 1000.0, [200.0, 150.0, 0.0]
        )
        vdf_fast.data.attrs["FIELDNAM"] = "MMS1 FPI/DIS fastSkyMap dist"

        for vdf, sc_pot, e_int, rtol in [
            (vdf_alt, sc_pot_alt, [120.0, 7000.0], 1e-10),
            (vdf_fast, sc_pot_fast, [120.0, 1500.0], 1e-10),
        ]:
            tables = np.vstack([vdf.attrs["energy0"], vdf.attrs["energy1"]])
            kept = np.where(np.any((tables > e_int[0]) & (tables < e_int[1]), 0))[0]
            channels = [kept[0], kept[-1] + 1]
            self.assertLess(len(kept), 32)

            vdf_clip = mms.vdf_elim(vdf, e_int)
            self.assertEqual(vdf_clip.energy.shape[1], len(kept))
            result = self._moments(vdf_clip, sc_pot)
            expected = self._moments(vdf, sc_pot, en_channels=channels)
            if rtol > 1e-10:
                # n, V and the diagonal of P (the other elements are ~0)
                result = [result[0], result[1], np.diagonal(result[2], 0, 1, 2)]
                expected = [expected[0], expected[1], np.diagonal(expected[2], 0, 1, 2)]
            self._assert_moments_equal(result, expected, rtol)

    def test_psd_moments_en_channels_fpi_index(self):
        # The recommended energy index of the FPI partial-moments files
        # (partidxi_fpi_*_l2, uint16) as the first channel, to compare the ion
        # moments with FPI's
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, 0.0])
        result = self._moments(vdf, sc_pot, en_channels=[np.uint16(11), 32])
        self._assert_moments_equal(
            result, self._moments(vdf, sc_pot, en_channels=[11, 32])
        )
        self.assertTrue(np.all(result[0] < self._moments(vdf, sc_pot)[0]))

    def test_psd_moments_en_channels_time_series(self):
        # A time series of first channels (as partidxi_fpi_*_l2): at each time
        # the channels from it to the last, as energy_range with each time's
        # own range
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, 0.0], n_t=4)
        first = np.array([0, 3, 11, 3], dtype=np.uint16)
        energy = vdf.energy.data[0]
        e_min = [0.0 if k == 0 else (energy[k - 1] + energy[k]) / 2 for k in first]
        e_range = np.stack([e_min, np.full(4, 1e6)], axis=1)

        result = self._moments(
            vdf, sc_pot, en_channels=pyrf.ts_scalar(vdf.time.data, first)
        )
        self._assert_moments_equal(
            result, self._moments(vdf, sc_pot, energy_range=e_range)
        )

        # A constant series is en_channels=[k, 32]
        for k in [0, 11]:
            constant = pyrf.ts_scalar(vdf.time.data, np.full(4, k, dtype=np.uint16))
            self._assert_moments_equal(
                self._moments(vdf, sc_pot, en_channels=constant),
                self._moments(vdf, sc_pot, en_channels=[k, 32]),
            )

        # On other times: the nearest sample, not interpolated
        shifted = pyrf.ts_scalar(vdf.time.data + np.timedelta64(1, "ms"), first)
        self._assert_moments_equal(
            self._moments(vdf, sc_pot, en_channels=shifted), result
        )

    def test_psd_moments_en_channels_time_series_invalid(self):
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [0.0, 0.0, 0.0])
        time = vdf.time.data

        for first in [
            pyrf.ts_scalar(time, np.array([0, 32])),
            pyrf.ts_scalar(time, np.array([-1, 0])),
            xr.DataArray(
                np.zeros((2, 2)), coords=[time, [0, 1]], dims=["time", "comp"]
            ),
        ]:
            with self.assertRaises(ValueError):
                mms.psd_moments(vdf, sc_pot, en_channels=first)

    @staticmethod
    def _electrons_through_potential(t_ev, sc_pot, energy01=False, rate="brst"):
        # Isotropic electron Maxwellian (1 cm^-3, t_ev) seen through a positive
        # spacecraft potential: a channel at energy E samples the ambient
        # distribution at E - sc_pot (Liouville), nothing below sc_pot
        m_e = constants.electron_mass
        q_e = constants.elementary_charge
        ratio = (3e4 / 6.5) ** (1 / 31)
        energy0 = 6.5 * ratio ** np.arange(32)

        if energy01:
            energy1 = 6.5 * ratio ** (np.arange(32) + 0.5)
            step_table = np.arange(4, dtype=np.uint8) % 2
        else:
            energy1 = energy0
            step_table = np.zeros(4)

        energy = np.where(step_table[:, None] == 1, energy1, energy0)

        v_th2 = 2 * q_e * t_ev / m_e
        e_amb = np.clip(energy - sc_pot, 0.0, None)
        vdf = 1e-6 / (np.pi * v_th2) ** 1.5 * np.exp(-2 * q_e * e_amb / m_e / v_th2)
        vdf[energy <= sc_pot] = 0.0
        vdf = np.tile(vdf[:, :, None, None], (1, 1, 32, 16))

        time = generate_timeline(1 / 0.03, 4)
        vdf = pyrf.ts_skymap(
            time,
            vdf,
            energy,
            np.tile(5.625 + 11.25 * np.arange(32), (4, 1)),
            5.625 + 11.25 * np.arange(16),
            energy0=energy0,
            energy1=energy1,
            esteptable=step_table.astype(np.uint8),
            attrs={"FIELDNAM": f"MMS1 FPI/DES {rate}SkyMap dist", "UNITS": "s^3/cm^6"},
            glob_attrs={
                "species": "electrons",
                "delta_energy_plus": energy * (np.sqrt(ratio) - 1),
                "delta_energy_minus": energy * (1 - 1 / np.sqrt(ratio)),
            },
        )
        return vdf, pyrf.ts_scalar(time, sc_pot * np.ones(4))

    @data(
        (20.0, 5.0, False, "brst"),
        (20.0, 10.0, False, "brst"),
        (50.0, 15.0, False, "brst"),
        (20.0, 10.0, True, "brst"),
        (20.0, 10.0, False, "fast"),
    )
    @unpack
    def test_psd_moments_sc_pot_widths(self, t_ev, sc_pot, energy01, rate):
        # The speed widths come from the channel edges corrected for the
        # spacecraft potential (irfu-matlab)
        vdf, scpot = self._electrons_through_potential(t_ev, sc_pot, energy01, rate)
        n_psd = mms.psd_moments(vdf, scpot)[0]
        np.testing.assert_allclose(n_psd.data, 1.0, rtol=0.02)

    def test_psd_moments_angular_widths_attrs(self):
        # delta_phi_* and delta_theta_* attrs are in degrees (FPI files).
        # Half-widths of 5.625 deg give the same moments as the 11.25 deg grid
        # spacing used without them.
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, 0.0])
        expected = self._moments(vdf, sc_pot)

        n_t, _, n_phi, n_theta = vdf.data.shape
        vdf.attrs["delta_phi_minus"] = np.full((n_t, n_phi), 5.625)
        vdf.attrs["delta_phi_plus"] = np.full((n_t, n_phi), 5.625)
        vdf.attrs["delta_theta_minus"] = np.full(n_theta, 5.625)
        vdf.attrs["delta_theta_plus"] = np.full(n_theta, 5.625)
        result = self._moments(vdf, sc_pot)
        self._assert_moments_equal(result, expected)
        self.assertAlmostEqual(float(result[0][0]), 1.0, delta=0.01)

    def test_psd_moments_pitch_angle_range(self):
        # Isotropic Maxwellian, oblique B: the density in the cone [0, a] is
        # n (1 - cos(a)) / 2, closely with the solid-angle fractions
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [0.0, 0.0, 0.0])
        b_xyz = pyrf.ts_vec_xyz(vdf.time.data, np.tile([3.0, -4.0, 5.0], (2, 1)))
        options = {"b_xyz": b_xyz, "angle_integration": "exact"}
        n_full = mms.psd_moments(vdf, sc_pot, angle_integration="exact")[0].data

        for weight, rtol in [("fraction", 2e-3), ("centre", 0.05)]:
            n_cone = mms.psd_moments(
                vdf,
                sc_pot,
                pitch_angle_range=[0.0, 30.0],
                pitch_angle_weight=weight,
                **options,
            )[0].data
            expected = n_full * (1 - np.cos(np.deg2rad(30.0))) / 2
            np.testing.assert_allclose(n_cone, expected, rtol=rtol)

            # Complementary ranges, and all the pitch angles
            n_lower, n_upper = (
                mms.psd_moments(
                    vdf,
                    sc_pot,
                    pitch_angle_range=r,
                    pitch_angle_weight=weight,
                    **options,
                )[0].data
                for r in [[0.0, 90.0], [90.0, 180.0]]
            )
            np.testing.assert_allclose(n_lower + n_upper, n_full, rtol=1e-12)

            for integration in ["midpoint", "exact"]:
                result = mms.psd_moments(
                    vdf,
                    sc_pot,
                    b_xyz=b_xyz,
                    pitch_angle_range=[0.0, 180.0],
                    pitch_angle_weight=weight,
                    angle_integration=integration,
                )
                expected = mms.psd_moments(vdf, sc_pot, angle_integration=integration)
                for res, exp in zip(result, expected):
                    np.testing.assert_array_equal(res.data, exp.data)

        # No B: NaN moments
        b_xyz.data[0] = np.nan
        n_i = mms.psd_moments(vdf, sc_pot, b_xyz=b_xyz, pitch_angle_range=[0, 90])
        self.assertTrue(np.isnan(n_i[0].data[0]))
        self.assertTrue(np.isfinite(n_i[0].data[1]))

    def test_psd_moments_pitch_angle_input(self):
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [0.0, 0.0, 0.0])
        b_xyz = pyrf.ts_vec_xyz(vdf.time.data, np.tile([0.0, 0.0, 1.0], (2, 1)))

        for kwargs in [
            {"pitch_angle_range": [0.0, 90.0]},
            {"pitch_angle_range": [90.0], "b_xyz": b_xyz},
            {"pitch_angle_range": [90.0, 30.0], "b_xyz": b_xyz},
            {"pitch_angle_range": [0.0, 200.0], "b_xyz": b_xyz},
            {
                "pitch_angle_range": [0.0, 90.0],
                "b_xyz": b_xyz,
                "pitch_angle_weight": "x",
            },
        ]:
            with self.assertRaises(ValueError):
                mms.psd_moments(vdf, sc_pot, **kwargs)

    def test_psd_moments_float32(self):
        # FPI angles and data are float32: the moments are those of float64
        # inputs
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, -250.0])
        vdf_32 = vdf.assign(
            phi=vdf.phi.astype(np.float32), theta=vdf.theta.astype(np.float32)
        )
        vdf_32["data"] = vdf_32.data.astype(np.float32)

        for angle_integration in ["midpoint", "exact"]:
            options = {"angle_integration": angle_integration}
            result = mms.psd_moments(vdf_32, sc_pot, **options)
            expected = mms.psd_moments(vdf, sc_pot, **options)

            for res, exp in zip(result[:2], expected[:2]):
                np.testing.assert_allclose(res.data, exp.data, rtol=1e-5, atol=1e-3)

    def test_psd_moments_exact_angles(self):
        # FPI grid: the exact angular integrals change the moments by < 1 %
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, -250.0])
        n_m, v_m, *_ = mms.psd_moments(vdf, sc_pot)
        n_e, v_e, *_ = mms.psd_moments(vdf, sc_pot, angle_integration="exact")
        np.testing.assert_allclose(n_e.data, n_m.data, rtol=0.01)
        np.testing.assert_allclose(v_e.data, v_m.data, rtol=0.01)
        self.assertAlmostEqual(float(n_e.data[0]), 1.0, delta=0.01)

        # 4 rings of 8 phi bins (FEEPS electrons): the midpoint rule
        # underestimates the density by 8 %, the exact integrals don't
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [0.0, 0.0, 0.0])
        n_t = vdf.data.shape[0]
        theta = np.array([5.0, 65.0, 115.0, 175.0])
        edges = np.array([0, 35, 90, 145, 180])
        coarse = pyrf.ts_skymap(
            vdf.time.data,
            vdf.data.data[:, :, ::4, [0, 5, 10, 15]].copy(),
            vdf.energy.data,
            np.tile(22.5 + 45.0 * np.arange(8), (n_t, 1)),
            theta,
            energy0=vdf.attrs["energy0"],
            energy1=vdf.attrs["energy1"],
            esteptable=vdf.attrs["esteptable"],
            attrs=dict(vdf.data.attrs),
            glob_attrs={
                "species": "ions",
                "delta_phi_minus": np.full((n_t, 8), 22.5),
                "delta_phi_plus": np.full((n_t, 8), 22.5),
                "delta_theta_minus": theta - edges[:-1],
                "delta_theta_plus": edges[1:] - theta,
            },
        )
        n_m = mms.psd_moments(coarse, sc_pot)[0].data
        n_e = mms.psd_moments(coarse, sc_pot, angle_integration="exact")[0].data
        np.testing.assert_allclose(n_m / n_e, 11.6017 / (4 * np.pi), rtol=1e-4)
        self.assertAlmostEqual(float(n_e[0]), 1.0, delta=0.01)

        # The attribute sets the default, the argument has precedence
        coarse.attrs["angle_integration"] = "exact"
        np.testing.assert_array_equal(mms.psd_moments(coarse, sc_pot)[0].data, n_e)
        n_kw = mms.psd_moments(coarse, sc_pot, angle_integration="midpoint")[0].data
        np.testing.assert_array_equal(n_kw, n_m)

        with self.assertRaises(ValueError):
            mms.psd_moments(coarse, sc_pot, angle_integration="trapezoid")

    def test_psd_moments_any_data_rate(self):
        # The data rate in FIELDNAM is for information only: survey skymaps
        # (FEEPS) and skymaps without FIELDNAM are accepted
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [0.0, 0.0, 0.0])
        expected = self._moments(vdf, sc_pot)

        vdf.data.attrs["FIELDNAM"] = "mms1_feeps_srvy_ion_skymap"
        self._assert_moments_equal(self._moments(vdf, sc_pot), expected)

        del vdf.data.attrs["FIELDNAM"]
        self._assert_moments_equal(self._moments(vdf, sc_pot), expected)

    def _moments(self, vdf, sc_pot, **kwargs):
        # n, V, P and q at all times
        n, v, p, _, _, h = mms.psd_moments(vdf, sc_pot, **kwargs)
        return [n.data, v.data, p.data, h.data]

    def _assert_moments_equal(self, result, expected, rtol=1e-12):
        for res, exp in zip(result, expected):
            _assert_close_to_scale(res, exp, rtol)

    def test_psd_moments_energy_range(self):
        # The channels strictly within the range, as with en_channels
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, 0.0])
        energy = vdf.energy.data[0]
        channels = np.where((energy > 100.0) & (energy < 3000.0))[0]

        result = self._moments(vdf, sc_pot, energy_range=[100.0, 3000.0])
        expected = self._moments(
            vdf, sc_pot, en_channels=[channels[0], channels[-1] + 1]
        )
        self._assert_moments_equal(result, expected)

        # The range is applied: less than the full moments
        n_full = self._moments(vdf, sc_pot)[0]
        self.assertTrue(np.all(result[0] < 0.9 * n_full))

    def test_psd_moments_energy_range_time_dependent(self):
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, 0.0], n_t=4)
        fixed_1 = self._moments(vdf, sc_pot, energy_range=[100.0, 3000.0])
        fixed_2 = self._moments(vdf, sc_pot, energy_range=[50.0, 1e4])

        # Same range at all times, as an array and as a DataArray on another
        # time line, gives the fixed range
        e_range = np.tile([100.0, 3000.0], (4, 1))
        result = self._moments(vdf, sc_pot, energy_range=e_range)
        self._assert_moments_equal(result, fixed_1)
        n_full = self._moments(vdf, sc_pot)[0]
        self.assertTrue(np.all(result[0] < 0.9 * n_full))

        time = vdf.time.data + np.timedelta64(1, "ms")
        e_range_ts = xr.DataArray(e_range, coords=[time, [0, 1]], dims=["time", "comp"])
        result = self._moments(vdf, sc_pot, energy_range=e_range_ts)
        self._assert_moments_equal(result, fixed_1)

        # On the times of the distribution (not resampled)
        e_range_ts = e_range_ts.assign_coords(time=vdf.time.data)
        result = self._moments(vdf, sc_pot, energy_range=e_range_ts)
        self._assert_moments_equal(result, fixed_1)

        # Range changing halfway: each half has the moments of its range
        e_range[2:] = [50.0, 1e4]
        result = self._moments(vdf, sc_pot, energy_range=e_range)
        self._assert_moments_equal(
            [res[:2] for res in result], [exp[:2] for exp in fixed_1]
        )
        self._assert_moments_equal(
            [res[2:] for res in result], [exp[2:] for exp in fixed_2]
        )

    def test_psd_moments_energy_range_no_channel(self):
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, 0.0], n_t=4)

        # Time steps without channel get NaN moments, with a warning
        e_range = np.tile([100.0, 3000.0], (4, 1))
        e_range[1] = [1e5, 2e5]
        with self.assertLogs("pyrfu", level="WARNING"):
            n = self._moments(vdf, sc_pot, energy_range=e_range)[0]

        self.assertTrue(np.isnan(n[1]))
        self.assertTrue(np.all(np.isfinite(n[[0, 2, 3]])))

        # Fixed range without channel, wrong shape, or both options
        for kwargs in [
            {"energy_range": [1e5, 2e5]},
            {"energy_range": [1.0, 2.0, 3.0]},
            {"energy_range": [100.0, 3000.0], "en_channels": [0, 32]},
        ]:
            with self.assertRaises(ValueError):
                mms.psd_moments(vdf, sc_pot, **kwargs)

    def test_psd_moments_burst_speed_widths(self):
        # One energy table in burst mode: energy weights (time, 4, energy) of
        # the (time, energy) speed widths, not tiled to (time^2, energy)
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, 0.0], n_t=6)
        module = sys.modules["pyrfu.mms.psd_moments"]
        moms = module._moments

        with mock.patch.object(module, "_moments", side_effect=moms) as mocked:
            mms.psd_moments(vdf, sc_pot)

        self.assertEqual(mocked.call_args.args[1].shape, (6, 4, 32))

    def test_psd_moments_partial_moments_mask(self):
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, -250.0])
        n_full = mms.psd_moments(vdf, sc_pot)[0].data

        # A 0/1 mask is applied: keeping all bins gives n, keeping none gives 0
        ones = np.ones(vdf.data.shape, dtype=int)
        n_ones = mms.psd_moments(vdf, sc_pot, partial_moments=ones)[0].data
        np.testing.assert_allclose(n_ones, n_full)
        mask = ones.copy()
        mask[:, :, :16, :] = 0
        n_half = mms.psd_moments(vdf, sc_pot, partial_moments=mask)[0].data
        self.assertTrue(np.all(n_half < 0.9 * n_full))

        # Booleans, and a DataArray at the times of vdf, as the 0/1 array
        for same in [
            mask.astype(bool),
            xr.DataArray(mask, coords={"time": vdf.time.data}, dims=vdf.data.dims),
        ]:
            n_same = mms.psd_moments(vdf, sc_pot, partial_moments=same)[0].data
            np.testing.assert_array_equal(n_same, n_half)

        # A wrong mask raises ValueError: not 0/1, wrong shape, a DataArray at
        # other times
        shifted = xr.DataArray(
            mask,
            coords={"time": vdf.time.data + np.timedelta64(1, "s")},
            dims=vdf.data.dims,
        )
        for wrong, message in [
            (0.5 * np.ones(vdf.data.shape), "binary"),
            (ones[:, :-1], "shape"),
            (shifted, "times"),
        ]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    mms.psd_moments(vdf, sc_pot, partial_moments=wrong)

    def test_psd_moments_relativistic(self):
        # Electrons 30 keV to 500 keV moving downward (2 upper rings of 4, 8
        # phi bins, FEEPS-like): the relativistic moments are the velocity
        # integrals of f with the relativistic speeds, the momentum gamma m v
        # (pressure) and the kinetic energy (gamma - 1) m c^2 (energy flux)
        m_e = constants.electron_mass
        q_e = constants.elementary_charge
        c_l = constants.c
        n_t = 2
        ratio = (5e5 / 3e4) ** (1 / 11)
        energy = np.tile(3e4 * ratio ** np.arange(12), (n_t, 1))
        delta_minus = energy * (1 - ratio**-0.5)
        delta_plus = energy * (ratio**0.5 - 1)
        theta = np.array([5.0, 65.0, 115.0, 175.0])
        edges = np.array([0.0, 35.0, 90.0, 145.0, 180.0])
        flux = 1e5 * (energy / 3e4)[:, :, None, None] ** -3 * np.ones((1, 1, 8, 4))
        flux[..., 2:] = 0.0  # 1/(cm^2 s sr keV)

        time = generate_timeline(0.05, n_t)
        flux = pyrf.ts_skymap(
            time,
            flux,
            energy,
            np.tile(22.5 + 45.0 * np.arange(8), (n_t, 1)),
            theta,
            energy0=energy[0],
            energy1=energy[0],
            esteptable=np.zeros(n_t, dtype=np.uint8),
            attrs={"UNITS": "1/(cm^2 s sr keV)"},
            glob_attrs={
                "species": "electrons",
                "angle_integration": "exact",
                "delta_energy_minus": delta_minus,
                "delta_energy_plus": delta_plus,
                "delta_phi_minus": np.full((n_t, 8), 22.5),
                "delta_phi_plus": np.full((n_t, 8), 22.5),
                "delta_theta_minus": theta - edges[:-1],
                "delta_theta_plus": edges[1:] - theta,
            },
        )
        flux.attrs["relativistic"] = True
        vdf = mms.dpf2psd(flux)
        vdf.data.data *= 1e-12
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        sc_pot = pyrf.ts_scalar(time, np.zeros(n_t))

        # Direct sums: speeds, Lorentz factors and widths in speed (SI)
        def speed(e_ev):
            return c_l * np.sqrt(1 - (1 + q_e * e_ev / (m_e * c_l**2)) ** -2)

        gamma = 1 + q_e * energy[0] / (m_e * c_l**2)
        v_e = speed(energy[0])
        f_v = (
            vdf.data.data[0, :, 0, 0]
            * 1e12
            * v_e**2
            * (speed(energy[0] + delta_plus[0]) - speed(energy[0] - delta_minus[0]))
        )

        # Exact angular integrals over the 2 upper rings (velocity -look)
        c_a = np.cos(np.deg2rad(edges[:2]))
        c_b = np.cos(np.deg2rad(edges[1:3]))
        omega = 2 * np.pi * np.sum(c_a - c_b)
        k_z = -np.pi * np.sum(c_a**2 - c_b**2)
        k_zz = 2 * np.pi * np.sum(c_a**3 - c_b**3) / 3

        n_exp = np.sum(f_v) * omega
        f_z = np.sum(f_v * v_e) * k_z
        p2_zz = m_e * np.sum(gamma * f_v * v_e**2) * k_zz
        q_z = m_e * c_l**2 * np.sum((gamma - 1) * f_v * v_e) * k_z

        n, v, p, p2, _, h = mms.psd_moments(vdf, sc_pot)
        np.testing.assert_allclose(n.data * 1e6, n_exp, rtol=1e-10)
        np.testing.assert_allclose(v.data[:, 2] * 1e3, f_z / n_exp, rtol=1e-10)
        np.testing.assert_allclose(v.data[:, :2], 0.0, atol=1e-6)
        np.testing.assert_allclose(p2.data[:, 2, 2] * 1e-9, p2_zz, rtol=1e-10)

        # Energy flux from the heat flux and the bulk-flow terms of psd_moments
        v_z = v.data[:, 2] * 1e3
        p_zz = p.data[:, 2, 2] * 1e-9
        p_tr = np.trace(p.data, axis1=1, axis2=2) * 1e-9
        q_tot = h.data[:, 2] * 1e-3 + v_z * p_zz
        q_tot += 0.5 * v_z * (p_tr + m_e * n.data * 1e6 * v_z**2)
        np.testing.assert_allclose(q_tot, q_z, rtol=1e-10)

        # The density is the integral of the intensity, J / v dE dOmega
        j_si = flux.data.data[0, :, 0, 0] * 1e4 / (1e3 * q_e)
        n_flux = np.sum(j_si * q_e * (delta_minus[0] + delta_plus[0]) / v_e) * omega
        np.testing.assert_allclose(n.data * 1e6, n_flux, rtol=0.02)

        # The same intensities as a classical phase-space density (FPI, HPCA,
        # EIS: no relativistic attribute) give the same moments
        classical = flux.copy()
        classical.attrs = {**flux.attrs, "relativistic": False}
        classical = mms.dpf2psd(classical)
        classical.data.data *= 1e-12
        classical.data.attrs["UNITS"] = "s^3/cm^6"
        self.assertTrue(np.all(classical.data.data[..., :2] < vdf.data.data[..., :2]))
        for res, exp in zip(mms.psd_moments(classical, sc_pot), [n, v, p, p2, _, h]):
            atol = 1e-12 * np.max(np.abs(exp.data))
            np.testing.assert_allclose(res.data, exp.data, rtol=1e-10, atol=atol)

        # No relativistic option (TypeError, as any unknown option)
        with self.assertRaisesRegex(TypeError, "relativistic"):
            mms.psd_moments(vdf, sc_pot, relativistic=True)

    def test_psd_moments_relativistic_low_energy(self):
        # 1 keV protons: the relativistic moments are the classical ones (the
        # limit c -> infinity) to 1e-5
        vdf, sc_pot = self._drifting_maxwellian(1.0, 1000.0, [200.0, 150.0, -250.0])
        result = mms.psd_moments(vdf, sc_pot)
        with mock.patch.object(constants, "c", 1e3 * constants.c):
            expected = mms.psd_moments(vdf, sc_pot)

        # (the heat flux is a small difference of large terms)
        for res, exp, rtol in zip(result, expected, [1e-5] * 5 + [1e-2]):
            atol = 1e-5 * np.max(np.abs(exp.data))
            np.testing.assert_allclose(res.data, exp.data, rtol=rtol, atol=atol)
            self.assertFalse(np.array_equal(res.data, exp.data))

        # Below the spacecraft potential, as the classical moments
        sc_pot.data[:] = 50.0
        result = mms.psd_moments(vdf, sc_pot)
        with mock.patch.object(constants, "c", 1e3 * constants.c):
            expected = mms.psd_moments(vdf, sc_pot)
        np.testing.assert_allclose(result[0].data, expected[0].data, rtol=1e-5)


@ddt
class PsdRebinTestCase(unittest.TestCase):
    @data(generate_vdf(64.0, 100, (32, 32, 16), energy01=True, species="ions"))
    def test_psd_rebin_vdf_type(self, vdf):
        with self.assertRaises(TypeError):
            mms.psd_rebin(
                vdf.data,
                vdf.phi.data,
                vdf.attrs["energy0"],
                vdf.attrs["energy1"],
                vdf.attrs["esteptable"],
            )

    def test_psd_rebin_table_types(self):
        # phi, energy0, energy1 and the stepping table as numpy arrays
        vdf = generate_vdf(64.0, 10, (32, 32, 16), energy01=True, species="ions")
        args = [
            vdf,
            vdf.phi.data,
            vdf.attrs["energy0"],
            vdf.attrs["energy1"],
            vdf.attrs["esteptable"],
        ]
        for i in [1, 2, 3, 4]:
            with self.assertRaises(TypeError):
                mms.psd_rebin(*args[:i], list(args[i]), *args[i + 1 :])

    @data(generate_vdf(64.0, 100, (32, 32, 16), energy01=True, species="ions"))
    def test_psd_rebin_output(self, vdf):
        result = mms.psd_rebin(
            vdf,
            vdf.phi.data,
            vdf.attrs["energy0"],
            vdf.attrs["energy1"],
            vdf.attrs["esteptable"],
        )
        self.assertIsInstance(result[0], np.ndarray)
        self.assertEqual(len(result[0]), 50)
        self.assertIsInstance(result[1], np.ndarray)
        self.assertListEqual(list(result[1].shape), [50, 64, 32, 16])
        self.assertIsInstance(result[2], np.ndarray)
        self.assertEqual(len(result[2]), 64)
        self.assertIsInstance(result[3], np.ndarray)
        self.assertListEqual(list(result[3].shape), [50, 32])

    def test_psd_rebin_values(self):
        # 30 ms DES-like burst with alternating energy tables and f(t) = t + 1,
        # phi increasing within each pair (no wrap).
        n_t = 20
        time = np.datetime64("2020-01-01", "ns") + np.arange(n_t) * np.timedelta64(
            30, "ms"
        )
        vdf = generate_vdf(1.0, n_t, (32, 32, 16), energy01=True)
        vdf = vdf.assign_coords(time=time)
        vdf.data.data[...] = (np.arange(n_t) + 1.0)[:, None, None, None]
        phi = vdf.phi.data.astype(np.float64)
        phi[1::2] += 5.625

        time_r, vdf_r, _, _ = mms.psd_rebin(
            vdf,
            phi,
            vdf.attrs["energy0"],
            vdf.attrs["energy1"],
            vdf.attrs["esteptable"],
        )

        # Time stamps at the middle of each pair
        np.testing.assert_array_equal(time_r, time[::2] + np.timedelta64(15, "ms"))

        # Every pair is filled, including the last one. esteptable[2k] = 0 ->
        # energy0 (sample 2k) on even rows, energy1 on odd.
        expected_even = np.arange(1.0, n_t, 2)[:, None, None, None]
        expected_odd = np.arange(2.0, n_t + 1, 2)[:, None, None, None]
        np.testing.assert_array_equal(
            vdf_r[:, 0:63:2, ...],
            np.broadcast_to(expected_even, vdf_r[:, 0:63:2].shape),
        )
        np.testing.assert_array_equal(
            vdf_r[:, 1:64:2, ...], np.broadcast_to(expected_odd, vdf_r[:, 1:64:2].shape)
        )

    def test_psd_rebin_phi_relabelling(self):
        # Azimuths as in FPI burst data: the spin advances them by 2.8 deg per
        # sample, and they are labelled from one bin lower when the first one
        # would pass 11.25 deg (2015-10-30 DIS: 9.13, 20.38, ... then 0.63,
        # 11.88, ...). The rebinned samples must pair the same directions.
        n_t = 40
        d_phi = 11.25
        advance = 2.8
        vdf = generate_vdf(64.0, n_t, [32, 32, 16], energy01=True, species="ions")
        phi0 = (3.5 + advance * np.arange(n_t)) % d_phi
        phi = phi0[:, None] + d_phi * np.arange(32)[None, :]
        vdf.data.data[:] = (2.0 + np.cos(np.deg2rad(phi)))[:, None, :, None]

        wrap = phi[0:-1:2, 0] > phi[1::2, 0]
        self.assertTrue(np.any(wrap) and not np.all(wrap))

        _, vdf_r, _, phi_r = mms.psd_rebin(
            vdf,
            phi,
            vdf.attrs["energy0"],
            vdf.attrs["energy1"],
            vdf.attrs["esteptable"],
        )

        # Midpoint of the matching directions of the two samples
        np.testing.assert_allclose(phi_r, phi[0:-1:2] + advance / 2, atol=1e-4)

        # Both energy tables at a column see the same direction (to the spin
        # advance), also for relabelled pairs
        np.testing.assert_array_less(
            np.abs(vdf_r[:, 0::2] - vdf_r[:, 1::2]), np.deg2rad(advance) * 1.01
        )

    @idata(itertools.product([False, True], [0, 1]))
    @unpack
    def test_psd_rebin_energy_table_order(self, phi_wrap, first_step):
        # The lower table (energy0) must always go to the even channels,
        # whether or not phi wraps between the two samples of a pair. Each
        # sample holds a constant value, so the order does not depend on the
        # phi shift.
        n_t = 8
        vdf = generate_vdf(64.0, n_t, (32, 32, 16), energy01=True)
        step_table = (np.arange(n_t) + first_step) % 2
        vdf.data.data[...] = (np.arange(n_t) + 1.0)[:, None, None, None]
        phi = vdf.phi.data.astype(np.float64) + 5.625
        phi[1::2] += -5.625 if phi_wrap else 5.625

        _, vdf_r, energy_r, _ = mms.psd_rebin(
            vdf, phi, vdf.attrs["energy0"], vdf.attrs["energy1"], step_table
        )

        # Samples using energy0 (step 0) in the even channels, energy1 (step 1)
        # in the odd channels
        samples = np.arange(n_t).reshape(-1, 2)
        pair_steps = step_table.reshape(-1, 2)
        from_energy0 = samples[pair_steps == 0] + 1.0
        from_energy1 = samples[pair_steps == 1] + 1.0
        np.testing.assert_array_equal(vdf_r[:, 0:63:2, 0, 0].max(axis=1), from_energy0)
        np.testing.assert_array_equal(vdf_r[:, 0:63:2, 0, 0].min(axis=1), from_energy0)
        np.testing.assert_array_equal(vdf_r[:, 1:64:2, 0, 0].max(axis=1), from_energy1)
        np.testing.assert_array_equal(vdf_r[:, 1:64:2, 0, 0].min(axis=1), from_energy1)
        np.testing.assert_array_equal(energy_r[0:63:2], vdf.attrs["energy0"])

    def test_psd_rebin_channels(self):
        # Twice the channels of a table (e.g. the 15 channels kept by
        # vdf_elim); each channel holds its energy
        vdf = generate_vdf(64.0, 10, (32, 32, 16), energy01=True, species="ions")
        vdf = vdf.assign(energy=vdf.energy + 1.0)
        for key in ["energy0", "energy1"]:
            vdf.attrs[key] = vdf.attrs[key] + 1.0

        vdf.data.data[...] = vdf.energy.data[:, :, None, None]
        sub = mms.vdf_elim(vdf, [5.0, 20.0])
        n_e = sub.data.shape[1]
        self.assertLess(n_e, 32)

        _, vdf_r, energy_r, _ = mms.psd_rebin(
            sub,
            sub.phi.data,
            sub.attrs["energy0"],
            sub.attrs["energy1"],
            sub.attrs["esteptable"],
        )
        self.assertEqual(vdf_r.shape, (5, 2 * n_e, 32, 16))
        np.testing.assert_array_equal(
            vdf_r, np.broadcast_to(energy_r[None, :, None, None], vdf_r.shape)
        )

        with self.assertRaisesRegex(ValueError, "one energy per channel"):
            mms.psd_rebin(
                sub,
                sub.phi.data,
                vdf.attrs["energy0"],
                vdf.attrs["energy1"],
                sub.attrs["esteptable"],
            )


class EstimatePhaseSpeedTestCase(unittest.TestCase):
    def test_estimate_phase_speed(self):
        # Power ridge along f = v k / (2 pi), v = 20 km/s: the speed is
        # recovered and the caller's power spectrum is unchanged
        k = np.linspace(-0.3, 0.3, 121)
        freq = np.linspace(0.0, 1000.0, 201)
        k_mat, f_mat = np.meshgrid(k, freq)
        power = np.exp(-(((f_mat - 2e4 * k_mat / (2 * np.pi)) / 20.0) ** 2))
        power *= k_mat > 0
        power[50, 60] = np.nan
        power_in = power.copy()

        vph = mms.estimate_phase_speed(power, freq, k, 100.0)

        self.assertAlmostEqual(vph / 2e4, 1.0, delta=0.01)
        np.testing.assert_array_equal(power, power_in)

    def test_estimate_phase_speed_weights(self):
        # The fit is irfu-matlab's least squares weighted by
        # w = 1 + log10(P / P_max): the slope 2 pi sum(w k f) / sum(w k^2)
        # over the selected points (not scipy's sigma=w, which weights them by
        # 1 / w^2, the weakest the most)
        k = np.linspace(-0.1, 0.1, 201)
        freq = np.linspace(0.0, 4000.0, 401)
        k_mat, f_mat = np.meshgrid(k, freq)
        v_ph = 1e5
        power = np.exp(-(((f_mat - v_ph * k_mat / (2 * np.pi)) / 80.0) ** 2))
        power += 0.5 * np.exp(
            -(((f_mat - 1.4 * v_ph * k_mat / (2 * np.pi)) / 80.0) ** 2)
        )
        power *= np.exp(-(((k_mat - 0.03) / 0.03) ** 2))

        vph = mms.estimate_phase_speed(power, freq, k, 100.0)

        # The selection of the function: masked k and f, the maximum, the
        # positive k side, power > 0.3 max and v within a factor 3 of the
        # maximum's
        sel_power = power.copy()
        sel_power[:, np.abs(k) > 2 * k.max() / 3] = 0.0
        sel_power[freq < 100.0, :] = 0.0
        i_f, i_k = np.unravel_index(np.argmax(sel_power), sel_power.shape)
        v_guess = freq[i_f] / k[i_k]
        sel_power[:, k < 0.0] = 0.0
        selected = sel_power > 0.3 * sel_power.max()

        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.abs(f_mat / k_mat)

        selected &= (ratio > v_guess / 3) & (ratio < 3 * v_guess)
        weights = 1 + np.log10(sel_power[selected] / sel_power[selected].max())
        k_s = k_mat[selected]
        f_s = f_mat[selected]
        expected = 2 * np.pi * np.sum(weights * k_s * f_s) / np.sum(weights * k_s**2)

        self.assertAlmostEqual(vph / expected, 1.0, delta=1e-6)

    def test_estimate_phase_speed_negative(self):
        # Ridge along f = v k / (2 pi) with v = -20 km/s (k < 0), and a weaker
        # one of opposite sign (k > 0): the k > 0 side is left out
        k = np.linspace(-0.3, 0.3, 121)
        freq = np.linspace(0.0, 1000.0, 201)
        k_mat, f_mat = np.meshgrid(k, freq)

        def ridge(v_ph):
            return np.exp(-(((f_mat - v_ph * k_mat / (2 * np.pi)) / 20.0) ** 2))

        power = ridge(-2e4) * (k_mat < 0) + 0.5 * ridge(1e4) * (k_mat > 0)

        vph = mms.estimate_phase_speed(power, freq, k, 100.0)

        self.assertAlmostEqual(vph / -2e4, 1.0, delta=0.01)


@ddt
class FeepsActiveEyesTestCase(unittest.TestCase):
    @idata(itertools.product(["srvy", "brst"], ["electron", "ion"], ["sitl", "l2"]))
    @unpack
    def test_feeps_active_eyes_output(self, data_rate, dtype, lev):
        result = mms.feeps_active_eyes(
            {"tmmode": data_rate, "dtype": dtype, "lev": lev},
            TEST_TINT,
            random.randint(1, 4),
        )
        self.assertIsInstance(result, dict)

        result = mms.feeps_active_eyes(
            {"tmmode": data_rate, "dtype": dtype, "lev": lev},
            pyrf.iso86012datetime64(np.array(TEST_TINT)),
            str(random.randint(1, 4)),
        )
        self.assertIsInstance(result, dict)

    def test_feeps_active_eyes_time_types(self):
        # str, datetime64 and datetime.datetime give the same eyes on each side
        # of the 2017-08-16 change
        var = {"tmmode": "srvy", "dtype": "electron", "lev": "l2"}
        new = {"top": [3, 5, 9, 10, 12], "bottom": [2, 4, 5, 9, 10]}
        old = {"top": [3, 4, 5, 11, 12], "bottom": [3, 4, 5, 11, 12]}

        for start, expected in [
            ("2017-08-16T00:00:00", new),
            ("2017-08-15T23:59:00", old),
        ]:
            for t_start in [
                start,
                np.datetime64(start, "ns"),
                datetime.datetime.fromisoformat(start),
            ]:
                result = mms.feeps_active_eyes(var, [t_start, t_start], 1)
                self.assertDictEqual(result, expected)

            # The forms of time_clip, without a numpy warning (for "Z" and a
            # time series)
            for name, form in _tint_forms([start, start]).items():
                with self.subTest(form=name), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    result = mms.feeps_active_eyes(var, form, 1)
                    self.assertDictEqual(result, expected)

    def test_feeps_active_eyes_sitl(self):
        # SITL: top eyes 5, 11 and 12 only, as IDL SPEDAS and pySPEDAS (also for
        # the ions); after 2017-08-16 in survey, those of them that are active,
        # sorted
        for dtype in ["electron", "ion"]:
            var = {"tmmode": "srvy", "dtype": dtype, "lev": "sitl"}
            result = mms.feeps_active_eyes(var, ["2017-08-01", "2017-08-02"], 1)
            self.assertDictEqual(result, {"top": [5, 11, 12], "bottom": []})

        tint = ["2019-01-01", "2019-01-02"]
        for mms_id, dtype, top in [
            (1, "electron", [5, 12]),
            (2, "electron", [5, 11]),
            (4, "electron", [5, 11]),
            (1, "ion", []),
        ]:
            var = {"tmmode": "srvy", "dtype": dtype, "lev": "sitl"}
            result = mms.feeps_active_eyes(var, tint, mms_id)
            self.assertListEqual(result["top"], top)
            self.assertListEqual(result["bottom"], [])


def _feeps_omni_4sc(values, energies=None):
    # Omni spectra of the 4 spacecraft (3 channels, 4 times), one constant per
    # spacecraft (NaN for no data), with their mmsId
    time = generate_timeline(1.0, 4)
    out = []
    for i, value in enumerate(values):
        if energies is None:
            energy = np.array([50.0, 70.0, 100.0])
        else:
            energy = energies[i]

        energy = xr.DataArray(energy, dims="energy", attrs={"UNITS": "keV"})
        out.append(
            xr.DataArray(
                np.full((4, 3), value),
                coords=[time, energy],
                dims=["time", "energy"],
                attrs={"mmsId": i + 1, "species": "e"},
            )
        )
    return out


class FeepsAvg4scTestCase(unittest.TestCase):
    def test_feeps_avg_4sc_nan(self):
        # Spacecraft at 1, 2 and 4 and one without data: 7 / 3; a time without
        # data on any spacecraft gives NaN without warning
        omni = _feeps_omni_4sc([1.0, 2.0, 4.0, np.nan])
        for b in omni:
            b.data[2] = np.nan

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = mms.feeps_avg_4sc(tuple(omni))

        expected = np.full((4, 3), 7.0 / 3.0)
        expected[2] = np.nan
        np.testing.assert_allclose(result.data, expected)
        self.assertEqual(result.attrs["mmsId"], "4sc_avg")
        self.assertEqual(omni[0].attrs["mmsId"], 1)

    def test_feeps_avg_4sc_method(self):
        # Spacecraft at 1, 2 and 4 and one without data
        omni = _feeps_omni_4sc([1.0, 2.0, 4.0, np.nan])
        omni[0].data[2] = np.nan

        for m, expected in [
            ("mean", 7.0 / 3.0),
            ("sum", 7.0),
            ("quadrature", np.sqrt(21.0) / 3.0),
        ]:
            result = mms.feeps_avg_4sc(omni, method=m)
            np.testing.assert_allclose(result.data[[0, 1, 3]], expected)

        # A time with one spacecraft less
        np.testing.assert_allclose(mms.feeps_avg_4sc(omni, method="sum").data[2], 6.0)

        # The energies in keV, as those of the spacecraft
        self.assertEqual(result.energy.attrs["UNITS"], "keV")

        # Default from the units of the first spacecraft
        omni[0].attrs["units_name"] = "counts"
        np.testing.assert_allclose(mms.feeps_avg_4sc(omni).data[0], 7.0)
        omni[0].attrs["units_name"] = "fluxerr"
        np.testing.assert_allclose(mms.feeps_avg_4sc(omni).data[0], np.sqrt(21.0) / 3.0)

        # The spacecraft without data at all: NaN, also for the sum
        nan = _feeps_omni_4sc([np.nan] * 4)
        self.assertTrue(np.isnan(mms.feeps_avg_4sc(nan, method="sum").data).all())

        with self.assertRaisesRegex(ValueError, "method"):
            mms.feeps_avg_4sc(omni, method="median")

    @staticmethod
    def _omni(time, data, mms_id):
        energy = np.array([50.0, 70.0])
        return xr.DataArray(
            np.tile(np.asarray(data, dtype=np.float64)[:, None], (1, 2)),
            coords=[time, energy],
            dims=["time", "energy"],
            attrs={"mmsId": mms_id},
        )

    def test_feeps_avg_4sc_gaps(self):
        # MMS1, 3 and 4 at 1; MMS2 at 10, a gap of 100 samples, then 30, and
        # MMS4 stopping early: a spacecraft without data is left out (no
        # filling of the gap or extrapolation past the end)
        time = generate_timeline(0.05, 200)
        ones = np.ones(200)
        mms2 = np.r_[np.full(50, 10.0), np.full(50, 30.0)]
        keep = np.r_[0:50, 150:200]
        omni = [
            self._omni(time, ones, 1),
            self._omni(time[keep], mms2, 2),
            self._omni(time, ones, 3),
            self._omni(time[:120], ones[:120], 4),
        ]
        result = mms.feeps_avg_4sc(omni)

        np.testing.assert_allclose(result.data[[0, 49], 0], 13.0 / 4.0)
        np.testing.assert_allclose(result.data[[50, 100, 149], 0], 1.0)
        np.testing.assert_allclose(result.data[[150, 199], 0], 32.0 / 3.0)

    def test_feeps_avg_4sc_offset_times(self):
        # Continuous data on offset times: interpolated; next to a
        # gap and after the end, the nearest sample (not a value interpolated
        # across the gap), within half a sampling period
        time = generate_timeline(0.05, 20)
        shift = np.timedelta64(6, "s")  # 0.3 sampling period
        ramp = np.arange(20, dtype=np.float64)
        omni = [self._omni(time, np.zeros(20), i) for i in [1, 3, 4]]
        mms2 = self._omni(time - shift, 4.0 * ramp, 2)
        result = mms.feeps_avg_4sc([omni[0], mms2, omni[1], omni[2]])

        # MMS2 at t is 4 (t + 0.3 period) / period: interpolated; the last
        # time is 0.3 period after MMS2's last sample: that sample (not
        # extrapolated, 19.3)
        np.testing.assert_allclose(result.data[:-1, 0], (4.0 * ramp[:-1] + 1.2) / 4.0)
        self.assertAlmostEqual(result.data[-1, 0], 19.0)

        # MMS2 without samples 10 to 14: 0.3 period after its sample 9, then
        # the gap: sample 9 (not interpolated towards sample 15, 9.3), the gap
        # without MMS2, interpolated again from sample 15
        keep = np.r_[0:10, 15:20]
        mms2 = self._omni(time[keep] - shift, 4.0 * ramp[keep], 2)
        result = mms.feeps_avg_4sc([omni[0], mms2, omni[1], omni[2]])
        self.assertAlmostEqual(result.data[9, 0], 9.0)
        np.testing.assert_allclose(result.data[10:15, 0], 0.0)
        self.assertAlmostEqual(result.data[15, 0], 15.3)

    def test_feeps_avg_4sc_combined_energies(self):
        # Output channel 0 = channel 1 of MMS1 and channel 2 of MMS2 (MMS3 and
        # MMS4 left out), channels 1 and 2 = the same channel on all
        energies = [np.array([50.0, 70.0, 100.0]), np.array([40.0, 54.0, 80.0])] * 2
        omni = _feeps_omni_4sc([1.0, 2.0, 4.0, 8.0], energies)
        combined = {0: [1, 2, None, None], 1: [2, 3, 2, 3], 2: [3, 3, 3, 3]}

        result = mms.feeps_avg_4sc(omni, combined_energies=combined)

        np.testing.assert_allclose(result.data[0], [1.5, 15.0 / 4.0, 15.0 / 4.0])
        np.testing.assert_allclose(result.energy.data, [52.0, 75.0, 90.0])

    def test_feeps_avg_4sc_pad(self):
        # PADs (time, theta) of the 4 spacecraft, one without data
        time = generate_timeline(1.0, 4)
        theta = 8.18 + 16.36 * np.arange(11)
        pads = [
            xr.DataArray(
                np.full((4, 11), value),
                coords=[time, theta],
                dims=["time", "theta"],
                attrs={"mmsId": i + 1, "probe": i + 1, "mms": i + 1, "MMS": i + 1},
            )
            for i, value in enumerate([1.0, 2.0, 4.0, np.nan])
        ]

        result = mms.feeps_avg_4sc(pads, flag="pad")

        np.testing.assert_allclose(result.data, np.full((4, 11), 7.0 / 3.0))
        np.testing.assert_array_equal(result.theta.data, theta)
        for key in ["mmsId", "probe", "mms", "MMS"]:
            self.assertEqual(result.attrs[key], "4sc_avg")

    def test_feeps_avg_4sc_input(self):
        with self.assertRaises(TypeError):
            mms.feeps_avg_4sc(_feeps_omni_4sc([1.0, 2.0])[0])

        with self.assertRaises(TypeError):
            mms.feeps_avg_4sc(_feeps_omni_4sc([1.0, 2.0]), combined_energies=[[1, 1]])

        # Datasets give a TypeError
        omni = [b.to_dataset(name="omni") for b in _feeps_omni_4sc([1.0, 2.0])]
        with self.assertRaisesRegex(TypeError, "DataArray"):
            mms.feeps_avg_4sc(omni)

        with self.assertRaises(ValueError):
            mms.feeps_avg_4sc(_feeps_omni_4sc([1.0, 2.0]), flag="gpd")

    def test_feeps_avg_4sc_pad_bins(self):
        # PADs of different pitch-angle bins (averaged by bin index)
        time = generate_timeline(1.0, 4)
        pads = [
            xr.DataArray(
                np.ones((4, n_pa)),
                coords=[time, (np.arange(n_pa) + 0.5) * 180.0 / n_pa],
                dims=["time", "theta"],
            )
            for n_pa in [11, 11, 12, 11]
        ]

        with self.assertRaisesRegex(ValueError, "pitch-angle bins"):
            mms.feeps_avg_4sc(pads, flag="pad")

        result = mms.feeps_avg_4sc([pads[0], pads[1], pads[3]], flag="pad")
        np.testing.assert_array_equal(result.data, 1.0)
        self.assertNotIn("mmsId", result.attrs)  # none in the inputs


@ddt
class FeepsCorrectEnergiesTestCase(unittest.TestCase):
    @idata(itertools.product(["srvy", "brst"], ["electron", "ion"]))
    @unpack
    def test_feeps_correct_energies_output(self, data_rate, dtype):
        # Generate fake FEEPS data
        feeps_alle = generate_feeps(
            64.0, 100, data_rate, dtype, "l2", "flux", random.randint(1, 4)
        )

        result = mms.feeps_correct_energies(feeps_alle)
        self.assertIsInstance(result, xr.Dataset)

    def test_feeps_correct_energies_values(self):
        # Energies from the table, the loader's dimension names kept, and the
        # caller's attrs left alone
        feeps_alle = generate_feeps(64.0, 10, "brst", "electron", "l2", "flux", 2)
        attrs = dict(feeps_alle.attrs)

        result = mms.feeps_correct_energies(feeps_alle)
        result.attrs["new"] = 1

        self.assertTupleEqual(result["top-1"].dims, ("time", "energy_top-1"))
        np.testing.assert_array_equal(
            result["energy_top-1"].data, mms.feeps_energy_table(2, "top", 1)
        )
        self.assertDictEqual(feeps_alle.attrs, attrs)

        # Already split (15 channels): clear error
        split, _ = mms.feeps_split_integral_ch(feeps_alle)
        with self.assertRaisesRegex(ValueError, "feeps_split_integral_ch"):
            mms.feeps_correct_energies(split)


class FeepsCorrectionsTestCase(unittest.TestCase):
    def test_feeps_corrections(self):
        # MMS2 ions in 2017: zero-gain and bad eye bottom-7, bad channels
        feeps_alle = generate_feeps(64.0, 100, "brst", "ion", "l2", "flux", 2)
        time = feeps_alle.time.data
        time = time - time[0] + np.datetime64("2017-07-11T22:00:00", "ns")
        feeps_alle = feeps_alle.assign_coords(time=time)
        feeps_alle["spinsectnum"].data = np.arange(100) % 64
        feeps_ref = feeps_alle.copy(deep=True)

        result = mms.feeps_corrections(feeps_alle)

        # The chain of IDL SPEDAS mms_load_feeps
        expected = mms.feeps_correct_energies(feeps_ref)
        expected = mms.feeps_flat_field_corrections(expected)
        expected = mms.feeps_remove_bad_data(expected)
        expected, _ = mms.feeps_split_integral_ch(expected)
        expected = mms.feeps_remove_sun(expected)
        xr.testing.assert_identical(result, expected)

        self.assertEqual(result["top-6"].shape, (100, 15))
        self.assertIn("energy_top-6", result["top-6"].dims)
        self.assertTrue(np.isnan(result["bottom-7"].data).all())
        self.assertTrue(np.isfinite(result["top-6"].data[:, 1:]).any())
        xr.testing.assert_identical(feeps_alle, feeps_ref)

    def test_feeps_corrections_units(self):
        # The corrections of the intensities apply unchanged to the counts and
        # the intensity errors: the same NaN, the intensity per count and the
        # relative errors unchanged on the channels kept
        flux = generate_feeps(64.0, 100, "brst", "ion", "l2", "flux", 2)
        time = flux.time.data - flux.time.data[0]
        flux = flux.assign_coords(time=time + np.datetime64("2017-07-11T22:00", "ns"))
        flux["spinsectnum"].data = np.arange(100) % 64
        counts = flux.copy(deep=True)
        errors = flux.copy(deep=True)
        eyes = list(filter(lambda x: x[:3] in ["top", "bot"], flux))
        for k in eyes:
            counts[k] = flux[k] * 0 + np.arange(1, 17)
            errors[k] = flux[k] / np.sqrt(counts[k])
        counts.attrs["units_name"], errors.attrs["units_name"] = "counts", "fluxerr"

        result = [mms.feeps_corrections(d) for d in [flux, counts, errors]]

        for k in eyes:
            j_c, n_c, dj_c = (r[k].data for r in result)
            np.testing.assert_array_equal(np.isnan(n_c), np.isnan(j_c))
            np.testing.assert_array_equal(np.isnan(dj_c), np.isnan(j_c))
            ok = np.isfinite(j_c)
            np.testing.assert_allclose(
                (j_c / n_c)[ok], (flux[k].data / counts[k].data)[:, :-1][ok]
            )
            np.testing.assert_allclose(
                (dj_c / j_c)[ok], (1 / np.sqrt(counts[k].data))[:, :-1][ok]
            )

        # Bad eye, sunlight and bad channels removed from all units
        self.assertTrue(np.isnan(result[1]["bottom-7"].data).all())
        self.assertTrue(np.isnan(result[2]["bottom-7"].data).all())


@ddt
class FeepsFlatFieldCorrectionsTestCase(unittest.TestCase):
    @idata(itertools.product(["srvy", "brst"], ["electron", "ion"]))
    @unpack
    def test_feeps_flat_field_corrections_output(self, data_rate, dtype):
        # Generate fake FEEPS data
        feeps_alle = generate_feeps(
            64.0, 100, data_rate, dtype, "l2", "flux", random.randint(1, 4)
        )

        result = mms.feeps_flat_field_corrections(feeps_alle)
        self.assertIsInstance(result, xr.Dataset)

    def test_feeps_flat_field_corrections_units(self):
        # The gains apply to every unit, as IDL SPEDAS (counts and intensity
        # errors included): the one-count level (intensity / counts) and the
        # relative error are unchanged
        flux = generate_feeps(64.0, 100, "brst", "ion", "l2", "flux", 1)
        counts = flux.copy(deep=True)
        errors = flux.copy(deep=True)
        for k in filter(lambda x: x[:3] in ["top", "bot"], flux):
            counts[k] = flux[k] * 0 + np.arange(1, 17)
            errors[k] = flux[k] / np.sqrt(counts[k])
        counts.attrs["units_name"], errors.attrs["units_name"] = "counts", "fluxerr"

        result = [mms.feeps_flat_field_corrections(d) for d in [flux, counts, errors]]

        for k in filter(lambda x: x[:3] in ["top", "bot"], flux):
            np.testing.assert_allclose(
                result[0][k].data / result[1][k].data, flux[k].data / counts[k].data
            )
            np.testing.assert_allclose(
                result[2][k].data / result[0][k].data, errors[k].data / flux[k].data
            )

    @idata(range(1, 5))
    def test_feeps_flat_field_corrections_values(self, mms_id):
        feeps_alle = generate_feeps(64.0, 100, "brst", "ion", "l2", "flux", mms_id)
        feeps_ref = feeps_alle.copy(deep=True)

        result = mms.feeps_flat_field_corrections(feeps_alle)

        # Each eye is scaled by its gain (1 if not in the table), and the eyes
        # with a gain of 0 are NaN
        for k in filter(lambda x: x[:3] in ["top", "bot"], feeps_ref):
            sensor, eye = k.split("-")
            gain = g_corr.get(f"mms{mms_id}-{sensor[:3]}{int(eye)}", 1.0)

            if gain == 0:
                gain = np.nan

            np.testing.assert_array_equal(result[k].data, feeps_ref[k].data * gain)
            self.assertDictEqual(result[k].attrs, feeps_ref[k].attrs)

        self.assertDictEqual(result.attrs, feeps_ref.attrs)

        # The caller's data must not be changed
        xr.testing.assert_identical(feeps_alle, feeps_ref)


@ddt
class FeepsOmniTestCase(unittest.TestCase):
    @idata(itertools.product(["srvy", "brst"], ["electron", "ion"]))
    @unpack
    def test_feeps_omni_output(self, data_rate, dtype):
        # Generate fake FEEPS data
        feeps_alle = generate_feeps(
            64.0, 100, data_rate, dtype, "l2", "flux", random.randint(1, 4)
        )
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)

        result = mms.feeps_omni(feeps_alle)
        self.assertIsInstance(result, xr.DataArray)

    @data("l2", "sitl")
    def test_feeps_omni_energy_check(self, lev):
        # mms1 electron omni energies
        energies = np.array(
            [33.2, 51.9, 70.6, 89.4, 107.1, 125.2, 146.5, 171.3]
            + [200.2, 234.0, 273.4, 319.4, 373.2, 436.0, 509.2]
        )
        energies += 14.0
        time = generate_timeline(64.0, 10)

        # 4 eyes at 1, top-2 at 3 with channel 3 20 % off and channel 4 5 % off,
        # bottom-1 with NaN energies
        eye_energies = {k: energies.copy() for k in ["top-1", "top-2", "bottom-1"]}
        eye_energies["top-2"][3] *= 1.2
        eye_energies["top-2"][4] *= 1.05
        eye_energies["bottom-1"][:] = np.nan
        eye_energies["bottom-2"] = energies.copy()

        feeps_dict = {}
        for k, e_eye in eye_energies.items():
            if k == "top-2":
                value = 3.0
            else:
                value = 1.0

            feeps_dict[k] = xr.DataArray(
                np.full((len(time), len(energies)), value),
                coords=[time, e_eye],
                dims=["time", f"energy-{k}"],
                attrs={"UNITS": "1/(cm^2 s sr keV)"},
            )

        feeps_alle = xr.Dataset(feeps_dict)
        feeps_alle.attrs = {
            "tmmode": "brst",
            "dtype": "electron",
            "lev": lev,
            "units_name": "flux",
            "species": "e",
            "mmsId": 1,
        }

        result = mms.feeps_omni(feeps_alle)
        np.testing.assert_allclose(result.energy.data, energies)

        # Channel 3 of top-2 is averaged only without the check (SITL), the
        # other channels of top-2 and the NaN-energy eye are always averaged
        expected = np.full(len(energies), 1.5)
        if lev != "sitl":
            expected[3] = 1.0

        np.testing.assert_allclose(result.data, np.tile(expected, (len(time), 1)))

    def test_feeps_omni_method(self):
        # Mean (intensities), sum (counts) or quadrature (errors) of the eyes,
        # NaN eyes left out, by default from the units; the factor of the
        # spacecraft (0.84 for MMS1 ions) whatever the method
        feeps_alle = generate_feeps(64.0, 10, "brst", "ion", "l2", "flux", 1)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        eyes = [k for k in feeps_alle if k.startswith(("top", "bottom"))]
        values = np.arange(1.0, len(eyes) + 1)
        for k, value in zip(eyes, values):
            feeps_alle[k].data[:] = value
        feeps_alle[eyes[0]].data[0] = np.nan
        feeps_alle = feeps_alle.assign_coords(
            {
                feeps_alle[k].dims[1]: mms.feeps_omni(feeps_alle).energy.data
                for k in eyes
            }
        )

        expected = {
            "mean": [values[1:].mean(), values.mean()],
            "sum": [values[1:].sum(), values.sum()],
            "quadrature": [
                np.sqrt(np.sum(values[1:] ** 2)) / (len(values) - 1),
                np.sqrt(np.sum(values**2)) / len(values),
            ],
        }
        for method, (first, other) in expected.items():
            with self.subTest(method=method):
                result = mms.feeps_omni(feeps_alle, method=method)
                np.testing.assert_allclose(result.data[0], 0.84 * first)
                np.testing.assert_allclose(result.data[1:], 0.84 * other)

        for units_name, method in [("counts", "sum"), ("fluxerr", "quadrature")]:
            with self.subTest(units_name=units_name):
                inp = feeps_alle.assign_attrs(units_name=units_name)
                xr.testing.assert_identical(
                    mms.feeps_omni(inp), mms.feeps_omni(inp, method=method)
                )

        feeps_alle[eyes[0]].data[:] = np.nan
        for k in eyes[1:]:
            feeps_alle[k].data[0] = np.nan
        for method in expected:
            with self.subTest(method=method, eyes="none"):
                result = mms.feeps_omni(feeps_alle, method=method)
                self.assertTrue(np.isnan(result.data[0]).all())

        with self.assertRaisesRegex(ValueError, "method"):
            mms.feeps_omni(feeps_alle, method="median")

    def test_feeps_omni_unsplit(self):
        # Unsplit eyes (16 channels) are rejected
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 1)

        with self.assertRaisesRegex(ValueError, "feeps_split_integral_ch"):
            mms.feeps_omni(feeps_alle)


def _feeps_split(data_rate, dtype, mms_id):
    # Fake FEEPS data, integral channel split, on channels of 40 to 600 keV (the
    # generated energies are outside the default range of feeps_pad)
    feeps_alle = generate_feeps(64.0, 100, data_rate, dtype, "l2", "flux", mms_id)
    feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
    energy = np.linspace(40.0, 600.0, feeps_alle.sizes["energy"])
    return feeps_alle.assign_coords(energy=energy)


@ddt
class FeepsPadTestCase(unittest.TestCase):
    @idata(itertools.product(["srvy", "brst"], ["electron", "ion"]))
    @unpack
    def test_feeps_pad_ouput(self, data_rate, dtype):
        feeps_alle = _feeps_split(data_rate, dtype, random.randint(1, 4))

        result = mms.feeps_pad(feeps_alle, generate_ts(64.0, 100, tensor_order=1))
        self.assertIsInstance(result, xr.DataArray)
        self.assertTrue(np.isfinite(result.data).any())

    def test_feeps_pad_no_channel(self):
        # No channel in the energy range (the generated energies): NaN PAD,
        # with a warning
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 1)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)

        with self.assertWarnsRegex(UserWarning, "No FEEPS energy channel"):
            result = mms.feeps_pad(feeps_alle, generate_ts(64.0, 100, tensor_order=1))

        self.assertTrue(np.isnan(result.data).all())

    def test_feeps_pad_missing_eye(self):
        # An active eye missing from the dataset is left out, as an eye
        # without data
        feeps_alle = _feeps_split("brst", "electron", 1)
        b_xyz = generate_ts(64.0, 100, tensor_order=1)
        without = feeps_alle.drop_vars("top-2")
        feeps_alle["top-2"] = feeps_alle["top-2"] * np.nan

        xr.testing.assert_identical(
            mms.feeps_pad(without, b_xyz), mms.feeps_pad(feeps_alle, b_xyz)
        )

    def test_feeps_pad_input_unchanged(self):
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 1)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        energy = np.linspace(40.0, 600.0, feeps_alle.sizes["energy"])
        feeps_alle = feeps_alle.assign_coords(energy=energy)

        # Integer counts with a whole eye at zero
        for k in feeps_alle:
            if k.startswith(("top", "bottom")):
                counts = np.round(100 * feeps_alle[k].data).astype(np.int64)
                feeps_alle[k] = feeps_alle[k].copy(data=counts)

        feeps_alle["top-2"].data[:] = 0
        feeps_ref = feeps_alle.copy(deep=True)

        result = mms.feeps_pad(feeps_alle, generate_ts(64.0, 100, tensor_order=1))
        self.assertEqual(result.dtype, np.float64)
        self.assertTrue(np.isfinite(result.data).all())
        self.assertEqual(result.attrs["energy_range"], [70.0, 600.0])

        # The caller's data and attrs are left alone (no NaN for the zeros, no
        # energy_range)
        xr.testing.assert_identical(feeps_alle, feeps_ref)

    def test_feeps_pad_cdf_angles(self):
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 1)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        energy = np.linspace(40.0, 600.0, feeps_alle.sizes["energy"])
        feeps_alle = feeps_alle.assign_coords(energy=energy)

        # CDF pitch angles at 10 degrees, one eye with the fill value
        pitch_angle = np.full((feeps_alle.sizes["time"], 18), 10.0)
        pitch_angle[:, 0] = -2147483648
        feeps_alle["pitch_angle"] = (["time", "eye"], pitch_angle)

        b_bcs = generate_ts(64.0, 100, tensor_order=1)
        result = mms.feeps_pad(feeps_alle, b_bcs)

        # Burst: the CDF angles are used, 10 +/- 21.4 degrees covers the first
        # two bins only
        self.assertTrue(np.isfinite(result.data[:, :2]).all())
        self.assertTrue(np.isnan(result.data[:, 2:]).all())

        # Angles from B on request, and always in survey
        result_b = mms.feeps_pad(feeps_alle, b_bcs, angles_from_bfield=True)
        feeps_alle.attrs["tmmode"] = "srvy"
        result_srvy = mms.feeps_pad(feeps_alle, b_bcs)
        expected = mms.feeps_pad(feeps_alle.drop_vars("pitch_angle"), b_bcs)
        xr.testing.assert_allclose(result_srvy, expected)
        self.assertFalse(np.isnan(result_b.data[:, 2:]).all())

    def test_feeps_pad_options(self):
        feeps_alle = generate_feeps(64.0, 20, "brst", "electron", "l2", "flux", 1)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        energy = np.linspace(40.0, 600.0, feeps_alle.sizes["energy"])
        feeps_alle = feeps_alle.assign_coords(energy=energy)
        feeps_alle["pitch_angle"] = (
            ["time", "eye"],
            np.full((feeps_alle.sizes["time"], 18), 10.0),
        )
        for eye in filter(lambda x: x.startswith(("top", "bottom")), feeps_alle):
            feeps_alle[eye].attrs["UNITS"] = "counts/s"
        b_bcs = generate_ts(64.0, 20, tensor_order=1)

        # bin_size not dividing 180: bins of 25 degrees from 0 up to 175, as
        # IDL SPEDAS and pyspedas
        result = mms.feeps_pad(feeps_alle, b_bcs, bin_size=25.0, energy=[32.0, 600.0])
        np.testing.assert_allclose(result.theta.data, 12.5 + 25.0 * np.arange(7))
        self.assertTrue(np.isfinite(result.data[:, :2]).all())
        self.assertTrue(np.isnan(result.data[:, 2:]).all())

        # 32 keV accepted, units of the input (count rate)
        self.assertEqual(result.attrs["UNITS"], "counts/s")

        with self.assertRaises(ValueError):
            mms.feeps_pad(feeps_alle, b_bcs, energy=[20.0, 600.0])

        with self.assertWarns(UserWarning):
            result = mms.feeps_pad(feeps_alle, b_bcs, energy=[700.0, 800.0])
        self.assertTrue(np.isnan(result.data).all())

        feeps_alle.attrs["tmmode"] = "fast"
        with self.assertRaises(ValueError):
            mms.feeps_pad(feeps_alle, b_bcs)

    def test_feeps_pad_unsplit(self):
        # Unsplit eyes (16 channels) are rejected: the integral channel is not
        # averaged
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 1)

        with self.assertRaisesRegex(ValueError, "feeps_split_integral_ch"):
            mms.feeps_pad(feeps_alle, generate_ts(64.0, 100, tensor_order=1))

    def test_feeps_pad_values(self):
        feeps_alle = generate_feeps(64.0, 20, "brst", "electron", "l2", "flux", 1)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        energy = np.linspace(40.0, 600.0, feeps_alle.sizes["energy"])
        feeps_alle = feeps_alle.assign_coords(energy=energy)

        # top-1 at 10 and top-2 at 30 degrees, the other eyes are filled
        pitch_angle = np.full((feeps_alle.sizes["time"], 18), -2147483648.0)
        pitch_angle[:, :2] = [10.0, 30.0]
        feeps_alle["pitch_angle"] = (["time", "eye"], pitch_angle)
        feeps_alle["top-1"].data[:] = 2.0
        feeps_alle["top-2"].data[:] = 4.0
        feeps_alle["top-2"].data[0, :] = np.nan

        result = mms.feeps_pad(feeps_alle, generate_ts(64.0, 20, tensor_order=1))

        # +/- 21.4 degrees: top-1 covers the bins 0-1, top-2 the bins 0-3
        expected = np.full((20, 11), np.nan)
        expected[:, :2], expected[:, 2:4] = 3.0, 4.0
        expected[0, :2], expected[0, 2:4] = 2.0, np.nan  # top-2 NaN
        np.testing.assert_allclose(result.data, expected)

    def test_feeps_pad_method(self):
        feeps_alle = generate_feeps(64.0, 20, "brst", "electron", "l2", "flux", 1)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        energy = np.linspace(40.0, 600.0, feeps_alle.sizes["energy"])
        feeps_alle = feeps_alle.assign_coords(energy=energy)

        # top-1 at 10 and top-2 at 30 degrees, the other eyes are filled; 14
        # channels from 70 keV
        pitch_angle = np.full((feeps_alle.sizes["time"], 18), -2147483648.0)
        pitch_angle[:, :2] = [10.0, 30.0]
        feeps_alle["pitch_angle"] = (["time", "eye"], pitch_angle)
        feeps_alle["top-1"].data[:] = 2.0
        feeps_alle["top-2"].data[:] = 4.0
        feeps_alle["top-2"].data[0, :] = np.nan
        feeps_alle["top-2"].data[1, :] = 0.0
        b_bcs = generate_ts(64.0, 20, tensor_order=1)

        result = {
            m: mms.feeps_pad(feeps_alle, b_bcs, method=m).data
            for m in ["mean", "sum", "quadrature"]
        }

        # Channels then eyes (top-1 in the bins 0-1, top-2 in the bins 0-3)
        expected = {m: np.full((20, 11), np.nan) for m in result}
        expected["mean"][:, :2], expected["mean"][:, 2:4] = 3.0, 4.0
        expected["sum"][:, :2], expected["sum"][:, 2:4] = 84.0, 56.0
        quad_1 = 2.0 / np.sqrt(14)
        quad_2 = 4.0 / np.sqrt(14)
        expected["quadrature"][:, :2] = np.sqrt(quad_1**2 + quad_2**2) / 2
        expected["quadrature"][:, 2:4] = quad_2

        # top-2 NaN at the first time; at the second, its zeros are left out
        # of the mean and the quadrature (as IDL SPEDAS), summed as counts
        for m, value in [("mean", 2.0), ("sum", 28.0), ("quadrature", quad_1)]:
            expected[m][:2, :2], expected[m][:2, 2:4] = value, np.nan
        expected["sum"][1, 2:4] = 0.0

        for m in result:
            np.testing.assert_allclose(result[m], expected[m])

        # Default from the units of the eyes
        for units, m in [("counts", "sum"), ("fluxerr", "quadrature")]:
            feeps_alle.attrs["units_name"] = units
            np.testing.assert_array_equal(
                mms.feeps_pad(feeps_alle, b_bcs).data, result[m]
            )

        with self.assertRaisesRegex(ValueError, "method"):
            mms.feeps_pad(feeps_alle, b_bcs, method="median")

    def test_feeps_pad_integral(self):
        feeps_alle = _feeps_split("brst", "electron", 1)
        energy = feeps_alle.energy.data

        # top-1 at 10 and top-2 at 30 degrees, the other eyes are filled; 14
        # channels from 80 keV, 20 keV wide for top-1, 30 keV for top-2
        pitch_angle = np.full((feeps_alle.sizes["time"], 18), -2147483648.0)
        pitch_angle[:, :2] = [10.0, 30.0]
        feeps_alle["pitch_angle"] = (["time", "eye"], pitch_angle)
        eyes = [k for k in feeps_alle if k.startswith(("top", "bottom"))]
        for eye in eyes:
            upper = energy + 10.0 + 10.0 * (eye == "top-2")
            feeps_alle = feeps_alle.assign_coords(
                {
                    f"energy_lower_bound_{eye}": ("energy", energy - 10.0),
                    f"energy_upper_bound_{eye}": ("energy", upper),
                }
            )
            feeps_alle[eye].attrs["UNITS"] = "1/(cm^2 s sr keV)"
        feeps_alle["top-1"].data[:] = 2.0
        feeps_alle["top-2"].data[:] = 4.0
        feeps_alle["top-2"].data[0, :] = np.nan
        feeps_alle["top-2"].data[1, :] = 0.0
        b_bcs = generate_ts(64.0, 100, tensor_order=1)

        result = mms.feeps_pad(feeps_alle, b_bcs, method="integral")

        # 2 x 20 x 14 = 560 (top-1, bins 0-1), 4 x 30 x 14 = 1680 (top-2,
        # bins 0-3); top-2 NaN at the first time, 0 at the second (counted)
        expected = np.full((100, 11), np.nan)
        expected[:, :2], expected[:, 2:4] = 1120.0, 1680.0
        expected[0, :2], expected[0, 2:4] = 560.0, np.nan
        expected[1, :2], expected[1, 2:4] = 280.0, 0.0
        np.testing.assert_allclose(result.data, expected)
        self.assertEqual(result.attrs["UNITS"], "1/(cm^2 s sr)")

        # No channel in the range: NaN, not 0
        with self.assertWarns(UserWarning):
            empty = mms.feeps_pad(
                feeps_alle, b_bcs, energy=[700.0, 800.0], method="integral"
            )
        self.assertTrue(np.all(np.isnan(empty.data)))

        with self.assertRaisesRegex(ValueError, "energy bounds"):
            mms.feeps_pad(
                feeps_alle.drop_vars("energy_upper_bound_top-1"),
                b_bcs,
                method="integral",
            )

        feeps_alle["top-1"].attrs["UNITS"] = "counts"
        with self.assertRaisesRegex(ValueError, "flux per keV"):
            mms.feeps_pad(feeps_alle, b_bcs, method="integral")

    def test_feeps_pad_nan_energies(self):
        feeps_alle = generate_feeps(64.0, 20, "brst", "electron", "l2", "flux", 1)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        energy = np.linspace(40.0, 600.0, feeps_alle.sizes["energy"])
        feeps_alle = feeps_alle.assign_coords(energy=energy)

        pitch_angle = np.full((feeps_alle.sizes["time"], 18), -2147483648.0)
        pitch_angle[:, :2] = [10.0, 30.0]
        feeps_alle["pitch_angle"] = (["time", "eye"], pitch_angle)
        feeps_alle["top-1"].data[:] = 2.0
        feeps_alle["top-2"].data[:] = 4.0

        # top-1 without energy calibration (NaN energies) is left out
        top_1 = feeps_alle["top-1"].rename(energy="energy_top-1")
        feeps_alle["top-1"] = top_1.assign_coords(
            {"energy_top-1": np.full(len(energy), np.nan)}
        )

        b_bcs = generate_ts(64.0, 20, tensor_order=1)
        result = mms.feeps_pad(feeps_alle, b_bcs)

        expected = np.full((20, 11), np.nan)
        expected[:, :4] = 4.0
        np.testing.assert_array_equal(result.data, expected)

        feeps_alle.attrs["dtype"] = "proton"
        with self.assertRaisesRegex(ValueError, "Invalid species"):
            mms.feeps_pad(feeps_alle, b_bcs)


def _spin_avg_case(dim, values):
    # 3 samples of a partial spin, 5 spins of 8 sectors, 4 samples of a partial
    # spin, with the data equal to the spin number (0 to 6)
    spin_sectors = np.hstack([[5, 6, 7], np.tile(np.arange(8), 5), [0, 1, 2, 3]])
    spin = np.hstack([[0] * 3, np.repeat(np.arange(1, 6), 8), [6] * 4]).astype(float)
    time = generate_timeline(0.4, len(spin))
    data = np.tile(spin[:, None], (1, len(values)))
    out = xr.DataArray(
        data, coords=[time, values], dims=["time", dim], attrs={"mmsId": 1}
    )
    return spin_sectors, out


@ddt
class FeepsPadSpinAvgTestCase(unittest.TestCase):
    @idata(itertools.product(["srvy", "brst"], ["electron", "ion"]))
    @unpack
    def test_feeps_pad_spin_avg(self, data_rate, dtype):
        feeps_alle = _feeps_split(data_rate, dtype, random.randint(1, 4))

        feeps_pad = mms.feeps_pad(feeps_alle, generate_ts(64.0, 100, tensor_order=1))
        result = mms.feeps_pad_spin_avg(feeps_pad, feeps_alle.spinsectnum)
        self.assertIsInstance(result, xr.DataArray)
        self.assertEqual(result.theta.attrs["UNITS"], "deg")

    def test_feeps_pad_spin_avg_input_types(self):
        feeps_alle = _feeps_split("srvy", "electron", 1)
        feeps_pad = mms.feeps_pad(feeps_alle, generate_ts(64.0, 100, tensor_order=1))

        # A NumPy array as a DataArray; the 8 complete spins (not the partial
        # last one)
        result = mms.feeps_pad_spin_avg(feeps_pad, feeps_alle.spinsectnum)
        result_np = mms.feeps_pad_spin_avg(feeps_pad, feeps_alle.spinsectnum.data)

        self.assertEqual(len(result.time), 8)
        xr.testing.assert_identical(result, result_np)

    def test_feeps_pad_spin_avg_windows(self):
        # Partial spin (3 samples), 5 spins of 8 sectors, partial spin (4)
        theta = 8.1818 + 16.3636 * np.arange(11)
        spin_sectors, pad = _spin_avg_case("theta", theta)
        pad.data[3:11, 4] = np.nan  # spin 1 without data in one bin

        result = mms.feeps_pad_spin_avg(pad, spin_sectors)

        # Its former name, deprecated since 2.6.6
        with self.assertWarnsRegex(FutureWarning, "^feeps_pad_spinavg is deprecated"):
            old = mms.feeps_pad_spinavg(pad, spin_sectors)

        xr.testing.assert_identical(old, result)

        # One row per complete spin, at its first sample, on the PAD bins
        expected = np.tile(np.arange(1.0, 6.0)[:, None], (1, 11))
        expected[0, 4] = np.nan
        np.testing.assert_array_equal(result.data, expected)
        np.testing.assert_array_equal(result.theta.data, theta)
        np.testing.assert_array_equal(
            result.time.data, pad.time.data[[3, 11, 19, 27, 35]]
        )

        with self.assertWarnsRegex(
            FutureWarning,
            r"^argument 'bin_size' of feeps_pad_spin_avg is deprecated since pyrfu "
            r"2\.5\.1 and will be removed in pyrfu 3\.0\.0\.",
        ) as context:
            mms.feeps_pad_spin_avg(pad, spin_sectors, 16.3636)
        self.assertEqual(context.filename, __file__)

        with self.assertRaises(ValueError):
            mms.feeps_pad_spin_avg(pad, spin_sectors[:-1])

    def test_feeps_pad_spin_avg_method(self):
        # 5 complete spins of 8 samples equal to the spin number
        theta = 8.1818 + 16.3636 * np.arange(11)
        spin_sectors, pad = _spin_avg_case("theta", theta)
        spin = np.arange(1.0, 6.0)[:, None]

        for m, expected in [
            ("mean", spin),
            ("sum", 8 * spin),
            ("quadrature", spin / np.sqrt(8)),
        ]:
            result = mms.feeps_pad_spin_avg(pad, spin_sectors, method=m)
            np.testing.assert_allclose(result.data, np.tile(expected, (1, 11)))

        # Default from the units of the PAD
        pad.attrs["units_name"] = "counts"
        np.testing.assert_allclose(
            mms.feeps_pad_spin_avg(pad, spin_sectors).data,
            np.tile(8 * spin, (1, 11)),
        )

        with self.assertRaisesRegex(ValueError, "method"):
            mms.feeps_pad_spin_avg(pad, spin_sectors, method="median")


@ddt
class FeepsPitchAnglesTestCase(unittest.TestCase):
    @idata(itertools.product(["srvy", "brst"], ["electron", "ion"]))
    @unpack
    def test_feeps_pitch_angles_output(self, data_rate, dtype):
        # Generate fake FEEPS data
        feeps_alle = generate_feeps(
            64.0, 100, data_rate, dtype, "l2", "flux", random.randint(1, 4)
        )
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)

        result = mms.feeps_pitch_angles(
            feeps_alle, generate_ts(64.0, 100, tensor_order=1)
        )
        self.assertIsInstance(result[0], xr.DataArray)

    def test_feeps_pitch_angles_interpolation(self):
        # B turning by 45 degrees per FEEPS sample, at 10 times the FEEPS rate
        feeps_alle = generate_feeps(64.0, 100, "srvy", "electron", "l2", "flux", 1)
        time = generate_timeline(640.0, 1000)
        phi = np.deg2rad(4.5) * np.arange(1000)
        b_xyz = np.stack([np.cos(phi), np.sin(phi), 0.5 * np.ones(1000)], axis=1)
        b_fast = xr.DataArray(
            b_xyz, coords=[time, ["x", "y", "z"]], dims=["time", "comp"]
        )

        # The angles at the FEEPS times are those of B at these times (not
        # averaged over the sample, while B turns)
        result, _ = mms.feeps_pitch_angles(feeps_alle, b_fast)
        expected, _ = mms.feeps_pitch_angles(feeps_alle, b_fast[::10])

        np.testing.assert_array_equal(result.time.data, feeps_alle.time.data)
        np.testing.assert_allclose(result.data, expected.data, atol=1e-10)

    def test_feeps_pitch_angles_along_eye(self):
        # B along the electron top-5 eye (and against bottom-5): 0 and 180
        # degrees, not NaN from cos slightly beyond 1
        module = importlib.import_module("pyrfu.mms.feeps_pitch_angles")
        v_eye = -np.matmul(module.t_top, module.v_fcs[5])
        b_bcs = pyrf.ts_vec_xyz(
            generate_timeline(1.0, 1), 50.0 * v_eye[None, :] / np.linalg.norm(v_eye)
        )

        pas = module._calc_pas("electron", b_bcs)[0]

        self.assertFalse(np.isnan(pas).any())
        self.assertEqual(pas[4], 0.0)
        self.assertEqual(pas[13], 180.0)


@ddt
class FeepsRemoveBadDataTestCase(unittest.TestCase):
    @idata(itertools.product(["srvy", "brst"], ["electron", "ion"]))
    @unpack
    def test_feeps_remove_bad_data_output(self, data_rate, dtype):
        # Generate fake FEEPS data
        feeps_alle = generate_feeps(
            64.0, 100, data_rate, dtype, "l2", "flux", random.randint(1, 4)
        )

        result = mms.feeps_remove_bad_data(feeps_alle)
        self.assertIsInstance(result, xr.Dataset)

    def test_feeps_remove_bad_data_input_unchanged(self):
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 1)
        feeps_ref = feeps_alle.copy(deep=True)

        result = mms.feeps_remove_bad_data(feeps_alle)

        # Bad eye and bad lowest channel are NaN in the output only
        self.assertTrue(np.isnan(result["top-1"].data).all())
        self.assertTrue(np.isnan(result["top-2"].data[:, 0]).all())
        xr.testing.assert_identical(feeps_alle, feeps_ref)

    @data(
        (1, "2019-01-01T00:00:00", {"top-6": 2, "bottom-6": 2, "bottom-8": 1}),
        (
            2,
            "2017-07-11T22:00:00",
            {"top-6": 1, "top-7": 15, "top-8": 2, "bottom-7": 15},
        ),
        (
            2,
            "2019-01-01T00:00:00",
            {"top-6": 1, "top-7": 15, "top-8": 2, "bottom-7": 2},
        ),
        # MMS4 bottom-6 and bottom-7: the 3 lowest channels are bad
        (
            4,
            "2019-01-01T00:00:00",
            {
                "top-6": 2,
                "top-7": 15,
                "top-8": 1,
                "bottom-6": 3,
                "bottom-7": 3,
                "bottom-8": 2,
            },
        ),
    )
    @unpack
    def test_feeps_remove_bad_data_ions(self, mms_id, t_start, n_bad):
        # Ion eyes (6-8) included: bad eyes and channels removed
        feeps_alle = generate_feeps(64.0, 100, "brst", "ion", "l2", "flux", mms_id)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        time = feeps_alle.time.data
        time = time - time[0] + np.datetime64(t_start, "ns")
        feeps_alle = feeps_alle.assign_coords(time=time)

        result = mms.feeps_remove_bad_data(feeps_alle)

        # Number of lowest channels set to NaN in each eye (15: bad eye)
        for k in filter(lambda x: x[:3] in ["top", "bot"], result):
            n_nan = int(np.isnan(result[k].data).all(axis=0).sum())
            self.assertEqual(n_nan, n_bad.get(k, 0), k)

    def test_feeps_remove_bad_data_electrons(self):
        # MMS4 electrons in 2019 (2018-10-01 table): bad eyes top-1, bottom-4
        # and bottom-11, bad channel 0 of the other eyes but bottom-9 (0-1);
        # the bad ion channels 0-2 are skipped
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 4)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        time = feeps_alle.time.data
        time = time - time[0] + np.datetime64("2019-01-01T00:00:00", "ns")
        feeps_alle = feeps_alle.assign_coords(time=time)

        result = mms.feeps_remove_bad_data(feeps_alle)

        n_bad = {"top-1": 15, "bottom-4": 15, "bottom-11": 15, "bottom-9": 2}
        for k in filter(lambda x: x[:3] in ["top", "bot"], result):
            n_nan = int(np.isnan(result[k].data).all(axis=0).sum())
            self.assertEqual(n_nan, n_bad.get(k, 1), k)

    def test_feeps_remove_bad_data_nan_energies(self):
        # mms2 top-5 is a good eye in the 2018-10-01 table, without energy
        # calibration: its bad lowest channel is removed
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 2)
        eye = feeps_alle["top-5"].rename(energy="energy-top-5")
        eye = eye.assign_coords({"energy-top-5": np.full(eye.shape[1], np.nan)})
        feeps_alle = feeps_alle.drop_vars("top-5").assign({"top-5": eye})

        result = mms.feeps_remove_bad_data(feeps_alle)

        self.assertTrue(np.isnan(result["top-5"].data[:, 0]).all())
        self.assertTrue(np.isfinite(result["top-5"].data[:, 1:]).all())

    @data(
        ("2017-07-11T22:00:00", ["top-12", "top-5"]),
        ("2018-04-01T11:00:00", ["top-12", "top-5"]),
        ("2018-04-01T13:00:00", ["bottom-12", "bottom-2", "top-12"]),
        ("2018-10-01T00:00:00", ["bottom-12", "bottom-2", "top-12"]),
        ("2024-03-15T10:00:00", ["bottom-12", "bottom-2", "top-12"]),
    )
    @unpack
    def test_feeps_remove_bad_data_table(self, t_start, bad_eyes):
        # mms2 bad eyes: 2017-10-01 table before 2018-04-01 12:00 UTC (half way
        # to the next table), 2018-10-01 table after, as in pyspedas
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 2)
        time = feeps_alle.time.data
        time = time - time[0] + np.datetime64(t_start, "ns")
        feeps_alle = feeps_alle.assign_coords(time=time)

        result = mms.feeps_remove_bad_data(feeps_alle)

        eyes = [k for k in result if k.startswith(("top", "bottom"))]
        all_nan = sorted(k for k in eyes if np.isnan(result[k].data).all())
        self.assertListEqual(all_nan, bad_eyes)


@ddt
class ReadFeepsSectorMasksCsvTestCase(unittest.TestCase):
    sun_path = os.path.join(os.path.dirname(mms.__file__), "sun")

    def _table(self, mms_id, file_date):
        file_name = f"MMS{mms_id:d}_FEEPS_ContaminatedSectors_{file_date}.csv"
        file_path = os.path.join(self.sun_path, file_name)
        return np.loadtxt(file_path, delimiter=",", encoding="utf-8-sig")

    @data(
        ("2017-07-11T22:00:00", "20170531"),
        ("2020-01-01T00:00:00", "20181005"),
        ("2024-03-15T10:00:00", "20240202"),
        ("2025-06-01T00:00:00", "20250814"),
        ("2026-06-01T00:00:00", "20251226"),
    )
    @unpack
    def test_read_feeps_sector_masks_csv_date(self, t_start, file_date):
        # Masks from the file nearest to the start time, also after 20181005
        masks = mms.read_feeps_sector_masks_csv([t_start, t_start])

        for mms_id in range(1, 5):
            table = self._table(mms_id, file_date)
            for i in range(12):
                top = list(np.where(table[:, i] == 1)[0])
                bottom = list(np.where(table[:, i + 12] == 1)[0])
                self.assertListEqual(masks[f"mms{mms_id:d}_imask_top-{i + 1:d}"], top)
                self.assertListEqual(
                    masks[f"mms{mms_id:d}_imask_bottom-{i + 1:d}"], bottom
                )

    def test_read_feeps_sector_masks_csv_files(self):
        files = os.listdir(self.sun_path)
        file_dates = sorted({f[-12:-4] for f in files if f.endswith(".csv")})
        self.assertEqual(file_dates[-1], "20251226")

        # 64 sectors x 24 eyes of 0/1 for each spacecraft and date
        for file_date in file_dates:
            for mms_id in range(1, 5):
                table = self._table(mms_id, file_date)
                self.assertTupleEqual(table.shape, (64, 24))
                self.assertTrue(np.isin(table, [0, 1]).all())

        # MMS4 20250216 table as updated upstream in April 2025
        self.assertEqual(int(self._table(4, "20250216").sum()), 564)

    def test_read_feeps_sector_masks_csv_cached(self):
        # The files of a date are read once, and the masks returned are
        # copies: changing them doesn't change the next ones
        module = sys.modules["pyrfu.mms.read_feeps_sector_masks_csv"]
        module._read_masks.cache_clear()
        tint = ["2017-07-11T22:00:00", "2017-07-11T22:00:00"]

        with mock.patch.object(module, "open", wraps=open, create=True) as opened:
            first = mms.read_feeps_sector_masks_csv(tint)
            first["mms1_imask_top-1"].append(99)
            second = mms.read_feeps_sector_masks_csv(tint)

        self.assertEqual(opened.call_count, 4)
        self.assertNotIn(99, second["mms1_imask_top-1"])
        module._read_masks.cache_clear()

    def test_feeps_bad_data_tables_cached(self):
        # feeps_bad_data.json is read once
        module = sys.modules["pyrfu.mms.feeps_remove_bad_data"]
        module._bad_data_tables.cache_clear()
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 1)

        with mock.patch.object(module.json, "load", wraps=module.json.load) as load:
            mms.feeps_remove_bad_data(feeps_alle)
            mms.feeps_remove_bad_data(feeps_alle)

        self.assertEqual(load.call_count, 1)


@ddt
class FeepsRemoveSunTestCase(unittest.TestCase):
    @idata(itertools.product(["srvy", "brst"], ["electron", "ion"]))
    @unpack
    def test_feeps_remove_sun(self, data_rate, dtype):
        # Generate fake FEEPS data
        feeps_alle = generate_feeps(
            64.0, 100, data_rate, dtype, "l2", "flux", random.randint(1, 4)
        )
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)

        result = mms.feeps_remove_sun(feeps_alle)
        self.assertIsInstance(result, xr.Dataset)

    def test_feeps_remove_sun_input_unchanged(self):
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 1)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        feeps_ref = feeps_alle.copy(deep=True)

        result = mms.feeps_remove_sun(feeps_alle)

        # Masked sectors are NaN in the output only
        self.assertTrue(np.isnan(result["top-5"].data).any())
        xr.testing.assert_identical(feeps_alle, feeps_ref)


class FeepsRemoveSunlitSectorsTestCase(unittest.TestCase):
    def test_feeps_remove_sunlit_sectors(self):
        feeps_alle = generate_feeps(64.0, 640, "brst", "electron", "l2", "flux", 1)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        feeps_alle["spinsectnum"].data = np.arange(640) % 64

        eyes = [k for k in feeps_alle if k.startswith(("top", "bottom"))]
        rng = np.random.default_rng(1)
        for k in eyes:
            feeps_alle[k].data = rng.uniform(1.0, 2.0, feeps_alle[k].shape)

        # Two sunlit eye-sector pairs, much brighter than the others
        feeps_alle["top-1"].data[feeps_alle["spinsectnum"].data == 10] = 1e3
        feeps_alle["bottom-3"].data[feeps_alle["spinsectnum"].data == 20] = 1e3
        feeps_ref = feeps_alle.copy(deep=True)

        # Quantile between the two sunlit sums and the others
        n_cells = 64 * len(eyes)
        result = mms.feeps_remove_sunlit_sectors(
            feeps_alle, outliers_q=(n_cells - 2.5) / (n_cells - 1)
        )

        sunlit = {"top-1": 10, "bottom-3": 20}
        for k in eyes:
            mask = feeps_alle["spinsectnum"].data == sunlit.get(k, -1)
            self.assertTrue(np.isnan(result[k].data[mask]).all())
            np.testing.assert_array_equal(
                result[k].data[~mask], feeps_alle[k].data[~mask]
            )

        xr.testing.assert_identical(feeps_alle, feeps_ref)

    def test_feeps_remove_sunlit_sectors_survey(self):
        # Survey samples are labelled with 8 of the 64 sectors
        feeps_alle = generate_feeps(64.0, 800, "srvy", "electron", "l2", "flux", 1)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        feeps_alle["spinsectnum"].data = np.tile(np.arange(7, 64, 8), 100)

        eyes = [k for k in feeps_alle if k.startswith(("top", "bottom"))]
        rng = np.random.default_rng(2)
        for k in eyes:
            feeps_alle[k].data = rng.uniform(1.0, 2.0, feeps_alle[k].shape)

        sunlit = feeps_alle["spinsectnum"].data == 15
        feeps_alle[eyes[0]].data[sunlit] = 1e3

        # Quantile between the sunlit average and the others, over the 8
        # sectors with data
        n_cells = 8 * len(eyes)
        result = mms.feeps_remove_sunlit_sectors(
            feeps_alle, outliers_q=(n_cells - 1.5) / (n_cells - 1)
        )

        self.assertTrue(np.isnan(result[eyes[0]].data[sunlit]).all())
        n_nans = sum(int(np.isnan(result[k].data).sum()) for k in eyes)
        self.assertEqual(n_nans, np.isnan(result[eyes[0]].data[sunlit]).size)

        # Sunlit in the first channel only: found with i_en=0
        feeps_alle[eyes[0]].data[sunlit, 1:] = 1.5
        result = mms.feeps_remove_sunlit_sectors(
            feeps_alle, outliers_q=(n_cells - 1.5) / (n_cells - 1), i_en=0
        )
        self.assertTrue(np.isnan(result[eyes[0]].data[sunlit]).all())


def _pad_case(data, pitch=None):
    # Pitch-angle distribution (time, energy, pitch angle) of ions in
    # s^3/cm^6, as get_pitch_angle_dist, with energies 100 * 2^i eV of widths
    # +/- 25 % and pitch-angle bins of 15 degrees (default)
    n_t, n_e, n_pa = data.shape

    if pitch is None:
        pitch = 7.5 + 15.0 * np.arange(n_pa)
    else:
        pitch = np.asarray(pitch)

    energy = np.tile(100.0 * 2.0 ** np.arange(n_e), (n_t, 1))
    pad = xr.Dataset(
        {
            "data": (["time", "idx0", "idx1"], data),
            "energy": (["time", "idx0"], energy),
            "theta": (["time", "idx1"], np.tile(pitch, (n_t, 1))),
            "time": generate_timeline(1.0, n_t),
            "idx0": np.arange(n_e),
            "idx1": np.arange(n_pa),
        }
    )
    pad.attrs = {
        "species": "ions",
        "delta_energy_minus": 0.25 * energy,
        "delta_energy_plus": 0.25 * energy,
        "delta_pitchangle_minus": np.full(n_pa, 7.5),
        "delta_pitchangle_plus": np.full(n_pa, 7.5),
    }
    pad.data.attrs["UNITS"] = "s^3/cm^6"
    return pad


def _feeps_skymap_case(data_rate, n_pts, value=2.0, mms_id=1):
    # Corrected and split eyes at the same intensity, spin sectors of 64
    # samples per spin (burst) or 8 labelled 7, 15, ..., 63 (survey)
    feeps_alle = generate_feeps(
        64.0, n_pts, data_rate, "electron", "l2", "flux", mms_id
    )
    feeps_alle = mms.feeps_correct_energies(feeps_alle)
    feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)

    if data_rate == "brst":
        sectors = np.arange(n_pts) % 64
    else:
        sectors = np.tile(np.arange(7, 64, 8), n_pts // 8 + 1)[:n_pts]

    feeps_alle["spinsectnum"].data = sectors

    for k in filter(lambda x: x.startswith(("top", "bottom")), feeps_alle):
        feeps_alle[k].data = np.full(feeps_alle[k].shape, value)

    return feeps_alle


class UnitsFeepsTestCase(unittest.TestCase):
    # UNITS of the FEEPS products: those of the eyes (none without them),
    # pitch angles in deg, energies in keV
    def test_units_feeps(self):
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 1)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        b_bcs = generate_ts(64.0, 100, tensor_order=1)
        units = feeps_alle["top-1"].attrs["UNITS"]

        with warnings.catch_warnings():
            # Synthetic energies outside the default range: NaN PADs
            warnings.simplefilter("ignore", UserWarning)
            pad = mms.feeps_pad(feeps_alle, b_bcs)
            omni = mms.feeps_omni(feeps_alle)

        self.assertEqual(pad.attrs["UNITS"], units)
        self.assertEqual(pad.theta.attrs["UNITS"], "deg")
        self.assertEqual(omni.attrs["UNITS"], units)
        self.assertEqual(omni.energy.attrs["UNITS"], "keV")
        self.assertEqual(
            mms.feeps_pitch_angles(feeps_alle, b_bcs)[0].attrs["UNITS"], "deg"
        )

        for eye in [k for k in feeps_alle if k[:3] in ["top", "bot"]]:
            feeps_alle[eye].attrs.pop("UNITS")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.assertNotIn("UNITS", mms.feeps_pad(feeps_alle, b_bcs).attrs)

        self.assertNotIn("UNITS", mms.feeps_omni(feeps_alle).attrs)

    def test_units_feeps_energies_sectors(self):
        # Energies keep their attributes (keV), sector spectrograms the units
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 2)
        eye = "top-1"
        dim = feeps_alle[eye].dims[1]
        feeps_alle[eye][dim].attrs["UNITS"] = "keV"
        result = mms.feeps_correct_energies(feeps_alle)
        self.assertEqual(result[eye][f"energy_{eye}"].attrs["UNITS"], "keV")

        spec = mms.feeps_sector_spec(_feeps_skymap_case("srvy", 24))
        name = list(spec.data_vars)[0]
        self.assertIn("UNITS", spec[name].attrs)

    def test_units_feeps_skymap_avg_4sc(self):
        # No UNITS without input UNITS (taken as an intensity), and no PSD;
        # spacecraft in different units can't be averaged
        feeps_alle = _feeps_skymap_case("srvy", 16)
        for eye in [k for k in feeps_alle if k[:3] in ["top", "bot"]]:
            feeps_alle[eye].attrs.pop("UNITS", None)

        self.assertNotIn("UNITS", mms.feeps_skymap(feeps_alle, to_psd=False).data.attrs)
        with self.assertRaisesRegex(ValueError, "intensities"):
            mms.feeps_skymap(feeps_alle)

        time = generate_timeline(1.0, 4)
        pads = [
            xr.DataArray(
                np.ones((4, 3)),
                coords=[time, [10.0, 90.0, 170.0]],
                dims=["time", "theta"],
                attrs={"UNITS": units},
            )
            for units in ["1/(cm^2 s sr keV)", "1/s", "1/s", "1/s"]
        ]
        with self.assertRaisesRegex(ValueError, "different UNITS"):
            mms.feeps_avg_4sc(pads, flag="pad")


@ddt
class FeepsSkymapTestCase(unittest.TestCase):
    @data(("brst", 128, 32), ("srvy", 16, 8))
    @unpack
    def test_feeps_skymap_uniform(self, data_rate, n_pts, n_phi):
        feeps_alle = _feeps_skymap_case(data_rate, n_pts)
        feeps_ref = feeps_alle.copy(deep=True)

        result = mms.feeps_skymap(feeps_alle, to_psd=False)

        # One skymap per spin, every bin filled with the intensity
        self.assertTupleEqual(result.data.shape, (2, 15, n_phi, 4))
        np.testing.assert_array_equal(result.data.data, 2.0)
        np.testing.assert_array_equal(result.theta.data, [5.0, 65.0, 115.0, 175.0])
        np.testing.assert_array_equal(
            result.time.data, feeps_alle.time.data[[0, n_pts // 2]]
        )
        np.testing.assert_allclose(result.attrs["coverage"], 1.0)
        self.assertEqual(result.attrs["angle_integration"], "exact")
        self.assertEqual(result.phi.attrs["COORDINATE_SYSTEM"], "DMPA")
        xr.testing.assert_identical(feeps_alle, feeps_ref)

    def test_feeps_skymap_n_phi(self):
        # A given number of azimuth bins (32 in burst by default)
        result = mms.feeps_skymap(
            _feeps_skymap_case("brst", 128), n_phi=16, to_psd=False
        )

        self.assertTupleEqual(result.data.shape, (2, 15, 16, 4))
        np.testing.assert_array_equal(result.data.data, 2.0)

    def test_feeps_skymap_complete_spins(self):
        # Partial spin (sectors 31-63), a complete spin, partial spin (7-47):
        # one skymap, at the first sample of the complete spin
        feeps_alle = _feeps_skymap_case("srvy", 24).isel(time=slice(3, 22))
        result = mms.feeps_skymap(feeps_alle, to_psd=False)

        np.testing.assert_array_equal(result.time.data, feeps_alle.time.data[[5]])
        np.testing.assert_array_equal(result.data.data, 2.0)

    @data(("brst", 10, 32, 10.0), ("srvy", 1, 8, 15.0 - 3.5))
    @unpack
    def test_feeps_skymap_direction(self, data_rate, i_sample, n_phi, sector):
        # A single sample of top-3 lands at its look direction: polar angle 65
        # degrees, azimuth in BCS plus the spin phase at the centre of the
        # accumulation (survey: 3.5 sectors before the label 15)
        feeps_alle = _feeps_skymap_case(data_rate, 64)
        for k in filter(lambda x: x.startswith(("top", "bottom")), feeps_alle):
            feeps_alle[k].data[:] = np.nan
        feeps_alle["top-3"].data[i_sample] = 1.0

        result = mms.feeps_skymap(feeps_alle, to_psd=False)

        phi = (22.5 + 5.625 * sector - 75.94) % 360.0
        i_phi = int(phi // (360.0 / n_phi))
        finite = np.argwhere(np.isfinite(result.data.data).all(axis=1))
        self.assertListEqual(finite.tolist(), [[0, i_phi, 1]])
        np.testing.assert_array_equal(result.data.data[0, :, i_phi, 1], 1.0)
        # One bin of the 35-90 degree band
        self.assertAlmostEqual(
            result.attrs["coverage"][0, 0], np.cos(np.deg2rad(35)) / 2 / n_phi
        )

    def test_feeps_skymap_fgm_phase(self):
        # B rotating at the spin phase of the sectors (1 spin per second)
        feeps_alle = _feeps_skymap_case("brst", 128)
        feeps_alle["top-3"].data[::3] = 5.0
        expected = mms.feeps_skymap(feeps_alle, to_psd=False)

        time = generate_timeline(512.0, 1024)
        t_s = (time - time[0]).astype(float) / 1e9

        def b_fields(shift, b_dmpa=(20.0, 0.0, 5.0)):
            psi = np.deg2rad(-75.94 + 360.0 * t_s + shift)
            b_x, b_y, b_z = b_dmpa
            b_bcs = np.stack(
                [
                    np.cos(psi) * b_x + np.sin(psi) * b_y,
                    -np.sin(psi) * b_x + np.cos(psi) * b_y,
                    np.full(len(t_s), b_z),
                ],
                axis=1,
            )
            b_dmpa = np.tile(b_dmpa, (len(t_s), 1))
            return pyrf.ts_vec_xyz(time, b_bcs), pyrf.ts_vec_xyz(time, b_dmpa)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = mms.feeps_skymap(feeps_alle, *b_fields(0.0), to_psd=False)
            # B along the spin axis: no FGM phase, the sectors are used
            along_z = mms.feeps_skymap(
                feeps_alle, *b_fields(0.0, (0.0, 0.0, 20.0)), to_psd=False
            )

        xr.testing.assert_identical(result.data, expected.data)
        xr.testing.assert_identical(along_z.data, expected.data)
        self.assertEqual(result.attrs["spin_phase"], "FGM (b_bcs, b_dmpa)")
        self.assertIn("B along the spin axis", along_z.attrs["spin_phase"])

        with self.assertWarnsRegex(UserWarning, "differs from the spin sectors"):
            mms.feeps_skymap(feeps_alle, *b_fields(3.0), to_psd=False)

    def test_feeps_skymap_survey_fgm_widths(self):
        # Survey: 8 samples per spin, labelled 7, 15, ..., 63, the centre of the
        # accumulation 3.5 sectors before the label
        feeps_alle = _feeps_skymap_case("srvy", 64)
        feeps_alle["top-3"].data[::3] = 5.0
        expected = mms.feeps_skymap(feeps_alle, to_psd=False)

        time = generate_timeline(512.0, 512)
        t_s = (time - time[0]).astype(float) / 1e9
        psi = np.deg2rad(-75.94 + 39.375 + 360.0 * 8.0 * t_s)
        b_bcs = np.stack(
            [20.0 * np.cos(psi), -20.0 * np.sin(psi), np.full(len(t_s), 5.0)], axis=1
        )
        b_dmpa = np.tile([20.0, 0.0, 5.0], (len(t_s), 1))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = mms.feeps_skymap(
                feeps_alle,
                pyrf.ts_vec_xyz(time, b_bcs),
                pyrf.ts_vec_xyz(time, b_dmpa),
                to_psd=False,
            )

        self.assertEqual(result.attrs["spin_phase"], "FGM (b_bcs, b_dmpa)")
        np.testing.assert_allclose(result.data.data, expected.data.data)

        # Energy widths from the channel bounds of the eyes
        energy = expected.energy.data[0] / 1e3
        for k in filter(lambda x: x.startswith(("top", "bottom")), feeps_alle):
            dim = feeps_alle[k].dims[1]
            feeps_alle = feeps_alle.assign_coords(
                {
                    f"energy_lower_bound_{k}": (dim, 0.9 * energy),
                    f"energy_upper_bound_{k}": (dim, 1.2 * energy),
                }
            )

        result = mms.feeps_skymap(feeps_alle, to_psd=False)
        np.testing.assert_allclose(
            result.attrs["delta_energy_minus"], 0.1 * result.energy.data
        )
        np.testing.assert_allclose(
            result.attrs["delta_energy_plus"], 0.2 * result.energy.data
        )

    def test_feeps_skymap_coverage_fill(self):
        # No data on the 5 degree ring (top-5)
        feeps_alle = _feeps_skymap_case("brst", 128)
        feeps_alle["top-5"].data[:] = np.nan
        feeps_alle["top-1"].data[:64] = 6.0

        result = mms.feeps_skymap(feeps_alle, to_psd=False)
        ring = mms.feeps_skymap(feeps_alle, to_psd=False, fill_empty="ring")
        omni = mms.feeps_skymap(feeps_alle, to_psd=False, fill_empty="omni")

        cap = (1.0 - np.cos(np.deg2rad(35.0))) / 2.0
        np.testing.assert_allclose(result.attrs["coverage"], 1.0 - cap)
        np.testing.assert_allclose(omni.attrs["coverage"], 1.0 - cap)
        self.assertTrue(np.isnan(result.data.data[..., 0]).all())
        self.assertTrue(np.isnan(ring.data.data[..., 0]).all())

        # "omni": the mean of all the samples of the spin, i.e. the spin
        # average of feeps_omni (top-1 at 6 in the first spin only)
        spin_avg = mms.feeps_spin_avg(
            mms.feeps_omni(feeps_alle), feeps_alle.spinsectnum.data
        )
        np.testing.assert_allclose(
            omni.data.data[..., 0], np.tile(spin_avg.data[..., None], (1, 1, 32))
        )
        self.assertTrue((omni.data.data[0, :, :, 0] > 2.0).all())
        np.testing.assert_array_equal(
            omni.data.data[..., 1:], result.data.data[..., 1:]
        )

        with self.assertRaises(ValueError):
            mms.feeps_skymap(feeps_alle, fill_empty="nearest")

    def test_feeps_skymap_method(self):
        # Every eye at 2 in every sample: sum 2 n and quadrature 2 / sqrt(n),
        # n the number of samples of each bin
        flux = _feeps_skymap_case("brst", 128)
        quad = mms.feeps_skymap(flux, to_psd=False, method="quadrature").data.data
        n_samples = (2.0 / quad) ** 2
        np.testing.assert_allclose(n_samples, np.round(n_samples))
        self.assertTrue((n_samples >= 1).all())
        sums = mms.feeps_skymap(flux, to_psd=False, method="sum").data.data
        np.testing.assert_allclose(sums, 2.0 * n_samples)

        # top-1 at 0 in the first spin: its zeros kept, in all the methods
        feeps_alle = flux.copy(deep=True)
        feeps_alle["top-1"].data[:64] = 0.0
        result = {
            m: mms.feeps_skymap(feeps_alle, to_psd=False, method=m).data.data
            for m in ["mean", "sum", "quadrature"]
        }
        self.assertTrue((result["sum"] < sums).any())
        np.testing.assert_allclose(result["mean"], result["sum"] / n_samples)
        np.testing.assert_array_less(result["quadrature"], quad + 1e-12)

        # Default from the units of the eyes
        for units, m in [("counts", "sum"), ("fluxerr", "quadrature")]:
            feeps_alle.attrs["units_name"] = units
            np.testing.assert_array_equal(
                mms.feeps_skymap(feeps_alle, to_psd=False).data.data, result[m]
            )

        # One-count level of each bin: intensity skymap / counts skymap
        counts = mms.feeps_skymap(flux, to_psd=False, method="sum")
        counts.data.attrs["UNITS"] = "counts"
        one = mms.vdf_one_count(mms.feeps_skymap(flux, to_psd=False), counts)
        np.testing.assert_allclose(one.data.data, 1.0 / n_samples)

        with self.assertRaisesRegex(ValueError, "method"):
            mms.feeps_skymap(feeps_alle, to_psd=False, method="median")

        with self.assertRaisesRegex(ValueError, "fill_empty"):
            mms.feeps_skymap(feeps_alle, to_psd=False, fill_empty="ring")

    def test_feeps_skymap_psd(self):
        feeps_alle = _feeps_skymap_case("brst", 128)
        flux = mms.feeps_skymap(feeps_alle, to_psd=False)
        result = mms.feeps_skymap(feeps_alle)

        # Relativistic, in s^3/cm^6 as FPI
        self.assertEqual(result.data.attrs["UNITS"], "s^3/cm^6")
        np.testing.assert_allclose(
            result.data.data,
            1e-12 * mms.dpf2psd(flux).data.data,
            rtol=1e-12,
        )
        self.assertEqual(result.attrs["species"], "electrons")
        self.assertTrue(result.attrs["relativistic"])
        self.assertTrue(flux.attrs["relativistic"])

        # Isotropic: psd_moments integrates the 4 rings exactly
        sc_pot = pyrf.ts_scalar(result.time.data, np.zeros(2))
        n_exact = mms.psd_moments(result, sc_pot)[0].data
        n_mid = mms.psd_moments(result, sc_pot, angle_integration="midpoint")[0].data
        np.testing.assert_allclose(n_mid / n_exact, 11.6017 / (4 * np.pi), rtol=1e-4)

        feeps_alle = feeps_alle.copy(deep=True)
        for k in filter(lambda x: x.startswith(("top", "bottom")), feeps_alle):
            feeps_alle[k].attrs["UNITS"] = "counts/s"

        with self.assertRaises(ValueError):
            mms.feeps_skymap(feeps_alle)


@ddt
class FeepsSpinAvgTestCase(unittest.TestCase):
    @idata(itertools.product(["srvy", "brst"], ["electron", "ion"]))
    @unpack
    def test_feeps_spin_avg(self, data_rate, dtype):
        # Generate fake FEEPS data
        feeps_alle = generate_feeps(
            64.0, 100, data_rate, dtype, "l2", "flux", random.randint(1, 4)
        )
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        feeps_omni = mms.feeps_omni(feeps_alle)

        result = mms.feeps_spin_avg(feeps_omni, feeps_alle.spinsectnum)
        self.assertIsInstance(result, xr.DataArray)
        self.assertEqual(result.energy.attrs["UNITS"], "keV")

    def test_feeps_spin_avg_method(self):
        # Mean, sum or quadrature of the samples of a spin, by default from the
        # units of the omni spectrum (counts summed, errors in quadrature)
        time = generate_timeline(1.0, 24)
        spin_sectors = np.tile(np.arange(12), 2)
        values = np.tile(np.arange(1.0, 13.0), 2)
        omni = xr.DataArray(
            np.tile(values[:, None], (1, 3)),
            coords=[time, np.arange(3.0)],
            dims=["time", "energy"],
            attrs={"units_name": "flux"},
        )
        expected = {
            "mean": values[:12].mean(),
            "sum": values[:12].sum(),
            "quadrature": np.sqrt(np.sum(values[:12] ** 2)) / 12,
        }

        for method, value in expected.items():
            with self.subTest(method=method):
                result = mms.feeps_spin_avg(omni, spin_sectors, method=method)
                np.testing.assert_allclose(result.data, value)

        for units_name, method in [("counts", "sum"), ("fluxerr", "quadrature")]:
            with self.subTest(units_name=units_name):
                inp = omni.assign_attrs(units_name=units_name)
                xr.testing.assert_identical(
                    mms.feeps_spin_avg(inp, spin_sectors),
                    mms.feeps_spin_avg(inp, spin_sectors, method=method),
                )

        with self.assertRaisesRegex(ValueError, "method"):
            mms.feeps_spin_avg(omni, spin_sectors, method="median")

    def test_feeps_spin_avg_input_types(self):
        feeps_alle = generate_feeps(64.0, 100, "srvy", "electron", "l2", "flux", 1)
        feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
        feeps_omni = mms.feeps_omni(feeps_alle)

        # Spin sectors 0..11 repeated: complete spins start at 0, 12, ..., 84
        # (not the partial last one, 96-99)
        spin_starts = np.arange(0, 96, 12)

        # A DataArray as a NumPy array: one row per spin
        result = mms.feeps_spin_avg(feeps_omni, feeps_alle.spinsectnum)
        result_np = mms.feeps_spin_avg(feeps_omni, feeps_alle.spinsectnum.data)

        self.assertEqual(len(result.time), len(spin_starts))
        np.testing.assert_array_equal(
            result.time.data, feeps_omni.time.data[spin_starts]
        )
        xr.testing.assert_identical(result, result_np)

    def test_feeps_spin_avg_windows(self):
        # Partial spin (3 samples), 5 spins of 8 sectors, partial spin (4)
        spin_sectors, flux = _spin_avg_case("energy", [100.0, 200.0])
        flux[3:11] = np.nan  # spin 1 without data

        result = mms.feeps_spin_avg(flux, spin_sectors)

        # One row per complete spin, at its first sample
        expected = np.array([np.nan, 2.0, 3.0, 4.0, 5.0])
        np.testing.assert_array_equal(result.data[:, 0], expected)
        np.testing.assert_array_equal(result.data[:, 1], expected)
        np.testing.assert_array_equal(
            result.time.data, flux.time.data[[3, 11, 19, 27, 35]]
        )
        self.assertDictEqual(result.attrs, flux.attrs)

        with self.assertRaises(ValueError):
            mms.feeps_spin_avg(flux, spin_sectors[:-1])

    def test_feeps_spin_bounds_two_samples(self):
        # Two samples (no sampling period to find gaps from): spins from the
        # sector decreases only
        module = sys.modules["pyrfu.mms.feeps_spin_avg"]
        time = generate_timeline(1.0, 2)
        np.testing.assert_array_equal(
            module._spin_bounds(np.array([0, 1]), time), [0, 2]
        )
        np.testing.assert_array_equal(
            module._spin_bounds(np.array([63, 0]), time), [0, 1, 2]
        )

    def test_feeps_spin_avg_gap_and_errors(self):
        # A spin cut by a data gap is left out; ValueError without a complete
        # spin
        spin_sectors, flux = _spin_avg_case("energy", [100.0, 200.0])
        keep = np.r_[0:13, 16 : len(flux)]  # samples 13-15 of spin 2 missing
        result = mms.feeps_spin_avg(flux[keep], spin_sectors[keep])

        np.testing.assert_array_equal(result.data[:, 0], [1.0, 3.0, 4.0, 5.0])

        # A single complete spin (sectors 0-7) is kept
        result = mms.feeps_spin_avg(flux[3:11], spin_sectors[3:11])
        np.testing.assert_array_equal(result.time.data, flux.time.data[[3]])

        with self.assertRaisesRegex(ValueError, "no complete spin"):
            mms.feeps_spin_avg(flux[:10], spin_sectors[:10])

    def test_feeps_spin_avg_gap_whole_spins(self):
        # A gap of a whole number of spins starting mid-spin: the sectors keep
        # increasing across it, and the two partial spins (sectors 0-3 of spin
        # 1, 4-7 of spin 3) are left out, not merged into one spin, also in
        # feeps_pad_spin_avg
        for func, dim in [
            (mms.feeps_spin_avg, "energy"),
            (mms.feeps_pad_spin_avg, "theta"),
        ]:
            with self.subTest(func=func.__name__):
                spin_sectors, flux = _spin_avg_case(dim, [100.0, 200.0])
                keep = np.r_[0:7, 23 : len(flux)]
                self.assertTrue(np.all(np.diff(spin_sectors[keep][3:11]) > 0))

                result = func(flux[keep], spin_sectors[keep])
                np.testing.assert_array_equal(result.data[:, 0], [4.0, 5.0])
                np.testing.assert_array_equal(
                    result.time.data, flux.time.data[[27, 35]]
                )


class FeepsSectorSpecTestCase(unittest.TestCase):
    def test_feeps_sector_spec(self):
        # Partial spin (sectors 62-63), 2 spins of 64 sectors, partial spin (0-2),
        # with the data equal to 100 * spin + sector
        spin_sectors = np.hstack([[62, 63], np.tile(np.arange(64), 2), [0, 1, 2]])
        spin = np.hstack([[0, 0], np.repeat([1, 2], 64), [3, 3, 3]])
        value = 100.0 * spin + spin_sectors
        time = generate_timeline(64.0 / 20.0, len(spin))

        # 3 energy channels around the value, and one sample without data
        top = np.stack([value - 1.0, value, value + 1.0], axis=1)
        bottom = top.copy()
        bottom[10] = np.nan
        feeps_alle = xr.Dataset(
            {
                "top-1": (["time", "energy-top-1"], top),
                "bottom-1": (["time", "energy-bottom-1"], bottom),
                "spinsectnum": (["time"], spin_sectors),
            },
            coords={"time": time},
            attrs={"mmsId": 1},
        )

        result = mms.feeps_sector_spec(feeps_alle)

        # One row per complete spin at its first sample
        self.assertListEqual(sorted(result.data_vars), ["bottom-1", "top-1"])
        np.testing.assert_array_equal(result.time.data, time[[2, 66]])
        self.assertEqual(result.sizes["sectornum"], 64)

        expected = np.full((2, 64), np.nan)
        expected[0] = 100.0 + np.arange(64)
        expected[1] = 200.0 + np.arange(64)
        np.testing.assert_array_equal(result["top-1"].data, expected)

        expected[0, 8] = np.nan
        np.testing.assert_array_equal(result["bottom-1"].data, expected)
        self.assertDictEqual(result.attrs, feeps_alle.attrs)

        # Float spin sectors
        feeps_alle["spinsectnum"] = feeps_alle["spinsectnum"].astype(float)
        xr.testing.assert_identical(mms.feeps_sector_spec(feeps_alle), result)

    def test_feeps_sector_spec_unsplit(self):
        # Unsplit eyes (16 channels) are rejected: the integral channel is not
        # averaged
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 1)

        with self.assertRaisesRegex(ValueError, "feeps_split_integral_ch"):
            mms.feeps_sector_spec(feeps_alle)


@ddt
class FeepsSplitIntegralChTestCase(unittest.TestCase):
    @idata(itertools.product(["srvy", "brst"], ["electron", "ion"]))
    @unpack
    def test_feeps_split_integral_ch(self, data_rate, dtype):
        feeps_alle = generate_feeps(
            64.0, 100, data_rate, dtype, "l2", "flux", random.randint(1, 4)
        )
        mms.feeps_split_integral_ch(feeps_alle)

    def test_feeps_split_integral_ch_other_variables(self):
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 1)
        eyes = [k for k in feeps_alle if k.startswith(("top", "bottom"))]

        # Pitch angles (one column per eye) and a 1-D variable
        time = feeps_alle.time.data
        feeps_alle["pitch_angle"] = (["time", "eye"], np.ones((len(time), 18)))
        feeps_alle["other"] = (["time"], np.arange(len(time), dtype=float))

        out, out_500kev = mms.feeps_split_integral_ch(feeps_alle)

        # Only the eyes are split: pitch_angle keeps its last column and the
        # 1-D variables other than spinsectnum are kept
        for k in eyes:
            np.testing.assert_array_equal(out[k].data, feeps_alle[k].data[:, :-1])
            np.testing.assert_array_equal(out_500kev[k].data, feeps_alle[k].data[:, -1])

        for k in ["spinsectnum", "pitch_angle", "other"]:
            xr.testing.assert_identical(out[k], feeps_alle[k])

        self.assertListEqual(
            sorted(out_500kev.data_vars), sorted([*eyes, "spinsectnum"])
        )

        # Without spin sectors, the integral channels of the eyes only
        _, out_500kev = mms.feeps_split_integral_ch(feeps_alle.drop_vars("spinsectnum"))
        self.assertListEqual(sorted(out_500kev.data_vars), sorted(eyes))


class FkPowerSpectrumTestCase(unittest.TestCase):
    # A plane wave of potential cos(k.r - 2 pi f t) seen by the six probes of a
    # spacecraft spinning in 20 s, sampled with the channel delays of the
    # burst mode (as v6_edp_brst_l2)
    F_S = 8192.0
    T_0 = np.datetime64("2019-01-01T00:00:00", "ns")

    def _probes(self, t_s, phase_0):
        # Positions (m) of the six probes at the times t_s (s), probe k in the
        # spin plane at the spin phase + 30, 210, 120 and 300 deg
        phase = np.deg2rad(phase_0 + 18.0 * t_s)
        spin_plane = [
            60.0 * np.column_stack([np.cos(phase + p), np.sin(phase + p), 0 * t_s])
            for p in np.deg2rad([30.0, 210.0, 120.0, 300.0])
        ]
        axial = [np.tile([0.0, 0.0, z], (len(t_s), 1)) for z in [14.6, -14.6]]
        return spin_plane + axial

    def _inputs(self, k_vec, f_0, b_xyz, phase_0=0.0):
        t_s = np.arange(int(2.5 * self.F_S)) / self.F_S

        def pot(k, delay):
            r_k = self._probes(t_s + delay, phase_0)[k]
            return -5.0 + np.cos(r_k @ k_vec - 2 * np.pi * f_0 * (t_s + delay))

        # V1, V3 and V5, and V1 - V2, V3 - V4, V5 - V6, sampled after V1
        d_12, d_34, d_56 = [
            pot(k, d) - pot(k + 1, d)
            for k, d in [(0, 26.703e-6), (2, 30.518e-6), (4, 34.332e-6)]
        ]
        v_3 = pot(2, 7.629e-6)
        v_5 = pot(4, 15.259e-6)
        v_1 = pot(0, 0.0)
        v6 = xr.DataArray(
            np.column_stack([v_1, v_1 - d_12, v_3, v_3 - d_34, v_5, v_5 - d_56]),
            coords=[generate_timeline(self.F_S, len(t_s)), np.arange(1, 7)],
            dims=["time", "probe"],
        )
        t_b = np.arange(0.0, 2.5, 1 / 128)
        b_xyz = pyrf.ts_vec_xyz(
            self.T_0 + (t_b * 1e9).astype("timedelta64[ns]"),
            np.tile(b_xyz, (len(t_b), 1)),
        )
        t_z = np.arange(0.0, 2.5, 0.25)
        z_phase = pyrf.ts_scalar(
            self.T_0 + (t_z * 1e9).astype("timedelta64[ns]"),
            (phase_0 + 18.0 * t_z) % 360.0,
        )
        return v6, b_xyz, z_phase

    def _tint(self, t_1, t_2):
        times = self.T_0 + (np.array([t_1, t_2]) * 1e9).astype("timedelta64[ns]")
        return list(pyrf.datetime642iso8601(times))

    def _peak(self, power):
        # Frequency and wave-number bin [k, k + dk) of the maximum
        i_f, i_k = np.unravel_index(np.nanargmax(power.data), power.shape)
        return power.f.data[i_f], power.k.data[i_k], np.diff(power.k.data[:2])[0]

    def test_fk_power_spectrum_axial(self):
        # Probes 5 and 6: k along z, B along +z or -z; k > 0 along B
        k_vec = np.array([0.0, 0.0, 2 * np.pi / 200.0])

        for sign in [1.0, -1.0]:
            v6, b_xyz, _ = self._inputs(k_vec, 500.0, [0.0, 0.0, 20.0 * sign])

            for field in [True, False]:
                power = mms.fk_power_spectrum(
                    v6, b_xyz, self._tint(1.0, 1.5), 5, field=field, n_f=50
                )
                f_peak, k_peak, d_k = self._peak(power)

                self.assertLessEqual(k_peak, sign * k_vec[2])
                self.assertLess(sign * k_vec[2], k_peak + d_k)
                self.assertLess(abs(f_peak / 500.0 - 1.0), 0.1)

        # Wave numbers +-pi / 14.6 m (potentials: 29.2 m), normalised power
        self.assertEqual(power.dims, ("f", "k"))
        self.assertEqual(power.k.size, 101)
        self.assertAlmostEqual(power.k.data[0], -np.pi / 29.2)
        self.assertEqual(np.nanmax(power.data), 1.0)
        self.assertGreaterEqual(np.nanmin(power.data), 1e-3)
        self.assertEqual(power.k.attrs["UNITS"], "1/m")
        self.assertEqual(power.attrs["UNITS"], "")

    def test_fk_power_spectrum_spin_plane(self):
        # Probes 1 and 2 (3 and 4) along x at 1.25 s, k and B along x: the
        # other probes are perpendicular to k
        k_vec = np.array([2 * np.pi / 1000.0, 0.0, 0.0])

        for probe, phase_0 in [(1, -30.0 - 22.5), (3, -120.0 - 22.5)]:
            for sign in [1.0, -1.0]:
                v6, b_xyz, z_phase = self._inputs(
                    k_vec, 200.0, [20.0 * sign, 0.0, 0.0], phase_0
                )

                for field in [True, False]:
                    power = mms.fk_power_spectrum(
                        v6,
                        b_xyz,
                        self._tint(1.2, 1.3),
                        probe,
                        z_phase=z_phase,
                        field=field,
                        n_f=50,
                    )
                    _, k_peak, d_k = self._peak(power)

                    self.assertLessEqual(k_peak, sign * k_vec[0])
                    self.assertLess(sign * k_vec[0], k_peak + d_k)

    def test_fk_power_spectrum_linear_frequencies(self):
        # Linear frequencies of step df (logarithmic by default)
        k_vec = np.array([0.0, 0.0, 2 * np.pi / 200.0])
        v6, b_xyz, _ = self._inputs(k_vec, 500.0, [0.0, 0.0, 20.0])

        power = mms.fk_power_spectrum(v6, b_xyz, self._tint(1.0, 1.5), 5, df=50.0)
        f_peak, k_peak, d_k = self._peak(power)

        np.testing.assert_allclose(np.diff(power.f.data), 50.0)
        self.assertAlmostEqual(f_peak, 500.0)
        self.assertLessEqual(k_peak, k_vec[2])
        self.assertLess(k_vec[2], k_peak + d_k)

    def test_fk_power_spectrum_k_bins(self):
        # Power summed in n_k bins of [-k_max, k_max] given by their left edges,
        # the last closed on its right, values outside in the first or last
        # bin, non-finite wave numbers left out
        k_bins = importlib.import_module("pyrfu.mms.fk_power_spectrum")._k_bins
        k_val = np.array([[-2.0, -1.0], [-0.5, 0.0], [1.0, np.nan], [0.99, 3.0]])
        power = np.array([[1.0, 2.0], [4.0, 8.0], [16.0, 32.0], [64.0, 128.0]])
        k_vec, out = k_bins(k_val, power, 1.0, 4)

        np.testing.assert_array_equal(k_vec, [-1.0, -0.5, 0.0, 0.5])
        np.testing.assert_array_equal(
            out, [[1.0, 2.0], [4.0, 0.0], [0.0, 8.0], [80.0, 128.0]]
        )

    def _k_e80(self, k_x, k_y):
        # Wave vector with components k_x along x (from probe 3 to probe 1) and
        # k_y along y (from probe 4 to probe 1) at 1.25 s, with the spin phase
        # -22.5 deg at 0 s: x at 345 deg and y at 75 deg
        e_x = [np.cos(np.deg2rad(345.0)), np.sin(np.deg2rad(345.0)), 0.0]
        e_y = [np.cos(np.deg2rad(75.0)), np.sin(np.deg2rad(75.0)), 0.0]
        return k_x * np.array(e_x) + k_y * np.array(e_y)

    def test_fk_power_spectrum_e80(self):
        # Peaks at the wave numbers and the frequency of the wave, the sign of
        # k_x and k_y as their directions
        for sign in [1.0, -1.0]:
            k_vec = self._k_e80(0.02 * sign, -0.012 * sign)
            v6, _, _ = self._inputs(k_vec, 300.0, [0.0, 0.0, 20.0], -22.5)
            power_x, power_y = mms.fk_power_spectrum_e80(v6, self._tint(1.2, 1.3))

            for power, k_0 in [(power_x, 0.02 * sign), (power_y, -0.012 * sign)]:
                f_peak, k_peak, d_k = self._peak(power)

                self.assertLessEqual(k_peak, k_0)
                self.assertLess(k_0, k_peak + d_k)
                self.assertLess(abs(f_peak / 300.0 - 1.0), 0.1)

        # Wave numbers +-pi / d, d = 120 m / sqrt(2), frequencies from
        # ceil(1 / 0.1 s) to 4000 Hz
        d_diag = 120.0 / np.sqrt(2)
        self.assertEqual(power_x.dims, ("f", "k"))
        self.assertEqual(power_x.k.size, 101)
        self.assertAlmostEqual(power_x.k.data[0], -np.pi / d_diag)
        self.assertAlmostEqual(power_x.f.data[0], 10.0)
        self.assertAlmostEqual(power_x.f.data[-1], 4000.0)
        self.assertEqual(power_x.f.size, 100)
        self.assertEqual(power_x.attrs["UNITS"], "(mV/m)^2/Hz")
        self.assertEqual(power_x.k.attrs["UNITS"], "1/m")

    def test_fk_power_spectrum_e80_power(self):
        # The sum over k is the mean wavelet power of the fields of the two
        # opposite sides over tint
        v6, _, _ = self._inputs(self._k_e80(0.01, 0.02), 300.0, [0, 0, 20], -22.5)
        tint = self._tint(1.2, 1.3)
        power_x, power_y = mms.fk_power_spectrum_e80(v6, tint, n_f=20)

        fields = pyrf.time_clip(mms.probe_fields(v6), pyrf.extend_tint(tint, [-1, 1]))
        options = {"f": [10.0, 4000.0], "n_freqs": 20, "cut_edge": False}
        wav = pyrf.time_clip(pyrf.wavelet(fields.e_diag, **options), tint)
        wav = wav.mean("time")

        np.testing.assert_allclose(
            power_x.sum("k").data, (wav["14"] + wav["23"]).data / 2
        )
        np.testing.assert_allclose(
            power_y.sum("k").data, (wav["13"] + wav["24"]).data / 2
        )

    def test_fk_power_spectrum_e80_k_along_x(self):
        # A wave with k along x is not seen by E14 and E32 (perpendicular to
        # it) and is at k_y = 0 in power_y; the boom shortening gives d =
        # 96 m / sqrt(2)
        v6, _, _ = self._inputs(self._k_e80(0.02, 0.0), 300.0, [0, 0, 20], -22.5)
        tint = self._tint(1.2, 1.3)
        power_x, power_y = mms.fk_power_spectrum_e80(
            v6, tint, n_k=51, f=[100.0, 1000.0], boom_shortening=True
        )
        _, k_peak, d_k = self._peak(power_y)

        self.assertLess(power_x.sum().data, 1e-3 * power_y.sum().data)
        self.assertLessEqual(k_peak, 0.0)
        self.assertLess(0.0, k_peak + d_k)
        self.assertAlmostEqual(power_y.k.data[0], -np.pi / (96.0 / np.sqrt(2)))
        self.assertAlmostEqual(power_y.f.data[0], 100.0)

    def test_fk_power_spectrum_e80_errors(self):
        v6, _, _ = self._inputs(np.zeros(3), 200.0, [0.0, 0.0, 20.0])

        with self.assertRaisesRegex(ValueError, "no sample"):
            mms.fk_power_spectrum_e80(v6, self._tint(5.0, 6.0))

    def test_fk_power_spectrum_errors(self):
        v6, b_xyz, z_phase = self._inputs(np.zeros(3), 200.0, [0.0, 0.0, 20.0])
        tint = self._tint(1.0, 1.5)

        with self.assertRaisesRegex(ValueError, "probe must be"):
            mms.fk_power_spectrum(v6, b_xyz, tint, 2, z_phase=z_phase)

        with self.assertRaisesRegex(ValueError, "z_phase"):
            mms.fk_power_spectrum(v6, b_xyz, tint, 1)

        with self.assertRaisesRegex(ValueError, "at least"):
            mms.fk_power_spectrum(v6, b_xyz, self._tint(1.0, 1.01), 5)


@ddt
class FkPowerSpectrum4scTestCase(unittest.TestCase):
    @data((None, None), (random.random(), None), (None, [0.1, 1]))
    @unpack
    def test_fk_power_spectrum_4sc(self, df, f_range):
        e_mms = [generate_ts(64.0, 100, tensor_order=0) for _ in range(4)]
        r_mms = [generate_ts(64.0, 100, tensor_order=1) for _ in range(4)]
        b_mms = [generate_ts(64.0, 100, tensor_order=1) for _ in range(4)]

        result = mms.fk_power_spectrum_4sc(
            e_mms, r_mms, b_mms, TEST_TINT, df=df, f_range=f_range
        )
        self.assertIsInstance(result, xr.Dataset)

    @staticmethod
    def _plane_wave(k_vec, f_0=4.0, f_s=128.0, n_pts=1024):
        # cos(2 pi f_0 t - k.r) on a regular tetrahedron of 10 km side pairs
        t_s = np.arange(n_pts) / f_s
        time = np.datetime64("2019-01-01T00:00:00", "ns")
        time = time + (t_s * 1e9).astype("timedelta64[ns]")
        dr_mms = 5.0 * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
        r_mms = [
            pyrf.ts_vec_xyz(time, np.tile(dr + [6.4e4, 0, 0], (n_pts, 1)))
            for dr in dr_mms
        ]
        e_mms = [
            pyrf.ts_scalar(time, np.cos(2 * np.pi * f_0 * t_s - k_vec @ dr))
            for dr in dr_mms
        ]
        b_mms = [
            pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 20.0], (n_pts, 1))) for _ in dr_mms
        ]
        tint = list(np.datetime_as_string(time[[n_pts // 4, 3 * n_pts // 4]], "ns"))
        return e_mms, r_mms, b_mms, tint

    def test_fk_power_spectrum_4sc_plane_wave(self):
        # k in 1/km in, 1/m out; recovered within one k bin
        k_vec = np.array([0.04, -0.02, 0.03])
        e_mms, r_mms, b_mms, tint = self._plane_wave(k_vec)
        result = mms.fk_power_spectrum_4sc(e_mms, r_mms, b_mms, tint, f_range=[3, 5])
        d_k = float(result.k_x[1] - result.k_x[0])
        k_ref = {
            "k_x_avg": k_vec[0],
            "k_y_avg": k_vec[1],
            "k_z_avg": k_vec[2],
            "k_para_avg": k_vec[2],
            "k_perp_avg": np.hypot(k_vec[0], k_vec[1]),
        }
        for key, value in k_ref.items():
            self.assertLess(abs(result.attrs[key] - value / 1e3), d_k, key)
        self.assertAlmostEqual(result.attrs["f_avg"], 4.0, delta=0.1)

        # Normalised powers, wave numbers in 1/m and frequencies in Hz (none)
        self.assertEqual(result.k_x_f.attrs["UNITS"], "")
        self.assertEqual(result.k_x.attrs["UNITS"], "1/m")
        self.assertEqual(result.f.attrs["UNITS"], "Hz")

        # The wave numbers assume positions in km
        r_m = [r.copy() for r in r_mms]

        for r_xyz in r_m:
            r_xyz.attrs["UNITS"] = "m"
        with self.assertWarnsRegex(UserWarning, "r is assumed in km"):
            mms.fk_power_spectrum_4sc(e_mms, r_m, b_mms, tint, f_range=[3, 5])

    def test_fk_power_spectrum_4sc_k_bins(self):
        # The wave numbers are the centres of the bins of the power maps: the
        # peak of each map within half a bin of the wave vector
        k_vec = np.array([0.04, -0.02, 0.03])
        e_mms, r_mms, b_mms, tint = self._plane_wave(k_vec)
        result = mms.fk_power_spectrum_4sc(
            e_mms, r_mms, b_mms, tint, num_k=20, f_range=[3, 5]
        )
        d_k = float(result.k_x[1] - result.k_x[0])
        d_k_mag = float(result.k_mag[1] - result.k_mag[0])

        self.assertAlmostEqual(float(result.k_mag[0]), d_k_mag / 2)
        self.assertAlmostEqual(
            float(result.k_x[-1]) + d_k / 2, float(result.k_mag[-1]) + d_k_mag / 2
        )

        for name, value in zip(
            ["k_x", "k_y", "k_z", "k_mag"], [*k_vec, np.linalg.norm(k_vec)]
        ):
            power = np.nan_to_num(result[f"{name}_f"].data)
            i_k = np.unravel_index(np.argmax(power), power.shape)[0]

            if name == "k_mag":
                width = d_k_mag
            else:
                width = d_k

            self.assertLessEqual(abs(result[name].data[i_k] - value / 1e3), width / 2)

    def test_fk_power_spectrum_4sc_odd_length(self):
        # An odd number of samples (the wavelet transform leaves the last
        # out) and an interval of an even number of times ending on the last:
        # the spectrum of the interval ending a sample earlier
        k_vec = np.array([0.04, -0.02, 0.03])
        e_mms, r_mms, b_mms, _ = self._plane_wave(k_vec, n_pts=1023)
        time = e_mms[0].time.data
        result = mms.fk_power_spectrum_4sc(
            e_mms, r_mms, b_mms, [str(time[257]), str(time[-1])], f_range=[3, 5]
        )
        expected = mms.fk_power_spectrum_4sc(
            e_mms, r_mms, b_mms, [str(time[257]), str(time[-2])], f_range=[3, 5]
        )
        xr.testing.assert_identical(result, expected)

    def test_fk_power_spectrum_4sc_vector(self):
        # Vector input: the first component is used
        e_mms, r_mms, b_mms, tint = self._plane_wave(np.array([0.04, -0.02, 0.03]))
        e_vec = [
            pyrf.ts_vec_xyz(e_.time.data, np.stack([e_.data, -e_.data, 0 * e_.data], 1))
            for e_ in e_mms
        ]
        result = mms.fk_power_spectrum_4sc(e_mms, r_mms, b_mms, tint)
        result_vec = mms.fk_power_spectrum_4sc(e_vec, r_mms, b_mms, tint)
        xr.testing.assert_identical(result_vec, result)

    def test_fk_power_spectrum_4sc_position_gap(self):
        # A gap in the positions: the windows without position are left out
        e_mms, r_mms, b_mms, tint = self._plane_wave(np.array([0.04, -0.02, 0.03]))
        r_gap = [r_.copy() for r_ in r_mms]
        r_gap[2].data[400:500] = np.nan
        result = mms.fk_power_spectrum_4sc(e_mms, r_mms, b_mms, tint)
        result_gap = mms.fk_power_spectrum_4sc(e_mms, r_gap, b_mms, tint)
        for key in ["k_x_avg", "k_y_avg", "k_z_avg", "f_avg"]:
            self.assertAlmostEqual(result_gap.attrs[key], result.attrs[key])

        r_nan = [r_.copy() for r_ in r_mms]
        for r_ in r_nan:
            r_.data[:] = np.nan
        with self.assertRaises(ValueError):
            mms.fk_power_spectrum_4sc(e_mms, r_nan, b_mms, tint)

    def test_fk_power_spectrum_4sc_dims(self):
        e_mms, r_mms, b_mms, tint = self._plane_wave(np.array([0.04, -0.02, 0.03]))
        result = mms.fk_power_spectrum_4sc(e_mms, r_mms, b_mms, tint)
        self.assertTupleEqual(result.k_y_f.dims, ("k_y", "f"))
        self.assertTupleEqual(result.k_z_f.dims, ("k_z", "f"))

    def test_fk_power_spectrum_4sc_no_complex_warning(self):
        # The power is real, without ComplexWarning
        e_mms, r_mms, b_mms, tint = self._plane_wave(np.array([0.04, -0.02, 0.03]))

        with warnings.catch_warnings():
            warnings.simplefilter("error", np.exceptions.ComplexWarning)
            mms.fk_power_spectrum_4sc(e_mms, r_mms, b_mms, tint)

    @data(4, 5, 8)
    def test_fk_power_spectrum_4sc_average_windows(self, cav):
        # Contiguous windows of cav samples, labelled by the sample before
        # their centre (even cav) or their centre (odd cav)
        module = sys.modules["pyrfu.mms.fk_power_spectrum_4sc"]
        starts, pos_av = module._average_windows(43, cav)

        self.assertEqual(len(starts), 43 // cav)
        np.testing.assert_array_equal(starts, np.arange(43 // cav) * cav)
        np.testing.assert_array_equal(pos_av - starts, (cav - 1) // 2)
        self.assertLessEqual(starts[-1] + cav, 43)

    def test_fk_power_spectrum_4sc_odd_cav(self):
        # A plane wave recovered with an odd cav, as with the default
        k_vec = np.array([0.04, -0.02, 0.03])
        e_mms, r_mms, b_mms, tint = self._plane_wave(k_vec)
        result = mms.fk_power_spectrum_4sc(
            e_mms, r_mms, b_mms, tint, cav=5, f_range=[3, 5]
        )
        d_k = float(result.k_x[1] - result.k_x[0])
        for key, value in zip(["k_x_avg", "k_y_avg", "k_z_avg"], k_vec):
            self.assertLess(abs(result.attrs[key] - value / 1e3), d_k, key)

    @staticmethod
    def _bins(k, k_min, dk, num_k):
        # Bins of the wave numbers k, the out of range ones in the first or
        # the last bin
        return np.clip(np.floor((k - k_min) / dk).astype(int), 0, num_k - 1)

    def _k_power(self):
        # Wave numbers from -2.5 to 2.5 (out of the bins of [-2, 2[ on both
        # sides) and powers, (time, frequency); the magnitudes shifted below 0
        # for some, which go to the first bin
        rng = np.random.default_rng(0)
        k_x, k_y, k_z = 2.5 * (2 * rng.random((3, 30, 6)) - 1)
        k_mag = np.sqrt(k_x**2 + k_y**2 + k_z**2) - 1.0
        return k_x, k_y, k_z, k_mag, rng.random((30, 6))

    def test_fk_power_spectrum_4sc_power_map(self):
        # Power summed in its (row, column) bins, the samples added in their
        # order (the numba kernels); the helper shared with
        # pyrf.fk_power_spectrum_ampere
        module = sys.modules["pyrfu.pyrf.fk_power_spectrum_ampere"]
        k_x, k_y, _, k_mag, power = self._k_power()
        i_f = np.broadcast_to(np.arange(6), power.shape)

        for k_, k_min, dk in [(k_x, -2.0, 0.5), (k_mag, 0.0, 0.25)]:
            bins = self._bins(k_, k_min, dk, 8)
            expected = np.zeros((6, 8))
            for p_, f_, k_bin in zip(power.ravel(), i_f.ravel(), bins.ravel()):
                expected[f_, k_bin] += p_

            result = module._power_map(power, i_f, bins, 6, 8)
            np.testing.assert_array_equal(result, expected)

        # (k_y, k_x) over some frequencies
        idx_f = [1, 2, 4]
        b_x, b_y = [self._bins(k_[:, idx_f], -2.0, 0.5, 8) for k_ in [k_x, k_y]]
        expected = np.zeros((8, 8))
        np.add.at(expected, (b_y, b_x), power[:, idx_f])
        result = module._power_map(power[:, idx_f], b_y, b_x, 8, 8)
        np.testing.assert_allclose(result, expected, rtol=1e-15)

    def test_fk_power_spectrum_4sc_weighted_mean_std(self):
        # Mean and standard deviation weighted by the power, NaN weights
        # (no power) left out
        module = sys.modules["pyrfu.pyrf.fk_power_spectrum_ampere"]
        x = np.array([1.0, 2.0, 4.0, 8.0])
        weights = np.array([1.0, np.nan, 3.0, 0.5])
        avg, std = module._weighted_mean_std(x, weights)
        keep = np.isfinite(weights)
        expected = np.average(x[keep], weights=weights[keep])
        self.assertAlmostEqual(avg, expected)
        self.assertAlmostEqual(
            std, np.sqrt(np.average((x[keep] - expected) ** 2, weights=weights[keep]))
        )

    def test_fk_power_spectrum_4sc_field_gap(self):
        # A NaN gap in the field: the windows around the gap are left out
        k_vec = np.array([0.04, -0.02, 0.03])
        e_mms, r_mms, b_mms, tint = self._plane_wave(k_vec)
        e_mms[1].data[400:440] = np.nan
        result = mms.fk_power_spectrum_4sc(e_mms, r_mms, b_mms, tint, f_range=[3, 5])
        d_k = float(result.k_x[1] - result.k_x[0])
        for key, value in zip(["k_x_avg", "k_y_avg", "k_z_avg"], k_vec):
            self.assertLess(abs(result.attrs[key] - value / 1e3), d_k, key)


@ddt
class GetDataDownloadTestCase(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module("pyrfu.mms.get_data")

    def test_get_file_content_aws_error(self):
        # S3 errors are raised
        s3_object = mock.Mock(key="mms1/file.cdf")
        s3_object.download_fileobj.side_effect = ClientError(
            {"Error": {"Code": "InternalError", "Message": "We encountered an error"}},
            "GetObject",
        )

        with self.assertLogs("pyrfu", level="ERROR"), self.assertRaises(ClientError):
            self.module._get_file_content_sources("aws", s3_object)

        s3_object.download_fileobj.assert_called_once()  # not retried

    @staticmethod
    def _s3_object(reads):
        # S3 object whose successive downloads write the given contents to the
        # buffer, or raise the given errors
        s3_object = mock.Mock(key="mms1/file.cdf")
        reads = iter(reads)

        def download_fileobj(buffer):
            read = next(reads)
            if isinstance(read, Exception):
                raise read
            buffer.write(read)

        s3_object.download_fileobj.side_effect = download_fileobj
        return s3_object

    def test_get_file_content_aws_parts(self):
        # Downloaded with the boto3 transfer manager (ranged parts, several at
        # a time), not as one stream of get()
        s3_object = self._s3_object([b"cdfdata"])

        content = self.module._get_file_content_sources("aws", s3_object)

        self.assertEqual(content, b"cdfdata")
        s3_object.download_fileobj.assert_called_once()
        s3_object.get.assert_not_called()

    _READ_ERRORS = [
        ResponseStreamingError(error=ConnectionResetError("Connection reset by peer")),
        ReadTimeoutError(endpoint_url="https://s3", error="timed out"),
        IncompleteReadError(actual_bytes=1, expected_bytes=7),
        # a part still failing after the retries of the transfer manager
        RetriesExceededError(ReadTimeoutError(endpoint_url="https://s3", error="t")),
    ]

    @idata(_READ_ERRORS)
    def test_get_file_content_aws_retry(self, error):
        # A connection reset (or timed out) while the file is received: the
        # file is requested again
        s3_object = self._s3_object([error, b"cdfdata"])

        with (
            mock.patch.object(self.module.time, "sleep") as sleep,
            self.assertLogs("pyrfu", level="WARNING") as logs,
        ):
            content = self.module._get_file_content_sources("aws", s3_object)

        self.assertEqual(content, b"cdfdata")
        self.assertEqual(s3_object.download_fileobj.call_count, 2)
        sleep.assert_called_once_with(1)
        self.assertIn("mms1/file.cdf", logs.output[0])

    def test_get_file_content_aws_retry_exhausted(self):
        # Raised after three attempts, 1 s then 2 s apart
        s3_object = self._s3_object(self._READ_ERRORS[:3])

        with (
            mock.patch.object(self.module.time, "sleep") as sleep,
            self.assertLogs("pyrfu", level="WARNING") as logs,
        ):
            with self.assertRaises(IncompleteReadError):
                self.module._get_file_content_sources("aws", s3_object)

        self.assertEqual(s3_object.download_fileobj.call_count, 3)
        self.assertListEqual(sleep.call_args_list, [mock.call(1), mock.call(2)])
        self.assertTrue(logs.output[-1].startswith("ERROR"))

    def test_get_file_content_sdc_error(self):
        session = mock.Mock()
        session.get.side_effect = requests.ConnectionError("connection reset")

        with self.assertLogs("pyrfu", level="ERROR"):
            with self.assertRaises(requests.ConnectionError):
                self.module._get_file_content_sources("sdc", "url", session, {})

    def test_file_label(self):
        # The file name of every kind of listing entry, for the messages
        cache = importlib.import_module("pyrfu.mms._internal.cache")
        name = "mms1_fgm_srvy_l2_20190914_v5.200.0.cdf"
        for file_name in [
            mock.Mock(key=f"spdf/cdaweb/data/mms/mms1/fgm/srvy/l2/2019/09/{name}"),
            cache.RemoteFile("aws", f"mms1/fgm/srvy/l2/2019/09/{name}"),
            f"https://lasp.colorado.edu/mms/sdc/public/files/api/v1/"
            f"download/science?file={name}",
            os.path.join("data", "mms1", "fgm", name),
            name,
        ]:
            self.assertEqual(self.module._file_label(file_name), name)

    def test_get_file_content_sdc_timeout(self):
        # SDC downloads time out instead of hanging on a stalled connection
        session = mock.Mock()
        session.get.return_value = mock.Mock(content=b"cdf")

        content = self.module._get_file_content_sources("sdc", "url", session, {})

        self.assertEqual(content, b"cdf")
        timeout = session.get.call_args.kwargs["timeout"]
        self.assertIsNotNone(timeout)
        self.assertTrue(all(0 < t_ < np.inf for t_ in np.atleast_1d(timeout)))

    def test_get_file_content_sdc_web_page(self):
        # A web page instead of the file (an error page with status 200) is
        # refused, as for the ancillary files
        session = mock.Mock()
        session.get.return_value = mock.Mock(content=b"<!DOCTYPE html><html></html>")

        with self.assertRaisesRegex(ValueError, "web page"):
            self.module._get_file_content_sources("sdc", "url", session, {})

    @data(
        ([], FileNotFoundError, "No files found"),  # no file
        (["url"], requests.ConnectionError, "connection reset"),  # download error
    )
    @unpack
    def test_get_data_keeps_sdc_session(self, file_names, error, message):
        session = mock.Mock()
        session.get.side_effect = requests.ConnectionError("connection reset")
        sources = (file_names, session, {})
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]

        with mock.patch.object(
            self.module, "_list_files_sources", return_value=sources
        ):
            with self.assertRaisesRegex(error, message):
                with (
                    self.assertLogs("pyrfu", level="ERROR")
                    if file_names
                    else nullcontext()
                ):
                    mms.get_data("b_gse_fgm_srvy_l2", tint, 1, source="sdc")

        session.close.assert_not_called()  # shared, cached session

    def test_get_data_local(self):
        # Files of the local data path, read from the disk
        tint = ["2019-09-14T07:54:00", "2019-09-14T07:55:00"]
        content = _cdf_four_columns("2019-09-14T07:54:10")
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "mms1_fgm_srvy_l2_20190914_v5.200.0.cdf")
            with open(path, "wb") as file:
                file.write(content)

            with mock.patch.object(
                self.module, "list_files", return_value=[path]
            ) as list_files:
                result = mms.get_data(
                    "b_gse_fgm_srvy_l2", tint, 1, False, root, source="local"
                )

        # The interval parsed to datetime64, for the listing and its cache key
        np.testing.assert_array_equal(
            list_files.call_args.args[0], np.array(tint, dtype="datetime64[ns]")
        )
        self.assertEqual(list_files.call_args.args[1], "1")
        self.assertEqual(list_files.call_args.args[3], root)
        expected = mms.get_ts(content, "mms1_fgm_b_gse_srvy_l2", tint)
        xr.testing.assert_identical(result, expected)
        self.assertEqual(result.time.dtype, np.dtype("datetime64[ns]"))

    def test_get_data_tint_forms(self):
        # The time interval in the forms of time_clip, with the same listing
        # and data
        tint = ["2019-09-14T07:54:00", "2019-09-14T07:55:00"]
        content = _cdf_four_columns("2019-09-14T07:54:10")
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "mms1_fgm_srvy_l2_20190914_v5.200.0.cdf")
            with open(path, "wb") as file:
                file.write(content)

            with mock.patch.object(
                self.module, "list_files", return_value=[path]
            ) as list_files:
                expected = mms.get_data("b_gse_fgm_srvy_l2", tint, 1, False, root)
                for name, form in _tint_forms(tint).items():
                    with self.subTest(form=name):
                        result = mms.get_data("b_gse_fgm_srvy_l2", form, 1, False, root)
                        xr.testing.assert_identical(result, expected)

        for call in list_files.call_args_list:
            np.testing.assert_array_equal(
                call.args[0], np.array(tint, dtype="datetime64[ns]")
            )

        # Other types: TypeError, before any listing
        for tint in [[0, 1], "2019-09-14T07:54:00"]:
            with self.subTest(tint=tint), self.assertRaises(TypeError):
                mms.get_data("b_gse_fgm_srvy_l2", tint, 1, False, root)

    @data(
        ("SDC", "sdc"),
        ("Local", "local"),
        ("AWS", "aws"),
        ("default", "aws"),
        ("Default", "aws"),
        ("", "aws"),
        (None, "aws"),
    )
    @unpack
    def test_get_data_source(self, source, expected):
        # The source in any case, the default of the configuration if empty or
        # "default", as db_get_ts
        tint = ["2019-09-14T07:54:00", "2019-09-14T07:55:00"]
        with (
            mock.patch.object(
                self.module, "_read_config", return_value={"default": "aws"}
            ),
            mock.patch.object(
                self.module, "_list_files_sources", return_value=([], None, {})
            ) as list_files_sources,
        ):
            with self.assertRaises(FileNotFoundError):
                mms.get_data("b_gse_fgm_srvy_l2", tint, 1, source=source)

        self.assertEqual(list_files_sources.call_args.args[0], expected)

    def test_list_files_sources_sdc(self):
        # Without the cache: the download URLs, with a logged-in session
        session = mock.Mock()
        files = [{"url": "url_0"}, {"url": "url_1"}]
        with (
            mock.patch.object(self.module, "list_files_sdc", return_value=files),
            mock.patch.object(
                self.module, "_login_lasp", return_value=(session, {"a": "b"}, None)
            ),
        ):
            result = self.module._list_files_sources("sdc", TEST_TINT, "1", {})

        self.assertEqual(result, (["url_0", "url_1"], session, {"a": "b"}))

    def test_list_files_sources_aws(self):
        # Without the cache: the S3 objects of the summaries of the listing,
        # which can be downloaded (a summary has no download_fileobj)
        resource = list_files_aws_module._s3_resource()
        files = [{"s3_obj": resource.ObjectSummary("bucket", "mms1/file.cdf")}]
        with mock.patch.object(self.module, "list_files_aws", return_value=files):
            result = self.module._list_files_sources("aws", TEST_TINT, "1", {})

        (s3_object,), sdc_session, headers = result
        self.assertTrue(hasattr(s3_object, "download_fileobj"))
        self.assertEqual(
            (s3_object.bucket_name, s3_object.key), ("bucket", "mms1/file.cdf")
        )
        self.assertEqual((sdc_session, headers), (None, {}))

    def test_list_files_sources_local(self):
        with mock.patch.object(
            self.module, "list_files", return_value=["file.cdf"]
        ) as list_files:
            result = self.module._list_files_sources(
                "local", TEST_TINT, "1", {}, "root"
            )

        self.assertEqual(result, (["file.cdf"], None, {}))
        list_files.assert_called_once()
        self.assertEqual(list_files.call_args.args[1:], ("1", {}, "root"))

    def test_source_not_implemented(self):
        # An unknown source is a ValueError, as in db_get_ts and the other
        # readers, also in the internal helpers (NotImplementedError before
        # 2.6.6)
        with self.assertRaisesRegex(ValueError, "Invalid source"):
            mms.get_data("b_gse_fgm_srvy_l2", [], 1, source="cdaweb")

        with self.assertRaises(ValueError):
            self.module._list_files_sources("cdaweb", TEST_TINT, "1", {})

        with self.assertRaises(ValueError):
            self.module._get_file_content_sources("cdaweb", "file.cdf")


def _sdc_session(chunks=(b"cdf", b"data"), status_error=None, stream_error=None):
    # Mocked SDC session whose get() returns a streamed response
    response = mock.MagicMock()
    if status_error:
        response.raise_for_status.side_effect = status_error

    def iter_content(chunk_size=1):
        for chunk in chunks:
            yield chunk
        if stream_error:
            raise stream_error

    response.iter_content.side_effect = iter_content
    response.json.return_value = {"files": []}
    session = mock.MagicMock()
    session.get.return_value = response
    response.__enter__.return_value = response
    return session


def _write_config(test_case, local):
    # A temporary MMS configuration, never the user's
    directory = tempfile.TemporaryDirectory()
    test_case.addCleanup(directory.cleanup)
    path = os.path.join(directory.name, "mms_config.json")
    with open(path, "w", encoding="utf-8") as file:
        json.dump({"local": local}, file)
    return path


class DownloadAncillaryTestCase(unittest.TestCase):
    _FILE = "MMS1_DEFATT_2019257_2019258.V00"

    def setUp(self):
        self.module = importlib.import_module("pyrfu.mms.download_ancillary")
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = root.name
        files = [{"file_name": self._FILE, "url": "url", "file_size": 7}]
        for name, value in [
            ("list_files_ancillary_sdc", files),
            ("_login_lasp", (_sdc_session(), {}, "")),
        ]:
            patch = mock.patch.object(self.module, name, return_value=value)
            patch.start()
            self.addCleanup(patch.stop)

    def _check(self):
        out_file = os.path.join(self.root, "ancillary", "mms1", "defatt", self._FILE)
        with open(out_file, "rb") as file:
            self.assertEqual(file.read(), b"cdfdata")

    def test_download_ancillary(self):
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]
        self.module.download_ancillary("defatt", tint, 1, self.root)
        self._check()

    def test_download_ancillary_default_path(self):
        # The local data path of the configuration
        config = _write_config(self, self.root)
        db_init = importlib.import_module("pyrfu.mms.db_init")
        with mock.patch.object(db_init, "MMS_CFG_PATH", config):
            tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]
            self.module.download_ancillary("defatt", tint, 1)
        self._check()

    def test_download_ancillary_missing_path(self):
        with self.assertRaises(FileNotFoundError):
            self.module.download_ancillary(
                "defatt", ["2019-09-14T07:54:00", "2019-09-14T08:11:00"], 1, "/bazinga"
            )

    def test_download_ancillary_defq(self):
        # One file for the four spacecraft, in ancillary/mms/defq
        name = "MMS_DEFQ_2019257_2019258.V00"
        self.module.list_files_ancillary_sdc.return_value = [
            {"file_name": name, "url": "url", "file_size": 7}
        ]
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]
        self.module.download_ancillary("defq", tint, 3, self.root)

        with open(
            os.path.join(self.root, "ancillary", "mms", "defq", name), "rb"
        ) as file:
            self.assertEqual(file.read(), b"cdfdata")


class CopyFilesTestCase(unittest.TestCase):
    _SCI = "mms1/fgm/srvy/l2/2019/09/mms1_fgm_srvy_l2_20190914_v5.211.0.cdf"
    _ANC = "ancillary/mms1/defatt/MMS1_DEFATT_2019257_2019258.V00"
    _TINT = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]

    def setUp(self):
        source = tempfile.TemporaryDirectory()
        target = tempfile.TemporaryDirectory()
        self.addCleanup(source.cleanup)
        self.addCleanup(target.cleanup)
        self.source, self.target = source.name, target.name

        for rel_path in [self._SCI, self._ANC]:
            path = os.path.join(self.source, *rel_path.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as file:
                file.write(b"cdfdata")

    def _check(self, rel_path):
        # Same relative path in the target, same content
        with open(os.path.join(self.target, *rel_path.split("/")), "rb") as file:
            self.assertEqual(file.read(), b"cdfdata")

    def test_copy_files(self):
        var = {"inst": "fgm", "tmmode": "srvy", "lev": "l2", "dtype": ""}
        mms.copy_files(var, self._TINT, 1, self.target, self.source)
        self._check(self._SCI)

    def test_copy_files_ancillary(self):
        mms.copy_files_ancillary("defatt", self._TINT, 1, self.target, self.source)
        self._check(self._ANC)

    def test_copy_files_interrupted(self):
        # An interrupted copy leaves no file under the final name (list_files
        # would take it for data) and no temporary file
        def half_copy(src, dst, **_):
            with open(src, "rb") as file_in, open(dst, "wb") as file_out:
                file_out.write(file_in.read()[:3])
            raise KeyboardInterrupt

        var = {"inst": "fgm", "tmmode": "srvy", "lev": "l2", "dtype": ""}

        for name, call in [
            (
                "copy_files",
                lambda: mms.copy_files(var, self._TINT, 1, self.target, self.source),
            ),
            (
                "copy_files_ancillary",
                lambda: mms.copy_files_ancillary(
                    "defatt", self._TINT, 1, self.target, self.source
                ),
            ),
        ]:
            with (
                self.subTest(name=name),
                mock.patch("shutil.copy", half_copy),
                mock.patch("shutil.copy2", half_copy),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    call()

                written = [f for _, _, files in os.walk(self.target) for f in files]
                self.assertListEqual(written, [])

    def test_copy_files_ancillary_defq(self):
        # One file for the four spacecraft, in ancillary/mms/defq
        rel_path = "ancillary/mms/defq/MMS_DEFQ_2019257_2019258.V00"
        path = os.path.join(self.source, *rel_path.split("/"))
        os.makedirs(os.path.dirname(path))
        with open(path, "wb") as file:
            file.write(b"cdfdata")

        mms.copy_files_ancillary("defq", self._TINT, 2, self.target, self.source)
        self._check(rel_path)

    def test_copy_files_default_path(self):
        # The local data path of the configuration
        config = _write_config(self, self.source)
        var = {"inst": "fgm", "tmmode": "srvy", "lev": "l2", "dtype": ""}

        for name, call, rel_path in [
            (
                "copy_files",
                lambda: mms.copy_files(var, self._TINT, 1, self.target),
                self._SCI,
            ),
            (
                "copy_files_ancillary",
                lambda: mms.copy_files_ancillary("defatt", self._TINT, 1, self.target),
                self._ANC,
            ),
        ]:
            with mock.patch.object(
                sys.modules["pyrfu.mms.db_init"], "MMS_CFG_PATH", config
            ):
                call()
            self._check(rel_path)

    def test_copy_files_missing_paths(self):
        var = {"inst": "fgm", "tmmode": "srvy", "lev": "l2", "dtype": ""}
        missing = os.path.join(self.target, "missing")

        for call in [
            lambda: mms.copy_files(var, self._TINT, 1, missing, self.source),
            lambda: mms.copy_files(var, self._TINT, 1, self.target, missing),
            lambda: mms.copy_files_ancillary(
                "defatt", self._TINT, 1, missing, self.source
            ),
            lambda: mms.copy_files_ancillary(
                "defatt", self._TINT, 1, self.target, missing
            ),
        ]:
            with self.assertRaises(FileNotFoundError):
                call()


class DownloadDataTestCase(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module("pyrfu.mms.download_data")

    def test_download_file(self):
        with tempfile.TemporaryDirectory() as root:
            out_file = os.path.join(root, "mms1", "file.cdf")
            session = _sdc_session()
            self.module._download_file(session, "url", {}, out_file, 7)

            with open(out_file, "rb") as file:
                self.assertEqual(file.read(), b"cdfdata")
            self.assertListEqual(os.listdir(os.path.dirname(out_file)), ["file.cdf"])

        timeout = session.get.call_args.kwargs["timeout"]
        self.assertTrue(all(0 < t_ < np.inf for t_ in np.atleast_1d(timeout)))

    def test_download_file_errors(self):
        # Neither an HTTP error page nor an interrupted download leaves a file
        errors = [
            {"status_error": requests.HTTPError("404")},
            {"stream_error": requests.ConnectionError("connection reset")},
        ]
        for error in errors:
            with tempfile.TemporaryDirectory() as root:
                out_file = os.path.join(root, "file.cdf")
                with self.assertRaises(requests.RequestException):
                    self.module._download_file(
                        _sdc_session(**error), "url", {}, out_file
                    )
                self.assertListEqual(os.listdir(root), [])

    def test_download_file_concurrent(self):
        # A second download of the file while the first one is running (e.g.
        # two notebooks on the same interval): both complete
        with tempfile.TemporaryDirectory() as root:
            out_file = os.path.join(root, "file.cdf")

            def first_chunks(chunk_size=1):
                yield b"cdf"
                self.module._download_file(_sdc_session(), "url", {}, out_file)
                yield b"data"

            session = _sdc_session()
            session.get.return_value.iter_content.side_effect = first_chunks
            self.module._download_file(session, "url", {}, out_file)

            with open(out_file, "rb") as file:
                self.assertEqual(file.read(), b"cdfdata")
            self.assertListEqual(os.listdir(root), ["file.cdf"])

    @unittest.skipIf(os.name == "nt", "POSIX file modes")
    def test_download_file_mode(self):
        # The downloaded file has the mode of the files created by the user
        # (umask): the temporary file is not created private
        umask = os.umask(0o022)
        try:
            with tempfile.TemporaryDirectory() as root:
                out_file = os.path.join(root, "file.cdf")
                self.module._download_file(_sdc_session(), "url", {}, out_file)
                mode = os.stat(out_file).st_mode & 0o777
        finally:
            os.umask(umask)

        self.assertEqual(mode, 0o644)

    def test_make_path_local(self):
        # Burst files in a day directory, the local path of the configuration
        # by default, FileNotFoundError for a missing data directory
        var = {"inst": "fpi", "tmmode": "brst", "lev": "l2", "dtype": "des-moms"}
        name = "mms2_fpi_brst_l2_des-moms_20190914075223_v3.4.0.cdf"
        file = {"file_name": name, "timetag": "2019-09-14T07:52:23"}
        with tempfile.TemporaryDirectory() as root:
            with mock.patch.object(
                self.module, "_read_config", return_value={"local": root}
            ):
                result = self.module._make_path_local(file, var, 2)

            expected = os.path.join(
                root, "mms2", "fpi", "brst", "l2", "des-moms", "2019", "09", "14", name
            )
            self.assertEqual(result, expected)

            with self.assertRaises(FileNotFoundError):
                self.module._make_path_local(file, var, 2, os.path.join(root, "x"))

    def test_download_data(self):
        files = [
            {
                "url": "url",
                "file_name": "mms1_fgm_srvy_l2_20190914_v5.211.0.cdf",
                "timetag": "2019-09-14T00:00:00",
                "size": 7,
            }
        ]
        with tempfile.TemporaryDirectory() as root:
            with mock.patch.object(self.module, "list_files_sdc", return_value=files):
                with mock.patch.object(
                    self.module, "_login_lasp", return_value=(_sdc_session(), {}, "")
                ):
                    self.module.download_data(
                        "b_gse_fgm_srvy_l2",
                        ["2019-09-14T07:54:00", "2019-09-14T08:11:00"],
                        1,
                        root,
                    )

            out_file = os.path.join(
                root,
                "mms1",
                "fgm",
                "srvy",
                "l2",
                "",
                "2019",
                "09",
                files[0]["file_name"],
            )
            with open(out_file, "rb") as file:
                self.assertEqual(file.read(), b"cdfdata")

    def test_list_files_sdc_request(self):
        # The SDC listing has a timeout and raises on HTTP errors
        module = importlib.import_module("pyrfu.mms.list_files_sdc")
        var = {"inst": "fgm", "tmmode": "srvy", "lev": "l2", "dtype": ""}
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]

        session = _sdc_session(status_error=requests.HTTPError("500"))
        with mock.patch.object(module, "_login_lasp", return_value=(session, {}, "x/")):
            with self.assertRaises(requests.HTTPError):
                module.list_files_sdc(tint, 1, var)

        self.assertIsNotNone(session.get.call_args.kwargs.get("timeout"))


class GetFeepsTestCase(unittest.TestCase):
    TINT = ["2017-07-23T16:54:24.000", "2017-07-23T17:00:00.000"]

    def setUp(self):
        self.module = importlib.import_module("pyrfu.mms.get_feeps_alleyes")

    # Quality indicator of every eye at the 5 times
    quality = np.array([0, 1, 2, 3, 4])

    def _fake_read(
        self, dset_name, cdf_names, tint, verbose, data_path, source, **kwargs
    ):
        # (time, energy) time series for every variable, (time,) for the
        # quality indicators, the energy bounds without time
        times = generate_timeline(1.0, 5)
        energy = np.arange(1, 4, dtype=float)
        out = {}
        for name in kwargs.get("support_names") or []:
            out[name] = energy + (0.4 if "upper" in name else -0.4)
        for name in cdf_names:
            if "quality_indicator" in name:
                out[name] = xr.DataArray(self.quality, coords=[times], dims=["time"])
            else:
                out[name] = xr.DataArray(
                    np.ones((5, 3)), coords=[times, energy], dims=["time", "Epoch_E"]
                )
        return out

    def test_get_feeps_alleyes_source(self):
        # All the eyes are read at once (one download per file), from the source
        with mock.patch.object(
            self.module, "_db_get_ts_dict", side_effect=self._fake_read
        ) as read:
            out = mms.get_feeps_alleyes("fluxe_brst_l2", self.TINT, 2, source="aws")

        read.assert_called_once()
        dset_name, cdf_names = read.call_args.args[:2]
        self.assertEqual(dset_name, "mms2_feeps_brst_l2_electron")
        self.assertEqual(read.call_args.args[5], "aws")

        eyes = [k for k in out.data_vars if k not in ["spinsectnum", "pitch_angle"]]
        self.assertEqual(len(cdf_names), 2 * len(eyes) + 2)
        self.assertIn(
            "mms2_epd_feeps_brst_l2_electron_top_intensity_sensorid_3", cdf_names
        )
        self.assertIn("energy_top-3", out["top-3"].dims)
        self.assertEqual(out["top-3"].attrs["species"], "electrons")

    def test_get_feeps_alleyes_quality(self):
        # Samples with a quality indicator >= quality_flag are NaN
        with mock.patch.object(
            self.module, "_db_get_ts_dict", side_effect=self._fake_read
        ) as read:
            out = mms.get_feeps_alleyes("fluxe_brst_l2", self.TINT, 2)
            out_2 = mms.get_feeps_alleyes("fluxe_brst_l2", self.TINT, 2, quality_flag=2)
            out_none = mms.get_feeps_alleyes(
                "fluxe_brst_l2", self.TINT, 2, quality_flag=None
            )

        self.assertIn(
            "mms2_epd_feeps_brst_l2_electron_top_quality_indicator_sensorid_3",
            read.call_args_list[0].args[1],
        )
        self.assertFalse(
            any("quality" in name for name in read.call_args_list[2].args[1])
        )

        eyes = [k for k in out.data_vars if k not in ["spinsectnum", "pitch_angle"]]
        self.assertEqual(len(eyes), 18)

        for k in eyes:
            finite = np.isfinite(out[k].data).all(axis=1)
            np.testing.assert_array_equal(finite, [True, True, True, False, False])
            finite = np.isfinite(out_2[k].data).all(axis=1)
            np.testing.assert_array_equal(finite, [True, True, False, False, False])
            self.assertTrue(np.isfinite(out_none[k].data).all())

    def test_get_feeps_alleyes_units(self):
        # Sector masks: one value per spin sector, no quality cut
        with mock.patch.object(
            self.module, "_db_get_ts_dict", side_effect=self._fake_read
        ) as read:
            out = mms.get_feeps_alleyes("maske_brst_l2", self.TINT, 2)
            out_l1b = mms.get_feeps_alleyes("countse_brst_l1b", self.TINT, 2)

        cdf_names = read.call_args_list[0].args[1]
        self.assertFalse(any("quality" in name for name in cdf_names))
        self.assertIn(
            "mms2_epd_feeps_brst_l2_electron_top_sector_mask_sensorid_3", cdf_names
        )
        self.assertEqual(out["top-3"].dims, ("time", "sectornum"))
        self.assertTrue(np.isfinite(out["top-3"].data).all())

        # Counts are in the L1b files, read from the L1b dataset
        dset_name, cdf_names = read.call_args_list[1].args[:2]
        self.assertEqual(dset_name, "mms2_feeps_brst_l1b_electron")
        self.assertIn(
            "mms2_epd_feeps_brst_l1b_electron_top_counts_sensorid_3", cdf_names
        )
        self.assertIn("energy_top-3", out_l1b["top-3"].dims)

        # The intensity errors are derived from the L2 files only
        with self.assertRaisesRegex(ValueError, "fluxerre_brst_l2"):
            mms.get_feeps_alleyes("fluxerre_brst_l1b", self.TINT, 2)

    def test_get_feeps_alleyes_counts_errors_l2(self):
        # L2 counts (100 / percent_error)^2, 0 where the count rate is 0
        # (percent_error 100 or a negative fill there), NaN where the count
        # rate is NaN (no data: percent_error 100 there, 1 count); intensity
        # errors intensity * percent_error / 100, 0 without counts
        percent_error = np.array([50.0, 10.0, 100.0, -2147483648.0, 100.0])
        count_rate = np.array([2.0, 50.0, 0.0, 0.0, np.nan])
        intensity = 7.0 * count_rate

        def fake_read(dset_name, cdf_names, tint, *args, **kwargs):
            out = self._fake_read(dset_name, cdf_names, tint, *args, **kwargs)
            for name in cdf_names:
                for key, value in [
                    ("percent_error", percent_error),
                    ("count_rate", count_rate),
                    ("intensity", intensity),
                ]:
                    if f"_{key}_" in name:
                        out[name] = out[name].copy(data=np.tile(value[:, None], 3))
                        out[name].attrs["UNITS"] = key
            return out

        with mock.patch.object(self.module, "_db_get_ts_dict", side_effect=fake_read):
            counts = mms.get_feeps_alleyes(
                "countse_brst_l2", self.TINT, 2, quality_flag=None
            )
            errors = mms.get_feeps_alleyes(
                "fluxerre_brst_l2", self.TINT, 2, quality_flag=None
            )

        np.testing.assert_array_equal(
            counts["top-3"].data[:, 0], [4, 100, 0, 0, np.nan]
        )
        np.testing.assert_allclose(
            errors["top-3"].data[:, 0], [7.0, 35.0, 0, 0, np.nan]
        )
        self.assertEqual(counts["top-3"].attrs["UNITS"], "counts")
        self.assertEqual(errors["top-3"].attrs["UNITS"], "intensity")
        self.assertIn("energy_top-3", counts["top-3"].dims)
        self.assertEqual(counts.attrs["units_name"], "counts")

    def test_get_feeps_alleyes_energy_bounds(self):
        # Channel bounds read once (not per time), along the eye energies
        with mock.patch.object(
            self.module, "_db_get_ts_dict", side_effect=self._fake_read
        ) as read:
            out = mms.get_feeps_alleyes("fluxe_brst_l2", self.TINT, 2)
            mask = mms.get_feeps_alleyes("maske_brst_l2", self.TINT, 2)

        support = read.call_args_list[0].kwargs["support_names"]
        self.assertIn(
            "mms2_epd_feeps_brst_l2_electron_top_energy_lower_bound_sensorid_3",
            support,
        )
        self.assertEqual(len(support), 36)
        self.assertListEqual(read.call_args_list[1].kwargs["support_names"], [])

        lower = out["top-3"]["energy_lower_bound_top-3"]
        self.assertTupleEqual(lower.dims, ("energy_top-3",))
        np.testing.assert_allclose(lower.data, [0.6, 1.6, 2.6])
        np.testing.assert_allclose(
            out["top-3"]["energy_upper_bound_top-3"].data, [1.4, 2.4, 3.4]
        )
        self.assertNotIn("energy_lower_bound_top-3", mask["top-3"].coords)

        # Files without the channel bounds: no bound coordinates
        def read_no_bounds(*args, **kwargs):
            out = self._fake_read(*args, **kwargs)
            return {k: v for k, v in out.items() if "bound" not in k}

        with mock.patch.object(
            self.module, "_db_get_ts_dict", side_effect=read_no_bounds
        ):
            out = mms.get_feeps_alleyes("fluxe_brst_l2", self.TINT, 2)

        self.assertListEqual(list(out["top-3"].coords), ["time", "energy_top-3"])

    def test_get_feeps_alleyes_ions(self):
        # Survey ions before 2017-08-16: eyes 6-8, from the ion dataset
        with mock.patch.object(
            self.module, "_db_get_ts_dict", side_effect=self._fake_read
        ) as read:
            out = mms.get_feeps_alleyes("cpsi_srvy_l2", self.TINT, 2)

        dset_name, cdf_names = read.call_args.args[:2]
        self.assertEqual(dset_name, "mms2_feeps_srvy_l2_ion")
        self.assertIn(
            "mms2_epd_feeps_srvy_l2_ion_bottom_count_rate_sensorid_8", cdf_names
        )
        eyes = [k for k in out.data_vars if k not in ["spinsectnum", "pitch_angle"]]
        self.assertListEqual(
            eyes, ["top-6", "top-7", "top-8", "bottom-6", "bottom-7", "bottom-8"]
        )
        self.assertEqual(out.attrs["dtype"], "ion")
        self.assertEqual(out["top-6"].attrs["species"], "ions")

    def test_get_feeps_alleyes_input(self):
        # Invalid species and units
        with mock.patch.object(self.module, "_db_get_ts_dict") as read:
            with self.assertRaisesRegex(ValueError, "specie"):
                mms.get_feeps_alleyes("fluxp_brst_l2", self.TINT, 2)

            with self.assertRaisesRegex(ValueError, "Invalid units"):
                mms.get_feeps_alleyes("fluxese_brst_l2", self.TINT, 2)

        read.assert_not_called()

    def test_get_feeps_omni(self):
        # Quick look: bad data, split, sun and omni on the loaded eyes, then
        # averaged over the spins of 12 samples
        module = importlib.import_module("pyrfu.mms.get_feeps_omni")
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 1)
        feeps_alle = mms.feeps_correct_energies(feeps_alle)
        feeps_ref = feeps_alle.copy(deep=True)

        with mock.patch.object(module, "get_feeps_alleyes", return_value=feeps_alle):
            result = mms.get_feeps_omni("fluxe_brst_l2", self.TINT, 1)
            result_spin = mms.get_feeps_omni(
                "fluxe_brst_l2", self.TINT, 1, spin_avg=True
            )

        expected, _ = mms.feeps_split_integral_ch(mms.feeps_remove_bad_data(feeps_ref))
        expected = mms.feeps_omni(mms.feeps_remove_sun(expected))
        xr.testing.assert_identical(result, expected)
        self.assertTrue(np.isfinite(result.data).any())

        expected_spin = mms.feeps_spin_avg(expected, feeps_ref.spinsectnum.data)
        xr.testing.assert_identical(result_spin, expected_spin)
        self.assertEqual(len(result_spin.time), 8)

        xr.testing.assert_identical(feeps_alle, feeps_ref)

    def test_get_feeps_omni_counts(self):
        # Counts summed over the eyes and the spins (not averaged as
        # intensities), from the units of the eyes
        module = importlib.import_module("pyrfu.mms.get_feeps_omni")
        feeps_alle = generate_feeps(64.0, 100, "brst", "electron", "l2", "flux", 1)
        feeps_alle = mms.feeps_correct_energies(feeps_alle)
        feeps_alle.attrs["units_name"] = "counts"
        feeps_ref = feeps_alle.copy(deep=True)

        with mock.patch.object(module, "get_feeps_alleyes", return_value=feeps_alle):
            result = mms.get_feeps_omni("countse_brst_l2", self.TINT, 1, spin_avg=True)

        expected, _ = mms.feeps_split_integral_ch(mms.feeps_remove_bad_data(feeps_ref))
        expected = mms.feeps_omni(mms.feeps_remove_sun(expected), method="sum")
        expected = mms.feeps_spin_avg(
            expected, feeps_ref.spinsectnum.data, method="sum"
        )
        xr.testing.assert_identical(result, expected)

    def test_get_feeps_omni_source(self):
        module = importlib.import_module("pyrfu.mms.get_feeps_omni")

        with mock.patch.object(
            module, "get_feeps_alleyes", side_effect=RuntimeError("stop")
        ) as alleyes:
            with self.assertRaises(RuntimeError):
                mms.get_feeps_omni("fluxe_brst_l2", self.TINT, 2, source="sdc")

        self.assertEqual(alleyes.call_args.kwargs["source"], "sdc")

    @pytest.mark.network
    @unittest.skipUnless(
        os.environ.get("PYRFU_NETWORK_TESTS"), "set PYRFU_NETWORK_TESTS=1 to run"
    )
    def test_get_feeps_alleyes_aws(self):
        out = mms.get_feeps_alleyes(
            "fluxe_brst_l2", self.TINT, 2, verbose=False, source="aws"
        )
        self.assertEqual(len(out.data_vars), 20)
        self.assertGreater(out.sizes["time"], 1000)


def _cdf_four_columns(t_start="2019-09-14T07:54:00"):
    # In-memory CDF with (N, 4) variables labelled as in the MMS files: FGM
    # (x, y, z, r representation), MEC quaternions (qx, qy, qz, qw), MEC B
    # fields (labels only, last one the magnitude), with padded labels, and
    # HPCA vperp (the representation "x,y,z,total" as a string)
    time = np.datetime64(t_start, "ns") + np.arange(5) * np.timedelta64(1, "s")
    data = np.tile([1.0, 2.0, 3.0, 4.0], (5, 1))

    cdf = pycdfpp.CDF()
    cdf.add_variable("Epoch", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000)
    labels = {
        "rep_vec_tot": ["x", "y", "z", "r"],
        "rep_quat": ["qx  ", "qy  ", "qz  ", "qw  "],
        "label_b_gsm": ["b_gsm_x ", "b_gsm_y ", "b_gsm_z ", "b_gsm_mag"],
        "label_other": ["a", "b", "c", "d"],
    }
    for name, values in labels.items():
        cdf.add_variable(name, values=np.array([values]))

    for name, attrs in {
        "mms1_fgm_b_gse_srvy_l2": {"REPRESENTATION_1": "rep_vec_tot"},
        "mms1_mec_quat_eci_to_gse": {"REPRESENTATION_1": "rep_quat"},
        "mms1_mec_bsc_gsm": {"LABL_PTR_1": "label_b_gsm"},
        "mms1_mec_other": {"LABL_PTR_1": "label_other"},
        "mms1_hpca_hplus_vperp": {"REPRESENTATION_1": "x,y,z,total"},
    }.items():
        cdf.add_variable(name, values=data)
        cdf[name].add_attribute("DEPEND_0", "Epoch")
        for key, value in attrs.items():
            cdf[name].add_attribute(key, value)

    return bytes(pycdfpp.save(cdf))


@ddt
class GetTsTestCase(unittest.TestCase):
    def test_get_ts_sector_mask(self):
        # Non-record-varying FEEPS sector mask (1, 64) with an epoch: the same
        # mask at all times, one value per spin sector
        time = np.datetime64("2019-09-14T07:54:00", "ns") + np.arange(
            5
        ) * np.timedelta64(1, "s")
        mask = np.zeros((1, 64))
        mask[0, [3, 40]] = 3.0

        cdf = pycdfpp.CDF()
        cdf.add_variable(
            "epoch", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000
        )
        cdf_name = "mms1_epd_feeps_srvy_l2_electron_top_sector_mask_sensorid_3"
        cdf.add_variable(cdf_name, values=mask, is_nrv=True)
        cdf[cdf_name].add_attribute("DEPEND_0", "epoch")

        tint = list(np.datetime_as_string(time[[1, 3]], "ns"))
        result = get_ts(bytes(pycdfpp.save(cdf)), cdf_name, tint)

        self.assertTupleEqual(result.dims, ("time", "sectornum"))
        np.testing.assert_array_equal(result.time.data, time[1:4])
        np.testing.assert_array_equal(result.sectornum.data, np.arange(64))
        np.testing.assert_array_equal(result.data, np.tile(mask, (3, 1)))

        # A writeable copy, not a view of the file values
        result.data[0, 0] = 1.0
        self.assertEqual(result.data[1, 0], 0.0)

        # A file without records gives an empty mask
        cdf = pycdfpp.CDF()
        cdf.add_variable(
            "epoch", values=time[:0], data_type=pycdfpp.DataType.CDF_TIME_TT2000
        )
        cdf.add_variable(cdf_name, values=mask, is_nrv=True)
        cdf[cdf_name].add_attribute("DEPEND_0", "epoch")
        result = get_ts(bytes(pycdfpp.save(cdf)), cdf_name)
        self.assertTupleEqual(result.shape, (0, 64))

    @data(
        ("mms1_fgm_b_gse_srvy_l2", ["x", "y", "z"]),
        ("mms1_mec_quat_eci_to_gse", ["qx", "qy", "qz", "qw"]),
        ("mms1_mec_bsc_gsm", [0, 1, 2]),
        ("mms1_mec_other", [0, 1, 2, 3]),
        ("mms1_hpca_hplus_vperp", ["x", "y", "z"]),
    )
    @unpack
    def test_get_ts_four_columns(self, cdf_name, comps):
        # Only the magnitude of (x, y, z, magnitude) variables is removed (HPCA
        # "x,y,z,total" included)
        result = get_ts(_cdf_four_columns(), cdf_name)
        np.testing.assert_array_equal(
            result.data[0], [1.0, 2.0, 3.0, 4.0][: len(comps)]
        )
        self.assertListEqual(list(result[result.dims[1]].data), comps)

    @data(
        (1, 0.0, 30.0, 15),  # start times, single record
        (3, 0.0, 30.0, 15),  # start times
        (1, 15.0, 15.0, 0),  # centred times, single record
        (3, 15.0, 15.0, 0),  # centred times
        (3, 0.0, 20.0, 15),  # deltas do not match the 30 ms sampling period
    )
    @unpack
    def test_get_ts_fpi_epoch_shift(self, n_records, d_minus, d_plus, shift):
        # FPI epochs are moved to the centre of [t - delta_minus, t + delta_plus]
        # (in ms), or by half the sampling period if the accumulation does not
        # match it, as mms.variable2ts in irfu-matlab
        time = np.datetime64("2019-09-14T07:54:00", "ns")
        time = time + np.arange(n_records) * np.timedelta64(30, "ms")

        cdf = pycdfpp.CDF()
        cdf.add_variable(
            "Epoch", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000
        )
        cdf["Epoch"].add_attribute("DELTA_MINUS_VAR", "Epoch_minus_var")
        cdf["Epoch"].add_attribute("DELTA_PLUS_VAR", "Epoch_plus_var")
        for name, value in [("Epoch_minus_var", d_minus), ("Epoch_plus_var", d_plus)]:
            cdf.add_variable(name, values=np.array([value]), is_nrv=True)
            cdf[name].add_attribute("UNITS", "ms")
        cdf.add_variable("mms1_des_numberdensity_brst", values=np.ones(n_records))
        cdf["mms1_des_numberdensity_brst"].add_attribute("DEPEND_0", "Epoch")
        content = bytes(pycdfpp.save(cdf))

        if d_minus + d_plus == 30.0 or n_records == 1:
            result = get_ts(content, "mms1_des_numberdensity_brst")
        else:
            with self.assertLogs("pyrfu", level="WARNING"):
                result = get_ts(content, "mms1_des_numberdensity_brst")

        np.testing.assert_array_equal(
            result.time.data, time + np.timedelta64(shift, "ms")
        )

    def test_get_ts_fpi_epoch_shift_rounded(self):
        # Half of 8.2 ms is 4.1 ms to the ns (not truncated to 4099999 ns)
        time = np.array([np.datetime64("2019-09-14T07:54:00", "ns")])
        cdf = pycdfpp.CDF()
        cdf.add_variable(
            "Epoch", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000
        )
        cdf["Epoch"].add_attribute("DELTA_MINUS_VAR", "Epoch_minus_var")
        cdf["Epoch"].add_attribute("DELTA_PLUS_VAR", "Epoch_plus_var")
        for name, value in [("Epoch_minus_var", 0.0), ("Epoch_plus_var", 8.2)]:
            cdf.add_variable(name, values=np.array([value]), is_nrv=True)
            cdf[name].add_attribute("UNITS", "ms")
        cdf.add_variable("mms1_des_numberdensity_brst", values=np.ones(1))
        cdf["mms1_des_numberdensity_brst"].add_attribute("DEPEND_0", "Epoch")
        result = get_ts(bytes(pycdfpp.save(cdf)), "mms1_des_numberdensity_brst")

        np.testing.assert_array_equal(
            result.time.data, time + np.timedelta64(4_100_000, "ns")
        )

    @staticmethod
    def _cdf(cdf_name, values, depends=None, epoch_type=None, n_t=3):
        # In-memory CDF with one variable on an epoch (1 s steps) and its
        # DEPEND_*/REPRESENTATION_* attributes: depends maps the attribute to
        # a support variable (name, values, LABLAXIS or None), or to a string
        time = np.datetime64("2019-09-14T07:54:00", "ns")
        time = time + np.arange(n_t) * np.timedelta64(1, "s")
        cdf = pycdfpp.CDF()
        cdf.add_variable(
            "Epoch",
            values=time,
            data_type=epoch_type or pycdfpp.DataType.CDF_TIME_TT2000,
        )
        cdf.add_variable(cdf_name, values=values)
        cdf[cdf_name].add_attribute("DEPEND_0", "Epoch")

        for key, depend in (depends or {}).items():
            if isinstance(depend, str):
                cdf[cdf_name].add_attribute(key, depend)
                continue

            name, dep_values, label = depend
            if name not in cdf:
                cdf.add_variable(name, values=dep_values)
                if label is not None:
                    cdf[name].add_attribute("LABLAXIS", label)
            cdf[cdf_name].add_attribute(key, name)

        return bytes(pycdfpp.save(cdf)), time

    def test_get_ts_depend_of_missing_dimension(self):
        # HPCA data_quality: 1-D (one flag per sweep) with the DEPEND_1 of the
        # 16 anodes: a time series of the flags
        values = np.array([3, 3, 0], dtype=np.uint16)
        content, _ = self._cdf(
            "mms1_hpca_hplus_data_quality",
            values,
            {"DEPEND_1": ("mms1_hpca_polar_anode_number", np.arange(16), None)},
        )
        result = get_ts(content, "mms1_hpca_hplus_data_quality")
        self.assertTupleEqual(result.dims, ("time",))
        np.testing.assert_array_equal(result.data, values)
        self.assertEqual(result.attrs["DEPEND_1"], "mms1_hpca_polar_anode_number")

    def test_get_ts_fill_values(self):
        # FILLVAL of floating-point data to NaN, as irfu-matlab (e.g. the -1e31
        # of the HPCA moments of the species without data), float32 data with
        # its float32 fill included; integer data unchanged
        cases = [
            (np.array([1.0, -1e31, 3.0]), [-1e31], [1.0, np.nan, 3.0]),
            (
                np.array([1.0, -1e31, 3.0], dtype=np.float32),
                [float(np.float32(-1e31))],
                [1.0, np.nan, 3.0],
            ),
            (np.array([3, 65535, 0], dtype=np.uint16), [65535], [3, 65535, 0]),
            (np.array([1.0, 2.0, 3.0]), [-1e31], [1.0, 2.0, 3.0]),
            (np.array([1.0, np.nan, 3.0]), [np.nan], [1.0, np.nan, 3.0]),
        ]
        for values, fill_val, expected in cases:
            with self.subTest(values=values, fill_val=fill_val):
                content, _ = self._cdf("mms1_hpca_hplus_number_density", values)
                cdf = pycdfpp.load(content)
                cdf["mms1_hpca_hplus_number_density"].add_attribute(
                    "FILLVAL", np.array(fill_val, dtype=values.dtype)
                )
                result = get_ts(
                    bytes(pycdfpp.save(cdf)), "mms1_hpca_hplus_number_density"
                )
                self.assertEqual(result.dtype, values.dtype)
                np.testing.assert_array_equal(result.data, expected)

    def test_get_ts_tensor(self):
        # (time, 3, 3) with the representation "x,y,z" of both dimensions: rcomp
        # and ccomp
        content, time = self._cdf(
            "mms1_dis_prestensor_dbcs_brst",
            np.arange(27.0).reshape(3, 3, 3),
            {"REPRESENTATION_1": "x,y,z", "REPRESENTATION_2": "x,y,z"},
        )
        result = get_ts(content, "mms1_dis_prestensor_dbcs_brst")
        self.assertTupleEqual(result.dims, ("time", "rcomp", "ccomp"))
        np.testing.assert_array_equal(result.rcomp.data, ["x", "y", "z"])
        np.testing.assert_array_equal(result.data, np.arange(27.0).reshape(3, 3, 3))

    def test_get_ts_four_dimensions(self):
        # HPCA azimuths (time, azimuth, anode, energy) with blank labels of
        # DEPEND_1 and DEPEND_3: distinct dimensions; DEPEND_2 and DEPEND_3
        # with the same label: rcomp and ccomp; REPRESENTATION_3
        values = np.arange(3 * 2 * 4 * 5, dtype=float).reshape(3, 2, 4, 5)
        content, _ = self._cdf(
            "mms1_hpca_azimuth_angles_per_ev_degrees",
            values,
            {
                "DEPEND_1": ("mms1_hpca_azimuth_index", np.arange(2.0), " "),
                "DEPEND_2": ("mms1_hpca_polar_anode_number", np.arange(4.0), None),
                "DEPEND_3": ("mms1_hpca_energy_step_number", np.arange(5.0), " "),
            },
        )
        result = get_ts(content, "mms1_hpca_azimuth_angles_per_ev_degrees")
        self.assertTupleEqual(result.dims, ("time", "_1", "comp", "_3"))
        np.testing.assert_array_equal(result.isel(_1=0).data, values[:, 0])

        content, _ = self._cdf(
            "mms1_x",
            values,
            {
                "DEPEND_1": ("energy", np.arange(2.0), "energy"),
                "DEPEND_2": ("phi", np.arange(4.0), None),
                "REPRESENTATION_3": ("theta", np.arange(5.0), None),
            },
        )
        result = get_ts(content, "mms1_x")
        self.assertTupleEqual(result.dims, ("time", "energy", "rcomp", "ccomp"))
        np.testing.assert_array_equal(result.ccomp.data, np.arange(5.0))

    def test_get_ts_depend_tables(self):
        # A (3, 1) table of DEPEND_1 is flattened; "Diffential" fixed in the
        # label; afg/dfg and EDP DCE sensors without DEPEND_1 are x, y, z
        content, _ = self._cdf(
            "mms1_x",
            np.ones((3, 3)),
            {
                "DEPEND_1": (
                    "channels",
                    np.array([[1.0], [2.0], [3.0]]),
                    "Diffential energy channels",
                )
            },
        )
        result = get_ts(content, "mms1_x")
        self.assertTupleEqual(result.dims, ("time", "Differential_energy_channels"))
        np.testing.assert_array_equal(result[result.dims[1]].data, [1.0, 2.0, 3.0])

        for cdf_name in ["mms1_dfg_srvy_l2pre_gse", "mms1_edp_dce_sensor_brst_l2"]:
            depends = {"DEPEND_1": ("label", np.arange(3.0), "x")}
            content, _ = self._cdf(
                cdf_name,
                np.ones((3, 3)),
                depends if "edp" in cdf_name else None,
            )
            result = get_ts(content, cdf_name)
            self.assertTupleEqual(result.dims, ("time", "comp"))
            np.testing.assert_array_equal(result.comp.data, ["x", "y", "z"])

        # Four columns without labels: kept (not a magnitude)
        content, _ = self._cdf("mms1_y", np.ones((3, 4)))
        self.assertTupleEqual(get_ts(content, "mms1_y").shape, (3, 4))

        # No DEPEND_2 nor REPRESENTATION_2
        module = importlib.import_module("pyrfu.mms.get_ts")
        with self.assertRaisesRegex(KeyError, "DEPEND_2"):
            module._get_depend(pycdfpp.load(content), "mms1_y", 2)

    def test_get_ts_epoch_types(self):
        # CDF_EPOCH and CDF_EPOCH16 epochs converted to datetime64 as TT2000
        for epoch_type in [
            pycdfpp.DataType.CDF_EPOCH,
            pycdfpp.DataType.CDF_EPOCH16,
        ]:
            with self.subTest(epoch_type=str(epoch_type)):
                content, time = self._cdf("mms1_x", np.arange(3.0), None, epoch_type)
                result = get_ts(content, "mms1_x")
                np.testing.assert_array_equal(result.time.data, time)

        # Times that are not a CDF time: TypeError
        cdf = pycdfpp.CDF()
        cdf.add_variable("Epoch", values=np.arange(3.0))
        cdf.add_variable("mms1_x", values=np.arange(3.0))
        cdf["mms1_x"].add_attribute("DEPEND_0", "Epoch")
        with self.assertRaisesRegex(TypeError, "not a CDF time"):
            get_ts(bytes(pycdfpp.save(cdf)), "mms1_x")

    def test_get_ts_tint_types(self):
        # tint in the forms of time_clip; other types raise TypeError
        content, time = self._cdf("mms1_x", np.arange(5.0), n_t=5)
        result = get_ts(content, "mms1_x", list(time[[1, 3]]))
        np.testing.assert_array_equal(result.time.data, time[1:4])

        for name, tint in _tint_forms(list(time[[1, 3]].astype(str))).items():
            with self.subTest(form=name):
                xr.testing.assert_identical(get_ts(content, "mms1_x", tint), result)

        for tint in [[1, 3], "2019-09-14T07:54:01"]:
            with self.subTest(tint=tint), self.assertRaises(TypeError):
                get_ts(content, "mms1_x", tint)

    @data(
        ("s", 0.0, 0.03, None),
        ("min", 0.0, 0.0005, UserWarning),
        (None, 0.0, 0.03, UserWarning),
    )
    @unpack
    def test_get_ts_fpi_epoch_units(self, units, d_minus, d_plus, warning):
        # Delta variables in s (or with unclear units, taken as s, with a
        # warning) for the shift of the FPI epochs to the centre
        time = np.datetime64("2019-09-14T07:54:00", "ns")
        time = time + np.arange(3) * np.timedelta64(30, "ms")
        cdf = pycdfpp.CDF()
        cdf.add_variable(
            "Epoch", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000
        )
        cdf["Epoch"].add_attribute("DELTA_MINUS_VAR", "Epoch_minus_var")
        cdf["Epoch"].add_attribute("DELTA_PLUS_VAR", "Epoch_plus_var")
        for name, value in [("Epoch_minus_var", d_minus), ("Epoch_plus_var", d_plus)]:
            cdf.add_variable(name, values=np.array([value]), is_nrv=True)
            if units is not None:
                cdf[name].add_attribute("UNITS", units)
        cdf.add_variable("mms1_des_numberdensity_brst", values=np.ones(3))
        cdf["mms1_des_numberdensity_brst"].add_attribute("DEPEND_0", "Epoch")
        content = bytes(pycdfpp.save(cdf))

        with self.assertWarns(warning) if warning else warnings.catch_warnings():
            if warning is None:
                warnings.simplefilter("error")
            result = get_ts(content, "mms1_des_numberdensity_brst")

        np.testing.assert_array_equal(result.time.data, time + np.timedelta64(15, "ms"))

    @data(("min", r"Epoch_(minus|plus)_var: units 'min' unclear"), (None, "no units"))
    @unpack
    def test_get_ts_fpi_epoch_units_warning(self, units, message):
        # The warning names the variable and its units (" units are not
        # clear, assume s")
        time = np.datetime64("2019-09-14T07:54:00", "ns")
        time = time + np.arange(3) * np.timedelta64(30, "ms")
        cdf = pycdfpp.CDF()
        cdf.add_variable(
            "Epoch", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000
        )
        cdf["Epoch"].add_attribute("DELTA_MINUS_VAR", "Epoch_minus_var")
        cdf["Epoch"].add_attribute("DELTA_PLUS_VAR", "Epoch_plus_var")
        for name in ["Epoch_minus_var", "Epoch_plus_var"]:
            cdf.add_variable(name, values=np.array([0.0]), is_nrv=True)
            if units is not None:
                cdf[name].add_attribute("UNITS", units)
        cdf.add_variable("mms1_des_numberdensity_brst", values=np.ones(3))
        cdf["mms1_des_numberdensity_brst"].add_attribute("DEPEND_0", "Epoch")

        with self.assertWarnsRegex(UserWarning, message):
            get_ts(bytes(pycdfpp.save(cdf)), "mms1_des_numberdensity_brst")

    def test_get_ts_fpi_epoch_small_mismatch(self):
        # Deltas within 1 % of the sampling period: half the sampling period
        # without warning, as irfu-matlab mms.variable2ts (any mismatch)
        time = np.datetime64("2019-09-14T07:54:00", "ns")
        time = time + np.arange(3) * np.timedelta64(30, "ms")
        cdf = pycdfpp.CDF()
        cdf.add_variable(
            "Epoch", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000
        )
        cdf["Epoch"].add_attribute("DELTA_MINUS_VAR", "Epoch_minus_var")
        cdf["Epoch"].add_attribute("DELTA_PLUS_VAR", "Epoch_plus_var")
        for name, value in [("Epoch_minus_var", 0.0), ("Epoch_plus_var", 30.1)]:
            cdf.add_variable(name, values=np.array([value]), is_nrv=True)
            cdf[name].add_attribute("UNITS", "ms")
        cdf.add_variable("mms1_des_numberdensity_brst", values=np.ones(3))
        cdf["mms1_des_numberdensity_brst"].add_attribute("DEPEND_0", "Epoch")

        with self.assertNoLogs("pyrfu", level="WARNING"):
            result = get_ts(bytes(pycdfpp.save(cdf)), "mms1_des_numberdensity_brst")

        np.testing.assert_array_equal(result.time.data, time + np.timedelta64(15, "ms"))

    def test_get_ts_not_supported(self):
        # A variable that is not a time series (no epoch DEPEND_0): ValueError;
        # a fourth dimension of components: NotImplementedError
        cdf = pycdfpp.CDF()
        cdf.add_variable("mms1_x", values=np.ones((3, 2)))
        with self.assertRaisesRegex(ValueError, "not a time series"):
            get_ts(bytes(pycdfpp.save(cdf)), "mms1_x")

        content, _ = self._cdf(
            "mms1_x",
            np.ones((3, 2, 4, 3)),
            {
                "DEPEND_1": ("energy", np.arange(2.0), "energy"),
                "DEPEND_2": ("phi", np.arange(4.0), None),
                "REPRESENTATION_3": "x,y,z",
            },
        )
        with self.assertRaises(NotImplementedError):
            get_ts(content, "mms1_x")


def _cdf_fpi_brst_spectr(
    n_records, t_start="2019-09-14T07:54:00", offset=0.0, alternate=0.0
):
    # In-memory FPI burst electron omni spectrogram as in the L2 moments files:
    # record varying energy table (DEPEND_1), start times with deltas; the
    # odd records with the energies + alternate (two tables, early mission)
    time = np.datetime64(t_start, "ns") + np.arange(n_records) * np.timedelta64(
        30, "ms"
    )
    energy = np.tile(10.0 * 1.3 ** np.arange(32) + offset, (n_records, 1))
    energy[1::2] += alternate

    cdf = pycdfpp.CDF()
    cdf.add_variable("Epoch", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000)
    cdf["Epoch"].add_attribute("DELTA_MINUS_VAR", "Epoch_minus_var")
    cdf["Epoch"].add_attribute("DELTA_PLUS_VAR", "Epoch_plus_var")
    for name, value in [("Epoch_minus_var", 0.0), ("Epoch_plus_var", 30.0)]:
        cdf.add_variable(name, values=np.array([value]), is_nrv=True)
        cdf[name].add_attribute("UNITS", "ms")
    cdf.add_variable("mms1_des_energy_brst", values=energy.reshape(-1, 32))
    cdf["mms1_des_energy_brst"].add_attribute("LABLAXIS", "energy")
    cdf.add_variable(
        "mms1_des_energyspectr_omni_brst",
        values=np.arange(n_records * 32, dtype=float).reshape(-1, 32),
    )
    cdf["mms1_des_energyspectr_omni_brst"].add_attribute("DEPEND_0", "Epoch")
    cdf["mms1_des_energyspectr_omni_brst"].add_attribute(
        "DEPEND_1", "mms1_des_energy_brst"
    )
    return bytes(pycdfpp.save(cdf))


@ddt
class GetTsRecordVaryingTableTestCase(unittest.TestCase):
    cdf_name = "mms1_des_energyspectr_omni_brst"

    @data(0, 1, 4, 5)
    def test_get_ts_record_varying_table(self, n_records):
        # 0, 1, 4 and 5 records: an empty table for 0 records, and 4 records
        # not taken as the components x, y, z, r
        result = get_ts(_cdf_fpi_brst_spectr(n_records), self.cdf_name)
        self.assertTupleEqual(result.shape, (n_records, 32))
        self.assertTupleEqual(result.energy.shape, (32,))
        if n_records:
            np.testing.assert_allclose(result.energy.data, 10.0 * 1.3 ** np.arange(32))
        else:
            self.assertTrue(np.all(np.isnan(result.energy.data)))

    def test_get_ts_alternating_tables(self):
        # Two alternating energy tables (FPI burst, early mission): each record
        # keeps its table, as pyrf.ts_spectr
        n_records = 6
        content = _cdf_fpi_brst_spectr(n_records, alternate=0.5)
        constant = get_ts(_cdf_fpi_brst_spectr(n_records), self.cdf_name)
        result = get_ts(content, self.cdf_name)

        self.assertIsInstance(result, xr.Dataset)
        self.assertEqual(result.data.dims, ("time", "idx0"))
        self.assertEqual(result.energy.dims, ("time", "idx0"))
        expected = np.tile(10.0 * 1.3 ** np.arange(32), (n_records, 1))
        expected[1::2] += 0.5
        np.testing.assert_allclose(result.energy.data, expected)
        np.testing.assert_array_equal(result.data.data, constant.data)
        np.testing.assert_array_equal(result.time.data, constant.time.data)
        self.assertEqual(result.data.attrs, constant.attrs)
        self.assertEqual(result.energy.attrs, constant.energy.attrs)
        self.assertEqual(result.time.attrs, constant.time.attrs)

    def test_get_ts_alternating_tables_clipped(self):
        # One record in the interval: a DataArray with the energies of that
        # record
        content = _cdf_fpi_brst_spectr(6, alternate=0.5)
        times = get_ts(_cdf_fpi_brst_spectr(6), self.cdf_name).time.data
        result = get_ts(content, self.cdf_name, [times[1], times[1]])

        self.assertIsInstance(result, xr.DataArray)
        self.assertEqual(result.shape, (1, 32))
        np.testing.assert_allclose(
            result.energy.data, 10.0 * 1.3 ** np.arange(32) + 0.5
        )
        self.assertEqual(result.energy.attrs["LABLAXIS"], "energy")

    def test_get_ts_alternating_tables_no_record(self):
        # No record in the interval: a DataArray with the first table, as
        # without the per-record tables
        content = _cdf_fpi_brst_spectr(6, alternate=0.5)
        result = get_ts(
            content, self.cdf_name, ["2019-09-15T00:00", "2019-09-15T00:01"]
        )
        self.assertIsInstance(result, xr.DataArray)
        self.assertEqual(result.shape, (0, 32))
        np.testing.assert_allclose(result.energy.data, 10.0 * 1.3 ** np.arange(32))

    @staticmethod
    def _cdf_3d(alternate):
        # 3-D variable (time, energy, pitch angle) with a record varying
        # energy table, alternating if alternate
        time = np.datetime64("2019-09-14T07:54:00", "ns") + np.arange(
            4
        ) * np.timedelta64(30, "ms")
        energy = np.tile(10.0 * 1.3 ** np.arange(4), (4, 1))
        energy[1::2] += alternate
        cdf = pycdfpp.CDF()
        cdf.add_variable(
            "Epoch", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000
        )
        cdf.add_variable("mms1_energy", values=energy)
        cdf["mms1_energy"].add_attribute("LABLAXIS", "energy")
        cdf.add_variable("mms1_pa", values=np.array([[30.0, 90.0, 150.0]]), is_nrv=True)
        cdf["mms1_pa"].add_attribute("LABLAXIS", "pa")
        cdf.add_variable("mms1_x", values=np.ones((4, 4, 3)))
        for key, value in [
            ("DEPEND_0", "Epoch"),
            ("DEPEND_1", "mms1_energy"),
            ("DEPEND_2", "mms1_pa"),
        ]:
            cdf["mms1_x"].add_attribute(key, value)

        return bytes(pycdfpp.save(cdf)), energy

    def test_get_ts_varying_axis_3d_warns(self):
        # A 3-D variable with a varying table: the first record, with a
        # warning (not a spectrum); without a warning if the table is the
        # same at all times
        content, energy = self._cdf_3d(0.5)

        with self.assertLogs("pyrfu.mms.get_ts", level="WARNING") as logs:
            result = get_ts(content, "mms1_x")

        self.assertIn("changes with time", logs.output[0])
        self.assertEqual(result.dims, ("time", "energy", "pa"))
        np.testing.assert_allclose(result.energy.data, energy[0])

        content, energy = self._cdf_3d(0.0)

        with self.assertNoLogs("pyrfu.mms.get_ts", level="WARNING"):
            result = get_ts(content, "mms1_x")

        np.testing.assert_allclose(result.energy.data, energy[0])

    def test_get_data_alternating_tables(self):
        # get_data over two files with alternating tables: one spectrum with
        # the table of each record
        module = importlib.import_module("pyrfu.mms.get_data")
        contents = [
            _cdf_fpi_brst_spectr(4, "2019-09-14T07:54:00", alternate=0.5),
            _cdf_fpi_brst_spectr(4, "2019-09-14T07:54:01", alternate=0.5),
        ]
        tint = ["2019-09-14T07:53:59", "2019-09-14T07:54:02"]

        with tempfile.TemporaryDirectory() as root:
            paths = []
            for i, content in enumerate(contents):
                path = os.path.join(root, f"mms1_fpi_brst_l2_des-moms_{i}.cdf")
                with open(path, "wb") as file:
                    file.write(content)
                paths.append(path)

            # The local files (not the default resource of the user's
            # configuration, e.g. AWS)
            with mock.patch.object(module, "list_files", return_value=paths):
                result = mms.get_data(
                    "defe_fpi_brst_l2", tint, 1, False, root, source="local"
                )

        self.assertIsInstance(result, xr.Dataset)
        self.assertEqual(result.energy.shape, (8, 32))
        np.testing.assert_allclose(
            result.energy.data[:, 0], [10.0, 10.5, 10.0, 10.5, 10.0, 10.5, 10.0, 10.5]
        )

    def _get_data_local(self, var_str, contents, tint):
        # get_data on local files of the given contents
        module = importlib.import_module("pyrfu.mms.get_data")

        with tempfile.TemporaryDirectory() as root:
            paths = []
            for i, content in enumerate(contents):
                path = os.path.join(root, f"mms1_l2_file_{i:d}.cdf")
                with open(path, "wb") as file:
                    file.write(content)
                paths.append(path)

            with mock.patch.object(module, "list_files", return_value=paths):
                out = mms.get_data(var_str, tint, 1, False, root, source="local")

        return out

    def test_get_data_dist_files(self):
        # The skymaps of the distribution files are read by get_dist, their
        # other variables (avgf1counts, the average one-count level of each
        # energy) by get_ts; the DES photoelectron model of the distaux files
        # is a skymap
        tint = ["2019-09-14T07:54:09", "2019-09-14T07:54:12"]
        cdf = pycdfpp.load(_cdf_fpi_dist(4))
        cdf.add_variable("mms1_dis_avgf1counts_brst", values=np.ones((4, 5)))
        cdf["mms1_dis_avgf1counts_brst"].add_attribute("DEPEND_0", "Epoch")
        result = self._get_data_local(
            "avgf1countsi_fpi_brst_l2", [bytes(pycdfpp.save(cdf))], tint
        )
        self.assertIsInstance(result, xr.DataArray)
        self.assertTupleEqual(result.shape, (4, 5))

        content = _cdf_fpi_dist(4, "fast", "des")
        cdf = pycdfpp.load(content)
        dist = cdf["mms1_des_dist_fast"]
        cdf.add_variable("mms1_des_disterr_photo_fast", values=dist.values)
        for i, dep in enumerate(["Epoch", "phi", "theta", "energy"]):
            name = dep if dep == "Epoch" else f"mms1_des_{dep}_fast"
            cdf["mms1_des_disterr_photo_fast"].add_attribute(f"DEPEND_{i:d}", name)
        result = self._get_data_local(
            "pdphotoe_fpi_fast_l2", [bytes(pycdfpp.save(cdf))], tint
        )
        expected = mms.get_dist(content, "mms1_des_dist_fast", tint)
        self.assertIsInstance(result, xr.Dataset)
        np.testing.assert_array_equal(result.data.data, expected.data.data)

        # The time offsets of the bins of the burst files: a skymap too
        content = _cdf_fpi_dist(4)
        cdf = pycdfpp.load(content)
        dist = cdf["mms1_dis_dist_brst"]
        cdf.add_variable("mms1_dis_steptimeoffsets_brst", values=dist.values)
        for i, dep in enumerate(["Epoch", "phi", "theta", "energy"]):
            name = dep if dep == "Epoch" else f"mms1_dis_{dep}_brst"
            cdf["mms1_dis_steptimeoffsets_brst"].add_attribute(f"DEPEND_{i:d}", name)
        result = self._get_data_local(
            "pdtoffi_fpi_brst_l2", [bytes(pycdfpp.save(cdf))], tint
        )
        expected = mms.get_dist(content, "mms1_dis_dist_brst", tint)
        self.assertIsInstance(result, xr.Dataset)
        np.testing.assert_array_equal(result.data.data, expected.data.data)

    @staticmethod
    def _cdf_edi(t_start, n_records, depend_1=None):
        # In-memory EDI burst efield file with the E field in GSE, or a "null
        # file" with only the times (no records: EDI not in EFIELD mode), and
        # optionally a DEPEND_1 of the E field
        time = np.datetime64(t_start, "ns") + np.arange(max(n_records, 1)) * (
            np.timedelta64(1, "s")
        )
        cdf = pycdfpp.CDF()
        cdf.add_variable(
            "Epoch", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000
        )
        if n_records:
            name = "mms1_edi_e_gse_brst_l2"
            values = np.arange(3.0 * n_records).reshape(n_records, 3)
            cdf.add_variable(name, values=values)
            cdf[name].add_attribute("DEPEND_0", "Epoch")
            if depend_1 is not None:
                cdf[name].add_attribute("DEPEND_1", depend_1)
        return bytes(pycdfpp.save(cdf))

    def test_get_data_null_files(self):
        # The files without the variable (the EDI null files) are skipped with
        # a warning; KeyError if none has it
        tint = ["2019-09-14T07:54:00", "2019-09-14T07:55:00"]
        contents = [
            self._cdf_edi("2019-09-14T07:54:00", 0),
            self._cdf_edi("2019-09-14T07:54:10", 4),
            self._cdf_edi("2019-09-14T07:54:30", 0),
        ]

        with self.assertLogs("pyrfu.mms.get_data", "WARNING") as logs:
            result = self._get_data_local("e_gse_edi_brst_l2", contents, tint)

        self.assertEqual(len(logs.records), 2)
        self.assertIn("file skipped", logs.output[0])
        np.testing.assert_array_equal(result.data, np.arange(12.0).reshape(4, 3))

        with self.assertRaisesRegex(KeyError, "in none of the files"):
            self._get_data_local("e_gse_edi_brst_l2", contents[::2], tint)

        # A file with the variable but not its DEPEND_1: the error of get_ts
        content = self._cdf_edi("2019-09-14T07:54:10", 4, "missing_label")
        with self.assertRaisesRegex(KeyError, "missing_label"):
            self._get_data_local("e_gse_edi_brst_l2", [content], tint)

    def test_get_data_spacecraft_list(self):
        # A sequence of spacecraft: the list of their time series, in the same
        # order, each from the files of its spacecraft
        module = importlib.import_module("pyrfu.mms.get_data")
        tint = ["2019-09-14T07:54:00", "2019-09-14T07:55:00"]

        with tempfile.TemporaryDirectory() as root:
            paths = {}
            time = np.datetime64("2019-09-14T07:54:10", "ns") + np.arange(4) * (
                np.timedelta64(1, "s")
            )
            for mms_id in ["1", "2"]:
                cdf = pycdfpp.CDF()
                cdf.add_variable(
                    "Epoch", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000
                )
                name = f"mms{mms_id}_edi_e_gse_brst_l2"
                cdf.add_variable(name, values=float(mms_id) * np.ones((4, 3)))
                cdf[name].add_attribute("DEPEND_0", "Epoch")
                paths[mms_id] = os.path.join(root, f"mms{mms_id}_edi.cdf")
                with open(paths[mms_id], "wb") as file:
                    file.write(bytes(pycdfpp.save(cdf)))

            with mock.patch.object(
                module, "list_files", side_effect=lambda t, i, *_: [paths[i]]
            ):
                result = mms.get_data(
                    "e_gse_edi_brst_l2", tint, [2, 1], False, root, source="local"
                )

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)
        np.testing.assert_array_equal(result[0].data, 2.0)
        np.testing.assert_array_equal(result[1].data, 1.0)

    @data([1, 2, 3, 4], (np.int64(3), "4"), range(1, 5))
    def test_get_data_spacecraft_dispatch(self, mms_ids):
        # Any sequence of indices (int, numpy int or str): one read per
        # spacecraft, as str; a single index (int, numpy int or str) gives
        # its time series; the deprecation warning of a key raised once,
        # pointing at the caller
        module = importlib.import_module("pyrfu.mms.get_data")
        tint = ["2019-09-14T07:54:00", "2019-09-14T07:55:00"]

        with mock.patch.object(
            module, "_get_data", side_effect=lambda *a: a[2]
        ) as read:
            result = mms.get_data("e_gse_edi_brst_l2", tint, mms_ids)
            self.assertListEqual(result, [str(i) for i in mms_ids])
            self.assertEqual(read.call_count, len(mms_ids))

            for mms_id in [np.int64(2), "2", 2]:
                self.assertEqual(mms.get_data("b_gse_fgm_srvy_l2", tint, mms_id), "2")

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                mms.get_data("vhplus_gsm_hpca_srvy_l2", tint, mms_ids)

        future = [w for w in caught if issubclass(w.category, FutureWarning)]
        self.assertEqual(len(future), 1)
        self.assertEqual(os.path.basename(future[0].filename), "test_mms.py")

    @staticmethod
    def _cdf_edi_amb(t_start, names, n_records=4, energy=None, units=None):
        # In-memory EDI ambient file with the given (name, time base) data
        # variables of 4 records (a time base per name), their errors (support
        # data), a variable without VAR_TYPE, optionally the UNITS of the data
        # variables ({name: units}) and the energy of the GDUs on a time base
        # of its own (epoch_timetag, 2 records)
        units = units or {}
        cdf = pycdfpp.CDF()
        t_0 = np.datetime64(t_start, "ns")
        for base in sorted({base for _, base in names}):
            time = t_0 + np.arange(n_records) * np.timedelta64(250, "ms")
            if base == "Epoch_90":
                time = time + np.timedelta64(125, "ms")
            cdf.add_variable(
                base, values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000
            )
        for i, (name, base) in enumerate(names):
            for full, var_type, scale in [
                (f"mms1_edi_{name}_srvy_l2", "data", 1.0),
                (f"mms1_edi_{name}_delta_srvy_l2", "support_data", 0.1),
            ]:
                cdf.add_variable(full, values=scale * (np.arange(n_records) + i))
                cdf[full].add_attribute("DEPEND_0", base)
                cdf[full].add_attribute("VAR_TYPE", var_type)
            if name in units:
                cdf[f"mms1_edi_{name}_srvy_l2"].add_attribute("UNITS", units[name])
        cdf.add_variable("mms1_edi_label", values=np.ones(n_records))
        if energy is not None:
            time = t_0 + np.arange(2) * np.timedelta64(500, "ms")
            cdf.add_variable(
                "epoch_timetag", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000
            )
            for gdu in [1, 2]:
                name = f"mms1_edi_energy_gdu{gdu:d}_srvy_l2"
                cdf.add_variable(name, values=np.asarray(energy, dtype=np.uint16))
                cdf[name].add_attribute("DEPEND_0", "epoch_timetag")
                cdf[name].add_attribute("VAR_TYPE", "support_data")
        return bytes(pycdfpp.save(cdf))

    def test_get_data_edi_datasets(self):
        # The keys of the EDI ambient datasets give a Dataset of the data
        # variables and their errors of the files; a time dimension per time
        # base when the file has several; the null files skipped; ValueError
        # when the variables change between files
        tint = ["2019-09-14T07:54:00", "2019-09-14T07:55:00"]
        names = [("flux1_0", "Epoch_0_180"), ("flux1_90_gdu1", "Epoch_90")]
        contents = [
            self._cdf_edi_amb("2019-09-14T07:54:00", names),
            self._cdf_edi("2019-09-14T07:54:10", 0),
            self._cdf_edi_amb("2019-09-14T07:54:20", names),
        ]
        with self.assertLogs("pyrfu.mms.get_data", "WARNING"):
            result = self._get_data_local("flux-amb-alt-cc_edi_srvy_l2", contents, tint)

        self.assertIsInstance(result, xr.Dataset)
        self.assertListEqual(
            sorted(result),
            ["flux1_0", "flux1_0_delta", "flux1_90_gdu1", "flux1_90_gdu1_delta"],
        )
        self.assertTupleEqual(result.flux1_0.dims, ("time_0_180",))
        self.assertTupleEqual(result.flux1_90_gdu1_delta.dims, ("time_90",))
        np.testing.assert_array_equal(result.flux1_90_gdu1.data, [1, 2, 3, 4] * 2)

        names = [("flux1_0", "Epoch")]
        content = self._cdf_edi_amb("2019-09-14T07:54:00", names)
        result = self._get_data_local("flux-amb_edi_srvy_l2", [content], tint)
        self.assertTupleEqual(result.flux1_0_delta.dims, ("time",))

        # The energies of the GDUs on their own time base
        content = self._cdf_edi_amb("2019-09-14T07:54:00", names, energy=[500, 250])
        result = self._get_data_local("flux-amb_edi_srvy_l2", [content], tint)
        self.assertTupleEqual(result.flux1_0.dims, ("time",))
        self.assertTupleEqual(result.energy_gdu2.dims, ("time_timetag",))
        np.testing.assert_array_equal(result.energy_gdu1.data, [500, 250])

        other = self._cdf_edi_amb("2019-09-14T07:54:20", [("flux1_180", "Epoch")])
        with self.assertRaisesRegex(ValueError, "variables change between files"):
            self._get_data_local("flux-amb_edi_srvy_l2", [content, other], tint)

    def test_get_data_edi_q0_trajectories(self):
        # The q0 trajectories of GDU2 are in degrees, as those of GDU1,
        # although their UNITS say rad: read as deg
        tint = ["2019-09-14T07:54:00", "2019-09-14T07:55:00"]
        names = [("traj_gse_gdu1", "Epoch_gdu1"), ("traj_gse_gdu2", "Epoch_gdu2")]
        units = {"traj_gse_gdu1": "deg", "traj_gse_gdu2": "rad"}
        content = self._cdf_edi_amb("2019-09-14T07:54:00", names, units=units)
        result = self._get_data_local("counts-q0_edi_srvy_l2", [content], tint)

        for gdu in [1, 2]:
            self.assertEqual(result[f"traj_gse_gdu{gdu:d}"].attrs["UNITS"], "deg")

    def test_get_ts_append_empty_file(self):
        # As get_data: a file without records, before or after a file with
        # data, gives the data and the energies of the latter
        empty = get_ts(_cdf_fpi_brst_spectr(0), self.cdf_name)
        full = get_ts(_cdf_fpi_brst_spectr(5, offset=1.0), self.cdf_name)
        for result in [pyrf.ts_append(empty, full), pyrf.ts_append(full, empty)]:
            xr.testing.assert_identical(result, full)


def _cdf_fpi_brst_dist(n_records, t_start, deltas=False, energy_delta=True):
    # In-memory FPI burst ion distribution laid out as in the L2 files: record
    # varying phi, energy, steptable parity and energy deltas, with alternating
    # energy tables (no energy0 and energy1 variables), and optionally the
    # accumulation of the start times (Epoch_minus_var 0, Epoch_plus_var 150 ms)
    time = np.datetime64(t_start, "ns") + np.arange(n_records) * np.timedelta64(
        150, "ms"
    )
    parity = np.arange(n_records) % 2
    energies = np.array(
        [[10.0, 20.0, 40.0, 80.0, 160.0], [12.0, 24.0, 48.0, 96.0, 192.0]]
    )

    cdf = pycdfpp.CDF()
    cdf.add_variable("Epoch", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000)
    if deltas:
        cdf["Epoch"].add_attribute("DELTA_MINUS_VAR", "Epoch_minus_var")
        cdf["Epoch"].add_attribute("DELTA_PLUS_VAR", "Epoch_plus_var")
        for name, value in [("Epoch_minus_var", 0.0), ("Epoch_plus_var", 150.0)]:
            cdf.add_variable(name, values=np.array([value]), is_nrv=True)
            cdf[name].add_attribute("UNITS", "ms")
    cdf.add_variable(
        "mms1_dis_phi_brst", values=np.tile(np.arange(4.0), (n_records, 1))
    )
    cdf.add_variable("mms1_dis_theta_brst", values=np.arange(3.0)[None], is_nrv=True)
    cdf.add_variable("mms1_dis_energy_brst", values=energies[parity].reshape(-1, 5))
    cdf.add_variable("mms1_dis_steptable_parity_brst", values=parity.astype(np.uint8))
    if energy_delta:
        cdf.add_variable("mms1_dis_energy_delta_brst", values=np.ones((n_records, 5)))
    cdf.add_variable(
        "mms1_dis_dist_brst",
        values=np.arange(n_records * 60, dtype=float).reshape(n_records, 4, 3, 5),
    )
    for i, dep in enumerate(["Epoch", "mms1_dis_phi_brst", "mms1_dis_theta_brst"]):
        cdf["mms1_dis_dist_brst"].add_attribute(f"DEPEND_{i:d}", dep)
    cdf["mms1_dis_dist_brst"].add_attribute("DEPEND_3", "mms1_dis_energy_brst")

    return bytes(pycdfpp.save(cdf))


@ddt
class GetDataEmptyFilesTestCase(unittest.TestCase):
    # Files with no record, or no record in tint, do not change the result
    tint = ["2019-09-14T07:54:00", "2019-09-14T07:55:00"]

    def setUp(self):
        self.module = importlib.import_module("pyrfu.mms.get_data")

    def _get_data(self, var_str, contents):
        sources = ([f"file_{i:d}" for i in range(len(contents))], None, {})
        with mock.patch.object(
            self.module, "_list_files_sources", return_value=sources
        ):
            with mock.patch.object(
                self.module, "_get_file_content_sources", side_effect=contents
            ):
                return mms.get_data(var_str, self.tint, 1, verbose=False, source="sdc")

    def test_get_dist_delta_time(self):
        # Times at the centres of the accumulations, whose half widths (s) are
        # delta_time_minus/plus, also when files are appended; without the
        # Epoch delta variables, no half widths
        content = _cdf_fpi_brst_dist(4, "2019-09-14T07:54:10", deltas=True)
        result = mms.get_dist(content, "mms1_dis_dist_brst")
        start = np.datetime64("2019-09-14T07:54:10", "ns")
        expected = start + np.arange(4) * np.timedelta64(150, "ms")
        np.testing.assert_array_equal(
            result.time.data, expected + np.timedelta64(75, "ms")
        )
        for key in ["delta_time_minus", "delta_time_plus"]:
            np.testing.assert_allclose(result.attrs[key], np.full(4, 0.075))

        later = _cdf_fpi_brst_dist(2, "2019-09-14T07:54:20", deltas=True)
        result = self._get_data("pdi_fpi_brst_l2", [content, later])
        np.testing.assert_allclose(result.attrs["delta_time_plus"], np.full(6, 0.075))

        result = mms.get_dist(
            _cdf_fpi_brst_dist(4, "2019-09-14T07:54:10"), "mms1_dis_dist_brst"
        )
        self.assertNotIn("delta_time_minus", result.attrs)

    def test_get_dist_no_energy_delta(self):
        # A file without energy widths: no delta_energy_* attributes, also
        # when appended
        content = _cdf_fpi_brst_dist(4, "2019-09-14T07:54:10", energy_delta=False)
        result = mms.get_dist(content, "mms1_dis_dist_brst")

        for key in ["delta_energy_minus", "delta_energy_plus"]:
            self.assertNotIn(key, result.attrs)

        result.data.attrs["UNITS"] = "s^3/cm^6"
        reduced = mms.reduce(result, np.eye(3), n_mc=2, verbose=False)
        self.assertEqual(reduced.shape[0], 4)

        later = _cdf_fpi_brst_dist(2, "2019-09-14T07:54:20", energy_delta=False)
        result = self._get_data("pdi_fpi_brst_l2", [content, later])
        self.assertEqual(result.sizes["time"], 6)
        self.assertNotIn("delta_energy_plus", result.attrs)

    @data((0, 3), (3, 0), (0, 0))
    @unpack
    def test_get_data_dist_empty_files(self, n_first, n_second):
        empty = _cdf_fpi_brst_dist(0, "2019-09-14T07:54:00")
        full = _cdf_fpi_brst_dist(3, "2019-09-14T07:54:10")
        outside = _cdf_fpi_brst_dist(2, "2019-09-14T08:30:00")
        contents = [full if n_first else empty, full if n_second else empty, outside]

        result = self._get_data("pdi_fpi_brst_l2", contents)

        if n_first or n_second:
            n_records = 3
        else:
            n_records = 0

        self.assertEqual(result.sizes["time"], n_records)
        self.assertEqual(len(result.attrs["esteptable"]), n_records)
        if n_records:
            expected = self._get_data("pdi_fpi_brst_l2", [full])
            np.testing.assert_array_equal(result.data.data, expected.data.data)
            np.testing.assert_array_equal(
                result.energy0, [10.0, 20.0, 40.0, 80.0, 160.0]
            )
            np.testing.assert_array_equal(
                result.energy1, [12.0, 24.0, 48.0, 96.0, 192.0]
            )

    def test_get_data_ts_empty_files(self):
        contents = [
            _cdf_four_columns("2019-09-14T08:30:00"),
            _cdf_four_columns("2019-09-14T07:54:10"),
        ]
        result = self._get_data("b_gse_fgm_srvy_l2", contents)
        self.assertEqual(result.sizes["time"], 5)
        self.assertListEqual(list(result.shape), [5, 3])


_FPI_TABLES = np.array(
    [[10.0, 20.0, 40.0, 80.0, 160.0], [12.0, 24.0, 48.0, 96.0, 192.0]]
)


def _cdf_fpi_dist(
    n_records,
    mode="brst",
    species="dis",
    parity=None,
    energy_nrv=False,
    energy_tables=False,
    compressionloss=None,
    parity_var=True,
    energy=None,
    errorflags=None,
):
    # In-memory FPI distribution of either mode (non-record-varying phi and
    # theta): energies of the stepping table parity of each record (all 0 in
    # fast), a single non-record-varying table or the given energies of each
    # record, and optionally the energy0 and energy1 variables (twice the
    # energies), the compression indicator and quality flags of each record,
    # and in burst no parity variable (the DES distaux files)
    time = np.datetime64("2019-09-14T07:54:10", "ns") + np.arange(
        n_records
    ) * np.timedelta64(150, "ms")
    if parity is None:
        if mode == "brst":
            parity = np.arange(n_records) % 2
        else:
            parity = np.zeros(n_records)
    parity = np.asarray(parity, dtype=np.uint8)
    pre = f"mms1_{species}"
    suf = f"_{mode}"
    names = [f"{pre}_{q}{suf}" for q in ["phi", "theta", "energy", "dist"]]

    cdf = pycdfpp.CDF()
    cdf.add_variable("Epoch", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000)
    cdf.add_variable(names[0], values=np.arange(4.0)[None], is_nrv=True)
    cdf.add_variable(names[1], values=np.arange(3.0)[None], is_nrv=True)
    if energy is not None:
        cdf.add_variable(names[2], values=np.asarray(energy, dtype=float))
    elif energy_nrv:
        cdf.add_variable(names[2], values=_FPI_TABLES[:1], is_nrv=True)
    else:
        cdf.add_variable(names[2], values=_FPI_TABLES[parity].reshape(-1, 5))
    if energy_tables:
        for i in range(2):
            cdf.add_variable(
                f"{pre}_energy{i:d}{suf}",
                values=2 * _FPI_TABLES[i : i + 1],
                is_nrv=True,
            )
    if mode == "brst" and parity_var:
        cdf.add_variable(f"{pre}_steptable_parity{suf}", values=parity)
    if compressionloss is not None:
        # One per record, or one per file (non-record-varying, the fast
        # survey files)
        loss = np.asarray(compressionloss, dtype=np.uint8)
        cdf.add_variable(
            f"{pre}_compressionloss{suf}", values=loss, is_nrv=loss.size == 1
        )
    if errorflags is not None:
        flags = np.asarray(errorflags, dtype=np.uint32)
        cdf.add_variable(f"{pre}_errorflags{suf}", values=flags)
    cdf.add_variable(
        names[3],
        values=np.arange(n_records * 60, dtype=float).reshape(n_records, 4, 3, 5),
    )
    for i, dep in enumerate(["Epoch", *names[:3]]):
        cdf[names[3]].add_attribute(f"DEPEND_{i:d}", dep)

    return bytes(pycdfpp.save(cdf))


@ddt
class GetDistTestCase(unittest.TestCase):
    def _check(self, result, n_records, table0, table1, parity):
        # Skymap (time, energy, phi, theta) whose energies are the tables of
        # the stepping table parity of each record
        self.assertTupleEqual(tuple(result.data.shape), (n_records, 5, 4, 3))
        self.assertTupleEqual(tuple(result.phi.shape), (n_records, 4))
        np.testing.assert_array_equal(result.attrs["energy0"], table0)
        np.testing.assert_array_equal(result.attrs["energy1"], table1)
        np.testing.assert_array_equal(result.attrs["esteptable"], parity)
        np.testing.assert_array_equal(
            result.energy.data, np.where(np.c_[parity] == 1, table1, table0)
        )

    @data([0, 1, 0, 1], [1, 0, 0, 1], [0, 0, 0, 0])
    def test_get_dist_no_parity(self, parity):
        # A burst file without the stepping table parity (the DES distaux
        # files): the parity of the energies of each record, 0 for the table
        # of the first record, and the energies of the file
        expected = mms.get_dist(_cdf_fpi_dist(4, parity=parity), "mms1_dis_dist_brst")
        content = _cdf_fpi_dist(4, parity=parity, parity_var=False)
        result = mms.get_dist(content, "mms1_dis_dist_brst")
        relative = np.asarray(parity) != parity[0]
        np.testing.assert_array_equal(result.energy.data, expected.energy.data)
        np.testing.assert_array_equal(result.attrs["esteptable"], relative)
        np.testing.assert_array_equal(result.data.data, expected.data.data)

    def test_get_dist_no_parity_three_tables(self):
        # Without the parity, more than two energy tables are an error
        energy = np.vstack([_FPI_TABLES, 3 * _FPI_TABLES[:1]])
        content = _cdf_fpi_dist(3, parity=[0, 1, 0], parity_var=False, energy=energy)
        with self.assertRaisesRegex(ValueError, "more than two energy tables"):
            mms.get_dist(content, "mms1_dis_dist_brst")

    @data(("dis", "ions"), ("des", "electrons"))
    @unpack
    def test_get_dist_fast(self, species, name):
        # A single table, energy0 = energy1, no stepping
        cdf_name = f"mms1_{species}_dist_fast"
        result = mms.get_dist(_cdf_fpi_dist(3, "fast", species), cdf_name)
        self._check(result, 3, _FPI_TABLES[0], _FPI_TABLES[0], np.zeros(3))
        self.assertEqual(result.attrs["species"], name)
        self.assertEqual(result.attrs["tmmode"], "fast")
        np.testing.assert_array_equal(
            result.data.data[1],
            np.moveaxis(np.arange(60.0, 120.0).reshape(4, 3, 5), -1, 0),
        )

    @data("brst", "fast")
    def test_get_dist_single_record(self, mode):
        # Tables of a file of a single record (not squeezed to 1-D)
        result = mms.get_dist(_cdf_fpi_dist(1, mode), f"mms1_dis_dist_{mode}")
        self._check(result, 1, _FPI_TABLES[0], _FPI_TABLES[0], [0])

        if mode == "brst":
            # Of the parity 1: no table 0 in the file, the table 1 for both
            result = mms.get_dist(_cdf_fpi_dist(1, parity=[1]), "mms1_dis_dist_brst")
            self._check(result, 1, _FPI_TABLES[1], _FPI_TABLES[1], [1])

    @data("brst", "fast")
    def test_get_dist_energy_nrv(self, mode):
        # A non-record-varying energy table, at all times
        content = _cdf_fpi_dist(4, mode, energy_nrv=True)
        result = mms.get_dist(content, f"mms1_dis_dist_{mode}")

        if mode == "brst":
            parity = np.arange(4) % 2
        else:
            parity = np.zeros(4)

        self._check(result, 4, _FPI_TABLES[0], _FPI_TABLES[0], parity)

    def test_get_dist_brst_one_parity(self):
        # Burst records of one parity only: the table of the first record for
        # the other
        content = _cdf_fpi_dist(3, parity=[0, 0, 0])
        result = mms.get_dist(content, "mms1_dis_dist_brst")
        self._check(result, 3, _FPI_TABLES[0], _FPI_TABLES[0], np.zeros(3))

        content = _cdf_fpi_dist(3, parity=[1, 1, 1])
        result = mms.get_dist(content, "mms1_dis_dist_brst")
        self._check(result, 3, _FPI_TABLES[1], _FPI_TABLES[1], np.ones(3))

    def test_get_dist_brst_energy_tables(self):
        # The energy0 and energy1 variables, when in the file, rather than the
        # energies of the records
        content = _cdf_fpi_dist(4, energy_tables=True)
        result = mms.get_dist(content, "mms1_dis_dist_brst")
        self._check(result, 4, 2 * _FPI_TABLES[0], 2 * _FPI_TABLES[1], [0, 1, 0, 1])

    @data(
        ["2019-09-14T07:54:10.100", "2019-09-14T07:54:10.400"],
        np.array(["2019-09-14T07:54:10.1", "2019-09-14T07:54:10.4"], "datetime64[ns]"),
        list(
            np.array(["2019-09-14T07:54:10.1", "2019-09-14T07:54:10.4"], "datetime64")
        ),
    )
    def test_get_dist_tint(self, tint):
        # Records in tint, with their stepping table parity, from strings or
        # datetime64
        result = mms.get_dist(_cdf_fpi_dist(4), "mms1_dis_dist_brst", tint)
        self._check(result, 2, _FPI_TABLES[0], _FPI_TABLES[1], [1, 0])
        np.testing.assert_array_equal(
            result.time.data,
            np.array(["2019-09-14T07:54:10.15", "2019-09-14T07:54:10.3"], "<M8[ns]"),
        )

    def test_get_dist_tint_forms(self):
        # The forms of time_clip
        tint = ["2019-09-14T07:54:10.100", "2019-09-14T07:54:10.400"]
        expected = mms.get_dist(_cdf_fpi_dist(4), "mms1_dis_dist_brst", tint)
        for name, form in _tint_forms(tint).items():
            with self.subTest(form=name):
                result = mms.get_dist(_cdf_fpi_dist(4), "mms1_dis_dist_brst", form)
                xr.testing.assert_identical(result, expected)

    @data("brst", "fast")
    def test_get_dist_compressionloss(self, mode):
        # The compression indicator of each record, clipped with the times;
        # none without it in the file
        content = _cdf_fpi_dist(4, mode, compressionloss=[0, 1, 1, 0])
        result = mms.get_dist(content, f"mms1_dis_dist_{mode}")
        np.testing.assert_array_equal(result.attrs["compressionloss"], [0, 1, 1, 0])

        tint = ["2019-09-14T07:54:10.100", "2019-09-14T07:54:10.400"]
        result = mms.get_dist(content, f"mms1_dis_dist_{mode}", tint)
        np.testing.assert_array_equal(result.attrs["compressionloss"], [1, 1])

        result = mms.get_dist(_cdf_fpi_dist(4, mode), f"mms1_dis_dist_{mode}")
        self.assertNotIn("compressionloss", result.attrs)

    def test_get_dist_compressionloss_file(self):
        # One indicator for the file (the fast survey files): for all the
        # distributions; of another size, left out
        content = _cdf_fpi_dist(4, "fast", compressionloss=[1])
        result = mms.get_dist(content, "mms1_dis_dist_fast")
        np.testing.assert_array_equal(result.attrs["compressionloss"], [1, 1, 1, 1])

        content = _cdf_fpi_dist(4, "fast", compressionloss=[1, 0])
        result = mms.get_dist(content, "mms1_dis_dist_fast")
        self.assertNotIn("compressionloss", result.attrs)

    @data("brst", "fast")
    def test_get_dist_errorflags(self, mode):
        # The quality flags of each record (bits), clipped with the times; none
        # without them in the file, or with another number of values
        content = _cdf_fpi_dist(4, mode, errorflags=[0, 2, 5, 0])
        result = mms.get_dist(content, f"mms1_dis_dist_{mode}")
        np.testing.assert_array_equal(result.attrs["errorflags"], [0, 2, 5, 0])
        self.assertEqual(result.attrs["errorflags"].dtype, np.uint32)

        tint = ["2019-09-14T07:54:10.100", "2019-09-14T07:54:10.400"]
        result = mms.get_dist(content, f"mms1_dis_dist_{mode}", tint)
        np.testing.assert_array_equal(result.attrs["errorflags"], [2, 5])

        for content in [_cdf_fpi_dist(4, mode), _cdf_fpi_dist(4, mode, errorflags=[1])]:
            result = mms.get_dist(content, f"mms1_dis_dist_{mode}")
            self.assertNotIn("errorflags", result.attrs)

    @data("2019-09-14T07:54:10", [0, 1])
    def test_get_dist_tint_type_error(self, tint):
        with self.assertRaises(TypeError):
            mms.get_dist(_cdf_fpi_dist(4), "mms1_dis_dist_brst", tint)

    def test_get_dist_species_error(self):
        with self.assertRaisesRegex(ValueError, "not a DIS or DES variable"):
            mms.get_dist(_cdf_fpi_dist(4), "mms1_hpca_hplus_phase_space_density")

    def test_get_dist_mode_error(self):
        content = _cdf_fpi_dist(4, "srvy")
        with self.assertRaises(ValueError):
            mms.get_dist(content, "mms1_dis_dist_srvy")


def _cdf_eis(pref, species, p_num, t_start, n_records=4, energy=(50.0, 80.0, 120.0)):
    # In-memory EIS L2 file named as the reprocessed (v*.100) files, e.g.
    # mms1_epd_eis_brst_l2_extof_proton_P5_flux_t0, with the non-record-varying
    # energy tables (one record) of the 6 telescopes, their look directions and
    # pitch angles, and the quality word
    time = np.datetime64(t_start, "ns") + np.arange(n_records) * np.timedelta64(
        2500, "ms"
    )
    energy = np.array(energy)

    cdf = pycdfpp.CDF()
    cdf.add_attribute("Data_type", ["synthetic"])
    cdf.add_variable("Epoch", values=time, data_type=pycdfpp.DataType.CDF_TIME_TT2000)
    for name, values in [
        ("spin", np.arange(n_records, dtype=np.uint16) // 2),
        ("sector", np.arange(n_records, dtype=np.int8)),
    ]:
        cdf.add_variable(f"{pref}_{name}", values=values)
        cdf[f"{pref}_{name}"].add_attribute("DEPEND_0", "Epoch")

    cdf.add_variable(f"{pref}_quality", values=np.zeros(n_records, dtype=np.uint32))
    cdf[f"{pref}_quality"].add_attribute("DEPEND_0", "Epoch")

    for i in range(6):
        cdf.add_variable(f"{pref}_look_t{i:d}", values=np.ones((n_records, 3)) * i)
        cdf[f"{pref}_look_t{i:d}"].add_attribute("DEPEND_0", "Epoch")
        cdf.add_variable(
            f"{pref}_pitch_angle_t{i:d}", values=np.full(n_records, 10.0 * i)
        )
        cdf[f"{pref}_pitch_angle_t{i:d}"].add_attribute("DEPEND_0", "Epoch")

        for j, specie in enumerate(species):
            energy_name = f"{pref}_{specie}_t{i:d}_energy"
            for suffix, values in [("", energy), ("_dminus", 0.1 * energy)]:
                cdf.add_variable(
                    f"{energy_name}{suffix}", values=values[None], is_nrv=True
                )
            cdf.add_variable(
                f"{energy_name}_dplus", values=0.2 * energy[None], is_nrv=True
            )
            cdf[energy_name].add_attribute("LABLAXIS", "Energy")

            for unit in ["counts", "cps", "flux"]:
                flux = np.arange(n_records * len(energy), dtype=float)
                flux = flux.reshape(n_records, -1) + 100.0 * i + 1000.0 * j
                name = f"{pref}_{specie}_P{p_num:d}_{unit}_t{i:d}"
                cdf.add_variable(name, values=flux)
                cdf[name].add_attribute("DEPEND_0", "Epoch")
                cdf[name].add_attribute("DEPEND_1", energy_name)

    return bytes(pycdfpp.save(cdf))


@ddt
class GetEisAlltTestCase(unittest.TestCase):
    tint = ["2021-07-11T00:00:00", "2021-07-11T01:00:00"]

    def setUp(self):
        self.module = importlib.import_module("pyrfu.mms.get_eis_allt")

    def _get_eis_allt(self, tar_var, contents, tint=None):
        sources = ([f"file_{i:d}" for i in range(len(contents))], None, {})
        with mock.patch.object(
            self.module, "_list_files_sources", return_value=sources
        ) as list_files:
            with mock.patch.object(
                self.module, "_get_file_content_sources", side_effect=contents
            ) as get_content:
                result = mms.get_eis_allt(
                    tar_var, tint or self.tint, 1, verbose=False, source="sdc"
                )
        # One listing, and each file read (downloaded) once
        self.assertEqual(list_files.call_count, 1)
        self.assertEqual(get_content.call_count, len(contents))
        return result

    @data(
        # Minor version 0 (all files since late 2019) and burst
        ("flux_extof_proton_brst_l2", "brst", "extof", ["proton"], 5, "proton"),
        # P# is not the major version of the file (v2.1.100 has P3)
        (
            "cps_phxtof_oxygen_srvy_l2",
            "srvy",
            "phxtof",
            ["proton", "oxygen"],
            3,
            "oxygen",
        ),
        (
            "counts_extof_alpha_srvy_l2",
            "srvy",
            "extof",
            ["proton", "helium"],
            4,
            "helium",
        ),
        (
            "Flux_electronenergy_electron_srvy_l2",
            "srvy",
            "electronenergy",
            ["electron"],
            4,
            "electron",
        ),
    )
    @unpack
    def test_get_eis_allt_names(self, tar_var, rate, dtype, species, p_num, specie):
        pref = f"mms1_epd_eis_{rate}_l2_{dtype}"
        content = _cdf_eis(pref, species, p_num, "2021-07-11T00:10:00")
        result = self._get_eis_allt(tar_var, [content])

        self.assertIsInstance(result, xr.Dataset)
        self.assertListEqual(
            sorted(result),
            sorted(
                [
                    "spin",
                    "sector",
                    "quality",
                    *[
                        f"{k}t{i:d}"
                        for k in ["", "look_", "pitch_angle_"]
                        for i in range(6)
                    ],
                ]
            ),
        )
        self.assertEqual(result.attrs["species"], specie)
        self.assertEqual(result.attrs["Data_type"], "synthetic")
        np.testing.assert_array_equal(result.energy.data, [50.0, 80.0, 120.0])
        np.testing.assert_allclose(result.attrs["delta_energy_minus"], [5.0, 8.0, 12.0])
        np.testing.assert_allclose(
            result.attrs["delta_energy_plus"], [10.0, 16.0, 24.0]
        )

        j = species.index(specie)
        for i in range(6):
            self.assertTupleEqual(result[f"t{i:d}"].dims, ("time", "energy"))
            np.testing.assert_array_equal(
                result[f"t{i:d}"].data[:, 0], np.arange(0, 12, 3) + 100 * i + 1000 * j
            )
            np.testing.assert_array_equal(result[f"look_t{i:d}"].data, i)
            np.testing.assert_array_equal(result[f"pitch_angle_t{i:d}"].data, 10 * i)

        np.testing.assert_array_equal(result["quality"].data, 0)

    def test_get_eis_allt_files(self):
        # Two files appended in time and clipped to tint, P# changes but not
        # the energy table
        pref = "mms1_epd_eis_srvy_l2_extof"
        contents = [
            _cdf_eis(pref, ["proton"], 4, "2021-07-11T00:59:50"),
            _cdf_eis(pref, ["proton"], 5, "2021-07-11T01:00:00"),
        ]
        tint = ["2021-07-11T00:59:52", "2021-07-11T01:00:04"]
        result = self._get_eis_allt("flux_extof_proton_srvy_l2", contents, tint)

        expected = np.datetime64("2021-07-11T00:59:52.500", "ns") + np.arange(
            5
        ) * np.timedelta64(2500, "ms")
        np.testing.assert_array_equal(result.time.data, expected)
        np.testing.assert_array_equal(result.t0.data[:, 0], [3, 6, 9, 0, 3])
        np.testing.assert_array_equal(result.sector.data, [1, 2, 3, 0, 1])

    def test_get_eis_allt_energy_change(self):
        pref = "mms1_epd_eis_srvy_l2_extof"
        contents = [
            _cdf_eis(pref, ["proton"], 4, "2021-07-11T00:10:00"),
            _cdf_eis(
                pref, ["proton"], 5, "2021-07-11T00:20:00", energy=(55.0, 80.0, 120.0)
            ),
        ]
        with self.assertRaisesRegex(ValueError, "split the time interval"):
            self._get_eis_allt("flux_extof_proton_srvy_l2", contents)

    def test_get_eis_allt_old_naming(self):
        # Not reprocessed v3.0.0 files: mms1_epd_eis_extof_alpha_P2_flux_t0
        content = _cdf_eis(
            "mms1_epd_eis_extof", ["proton", "alpha"], 2, "2021-07-11T00:10:00"
        )
        with self.assertRaisesRegex(ValueError, r"\(v\*\.100\).*source='sdc'"):
            self._get_eis_allt("flux_extof_proton_srvy_l2", [content])

    def test_get_eis_allt_species(self):
        # No helium in PHxTOF
        content = _cdf_eis(
            "mms1_epd_eis_srvy_l2_phxtof",
            ["proton", "oxygen"],
            4,
            "2021-07-11T00:10:00",
        )
        with self.assertRaisesRegex(
            ValueError, "species in the file are oxygen, proton"
        ):
            self._get_eis_allt("flux_phxtof_alpha_srvy_l2", [content])

    def test_get_eis_allt_file_name_in_errors(self):
        # The name of the file of an S3 object (not the object)
        pref = "mms1_epd_eis_srvy_l2_phxtof"
        cdf = pycdfpp.load(_cdf_eis(pref, ["proton"], 4, "2021-07-11T00:10:00"))
        for i in range(6):
            name = f"{pref}_oxygen_P4_flux_t{i:d}"
            cdf.add_variable(name, values=np.ones(4))
            cdf[name].add_attribute("DEPEND_0", "Epoch")

        name = "mms1_epd-eis_srvy_l2_phxtof_20210711_v4.2.100.cdf"
        s3_obj = mock.Mock(key=f"spdf/cdaweb/data/mms/mms1/epd-eis/{name}")
        with (
            mock.patch.object(
                self.module, "_list_files_sources", return_value=([s3_obj], None, {})
            ),
            mock.patch.object(
                self.module,
                "_get_file_content_sources",
                return_value=bytes(pycdfpp.save(cdf)),
            ),
        ):
            with self.assertRaises(ValueError) as error:
                mms.get_eis_allt("flux_phxtof_oxygen_srvy_l2", self.tint, 1, False)

        self.assertIn(f"in {name}:", str(error.exception))
        self.assertNotIn("Mock", str(error.exception))

    def test_get_eis_allt_single_channel(self):
        # PHxTOF oxygen: one channel per telescope without energy table, as the
        # v4.2.100 files
        pref = "mms1_epd_eis_srvy_l2_phxtof"
        cdf = pycdfpp.load(_cdf_eis(pref, ["proton"], 4, "2021-07-11T00:10:00"))
        for i in range(6):
            name = f"{pref}_oxygen_P4_flux_t{i:d}"
            cdf.add_variable(name, values=np.ones(4))
            cdf[name].add_attribute("DEPEND_0", "Epoch")

        with self.assertRaisesRegex(ValueError, "No energy table of oxygen"):
            self._get_eis_allt("flux_phxtof_oxygen_srvy_l2", [bytes(pycdfpp.save(cdf))])

    def test_get_eis_allt_no_files(self):
        with mock.patch.object(
            self.module, "_list_files_sources", return_value=([], None, {})
        ):
            with self.assertRaises(FileNotFoundError):
                mms.get_eis_allt(
                    "flux_extof_proton_srvy_l2", self.tint, 1, source="sdc"
                )

    def test_get_eis_allt_verbose(self):
        content = _cdf_eis(
            "mms1_epd_eis_srvy_l2_extof", ["proton"], 4, "2021-07-11T00:10:00"
        )
        with mock.patch.object(
            self.module, "_list_files_sources", return_value=(["file_0"], None, {})
        ):
            with mock.patch.object(
                self.module, "_get_file_content_sources", return_value=content
            ):
                with self.assertLogs(self.module.logger, "INFO") as logs:
                    mms.get_eis_allt(
                        "flux_extof_proton_srvy_l2", self.tint, 1, source="sdc"
                    )

        self.assertTrue(any("proton_P4_flux_t0" in line for line in logs.output))

    def test_get_eis_allt_unit(self):
        with self.assertRaisesRegex(ValueError, "Invalid data unit"):
            mms.get_eis_allt("dpf_extof_proton_srvy_l2", self.tint, 1, source="sdc")


class _FakeS3Bucket:
    # Bucket listing the given keys with bucket.objects.filter(Prefix=...), and
    # recording the prefixes it was asked for.
    def __init__(self, keys, error=None):
        self.keys, self.error, self.prefixes = keys, error, []
        self.objects = self

    def filter(self, Prefix):  # pylint: disable=invalid-name
        self.prefixes.append(Prefix)

        if self.error is not None:
            raise self.error

        return [
            mock.Mock(key=key, size=len(key))
            for key in self.keys
            if key.startswith(Prefix)
        ]


@ddt
class ListFilesAwsTestCase(unittest.TestCase):
    BUCKET = "gov-nasa-hdrl-data1"
    HELIO = "spdf/cdaweb/data/mms"  # key prefix in the bucket
    FGM_BRST = {"inst": "fgm", "tmmode": "brst", "lev": "l2", "dtype": ""}
    FPI_FAST = {"inst": "fpi", "tmmode": "fast", "lev": "l2", "dtype": "des-moms"}

    def _list(self, keys, tint, var, bucket_prefix="", error=None, mms_id=1):
        bucket = _FakeS3Bucket(keys, error)
        resource = mock.Mock()
        resource.Bucket.return_value = bucket

        with mock.patch.object(
            list_files_aws_module, "_s3_resource", return_value=resource
        ):
            out = mms.list_files_aws(tint, mms_id, var, bucket_prefix=bucket_prefix)

        return out, resource, bucket

    def test_list_files_aws_brst_month_directory(self):
        # HelioCloud: burst files directly in the month directory. The file
        # starting before the time interval covers its start; earlier ones and
        # those starting at or after its end are not needed.
        directory = f"{self.HELIO}/mms1/fgm/brst/l2/2019/09"
        times = ["051233", "075043", "075403", "080703", "081100", "090000"]
        keys = [f"{directory}/mms1_fgm_brst_l2_20190914{t}_v5.207.0.cdf" for t in times]
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]

        bucket_prefix = f"{self.BUCKET}/{self.HELIO}"
        out, resource, _ = self._list(keys, tint, self.FGM_BRST, bucket_prefix)

        resource.Bucket.assert_called_once_with(self.BUCKET)
        self.assertListEqual([f["full_name"] for f in out], [keys[1], keys[2], keys[3]])
        self.assertEqual(out[0]["timetag"], "2019-09-14T07:50:43")
        self.assertEqual(out[0]["file_size"], len(keys[1]))

    @data(
        ("2019-09-14T08:07:03", 2),
        ("2019-09-14T08:07:03.000000001", 3),
        ("2019-09-14T08:07:03.500", 3),
        ("2019-09-14T08:07:04", 3),
    )
    @unpack
    def test_list_files_aws_end_fraction(self, t_end, n_files):
        # A file starting in the last fraction of a second of the interval is
        # listed (the end is not cut to the second below)
        directory = f"{self.HELIO}/mms1/fgm/brst/l2/2019/09"
        times = ["075043", "075403", "080703"]
        keys = [f"{directory}/mms1_fgm_brst_l2_20190914{t}_v5.207.0.cdf" for t in times]
        tint = ["2019-09-14T07:54:00", t_end]

        out, _, _ = self._list(keys, tint, self.FGM_BRST, f"{self.BUCKET}/{self.HELIO}")

        self.assertListEqual([f["full_name"] for f in out], keys[:n_files])

    def test_list_files_aws_versions(self):
        # The latest version of each file, whatever the listing order; other
        # file names are ignored; the spacecraft as str
        directory = f"{self.HELIO}/mms1/fgm/brst/l2/2019/09"
        stem = f"{directory}/mms1_fgm_brst_l2_20190914075403"
        keys = [
            f"{stem}_v5.207.0.cdf",
            f"{stem}_v5.86.0.cdf",
            f"{stem}_v5.207.0.cdf.md5",
            f"{stem}_v5.300.0.cdf",
            f"{stem}_v5.9.0.cdf",
        ]
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]
        prefix = f"{self.BUCKET}/{self.HELIO}"

        out, _, _ = self._list(keys, tint, self.FGM_BRST, prefix, mms_id="1")

        self.assertListEqual([f["full_name"] for f in out], [keys[3]])

    def test_list_files_aws_eis_reprocessed(self):
        # EIS: the reprocessed file (v2.1.100) before the old v3.0.0 one, which
        # get_eis_allt refuses, as both are on the CDAWeb copy of the archive
        directory = f"{self.HELIO}/mms1/epd-eis/brst/l2/extof/2015/10"
        stem = f"{directory}/mms1_epd-eis_brst_l2_extof_20151016130524"
        keys = [f"{stem}_v2.1.100.cdf", f"{stem}_v3.0.0.cdf"]
        var = {"inst": "epd-eis", "tmmode": "brst", "lev": "l2", "dtype": "extof"}
        tint = ["2015-10-16T13:05:30", "2015-10-16T13:06:00"]
        prefix = f"{self.BUCKET}/{self.HELIO}"

        out, _, _ = self._list(keys, tint, var, prefix, mms_id=1)

        self.assertListEqual([f["full_name"] for f in out], [keys[0]])

    def test_list_files_aws_brst_day_directory(self):
        # SDC layout: burst files in a day directory, looked at only if there is
        # no file in the month directory. Keys are built with "/" on all systems.
        prefix = "my-bucket/mms"
        directory = "mms/mms1/fgm/brst/l2/2019/09/14"
        keys = [f"{directory}/mms1_fgm_brst_l2_20190914075403_v5.207.0.cdf"]
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]

        out, resource, bucket = self._list(keys, tint, self.FGM_BRST, prefix)

        resource.Bucket.assert_called_once_with("my-bucket")
        self.assertListEqual([f["full_name"] for f in out], keys)
        self.assertIn(
            "mms/mms1/fgm/brst/l2/2019/09/14/mms1_fgm_brst_l2_20190914", bucket.prefixes
        )
        self.assertTrue(all("\\" not in p for p in bucket.prefixes))

    def test_list_files_aws_latest_version_and_previous_day(self):
        # Only the latest version of each file; a file of the previous day covers
        # the start of the time interval.
        directory = f"{self.HELIO}/mms1/fpi/fast/l2/des-moms/2019/09"
        stem = "mms1_fpi_fast_l2_des-moms"
        keys = [
            f"{directory}/{stem}_20190913220000_v3.4.0.cdf",
            f"{directory}/{stem}_20190914000000_v3.3.0.cdf",
            f"{directory}/{stem}_20190914000000_v3.4.0.cdf",
            f"{directory}/{stem}_20190914000000_v3.10.0.cdf",
            f"{directory}/{stem}_20190914020000_v3.4.0.cdf",
            f"{directory}/mms1_fpi_fast_l2_dis-moms_20190914000000_v3.4.0.cdf",
        ]
        tint = ["2019-09-13T23:30:00", "2019-09-14T01:00:00"]

        out, _, _ = self._list(keys, tint, self.FPI_FAST, f"{self.BUCKET}/{self.HELIO}")

        self.assertListEqual([f["full_name"] for f in out], [keys[0], keys[3]])

    def test_list_files_aws_listing_error(self):
        error = ClientError({"Error": {"Code": "NoSuchBucket"}}, "ListObjectsV2")
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]

        with self.assertRaises(FileNotFoundError):
            self._list([], tint, self.FGM_BRST, "missing/mms", error=error)

    @data(
        (["2019-09-14T07:54:00", "2019-09-14T08:11:00"], FGM_BRST),
    )
    @unpack
    def test_list_files_aws_input(self, tint, var):
        # The forms of time_clip; other types raise TypeError
        directory = f"{self.HELIO}/mms1/fgm/brst/l2/2019/09"
        keys = [
            f"{directory}/mms1_fgm_brst_l2_20190914{t}_v5.207.0.cdf"
            for t in ["075043", "075403", "081100"]
        ]
        bucket_prefix = f"{self.BUCKET}/{self.HELIO}"

        def listing(form):
            # Without the S3 objects (a new fake bucket for each listing)
            out, _, _ = self._list(keys, form, var, bucket_prefix)
            return [{k: v for k, v in f.items() if k != "s3_obj"} for f in out]

        expected = listing(tint)
        self.assertEqual(len(expected), 2)

        for name, form in _tint_forms(tint).items():
            with self.subTest(form=name):
                self.assertListEqual(listing(form), expected)

        for form in [[0, 1], tint[0]]:
            with self.subTest(tint=form), self.assertRaises(TypeError):
                mms.list_files_aws(form, 1, var)

    @data(
        ("s3://my-bucket/data/mms/", ("my-bucket", "data/mms")),
        ("my-bucket", ("my-bucket", "")),
        ("", ("gov-nasa-hdrl-data1", "spdf/cdaweb/data/mms")),  # "aws" not set
    )
    @unpack
    def test_bucket_and_prefix(self, config_aws, expected):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = os.path.join(tmp_dir, "config.json")

            with open(config_path, "w", encoding="utf-8") as fs:
                json.dump({"aws": config_aws}, fs)

            with mock.patch.object(
                sys.modules["pyrfu.mms.db_init"], "MMS_CFG_PATH", config_path
            ):
                result = list_files_aws_module._bucket_and_prefix()

        self.assertTupleEqual(result, expected)
        self.assertTupleEqual(
            list_files_aws_module._bucket_and_prefix("s3://other/x"), ("other", "x")
        )

    @data(True, False)
    def test_s3_resource_credentials(self, has_credentials):
        # Anonymous requests if there are no AWS credentials (public buckets).
        # No region lookup on the EC2 instance metadata service (network)
        if has_credentials:
            credentials = mock.Mock()
        else:
            credentials = None

        environ = {
            "AWS_EC2_METADATA_DISABLED": "true",
            "AWS_DEFAULT_REGION": "us-east-1",
        }

        with (
            mock.patch(
                "boto3.session.Session.get_credentials", return_value=credentials
            ),
            mock.patch.dict(os.environ, environ),
        ):
            resource = list_files_aws_module._s3_resource()

        signature = resource.meta.client.meta.config.signature_version
        self.assertEqual(signature is UNSIGNED, not has_credentials)

    @pytest.mark.network
    @unittest.skipUnless(
        os.environ.get("PYRFU_NETWORK_TESTS"), "set PYRFU_NETWORK_TESTS=1 to run"
    )
    def test_list_files_aws_heliocloud(self):
        # Real listing of the public HelioCloud bucket
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]
        out = mms.list_files_aws(tint, 1, self.FGM_BRST, bucket_prefix="")
        times = [f["full_name"].rsplit("_", 2)[-2] for f in out]
        self.assertListEqual(
            times,
            [
                "20190914075043",
                "20190914075403",
                "20190914075823",
                "20190914080243",
                "20190914080703",
            ],
        )


class VdfNanTestCase(unittest.TestCase):
    # The NaN bins have no data: integrals and sums leave them out, means
    # weight the bins with data, and a time (channel, bin) without data is NaN,
    # not 0 (docs, Missing data in the distributions)
    def test_vdf_omni_nan_bins(self):
        # Half of the polar bands NaN, the others 2: the mean is 2 (it was the
        # solid-angle weighted sum over the bins with data divided by the mean
        # solid angle of all the bins); a channel without data is NaN for "sum"
        vdf = _gyro_skymap(n_t=2)
        vdf.data.data[:, :, :, :8] = 2.0
        vdf.data.data[:, :, :, 8:] = np.nan
        vdf.data.data[1, 0] = np.nan

        omni = mms.vdf_omni(vdf)
        np.testing.assert_allclose(omni.data, [[2.0, 2.0], [np.nan, 2.0]])

        omni = mms.vdf_omni(vdf, method="sum")
        np.testing.assert_allclose(omni.data, [[512.0, 512.0], [np.nan, 512.0]])

    def test_get_pitch_angle_dist_sum_no_data(self):
        # A time without data: NaN in each bin with "sum", as with "mean"
        vdf = _gyro_skymap(n_t=2)
        vdf.data.data[1] = np.nan
        b_xyz = pyrf.ts_vec_xyz(vdf.time.data, np.tile([0.0, 0.0, 10.0], (2, 1)))

        for method in ["mean", "sum", "sum_weighted"]:
            with self.subTest(method=method):
                pad = mms.get_pitch_angle_dist(
                    vdf, b_xyz, angles=12, meanorsum=method, verbose=False
                )
                self.assertTrue(np.all(np.isfinite(pad.data.data[0])))
                self.assertTrue(np.all(np.isnan(pad.data.data[1])))

    def test_psd_moments_no_data(self):
        # A time without data: NaN moments and errors (they were 0)
        vdf = generate_vdf(64.0, 3, [32, 32, 16], energy01=True, species="ions")
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        vdf.data.data[1] = np.nan
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(3))

        n_s = mms.psd_moments(vdf, sc_pot)[0]
        self.assertTrue(np.isnan(n_s.data[1]))
        self.assertTrue(np.all(np.isfinite(n_s.data[[0, 2]])))

        vdf_err = vdf.copy(deep=True)
        vdf_err.data.data *= 0.1
        n_err, *_, cov = mms.psd_moments_err(vdf, vdf_err, sc_pot)
        self.assertTrue(np.isnan(n_err.data[1]) and np.all(np.isnan(cov.data[1])))
        self.assertTrue(np.all(np.isfinite(n_err.data[[0, 2]])))

    def test_rebin_shift_reduce_no_data(self):
        # vdf_shift, vdf_rebin and reduce: NaN at a time without data, and
        # no lost fraction
        vdf = _gyro_skymap(n_t=3)
        vdf.data.data[1] = np.nan

        shifted = mms.vdf_shift(vdf, [10.0, 0.0, 0.0], n_mc=2, random_state=0)
        grid = [np.linspace(-500.0, 500.0, 5)] * 3
        cart = mms.vdf_rebin(vdf, grid, "cart", n_mc=2, random_state=0)

        for out in [shifted, cart]:
            self.assertTrue(np.all(np.isnan(out.data.data[1])))
            self.assertTrue(np.isnan(out.attrs["lost"][1]))
            self.assertTrue(np.all(np.isfinite(out.data.data[0])))

        vdf = generate_vdf(64.0, 3, [32, 32, 16], energy01=True, species="ions")
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        vdf.data.data[1] = np.nan
        reduced = mms.reduce(vdf, np.eye(3), "1d", "pol", n_mc=2)
        self.assertTrue(np.all(np.isnan(reduced.data[1])))
        self.assertTrue(np.all(np.isfinite(reduced.data[0])))


@ddt
class ReduceTestCase(unittest.TestCase):
    @data("s^3/cm^6", "s^3/m^6", "s^3/km^6")
    def test_reduce_units(self, value):
        vdf = generate_vdf(64.0, 42, [32, 32, 16], energy01=True, species="ions")
        vdf.data.attrs["UNITS"] = value
        result = mms.reduce(vdf, np.eye(3), "1d", "pol")
        self.assertIsInstance(result, xr.DataArray)

    @data(
        (False, "ions", np.eye(3), "1d", "pol"),
        (False, "electrons", np.eye(3), "1d", "pol"),
        (True, "ions", np.eye(3), "1d", "pol"),
        (True, "electrons", np.eye(3), "1d", "pol"),
        (False, "electrons", generate_ts(64.0, 42, tensor_order=2), "1d", "pol"),
        (False, "ions", np.eye(3), "1d", "pol"),
    )
    @unpack
    def test_reduce_output(self, energy01, species, xyz, dim, base):
        vdf = generate_vdf(64.0, 42, [32, 32, 16], energy01, species)
        result = mms.reduce(vdf, xyz, dim, base)
        self.assertIsInstance(result, xr.DataArray)
        # SI units, velocities in km/s
        self.assertEqual(result.attrs["UNITS"], "s/m^4")
        self.assertEqual(result.vx.attrs["UNITS"], "km/s")

    @data(
        ("2d", "cart", {}),
        ("1d", "pol", {"velocity_grid": np.linspace(-1, 1, 42)}),
        ("1d", "pol", {"lower_e_lim": generate_ts(64.0, 42)}),
        ("1d", "pol", {"velocity_grid_edges": np.linspace(-1.01, 1.01, 102)}),
    )
    @unpack
    def test_reduce_options(self, dim, base, options):
        vdf = generate_vdf(64.0, 42, [32, 32, 16], energy01=False, species="ions")
        xyz = np.eye(3)
        result = mms.reduce(vdf, xyz, dim, base, **options)
        self.assertIsInstance(result, xr.DataArray)

    @data(
        (
            "ions",
            "s^3/m^6",
            np.array([1, 0, 0]),
            "1d",
            "pol",
            {},
            TypeError,
            "Invalid type for xyz",
        ),
        (
            "ions",
            "s^3/m^6",
            np.eye(2),
            "1d",
            "pol",
            {},
            ValueError,
            "transformation matrix",
        ),
        (
            "I AM GROOT",
            "s^3/m^6",
            np.eye(3),
            "1d",
            "pol",
            {},
            ValueError,
            "Invalid species",
        ),
        (
            "ions",
            "bazinga",
            np.eye(3),
            "1d",
            "pol",
            {},
            ValueError,
            "Units not supported",
        ),
        (
            "ions",
            "s^3/m^6",
            np.eye(3),
            "3d",
            "pol",
            {},
            NotImplementedError,
            "not ready yet",
        ),
        (
            "ions",
            "s^3/m^6",
            np.eye(3),
            "1d",
            "pol",
            {"lower_e_lim": generate_data(42)},
            TypeError,
            "Invalid lower_e_lim",
        ),
    )
    @unpack
    def test_reduce_input(
        self, species, units, xyz, dim, base, options, error, message
    ):
        vdf = generate_vdf(64.0, 42, [32, 32, 16], energy01=True, species=species)
        vdf.data.attrs["UNITS"] = units
        with self.assertRaisesRegex(error, message):
            mms.reduce(vdf, xyz, dim, base, **options)

    def test_reduce_polar_2d(self):
        # (time, phi, v): the azimuths (deg) and speeds (km/s) of the bins,
        # the velocities of their centres, the edges in the attributes; as
        # many azimuths as the instrument over [0, 360) and the channel speeds
        # by default; on grids
        # covering all the particles, the same density as the 2d cartesian
        # projection (both conserve it exactly)
        vdf = generate_vdf(64.0, 3, [8, 8, 4], energy01=False, species="ions")
        vdf = vdf.assign(energy=(vdf.energy + 1.0) * 100.0)
        options = {"n_mc": 5, "verbose": False, "seed": 4}

        result = mms.reduce(vdf, np.eye(3), "2d", "pol", **options)
        self.assertEqual(result.dims, ("time", "phi", "v"))
        self.assertEqual(result.shape, (3, 8, 8))
        np.testing.assert_allclose(result.phi.data, 22.5 + 45.0 * np.arange(8))
        np.testing.assert_allclose(result.attrs["phi_edges"], 45.0 * np.arange(9))
        speed = np.sqrt(
            2 * constants.electron_volt * vdf.energy.data[0] / constants.proton_mass
        )
        np.testing.assert_allclose(result.v.data, speed / 1e3, rtol=1e-5)
        np.testing.assert_allclose(
            result.vx.data, np.outer(np.cos(np.deg2rad(result.phi.data)), result.v.data)
        )
        self.assertEqual(result.attrs["UNITS"], "s^2/m^5")
        self.assertEqual(result.phi.attrs["UNITS"], "deg")
        self.assertEqual(result.vy.attrs["UNITS"], "km/s")

        v_max = 1.5 * speed[-1]
        v_edges = np.linspace(0.0, v_max, 41)
        polar = mms.reduce(
            vdf, np.eye(3), "2d", "pol", velocity_grid_edges=v_edges, **options
        )
        cart = mms.reduce(
            vdf,
            np.eye(3),
            "2d",
            "cart",
            velocity_grid_edges=np.linspace(-v_max, v_max, 81),
            **options,
        )
        area = 0.5 * np.diff(v_edges**2) * 2 * np.pi / 8
        n_polar = np.sum(polar.data * area, axis=(1, 2))
        n_cart = np.sum(cart.data, axis=(1, 2)) * (2 * v_max / 80) ** 2
        np.testing.assert_allclose(n_polar, n_cart, rtol=1e-9)
        self.assertTrue(np.all(n_polar > 0))

        # Former names vg, vg_edges and phig, deprecated since 2.6.6
        for old, new, value in [
            ("vg", "velocity_grid", speed[:5]),
            ("vg_edges", "velocity_grid_edges", v_edges),
            ("phig", "phi_grid", np.deg2rad(polar.phi.data)),
        ]:
            with self.subTest(old=old):
                with self.assertWarnsRegex(FutureWarning, f"'{old}' of reduce"):
                    result = mms.reduce(vdf, np.eye(3), "2d", **{old: value}, **options)

                expected = mms.reduce(vdf, np.eye(3), "2d", **{new: value}, **options)
                xr.testing.assert_identical(result, expected)

    def test_reduce_cart_1d(self):
        # The 1d projection on 100 speeds from -v_max to v_max by default
        vdf = generate_vdf(64.0, 3, [8, 8, 4], energy01=False, species="ions")
        vdf = vdf.assign(energy=(vdf.energy + 1.0) * 100.0)
        result = mms.reduce(vdf, np.eye(3), "1d", "cart", n_mc=5, verbose=False)
        self.assertEqual(result.dims, ("time", "vx"))
        self.assertEqual(result.shape, (3, 100))
        np.testing.assert_allclose(result.vx.data, -result.vx.data[::-1])
        self.assertEqual(result.attrs["UNITS"], "s/m^4")

    def test_reduce_tint(self):
        # The distribution clipped to tint (the times of tint in the forms of
        # time_clip); all the times without tint
        vdf = generate_vdf(64.0, 42, [32, 32, 16], energy01=False, species="ions")
        times = vdf.time.data
        tint = [times[5], times[14]]
        expected = pyrf.time_clip(vdf.time, tint).time.data
        self.assertEqual(len(expected), 10)

        for form in [tint, list(pyrf.datetime642iso8601(np.array(tint)))]:
            result = mms.reduce(vdf, np.eye(3), tint=form, n_mc=2, verbose=False)
            np.testing.assert_array_equal(result.time.data, expected)

        result = mms.reduce(vdf, np.eye(3), n_mc=2, verbose=False)
        np.testing.assert_array_equal(result.time.data, times)

    def test_reduce_energy_edges(self):
        # Without the delta_energy_* widths, the speed bins are edged at the
        # energy edges of vdf_d3v (midpoints between the channels): the same
        # as with these widths
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, [200.0, 0, 0])
        for key in ["delta_energy_minus", "delta_energy_plus"]:
            del vdf.attrs[key]
        lower, upper = sys.modules["pyrfu.mms._internal.vdf_bins"]._energy_edges(vdf)
        widths = vdf.assign_attrs(
            delta_energy_minus=vdf.energy.data - lower,
            delta_energy_plus=upper - vdf.energy.data,
        )

        for dim, base in [("1d", "pol"), ("1d", "cart")]:
            options = {"n_mc": 20, "seed": 3, "verbose": False}
            result = mms.reduce(vdf, np.eye(3), dim, base, **options)
            expected = mms.reduce(widths, np.eye(3), dim, base, **options)
            np.testing.assert_allclose(result.data, expected.data, rtol=1e-10)
            np.testing.assert_allclose(result.vx.data, expected.vx.data, rtol=1e-10)

    def test_reduce_seed(self):
        # The same seed gives the same result, bit for bit, with a different
        # draw at each time (the same distribution at the times gives
        # different Monte-Carlo noise, 5 % here in 2d cartesian); a negative
        # seed raises
        vdf = generate_vdf(64.0, 3, [8, 4, 4], energy01=False, species="ions")
        vdf = vdf.assign(energy=(vdf.energy + 1.0) * 100.0)
        vdf.data.data[1:] = vdf.data.data[0]
        options = {"dim": "2d", "base": "cart", "n_mc": 20, "verbose": False}

        result = mms.reduce(vdf, np.eye(3), seed=3, **options)
        xr.testing.assert_identical(
            mms.reduce(vdf, np.eye(3), seed=3, **options), result
        )
        self.assertFalse(np.array_equal(result.data[0], result.data[1]))

        with self.assertRaisesRegex(ValueError, "seed"):
            mms.reduce(vdf, np.eye(3), seed=-3, **options)

    def test_reduce_xyz_per_time(self):
        # One matrix per time as an array (n_t, 3, 3), as the same matrices
        # as a time series; a wrong number of times raises
        vdf = generate_vdf(64.0, 3, [8, 4, 4], energy01=False, species="ions")
        vdf = vdf.assign(energy=(vdf.energy + 1.0) * 100.0)
        xyz = np.tile(np.eye(3), (3, 1, 1))

        result = mms.reduce(vdf, xyz, n_mc=2, verbose=False)
        self.assertEqual(result.shape[0], 3)

        with self.assertRaisesRegex(ValueError, "n_t, 3, 3"):
            mms.reduce(vdf, xyz[:2], n_mc=2, verbose=False)

    def test_reduce_single_bin(self):
        # One azimuth bin without the angle widths: ValueError (NaN and zeros
        # from int_sph_dist); with them, a reduced distribution
        vdf = generate_vdf(64.0, 3, [8, 1, 4], energy01=False, species="ions")
        vdf = vdf.assign(energy=(vdf.energy + 1.0) * 100.0)

        with self.assertRaisesRegex(ValueError, "single azimuth or polar bin"):
            mms.reduce(vdf, np.eye(3), n_mc=5, verbose=False)

        vdf.attrs["delta_phi_minus"] = np.full((3, 1), 11.25)
        vdf.attrs["delta_phi_plus"] = np.full((3, 1), 11.25)
        vdf.attrs["delta_theta_minus"] = np.full(4, 11.25)
        vdf.attrs["delta_theta_plus"] = np.full(4, 11.25)
        result = mms.reduce(vdf, np.eye(3), n_mc=5, verbose=False)
        self.assertTrue(np.all(np.isfinite(result.data)))

    def test_reduce_species_mass(self):
        # The speeds of the channels with the mass of the species (oxygen);
        # energy widths per channel, as the EIS skymaps
        vdf = generate_vdf(64.0, 3, [32, 32, 16], energy01=False, species="ions")
        vdf = vdf.assign(energy=(vdf.energy + 1.0) * 100.0)
        energy = vdf.energy.data[0].astype(np.float64)
        speeds = {}

        for species in ["ions", "oxygen"]:
            vdf.attrs["species"] = species
            result = mms.reduce(vdf, np.eye(3), n_mc=5, verbose=False)
            speeds[species] = result.vx.data[len(energy) :]

        m_o = 15.99491461957 * constants.atomic_mass - constants.electron_mass
        for species, mass in [("ions", constants.proton_mass), ("oxygen", m_o)]:
            np.testing.assert_allclose(
                speeds[species],
                np.sqrt(2 * constants.electron_volt * energy / mass) / 1e3,
                rtol=1e-5,
            )

        vdf.attrs["delta_energy_minus"] = 0.1 * energy
        vdf.attrs["delta_energy_plus"] = 0.1 * energy
        result = mms.reduce(vdf, np.eye(3), n_mc=5, verbose=False)
        np.testing.assert_allclose(result.vx.data[len(energy) :], speeds["oxygen"])
        self.assertTrue(np.all(np.isfinite(result.data)))

    def test_reduce_input_handling(self):
        # lower_e_lim as an int, base and dim in capitals, no progress bar
        # with verbose=False
        vdf = generate_vdf(64.0, 3, [32, 32, 16], energy01=False, species="ions")
        stderr = io.StringIO()

        with contextlib.redirect_stderr(stderr):
            result = mms.reduce(vdf, np.eye(3), lower_e_lim=0, n_mc=5, verbose=False)
            result_2d = mms.reduce(vdf, np.eye(3), "2D", "CART", n_mc=5, verbose=False)

        self.assertEqual(result.shape, (3, 64))
        self.assertEqual(result_2d.shape, (3, 100, 100))
        self.assertEqual(stderr.getvalue(), "")

        with self.assertRaisesRegex(ValueError, "base must be"):
            mms.reduce(vdf, np.eye(3), "1d", "sph")

    def test_reduce_dim_and_phi(self):
        # ValueError for an invalid dimension; azimuths of all times (1-D, a
        # dataset without time-dependent phi) as the same at every time
        vdf = generate_vdf(64.0, 3, [32, 32, 16], energy01=False, species="ions")

        with self.assertRaisesRegex(ValueError, "dim must be"):
            mms.reduce(vdf, np.eye(3), "4d", "pol")

        # (int_sph_dist given the same distributions and angles: the Monte
        # Carlo of numba cannot be seeded)
        vdf_1d = vdf.assign(phi=("idx1", vdf.phi.data[0]))
        module = sys.modules["pyrfu.mms.reduce"]
        calls = []
        for inp in [vdf_1d, vdf]:
            with mock.patch.object(
                module, "int_sph_dist", wraps=module.int_sph_dist
            ) as int_sph_dist:
                mms.reduce(inp, np.eye(3), n_mc=5, verbose=False)
            calls.append(int_sph_dist.call_args_list)

        self.assertEqual(len(calls[0]), 3)
        for call_1d, call in zip(*calls):
            for arg_1d, arg in zip(call_1d.args, call.args):
                np.testing.assert_array_equal(arg_1d, arg)

    def test_reduce_units_convert(self):
        # Any units of vdf_convert: a differential energy or particle flux as
        # its phase-space density; int_sph_dist given the same distributions
        vdf = generate_vdf(64.0, 3, [32, 32, 16], energy01=False, species="ions")
        vdf["energy"] = vdf.energy + 10.0
        module = sys.modules["pyrfu.mms.reduce"]
        calls = []
        for units in ["s^3/cm^6", "keV/(cm^2 s sr keV)", "1/(cm^2 s sr eV)"]:
            with mock.patch.object(
                module, "int_sph_dist", wraps=module.int_sph_dist
            ) as int_sph_dist:
                mms.reduce(
                    mms.vdf_convert(vdf, units), np.eye(3), n_mc=5, verbose=False
                )
            calls.append(int_sph_dist.call_args_list)

        for call_ref, call_1, call_2 in zip(*calls):
            np.testing.assert_allclose(call_1.args[0], call_ref.args[0], rtol=1e-6)
            np.testing.assert_allclose(call_2.args[0], call_ref.args[0], rtol=1e-6)

    def test_reduce_no_channel(self):
        # V_sc above every channel at the first time: NaN there,
        # the grid from the next time; at all times: ValueError. Electrons,
        # attracted by the spacecraft (the ions are not cut, see below)
        vdf = generate_vdf(64.0, 3, [32, 32, 16], energy01=False, species="electrons")
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.array([1e3, 0.0, 0.0]))
        result = mms.reduce(vdf, np.eye(3), sc_pot=sc_pot, n_mc=5, verbose=False)

        self.assertTrue(np.all(np.isnan(result.data[0])))
        self.assertTrue(np.all(np.isfinite(result.data[1:])))
        self.assertGreater(np.max(np.abs(result.vx.data)), 0.0)

        sc_pot.data[:] = 1e3

        with self.assertRaisesRegex(ValueError, "no energy channel"):
            mms.reduce(vdf, np.eye(3), sc_pot=sc_pot, n_mc=5, verbose=False)

    def test_reduce_sc_pot_charge(self):
        # Energies at infinity, E + q V: the ions gain q V and the electrons
        # lose e V; the default grid ends at the speed of the top
        # channel (31 eV) at infinity
        reduce_module = importlib.import_module("pyrfu.mms.reduce")
        mass = reduce_module._mass

        for species, charge, e_top in [
            ("ions", None, 41.0),
            ("ions", 2, 51.0),
            ("electrons", None, 21.0),
        ]:
            vdf = generate_vdf(64.0, 3, [32, 32, 16], energy01=False, species=species)
            if charge is not None:
                vdf.attrs["charge"] = charge
            sc_pot = pyrf.ts_scalar(vdf.time.data, np.full(3, 10.0))
            result = mms.reduce(vdf, np.eye(3), sc_pot=sc_pot, n_mc=5, verbose=False)

            expected = reduce_module._energy_to_speed(e_top, mass(vdf)) / 1e3
            self.assertAlmostEqual(float(np.max(np.abs(result.vx.data))), expected)

        # The ions are repelled: all their channels are ambient ions, kept
        # whatever the potential
        vdf = generate_vdf(64.0, 3, [32, 32, 16], energy01=False, species="ions")
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.full(3, 1e3))
        result = mms.reduce(vdf, np.eye(3), sc_pot=sc_pot, n_mc=5, verbose=False)
        self.assertTrue(np.all(np.isfinite(result.data)))

    def test_reduce_default_phi_grid(self):
        # Default azimuthal grid has one point per instrument azimuth, not per
        # time step (phi is (time, phi))
        vdf = generate_vdf(64.0, 5, [32, 32, 16], energy01=True, species="ions")
        vdf.data.attrs["UNITS"] = "s^3/cm^6"

        reduce_module = importlib.import_module("pyrfu.mms.reduce")
        with mock.patch.object(
            reduce_module, "int_sph_dist", wraps=reduce_module.int_sph_dist
        ) as isd:
            mms.reduce(vdf, np.eye(3), "2d", "cart", n_mc=1)

        phi_grid = isd.call_args.args[5]
        np.testing.assert_allclose(phi_grid, np.deg2rad(5.625 + 11.25 * np.arange(32)))

    @data([], ["delta_energy_minus"], ["delta_energy_minus", "delta_energy_plus"])
    def test_reduce_drifting_maxwellian(self, removed):
        # 1 keV proton Maxwellian (n = 1 cm^-3) drifting at (-300, 200, 100) km/s,
        # reduced along x. Uses the channel widths from delta_energy_* or, if
        # missing, the default speed bin edges.
        v_d = [-300.0, 200.0, 100.0]
        vdf, sc_pot = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, v_d)
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        for key in removed:
            del vdf.attrs[key]

        v_grid = np.linspace(-2500.0, 2500.0, 251) * 1e3
        result = mms.reduce(vdf, np.eye(3), "1d", "pol", velocity_grid=v_grid, n_mc=50)

        v_x = result.vx.data * 1e3
        f_x = result.data[0]
        d_v = np.median(np.diff(v_x))
        n = np.sum(f_x) * d_v
        v_bulk = np.sum(v_x * f_x) * d_v / n
        t_x = constants.proton_mass * np.sum((v_x - v_bulk) ** 2 * f_x) * d_v / n
        t_x /= constants.elementary_charge

        self.assertAlmostEqual(n / 1e6, 1.0, delta=0.01)
        self.assertAlmostEqual(v_bulk / 1e3, v_d[0], delta=3.0)
        self.assertAlmostEqual(t_x, 1000.0, delta=40.0)

    def test_reduce_angle_widths(self):
        # FEEPS skymap: 4 polar bands of different widths (delta_theta_*), the
        # Monte-Carlo particles drawn within each band
        sky = mms.feeps_skymap(_feeps_skymap_case("brst", 128))
        energy = sky.energy.data
        half = np.diff(energy, axis=1, append=1.1 * energy[:, -1:]) / 2
        sky.attrs["delta_energy_minus"], sky.attrs["delta_energy_plus"] = half, half

        v_grid = np.linspace(-2.9e8, 2.9e8, 291)
        result = mms.reduce(sky, np.eye(3), "1d", "pol", velocity_grid=v_grid, n_mc=200)
        n_reduced = np.sum(result.data, axis=1) * (v_grid[1] - v_grid[0])

        # Direct sum with the relativistic speeds and the exact solid angles
        def speed(e_ev):
            gamma = 1 + constants.e * e_ev / (constants.m_e * constants.c**2)
            return constants.c * np.sqrt(1 - 1 / gamma**2)

        d_v = speed(energy + half) - speed(energy - half)
        theta_1 = np.deg2rad(sky.theta.data - sky.attrs["delta_theta_minus"])
        theta_2 = np.deg2rad(sky.theta.data + sky.attrs["delta_theta_plus"])
        d_phi = np.deg2rad(sky.attrs["delta_phi_minus"] + sky.attrs["delta_phi_plus"])
        d_omega = d_phi[:, :, None] * (np.cos(theta_1) - np.cos(theta_2))
        f_si = sky.data.data * 1e12
        n_direct = np.sum(
            f_si * (speed(energy) ** 2 * d_v)[..., None, None] * d_omega[:, None],
            axis=(1, 2, 3),
        )
        np.testing.assert_allclose(n_reduced, n_direct, rtol=0.01)

    def test_reduce_cart_without_energy_widths(self):
        # Without the energy widths, the default Cartesian grid extends to the
        # upper energy edge of the top channel of vdf_d3v: half the spacing of
        # the last two channels above it (relativistic speeds)
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, [0.0] * 3)
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        del vdf.attrs["delta_energy_minus"], vdf.attrs["delta_energy_plus"]

        result = mms.reduce(vdf, np.eye(3), "2d", "cart", n_mc=1)

        e_max = 1.5 * vdf.energy.data[0, -1] - 0.5 * vdf.energy.data[0, -2]
        gamma = 1 + constants.electron_volt * e_max / (
            constants.proton_mass * constants.speed_of_light**2
        )
        v_max = constants.speed_of_light * np.sqrt(1 - 1 / gamma**2)
        np.testing.assert_allclose(result.vx.data[[0, -1]] * 1e3, [-v_max, v_max])
        np.testing.assert_allclose(result.vy.data[[0, -1]] * 1e3, [-v_max, v_max])


@ddt
class RemoveEdistBackgroundTestCase(unittest.TestCase):
    MODEL = "mms_fpi_brst_l2_des-bgdist_v1.1.0_p0-2.cdf"

    def setUp(self):
        self.module = importlib.import_module("pyrfu.mms.remove_edist_background")

    def test_load_bgdist_model_local(self):
        with tempfile.TemporaryDirectory() as data_path:
            os.makedirs(os.path.join(data_path, "models", "fpi"))
            file_path = os.path.join(data_path, "models", "fpi", self.MODEL)
            open(file_path, "wb").close()

            with mock.patch.object(self.module.pycdfpp, "load") as load:
                self.module._load_bgdist_model(self.MODEL, "local", data_path)

            load.assert_called_once_with(file_path)

            # Missing model file: clear error with the SDC URL
            with self.assertRaises(FileNotFoundError) as context:
                self.module._load_bgdist_model("missing.cdf", "local", data_path)

            url = "https://lasp.colorado.edu/mms/sdc/public/data/models/fpi/missing.cdf"
            self.assertIn(url, str(context.exception))

    def _load_from_sdc(self, source, s3_resource=None):
        # Load the model with the SDC (and S3) mocked; returns the SDC session
        session = mock.MagicMock()
        session.get.return_value.content = b"sdc cdf bytes"
        login = (session, {"User-Agent": "pyrfu"}, self.module.LASP_PUBL)
        bucket = ("gov-nasa-hdrl-data1", "spdf/cdaweb/data/mms")

        with mock.patch.object(self.module, "_login_lasp", return_value=login):
            with mock.patch.object(
                self.module, "_s3_resource", return_value=s3_resource
            ):
                with mock.patch.object(
                    self.module, "_bucket_and_prefix", return_value=bucket
                ):
                    with mock.patch.object(self.module.pycdfpp, "load") as load:
                        self.module._load_bgdist_model(self.MODEL, source, "")

        return session, load

    def test_load_bgdist_model_sdc(self):
        # Read from the SDC into memory
        session, load = self._load_from_sdc("sdc")

        url = f"https://lasp.colorado.edu/mms/sdc/public/data/models/fpi/{self.MODEL}"
        self.assertEqual(session.get.call_args.args[0], url)
        load.assert_called_once_with(b"sdc cdf bytes")
        session.close.assert_not_called()  # shared, cached session

    def test_load_bgdist_model_aws(self):
        # Read from models/fpi/ in the MMS bucket, without the SDC
        s3_resource = mock.MagicMock()
        s3_object = s3_resource.Object.return_value
        s3_object.get.return_value = {"Body": mock.Mock(read=lambda: b"s3 cdf bytes")}

        session, load = self._load_from_sdc("aws", s3_resource)

        s3_resource.Object.assert_called_once_with(
            "gov-nasa-hdrl-data1", f"spdf/cdaweb/data/mms/models/fpi/{self.MODEL}"
        )
        load.assert_called_once_with(b"s3 cdf bytes")
        session.get.assert_not_called()

    def test_load_bgdist_model_aws_fallback(self):
        # Not in the bucket: read from the SDC
        s3_resource = mock.MagicMock()
        s3_resource.Object.return_value.get.side_effect = ClientError(
            {"Error": {"Code": "NoSuchKey"}}, "GetObject"
        )

        with self.assertLogs("pyrfu", level="WARNING"):
            session, load = self._load_from_sdc("aws", s3_resource)

        load.assert_called_once_with(b"sdc cdf bytes")
        session.close.assert_not_called()  # shared, cached session

    def test_models_url(self):
        self.assertEqual(
            self.module._models_url(
                "https://lasp.colorado.edu/mms/sdc/sitl/files/api/v1/"
            ),
            "https://lasp.colorado.edu/mms/sdc/sitl/data/models/fpi/",
        )

    def _inputs(self, n_t=4):
        # Burst DES skymap with alternating energy tables (parity 0, 1, 0, ...),
        # at spin phases of model records 0, 1, 2, ... Model record k is k for
        # parity 0 and 1000 + k for parity 1, so the subtracted background
        # shows which record and table were used.
        vdf = generate_vdf(64.0, n_t, [32, 32, 16], energy01=True, species="electrons")
        vdf.data.data[...] = 1e6
        vdf.data.attrs["CATDESC"] = "MMS1 DES burst distribution"
        vdf.data.attrs["FIELDNAM"] = "mms1_des_dist_brst"

        n_e = pyrf.ts_scalar(vdf.time.data, np.ones(n_t))
        n_e.attrs["GLOBAL"] = {
            "Photoelectron_model_scaling_factor": "0.5",
            "Photoelectron_model_filenames": self.MODEL,
        }
        startdelphi = pyrf.ts_scalar(vdf.time.data, 16 * np.arange(n_t) + 3)
        records = np.arange(360.0)[:, None, None, None] * np.ones((1, 32, 16, 32))
        model = {
            "mms_des_bgdist_p0_brst": mock.Mock(values=records),
            "mms_des_bgdist_p1_brst": mock.Mock(values=records + 1000.0),
            "mms_des_startdelphi_counts_brst": mock.Mock(
                values=16 * np.arange(360) + 8
            ),
        }
        return vdf, n_e, startdelphi, model

    def _run(self, vdf, n_e, startdelphi, model, **kwargs):
        with (
            mock.patch.object(self.module, "get_data", return_value=n_e) as get_data,
            mock.patch.object(
                self.module, "db_get_ts", return_value=startdelphi
            ) as db_get_ts,
            mock.patch.object(
                self.module, "_load_bgdist_model", return_value=model
            ) as load_model,
        ):
            result = mms.remove_edist_background(vdf, **kwargs)

        return result, (get_data, db_get_ts, load_model)

    def test_remove_edist_background_source(self):
        # source is passed to get_data, db_get_ts and the model loader
        vdf, n_e, startdelphi, model = self._inputs()
        (_, _, scale), (get_data, db_get_ts, load_model) = self._run(
            vdf, n_e, startdelphi, model, source="SDC"
        )

        self.assertEqual(get_data.call_args.kwargs["source"], "sdc")
        self.assertEqual(db_get_ts.call_args.kwargs["source"], "sdc")
        self.assertEqual(load_model.call_args.args[:2], (self.MODEL, "sdc"))
        self.assertEqual(scale, 0.5)

        with self.assertRaises(ValueError):
            mms.remove_edist_background(vdf, source="bazinga")

    def test_remove_edist_background_model(self):
        # Each sample uses the model record of its spin phase and parity,
        # scaled by the photoelectron factor
        vdf, n_e, startdelphi, model = self._inputs()
        (vdf_new, vdf_bkg, _), _ = self._run(vdf, n_e, startdelphi, model)

        expected = 0.5 * np.array([0.0, 1001.0, 2.0, 1003.0])
        np.testing.assert_allclose(vdf_bkg.data.data[:, 0, 0, 0], expected)
        np.testing.assert_allclose(vdf_new.data.data[:, 0, 0, 0], 1e6 - expected)

    def test_remove_edist_background_spin_phase_time(self):
        # startdelphi_count is read separately: an extra sample before the
        # distributions does not shift the spin phases
        vdf, n_e, startdelphi, model = self._inputs()
        dt = vdf.time.data[1] - vdf.time.data[0]
        extra = pyrf.ts_scalar(
            np.hstack([vdf.time.data[0] - dt, vdf.time.data]),
            np.hstack([16 * 100 + 3, startdelphi.data]),
        )
        (_, vdf_bkg, _), _ = self._run(vdf, n_e, extra, model)

        expected = 0.5 * np.array([0.0, 1001.0, 2.0, 1003.0])
        np.testing.assert_allclose(vdf_bkg.data.data[:, 0, 0, 0], expected)

    def test_remove_edist_background_metadata(self):
        # Spacecraft and data rate from the attributes of the distribution
        vdf, n_e, startdelphi, model = self._inputs()

        vdf.data.attrs["CATDESC"] = "MMS5 DES burst distribution"
        with self.assertRaisesRegex(ValueError, "spacecraft"):
            self._run(vdf, n_e, startdelphi, model)

        vdf.data.attrs["CATDESC"] = "MMS1 DES burst distribution"
        vdf.data.attrs["FIELDNAM"] = "mms1_des_dist_srvy"
        with self.assertRaisesRegex(TypeError, "fast or burst"):
            self._run(vdf, n_e, startdelphi, model)

    def test_remove_edist_background_fast(self):
        # Fast survey: one model for all the samples (no energy stepping)
        vdf, n_e, startdelphi, _ = self._inputs()
        vdf.data.attrs["FIELDNAM"] = "mms1_des_dist_fast"
        vdf.attrs["esteptable"] = np.zeros(4, dtype=np.uint8)
        records = np.arange(360.0)[:, None, None, None] * np.ones((1, 32, 16, 32))
        model = {
            "mms_des_bgdist_fast": mock.Mock(values=records),
            "mms_des_startdelphi_counts_fast": mock.Mock(
                values=16 * np.arange(360) + 8
            ),
        }

        with self.assertLogs("pyrfu", level="INFO"):
            (_, vdf_bkg, _), (get_data, _, _) = self._run(vdf, n_e, startdelphi, model)

        np.testing.assert_allclose(vdf_bkg.data.data[:, 0, 0, 0], 0.5 * np.arange(4))
        self.assertEqual(get_data.call_args.args[0], "ne_fpi_fast_l2")

    def test_remove_edist_background_spin_phase_missing(self):
        # Spin phases far from the times of the distributions
        vdf, n_e, startdelphi, model = self._inputs()
        late = startdelphi.assign_coords(
            time=startdelphi.time.data + np.timedelta64(10, "s")
        )
        with self.assertRaisesRegex(ValueError, "startdelphi_count"):
            self._run(vdf, n_e, late, model)

    def test_remove_edist_background_default_source(self):
        # "default" and no source: the default of the configuration, as the
        # other readers
        get_data_module = sys.modules["pyrfu.mms.get_data"]
        vdf, n_e, startdelphi, model = self._inputs()

        for source in ["default", "Default", None]:
            with mock.patch.object(
                get_data_module, "_read_config", return_value={"default": "aws"}
            ):
                _, (get_data, _, load_model) = self._run(
                    vdf, n_e, startdelphi, model, source=source
                )

            self.assertEqual(get_data.call_args.kwargs["source"], "aws")
            self.assertEqual(load_model.call_args.args[1], "aws")

    def test_remove_edist_background_units(self):
        # The model is a phase-space density (s^3/cm^6): a distribution in
        # other units gives the same result, in its units; without UNITS,
        # ValueError
        vdf, n_e, startdelphi, model = self._inputs()
        vdf = vdf.assign(energy=(vdf.energy + 1.0) * 10.0)
        (psd_new, psd_bkg, _), _ = self._run(vdf, n_e, startdelphi, model)

        flux = mms.vdf_convert(vdf, "keV/(cm^2 s sr keV)")
        (flux_new, flux_bkg, _), _ = self._run(flux, n_e, startdelphi, model)

        for result, expected in [(flux_new, psd_new), (flux_bkg, psd_bkg)]:
            self.assertEqual(result.data.attrs["UNITS"], "keV/(cm^2 s sr keV)")
            np.testing.assert_allclose(
                mms.vdf_convert(result, "s^3/cm^6").data.data,
                expected.data.data,
                rtol=1e-5,
            )

        del vdf.data.attrs["UNITS"]

        with self.assertRaisesRegex(ValueError, "no UNITS"):
            self._run(vdf, n_e, startdelphi, model)

    def test_remove_edist_background_n_art(self):
        # n_art = 0 removes no photoelectrons
        vdf, n_e, startdelphi, model = self._inputs()
        (vdf_new, vdf_bkg, _), _ = self._run(vdf, n_e, startdelphi, model, n_art=0.0)

        np.testing.assert_allclose(vdf_bkg.data.data, 0.0)
        np.testing.assert_allclose(vdf_new.data.data, vdf.data.data)

        # The attributes of the outputs and of the input are independent
        (vdf_new, vdf_bkg, _), _ = self._run(vdf, n_e, startdelphi, model)
        vdf_new.attrs["test"] = 1
        self.assertNotIn("test", vdf.attrs)
        self.assertNotIn("test", vdf_bkg.attrs)

    def test_remove_edist_background_n_sec(self):
        # The secondary electrons are n_sec times the model averaged over
        # azimuth (phi), as irfu-matlab
        # Model (stored as record, phi, theta, energy) = i_phi + 100 i_theta
        vdf, n_e, startdelphi, model = self._inputs()
        i_phi = np.arange(32.0)[None, :, None, None]
        i_theta = np.arange(16.0)[None, None, :, None]
        records = (i_phi + 100.0 * i_theta) * np.ones((360, 1, 1, 32))
        for key in ["mms_des_bgdist_p0_brst", "mms_des_bgdist_p1_brst"]:
            model[key] = mock.Mock(values=records)

        (_, vdf_bkg, _), _ = self._run(
            vdf, n_e, startdelphi, model, n_art=0.0, n_sec=2.0
        )
        expected = 2.0 * (15.5 + 100.0 * np.arange(16.0))
        np.testing.assert_allclose(
            vdf_bkg.data.data, np.broadcast_to(expected, vdf_bkg.data.shape)
        )

        # Added to the photoelectrons (n_art times the model)
        (_, vdf_bkg, _), _ = self._run(
            vdf, n_e, startdelphi, model, n_art=1.0, n_sec=2.0
        )
        photo = np.arange(32.0)[:, None] + 100.0 * np.arange(16.0)[None, :]
        np.testing.assert_allclose(vdf_bkg.data.data[0, 0], photo + expected)


class RemoveIdistBackgroundTestCase(unittest.TestCase):
    def test_remove_idist_background(self):
        # The background (omni differential energy flux, 1/(cm^2 s sr)) converted
        # to phase-space density is removed (negative values set to 0), and the
        # caller's VDF is unchanged
        vdf = generate_vdf(64.0, 10, [32, 32, 16], species="ions")
        vdf.data.data[...] = 1e-23
        vdf_in = vdf.data.data.copy()
        def_bg = pyrf.ts_scalar(
            vdf.time.data, np.full(10, 1e3), {"UNITS": "keV/(cm^2 s sr keV)"}
        )

        result = mms.remove_idist_background(vdf, def_bg)

        with np.errstate(divide="ignore"):  # the first energy channel is 0
            coeff = constants.proton_mass / (
                constants.elementary_charge * vdf.energy.data.astype(np.float64)
            )
        psd_bg = 1e3 * 1e4 / 2 * coeff**2 / 1e12  # (time, energy)
        expected = np.clip(1e-23 - psd_bg[:, :, None, None], 0.0, None)
        expected = np.broadcast_to(expected, vdf_in.shape)

        self.assertTrue(np.any(expected > 0) and np.any(expected == 0))
        np.testing.assert_allclose(result.data.data, expected, rtol=1e-5, atol=1e-30)
        np.testing.assert_array_equal(vdf.data.data, vdf_in)

    def test_remove_idist_background_no_units(self):
        # The distribution and the background without UNITS: ValueError (the
        # distribution was taken in s^3/cm^6, the background in
        # keV/(cm^2 s sr keV))
        vdf = generate_vdf(64.0, 4, [32, 32, 16], species="ions")
        def_bg = pyrf.ts_scalar(
            vdf.time.data, np.full(4, 1e3), {"UNITS": "keV/(cm^2 s sr keV)"}
        )

        for inp in [vdf.data, def_bg]:
            units = inp.attrs.pop("UNITS")

            with self.assertRaisesRegex(ValueError, "no UNITS"):
                mms.remove_idist_background(vdf, def_bg)

            inp.attrs["UNITS"] = units

    def test_remove_idist_background_units(self):
        # The same background in any units of vdf, in the convention of
        # vdf_convert; for an energy flux, the flux itself
        vdf = generate_vdf(64.0, 4, [32, 32, 16], species="ions", units="s^3/cm^6")
        vdf = vdf.assign(energy=vdf.energy + 10.0)
        vdf.data.data[...] = 1e-21
        def_bg = pyrf.ts_scalar(vdf.time.data, np.full(4, 1e3))
        def_bg.attrs["UNITS"] = "keV/(cm^2 s sr keV)"
        expected = mms.remove_idist_background(vdf, def_bg)
        self.assertTrue(np.any(expected.data.data > 0))
        self.assertTrue(np.any(expected.data.data < vdf.data.data))

        for units in ["s^3/m^6", "s^3/km^6", "1/(cm^2 s sr keV)"]:
            with self.subTest(units=units):
                other = mms.vdf_convert(vdf, units)
                result = mms.remove_idist_background(other, def_bg)
                self.assertEqual(result.data.attrs["UNITS"], units)
                np.testing.assert_allclose(
                    mms.vdf_convert(result, "s^3/cm^6").data.data,
                    expected.data.data,
                    rtol=1e-6,
                )

        flux = mms.vdf_convert(vdf, "keV/(cm^2 s sr keV)")
        result = mms.remove_idist_background(flux, def_bg)
        np.testing.assert_allclose(
            result.data.data, np.clip(flux.data.data - 1e3, 0.0, None), rtol=1e-6
        )

        # The background in eV/(cm^2 s sr eV), the same quantity
        def_bg.attrs["UNITS"] = "eV/(cm^2 s sr eV)"
        result = mms.remove_idist_background(vdf, def_bg)
        np.testing.assert_array_equal(result.data.data, expected.data.data)

    def test_remove_idist_background_input(self):
        # Electrons, a background at other times (used by position) or not an
        # energy flux raise ValueError
        vdf = generate_vdf(64.0, 4, [32, 32, 16], species="ions", units="s^3/cm^6")
        def_bg = pyrf.ts_scalar(vdf.time.data, np.full(4, 1e3))
        shifted = def_bg.assign_coords(time=def_bg.time.data + np.timedelta64(1, "h"))
        electrons = vdf.copy()
        electrons.attrs = {**vdf.attrs, "species": "electrons"}
        dpf = def_bg.copy()
        dpf.attrs["UNITS"] = "1/(cm^2 s sr keV)"

        for inp, bg, message in [
            (electrons, def_bg, "ion distribution"),
            (vdf, shifted, "times"),
            (vdf, dpf, "energy flux"),
        ]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    mms.remove_idist_background(inp, bg)


class RemoveImomsBackgroundTestCase(unittest.TestCase):
    @staticmethod
    def _measured(n_t=5):
        # Moments measured with a background at rest (n_bg = 0.5 cm^-3,
        # p_bg = 0.01 nPa) added to a known plasma (n = 0.5 cm^-3, V, P)
        n_true = 0.5
        v_true = np.array([-800.0, 50.0, 20.0])
        p_true = np.array([[0.2, 0.01, 0.02], [0.01, 0.15, 0.03], [0.02, 0.03, 0.1]])
        n_bg = 0.5
        p_bg = 0.01

        n_meas = n_true + n_bg
        v_meas = n_true * v_true / n_meas
        fact = constants.proton_mass * 1e21  # m n v v in nPa (cm^-3, km/s)
        p_meas = p_true + fact * n_true * np.outer(v_true, v_true)
        p_meas += p_bg * np.eye(3) - fact * n_meas * np.outer(v_meas, v_meas)

        time = generate_timeline(1.0, n_t)
        measured = (
            pyrf.ts_scalar(time, np.full(n_t, n_meas)),
            pyrf.ts_vec_xyz(time, np.tile(v_meas, (n_t, 1))),
            pyrf.ts_tensor_xyz(
                time, np.tile(p_meas, (n_t, 1, 1)), attrs={"UNITS": "nPa"}
            ),
        )
        return time, measured, (n_true, v_true, p_true), (n_bg, p_bg)

    def test_remove_imoms_background_values(self):
        # The dynamic pressure terms are removed from the pressure tensor, not
        # only p_bg
        time, measured, expected, (n_bg, p_bg) = self._measured()
        n_i, v_i, p_i = mms.remove_imoms_background(
            *measured,
            pyrf.ts_scalar(time, np.full(len(time), n_bg)),
            pyrf.ts_scalar(time, np.full(len(time), p_bg)),
        )

        np.testing.assert_allclose(n_i.data, expected[0])
        np.testing.assert_allclose(v_i.data, np.tile(expected[1], (len(time), 1)))
        np.testing.assert_allclose(
            p_i.data, np.tile(expected[2], (len(time), 1, 1)), atol=1e-12
        )
        self.assertEqual(p_i.attrs["UNITS"], "nPa")

    def test_remove_imoms_background_units(self):
        # The corrected density keeps the attributes of n_i, also when xarray
        # arithmetic drops them (keep_attrs False, as xarray 2024.10); moments
        # in other units warn
        time, measured, _, (n_bg, p_bg) = self._measured()
        measured[0].attrs["UNITS"] = "cm^-3"
        backgrounds = [
            pyrf.ts_scalar(time, np.full(len(time), value)) for value in [n_bg, p_bg]
        ]

        with xr.set_options(keep_attrs=False):
            n_i = mms.remove_imoms_background(*measured, *backgrounds)[0]

        self.assertEqual(n_i.attrs["UNITS"], "cm^-3")

        measured[0].attrs["UNITS"] = "m^-3"

        with self.assertWarnsRegex(UserWarning, "n_i is assumed in cm"):
            mms.remove_imoms_background(*measured, *backgrounds)

    def test_remove_imoms_background_time_alignment(self):
        # Background moments on another time line are resampled first
        time, measured, expected, (n_bg, p_bg) = self._measured(10)
        time_bg = time[0] + (time[-1] - time[0]) * np.linspace(0, 1, 4)
        _, _, p_i = mms.remove_imoms_background(
            *measured,
            pyrf.ts_scalar(time_bg, np.full(4, n_bg)),
            pyrf.ts_scalar(time_bg, np.full(4, p_bg)),
        )
        np.testing.assert_allclose(
            p_i.data, np.tile(expected[2], (10, 1, 1)), atol=1e-12
        )


@ddt
class RotateTensorTestCase(unittest.TestCase):
    @staticmethod
    def _tensor(time):
        p_xyz = np.array([[2.0, 0.3, -0.2], [0.3, 1.0, 0.1], [-0.2, 0.1, 1.5]])
        return pyrf.ts_tensor_xyz(time, np.tile(p_xyz, (len(time), 1, 1)))

    @staticmethod
    def _invariants(p_fac):
        # Rotation-invariant quantities about the parallel direction
        p_fac = p_fac.data[0]
        return [
            p_fac[0, 0],
            p_fac[1, 1] + p_fac[2, 2],
            p_fac[0, 1] ** 2 + p_fac[0, 2] ** 2,
        ]

    def test_rotate_tensor_fac_b_along_x(self):
        # B exactly along x: y is the reference (B x x = 0), no NaN
        time = generate_timeline(1.0, 3)
        p_xyz = self._tensor(time)
        for perp in ["pp", ""]:
            result = mms.rotate_tensor(
                p_xyz, "fac", pyrf.ts_vec_xyz(time, np.tile([10.0, 0, 0], (3, 1))), perp
            )
            near_x = mms.rotate_tensor(
                p_xyz,
                "fac",
                pyrf.ts_vec_xyz(time, np.tile([10.0, 1e-9, 0], (3, 1))),
                perp,
            )
            self.assertTrue(np.all(np.isfinite(result.data)))
            self.assertAlmostEqual(float(result.data[0, 0, 0]), 2.0)
            np.testing.assert_allclose(
                self._invariants(result), self._invariants(near_x), rtol=1e-7
            )

    def test_rotate_tensor_rot_along_y(self):
        # A single vector exactly along y (the reference axis): no NaN
        time = generate_timeline(1.0, 3)
        result = mms.rotate_tensor(self._tensor(time), "rot", np.array([0.0, 5.0, 0.0]))
        self.assertTrue(np.all(np.isfinite(result.data)))
        self.assertAlmostEqual(float(result.data[0, 0, 0]), 1.0)
        self.assertAlmostEqual(float(np.trace(result.data[0])), 4.5)

    def test_rotate_tensor_pp_no_warning(self):
        # P23 = 0 (diagonal tensor): no divide-by-zero warning in "pp"
        time = generate_timeline(1.0, 3)
        p_xyz = pyrf.ts_tensor_xyz(time, np.tile(np.diag([2.0, 1.0, 3.0]), (3, 1, 1)))
        b_xyz = pyrf.ts_vec_xyz(time, np.tile([0.0, 0.0, 10.0], (3, 1)))
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = mms.rotate_tensor(p_xyz, "fac", b_xyz, "pp")
        np.testing.assert_allclose(np.diag(result.data[0]), [3.0, 1.5, 1.5])

    def test_rotate_tensor_fac_time_varying(self):
        # A different tensor and B at each time: P_par = b.P.b, trace kept,
        # equal perpendicular diagonal terms for "pp", no perpendicular
        # off-diagonal term for "qq"
        time = generate_timeline(1.0, 50)
        rng = np.random.default_rng(3)
        a_mat = rng.standard_normal((50, 3, 3))
        p_xyz = pyrf.ts_tensor_xyz(time, a_mat @ np.transpose(a_mat, [0, 2, 1]))
        b_xyz = pyrf.ts_vec_xyz(time, rng.standard_normal((50, 3)))
        b_hat = b_xyz.data / np.linalg.norm(b_xyz.data, axis=1, keepdims=True)
        p_par = np.einsum("ti,tij,tj->t", b_hat, p_xyz.data, b_hat)

        for perp in ["pp", "qq"]:
            result = mms.rotate_tensor(p_xyz, "fac", b_xyz, perp).data
            np.testing.assert_allclose(result[:, 0, 0], p_par, rtol=1e-12)
            np.testing.assert_allclose(
                np.trace(result, axis1=1, axis2=2),
                np.trace(p_xyz.data, axis1=1, axis2=2),
                rtol=1e-12,
            )

            if perp == "pp":
                np.testing.assert_allclose(result[:, 1, 1], result[:, 2, 2])
            else:
                np.testing.assert_allclose(result[:, 1, 2], 0.0, atol=1e-12)

    @data(
        (
            generate_data(100, tensor_order=1),
            "fac",
            generate_ts(64.0, 100, tensor_order=1),
            "pp",
        ),
        (
            generate_ts(64.0, 100, tensor_order=2),
            42,
            generate_ts(64.0, 100, tensor_order=1),
            "pp",
        ),
        (
            generate_ts(64.0, 100, tensor_order=2),
            "fac",
            "bazinga!!",
            "pp",
        ),
        (
            generate_ts(64.0, 100, tensor_order=2),
            "fac",
            generate_data(100, tensor_order=1),
            "pp",
        ),
        (
            generate_ts(64.0, 100, tensor_order=2),
            "rot",
            generate_ts(64.0, 100, tensor_order=2),
            "pp",
        ),
        (
            generate_ts(64.0, 100, tensor_order=2),
            "gse",
            generate_ts(64.0, 100, tensor_order=2),
            "pp",
        ),
        (
            generate_ts(64.0, 100, tensor_order=2),
            "fac",
            generate_ts(64.0, 100, tensor_order=1),
            42,
        ),
    )
    @unpack
    def test_rotate_tensor_input_type(self, inp, rot_flag, vec, perp):
        with self.assertRaises(TypeError):
            mms.rotate_tensor(inp, rot_flag, vec, perp)

    @data(
        (
            generate_ts(64.0, 100, tensor_order=2),
            "bazinga!!",
            generate_ts(64.0, 100, tensor_order=1),
            "pp",
            ValueError,
        ),
        (
            generate_ts(64.0, 100, tensor_order=2),
            "rot",
            generate_data(100, tensor_order=2),
            "",
            NotImplementedError,
        ),
        (
            generate_ts(64.0, 100, tensor_order=2),
            "fac",
            generate_ts(64.0, 100, tensor_order=1),
            "bazinga!!",
            ValueError,
        ),
    )
    @unpack
    def test_rotate_tensor_input_method(self, inp, flag, vec, perp, error):
        with self.assertRaises(error):
            mms.rotate_tensor(inp, flag, vec, perp)

    @data(
        ("fac", generate_ts(64.0, 100, tensor_order=1), "pp"),
        ("fac", generate_ts(64.0, 100, tensor_order=1), "qq"),
        ("rot", np.random.random(3), "pp"),
        ("rot", np.random.random((3, 3)), "pp"),
        ("gse", generate_defatt(64.0, 100), "pp"),
    )
    @unpack
    def test_rotate_tensor_output(self, rot_flag, vec, perp):
        result = mms.rotate_tensor(
            generate_ts(64.0, 100, tensor_order=2), rot_flag, vec, perp
        )
        self.assertIsInstance(result, xr.DataArray)

    @data("gse", "gsm")
    def test_rotate_tensor_dsl_consistent_with_dsl2gse(self, frame):
        # T = a I + v v^T in DSL must rotate to a I + v' v'^T with v' = dsl2gse(v).
        n_t = 50
        time = generate_timeline(1.0, n_t)
        defatt = xr.Dataset(
            {
                "z_ra": pyrf.ts_scalar(time, np.linspace(268.0, 272.0, n_t)),
                "z_dec": pyrf.ts_scalar(time, np.linspace(65.0, 67.0, n_t)),
            }
        )
        v_dsl = pyrf.ts_vec_xyz(time, np.random.default_rng(0).normal(size=(n_t, 3)))
        t_dsl = pyrf.ts_tensor_xyz(
            time, 2.0 * np.eye(3) + np.einsum("ti,tj->tij", v_dsl.data, v_dsl.data)
        )

        v_new = mms.dsl2gse(v_dsl, defatt)
        if frame == "gsm":
            v_new = pyrf.cotrans(v_new, "gse>gsm")

        expected = 2.0 * np.eye(3) + np.einsum("ti,tj->tij", v_new.data, v_new.data)
        result = mms.rotate_tensor(t_dsl, frame, defatt)
        np.testing.assert_allclose(result.data, expected, atol=1e-10)

    @staticmethod
    def _rot_tensor():
        # P = [[1, 0, 0], [0, 2, 0.3], [0, 0.3, 3]] at 5 times
        p_xyz = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.3], [0.0, 0.3, 3.0]]
        return pyrf.ts_tensor_xyz(generate_timeline(1.0, 5), np.tile(p_xyz, (5, 1, 1)))

    def test_rotate_tensor_rot_no_perp_rotation(self):
        # "rot" rotates to the given axes only, as irfu-matlab: the identity
        # leaves P unchanged, (L, M, N) = (y, z, x) permutes it
        inp = self._rot_tensor()
        np.testing.assert_allclose(
            mms.rotate_tensor(inp, "rot", np.eye(3)).data, inp.data, atol=1e-15
        )

        lmn = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        expected = [[2.0, 0.3, 0.0], [0.3, 3.0, 0.0], [0.0, 0.0, 1.0]]
        np.testing.assert_allclose(
            mms.rotate_tensor(inp, "rot", lmn).data[0], expected, atol=1e-15
        )

    def test_rotate_tensor_rot_explicit_perp(self):
        # "pp" and "qq" are for field-aligned coordinates: ignored with a
        # warning elsewhere
        inp = self._rot_tensor()

        with self.assertLogs("pyrfu.mms.rotate_tensor", "WARNING") as logs:
            result = mms.rotate_tensor(inp, "rot", np.eye(3), "pp")

        self.assertIn("field-aligned", "".join(logs.output))
        np.testing.assert_allclose(result.data, inp.data, atol=1e-15)

    def test_rotate_tensor_rot_right_handed_silent(self):
        # A right-handed orthonormal system gives no warning
        with self.assertNoLogs("pyrfu.mms.rotate_tensor", "WARNING"):
            mms.rotate_tensor(self._rot_tensor(), "rot", np.eye(3))

    @data("pp", "qq")
    def test_rotate_tensor_verbose(self, perp):
        # The additional rotation is logged with verbose
        inp = self._rot_tensor()
        b_xyz = pyrf.ts_vec_xyz(inp.time.data, np.tile([0.2, 0.3, 1.0], (5, 1)))

        with self.assertLogs("pyrfu.mms.rotate_tensor", "INFO") as logs:
            mms.rotate_tensor(inp, "fac", b_xyz, perp, verbose=True)

        self.assertIn("perpendicular components", "".join(logs.output))

    def test_rotate_tensor_coordinate_system(self):
        # The coordinates of the output, not those of the input; none for an
        # arbitrary system
        inp = self._rot_tensor()
        inp.attrs.update({"COORDINATE_SYSTEM": "GSE", "UNITS": "nPa"})
        b_xyz = pyrf.ts_vec_xyz(inp.time.data, np.tile([0.2, 0.3, 1.0], (5, 1)))
        defatt = xr.Dataset(
            {
                "z_ra": pyrf.ts_scalar(inp.time.data, np.full(5, 270.0)),
                "z_dec": pyrf.ts_scalar(inp.time.data, np.full(5, 66.0)),
            }
        )
        inp_dsl = inp.copy()
        inp_dsl.attrs["COORDINATE_SYSTEM"] = "DSL"

        for result, expected in [
            (mms.rotate_tensor(inp, "fac", b_xyz), "FAC"),
            (mms.rotate_tensor(inp_dsl, "gse", defatt), "GSE"),
            (mms.rotate_tensor(inp_dsl, "GSM", defatt), "GSM"),
        ]:
            self.assertEqual(result.attrs["COORDINATE_SYSTEM"], expected)
            self.assertEqual(result.attrs["UNITS"], "nPa")

        result = mms.rotate_tensor(inp, "rot", np.eye(3))
        self.assertNotIn("COORDINATE_SYSTEM", result.attrs)
        self.assertEqual(inp.attrs["COORDINATE_SYSTEM"], "GSE")  # input kept

    def test_rotate_tensor_fac_default_pp(self):
        # "fac" keeps "pp" by default: equal perpendicular components
        inp = self._rot_tensor()
        b_xyz = pyrf.ts_vec_xyz(inp.time.data, np.tile([0.2, 0.3, 1.0], (5, 1)))
        result = mms.rotate_tensor(inp, "fac", b_xyz)

        self.assertAlmostEqual(result.data[0, 1, 1], result.data[0, 2, 2])
        np.testing.assert_allclose(
            result.data, mms.rotate_tensor(inp, "fac", b_xyz, "pp").data
        )


class UnitsMomentsTestCase(unittest.TestCase):
    # UNITS of the moments and reductions
    def test_units_psd_moments(self):
        vdf = generate_vdf(64.0, 10, [32, 32, 16], False, "ions", "s^3/cm^6")
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(10))
        moments = mms.psd_moments(vdf, sc_pot)
        units = ["cm^-3", "km/s", "nPa", "nPa", "eV", "mW/m^2"]

        self.assertListEqual([out.attrs["UNITS"] for out in moments], units)

    def test_units_spectr_to_dataset(self):
        # UNITS on the data (used by the unit conversions), attributes not
        # shared with the spectrum
        spectr = generate_spectr(64.0, 10, 32)
        spectr.attrs = {"UNITS": "1/(cm^2 s sr keV)", "species": "ions"}
        result = mms.spectr_to_dataset(spectr)

        self.assertEqual(result.data.attrs["UNITS"], "1/(cm^2 s sr keV)")
        self.assertEqual(mms.dpf2psd(result).data.attrs["UNITS"], "s^3/m^6")
        result.attrs["new"] = 1
        self.assertNotIn("new", spectr.attrs)

    def test_units_vdf_find_low_counts(self):
        vdf = generate_vdf(64.0, 10, [32, 32, 16], False, "ions", "counts")
        mask = mms.vdf_find_low_counts(vdf, 5, output="mat")

        self.assertEqual(mask.attrs["UNITS"], "")

    def test_units_counts(self):
        # The counts of vdf_counts and FEEPS ("counts") or of the EIS files
        # (" "): others warn, e.g. a phase-space density given as counts
        vdf = _movmean_skymap()
        counts = vdf.copy(deep=True)
        calls = [
            (mms.vdf_error, [vdf, counts]),
            (mms.vdf_one_count, [vdf, counts]),
            (mms.vdf_remove_noise, [vdf, counts, [1, 1, 1, 1], 1]),
            (mms.vdf_movmean, [vdf, 3, counts]),
            (mms.vdf_find_low_counts, [counts, 5]),
        ]

        for func, args in calls:
            counts.data.attrs["UNITS"] = "s^3/cm^6"

            with self.assertWarnsRegex(UserWarning, "counts is assumed in counts"):
                func(*args)

            for units in ["counts", " "]:
                counts.data.attrs["UNITS"] = units

                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    func(*args)


@ddt
class SpectrToDatasetTestCase(unittest.TestCase):
    @data(generate_spectr(64.0, 100, 10))
    def test_spectr_to_dataset_output(self, spectr):
        result = mms.spectr_to_dataset(spectr)
        self.assertIsInstance(result, xr.Dataset)


@ddt
class Scpot2NeTestCase(unittest.TestCase):
    def test_scpot2ne_units(self):
        # The inputs in the units of the factors: others warn
        inps = [generate_ts(64.0, 100, tensor_order=k) for k in [0, 0, 2, 0]]
        names = [("sc_pot", "mV"), ("n_e", "m^-3"), ("t_e", "K"), ("i_aspoc", "A")]

        for inp, (name, units) in zip(inps, names):
            inp.attrs["UNITS"] = units

            with self.assertWarnsRegex(UserWarning, f"{name} is assumed"):
                mms.scpot2ne(*inps)

            del inp.attrs["UNITS"]

    @data(None, generate_ts(64.0, 100, tensor_order=0))
    def test_scpot2ne_output(self, i_aspoc):
        result = mms.scpot2ne(
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=0),
            generate_ts(64.0, 100, tensor_order=2),
            i_aspoc,
        )
        self.assertIsInstance(result[0], xr.DataArray)
        self.assertEqual(result[0].attrs["UNITS"], "cm^-3")
        self.assertIsInstance(result[1], float)
        self.assertIsInstance(result[2], float)
        self.assertIsInstance(result[3], float)
        self.assertIsInstance(result[4], float)

    @staticmethod
    def _case(dtype=np.float64):
        # Thermal current = two photoelectron populations (60 muA at 5 eV,
        # 8 muA at 20 eV) for potentials of 3 to 40 V and T_e = 1 keV
        i_ph = np.array([60.0, 5.0, 8.0, 20.0])
        time = generate_timeline(1 / 4.5, 400)
        v_sc = np.linspace(3.0, 40.0, 400)
        t_e = np.full(400, 1000.0)
        q_e = constants.elementary_charge
        m_e = constants.electron_mass
        current = i_ph[0] * np.exp(-v_sc / i_ph[1]) + i_ph[2] * np.exp(-v_sc / i_ph[3])
        coeff = 1e12 * q_e * 34 / (2 * np.sqrt(np.pi))
        coeff *= np.sqrt(2 * q_e * t_e / m_e) * (1 + v_sc / t_e)
        t_tensor = np.zeros((400, 3, 3))
        t_tensor[:, [0, 1, 2], [0, 1, 2]] = t_e[:, None]
        return (
            i_ph,
            pyrf.ts_scalar(time, v_sc),
            pyrf.ts_scalar(time, (current / coeff).astype(dtype)),
            pyrf.ts_tensor_xyz(time, t_tensor.astype(dtype)),
        )

    @data(np.float64, np.float32)
    def test_scpot2ne_two_populations(self, dtype):
        # The fit finds the two photoelectron populations again, and the
        # density from the potential is the density
        i_ph, sc_pot, n_e, t_e = self._case(dtype)
        n_esc, *params = mms.scpot2ne(sc_pot, n_e, t_e)
        np.testing.assert_allclose(params, i_ph, rtol=1e-4)
        np.testing.assert_allclose(n_esc.data, n_e.data, rtol=1e-4)

    def test_scpot2ne_aspoc(self):
        # Photoelectron current = electron + ASPOC currents (0.5 muA): the
        # density from the potential is the density, NaN where the ASPOC
        # current (5 muA, no density measured) exceeds the photoelectron one
        i_ph, sc_pot, n_e, t_e = self._case()
        v_sc = sc_pot.data
        current = i_ph[0] * np.exp(-v_sc / i_ph[1]) + i_ph[2] * np.exp(-v_sc / i_ph[3])
        i_aspoc = np.full(len(v_sc), 0.5)
        i_aspoc[-20:] = 5.0
        n_e.data *= 1 - i_aspoc / current
        n_e.data[-20:] = np.nan
        i_aspoc = pyrf.ts_scalar(sc_pot.time.data, i_aspoc, {"UNITS": "uA"})

        with self.assertLogs("pyrfu.mms.scpot2ne", "WARNING") as logs:
            n_esc, *params = mms.scpot2ne(sc_pot, n_e, t_e, i_aspoc)

        np.testing.assert_allclose(params, i_ph, rtol=1e-4)
        np.testing.assert_allclose(n_esc.data[:-20], n_e.data[:-20], rtol=1e-4)
        self.assertTrue(np.all(np.isnan(n_esc.data[-20:])))
        self.assertIn("20 of 400", logs.output[0])

    def test_scpot2ne_scalar_temperature(self):
        # A scalar temperature gives the result of the tensor with that trace
        _, sc_pot, n_e, t_e = self._case()
        t_scalar = pyrf.ts_scalar(
            t_e.time.data, np.trace(t_e.data, axis1=1, axis2=2) / 3
        )
        result = mms.scpot2ne(sc_pot, n_e, t_scalar)
        expected = mms.scpot2ne(sc_pot, n_e, t_e)
        np.testing.assert_allclose(result[0].data, expected[0].data)
        np.testing.assert_allclose(result[1:], expected[1:])

    def test_scpot2ne_temperature_times(self):
        # The temperature on its own times is resampled to those of the
        # density: on half the samples (a broadcast error before) and on
        # times shifted by 2 s with the same length (paired by index before)
        _, sc_pot, n_e, t_e = self._case()
        ramp = 1 + 0.5 * np.linspace(0.0, 1.0, len(t_e))
        t_ramp = t_e.copy(data=t_e.data * ramp[:, None, None])
        t_shifted = t_ramp.assign_coords(time=t_ramp.time + np.timedelta64(2, "s"))

        for t_other in [t_ramp[::2], t_shifted]:
            with self.subTest(n_t=len(t_other)):
                t_resampled = pyrf.resample(t_other, n_e)
                result = mms.scpot2ne(sc_pot, n_e, t_other)
                reference = mms.scpot2ne(sc_pot, n_e, t_resampled)
                np.testing.assert_allclose(result[0].data, reference[0].data)
                np.testing.assert_allclose(result[1:], reference[1:])

        # On the times of the density: unchanged
        self.assertTrue(np.array_equal(pyrf.resample(t_ramp, n_e).data, t_ramp.data))

    def test_scpot2ne_invalid_temperature(self):
        _, sc_pot, n_e, t_e = self._case()
        t_vector = pyrf.ts_vec_xyz(t_e.time.data, np.ones((len(t_e), 3)))

        with self.assertRaises(ValueError):
            mms.scpot2ne(sc_pot, n_e, t_vector)

    def test_scpot2ne_silent(self):
        # No convergence messages of scipy's fmin
        _, sc_pot, n_e, t_e = self._case()

        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            mms.scpot2ne(sc_pot, n_e, t_e)

        self.assertEqual(stdout.getvalue(), "")


class VdfReduceDeprecationTestCase(unittest.TestCase):
    # Deprecated in 2.5.0: FutureWarning (shown to users), pointing at the caller
    def setUp(self):
        self.vdf = generate_vdf(64.0, 42, [32, 32, 16], energy01=True, species="ions")

    def test_vdf_frame_transformation_deprecated(self):
        v_gse = generate_ts(64.0, 42, tensor_order=1)

        with self.assertWarnsRegex(
            FutureWarning,
            r"^vdf_frame_transformation is deprecated since pyrfu 2\.5\.0 and will be "
            r"removed in pyrfu 3\.0\.0; use pyrfu\.mms\.vdf_shift instead\.",
        ) as context:
            mms.vdf_frame_transformation(self.vdf, v_gse)

        self.assertEqual(context.filename, __file__)

    def test_vdf_frame_transformation_units(self):
        # The bulk velocity in m/s (the speeds of the skymap): the km/s of the
        # MMS moments warn
        v_gse = generate_ts(64.0, 42, tensor_order=1, attrs={"UNITS": "km/s"})

        with self.assertWarnsRegex(UserWarning, "v_gse is assumed in m/s"):
            mms.vdf_frame_transformation(self.vdf, v_gse)

    def test_vdf_reduce_options(self):
        # Velocity range, z direction and 2d (deprecated function); ValueError
        # for another dimension
        tint = list(pyrf.datetime642iso8601(self.vdf.time.data[[0, -1]]))
        kwargs = {"z_vec": [0, 0, 1], "v_int": [-2e5, 2e5], "n_vpt": 8}

        with self.assertWarns(FutureWarning):
            result = mms.vdf_reduce(self.vdf, tint, "2d", [1, 0, 0], **kwargs)
            with self.assertRaises(ValueError):
                mms.vdf_reduce(self.vdf, tint, "3d", [1, 0, 0], **kwargs)

        self.assertTupleEqual(result.dims, ("vx", "vy"))
        np.testing.assert_allclose(result.vx.data[[0, -1]], [-0.2, 0.2])

    def test_vdf_reduce_deprecated(self):
        tint = list(pyrf.datetime642iso8601(self.vdf.time.data[[0, -1]]))

        with self.assertWarnsRegex(
            FutureWarning,
            r"^vdf_reduce is deprecated since pyrfu 2\.5\.0 and will be removed in "
            r"pyrfu 3\.0\.0; use pyrfu\.mms\.reduce instead\.",
        ) as context:
            mms.vdf_reduce(self.vdf, tint, "1d", [1, 0, 0], n_vpt=10)

        self.assertEqual(context.filename, __file__)


class VdfToE64TestCase(unittest.TestCase):
    def test_vdf_to_e64_one_distribution(self):
        # A pair of distributions (one of each table) is needed
        vdf = generate_vdf(64.0, 1, [32, 32, 16], energy01=True)

        with self.assertRaisesRegex(ValueError, "two distributions"):
            mms.vdf_to_e64(vdf)

    def test_vdf_to_e64_energy_widths_per_channel(self):
        # Energy widths per channel (energy,), as average_vdf keeps them: the
        # outer edges as with the same widths at every time
        vdf = generate_vdf(64.0, 10, [32, 32, 16], energy01=True)
        vdf = vdf.assign(energy=vdf.energy + 10.0)
        vdf.attrs["energy0"] = vdf.attrs["energy0"] + 10.0
        vdf.attrs["energy1"] = vdf.attrs["energy1"] + 10.0
        widths = {
            k: np.asarray(vdf.attrs[k])[0]
            for k in ["delta_energy_minus", "delta_energy_plus"]
        }
        per_time = {k: np.tile(v, (10, 1)) for k, v in widths.items()}

        result = mms.vdf_to_e64(vdf.assign_attrs(widths))
        expected = mms.vdf_to_e64(vdf.assign_attrs(per_time))
        for key in widths:
            np.testing.assert_array_equal(result.attrs[key], expected.attrs[key])

    def test_vdf_to_e64_delta_energy(self):
        # The input attrs are unchanged; the 64-channel widths are the same at
        # every time, the top/bottom edges from the 32-channel widths
        vdf = generate_vdf(64.0, 10, [32, 32, 16], energy01=True)
        attrs = {k: np.array(v, copy=True) for k, v in vdf.attrs.items()}

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # zero energy channel
            result = mms.vdf_to_e64(vdf)

        for key, value in attrs.items():
            np.testing.assert_array_equal(vdf.attrs[key], value)

        d_plus = result.attrs["delta_energy_plus"]
        d_minus = result.attrs["delta_energy_minus"]
        for d_e in [d_plus, d_minus]:
            np.testing.assert_array_equal(d_e, np.broadcast_to(d_e[0], d_e.shape))
        self.assertEqual(d_plus[0, -1], np.max(attrs["delta_energy_plus"][:, -1]))
        self.assertEqual(d_minus[0, 0], np.min(attrs["delta_energy_minus"][:, 0]))

    def test_vdf_to_e64_elim(self):
        # After vdf_elim (15 channels in each table): 30 channels, the union of
        # the tables, and vdf_projection of two times (rebinned the same way)
        vdf = generate_vdf(64.0, 10, [32, 32, 16], energy01=True, species="ions")
        vdf = vdf.assign(energy=vdf.energy + 1.0)
        for key in ["energy0", "energy1"]:
            vdf.attrs[key] = vdf.attrs[key] + 1.0

        with self.assertLogs("pyrfu", level="INFO"):
            sub = mms.vdf_elim(vdf, [5.0, 20.0])

        result = mms.vdf_to_e64(sub)
        self.assertEqual(result.data.shape, (5, 30, 32, 16))
        np.testing.assert_array_equal(
            result.energy.data[0],
            np.sort(np.hstack([sub.attrs["energy0"], sub.attrs["energy1"]])),
        )
        self.assertEqual(result.attrs["delta_energy_plus"].shape, (5, 30))

        tint = list(pyrf.datetime642iso8601(sub.time.data[[2, 5]]))
        self.assertEqual(mms.vdf_projection(sub, tint)[2].shape, (32, 30))

    def test_vdf_to_e64_flags(self):
        # The compression indicator and the quality flags of each pair of
        # samples combined (lossy if one is, bitwise or), the odd last sample
        # left out, so that the moments accept the output
        vdf = generate_vdf(64.0, 5, [32, 32, 16], energy01=True, species="ions")
        vdf.attrs["compressionloss"] = np.array([0, 1, 0, 0, 1], dtype=np.uint8)
        vdf.attrs["errorflags"] = np.array([1, 0, 0, 2, 4], dtype=np.uint32)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # zero energy channel
            result = mms.vdf_to_e64(vdf)

        np.testing.assert_array_equal(result.attrs["compressionloss"], [1, 0])
        np.testing.assert_array_equal(result.attrs["errorflags"], [1, 2])
        sc_pot = pyrf.ts_scalar(result.time.data, np.zeros(2), attrs={"UNITS": "V"})
        self.assertEqual(mms.psd_moments(result, sc_pot)[0].shape, (2,))

    def test_vdf_to_e64_one_table(self):
        # energy0 equal to energy1: returned unchanged (a copy), as irfu-matlab
        # PDist.e64
        vdf = generate_vdf(64.0, 10, [32, 32, 16], energy01=False)

        with self.assertLogs("pyrfu", level="INFO"):
            result = mms.vdf_to_e64(vdf)

        xr.testing.assert_identical(result, vdf)
        self.assertIsNot(result.data.data, vdf.data.data)

    def test_vdf_to_e64_no_energy_widths(self):
        # Without energy widths, none in the output
        vdf = generate_vdf(64.0, 10, [32, 32, 16], energy01=True)
        for key in ["delta_energy_minus", "delta_energy_plus"]:
            del vdf.attrs[key]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # zero energy channel
            result = mms.vdf_to_e64(vdf)

        self.assertEqual(result.data.shape, (5, 64, 32, 16))
        self.assertNotIn("delta_energy_plus", result.attrs)

    def test_vdf_to_e64_delta_time(self):
        # A pair of samples spans the two accumulations: twice their half
        # widths for regular sampling, as irfu-matlab PDist.e64
        vdf = generate_vdf(64.0, 10, [32, 32, 16], energy01=True)
        half = 0.5 / 64.0
        vdf.attrs["delta_time_minus"] = np.full(10, half)
        vdf.attrs["delta_time_plus"] = np.full(10, half)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # zero energy channel
            result = mms.vdf_to_e64(vdf)

        for key in ["delta_time_minus", "delta_time_plus"]:
            self.assertEqual(len(result.attrs[key]), len(result.time))
            np.testing.assert_allclose(result.attrs[key], 2 * half, rtol=1e-6)

    def test_vdf_to_e64_delta_time_rounded(self):
        # The widths in ns are rounded, not truncated (0.0157 s)
        vdf = generate_vdf(64.0, 10, [32, 32, 16], energy01=True)
        vdf.attrs["delta_time_minus"] = np.full(10, 0.0157)
        vdf.attrs["delta_time_plus"] = np.full(10, 0.0157)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # zero energy channel
            result = mms.vdf_to_e64(vdf)

        width = np.timedelta64(15700000, "ns")
        t_start = vdf.time.data[0::2] - width
        t_stop = vdf.time.data[1::2] + width
        np.testing.assert_array_equal(
            result.attrs["delta_time_minus"],
            (result.time.data - t_start) / np.timedelta64(1, "s"),
        )
        np.testing.assert_array_equal(
            result.attrs["delta_time_plus"],
            (t_stop - result.time.data) / np.timedelta64(1, "s"),
        )


@ddt
class VdfElimTestCase(unittest.TestCase):
    @data(
        random.randint(0, 15),
        random.randint(0, 15) + 0.4,
        [random.randint(0, 15), random.randint(16, 31)],
    )
    def test_vdf_elim_output(self, e_int):
        result = mms.vdf_elim(
            generate_vdf(64.0, 42, [32, 32, 16], energy01=True), e_int
        )
        self.assertIsInstance(result, xr.Dataset)

    def setUp(self):
        # Energies 0, ..., 31 and distinct widths for each channel
        self.vdf = generate_vdf(64.0, 10, [32, 32, 16])
        self.vdf.attrs["delta_energy_plus"] = np.tile(np.arange(32) * 0.1, (10, 1))
        self.vdf.attrs["delta_energy_minus"] = np.arange(32) * 0.2

    def test_vdf_elim_input(self):
        # ValueError for 3 energies; energy widths set to None are kept None
        with self.assertRaises(ValueError):
            mms.vdf_elim(self.vdf, [1.0, 2.0, 3.0])

        self.vdf.attrs["delta_energy_minus"] = None
        result = mms.vdf_elim(self.vdf, [5.0, 10.0])
        self.assertIsNone(result.attrs["delta_energy_minus"])
        self.assertEqual(result.attrs["delta_energy_plus"].shape, (10, 4))

    def test_vdf_elim_interval(self):
        result = mms.vdf_elim(self.vdf, [5.0, 10.0])

        # Channels strictly within the interval, energy widths clipped too
        np.testing.assert_array_equal(result.energy.data[0], [6.0, 7.0, 8.0, 9.0])
        np.testing.assert_array_equal(result.data.data, self.vdf.data.data[:, 6:10])
        np.testing.assert_allclose(
            result.attrs["delta_energy_plus"],
            self.vdf.attrs["delta_energy_plus"][:, 6:10],
        )
        np.testing.assert_allclose(
            result.attrs["delta_energy_minus"], [1.2, 1.4, 1.6, 1.8]
        )

        # The caller's attributes are unchanged
        self.assertEqual(self.vdf.attrs["delta_energy_plus"].shape, (10, 32))

    def test_vdf_elim_two_tables(self):
        # Union of the channels of the two tables (0, 1, ... and 0.5, 1.5, ...)
        vdf = generate_vdf(64.0, 10, [32, 32, 16], energy01=True)
        result = mms.vdf_elim(vdf, [5.0, 10.0])
        self.assertEqual(result.energy.shape, (10, 5))
        self.assertEqual(result.attrs["delta_energy_plus"].shape, (10, 5))

    def test_vdf_elim_single_energy(self):
        # One time step: the closest channel of the energy table
        result = mms.vdf_elim(self.vdf.isel(time=[0]), 5.2)
        np.testing.assert_array_equal(result.energy.data, [[5.0]])
        np.testing.assert_allclose(result.attrs["delta_energy_minus"], [1.0])

    def test_vdf_elim_empty(self):
        with self.assertRaisesRegex(ValueError, "No energy channel"):
            mms.vdf_elim(self.vdf, [100.0, 200.0])


@ddt
class VdfOmniTestCase(unittest.TestCase):
    @data("mean", "sum")
    def test_vdf_omni_output(self, method):
        result = mms.vdf_omni(generate_vdf(64.0, 100, (32, 32, 16)), method)
        self.assertIsInstance(result, xr.DataArray)

    def test_vdf_omni_energy_units(self):
        # The energies with the attributes (units) of those of vdf, for one
        # energy table (coordinate) and alternating tables (variable)
        for energy01, kind in [(False, xr.DataArray), (True, xr.Dataset)]:
            vdf = generate_vdf(64.0, 10, (32, 32, 16), energy01=energy01)
            vdf.energy.attrs = {"UNITS": "eV"}
            result = mms.vdf_omni(vdf)
            self.assertIsInstance(result, kind)
            self.assertDictEqual(result.energy.attrs, {"UNITS": "eV"})

    @staticmethod
    def _vdf(energy01=False):
        # f = (i_energy + 1) (i_theta + 1) on FPI-like theta (centres of 16 bins)
        vdf = generate_vdf(
            64.0, 4, [32, 32, 16], energy01=energy01, species="ions", units="s^3/cm^6"
        )
        vdf["theta"] = 5.625 + 11.25 * vdf.theta
        vdf["energy"] = vdf.energy + 10.0
        e_idx = np.arange(32.0)[:, None, None]
        t_idx = np.arange(16.0)[None, None, :]
        vdf.data.data[:] = (e_idx + 1) * (t_idx + 1) * np.ones((32, 32, 16))
        return vdf

    @staticmethod
    def _expected(method):
        g_theta = np.arange(16.0) + 1
        sin_t = np.sin(np.deg2rad(5.625 + 11.25 * np.arange(16)))
        if method == "mean":
            per_e = np.sum(g_theta * sin_t) / np.sum(sin_t)
        else:
            per_e = 32 * np.sum(g_theta)
        return (np.arange(32.0) + 1) * per_e

    def test_vdf_omni_values(self):
        for method in ["mean", "sum", "MEAN"]:
            result = mms.vdf_omni(self._vdf(), method)
            np.testing.assert_allclose(
                result.data, np.broadcast_to(self._expected(method.lower()), (4, 32))
            )
            self.assertEqual(result.attrs["UNITS"], "s^3/cm^6")

    def test_vdf_omni_no_conversion(self):
        # In a frame, a relativistic phase-space density and other units are
        # averaged as they are, a non-relativistic phase-space density as the
        # relativistic one (at the energies of the bins), back at the new
        # energies (electrons: 2e-4 at 40 eV)
        omni = {}
        for name, relativistic, units in [
            ("relativistic", True, "s^3/cm^6"),
            ("flux", False, "1/(cm^2 s sr eV)"),
            ("psd", False, "s^3/cm^6"),
        ]:
            vdf = self._vdf()
            vdf.attrs.update({"species": "electrons", "relativistic": relativistic})
            vdf.data.attrs["UNITS"] = units
            omni[name] = mms.vdf_omni(
                vdf, v_frame=[0.0] * 3, n_mc=200, random_state=0
            ).data

        np.testing.assert_array_equal(omni["flux"], omni["relativistic"])
        self.assertFalse(np.allclose(omni["psd"], omni["flux"], rtol=1e-6, atol=0))
        np.testing.assert_allclose(omni["psd"], omni["flux"], rtol=1e-3)

    def test_vdf_omni_angular_widths(self):
        # FEEPS-like rings of different widths (delta_theta_*): the mean is
        # weighted by the solid angles of the bands, sum(f Omega) / 4 pi
        n_t = 3
        theta = np.array([5.0, 65.0, 115.0, 175.0])
        edges = np.array([0.0, 35.0, 90.0, 145.0, 180.0])
        ring = np.array([1.0, 2.0, 4.0, 8.0])
        vdf = pyrf.ts_skymap(
            generate_timeline(1.0, n_t),
            np.broadcast_to(ring, (n_t, 5, 8, 4)).copy(),
            np.tile(1e3 * np.arange(1, 6), (n_t, 1)),
            np.tile(22.5 + 45.0 * np.arange(8), (n_t, 1)),
            theta,
            energy0=1e3 * np.arange(1, 6),
            energy1=1e3 * np.arange(1, 6),
            esteptable=np.zeros(n_t, dtype=np.uint8),
            attrs={"UNITS": "s^3/cm^6"},
            glob_attrs={
                "species": "electrons",
                "delta_theta_minus": theta - edges[:-1],
                "delta_theta_plus": edges[1:] - theta,
            },
        )
        d_omega = 2 * np.pi * -np.diff(np.cos(np.deg2rad(edges)))
        expected = np.sum(ring * d_omega) / (4 * np.pi)
        np.testing.assert_allclose(mms.vdf_omni(vdf).data, expected, rtol=1e-12)

    def test_vdf_omni_frame_isotropic(self):
        # Isotropic, no frame velocity: the spacecraft-frame omni exactly
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, [0.0] * 3)
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        result = mms.vdf_omni(vdf, v_frame=[0.0, 0.0, 0.0], n_mc=500)
        np.testing.assert_allclose(result.data, mms.vdf_omni(vdf).data, rtol=1e-12)
        np.testing.assert_array_equal(result.attrs["coverage"], 1.0)
        np.testing.assert_array_equal(result.attrs["frame_velocity"], 0.0)
        self.assertEqual(result.attrs["n_mc"], 500)
        self.assertEqual(result.attrs["UNITS"], "s^3/cm^6")

        with self.assertRaises(ValueError):
            mms.vdf_omni(vdf, "sum", v_frame=[0.0, 0.0, 0.0])

    def test_vdf_omni_frame_sc_pot(self):
        # With the spacecraft potential, the omni-directional distribution at
        # the energies at infinity E: that of the measured energies E + V for
        # electrons (no sc_pot option); ValueError without v_frame (unused)
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 100.0, [0.0] * 3)
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        vdf.attrs.update({"species": "electrons", "relativistic": True})
        energy = vdf.energy.data[0]
        options = {"v_frame": [0.0, 0.0, 0.0], "n_mc": 500, "random_state": 0}

        result = mms.vdf_omni(vdf, sc_pot=10.0, **options)
        expected = mms.vdf_omni(vdf, energy=energy + 10.0, **options)
        np.testing.assert_array_equal(result.data, expected.data)

        with self.assertRaisesRegex(ValueError, "sc_pot needs v_frame"):
            mms.vdf_omni(vdf, sc_pot=10.0)

    def test_vdf_omni_frame_maxwellian(self):
        # Drifting Maxwellian in its frame: the Maxwellian at rest
        v_kms = np.array([200.0, 150.0, -250.0])
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, list(v_kms))
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        result = mms.vdf_omni(vdf, v_frame=v_kms, random_state=0)

        energy = vdf.energy.data[0]
        v_th2 = 2 * constants.e * 1000.0 / constants.m_p
        expected = np.exp(-energy / 1000.0) * 1e-6 / (np.pi * v_th2) ** 1.5
        low = energy < 2e3
        np.testing.assert_allclose(
            result.data[:, low],
            np.broadcast_to(expected[low], (2, low.sum())),
            rtol=0.03,
        )

        # Time series of the frame velocity, other energies
        v_frame = pyrf.ts_vec_xyz(vdf.time.data, np.tile(v_kms, (2, 1)))
        again = mms.vdf_omni(vdf, v_frame=v_frame, random_state=0)
        np.testing.assert_array_equal(again.data, result.data)
        np.testing.assert_array_equal(
            again.attrs["frame_velocity"], np.tile(v_kms, (2, 1))
        )

        energy = np.array([100.0, 1000.0, 1e6])
        result = mms.vdf_omni(vdf, v_frame=v_kms, energy=energy, random_state=0)
        np.testing.assert_array_equal(result.energy.data, energy)
        np.testing.assert_allclose(
            result.data[:, 1], np.exp(-1.0) * 1e-6 / (np.pi * v_th2) ** 1.5, rtol=0.03
        )

        # Outside the energy range: zero, without coverage
        np.testing.assert_array_equal(result.data[:, 2], 0.0)
        np.testing.assert_array_equal(result.attrs["coverage"][:, 2], 0.0)

        # Bins without data count as zero, with less coverage: without the
        # look directions theta < 90 (v_z < 0), the sphere of radius v_1keV
        # centred on v_frame keeps (v_1keV - |v_z|) / (2 v_1keV) (Archimedes)
        vdf.data.data[:, :, :, :8] = np.nan
        result = mms.vdf_omni(vdf, v_frame=v_kms, energy=energy, random_state=0)
        radius = np.sqrt(v_th2) / 1e3
        expected = (radius - 250.0) / (2 * radius)
        np.testing.assert_allclose(result.attrs["coverage"][:, 1], expected, atol=0.01)

    def test_vdf_omni_energy_tables(self):
        # Alternating tables: Dataset with the units and attributes of vdf, so
        # that the unit conversions work on it
        vdf = self._vdf(energy01=True)
        result = mms.vdf_omni(vdf)

        self.assertIsInstance(result, xr.Dataset)
        np.testing.assert_array_equal(result.energy.data, vdf.energy.data)
        np.testing.assert_allclose(result.data.data[0], self._expected("mean"))
        self.assertEqual(result.data.attrs["UNITS"], "s^3/cm^6")
        self.assertEqual(result.attrs["species"], "ions")

        dpf = mms.psd2dpf(result)
        self.assertEqual(dpf.data.attrs["UNITS"], "1/(cm^2 s sr keV)")

    def test_vdf_omni_shapes(self):
        vdf = self._vdf()

        # One time step
        result = mms.vdf_omni(vdf.isel(time=[0]))
        self.assertEqual(result.shape, (1, 32))

        # 1-D phi
        vdf["phi"] = xr.DataArray(vdf.phi.data[0], dims=["idx1"])
        np.testing.assert_allclose(mms.vdf_omni(vdf).data[0], self._expected("mean"))

    def test_vdf_omni_nan_channel(self):
        # A channel without data: NaN (mean and sum: no data), without warnings
        vdf = self._vdf()
        vdf.data.data[:, 3] = np.nan

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            mean = mms.vdf_omni(vdf, "mean").data
            total = mms.vdf_omni(vdf, "sum").data

        self.assertTrue(np.all(np.isnan(mean[:, 3])))
        self.assertTrue(np.all(np.isnan(total[:, 3])))

    def test_vdf_omni_invalid_method(self):
        with self.assertRaises(ValueError):
            mms.vdf_omni(self._vdf(), "bazinga")


@ddt
class VdfConvertTestCase(unittest.TestCase):
    def test_vdf_convert_no_units(self):
        # Without UNITS (or None): ValueError, not KeyError; the phase-space
        # density of the HPCA files, "cm^-6 s^3", is s^3/cm^6
        vdf = generate_vdf(64.0, 4, (32, 32, 16), False, "ions", "s^3/cm^6")
        hpca = vdf.copy()
        hpca["data"] = vdf.data.copy()
        hpca.data.attrs["UNITS"] = "cm^-6 s^3"
        np.testing.assert_array_equal(
            mms.vdf_convert(hpca, "s^3/m^6").data.data,
            mms.vdf_convert(vdf, "s^3/m^6").data.data,
        )

        vdf.data.attrs["UNITS"] = None

        with self.assertRaisesRegex(ValueError, "no UNITS"):
            mms.vdf_convert(vdf, "s^3/m^6")

        del vdf.data.attrs["UNITS"]

        with self.assertRaisesRegex(ValueError, "no UNITS"):
            mms.vdf_convert(vdf, "s^3/m^6")

    def test_vdf_convert_round_trips(self):
        vdf = generate_vdf(64.0, 4, (32, 32, 16), False, "ions", "s^3/cm^6")
        vdf = vdf.assign(energy=(vdf.energy + 1.0) * 10.0)
        units = [
            "s^3/m^6",
            "s^3/km^6",
            "keV/(cm^2 s sr keV)",
            "eV/(cm^2 s sr eV)",
            "1/(cm^2 s sr keV)",
            "1/(cm^2 s sr eV)",
        ]

        for unit in units:
            result = mms.vdf_convert(vdf, unit)
            self.assertEqual(result.data.attrs["UNITS"], unit)
            back = mms.vdf_convert(result, "s^3/cm^6")
            np.testing.assert_allclose(back.data.data, vdf.data.data, rtol=1e-12)

        # The existing converters, and the per eV flux is 1e-3 the per keV one
        np.testing.assert_allclose(
            mms.vdf_convert(vdf, "keV/(cm^2 s sr keV)").data.data,
            mms.psd2def(vdf).data.data,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            mms.vdf_convert(vdf, "1/(cm^2 s sr eV)").data.data,
            1e-3 * mms.psd2dpf(vdf).data.data,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            mms.vdf_convert(vdf, "s^3/km^6").data.data, 1e30 * vdf.data.data
        )

        # Same units: a copy
        result = mms.vdf_convert(vdf, "S^3/CM^6")
        np.testing.assert_array_equal(result.data.data, vdf.data.data)
        self.assertIsNot(result.data.data, vdf.data.data)

    def test_vdf_convert_species_masses(self):
        # The fluxes of the same phase-space density scale as 1 / m^2: oxygen
        # (EIS) and the HPCA species, the 16O and 4He ions from their atomic
        # masses
        vdf = generate_vdf(64.0, 4, (32, 32, 16), False, "ions", "s^3/cm^6")
        vdf = vdf.assign(energy=(vdf.energy + 1.0) * 10.0)
        flux_p = mms.vdf_convert(vdf, "1/(cm^2 s sr eV)").data.data
        m_e = constants.electron_mass
        u_m = constants.atomic_mass
        m_o = 15.99491461957 * u_m
        m_he = 4.00260325413 * u_m
        alpha = constants.physical_constants["alpha particle mass"][0]
        masses = {
            "hydrogen+": constants.proton_mass,
            "oxygen": m_o - m_e,
            "oxygen+": m_o - m_e,
            "oxygen++": m_o - 2 * m_e,
            "helium+": m_he - m_e,
            "helium++": alpha,
        }

        for species, mass in masses.items():
            vdf.attrs["species"] = species
            flux = mms.vdf_convert(vdf, "1/(cm^2 s sr eV)").data.data
            np.testing.assert_allclose(
                flux, flux_p * (constants.proton_mass / mass) ** 2, rtol=1e-12
            )

        # He2+ from the atomic mass, as the alpha particle mass
        self.assertAlmostEqual((m_he - 2 * m_e) / alpha, 1.0, places=7)

    def test_vdf_convert_feeps_species(self):
        # The species of the FEEPS data, "i" and "e"
        vdf = generate_vdf(64.0, 4, (32, 32, 16), False, "ions", "s^3/cm^6")
        vdf = vdf.assign(energy=(vdf.energy + 1.0) * 10.0)

        for species, same in [("i", "ions"), ("e", "electrons")]:
            vdf.attrs["species"] = same
            expected = mms.vdf_convert(vdf, "1/(cm^2 s sr eV)").data.data
            vdf.attrs["species"] = species
            result = mms.vdf_convert(vdf, "1/(cm^2 s sr eV)").data.data
            np.testing.assert_array_equal(result, expected)

    def test_vdf_convert_def_alias(self):
        # "1/(cm^2 s sr)", the energy flux name of def2psd, in vdf_convert
        # too, as the same quantity
        vdf = generate_vdf(64.0, 4, (32, 32, 16), False, "ions", "s^3/cm^6")
        vdf = vdf.assign(energy=(vdf.energy + 1.0) * 10.0)
        flux = mms.vdf_convert(vdf, "keV/(cm^2 s sr keV)")
        alias = flux.copy()
        alias.data.attrs["UNITS"] = "1/(cm^2 s sr)"

        np.testing.assert_array_equal(
            mms.vdf_convert(alias, "s^3/cm^6").data.data,
            mms.vdf_convert(flux, "s^3/cm^6").data.data,
        )
        np.testing.assert_array_equal(
            mms.def2psd(alias).data.data, mms.def2psd(flux).data.data
        )

    def test_vdf_convert_relativistic(self):
        # Electrons at 100 keV: the convention is that of the attribute
        vdf = generate_vdf(64.0, 4, (32, 32, 16), False, "electrons")
        vdf.data.attrs["UNITS"] = "1/(cm^2 s sr keV)"
        vdf = vdf.assign(energy=(vdf.energy + 1.0) * 1e4)
        vdf.attrs["relativistic"] = True

        psd = mms.vdf_convert(vdf, "s^3/m^6")
        expected = mms.dpf2psd(vdf)
        np.testing.assert_allclose(psd.data.data, expected.data.data, rtol=1e-12)
        classical = vdf.copy()
        classical.attrs = {**vdf.attrs, "relativistic": False}
        gamma = 1 + vdf.energy.data / 510998.95
        np.testing.assert_allclose(
            mms.vdf_convert(classical, "s^3/m^6").data.data
            * (2 * gamma**5 / (gamma + 1))[..., None, None],
            psd.data.data,
            rtol=1e-6,
        )

        with self.assertRaises(TypeError):
            mms.vdf_convert(vdf, "s^3/m^6", relativistic=False)

        # Energy fluxes: J = DEF / E, so the same factor
        def_e = mms.vdf_convert(vdf, "keV/(cm^2 s sr keV)")
        np.testing.assert_allclose(
            mms.vdf_convert(def_e, "s^3/m^6").data.data, psd.data.data, rtol=1e-12
        )
        back = mms.vdf_convert(psd, "keV/(cm^2 s sr keV)")
        np.testing.assert_allclose(back.data.data, def_e.data.data, rtol=1e-12)

    def test_vdf_convert_input(self):
        vdf = generate_vdf(64.0, 4, (32, 32, 16), False, "ions", "s^3/cm^6")

        with self.assertRaises(ValueError):
            mms.vdf_convert(vdf, "counts")

        vdf.data.attrs["UNITS"] = "counts"

        with self.assertRaises(ValueError):
            mms.vdf_convert(vdf, "s^3/m^6")


@ddt
class VdfVelocityTestCase(unittest.TestCase):
    @staticmethod
    def _vdf(species):
        vdf = generate_vdf(64.0, 4, (32, 32, 16), False, species, "s^3/cm^6")
        return vdf.assign(energy=(vdf.energy + 1.0) * 100.0)

    def test_vdf_velocity_values(self):
        vdf = self._vdf("ions")
        result = mms.vdf_velocity(vdf)
        self.assertEqual(result.vx.attrs["UNITS"], "km/s")

        # Speed of the energy, along minus the look direction
        speed = np.sqrt(result.vx**2 + result.vy**2 + result.vz**2).data
        expected = _rel_speed(vdf.energy.data) / 1e3
        np.testing.assert_allclose(
            speed, np.broadcast_to(expected[..., None, None], speed.shape)
        )
        phi = np.deg2rad(vdf.phi.data[1, 7])
        theta = np.deg2rad(vdf.theta.data[3])
        look = np.array(
            [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
        )
        v_bin = [result[name].data[1, 5, 7, 3] for name in ["vx", "vy", "vz"]]
        np.testing.assert_allclose(v_bin, -expected[1, 5] * look)

        # Rotation: rows are the new unit vectors
        rotation = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        rotated = mms.vdf_velocity(vdf, rotation=rotation)
        np.testing.assert_allclose(rotated.vx.data, result.vz.data)
        np.testing.assert_allclose(rotated.vy.data, result.vx.data)
        rotated = mms.vdf_velocity(vdf, rotation=np.tile(rotation, (4, 1, 1)))
        np.testing.assert_allclose(rotated.vz.data, result.vy.data)

        with self.assertRaises(ValueError):
            mms.vdf_velocity(vdf, rotation=np.eye(2))

    def test_vdf_velocity_xyz_frame(self):
        # A time series of pyrf.xyz_frame (columns), resampled to the times
        # of vdf, as the matrices of its rows
        vdf = self._vdf("ions")
        rotation = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        xyz = pyrf.xyz_frame(
            pyrf.ts_vec_xyz(vdf.time.data[[0, -1]], np.tile([0.0, 0.0, 1.0], (2, 1))),
            [1.0, 0.0, 0.0],
        )
        expected = mms.vdf_velocity(vdf, rotation=rotation)
        result = mms.vdf_velocity(vdf, rotation=xyz)

        for name in ["vx", "vy", "vz"]:
            np.testing.assert_allclose(result[name].data, expected[name].data)

    def test_vdf_velocity_sc_pot(self):
        # Ions gain and electrons lose e V, as irfu-matlab PDist.v
        for species, sign in [("ions", 1.0), ("electrons", -1.0)]:
            vdf = self._vdf(species)

            if species == "ions":
                mass = constants.m_p
            else:
                mass = constants.m_e

            sc_pot = pyrf.ts_scalar(vdf.time.data, np.full(4, 150.0))
            speed = mms.vdf_velocity(vdf, sc_pot=sc_pot).vx.data
            speed = np.abs(speed[:, :, 0, 8]) / np.sin(np.deg2rad(vdf.theta.data[8]))
            speed /= np.abs(np.cos(np.deg2rad(vdf.phi.data[:, :1])))
            energy = np.clip(vdf.energy.data + sign * 150.0, 0.0, None)
            np.testing.assert_allclose(speed, _rel_speed(energy, mass) / 1e3, rtol=1e-6)
            for other in [150.0, np.full(4, 150.0)]:
                np.testing.assert_array_equal(
                    mms.vdf_velocity(vdf, sc_pot=other).vx.data,
                    mms.vdf_velocity(vdf, sc_pot=sc_pot).vx.data,
                )

        with self.assertRaises(ValueError):
            mms.vdf_velocity(vdf, sc_pot=np.ones(3))

    def test_vdf_velocity_sc_pot_charge(self):
        # Ions of charge q gain q V, as in psd_moments
        vdf = self._vdf("ions").assign_attrs(species="helium++", charge=2)
        alpha = constants.physical_constants["alpha particle mass"][0]
        speed = mms.vdf_velocity(vdf, sc_pot=150.0).vx.data
        speed = np.abs(speed[:, :, 0, 8]) / np.sin(np.deg2rad(vdf.theta.data[8]))
        speed /= np.abs(np.cos(np.deg2rad(vdf.phi.data[:, :1])))
        energy = vdf.energy.data + 2 * 150.0
        np.testing.assert_allclose(speed, _rel_speed(energy, alpha) / 1e3, rtol=1e-6)

    def test_vdf_velocity_relativistic(self):
        # Always relativistic: 10 keV to 3.2 MeV electrons below c
        vdf = self._vdf("electrons")
        vdf = vdf.assign(energy=vdf.energy * 100.0)
        speed = np.abs(mms.vdf_velocity(vdf).vz.data[:, -1, 0, 0])
        e_max = vdf.energy.data[:, -1]
        classical = np.sqrt(2 * constants.e * e_max / constants.m_e)
        self.assertTrue(np.all(classical > constants.c / 1e3))
        self.assertTrue(np.all(speed < constants.c / 1e3))
        np.testing.assert_allclose(speed, _rel_speed(e_max, constants.m_e) / 1e3)

        with self.assertRaises(TypeError):
            mms.vdf_velocity(vdf, relativistic=True)

        # 10 eV protons: v_rel / v = 1 - 3 eps / 4 (eps = E / m c^2 = 1e-8),
        # without cancellation errors
        vdf = self._vdf("ions")
        vdf = vdf.assign(energy=vdf.energy * 0.0 + 10.0)
        classical = np.sqrt(2 * constants.e * 10.0 / constants.m_p) / 1e3
        ratio = np.abs(mms.vdf_velocity(vdf).vz.data[:, :, 0, 0]) / classical
        eps = 10.0 * constants.e / (constants.m_p * constants.c**2)
        np.testing.assert_allclose(ratio, 1 - 3 * eps / 4, rtol=1e-12)


def _movmean_skymap(n_t=6):
    # Skymap with f = the time index, accumulations of 0.15 s, the
    # compression indicator and quality flags of each distribution
    time = generate_timeline(1 / 0.15, n_t)
    energy = np.tile(np.logspace(1, 3, 4), (n_t, 1))
    data = np.tile(np.arange(float(n_t))[:, None, None, None], (1, 4, 3, 2))
    vdf = pyrf.ts_skymap(
        time,
        data,
        energy,
        np.tile([60.0, 180.0, 300.0], (n_t, 1)),
        np.array([45.0, 135.0]),
        energy0=energy[0],
        energy1=energy[0],
        esteptable=np.zeros(n_t, dtype=np.uint8),
        attrs={"UNITS": "s^3/cm^6"},
    )
    vdf.attrs["delta_time_minus"] = np.full(n_t, 0.075)
    vdf.attrs["delta_time_plus"] = np.full(n_t, 0.075)
    vdf.attrs["compressionloss"] = np.array([0, 0, 1, 0, 0, 0])[:n_t]
    vdf.attrs["errorflags"] = np.array([0, 1, 0, 0, 4, 0], dtype=np.uint32)[:n_t]
    return vdf


class VdfMovmeanTestCase(unittest.TestCase):
    def test_vdf_movmean(self):
        # The mean of each distribution with its neighbours, fewer at the
        # ends, on the times of vdf; the attributes of each window
        vdf = _movmean_skymap()
        out = mms.vdf_movmean(vdf, 3)
        np.testing.assert_array_equal(out.time.data, vdf.time.data)
        np.testing.assert_allclose(out.data.data[:, 0, 0, 0], [0.5, 1, 2, 3, 4, 4.5])
        np.testing.assert_array_equal(out.attrs["compressionloss"], [0, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(out.attrs["errorflags"], [1, 1, 1, 4, 4, 4])
        np.testing.assert_allclose(out.attrs["delta_time_minus"], [0.075] + [0.225] * 5)
        np.testing.assert_allclose(out.attrs["delta_time_plus"], [0.225] * 5 + [0.075])
        self.assertEqual(out.data.attrs["UNITS"], "s^3/cm^6")

        # One distribution: unchanged
        np.testing.assert_allclose(mms.vdf_movmean(vdf, 1).data.data, vdf.data.data)

    def test_vdf_movmean_counts_nan(self):
        # Fewer than 2 counts in the window: 0; NaN bins left out of the mean,
        # a window without data NaN
        vdf = _movmean_skymap()
        counts = vdf.copy(deep=True)
        counts.data.attrs["UNITS"] = "counts"
        counts.data.data[:] = 0.0
        counts.data.data[2, 0] = 1.0
        counts.data.data[2:4, 1] = 1.0
        vdf.data.data[0:2, 2] = np.nan
        vdf.data.data[:, 3, 0, 0] = np.nan

        out = mms.vdf_movmean(vdf, 3, counts=counts).data.data
        np.testing.assert_array_equal(out[2, 0, 0, 0], 0.0)
        np.testing.assert_allclose(out[2, 1, 0, 0], 2.0)
        np.testing.assert_allclose(mms.vdf_movmean(vdf, 3).data.data[1, 2, 0, 0], 2.0)
        self.assertTrue(np.all(np.isnan(out[:, 3, 0, 0])))

    def test_vdf_movmean_errors(self):
        vdf = _movmean_skymap()

        for args, error in [
            ((vdf.data, 3), TypeError),
            ((vdf, 2.0), TypeError),
            ((vdf, 4), ValueError),
            ((vdf, 7), ValueError),
            ((vdf, 3, vdf.data), TypeError),
            ((vdf, 3, vdf.isel(time=slice(0, 5))), ValueError),
        ]:
            with self.subTest(args=args[1:]):
                with self.assertRaises(error):
                    mms.vdf_movmean(*args)

        # Distributions on different energies (alternating tables) in a window
        vdf = generate_vdf(64.0, 6, [32, 32, 16], energy01=True)
        with self.assertRaisesRegex(ValueError, "vdf_einterp"):
            mms.vdf_movmean(vdf, 3)


class VdfRemoveNoiseTestCase(unittest.TestCase):
    def test_vdf_remove_noise(self):
        # f = 1 everywhere; one isolated count (removed), a cluster of counts
        # (kept), and two counts at the first and last azimuths (neighbours
        # through the wrap, kept)
        vdf = _movmean_skymap(n_t=6)
        vdf.data.data[:] = 1.0
        counts = vdf.copy(deep=True)
        counts.data.attrs["UNITS"] = "counts"
        counts.data.data[:] = 0.0
        counts.data.data[0, 0, 1, 0] = 1.0
        counts.data.data[3, 1:3, 1, :] = 1.0
        counts.data.data[5, 3, 0, 1] = 1.0
        counts.data.data[5, 3, 2, 1] = 1.0

        out = mms.vdf_remove_noise(vdf, counts, [3, 3, 3, 3], 2).data.data
        self.assertEqual(out[0, 0, 1, 0], 0.0)
        np.testing.assert_array_equal(out[3, 1:3, 1, :], 1.0)
        self.assertEqual(out[5, 3, 0, 1], 1.0)
        self.assertEqual(out[5, 0, 0, 0], 0.0)
        np.testing.assert_array_equal(vdf.data.data, 1.0)

        # Without the wrap (a neighbourhood of one azimuth): removed
        out = mms.vdf_remove_noise(vdf, counts, [3, 3, 1, 3], 2).data.data
        self.assertEqual(out[5, 3, 0, 1], 0.0)

    def test_vdf_remove_noise_nan(self):
        # NaN data stay NaN; NaN counts count as 0
        vdf = _movmean_skymap(n_t=6)
        vdf.data.data[:] = 1.0
        vdf.data.data[2, 0, 0, 0] = np.nan
        counts = vdf.copy(deep=True)
        counts.data.attrs["UNITS"] = "counts"
        counts.data.data[:] = np.nan
        out = mms.vdf_remove_noise(vdf, counts, [1, 1, 1, 1], 0.5).data.data
        self.assertTrue(np.isnan(out[2, 0, 0, 0]))
        self.assertEqual(np.nansum(out), 0.0)

    def test_vdf_remove_noise_errors(self):
        vdf = _movmean_skymap(n_t=6)
        n_vdf = vdf.copy()
        n_vdf["data"] = vdf.data.copy()
        n_vdf.data.attrs["UNITS"] = "counts"

        with self.assertRaises(TypeError):
            mms.vdf_remove_noise(vdf.data, n_vdf, [1, 1, 1, 1], 1)

        for inp, counts, n_pts in [
            (_spectr_pad(), _spectr_pad(), [1, 1, 1, 1]),
            (vdf, n_vdf.isel(time=slice(0, 5)), [1, 1, 1, 1]),
            (vdf, n_vdf, [1, 2, 1, 1]),
            (vdf, n_vdf, [1, 1, 1]),
            (vdf, n_vdf, [1.0, 1.0, 1.0, 1.0]),
        ]:
            with self.subTest(n_pts=n_pts):
                with self.assertRaises(ValueError):
                    mms.vdf_remove_noise(inp, counts, n_pts, 1)


def _hires_inputs(n_t=2, dt=0.15):
    # Isotropic 1 keV proton Maxwellian on an FPI-like grid, with the half
    # widths of the accumulations, and offsets putting the azimuth j in the
    # quarter j mod 4 (each quarter a quarter of the solid angle)
    energy = np.logspace(1, np.log10(3e4), 32)
    speed = np.sqrt(2 * energy * constants.e / constants.m_p)
    k_t = 1e3 * constants.e
    f_s = (constants.m_p / (2 * np.pi * k_t)) ** 1.5 * 1e6 * 1e-12
    f_s = f_s * np.exp(-constants.m_p * speed**2 / (2 * k_t))
    data = np.tile(f_s[None, :, None, None], (n_t, 1, 32, 16))
    mid = np.sqrt(energy[:-1] * energy[1:])
    edges = np.hstack([energy[0] ** 2 / mid[0], mid, energy[-1] ** 2 / mid[-1]])
    time = generate_timeline(1 / dt, n_t)

    def skymap(values):
        return pyrf.ts_skymap(
            time,
            values,
            np.tile(energy, (n_t, 1)),
            np.tile(5.625 + 11.25 * np.arange(32), (n_t, 1)),
            5.625 + 11.25 * np.arange(16),
            energy0=energy,
            energy1=energy,
            esteptable=np.zeros(n_t, dtype=np.uint8),
            attrs={"UNITS": "s^3/cm^6"},
            glob_attrs={"species": "ions"},
        )

    vdf = skymap(data)
    vdf.attrs["delta_time_minus"] = np.full(n_t, dt / 2)
    vdf.attrs["delta_time_plus"] = np.full(n_t, dt / 2)
    vdf.attrs["delta_energy_minus"] = np.tile(energy - edges[:-1], (n_t, 1))
    vdf.attrs["delta_energy_plus"] = np.tile(edges[1:] - energy, (n_t, 1))
    vdf.attrs["errorflags"] = np.arange(n_t, dtype=np.uint32)
    quarter = np.arange(32)[None, None, :, None] % 4
    offsets = (quarter + 0.5) * dt / 4 * 1e6 + np.zeros(data.shape)
    return vdf, skymap(offsets)


class VdfHiresTestCase(unittest.TestCase):
    def test_vdf_hires(self):
        # Each bin in the part of its offset, NaN in the others; the parts at
        # the centres of the quarters of the accumulations
        vdf, offsets = _hires_inputs()
        out = mms.vdf_hires(vdf, offsets)
        self.assertTupleEqual(out.data.shape, (8, 32, 32, 16))
        for k in range(4):
            measured = np.isfinite(out.data.data[k, 0, :, 0])
            np.testing.assert_array_equal(measured, np.arange(32) % 4 == k)
        start = vdf.time.data[0] - np.timedelta64(75, "ms")
        expected = start + np.array([18750000, 56250000, 93750000, 131250000])
        np.testing.assert_array_equal(out.time.data[:4], expected)
        np.testing.assert_allclose(out.attrs["delta_time_minus"], 0.01875)
        np.testing.assert_array_equal(out.attrs["errorflags"], [0] * 4 + [1] * 4)
        self.assertEqual(out.attrs["n_parts"], 4)
        self.assertEqual(out.data.attrs["UNITS"], "s^3/cm^6")

        # Two parts: azimuths 0, 1 (mod 4) in the first, 2, 3 in the second
        out = mms.vdf_hires(vdf, offsets, 2)
        measured = np.isfinite(out.data.data[1, 0, :, 0])
        np.testing.assert_array_equal(measured, np.arange(32) % 4 >= 2)

    def test_hires_moments(self):
        # Isotropic distribution, each part a quarter of the solid angle: the
        # density of each part is that of the whole distribution
        vdf, offsets = _hires_inputs()
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(2))
        n_whole = mms.psd_moments(vdf, sc_pot, energy_range=[1.0, 4e4])[0].data
        hires = mms.vdf_hires(vdf, offsets)
        sc_pot = pyrf.ts_scalar(hires.time.data, np.zeros(8))
        n_parts = mms.hires_moments(hires, sc_pot)[0].data
        np.testing.assert_allclose(n_parts, n_whole[0], rtol=1e-10)

        with self.assertRaises(ValueError):
            mms.hires_moments(vdf, sc_pot)

    def test_vdf_hires_errors(self):
        vdf, offsets = _hires_inputs()

        with self.assertRaises(TypeError):
            mms.vdf_hires(vdf.data, offsets)

        no_dt = vdf.copy()
        no_dt.attrs = {k: v for k, v in vdf.attrs.items() if "time" not in k}
        late = offsets.copy(deep=True)
        late.data.data[0, 0, 0, 0] = 2e5

        for args in [
            (_spectr_pad(), _spectr_pad(), 4),
            (vdf, offsets, 3),
            (no_dt, offsets, 4),
            (vdf, late, 4),
        ]:
            with self.subTest(n_parts=args[2]):
                with self.assertRaises(ValueError):
                    mms.vdf_hires(*args)


def _einterp_skymap(values):
    # Skymap of two times with alternating tables (the second between the
    # channels of the first), f = values(energy) in every angular bin
    e_0 = np.logspace(1, 4, 32)
    e_1 = e_0 * np.sqrt(e_0[1] / e_0[0])
    energy = np.vstack([e_0, e_1])
    data = np.tile(values(energy)[:, :, None, None], (1, 1, 4, 2))
    return pyrf.ts_skymap(
        generate_timeline(1.0, 2),
        data,
        energy,
        np.tile(45.0 + 90.0 * np.arange(4), (2, 1)),
        np.array([45.0, 135.0]),
        energy0=e_0,
        energy1=e_1,
        esteptable=np.array([0, 1], dtype=np.uint8),
        attrs={"UNITS": "s^3/cm^6"},
    )


class VdfEinterpTestCase(unittest.TestCase):
    def test_vdf_einterp(self):
        # f linear in energy: the linear interpolation is exact on the union of
        # the tables; the channels outside the table of a time are NaN
        vdf = _einterp_skymap(lambda e: 1e3 - 0.01 * e)
        out = mms.vdf_einterp(vdf, "linear")
        energy = np.sort(np.hstack(vdf.energy.data))
        np.testing.assert_allclose(out.energy.data, np.tile(energy, (2, 1)))
        np.testing.assert_allclose(
            out.data.data[0, :-1, 0, 0], 1e3 - 0.01 * energy[:-1]
        )
        self.assertTrue(np.all(np.isnan(out.data.data[0, -1])))
        self.assertTrue(np.all(np.isnan(out.data.data[1, 0])))
        np.testing.assert_array_equal(out.attrs["esteptable"], [0, 0])
        np.testing.assert_allclose(out.attrs["energy1"], energy)

        # Widths to the geometric means with the neighbouring energies
        lower = energy - out.attrs["delta_energy_minus"][0]
        upper = energy + out.attrs["delta_energy_plus"][0]
        np.testing.assert_allclose(lower[1:], np.sqrt(energy[:-1] * energy[1:]))
        np.testing.assert_allclose(upper[:-1], lower[1:])
        self.assertEqual(out.data.attrs["UNITS"], "s^3/cm^6")

        # pchip: shape preserving on a decreasing exponential, between the
        # neighbouring values
        vdf = _einterp_skymap(lambda e: np.exp(-e / 2e3))
        out = mms.vdf_einterp(vdf).data.data[0, 1:-1:2, 0, 0]
        f_0 = vdf.data.data[0, :, 0, 0]
        self.assertTrue(np.all((out <= f_0[:-1]) & (out >= f_0[1:])))
        np.testing.assert_allclose(
            out[:20], np.exp(-vdf.energy.data[1, :20] / 2e3), rtol=1e-4
        )

    def test_vdf_einterp_nan_negative(self):
        # A NaN bin through its energies with data; a bin with one energy with
        # data NaN; negative values set to 0
        vdf = _einterp_skymap(lambda e: 1e3 - 0.01 * e)
        vdf.data.data[0, 5, 1, 0] = np.nan
        vdf.data.data[0, 1:, 2, 0] = np.nan
        vdf.data.data[1, :, 3, 1] = -1.0
        out = mms.vdf_einterp(vdf, "linear").data.data
        np.testing.assert_allclose(out[0, 10, 1, 0], out[0, 10, 0, 0])
        self.assertTrue(np.all(np.isnan(out[0, :, 2, 0])))
        np.testing.assert_array_equal(out[1, 1:, 3, 1], 0.0)

    def test_vdf_einterp_errors(self):
        vdf = _einterp_skymap(lambda e: 1.0 + 0 * e)

        with self.assertRaises(TypeError):
            mms.vdf_einterp(vdf.data)

        pad = _spectr_pad()
        bad = vdf.copy(deep=True)
        bad["energy"] = bad.energy * 0.0

        for inp, method in [(pad, "pchip"), (vdf, "cubic"), (bad, "pchip")]:
            with self.subTest(method=method):
                with self.assertRaises(ValueError):
                    mms.vdf_einterp(inp, method)


def _spectr_pad(n_t=3, n_pitch=12, alternating=False):
    # Pitch-angle distribution (time, energy, pitch angle) with f = energy
    # index + pitch-angle index / 100
    time = generate_timeline(1.0, n_t)
    energy = np.tile(np.logspace(1, 4, 32), (n_t, 1))
    if alternating:
        energy[1::2] *= 1.1
    pitch = (0.5 + np.arange(n_pitch)) * 180.0 / n_pitch
    data = np.arange(32.0)[None, :, None] + np.arange(n_pitch)[None, None, :] / 100
    data = np.tile(data, (n_t, 1, 1))
    return xr.Dataset(
        {
            "data": (["time", "idx0", "idx1"], data, {"UNITS": "s^3/cm^6"}),
            "energy": (["time", "idx0"], energy, {"UNITS": "eV"}),
            "theta": (["time", "idx1"], np.tile(pitch, (n_t, 1)), {"UNITS": "deg"}),
            "time": time,
            "idx0": np.arange(32),
            "idx1": np.arange(n_pitch),
        },
        attrs={"species": "electrons"},
    )


class VdfSpectrTestCase(unittest.TestCase):
    def test_vdf_spectr_pad(self):
        # Pitch-angle spectrogram: the mean over the energies (or those of
        # indices); energy spectrogram: the mean over the pitch angles
        pad = _spectr_pad()
        spec = mms.vdf_spectr(pad)
        self.assertTupleEqual(spec.dims, ("time", "theta"))
        np.testing.assert_allclose(spec.data[0], 15.5 + np.arange(12) / 100)
        np.testing.assert_allclose(spec.theta.data, 7.5 + 15.0 * np.arange(12))
        self.assertEqual(spec.theta.attrs["UNITS"], "deg")
        self.assertEqual(spec.attrs["UNITS"], "s^3/cm^6")

        spec = mms.vdf_spectr(pad, "pitchangle", indices=[2, 4])
        np.testing.assert_allclose(spec.data[0], 3.0 + np.arange(12) / 100)

        spec = mms.vdf_spectr(pad, "energy", indices=[0, 11])
        np.testing.assert_allclose(spec.data[1], np.arange(32.0) + 0.055)
        self.assertTupleEqual(spec.dims, ("time", "energy"))
        self.assertEqual(spec.energy.attrs["UNITS"], "eV")

        # One pitch angle: the energy spectrogram by default; alternating
        # tables: a Dataset with the energies of each time
        spec = mms.vdf_spectr(_spectr_pad(n_pitch=1))
        self.assertTupleEqual(spec.dims, ("time", "energy"))
        spec = mms.vdf_spectr(_spectr_pad(alternating=True), "energy")
        self.assertIsInstance(spec, xr.Dataset)
        np.testing.assert_allclose(spec.energy.data[1], 1.1 * spec.energy.data[0])

    def test_vdf_spectr_skymap(self):
        # Energy spectrogram: vdf_omni; azimuthal: the mean over the polar
        # angles, then the energies (a Dataset when the azimuths change)
        vdf = _gyro_skymap(lambda p, t: p + 0 * t, n_t=2)
        xr.testing.assert_identical(mms.vdf_spectr(vdf), mms.vdf_omni(vdf))
        spec = mms.vdf_spectr(vdf, "azimuthal")
        self.assertTupleEqual(spec.dims, ("time", "phi"))
        np.testing.assert_allclose(spec.data[0], vdf.phi.data[0])

        vdf["phi"] = vdf.phi + np.array([[0.0], [2.8]])
        self.assertIsInstance(mms.vdf_spectr(vdf, "azimuthal"), xr.Dataset)

    def test_vdf_spectr_nan(self):
        # NaN bins left out; a time without data is NaN
        pad = _spectr_pad()
        pad.data.data[0, 0, :] = np.nan
        pad.data.data[2] = np.nan
        spec = mms.vdf_spectr(pad)
        np.testing.assert_allclose(spec.data[0], 16.0 + np.arange(12) / 100)
        self.assertTrue(np.all(np.isnan(spec.data[2])))

    def test_vdf_spectr_errors(self):
        pad = _spectr_pad()
        vdf = _gyro_skymap(n_t=2)

        with self.assertRaises(TypeError):
            mms.vdf_spectr(pad.data)

        for inp, kwargs in [
            (pad, {"kind": "azimuthal"}),
            (vdf, {"kind": "pitchangle"}),
            (vdf, {"kind": "energy", "indices": [0]}),
        ]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    mms.vdf_spectr(inp, **kwargs)


@ddt
class VdfSolidAngleTestCase(unittest.TestCase):
    def test_vdf_solid_angle_skymap(self):
        vdf = generate_vdf(64.0, 4, (32, 32, 16), False, "ions", "s^3/cm^6")
        vdf = vdf.assign(phi=vdf.phi * 0.0 + 5.625 + 11.25 * np.arange(32))
        vdf = vdf.assign(theta=vdf.theta * 0.0 + 5.625 + 11.25 * np.arange(16))
        result = mms.vdf_solid_angle(vdf)
        self.assertEqual(result.data.attrs["UNITS"], "sr")
        self.assertEqual(result.data.shape, vdf.data.shape)
        np.testing.assert_allclose(result.data.data.sum(axis=(2, 3)), 4 * np.pi)

        # Angular widths of the attributes (FEEPS: 4 rings of 8 bins)
        theta = np.array([5.0, 65.0, 115.0, 175.0])
        edges = np.array([0.0, 35.0, 90.0, 145.0, 180.0])
        vdf = vdf.isel(idx1=np.arange(8), idx2=np.arange(4))
        vdf = vdf.assign(phi=vdf.phi * 0.0 + 22.5 + 45.0 * np.arange(8))
        vdf = vdf.assign(theta=(["idx2"], theta))
        vdf.attrs["delta_phi_minus"] = vdf.attrs["delta_phi_plus"] = np.full(
            (4, 8), 22.5
        )
        vdf.attrs["delta_theta_minus"] = theta - edges[:-1]
        vdf.attrs["delta_theta_plus"] = edges[1:] - theta
        result = mms.vdf_solid_angle(vdf).data.data
        np.testing.assert_allclose(result.sum(axis=(2, 3)), 4 * np.pi)
        expected = np.pi / 4 * (np.cos(np.deg2rad(35.0)) - np.cos(np.pi / 2))
        np.testing.assert_allclose(result[:, :, :, 1], expected)

    def test_vdf_solid_angle_pad(self):
        pad = _pad_case(np.ones((3, 2, 12)))
        result = mms.vdf_solid_angle(pad).data.data
        np.testing.assert_allclose(result.sum(axis=2), 4 * np.pi)
        np.testing.assert_allclose(
            result[0, 0, 0], 2 * np.pi * (1 - np.cos(np.deg2rad(15.0)))
        )

        with self.assertRaises(ValueError):
            mms.vdf_solid_angle(pad.isel(idx1=0))


@ddt
class VdfD3vTestCase(unittest.TestCase):
    def test_vdf_d3v_sphere(self):
        # The bins of the sphere: 4 pi / 3 (v_2^3 - v_1^3) per energy channel
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, [0.0] * 3)
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        lower = vdf.energy.data - vdf.attrs["delta_energy_minus"]
        upper = vdf.energy.data + vdf.attrs["delta_energy_plus"]
        v_1, v_2 = (_rel_speed(e) for e in [lower, upper])
        expected = 4 * np.pi / 3 * (v_2**3 - v_1**3)

        result = mms.vdf_d3v(vdf)
        self.assertEqual(result.data.attrs["UNITS"], "cm^3/s^3")
        np.testing.assert_allclose(
            result.data.data.sum(axis=(2, 3)), 1e6 * expected, rtol=1e-12
        )

        for units, unit_volume, factor in [
            ("s^3/km^6", "km^3/s^3", 1e-9),
            ("cm^-6 s^3", "cm^3/s^3", 1e6),
            ("s^3/m^6", "m^3/s^3", 1.0),
            ("1/(cm^2 s sr keV)", "m^3/s^3", 1.0),
        ]:
            vdf.data.attrs["UNITS"] = units
            result = mms.vdf_d3v(vdf)
            self.assertEqual(result.data.attrs["UNITS"], unit_volume)
            np.testing.assert_allclose(
                result.data.data.sum(axis=(2, 3)), factor * expected, rtol=1e-12
            )

        # Without the energy widths: midpoints between the channels
        del vdf.attrs["delta_energy_minus"], vdf.attrs["delta_energy_plus"]
        energy = vdf.energy.data[0]
        result = mms.vdf_d3v(vdf).data.data[0, 5].sum()
        e_1 = (energy[4] + energy[5]) / 2
        e_2 = (energy[5] + energy[6]) / 2
        v_1, v_2 = (_rel_speed(e) for e in [e_1, e_2])
        np.testing.assert_allclose(result, 4 * np.pi / 3 * (v_2**3 - v_1**3))

    def test_vdf_d3v_sc_pot_pad(self):
        # Ions gain e V (irfu-matlab PDist.d3v subtracts V for all species)
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, [0.0] * 3)
        vdf.data.attrs["UNITS"] = "s^3/m^6"
        result = mms.vdf_d3v(vdf, sc_pot=20.0).data.data[0, 3].sum()
        lower = vdf.energy.data[0, 3] - vdf.attrs["delta_energy_minus"][0, 3] + 20.0
        upper = vdf.energy.data[0, 3] + vdf.attrs["delta_energy_plus"][0, 3] + 20.0
        v_1, v_2 = (_rel_speed(e) for e in [lower, upper])
        np.testing.assert_allclose(result, 4 * np.pi / 3 * (v_2**3 - v_1**3))

        pad = _pad_case(np.ones((3, 2, 12)))
        result = mms.vdf_d3v(pad)
        self.assertEqual(result.data.attrs["UNITS"], "cm^3/s^3")
        v_1, v_2 = (_rel_speed(f * pad.energy.data) for f in [0.75, 1.25])
        np.testing.assert_allclose(
            result.data.data.sum(axis=2), 1e6 * 4 * np.pi / 3 * (v_2**3 - v_1**3)
        )


@ddt
class VdfPartialDensityTestCase(unittest.TestCase):
    def test_vdf_partial_density_moments(self):
        # Sums are the density and particle flux of a drifting Maxwellian
        v_kms = [200.0, 150.0, -250.0]
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, v_kms)
        vdf.data.attrs["UNITS"] = "s^3/cm^6"

        d_n = mms.vdf_partial_density(vdf)
        self.assertEqual(d_n.data.attrs["UNITS"], "cm^-3")
        n_i = d_n.data.data.sum(axis=(1, 2, 3))
        np.testing.assert_allclose(n_i, 1.0, rtol=0.01)

        # Equal to f d3v, with the relativistic f (classical skymap)
        d3v = mms.vdf_d3v(vdf).data.data
        f_rel = vdf.data.data * _rel_factor(vdf.energy.data)[..., None, None]
        np.testing.assert_allclose(d_n.data.data, f_rel * d3v, rtol=1e-12)

        for i, comp in enumerate("xyz"):
            d_j = mms.vdf_partial_density(vdf, comp)
            self.assertEqual(d_j.data.attrs["UNITS"], "1/(cm^2 s)")
            j_i = d_j.data.data.sum(axis=(1, 2, 3))
            np.testing.assert_allclose(j_i / n_i, v_kms[i] * 1e5, rtol=0.01)

        # Any units: the same density from the differential particle flux
        dpf = mms.vdf_convert(vdf, "1/(cm^2 s sr keV)")
        np.testing.assert_allclose(
            mms.vdf_partial_density(dpf).data.data, d_n.data.data, rtol=1e-12
        )

    def test_vdf_partial_density_flux_bins(self):
        # The particle flux of a bin is the integral of f v^3 dv over its
        # channel (as vdf_flux) along the direction of the bin, also with a
        # spacecraft potential
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, [200.0, 0, 0])
        vdf.data.attrs["UNITS"] = "s^3/cm^6"

        for sc_pot in [None, 20.0]:
            flux = mms.vdf_flux(vdf, sc_pot, per_sr=False).data.data
            v_xyz = mms.vdf_velocity(vdf, sc_pot)
            speed = np.sqrt(sum(v_xyz[f"v{c}"].data ** 2 for c in "xyz"))

            for comp in "xyz":
                d_j = mms.vdf_partial_density(vdf, comp, sc_pot).data.data
                expected = flux * v_xyz[f"v{comp}"].data / speed
                _assert_close_to_scale(d_j, expected, 1e-12)

    def test_vdf_partial_density_charge(self):
        # With a spacecraft potential, the sums are the psd_moments density for
        # the ions of charge 2 too (energies corrected by 2 V)
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, [200.0, 0, 0])
        vdf.data.attrs["UNITS"] = "s^3/cm^6"

        for species, charge in [("ions", 1), ("helium++", 2)]:
            ions = vdf.assign_attrs(species=species, charge=charge)
            sc_pot = pyrf.ts_scalar(ions.time.data, np.full(len(ions.time), 20.0))
            n_moments = mms.psd_moments(ions, sc_pot)[0].data
            d_n = mms.vdf_partial_density(ions, sc_pot=sc_pot)
            n_sum = d_n.data.data.sum(axis=(1, 2, 3))
            np.testing.assert_allclose(n_sum, n_moments, rtol=0.005)

    def test_vdf_partial_density_input(self):
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, [0.0] * 3)
        vdf.data.attrs["UNITS"] = "s^3/cm^6"

        with self.assertRaises(ValueError):
            mms.vdf_partial_density(vdf, "w")

        pad = _pad_case(np.ones((3, 2, 12)))
        n_pad = mms.vdf_partial_density(pad).data.data
        f_rel = pad.data.data * _rel_factor(pad.energy.data)[..., None]
        np.testing.assert_allclose(
            n_pad, f_rel * mms.vdf_d3v(pad).data.data, rtol=1e-12
        )

        with self.assertRaises(ValueError):
            mms.vdf_partial_density(pad, "x")


@ddt
class VdfFluxTestCase(unittest.TestCase):
    def test_vdf_flux_maxwellian(self):
        # Isotropic Maxwellian: the flux per steradian summed over the energies
        # is n v_th / (2 pi^1.5)
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, [0.0] * 3)
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        result = mms.vdf_flux(vdf)
        self.assertEqual(result.data.attrs["UNITS"], "1/(cm^2 s sr)")

        v_th = np.sqrt(2 * constants.e * 1000.0 / constants.m_p) * 1e2  # cm/s
        np.testing.assert_allclose(
            result.data.data.sum(axis=1), v_th / (2 * np.pi**1.5), rtol=0.02
        )

        # Through the solid angle of the bins
        total = mms.vdf_flux(vdf, per_sr=False)
        self.assertEqual(total.data.attrs["UNITS"], "1/(cm^2 s)")
        np.testing.assert_allclose(
            total.data.data,
            result.data.data * mms.vdf_solid_angle(vdf).data.data,
            rtol=1e-12,
        )

    def test_vdf_flux_pad(self):
        # (v_2^4 - v_1^4) / 4 f, the ion mass (irfu-matlab uses m_e), the
        # relativistic speeds and f
        pad = _pad_case(np.ones((3, 2, 12)))
        v_1, v_2 = (_rel_speed(f * pad.energy.data) for f in [0.75, 1.25])
        expected = 1e12 * (v_2**4 - v_1**4) / 4 / 1e4
        expected = expected * _rel_factor(pad.energy.data)
        np.testing.assert_allclose(
            mms.vdf_flux(pad).data.data[..., 4], expected, rtol=1e-12
        )


@ddt
class VdfMaskTestCase(unittest.TestCase):
    @staticmethod
    def _vdf():
        # Alternating energy tables
        vdf = generate_vdf(64.0, 4, (32, 32, 16), False, "ions", "s^3/cm^6")
        energy = np.tile(10.0 * 1.3 ** np.arange(32), (4, 1))
        energy[1::2] *= 1.1
        return vdf.assign(energy=(["time", "idx0"], energy))

    def test_vdf_mask_limits(self):
        vdf = self._vdf()
        energy = vdf.energy.data

        # Energies of each time
        result = mms.vdf_mask(vdf, below=13.5)
        masked = np.all(np.isnan(result.data.data), axis=(2, 3))
        np.testing.assert_array_equal(masked, energy < 13.5)
        self.assertTrue(masked[0, 1] and not masked[1, 1])
        self.assertFalse(np.any(np.isnan(vdf.data.data)))

        limits = pyrf.ts_scalar(vdf.time.data, np.array([20.0, 30.0, 40.0, 50.0]))
        result = mms.vdf_mask(vdf, below=limits, above=1000.0)
        masked = np.all(np.isnan(result.data.data), axis=(2, 3))
        expected = (energy < limits.data[:, None]) | (energy > 1000.0)
        np.testing.assert_array_equal(masked, expected)
        np.testing.assert_array_equal(
            np.any(np.isnan(result.data.data), axis=(2, 3)), expected
        )

        # Limits on other times are resampled
        shifted = pyrf.ts_scalar(
            vdf.time.data + np.timedelta64(1, "ms"), np.full(4, 30.0)
        )
        result = mms.vdf_mask(vdf, below=shifted)
        np.testing.assert_array_equal(
            np.all(np.isnan(result.data.data), axis=(2, 3)), energy < 30.0
        )

    def test_vdf_mask_matrix(self):
        vdf = self._vdf()
        mask = np.zeros((4, 32), dtype=int)
        mask[:, [2, 5]] = 1
        mask[3, 20] = 1
        result = mms.vdf_mask(vdf, mask=mask)
        np.testing.assert_array_equal(
            np.all(np.isnan(result.data.data), axis=(2, 3)), mask.astype(bool)
        )

        with self.assertRaises(ValueError):
            mms.vdf_mask(vdf, mask=mask[:, :10])

        with self.assertRaises(ValueError):
            mms.vdf_mask(vdf, below=np.ones(3))

        # Pitch-angle distributions
        pad = _pad_case(np.ones((3, 2, 12)))
        result = mms.vdf_mask(pad, above=150.0).data.data
        self.assertTrue(np.all(np.isnan(result[:, 1])))
        self.assertFalse(np.any(np.isnan(result[:, 0])))


@ddt
class VdfFindLowCountsTestCase(unittest.TestCase):
    def test_movmean(self):
        # MATLAB movmean: centred window, shrinking at the ends
        module = sys.modules["pyrfu.mms.vdf_find_low_counts"]
        inp = np.array([1.0, 2.0, 4.0, 8.0, 16.0])[:, None]
        np.testing.assert_allclose(module._movmean(inp, 1)[:, 0], inp[:, 0])
        np.testing.assert_allclose(
            module._movmean(inp, 3)[:, 0], [1.5, 7 / 3, 14 / 3, 28 / 3, 12.0]
        )
        # Even window: k / 2 back, k / 2 - 1 forward
        np.testing.assert_allclose(
            module._movmean(inp, 4)[:, 0], [1.5, 7 / 3, 15 / 4, 30 / 4, 28 / 3]
        )
        np.testing.assert_allclose(
            module._movmean(inp, [0, 2])[:, 0], [7 / 3, 14 / 3, 28 / 3, 12.0, 16.0]
        )

    def test_vdf_find_low_counts(self):
        counts = generate_vdf(64.0, 3, (4, 2, 2), False, "ions", "counts")
        counts = counts.assign(
            energy=(["time", "idx0"], np.tile([10.0, 20.0, 40.0, 80.0], (3, 1)))
        )
        summed = np.array([[0, 2, 8, 12], [1, 6, 9, 3], [0, 1, 2, 3]], dtype=float)
        counts["data"] = counts.data.copy(
            data=np.broadcast_to(summed[..., None, None] / 4, (3, 4, 2, 2)).copy()
        )

        mat = mms.vdf_find_low_counts(counts, 5, output="mat")
        np.testing.assert_array_equal(mat.data, (summed < 5).astype(int))

        energy = mms.vdf_find_low_counts(counts, 5)
        self.assertEqual(energy.attrs["UNITS"], "eV")
        np.testing.assert_array_equal(energy.data, [40.0, 20.0, np.nan])

        smoothed = mms.vdf_find_low_counts(counts, 5, n_mov_mean=3, output="mat")
        expected = np.array(
            [[0.5, 4, 8.5, 7.5], [1 / 3, 3, 19 / 3, 6], [0.5, 3.5, 5.5, 3]]
        )
        np.testing.assert_array_equal(smoothed.data, (expected < 5).astype(int))

        with self.assertRaises(ValueError):
            mms.vdf_find_low_counts(counts, 5, output="index")


class VdfCountsTestCase(unittest.TestCase):
    @staticmethod
    def _poisson_vdf(n_t=6, seed=0):
        # Distribution of N counts with a one-count level k changing with the
        # bin and the time, and its Poisson error k sqrt(N)
        rng = np.random.default_rng(seed)
        vdf = generate_vdf(64.0, n_t, (8, 4, 3), False, "ions", "s^3/cm^6")
        k = 10.0 ** rng.uniform(-24.0, -22.0, vdf.data.shape)
        n = rng.poisson(1.5, vdf.data.shape).astype(np.float64)
        vdf["data"] = vdf.data.copy(data=k * n)
        vdf_err = vdf.copy(deep=True)
        vdf_err["data"] = vdf.data.copy(data=k * np.sqrt(n))
        return vdf, vdf_err, k, n

    def test_vdf_counts(self):
        vdf, vdf_err, _, n = self._poisson_vdf()
        self.assertTrue(np.any(n == 0.0))
        attrs = dict(vdf.data.attrs)

        # (f / delta f)^2, 0 where f = 0 (delta f = 0 there, as FPI)
        counts = mms.vdf_counts(vdf, vdf_err)
        np.testing.assert_allclose(counts.data.data, n, rtol=1e-12)
        self.assertEqual(counts.data.attrs["UNITS"], "counts")
        np.testing.assert_array_equal(counts.energy.data, vdf.energy.data)
        self.assertEqual(vdf.data.attrs, attrs)

        # NaN where delta f = 0 and f is not, and where f is NaN
        vdf_err.data.data[0, 0, 0, 0] = 0.0
        vdf.data.data[0, 0, 0, 0] = 1e-23
        vdf.data.data[1, 0, 0, 0] = np.nan
        counts = mms.vdf_counts(vdf, vdf_err)
        self.assertTrue(np.isnan(counts.data.data[:2, 0, 0, 0]).all())

    def test_vdf_one_count_and_error(self):
        # f / N = delta f^2 / f where there are counts, NaN elsewhere; the
        # error f / sqrt(N), 0 without counts (as FPI)
        vdf, vdf_err, k, n = self._poisson_vdf()
        counts = mms.vdf_counts(vdf, vdf_err)

        one_count = mms.vdf_one_count(vdf, counts)
        np.testing.assert_allclose(
            one_count.data.data, np.where(n > 0.0, k, np.nan), rtol=1e-12
        )
        self.assertEqual(one_count.data.attrs["UNITS"], "s^3/cm^6")

        f_err = mms.vdf_error(vdf, counts)
        np.testing.assert_allclose(f_err.data.data, vdf_err.data.data, rtol=1e-12)
        self.assertEqual(f_err.data.attrs["UNITS"], "s^3/cm^6")

        vdf.data.data[0, 0, 0, 0] = np.nan
        self.assertTrue(np.isnan(mms.vdf_error(vdf, counts).data.data[0, 0, 0, 0]))

    def test_vdf_one_count_n(self):
        # The level of n counts, n f / N, NaN without counts
        vdf, vdf_err, k, n = self._poisson_vdf()
        counts = mms.vdf_counts(vdf, vdf_err)

        for n_level in [2, 0.5]:
            result = mms.vdf_one_count(vdf, counts, n=n_level)
            np.testing.assert_allclose(
                result.data.data, np.where(n > 0.0, n_level * k, np.nan), rtol=1e-12
            )
        xr.testing.assert_identical(
            mms.vdf_one_count(vdf, counts, n=1), mms.vdf_one_count(vdf, counts)
        )

        for n_level in [0, -1.0, np.nan, np.inf]:
            with self.assertRaisesRegex(ValueError, "positive"):
                mms.vdf_one_count(vdf, counts, n=n_level)

    def test_vdf_one_count_time_average(self):
        # Average of M = 3 distributions with their counts summed: the
        # one-count level is the counts-weighted mean of k over the window
        # divided by M, k / M for a constant k, and the error f_avg / sqrt(N)
        vdf, vdf_err, k, n = self._poisson_vdf(n_t=9)
        counts = mms.vdf_counts(vdf, vdf_err)
        vdf_avg = pyrf.average_vdf(vdf, 3)
        counts_sum = pyrf.average_vdf(counts, 3, method="sum")

        k_w, n_w = (x.reshape((3, 3) + x.shape[1:]) for x in (k, n))
        n_sum = n_w.sum(axis=1)
        np.testing.assert_allclose(counts_sum.data.data, n_sum, rtol=1e-12)

        with np.errstate(invalid="ignore"):
            expected = np.sum(k_w * n_w, axis=1) / n_sum / 3

        one_count = mms.vdf_one_count(vdf_avg, counts_sum)
        np.testing.assert_allclose(one_count.data.data, expected, rtol=1e-12)

        f_err = mms.vdf_error(vdf_avg, counts_sum)
        expected = np.where(
            n_sum > 0, vdf_avg.data.data / np.sqrt(np.maximum(n_sum, 1)), 0.0
        )
        np.testing.assert_allclose(f_err.data.data, expected, rtol=1e-12)

        # Constant one-count level in time
        vdf["data"] = vdf.data.copy(data=k[0] * n)
        one_count = mms.vdf_one_count(pyrf.average_vdf(vdf, 3), counts_sum)
        np.testing.assert_allclose(
            one_count.data.data,
            np.where(n_sum > 0, k[0] / 3, np.nan),
            rtol=1e-12,
        )

    def test_vdf_counts_spectra(self):
        # Spectra (xarray.DataArray, e.g. the FEEPS omni intensity and counts):
        # the counts, the one-count level and the error as for the
        # distributions
        vdf, vdf_err, k, n = self._poisson_vdf()
        flux = vdf.data[:, :, 0, 0]
        flux_err = vdf_err.data[:, :, 0, 0]
        n = n[:, :, 0, 0]
        k = k[:, :, 0, 0]

        counts = mms.vdf_counts(flux, flux_err)
        self.assertIsInstance(counts, xr.DataArray)
        np.testing.assert_allclose(counts.data, n, rtol=1e-12)
        self.assertEqual(counts.attrs["UNITS"], "counts")
        self.assertEqual(flux.attrs["UNITS"], "s^3/cm^6")

        one_count = mms.vdf_one_count(flux, counts)
        np.testing.assert_allclose(
            one_count.data, np.where(n > 0, k, np.nan), rtol=1e-12
        )
        self.assertEqual(one_count.attrs["UNITS"], "s^3/cm^6")

        np.testing.assert_allclose(
            mms.vdf_error(flux, counts).data, flux_err.data, rtol=1e-12
        )
        xr.testing.assert_identical(
            mms.vdf_error(flux, counts).coords.to_dataset(), flux.coords.to_dataset()
        )

    def test_vdf_counts_inputs(self):
        vdf, vdf_err, _, _ = self._poisson_vdf()
        counts = mms.vdf_counts(vdf, vdf_err)

        for func, other in [
            (mms.vdf_counts, vdf_err),
            (mms.vdf_one_count, counts),
            (mms.vdf_error, counts),
        ]:
            with self.subTest(func=func.__name__):
                with self.assertRaisesRegex(TypeError, "must both be"):
                    func(vdf.data, other)

                with self.assertRaisesRegex(TypeError, "must both be"):
                    func(vdf, other.data)

                with self.assertRaisesRegex(TypeError, "must both be"):
                    func(vdf.data.data, other.data.data)

                with self.assertRaisesRegex(ValueError, "shape"):
                    func(vdf, other.isel(time=slice(0, -1)))

                shifted = other.assign_coords(
                    time=other.time.data + np.timedelta64(1, "ns")
                )
                with self.assertRaisesRegex(ValueError, "times"):
                    func(vdf, shifted)

        vdf_err.data.attrs["UNITS"] = "s^3/m^6"
        with self.assertRaisesRegex(ValueError, "units"):
            mms.vdf_counts(vdf, vdf_err)


@ddt
class VdfMacroparticlesTestCase(unittest.TestCase):
    @staticmethod
    def _vdf():
        v_kms = [200.0, 150.0, -250.0]
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, v_kms)
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        vdf.data.data[:, :, 3, 5] = 0.0
        vdf.data.data[:, :, 4, 6] = np.nan
        return vdf, np.array(v_kms)

    def test_vdf_macroparticles_one_per_bin(self):
        vdf, v_kms = self._vdf()
        result = mms.vdf_macroparticles(vdf, random_state=1)
        self.assertEqual(result.vx.attrs["UNITS"], "km/s")
        self.assertEqual(result.dn.attrs["UNITS"], "cm^-3")
        self.assertEqual(result.dv.attrs["UNITS"], "cm^3/s^3")

        # One per bin with data, the density of each bin
        d_n = mms.vdf_partial_density(vdf).data.data
        self.assertEqual(result.sizes["particle"], np.sum(d_n > 0))
        n_t = result.dn.groupby("time").sum().data
        np.testing.assert_allclose(n_t, np.nansum(d_n, axis=(1, 2, 3)), rtol=1e-12)
        # f d3v with the relativistic f (df is the data of the skymap)
        i_t = np.searchsorted(vdf.time.data, result.time.data)
        energy = vdf.energy.data[i_t, result.idx0.data]
        np.testing.assert_allclose(
            result.dn, result.df * _rel_factor(energy) * result.dv, rtol=1e-12
        )

        # The velocities of the bins: speed and look direction in the bin
        v_xyz = np.stack([result[c].data for c in ["vx", "vy", "vz"]], axis=1)
        speed = np.linalg.norm(v_xyz, axis=1) * 1e3
        bins = sys.modules["pyrfu.mms._internal.vdf_bins"]._source_bins(vdf)
        i_t = np.searchsorted(vdf.time.data, result.time.data)
        i_e = result.idx0.data
        i_q = result.idx2.data
        self.assertTrue(np.all(speed >= bins["v_lower"][i_t, i_e] * (1 - 1e-12)))
        self.assertTrue(np.all(speed <= bins["v_upper"][i_t, i_e] * (1 + 1e-12)))
        theta = np.rad2deg(np.arccos(-v_xyz[:, 2] * 1e3 / speed))
        theta_lower = vdf.theta.data[i_q] - 5.625
        self.assertTrue(
            np.all((theta >= theta_lower - 1e-9) & (theta <= theta_lower + 11.26))
        )

        # Uniform in the volume of the bins (v^3)
        v3_lower, v3_upper = (bins[k][i_t, i_e] ** 3 for k in ["v_lower", "v_upper"])
        position = (speed**3 - v3_lower) / (v3_upper - v3_lower)
        self.assertAlmostEqual(float(np.mean(position)), 0.5, delta=0.01)

        # Bulk velocity, and reproducible
        v_mean = np.array(
            [
                float((result[c] * result.dn).sum() / result.dn.sum())
                for c in ["vx", "vy", "vz"]
            ]
        )
        np.testing.assert_allclose(v_mean, v_kms, atol=3.0)
        again = mms.vdf_macroparticles(vdf, random_state=np.random.default_rng(1))
        np.testing.assert_array_equal(again.vx.data, result.vx.data)

    def test_vdf_macroparticles_number(self):
        vdf, _ = self._vdf()
        d_n = np.nan_to_num(mms.vdf_partial_density(vdf).data.data)

        # n_tot: in proportion to dn, rounded up
        result = mms.vdf_macroparticles(vdf, n_tot=20000, random_state=1)
        expected = np.ceil(d_n / d_n.sum(axis=(1, 2, 3), keepdims=True) * 20000)
        counts = np.bincount(np.searchsorted(vdf.time.data, result.time.data))
        np.testing.assert_array_equal(counts, expected.sum(axis=(1, 2, 3)))
        np.testing.assert_allclose(
            result.dn.groupby("time").sum().data, d_n.sum(axis=(1, 2, 3)), rtol=1e-12
        )

        # Without skipping the empty bins: one with dn = 0
        result = mms.vdf_macroparticles(vdf, n_tot=20000, skip_zero=False)
        self.assertEqual(result.sizes["particle"], int(np.maximum(expected, 1).sum()))
        self.assertTrue(np.any(result.dn.data == 0.0))

        # One macroparticle per count
        counts = vdf.copy(deep=True)
        counts["data"] = counts.data.copy(
            data=np.random.default_rng(0).poisson(1.0, vdf.data.shape).astype(float)
        )
        counts.data.attrs["UNITS"] = "s^3/cm^6"
        total = int(counts.data.data[0].sum())
        result = mms.vdf_macroparticles(counts, n_tot=total, division="counts")
        first = result.time.data == vdf.time.data[0]
        self.assertEqual(np.sum(first), total)

        result = mms.vdf_macroparticles(vdf, n_tot=1000, division="f")
        self.assertGreater(result.sizes["particle"], 2000)

    def test_vdf_macroparticles_center(self):
        vdf, _ = self._vdf()
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.full(2, 5.0))
        result = mms.vdf_macroparticles(
            vdf, n_bin=2, positioning="center", sc_pot=sc_pot
        )
        velocity = mms.vdf_velocity(vdf, sc_pot=sc_pot)
        i_t = np.searchsorted(vdf.time.data, result.time.data)
        index = (i_t, result.idx0.data, result.idx1.data, result.idx2.data)
        np.testing.assert_array_equal(result.vx.data, velocity.vx.data[index])
        d_n = mms.vdf_partial_density(vdf, sc_pot=sc_pot).data.data
        self.assertEqual(result.sizes["particle"], 2 * np.sum(d_n > 0))

        for kwargs in [{"positioning": "edge"}, {"division": "n"}]:
            with self.assertRaises(ValueError):
                mms.vdf_macroparticles(vdf, **kwargs)

        with self.assertRaises(ValueError):
            mms.vdf_macroparticles(_pad_case(np.ones((3, 2, 12))))


@ddt
class VdfShiftTestCase(unittest.TestCase):
    @staticmethod
    def _vdf(v_kms):
        vdf, sc_pot = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, v_kms)
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        return vdf, sc_pot

    @staticmethod
    def _moments(vdf, sc_pot):
        n_i, v_i, _, _, t_i, _ = mms.psd_moments(vdf, sc_pot, angle_integration="exact")
        return n_i.data, v_i.data, np.trace(t_i.data, axis1=1, axis2=2) / 3

    def test_vdf_shift_no_shift(self):
        # Every particle stays in its bin: the skymap is unchanged, apart from
        # the widened first and last energy bins
        vdf, _ = self._vdf([0.0, 0.0, 0.0])
        vdf.attrs["delta_time_minus"] = vdf.attrs["delta_time_plus"] = np.ones(2)
        result = mms.vdf_shift(vdf, [0.0, 0.0, 0.0], n_mc=20, random_state=0)
        self.assertEqual(result.data.attrs["UNITS"], "s^3/cm^6")
        np.testing.assert_array_equal(result.attrs["delta_time_plus"], np.ones(2))
        np.testing.assert_allclose(
            result.data.data[:, 1:-1], vdf.data.data[:, 1:-1], rtol=1e-9
        )
        np.testing.assert_allclose(
            result.energy.data[:, 1:-1], vdf.energy.data[:, 1:-1]
        )
        np.testing.assert_allclose(result.theta.data, vdf.theta.data)
        np.testing.assert_allclose(result.phi.data, vdf.phi.data)
        np.testing.assert_array_equal(result.attrs["lost"], 0.0)

        # Relativistic speeds: the same bins
        vdf.attrs["relativistic"] = True
        result = mms.vdf_shift(vdf, [0.0, 0.0, 0.0], n_mc=20, random_state=0)
        self.assertTrue(result.attrs["relativistic"])
        np.testing.assert_allclose(
            result.energy.data[:, 1:-1], vdf.energy.data[:, 1:-1], rtol=1e-9
        )
        np.testing.assert_allclose(
            result.data.data[:, 1:-1], vdf.data.data[:, 1:-1], rtol=1e-9
        )

    def test_vdf_shift_v_frame_units(self):
        # The frame velocity is assumed in km/s: other units warn
        vdf, _ = self._vdf([0.0, 0.0, 0.0])
        v_frame = pyrf.ts_vec_xyz(
            vdf.time.data, np.zeros((len(vdf.time), 3)), {"UNITS": "m/s"}
        )

        with self.assertWarnsRegex(UserWarning, "v_frame is assumed in km/s"):
            mms.vdf_shift(vdf, v_frame, n_mc=2, random_state=0)

    def test_vdf_shift_sc_pot(self):
        # With the spacecraft potential (no sc_pot option), the grid in the
        # energies at infinity: the geometric means of the corrected channel
        # edges, and the density corrected for it (vdf_partial_density)
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 100.0, [0.0] * 3)
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        vdf.attrs["species"] = "electrons"
        result = mms.vdf_shift(vdf, [0.0] * 3, n_mc=20, random_state=0, sc_pot=10.0)

        lower = vdf.energy.data - vdf.attrs["delta_energy_minus"] - 10.0
        upper = vdf.energy.data + vdf.attrs["delta_energy_plus"] - 10.0
        np.testing.assert_allclose(
            result.energy.data[:, 1:-1], np.sqrt(lower * upper)[:, 1:-1]
        )

        def density(inp, **kwargs):
            return np.nansum(mms.vdf_partial_density(inp, **kwargs).data.data)

        self.assertAlmostEqual(
            density(result) / density(vdf, sc_pot=10.0), 1.0, places=12
        )

    def test_vdf_shift_bulk_frame(self):
        v_kms = np.array([200.0, 150.0, -250.0])
        vdf, sc_pot = self._vdf(list(v_kms))
        result = mms.vdf_shift(vdf, v_kms, random_state=1)
        np.testing.assert_array_equal(
            result.attrs["frame_velocity"], np.tile(v_kms, (2, 1))
        )

        # The density is conserved, apart from the particles outside the grid
        n_old = mms.vdf_partial_density(vdf).data.data.sum(axis=(1, 2, 3))
        n_new = mms.vdf_partial_density(result).data.data.sum(axis=(1, 2, 3))
        lost = result.attrs["lost"]
        self.assertTrue(np.all((lost > 0) & (lost < 1e-3)))
        np.testing.assert_allclose(n_new, n_old * (1 - lost), rtol=1e-12)

        # At rest in the new frame, with the same density and temperature
        n_i, v_i, t_i = self._moments(result, sc_pot)
        n_0, _, t_0 = self._moments(vdf, sc_pot)
        np.testing.assert_allclose(n_i, n_0, rtol=0.01)
        np.testing.assert_allclose(v_i, 0.0, atol=2.0)
        np.testing.assert_allclose(t_i, t_0, rtol=0.03)

        # A time series of the frame velocity
        v_frame = pyrf.ts_vec_xyz(vdf.time.data, np.tile(v_kms, (2, 1)))
        again = mms.vdf_shift(vdf, v_frame, random_state=1)
        np.testing.assert_array_equal(again.data.data, result.data.data)

        # Any units
        dpf = mms.vdf_convert(vdf, "1/(cm^2 s sr keV)")
        result_dpf = mms.vdf_shift(dpf, v_kms, random_state=1)
        self.assertEqual(result_dpf.data.attrs["UNITS"], "1/(cm^2 s sr keV)")
        np.testing.assert_allclose(
            mms.vdf_convert(result_dpf, "s^3/cm^6").data.data,
            result.data.data,
            rtol=1e-12,
        )

    def test_vdf_shift_xyz_frame(self):
        # A time series of pyrf.xyz_frame (columns), as the matrix of its rows
        vdf, _ = self._vdf([200.0, 150.0, -250.0])
        rotation = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        xyz = pyrf.xyz_frame([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], time=vdf)
        options = {"n_mc": 5, "random_state": 2}
        expected = mms.vdf_shift(vdf, [0.0, 0.0, 0.0], rotation=rotation, **options)
        result = mms.vdf_shift(vdf, [0.0, 0.0, 0.0], rotation=xyz, **options)
        np.testing.assert_allclose(result.data.data, expected.data.data)

    def test_vdf_shift_rotation_grid(self):
        v_kms = [200.0, 150.0, -250.0]
        vdf, sc_pot = self._vdf(v_kms)
        rotation = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        result = mms.vdf_shift(vdf, [0.0, 0.0, 0.0], rotation=rotation, random_state=2)
        _, v_0, _ = self._moments(vdf, sc_pot)
        _, v_i, _ = self._moments(result, sc_pot)
        np.testing.assert_allclose(v_i, v_0 @ rotation.T, atol=3.0)

        # A coarse grid: 10 energies from 100 eV to 10 keV, 8 x 4 angles
        grid = {
            "energy": np.logspace(2, 4, 11),
            "phi": np.linspace(0.0, 360.0, 9),
            "theta": np.linspace(0.0, 180.0, 5),
        }
        result = mms.vdf_shift(vdf, v_kms, grid=grid, random_state=3)
        self.assertEqual(result.data.shape, (2, 10, 8, 4))
        np.testing.assert_allclose(
            result.energy.data[0], np.sqrt(grid["energy"][:-1] * grid["energy"][1:])
        )
        np.testing.assert_allclose(result.attrs["delta_theta_minus"], 22.5)
        n_old = mms.vdf_partial_density(vdf).data.data.sum(axis=(1, 2, 3))
        n_new = mms.vdf_partial_density(result).data.data.sum(axis=(1, 2, 3))
        # Lost: the energies below 100 eV and above 10 keV of the Maxwellian
        # at rest (1 keV), P(3/2, 0.1) + 1 - P(3/2, 10)
        lost = result.attrs["lost"]
        expected = gammainc(1.5, 0.1) + 1 - gammainc(1.5, 10.0)
        np.testing.assert_allclose(lost, expected, rtol=0.05)
        np.testing.assert_allclose(n_new, n_old * (1 - lost), rtol=1e-12)

        with self.assertRaises(ValueError):
            mms.vdf_shift(vdf, [1.0, 2.0])

        with self.assertRaises(ValueError):
            mms.vdf_shift(_pad_case(np.ones((3, 2, 12))), [0.0, 0.0, 0.0])


@ddt
class VdfRebinTestCase(unittest.TestCase):
    @staticmethod
    def _vdf():
        # Drifting Maxwellian with azimuths changing with time (FPI burst)
        v_kms = [200.0, 150.0, -250.0]
        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(1.0, 1000.0, v_kms, n_t=3)
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        vdf = vdf.assign(phi=vdf.phi + np.array([0.0, 2.0, 4.0])[:, None])
        return vdf, np.array(v_kms)

    @staticmethod
    def _edges(vdf):
        lower = vdf.energy.data[0] - vdf.attrs["delta_energy_minus"][0]
        upper = vdf.energy.data[0] + vdf.attrs["delta_energy_plus"][0]
        return np.hstack([lower, upper[-1]])

    def test_vdf_rebin_energy(self):
        # Channels of two old channels: the overlap of the bins in v^3 exactly
        vdf, _ = self._vdf()
        edges = self._edges(vdf)
        result = mms.vdf_rebin(vdf, {"energy": edges[::2]}, random_state=0)
        self.assertEqual(result.data.shape, (3, 16, 32, 16))
        self.assertEqual(result.data.attrs["UNITS"], "s^3/cm^6")
        np.testing.assert_allclose(result.phi.data, vdf.phi.data)
        np.testing.assert_allclose(
            result.energy.data[0], np.sqrt(edges[:-2:2] * edges[2::2])
        )
        np.testing.assert_array_equal(result.attrs["lost"], 0.0)
        self.assertNotIn("frame_velocity", result.attrs)

        # The relativistic f and speeds, back to the classical f (as vdf) at
        # the new energies
        w_3 = np.diff(_rel_speed(edges) ** 3)[None, :, None, None]
        f_old = vdf.data.data * _rel_factor(vdf.energy.data)[..., None, None]
        expected = (f_old[:, 0::2] * w_3[:, 0::2] + f_old[:, 1::2] * w_3[:, 1::2]) / (
            w_3[:, 0::2] + w_3[:, 1::2]
        )
        expected /= _rel_factor(result.energy.data)[..., None, None]
        np.testing.assert_allclose(result.data.data, expected, rtol=1e-10)

    def test_vdf_rebin_energy_overlap(self):
        # EDI channel 475-525 eV across two FPI channels: the Monte-Carlo
        # estimate of the overlap in v^3
        vdf, _ = self._vdf()
        edges = self._edges(vdf)
        i_e = np.where((edges[1:] > 475.0) & (edges[:-1] < 525.0))[0]
        small = vdf.isel(idx0=i_e, idx1=np.arange(4), idx2=np.arange(6, 10))
        small.attrs = {
            **vdf.attrs,
            "delta_energy_minus": vdf.attrs["delta_energy_minus"][:, i_e],
            "delta_energy_plus": vdf.attrs["delta_energy_plus"][:, i_e],
        }
        result = mms.vdf_rebin(
            small, {"energy": [475.0, 525.0]}, n_mc=20000, random_state=0
        )
        self.assertEqual(result.data.shape, (3, 1, 4, 4))

        v_3 = (2 * constants.e * edges / constants.m_p) ** 1.5
        new_3 = (2 * constants.e * np.array([475.0, 525.0]) / constants.m_p) ** 1.5
        overlap = np.clip(
            np.minimum(v_3[i_e + 1], new_3[1]) - np.maximum(v_3[i_e], new_3[0]),
            0.0,
            None,
        )
        expected = np.sum(small.data.data * overlap[:, None, None], axis=1) / np.diff(
            new_3
        )
        np.testing.assert_allclose(result.data.data[:, 0], expected, rtol=0.03)

    def test_vdf_rebin_cartesian(self):
        vdf, v_kms = self._vdf()
        v_edges = np.linspace(-1500.0, 1500.0, 31)
        result = mms.vdf_rebin(vdf, [v_edges] * 3, base="cart", random_state=0)
        self.assertEqual(result.data.shape, (3, 30, 30, 30))
        self.assertEqual(result.data.attrs["UNITS"], "s^3/cm^6")
        np.testing.assert_allclose(result.vx.data, v_edges[:-1] + 50.0)
        np.testing.assert_array_equal(result.attrs["vz_edges"], v_edges)

        # Density and bulk velocity
        d_v3 = (100.0 * 1e5) ** 3  # cm^3/s^3
        n_old = mms.vdf_partial_density(vdf).data.data.sum(axis=(1, 2, 3))
        n_new = result.data.data.sum(axis=(1, 2, 3)) * d_v3
        lost = result.attrs["lost"]
        self.assertTrue(np.all((lost > 0) & (lost < 1e-3)))
        np.testing.assert_allclose(n_new, n_old * (1 - lost), rtol=1e-10)
        v_x, v_y, v_z = np.meshgrid(
            result.vx.data, result.vy.data, result.vz.data, indexing="ij"
        )
        v_mean = [
            np.sum(result.data.data[0] * v) / np.sum(result.data.data[0])
            for v in [v_x, v_y, v_z]
        ]
        np.testing.assert_allclose(v_mean, v_kms, atol=2.0)

        # The drifting Maxwellian in the boxes
        v_th2 = 2 * constants.e * 1000.0 / constants.m_p / 1e6
        d_v2 = (v_x - v_kms[0]) ** 2 + (v_y - v_kms[1]) ** 2 + (v_z - v_kms[2]) ** 2
        expected = 1e-6 / (np.pi * v_th2 * 1e6) ** 1.5 * np.exp(-d_v2 / v_th2)
        core = expected > 0.1 * expected.max()
        ratio = result.data.data[0][core] / expected[core]
        self.assertAlmostEqual(float(np.mean(ratio)), 1.0, delta=0.01)

        # Rotation: rows are the new axes
        rotation = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        rotated = mms.vdf_rebin(
            vdf, [v_edges] * 3, base="cart", rotation=rotation, random_state=0
        )
        v_mean = [
            np.sum(rotated.data.data[0] * v) / np.sum(rotated.data.data[0])
            for v in [v_x, v_y, v_z]
        ]
        np.testing.assert_allclose(v_mean, rotation @ v_kms, atol=2.0)

    def test_vdf_rebin_xyz_frame(self):
        # A time series of pyrf.xyz_frame (columns), as the matrix of its rows
        vdf, _ = self._vdf()
        v_edges = np.linspace(-1500.0, 1500.0, 16)
        rotation = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        xyz = pyrf.xyz_frame([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], time=vdf)
        result, expected = [
            mms.vdf_rebin(
                vdf, [v_edges] * 3, base="cart", rotation=rot, n_mc=5, random_state=0
            )
            for rot in [xyz, rotation]
        ]
        np.testing.assert_allclose(result.data.data, expected.data.data)

    def test_vdf_rebin_cartesian_units(self):
        vdf, _ = self._vdf()
        v_edges = np.linspace(-1500.0, 1500.0, 16)
        expected = mms.vdf_rebin(vdf, [v_edges] * 3, base="cart", random_state=0)

        # Fluxes give the phase-space density in s^3/m^6
        dpf = mms.vdf_convert(vdf, "1/(cm^2 s sr keV)")
        result = mms.vdf_rebin(dpf, [v_edges] * 3, base="cart", random_state=0)
        self.assertEqual(result.data.attrs["UNITS"], "s^3/m^6")
        np.testing.assert_allclose(
            result.data.data, 1e12 * expected.data.data, rtol=1e-10
        )

        # Spacecraft potential: the density of the corrected bins
        result = mms.vdf_rebin(
            vdf, [v_edges] * 3, base="cart", sc_pot=20.0, random_state=0
        )
        d_v3 = (200.0 * 1e5) ** 3
        n_new = result.data.data.sum(axis=(1, 2, 3)) * d_v3
        n_old = mms.vdf_partial_density(vdf, sc_pot=20.0).data.data.sum(axis=(1, 2, 3))
        np.testing.assert_allclose(
            n_new, n_old * (1 - result.attrs["lost"]), rtol=1e-10
        )

        with self.assertRaises(ValueError):
            mms.vdf_rebin(vdf, [v_edges] * 2, base="cart")

        with self.assertRaises(ValueError):
            mms.vdf_rebin(vdf, [v_edges] * 3, base="box")

        with self.assertRaises(ValueError):
            mms.vdf_rebin(_pad_case(np.ones((3, 2, 12))), {"energy": [1.0, 2.0]})


@ddt
class VdfCutsTestCase(unittest.TestCase):
    @staticmethod
    def _bimaxwellian(n_e=32, e_min=10.0, species="ions"):
        # Bi-Maxwellian in field-aligned coordinates (theta from B), n = 1
        # cm^-3, T_par = 2 keV, T_perp = 1 keV, 300 km/s along B
        if species == "ions":
            mass = constants.m_p
        else:
            mass = constants.m_e

        ratio = (3e4 / e_min) ** (1 / (n_e - 1))
        energy0 = e_min * ratio ** np.arange(n_e)
        phi = 5.625 + 11.25 * np.arange(32)
        theta = 5.625 + 11.25 * np.arange(16)
        speed = np.sqrt(2 * constants.e * energy0 / mass)[:, None, None]
        ph = np.deg2rad(phi)[:, None]
        th = np.deg2rad(theta)[None, :]
        v_perp2 = (speed * np.sin(th)) ** 2 * np.ones_like(ph)
        v_par = -speed * np.cos(th) * np.ones_like(ph)
        w_par = 2 * constants.e * 2000.0 / mass
        w_perp = 2 * constants.e * 1000.0 / mass
        f_si = np.exp(-v_perp2 / w_perp - (v_par - 3e5) ** 2 / w_par)
        f_si *= 1e6 / (np.pi**1.5 * w_perp * np.sqrt(w_par))

        energy = np.tile(energy0, (2, 1))
        vdf = pyrf.ts_skymap(
            generate_timeline(1 / 0.15, 2),
            np.tile(1e-12 * f_si, (2, 1, 1, 1)),
            energy,
            np.tile(phi, (2, 1)),
            theta,
            energy0=energy0,
            energy1=energy0,
            esteptable=np.zeros(2, dtype=np.uint8),
            attrs={"UNITS": "s^3/cm^6"},
            glob_attrs={
                "species": species,
                "delta_energy_plus": energy * (np.sqrt(ratio) - 1),
                "delta_energy_minus": energy * (1 - 1 / np.sqrt(ratio)),
            },
        )
        return vdf, f_si

    def test_vdf_cuts_distributions(self):
        vdf, f_si = self._bimaxwellian()
        dists, _ = mms.vdf_cuts(vdf)

        # The relativistic f (the skymap is classical) and speeds
        f_si = f_si * _rel_factor(vdf.energy.data[0])[:, None, None]
        self.assertTrue(dists.attrs["relativistic"])
        self.assertEqual(dists.f_par.attrs["UNITS"], "s^3/m^6")

        # Along B: the look directions at theta = 174.375 (pitch angle 5.625),
        # the same at all azimuths; against B: theta = 5.625
        np.testing.assert_allclose(
            dists.f_par.data[:, 32:], np.tile(f_si[:, 0, 15], (2, 1)), rtol=1e-12
        )
        np.testing.assert_allclose(
            dists.f_par.data[:, :32], np.tile(f_si[::-1, 0, 0], (2, 1)), rtol=1e-12
        )
        speed = _rel_speed(vdf.energy.data[0]) / 1e3
        np.testing.assert_allclose(
            dists.v_par.data[0], np.hstack([-speed[::-1], speed])
        )

        # Perpendicular plane: theta = 84.375 and 95.625
        expected = (f_si[:, :, 7] + f_si[:, :, 8]) / 2
        np.testing.assert_allclose(dists.f_perp_2d.data[0], expected, rtol=1e-12)
        np.testing.assert_allclose(dists.f_perp.data[0], expected[:, 0], rtol=1e-12)
        np.testing.assert_allclose(dists.v_perp.data[0], speed)

        # Gyro-averaged: pitch angles of the particles, increasing
        np.testing.assert_allclose(dists.pitch_angle.data, 180.0 - vdf.theta.data[::-1])
        np.testing.assert_allclose(dists.f_pa.data[0], f_si[:, 0, ::-1], rtol=1e-12)

        # Wider windows: two bins in each cone
        dists, _ = mms.vdf_cuts(vdf, par_width=20.0, perp_width=20.0)
        expected = (f_si[:, 0, 14] + f_si[:, 0, 15]) / 2
        np.testing.assert_allclose(dists.f_par.data[0, 32:], expected, rtol=1e-12)
        self.assertEqual(dists.attrs["par_width"], 20.0)

    def test_vdf_cuts_moments(self):
        # A grid from 0.1 eV, so that the low speeds are in the cuts
        vdf, _ = self._bimaxwellian(n_e=64, e_min=0.1)
        _, moms = mms.vdf_cuts(vdf)
        self.assertEqual(moms.t.attrs["UNITS"], "eV")
        np.testing.assert_array_equal(moms.comp.data, ["perp1", "perp2", "par"])

        # Of the skymap: psd_moments
        np.testing.assert_allclose(moms.n.data, 1.0, rtol=0.01)
        np.testing.assert_allclose(moms.v.data[:, 2], 300.0, rtol=0.01)
        np.testing.assert_allclose(
            np.diag(moms.t.data[0]), [1000.0, 1000.0, 2000.0], rtol=0.01
        )

        # Of the cuts: T_par, T_perp and the drift
        np.testing.assert_allclose(moms.v_par_cut.data, 300.0, rtol=0.01)
        np.testing.assert_allclose(moms.t_par_cut.data, 2000.0, rtol=0.02)
        np.testing.assert_allclose(moms.v_perp_cut.data, 0.0, atol=1e-6)
        np.testing.assert_allclose(np.diag(moms.t_perp_cut.data[0]), 1000.0, rtol=0.03)
        self.assertTrue(np.all(moms.n_par_cut.data > 0))
        self.assertEqual(moms.n_perp_cut.attrs["UNITS"], "s/m^4")

    def test_vdf_cuts_input(self):
        # Any units, electrons, NaN bins
        vdf, _ = self._bimaxwellian(species="electrons")
        dpf = mms.vdf_convert(vdf, "1/(cm^2 s sr keV)")
        dists, moms = mms.vdf_cuts(dpf)
        expected, _ = mms.vdf_cuts(vdf)
        np.testing.assert_allclose(dists.f_par.data, expected.f_par.data, rtol=1e-10)

        vdf.data.data[:, :, :16, :] = np.nan
        dists, _ = mms.vdf_cuts(vdf)
        np.testing.assert_allclose(dists.f_par.data, expected.f_par.data, rtol=1e-12)

        with self.assertRaises(ValueError):
            mms.vdf_cuts(_pad_case(np.ones((3, 2, 12))))


@ddt
class TokenizeTestCase(unittest.TestCase):
    @data(*random.choices(_mms_keys(), k=10))
    def test_tokenize(self, var_str):
        result = mms.tokenize(var_str)
        self.assertIsInstance(result, dict)

    def test_tokenize_values(self):
        result = mms.tokenize("b_gse_fgm_brst_l2")
        self.assertEqual(result["inst"], "fgm")
        self.assertEqual(result["cdf_name"], "fgm_b_gse_brst_l2")

    @idata(
        itertools.product(["hplus", "heplus", "heplusplus", "oplus"], ["srvy", "brst"])
    )
    @unpack
    def test_tokenize_hpca_velocity_gsm_deprecated(self, species, data_rate):
        # Deprecated since 2.6.0 (the GSM velocities of the files lack the
        # rotation by the tilt of the spin axis), in any case, pointing at the
        # caller; the DBCS key is the alternative and does not warn
        var_str = f"v{species}_gsm_hpca_{data_rate}_l2"
        message = (
            rf"^key '{var_str.upper()}' is deprecated since pyrfu 2\.6\.0 and will "
            rf"be removed in pyrfu 3\.0\.0; use the DBCS velocity "
            rf"'v{species}_dbcs_hpca_{data_rate}_l2' rotated with "
            r"pyrfu\.mms\.dsl2gsm .* tilt of the spin axis"
        )

        with self.assertWarnsRegex(FutureWarning, message) as context:
            result = mms.tokenize(var_str.upper())

        self.assertEqual(context.filename, __file__)
        self.assertEqual(result["cs"], "gsm")

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mms.tokenize(f"v{species}_dbcs_hpca_{data_rate}_l2")

    def test_get_data_hpca_velocity_gsm_deprecated(self):
        # One warning, pointing at the caller of get_data (tokenize is not
        # called), before the files are listed
        module = importlib.import_module("pyrfu.mms.get_data")
        tint = ["2019-09-14T07:54:00", "2019-09-14T07:55:00"]

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            with mock.patch.object(module, "list_files", return_value=[]):
                with self.assertRaises(FileNotFoundError):
                    mms.get_data("vhplus_gsm_hpca_brst_l2", tint, 1, source="local")

        self.assertEqual(len(record), 1)
        self.assertIs(record[0].category, FutureWarning)
        self.assertIn("'vhplus_gsm_hpca_brst_l2' is deprecated", str(record[0].message))
        self.assertEqual(record[0].filename, __file__)

    @data("vel_gsm_mec_srvy_l2", "vel_gsm_mec_brst_l2")
    def test_tokenize_mec_velocity_gsm(self, var_str):
        # The GSM velocity keys read the GSE velocity (mec_v_gse)
        self.assertEqual(mms.tokenize(var_str)["cdf_name"], "mec_v_gsm")

    @data("brst", "fast", "slow")
    def test_tokenize_edp_probe_potentials(self, data_rate):
        # The 6 probe-to-spacecraft potentials (dcv) are in the scpot files,
        # as irfu-matlab mms.get_data V6_edp_*_l2
        result = mms.tokenize(f"v6_edp_{data_rate}_l2")
        self.assertEqual(result["cdf_name"], f"edp_dcv_{data_rate}_l2")
        self.assertEqual(result["dtype"], "scpot")

    @data("brst", "fast", "slow")
    def test_tokenize_edp_vpsp(self, data_rate):
        # The probe-to-spacecraft potential averaged over the probes (psp) is in
        # the scpot files, as irfu-matlab mms.get_data Vpsp_edp_*_l2 (its name
        # in any case)
        for var_str in [f"vpsp_edp_{data_rate}_l2", f"Vpsp_edp_{data_rate}_l2"]:
            result = mms.tokenize(var_str)
            self.assertEqual(result["cdf_name"], f"edp_psp_{data_rate}_l2")
            self.assertEqual(result["dtype"], "scpot")
            self.assertEqual(result["param"], "vpsp")

    @data("brst", "fast")
    def test_tokenize_fpi_part_index(self, data_rate):
        # The recommended energy index of the FPI partial moments (FPI's
        # moments are the partial moments from this channel)
        for species in ["i", "e"]:
            result = mms.tokenize(f"partidx{species}_fpi_{data_rate}_l2")
            self.assertEqual(result["cdf_name"], f"d{species}s_part_index_{data_rate}")
            self.assertEqual(result["dtype"], f"d{species}s-partmoms")
            self.assertEqual(result["param"], f"partidx{species}")

    @data("srvy", "brst")
    def test_tokenize_hpca_data_quality(self, data_rate):
        # The per-sweep quality flags of the HPCA ion files (CMAD Tables 5-16
        # and 5-17), as the FPI flagi and flage
        for species in ["hplus", "heplus", "heplusplus", "oplus"]:
            result = mms.tokenize(f"flag{species}_hpca_{data_rate}_l2")
            self.assertEqual(result["cdf_name"], f"hpca_{species}_data_quality")
            self.assertEqual(result["dtype"], "ion")
            self.assertEqual(result["cs"], "")

    @data("srvy", "brst")
    def test_tokenize_hpca_vpara_vperp(self, data_rate):
        # The velocities parallel and perpendicular to B of the HPCA moments
        # files (CMAD Table 5-18), in DBCS as the bulk velocity; not in GSM
        # (the files' GSM velocities lack the rotation by the spin-axis tilt)
        for param, suffix in [("vpara", "vparallel"), ("vperp", "vperp")]:
            for species in ["hplus", "heplus", "heplusplus", "oplus"]:
                var_str = f"{param}{species}_dbcs_hpca_{data_rate}_l2"
                with self.subTest(var_str=var_str):
                    result = mms.tokenize(var_str)
                    self.assertEqual(result["cdf_name"], f"hpca_{species}_{suffix}")
                    self.assertEqual(result["dtype"], "moments")
                    self.assertEqual(result["cs"], "dbcs")

                    with self.assertRaisesRegex(ValueError, "not supported"):
                        mms.tokenize(var_str.replace("_dbcs_", "_gsm_"))

    @data("srvy", "brst")
    def test_tokenize_hpca_pressure(self, data_rate):
        # The pressure tensors of the HPCA moments files (DBCS only), as
        # irfu-matlab mms.get_data P*_dbcs_hpca_*_l2
        for species in ["hplus", "heplus", "heplusplus", "oplus"]:
            result = mms.tokenize(f"p{species}_dbcs_hpca_{data_rate}_l2")
            self.assertEqual(result["cdf_name"], f"hpca_{species}_ion_pressure")
            self.assertEqual(result["dtype"], "moments")

    @data(
        ("qe_gse_fpi_brst_l2", "des_heatq_gse_brst", "des-moms", "gse"),
        ("errqi_fpi_fast_l2", "dis_heatq_err_fast", "dis-moms", ""),
        ("flagi_fpi_fast_l2", "dis_errorflags_fast", "dis-moms", ""),
        ("padmidene_fpi_brst_l2", "des_pitchangdist_miden_brst", "des-moms", ""),
        ("tparae_fpi_fast_l2", "des_temppara_fast", "des-moms", ""),
        (
            "partpi_dbcs_fpi_brst_l2",
            "dis_prestensor_part_dbcs_brst",
            "dis-partmoms",
            "dbcs",
        ),
        ("qualitye_edp_fast_l2", "edp_quality_fast_l2", "dce", ""),
        ("qualityv_edp_brst_l2", "edp_quality_brst_l2", "scpot", ""),
        ("flag_fgm_srvy_l2", "fgm_flag_srvy_l2", "", ""),
        ("r_gsm_fgm_brst_l2", "fgm_r_gsm_brst_l2", "", "gsm"),
        ("quat_gse2000_mec_srvy_l2", "mec_quat_eci_to_gse2000", "epht89d", "gse2000"),
        ("ldip_mec_brst_l2", "mec_l_dipole", "epht89d", ""),
        ("tparaoplus_hpca_srvy_l2", "hpca_oplus_tparallel", "moments", ""),
        ("b_gsm_hpca_brst_l2", "hpca_B_GSM_spin_avg", "moments", "gsm"),
        ("epsdz_dsp_slow_l2", "dsp_epsd_z", "epsd", ""),
        ("bpsd_dsp_fast_l2", "dsp_bpsd_omni_fast_l2", "bpsd", ""),
        ("vdrift_gse_edi_srvy_l2", "edi_vdrift_gse_srvy_l2", "efield", "gse"),
        ("b_gse_scm_srvy_l2", "scm_acb_gse_scsrvy_srvy_l2", "scsrvy", "gse"),
        ("bschb_gse_scm_brst_l2", "scm_acb_gse_schb_brst_l2", "schb", "gse"),
        ("defpare_fpi_fast_l2", "des_energyspectr_par_fast", "des-moms", ""),
        ("defperpe_fpi_brst_l2", "des_energyspectr_perp_brst", "des-moms", ""),
        ("defmzi_fpi_brst_l2", "dis_energyspectr_mz_brst", "dis-moms", ""),
        ("scpmeane_fpi_brst_l2", "des_scpmean_brst", "des-partmoms", ""),
        ("bhati_dbcs_fpi_fast_l2", "dis_bhat_dbcs_fast", "dis-partmoms", "dbcs"),
        ("xforme_gse_fpi_fast_l2", "des_gse_xform_fast", "des-partmoms", "gse"),
        ("avgf1countsi_fpi_brst_l2", "dis_avgf1counts_brst", "dis-dist", ""),
        ("pdphotoe_fpi_fast_l2", "des_disterr_photo_fast", "des-distaux", ""),
        ("hfesp_edp_srvy_l2", "edp_hfesp_srvy_l2", "hfesp", ""),
        ("eres_dsl_edp_slow_l2", "edp_dce_dsl_res_slow_l2", "dce", "dsl"),
        ("e_gsm_edi_brst_l2", "edi_e_gsm_brst_l2", "efield", "gsm"),
        ("vdrift_dsl_edi_brst_l2", "edi_vdrift_dsl_brst_l2", "efield", "dsl"),
        ("r_eci_mec_srvy_l2", "mec_r_eci", "epht89d", "eci"),
        ("vel_gse2000_mec_brst_l2", "mec_v_gse2000", "epht89d", "gse2000"),
        ("tilt_mec_srvy_l2", "mec_dipole_tilt", "epht89d", ""),
        ("rsun_eci_mec_srvy_l2", "mec_r_sun_de421_eci", "epht89d", "eci"),
        ("lphase_mec_brst_l2", "mec_L_phase", "epht89d", ""),
        ("bmodt89d_gsm_mec_srvy_l2", "mec_bsc_gsm", "epht89d", "gsm"),
        ("rfsts04d_gsm_mec_brst_l2", "mec_pfs_gsm", "ephts04d", "gsm"),
        ("losscnt89q_mec_srvy_l2", "mec_loss_cone_angle_n", "epht89q", ""),
        ("fltypets04d_mec_srvy_l2", "mec_fieldline_type", "ephts04d", ""),
        ("spinnum_hpca_srvy_l2", "hpca_spin_number", "moments", ""),
        ("tofvmon_hpca_brst_l2", "hpca_TOF_VMON_MIN_converted", "moments", ""),
        ("bsweep_dmpa_hpca_srvy_l2", "hpca_B_GSE_sweep_avg", "ion", "dmpa"),
        ("tofcounts_hpca_srvy_l2", "hpca_tof_counts", "tof-counts", ""),
        ("stemp_fgm_brst_l2", "fgm_stemp_brst_l2", "", ""),
        ("r_gse_fsm_brst_l3", "fsm_r_gse_brst_l3", "8khz", "gse"),
        ("swde34_dsp_fast_l2", "dsp_swd_E34_Counts", "swd", ""),
        ("ionc2_aspoc_srvy_l2", "asp2_ionc", "", ""),
        ("ebeam1_aspoc_srvy_l2", "asp1_energy", "", ""),
        ("status_aspoc_srvy_l2", "aspoc_status", "", ""),
        ("flux-amb-pm2_edi_brst_l2", "edi_*", "amb-pm2", ""),
        ("counts-q0_edi_srvy_l2", "edi_*", "q0", ""),
        ("errem_gse_edi_srvy_l2", "edi_e_gse_delta_minus_srvy_l2", "efield", "gse"),
        ("errvdriftp_dsl_edi_brst_l2", "edi_v_dsl_delta_plus_brst_l2", "efield", "dsl"),
        ("triweight_edi_srvy_l2", "edi_tri_weight_srvy_l2", "efield", ""),
        ("pdtoffi_fpi_brst_l2", "dis_steptimeoffsets_brst", "dis-dist", ""),
    )
    @unpack
    def test_tokenize_cmad_keys(self, var_str, cdf_name, dtype, coords):
        # Variables documented in the CMAD and checked on files from AWS
        # (2017-07-11, MMS1): FPI heat flux, flags, electron PADs, extrapolated
        # densities; EDP quality and bitmask of the dce and scpot files; FGM
        # flag and position; MEC quaternions (ECI to the frame), MLT, L, Kp,
        # Dst; HPCA T_para, T_perp, B; DSP spectra; EDI E and drift velocity;
        # SCM survey and high-speed burst waveforms; FPI directional and
        # field-aligned spectra, the potential, B direction and GSE matrix of
        # the partial moments, the average one-count level and the DES
        # photoelectron model (distaux files); EDP HF spectra and DCE residual;
        # EDI burst E field and drift velocity; MEC positions and velocities
        # in ECI and GSE2000, dipole tilt, Sun position, attitude phase, and
        # the field-model variables of the T89 (Kp), T89 quiet and TS04 files;
        # HPCA spin number, MCP and TOF voltages, sweep-averaged B, TOF counts;
        # FGM sensor temperature; FSM position; DSP solitary wave counts; ASPOC
        # currents, beam energies and status of each unit; EDI ambient and
        # quality zero datasets (all the variables of the files), EDI errors
        # and TRI weight; FPI time offsets of the bins
        result = mms.tokenize(var_str)
        self.assertEqual(result["cdf_name"], cdf_name)
        self.assertEqual(result["dtype"], dtype)
        self.assertEqual(result["cs"], coords)

    def test_get_data_docstring_keys(self):
        # The keys listed in the get_data docstring are those of mms_keys.json
        keys_path = os.path.join(os.path.dirname(mms.__file__), "mms_keys.json")
        with open(keys_path, "r", encoding="utf-8") as file:
            keys = {k for inst in json.load(file).values() for k in inst}

        get_data_module = importlib.import_module("pyrfu.mms.get_data")
        doc = get_data_module.get_data.__doc__.split("Parameters")[0]
        listed = set(
            re.findall(
                r"\b[a-z0-9+-]+_[a-z0-9_+-]*_(?:l2pre|l2a|l2|l3|ql|sitl|l1b)\b", doc
            )
        )
        self.assertSetEqual(listed, keys)

    def test_mms_keys_coordinate_systems(self):
        # When the CDF variable name has a coordinate system, it is the one of
        # the key (some products, e.g. HPCA DBCS moments, have none in the name).
        # HPCA B_GSE_spin_avg and B_GSE_sweep_avg are in DMPA (their CATDESC;
        # CMAD Tables 5-17 and 5-18, "see afg_srvy_l2pre_dmpa")
        coordinates = {"gse", "gsm", "dbcs", "dmpa", "bcs", "dsl", "ssc", "gei"}
        mislabelled = {
            "hpca_B_GSE_spin_avg": {"dmpa"},
            "hpca_B_GSE_sweep_avg": {"dmpa"},
        }
        keys_path = os.path.join(os.path.dirname(mms.__file__), "mms_keys.json")
        with open(keys_path, "r", encoding="utf-8") as file:
            keys = json.load(file)

        for instrument in keys.values():
            for key, value in instrument.items():
                key_coords = coordinates & set(key.lower().split("_"))
                cdf_coords = coordinates & set(value["cdf_name"].lower().split("_"))
                cdf_coords = mislabelled.get(value["cdf_name"], cdf_coords)
                if cdf_coords:
                    with self.subTest(key=key):
                        self.assertSetEqual(cdf_coords, key_coords)

    def test_tokenize_hpca_b_dmpa(self):
        # HPCA B_GSE_spin_avg is the field in DMPA (CMAD Table 5-18; FGM b_dmpa
        # within 0.12 nT on 2017-07-23, b_gse 1.15 nT): b_dmpa_hpca, not
        # b_gse_hpca
        for data_rate in ["srvy", "brst"]:
            with self.subTest(data_rate=data_rate):
                result = mms.tokenize(f"b_dmpa_hpca_{data_rate}_l2")
                self.assertEqual(result["cdf_name"], "hpca_B_GSE_spin_avg")
                self.assertEqual(result["cs"], "dmpa")

                with self.assertRaisesRegex(ValueError, "not supported"):
                    mms.tokenize(f"b_gse_hpca_{data_rate}_l2")

    @data("phplus_gsm_hpca_brst_l2")
    def test_tokenize_unsupported(self, var_str):
        # Valid parts, but not in mms_keys.json: a clear ValueError, not KeyError
        with self.assertRaisesRegex(ValueError, "not supported"):
            mms.tokenize(var_str)

    @data(
        "tsi_fpi_brst_l2",
        "tse_fpi_fast_l2",
        "epar_edp_brst_l2",
        "nbge_fpi_brst_l2",
        "pbge_fpi_fast_l2",
        "defbge_fpi_brst_l2",
        "es12_dsl_edp_fast_l2a",
        "adcoff_edp_slow_l2a",
        "energye_fpi_fast_ql",
    )
    def test_tokenize_removed_parameters(self, var_str):
        # Parameters without data (no FPI DES background, scalar temperatures
        # computed in irfu-matlab, epar the e_par keys) or of team files that
        # could not be checked (FPI ql energies, EDP l2a): invalid parameters
        with self.assertRaisesRegex(ValueError, "invalid parameter"):
            mms.tokenize(var_str)

    @data(
        "B_gse_fgm_srvy_l2",
        "b_GSE_fgm_srvy_l2",
        "B_GSE_FGM_SRVY_L2",
        "Ti_gse_fpi_fast_l2",
        "V_edp_brst_l2",
    )
    def test_tokenize_case(self, var_str):
        # Any case, as the irfu-matlab names of the docstring examples
        self.assertDictEqual(mms.tokenize(var_str), mms.tokenize(var_str.lower()))

    @data(
        ("b_fgm_srvy", "not a variable key"),
        ("b_gse_fgm_srvy_l2_extra", "not a variable key"),
        ("bx_gse_fgm_srvy_l2", "invalid parameter 'bx'"),
        ("b_xyz_fgm_srvy_l2", "invalid coord. sys. 'xyz'"),
        ("b_gse_fgx_srvy_l2", "invalid instrument 'fgx'"),
        ("b_gse_fgm_srvx_l2", "invalid sampling mode 'srvx'"),
        ("b_gse_fgm_srvy_l9", "invalid data level 'l9'"),
        ("ni_gse_fpi_brst_l2", "'ni' is a scalar"),
    )
    @unpack
    def test_tokenize_invalid(self, var_str, message):
        # ValueError naming the part
        with self.assertRaisesRegex(ValueError, re.escape(message)):
            mms.tokenize(var_str)

    def test_tokenize_reads_keys_once(self):
        module = sys.modules["pyrfu.mms.tokenize"]
        module._mms_keys.cache_clear()

        with mock.patch("builtins.open", wraps=open) as opened:
            for _ in range(3):
                mms.tokenize("b_gse_fgm_srvy_l2")

        self.assertEqual(opened.call_count, 1)


@ddt
class ListFilesTestCase(unittest.TestCase):
    @data(*random.choices(_mms_keys(), k=10))
    def test_list_files(self, var_str):
        # Empty data directory, independent of the user's configuration
        with tempfile.TemporaryDirectory() as root:
            result = mms.list_files(
                TEST_TINT, random.randint(1, 4), mms.tokenize(var_str), root
            )

        self.assertListEqual(result, [])

    @staticmethod
    def _touch(root, rel_dir, names):
        path = os.path.join(root, *rel_dir.split("/"))
        os.makedirs(path, exist_ok=True)
        for name in names:
            with open(os.path.join(path, name), "wb"):
                pass

    @data("2019-09-14T07:54:00", "2019-09-14T00:00:00")
    def test_list_files_latest_version_srvy(self, t_start):
        # One file per day, several versions of one of them: only the latest
        with tempfile.TemporaryDirectory() as root:
            self._touch(
                root,
                "mms1/fgm/srvy/l2/2019/09",
                [
                    "mms1_fgm_srvy_l2_20190913_v5.211.0.cdf",
                    "mms1_fgm_srvy_l2_20190914_v5.86.0.cdf",
                    "mms1_fgm_srvy_l2_20190914_v5.211.0.cdf",
                    "mms1_fgm_srvy_l2_20190914_v5.9.0.cdf",
                    "mms1_fgm_srvy_l2_20190915_v5.211.0.cdf",
                ],
            )
            var = {"inst": "fgm", "tmmode": "srvy", "lev": "l2", "dtype": ""}
            tint = [t_start, "2019-09-14T08:11:00"]
            result = mms.list_files(tint, 1, var, root)

        self.assertListEqual(
            [os.path.basename(f) for f in result],
            ["mms1_fgm_srvy_l2_20190914_v5.211.0.cdf"],
        )

    def test_list_files_eis_reprocessed(self):
        # EIS: the reprocessed files first, then the latest version
        with tempfile.TemporaryDirectory() as root:
            self._touch(
                root,
                "mms1/epd-eis/srvy/l2/extof/2015/10",
                [
                    "mms1_epd-eis_srvy_l2_extof_20151016_v2.1.100.cdf",
                    "mms1_epd-eis_srvy_l2_extof_20151016_v3.0.0.cdf",
                    "mms1_epd-eis_srvy_l2_extof_20151016_v2.1.101.cdf",
                ],
            )
            var = {"inst": "epd-eis", "tmmode": "srvy", "lev": "l2", "dtype": "extof"}
            tint = ["2015-10-16T13:00:00", "2015-10-16T14:00:00"]
            result = mms.list_files(tint, 1, var, root)

        self.assertListEqual(
            [os.path.basename(f) for f in result],
            ["mms1_epd-eis_srvy_l2_extof_20151016_v2.1.101.cdf"],
        )

    def test_list_files_brst_segments(self):
        # Segments starting in the interval and the one covering its start,
        # latest versions only, in time order
        with tempfile.TemporaryDirectory() as root:
            self._touch(
                root,
                "mms1/fpi/brst/l2/des-moms/2019/09/14",
                [
                    "mms1_fpi_brst_l2_des-moms_20190914074923_v3.4.0.cdf",
                    "mms1_fpi_brst_l2_des-moms_20190914075223_v3.3.0.cdf",
                    "mms1_fpi_brst_l2_des-moms_20190914075223_v3.4.0.cdf",
                    "mms1_fpi_brst_l2_des-moms_20190914075523_v3.4.0.cdf",
                    "mms1_fpi_brst_l2_des-moms_20190914080023_v3.4.0.cdf",
                    "mms1_fpi_brst_l2_des-moms_20190914081223_v3.4.0.cdf",
                ],
            )
            var = {"inst": "fpi", "tmmode": "brst", "lev": "l2", "dtype": "des-moms"}
            tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]
            result = mms.list_files(tint, 1, var, root)

        self.assertListEqual(
            [os.path.basename(f) for f in result],
            [
                "mms1_fpi_brst_l2_des-moms_20190914075223_v3.4.0.cdf",
                "mms1_fpi_brst_l2_des-moms_20190914075523_v3.4.0.cdf",
                "mms1_fpi_brst_l2_des-moms_20190914080023_v3.4.0.cdf",
            ],
        )

    def test_list_files_brst_across_midnight(self):
        # A segment starting at 23:59 the day before covers the start of the
        # interval: it is in the previous day directory, which is listed
        with tempfile.TemporaryDirectory() as root:
            self._touch(
                root,
                "mms1/fgm/brst/l2/2017/07/11",
                ["mms1_fgm_brst_l2_20170711235900_v5.87.0.cdf"],
            )
            self._touch(
                root,
                "mms1/fgm/brst/l2/2017/07/12",
                ["mms1_fgm_brst_l2_20170712000500_v5.87.0.cdf"],
            )
            var = {"inst": "fgm", "tmmode": "brst", "lev": "l2", "dtype": ""}
            result_start = mms.list_files(
                ["2017-07-12T00:00:30", "2017-07-12T00:01:00"], 1, var, root
            )
            result_both = mms.list_files(
                ["2017-07-12T00:00:30", "2017-07-12T00:06:00"], 1, var, root
            )

        self.assertListEqual(
            [os.path.basename(f) for f in result_start],
            ["mms1_fgm_brst_l2_20170711235900_v5.87.0.cdf"],
        )
        self.assertListEqual(
            [os.path.basename(f) for f in result_both],
            [
                "mms1_fgm_brst_l2_20170711235900_v5.87.0.cdf",
                "mms1_fgm_brst_l2_20170712000500_v5.87.0.cdf",
            ],
        )

    def test_list_files_month_boundary(self):
        # A file starting on the last evening of the previous month (in the
        # previous month directory) covers the start of the interval
        with tempfile.TemporaryDirectory() as root:
            self._touch(
                root,
                "mms1/fpi/fast/l2/dis-moms/2017/06",
                ["mms1_fpi_fast_l2_dis-moms_20170630230000_v3.4.0.cdf"],
            )
            var = {"inst": "fpi", "tmmode": "fast", "lev": "l2", "dtype": "dis-moms"}
            tint = ["2017-07-01T00:10:00", "2017-07-01T00:20:00"]
            result = mms.list_files(tint, 1, var, root)

        self.assertListEqual(
            [os.path.basename(f) for f in result],
            ["mms1_fpi_fast_l2_dis-moms_20170630230000_v3.4.0.cdf"],
        )

    def test_list_files_walks_each_directory_once(self):
        # The month directory of survey data is walked once
        with tempfile.TemporaryDirectory() as root:
            self._touch(
                root,
                "mms1/fgm/srvy/l2/2019/09",
                ["mms1_fgm_srvy_l2_20190912_v5.211.0.cdf"],
            )
            var = {"inst": "fgm", "tmmode": "srvy", "lev": "l2", "dtype": ""}
            tint = ["2019-09-10T00:00:00", "2019-09-15T00:00:00"]

            with mock.patch("os.walk", wraps=os.walk) as walk:
                result = mms.list_files(tint, 1, var, root)

        self.assertEqual(walk.call_count, 1)
        self.assertListEqual(
            [os.path.basename(f) for f in result],
            ["mms1_fgm_srvy_l2_20190912_v5.211.0.cdf"],
        )

    @data(
        ("2019-09-14T07:53:43", 1),
        ("2019-09-14T07:53:43.000000001", 2),
        ("2019-09-14T07:53:43.500", 2),
        ("2019-09-14T07:53:44", 2),
    )
    @unpack
    def test_list_files_end_fraction(self, t_end, n_files):
        # A file starting in the last fraction of a second of the interval is
        # listed (the end is not cut to the second below)
        names = [
            "mms1_fgm_brst_l2_20190914075000_v5.214.0.cdf",
            "mms1_fgm_brst_l2_20190914075343_v5.214.0.cdf",
        ]
        with tempfile.TemporaryDirectory() as root:
            self._touch(root, "mms1/fgm/brst/l2/2019/09/14", names)
            var = {"inst": "fgm", "tmmode": "brst", "lev": "l2", "dtype": ""}
            tint = ["2019-09-14T07:53:00", t_end]
            result = mms.list_files(tint, 1, var, root)

        self.assertListEqual([os.path.basename(f) for f in result], names[:n_files])

    def test_list_files_end_fraction_next_day(self):
        # A file starting at midnight, before an end a fraction of a second
        # after: the day directory of the end is listed
        with tempfile.TemporaryDirectory() as root:
            self._touch(
                root,
                "mms1/fgm/brst/l2/2019/09/15",
                ["mms1_fgm_brst_l2_20190915000000_v5.214.0.cdf"],
            )
            var = {"inst": "fgm", "tmmode": "brst", "lev": "l2", "dtype": ""}
            tint = ["2019-09-14T23:59:00", "2019-09-15T00:00:00.5"]
            result = mms.list_files(tint, 1, var, root)

        self.assertListEqual(
            [os.path.basename(f) for f in result],
            ["mms1_fgm_brst_l2_20190915000000_v5.214.0.cdf"],
        )

    def test_list_files_config_path(self):
        # Without data_path, the local path of the MMS configuration; other
        # file names are ignored; the spacecraft as int or str
        module = sys.modules["pyrfu.mms.list_files"]
        name = "mms2_fgm_srvy_l2_20190914_v5.211.0.cdf"
        with tempfile.TemporaryDirectory() as root:
            self._touch(
                root,
                "mms2/fgm/srvy/l2/2019/09",
                [name, f"{name}.part", "readme.txt", f"mms1{name[4:]}"],
            )
            var = {"inst": "fgm", "tmmode": "srvy", "lev": "l2", "dtype": None}
            tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]
            with mock.patch.object(
                module, "_read_config", return_value={"local": root}
            ):
                results = [mms.list_files(tint, mms_id, var) for mms_id in [2, "2"]]

        for result in results:
            self.assertListEqual([os.path.basename(f) for f in result], [name])

    def test_list_files_input(self):
        var = {"inst": "fgm", "tmmode": "srvy", "lev": "l2", "dtype": ""}
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]
        name = "mms1_fgm_srvy_l2_20190914_v5.211.0.cdf"
        with tempfile.TemporaryDirectory() as root:
            # The forms of time_clip
            self._touch(root, "mms1/fgm/srvy/l2/2019/09", [name])
            expected = mms.list_files(tint, 1, var, root)
            self.assertEqual([os.path.basename(f) for f in expected], [name])

            for form_name, form in _tint_forms(tint).items():
                with self.subTest(form=form_name):
                    self.assertListEqual(mms.list_files(form, 1, var, root), expected)

            # Other types
            for form in [[0, 1], tint[0]]:
                with self.subTest(tint=form), self.assertRaises(TypeError):
                    mms.list_files(form, 1, var, root)

    def test_list_files_missing_path(self):
        # FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            mms.list_files(TEST_TINT, 1, mms.tokenize("b_gse_fgm_srvy_l2"), "/bazinga")


class _FakeSdcResponse:
    def __init__(self, files, error=None):
        self.files, self.error = files, error

    def raise_for_status(self):
        if self.error is not None:
            raise self.error

    def json(self):
        return {"files": self.files}


class _FakeSdcSession:
    # Records the requests and answers with a canned SDC file listing
    def __init__(self, files, error=None):
        self.response = _FakeSdcResponse(files, error)
        self.urls = []

    def get(self, url, **kwargs):
        self.urls.append(url)
        return self.response


def _sdc_query(url):
    parsed = urllib.parse.urlparse(url)
    return parsed.path, {
        k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()
    }


def _sdc_science_file(file_name):
    return {"file_name": file_name, "timetag": "2019-09-15T00:00:00", "file_size": 1}


_SDC_URL = "https://lasp.colorado.edu/mms/sdc/public/files/api/v1/"


class ListFilesSdcTestCase(unittest.TestCase):
    # Offline: the SDC session is replaced by a fake one

    def _list(self, tint, mms_id, var_str, files, error=None):
        module = importlib.import_module("pyrfu.mms.list_files_sdc")
        session = _FakeSdcSession(files, error)
        with mock.patch.object(
            module, "_login_lasp", return_value=(session, {}, _SDC_URL)
        ):
            result = module.list_files_sdc(tint, mms_id, mms.tokenize(var_str))
        return result, session

    def test_list_files_sdc_request(self):
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]
        for var_str, descriptor in [
            ("b_gse_fgm_brst_l2", None),
            ("pdi_fpi_brst_l2", "dis-dist"),
        ]:
            _, session = self._list(tint, 2, var_str, [])
            path, query = _sdc_query(session.urls[0])
            self.assertTrue(path.endswith("file_info/science"))
            # The base URL ends with "/": no ".../v1//file_info"
            self.assertNotIn("//", path)
            self.assertEqual(query.get("descriptor"), descriptor)
            expected = {
                "start_date": "2019-09-14",
                "end_date": "2019-09-14-08-10-59",
                "sc_id": "mms2",
                "instrument_id": var_str.split("_")[-3],
                "data_rate_mode": "brst",
                "data_level": "l2",
            }
            self.assertDictEqual({k: query[k] for k in expected}, expected)

    def test_list_files_sdc_tint_forms(self):
        # The forms of time_clip: the same query and files
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]
        names = [
            f"mms2_fgm_brst_l2_20190914{t}_v5.215.0.cdf"
            for t in ["074523", "075223", "080023"]
        ]
        files = [_sdc_science_file(n) for n in names]
        expected, session = self._list(tint, 2, "b_gse_fgm_brst_l2", files)
        self.assertEqual(len(expected), 2)

        for name, form in _tint_forms(tint).items():
            with self.subTest(form=name):
                result, form_session = self._list(form, 2, "b_gse_fgm_brst_l2", files)
                self.assertListEqual(result, expected)
                self.assertListEqual(form_session.urls, session.urls)

        with self.assertRaises(TypeError):
            self._list([0, 1], 2, "b_gse_fgm_brst_l2", files)

    def test_list_files_sdc_files(self):
        # From the file starting before the interval, sorted in time, with
        # their download URLs; other file names are ignored
        names = [
            f"mms2_fgm_brst_l2_20190914{t}_v5.215.0.cdf"
            for t in ["080023", "074523", "075523", "075223"]
        ]
        others = ["readme.txt", f"{names[0]}.part"]
        files = [_sdc_science_file(n) for n in names + others]
        result, _ = self._list(
            ["2019-09-14T07:54:00", "2019-09-14T08:11:00"],
            2,
            "b_gse_fgm_brst_l2",
            files,
        )

        expected = [names[3], names[2], names[0]]
        self.assertListEqual([file["file_name"] for file in result], expected)
        self.assertListEqual(
            [file["url"] for file in result],
            [f"{_SDC_URL}download/science?file={name}" for name in expected],
        )

    @unittest.skipUnless(hasattr(time, "tzset"), "time.tzset (POSIX only)")
    def test_list_files_sdc_utc(self):
        # The file times in UTC whatever the time zone of the computer: in time
        # order, none left out, on the night of a change to summer time
        # (02:00-03:00 doesn't exist in Stockholm on 26 Mar 2017)
        names = [
            f"mms1_fgm_brst_l2_20170326{t}_v5.1.0.cdf"
            for t in ["013000", "020000", "023000", "030500", "033000"]
        ]
        files = [_sdc_science_file(n) for n in names]
        tz_before = os.environ.get("TZ")

        def _restore():
            if tz_before is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = tz_before
            time.tzset()

        self.addCleanup(_restore)

        for tz_name in ["UTC", "Europe/Stockholm", "America/New_York"]:
            os.environ["TZ"] = tz_name
            time.tzset()
            with self.subTest(tz=tz_name):
                result, _ = self._list(
                    ["2017-03-26T02:40:00", "2017-03-26T03:10:00"],
                    1,
                    "b_gse_fgm_brst_l2",
                    files,
                )
                self.assertListEqual([file["file_name"] for file in result], names[2:])

    def test_list_files_sdc_end_fraction(self):
        # The query ends at the last second at or before which a file starting
        # before the end of the interval starts (an end in the last fraction of
        # a second keeps the file starting then)
        for t_end, end_date in [
            ("2019-09-14T08:11:00", "2019-09-14-08-10-59"),
            ("2019-09-14T08:11:00.000000001", "2019-09-14-08-11-00"),
            ("2019-09-14T08:11:00.500", "2019-09-14-08-11-00"),
        ]:
            tint = ["2019-09-14T07:54:00.5", t_end]
            _, session = self._list(tint, 1, "b_gse_fgm_brst_l2", [])
            _, query = _sdc_query(session.urls[0])
            self.assertEqual(query["start_date"], "2019-09-14")
            self.assertEqual(query["end_date"], end_date)

    def test_list_files_sdc_unsafe_names(self):
        # A name from the SDC with a separator (/ or \) would be written
        # outside the data folder: refused
        for name in [
            "mms2_fgm/../../../x_20190914075223_v5.215.0.cdf",
            r"mms2_fgm\..\..\..\x_20190914075223_v5.215.0.cdf",
        ]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "Invalid file name"):
                    self._list(
                        ["2019-09-14T07:54:00", "2019-09-14T08:11:00"],
                        2,
                        "b_gse_fgm_brst_l2",
                        [_sdc_science_file(name)],
                    )

    def test_list_files_sdc_http_error(self):
        with self.assertRaises(requests.exceptions.HTTPError):
            self._list(
                TEST_TINT,
                1,
                "b_gse_fgm_srvy_l2",
                [],
                requests.exceptions.HTTPError("500"),
            )


class ListFilesAncillarySdcTestCase(unittest.TestCase):
    # Offline, as ListFilesSdcTestCase

    def test_list_files_ancillary_sdc(self):
        module = importlib.import_module("pyrfu.mms.list_files_ancillary_sdc")
        name = "MMS3_DEFEPH_2019257_2019258.V01"
        session = _FakeSdcSession([{"file_name": name}])
        with mock.patch.object(
            module, "_login_lasp", return_value=(session, {}, _SDC_URL)
        ):
            result = module.list_files_ancillary_sdc(
                ["2019-09-14T07:54:00", "2019-09-14T08:11:00"], 3, "defeph"
            )

        path, query = _sdc_query(session.urls[0])
        self.assertTrue(path.endswith("file_info/ancillary"))
        # The base URL ends with "/": no ".../v1//file_info"
        self.assertNotIn("//", path)
        self.assertDictEqual(
            {k: query[k] for k in ["start_date", "end_date", "sc_id", "product"]},
            {
                "start_date": "2019-09-13",
                "end_date": "2019-09-15",
                "sc_id": "mms3",
                "product": "defeph",
            },
        )
        self.assertListEqual(
            result,
            [{"file_name": name, "url": f"{_SDC_URL}download/ancillary?file={name}"}],
        )

    def test_list_files_ancillary_sdc_unsafe_names(self):
        # A name with a separator, a drive (Windows) or ".." would be written
        # outside the data folder: refused
        module = importlib.import_module("pyrfu.mms.list_files_ancillary_sdc")
        for name in [
            "../MMS3_DEFEPH_2019257_2019258.V01",
            r"..\MMS3_DEFEPH_2019257_2019258.V01",
            "C:MMS3_DEFEPH_2019257_2019258.V01",
            "..",
        ]:
            session = _FakeSdcSession([{"file_name": name}])
            with (
                self.subTest(name=name),
                mock.patch.object(
                    module, "_login_lasp", return_value=(session, {}, _SDC_URL)
                ),
                self.assertRaisesRegex(ValueError, "Invalid file name"),
            ):
                module.list_files_ancillary_sdc(
                    ["2019-09-14T07:54:00", "2019-09-14T08:11:00"], 3, "defeph"
                )

    def test_list_files_ancillary_sdc_tint_forms(self):
        # The forms of time_clip: the same query
        module = importlib.import_module("pyrfu.mms.list_files_ancillary_sdc")
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]
        urls = {}
        for name, form in {"list": tint, **_tint_forms(tint)}.items():
            session = _FakeSdcSession([])
            with mock.patch.object(
                module, "_login_lasp", return_value=(session, {}, _SDC_URL)
            ):
                module.list_files_ancillary_sdc(form, 3, "defeph")
            urls[name] = session.urls

        for name, form_urls in urls.items():
            with self.subTest(form=name):
                self.assertListEqual(form_urls, urls["list"])

    def test_list_files_ancillary_sdc_defq(self):
        # One file for the four spacecraft: sc_id=mms (with mms3, no file)
        module = importlib.import_module("pyrfu.mms.list_files_ancillary_sdc")
        session = _FakeSdcSession([{"file_name": "MMS_DEFQ_2019257_2019258.V00"}])
        with mock.patch.object(
            module, "_login_lasp", return_value=(session, {}, _SDC_URL)
        ):
            module.list_files_ancillary_sdc(
                ["2019-09-14T07:54:00", "2019-09-14T08:11:00"], 3, "defq"
            )

        _, query = _sdc_query(session.urls[0])
        self.assertEqual(query["sc_id"], "mms")
        self.assertEqual(query["product"], "defq")


@pytest.mark.network
@unittest.skipUnless(
    os.environ.get("PYRFU_NETWORK_TESTS"), "set PYRFU_NETWORK_TESTS=1 to run"
)
class SdcNetworkTestCase(unittest.TestCase):
    # Real queries to the public MMS SDC, with a temporary public
    # configuration (never the user's configuration or keyring)

    def setUp(self):
        module = importlib.import_module("pyrfu.mms.list_files_sdc")
        config_dir = tempfile.TemporaryDirectory()
        self.addCleanup(config_dir.cleanup)
        path = os.path.join(config_dir.name, "config.json")
        ConfigCacheTestCase._write_config(path, "sdc", rights="public")
        patch = mock.patch.object(
            sys.modules["pyrfu.mms.db_init"], "MMS_CFG_PATH", path
        )
        patch.start()
        self.addCleanup(patch.stop)
        module._login_lasp_cached.cache_clear()
        self.addCleanup(module._login_lasp_cached.cache_clear)

    def test_list_files_sdc_public(self):
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]
        for var_str in ["b_gse_fgm_srvy_l2", "pdi_fpi_brst_l2"]:
            result = mms.list_files_sdc(tint, 1, mms.tokenize(var_str))
            self.assertGreater(len(result), 0)
            self.assertTrue(all("url" in file for file in result))

        result = mms.list_files_ancillary_sdc(tint, 1, "defeph")
        self.assertGreater(len(result), 0)

    def test_load_ancillary_defq_public(self):
        # One file for the four spacecraft (MMS_DEFQ_*), every 30 s
        tint = ["2019-09-14T07:54:00", "2019-09-14T08:11:00"]
        result = mms.load_ancillary("defq", tint, 1, False, source="sdc")
        self.assertEqual(len(result.time), 34)
        self.assertTrue(np.all((result.q.data > 0) & (result.q.data <= 1)))


# DEFEPH layout (MMS1_DEFEPH_2019257_2019258.V01): 14 header lines, no footer
_DEFEPH_HEADER = [
    "Definitive Orbit Ephemeris",
    "Spacecraft = MMS1",
    "StartTime = 2019-257/00:05:52.907 UTC  (MMS TAI: 22536.004512812)",
    "StopTime = 2019-258/00:14:22.907 UTC  (MMS TAI: 22537.010415590)",
    "MMS TAI Reference Epoch = 1958-001/00:00:00 UTC",
    "CentralBody = Earth",
    "ReferenceFrame = Mean of J2000",
    "PrincipalPlane = Equatorial",
    "Project = DefEphemReFormat.m",
    "Source = FDGSS OPS",
    "FileCreationDate = Sep 16 2019 09:45:07.912 UTC",
    "",
    "Epoch (UTC)   Epoch MMS TAI   X   Y   Z   VX   VY   VZ   Mass",
    "                              Km  Km  Km  Km/Sec  Km/Sec  Km/Sec  Kg",
]

_DEFEPH_ROWS = [
    "2019-257/00:05:52.907   22536.004512812   -10539.488308885   2267.641774990"
    "   2762.979162558   -3.379702093   -7.150985755   2.233656130",
    "2019-257/00:06:22.907   22536.004860035   -10639.511569375   2052.828069429"
    "   2829.628149301   -3.288657503   -7.169561589   2.209589514",
    "2019-257/00:06:52.907   22536.005207257   -10736.816612409   1837.489793072"
    "   2895.553467478   -3.198497883   -7.185972813   2.185417405",
]

# DEFATT layout (MMS1_DEFATT_2019257_2019258.V00): 49 header lines (up to the
# COMMENT line with the column names) and a DATA_STOP footer
_DEFATT_ROWS = [
    "2019-257T00:00:00.012 1947110437.012  0.09800 -0.18260  0.80379  0.55765 "
    "-0.026  0.026 18.302 300.435 263.470  66.080 300.430 263.384  65.97 "
    "300.435 263.384 65.970 300.435 0.005  EKF",
    "2019-257T00:00:00.562 1947110437.562  0.08149 -0.19048  0.84953  0.48516 "
    "-0.025  0.027 18.301 310.481 263.431  66.086 310.476 263.386  65.97 "
    "310.481 263.386 65.970 310.481 0.005  EKF",
]


# DEFQ layout (MMS_DEFQ_2017187_2017188.V00, one file for the four
# spacecraft): 11 header lines, a maneuver flag column that is empty in the
# files checked, and "No data exists" for a day without data
# (MMS_DEFQ_2017275_2017276.V00)
_DEFQ_HEADER = [
    "Definitive Tetrahedron Quality Factor",
    "StartTime = 2017-187/00:05:53.151 UTC  (MMS TAI: 21736.004515637)",
    "StopTime = 2017-188/00:14:23.151 UTC  (MMS TAI: 21737.010418414)",
    "MMS TAI Reference Epoch = 1958-001/00:00:00 UTC",
    "Ephemeris Set = MMS1_DEFEPH_2017187_2017188.V01, "
    "MMS2_DEFEPH_2017187_2017188.V01,",
    "MMS3_DEFEPH_2017187_2017188.V01, MMS4_DEFEPH_2017187_2017188.V01",
    "Project = PPFA_ProductGeneration_QualityFactor.m",
    "Source = FDGSS OPS",
    "FileCreationDate = Jul 10 2017 13:26:50.074 UTC",
    " ",
    "Epoch (UTC)              Epoch MMS TAI     Q        Scale      Maneuver Flag",
]

_DEFQ_ROWS = [
    "2017-187/13:50:23.151    21736.577085081   0.927    20                      ",
    "2017-187/13:50:53.151    21736.577432303   0.927    20                      ",
    "2017-187/13:51:23.151    21736.577779525   0.927    20                      ",
]


class LoadAncillaryTestCase(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = root.name
        self.tint = ["2019-09-14T00:00:00", "2019-09-14T01:00:00"]

    def _write(self, product, file_name, lines, sc_name="mms1"):
        path = os.path.join(self.root, "ancillary", sc_name, product)
        os.makedirs(path, exist_ok=True)

        with open(os.path.join(path, file_name), "w", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")

    def test_load_ancillary_defeph(self):
        # Without footer, the last sample is data
        self._write(
            "defeph",
            "MMS1_DEFEPH_2019257_2019258.V01",
            _DEFEPH_HEADER + _DEFEPH_ROWS,
        )
        result = mms.load_ancillary("defeph", self.tint, 1, False, self.root, "local")

        self.assertEqual(len(result.time), 3)
        self.assertEqual(
            result.time.data[-1], np.datetime64("2019-09-14T00:06:52.907", "ns")
        )
        np.testing.assert_allclose(
            result.x.data, [-10539.488308885, -10639.511569375, -10736.816612409]
        )
        # The units of the header
        self.assertEqual(result.epoch_mms_tai.attrs["UNITS"], "d")
        self.assertEqual(result.x.attrs["UNITS"], "km")
        self.assertEqual(result.vz.attrs["UNITS"], "km/s")

    def test_load_ancillary_tint_forms(self):
        # The forms of time_clip (a tuple, datetime.datetime and a time series)
        self._write(
            "defeph",
            "MMS1_DEFEPH_2019257_2019258.V01",
            _DEFEPH_HEADER + _DEFEPH_ROWS,
        )
        expected = mms.load_ancillary("defeph", self.tint, 1, False, self.root, "local")
        for name, form in _tint_forms(self.tint).items():
            with self.subTest(form=name):
                result = mms.load_ancillary(
                    "defeph", form, 1, False, self.root, "local"
                )
                xr.testing.assert_identical(result, expected)

    def test_load_ancillary_defatt(self):
        # The DATA_STOP footer is not data
        header = ["META_START"] * 48 + ["COMMENT   Time (UTC)    Elapsed Sec"]
        self._write(
            "defatt",
            "MMS1_DEFATT_2019257_2019258.V00",
            header + _DEFATT_ROWS + ["DATA_STOP"],
        )
        result = mms.load_ancillary("defatt", self.tint, 1, False, self.root, "local")

        self.assertEqual(len(result.time), 2)
        np.testing.assert_allclose(result.z_dec.data, [66.080, 66.086])
        self.assertEqual(result.elapsed_sec.attrs["UNITS"], "s")
        self.assertEqual(result.qc.attrs["UNITS"], "")
        self.assertEqual(result.wz.attrs["UNITS"], "deg/s")
        self.assertEqual(result.z_dec.attrs["UNITS"], "deg")
        self.assertEqual(result.nut.attrs["UNITS"], "deg")
        self.assertNotIn("UNITS", result.qf.attrs)

    def test_load_ancillary_defatt_repeats_and_overlap(self):
        # DEFATT repeats times by design and consecutive files overlap: the
        # times are strictly increasing, with the last of the repeated rows of
        # a file and, in an overlap, the earlier file, as irfu-matlab
        # (mms_load_ancillary, mms_db)
        def row(time, z_dec):
            return (
                _DEFATT_ROWS[0]
                .replace("2019-257T00:00:00.012", time)
                .replace("66.080", z_dec)
            )

        header = ["META_START"] * 48 + ["COMMENT   Time (UTC)    Elapsed Sec"]
        self._write(
            "defatt",
            "MMS1_DEFATT_2019256_2019257.V00",
            header
            + [
                row("2019-256T23:59:59.000", "1.000"),
                row("2019-257T00:00:00.012", "1.500"),
                row("2019-257T00:00:00.012", "2.000"),
            ]
            + ["DATA_STOP"],
        )
        self._write(
            "defatt",
            "MMS1_DEFATT_2019257_2019258.V00",
            header
            + [
                row("2019-257T00:00:00.012", "3.000"),
                row("2019-257T00:00:00.562", "4.000"),
            ]
            + ["DATA_STOP"],
        )
        tint = ["2019-09-13T23:00:00", "2019-09-14T01:00:00"]
        result = mms.load_ancillary("defatt", tint, 1, False, self.root, "local")

        expected_time = np.array(
            [
                "2019-09-13T23:59:59.000",
                "2019-09-14T00:00:00.012",
                "2019-09-14T00:00:00.562",
            ],
            dtype="datetime64[ns]",
        )
        np.testing.assert_array_equal(result.time.data, expected_time)
        np.testing.assert_allclose(result.z_dec.data, [1.0, 2.0, 4.0])

    def test_load_ancillary_no_file(self):
        with self.assertRaises(FileNotFoundError):
            mms.load_ancillary("defeph", self.tint, 1, False, self.root, "local")

    def test_load_ancillary_defq(self):
        # One file for the four spacecraft: the same for any mms_id; the
        # maneuver flag is NaN, or its value when set
        rows = _DEFQ_ROWS[:2] + [_DEFQ_ROWS[2].rstrip() + "     1"]
        self._write("defq", "MMS_DEFQ_2017187_2017188.V00", _DEFQ_HEADER + rows, "mms")
        tint = ["2017-07-06T13:50:00", "2017-07-06T13:55:00"]

        for mms_id in range(1, 5):
            result = mms.load_ancillary("defq", tint, mms_id, False, self.root, "local")

            np.testing.assert_allclose(result.q.data, 0.927)
            np.testing.assert_allclose(
                result.epoch_mms_tai.data[0], 21736.577085081, rtol=1e-15
            )
            np.testing.assert_array_equal(result.scale.data, 20)
            np.testing.assert_array_equal(
                result.maneuver_flag.data, [np.nan, np.nan, 1]
            )
            self.assertEqual(
                result.time.data[0], np.datetime64("2017-07-06T13:50:23.151", "ns")
            )
            self.assertEqual(result.q.attrs["UNITS"], "")
            self.assertEqual(result.scale.attrs["UNITS"], "km")

        with self.assertRaisesRegex(FileNotFoundError, "for MMS in"):
            mms.load_ancillary("defq", self.tint, 1, False, self.root, "local")

    def test_load_ancillary_defq_no_data(self):
        # A day without data: no row
        self._write(
            "defq",
            "MMS_DEFQ_2017275_2017276.V00",
            _DEFQ_HEADER + ["No data exists"],
            "mms",
        )
        tint = ["2017-10-02T12:00:00", "2017-10-02T12:05:00"]
        result = mms.load_ancillary("defq", tint, 1, False, self.root, "local")

        self.assertEqual(len(result.time), 0)
        self.assertListEqual(
            list(result.data_vars), ["epoch_mms_tai", "q", "scale", "maneuver_flag"]
        )

    def test_load_ancillary_unsupported(self):
        for product in ["predatt", "predeph", "bazinga"]:
            with self.assertRaisesRegex(ValueError, "not supported"):
                mms.load_ancillary(product, self.tint, 1, False, self.root, "local")

    # From the SDC (mocked listing and session)
    _DEFATT_HEADER = ["META_START"] * 48 + ["COMMENT   Time (UTC)    Elapsed Sec"]

    @staticmethod
    def _sdc_file(name, start, end):
        return {
            "file_name": name,
            "url": f"url/{name}",
            "start_date": start,
            "end_date": end,
        }

    def _sdc(self, files, contents, status_error=None):
        module = importlib.import_module("pyrfu.mms.load_ancillary")
        responses = {}

        for file, content in zip(files, contents):
            response = mock.MagicMock(content=content.encode())
            if status_error:
                response.raise_for_status.side_effect = status_error
            responses[file["url"]] = response

        session = mock.MagicMock()
        session.get.side_effect = lambda url, **kwargs: responses[url]

        for name, value in [
            ("list_files_ancillary_sdc", files),
            ("_login_lasp", (session, {}, "")),
        ]:
            patch = mock.patch.object(module, name, return_value=value)
            patch.start()
            self.addCleanup(patch.stop)

        return session

    def _defatt_files(self):
        # The day before (no row in tint), the day of tint, the day after
        day = "\n".join(self._DEFATT_HEADER + _DEFATT_ROWS + ["DATA_STOP"]) + "\n"
        before = day.replace("2019-257T", "2019-256T")
        files = [
            self._sdc_file(
                "MMS1_DEFATT_2019256_2019257.V00",
                "2019-09-13T00:00:00",
                "2019-09-14T00:00:00",
            ),
            self._sdc_file(
                "MMS1_DEFATT_2019257_2019258.V00",
                "2019-09-14T00:00:00",
                "2019-09-15T00:00:00",
            ),
            self._sdc_file(
                "MMS1_DEFATT_2019258_2019259.V00",
                "2019-09-15T00:00:00",
                "2019-09-16T00:00:00",
            ),
        ]
        return files, [before, day, day]

    def test_load_ancillary_sdc(self):
        # Read in memory from the SDC: as the same local file, and only the
        # files covering tint (here near midnight: also the day before)
        files, contents = self._defatt_files()
        session = self._sdc(files, contents)
        self._write("defatt", files[1]["file_name"], contents[1].splitlines())
        local = mms.load_ancillary("defatt", self.tint, 1, False, self.root, "local")

        for source in ["sdc", "aws"]:
            session.get.reset_mock()

            with self.assertLogs("pyrfu.mms.load_ancillary", "INFO") as logs:
                result = mms.load_ancillary("defatt", self.tint, 1, source=source)

            self.assertEqual(
                any("No ancillary files on AWS" in line for line in logs.output),
                source == "aws",
            )

            xr.testing.assert_identical(result, local)
            self.assertListEqual(
                [call.args[0] for call in session.get.call_args_list],
                [files[0]["url"], files[1]["url"]],
            )

    def test_load_ancillary_sdc_cache(self):
        # Listed and read once from the SDC, then from the cache, in the layout
        # of the local ancillary files
        module = importlib.import_module("pyrfu.mms.load_ancillary")
        cache = importlib.import_module("pyrfu.mms._internal.cache")
        settings = {"enabled": True, "size": 1e9, "max_age": 4.0}
        settings["dir"] = os.path.join(self.root, "cache")
        files, contents = self._defatt_files()
        session = self._sdc(files, contents)

        with mock.patch.object(cache, "_read_config", return_value={"cache": settings}):
            results = [
                mms.load_ancillary("defatt", self.tint, 1, False, source="sdc")
                for _ in range(2)
            ]

        xr.testing.assert_identical(*results)
        self.assertEqual(module.list_files_ancillary_sdc.call_count, 1)
        self.assertEqual(session.get.call_count, 2)
        self.assertTrue(
            os.path.exists(
                os.path.join(
                    settings["dir"],
                    "sdc",
                    "ancillary",
                    "mms1",
                    "defatt",
                    files[1]["file_name"],
                )
            )
        )

    def test_load_ancillary_sdc_files(self):
        # The files covering tint (with a day on their end, as
        # list_files_ancillary: the names give dates only), the latest version
        # of each, in time order
        module = importlib.import_module("pyrfu.mms.load_ancillary")
        files, contents = self._defatt_files()
        newer = dict(files[1], file_name=files[1]["file_name"].replace("V00", "V01"))
        self._sdc([files[2], newer, files[1], files[0]], [contents[2]] * 4)

        for tint, expected in [
            (["2019-09-14T12:00:00", "2019-09-14T13:00:00"], [files[0], newer]),
            (["2019-09-14T00:10:00", "2019-09-14T00:20:00"], [files[0], newer]),
            (
                ["2019-09-14T23:30:00", "2019-09-15T00:30:00"],
                [files[0], newer, files[2]],
            ),
        ]:
            self.assertListEqual(module._list_files_sdc(tint, 1, "defatt"), expected)

    def test_load_ancillary_sdc_web_page(self):
        # A web page instead of the file (an error page with status 200) is
        # refused, not read as a file without rows
        files, _ = self._defatt_files()
        page = "\n<!DOCTYPE html>\n<html><body>Maintenance</body></html>\n"
        self._sdc(files, [page] * 3)

        with self.assertRaisesRegex(ValueError, "web page"):
            mms.load_ancillary("defatt", self.tint, 1, False, source="sdc")

    def test_load_ancillary_sdc_file_from_the_day_before(self):
        # Early DEFATT files cover about 16:00 to 16:00 (MMS1 2015361_2015362:
        # 2015-361T15:56 to 362T15:54): the morning of a day is in the file of
        # the day before
        def content(times):
            rows = [
                _DEFATT_ROWS[0].replace("2019-257T00:00:00.012", time) for time in times
            ]
            return "\n".join(self._DEFATT_HEADER + rows + ["DATA_STOP"]) + "\n"

        files = [
            self._sdc_file(
                "MMS1_DEFATT_2019256_2019257.V00",
                "2019-09-13T00:00:00",
                "2019-09-14T00:00:00",
            ),
            self._sdc_file(
                "MMS1_DEFATT_2019257_2019258.V00",
                "2019-09-14T00:00:00",
                "2019-09-15T00:00:00",
            ),
        ]
        before = [
            "2019-256T15:56:14.012",
            "2019-257T03:57:10.012",
            "2019-257T03:57:20.012",
        ]
        self._sdc(files, [content(before), content(["2019-257T15:49:23.062"])])
        tint = ["2019-09-14T03:57:00", "2019-09-14T03:58:00"]
        result = mms.load_ancillary("defatt", tint, 1, False, source="sdc")

        np.testing.assert_array_equal(
            result.time.data,
            np.array(
                ["2019-09-14T03:57:10.012", "2019-09-14T03:57:20.012"],
                dtype="datetime64[ns]",
            ),
        )

    def test_load_ancillary_default_source(self):
        # The default resource of the configuration (a temporary one, also for
        # the local path of the local lister)
        db_init = importlib.import_module("pyrfu.mms.db_init")
        files, contents = self._defatt_files()
        session = self._sdc(files, contents)
        self._write("defatt", files[1]["file_name"], contents[1].splitlines())

        for default, n_get in [("sdc", 2), ("aws", 2), ("local", 0)]:
            path = os.path.join(self.root, f"config_{default}.json")
            with open(path, "w", encoding="utf-8") as file:
                json.dump({"default": default, "local": self.root}, file)

            session.get.reset_mock()
            with mock.patch.object(db_init, "MMS_CFG_PATH", path):
                result = mms.load_ancillary("defatt", self.tint, 1, False)

            self.assertEqual(len(result.time), 2)
            self.assertEqual(session.get.call_count, n_get)

    def test_load_ancillary_sdc_errors(self):
        files, contents = self._defatt_files()
        self._sdc(files, contents, status_error=requests.HTTPError("404"))

        with self.assertRaises(requests.HTTPError):
            mms.load_ancillary("defatt", self.tint, 1, False, source="sdc")

        self._sdc([], [])

        with self.assertRaises(FileNotFoundError):
            mms.load_ancillary("defatt", self.tint, 1, False, source="sdc")


@ddt
class ListFilesAncillaryTestCase(unittest.TestCase):
    @data("predatt", "predeph", "predq", "defatt", "defeph", "defq")
    def test_list_files_ancillary(self, product):
        # Empty data directory, independent of the user's configuration
        with tempfile.TemporaryDirectory() as root:
            result = mms.list_files_ancillary(
                TEST_TINT, random.randint(1, 4), product, root
            )

        self.assertListEqual(result, [])

    _TINT = ["2019-09-14T07:54:00", "2019-09-14T08:00:00"]  # day 257

    @staticmethod
    def _touch(directory, names):
        os.makedirs(directory, exist_ok=True)
        for name in names:
            with open(os.path.join(directory, name), "wb"):
                pass

    @data(1, "1")
    def test_list_files_ancillary_versions(self, mms_id):
        # Files covering the interval padded by a day before, latest version of
        # each, in time order; other file names are ignored
        names = [
            "MMS1_DEFATT_2019250_2019251.V00",  # before
            "MMS1_DEFATT_2019256_2019257.V00",
            "MMS1_DEFATT_2019256_2019257.V01",
            "MMS1_DEFATT_2019257_2019258.V09",
            "MMS1_DEFATT_2019257_2019258.V10",
            "MMS1_DEFATT_2019258_2019259.V00",  # after
            "MMS1_DEFATT_2019xyz_2019258.V00",  # not a date
            "MMS1_DEFATT_2019257_2019258.V00.part",
        ]
        with tempfile.TemporaryDirectory() as root:
            self._touch(os.path.join(root, "ancillary", "mms1", "defatt"), names)
            result = mms.list_files_ancillary(self._TINT, mms_id, "defatt", root)

        self.assertListEqual(
            [os.path.basename(f) for f in result],
            ["MMS1_DEFATT_2019256_2019257.V01", "MMS1_DEFATT_2019257_2019258.V10"],
        )

    def test_list_files_ancillary_glob_characters(self):
        # A data path with glob characters (mms_data[2])
        name = "MMS_DEFQ_2019257_2019258.V00"
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = os.path.join(tmp_dir, "mms_data[2]")
            self._touch(os.path.join(root, "ancillary", "mms", "defq"), [name])
            result = mms.list_files_ancillary(self._TINT, 3, "defq", root)

        self.assertListEqual([os.path.basename(f) for f in result], [name])

    def test_list_files_ancillary_config_path(self):
        # Without data_path, the local path of the MMS configuration
        module = sys.modules["pyrfu.mms.list_files_ancillary"]
        name = "MMS2_DEFEPH_2019257_2019258.V00"
        with tempfile.TemporaryDirectory() as root:
            self._touch(os.path.join(root, "ancillary", "mms2", "defeph"), [name])
            with mock.patch.object(
                module, "_read_config", return_value={"local": root}
            ):
                result = mms.list_files_ancillary(self._TINT, 2, "defeph")

        self.assertListEqual([os.path.basename(f) for f in result], [name])

    def test_list_files_ancillary_input(self):
        name = "MMS1_DEFATT_2019257_2019258.V00"
        with tempfile.TemporaryDirectory() as root:
            # The forms of time_clip
            self._touch(os.path.join(root, "ancillary", "mms1", "defatt"), [name])
            expected = mms.list_files_ancillary(self._TINT, 1, "defatt", root)
            self.assertEqual([os.path.basename(f) for f in expected], [name])

            for form_name, form in _tint_forms(self._TINT).items():
                with self.subTest(form=form_name):
                    self.assertListEqual(
                        mms.list_files_ancillary(form, 1, "defatt", root), expected
                    )

            # Other types
            for form in [[0, 1], self._TINT[0]]:
                with self.subTest(tint=form), self.assertRaises(TypeError):
                    mms.list_files_ancillary(form, 1, "defatt", root)

    def test_list_files_ancillary_missing_path(self):
        # FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            mms.list_files_ancillary(TEST_TINT, 1, "defatt", "/bazinga")


@ddt
class VdfProjectionTestCase(unittest.TestCase):
    def test_vdf_projection_output(self):
        result = mms.vdf_projection(
            generate_vdf(64.0, 42, [32, 32, 16], energy01=True), TEST_TINT
        )
        self.assertIsInstance(result[0], np.ndarray)
        self.assertIsInstance(result[1], np.ndarray)
        self.assertIsInstance(result[2], np.ndarray)

    @staticmethod
    def _vdf():
        # Alternating energy tables (positive energies) and a phi table that
        # changes with time, so that each sample's phi is identifiable
        vdf = generate_vdf(64.0, 42, [32, 32, 16], energy01=True)
        energy0 = 10.0 * 1.3 ** np.arange(32)
        energy1 = energy0 * np.sqrt(1.3)
        vdf.attrs["energy0"], vdf.attrs["energy1"] = energy0, energy1
        vdf["energy"] = (
            ("time", "idx0"),
            np.where(vdf.attrs["esteptable"][:, None] == 1, energy1, energy0),
        )
        vdf["phi"] = (
            ("time", "idx1"),
            (np.arange(32) * 11.25)[None, :] + 0.1 * np.arange(42)[:, None],
        )
        # Without channel widths: edges halfway between the channels in log(E)
        for key in ["delta_energy_minus", "delta_energy_plus"]:
            del vdf.attrs[key]

        return vdf

    def test_vdf_projection_xyz_frame(self):
        # A time series of pyrf.xyz_frame (columns): its mean over the times
        # projected, as the matrix of its rows
        vdf = self._vdf()
        tint = list(pyrf.datetime642iso8601(vdf.time.data[[10, 21]]))
        x_vec = pyrf.ts_vec_xyz(vdf.time.data, np.tile([1.0, 1.0, 0.0], (42, 1)))
        x_vec.data[:10] = [0.0, 0.0, 1.0]  # outside tint: not used
        xyz = pyrf.xyz_frame(x_vec, [0.0, 0.0, 1.0])
        rows = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, -1.0, 0.0]])
        rows /= np.linalg.norm(rows, axis=1, keepdims=True)

        expected = mms.vdf_projection(vdf, tint, rows)
        result = mms.vdf_projection(vdf, tint, xyz)

        for res, exp in zip(result, expected):
            np.testing.assert_allclose(res, exp)

    def test_vdf_projection_phi_clipped(self):
        # With a tint that doesn't start at the first sample, psd_rebin gets
        # the phi of the samples in tint
        vdf = self._vdf()
        tint = list(pyrf.datetime642iso8601(vdf.time.data[[10, 21]]))
        module = importlib.import_module("pyrfu.mms.vdf_projection")
        with mock.patch.object(
            module, "psd_rebin", wraps=module.psd_rebin
        ) as psd_rebin:
            module._init(vdf, tint)

        expected = pyrf.time_clip(vdf.phi, tint).data
        np.testing.assert_allclose(psd_rebin.call_args.args[1], expected)

    @data(0, 1)
    def test_vdf_projection_single_time_energy_table(self, step):
        # A single time: the energy edges of its own step table
        vdf = self._vdf()
        t_id = int(np.flatnonzero(vdf.attrs["esteptable"] == step)[0])
        tint = [pyrf.datetime642iso8601(vdf.time.data[t_id])]
        energy_edges = importlib.import_module("pyrfu.mms.vdf_projection")._init(
            vdf, tint
        )[3]

        energy = vdf.attrs[f"energy{step}"]
        # Log-centred edges: the geometric mean of consecutive edges is the energy
        np.testing.assert_allclose(
            np.sqrt(energy_edges[:-1] * energy_edges[1:]), energy, rtol=1e-6
        )

    @data(0, 1)
    def test_vdf_projection_energy_widths(self, step):
        # Edges from the channel widths of the time, and the speeds of the grid
        # from them
        vdf = self._vdf()
        vdf.attrs["delta_energy_minus"] = 0.1 * vdf.energy.data
        vdf.attrs["delta_energy_plus"] = 0.2 * vdf.energy.data
        t_id = int(np.flatnonzero(vdf.attrs["esteptable"] == step)[0])
        tint = [pyrf.datetime642iso8601(vdf.time.data[t_id])]

        energy = vdf.attrs[f"energy{step}"]
        lower = 0.9 * energy
        upper = 1.2 * energy
        expected = np.hstack([lower[0], np.sqrt(upper[:-1] * lower[1:]), upper[-1]])
        module = importlib.import_module("pyrfu.mms.vdf_projection")
        np.testing.assert_allclose(module._init(vdf, tint)[3], expected, rtol=1e-6)

        v_x, v_y, _ = mms.vdf_projection(vdf, tint)
        speed = _rel_speed(expected) / 1e3
        np.testing.assert_allclose(np.hypot(v_x, v_y)[:, 0], speed, rtol=1e-6)

    def test_vdf_projection_azimuthal_means(self):
        # The mean of each azimuthal bin of the plane as the loop over the
        # bins it replaces: directions within 0.1 deg of an edge in both bins,
        # outside the elevation limit left out, NaN left out, NaN without data
        module = sys.modules["pyrfu.mms.vdf_projection"]
        rng = np.random.default_rng(3)
        dist = rng.random((5, 40, 12))
        dist[1, 3:9, 2:5] = np.nan
        dist[4] = np.nan
        elevation = rng.uniform(-np.pi / 2, np.pi / 2, (40, 12))
        plane_az = rng.uniform(0.0, 2 * np.pi, (40, 12))
        edges_az = np.linspace(0, 2 * np.pi, 9)
        plane_az[0, :4] = edges_az[3] + np.deg2rad([-0.05, 0.0, 0.05, 0.2])
        geo_elev = np.cos(elevation)
        geo_size = rng.uniform(0.5, 1.0, (40, 12))

        result = module._azimuthal_means(
            dist, elevation, 20.0, plane_az, edges_az, geo_elev, geo_size
        )

        weighted = dist * (geo_elev * geo_size)
        expected = np.full((8, 5), np.nan)
        for i_az in range(8):
            in_bin = np.abs(elevation) <= np.deg2rad(20.0)
            in_bin &= plane_az >= edges_az[i_az] - np.deg2rad(0.1)
            in_bin &= plane_az <= edges_az[i_az + 1] + np.deg2rad(0.1)
            for i_e in range(5):
                values = weighted[i_e][in_bin]
                values = values[~np.isnan(values)]
                if values.size:
                    expected[i_az, i_e] = values.mean()

        np.testing.assert_allclose(result, expected, rtol=1e-12)
        self.assertTrue(np.all(np.isnan(result[:, 4])))

    def test_vdf_projection_angle_widths(self):
        # A polar band centred 28.1 degrees from the plane, 22.5 degrees wide:
        # outside e_lim = 20 by its centre (all NaN without the widths), inside
        # by its lower part
        vdf = self._maxwellian([0.0, 0.0, 0.0])
        vdf.data.data[:] = 0.0
        vdf.data.data[:, :, :, 5] = 1.0  # theta 61.875
        tint = [pyrf.datetime642iso8601(vdf.time.data[0])]
        self.assertTrue(np.all(np.isnan(mms.vdf_projection(vdf, tint)[2])))

        vdf.attrs["delta_theta_minus"] = np.full(16, 11.25)
        vdf.attrs["delta_theta_plus"] = np.full(16, 11.25)
        vdf.attrs["delta_phi_minus"] = np.full((2, 32), 5.625)
        vdf.attrs["delta_phi_plus"] = np.full((2, 32), 5.625)
        f_mat = mms.vdf_projection(vdf, tint)[2]

        # one of the 5 polar samples (19.1 degrees) is within e_lim, in every
        # sector, averaged with the zeros of the other bands within e_lim
        self.assertTrue(np.all(np.isfinite(f_mat)))
        self.assertTrue(np.all(f_mat > 0.0))

    def test_vdf_projection_rebinned_widths(self):
        # Alternating tables rebinned over an interval: the angular widths of
        # its first time for all the rebinned times. With 96 sectors (3.75
        # degrees), azimuthal widths of +-1 degree leave a third of them empty
        vdf = self._maxwellian([400.0, 0.0, 0.0], 6, True)
        tint = list(pyrf.datetime642iso8601(vdf.time.data[[0, -1]]))
        vdf.attrs["delta_theta_minus"] = np.full(16, 5.625)
        vdf.attrs["delta_theta_plus"] = np.full(16, 5.625)
        widths = np.full((6, 32), 5.625)
        widths[1:] = 1.0

        for key in ["delta_phi_minus", "delta_phi_plus"]:
            vdf.attrs[key] = widths

        f_mat = mms.vdf_projection(vdf, tint, n_phi=96)[2]
        self.assertFalse(np.any(np.isnan(f_mat)))

        # A single time with the narrow widths
        f_mat = mms.vdf_projection(vdf, tint[1:], n_phi=96)[2]
        self.assertEqual(np.isnan(f_mat).sum(), 32 * 64)

    def test_vdf_projection_no_energy_tables(self):
        # Without energy0 and energy1: the energies of the first two times
        # (here the two tables), and those of the time for a single time (edges
        # halfway in log(E) without the channel widths)
        vdf = self._maxwellian([400.0, 0.0, 0.0], 6, True)

        for key in ["delta_energy_minus", "delta_energy_plus"]:
            del vdf.attrs[key]

        tint = list(pyrf.datetime642iso8601(vdf.time.data[[0, -1]]))
        single = list(pyrf.datetime642iso8601(vdf.time.data[[3, 3]]))
        single = pyrf.time_clip(vdf, single)
        expected = mms.vdf_projection(vdf, tint)
        del vdf.attrs["energy0"], vdf.attrs["energy1"]

        for res, exp in zip(mms.vdf_projection(vdf, tint), expected):
            np.testing.assert_array_equal(res, exp)

        del single.attrs["energy0"], single.attrs["energy1"]
        tint = [pyrf.datetime642iso8601(single.time.data[0])]
        module = importlib.import_module("pyrfu.mms.vdf_projection")
        energy_edges = module._init(single, tint)[3]
        np.testing.assert_allclose(
            np.sqrt(energy_edges[:-1] * energy_edges[1:]),
            single.energy.data[0],
            rtol=1e-6,
        )

    def test_vdf_projection_n_phi(self):
        # An isotropic EIS skymap (8 azimuths with their widths) on 32
        # sectors: all filled, with the same mean of cos(elevation) within
        # e_lim
        vdf = mms.eis_skymap(EisSkymapTestCase._ang_ang([0.0, 20.0]), to_psd=False)
        tint = [pyrf.datetime642iso8601(vdf.time.data[0])]
        v_x, v_y, f_mat = mms.vdf_projection(vdf, tint, n_phi=32)

        self.assertEqual(f_mat.shape, (32, 2))
        self.assertEqual(v_x.shape, (3, 33))
        self.assertEqual(v_y.shape, (3, 33))
        np.testing.assert_allclose(f_mat, f_mat[0, 0], rtol=1e-12)

        with self.assertRaisesRegex(ValueError, "n_phi must be at least 1"):
            mms.vdf_projection(vdf, tint, n_phi=0)

    @staticmethod
    def _maxwellian(v_kms, n_t=2, alternating=False):
        # 100 eV proton Maxwellian on FPI-like bins
        energy1 = None
        if alternating:
            energy1 = 10.0 * 3000.0 ** ((np.arange(32) + 0.5) / 31)

        vdf, _ = PsdMomentsTestCase._drifting_maxwellian(
            1.0, 100.0, v_kms, n_t=n_t, energy1=energy1
        )
        vdf.data.attrs["UNITS"] = "s^3/cm^6"
        return vdf

    @staticmethod
    def _peak(v_x, v_y, f_mat):
        # Speed (km/s) and angle (deg) of the centre of the maximum bin
        v_x_c = (v_x[:-1, :-1] + v_x[1:, :-1] + v_x[:-1, 1:] + v_x[1:, 1:]) / 4
        v_y_c = (v_y[:-1, :-1] + v_y[1:, :-1] + v_y[:-1, 1:] + v_y[1:, 1:]) / 4
        idx = np.unravel_index(np.nanargmax(f_mat.T), f_mat.T.shape)
        speed = np.hypot(v_x_c[idx], v_y_c[idx])
        return speed, np.rad2deg(np.arctan2(v_y_c[idx], v_x_c[idx]))

    @data(
        # (in-plane angle of the drift, frame with x, y, z as rows)
        (5.625, np.eye(3)),
        (5.625, np.vstack([[0, 1, 0], [0, 0, 1], [1, 0, 0]])),
        (95.625, np.vstack([[0, 1, 0], [0, 0, 1], [1, 0, 0]])),
    )
    @unpack
    def test_vdf_projection_peak(self, angle, coord_sys):
        # 400 km/s drift in the (x, y) plane of coord_sys, at an azimuthal bin
        # centre: the projection peaks there. An orthonormal frame gives no
        # warning
        coord_sys = coord_sys.astype(float)
        rad = np.deg2rad(angle)
        v_d = 400.0 * (np.cos(rad) * coord_sys[0] + np.sin(rad) * coord_sys[1])
        vdf = self._maxwellian(list(v_d))
        tint = [pyrf.datetime642iso8601(vdf.time.data[0])]

        with self.assertNoLogs(level="WARNING"):
            result = mms.vdf_projection(vdf, tint, coord_sys)

        speed, peak_angle = self._peak(*result)
        self.assertAlmostEqual(peak_angle, angle, delta=0.1)
        self.assertAlmostEqual(speed, 400.0, delta=30.0)

    @data(False, True)
    def test_vdf_projection_interval(self, alternating):
        # Intervals with one energy table or alternating tables (rebinned to 64
        # energies): the peak at the drift
        rot = np.deg2rad(5.625)
        vdf = self._maxwellian(
            [400.0 * np.cos(rot), 400.0 * np.sin(rot), 0.0], 20, alternating
        )
        tint = list(pyrf.datetime642iso8601(vdf.time.data[[0, -1]]))
        v_x, v_y, f_mat = mms.vdf_projection(vdf, tint)

        self.assertEqual(f_mat.shape[1], 64 if alternating else 32)
        speed, peak_angle = self._peak(v_x, v_y, f_mat)
        self.assertAlmostEqual(peak_angle, 5.625, delta=0.1)
        self.assertAlmostEqual(speed, 400.0, delta=30.0)

    def test_vdf_projection_species(self):
        # O+ Maxwellian with the speeds of the proton one: the same peak
        # speed. He++ (charge 2) at V is charge 1 at 2 V; without the charge
        # attribute, that of the species (2 for He++).
        vdf = self._maxwellian([400.0, 0.0, 0.0])
        m_o = 15.99491461957 * constants.atomic_mass - constants.electron_mass
        ratio = m_o / constants.proton_mass
        vdf = vdf.assign(energy=vdf.energy * ratio)
        for key in ["energy0", "energy1"]:
            vdf.attrs[key] = vdf.attrs[key] * ratio
        vdf.attrs["species"] = "oxygen+"
        tint = [pyrf.datetime642iso8601(vdf.time.data[0])]
        speed, _ = self._peak(*mms.vdf_projection(vdf, tint))
        self.assertAlmostEqual(speed, 400.0, delta=30.0)

        vdf.attrs["species"] = "helium++"
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.full(2, 20.0))
        v_2 = mms.vdf_projection(vdf, tint, sc_pot=sc_pot)[0]
        vdf.attrs["charge"] = 1
        v_1 = mms.vdf_projection(vdf, tint, sc_pot=2.0 * sc_pot)[0]
        vdf.attrs["charge"] = 2
        np.testing.assert_allclose(
            mms.vdf_projection(vdf, tint, sc_pot=sc_pot)[0], v_1, rtol=1e-12
        )
        np.testing.assert_allclose(v_2, v_1, rtol=1e-12)

        vdf.attrs["species"] = "bazinga"
        with self.assertRaisesRegex(ValueError, "Invalid species"):
            mms.vdf_projection(vdf, tint)

        # Without a species attribute, the electrons (the input is unchanged)
        vdf.attrs["species"] = "electrons"
        ref = mms.vdf_projection(vdf, tint)
        del vdf.attrs["species"]
        for out, exp in zip(mms.vdf_projection(vdf, tint), ref):
            np.testing.assert_array_equal(out, exp)
        self.assertNotIn("species", vdf.attrs)

    def test_vdf_projection_inputs(self):
        # TypeError for a DataArray, ValueError for three times; azimuths of
        # all times (1-D) as the same at every time; a frame not right handed
        # orthogonal is corrected with a warning
        vdf = self._maxwellian([400.0, 0.0, 0.0])
        tint = list(pyrf.datetime642iso8601(vdf.time.data[[0, 1]]))

        with self.assertRaises(TypeError):
            mms.vdf_projection(vdf.data, tint)

        with self.assertRaisesRegex(ValueError, "time interval"):
            mms.vdf_projection(vdf, [*tint, tint[1]])

        vdf_1d = vdf.assign(phi=("idx1", vdf.phi.data[0]))
        vdf_2d = vdf.assign(phi=(("time", "idx1"), np.tile(vdf.phi.data[0], (2, 1))))
        for out, ref in zip(
            mms.vdf_projection(vdf_1d, tint), mms.vdf_projection(vdf_2d, tint)
        ):
            np.testing.assert_allclose(out, ref)

        coord_sys = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]])
        with self.assertLogs("pyrfu.mms.vdf_projection", "WARNING") as logs:
            result = mms.vdf_projection(vdf, tint, coord_sys)
        self.assertIn("right handed", "".join(logs.output))
        for out, ref in zip(result, mms.vdf_projection(vdf, tint)):
            np.testing.assert_allclose(out, ref, atol=0.0)

    def test_vdf_projection_options(self):
        # The bin correction weights the bins near the plane; a relativistic
        # phase-space density is projected as it is (FPI one converted); the
        # spacecraft potential averaged over a time interval
        vdf = self._maxwellian([400.0, 0.0, 0.0])
        tint = list(pyrf.datetime642iso8601(vdf.time.data[[0, 1]]))
        ref = mms.vdf_projection(vdf, tint)[2]

        # (values of 1e-23: relative differences only)
        corrected = mms.vdf_projection(vdf, tint, bins_correction=True)[2]
        self.assertFalse(np.allclose(corrected, ref, atol=0.0, equal_nan=True))

        vdf_rel = vdf.copy()
        vdf_rel.attrs["relativistic"] = True
        relativistic = mms.vdf_projection(vdf_rel, tint)[2]
        self.assertFalse(np.allclose(relativistic, ref, atol=0.0, equal_nan=True))
        np.testing.assert_allclose(relativistic, ref, rtol=1e-3)

        sc_pot = pyrf.ts_scalar(vdf.time.data, np.array([10.0, 30.0]))
        v_x = mms.vdf_projection(vdf, tint, sc_pot=sc_pot)[0]
        sc_pot_mean = pyrf.ts_scalar(vdf.time.data, np.full(2, 20.0))
        np.testing.assert_allclose(
            v_x, mms.vdf_projection(vdf, tint, sc_pot=sc_pot_mean)[0]
        )

    def test_vdf_projection_sc_pot(self):
        # Energy edges below the spacecraft potential: no NaN speeds
        vdf = self._maxwellian([400.0, 0.0, 0.0])
        vdf.attrs["species"] = "electrons"
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.full(2, 20.0))
        tint = [pyrf.datetime642iso8601(vdf.time.data[0])]
        v_x, v_y, _ = mms.vdf_projection(vdf, tint, sc_pot=sc_pot)

        self.assertTrue(np.isfinite(v_x).all() and np.isfinite(v_y).all())
        self.assertEqual(np.hypot(v_x, v_y)[0].max(), 0.0)


@ddt
class FftBandpassTestCase(unittest.TestCase):
    @data(
        (generate_data(100, tensor_order=0), 0.1, 1.0),
        (generate_ts(64.0, 100, tensor_order=0), "bazinga!!", 1.0),
        (generate_ts(64.0, 100, tensor_order=0), 0.1, "bazinga!!"),
    )
    @unpack
    def test_fft_bandpass_input_type(self, inp, f_min, f_max):
        with self.assertRaises(TypeError):
            mms.fft_bandpass(inp, f_min, f_max)

    @data(
        (generate_ts(64.0, 100, tensor_order=0), 1.0, 0.1),
        (generate_ts(64.0, 100, tensor_order=2), 0.1, 1.0),
    )
    @unpack
    def test_fft_bandpass_input_value(self, inp, f_min, f_max):
        with self.assertRaises(ValueError):
            mms.fft_bandpass(inp, f_min, f_max)

    @data(
        (generate_ts(64.0, 101, tensor_order=0), random.random(), random.random()),
        (generate_ts(64.0, 101, tensor_order=1), random.random(), random.random()),
    )
    @unpack
    def test_fft_bandpass_output(self, inp, f_min, f_max):
        result = mms.fft_bandpass(inp, *sorted([f_min, f_max]))
        self.assertIsInstance(result, xr.DataArray)

    @data(0, 1)
    def test_fft_bandpass_nan_input_unchanged(self, tensor_order):
        # NaNs are set to 0 for the FFT in a copy: the caller's data keep them, and
        # the output is NaN there. 5 and 20 Hz sines, band 10-30 Hz.
        times = generate_timeline(128.0, 1024)
        t_s = np.arange(1024) / 128.0
        sig = np.sin(2 * np.pi * 5 * t_s) + np.sin(2 * np.pi * 20 * t_s)
        if tensor_order:
            inp = pyrf.ts_vec_xyz(times, np.tile(sig[:, None], (1, 3)))
        else:
            inp = pyrf.ts_scalar(times, sig)
        inp.data[100] = np.nan
        inp_data = inp.data.copy()

        out = mms.fft_bandpass(inp, 10.0, 30.0)

        np.testing.assert_array_equal(inp.data, inp_data)
        self.assertTrue(np.all(np.isnan(out.data[100])))
        expected = np.sin(2 * np.pi * 20 * t_s)
        if tensor_order:
            expected = np.tile(expected[:, None], (1, 3))
        np.testing.assert_allclose(out.data[300:700], expected[300:700], atol=0.05)

    def test_fft_bandpass_frequency_grid(self):
        # The frequencies of the FFT bins, as irfu-matlab: a 10 Hz sine (a bin
        # of 1024 samples at 128 Hz) is kept whole by a band starting at 10 Hz,
        # and integer frequencies are accepted
        times = generate_timeline(128.0, 1024)
        sig = np.sin(2 * np.pi * 10 * np.arange(1024) / 128.0)
        inp = pyrf.ts_scalar(times, sig)

        np.testing.assert_allclose(mms.fft_bandpass(inp, 10, 30).data, sig, atol=1e-9)
        np.testing.assert_allclose(mms.fft_bandpass(inp, 1, 9).data, 0.0, atol=1e-9)

        with self.assertRaises(TypeError):
            mms.fft_bandpass(inp, True, 30.0)

    def test_fft_bandpass_shape_and_coords(self):
        # The output has the dimensions, coordinates and attributes of the
        # input, also for (time, 1), (time, 2) and (time, 6)
        times = generate_timeline(128.0, 1024)
        sig = np.sin(2 * np.pi * 10 * np.arange(1024) / 128.0)

        for n_comp in [1, 2, 3, 6]:
            labels = [f"c{i:d}" for i in range(n_comp)]
            inp = xr.DataArray(
                np.tile(sig[:, None], (1, n_comp)),
                coords=[times, labels],
                dims=["time", "comp"],
                attrs={"UNITS": "mV/m"},
            )
            inp.time.attrs = {"UNITS": "ns"}
            result = mms.fft_bandpass(inp, 5.0, 30.0)

            self.assertEqual(result.dims, ("time", "comp"))
            self.assertListEqual(list(result.comp.data), labels)
            self.assertDictEqual(result.attrs, inp.attrs)
            self.assertDictEqual(result.time.attrs, {"UNITS": "ns"})
            np.testing.assert_allclose(result.data, inp.data, atol=1e-9)

        # An odd number of samples: the last one dropped
        result = mms.fft_bandpass(inp[:-1], 5.0, 30.0)
        self.assertEqual(result.shape, (1022, 6))


class SpinReduceTestCase(unittest.TestCase):
    # The per-spin mean or sum of the EPD routines (pyrfu/mms/_internal/epd.py)
    @property
    def module(self):
        return sys.modules["pyrfu.mms._internal.epd"]

    def test_spin_reduce(self):
        data = np.arange(12.0).reshape(6, 2)
        data[2:4] = np.nan  # the second spin has no data
        data[4, 1] = np.nan
        starts = np.array([0, 2, 4])
        stops = np.array([2, 4, 6])

        np.testing.assert_array_equal(
            self.module._spin_reduce(data, starts, stops),
            [[1.0, 2.0], [np.nan, np.nan], [9.0, 11.0]],
        )
        np.testing.assert_array_equal(
            self.module._spin_reduce(data, starts, stops, "sum"),
            [[2.0, 4.0], [np.nan, np.nan], [18.0, 11.0]],
        )
        # The error of the mean of independent errors
        np.testing.assert_allclose(
            self.module._spin_reduce(data, starts, stops, "quadrature"),
            [
                [np.sqrt(4) / 2, np.sqrt(10) / 2],
                [np.nan, np.nan],
                [np.sqrt(164) / 2, 11.0],
            ],
        )

        # Counts in integers are summed as integers
        counts = np.arange(6).reshape(6, 1)
        result = self.module._spin_reduce(counts, starts, stops, "sum")
        self.assertEqual(result.dtype.kind, "i")
        np.testing.assert_array_equal(result, [[1], [5], [9]])

        # No spin, and spins of different lengths
        self.assertEqual(self.module._spin_reduce(data, [], []).shape, (0, 2))
        with self.assertRaisesRegex(ValueError, "same number of samples"):
            self.module._spin_reduce(data, [0, 2], [2, 5])


class HpcaSpinSumTestCase(unittest.TestCase):
    @staticmethod
    def _inputs(start_az):
        # 16 azimuths per spin; the data (time, polar, energy)
        time = generate_timeline(16.0, len(start_az))
        inp = xr.DataArray(
            np.random.random((len(start_az), 2, 3)),
            coords=[time, np.arange(2), np.arange(3)],
            dims=["time", "polar", "energy"],
            attrs={"UNITS": "cm^-2 s^-1 sr^-1 eV^-1"},
        )
        inp.energy.attrs = {"UNITS": "eV"}
        return inp, pyrf.ts_scalar(time, np.asarray(start_az, dtype=float))

    def test_hpca_spin_sum(self):
        # Spins from one start to the next; the samples after the last start
        # are not used (as pyspedas)
        inp, saz = self._inputs(np.arange(50) % 16)

        for method in ["mean", "sum"]:
            result = mms.hpca_spin_sum(inp, saz, method)
            expected = [
                getattr(inp.data[k : k + 16], method)(axis=0) for k in [0, 16, 32]
            ]

            np.testing.assert_allclose(result.data, expected)
            np.testing.assert_array_equal(result.time.data, saz.time.data[[0, 16, 32]])
            self.assertEqual(result.dims, inp.dims)
            self.assertDictEqual(result.attrs, inp.attrs)
            self.assertDictEqual(result.energy.attrs, {"UNITS": "eV"})

    def test_hpca_spin_sum_nan(self):
        # The samples without data are left out; a spin without data is NaN
        inp, saz = self._inputs(np.arange(48) % 16)
        inp.data[16:32] = np.nan
        inp.data[3] = np.nan

        for method in ["mean", "sum"]:
            result = mms.hpca_spin_sum(inp, saz, method)
            expected = getattr(np, f"nan{method}")(inp.data[0:16], axis=0)
            np.testing.assert_allclose(result.data[0], expected)
            self.assertTrue(np.all(np.isnan(result.data[1])))

    def test_hpca_spin_sum_errors(self):
        # One spin start or none: no complete spin
        for start_az in [np.arange(20) % 32, np.arange(1, 20)]:
            with self.assertRaisesRegex(ValueError, "two spin starts"):
                mms.hpca_spin_sum(*self._inputs(start_az))

        with self.assertRaisesRegex(ValueError, "Invalid method"):
            mms.hpca_spin_sum(*self._inputs(np.arange(50) % 16), method="median")

    def test_hpca_spin_sum_saz_times(self):
        # saz is used by position: at other times than inp (inp clipped, saz
        # not), ValueError
        inp, saz = self._inputs(np.arange(64) % 16)

        with self.assertRaisesRegex(ValueError, "times of inp"):
            mms.hpca_spin_sum(inp[5:], saz)

    def test_hpca_spin_sum_gaps(self):
        # The spins cut by data gaps are left out, also the two partial spins
        # around a gap of a whole spin (start azimuths 0-7, gap, 8-15)
        inp, saz = self._inputs(np.arange(80) % 16)
        inp.data[...] = 1.0

        for keep, starts in [
            (np.r_[0:24, 48:80], [0, 48]),
            (np.r_[0:24, 40:80], [0, 48]),
        ]:
            result = mms.hpca_spin_sum(inp[keep], saz[keep], "sum")
            np.testing.assert_array_equal(result.data[:, 0, 0], 16.0)
            np.testing.assert_array_equal(result.time.data, inp.time.data[starts])

        # No complete spin
        with self.assertRaisesRegex(ValueError, "no complete spin"):
            keep = np.r_[0:8, 16:24, 32:40]
            mms.hpca_spin_sum(inp[keep], saz[keep])


class WhistlerB2ETestCase(unittest.TestCase):
    b_mag, n_e = 50.0, 5.0  # nT, cm^-3
    f_ce = constants.e * 1e-9 * b_mag / constants.m_e / (2 * np.pi)
    f_pe = np.sqrt(1e6 * n_e * constants.e**2 / (constants.m_e * constants.epsilon_0))
    f_pe /= 2 * np.pi

    def test_whistler_b2e_dataarray(self):
        # A spectrum as a DataArray gives a DataArray, in (mV/m)^2/Hz
        freq = np.array([0.1, 0.3, 0.5]) * self.f_ce
        b2 = xr.DataArray(
            [1.0, 2.0, 3.0], coords=[freq], dims=["f"], attrs={"UNITS": "nT^2/Hz"}
        )
        result = mms.whistler_b2e(b2, freq, 0.0, self.b_mag, self.n_e)

        self.assertIsInstance(result, xr.DataArray)
        self.assertEqual(result.attrs["UNITS"], "(mV/m)^2/Hz")
        np.testing.assert_array_equal(
            result.data, mms.whistler_b2e(b2.data, freq, 0.0, self.b_mag, self.n_e)
        )

    def test_whistler_b2e_parallel(self):
        # theta_k = 0: n^2 = R and E^2 = (c^2 / R) B^2, with 1e-12 from nT^2 to
        # T^2 (1e-18) and from (V/m)^2 to (mV/m)^2 (1e6)
        freq = np.array([0.1, 0.3, 0.5]) * self.f_ce
        b2 = np.array([1.0, 2.0, 3.0])
        result = mms.whistler_b2e(b2, freq, 0.0, self.b_mag, self.n_e)

        r_cold = 1 - self.f_pe**2 / (freq * (freq - self.f_ce))
        expected = constants.c**2 / r_cold * b2 * 1e-12
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_whistler_b2e_spectrogram(self):
        # A spectrogram gives, at each time, the spectrum for the local B and n
        time = generate_timeline(1.0, 3)
        freq = np.array([0.1, 0.3, 0.5]) * self.f_ce
        b2_data = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 0.5], [1.0, 1.0, 1.0]])
        b2 = xr.DataArray(b2_data, coords=[time, freq], dims=["time", "frequency"])
        b_mag = pyrf.ts_scalar(time, np.array([50.0, 60.0, 70.0]))
        n_e = pyrf.ts_scalar(time, np.array([5.0, 4.0, 6.0]))
        theta_k = np.deg2rad(30.0)

        result = mms.whistler_b2e(b2, freq, theta_k, b_mag, n_e)

        self.assertIsInstance(result, xr.DataArray)
        self.assertTupleEqual(result.dims, ("time", "frequency"))
        self.assertEqual(result.attrs["UNITS"], "(mV/m)^2/Hz")  # "(mV/m)^2 Hz^-1"

        # The factors assume nT^2/Hz, nT and cm^-3
        b2.attrs["UNITS"] = "T^2/Hz"
        with self.assertWarnsRegex(UserWarning, "b2 is assumed in nT"):
            mms.whistler_b2e(b2, freq, theta_k, b_mag, n_e)
        for i in range(3):
            expected = mms.whistler_b2e(
                b2_data[i], freq, theta_k, b_mag.data[i], n_e.data[i]
            )
            np.testing.assert_allclose(result.data[i], expected, rtol=1e-12)

    def test_whistler_b2e_length(self):
        with self.assertRaises(IndexError):
            mms.whistler_b2e(np.ones(3), np.ones(4), 0.0, 50.0, 5.0)


# psd_moments_err: synthetic skymaps on the FPI grid with Poisson counts
_ERR_MOD = sys.modules["pyrfu.mms.psd_moments_err"]
_ERR_PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def _err__grid(n_t, two_tables):
    energy0 = np.logspace(1, np.log10(3e4), 32)

    if two_tables:
        energy1 = energy0 * (energy0[1] / energy0[0]) ** 0.5
        step = np.arange(n_t, dtype=np.uint8) % 2
    else:
        energy1 = energy0
        step = np.zeros(n_t, dtype=np.uint8)

    energy = np.where(step[:, None] == 1, energy1, energy0)
    phi = np.arange(32) * 11.25 + 5.625
    theta = np.arange(16) * 11.25 + 5.625
    return energy, energy0, energy1, step, phi, theta


def _err__skymap(
    f_cm6, energy, energy0, energy1, step, phi, theta, species, extra=None
):
    n_t = f_cm6.shape[0]
    glob = {
        "species": species,
        "delta_energy_plus": energy * (np.sqrt(energy0[1] / energy0[0]) - 1),
        "delta_energy_minus": energy * (1 - 1 / np.sqrt(energy0[1] / energy0[0])),
        **(extra or {}),
    }
    return pyrf.ts_skymap(
        generate_timeline(1 / 0.15, n_t),
        f_cm6,
        energy,
        np.tile(phi, (n_t, 1)),
        theta,
        energy0=energy0,
        energy1=energy1,
        esteptable=step,
        attrs={"UNITS": "s^3/cm^6"},
        glob_attrs=glob,
    )


def _err_maxwellian(
    n_cc, t_ev, v_kms, species="ions", n_t=2, two_tables=False, beam=None
):
    energy, energy0, energy1, step, phi, theta = _err__grid(n_t, two_tables)

    if species == "electrons":
        mass = constants.electron_mass
    else:
        mass = constants.proton_mass

    speed = np.sqrt(2 * constants.elementary_charge * energy / mass)[..., None, None]
    ph = np.deg2rad(phi)[:, None]
    th = np.deg2rad(theta)[None, :]
    v_x = -speed * np.sin(th) * np.cos(ph)
    v_y = -speed * np.sin(th) * np.sin(ph)
    v_z = -speed * np.cos(th) * np.ones_like(ph)

    def pop(n_cc, t_ev, v_kms):
        v_d = np.array(v_kms) * 1e3
        v_th2 = 2 * constants.elementary_charge * t_ev / mass
        dv2 = (v_x - v_d[0]) ** 2 + (v_y - v_d[1]) ** 2 + (v_z - v_d[2]) ** 2
        return n_cc * 1e-6 / (np.pi * v_th2) ** 1.5 * np.exp(-dv2 / v_th2)

    f = pop(n_cc, t_ev, v_kms)
    if beam is not None:
        f = f + pop(*beam)
    return f, (energy, energy0, energy1, step, phi, theta), species


def _err_counts_model(f_cm6, energy, total_counts):
    """One-count level C proportional to v^-4 (E^-2), uniform over the angles,
    scaled so that the expected counts in the skymap are total_counts."""
    c_e = energy[:, :, None, None] ** -2.0 * np.ones_like(f_cm6)
    lam = f_cm6 / c_e
    c_e *= lam.sum(axis=(1, 2, 3), keepdims=True) / total_counts
    return c_e, f_cm6 / c_e


def _err_pack(mom):
    n, v, p, _, t, q = mom
    return np.concatenate(
        [
            n.data[:, None],
            v.data,
            np.stack([p.data[:, i, j] for i, j in _ERR_PAIRS], 1),
            np.stack([t.data[:, i, j] for i, j in _ERR_PAIRS], 1),
            q.data,
        ],
        axis=1,
    )


def _err_errs(out):
    n, v, p, t, q, _ = out
    return np.concatenate(
        [
            n.data[:, None],
            v.data,
            np.stack([p.data[:, i, j] for i, j in _ERR_PAIRS], 1),
            np.stack([t.data[:, i, j] for i, j in _ERR_PAIRS], 1),
            q.data,
        ],
        axis=1,
    )


def _err_derived_reference(m, mass):
    """Derived moments from the raw ones, written from psd_moments' formulas."""
    n = m[0]
    flux = m[1:4]
    pi_raw = m[4:10]
    e_flux = m[10:13]
    pi = np.zeros((3, 3))
    for k, (i, j) in enumerate(_ERR_PAIRS):
        pi[i, j] = pi[j, i] = pi_raw[k]
    v = flux / n
    p = pi - mass * n * np.outer(v, v)
    t = p / (constants.Boltzmann * n)
    q = e_flux - p @ v - 0.5 * v * (np.trace(p) + mass * n * v @ v)
    return np.concatenate(
        [[n], v, [p[i, j] for i, j in _ERR_PAIRS], [t[i, j] for i, j in _ERR_PAIRS], q]
    )


def _err_b_xyz(vdf):
    # Constant magnetic field along (1, 0.2, 0) at the times of vdf
    n_t = len(vdf.time)
    return pyrf.ts_vec_xyz(vdf.time.data, np.tile([1.0, 0.2, 0.0], (n_t, 1)))


class PsdMomentsErrTestCase(unittest.TestCase):
    # Counting-statistics errors of the moments against psd_moments, finite
    # differences, Poisson resampling and the attributes of the skymap
    def _case(
        self,
        species="ions",
        two_tables=False,
        beam=None,
        total=3e4,
        n_t=2,
        sc_pot_v=0.0,
        seed=0,
    ):
        f, grid, species = _err_maxwellian(
            2.0,
            800.0 if species == "ions" else 60.0,
            [250.0, -120.0, 80.0],
            species,
            n_t,
            two_tables,
            beam,
        )
        c_e, lam = _err_counts_model(f, grid[0], total)
        rng = np.random.default_rng(seed)
        n_obs = rng.poisson(lam).astype(float)
        vdf = _err__skymap(c_e * n_obs, *grid, species)
        err = _err__skymap(c_e * np.sqrt(n_obs), *grid, species)
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.full(n_t, sc_pot_v))
        return vdf, err, sc_pot, c_e, lam, grid

    def _options(self, vdf):
        # The options of psd_moments, one by one; none first
        n_t = len(vdf.time)
        e_range = np.tile([30.0, 3000.0], (n_t, 1))
        e_range[-1] = [1e5, 2e5]  # no channel at the last time: NaN
        first = pyrf.ts_scalar(vdf.time.data, np.arange(n_t, dtype=float) + 2)
        rng = np.random.default_rng(5)
        return [
            {},
            {"energy_range": [30.0, 3000.0]},
            {"energy_range": e_range},
            {"en_channels": [3, 25]},
            {"en_channels": first},
            {"no_sc_pot": True},
            {"partial_moments": (rng.random(vdf.data.shape) > 0.3).astype(int)},
            {"angle_integration": "exact"},
            {"pitch_angle_range": [0.0, 60.0], "b_xyz": _err_b_xyz(vdf)},
            {
                "pitch_angle_range": [30.0, 120.0],
                "b_xyz": _err_b_xyz(vdf),
                "pitch_angle_weight": "fraction",
            },
        ]

    def test_raw_moments_equal_psd_moments(self):
        # Without and with each option of psd_moments, the raw moments of the
        # errors are those of psd_moments (NaN at the same times), and so is
        # the heat flux from them
        for species, two_tables, sc_pot_v in [
            ("ions", False, 0.0),
            ("ions", True, 3.0),
            ("electrons", False, 5.0),
        ]:
            vdf, err, sc_pot, *_ = self._case(
                species, two_tables, n_t=3, sc_pot_v=sc_pot_v
            )
            mass = _ERR_MOD._mass(vdf)
            options = self._options(vdf)

            if species == "electrons":
                options.append({"inner_electron": "on"})

            for opts in options:
                with self.subTest(species=species, options=sorted(opts)):
                    moments, _ = _ERR_MOD._moments_cov(
                        vdf, err, *_ERR_MOD._resolve(vdf, sc_pot, **opts)
                    )
                    n, v, _, p2, _, q = mms.psd_moments(vdf, sc_pot, **opts)
                    p2_pairs = np.stack([p2.data[:, i, j] for i, j in _ERR_PAIRS], 1)
                    expected = np.hstack(
                        [
                            n.data[:, None] * 1e6,
                            n.data[:, None] * 1e6 * v.data * 1e3,
                            p2_pairs * 1e-9,
                        ]
                    )
                    for cols in [slice(0, 1), slice(1, 4), slice(4, 10)]:
                        np.testing.assert_allclose(
                            moments[:, cols],
                            expected[:, cols],
                            rtol=1e-9,
                            atol=1e-9 * np.nanmax(np.abs(moments[:, cols])),
                        )
                    derived = np.stack(
                        [_err_derived_reference(m, mass) for m in moments]
                    )
                    np.testing.assert_allclose(
                        derived[:, 16:19], q.data * 1e-3, rtol=1e-8, atol=1e-20
                    )
                    out = mms.psd_moments_err(vdf, err, sc_pot, **opts)
                    np.testing.assert_array_equal(
                        np.isnan(out[0].data), np.isnan(n.data)
                    )

        # The options given at their defaults change nothing
        vdf, err, sc_pot, *_ = self._case("ions", n_t=2)
        defaults = {"en_channels": [0, 32], "inner_electron": "off"}
        for result, expected in zip(
            mms.psd_moments_err(vdf, err, sc_pot, **defaults)[:5],
            mms.psd_moments_err(vdf, err, sc_pot)[:5],
        ):
            xr.testing.assert_identical(result, expected)

    def _poisson_scatter(self, two_tables, sc_pot_v, seed, options=None):
        # Spread of the moments of 400 Poisson resamplings of a Maxwellian
        # with a beam through psd_moments, the errors at the expected
        # distribution and those of one realisation (plug-in), with the
        # options returned by options(vdf)
        vdf, err, sc_pot, c_e, lam, grid = self._case(
            "ions",
            two_tables,
            beam=(0.5, 300.0, [-1500.0, 400.0, 0.0]),
            total=2e4,
            n_t=1,
            sc_pot_v=sc_pot_v,
        )
        options = options or (lambda vdf: {})
        rng = np.random.default_rng(seed)
        n_real = 400
        f_r = c_e[0] * rng.poisson(lam[0], size=(n_real,) + lam.shape[1:])
        energy, energy0, energy1, step, phi, theta = grid
        vdf_r = _err__skymap(
            f_r,
            np.repeat(energy[:1], n_real, axis=0),
            energy0,
            energy1,
            np.repeat(step[:1], n_real),
            phi,
            theta,
            "ions",
        )
        sc_r = pyrf.ts_scalar(vdf_r.time.data, np.full(n_real, sc_pot_v))
        moments_r = mms.psd_moments(vdf_r, sc_r, **options(vdf_r))
        scatter = np.std(_err_pack(moments_r), axis=0, ddof=1)
        vdf_t = _err__skymap(c_e * lam, *grid, "ions")
        err_t = _err__skymap(c_e * np.sqrt(lam), *grid, "ions")
        analytic = mms.psd_moments_err(vdf_t, err_t, sc_pot, **options(vdf_t))
        plugin = mms.psd_moments_err(vdf, err, sc_pot, **options(vdf))
        return scatter, _err_errs(analytic)[0], _err_errs(plugin)[0]

    def test_options_errors_against_poisson_resampling(self):
        # The errors with an energy range and a pitch-angle range (fraction)
        # are the spread of the moments of Poisson resamplings with them, and
        # differ from those without
        def options(vdf):
            return {
                "energy_range": [30.0, 3000.0],
                "pitch_angle_range": [30.0, 150.0],
                "b_xyz": _err_b_xyz(vdf),
                "pitch_angle_weight": "fraction",
            }

        scatter, analytic, _ = self._poisson_scatter(False, 0.0, 3, options)
        np.testing.assert_allclose(analytic, scatter, rtol=0.2)
        _, without, _ = self._poisson_scatter(False, 0.0, 3)
        self.assertTrue(np.all(np.abs(without / analytic - 1)[[0, 1]] > 0.05))

    def test_options_input(self):
        # The options refused by psd_moments, refused likewise
        vdf, err, sc_pot, *_ = self._case("ions", n_t=2)
        for opts in [
            {"angle_integration": "trapezoid"},
            {"pitch_angle_range": [0.0, 60.0]},  # without b_xyz
            {"energy_range": [30.0, 3000.0], "en_channels": [0, 32]},
            {"partial_moments": np.ones((2, 32))},
        ]:
            with self.subTest(options=sorted(opts)):
                with self.assertRaises(ValueError):
                    mms.psd_moments(vdf, sc_pot, **opts)
                with self.assertRaises(ValueError):
                    mms.psd_moments_err(vdf, err, sc_pot, **opts)

    def test_derived_moments_and_jacobian(self):
        rng = np.random.default_rng(1)
        mass = constants.proton_mass
        for _ in range(5):
            n = 1e6 * rng.uniform(0.5, 50)
            v = 1e3 * rng.uniform(-500, 500, 3)
            t = constants.elementary_charge * rng.uniform(10, 2000, 3)
            m = np.zeros(13)
            m[0] = n
            m[1:4] = n * v
            p = np.diag(n * t) + n * rng.uniform(-1, 1, (3, 3)) * t.mean() * 0.2
            p = (p + p.T) / 2
            pi = p + mass * n * np.outer(v, v)
            m[4:10] = [pi[i, j] for i, j in _ERR_PAIRS]
            m[10:13] = (
                rng.uniform(-1, 1, 3) * 1e-3
                + (p @ v)
                + 0.5 * v * (np.trace(p) + mass * n * v @ v)
            )
            derived, jac = _ERR_MOD._derived_moments(m[None], mass)
            np.testing.assert_allclose(
                derived[0], _err_derived_reference(m, mass), rtol=1e-12, atol=0
            )
            fd = np.zeros((19, 13))
            for a in range(13):
                h = 1e-6 * abs(m[a]) + 1e-30
                dp = m.copy()
                dm = m.copy()
                dp[a] += h
                dm[a] -= h
                fd[:, a] = (
                    _err_derived_reference(dp, mass) - _err_derived_reference(dm, mass)
                ) / (2 * h)
            scale = np.abs(fd).max(axis=1, keepdims=True)
            np.testing.assert_allclose(jac[0] / scale, fd / scale, atol=1e-6)

    def test_errors_against_poisson_resampling(self):
        # The errors at the expected distribution, and the plug-in errors of
        # one realisation (within its own scatter), are the spread of the
        # moments of Poisson resamplings
        scatter, analytic, plugin = self._poisson_scatter(True, 2.0, 2)
        np.testing.assert_allclose(analytic, scatter, rtol=0.2)
        np.testing.assert_allclose(plugin, scatter, rtol=0.25)

    def test_covariance_structure(self):
        vdf, err, sc_pot, *_ = self._case("electrons", sc_pot_v=4.0)
        n_e, v_e, p_e, t_e, q_e, cov = mms.psd_moments_err(vdf, err, sc_pot)
        diag = np.einsum("tii->ti", cov.data)
        np.testing.assert_allclose(
            np.sqrt(diag), _err_errs((n_e, v_e, p_e, t_e, q_e, cov)), rtol=1e-12
        )
        np.testing.assert_allclose(cov.data, np.swapaxes(cov.data, 1, 2), rtol=1e-9)
        corr = cov.data / np.sqrt(diag[:, :, None] * diag[:, None, :])
        self.assertTrue(np.all(np.linalg.eigvalsh(corr) > -1e-10))
        self.assertEqual(list(cov.moment.data[:4]), ["n", "Vx", "Vy", "Vz"])
        for ts, unit in zip(
            [n_e, v_e, p_e, t_e, q_e], ["cm^-3", "km/s", "nPa", "eV", "mW/m^2"]
        ):
            self.assertEqual(ts.attrs["UNITS"], unit)
        np.testing.assert_allclose(t_e.data[:, 0, 1], t_e.data[:, 1, 0])

    def test_angular_width_attributes(self):
        # psd_moments integrates with the angular widths of the attributes when
        # the skymap has them (HPCA, FEEPS); the errors must use the same
        vdf, err, sc_pot, *_ = self._case("ions")
        theta_half = np.full(16, 11.25 / 2)
        theta_half[:4] *= 0.5
        theta_half[4:8] *= 1.5
        phi_half = np.full(vdf.phi.shape, 11.25 / 2)
        for ds in (vdf, err):
            ds.attrs.update(
                delta_theta_minus=theta_half,
                delta_theta_plus=theta_half,
                delta_phi_minus=phi_half,
                delta_phi_plus=phi_half,
            )
        n = mms.psd_moments(vdf, sc_pot)[0]
        moments, _ = _ERR_MOD._moments_cov(vdf, err, *_ERR_MOD._resolve(vdf, sc_pot))
        np.testing.assert_allclose(moments[:, 0], n.data * 1e6, rtol=1e-10)
        for ds in (vdf, err):
            ds.attrs["angle_integration"] = "exact"
        n = mms.psd_moments(vdf, sc_pot)[0]
        moments, _ = _ERR_MOD._moments_cov(vdf, err, *_ERR_MOD._resolve(vdf, sc_pot))
        np.testing.assert_allclose(moments[:, 0], n.data * 1e6, rtol=1e-10)

    def test_cold_beam_positive_variances(self):
        # A beam of 1 eV at 1000 km/s fills four bins: finite, non-negative
        # errors (J Sigma J^T of the raw moments does not cancel to negative
        # variances)
        f, grid, _ = _err_maxwellian(5.0, 1.0, [1000.0, 0.0, 0.0], "ions", n_t=1)
        c_e, lam = _err_counts_model(f, grid[0], 3e4)
        vdf = _err__skymap(c_e * lam, *grid, "ions")
        err = _err__skymap(c_e * np.sqrt(lam), *grid, "ions")
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(1))
        e = _err_errs(mms.psd_moments_err(vdf, err, sc_pot))
        self.assertTrue(np.all(np.isfinite(e)))
        self.assertTrue(np.all(e >= 0.0))

    def test_input_validation(self):
        vdf, err, sc_pot, *_ = self._case("ions")
        with self.assertRaises(TypeError):
            mms.psd_moments_err(vdf, err.data, sc_pot)
        with self.assertRaises(ValueError):
            mms.psd_moments_err(vdf, err.isel(time=[0]), sc_pot.isel(time=[0]))
        err_times = err.assign_coords(time=err.time.data + np.timedelta64(1, "ms"))
        with self.assertRaises(ValueError):
            mms.psd_moments_err(vdf, err_times, sc_pot)
        err_units = err.copy()
        err_units["data"] = err.data.copy()
        err_units.data.attrs["UNITS"] = "s^3/m^6"
        with self.assertRaises(ValueError):
            mms.psd_moments_err(vdf, err_units, sc_pot)

    def test_empty_and_nan_samples(self):
        vdf, err, sc_pot, *_ = self._case("ions")
        for ds in (vdf, err):
            ds.data.data[0] = 0.0
        vdf.data.data[1] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = mms.psd_moments_err(vdf, err, sc_pot)
        e = _err_errs(out)
        self.assertEqual(e[0, 0], 0.0)
        self.assertTrue(np.all(np.isnan(e[0, 1:])))
        self.assertTrue(np.all(np.isnan(e[1, 1:])))

    def test_nan_error_warns(self):
        vdf, err, sc_pot, *_ = self._case("ions")
        err.data.data[0, 5:8] = np.nan
        with self.assertLogs(_ERR_MOD.logger, level=logging.WARNING):
            mms.psd_moments_err(vdf, err, sc_pot)

    def test_monte_carlo_moments_of_draws(self):
        # The Monte Carlo covariance is that of the moments psd_moments
        # computes from the draws (each bin delta f^2 / f times a Poisson
        # draw of (f / delta f)^2, a generator spawned for each time), without
        # and with options (the energy range at each time, so that each
        # table has its own channels, as the draws of one time)
        def options(vdf):
            return {
                "energy_range": np.tile([30.0, 3000.0], (len(vdf.time), 1)),
                "pitch_angle_range": [30.0, 120.0],
                "b_xyz": _err_b_xyz(vdf),
                "pitch_angle_weight": "fraction",
            }

        n_mc = 40
        vdf, err, sc_pot, _, _, grid = self._case(
            "ions", True, total=3e3, n_t=2, sc_pot_v=3.0
        )
        energy, energy0, energy1, step, phi, theta = grid
        psd, psd_err = _ERR_MOD._psd_si(vdf), _ERR_MOD._psd_si(err)

        for opts in [lambda vdf: {}, options]:
            with self.subTest(options=sorted(opts(vdf))):
                cov = mms.psd_moments_err(
                    vdf,
                    err,
                    sc_pot,
                    **opts(vdf),
                    method="monte_carlo",
                    n_mc=n_mc,
                    random_state=7,
                )[5].data

                for i_t, rng in enumerate(np.random.default_rng(7).spawn(2)):
                    mask = (psd[i_t] != 0.0) & (psd_err[i_t] > 0.0)
                    counts = rng.poisson(
                        (psd[i_t][mask] / psd_err[i_t][mask]) ** 2,
                        size=(n_mc, np.sum(mask)),
                    )
                    f = vdf.data.data[i_t]
                    f_r = np.repeat(f[np.newaxis], n_mc, axis=0)
                    f_r[:, mask] = err.data.data[i_t][mask] ** 2 / f[mask] * counts
                    vdf_r = _err__skymap(
                        f_r,
                        np.repeat(energy[i_t : i_t + 1], n_mc, axis=0),
                        energy0,
                        energy1,
                        np.repeat(step[i_t : i_t + 1], n_mc),
                        phi,
                        theta,
                        "ions",
                    )
                    sc_r = pyrf.ts_scalar(vdf_r.time.data, np.full(n_mc, 3.0))
                    moments_r = _err_pack(mms.psd_moments(vdf_r, sc_r, **opts(vdf_r)))
                    expected = np.cov(moments_r, rowvar=False)
                    scale = np.sqrt(np.outer(np.diag(expected), np.diag(expected)))
                    np.testing.assert_allclose(
                        cov[i_t] / scale, expected / scale, rtol=0, atol=1e-8
                    )

    def test_monte_carlo_few_counts(self):
        # A Maxwellian of about 400 counts and one expected count holding
        # about 45 % of the density (as the counts at the lowest energies of
        # the FPI-DIS distributions in the tenuous plasma sheet): the Monte
        # Carlo errors are the spread of the moments of Poisson resamplings,
        # the linearised errors of the velocity and temperature off it
        f, grid, _ = _err_maxwellian(2.0, 800.0, [250.0, -120.0, 80.0], n_t=1)
        c_e, lam = _err_counts_model(f, grid[0], 400)
        lam[0, 0, 3, 8] += 1.0
        c_e[0, 0, 3, 8] *= 20.0
        vdf = _err__skymap(c_e * lam, *grid, "ions")
        err = _err__skymap(c_e * np.sqrt(lam), *grid, "ions")
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(1))

        n_real = 1000
        energy, energy0, energy1, step, phi, theta = grid
        rng = np.random.default_rng(4)
        vdf_r = _err__skymap(
            c_e[0] * rng.poisson(lam[0], size=(n_real,) + lam.shape[1:]),
            np.repeat(energy, n_real, axis=0),
            energy0,
            energy1,
            np.repeat(step, n_real),
            phi,
            theta,
            "ions",
        )
        sc_r = pyrf.ts_scalar(vdf_r.time.data, np.zeros(n_real))
        moments_r = _err_pack(mms.psd_moments(vdf_r, sc_r))
        scatter = np.std(moments_r, axis=0, ddof=1)[:13]

        mc = {"method": "monte_carlo", "n_mc": 4000, "random_state": 0}
        monte_carlo = _err_errs(mms.psd_moments_err(vdf, err, sc_pot, **mc))[0]
        analytic = _err_errs(mms.psd_moments_err(vdf, err, sc_pot))[0]
        np.testing.assert_allclose(monte_carlo[:13], scatter, rtol=0.08)
        self.assertTrue(np.max(np.abs(analytic[1:13] / scatter[1:13] - 1)) > 0.2)

    def test_monte_carlo_options(self):
        vdf, err, sc_pot, *_ = self._case("ions", n_t=3)
        mc = {"method": "monte_carlo", "n_mc": 50}

        # The same seed or generator, the same errors; NaN at a time without
        # channels
        e_range = np.tile([30.0, 3000.0], (3, 1))
        e_range[-1] = [1e5, 2e5]
        out = mms.psd_moments_err(
            vdf, err, sc_pot, energy_range=e_range, **mc, random_state=3
        )
        same = mms.psd_moments_err(
            vdf,
            err,
            sc_pot,
            energy_range=e_range,
            **mc,
            random_state=np.random.default_rng(3),
        )
        for result, expected in zip(out, same):
            xr.testing.assert_identical(result, expected)
        e = _err_errs(out)
        self.assertTrue(np.all(np.isfinite(e[:-1])))
        self.assertTrue(np.all(np.isnan(e[-1])))
        other = mms.psd_moments_err(
            vdf, err, sc_pot, energy_range=e_range, **mc, random_state=4
        )
        self.assertFalse(np.allclose(_err_errs(other)[:-1], e[:-1]))

        # One count: draws without particles, NaN beyond the density
        for ds in (vdf, err):
            ds.data.data[...] = 0.0
            ds.data.data[:, 10, 3, 8] = 1e-25
        e = _err_errs(mms.psd_moments_err(vdf, err, sc_pot, **mc))
        self.assertTrue(np.all(e[:, 0] > 0.0))
        self.assertTrue(np.all(np.isnan(e[:, 1:])))

        # A bin with an error and a zero phase-space density, without counts
        err.data.data[:, 12, 3, 8] = 1e-25
        with self.assertLogs(_ERR_MOD.logger, level=logging.WARNING):
            mms.psd_moments_err(vdf, err, sc_pot, **mc)

        for kw in [{"method": "bootstrap"}, {"method": "monte_carlo", "n_mc": 1}]:
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    mms.psd_moments_err(vdf, err, sc_pot, **kw)


# psd_anisotropy: bi-Maxwellians on the FPI grid with Poisson counts
_ANIS_MOD = sys.modules["pyrfu.mms.psd_anisotropy"]
_ANIS_B = np.array([0.6, -0.48, 0.64])  # oblique unit vector of B


def _anis_bi_maxwellian(t_par, t_perp, species="ions", n_t=2, two_tables=False):
    # Drifting bi-Maxwellian (2 cm^-3, temperatures in eV) about _ANIS_B on
    # the FPI grid, in s^3/cm^6, at the look directions of the bins
    energy, energy0, energy1, step, phi, theta = _err__grid(n_t, two_tables)

    if species == "electrons":
        mass = constants.electron_mass
    else:
        mass = constants.proton_mass

    speed = np.sqrt(2 * constants.elementary_charge * energy / mass)[..., None, None]
    ph = np.deg2rad(phi)[:, None]
    th = np.deg2rad(theta)[None, :]
    v_d = np.array([250.0, -120.0, 80.0]) * 1e3
    u_x = -speed * np.sin(th) * np.cos(ph) - v_d[0]
    u_y = -speed * np.sin(th) * np.sin(ph) - v_d[1]
    u_z = -speed * np.cos(th) * np.ones_like(ph) - v_d[2]
    u_par = u_x * _ANIS_B[0] + u_y * _ANIS_B[1] + u_z * _ANIS_B[2]
    u_perp2 = u_x**2 + u_y**2 + u_z**2 - u_par**2
    w_par2 = 2 * constants.elementary_charge * t_par / mass
    w_perp2 = 2 * constants.elementary_charge * t_perp / mass
    f = (
        2e-6
        / (np.pi**1.5 * np.sqrt(w_par2) * w_perp2)
        * np.exp(-(u_par**2) / w_par2 - u_perp2 / w_perp2)
    )
    return f, (energy, energy0, energy1, step, phi, theta)


def _anis_reference(p_xyz, b_xyz):
    # T_perp / T_par from a pressure tensor with rotate_tensor
    p_fac = mms.rotate_tensor(p_xyz, "fac", b_xyz).data
    return (p_fac[:, 1, 1] + p_fac[:, 2, 2]) / (2 * p_fac[:, 0, 0])


class PsdAnisotropyTestCase(unittest.TestCase):
    # Temperature anisotropy against psd_moments with rotate_tensor, the
    # analytic bi-Maxwellian, psd_moments_err and Poisson resampling

    def _case(self, t_par=400.0, t_perp=800.0, species="ions", n_t=2, total=3e4):
        f, grid = _anis_bi_maxwellian(t_par, t_perp, species, n_t)
        c_e, lam = _err_counts_model(f, grid[0], total)
        vdf = _err__skymap(c_e * lam, *grid, species)
        err = _err__skymap(c_e * np.sqrt(lam), *grid, species)
        sc_pot = pyrf.ts_scalar(vdf.time.data, np.zeros(n_t))
        b_xyz = pyrf.ts_vec_xyz(
            vdf.time.data, np.tile(20.0 * _ANIS_B, (n_t, 1)), {"UNITS": "nT"}
        )
        return vdf, err, sc_pot, b_xyz, c_e, lam, grid

    def test_anisotropy_equals_psd_moments(self):
        # The anisotropy of the pressure tensor of psd_moments, with the
        # options, for ions and electrons; even in B
        for species in ["ions", "electrons"]:
            vdf, err, sc_pot, b_xyz, *_ = self._case(
                t_par=400.0 if species == "ions" else 30.0,
                t_perp=800.0 if species == "ions" else 60.0,
                species=species,
            )
            sc_pot.data[:] = 2.0
            options = [
                {},
                {"energy_range": [30.0, 3000.0]},
                {"en_channels": [3, 25]},
                {"angle_integration": "exact"},
            ]

            if species == "electrons":
                options.append({"inner_electron": "on"})

            for opts in options:
                with self.subTest(species=species, options=sorted(opts)):
                    t_aniso, t_aniso_err = mms.psd_anisotropy(
                        vdf, err, sc_pot, b_xyz, **opts
                    )
                    p_xyz = mms.psd_moments(vdf, sc_pot, **opts)[2]
                    np.testing.assert_allclose(
                        t_aniso.data, _anis_reference(p_xyz, b_xyz), rtol=1e-12
                    )
                    self.assertEqual(t_aniso.attrs["UNITS"], "")
                    self.assertTrue(np.all(t_aniso_err.data > 0.0))
                    minus_b = mms.psd_anisotropy(vdf, err, sc_pot, -b_xyz, **opts)
                    np.testing.assert_allclose(
                        minus_b[0].data, t_aniso.data, rtol=1e-14
                    )
                    np.testing.assert_allclose(
                        minus_b[1].data, t_aniso_err.data, rtol=1e-12
                    )

    def test_bi_maxwellian(self):
        # T_perp / T_par of bi-Maxwellians, within the error of the
        # integration on the FPI grid (midpoint in angle, 32 channels)
        for t_par, t_perp in [(400.0, 800.0), (500.0, 500.0), (800.0, 400.0)]:
            with self.subTest(t_par=t_par, t_perp=t_perp):
                vdf, err, sc_pot, b_xyz, *_ = self._case(t_par, t_perp)
                t_aniso, _ = mms.psd_anisotropy(vdf, err, sc_pot, b_xyz)
                np.testing.assert_allclose(t_aniso.data, t_perp / t_par, rtol=5e-3)

    def test_error_against_psd_moments_err(self):
        # The error is the covariance of the pressure of psd_moments_err
        # through the gradient of the anisotropy by finite differences
        vdf, err, sc_pot, b_xyz, *_ = self._case(n_t=1)
        _, t_aniso_err = mms.psd_anisotropy(vdf, err, sc_pot, b_xyz)
        p_xyz = mms.psd_moments(vdf, sc_pot)[2]
        cov = mms.psd_moments_err(vdf, err, sc_pot)[-1].data[0, 4:10, 4:10]
        grad = np.zeros(6)

        for k, (i, j) in enumerate(_ERR_PAIRS):
            step = 1e-6 * np.abs(p_xyz.data[0]).max()
            values = []

            for sign in [1.0, -1.0]:
                p_d = p_xyz.copy(deep=True)
                p_d.data[0, i, j] += sign * step
                if i != j:
                    p_d.data[0, j, i] += sign * step
                values.append(_anis_reference(p_d, b_xyz)[0])

            grad[k] = (values[0] - values[1]) / (2 * step)

        np.testing.assert_allclose(
            t_aniso_err.data[0], np.sqrt(grad @ cov @ grad), rtol=1e-6
        )

    def test_error_against_poisson_resampling(self):
        # The error is the spread of the anisotropy of 400 Poisson
        # resamplings (Monte Carlo noise about 3.5 %), at 3e4 and 2e3 counts
        n_real = 400

        for total in [3e4, 2e3]:
            with self.subTest(total=total):
                vdf, err, sc_pot, b_xyz, c_e, lam, grid = self._case(n_t=1, total=total)
                _, t_aniso_err = mms.psd_anisotropy(vdf, err, sc_pot, b_xyz)
                rng = np.random.default_rng(7)
                f_r = c_e[0] * rng.poisson(lam[0], size=(n_real,) + lam.shape[1:])
                energy, energy0, energy1, step, phi, theta = grid
                vdf_r = _err__skymap(
                    f_r,
                    np.repeat(energy[:1], n_real, axis=0),
                    energy0,
                    energy1,
                    np.repeat(step[:1], n_real),
                    phi,
                    theta,
                    "ions",
                )
                sc_r = pyrf.ts_scalar(vdf_r.time.data, np.zeros(n_real))
                b_r = pyrf.ts_vec_xyz(vdf_r.time.data, np.tile(_ANIS_B, (n_real, 1)))
                p_r = mms.psd_moments(vdf_r, sc_r)[2]
                scatter = np.std(_anis_reference(p_r, b_r), ddof=1)
                np.testing.assert_allclose(t_aniso_err.data[0], scatter, rtol=0.12)

    def test_nan(self):
        # NaN without B, without data and without particles
        vdf, err, sc_pot, b_xyz, *_ = self._case(n_t=4)
        b_xyz.data[1] = np.nan
        vdf.data.data[2] = np.nan
        err.data.data[2] = np.nan
        vdf.data.data[3] = 0.0
        err.data.data[3] = 0.0
        t_aniso, t_aniso_err = mms.psd_anisotropy(vdf, err, sc_pot, b_xyz)
        np.testing.assert_array_equal(np.isnan(t_aniso.data), [0, 1, 1, 1])
        np.testing.assert_array_equal(np.isnan(t_aniso_err.data), [0, 1, 1, 1])

    def test_input(self):
        vdf, err, sc_pot, b_xyz, *_ = self._case()

        with self.assertRaises(TypeError):
            mms.psd_anisotropy(vdf, err, sc_pot, b_xyz.data)

        with self.assertRaises(TypeError):
            mms.psd_anisotropy(vdf.data, err, sc_pot, b_xyz)

        with self.assertRaises(ValueError):
            mms.psd_anisotropy(vdf, err, sc_pot, b_xyz, angle_integration="trapezoid")

        with self.assertRaises(ValueError):
            mms.psd_anisotropy(
                vdf, err, sc_pot, b_xyz, energy_range=[30.0, 3e3], en_channels=[0, 32]
            )

    def test_anisotropy_grad(self):
        # The gradient of _anisotropy_grad against finite differences, for
        # random symmetric tensors and directions
        rng = np.random.default_rng(3)
        p_pairs = rng.uniform(0.5, 2.0, (5, 6))
        p_pairs[:, 3:] *= 0.2
        b_hat = rng.normal(size=(5, 3))
        b_hat /= np.linalg.norm(b_hat, axis=1, keepdims=True)
        _, grad = _ANIS_MOD._anisotropy_grad(p_pairs, b_hat)

        for k in range(6):
            p_plus = p_pairs.copy()
            p_minus = p_pairs.copy()
            p_plus[:, k] += 1e-7
            p_minus[:, k] -= 1e-7
            f_d = (
                _ANIS_MOD._anisotropy_grad(p_plus, b_hat)[0]
                - _ANIS_MOD._anisotropy_grad(p_minus, b_hat)[0]
            ) / 2e-7
            np.testing.assert_allclose(grad[:, k], f_d, rtol=1e-6, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
