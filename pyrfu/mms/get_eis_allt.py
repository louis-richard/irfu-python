#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import logging
import re
from typing import Any

# 3rd party imports
import numpy as np
import xarray as xr
from pycdfpp import load

# Local imports
from ..pyrf.ts_append import ts_append
from .get_data import (
    _file_label,
    _get_file_content_sources,
    _list_files_sources,
    _resolve_source,
)
from .get_ts import get_ts

logger = logging.getLogger(__name__)


def _eis_names(cdf, pref, specie, data_unit, file_name):
    r"""Names of the variables of `specie` in a file (the P# of the look-up
    table changes with the file version), and its energy table."""

    names = [name for name, _ in cdf.items()]

    # Files not reprocessed (v3.0.0, 2015-2016) name the variables without the
    # data rate and level (e.g., mms1_epd_eis_extof_proton_P2_flux_t0)
    if not any(name.startswith(f"{pref}_") for name in names):
        raise ValueError(
            f"{file_name} uses the old EIS variable names: use the reprocessed "
            "(v*.100) files, on the SDC (source='sdc') where AWS has none"
        )

    pattern = re.compile(rf"^{pref}_{specie}_P(\d+)_{data_unit}_t0$")
    p_nums = [match.group(1) for match in map(pattern.match, names) if match]

    if not p_nums:
        species = {
            match.group(1)
            for match in map(re.compile(rf"^{pref}_(\w+)_P\d+_\w+_t0$").match, names)
            if match
        }
        raise ValueError(
            f"No {specie} {data_unit} in {file_name}: species in the file are "
            f"{', '.join(sorted(species - {'dump'}))}"
        )

    # The PHxTOF oxygen is a single "dump" channel without energy table, not
    # loaded by IDL SPEDAS (unverified)
    if f"{pref}_{specie}_t0_energy" not in names:
        raise ValueError(
            f"No energy table of {specie} in {file_name}: a single channel without "
            "energies (e.g., oxygen in PHxTOF, not loaded by IDL SPEDAS)"
        )

    cdf_names = {
        "spin": f"{pref}_spin",
        "sector": f"{pref}_sector",
        **{
            f"t{i:d}": f"{pref}_{specie}_P{p_nums[0]}_{data_unit}_t{i:d}"
            for i in range(6)
        },
        **{f"look_t{i:d}": f"{pref}_look_t{i:d}" for i in range(6)},
        **{f"pitch_angle_t{i:d}": f"{pref}_pitch_angle_t{i:d}" for i in range(6)},
        "quality": f"{pref}_quality",
    }

    # Non-record-varying energy table of the telescope 0, one value per channel
    energy = {
        k: np.ravel(cdf[f"{pref}_{specie}_t0_energy{k}"].values)
        for k in ["", "_dminus", "_dplus"]
    }

    return cdf_names, energy


def get_eis_allt(
    tar_var,
    tint,
    mms_id,
    verbose: bool = True,
    data_path: str | None = None,
    source: str | None = None,
):
    r"""Read energy spectrum of the selected specie in the selected energy
    range for all telescopes.

    Parameters
    ----------
    tar_var : str
        Key of the target variable like
        {data_unit}_{dtype}_{specie}_{data_rate}_{data_lvl}.
    tint : array_like or xarray.DataArray
        Time interval: the start and stop times as ISO 8601 str, datetime64
        or datetime.datetime, or a time series (its first and last times), as
        `pyrfu.pyrf.time_clip`.
    mms_id : int or float or str
        Index of the spacecraft.
    verbose : bool, Optional
        Set to True to follow the loading. Default is True.
    data_path : str, Optional
        Path of MMS data.
    source : {"default", "local", "sdc", "aws"}, Optional
        Resource to fetch the data from. Default uses the default resource of
        the MMS configuration (`pyrfu.mms.MMS_CFG_PATH`, set with
        `mms.db_init`). Each file is read (downloaded) once for all the
        telescopes.

    Returns
    -------
    out : xarray.Dataset
        Dataset containing the energy spectrum of the 6 telescopes of the
        Energy Ion Spectrometer (``t0`` to ``t5``), their look directions in
        GSE (``look_t0`` to ``look_t5``), the pitch angles of the particles
        they measure (``pitch_angle_t0`` to ``pitch_angle_t5``, deg, from the
        magnetic field of the files), the quality word of the files
        (``quality``), and the spin number and sector of each time (``spin``,
        ``sector``).

    Raises
    ------
    ValueError
        If the data unit is not one of flux, counts and cps, if the files don't
        have the specie (e.g., helium in PHxTOF) or its energy table (oxygen in
        PHxTOF, a single channel), if they are not reprocessed
        (v3.0.0, 2015-2016; the listings prefer the reprocessed v*.100 files,
        which only the SDC has for some days) or if the energy table changes
        in the time interval (split the time interval).

    Notes
    -----
    The variable names are read from each file: the P# of the look-up table
    is not always the major version of the file (e.g., P3 in v2.1.100). The
    specie "alpha" is read as "helium".

    The pitch angles of the files are those of the particles, whose
    velocities are opposite to the look directions: on 2017-07-11 (MMS2
    survey) they are those of -``look_t0`` and the FGM field within 0.5 deg
    (median), not those of ``look_t0``.

    Examples
    --------
    >>> from pyrfu import mms

    Define time interval

    >>> tint_brst = ["2017-07-23T16:54:24.000", "2017-07-23T17:00:00.000"]

    Read proton energy spectrum for all EIS telescopes

    >>> eis_allt = mms.get_eis_allt("Flux_extof_proton_srvy_l2", tint_brst, 2)

    """

    # Convert mms_id to integer
    mms_id = int(mms_id)

    data_unit, data_type, specie, data_rate, data_lvl = tar_var.split("_")
    data_unit = data_unit.lower()

    if data_unit not in ["flux", "counts", "cps"]:
        raise ValueError("Invalid data unit")

    if specie == "alpha":
        specie = "helium"

    var = {"inst": "epd-eis", "tmmode": data_rate, "lev": data_lvl, "dtype": data_type}
    pref = f"mms{mms_id:d}_epd_eis_{data_rate}_{data_lvl}_{data_type}"

    resource = _resolve_source(source)
    file_names, sdc_session, headers = _list_files_sources(
        resource, tint, str(mms_id), var, data_path
    )

    if not file_names:
        raise FileNotFoundError(f"No files found for {pref} in {resource}")

    # Time series by key, and the energy table of the files (of the first)
    outdict: dict[str, Any] = {}
    energy: Any = None

    for file_name in file_names:
        file_content = _get_file_content_sources(
            resource, file_name, sdc_session, headers
        )
        # The name of the file in the messages
        label = _file_label(file_name)
        cdf_names, file_energy = _eis_names(
            load(file_content), pref, specie, data_unit, label
        )

        if energy is None:
            energy = file_energy
        elif not np.array_equal(energy[""], file_energy[""]):
            raise ValueError(
                f"The energy table changes in {label}: split the time interval"
            )

        for key, cdf_name in cdf_names.items():
            if verbose:
                logger.info("Loading %s...", cdf_name)

            ts = get_ts(file_content, cdf_name, tint)

            if key in outdict:
                outdict[key] = ts_append(outdict[key], ts)
            else:
                outdict[key] = ts

    for i in range(6):
        outdict[f"t{i:d}"] = outdict[f"t{i:d}"].rename({"Energy": "energy"})

    glob_attrs = {
        "delta_energy_plus": energy["_dplus"],
        "delta_energy_minus": energy["_dminus"],
        "species": specie,
        **outdict["spin"].attrs["GLOBAL"],
    }

    # Build Dataset
    out = xr.Dataset(outdict, attrs=glob_attrs)

    return out
