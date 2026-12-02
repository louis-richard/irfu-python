#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import datetime
import os
import re
from collections.abc import Mapping

# 3rd party imports
import numpy as np

# Local imports
from pyrfu.mms.db_init import _read_config
from pyrfu.pyrf.time_clip import _time_interval


def _file_time(time_tag: str) -> datetime.datetime:
    r"""Start time of a file from its time tag (YYYYMMDD[hh[mm[ss]]])."""
    return datetime.datetime.strptime(time_tag.ljust(14, "0"), "%Y%m%d%H%M%S")


def _version_rank(inst: str, version: tuple[int, ...]) -> tuple[bool, tuple[int, ...]]:
    r"""Rank of a file version, the highest one kept: the version, except
    that for EIS the reprocessed files (patch number 100 or more, e.g.
    v2.1.100) come before the files not reprocessed (e.g. v3.0.0, with the old
    variable names that get_eis_allt refuses), whatever their major numbers.
    """
    reprocessed = inst == "epd-eis" and version[2] >= 100
    return reprocessed, version


def _tint_bounds(tint) -> tuple[datetime.datetime, datetime.datetime]:
    r"""Start of the time interval `tint` to the second below and end to the
    second above. The files start at whole seconds: those starting at or before
    the start, and before the end, are the same as with the exact times."""

    t_start, t_end = np.array(tint).astype("datetime64[ns]")
    t_start = t_start.astype("datetime64[s]")
    t_end = (t_end + np.timedelta64(999_999_999, "ns")).astype("datetime64[s]")
    return t_start.item(), t_end.item()


def list_files(
    tint: list[str],
    mms_id: str | int,
    var: Mapping[str, str],
    data_path: str | None = None,
) -> list[str]:
    r"""Find available files in the data directories for `var`.

    Parameters
    ----------
    tint : array_like or xarray.DataArray
        Time interval: the start and stop times as ISO 8601 str, datetime64
        or datetime.datetime, or a time series (its first and last times), as
        `pyrfu.pyrf.time_clip`.
    mms_id : str or int
        Index of the spacecraft
    var : dict
        Dictionary containing at least 4 keys
            * var["inst"] : name of the instrument
            * var["tmmode"] : data rate
            * var["lev"] : data level
            * var["dtype"] : data type
    data_path : str, Optional
        Path of MMS data. Default uses the local path of the MMS configuration
        (`pyrfu.mms.MMS_CFG_PATH`, set with `mms.db_init`).

    Returns
    -------
    file_names : list
        List of files corresponding to the parameters in the selected time
        interval

    Raises
    ------
    FileNotFoundError
        If the data path doesn't exist.

    """

    # Check path
    root_path = os.path.normpath(data_path or _read_config()["local"])

    # Make sure that the data path exists
    if not os.path.exists(root_path):
        raise FileNotFoundError(f"{root_path} doesn't exist")

    # Time interval, in the forms of time_clip
    t_start, t_end = _tint_bounds(_time_interval(tint))

    mms_id = str(mms_id)

    # directory and file name search patterns:
    # - assume directories are of the form:
    # (srvy, SITL): spacecraft/instrument/rate/level[/datatype]/year/month/
    # (brst): spacecraft/instrument/rate/level[/datatype]/year/month/day/
    # - assume file names are of the form:
    # spacecraft_instrument_rate_level[_datatype]_YYYYMMDD[hhmmss]_version.cdf
    file_regex = re.compile(
        rf"^mms{mms_id}_{var['inst']}_{var['tmmode']}_{var['lev']}"
        + r"(?:_.*)?_([0-9]{8,14})_v(\d+)\.(\d+)\.(\d+)\.cdf$"
    )

    if var["dtype"] == "" or var["dtype"] is None:
        level_and_dtype = [var["lev"]]
    else:
        level_and_dtype = [var["lev"], var["dtype"]]

    # Latest version of each file, by time tag, from the day before the start
    # of the time interval (a file starting then can cover it, e.g. a burst
    # segment across midnight) to its end, as list_files_aws; each directory
    # is walked once
    files: dict[str, tuple[tuple[bool, tuple[int, ...]], str]] = {}
    walked = set()
    day = datetime.datetime.combine(t_start.date(), datetime.time())
    day -= datetime.timedelta(days=1)

    while day < t_end:
        local_dir = os.path.join(
            root_path,
            f"mms{mms_id}",
            var["inst"],
            var["tmmode"],
            *level_and_dtype,
            day.strftime("%Y"),
            day.strftime("%m"),
        )

        if var["tmmode"] == "brst":
            local_dir = os.path.join(local_dir, day.strftime("%d"))

        day += datetime.timedelta(days=1)

        if local_dir in walked:
            continue

        walked.add(local_dir)

        for root, _, file_names in os.walk(local_dir):
            for file_name in file_names:
                matches = file_regex.match(file_name)

                if not matches:
                    continue

                time_tag, *version_str = matches.groups()
                rank = _version_rank(var["inst"], tuple(map(int, version_str)))

                if time_tag not in files or rank > files[time_tag][0]:
                    files[time_tag] = (rank, os.path.join(root, file_name))

    # Files starting within the time interval, and the last one starting before
    # (or at) its start, which covers it (as list_files_aws)
    times = sorted(files, key=_file_time)
    starts = [_file_time(time_tag) for time_tag in times]
    i_first = max([i for i, start in enumerate(starts) if start <= t_start] or [0])

    file_paths = [
        files[time_tag][1]
        for time_tag, start in zip(times[i_first:], starts[i_first:])
        if start < t_end
    ]

    return file_paths
