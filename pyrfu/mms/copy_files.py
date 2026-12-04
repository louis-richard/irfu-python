#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import os
from collections.abc import Mapping

# Local imports
from pyrfu._core.user_config import atomic_copy
from pyrfu.mms.db_init import _read_config
from pyrfu.mms.list_files import list_files


def _copy_listed(list_func, tar_path, data_path):
    r"""Copies the files listed by list_func(root), with root the local data
    path, to the same folders of tar_path (copy_files, copy_files_ancillary)."""

    # Normalize the target path and make sure it exists.
    tar_path = os.path.normpath(tar_path)

    if not os.path.exists(tar_path):
        raise FileNotFoundError(f"{tar_path} doesn't exist!!")

    root_path = os.path.normpath(data_path or _read_config()["local"])

    # Make sure the local path exists.
    if not os.path.exists(root_path):
        raise FileNotFoundError(f"{root_path} doesn't exist!!")

    for file in list_func(root_path):
        target_file = os.path.join(tar_path, os.path.relpath(file, root_path))
        os.makedirs(os.path.dirname(target_file), exist_ok=True)

        # Copy through a temporary file: never a partial file under the
        # final name, which the listing routines would take for data
        atomic_copy(file, target_file)


def copy_files(
    var: Mapping[str, str],
    tint: list[str],
    mms_id: int | str,
    tar_path: str,
    data_path: str | None = None,
) -> None:
    r"""Copy files from the local data path to the target path.

    Parameters
    ----------
    var : dict
        Dictionary containing 4 keys
            * var["inst"] : name of the instrument.
            * var["tmmode"] : data rate.
            * var["lev"] : data level.
            * var["dtype"] : data type.
    tint : array_like or xarray.DataArray
        Time interval: the start and stop times as ISO 8601 str, datetime64
        or datetime.datetime, or a time series (its first and last times), as
        `pyrfu.pyrf.time_clip`.
    mms_id : int or str
        Index of the spacecraft.
    tar_path : str
        Target path to put files.
    data_path : str, Optional
        Local path to MMS data. Default uses the local path of the MMS
        configuration (`pyrfu.mms.MMS_CFG_PATH`, set with `mms.db_init`).

    """

    _copy_listed(
        lambda root: list_files(tint, mms_id, var, data_path=root), tar_path, data_path
    )
