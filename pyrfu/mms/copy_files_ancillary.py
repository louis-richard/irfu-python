#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import os
from typing import Literal

# Local imports
from pyrfu._core.user_config import atomic_copy
from pyrfu.mms.db_init import _read_config
from pyrfu.mms.list_files_ancillary import list_files_ancillary


def copy_files_ancillary(
    product: Literal["predatt", "predeph", "predq", "defatt", "defeph", "defq"],
    tint: list[str],
    mms_id: int | str,
    tar_path: str,
    data_path: str | None = None,
) -> None:
    r"""Copy ancillary files from the local data path to the target path.

    Parameters
    ----------
    product : {"predatt", "predeph", "predq", "defatt", "defeph", "defq"}
        Ancillary type.
    tint : array_like or xarray.DataArray
        Time interval: the start and stop times as ISO 8601 str, datetime64
        or datetime.datetime, or a time series (its first and last times), as
        `pyrfu.pyrf.time_clip`.
    mms_id : str or int
        Index of the spacecraft (not used for "defq" and "predq", which cover
        the four spacecraft).
    tar_path : str
        Target path.
    data_path : str, Optional
        Local path to MMS data. Default uses the local path of the MMS
        configuration (`pyrfu.mms.MMS_CFG_PATH`, set with `mms.db_init`).

    """

    # Normalize the target path and make sure it exists.
    tar_path = os.path.normpath(tar_path)

    if not os.path.exists(tar_path):
        raise FileNotFoundError(f"{tar_path} doesn't exist!!")

    root_path = os.path.normpath(data_path or _read_config()["local"])

    # Make sure the local path exists.
    if not os.path.exists(root_path):
        raise FileNotFoundError(f"{root_path} doesn't exist!!")

    # List files that matches the requirements (instrument, date level,
    # data type, data rate) in the time interval for the target spacecraft.
    files = list_files_ancillary(tint, mms_id, product, data_path=root_path)

    for file in files:
        # Make paths
        relative_path = os.path.relpath(file, root_path)
        path = os.path.join(tar_path, os.path.dirname(relative_path))
        target_file = os.path.join(path, os.path.basename(file))

        # Create directories in target path
        os.makedirs(path, exist_ok=True)

        # Copy through a temporary file: never a partial file under the
        # final name, which list_files_ancillary would take for data
        atomic_copy(file, target_file)
