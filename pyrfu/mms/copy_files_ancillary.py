#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from typing import Literal

# Local imports
from pyrfu.mms.copy_files import _copy_listed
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

    _copy_listed(
        lambda root: list_files_ancillary(tint, mms_id, product, data_path=root),
        tar_path,
        data_path,
    )
