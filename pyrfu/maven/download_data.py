#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import logging
import os
import re
import warnings
from datetime import datetime, timedelta

# 3rd party imports
import numpy as np
import requests

# Local imports
from pyrfu._core.user_config import check_file_name, local_data_dir

from ..mms.download_data import _download_file
from ..mms.list_files_sdc import SDC_TIMEOUT
from .db_init import config_path

logger = logging.getLogger(__name__)

LASP_PUBL = "https://lasp.colorado.edu/maven/sdc/public/files/api/v1/"


def _login_lasp():
    r"""Session to the public MAVEN SDC (no login)."""
    return requests.Session()


def _construct_url(tint, var, lasp_url):
    r"""Construct the url that return a json-formatted string of science
    filenames that are available for download according to:
    https://lasp.colorado.edu/mms/sdc/team/about/how-to/
    """

    tint = np.array(tint).astype("<M8[ns]").astype(str)
    tint = [datetime.strptime(t_[:-3], "%Y-%m-%dT%H:%M:%S.%f") for t_ in tint]
    start_date = tint[0].strftime("%Y-%m-%d")
    end_date = tint[1].strftime("%Y-%m-%d")

    # If start and end are on the same add one day to end date
    if end_date == start_date:
        tint[1] += timedelta(days=1)
        end_date = tint[1].strftime("%Y-%m-%d")

    url = f"{lasp_url}search/science/fn_metadata/file_info?"

    url = f"{url}instrument={var['inst']}"
    url = f"{url}&level={var['level']}"
    url = f"{url}&start_date={start_date}&end_date={end_date}"

    if "file_extension" in var:
        url = f"{url}&file_extension={var['file_extension']}"

    return url


def _make_path(file, var, lasp_url, data_path: str | None = None):
    r"""Construct path of the data file using the standard convention,
    <data_path>/<inst>/<level>/YYYY/MM, the year and month of the date field
    of the file name (YYYYMMDD or YYYYMMDDThhmmss, after the descriptor if
    any, e.g. mvn_kp_insitu_20150101_v26_r01.tab)."""

    if data_path:
        data_path = os.path.normpath(data_path)
    else:
        data_path = local_data_dir(config_path())

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"local data directory {data_path} doesn't exist")

    check_file_name(file["file_name"])

    # The date field, a whole field of the name followed by _ or .
    date = re.search(r"_(\d{4})(\d{2})\d{2}(?:T\d{6})?(?=[_.])", file["file_name"])

    if date is None:
        raise ValueError(f"No date in the MAVEN file name {file['file_name']}")

    path_list = [
        data_path,  # root path to data
        var["inst"],  # instrument sub-directory
        var["level"],  # data level sub-directory
        date.group(1),  # year sub-directory
        date.group(2),  # month sub-directory
    ]

    out_path = os.path.join(*path_list)
    out_file = os.path.join(*path_list, file["file_name"])

    download_url = (
        f"{lasp_url}search/science/fn_metadata/download?file={file['file_name']}"
    )

    return out_path, out_file, download_url


def _wanted(file_name: str, var: dict) -> bool:
    r"""File of the request: of the plan (MAG coordinates, the end of the
    fourth field of the MAG file names, e.g. "pl" in
    mvn_mag_l2_2015001pl_20150101_v01_r01.sts) and of the file extension,
    when var has them. With a plan and no extension, the .sts files."""

    if "plan" in var and file_name.split("_")[3][7:] != var["plan"]:
        return False

    extension = var.get("file_extension", "sts" if "plan" in var else None)
    return extension is None or file_name.endswith(f".{extension}")


def download_data(
    var, tint, login: str = "", password: str = "", data_path: str | None = None
):
    r"""Downloads files containing field `var_str` over the time interval
    `tint`. The files are saved to `data_path`.

    Parameters
    ----------
    var : dict
        Hashtable containing:

        - inst: instrument acronym (acc, euv, iuv, kp, lpw, mag, ngi, pfp, sep,
          sta, swe, swi)
        - level: data levels (l1a, l1b, l2, l3, insitu (KP only), iuv (KP only))
        - plan (Optional): MAG coordinates, e.g. "pl" (planetocentric) or
          "ss" (sun-state), the end of the fourth field of the MAG file names
          (mvn_mag_l2_2015001pl_20150101_v01_r01.sts); with a plan, the .sts
          files unless file_extension is given
        - file_extension (Optional): e.g. "cdf" or "sts"

        Without plan and file_extension, all the files found are downloaded.

    tint : list of str
        Time interval.
    login : str, Optional
        Login to LASP MAVEN: not implemented, the public data
        (https://lasp.colorado.edu/maven/sdc/public/) are downloaded.
    password : str, Optional
        Password to LASP MAVEN: not implemented, see `login`.
    data_path : str, Optional
        Path of MAVEN data. Default uses the local data directory of the
        MAVEN configuration (see `pyrfu.maven.db_init`).

    Raises
    ------
    FileNotFoundError
        If the data path doesn't exist, if no file is found, or none of the
        plan and file extension.
    requests.HTTPError
        If the search or a download fails.
    ValueError
        If a file name has no date (YYYYMMDD) field.

    Notes
    -----
    Each file is downloaded to a temporary file next to it, moved to its name
    when complete: a failed download leaves no file.

    """

    lasp_url = LASP_PUBL

    if login or password:
        logger.info("login not implemented: the public data are downloaded")

    headers = {"User-Agent": "pyrfu"}

    url = _construct_url(tint, var, lasp_url)

    # The session is closed also if the search or a download fails
    with _login_lasp() as sdc_session:
        # List the files, HTTPError on an error page
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ResourceWarning)
            response = sdc_session.get(
                url, verify=True, headers=headers, timeout=SDC_TIMEOUT
            )
            response.raise_for_status()
            http_json = response.json()

        files = [f for f in http_json["files"] if _wanted(f["file_name"], var)]

        if not files:
            raise FileNotFoundError("No files to download!!")

        for file in files:
            _, out_file, dwl_url = _make_path(file, var, lasp_url, data_path)

            logger.info("Downloading %s from %s...", file["file_name"], dwl_url)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ResourceWarning)
                _download_file(
                    sdc_session, dwl_url, headers, out_file, file.get("file_size")
                )
