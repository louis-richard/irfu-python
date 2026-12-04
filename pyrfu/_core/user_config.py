#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import contextlib
import json
import ntpath
import os
import posixpath
import shutil
import tempfile

# 3rd party imports
import platformdirs

# The pyrfu package, whose configuration files are only read
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


def user_config_path(file_name: str, package_cfg_path: str) -> str:
    r"""Path of a configuration file in the user configuration directory (e.g.
    ~/Library/Application Support/pyrfu on macOS, ~/.config/pyrfu on Linux),
    created from the configuration file of the package the first time. The
    package file is used if the user directory cannot be written (read only:
    `write_config` refuses it).

    Parameters
    ----------
    file_name : str
        Name of the configuration file in the user directory.
    package_cfg_path : str
        Path of the default configuration file distributed with the package.

    Returns
    -------
    path : str
        Path of the configuration file to read and write.

    """
    path = os.path.join(platformdirs.user_config_dir("pyrfu"), file_name)

    if not os.path.exists(path):
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            shutil.copyfile(package_cfg_path, path)
        except OSError:
            return package_cfg_path

    return path


def display_path(path: str) -> str:
    r"""`path` with the home directory written ~, for the messages: the logs
    then show no user name (e.g. in the saved outputs of notebooks)."""

    home = os.path.expanduser("~")
    path = str(path)

    if path == home or path.startswith(home + os.sep):
        out = "~" + path[len(home) :]
    else:
        out = path

    return out


def check_file_name(name: str) -> str:
    r"""`name` if it is a bare file name, ValueError otherwise. The names
    listed by a server are joined to a local folder: one with a separator
    (/, or \ on Windows), a drive (C:) or "." and ".." would point outside
    it, on any platform."""

    is_bare = name == posixpath.basename(name) == ntpath.basename(name)

    if not is_bare or name in ["", ".", ".."]:
        raise ValueError(f"Invalid file name {name!r} from the server")

    return name


def atomic_write(path: str, content) -> None:
    r"""Writes `content` (bytes or str) to `path` through a temporary file in
    the same directory, so that no reader sees a partial file."""

    if isinstance(content, bytes):
        mode = "wb"
    else:
        mode = "w"

    handle, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".part")

    try:
        with os.fdopen(handle, mode) as file:
            file.write(content)

        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise


def atomic_copy(src: str, dst: str) -> None:
    r"""Copies `src` to `dst` (with its times and permissions) through a
    temporary file next to `dst`, so that an interrupted copy leaves no
    partial file under the final name."""

    handle, tmp_path = tempfile.mkstemp(dir=os.path.dirname(dst), suffix=".part")
    os.close(handle)

    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise


def read_config(path: str) -> dict:
    r"""Content of the configuration file `path`."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_config(path: str, config: dict) -> None:
    r"""Writes the configuration `config` to `path` at once (a write that
    fails leaves the previous file).

    Raises
    ------
    PermissionError
        If `path` is in the pyrfu package: its configuration files are
        defaults, shared by all the users of the installation (and tracked by
        git in a checkout).

    """

    package_dir = os.path.normcase(_PACKAGE_DIR) + os.sep

    if os.path.normcase(os.path.realpath(path)).startswith(package_dir):
        raise PermissionError(
            f"Not writing {display_path(path)}, a configuration of the pyrfu "
            "package: the user configuration directory "
            f"{display_path(platformdirs.user_config_dir('pyrfu'))} could not be "
            "created or written (check its permissions)"
        )

    atomic_write(path, json.dumps(config))


def local_data_dir(path: str) -> str:
    r"""Local data directory of the configuration file `path` (MAVEN, SolO)."""
    out = os.path.normpath(read_config(path)["local_data_dir"])

    return out


def set_local_data_dir(config_path, data_dir: str) -> None:
    r"""Sets the local data directory in the configuration file of
    `config_path()` (MAVEN, SolO), called once data_dir is checked, so that no
    configuration file is created for a wrong path.

    Raises
    ------
    FileNotFoundError
        If data_dir doesn't exist.

    """
    data_dir = os.path.normpath(data_dir)

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"{data_dir} doesn't exist")

    path = config_path()
    config = read_config(path)
    config["local_data_dir"] = data_dir
    write_config(path, config)
