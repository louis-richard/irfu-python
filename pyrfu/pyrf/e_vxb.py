#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np
import xarray as xr

# Local imports
from pyrfu._core.units import _check_units

from .resample import resample
from .ts_vec_xyz import ts_vec_xyz

# The despun spacecraft frames, a few tenths of a degree apart, taken as one
_DESPUN = ("dsl", "dmpa", "dbcs")


def _frame(v_xyz, b_xyz):
    # The frame of the inputs (COORDINATE_SYSTEM), checked: v_xyz and b_xyz
    # must be in the same frame when both say which; None if neither does
    frames = [inp.attrs.get("COORDINATE_SYSTEM") for inp in (v_xyz, b_xyz)]
    known = [str(frame) for frame in frames if frame]

    if len(known) == 2:
        # The code before ">" of the MMS labels (e.g. "GSE>Geocentric Solar
        # Ecliptic"), as cotrans
        same = [frame.lower().split(">")[0].strip() for frame in known]

        if all(frame in _DESPUN for frame in same):
            same = ["despun", "despun"]

        if same[0] != same[1]:
            raise ValueError(
                f"v_xyz ({known[0]}) and b_xyz ({known[1]}) must be in the same "
                "coordinate system"
            )

    if known:
        out = known[0]
    else:
        out = None

    return out


def e_vxb(v_xyz, b_xyz, flag: str = "vxb"):
    r"""Computes the convection electric field :math:`V\times B` (default)
    or the :math:`E\times B/|B|^{2}` drift velocity (flag="exb").

    Parameters
    ----------
    v_xyz : xarray.DataArray
        Time series of the velocity/electric field.
    b_xyz : xarray.DataArray
        Time series of the magnetic field.
    flag : {"vxb", "exb"}, Optional
        Method flag :
            * "vxb" : computes convection electric field (Default).
            * "exb" : computes ExB drift velocity.

    Returns
    -------
    out : xarray.DataArray
        Time series of the convection electric field/ExB drift velocity, in
        the coordinate system of the inputs (``COORDINATE_SYSTEM`` of
        `v_xyz`, else of `b_xyz`).

    Raises
    ------
    TypeError
        If v_xyz or b_xyz is not a xarray.DataArray.
    ValueError
        If flag is not "exb" or "vxb", or if v_xyz and b_xyz are in different
        coordinate systems (``COORDINATE_SYSTEM``; the despun frames DSL,
        DMPA and DBCS are taken as one).

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Time interval

    >>> tint = ["2019-09-14T07:54:00.000", "2019-09-14T08:11:00.000"]

    Spacecraft index

    >>> mms_id = 1

    Load magnetic field and electric field

    >>> b_xyz = mms.get_data("b_gse_fgm_srvy_l2", tint, mms_id)
    >>> e_xyz = mms.get_data("e_gse_edp_fast_l2", tint, mms_id)

    Compute ExB drift velocity

    >>> v_xyz_exb = pyrf.e_vxb(e_xyz, b_xyz,"ExB")

    """

    # The factors assume V in km/s (E in mV/m for "exb") and B in nT
    _check_units(v_xyz, "mV/m" if str(flag).lower() == "exb" else "km/s", "v_xyz")
    _check_units(b_xyz, "nT", "b_xyz")

    if not isinstance(flag, str) or flag.lower() not in ["exb", "vxb"]:
        raise ValueError(f'flag must be "exb" or "vxb", not {flag!r}')

    if not isinstance(b_xyz, xr.DataArray):
        raise TypeError("b_xyz must be a xarray.DataArray")

    if isinstance(v_xyz, xr.DataArray):
        b_xyz = resample(b_xyz, v_xyz)
    else:
        raise TypeError("v_xyz must be a xarray.DataArray")

    frame = _frame(v_xyz, b_xyz)

    if flag.lower() == "exb":
        res = 1e3 * np.cross(v_xyz.data, b_xyz.data, axis=1)
        res /= np.linalg.norm(b_xyz.data, axis=1)[:, None] ** 2

        attrs = {"UNITS": "km/s", "FIELDNAM": "Velocity", "LABLAXIS": "V"}

    else:
        res = -1e-3 * np.cross(v_xyz.data, b_xyz.data)

        attrs = {
            "UNITS": "mV/m",
            "FIELDNAM": "Electric field",
            "LABLAXIS": "E",
        }

    if frame is not None:
        attrs["COORDINATE_SYSTEM"] = frame

    out = ts_vec_xyz(b_xyz.time.data, res, attrs)

    return out
