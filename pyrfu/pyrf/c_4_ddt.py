#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from collections.abc import Sequence
from typing import Literal

# 3rd party imports
import numpy as np
from xarray import DataArray

# Local imports
from pyrfu._core.frames import _check_frames, _frame_attrs
from pyrfu._core.units import _check_units

from .avg_4sc import avg_4sc
from .c_4_grad import c_4_grad
from .gradient import gradient
from .resample import resample


def c_4_ddt(
    r_mms: Sequence[DataArray],
    f_mms: Sequence[DataArray],
    v_mms: Sequence[DataArray] | None = None,
    *,
    flag: Literal["convective", "partial"] = "convective",
) -> DataArray:
    r"""Time derivative of a scalar or vector field at the barycentre of the
    four spacecraft: the convective (material) derivative

    .. math::

        \frac{D f}{D t} = \frac{\partial f}{\partial t}
        + (\mathbf{u} \cdot \nabla) f,

    along the flow of velocity :math:`\mathbf{u}`, or the partial derivative
    :math:`\partial f / \partial t` at a fixed point of the frame of the
    positions.

    Parameters
    ----------
    r_mms : list of xarray.DataArray
        Time series of the positions of the four spacecraft (km).
    f_mms : list of xarray.DataArray
        Time series of the scalar or vector field at the four spacecraft.
    v_mms : list of xarray.DataArray, Optional
        Time series of the velocity of the flow at the four spacecraft
        (km/s), in the frame of the positions, for "convective".
    flag : {"convective", "partial"}, Optional
        Time derivative:
            * "convective" : the convective derivative along the flow
              (default).
            * "partial" : the partial derivative at a fixed point.

    Returns
    -------
    xarray.DataArray
        Time series of the time derivative of the field at the barycentre,
        in the units of the field per second (in the coordinate system of the
        inputs for a vector), on the time line of the field at the first
        spacecraft.

    Raises
    ------
    ValueError
        If flag is not one of the above, if v_mms is missing for
        "convective", if the field is not a scalar or a vector, or if the
        inputs are in different coordinate systems (``COORDINATE_SYSTEM``).

    See Also
    --------
    pyrfu.pyrf.c_4_grad, pyrfu.pyrf.gradient

    Notes
    -----
    The time derivative of the average of the four spacecraft (``gradient``)
    is that along the barycentre, which moves at the velocity
    :math:`\mathbf{v}_b` of the average of the positions:
    :math:`d \bar{f} / d t = \partial f / \partial t + (\mathbf{v}_b \cdot
    \nabla) f`. The partial derivative is :math:`d \bar{f} / d t -
    (\mathbf{v}_b \cdot \nabla) f` and the convective one :math:`d \bar{f} /
    d t + ((\mathbf{u} - \mathbf{v}_b) \cdot \nabla) f`, with the velocity at
    the barycentre the average of the four spacecraft. Velocities measured
    in the frame of the spacecraft differ from those in the frame of the
    positions by :math:`\mathbf{v}_b` (a few km/s for MMS). The gradient is
    that of a field varying linearly over the tetrahedron (``c_4_grad``).

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Magnetopause crossing of 16 October 2015

    >>> tint = ["2015-10-16T13:05:30", "2015-10-16T13:06:30"]
    >>> tint_long = pyrf.extend_tint(tint, [-60, 60])
    >>> ids = range(1, 5)
    >>> r_mms = [mms.get_data("r_gse_mec_srvy_l2", tint_long, i) for i in ids]
    >>> v_mms = [mms.get_data("vi_gse_fpi_brst_l2", tint, i) for i in ids]

    Convective derivative of the ion bulk velocity, the acceleration of the
    ion fluid (km/s^2)

    >>> dv_dt = pyrf.c_4_ddt(r_mms, v_mms, v_mms, flag="convective")

    """

    if flag not in ["convective", "partial"]:
        raise ValueError(f'flag must be "convective" or "partial", not {flag!r}')

    if flag == "convective" and v_mms is None:
        raise ValueError('v_mms is needed for the "convective" derivative')

    if f_mms[0].ndim not in [1, 2]:
        raise ValueError("f_mms must be time series of a scalar or a vector")

    # The positions in km (and the velocities in km/s), and the common
    # coordinate system of the inputs (checked)
    _check_units(r_mms[0], "km", "r_mms")
    frame = _check_frames({"r_mms": r_mms, "f_mms": f_mms, "v_mms": v_mms})

    # Field and its gradient (d f / d x_i at [time, i], d f_j / d x_i at
    # [time, j, i] for a vector) at the barycentre
    f_mms = [resample(f_s, f_mms[0]) for f_s in f_mms]
    f_avg = avg_4sc(f_mms)
    grad_f = c_4_grad(r_mms, f_mms, "grad").data

    # Velocity of the barycentre (km/s), and that of the advection
    v_b = resample(gradient(avg_4sc(r_mms)), f_avg).data

    if v_mms is not None and flag == "convective":
        _check_units(v_mms[0], "km/s", "v_mms")
        v_avg = avg_4sc([resample(v_xyz, f_avg) for v_xyz in v_mms]).data
        v_adv = v_avg - v_b
    else:
        v_adv = -v_b

    # Time derivative along the barycentre, plus the advection (the units of
    # the field per second)
    df_dt = gradient(f_avg)

    if f_avg.ndim == 1:
        advection = np.einsum("ti,ti->t", v_adv, grad_f)
        attrs = {}
    else:
        advection = np.einsum("ti,tji->tj", v_adv, grad_f)
        attrs = _frame_attrs(frame)

    out = df_dt.copy(data=df_dt.data + advection)
    out.attrs.update(attrs)

    return out
