#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Based on the timing GUI of Atlas Silverhult."""

# Built-in imports
from typing import Any

# 3rd party imports
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import dates, gridspec
from matplotlib.widgets import Button
from xarray import DataArray

# Local imports
from pyrfu._core.frames import _check_frames

from .c_4_v import c_4_v
from .c_4_v_xcorr import c_4_v_xcorr
from .datetime642iso8601 import datetime642iso8601
from .ts_scalar import ts_scalar

__all__ = ["c_4_v_gui"]

_LEGEND: dict[str, Any] = {
    "ncol": 1,
    "loc": "center left",
    "frameon": True,
    "framealpha": 1,
    "bbox_to_anchor": (1, 0.5),
}


def _signal(inp, component):
    r"""Scalar time series of inp: inp itself, its component of index
    component, or its projection on the direction component."""

    if not isinstance(inp, DataArray):
        raise TypeError("b_mms must be a list of xarray.DataArray")

    if inp.ndim == 1:
        return inp

    if np.ndim(component) == 0:
        if component not in [0, 1, 2]:
            raise ValueError(f"component must be 0, 1, 2 or a vector, not {component}")

        data = inp.data[:, component]
    else:
        direction = np.asarray(component, dtype=np.float64)
        norm = np.linalg.norm(direction)

        if direction.shape != (3,) or np.isnan(norm) or norm == 0:
            raise ValueError("component must be 0, 1, 2 or a non-zero 3D vector")

        data = inp.data[:, :3] @ (direction / norm)

    out = ts_scalar(inp.time.data, data, attrs={"UNITS": inp.attrs.get("UNITS", "")})

    return out


def c_4_v_gui(
    b_mms: list[DataArray],
    r_mms: list[DataArray],
    *,
    component=0,
    frame: str = "spacecraft",
):
    r"""Interactive four-spacecraft timing: click the crossing time of each
    spacecraft on the upper panel to get the velocity of the structure.

    The spacecraft to click next is the highlighted one (MMS1 to MMS4, then
    MMS1 again to move its time). The lower panel shows the signals shifted
    by the delays to MMS1, to check that they align. Refine fits the delays
    by cross-correlation (`pyrfu.pyrf.c_4_v_xcorr`) on the visible interval
    (zoom on the structure first), from the clicked delays, and gives their
    errors; Reset clears the times.

    Parameters
    ----------
    b_mms : list of xarray.DataArray
        Time series of the four spacecraft, scalar or vector (e.g. the
        magnetic field).
    r_mms : list of xarray.DataArray
        Positions of the four spacecraft in km, in the coordinate system of
        the vectors.
    component : int or array_like, Optional
        For vectors, the component to time: its index (0, 1 or 2), or a
        direction, the same for the four spacecraft (e.g. L of
        `pyrfu.pyrf.mva` on their average). Default is 0.
    frame : {"spacecraft", "positions"}, Optional
        Frame of the velocity, see `pyrfu.pyrf.c_4_v`. Default is
        "spacecraft".

    Returns
    -------
    out : C4VGui
        The GUI. Keep a reference to it while using it (the figure stops
        responding otherwise). Its attributes times (the crossing times,
        numpy.datetime64), dt (delays to MMS1, s), v (velocity, km/s), speed
        (km/s) and normal give the results, None before the four times are
        set; after Refine, d_speed (km/s) and d_theta (smallest and largest
        errors of the direction, rad) their errors (`pyrfu.pyrf.c_4_v_xcorr`).
        Its methods select(times) and refine() do the same as the mouse and
        the button.

    Raises
    ------
    ValueError
        If b_mms or r_mms does not have four time series, if component is
        not 0, 1, 2 or a direction, or if the time series of b_mms (or of
        r_mms) are in different coordinate systems (``COORDINATE_SYSTEM``).

    See Also
    --------
    pyrfu.pyrf.c_4_v, pyrfu.pyrf.c_4_v_xcorr

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Magnetic field and positions of the four spacecraft

    >>> tint = ["2015-10-16T13:05:30.000", "2015-10-16T13:06:00.000"]
    >>> b_mms = [mms.get_data("b_gse_fgm_brst_l2", tint, i) for i in range(1, 5)]
    >>> r_mms = [mms.get_data("r_gse_mec_srvy_l2", tint, i) for i in range(1, 5)]

    Click the crossing of B_z on the upper panel, then get the velocity

    >>> gui = pyrf.c_4_v_gui(b_mms, r_mms, component=2)
    >>> v = gui.v

    """

    out = C4VGui(b_mms, r_mms, component, frame)

    return out


# The widgets must stay referenced (they stop responding otherwise)
class C4VGui:  # pylint: disable=too-many-instance-attributes
    r"""Figure and results of `pyrfu.pyrf.c_4_v_gui`."""

    def __init__(self, b_mms, r_mms, component=0, frame="spacecraft"):
        if len(b_mms) != 4 or len(r_mms) != 4:
            raise ValueError(
                "b_mms and r_mms must have the time series of 4 spacecraft"
            )

        if frame not in ["spacecraft", "positions"]:
            raise ValueError(
                f'frame must be "spacecraft" or "positions", not {frame!r}'
            )

        # Before the signals drop the coordinate systems of the vectors
        _check_frames({"b_mms": b_mms})
        _check_frames({"r_mms": r_mms})

        self.s_mms = [_signal(b, component) for b in b_mms]
        self.r_mms = r_mms
        self.frame = frame
        self.index = 0
        self.times: list = [None] * 4
        self._reset_results()

        self.fig = plt.figure(figsize=(10, 8))
        grid = gridspec.GridSpec(
            3,
            1,
            height_ratios=[3, 3, 1.2],
            top=0.95,
            bottom=0.03,
            left=0.08,
            right=0.85,
            hspace=0.35,
        )
        # The shifted signals on the time axis of the signals (zoomed together)
        axis = self.fig.add_subplot(grid[0])
        self.fig.add_subplot(grid[1], sharex=axis)
        self.fig.add_subplot(grid[2])

        self.fig.axes[2].axis("off")
        self._plot_signals()

        axrefine = self.fig.add_axes((0.87, 0.12, 0.1, 0.04))
        self.refinebutton = Button(axrefine, "Refine", hovercolor="0.75")
        self.refinebutton.on_clicked(self.refine)
        axreset = self.fig.add_axes((0.87, 0.06, 0.1, 0.04))
        self.resetbutton = Button(axreset, "Reset", hovercolor="0.75")
        self.resetbutton.on_clicked(self.reset)

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self._update()

    def _reset_results(self):
        self.dt = None
        self.v = None
        self.speed = None
        self.normal = None
        self.d_speed = None
        self.d_theta = None

    def _plot_signals(self):
        r"""The four signals on the upper panel, the crossing times marked."""

        # pyrfu.plot imports pyrfu.pyrf: imported here, not with pyrfu.pyrf
        from ..plot import plot_line  # pylint: disable=import-outside-toplevel

        axis = self.fig.axes[0]
        axis.clear()
        handles = []

        for i, s_sc in enumerate(self.s_mms):
            alpha = 1.0

            if i != self.index:
                alpha = 0.3

            plot_line(axis, s_sc, color=f"mms:mms{i + 1}", alpha=alpha)
            handles.append(axis.lines[-1])

            if self.times[i] is not None:
                axis.axvline(self.times[i], color=f"mms:mms{i + 1}", linestyle="--")

        if self.s_mms[0].attrs.get("UNITS"):
            axis.set_ylabel(f"[{self.s_mms[0].attrs['UNITS']}]")

        axis.legend(handles, [f"MMS{i}" for i in range(1, 5)], **_LEGEND)
        axis.set_title(f"Click the crossing of MMS{self.index + 1}")

    def _on_click(self, event):
        r"""A click on the upper panel sets the time of the highlighted
        spacecraft (not while zooming or panning)."""

        toolbar = getattr(self.fig.canvas, "toolbar", None)

        if event.inaxes is not self.fig.axes[0] or event.button != 1:
            return

        if toolbar is not None and toolbar.mode:
            return

        time = np.datetime64(dates.num2date(event.xdata).replace(tzinfo=None), "ns")
        self.times[self.index] = time
        self.index = (self.index + 1) % 4
        self._update()

    def select(self, times):
        r"""Sets the crossing times of the four spacecraft (str in ISO 8601
        format or numpy.datetime64), as with the mouse."""

        if len(times) != 4:
            raise ValueError("times must have the crossing times of 4 spacecraft")

        self.times = [np.datetime64(t, "ns") for t in times]
        self.index = 0
        self._update()

    def reset(self, event=None):  # pylint: disable=unused-argument
        r"""Clears the times and the results."""

        self.times = [None] * 4
        self.index = 0
        self._update()

    def refine(self, event=None):  # pylint: disable=unused-argument
        r"""Fits the delays by cross-correlation on the visible interval, from
        the clicked delays (`pyrfu.pyrf.c_4_v_xcorr`), with their errors."""

        if any(t is None for t in self.times):
            self._message("Refine: set the four crossing times first")
            return

        x_min, x_max = self.fig.axes[0].get_xlim()
        tint = [
            np.datetime64(dates.num2date(x).replace(tzinfo=None), "ns")
            for x in [x_min, x_max]
        ]
        tau = (np.array(self.times) - self.times[0]) / np.timedelta64(1, "s")

        try:
            result = c_4_v_xcorr(
                list(datetime642iso8601(np.array(tint))),
                self.s_mms,
                self.r_mms,
                tau=tau,
                frame=self.frame,
            )
        except ValueError as err:
            self._message(f"Refine: {err}")
            return

        if not np.all(np.isfinite(result["tau"])):
            self._message("Refine: a delay is at the edge of the search window")
            return

        delays = (result["tau"] * 1e9).astype(np.int64).astype("timedelta64[ns]")
        self.times = list(self.times[0] + delays)
        self._update(result)

    def _update(self, result=None):
        r"""Results of the four times (from c_4_v, or of Refine), and the
        figure."""

        self._reset_results()

        # The zoom of the time axis (the signals are drawn at __init__), kept
        xlim = self.fig.axes[0].get_xlim()

        if all(t is not None for t in self.times):
            self.dt = (np.array(self.times) - self.times[0]) / np.timedelta64(1, "s")

            if result is None:
                self.v = c_4_v(self.r_mms, list(self.times), frame=self.frame)
            else:
                self.v = result["v"]
                self.d_speed = result["d_speed"]
                self.d_theta = result["d_theta"]

            self.speed = float(np.linalg.norm(self.v))
            self.normal = self.v / self.speed

        self._plot_signals()
        self._plot_shifted()
        self.fig.axes[0].set_xlim(xlim)

        self._message()
        self.fig.canvas.draw_idle()

    def _plot_shifted(self):
        r"""The signals shifted by the delays to MMS1 on the lower panel."""

        # pyrfu.plot imports pyrfu.pyrf: imported here, not with pyrfu.pyrf
        from ..plot import plot_line  # pylint: disable=import-outside-toplevel

        axis = self.fig.axes[1]
        axis.clear()

        if self.dt is None:
            return

        for i, s_sc in enumerate(self.s_mms):
            shift = np.timedelta64(int(round(self.dt[i] * 1e9)), "ns")
            shifted = s_sc.assign_coords(time=s_sc.time.data - shift)
            plot_line(axis, shifted, color=f"mms:mms{i + 1}")

        axis.legend([f"MMS{i}" for i in range(1, 5)], **_LEGEND)
        axis.set_title("Shifted to MMS1")

    def _message(self, text=None):
        r"""Results, or text (e.g. an error), on the lower panel of text."""

        axis = self.fig.axes[2]
        axis.clear()
        axis.axis("off")

        if text is None and self.dt is not None:
            text = (
                f"dt [s] = {np.array2string(self.dt, precision=4)}\n"
                f"V [km/s] = {np.array2string(self.v, precision=1)}, "
                f"|V| = {self.speed:.1f} km/s\n"
                f"n = {np.array2string(self.normal, precision=3)}"
            )

            if self.d_speed is not None:
                d_theta = np.rad2deg(self.d_theta)
                text += (
                    f"\nerrors: |V| {self.d_speed:.1f} km/s, n {d_theta[0]:.1f} "
                    f"to {d_theta[1]:.1f} deg (Refine)"
                )

        if text is not None:
            axis.text(0, 1, text, ha="left", va="top", transform=axis.transAxes)

        self.fig.canvas.draw_idle()
