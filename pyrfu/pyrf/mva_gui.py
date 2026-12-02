#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Contributed by Atlas Silverhult."""

# Built-in imports
from typing import Any

# 3rd party imports
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import dates, gridspec
from matplotlib.widgets import Button, SpanSelector

# Local imports
from .mva import mva
from .new_xyz import new_xyz
from .norm import norm
from .time_clip import _time_interval, time_clip

__all__ = ["mva_gui"]

_LEGEND: dict[str, Any] = {
    "ncol": 1,
    "loc": "center left",
    "frameon": True,
    "framealpha": 1,
    "bbox_to_anchor": (1, 0.5),
}


def _oriented(lmn):
    r"""MVA frame with the largest component of L and of M positive, and
    N = L x M (right-handed): the signs of the eigenvectors are arbitrary."""

    out = lmn.copy()

    for i in range(2):
        out[:, i] *= np.sign(out[np.argmax(np.abs(out[:, i])), i])

    out[:, 2] = np.cross(out[:, 0], out[:, 1])
    return out


def _units_label(axis, inp):
    r"""Units of inp as the label of the y axis, if it has any."""

    if inp.attrs.get("UNITS"):
        axis.set_ylabel(f"[{inp.attrs['UNITS']}]")


def mva_gui(inp, *, flag: str = "mvar"):
    r"""Interactive minimum variance analysis (MVA): select a time interval
    with the mouse on the upper panel to compute its MVA frame.

    Parameters
    ----------
    inp : xarray.DataArray
        Time series of a vector (time, 3), e.g. the magnetic field.
    flag : {"mvar", "<bn>=0", "td"}, Optional
        Constraint of the MVA, see `pyrfu.pyrf.mva`. Default is "mvar".

    Returns
    -------
    out : MvaGui
        The GUI. Keep a reference to it while using it (the figure stops
        responding otherwise). After a selection, its attributes tint (start
        and end of the selection, numpy.datetime64), lamb (variances along L,
        M and N) and lmn (L, M and N as the columns), and its method
        get_minvar() (N), give the results; None (RuntimeError for
        get_minvar()) before a selection or after Reset. Its method
        select(tint) selects a time interval as with the mouse.

    Notes
    -----
    The signs of the eigenvectors are arbitrary: L and M are taken with their
    largest component positive, and N = L x M. A selection of less than 4
    samples is ignored (the variance matrix of 3 samples, in a plane, has a
    zero minimum variance). The middle panel shows the whole time series in the
    LMN frame of the selection (shaded), the lower panels the hodograms of the
    selection (+ at its start).

    See Also
    --------
    pyrfu.pyrf.mva

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Magnetic field across the magnetopause

    >>> tint = ["2015-10-16T13:05:30.000", "2015-10-16T13:06:00.000"]
    >>> b_xyz = mms.get_data("b_gse_fgm_brst_l2", tint, 1)

    Select the crossing on the upper panel, then get its normal

    >>> gui = pyrf.mva_gui(b_xyz)
    >>> normal = gui.get_minvar()

    Or select it from the code

    >>> gui.select(["2015-10-16T13:05:42.000", "2015-10-16T13:05:48.000"])

    """

    out = MvaGui(inp, flag)

    return out


# The widgets must stay referenced (they stop responding otherwise)
class MvaGui:  # pylint: disable=too-many-instance-attributes
    r"""Figure and results of `pyrfu.pyrf.mva_gui`."""

    def __init__(self, inp, flag: str = "mvar"):
        # Checks the input and the constraint
        mva(inp, flag)

        self.b = inp
        self.t = inp.time.data
        self.flag = flag

        # Results of the selection
        self.tint = None
        self.lamb = None
        self.lmn = None

        self.fig = plt.figure(figsize=(10, 8))
        grid = gridspec.GridSpec(
            3, 3, top=0.9, left=0.07, right=0.88, hspace=0.35, wspace=0.4
        )
        # Time series, LMN frame, hodograms (min/max and interm/max), results
        for spec in [grid[0, :], grid[1, :], grid[2, 0], grid[2, 1], grid[2, 2]]:
            self.fig.add_subplot(spec)

        self.fig.axes[4].axis("off")

        # pyrfu.plot imports pyrfu.pyrf: imported here, not with pyrfu.pyrf
        from ..plot import plot_line  # pylint: disable=import-outside-toplevel

        ax_inp = self.fig.axes[0]
        plot_line(ax_inp, inp)
        plot_line(ax_inp, norm(inp), color="black")
        _units_label(ax_inp, inp)
        ax_inp.set_title("Select the interval of the MVA")
        ax_inp.legend(["x", "y", "z", "abs"], **_LEGEND)

        axreset = self.fig.add_axes((0.9, 0.66, 0.06, 0.03))
        self.resetbutton = Button(axreset, "Reset", hovercolor="0.75")
        self.resetbutton.on_clicked(self.reset_selection)

        # The handles of the span selector, at 0 (1970) until a selection,
        # would extend the time axis
        xlim = ax_inp.get_xlim()
        self.span = SpanSelector(
            ax_inp,
            self.update_onselect,
            "horizontal",
            useblit=True,
            props={"alpha": 0.2, "facecolor": "gold"},
            interactive=True,
            drag_from_anywhere=True,
        )
        ax_inp.set_xlim(xlim)

    def reset_selection(self, event=None):  # pylint: disable=unused-argument
        r"""Clears the selection and its results."""

        self.span.set_visible(False)

        for axis in self.fig.axes[1:5]:
            axis.clear()

        self.fig.axes[4].axis("off")
        self.tint = None
        self.lamb = None
        self.lmn = None
        self.fig.canvas.draw_idle()

    def select(self, tint):
        r"""Selects the time interval tint (str in ISO 8601 format or
        numpy.datetime64), as with the mouse."""

        t_num = dates.date2num(np.array(_time_interval(tint)))
        self.span.extents = tuple(t_num)
        self.span.set_visible(True)
        self.update_onselect(*t_num)

    def update_onselect(self, tmin, tmax):
        r"""MVA of the selection from tmin to tmax (Matplotlib dates)."""

        tint = [
            np.datetime64(dates.num2date(tmin).replace(tzinfo=None), "ns"),
            np.datetime64(dates.num2date(tmax).replace(tzinfo=None), "ns"),
        ]
        inp_clip = time_clip(self.b, tint)

        if len(inp_clip.time) < 4:
            return

        _, lamb, lmn = mva(inp_clip, self.flag)

        self.tint = tint
        self.lamb = lamb
        self.lmn = _oriented(lmn)
        self.update_fig(new_xyz(inp_clip, self.lmn, "lmn"))
        self.fig.canvas.draw_idle()

    def update_fig(self, inp_lmn):
        r"""Plots the time series in the LMN frame, the hodograms of the
        selection inp_lmn and the results."""

        # pyrfu.plot imports pyrfu.pyrf: imported here, not with pyrfu.pyrf
        from ..plot import plot_line  # pylint: disable=import-outside-toplevel

        ax_lmn, ax_min, ax_int, ax_txt = self.fig.axes[1:5]

        for axis in [ax_lmn, ax_min, ax_int, ax_txt]:
            axis.clear()

        b_lmn = new_xyz(self.b, self.lmn, "lmn")
        plot_line(ax_lmn, b_lmn)
        plot_line(ax_lmn, norm(b_lmn), color="black")
        ax_lmn.axvspan(*dates.date2num(self.tint), color="gold", alpha=0.2)
        ax_lmn.legend(["max", "interm", "min", "abs"], **_LEGEND)
        _units_label(ax_lmn, self.b)
        ax_lmn.set_title("MVA frame of the selection")

        for axis, i_x in [(ax_min, 2), (ax_int, 1)]:
            axis.plot(inp_lmn.data[:, i_x], inp_lmn.data[:, 0], color="black")
            axis.plot(inp_lmn.data[0, i_x], inp_lmn.data[0, 0], "k+", ms=10)
            axis.set_xlabel(["max", "interm", "min"][i_x])
            axis.set_ylabel("max")
            axis.set_aspect("equal", adjustable="datalim")

        lamb = self.lamb

        # Ratios inf for a zero variance (e.g. a constant component)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = lamb[:2] / lamb[1:]

        text = (
            f"$\\lambda_1$ = {lamb[0]:.3g}\n"
            f"$\\lambda_2$ = {lamb[1]:.3g}\n"
            f"$\\lambda_3$ = {lamb[2]:.3g}\n\n"
            f"$\\lambda_1 / \\lambda_2$ = {ratios[0]:.2g}\n"
            f"$\\lambda_2 / \\lambda_3$ = {ratios[1]:.2g}\n\n"
        )

        for i, name in enumerate(["L", "M", "N"]):
            text += f"{name} = {np.array2string(self.lmn[:, i], precision=2)}\n"

        ax_txt.axis("off")
        ax_txt.text(0, 1, text, ha="left", va="top", transform=ax_txt.transAxes)

    def get_minvar(self):
        r"""Minimum variance direction N of the selection.

        Raises
        ------
        RuntimeError
            If no interval is selected.

        """

        if self.lmn is None:
            raise RuntimeError("Normal has not been calculated yet")

        out = self.lmn[:, 2].copy()

        return out
