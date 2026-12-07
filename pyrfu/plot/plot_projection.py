#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from typing import Literal

# 3rd party imports
import matplotlib as mpl
import numpy as np
from matplotlib.patches import Circle

# Local imports
from .colorbar import colorbar as _add_colorbar


def _log_grid(v_x, v_y, v_min):
    r"""Grid of the projection with the radius log10(v / v_min) (0 below
    v_min), in decades, and v_min (km/s): the smallest non-zero speed of the
    grid if None."""

    speed = np.hypot(v_x, v_y)
    angle = np.arctan2(v_y, v_x)

    if v_min is None:
        v_min = np.min(speed[speed > 0])

    if v_min <= 0:
        raise ValueError(f"v_min must be positive, not {v_min}")

    radius = np.log10(np.maximum(speed, v_min) / v_min)

    return radius * np.cos(angle), radius * np.sin(angle), v_min


def _decade_circles(axis, v_min, vlim):
    r"""Circles at the powers of 10 of the speed above v_min up to vlim
    (km/s), labelled, on the log10(v / v_min) radius."""

    for k in range(int(np.floor(np.log10(v_min))) + 1, int(np.log10(vlim)) + 1):
        radius = k - np.log10(v_min)
        circle = Circle((0, 0), radius, fill=False, lw=0.6, ec="k")
        axis.add_patch(circle)
        axis.text(
            radius * np.cos(np.pi / 4),
            radius * np.sin(np.pi / 4),
            f"$10^{{{k}}}$ km/s",
            fontsize="small",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.7},
        )


def plot_projection(
    axis,
    v_x,
    v_y,
    f_mat,
    vlim: float = 1e3,
    clim: list | None = None,
    cmap: str | None = None,
    colorbar: Literal["right", "top", "none"] = "right",
    *,
    v_scale: Literal["linear", "log"] = "linear",
    v_min: float | None = None,
):
    r"""Plot the projection of the distribution.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Axis to plot.
    v_x : ndarray
        X axis velocity grid, in km/s (plotted in 10^3 km/s, or on the
        logarithmic radius with `v_scale` "log").
    v_y : ndarray
        Y axis velocity grid, in km/s (plotted in 10^3 km/s, or on the
        logarithmic radius with `v_scale` "log").
    f_mat : ndarray
        Projected distribution, plotted as its base-10 logarithm.
    vlim : float, Optional
        Maximum velocity of the axes, in km/s. Default is 1000.
    clim : list, Optional
        Limits of the colour scale, [min, max] of log10(f_mat). Default is
        the range of the data.
    cmap : str, Optional
        Colormap. Default is matplotlib's default (``image.cmap``, set by the
        pyrfu style).
    colorbar : {"right", "top", "none"}, Optional
        Location of the colorbar. Default is "right".
    v_scale : {"linear", "log"}, Optional
        Scale of the speed. "log" plots the polar grid of
        :func:`pyrfu.mms.vdf_projection` (2D `v_x` and `v_y`) with the radius
        log10(v / `v_min`), 0 below `v_min`, labels the circles of the powers
        of 10 of the speed and hides the x and y ticks. Default is "linear".
    v_min : float, Optional
        Speed at the centre with `v_scale` "log", in km/s. Default is the
        smallest non-zero speed of the grid.

    Returns
    -------
    axis : matplotlib.axes.Axes
        Axis.
    caxis : matplotlib.axes.Axes or None
        Colorbar axis, None if colorbar is "none".

    Raises
    ------
    TypeError
        If `cmap` is not a string.
    ValueError
        If `colorbar` is not "right", "top" or "none", if `v_scale` is not
        "linear" or "log", or if `v_min` is not positive.

    Notes
    -----
    The logarithmic radius spreads the channels of a wide energy range: on
    the FPI-DES burst table of MMS1 on 2015-10-30 (11 eV to 24 keV, speeds
    from 1960 to 92600 km/s), the first ten channels take 6.5 % of the radius
    in speed and 29 % in log10(v).

    """

    if clim is None:
        clim = [None, None]

    if not cmap or isinstance(cmap, str):
        # get_cmap(None) is the image.cmap colormap; the stub omits None
        colormap = mpl.colormaps.get_cmap(cmap)  # type: ignore[arg-type]
    else:
        raise TypeError(
            "cmap must be a string. "
            "To add a custom colormap use mpl.colormaps.register(custom)."
        )

    # Coordinates of the plot: 10^3 km/s, or decades of the speed above v_min
    if v_scale == "linear":
        x_plot = v_x / 1e3
        y_plot = v_y / 1e3
        lim = vlim / 1e3
    elif v_scale == "log":
        x_plot, y_plot, v_min = _log_grid(v_x, v_y, v_min)
        lim = np.log10(vlim / v_min)
    else:
        raise ValueError(f"v_scale must be 'linear' or 'log', not {v_scale!r}")

    image = axis.pcolormesh(
        x_plot,
        y_plot,
        np.log10(f_mat.T),
        cmap=colormap,
        vmin=clim[0],
        vmax=clim[1],
    )
    axis.set_xlim([-lim, lim])
    axis.set_ylim([-lim, lim])
    axis.set_aspect("equal")

    if v_scale == "log":
        _decade_circles(axis, v_min, vlim)
        axis.set_xticks([])
        axis.set_yticks([])

    if colorbar in ["top", "right"]:
        caxis = _add_colorbar(image, axis, width=0.01, where=colorbar)
    elif colorbar == "none":
        caxis = None
    else:
        raise ValueError(f"colorbar must be 'right', 'top' or 'none', not {colorbar!r}")

    return axis, caxis
