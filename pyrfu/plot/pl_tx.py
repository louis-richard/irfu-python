#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from xarray import DataArray


def pl_tx(
    axis: Axes, inp_list: list[DataArray], comp: int = 0, colors: str = "mms", **kwargs
) -> Axes:
    r"""Line plot of 4 spacecraft time series.

    Parameters
    ----------
    axis : matplotlib.axes._axes.Axes
        Axis
    inp_list : list of xarray.DataArray
        Time series to plot
    comp: int, Optional
        Index of the column to plot. Default is 0.
    colors: {'cluster', 'mms'}, Optional
        Color cycle to use. Default uses MMS

    Other Parameters
    ----------------
    kwargs : dict
        Hash table of plot options.

    Returns
    -------
    axis : matplotlib.axes._axes.Axes
        Axis with matplotlib.lines.Line2D.

    Raises
    ------
    ValueError
        If `colors` is not "cluster" or "mms".
    NotImplementedError
        If the time series have more than 3 dimensions.

    """

    if axis is None:
        _, axis = plt.subplots(1)

    if colors.lower() not in ["cluster", "mms"]:
        raise ValueError(f"colors must be 'cluster' or 'mms', not {colors!r}")

    for i, inp in enumerate(inp_list):
        if inp.ndim == 1:
            data = inp.data[:, np.newaxis]
        elif inp.ndim == 2:
            data = inp.data
        elif inp.ndim == 3:
            data = np.reshape(
                inp.data,
                (inp.shape[0], inp.shape[1] * inp.shape[2]),
            )
        else:
            raise NotImplementedError("inp.ndim > 3 not implemented")

        time = inp.time
        axis.plot(time, data[:, comp], color=f"{colors}:{colors}{i + 1:d}", **kwargs)

    locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
    formatter = mdates.ConciseDateFormatter(locator)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(formatter)
    axis.grid(True, which="major", linestyle="-", linewidth="0.2", c="0.5")

    return axis
