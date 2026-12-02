#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from collections.abc import Sequence

# 3rd party imports
import numpy as np
from scipy import signal
from xarray import DataArray

# Local imports
from pyrfu._core.time import _seconds

from .filt import filt


def instantaneous_frequency(
    inp: DataArray,
    *,
    f_range: Sequence[float] | None = None,
    n_av: int | None = None,
    method: str = "mean",
) -> DataArray:
    r"""Instantaneous frequency of a signal, the rate of change of the phase
    of its analytic signal [1]_

    .. math::

        f(t) = \frac{1}{2 \pi} \frac{d \phi}{d t}, \quad
        \phi = \arg\left(x + i \mathcal{H}(x)\right),

    with :math:`\mathcal{H}` the Hilbert transform, for each component.

    Parameters
    ----------
    inp : xarray.DataArray
        Time series of the signal (scalar or vector, e.g. E or B).
    f_range : array_like, Optional
        Frequency band [f_min, f_max] (Hz) of a band-pass filter applied
        first (``pyrf.filt``, order 5). Default is no filter.
    n_av : int, Optional
        Number of samples of a moving average of the frequency (odd for a
        centred window). Default is no average.
    method : {"mean", "median"}, Optional
        Moving average: mean or median of the samples of the window, fewer
        at the ends. Default is "mean".

    Returns
    -------
    xarray.DataArray
        Time series of the instantaneous frequency (Hz) of each component,
        on the times of inp.

    Raises
    ------
    ValueError
        If method is not "mean" or "median".

    See Also
    --------
    pyrfu.pyrf.filt, pyrfu.pyrf.wavelet

    Notes
    -----
    The instantaneous frequency is meaningful for a narrow-band signal
    (one wave at a time): band-pass filter the signal around the wave
    (f_range) first. Where the amplitude of the analytic signal is small
    (between packets, or with several waves), the phase jumps and the
    frequency is noisy or negative; the moving median (method="median")
    rejects these spikes. The derivative of the unwrapped phase is the
    central difference on the times of the signal (one-sided at the ends),
    which for a uniform sampling equals the difference at the mid-times
    interpolated to the samples, as irfu-matlab
    irf_instantaneousfrequency. A NaN sample makes the analytic signal of
    its component NaN: fill or remove the gaps first.

    References
    ----------
    .. [1] Boashash, B. (1992), Estimating and interpreting the
           instantaneous frequency of a signal. I. Fundamentals, Proc. IEEE,
           80, 520-538, doi:10.1109/5.135376.

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Frequency of the waves in 15-30 Hz of the burst electric field, its
    moving median over 0.1 s (819 samples at 8192 Hz)

    >>> tint = ["2017-07-18T13:04:45", "2017-07-18T13:05:05"]
    >>> e_xyz = mms.get_data("e_dsl_edp_brst_l2", tint, 1)
    >>> f_inst = pyrf.instantaneous_frequency(
    ...     e_xyz, f_range=[15.0, 30.0], n_av=819, method="median"
    ... )

    """

    if method not in ["mean", "median"]:
        raise ValueError(f'method must be "mean" or "median", not {method!r}')

    # Band-pass filter around the wave
    if f_range is not None:
        inp = filt(inp, f_range[0], f_range[1], 5)

    # Unwrapped phase of the analytic signal of each component, and its
    # derivative on the times of the signal
    data = np.asarray(inp.data, dtype=np.float64)
    phase = np.unwrap(np.angle(signal.hilbert(data, axis=0)), axis=0)
    t_s = _seconds(inp.time.data, inp.time.data[0])
    freq = np.gradient(phase, t_s, axis=0) / (2 * np.pi)

    out = inp.copy(data=freq)
    out.attrs = {"UNITS": "Hz"}

    # Moving mean or median, over fewer samples at the ends
    if n_av is not None:
        rolling = out.rolling(time=n_av, center=True, min_periods=1)

        if method == "mean":
            out = rolling.mean()
        else:
            out = rolling.median()

        out.attrs = {"UNITS": "Hz"}

    return out
