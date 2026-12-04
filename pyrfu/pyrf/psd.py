#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import logging

# 3rd party imports
import numpy as np
import xarray as xr
from scipy import signal, stats

# Local imports
from pyrfu._core.units import _attrs, _power, _ratio, _units

from .calc_fs import calc_fs

logger = logging.getLogger(__name__)


def psd(
    inp,
    n_fft: int = 256,
    n_overlap: int = 128,
    window: str = "hamming",
    d_flag: str = "constant",
    scaling: str = "density",
    *,
    confidence: float | None = None,
):
    r"""Estimate power spectral density using Welch's method.

    Welch's method [11]_ computes an estimate of the power spectral
    density by dividing the data into overlapping segments, computing a
    modified periodogram for each segment and averaging the
    periodograms.

    Parameters
    ----------
    inp : xarray.DataArray
        Time series of measurement values (scalar, vector or tensor). The
        spectrum is computed along time for each component.
    n_fft : int, Optional
        Length of the FFT used, if a zero padded FFT is desired.
        Default to 256.
    n_overlap : int, Optional
        Number of points to overlap between segments. The segments are
        2 * n_overlap long. Default to 128 (None gives 256-point segments with
        a 128-point overlap).
    window : str, Optional
        Desired window to use. It is passed to `get_window` to generate
        the window values, which are DFT-even by default.
        See "get_window" or a list of windows and required parameters.
        Default is "hamming".
    d_flag : str, Optional
        Specifies how to detrend each segment. It is passed as the
        "type" argument to the"detrend" function. Default to "constant".
    scaling : str, Optional
        Selects between computing the power spectral density
        ('density') where `Pxx` has units of V**2/Hz and computing the
        power spectrum ("spectrum") where "Pxx" has units of V**2, if
        `x` is measured in V and "fs" is measured in Hz. Default to 'density'
    confidence : float, Optional
        Confidence level (between 0 and 1, e.g. 0.95) of an interval of the
        spectrum, returned with it. Default is None (no interval).

    Returns
    -------
    out : xarray.DataArray
        Power spectral density or power spectrum of inp, with frequency ``f``
        as first dimension followed by the other dimensions of inp (e.g.,
        ``("f", "comp")`` for a vector). NaNs in inp propagate to the spectra.
    out_ci : xarray.DataArray
        With confidence only: the lower and upper bounds of the confidence
        interval of the spectrum, in its units, with the dimensions of out
        and a last dimension ``bound`` ("lower", "upper"); the confidence
        level and the equivalent degrees of freedom (Notes) in the
        attributes ``confidence`` and ``edf``.

    Raises
    ------
    ValueError
        If confidence is not between 0 and 1.

    Notes
    -----
    The confidence interval is that of a chi-square distribution of the
    spectrum of a Gaussian process, flat over the width of the spectral
    window, with :math:`\nu` equivalent degrees of freedom [11]_:
    :math:`[\nu P / \chi^2_\nu((1 + c) / 2), \nu P / \chi^2_\nu((1 - c) /
    2)]`, with c the confidence level and

    .. math::

        \nu = \frac{2 K}{1 + 2 \sum_{j=1}^{K-1} \frac{K - j}{K}
        \rho(j)}, \quad \rho(j) = \frac{\left(\sum_k w(k) w(k + j D)
        \right)^2}{\left(\sum_k w^2(k)\right)^2},

    for K segments overlapping by L - D of their L samples (w the window):
    2K without overlap, about 1.8 K for the default Hamming window and half
    overlap, 2 for an input shorter than a segment (a single periodogram of
    the whole input, as scipy.signal.welch). :math:`\nu` is halved at f = 0
    and at the Nyquist frequency.
    irfu-matlab irf_psd uses 2K whatever the overlap (with a warning) and
    does not scale its interval as the spectrum (a factor 2 / f_s). The
    detrending of the segments removes a little more.

    References
    ----------
    .. [11] P. Welch, "The use of the fast Fourier transform for the
            estimation of power spectra: A method based on time
            averaging over short, modified periodograms",
            IEEE Trans. Audio Electroacoust. vol. 15, pp. 70-73, 1967.

    """

    if n_overlap is None:
        n_persegs = 256
        n_overlap = n_persegs // 2
    else:
        n_persegs = 2 * n_overlap

    if n_fft < n_persegs:
        n_fft = n_persegs
        logger.warning("nfft < n_persegs. set to n_persegs")

    # An input shorter than a segment: one periodogram of the whole input
    # (scipy.signal.welch shortens the segment but keeps the overlap)
    if len(inp) < n_persegs:
        n_persegs = len(inp)
        n_overlap = 0

    # Sampling frequency from the time steps in ns
    f_samp = calc_fs(inp)

    freqs, p_xx = signal.welch(
        inp.data,
        nfft=n_fft,
        fs=f_samp,
        window=window,
        noverlap=n_overlap,
        detrend=d_flag,
        nperseg=n_persegs,
        scaling=scaling,
        return_onesided=True,
        axis=0,
    )

    # Frequency first, then the other dimensions (components) of the input
    coords = [freqs, *[inp.coords[dim].data for dim in inp.dims[1:]]]
    # Units squared, per Hz for a density
    units = _power(_units(inp), 2)

    if scaling == "density":
        units = _ratio(units, "Hz")

    out = xr.DataArray(
        p_xx, coords=coords, dims=["f", *inp.dims[1:]], attrs=_attrs({}, units)
    )
    out["f"].attrs["UNITS"] = "Hz"

    if confidence is None:
        return out

    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be between 0 and 1, not {confidence}")

    # Equivalent degrees of freedom of the average of the K overlapping
    # segments (Welch 1967), halved at f = 0 and at the Nyquist frequency
    step = n_persegs - n_overlap
    n_seg = (len(inp) - n_overlap) // step
    w_s = signal.get_window(window, n_persegs)

    # Lags j (in segments) of the segments that overlap, j D < L
    n_lags = min(n_seg, -(-n_persegs // step))
    rho = [
        np.sum(w_s[: n_persegs - j * step] * w_s[j * step :]) ** 2 / np.sum(w_s**2) ** 2
        for j in range(1, n_lags)
    ]
    edf = 2 * n_seg / (1 + 2 * sum((1 - j / n_seg) * r for j, r in enumerate(rho, 1)))
    edf_f = np.full(len(freqs), edf)
    edf_f[0] /= 2

    if n_fft % 2 == 0:
        edf_f[-1] /= 2

    edf_f = edf_f.reshape(-1, *[1] * (p_xx.ndim - 1))

    bounds = np.stack(
        [
            edf_f * p_xx / stats.chi2.ppf((1 + confidence) / 2, edf_f),
            edf_f * p_xx / stats.chi2.ppf((1 - confidence) / 2, edf_f),
        ],
        axis=-1,
    )
    out_ci = xr.DataArray(
        bounds,
        coords=[*coords, ["lower", "upper"]],
        dims=[*out.dims, "bound"],
        attrs={**out.attrs, "confidence": confidence, "edf": edf},
    )
    out_ci["f"].attrs["UNITS"] = "Hz"

    return out, out_ci
