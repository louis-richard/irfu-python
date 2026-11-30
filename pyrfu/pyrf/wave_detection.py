#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np


def _spectral_peaks(power, background, threshold):
    r"""Spectral peaks of the spectrogram `power` (time, f): the runs of
    contiguous frequencies where power >= threshold * background (f,) or
    (time, f), several per time. NaN power (masked points) and NaN background
    are never in a peak.

    Returns a dict of arrays, one value per peak in the order of time and
    frequency: i_t the time index, i_low and i_high the first and last
    frequency indices of the run, i_peak the frequency index of its maximum
    power and p_max that power."""

    power = np.asarray(power, dtype=np.float64)
    n_t, n_f = power.shape

    with np.errstate(invalid="ignore"):
        above = power >= threshold * np.asarray(background, dtype=np.float64)

    # Runs of True along frequency, a False column on each side so that the
    # runs of different times are separate in the flattened array
    padded = np.zeros((n_t, n_f + 2), dtype=np.int8)
    padded[:, 1:-1] = above
    steps = np.diff(padded.ravel())
    starts = np.flatnonzero(steps == 1) + 1
    ends = np.flatnonzero(steps == -1)
    lengths = ends - starts + 1

    # Frequency of the maximum of each run: the samples of the runs sorted by
    # power within each run, the last one
    run = np.repeat(np.arange(len(starts)), lengths)
    flat = np.repeat(starts - np.cumsum(lengths) + lengths, lengths)
    flat += np.arange(len(run))
    p_flat = np.pad(power, ((0, 0), (1, 1))).ravel()
    order = np.lexsort((p_flat[flat], run))
    i_max = flat[order[np.cumsum(lengths) - 1]]

    out = {
        "i_t": starts // (n_f + 2),
        "i_low": starts % (n_f + 2) - 1,
        "i_high": ends % (n_f + 2) - 1,
        "i_peak": i_max % (n_f + 2) - 1,
        "p_max": p_flat[i_max],
    }

    return out
