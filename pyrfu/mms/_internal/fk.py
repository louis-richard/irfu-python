#!/usr/bin/env python
# -*- coding: utf-8 -*-

r"""Helpers shared by the frequency-wave number spectra of probe
interferometry."""

# 3rd party imports
import numpy as np


def _k_bins(k_val, power, k_max: float, n_k: int):
    r"""Power summed in `n_k` wave-number bins between -k_max and k_max, at each
    frequency.

    k_val and power are (time, f); the bins are given by their left edges (the
    last one closed on its right, values outside the range in the first or
    last bin) and the samples with a non-finite wave number are left out.
    Returns the left edges (n_k,) and the power (n_k, f)."""

    d_k = 2 * k_max / n_k
    k_vec = -k_max + np.arange(n_k) * d_k
    finite = np.isfinite(k_val)
    i_k = np.floor((k_val[finite] + k_max) / d_k).astype(np.int64)
    i_f = np.broadcast_to(np.arange(k_val.shape[1]), k_val.shape)[finite]
    out = np.zeros((n_k, k_val.shape[1]))
    np.add.at(out, (np.clip(i_k, 0, n_k - 1), i_f), power[finite])

    return k_vec, out
