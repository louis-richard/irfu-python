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


def _continues(peaks, last, k):
    r"""True if the peak k is later than the peak last and overlaps it in
    frequency (a common frequency bin)."""

    out = (
        peaks["i_t"][last] < peaks["i_t"][k]
        and peaks["i_low"][k] <= peaks["i_high"][last]
        and peaks["i_high"][k] >= peaks["i_low"][last]
    )

    return out


def _group_peaks(peaks, time, freq, max_gap, min_duration):
    r"""Wave packets of the spectral peaks of `_spectral_peaks`, at the times
    (s) and frequencies (Hz) of the spectrogram (Svenningsson et al. 2024,
    Bortnik et al. 2007).

    The peaks are taken in the order of time. A peak joins an open packet when
    it follows the last peak of the packet by less than max_gap wave periods
    1 / f* (f* the frequency of the packet so far, weighted by the peak
    powers) and overlaps it in frequency (a common frequency bin), so that
    simultaneous bands are separate packets; else it starts a new packet.
    The packets shorter than min_duration wave periods are left out.

    Returns a dict of arrays, one value per packet: t_start and t_end (s), f
    the frequency weighted by the peak powers, f_low and f_high the extreme
    frequencies of its peaks and p_max their maximum power; and label, the
    packet of each peak (-1 for the peaks left out)."""

    t_peak = np.asarray(time, dtype=np.float64)[peaks["i_t"]]
    freq = np.asarray(freq, dtype=np.float64)
    f_peak = freq[peaks["i_peak"]]
    p_max = peaks["p_max"]

    packets = []
    open_packets = []

    for k, t_k in enumerate(t_peak):
        # Close the packets whose wave periods have passed: tau* = sum(p) /
        # sum(p f)
        open_packets = [
            packet
            for packet in open_packets
            if t_k - t_peak[packet["members"][-1]]
            < max_gap * packet["power"] / packet["power_freq"]
        ]

        # The first open packet that the peak continues, else a new one
        packet = next(
            (pk for pk in open_packets if _continues(peaks, pk["members"][-1], k)),
            None,
        )

        if packet is None:
            packet = {"members": [], "power": 0.0, "power_freq": 0.0}
            packets.append(packet)
            open_packets.append(packet)

        packet["members"].append(k)
        packet["power"] += p_max[k]
        packet["power_freq"] += p_max[k] * f_peak[k]

    # Packets of at least min_duration wave periods
    label = np.full(len(t_peak), -1, dtype=np.int64)
    out = {key: [] for key in ["t_start", "t_end", "f", "f_low", "f_high", "p_max"]}

    for packet in packets:
        members = np.array(packet["members"])
        f_packet = packet["power_freq"] / packet["power"]
        duration = t_peak[members[-1]] - t_peak[members[0]]

        if duration < min_duration / f_packet:
            continue

        label[members] = len(out["f"])
        f_edges = freq[np.hstack([peaks["i_low"][members], peaks["i_high"][members]])]
        out["t_start"].append(t_peak[members[0]])
        out["t_end"].append(t_peak[members[-1]])
        out["f"].append(f_packet)
        out["f_low"].append(np.min(f_edges))
        out["f_high"].append(np.max(f_edges))
        out["p_max"].append(np.max(p_max[members]))

    out = {key: np.array(value, dtype=np.float64) for key, value in out.items()}
    out["label"] = label

    return out
