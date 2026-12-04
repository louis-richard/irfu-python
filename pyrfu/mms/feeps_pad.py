#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import warnings
from typing import Literal

# 3rd party imports
import numpy as np
import xarray as xr

# Local imports
from pyrfu.mms._internal.epd import _energy_integral_units, _nan_reduce

from .feeps_active_eyes import feeps_active_eyes
from .feeps_omni import _DEFAULT_METHODS
from .feeps_pitch_angles import feeps_pitch_angles

# Angular response (finite field of view) of instruments electrons can use
# +/- 21.4 deg on each pitch angle as average response angle; ions can start
# with +/-10 deg, but both need to be further refined
angular_repsonse = {"electron": 21.4, "ion": 10}


def _pa_data_map(idx_maps, d_type, d_rate):
    pa_data_map = {}

    if d_rate == "srvy":
        pa_data_map[f"top-{d_type}"] = idx_maps[f"{d_type}-top"]
        pa_data_map[f"bottom-{d_type}"] = idx_maps[f"{d_type}-bottom"]
    else:
        # note: the following are indices of the top/bottom sensors in pa_data
        # they should be consistent with pa_dlimits.labels
        pa_data_map["top-electron"] = np.arange(9)
        pa_data_map["bottom-electron"] = np.arange(9, 18)

        # and ions:
        pa_data_map["top-ion"] = [0, 1, 2]
        pa_data_map["bottom-ion"] = [3, 4, 5]

    return pa_data_map


def _dpa_dflux(inp_dataset, pitch_angles, pa_data_map, energy, d_type, mms_id, combine):
    pa_times = pitch_angles.time
    pa_data = pitch_angles.data

    trange = np.datetime_as_string(
        np.hstack([np.min(pa_times.data), np.max(pa_times.data)]),
        "ns",
    )

    eyes = feeps_active_eyes(inp_dataset.attrs, list(trange), mms_id)

    sensor_types = ["top", "bottom"]

    n_times = len(pa_times)
    n_top = len(pa_data_map[f"top-{d_type}"])
    n_bottom = len(pa_data_map[f"bottom-{d_type}"])

    dflux, dpa = [np.zeros([n_times, n_top + n_bottom]) for _ in range(2)]

    for s_type in sensor_types:
        pa_map = pa_data_map[f"{s_type}-{d_type}"]

        particle_idxs = [eye - 1 for eye in eyes[s_type]]

        for isen, sensor_num in enumerate(particle_idxs):
            var_name = f"{s_type}-{sensor_num + 1:d}"

            # An eye missing from the dataset is left out
            if var_name not in inp_dataset:
                continue

            energies = inp_dataset[inp_dataset[var_name].dims[1]].data

            # assumes all energies are NaNs if the first is
            if np.isnan(energies[0]):
                continue

            # remove any 0s before averaging (on a float copy, not the input),
            # as IDL SPEDAS; the intensity errors (0 without counts) on the
            # same samples, but the counts kept (a zero count is a measurement)
            data = inp_dataset[var_name].data.astype(float)

            if combine not in ["sum", "integral"]:
                data = np.where(data == 0, np.nan, data)

            # energy indices to use:
            idx = np.where(
                np.logical_and(energies >= energy[0], energies <= energy[1]),
            )[0]

            if combine == "integral":
                dflux[:, pa_map[isen]] = _eye_integral(inp_dataset[var_name], idx)
            else:
                dflux[:, pa_map[isen]] = _nan_reduce(data[:, idx], 1, combine)

            dpa[:, pa_map[isen]] = pa_data[:, pa_map[isen]]

    # we need to replace the 0.0s left in after populating dpa with NaNs;
    # these 0.0s are left in there because these points aren't covered by
    # sensors loaded for this datatype/d_ratee
    dpa[dpa == 0] = "nan"

    return dpa, dflux


def _eye_integral(eye, idx):
    r"""Integral of the flux of an eye over its channels idx: the sum of the
    flux times the channel widths, from the energy bounds of the eye; NaN
    with a NaN channel or without channel."""

    bounds = [f"energy_{side}_bound_{eye.name}" for side in ["lower", "upper"]]

    if not all(bound in eye.coords for bound in bounds):
        raise ValueError(
            f"method='integral' needs the energy bounds of the eyes ({bounds[0]}, "
            f"{bounds[1]})"
        )

    width = eye[bounds[1]].data - eye[bounds[0]].data
    integral = np.sum(eye.data[:, idx] * width[idx], axis=1)

    return np.where(idx.size > 0, integral, np.nan)


def _pa_flux(pa_times, pa_bins, pa_labels, dpa, dflux, d_type, combine):
    n_pabins = len(pa_bins) - 1
    # Account for angular response
    dangresp = angular_repsonse[d_type]

    pa_flux = np.zeros([len(pa_times), int(n_pabins)])
    delta_pa = (pa_bins[1] - pa_bins[0]) / 2.0

    # Now loop through PA bins, find the telescopes where there is data in
    # those bins at each time and average it up! (comparisons with NaN pitch
    # angles are False)
    for ipa in range(n_pabins):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            ind = (dpa + dangresp >= pa_labels[ipa] - delta_pa) & (
                dpa - dangresp < pa_labels[ipa] + delta_pa
            )
        # Integrals of the eyes averaged as "mean" (the default of _nan_reduce)
        pa_flux[:, ipa] = _nan_reduce(np.where(ind, dflux, np.nan), 1, combine)

    if combine not in ["sum", "integral"]:
        pa_flux[pa_flux == 0] = "nan"  # fill any missed bins with NAN

    return pa_flux


def feeps_pad(
    inp_dataset,
    b_bcs,
    bin_size: float = 16.3636,
    energy: list | None = None,
    angles_from_bfield: bool = False,
    *,
    method: Literal["mean", "sum", "quadrature", "integral"] | None = None,
):
    r"""Compute pitch angle distribution using FEEPS data.

    Parameters
    ----------
    inp_dataset : xarray.Dataset
        Energy spectrum of all eyes.
    b_bcs : xarray.DataArray
        Time series of the magnetic field in body coordinates (BCS), covering
        the FEEPS times. IDL SPEDAS uses the FGM survey L2 field at all data
        rates (``mms.get_data("b_bcs_fgm_srvy_l2", tint, mms_id)``), and
        pyspedas the FGM field at the FEEPS data rate. Not used for burst data,
        unless `angles_from_bfield` is True.
    bin_size : float, Optional
        Width of the pitch angles bins in degrees. Default is 16.3636. As in
        IDL SPEDAS and pyspedas, there are floor(180 / bin_size) bins of
        exactly this width from 0, so the last bin ends below 180 degrees
        when `bin_size` doesn't divide 180.
    energy : array_like, Optional
        Energy range of particles in keV, starting at 32 keV or above. Default
        is [70., 600.].
    angles_from_bfield : bool, Optional
        For burst data, compute the pitch angles from `b_bcs` instead of using
        the pitch angles of the CDF (``pitch_angle``). Default is False.
    method : {"mean", "sum", "quadrature", "integral"}, Optional
        Combination of the energy channels of each eye, then of the eyes in
        each pitch angle bin: the mean (intensities, count rates), the sum
        (counts), the square root of the sum of the squares divided by the
        number of values (errors of the mean), or the integral over the
        channels then the mean of the eyes (intensities, see Notes). Default
        is from the units of `inp_dataset` (``units_name`` of
        `pyrfu.mms.get_feeps_alleyes`): "sum" for "counts", "quadrature" for
        "fluxerr", "mean" otherwise.

    Returns
    -------
    pad : xarray.DataArray
        Time series of the pitch angle distribution, in the units of the eyes
        (times keV with ``method="integral"``: ``1/(cm^2 s sr)`` for
        ``1/(cm^2 s sr keV)``).

    Raises
    ------
    ValueError
        If the integral channel of the eyes is not split (16 channels), the
        energy range starts below 32 keV, the data rate or species is not
        supported, `method` is not one of the above, or, with
        ``method="integral"``, the units of the eyes are not per keV or the
        eyes have no energy bounds.

    Warns
    -----
    UserWarning
        If no energy channel is in the energy range (the PAD is then NaN).

    Notes
    -----
    The integral channel must be split before (`feeps_split_integral_ch`),
    otherwise the electron integral channel (about 580 keV) would be averaged
    as a spectrum channel.

    As in IDL SPEDAS and pyspedas, burst data use the pitch angles of the CDF
    by default, and survey data the pitch angles computed from `b_bcs`
    (`feeps_pitch_angles`).

    As in IDL SPEDAS (``mms_feeps_pad``), the zero fluxes are set to NaN
    before averaging over the energy channels and the eyes: the PAD is the
    mean of the non-zero fluxes, several times an average with the zeros when
    few counts are measured, and a bin with zeros only is NaN. The same
    samples are left out of the intensity errors ("quadrature"), which are 0
    without counts. The counts ("sum") keep their zeros: a bin whose eyes have
    no count is 0, and the intensity per count of the PAD (intensity PAD /
    counts PAD) is that of the samples with counts.

    ``method="integral"`` sums the intensity times the width of each channel
    (``energy_upper_bound - energy_lower_bound`` of the eye) over the
    channels whose centre is in `energy`, whole channels, and averages these
    integrals over the eyes of each bin. The zeros count (no particles in a
    channel adds 0); an eye with a NaN channel has a NaN integral, left out
    of the mean. The gaps between the channels (0.5 to 6 % of their energy
    on the survey L2 data of 2017-07-23) are not covered.

    See Also
    --------
    pyrfu.mms.feeps_split_integral_ch, pyrfu.pyrf.movmean

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Define spacecraft index and time interval

    >>> tint = ["2017-07-23T16:00:00", "2017-07-23T18:00:00"]
    >>> ic = 2

    Load the FEEPS ion intensities of all the eyes, split the integral
    channel, and load the magnetic field in BCS

    >>> feeps_alle = mms.get_feeps_alleyes("fluxi_srvy_l2", tint, ic)
    >>> feeps_alle, _ = mms.feeps_split_integral_ch(feeps_alle)
    >>> b_bcs = mms.get_data("b_bcs_fgm_srvy_l2", tint, ic)

    Pitch-angle distribution of the mean intensity, and of the integral
    intensity from 70 to 600 keV

    >>> pad = mms.feeps_pad(feeps_alle, b_bcs)
    >>> pad_int = mms.feeps_pad(feeps_alle, b_bcs, method="integral")

    Average over 1 minute

    >>> pad_1min = pyrf.movmean(pad, int(60 * pyrf.calc_fs(pad)))

    """

    eye_names = list(filter(lambda x: x.startswith(("top", "bottom")), inp_dataset))

    for k in eye_names:
        if inp_dataset[k].shape[1] == 16:
            raise ValueError(
                f"{k} has 16 energy channels: split the integral channel first "
                "with feeps_split_integral_ch (or use feeps_corrections)"
            )

    combine = method or _DEFAULT_METHODS.get(
        inp_dataset.attrs.get("units_name"), "mean"
    )

    if combine not in ["mean", "sum", "quadrature", "integral"]:
        raise ValueError(
            f"method must be mean, sum, quadrature or integral, not {combine!r}"
        )

    units = inp_dataset[eye_names[0]].attrs.get("UNITS")

    if combine == "integral":
        units = _energy_integral_units(units)

    if energy is None:
        energy = [70.0, 600.0]

    if energy[0] < 32.0:
        raise ValueError("Please use a starting energy of 32 keV or above")

    eye_energies = [inp_dataset[inp_dataset[k].dims[1]].data for k in eye_names]
    in_range = [np.any((e_k >= energy[0]) & (e_k <= energy[1])) for e_k in eye_energies]

    if not any(in_range):
        warnings.warn(
            f"No FEEPS energy channel in {energy} keV: the PAD is NaN", UserWarning
        )

    time = inp_dataset.time.data
    attrs = {**inp_dataset.attrs, "energy_range": energy}
    mms_id, d_type, d_rate = list(map(attrs.get, ["mmsId", "dtype", "tmmode"]))

    if d_rate not in ["srvy", "brst"]:
        raise ValueError(f"Invalid data rate {d_rate}: must be srvy or brst")

    if d_type not in ["electron", "ion"]:
        raise ValueError(f"Invalid species {d_type}: must be electron or ion")

    # Bins of bin_size degrees from 0, as IDL SPEDAS and pyspedas (the
    # tolerance keeps e.g. 180 / 7 at 7 bins)
    n_pabins = int(np.floor(180.0 / bin_size + 1e-6))
    pa_bins = [bin_size * pa_bin for pa_bin in range(n_pabins + 1)]
    pa_labels = [pa_bin + bin_size / 2.0 for pa_bin in pa_bins[:-1]]

    if d_rate == "brst" and not angles_from_bfield and "pitch_angle" in inp_dataset:
        # Pitch angles of the CDF, fill values (inactive eyes) to NaN
        pitch_angles = inp_dataset["pitch_angle"].astype(float)
        pitch_angles = pitch_angles.where(
            (pitch_angles >= 0.0) & (pitch_angles <= 180.0)
        )
        idx_maps = None
    else:
        pitch_angles, idx_maps = feeps_pitch_angles(inp_dataset, b_bcs)

    pa_data_map = _pa_data_map(idx_maps, d_type, d_rate)

    dpa, dflux = _dpa_dflux(
        inp_dataset,
        pitch_angles,
        pa_data_map,
        energy,
        d_type,
        mms_id,
        combine,
    )

    pa_flux = _pa_flux(
        pitch_angles.time,
        pa_bins,
        pa_labels,
        dpa,
        dflux,
        d_type,
        combine,
    )

    pad = xr.DataArray(
        pa_flux,
        coords=[time, pa_labels],
        dims=["time", "theta"],
        attrs=attrs,
    )

    # Units of the eyes (intensity, count rate, ...), if any; angles in deg
    if units is not None:
        pad.attrs["UNITS"] = units

    pad.theta.attrs["UNITS"] = "deg"

    return pad
