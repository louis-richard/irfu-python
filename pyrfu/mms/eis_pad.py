#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from typing import Literal

# 3rd party imports
import numpy as np
import xarray as xr

# Local imports
from ..pyrf.nanavg_4sc import _without_gaps
from ..pyrf.normalize import normalize
from ..pyrf.resample import resample
from ..pyrf.ts_vec_xyz import ts_vec_xyz
from ._internal.epd import _energy_integral_units


def _calc_angle(look_, vec):
    vec_hat = normalize(vec)
    # Clip: rounding can take the cosine of (anti)parallel directions beyond 1
    cos_theta = np.clip(np.sum(vec_hat.data * look_.data, axis=1), -1.0, 1.0)
    theta_ = np.rad2deg(np.pi - np.arccos(cos_theta))
    return theta_


def _pad_mean(pa_file, flux_file, pa_label, delta_pa):
    r"""Mean of the telescopes whose field of view (+-10 deg) overlaps each
    pitch-angle bin, (time, bin, energy); NaN without telescope or data."""

    pa_hangw = 10.0  # deg, angular response of the telescopes

    # Telescopes overlapping each bin (time, telescope, bin)
    pa_tel = np.asarray(pa_file)[:, :, np.newaxis]
    pa_label = np.asarray(pa_label, dtype=np.float64)
    overlap = (pa_tel + pa_hangw >= pa_label - delta_pa) & (
        pa_tel - pa_hangw < pa_label + delta_pa
    )

    # Mean of their finite fluxes (summed over the telescopes in order, as
    # np.nanmean); NaN without telescope or data
    finite = np.isfinite(flux_file)
    flux = np.where(finite, flux_file, 0.0)[:, :, np.newaxis, :]
    total = np.sum(np.where(overlap[..., np.newaxis], flux, 0.0), axis=1)
    count = np.sum(overlap[..., np.newaxis] & finite[:, :, np.newaxis, :], axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def _pad_sum(pa_file, flux_file, pa_width, n_pabins):
    r"""Sum of the telescopes whose centre pitch angle is in each bin, [k w,
    (k + 1) w), 180 deg in the last one, (time, bin, energy); NaN without
    telescope or data. Each telescope is in one bin."""

    i_bin = np.floor(np.where(np.isfinite(pa_file), pa_file, -1.0) / pa_width)
    i_bin = np.minimum(i_bin, n_pabins - 1)
    in_bin = (i_bin[:, :, None] == np.arange(n_pabins)).astype(np.float64)
    finite = np.isfinite(flux_file)

    total = np.einsum("tsb,tse->tbe", in_bin, np.where(finite, flux_file, 0.0))
    n_finite = np.einsum("tsb,tse->tbe", in_bin, finite.astype(np.float64))

    return np.where(n_finite > 0, total, np.nan)


def eis_pad(
    inp_allt,
    vec: xr.DataArray | None = None,
    energy: list | None = None,
    pa_width: int = 15,
    method: Literal["mean", "sum", "integral"] = "mean",
):
    r"""Calculates Pitch Angle Distributions (PADs) using data from the MMS
    Energetic Ion Spectrometer (EIS)

    Parameters
    ----------
    inp_allt : xarray.Dataset
        Energy spectrum for all telescopes, with their look directions in GSE
        (from :func:`pyrfu.mms.get_eis_allt`).
    vec : xarray.DataArray or array_like
        Required. Magnetic field in GSE, the frame of the look directions: a time
        series (resampled to the times of `inp_allt`, none outside its time
        range and in its data gaps, as :func:`pyrfu.mms.feeps_pitch_angles`)
        or a constant direction.
    energy : array_like, Optional
        Energy range to include in the calculation: the channels overlapping
        it (also the channel containing it). Default is all the channels.
    pa_width : int, Optional
        Size of the pitch angle bins, in degrees, a divisor of 180. Default is
        15.
    method : {"mean", "sum", "integral"}, Optional
        "mean" (default): the mean of the telescopes whose field of view
        overlaps the bin, as IDL SPEDAS, for every unit. "sum": the sum of the
        telescopes whose centre pitch angle is in the bin, for counts (each
        telescope in one bin, see Notes). "integral": the integral of the
        flux over the channels of the `energy` range, then the mean of the
        telescopes as "mean", for a flux per keV (see Notes).

    Returns
    -------
    pa_flux : xarray.DataArray
        Pitch-angle angle distribution for every energy channels in the
        `energy` range, with the units (``UNITS``, ``LABLAXIS``), species,
        energy widths of these channels (``delta_energy_minus``,
        ``delta_energy_plus``), ``pa_width`` and ``method`` in its attributes.
        With ``method="integral"``, the pitch-angle distribution of the
        integral over these channels, as one channel (``energy`` the middle of
        the range covered, ``delta_energy_minus`` and ``delta_energy_plus``
        to its edges, so that it goes through `pyrfu.mms.eis_pad_spin_avg`
        and `pyrfu.mms.eis_pad_combine_sc`), in the units of the flux times
        keV (``1/(cm^2 s sr)`` for ``1/(cm^2 s sr keV)``).

    Raises
    ------
    ValueError
        If `vec` is not given, is neither a time series nor a direction, if
        no channel is in the `energy` range, if `pa_width` doesn't divide
        180, if `method` is not "mean", "sum" or "integral", or if the units
        of the telescopes are not per keV with ``method="integral"``.

    Notes
    -----
    The pitch angles are those of the particles, which move opposite to the
    look direction of the telescope: 180 deg minus the angle between the look
    direction and the field. With the field of the EIS files, they equal their
    ``pitch_angle_t?``; with the FGM field, the pitch angles differ by the
    angle between the two fields (a fraction of a degree in survey). Each bin
    averages the telescopes whose field of view (+-10 deg) overlaps it, zero
    fluxes included, as IDL SPEDAS ``mms_eis_pad`` and pySPEDAS (leaving the
    zeros out would bias the PADs high and leave the bins without counts NaN).
    The means are for every unit, counts included: a telescope is in up to
    three bins, so a sum over them would count its particles up to three
    times. ``method="sum"`` puts each telescope in the bin of its centre pitch
    angle instead, [k ``pa_width``, (k + 1) ``pa_width``), 180 deg in the
    last bin (a telescope on an edge is in the upper bin, where
    :func:`pyrfu.mms.get_pitch_angle_dist` puts a sample on an edge in both),
    and sums them, as ``get_pitch_angle_dist(meanorsum="sum")``: the bins
    hold all the counts once. A bin without telescope, or with NaN only, is
    NaN.

    ``method="integral"`` sums the flux times the width of each channel
    (``delta_energy_minus + delta_energy_plus``) over the channels of the
    `energy` range, whole channels from the lower edge of the first to the
    upper edge of the last, and averages these integrals as "mean". A
    telescope with a NaN channel has a NaN integral, left out of the mean;
    zeros count. The gaps between the channels (up to 2 % of their energy on
    the EIS survey L2 data of 2017-07-23, 2019-09-14 and 2023-01-15) are not
    covered. IDL SPEDAS ``mms_eis_pad`` gives instead the mean of the
    channels (with ``pad.mean("energy")`` here), whose units remain those of
    the flux.

    See Also
    --------
    pyrfu.mms.get_eis_allt, pyrfu.pyrf.movmean

    Examples
    --------
    >>> from pyrfu import mms, pyrf

    Define spacecraft index and time interval

    >>> tint = ["2017-07-23T16:00:00", "2017-07-23T18:00:00"]
    >>> ic = 2

    Load the EIS ExTOF proton fluxes of the 6 telescopes and the magnetic field

    >>> extof_allt = mms.get_eis_allt("flux_extof_proton_srvy_l2", tint, ic)
    >>> b_gse = mms.get_data("b_gse_fgm_srvy_l2", tint, ic)

    Pitch-angle distribution of each channel, and of the integral flux from
    50 to 300 keV

    >>> pad = mms.eis_pad(extof_allt, b_gse)
    >>> pad_int = mms.eis_pad(extof_allt, b_gse, [50, 300], method="integral")

    Leave out a telescope (here t3), or average over 1 minute

    >>> pad_5 = mms.eis_pad(extof_allt.drop_vars(["t3", "look_t3"]), b_gse)
    >>> pad_1min = pyrf.movmean(pad, int(60 * pyrf.calc_fs(pad)))

    """

    time_ = inp_allt.time.data

    if not np.isclose(180.0 / pa_width, round(180.0 / pa_width)):
        raise ValueError(f"pa_width must divide 180, not {pa_width}")

    if method not in ["mean", "sum", "integral"]:
        raise ValueError(f"method must be 'mean', 'sum' or 'integral', not {method!r}")

    if vec is None:
        raise ValueError(
            "give the magnetic field in GSE (vec): the pitch angles were taken "
            "from X-GSE"
        )

    if isinstance(vec, xr.DataArray):
        # No B (no pitch angle) outside the time range of vec and in its gaps
        vec = _without_gaps(vec, resample(vec, inp_allt.time))
    else:
        vec = np.asarray(vec, dtype=np.float64)

        if vec.shape != (3,):
            raise ValueError("vec must be a time series or a direction (3 values)")

        vec = ts_vec_xyz(time_, np.tile(vec, (len(time_), 1)))

    if energy is None:
        energy = inp_allt.energy.data[[0, -1]]

    # set up the number of pa bins to create
    n_pabins = int(180.0 / pa_width)
    pa_label = list(180.0 * np.arange(0, n_pabins) / n_pabins + pa_width / 2.0)

    delta_pa = pa_width / 2.0

    scopes = list(filter(lambda x: x.startswith("t"), inp_allt))

    pa_file = np.zeros([len(time_), len(scopes)])

    # Lower and upper edges of the channels
    e_minu_w = np.asarray(inp_allt.delta_energy_minus, dtype=np.float64)
    e_plus_w = np.asarray(inp_allt.delta_energy_plus, dtype=np.float64)
    e_minu = inp_allt.energy.data - e_minu_w
    e_plus = inp_allt.energy.data + e_plus_w

    ener_idx = np.where((e_minu <= energy[1]) & (e_plus >= energy[0]))[0]

    if ener_idx.size == 0:
        raise ValueError(f"No energy channel in the energy range {energy}")

    flux_file = np.zeros([len(time_), len(scopes), len(ener_idx)])

    for i_s, scope in enumerate(scopes):
        # get pa from each detector
        pa_file[:, i_s] = _calc_angle(inp_allt[f"look_{scope}"], vec)

        # get energy range of interest
        flux_file[:, i_s, :] = inp_allt[scope][:, ener_idx]

    energy_out = inp_allt.energy.data[ener_idx]
    d_minus = np.broadcast_to(e_minu_w, e_minu.shape)[ener_idx]
    d_plus = np.broadcast_to(e_plus_w, e_plus.shape)[ener_idx]

    if method == "integral":
        # Integral over the channels of each telescope (NaN with a NaN
        # channel), as one channel from the lower edge of the first to the
        # upper edge of the last
        flux_file = np.sum(flux_file * (d_minus + d_plus), axis=2, keepdims=True)
        bounds = [energy_out[0] - d_minus[0], energy_out[-1] + d_plus[-1]]
        energy_out = np.array([(bounds[0] + bounds[1]) / 2.0])
        d_minus = energy_out - bounds[0]
        d_plus = bounds[1] - energy_out

    # The zero fluxes are kept, as IDL and pySPEDAS
    if method == "sum":
        pa_flux = _pad_sum(pa_file, flux_file, pa_width, n_pabins)
    else:
        pa_flux = _pad_mean(pa_file, flux_file, pa_label, delta_pa)

    attrs = {
        "species": inp_allt.attrs.get("species", ""),
        "delta_energy_minus": d_minus,
        "delta_energy_plus": d_plus,
        "pa_width": pa_width,
        "method": method,
    }

    # Units of the telescopes, if any
    for key in ["UNITS", "LABLAXIS"]:
        if key in inp_allt[scopes[0]].attrs:
            attrs[key] = inp_allt[scopes[0]].attrs[key]

    if method == "integral":
        attrs["UNITS"] = _energy_integral_units(attrs.get("UNITS"))

    pa_flux = xr.DataArray(
        pa_flux,
        coords=[time_, pa_label, energy_out],
        dims=["time", "theta", "energy"],
        attrs=attrs,
    )
    pa_flux.theta.attrs["UNITS"] = "deg"
    pa_flux.energy.attrs = dict(inp_allt.energy.attrs)

    return pa_flux
