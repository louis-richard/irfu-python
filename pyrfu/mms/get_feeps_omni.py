#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Local imports
from .feeps_omni import feeps_omni
from .feeps_remove_bad_data import feeps_remove_bad_data
from .feeps_remove_sun import feeps_remove_sun
from .feeps_spin_avg import feeps_spin_avg
from .feeps_split_integral_ch import feeps_split_integral_ch
from .get_feeps_alleyes import get_feeps_alleyes


def get_feeps_omni(
    tar_var,
    tint,
    mms_id,
    verbose: bool = True,
    data_path: str | None = None,
    spin_avg: bool = False,
    source: str | None = None,
):
    r"""Computes the omni-directional energy spectrum of the target data unit
    for the target specie over the target energy range. The data are washed,
    splitted and sunlight contamination free.

    Parameters
    ----------
    tar_var : str
        Key of the target variable like
        {data_unit}{specie}_{data_rate}_{data_lvl}, e.g. "fluxe_srvy_l2", with
        the units of `pyrfu.mms.get_feeps_alleyes`. The eyes (and the samples
        of a spin) are combined according to the units (`pyrfu.mms.feeps_omni`,
        `pyrfu.mms.feeps_spin_avg`): the intensities and count rates averaged,
        the counts ("counts") summed, the intensity errors ("fluxerr") as the
        errors of the mean.
    tint : array_like or xarray.DataArray
        Time interval: the start and stop times as ISO 8601 str, datetime64
        or datetime.datetime, or a time series (its first and last times), as
        `pyrfu.pyrf.time_clip`.
    mms_id : int or str
        Index of the spacecraft.
    verbose : bool, Optional
        Set to True to follow the loading. Default is True.
    data_path : str, Optional
        Path of MMS data. Default uses the local path of the MMS configuration
        (`pyrfu.mms.MMS_CFG_PATH`, set with `mms.db_init`).
    spin_avg : bool, Optional
        Spin average the omni-directional flux. Default is False.
    source : {"default", "local", "sdc", "aws"}, Optional
        Resource to fetch the data from. Default uses the default resource of
        the MMS configuration.

    Returns
    -------
    flux_omni : xarray.DataArray
        Energy spectrum of the target data unit for the target specie in omni
        direction.

    See Also
    --------
    pyrfu.mms.get_feeps_alleyes, pyrfu.mms.feeps_corrections,
    pyrfu.mms.feeps_remove_bad_data, pyrfu.mms.feeps_split_integral_ch,
    pyrfu.mms.feeps_remove_sun, pyrfu.mms.feeps_omni, pyrfu.mms.feeps_spin_avg

    Notes
    -----
    This function does not correct the energies (`feeps_correct_energies`)
    nor apply the flat-field correction (`feeps_flat_field_corrections`).
    To compute the omni-directional spectrum with the same corrections as
    IDL SPEDAS (`mms_load_feeps`) and pyspedas, load all the eyes, apply
    `feeps_corrections` and then `feeps_omni` (see Examples).

    The data are clipped to `tint` when they are read, so with `spin_avg` the
    partial first and last spins are left out (see `get_feeps_alleyes`).

    Examples
    --------
    >>> from pyrfu import mms

    Time interval and spacecraft

    >>> tint = ["2017-07-11T22:00:00", "2017-07-11T23:00:00"]
    >>> mms_id = 1

    Omni-directional electron intensity with all the corrections

    >>> feeps_alle = mms.get_feeps_alleyes("fluxe_srvy_l2", tint, mms_id)
    >>> feeps_clean = mms.feeps_corrections(feeps_alle)
    >>> flux_omni = mms.feeps_omni(feeps_clean)

    Spin average

    >>> flux_omni_spin = mms.feeps_spin_avg(flux_omni, feeps_alle.spinsectnum.data)

    """

    # Get all telescopes
    dataset_feeps = get_feeps_alleyes(
        tar_var,
        tint,
        mms_id,
        verbose,
        data_path,
        source=source,
    )

    # Remove bad eyes and bad energy channels (lowest)
    dataset_feeps_washed = feeps_remove_bad_data(dataset_feeps)

    # Separate last channel
    dataset_feeps_clean, _ = feeps_split_integral_ch(dataset_feeps_washed)

    # Remove sunlight contamination
    dataset_feeps_clean_sun_removed = feeps_remove_sun(dataset_feeps_clean)

    # Compute omni.directional spectrum
    spec_feeps_omni = feeps_omni(dataset_feeps_clean_sun_removed)

    if spin_avg:
        spec_feeps_omni = feeps_spin_avg(
            spec_feeps_omni,
            dataset_feeps.spinsectnum,
        )

    return spec_feeps_omni
