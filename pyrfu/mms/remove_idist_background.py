#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 3rd party imports
import numpy as np

# Local imports
from pyrfu.mms._internal.psd_units import _data_and_units
from pyrfu.mms._internal.vdf_bins import _charge_sign

from .vdf_convert import _DEF, vdf_convert


def remove_idist_background(vdf, def_bg):
    r"""Remove the mode background population due to penetrating radiation
    `def_bg` from the ion velocity distribution function `vdf` using the
    method from [1]_.

    Parameters
    ----------
    vdf : xarray.Dataset
        Ion velocity distribution function, in any units of `vdf_convert`
        (``UNITS``).
    def_bg : xarray.DataArray
        Omni-directional ion differential energy flux of the background, at
        the times of `vdf` (e.g. ``defbgi_fpi_brst_l2``), in
        keV/(cm^2 s sr keV) or eV/(cm^2 s sr eV) (``UNITS``).

    Returns
    -------
    vdf_new : xarray.Dataset
        Ion velocity distribution function cleaned, in the units of `vdf`.

    Raises
    ------
    ValueError
        If `vdf` is an electron distribution (see `remove_edist_background`),
        `def_bg` is not at the times of `vdf` or is not a differential energy
        flux, or the units of `vdf` or `def_bg` (``UNITS``) are missing or
        not supported.

    Notes
    -----
    The background flux is taken in all the directions and converted to the
    units of `vdf` at its energies with the mass of its species
    (`vdf_convert`). As irfu-matlab mms.remove_ion_penetrating_radiation_bg,
    the values that become negative are set to 0.

    With sparse counts, where the background is a fraction of a count per
    bin (e.g. the tenuous plasma sheet), the bins without counts stay at 0
    and those with counts lose a small part of one count: the background is
    then not removed on average (0.4 % of it on 2017-07-11 22:30, MMS3, the
    density of `psd_moments` unchanged). Remove it from the moments instead
    (`remove_imoms_background`), or leave out the channels where it
    dominates (see `psd_moments`).

    References
    ----------
    .. [1]  Gershman, D. J., Dorelli, J. C., Avanov,L. A., Gliese, U.,
            Barrie, A., Schiff, C.,et al. (2019). Systematic uncertainties
            in plasma parameters reported by the fast plasma investigation on
            NASA's magnetospheric multiscale mission. Journal of Geophysical
            Research: Space Physics, 124, https://doi.org/10.1029/2019JA026980

    """

    if _charge_sign(vdf) < 0:
        raise ValueError(
            "vdf must be an ion distribution (electrons: remove_edist_background)"
        )

    if not np.array_equal(def_bg.time.data, vdf.time.data):
        raise ValueError("def_bg must be at the times of vdf")

    bg_units = str(_data_and_units(def_bg)[1])

    if bg_units.lower() not in _DEF:
        raise ValueError(f"def_bg must be a differential energy flux, not {bg_units}")

    units = str(_data_and_units(vdf)[1])

    # The background flux in all the directions, in the units of vdf
    shape = (-1,) + (1,) * (vdf.data.ndim - 1)
    flux = np.asarray(def_bg.data, dtype=np.float64).reshape(shape)
    vdf_bg = vdf.copy()
    vdf_bg["data"] = vdf.data.copy(data=np.broadcast_to(flux, vdf.data.shape))
    vdf_bg.data.attrs = {"UNITS": bg_units}

    with np.errstate(divide="ignore"):  # channels at 0 eV
        vdf_bg = vdf_convert(vdf_bg, units)

    vdf_new = vdf.copy(deep=True)  # deep: the caller's VDF is unchanged
    data = vdf_new.data.data - vdf_bg.data.data
    vdf_new.data.data[...] = np.where(data < 0, 0.0, data)

    return vdf_new
