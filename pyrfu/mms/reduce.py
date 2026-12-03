#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import numbers

# 3rd party imports
import numpy as np
import tqdm
import xarray as xr

# Local imports
from pyrfu._core.deprecation import deprecated_kwarg
from pyrfu._core.kinematics import _energy_to_speed
from pyrfu._core.units import _check_units
from pyrfu.mms._internal.psd_units import _factor, _is_relativistic, _mass_ratio
from pyrfu.mms._internal.vdf_bins import _charge, _check_time_attrs, _mass
from pyrfu.mms.vdf_convert import vdf_convert
from pyrfu.pyrf.datetime642iso8601 import datetime642iso8601
from pyrfu.pyrf.int_sph_dist import _speed_bin_edges, int_sph_dist
from pyrfu.pyrf.resample import resample
from pyrfu.pyrf.time_clip import time_clip
from pyrfu.pyrf.ts_scalar import ts_scalar


def _energy_widths(vdf, key):
    r"""Energy widths of the channels (time, energy): the attribute `key`, the
    same at all times if given per channel (e.g. the EIS skymaps), else 0."""

    shape = (len(vdf.time.data), len(vdf.idx0.data))
    widths = np.asarray(vdf.attrs.get(key, 0.0), dtype=np.float64)

    return xr.DataArray(
        np.broadcast_to(widths, shape).copy(),
        coords=[vdf.time.data, vdf.idx0.data],
        dims=["time", "idx0"],
    )


def _angle_widths(vdf, theta, tint):
    r"""Polar bands and azimuthal widths of the bins from the delta_theta_* and
    delta_phi_* attributes (degrees), or None if the distribution has none."""

    keys = ["delta_theta_minus", "delta_theta_plus"]
    keys += ["delta_phi_minus", "delta_phi_plus"]

    if not all(k in vdf.attrs for k in keys):
        return None

    # polar bands, as the (physical) elevation of the particle velocities
    colat_1 = theta - vdf.attrs["delta_theta_minus"]
    colat_2 = theta + vdf.attrs["delta_theta_plus"]
    elev_c = np.deg2rad((colat_1 + colat_2) / 2.0 - 90.0)
    d_theta = np.deg2rad(colat_2 - colat_1)
    solid = np.sin(np.deg2rad(colat_2 - 90.0)) - np.sin(np.deg2rad(colat_1 - 90.0))

    # azimuthal widths and shifts of the bin centres (time, phi)
    in_tint = np.isin(vdf.time.data, time_clip(vdf.time, tint).time.data)
    phi_m = np.asarray(vdf.attrs["delta_phi_minus"], dtype=np.float64)[in_tint]
    phi_p = np.asarray(vdf.attrs["delta_phi_plus"], dtype=np.float64)[in_tint]

    return {
        "theta": elev_c,
        "d_theta": d_theta,
        "scale": solid / (np.cos(elev_c) * d_theta),
        "phi_shift": np.deg2rad(phi_p - phi_m) / 2.0,
        "d_phi": np.deg2rad(phi_p + phi_m),
    }


def _time_seed(seed, i_t):
    r"""Seed of the Monte-Carlo particles at the time i_t from `seed` (None
    without seed): one per time, so that the Monte-Carlo noise of the times is
    independent."""

    if seed is None:
        return None

    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, not {seed!r}")

    return int(np.random.SeedSequence([int(seed), i_t]).generate_state(1)[0])


@deprecated_kwarg("vg", "2.6.6", "3.0.0", new="velocity_grid")
@deprecated_kwarg("vg_edges", "2.6.6", "3.0.0", new="velocity_grid_edges")
@deprecated_kwarg("phig", "2.6.6", "3.0.0", new="phi_grid")
def reduce(
    vdf,
    xyz,
    dim: str = "1d",
    base: str = "pol",
    *,
    sc_pot=None,
    lower_e_lim=0.0,
    velocity_grid=None,
    velocity_grid_edges=None,
    phi_grid=None,
    tint=None,
    n_mc=100,
    weight=None,
    v_int=(-np.inf, np.inf),
    a_int=(-180.0, 180.0),
    verbose=True,
    seed: int | None = None,
):
    r"""Reduces (integrates) 3D distribution to 1D (line), 2D (plane) or 3D
    (box).

    Parameters
    ----------
    vdf : xarray.Dataset
        3D skymap velocity distribution function, with the ``species``
        attribute (the speeds of the channels with its mass, e.g. "ions",
        "oxygen", "helium++"), in any units of `vdf_convert` (phase-space
        density, differential energy or particle flux).
    xyz : xarray.DataArray or numpy.ndarray
        Transformation matrix from instrument frame to desired frame: a time
        series (time, 3, 3), resampled to the distribution, a matrix (3, 3),
        or an array (n_t, 3, 3) of one matrix per time of the distribution in
        the time interval.
    dim : {"1d", "2d", "3d"}, Optional
        Dimension of the reduced distribution: a line ("1d", default), a plane
        ("2d") or a box ("3d").
    base : {"pol", "cart"}, Optional
        Base of the projection grid: polar "pol" (default; "1d" or "2d") or
        cartesian "cart" ("1d", "2d" or "3d"). In 1d, the grids differ only
        by default (see Notes). dim and base are case-insensitive. The
        default of irfu-matlab PDist.reduce is "cart": in 1d, its default grid
        is 100 speeds from -v_max to v_max, not the channel speeds.
    sc_pot : xarray.DataArray, Optional
        Spacecraft potential V (V), 0 V by default. The energies are those at
        infinity, E + q V for a charge q (energy conservation): the electrons
        lose e V and the ions gain q V (``charge`` attribute, 2 for the HPCA
        He++). irfu-matlab PDist.reduce documents its scpot option for the
        electrons only and gives every species E - e V.
    lower_e_lim : float or xarray.DataArray, Optional
        Threshold energy (eV), 0 eV by default. The channels below
        lower_e_lim, and for a species attracted by the spacecraft (q V < 0,
        the electrons for V > 0) below its potential energy ``|q V|``
        (secondary and photoelectrons of the spacecraft), are set to zero; a
        time step without any channel above it, or without data in these
        channels (NaN only), is NaN (see :ref:`api-mms-vdf-nan`). The channels of a
        species repelled (the ions for V > 0) are all ambient particles and
        are kept.
    velocity_grid, velocity_grid_edges : array_like, Optional
        Speeds (m/s) of the grid, or the edges of its bins, instead of the
        default one (see Notes).

        .. deprecated:: 2.6.6
            Their former names `vg` and `vg_edges` will be removed in pyrfu
            3.0.0.
    phi_grid : array_like, Optional
        Azimuths (rad) of the centres of the bins of the 2d polar grid, from
        x in the plane, equally spaced over at most a turn. Default is as
        many bins as the instrument has azimuths, over [0, 2 pi) (32 for
        FPI).

        .. deprecated:: 2.6.6
            Its former name `phig` will be removed in pyrfu 3.0.0.
    tint : array_like, Optional
        Time interval of the distributions to reduce. Default is all.
    n_mc, weight, v_int, a_int : Optional
        Monte-Carlo options of `pyrfu.pyrf.int_sph_dist` (`n_mc` 100 by
        default).
    verbose : bool, Optional
        Show a progress bar. Default True.
    seed : int, Optional
        Seed of the Monte-Carlo particles (a non-negative integer), a
        different one at each time derived from it: the same seed gives the
        same result (bit for bit with the same number of numba threads).
        Default is None, a different draw at each call.

    Returns
    -------
    out : xarray.DataArray
        Time series of reduced velocity distribution function, in SI units
        (``UNITS`` s/m^4 for 1d, s^2/m^5 for 2d, s^3/m^6 for 3d), on
        velocities in km/s, (time, vx), (time, vx, vy) or (time, vx, vy, vz);
        the 2d polar one is (time, phi, v), on the azimuths ``phi`` from x
        (deg) and the speeds ``v`` (km/s) of the bins, with the coordinates
        ``vx`` and ``vy`` (phi, v) of their centres (km/s) and the edges
        ``phi_edges`` (deg) and ``v_edges`` (km/s) in the attributes: of
        the relativistic phase-space density (``relativistic`` attribute), at
        the relativistic speeds. For the FPI, HPCA and EIS skymaps, whose
        phase-space density is the non-relativistic one, it is that of the
        files times 2 gamma^5 / (gamma + 1) (+5 % for electrons at 5 keV,
        +27 % at 27 keV).

    Raises
    ------
    TypeError
        If xyz is not a time series or a matrix.
    ValueError
        If the matrix xyz is not (3, 3) (or (n_t, 3, 3) for the n_t times of
        the distribution in the interval), or if `vdf` has a single azimuth or
        polar bin without the ``delta_phi_*`` and ``delta_theta_*``
        attributes (the widths of its bins).

    Notes
    -----
    The energy widths of the channels (``delta_energy_minus`` and
    ``delta_energy_plus`` attributes of `vdf`) are optional. Without both,
    the speed bins are edged at the geometric means of neighbouring channel
    speeds (see `pyrfu.pyrf.int_sph_dist`); without ``delta_energy_plus``,
    the default Cartesian grid extends to the upper edge of these bins.

    The default polar grid (``"pol"``, without ``velocity_grid`` or
    ``velocity_grid_edges``) is made of the speeds of the channels at the first
    time computed, corrected for the spacecraft potential, as in irfu-matlab:
    -v and v in 1d, v in 2d (edged halfway between them). The default cartesian
    grid is 100 speeds from -v_max to v_max, the upper edge of the top channel.
    For an attracted species (the electrons with a positive `sc_pot`), the
    channels below its potential energy are then at 0 eV, so that the 1d grid
    has several speeds of 0 (+0 and -0, not unique) where the distribution is
    zero; give ``velocity_grid`` or ``velocity_grid_edges`` for a grid of
    distinct speeds.

    The Monte-Carlo options (``n_mc``, ``weight``, ...) are those of
    `pyrfu.pyrf.int_sph_dist`. ``weight="log"`` weights the particles by
    1 + ln(f / min f); in irfu-matlab, it is the same as ``"lin"`` for
    phase-space densities in SI units.

    """

    # Make sure the projection dimension and base are correct
    base = base.lower()
    dim = dim.lower()

    if base not in ["cart", "pol"]:
        raise ValueError(f'base must be "pol" or "cart", not {base!r}')

    if dim not in ["1d", "2d", "3d"]:
        raise ValueError(f'dim must be "1d", "2d" or "3d", not {dim!r}')

    ndim = int(dim[0])

    # Clip the distribution. If no time interval provided use the entire
    # time series.
    # Note: irfu-matlab does the rotation matrix first and then time clip but
    # here we do time clip first to save computation time if the time interval
    # is smaller than the VDF time series.
    _check_time_attrs(vdf)

    vdf_time = vdf.time
    if tint is None:
        tint = list(datetime642iso8601(vdf_time.data[[0, -1]]))

    vdf_time = time_clip(vdf_time, tint)
    vdf_energy = time_clip(vdf.energy, tint).copy()
    # Azimuths of each time, or of all times (1-D, not clipped)
    vdf_phi = vdf.phi.copy()

    if "time" in vdf_phi.dims:
        vdf_phi = time_clip(vdf_phi, tint).copy()
    vdf_theta = vdf.theta.copy()
    # In SI units, s^3/m^6, from any units of vdf_convert (the convention of
    # the phase-space density, the relativistic attribute, is kept)
    vdf_data = time_clip(vdf_convert(vdf, "s^3/m^6").data, tint).copy()

    # Lower energy bound of instrument bins. If not provided set to 0 eV.
    delta_energy_minu = time_clip(_energy_widths(vdf, "delta_energy_minus"), tint)

    # Upper energy bound of instrument bins. The energy widths define the speed
    # bins used for the Monte-Carlo integration; if either is missing, the
    # speed bin edges are inferred from the channel speeds in int_sph_dist.
    has_energy_widths = all(
        k in vdf.attrs for k in ["delta_energy_minus", "delta_energy_plus"]
    )

    if has_energy_widths:
        delta_energy_plus = time_clip(_energy_widths(vdf, "delta_energy_plus"), tint)

    # Angular widths of the bins (degrees), e.g. the FEEPS skymaps. The
    # Monte-Carlo particles are drawn over the band between the edges of each
    # polar bin, and the data are scaled so that each bin has its exact solid
    # angle (int_sph_dist uses cos(theta) d_theta at the centre of the band).
    # Without them, the widths are the spacing of the grids (FPI, EIS).
    angle_widths = _angle_widths(vdf, vdf_theta.data, tint)

    # A single bin has no spacing to take its width from (NaN and zeros)
    if angle_widths is None and min(vdf.data.shape[2:4]) < 2:
        raise ValueError(
            "vdf has a single azimuth or polar bin: give the widths of its bins "
            "(delta_phi_minus, delta_phi_plus, delta_theta_minus and "
            "delta_theta_plus attributes)"
        )

    # The relativistic phase-space density, integrated with the relativistic
    # speeds: that of the FPI, HPCA and EIS files times 2 gamma^5 / (gamma + 1)
    if not _is_relativistic(vdf):
        energy_tv = np.asarray(vdf_energy.data, dtype=np.float64)
        energy_tv = np.broadcast_to(energy_tv, vdf_data.shape[:2])
        vdf_data = vdf_data * _factor(energy_tv, _mass_ratio(vdf))[:, :, None, None]

    # Get VDF dimension (time, energy, phi, theta)
    n_t, n_en, _, _ = vdf_data.shape

    # Construct or resample the time series of transformation matrix
    if isinstance(xyz, xr.DataArray):
        # If time series, clip to time interval and resample to VDF's time line
        xyz = time_clip(xyz, tint)
        xyz = resample(xyz, vdf_time).data
    elif isinstance(xyz, np.ndarray) and xyz.ndim == 2:
        if xyz.shape != (3, 3):
            raise ValueError("xyz must be a transformation matrix (3, 3)")

        # If matrix, tile to VDF timeline
        xyz = np.tile(xyz, (n_t, 1, 1))
    elif isinstance(xyz, np.ndarray) and xyz.ndim == 3:
        # One matrix per time
        if xyz.shape != (n_t, 3, 3):
            raise ValueError(
                f"xyz must be (n_t, 3, 3) with the {n_t} times of the "
                f"distribution in the time interval, not {xyz.shape}"
            )

        xyz = np.array(xyz, dtype=np.float64)
    else:
        raise TypeError("Invalid type for xyz")

    # Check that the transformation matrices are orthonormal direct
    x_phat_ts, y_phat_ts, z_phat_ts = [xyz[:, :, i] for i in range(3)]
    x_phat_ts /= np.linalg.norm(x_phat_ts, axis=1, keepdims=True)
    y_phat_ts /= np.linalg.norm(y_phat_ts, axis=1, keepdims=True)
    z_phat_ts = np.cross(x_phat_ts, y_phat_ts)
    z_phat_ts /= np.linalg.norm(z_phat_ts, axis=1, keepdims=True)
    y_phat_ts = np.cross(z_phat_ts, x_phat_ts)

    # Construct the time series of transformation matrix
    xyz_ts = np.transpose(
        np.stack([x_phat_ts, y_phat_ts, z_phat_ts]),
        [1, 2, 0],
    )

    # Azimuths of the projection plane, by default as many as the instrument
    # has (phi is (time, phi) in burst mode)
    if phi_grid is None:
        n_phi_grid = vdf_phi.shape[-1]
        d_phi_g = 2 * np.pi / n_phi_grid
        phi_grid = np.linspace(0, 2 * np.pi - d_phi_g, n_phi_grid) + d_phi_g / 2

    # Spacecraft potential to account for photoelectrons. If not provided set
    # to 0 V.
    if sc_pot is None:
        sc_pot = ts_scalar(vdf_time.data, np.zeros(n_t))

    _check_units(sc_pot, "V", "sc_pot")
    sc_pot = resample(sc_pot, vdf_time).data

    # Potential energy (eV) of the particles at the spacecraft, q V: the
    # energies at infinity are E + q V (electrons -e V, ions +q V)
    q_sc_pot = _charge(vdf) * sc_pot

    # Threshold energy (e.g., to remove background noise). If not provided set
    # to 0 eV.
    if isinstance(lower_e_lim, xr.DataArray):
        # If time series, clip to time interval and resample to VDF's time line
        lower_e_lim = resample(lower_e_lim, vdf_time).data
    elif isinstance(lower_e_lim, numbers.Real):
        # If a number (int or float), tile to VDF's timeline
        lower_e_lim = np.tile(float(lower_e_lim), n_t)
    else:
        raise TypeError("Invalid lower_e_lim!!")

    # Mass of the species of the VDF (attribute "species")
    m_p = _mass(vdf)

    # Maximum speed of the instrument (relativistically correct): the upper
    # energy edge of the top channel, or without delta_energy_plus the upper
    # edge of the speed bins inferred in int_sph_dist
    if "delta_energy_plus" in vdf.attrs:
        e_max = vdf_energy.data[0, -1]
        e_max += time_clip(_energy_widths(vdf, "delta_energy_plus"), tint).data[0, -1]
        v_max = _energy_to_speed(e_max, m_p)  # m/s
    else:
        energy = vdf_energy.data[0, :].astype(np.float64)
        v_max = _speed_bin_edges(_energy_to_speed(energy, m_p))[-1]  # m/s

    # initiate projected f
    if velocity_grid is not None:
        n_vg = len(velocity_grid)
    elif velocity_grid is None and velocity_grid_edges is not None:
        n_vg = len(velocity_grid_edges) - 1
        velocity_grid = velocity_grid_edges[:-1] + 0.5 * np.diff(velocity_grid_edges)
    else:
        n_vg = 100
        if base == "pol":
            if ndim == 1:
                n_vg = 2 * n_en
            else:
                n_vg = n_en

    # Initialize output arrays: (time, phi, v) for the 2d polar grid
    polar_2d = base == "pol" and ndim == 2

    if polar_2d:
        f_g = np.zeros([n_t, len(np.atleast_1d(phi_grid)), n_vg])
    else:
        f_g = np.zeros([n_t, *[n_vg] * ndim])

    all_v = {f"v{chr(120 + i)}": np.zeros((n_t, n_vg)) for i in range(ndim)}
    pst_grid: dict = {}

    # Time steps computed (those without any channel above the threshold
    # energy are NaN)
    computed = np.zeros(n_t, dtype=bool)

    for i_t in tqdm.tqdm(range(n_t), ncols=60, disable=not verbose):
        # 3d data matrix (energy, phi, theta) for time index, not squeezed (a
        # single azimuth or polar bin is kept)
        f_3d = vdf_data.data[i_t]  # s^3/m^6
        f_3d = f_3d.astype(np.float64).copy()  # Convert to float64

        # Energies
        energy = vdf_energy.data[i_t, :]
        energy = energy.astype(np.float64)  # Convert to float64

        # Assign zeros to phase-space density values corresponding to energies
        # below the threshold energy, or below the potential energy |q V| of a
        # species attracted by the spacecraft (q V < 0): spacecraft electrons
        thresh_e = np.max([lower_e_lim[i_t], -q_sc_pot[i_t]])
        above = np.where(energy - delta_energy_minu[i_t, :] > thresh_e)[0]

        # No channel above the threshold, or no data in them: NaN, not 0
        if len(above) == 0 or not np.any(np.isfinite(f_3d[above[0] :])):
            f_g[i_t, ...] = np.nan
            continue

        f_3d[: above[0]] = 0.0

        # Energy at infinity, E + q V
        energy += q_sc_pot[i_t]
        energy[energy < 0] = 0.0

        # Convert energy to velocity (relativistically correct)
        velocity = _energy_to_speed(energy, m_p)  # m/s

        # Speed widths of the instrument bins from the energy bounds of the
        # channels (corrected for the spacecraft potential)
        if has_energy_widths:
            e_low = vdf_energy.data[i_t, :] - delta_energy_minu.data[i_t, :]
            e_upp = vdf_energy.data[i_t, :] + delta_energy_plus.data[i_t, :]
            e_low = np.clip(e_low.astype(np.float64) + q_sc_pot[i_t], 0.0, None)
            e_upp = np.clip(e_upp.astype(np.float64) + q_sc_pot[i_t], 0.0, None)
            speed_widths = {
                "d_v_m": velocity - _energy_to_speed(e_low, m_p),
                "d_v_p": _energy_to_speed(e_upp, m_p) - velocity,
            }
        else:
            speed_widths = {}

        # azimuthal angle
        if vdf_phi.ndim == 2:
            phi = vdf_phi.data[i_t, :].astype(np.float64)  # in degrees
        else:
            # Fast mode
            phi = vdf_phi.data.astype(np.float64)  # in degrees

        # Remove 180 deg to convert from instrument to physical frame
        phi = np.deg2rad(phi - 180.0)  # in radians

        # elevation angle and remove 90 deg to convert from instrument to
        # physical frame.
        theta = vdf_theta.data.astype(np.float64)  # in degrees
        theta = np.deg2rad(theta - 90.0)  # in radians

        angle_options = {}

        if angle_widths is not None:
            theta = angle_widths["theta"]
            f_3d *= angle_widths["scale"][np.newaxis, np.newaxis, :]
            phi += angle_widths["phi_shift"][i_t]
            angle_options = {
                "d_theta": angle_widths["d_theta"],
                "d_phi": angle_widths["d_phi"][i_t],
            }

        # Set velocity projection grid.
        if velocity_grid is None:
            if base == "cart":
                velocity_grid = np.linspace(-v_max, v_max, 100, endpoint=True)
            elif ndim == 1:
                velocity_grid = np.hstack((-np.flip(velocity), velocity))
            else:
                velocity_grid = velocity

        options = {
            "xyz": xyz_ts[i_t, ...],
            "n_mc": n_mc,
            "weight": weight,
            "v_int": v_int,
            "a_int": a_int,
            "projection_dim": dim,
            "projection_base": base,
            "velocity_grid_edges": velocity_grid_edges,
            "seed": _time_seed(seed, i_t),
            **speed_widths,
            **angle_options,
        }

        tmpst = int_sph_dist(
            f_3d, velocity, phi, theta, velocity_grid, phi_grid, **options
        )

        f_g[i_t, ...] = tmpst["f"]

        if polar_2d:
            pst_grid = pst_grid or tmpst
        else:
            for i in range(ndim):
                all_v[f"v{chr(120 + i)}"][i_t, :] = tmpst[f"v{chr(120 + i)}"] / 1e3

        computed[i_t] = True

    if not np.any(computed):
        raise ValueError(
            "no energy channel above the spacecraft potential and lower_e_lim at "
            "any time"
        )

    if polar_2d:
        return _polar_2d(vdf_time.data, f_g, pst_grid)

    # Build output as a time series with dimensions:
    #   - (time x vx) for 1D reduced distribution
    #   - (time x vx x vy) for 2D reduced distribution
    i_grid = np.argmax(computed)  # the grid of the first computed step
    coords = [
        vdf_time.data,
        *[all_v[f"v{chr(120 + i)}"][i_grid, :] for i in range(ndim)],
    ]
    dims = ["time", *[f"v{chr(120 + i)}" for i in range(ndim)]]
    # SI units, s^3/m^6 integrated over 3 - ndim velocity components in m/s;
    # velocities in km/s
    out = xr.DataArray(
        f_g,
        coords=coords,
        dims=dims,
        attrs={
            "UNITS": {1: "s/m^4", 2: "s^2/m^5", 3: "s^3/m^6"}[ndim],
            "relativistic": True,
        },
    )

    for v_dim in dims[1:]:
        out[v_dim].attrs["UNITS"] = "km/s"

    return out


def _polar_2d(time, f_g, pst):
    r"""Time series (time, phi, v) of a 2d polar reduced distribution, on the
    grid of the first time computed (`pst`): azimuths in degrees, speeds and
    the velocities of the centres of the bins in km/s."""

    out = xr.DataArray(
        f_g,
        coords={
            "time": time,
            "phi": np.rad2deg(pst["phi"]),
            "v": pst["v"] / 1e3,
            "vx": (("phi", "v"), pst["vx"] / 1e3),
            "vy": (("phi", "v"), pst["vy"] / 1e3),
        },
        dims=["time", "phi", "v"],
        attrs={
            "UNITS": "s^2/m^5",
            "relativistic": True,
            "phi_edges": np.rad2deg(pst["phi_edges"]),
            "v_edges": pst["v_edges"] / 1e3,
        },
    )
    out.phi.attrs["UNITS"] = "deg"

    for key in ["v", "vx", "vy"]:
        out[key].attrs["UNITS"] = "km/s"

    return out
