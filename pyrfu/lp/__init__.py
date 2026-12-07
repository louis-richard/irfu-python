#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
from typing import cast

# 3rd party imports
import numpy as np
from scipy import constants, optimize

# Local imports
from ..pyrf import estimate
from .photo_current import photo_current
from .thermal_current import thermal_current

__all__ = ["LangmuirProbe", "photo_current", "thermal_current"]


class LangmuirProbe:
    r"""Defines either spherical, cylindrical, conical or spherical +
    cylindrical/conical probes, as irfu-matlab lp.lprobe. Probe belonging to
    LangmuirProbe is defined with properties."""

    def __init__(
        self,
        name: str,
        surface: str = "cluster",
        r_sphere: list | float | int | None = None,
        r_wire: list | float | int | np.ndarray | None = None,
        l_wire: list | float | int | None = None,
        s_photoemission: float | None = None,
    ):
        r"""Setup probe properties.

        Parameters
        ----------
        name : str
            Name of the probe.
        surface : str, Optional
            Surface material (see `photo_current`), or "user defined" with
            `s_photoemission`. Default is "cluster".
        r_sphere : float, Optional
            Radius of the sphere in m.
        r_wire : float or list, Optional
            Radius of the wire in m. Can be a float for wire or a list of two
            floats for a stazer (their mean is used).
        l_wire : float, Optional
            Length of the wire/stazer in m.
        s_photoemission : float, Optional
            Surface photoemission in A/m^2. If not given obtain from surface
            type.

        Raises
        ------
        ValueError
            If r_wire has more than 2 elements.

        """

        if r_wire is not None and np.size(r_wire) > 2:
            raise ValueError(
                "The wire radius should be a numeric vector of length 1 (wire) "
                "or 2 (stazer)."
            )

        self.name = name

        if r_wire is not None:
            r_wire = np.atleast_1d(r_wire).astype(float)

        self.wire = {"l": l_wire, "r": r_wire}
        self.sphere = {"r": r_sphere, "surface": surface}
        self.s_photoemission = s_photoemission

        # Probe type according to the specified parameters: Sphere + Wire or
        # Wire or Sphere
        self.get_probe_type()

        # Get probe area
        self.get_probe_area()

        # Get probe capacitance
        self.get_probe_capa()

        # Get surface photoemission
        self.get_probe_surface_photoemission()

    def _has_sphere(self):
        return self.sphere["r"] is not None

    def _has_wire(self):
        return self.wire["r"] is not None and self.wire["l"] is not None

    def get_probe_type(self):
        r"""Define probe type according to the specified parameters."""
        if self._has_sphere() and self._has_wire():
            self.probe_type = "sphere+wire"
        elif self._has_wire():
            self.probe_type = "wire"
        elif self._has_sphere():
            self.probe_type = "sphere"
        else:
            self.probe_type = None

    def get_probe_area(self):
        r"""Computes probe area: of the sphere, of the wire, total, sunlit (in
        projection) and their ratios."""
        a_sphere_sunlit, a_sphere_total = [0.0, 0.0]
        a_wire_sunlit, a_wire_total = [0.0, 0.0]

        if self._has_sphere():
            a_sphere_sunlit = np.pi * self.sphere["r"] ** 2
            a_sphere_total = 4 * a_sphere_sunlit

        if self._has_wire():
            a_wire_sunlit = 2 * np.mean(self.wire["r"]) * self.wire["l"]
            a_wire_total = np.pi * a_wire_sunlit

        self.area = {
            "sphere": a_sphere_total,
            "wire": a_wire_total,
            "total": a_sphere_total + a_wire_total,
            "sunlit": a_sphere_sunlit + a_wire_sunlit,
        }

        # NaN without probe
        with np.errstate(divide="ignore", invalid="ignore"):
            total = np.float64(self.area["total"])
            sunlit = self.area["sunlit"]
            self.area["total_sunlit"] = total / sunlit
            self.area["sunlit_total"] = sunlit / total

    def get_probe_capa(self):
        r"""Computes probe capacitance: of the sphere, plus that of the wire,
        as a wire if longer than 10 radii, else as a cylinder.

        Raises
        ------
        ValueError : if the wire is not longer than its radius.

        See Also
        --------
        pyrfu.pyrf.estimate

        Notes
        -----
        The capacitance of a cylinder is that of `pyrfu.pyrf.estimate`, which
        corrects the formula of irfu-matlab (51 % too low here).

        """

        c_sphere = 0.0
        c_wire = 0.0

        if self._has_sphere():
            c_sphere = estimate("capacitance_sphere", self.sphere["r"])

        if self._has_wire():
            r_wire = np.mean(self.wire["r"])
            l_wire = self.wire["l"]

            if np.all(l_wire > 10 * self.wire["r"]):
                c_wire = estimate("capacitance_wire", r_wire, l_wire)
            elif np.all(l_wire > self.wire["r"]):
                # pyrf.estimate takes the half length
                c_wire = estimate("capacitance_cylinder", r_wire, l_wire / 2)
            else:
                raise ValueError(
                    "estimate of capacitance for cylinder requires length > radius",
                )

        self.capacitance = c_sphere + c_wire

    def current(
        self,
        u,
        plasma: list | None = None,
        *,
        distance_sun: float = 1.0,
        uv_factor: float = 1.0,
    ) -> dict:
        r"""Computes the current of the probe: the photocurrent of the sunlit
        area and the thermal currents of the plasma species to the sphere and
        to the wire.

        Parameters
        ----------
        u : float or numpy.ndarray
            Probe potential [V].
        plasma : list of dict, Optional
            Plasma species, each a dict with the charge ``q`` [e], the mass
            ``m`` [kg], the density ``n`` [m^-3], the temperature ``t`` [eV]
            and the velocity of the probe with respect to the plasma ``v``
            [m/s] (0 if not given). Default is None (photocurrent only).
        distance_sun : float, Optional
            Distance from the Sun [AU]. Default is 1.
        uv_factor : float, Optional
            Factor of the photocurrent (e.g. 0 in shadow). Default is 1.

        Returns
        -------
        out : dict
            Currents [A] at the potentials `u`: ``total``, ``photo`` and
            ``plasma`` (a list, one per species), positive away from the probe
            (negative photocurrent, positive current of collected electrons).

        Notes
        -----
        The photocurrent is that of the photoemission of the probe at 0 V and
        1 AU (`s_photoemission`) with the double exponential decay above 0 V
        of `pyrfu.lp.photo_current`, whatever the surface material.

        """

        # The photoemission is set at initialisation
        s_photo = cast(float, self.s_photoemission)
        j_photo = cast(
            np.ndarray, photo_current(self.area["sunlit"], u, distance_sun, s_photo)
        )
        j_photo = -uv_factor * j_photo
        j_plasma = []

        if plasma is None:
            plasma = []

        for species in plasma:
            # Temperature in K for thermal_current
            t_k = species["t"] * constants.elementary_charge / constants.Boltzmann
            args = (species["n"], t_k, species["m"], species.get("v", 0.0))
            j_sphere = thermal_current(
                *args, species["q"], u, self.area["sphere"], "sphere"
            )
            j_wire = thermal_current(
                *args, species["q"], u, self.area["wire"], "cylinder"
            )
            j_plasma.append(-species["q"] * (j_sphere + j_wire))

        out = {
            "total": j_photo + np.sum(j_plasma, axis=0),
            "photo": j_photo,
            "plasma": j_plasma,
        }

        return out

    def floating_potential(
        self,
        plasma: list | None = None,
        *,
        bias_current: float = 0.0,
        distance_sun: float = 1.0,
        uv_factor: float = 1.0,
    ) -> float:
        r"""Computes the floating potential of the probe, where its current is
        zero, or the potential where it is minus the bias current.

        Parameters
        ----------
        plasma : list of dict, Optional
            Plasma species, as in `current`. Default is None.
        bias_current : float, Optional
            Bias current [A], added to the current of the probe: the probe
            current is minus the bias current, so that a positive bias lowers
            the potential. Default is 0.
        distance_sun : float, Optional
            Distance from the Sun [AU]. Default is 1.
        uv_factor : float, Optional
            Factor of the photocurrent. Default is 1.

        Returns
        -------
        u_float : float
            Floating potential [V].

        Raises
        ------
        ValueError
            If the current does not change sign between -10240 and 10240 V,
            e.g. without plasma.

        Notes
        -----
        The current increases with the potential, so that the root is unique:
        it is found by `scipy.optimize.brentq` (to 1e-12 V) between the
        potentials of opposite currents, searched from +-10 V doubling up to
        +-10240 V. irfu-matlab interpolates the current on a grid of
        potentials (lp.ui).

        """

        def residual(u):
            j_total = self.current(
                u, plasma, distance_sun=distance_sun, uv_factor=uv_factor
            )["total"]
            return float(j_total[0]) + bias_current

        # Smallest symmetric interval of potentials of opposite currents
        u_maxs = 10.0 * 2.0 ** np.arange(11)
        u_max = next((u for u in u_maxs if residual(-u) < 0.0 < residual(u)), None)

        if u_max is None:
            raise ValueError(
                "the current of the probe does not change sign between -10240 "
                "and 10240 V"
            )

        u_float = optimize.brentq(residual, -u_max, u_max, xtol=1e-12)
        u_float = float(u_float)

        return u_float

    def get_probe_surface_photoemission(self):
        r"""Computes (or get) surface photo emission (A/m^2): the one given,
        else that of the surface material."""
        if self.sphere["surface"] != "user defined" and self.s_photoemission is None:
            j_photo = photo_current(1.0, 0.0, 1.0, self.sphere["surface"])
            self.s_photoemission = float(np.squeeze(j_photo))

        return self.s_photoemission
