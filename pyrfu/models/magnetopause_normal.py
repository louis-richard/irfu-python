#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import logging

# 3rd party imports
import numpy as np
from scipy.optimize import fminbound

# Local imports
from pyrfu._core.units import _check_units

logger = logging.getLogger(__name__)


def _magnetopause(theta, *args):
    r0, alpha, x0, y0 = args
    out = (
        r0**2 * (2.0 / (1 + np.cos(theta))) ** (2 * alpha)
        - 2
        * r0
        * (2.0 / (1 + np.cos(theta))) ** alpha
        * (x0 * np.cos(theta) + y0 * np.sin(theta))
        + x0**2
        + y0**2
    )

    return out


def _bow_shock(r_xy, *args):
    x = r_xy[:, 0]
    y = r_xy[:, 1]
    x0, y0 = args
    out = (x - x0) ** 2 + (y - y0) ** 2
    return out


def magnetopause_normal(
    r_gsm,
    b_z_imf,
    p_sw,
    model: str = "mp_shue1997",
    m_alfven: float = 4.0,
):
    r"""Computes the distance and normal vector to the magnetopause for
    [1]_ or [2]_ model. Or bow shock for [3]_ model.

    Parameters
    ----------
    r_gsm : array_like
        GSM position in Earth radii (R_E): a time series of positions in km
        (MEC) must be divided by `pyrfu.constants.R_E` first.
    b_z_imf : float
        IMF Bz in nT.
    p_sw : float
        Solar wind dynamic pressure in nPa.
    model : {"mp_shue1997", "mp_shue1998", "bs97", "bs98"}, Optional
        Name of model (case insensitive):
            * 'mp_shue1997' or 'mp_shue97' : Shue et al., 1997 (Default)
            * 'mp_shue1998' or 'mp_shue98' : Shue et al., 1998
            * 'bs97' or 'bs' : Bow shock, Farris & Russell 1994, based on
              'mp_shue1997', as irfu-matlab (the 'bs' of
              `pyrfu.pyrf.magnetosphere` is based on 'mp_shue1998')
            * 'bs98' : Bow shock, Farris & Russell 1994, based on
              'mp_shue1998'
    m_alfven : float, Optional
        Alfvenic Mach number, only needed if bow shock model is used (above
        1: the standoff distance of [3]_ diverges at 1).

    Returns
    -------
    mindist : float
        Minimum distance to the magnetopause, in Re. Positive value if
        spacecraft is inside the magnetopause, negative if outside the
        magnetopause.
    n_vec : numpy.ndarray
        Normal vector to the magnetopause (pointing away from Earth).


    References
    ----------
    .. [1]  J.-H. Shue, J. K. Chao, H. C. Fu, C. T. Russell, P. Song,
            K. K. Khurana, and H. J. Singer (1997), A new functional form to
            study the solar wind control of the magnetopause size and shape,
            J. Geophys. Res., 102, 9497, doi: https://doi.org/10.1029/97JA00196

    .. [2]  J.-H. Shue, P. Song, C. T. Russell, J. T. Steinberg, J. K. Chao,
            G. Zastenker, O. L. Vaisber, S. Kokubun, H. J. Singer,
            T. R. Detman and H. Kawano (1998), Magnetopause location under
            extreme solar wind conditions, J. Geophys. Res., 103(A8), 17,
            691–17,700, doi: https://doi.org/10.1029/98JA01103

    .. [3]  M. H. Farris and C. T. Russell (1994), Determining the standoff
            distance of the bow shock: Mach number dependence and use of
            models, J. Geophys. Res., 99, 17681.
            doi: https://doi.org/10.1029/94JA01020

    """

    model = model.lower()

    # The position in R_E, the field in nT and the pressure in nPa (the
    # coefficients of the models)
    for inp, units, name in [
        (r_gsm, "R_E", "r_gsm"),
        (b_z_imf, "nT", "b_z_imf"),
        (p_sw, "nPa", "p_sw"),
    ]:
        _check_units(inp, units, name)

    r_gsm = np.asarray(r_gsm, dtype=np.float64)

    # p_sw > 0 (r0 scales as p_sw^(-1/6.6)) and, for the bow shock, M_A > 1
    # (the standoff of Farris and Russell diverges at M_A = 1)
    if not np.all(np.asarray(p_sw, dtype=np.float64) > 0):
        raise ValueError(f"p_sw must be positive (nPa), not {p_sw}")

    if model[:2] == "bs" and not np.all(np.asarray(m_alfven, dtype=np.float64) > 1):
        raise ValueError(f"m_alfven must be above 1 for the bow shock, not {m_alfven}")

    if model in ["mp_shue1998", "mp_shue98", "bs98"]:
        logger.info("Shue et al., 1998 model used.")
        alpha = (0.58 - 0.007 * b_z_imf) * (1.0 + 0.024 * np.log(p_sw))
        r0 = 10.22 + 1.29 * np.tanh(0.184 * (b_z_imf + 8.14))
        r0 *= p_sw ** (-1.0 / 6.6)
    elif model in ["mp_shue1997", "mp_shue97", "bs97", "bs"]:
        logger.info("Shue et al., 1997 model used.")
        alpha = (0.58 - 0.01 * b_z_imf) * (1.0 + 0.01 * p_sw)

        if b_z_imf >= 0:
            r0 = (11.4 + 0.013 * b_z_imf) * p_sw ** (-1.0 / 6.6)
        else:
            r0 = (11.4 + 0.140 * b_z_imf) * p_sw ** (-1.0 / 6.6)

    else:
        raise ValueError(f"Invalid model : {model}")

    # Spacecraft position
    r1_x, r1_y, r1_z = r_gsm
    r0_x, r0_y = [r1_x, np.sqrt(r1_y**2 + r1_z**2)]

    if model[:2] == "mp":
        # Magnetopause. The search range is wider than irfu-matlab's
        # (-pi/1.2, pi/1.2), which misses the magnetopause behind x ~ -46 Re.
        theta_min, min_val, _, _ = fminbound(
            _magnetopause,
            x1=-np.pi + 1e-6,
            x2=np.pi - 1e-6,
            args=(r0, alpha, r0_x, r0_y),
            xtol=1e-10,
            full_output=True,
        )

        min_dist = np.sqrt(min_val)

        # calculate the direction to the spacecraft normal to the magnetopause
        x_n = r0 * (2 / (1 + np.cos(theta_min))) ** alpha * np.cos(theta_min) - r1_x
        phi = np.arctan2(r1_z, r1_y)
        y_n = (
            np.cos(phi)
            * (r0 * (2 / (1 + np.cos(theta_min))) ** alpha * np.sin(theta_min))
            - r1_y
        )
        z_n = (
            np.sin(phi)
            * (r0 * (2 / (1 + np.cos(theta_min))) ** alpha * np.sin(theta_min))
            - r1_z
        )

        n_vec = np.stack([x_n, y_n, z_n]) / min_dist

        # if statement to ensure normal is pointing away from Earth
        fact = r0 * (2 / (1 + np.cos(theta_min))) ** alpha - np.sqrt(r0_x**2 + r0_y**2)
        n_vec *= np.sign(fact)
        min_dist *= np.sign(fact)

    else:
        # Bow shock
        logger.info("Farris & Russell 1994 bow shock model used.")

        gamma = 5 / 3
        mach = m_alfven

        # Bow shock standoff distance
        rbs = r0 * (
            1 + 1.1 * ((gamma - 1) * mach**2 + 2) / ((gamma + 1) * (mach**2 - 1))
        )

        # y ^ 2 = 0 - Ax + Bx ^ 2
        coeffs = [0, 45.3, 0.04]
        x = np.linspace(rbs, -100, int((rbs + 100) * 1e3) + 1)
        y = np.sqrt(-coeffs[1] * (x - rbs) + coeffs[2] * (x - rbs) ** 2)
        x = np.hstack([np.flip(x), x])
        y = np.hstack([-np.flip(y), y])

        r_xy = np.transpose(np.stack([x, y]))
        args_bow_shock = (r0_x, r0_y)

        min_val = np.min(_bow_shock(r_xy, *args_bow_shock))
        min_pos = np.argmin(_bow_shock(r_xy, *args_bow_shock))

        d_vec = np.transpose(np.vstack([x - r0_x, y - r0_y]))
        d_min = d_vec[min_pos, :]

        x_n = d_min[0] / np.linalg.norm(d_min)
        min_dist = np.sqrt(min_val)

        # irfu-matlab uses y / z here, which is NaN for z = 0
        phi = np.arctan2(r1_z, r1_y)
        rho_n = np.sign(x_n) * np.sqrt(1 - x_n**2)
        y_n, z_n = [np.cos(phi) * rho_n, np.sin(phi) * rho_n]

        n_vec = np.stack([x_n, y_n, z_n])

        # if statement to ensure normal is pointing away from Earth
        min_dist *= np.sign(n_vec[0])
        n_vec *= np.sign(n_vec[0])

    return min_dist, n_vec
