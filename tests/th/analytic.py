"""Closed-form constant-γ Rayleigh and Fanno relations, used as references in the tests only."""

from __future__ import annotations

import math

from scipy.optimize import brentq


def rayleigh_T0_ratio_to_star(M: float, g: float = 1.4) -> float:
    """T0/T0* for Rayleigh flow."""
    return 2 * (g + 1) * M**2 * (1 + (g - 1) / 2 * M**2) / (1 + g * M**2) ** 2


def rayleigh_p0_ratio_to_star(M: float, g: float = 1.4) -> float:
    """p0/p0* for Rayleigh flow."""
    return float((g + 1) / (1 + g * M**2) * ((2 + (g - 1) * M**2) / (g + 1)) ** (g / (g - 1)))


def rayleigh_exit_mach(M_in: float, T0_ratio: float, g: float = 1.4) -> float:
    """Subsonic exit Mach after heating by T0_out/T0_in = T0_ratio."""
    target = rayleigh_T0_ratio_to_star(M_in, g) * T0_ratio
    return float(brentq(lambda M: rayleigh_T0_ratio_to_star(M, g) - target, M_in, 1.0, xtol=1e-14))


def fanno_parameter(M: float, g: float = 1.4) -> float:
    """4 f_F L*/D = f_D L*/D for Fanno flow."""
    return (1 - M**2) / (g * M**2) + (g + 1) / (2 * g) * math.log(
        (g + 1) * M**2 / (2 + (g - 1) * M**2)
    )


def fanno_p0_ratio_to_star(M: float, g: float = 1.4) -> float:
    return float((1 / M) * ((2 + (g - 1) * M**2) / (g + 1)) ** ((g + 1) / (2 * (g - 1))))


def fanno_exit_mach(M_in: float, fL_over_D: float, g: float = 1.4) -> float:
    """Exit Mach after a duct with f_D L/D = fL_over_D."""
    target = fanno_parameter(M_in, g) - fL_over_D
    return float(brentq(lambda M: fanno_parameter(M, g) - target, M_in, 1.0, xtol=1e-14))


def isentropic_static(T0: float, p0: float, M: float, g: float = 1.4) -> tuple[float, float]:
    t = 1 + (g - 1) / 2 * M**2
    return T0 / t, p0 / t ** (g / (g - 1))
