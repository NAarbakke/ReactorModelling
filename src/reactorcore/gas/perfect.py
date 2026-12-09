"""A calorically perfect gas (constant c_p and γ), for analytic verification only.

The Rayleigh and Fanno flow solutions assume constant γ. The channel solver runs on this gas in
those tests, so it can be compared with the closed-form results.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from reactorcore.errors import ModelWarning
from reactorcore.gas.base import P_REF, FloatArray
from reactorcore.gas.transport import SUTHERLAND_AIR_K, SUTHERLAND_AIR_MU, SutherlandLaw

__all__ = ["CaloricallyPerfectGas"]


class CaloricallyPerfectGas:
    """Ideal gas with constant c_p, h = c_p T and s = c_p ln T − R ln(p/P_REF).

    Parameters
    ----------
    gamma_const : float
        Ratio of specific heats [-].
    R_specific : float
        Specific gas constant [J/(kg·K)].
    mu_law, k_law : SutherlandLaw
        Transport-property fits (default: air).
    """

    def __init__(
        self,
        gamma_const: float = 1.4,
        R_specific: float = 287.05,
        mu_law: SutherlandLaw = SUTHERLAND_AIR_MU,
        k_law: SutherlandLaw = SUTHERLAND_AIR_K,
    ) -> None:
        self.gamma_const = gamma_const
        self.R_specific = R_specific
        self.mu_law = mu_law
        self.k_law = k_law

    def __repr__(self) -> str:
        return f"CaloricallyPerfectGas(gamma={self.gamma_const}, R={self.R_specific})"

    @property
    def R(self) -> float:
        """Specific gas constant [J/(kg·K)]."""
        return self.R_specific

    @property
    def cp_const(self) -> float:
        """c_p = γR/(γ−1) [J/(kg·K)]."""
        return self.gamma_const * self.R_specific / (self.gamma_const - 1.0)

    def cp(self, T: npt.ArrayLike) -> FloatArray:
        return np.full(np.shape(T), self.cp_const, dtype=np.float64)

    def h(self, T: npt.ArrayLike) -> FloatArray:
        return np.asarray(self.cp_const * np.asarray(T, dtype=np.float64), dtype=np.float64)

    def s(self, T: npt.ArrayLike, p: npt.ArrayLike) -> FloatArray:
        T_arr = np.asarray(T, dtype=np.float64)
        p_arr = np.asarray(p, dtype=np.float64)
        return np.asarray(
            self.cp_const * np.log(T_arr) - self.R_specific * np.log(p_arr / P_REF),
            dtype=np.float64,
        )

    def gamma(self, T: npt.ArrayLike) -> FloatArray:
        return np.full(np.shape(T), self.gamma_const, dtype=np.float64)

    def mu(self, T: npt.ArrayLike) -> FloatArray:
        return self.mu_law(T)

    def k(self, T: npt.ArrayLike) -> FloatArray:
        return self.k_law(T)

    def T_from_h(self, h: npt.ArrayLike) -> FloatArray:
        return np.asarray(np.asarray(h, dtype=np.float64) / self.cp_const, dtype=np.float64)

    def range_warnings(self, T_min: float, T_max: float, where: str = "") -> list[ModelWarning]:
        return []
