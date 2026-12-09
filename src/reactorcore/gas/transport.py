"""Transport properties of air: Sutherland's law for viscosity and thermal conductivity.

    mu(T) = mu_ref (T/T_ref)^{3/2} (T_ref + S_mu)/(T + S_mu)
    k(T)  = k_ref  (T/T_ref)^{3/2} (T_ref + S_k)/(T + S_k)

Constants for air are from F. M. White, *Viscous Fluid Flow*, 3rd ed. (McGraw-Hill, 2006),
Tables 1-2 and 1-3:

* mu_ref = 1.716e-5 Pa·s, T_ref = 273 K, S_mu = 111 K. White quotes ±2% error over 170-1900 K.
* k_ref = 0.0241 W/(m·K), T_ref = 273 K, S_k = 194 K. White quotes ±2% error over 160-2000 K.

These are dilute-gas (low-density) values. The pressure dependence at core conditions
(p ≲ a few MPa, T ≳ 300 K) is a few tenths of a percent, which is well inside the ±2% fit error.

Why not Lemmon & Jacobsen (2004)? The spec allows either. Sutherland is smooth, cheap and has
well-documented constants. Lemmon–Jacobsen can be added later behind the same interface, and checked
against CoolProp in the optional ``ref`` tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = ["SUTHERLAND_AIR_K", "SUTHERLAND_AIR_MU", "SutherlandLaw"]

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class SutherlandLaw:
    """Sutherland's three-coefficient law, ``q(T) = q_ref (T/T_ref)^1.5 (T_ref+S)/(T+S)``.

    Attributes
    ----------
    q_ref : float
        Property value at ``T_ref`` (Pa·s for viscosity, W/(m·K) for conductivity).
    T_ref : float
        Reference temperature [K].
    S : float
        Sutherland constant [K].
    T_min, T_max : float
        Range over which the source quotes the fit accuracy [K].
    source : str
        Citation.
    """

    q_ref: float
    T_ref: float
    S: float
    T_min: float
    T_max: float
    source: str

    def __call__(self, T: npt.ArrayLike) -> FloatArray:
        """Evaluate at temperature ``T`` [K] (scalar or array)."""
        T_arr = np.asarray(T, dtype=np.float64)
        return np.asarray(
            self.q_ref * (T_arr / self.T_ref) ** 1.5 * (self.T_ref + self.S) / (T_arr + self.S),
            dtype=np.float64,
        )


SUTHERLAND_AIR_MU = SutherlandLaw(
    q_ref=1.716e-5,
    T_ref=273.0,
    S=111.0,
    T_min=170.0,
    T_max=1900.0,
    source="White, Viscous Fluid Flow, 3rd ed. (2006), Table 1-2 (air, ±2% 170-1900 K)",
)
SUTHERLAND_AIR_K = SutherlandLaw(
    q_ref=0.0241,
    T_ref=273.0,
    S=194.0,
    T_min=160.0,
    T_max=2000.0,
    source="White, Viscous Fluid Flow, 3rd ed. (2006), Table 1-3 (air, ±2% 160-2000 K)",
)
