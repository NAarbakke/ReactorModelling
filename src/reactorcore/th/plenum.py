"""Losses between the plenums and the channels.

Inlet: the plenum (T0, p0_in) feeds each channel through a sudden contraction plus an optional
orifice. The total-pressure loss is based on the channel dynamic pressure:

    p0_channel = p0_in − (K_contraction + K_orifice) · ½ ρ V²,   K_contraction ≈ 0.42 (1 − σ)

(F. M. White, *Fluid Mechanics*, sudden-contraction loss), with σ the channel-to-approach area
ratio, i.e. the local void fraction. Since ρV² depends on the result, the entrance state is found by
fixed-point iteration, which converges in a few steps because the loss is small.

Exit: a sudden (Borda–Carnot) expansion into the exit plenum. Momentum over the expansion gives
the plenum static pressure

    p_plenum = p_exit + ρ V² σ (1 − σ)

and a total-pressure loss of (1 − σ)² ½ρV². All channels discharge into the same plenum pressure,
and that is what sets the flow split.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from reactorcore.th.gas_dynamics import CompressibleFlow, StaticState

__all__ = ["PlenumLosses"]

FloatArray = npt.NDArray[np.float64]


class PlenumLosses:
    """Inlet contraction and orifice losses, and exit expansion recovery.

    Parameters
    ----------
    flow : CompressibleFlow
        Gas-dynamics helper.
    sigma : float
        Channel flow area / cell area (the void fraction ε of the lattice) [-].
    """

    #: Coefficient of White's sudden-contraction correlation, K = 0.42 (1 − σ).
    K_CONTRACTION_COEFF = 0.42

    def __init__(self, flow: CompressibleFlow, sigma: float) -> None:
        self.flow = flow
        self.sigma = sigma

    @property
    def K_contraction(self) -> float:
        return self.K_CONTRACTION_COEFF * (1.0 - self.sigma)

    def entrance_state(
        self,
        T0: FloatArray,
        p0: FloatArray,
        G: FloatArray,
        K_extra: FloatArray,
        iterations: int = 30,
    ) -> StaticState:
        """Static state just inside each channel, for plenum (T0, p0), mass flux G and orifice K."""
        K = self.K_contraction + K_extra
        T_star = self.flow.sonic_temperature(T0)  # depends on T0 only: compute once
        p0_ch = p0.copy()
        state = self.flow.static_from_mass_flux(T0, p0_ch, G, T_star=T_star)
        for _ in range(iterations):
            rho = state.p / (self.flow.gas.R * state.T)
            p0_new = p0 - K * 0.5 * rho * state.V**2
            if np.all(np.abs(p0_new - p0_ch) <= 1e-12 * p0):
                break
            p0_ch = p0_new
            state = self.flow.static_from_mass_flux(T0, p0_ch, G, T_star=T_star, T_guess=state.T)
        return state

    def plenum_pressure(
        self, p_exit: FloatArray, rho_exit: FloatArray, V_exit: FloatArray
    ) -> FloatArray:
        """Exit-plenum static pressure after the sudden expansion [Pa]."""
        s = self.sigma
        return np.asarray(p_exit + rho_exit * V_exit**2 * s * (1.0 - s), dtype=np.float64)
