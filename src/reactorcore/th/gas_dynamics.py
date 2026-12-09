"""Compressible-flow relations for a real (thermally perfect) gas.

* **Stagnation state** of a static state (T, p, V): h(T0) = h(T) + V²/2, with p0 from isentropic
  compression s(T0, p0) = s(T, p). This is exact for γ(T) and needs no constant-γ formula.
* **Static state from (T0, p0, G)** on the subsonic branch: the inverse, for a known mass flux G.
* **Mixed-out average**: the single uniform state at constant area that conserves the mass,
  momentum and energy of several streams.

All methods are vectorised. None of them raises on a physical outcome: choking is a flag.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from reactorcore.gas.base import P_REF, GasModel

__all__ = ["CompressibleFlow", "FlowState", "MixedOutState", "StaticState"]

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class StaticState:
    """Static state found from stagnation conditions and mass flux (arrays, one per stream).

    Attributes
    ----------
    T, p, V, M : ndarray
        Static temperature [K], static pressure [Pa], velocity [m/s], Mach number [-].
    choked : ndarray of bool
        True where the requested G exceeds the sonic mass flux. Those entries are returned at
        M = 1.
    """

    T: FloatArray
    p: FloatArray
    V: FloatArray
    M: FloatArray
    choked: BoolArray


@dataclass(frozen=True)
class FlowState:
    """Several streams, each with a static state, a mass flow [kg/s] and a flow area [m²]."""

    T: FloatArray
    p: FloatArray
    V: FloatArray
    mdot: FloatArray
    area: FloatArray


@dataclass(frozen=True)
class MixedOutState:
    """Uniform state after constant-area mixing (scalars, SI)."""

    T: float
    p: float
    V: float
    M: float
    rho: float
    T0: float
    p0: float
    mdot: float


def _bisect(f, lo: FloatArray, hi: FloatArray, iterations: int = 80) -> FloatArray:  # type: ignore[no-untyped-def]
    """Vectorised bisection for a root of f between lo and hi (f(lo), f(hi) of opposite sign)."""
    f_lo = f(lo)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        f_mid = f(mid)
        same = np.sign(f_mid) == np.sign(f_lo)
        lo = np.where(same, mid, lo)
        f_lo = np.where(same, f_mid, f_lo)
        hi = np.where(same, hi, mid)
    return np.asarray(0.5 * (lo + hi), dtype=np.float64)


class CompressibleFlow:
    """Stagnation, static and mixed-out conversions for a given gas model.

    Parameters
    ----------
    gas : GasModel
        Thermodynamic model (real air, or the calorically perfect test gas).
    """

    def __init__(self, gas: GasModel) -> None:
        self.gas = gas

    def _s0(self, T: FloatArray) -> FloatArray:
        """Entropy at the reference pressure (temperature-dependent part) [J/(kg·K)]."""
        return self.gas.s(T, P_REF)

    def mach(self, T: npt.ArrayLike, V: npt.ArrayLike) -> FloatArray:
        """M = V / sqrt(γ R T)."""
        T_arr = np.asarray(T, dtype=np.float64)
        return np.asarray(
            np.asarray(V) / np.sqrt(self.gas.gamma(T_arr) * self.gas.R * T_arr), dtype=np.float64
        )

    def stagnation(
        self, T: npt.ArrayLike, p: npt.ArrayLike, V: npt.ArrayLike
    ) -> tuple[FloatArray, FloatArray]:
        """Total temperature [K] and total pressure [Pa] of a static state."""
        T_arr = np.asarray(T, dtype=np.float64)
        h0 = self.gas.h(T_arr) + 0.5 * np.asarray(V, dtype=np.float64) ** 2
        T0 = self.gas.T_from_h(h0)
        p0 = np.asarray(p, dtype=np.float64) * np.exp((self._s0(T0) - self._s0(T_arr)) / self.gas.R)
        return T0, np.asarray(p0, dtype=np.float64)

    def _isentropic_from(
        self, T0: FloatArray, p0: FloatArray, T: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """(p, V) at static temperature T on the isentrope through (T0, p0)."""
        V = np.sqrt(np.maximum(2.0 * (self.gas.h(T0) - self.gas.h(T)), 0.0))
        p = p0 * np.exp((self._s0(T) - self._s0(T0)) / self.gas.R)
        return np.asarray(p, dtype=np.float64), np.asarray(V, dtype=np.float64)

    def static_from_mass_flux(
        self, T0: npt.ArrayLike, p0: npt.ArrayLike, G: npt.ArrayLike
    ) -> StaticState:
        """Subsonic static state with mass flux ``G`` [kg/(m²·s)] from (T0 [K], p0 [Pa])."""
        T0_a = np.asarray(T0, dtype=np.float64)
        p0_a = np.asarray(p0, dtype=np.float64)
        G_a = np.asarray(G, dtype=np.float64)
        R = self.gas.R

        def sonic_residual(T: FloatArray) -> FloatArray:
            return 2.0 * (self.gas.h(T0_a) - self.gas.h(T)) - self.gas.gamma(T) * R * T

        T_star = _bisect(sonic_residual, 0.5 * T0_a, T0_a)

        def mass_flux(T: FloatArray) -> FloatArray:
            p, V = self._isentropic_from(T0_a, p0_a, T)
            return np.asarray(p / (R * T) * V, dtype=np.float64)

        G_star = mass_flux(T_star)
        choked = G_a >= G_star
        G_target = np.where(choked, G_star, G_a)
        T = _bisect(lambda T_: mass_flux(T_) - G_target, T_star, T0_a)
        T = np.where(choked, T_star, T)
        T = np.where(G_a <= 0.0, T0_a, T)
        p, V = self._isentropic_from(T0_a, p0_a, T)
        return StaticState(T=T, p=p, V=V, M=self.mach(T, V), choked=np.asarray(choked))

    def mixed_out(self, streams: FlowState) -> MixedOutState:
        """Constant-area mixed-out state of ``streams`` (total area = Σ areas).

        Conserves mass Σṁ, momentum Σ(pA + ṁV) and energy Σṁh0. With m = ρVA and p = ρRT,
        momentum gives V² − (F/ṁ)V + RT = 0 (taking the subsonic root), and the energy equation
        then fixes T.
        """
        gas, R = self.gas, self.gas.R
        A = float(np.sum(streams.area))
        m = float(np.sum(streams.mdot))
        F = float(np.sum(streams.p * streams.area + streams.mdot * streams.V))
        h0 = float(np.sum(streams.mdot * (gas.h(streams.T) + 0.5 * streams.V**2))) / m
        f_m = F / m

        def velocity(T: FloatArray) -> FloatArray:
            disc = np.maximum(f_m**2 - 4.0 * R * T, 0.0)
            return np.asarray(0.5 * (f_m - np.sqrt(disc)), dtype=np.float64)

        T_hi = np.array([float(gas.T_from_h(h0))])
        T_lo = np.array([max(1.0, 0.5 * float(T_hi[0]))])
        T_cap = np.array([min(float(T_hi[0]), f_m**2 / (4.0 * R))])  # real-root limit
        T = _bisect(
            lambda T_: gas.h(T_) + 0.5 * velocity(T_) ** 2 - h0, T_lo, np.minimum(T_hi, T_cap)
        )
        V = velocity(T)
        p = m * R * T / (V * A)
        T0, p0 = self.stagnation(T, p, V)
        return MixedOutState(
            T=float(T[0]),
            p=float(p[0]),
            V=float(V[0]),
            M=float(self.mach(T, V)[0]),
            rho=float(p[0] / (R * T[0])),
            T0=float(T0[0]),
            p0=float(p0[0]),
            mdot=m,
        )
