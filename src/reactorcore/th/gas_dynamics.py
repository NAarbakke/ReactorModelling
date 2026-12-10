"""Compressible-flow relations for a real (thermally perfect) gas.

* **Stagnation state** of a static state (T, p, V): h(T0) = h(T) + V²/2, with p0 from isentropic
  compression s(T0, p0) = s(T, p). This is exact for γ(T) and needs no constant-γ formula.
* **Static state from (T0, p0, G)** on the subsonic branch: the inverse, for a known mass flux G.
* **Mixed-out average**: the single uniform state at constant area that conserves the mass,
  momentum and energy of several streams.

All methods are vectorised. None of them raises on a physical outcome: choking is a flag.
"""

from __future__ import annotations

from collections.abc import Callable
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


def _bracketed_newton(
    f: Callable[[FloatArray], FloatArray],
    df: Callable[[FloatArray], FloatArray],
    lo: FloatArray,
    hi: FloatArray,
    x0: FloatArray | None = None,
    xtol: float = 1e-12,
    iterations: int = 60,
) -> FloatArray:
    """Vectorised Newton iteration kept inside a sign-change bracket [lo, hi].

    A Newton step that leaves the bracket is replaced by bisection, so it converges whenever
    bisection would, and quadratically near the root. ``df`` may be approximate. ``x0`` is the
    starting point (default: the bracket midpoint).
    """
    lo, hi = lo.copy(), hi.copy()
    sign_lo = np.sign(f(lo))
    x = 0.5 * (lo + hi) if x0 is None else np.clip(x0, lo, hi)
    for _ in range(iterations):
        fx = f(x)
        same = np.sign(fx) == sign_lo
        lo = np.where(same, x, lo)
        hi = np.where(same, hi, x)
        x_new = x - fx / df(x)
        outside = ~((x_new > lo) & (x_new < hi)) | ~np.isfinite(x_new)
        x_new = np.where(outside, 0.5 * (lo + hi), x_new)
        done = np.all(np.abs(x_new - x) <= xtol * np.abs(x)) or np.all(hi - lo <= xtol * np.abs(x))
        x = x_new
        if done:
            break
    return np.asarray(x, dtype=np.float64)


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

    def static_T_from_h0(
        self, h0: npt.ArrayLike, p: npt.ArrayLike, G: npt.ArrayLike, T_guess: npt.ArrayLike
    ) -> FloatArray:
        """Static temperature [K] from total enthalpy h0 [J/kg], static pressure p [Pa] and mass
        flux G [kg/(m²·s)]. Solves h(T) + ½(G R T/p)² = h0 by Newton from ``T_guess`` (subsonic
        branch).
        """
        R = self.gas.R
        h0_a = np.asarray(h0, dtype=np.float64)
        c = (np.asarray(G, dtype=np.float64) * R / np.asarray(p, dtype=np.float64)) ** 2
        T = np.asarray(T_guess, dtype=np.float64)
        for _ in range(30):
            f = self.gas.h(T) + 0.5 * c * T**2 - h0_a
            dT = f / (self.gas.cp(T) + c * T)
            T = T - dT
            if np.all(np.abs(dT) <= 1e-13 * T + 1e-12):
                break
        return np.asarray(T, dtype=np.float64)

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

    def sonic_temperature(self, T0: npt.ArrayLike) -> FloatArray:
        """Static temperature T* [K] at which isentropic flow from total temperature T0 is sonic:
        2 (h0 − h(T*)) = γ(T*) R T*."""
        T0_a = np.asarray(T0, dtype=np.float64)
        gas, R = self.gas, self.gas.R
        h0 = gas.h(T0_a)

        def sonic_residual(T: FloatArray) -> FloatArray:
            return 2.0 * (h0 - gas.h(T)) - gas.gamma(T) * R * T

        def sonic_slope(T: FloatArray) -> FloatArray:  # dγ/dT neglected: Newton stays bracketed
            return -2.0 * gas.cp(T) - gas.gamma(T) * R

        return _bracketed_newton(sonic_residual, sonic_slope, 0.5 * T0_a, T0_a)

    def static_from_mass_flux(
        self,
        T0: npt.ArrayLike,
        p0: npt.ArrayLike,
        G: npt.ArrayLike,
        T_star: npt.ArrayLike | None = None,
        T_guess: npt.ArrayLike | None = None,
    ) -> StaticState:
        """Subsonic static state with mass flux ``G`` [kg/(m²·s)] from (T0 [K], p0 [Pa]).

        ``T_star`` (from :meth:`sonic_temperature`, which depends on T0 only) and a starting
        temperature ``T_guess`` may be given to save work in repeated calls.
        """
        T0_a = np.asarray(T0, dtype=np.float64)
        p0_a = np.asarray(p0, dtype=np.float64)
        G_a = np.asarray(G, dtype=np.float64)
        gas, R = self.gas, self.gas.R
        if T_star is None:
            T_star = self.sonic_temperature(T0_a)
        T_star = np.asarray(T_star, dtype=np.float64)

        def mass_flux(T: FloatArray) -> FloatArray:
            p, V = self._isentropic_from(T0_a, p0_a, T)
            return np.asarray(p / (R * T) * V, dtype=np.float64)

        G_star = mass_flux(T_star)
        choked = G_a >= G_star
        G_target = np.where(choked, G_star, G_a)

        def mass_flux_slope(T: FloatArray) -> FloatArray:
            """dG/dT along the isentrope: G (c_v/(R T) − c_p/V²)."""
            p, V = self._isentropic_from(T0_a, p0_a, T)
            cp = gas.cp(T)
            return np.asarray(p / (R * T) * V * ((cp - R) / (R * T) - cp / V**2), dtype=np.float64)

        # Start from the incompressible estimate, which lies on the high-T side of the root. G(T)
        # is concave there, so Newton approaches the root monotonically from that side.
        if T_guess is None:
            rho0 = p0_a / (R * T0_a)
            T_start = T0_a - (G_target / rho0) ** 2 / (2.0 * gas.cp(T0_a))
        else:
            T_start = np.asarray(T_guess, dtype=np.float64)
        T = _bracketed_newton(
            lambda T_: mass_flux(T_) - G_target, mass_flux_slope, T_star, T0_a, x0=T_start
        )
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
