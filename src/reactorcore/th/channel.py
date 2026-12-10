"""One-dimensional compressible flow with heating and friction in constant-area round channels.

Formulation (plan issue 16)
---------------------------
Steady, constant area, ideal gas p = ρRT, local c_p(T) and γ(T). Continuity, momentum and energy
give, with dq = dh0 the heat added per unit mass, F = f_darcy dz / d = 4 f_fanning dz / d and
Q = dq/(c_p T):

    dV/V = (Q + γM² F/2) / (1 − M²)
    dT/T = Q − (γ − 1) M² dV/V
    dp/p = dT/T − dV/V

These are exact for a thermally perfect gas with local properties. For constant γ they reduce to
Shapiro's influence coefficients (theory doc §4.4), since (1 + (γ−1)/2 M²) dT0/T0 = dq/(c_p T).

Only p is integrated (``scipy.integrate.solve_ivp``). The total enthalpy comes **exactly** from the
heating, h0(z) = h0_in + Q_cum(z)/ṁ, and the static temperature follows from
h(T) + ½(G R T / p)² = h0(z). So energy closes to round-off at any ODE tolerance (plan issue 6).

Choking is a result, not an exception: a terminal event at M = ``mach_choke`` stops the
integration, flags the channel and records the choke location. Profiles downstream are NaN.

All channels are integrated together in one call, so the state vector has length n_channels.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.integrate import cumulative_trapezoid, solve_ivp

from reactorcore.gas.base import GasModel
from reactorcore.th.correlations import FrictionModel, GnielinskiHeatTransfer
from reactorcore.th.gas_dynamics import CompressibleFlow
from reactorcore.th.kernels import ChannelKernel

__all__ = [
    "AxialHeating",
    "ChannelFlowSolver",
    "ChannelInlet",
    "ChannelSolution",
    "WallHeatTransfer",
]

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


class AxialHeating:
    """Linear heat input q'(z) [W/m] into each channel, piecewise linear between nodes.

    The cumulative heat Q(z) = ∫q' dz is integrated exactly (piecewise quadratic), so the total
    delivered to each channel is exactly ``total_per_channel``.

    A step in q' (where the fuel starts or ends) is given by repeating a node: the first value
    applies on the left, the second on the right. *At* the step, :meth:`q_at` returns the side with
    the larger magnitude (the fuelled side), so profiles report fuel-side values at the fuel ends.

    Parameters
    ----------
    z : ndarray, shape (n_z,)
        Node positions along the channel [m], from the channel entrance. Non-decreasing; an interior
        node may appear twice (a step), the end nodes only once.
    q_lin : ndarray, shape (n_channels, n_z)
        Linear power per channel at the nodes [W/m].
    """

    def __init__(self, z: npt.ArrayLike, q_lin: npt.ArrayLike) -> None:
        self.z = np.asarray(z, dtype=np.float64)
        self.q = np.atleast_2d(np.asarray(q_lin, dtype=np.float64))
        dz = np.diff(self.z)
        if self.q.shape[1] != self.z.size or self.z.size < 2:
            raise ValueError("AxialHeating: q_lin must have shape (n_channels, n_z), n_z >= 2")
        if np.any(dz < 0) or np.any((dz[:-1] == 0) & (dz[1:] == 0)) or dz[0] == 0 or dz[-1] == 0:
            raise ValueError("AxialHeating: z must increase, with single repeats only inside")
        self.Q_cum = cumulative_trapezoid(self.q, self.z, axis=1, initial=0.0)

    @property
    def n_channels(self) -> int:
        return int(self.q.shape[0])

    @property
    def breakpoints(self) -> FloatArray:
        """Segment ends for the integrator: the channel ends, plus the edges of each heated region.

        The heating switches on and off sharply at the fuelled/unfuelled boundaries. Integrating
        each segment separately stops the adaptive integrator from stepping over that change.
        """
        unheated = np.all(self.q == 0.0, axis=0)
        starts = np.flatnonzero(unheated[:-1] & ~unheated[1:])  # last unheated node before heating
        ends = np.flatnonzero(~unheated[:-1] & unheated[1:]) + 1  # first unheated node after
        steps = np.flatnonzero(np.diff(self.z) == 0)  # repeated nodes
        inner = self.z[np.concatenate([starts, ends, steps])]
        return np.unique(np.concatenate([[self.z[0]], inner, [self.z[-1]]]))

    @property
    def nodes(self) -> FloatArray:
        """Distinct node positions [m] (a repeated step node appears once)."""
        return np.unique(self.z)

    @property
    def length(self) -> float:
        return float(self.z[-1] - self.z[0])

    @property
    def total_per_channel(self) -> FloatArray:
        """Heat delivered to each channel over its length [W]."""
        return np.asarray(self.Q_cum[:, -1], dtype=np.float64)

    def _locate(self, z: FloatArray) -> tuple[npt.NDArray[np.intp], FloatArray, FloatArray]:
        k = np.clip(np.searchsorted(self.z, z, side="right") - 1, 0, self.z.size - 2)
        dz = self.z[k + 1] - self.z[k]
        s = np.clip((z - self.z[k]) / dz, 0.0, 1.0)
        return k, s, dz

    def q_at(self, z: npt.ArrayLike) -> FloatArray:
        """q'(z) for every channel: shape (n_channels, *z.shape) [W/m]."""
        z_a = np.asarray(z, dtype=np.float64)
        k, s, _ = self._locate(z_a)
        q = self.q[:, k] + s * (self.q[:, k + 1] - self.q[:, k])
        # At a repeated node, _locate picks the right-hand side; take the left if it is larger.
        at_step = (k >= 1) & (z_a == self.z[k]) & (self.z[k - 1] == self.z[k])
        left = self.q[:, np.maximum(k - 1, 0)]
        q = np.where(at_step & (np.abs(left) > np.abs(q)), left, q)
        return np.asarray(q, dtype=np.float64)

    def Q_at(self, z: npt.ArrayLike) -> FloatArray:
        """Q(z) = ∫_z0^z q' dz for every channel: shape (n_channels, *z.shape) [W]."""
        k, s, dz = self._locate(np.asarray(z, dtype=np.float64))
        qk, qk1 = self.q[:, k], self.q[:, k + 1]
        return np.asarray(
            self.Q_cum[:, k] + dz * (s * qk + 0.5 * s**2 * (qk1 - qk)), dtype=np.float64
        )


@dataclass(frozen=True)
class ChannelInlet:
    """Static state at the channel entrance (after inlet losses), one entry per channel.

    Attributes
    ----------
    T : ndarray
        Static temperature [K].
    p : ndarray
        Static pressure [Pa].
    G : ndarray
        Mass flux ṁ/A [kg/(m²·s)], > 0.
    d : ndarray
        Channel diameter [m].
    """

    T: FloatArray
    p: FloatArray
    G: FloatArray
    d: FloatArray

    @property
    def area(self) -> FloatArray:
        return np.asarray(math.pi * self.d**2 / 4.0, dtype=np.float64)

    @property
    def mdot(self) -> FloatArray:
        """Mass flow per channel [kg/s]."""
        return np.asarray(self.G * self.area, dtype=np.float64)


class WallHeatTransfer:
    """Wall temperature and heat-transfer coefficient for a known wall heat flux.

    The driving temperature is the adiabatic-wall (recovery) temperature,
    T_aw = T + r (T0 − T) with r = Pr^(1/3) (turbulent recovery factor). The heated-gas correction
    Nu ∝ (T_b/T_w)^0.45 makes T_w implicit; it is found by fixed-point iteration, which contracts
    quickly because the exponent is below 1.
    """

    def __init__(self, model: GnielinskiHeatTransfer, iterations: int = 8) -> None:
        self.model = model
        self.iterations = iterations

    def solve(
        self,
        T_drive: FloatArray,
        q_wall: FloatArray,
        Re: FloatArray,
        Pr: FloatArray,
        k_gas: FloatArray,
        d: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return (T_wall [K], h [W/(m²·K)], Nu [-])."""
        nu_iso = self.model.nusselt(Re, Pr)
        T_w = T_drive.copy()
        nu = nu_iso
        for _ in range(self.iterations):
            nu = nu_iso * (T_drive / T_w) ** 0.45
            T_w = T_drive + q_wall * d / (nu * k_gas)
        h = nu * k_gas / d
        return (
            np.asarray(T_w, dtype=np.float64),
            np.asarray(h, dtype=np.float64),
            np.asarray(nu, dtype=np.float64),
        )


@dataclass(frozen=True)
class ChannelSolution:
    """Profiles along each channel. 2-D arrays have shape (n_channels, n_z); NaN after a choke.

    Attributes
    ----------
    z : ndarray (n_z,)
        Positions [m].
    p, p0 : ndarray
        Static and total pressure [Pa].
    T, T0, T_wall : ndarray
        Static, total and wall temperature [K].
    V, M, rho : ndarray
        Velocity [m/s], Mach [-], density [kg/m³].
    h0 : ndarray
        Total enthalpy [J/kg] (exact energy balance).
    Re, Pr, Nu, h_conv, f_darcy : ndarray
        Reynolds, Prandtl, Nusselt [-], heat-transfer coefficient [W/(m²·K)], Darcy factor [-].
    q_lin, q_wall : ndarray
        Linear power [W/m] and wall heat flux [W/m²].
    K_v, q_plus : ndarray
        Laminarisation acceleration and heating parameters [-].
    choked : ndarray of bool (n_channels,)
    z_choke : ndarray (n_channels,)
        Choke position [m], NaN if not choked.
    n_rhs_evaluations : int
        Right-hand-side evaluations used (a cost measure).
    z_steps : ndarray
        Integration step positions [m]; reusable as a fixed grid in
        :meth:`ChannelFlowSolver.solve_on_grid`.
    """

    z: FloatArray
    p: FloatArray
    p0: FloatArray
    T: FloatArray
    T0: FloatArray
    T_wall: FloatArray
    V: FloatArray
    M: FloatArray
    rho: FloatArray
    h0: FloatArray
    Re: FloatArray
    Pr: FloatArray
    Nu: FloatArray
    h_conv: FloatArray
    f_darcy: FloatArray
    q_lin: FloatArray
    q_wall: FloatArray
    K_v: FloatArray
    q_plus: FloatArray
    choked: BoolArray
    z_choke: FloatArray
    n_rhs_evaluations: int = 0
    z_steps: FloatArray = field(default_factory=lambda: np.empty(0))


class ChannelFlowSolver:
    """Integrates heated, frictional, compressible flow along a set of independent channels.

    The channel is integrated segment by segment between :attr:`AxialHeating.breakpoints`, with at
    least ``MIN_STEPS_PER_SEGMENT`` steps per segment, so no heating feature is stepped over.

    Parameters
    ----------
    gas : GasModel
        Thermodynamic and transport properties.
    friction : FrictionModel
        Darcy friction factor model.
    heat_transfer : GnielinskiHeatTransfer, optional
        Nusselt model (default Gnielinski with the linear blend).
    rtol, atol : float
        ``solve_ivp`` tolerances. The state is p/p_in, so atol is dimensionless.
    mach_choke : float
        Mach number at which a channel is declared thermally choked.
    method : str
        ``solve_ivp`` method.
    """

    MIN_STEPS_PER_SEGMENT = 10

    def __init__(
        self,
        gas: GasModel,
        friction: FrictionModel,
        heat_transfer: GnielinskiHeatTransfer | None = None,
        rtol: float = 1e-8,
        atol: float = 1e-10,
        mach_choke: float = 0.99,
        method: str = "RK45",
        max_step: float = np.inf,
    ) -> None:
        self.gas = gas
        self.friction = friction
        self.wall = WallHeatTransfer(heat_transfer or GnielinskiHeatTransfer())
        self.flow = CompressibleFlow(gas)
        # Compiled local algebra when the models are ones it covers; None → numpy.
        self.kernel = ChannelKernel.build(gas, friction, self.wall.model, self.wall.iterations)
        self.rtol, self.atol = rtol, atol
        self.mach_choke = mach_choke
        self.method = method
        self.max_step = max_step

    # --- local algebra --------------------------------------------------------------------
    def _local(
        self, z: float | FloatArray, p: FloatArray, ctx: dict[str, Any]
    ) -> dict[str, FloatArray]:
        """Every local quantity at position(s) z for static pressure p (n_channels, ...)."""
        heat: AxialHeating = ctx["heating"]
        inlet: ChannelInlet = ctx["inlet"]
        G = inlet.G.reshape((-1,) + (1,) * (np.ndim(p) - 1))
        d = inlet.d.reshape(G.shape)
        mdot = G * math.pi * d**2 / 4.0
        Q = heat.Q_at(z)
        q_lin = heat.q_at(z)
        h0 = ctx["h0_in"].reshape(G.shape) + Q / mdot
        T_guess = (
            ctx["T_guess"] if np.ndim(p) == 1 else np.broadcast_to(ctx["T_guess"][:, None], p.shape)
        )
        if self.kernel is not None:
            loc = self.kernel.local(h0, p, G, d, q_lin, T_guess)
            if np.ndim(p) == 1:
                ctx["T_guess"] = loc["T"]
            return {**loc, "p": p, "h0": h0, "q_lin": q_lin}
        T = self.flow.static_T_from_h0(h0, p, G, T_guess)
        if np.ndim(p) == 1:
            ctx["T_guess"] = T
        R = self.gas.R
        rho = p / (R * T)
        V = G / rho
        gamma = self.gas.gamma(T)
        cp = self.gas.cp(T)
        M2 = V**2 / (gamma * R * T)
        mu, k_gas = self.gas.mu(T), self.gas.k(T)
        Re = G * d / mu
        Pr = mu * cp / k_gas
        q_wall = q_lin / (math.pi * d)
        T0_approx = T + 0.5 * V**2 / cp
        T_drive = T + Pr ** (1.0 / 3.0) * (T0_approx - T)
        T_wall, h_conv, Nu = self.wall.solve(T_drive, q_wall, Re, Pr, k_gas, d)
        f_d = self.friction.f_darcy(Re, T_drive, T_wall)
        heat_term = q_lin / mdot / (cp * T)  # dq/dz / (c_p T)  [1/m]
        fric_term = f_d / d  # 4 f_fanning / d  [1/m]
        dlnV = (heat_term + 0.5 * gamma * M2 * fric_term) / (1.0 - M2)
        dlnT = heat_term - (gamma - 1.0) * M2 * dlnV
        dlnp = dlnT - dlnV
        return {
            "T": T,
            "p": p,
            "rho": rho,
            "V": V,
            "M2": M2,
            "h0": h0,
            "Re": Re,
            "Pr": Pr,
            "Nu": Nu,
            "h_conv": h_conv,
            "f_darcy": f_d,
            "q_lin": q_lin,
            "q_wall": q_wall,
            "T_wall": T_wall,
            "dlnV": dlnV,
            "dlnp": dlnp,
            "mu": mu,
            "cp": cp,
        }

    # --- integration ----------------------------------------------------------------------
    def _context(self, inlet: ChannelInlet, heating: AxialHeating) -> dict[str, Any]:
        if heating.n_channels != inlet.G.size:
            raise ValueError("heating and inlet have different channel counts")
        V_in = inlet.G * self.gas.R * inlet.T / inlet.p
        return {
            "heating": heating,
            "inlet": inlet,
            "T_guess": inlet.T.astype(np.float64),
            "h0_in": self.gas.h(inlet.T) + 0.5 * V_in**2,
            "n_rhs": 0,
        }

    def _rhs(
        self, z: float, y: FloatArray, ctx: dict[str, Any], z_a: float, z_b: float
    ) -> tuple[FloatArray, FloatArray]:
        """dy/dz for y = p/p_in, and M², with z moved just inside [z_a, z_b].

        Moving z inside the interval means a step in q' at either end is not seen from the wrong
        side.
        """
        nudge = 1e-12 * (z_b - z_a)
        ctx["n_rhs"] += 1
        p_in = ctx["inlet"].p
        loc = self._local(min(max(z, z_a + nudge), z_b - nudge), y * p_in, ctx)
        return np.asarray(y * loc["dlnp"], dtype=np.float64), loc["M2"]

    def _choked_at_entrance(
        self, inlet: ChannelInlet, heating: AxialHeating, z_out: FloatArray, ctx: dict[str, Any]
    ) -> ChannelSolution | None:
        """If any channel enters at or above the choke Mach number, the whole set is reported
        choked at the entrance (the shared integration cannot start). None otherwise."""
        z0 = float(heating.z[0])
        _, M2 = self._rhs(z0, np.ones(inlet.p.size), ctx, z0, float(heating.z[-1]))
        over = ~np.isfinite(M2) | (self.mach_choke**2 <= M2)
        if not np.any(over):
            return None
        p = np.full((inlet.p.size, z_out.size), np.nan)
        p[:, z_out == z0] = inlet.p[:, None]
        z_choke = np.where(over, z0, np.nan)
        result = self._profiles(z_out, p, inlet, ctx, over, z_choke)
        return dataclasses.replace(result, z_steps=np.array([z0]))

    def solve(
        self, inlet: ChannelInlet, heating: AxialHeating, z_out: npt.ArrayLike | None = None
    ) -> ChannelSolution:
        """Integrate every channel with adaptive steps (``solve_ivp``).

        Parameters
        ----------
        inlet : ChannelInlet
            Static entrance state for each channel.
        heating : AxialHeating
            Heat input per channel. Its node range defines the channel length.
        z_out : array_like, optional
            Output positions. Default: the heating nodes.

        The accepted step positions are returned in ``ChannelSolution.z_steps``, for reuse with
        :meth:`solve_on_grid`.
        """
        ctx = self._context(inlet, heating)
        z_out_a = heating.nodes if z_out is None else np.asarray(z_out, dtype=np.float64)
        if (early := self._choked_at_entrance(inlet, heating, z_out_a, ctx)) is not None:
            return early
        p_in = inlet.p.astype(np.float64)
        M_choke2 = self.mach_choke**2
        n_ch = p_in.size
        p = np.full((n_ch, z_out_a.size), np.nan)
        choked = np.zeros(n_ch, dtype=bool)
        z_choke = np.full(n_ch, np.nan)
        steps: list[FloatArray] = []
        y0 = np.ones_like(p_in)
        breaks = heating.breakpoints
        for z_a, z_b in itertools.pairwise(breaks.tolist()):

            def rhs(z: float, y: FloatArray, z_a: float = z_a, z_b: float = z_b) -> FloatArray:
                return self._rhs(z, y, ctx, z_a, z_b)[0]

            def choke_event(z: float, y: FloatArray, z_a: float = z_a, z_b: float = z_b) -> float:
                return float(np.max(self._rhs(z, y, ctx, z_a, z_b)[1]) - M_choke2)

            choke_event.terminal = True  # type: ignore[attr-defined]
            choke_event.direction = 1  # type: ignore[attr-defined]
            sol = solve_ivp(
                rhs,
                (z_a, z_b),
                y0,
                method=self.method,
                dense_output=True,
                events=choke_event,
                rtol=self.rtol,
                atol=self.atol,
                max_step=min(self.max_step, (z_b - z_a) / self.MIN_STEPS_PER_SEGMENT),
            )
            steps.append(sol.t)
            z_reached = float(sol.t[-1])
            is_last = z_b == breaks[-1]
            in_seg = (z_out_a >= z_a) & ((z_out_a < z_b) | (is_last & (z_out_a <= z_b)))
            reached = in_seg & (z_out_a <= z_reached)
            if np.any(reached):
                p[:, reached] = sol.sol(z_out_a[reached]) * p_in[:, None]
            if sol.status == 1 and sol.t_events[0].size:
                z_c = float(sol.t_events[0][0])
                _, M2 = self._rhs(z_c, sol.y_events[0][0], ctx, z_a, z_b)
                which = M_choke2 * (1.0 - 1e-9) <= M2
                choked[which] = True
                z_choke[which] = z_c
                break
            y0 = sol.y[:, -1]
        result = self._profiles(z_out_a, p, inlet, ctx, choked, z_choke)
        return dataclasses.replace(result, z_steps=np.unique(np.concatenate(steps)))

    # Dormand–Prince 5(4) tableau; the 5th-order solution is used (as in RK45).
    _DP_C = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0)
    _DP_A = (
        (),
        (1 / 5,),
        (3 / 40, 9 / 40),
        (44 / 45, -56 / 15, 32 / 9),
        (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
        (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    )
    _DP_B = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84)

    def solve_on_grid(
        self,
        inlet: ChannelInlet,
        heating: AxialHeating,
        grid: npt.ArrayLike,
        z_out: npt.ArrayLike | None = None,
    ) -> ChannelSolution:
        """Integrate with fixed Dormand–Prince steps on a given grid (e.g. an adaptive solve's
        ``z_steps``).

        With the step sequence fixed, the result is a smooth function of the inputs, so finite
        differences and Newton iterations on it are not disturbed by step-size changes. The grid
        is merged with the heating breakpoints. Outputs between grid nodes come from cubic Hermite
        interpolation of p and dp/dz (error O(h⁴), like the integration); outputs at grid nodes,
        including the channel exit, are the integrated values themselves.
        """
        ctx = self._context(inlet, heating)
        z_out_a = heating.nodes if z_out is None else np.asarray(z_out, dtype=np.float64)
        if (early := self._choked_at_entrance(inlet, heating, z_out_a, ctx)) is not None:
            return early
        z0, z1 = float(heating.z[0]), float(heating.z[-1])
        nodes = np.unique(np.concatenate([np.asarray(grid, dtype=np.float64), heating.breakpoints]))
        nodes = nodes[(nodes >= z0) & (nodes <= z1)]
        n_ch = inlet.p.size
        M_choke2 = self.mach_choke**2
        y_nodes = np.full((n_ch, nodes.size), np.nan)
        slope_right = np.full((n_ch, nodes.size), np.nan)  # dy/dz at the start of each interval
        slope_left = np.full((n_ch, nodes.size), np.nan)  # dy/dz at the end of each interval
        y = np.ones(n_ch)
        y_nodes[:, 0] = y
        choked = np.zeros(n_ch, dtype=bool)
        z_choke = np.full(n_ch, np.nan)
        # Where q' is continuous, the end-of-step derivative is the next first stage (FSAL).
        q_steps_at = np.isin(nodes, heating.breakpoints)
        f0, M2_0 = self._rhs(nodes[0], y, ctx, nodes[0], nodes[1])
        for i in range(nodes.size - 1):
            z_a, z_b = float(nodes[i]), float(nodes[i + 1])
            h = z_b - z_a
            if i > 0 and q_steps_at[i]:  # evaluate from the right-hand side of a breakpoint
                f0, M2_0 = self._rhs(z_a, y, ctx, z_a, z_b)
            k = [f0]
            M2_max = M2_0.copy()
            for c, a in zip(self._DP_C[1:], self._DP_A[1:], strict=True):
                y_stage = y + h * sum(a_j * k_j for a_j, k_j in zip(a, k, strict=True))
                f, M2 = self._rhs(z_a + c * h, y_stage, ctx, z_a, z_b)
                k.append(f)
                M2_max = np.maximum(M2_max, np.where(np.isfinite(M2), M2, np.inf))
            y_new = y + h * sum(b * k_j for b, k_j in zip(self._DP_B, k, strict=True))
            f_end, M2_end = self._rhs(z_b, y_new, ctx, z_a, z_b)
            over = (M2_max >= M_choke2) | ~np.isfinite(M2_end) | (M2_end >= M_choke2)
            if np.any(over):
                # Choked inside this step: locate it by linear interpolation of M² from z_a.
                M2_b = np.where(np.isfinite(M2_end), np.maximum(M2_end, M2_max), np.inf)
                frac = np.clip((M_choke2 - M2_0) / np.maximum(M2_b - M2_0, 1e-300), 0.0, 1.0)
                choked[over] = True
                z_choke[over] = z_a + frac[over] * h
                break
            slope_right[:, i] = f0
            slope_left[:, i + 1] = f_end
            y = y_new
            y_nodes[:, i + 1] = y
            f0, M2_0 = f_end, M2_end
        p = self._hermite(nodes, y_nodes, slope_right, slope_left, z_out_a) * inlet.p[:, None]
        result = self._profiles(z_out_a, p, inlet, ctx, choked, z_choke)
        return dataclasses.replace(result, z_steps=nodes)

    @staticmethod
    def _hermite(
        nodes: FloatArray, y: FloatArray, f_right: FloatArray, f_left: FloatArray, z: FloatArray
    ) -> FloatArray:
        """Cubic Hermite interpolation of y (n_ch, n_nodes) at z, from the values and the
        one-sided slopes of each interval. NaN beyond the last integrated node."""
        j = np.clip(np.searchsorted(nodes, z, side="right") - 1, 0, nodes.size - 2)
        h = nodes[j + 1] - nodes[j]
        t = (z - nodes[j]) / h
        h00 = (1 + 2 * t) * (1 - t) ** 2
        h10 = t * (1 - t) ** 2
        h01 = t**2 * (3 - 2 * t)
        h11 = t**2 * (t - 1)
        out = (
            h00 * y[:, j] + h10 * h * f_right[:, j] + h01 * y[:, j + 1] + h11 * h * f_left[:, j + 1]
        )
        # exactly at a node: the integrated value (avoids 0 × NaN from an unreached interval)
        at_node = t == 0.0
        out[:, at_node] = y[:, j[at_node]]
        return np.asarray(out, dtype=np.float64)

    def _profiles(
        self,
        z: FloatArray,
        p: FloatArray,
        inlet: ChannelInlet,
        ctx: dict[str, Any],
        choked: BoolArray,
        z_choke: FloatArray,
    ) -> ChannelSolution:
        """Evaluate all derived quantities at the output nodes."""
        valid = np.isfinite(p)
        p_safe = np.where(valid, p, inlet.p[:, None])
        ctx = dict(ctx, T_guess=inlet.T.astype(np.float64))
        loc = self._local(z, p_safe, ctx)
        T0, p0 = self.flow.stagnation(loc["T"], p_safe, loc["V"])
        nu_kin = loc["mu"] / loc["rho"]
        dV_dz = loc["V"] * loc["dlnV"]
        K_v = nu_kin / loc["V"] ** 2 * dV_dz
        cp_in = self.gas.cp(inlet.T)[:, None]
        q_plus = loc["q_wall"] / (inlet.G[:, None] * cp_in * inlet.T[:, None])

        def mask(a: FloatArray) -> FloatArray:
            return np.where(valid, a, np.nan)

        return ChannelSolution(
            z=z,
            p=mask(p_safe),
            p0=mask(p0),
            T=mask(loc["T"]),
            T0=mask(T0),
            T_wall=mask(loc["T_wall"]),
            V=mask(loc["V"]),
            M=mask(np.sqrt(loc["M2"])),
            rho=mask(loc["rho"]),
            h0=mask(loc["h0"]),
            Re=mask(loc["Re"]),
            Pr=mask(loc["Pr"]),
            Nu=mask(loc["Nu"]),
            h_conv=mask(loc["h_conv"]),
            f_darcy=mask(loc["f_darcy"]),
            q_lin=mask(loc["q_lin"]),
            q_wall=mask(loc["q_wall"]),
            K_v=mask(K_v),
            q_plus=mask(q_plus),
            choked=choked,
            z_choke=z_choke,
            n_rhs_evaluations=int(ctx["n_rhs"]),
        )
