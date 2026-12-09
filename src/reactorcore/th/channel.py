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

import itertools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.integrate import cumulative_trapezoid, solve_ivp

from reactorcore.gas.base import GasModel
from reactorcore.th.correlations import FrictionModel, GnielinskiHeatTransfer
from reactorcore.th.gas_dynamics import CompressibleFlow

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

    Parameters
    ----------
    z : ndarray, shape (n_z,)
        Node positions along the channel [m], increasing, from the channel entrance.
    q_lin : ndarray, shape (n_channels, n_z)
        Linear power per channel at the nodes [W/m].
    """

    def __init__(self, z: npt.ArrayLike, q_lin: npt.ArrayLike) -> None:
        self.z = np.asarray(z, dtype=np.float64)
        self.q = np.atleast_2d(np.asarray(q_lin, dtype=np.float64))
        if self.q.shape[1] != self.z.size or np.any(np.diff(self.z) <= 0):
            raise ValueError("AxialHeating: q_lin must be (n_channels, n_z) on increasing z")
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
        inner = self.z[np.concatenate([starts, ends])]
        return np.unique(np.concatenate([[self.z[0]], inner, [self.z[-1]]]))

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
        k, s, _ = self._locate(np.asarray(z, dtype=np.float64))
        return np.asarray(self.q[:, k] + s * (self.q[:, k + 1] - self.q[:, k]), dtype=np.float64)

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
        self.rtol, self.atol = rtol, atol
        self.mach_choke = mach_choke
        self.method = method
        self.max_step = max_step

    # --- local algebra --------------------------------------------------------------------
    def _static_T(
        self, h0: FloatArray, p: FloatArray, G: FloatArray, T_guess: FloatArray
    ) -> FloatArray:
        """Solve h(T) + ½(G R T/p)² = h0 for T on the subsonic branch (Newton from T_guess)."""
        R = self.gas.R
        c = (G * R / p) ** 2
        T = T_guess
        for _ in range(30):
            f = self.gas.h(T) + 0.5 * c * T**2 - h0
            dT = f / (self.gas.cp(T) + c * T)
            T = T - dT
            if np.all(np.abs(dT) <= 1e-13 * T + 1e-12):
                break
        return np.asarray(T, dtype=np.float64)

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
        T = self._static_T(
            h0,
            p,
            G,
            ctx["T_guess"]
            if np.ndim(p) == 1
            else np.broadcast_to(ctx["T_guess"][:, None], p.shape),
        )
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
    def solve(
        self, inlet: ChannelInlet, heating: AxialHeating, z_out: npt.ArrayLike | None = None
    ) -> ChannelSolution:
        """Integrate every channel from the entrance to the end of ``heating.z``.

        Parameters
        ----------
        inlet : ChannelInlet
            Static entrance state for each channel.
        heating : AxialHeating
            Heat input per channel. Its node range defines the channel length.
        z_out : array_like, optional
            Output positions. Default: the heating nodes.
        """
        if heating.n_channels != inlet.G.size:
            raise ValueError("heating and inlet have different channel counts")
        z_out_a = heating.z if z_out is None else np.asarray(z_out, dtype=np.float64)
        p_in = inlet.p.astype(np.float64)
        V_in = inlet.G * self.gas.R * inlet.T / inlet.p
        ctx: dict[str, Any] = {
            "heating": heating,
            "inlet": inlet,
            "T_guess": inlet.T.astype(np.float64),
            "h0_in": self.gas.h(inlet.T) + 0.5 * V_in**2,
            "n_rhs": 0,
        }
        M_choke2 = self.mach_choke**2

        def rhs(z: float, y: FloatArray) -> FloatArray:
            ctx["n_rhs"] += 1
            loc = self._local(z, y * p_in, ctx)
            return np.asarray(y * loc["dlnp"], dtype=np.float64)

        def choke_event(z: float, y: FloatArray) -> float:
            loc = self._local(z, y * p_in, ctx)
            return float(np.max(loc["M2"]) - M_choke2)

        choke_event.terminal = True  # type: ignore[attr-defined]
        choke_event.direction = 1  # type: ignore[attr-defined]

        n_ch, n_z = p_in.size, z_out_a.size
        p = np.full((n_ch, n_z), np.nan)
        choked = np.zeros(n_ch, dtype=bool)
        z_choke = np.full(n_ch, np.nan)
        y0 = np.ones_like(p_in)
        breaks = heating.breakpoints
        for z_a, z_b in itertools.pairwise(breaks):
            is_last = z_b == breaks[-1]
            in_seg = (z_out_a >= z_a) & ((z_out_a < z_b) | (is_last & (z_out_a <= z_b)))
            # Always evaluate at the segment end too, to hand the state to the next segment.
            t_eval = np.unique(np.concatenate([z_out_a[in_seg], [z_b]]))
            sol = solve_ivp(
                rhs,
                (float(z_a), float(z_b)),
                y0,
                method=self.method,
                t_eval=t_eval,
                events=choke_event,
                rtol=self.rtol,
                atol=self.atol,
                max_step=min(self.max_step, (z_b - z_a) / self.MIN_STEPS_PER_SEGMENT),
            )
            reached = np.isin(z_out_a, sol.t) & in_seg
            p[:, reached] = sol.y[:, np.isin(sol.t, z_out_a[reached])] * p_in[:, None]
            if sol.status == 1 and sol.t_events[0].size:
                z_c = float(sol.t_events[0][0])
                loc_c = self._local(z_c, sol.y_events[0][0] * p_in, ctx)
                which = loc_c["M2"] >= M_choke2 * (1.0 - 1e-9)
                choked[which] = True
                z_choke[which] = z_c
                break
            y0 = sol.y[:, -1]
        return self._profiles(z_out_a, p, inlet, ctx, choked, z_choke)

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
