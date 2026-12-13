"""Compiled (Numba) local algebra of the channel ODE, for the default model set.

:class:`~reactorcore.th.channel.ChannelFlowSolver` evaluates, at every right-hand-side call, the
static temperature, gas properties, wall temperature, friction and the derivatives of ln V and
ln p for each channel. In numpy that is dozens of small array operations per call, and Python
overhead dominates. The kernel below does the same arithmetic in one compiled loop over channels.

It covers exactly these models, read from their parameters (anything else, including subclasses,
uses the numpy path):

* gas: :class:`~reactorcore.gas.ThermallyPerfectMixture` with
  :class:`~reactorcore.gas.transport.LogPolynomialFit` viscosity and conductivity;
* friction: :class:`SmoothTubeFriction`, :class:`ColebrookFriction`, :class:`NoFriction`,
  :class:`ConstantFriction`;
* heat transfer: :class:`GnielinskiHeatTransfer`.

The formulas mirror the numpy classes line by line; ``tests/th/test_kernels.py`` checks that the
two agree to 1e-11. Change both together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

try:
    from numba import njit

    HAVE_NUMBA = True
except ImportError:  # e.g. the openmc conda environment of the tools: fall back to numpy
    HAVE_NUMBA = False

    def njit(*args: Any, **kwargs: Any) -> Any:  # type: ignore[no-redef]
        """Stand-in decorator: the kernel is not built without numba (build() returns None)."""
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


from reactorcore.gas.air import ThermallyPerfectMixture
from reactorcore.gas.transport import LogPolynomialFit
from reactorcore.th.correlations import (
    NU_LAMINAR_UNIFORM_FLUX,
    RE_LAMINAR,
    RE_TURBULENT,
    ColebrookFriction,
    ConstantFriction,
    GnielinskiHeatTransfer,
    NoFriction,
    SmoothTubeFriction,
)

__all__ = ["ChannelKernel", "KernelParams"]

FloatArray = npt.NDArray[np.float64]

FRICTION_SMOOTH, FRICTION_COLEBROOK, FRICTION_NONE, FRICTION_CONSTANT = 0, 1, 2, 3

# Rows of the kernel's output array, in order.
OUTPUTS = (
    "T", "rho", "V", "M2", "Re", "Pr", "Nu", "h_conv", "f_darcy", "q_wall", "T_wall",
    "dlnV", "dlnp", "mu", "cp",
)  # fmt: skip


@dataclass(frozen=True)
class KernelParams:
    """Every model constant the kernel needs, as plain numbers and arrays."""

    R: float
    nasa_low: FloatArray
    nasa_high: FloatArray
    T_mid: float
    mu_fit: FloatArray  # see _log_fit_params
    k_fit: FloatArray
    friction_kind: int
    friction_value: float  # ε/D (Colebrook) or the constant Darcy factor
    smooth_friction: bool
    smooth_heat: bool
    wall_iterations: int


def _log_fit_params(fit: LogPolynomialFit) -> FloatArray:
    """[x_lo, x_hi, ln q(x_lo), slope(x_lo), ln q(x_hi), slope(x_hi), c_0, c_1, ...]."""
    c = np.asarray(fit.coefficients, dtype=np.float64)
    dc = np.polynomial.polynomial.polyder(c)
    x_lo, x_hi = math.log(fit.T_min), math.log(fit.T_max)
    P = np.polynomial.polynomial.polyval
    head = [x_lo, x_hi, P(x_lo, c), P(x_lo, dc), P(x_hi, c), P(x_hi, dc)]
    return np.concatenate([np.asarray(head, dtype=np.float64), c])


# --- scalar building blocks (compiled) ---------------------------------------------------------
@njit(cache=True, fastmath=False)
def _log_fit(T: float, p: FloatArray) -> float:
    x = math.log(T)
    x_lo, x_hi = p[0], p[1]
    if x < x_lo:
        return math.exp(p[2] + p[3] * (x - x_lo))
    if x > x_hi:
        return math.exp(p[4] + p[5] * (x - x_hi))
    c = p[6:]
    y = 0.0
    for i in range(c.size - 1, -1, -1):  # Horner, highest power first
        y = y * x + c[i]
    return math.exp(y)


@njit(cache=True)
def _cp_R(T: float, a: FloatArray) -> float:
    return float(a[0] + T * (a[1] + T * (a[2] + T * (a[3] + T * a[4]))))


@njit(cache=True)
def _h_RT(T: float, a: FloatArray) -> float:
    return float(a[0] + T * (a[1] / 2 + T * (a[2] / 3 + T * (a[3] / 4 + T * a[4] / 5))) + a[5] / T)


@njit(cache=True)
def _blend(Re: float, smooth: bool) -> float:
    s = min(max((Re - RE_LAMINAR) / (RE_TURBULENT - RE_LAMINAR), 0.0), 1.0)
    if smooth:
        s = s * s * (3.0 - 2.0 * s)
    return s


@njit(cache=True)
def _filonenko(Re: float) -> float:
    return (0.790 * math.log(Re) - 1.64) ** -2


@njit(cache=True)
def _colebrook(Re: float, eps: float) -> float:
    x = 1.0 / math.sqrt(_filonenko(Re))
    for _ in range(50):
        x_new = -2.0 * math.log10(eps / 3.7 + 2.51 * x / Re)
        done = abs(x_new - x) <= 1e-13 * abs(x)
        x = x_new
        if done:
            break
    return 1.0 / x**2


@njit(cache=True)
def _f_darcy(
    Re: float, T_bulk: float, T_wall: float, kind: int, value: float, smooth: bool
) -> float:
    if kind == FRICTION_NONE:
        return 0.0
    if kind == FRICTION_CONSTANT:
        return value
    Re = max(Re, 1.0)
    if kind == FRICTION_COLEBROOK:
        f_turb = _colebrook(max(Re, RE_TURBULENT), value)
        f_edge = _colebrook(RE_TURBULENT, value)
    else:
        f_turb = _filonenko(max(Re, RE_TURBULENT))
        f_edge = _filonenko(RE_TURBULENT)
    if Re <= RE_LAMINAR:
        f = 64.0 / Re
    elif Re >= RE_TURBULENT:
        f = f_turb
    else:
        w = _blend(Re, smooth)
        f = (1 - w) * 64.0 / min(Re, RE_LAMINAR) + w * f_edge
    return float(f * (T_wall / T_bulk) ** -0.1)


@njit(cache=True)
def _gnielinski_turbulent(Re: float, Pr: float) -> float:
    f8 = _filonenko(Re) / 8.0
    return float(f8 * (Re - 1000.0) * Pr / (1.0 + 12.7 * math.sqrt(f8) * (Pr ** (2.0 / 3.0) - 1.0)))


@njit(cache=True)
def _nusselt(Re: float, Pr: float, smooth: bool) -> float:
    Re = max(Re, 1.0)
    if Re <= RE_LAMINAR:
        return NU_LAMINAR_UNIFORM_FLUX
    if Re >= RE_TURBULENT:
        return _gnielinski_turbulent(Re, Pr)
    w = _blend(Re, smooth)
    return (1 - w) * NU_LAMINAR_UNIFORM_FLUX + w * _gnielinski_turbulent(RE_TURBULENT, Pr)


# --- the kernel -------------------------------------------------------------------------------
@njit(cache=True)
def _local_kernel(
    h0: FloatArray,
    p: FloatArray,
    G: FloatArray,
    d: FloatArray,
    q_lin: FloatArray,
    T_guess: FloatArray,
    R: float,
    low: FloatArray,
    high: FloatArray,
    T_mid: float,
    mu_fit: FloatArray,
    k_fit: FloatArray,
    friction_kind: int,
    friction_value: float,
    smooth_friction: bool,
    smooth_heat: bool,
    wall_iterations: int,
    out: FloatArray,
) -> None:
    for i in range(h0.size):
        # static temperature: h(T) + ½ (G R T / p)² = h0, Newton
        c = (G[i] * R / p[i]) ** 2
        T = T_guess[i]
        for _ in range(30):
            a = high if T_mid <= T else low
            f = R * T * _h_RT(T, a) + 0.5 * c * T * T - h0[i]
            dT = f / (R * _cp_R(T, a) + c * T)
            T = T - dT
            if abs(dT) <= 1e-13 * T + 1e-12:
                break
        a = high if T_mid <= T else low
        rho = p[i] / (R * T)
        V = G[i] / rho
        cp = R * _cp_R(T, a)
        gamma = cp / (cp - R)
        M2 = V * V / (gamma * R * T)
        mu = _log_fit(T, mu_fit)
        k_gas = _log_fit(T, k_fit)
        Re = G[i] * d[i] / mu
        Pr = mu * cp / k_gas
        q_wall = q_lin[i] / (math.pi * d[i])
        T0_approx = T + 0.5 * V * V / cp
        T_drive = T + Pr ** (1.0 / 3.0) * (T0_approx - T)
        # wall temperature with the heated-gas Nusselt correction, fixed point
        nu_iso = _nusselt(Re, Pr, smooth_heat)
        T_w = T_drive
        nu = nu_iso
        for _ in range(wall_iterations):
            nu = nu_iso * (T_drive / T_w) ** 0.45
            T_w = T_drive + q_wall * d[i] / (nu * k_gas)
        h_conv = nu * k_gas / d[i]
        f_d = _f_darcy(Re, T_drive, T_w, friction_kind, friction_value, smooth_friction)
        mdot = G[i] * math.pi * d[i] ** 2 / 4.0
        heat_term = q_lin[i] / mdot / (cp * T)
        fric_term = f_d / d[i]
        dlnV = (heat_term + 0.5 * gamma * M2 * fric_term) / (1.0 - M2)
        dlnT = heat_term - (gamma - 1.0) * M2 * dlnV
        values = (T, rho, V, M2, Re, Pr, nu, h_conv, f_d, q_wall, T_w, dlnV, dlnT - dlnV, mu, cp)
        for j in range(len(values)):
            out[j, i] = values[j]


class ChannelKernel:
    """The compiled local algebra for one set of gas, friction and heat-transfer models.

    Build it with :meth:`build`, which returns None for models the kernel does not cover.
    """

    def __init__(self, params: KernelParams) -> None:
        self.params = params

    @classmethod
    def build(
        cls,
        gas: Any,
        friction: Any,
        heat_transfer: Any,
        wall_iterations: int,
    ) -> ChannelKernel | None:
        """The kernel for these models, or None if numba is missing or a model is not covered."""
        if not HAVE_NUMBA:
            return None
        if type(gas) is not ThermallyPerfectMixture:
            return None
        if type(gas.mu_law) is not LogPolynomialFit or type(gas.k_law) is not LogPolynomialFit:
            return None
        if type(heat_transfer) is not GnielinskiHeatTransfer:
            return None
        smooth_friction = False
        value = 0.0
        if type(friction) is SmoothTubeFriction:
            kind, smooth_friction = FRICTION_SMOOTH, friction.blend.smooth
        elif type(friction) is ColebrookFriction:
            kind, smooth_friction = FRICTION_COLEBROOK, friction.blend.smooth
            value = float(friction.relative_roughness)
        elif type(friction) is NoFriction:
            kind = FRICTION_NONE
        elif type(friction) is ConstantFriction:
            kind, value = FRICTION_CONSTANT, float(friction.value)
        else:
            return None
        poly = gas._poly
        params = KernelParams(
            R=float(gas.R),
            nasa_low=np.ascontiguousarray(poly.low),
            nasa_high=np.ascontiguousarray(poly.high),
            T_mid=float(poly.T_mid),
            mu_fit=_log_fit_params(gas.mu_law),
            k_fit=_log_fit_params(gas.k_law),
            friction_kind=kind,
            friction_value=value,
            smooth_friction=bool(smooth_friction),
            smooth_heat=bool(heat_transfer.blend.smooth),
            wall_iterations=int(wall_iterations),
        )
        return cls(params)

    def local(
        self,
        h0: FloatArray,
        p: FloatArray,
        G: FloatArray,
        d: FloatArray,
        q_lin: FloatArray,
        T_guess: FloatArray,
    ) -> dict[str, FloatArray]:
        """Local quantities (the keys of ``OUTPUTS``); the inputs broadcast to one shape."""
        arrays = np.broadcast_arrays(h0, p, G, d, q_lin, T_guess)
        shape = arrays[0].shape
        h0_f, p_f, G_f, d_f, q_f, T_f = (
            np.ascontiguousarray(a, dtype=np.float64).ravel() for a in arrays
        )
        out = np.empty((len(OUTPUTS), h0_f.size))
        k = self.params
        _local_kernel(
            h0_f,
            p_f,
            G_f,
            d_f,
            q_f,
            T_f,
            k.R,
            k.nasa_low,
            k.nasa_high,
            k.T_mid,
            k.mu_fit,
            k.k_fit,
            k.friction_kind,
            k.friction_value,
            k.smooth_friction,
            k.smooth_heat,
            k.wall_iterations,
            out,
        )
        return {name: out[j].reshape(shape) for j, name in enumerate(OUTPUTS)}
