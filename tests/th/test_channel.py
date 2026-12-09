"""1D compressible channel flow with heating and friction: verification against analytic flows."""

from __future__ import annotations

import math

import numpy as np
import pytest

from reactorcore.gas import CaloricallyPerfectGas, air
from reactorcore.th.channel import AxialHeating, ChannelFlowSolver, ChannelInlet
from reactorcore.th.correlations import ConstantFriction, NoFriction, SmoothTubeFriction
from tests.th.analytic import (
    fanno_exit_mach,
    fanno_p0_ratio_to_star,
    isentropic_static,
    rayleigh_exit_mach,
    rayleigh_p0_ratio_to_star,
)

G_, R_ = 1.4, 287.0
PERFECT = CaloricallyPerfectGas(G_, R_)
CP = G_ * R_ / (G_ - 1)
D, L = 0.01, 1.0
AREA = math.pi * D**2 / 4


def _inlet(M: float, T0: float = 600.0, p0: float = 1e6, n: int = 1) -> ChannelInlet:
    T, p = isentropic_static(T0, p0, M)
    V = M * math.sqrt(G_ * R_ * T)
    G = p / (R_ * T) * V
    return ChannelInlet(T=np.full(n, T), p=np.full(n, p), G=np.full(n, G), d=np.full(n, D))


def _uniform_heating(total_W: np.ndarray, length: float = L, n_nodes: int = 51) -> AxialHeating:
    z = np.linspace(0.0, length, n_nodes)
    q = np.outer(total_W / length, np.ones(n_nodes))
    return AxialHeating(z, q)


def _exit_mach_p0(sol) -> tuple[np.ndarray, np.ndarray]:  # type: ignore[no-untyped-def]
    return sol.M[:, -1], sol.p0[:, -1] / sol.p0[:, 0]


@pytest.mark.parametrize("T0_ratio", [1.5, 3.0])
def test_rayleigh_flow_matches_analytic(T0_ratio: float) -> None:
    inlet = _inlet(0.2)
    mdot = float(inlet.G[0]) * AREA
    heat = _uniform_heating(np.array([mdot * CP * 600.0 * (T0_ratio - 1)]))
    sol = ChannelFlowSolver(PERFECT, NoFriction(), rtol=1e-10, atol=1e-6).solve(inlet, heat)
    M_out, p0_ratio = _exit_mach_p0(sol)
    M_exact = rayleigh_exit_mach(0.2, T0_ratio)
    assert float(M_out[0]) == pytest.approx(M_exact, rel=1e-4)
    expected = rayleigh_p0_ratio_to_star(M_exact) / rayleigh_p0_ratio_to_star(0.2)
    assert float(p0_ratio[0]) == pytest.approx(expected, rel=1e-4)
    assert float(sol.T0[0, -1] / sol.T0[0, 0]) == pytest.approx(T0_ratio, rel=1e-10)


def test_fanno_flow_matches_analytic() -> None:
    inlet = _inlet(0.3)
    f_D = 0.02
    heat = _uniform_heating(np.zeros(1))
    sol = ChannelFlowSolver(PERFECT, ConstantFriction(f_D), rtol=1e-10, atol=1e-6).solve(
        inlet, heat
    )
    M_out, p0_ratio = _exit_mach_p0(sol)
    M_exact = fanno_exit_mach(0.3, f_D * L / D)
    assert float(M_out[0]) == pytest.approx(M_exact, rel=1e-4)
    assert float(p0_ratio[0]) == pytest.approx(
        fanno_p0_ratio_to_star(M_exact) / fanno_p0_ratio_to_star(0.3), rel=1e-4
    )


@pytest.mark.parametrize(("T0_ratio", "choked"), [(5.70, False), (5.82, True)])
def test_thermal_choking_at_analytic_limit(T0_ratio: float, choked: bool) -> None:
    """γ = 1.4, M_in = 0.2: the maximum T0 ratio before thermal choking is 5.76."""
    inlet = _inlet(0.2)
    mdot = float(inlet.G[0]) * AREA
    heat = _uniform_heating(np.array([mdot * CP * 600.0 * (T0_ratio - 1)]))
    sol = ChannelFlowSolver(PERFECT, NoFriction(), rtol=1e-10, atol=1e-6, mach_choke=0.999).solve(
        inlet, heat
    )
    assert bool(sol.choked[0]) is choked
    if choked:
        assert 0.0 < float(sol.z_choke[0]) < L
        assert np.isnan(sol.M[0, -1])  # no data downstream of the choke point


def test_darcy_fanning_convention_low_mach_matches_darcy_weisbach() -> None:
    """At M ≈ 0.03 the pressure drop must be f_D (L/d) ρV²/2. A factor-4 slip would fail this."""
    inlet = _inlet(0.03)
    f_D = 0.02
    sol = ChannelFlowSolver(PERFECT, ConstantFriction(f_D), rtol=1e-10).solve(
        inlet, _uniform_heating(np.zeros(1))
    )
    rho = float(inlet.p[0] / (R_ * inlet.T[0]))
    V = float(inlet.G[0]) / rho
    dp_expected = f_D * L / D * 0.5 * rho * V**2
    assert float(sol.p[0, 0] - sol.p[0, -1]) == pytest.approx(dp_expected, rel=5e-3)


def _real_case(rtol: float):  # type: ignore[no-untyped-def]
    gas = air()
    flow_T, flow_p, G = np.array([600.0, 650.0]), np.array([9.8e5, 9.8e5]), np.array([350.0, 300.0])
    inlet = ChannelInlet(T=flow_T, p=flow_p, G=G, d=np.full(2, 0.003))
    z = np.linspace(0.0, 0.66, 121)
    shape = np.where((z > 0.08) & (z < 0.58), np.cos(np.pi * (z - 0.33) / 0.7), 0.0)
    heat = AxialHeating(z, np.outer([2500.0, 2200.0], shape))
    return (
        gas,
        inlet,
        heat,
        ChannelFlowSolver(gas, SmoothTubeFriction(), rtol=rtol).solve(inlet, heat),
    )


def test_energy_closure_real_gas() -> None:
    gas, inlet, heat, sol = _real_case(1e-8)
    mdot = inlet.G * math.pi * 0.003**2 / 4
    dh0 = sol.h0[:, -1] - sol.h0[:, 0]
    np.testing.assert_allclose(mdot * dh0, heat.total_per_channel, rtol=1e-12)
    # and the static state really does carry that total enthalpy
    np.testing.assert_allclose(
        gas.h(sol.T[:, -1]) + 0.5 * sol.V[:, -1] ** 2, sol.h0[:, -1], rtol=1e-10
    )


def test_result_independent_of_ode_tolerance() -> None:
    """Tightening from the default rtol (1e-8) to 1e-10 must not change the answer materially."""
    *_, default = _real_case(1e-8)
    *_, tight = _real_case(1e-10)
    np.testing.assert_allclose(default.p[:, -1], tight.p[:, -1], rtol=1e-6)
    np.testing.assert_allclose(default.T[:, -1], tight.T[:, -1], rtol=1e-8)


def test_heating_accelerates_and_costs_total_pressure() -> None:
    _, _, _, sol = _real_case(1e-8)
    assert np.all(sol.M[:, -1] > sol.M[:, 0])
    assert np.all(sol.p0[:, -1] < sol.p0[:, 0])
    assert np.all(sol.T_wall >= sol.T - 1e-9)
    assert not np.any(sol.choked)


def test_default_solution_matches_heavily_resolved_reference() -> None:
    """Guards against the adaptive integrator stepping over the ends of the heated length."""
    gas, inlet, heat, default = _real_case(1e-8)
    ref = ChannelFlowSolver(gas, SmoothTubeFriction(), rtol=1e-12, atol=1e-12, max_step=1e-3).solve(
        inlet, heat
    )
    np.testing.assert_allclose(default.p, ref.p, rtol=2e-6)
    np.testing.assert_allclose(default.T, ref.T, rtol=1e-7)
