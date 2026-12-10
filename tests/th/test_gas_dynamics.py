"""Real-gas stagnation/static conversions and mixed-out averaging."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from reactorcore.gas import CaloricallyPerfectGas, air
from reactorcore.th.gas_dynamics import CompressibleFlow, FlowState

PERFECT = CaloricallyPerfectGas(1.4, 287.0)


def _isentropic(M: float, g: float = 1.4) -> tuple[float, float]:
    t = 1 + (g - 1) / 2 * M**2
    return t, t ** (g / (g - 1))


def test_stagnation_matches_perfect_gas_relations() -> None:
    flow = CompressibleFlow(PERFECT)
    T, p, M = 500.0, 2e5, 0.6
    V = M * np.sqrt(1.4 * 287.0 * T)
    T0, p0 = flow.stagnation(np.array([T]), np.array([p]), np.array([V]))
    t, pr = _isentropic(M)
    assert float(T0[0]) == pytest.approx(T * t, rel=1e-10)
    assert float(p0[0]) == pytest.approx(p * pr, rel=1e-10)


@pytest.mark.parametrize("M", [0.05, 0.3, 0.8])
def test_static_state_from_mass_flux_perfect_gas(M: float) -> None:
    flow = CompressibleFlow(PERFECT)
    T0, p0, g, R = 600.0, 1e6, 1.4, 287.0
    G = p0 * np.sqrt(g / (R * T0)) * M * (1 + (g - 1) / 2 * M**2) ** (-(g + 1) / (2 * (g - 1)))
    st = flow.static_from_mass_flux(np.array([T0]), np.array([p0]), np.array([G]))
    assert float(st.M[0]) == pytest.approx(M, rel=1e-8)
    assert not st.choked[0]


def test_mass_flux_beyond_choking_is_flagged_not_raised() -> None:
    flow = CompressibleFlow(PERFECT)
    T0, p0 = 600.0, 1e6
    G_star = p0 * np.sqrt(1.4 / (287.0 * T0)) * (1.2) ** (-3.0)
    st = flow.static_from_mass_flux(
        np.array([T0, T0]), np.array([p0, p0]), np.array([0.5 * G_star, 1.1 * G_star])
    )
    assert not st.choked[0] and st.choked[1]
    assert float(st.M[1]) == pytest.approx(1.0, abs=1e-6)


def test_real_gas_round_trip() -> None:
    flow = CompressibleFlow(air())
    T, p, V = np.array([800.0, 1500.0]), np.array([9e5, 8e5]), np.array([100.0, 250.0])
    T0, p0 = flow.stagnation(T, p, V)
    st = flow.static_from_mass_flux(T0, p0, p / (air().R * T) * V)
    np.testing.assert_allclose(st.T, T, rtol=1e-9)
    np.testing.assert_allclose(st.p, p, rtol=1e-9)
    np.testing.assert_allclose(st.V, V, rtol=1e-8)


def _state(gas: Any, T: Any, p: Any, V: Any, A: Any) -> FlowState:
    rho = p / (gas.R * T)
    return FlowState(
        T=np.atleast_1d(T),
        p=np.atleast_1d(p),
        V=np.atleast_1d(V),
        mdot=np.atleast_1d(rho * V * A),
        area=np.atleast_1d(A),
    )


def test_mixed_out_of_identical_streams_is_unchanged() -> None:
    gas = air()
    flow = CompressibleFlow(gas)
    s = _state(
        gas,
        np.array([900.0, 900.0]),
        np.array([8e5, 8e5]),
        np.array([80.0, 80.0]),
        np.array([0.01, 0.03]),
    )
    mix = flow.mixed_out(s)
    assert pytest.approx(900.0, rel=1e-9) == mix.T
    assert mix.p == pytest.approx(8e5, rel=1e-9)
    assert pytest.approx(80.0, rel=1e-8) == mix.V


def test_mixed_out_conserves_mass_momentum_energy() -> None:
    gas = air()
    flow = CompressibleFlow(gas)
    s = _state(
        gas,
        np.array([800.0, 1400.0]),
        np.array([8e5, 8e5]),
        np.array([60.0, 140.0]),
        np.array([0.02, 0.02]),
    )
    mix = flow.mixed_out(s)
    A = 0.04
    assert mix.mdot == pytest.approx(float(s.mdot.sum()), rel=1e-12)
    rho = mix.p / (gas.R * mix.T)
    assert rho * mix.V * A == pytest.approx(mix.mdot, rel=1e-9)
    F = float(np.sum(s.p * s.area + s.mdot * s.V))
    assert mix.p * A + mix.mdot * mix.V == pytest.approx(F, rel=1e-9)
    H = float(np.sum(s.mdot * (gas.h(s.T) + s.V**2 / 2)))
    assert mix.mdot * (float(gas.h(mix.T)) + mix.V**2 / 2) == pytest.approx(H, rel=1e-10)
    # mixing is irreversible: mixed-out p0 below the mass-averaged p0
    _, p0_i = flow.stagnation(s.T, s.p, s.V)
    assert mix.p0 < float(np.sum(s.mdot * p0_i) / s.mdot.sum())


def test_static_temperature_from_total_enthalpy_pressure_and_mass_flux() -> None:
    gas = air()
    flow = CompressibleFlow(gas)
    T, p, G = np.array([700.0, 900.0]), np.array([9e5, 8e5]), np.array([250.0, 400.0])
    V = G * gas.R * T / p
    h0 = gas.h(T) + 0.5 * V**2
    np.testing.assert_allclose(
        flow.static_T_from_h0(h0, p, G, T_guess=np.full(2, 500.0)), T, rtol=1e-12
    )


def test_sonic_temperature_and_warm_start_give_the_same_state() -> None:
    flow = CompressibleFlow(air())
    T0, p0, G = np.full(3, 600.0), np.full(3, 1e6), np.array([300.0, 360.0, 420.0])
    cold = flow.static_from_mass_flux(T0, p0, G)
    T_star = flow.sonic_temperature(T0)
    warm = flow.static_from_mass_flux(T0, p0, G, T_star=T_star, T_guess=cold.T + 0.5)
    # both converge to xtol = 1e-12 in T; p moves by about c_p/R times that
    np.testing.assert_allclose(warm.T, cold.T, rtol=1e-11)
    np.testing.assert_allclose(warm.p, cold.p, rtol=1e-10)
    # T* is where the isentropic flow is sonic
    _, V = flow._isentropic_from(T0, p0, T_star)
    np.testing.assert_allclose(flow.mach(T_star, V), 1.0, rtol=1e-10)
