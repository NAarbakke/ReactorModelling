"""Flow split between parallel channels sharing inlet and exit plenums."""

from __future__ import annotations

import numpy as np
import pytest

from reactorcore.th.flow_split import FlowSplitSolver

P0 = 1e6


def _quadratic_rings(c: np.ndarray, G_choke: float | np.ndarray = np.inf):  # type: ignore[no-untyped-def]
    """Plenum pressure p_i = p0 − c_i G_i², NaN ("choked") above G_choke."""

    def exit_pressure(G: np.ndarray) -> np.ndarray:
        p = P0 - c * G**2
        return np.where(G_choke < G, np.nan, p)

    return exit_pressure


def test_identical_rings_get_identical_flows() -> None:
    w = np.array([1.0, 1.0, 1.0])
    sol = FlowSplitSolver(w, mdot=600.0, p_scale=P0).solve(_quadratic_rings(np.full(3, 2.0)))
    assert sol.converged
    np.testing.assert_allclose(sol.G, 200.0, rtol=1e-12)


def test_higher_resistance_ring_gets_less_flow_and_pressures_match() -> None:
    w = np.array([2.0, 1.0, 1.0])
    c = np.array([1.0, 2.0, 4.0])
    sol = FlowSplitSolver(w, mdot=500.0, p_scale=P0).solve(_quadratic_rings(c))
    assert sol.converged
    assert sol.G[0] > sol.G[1] > sol.G[2]
    p = P0 - c * sol.G**2
    assert np.ptp(p) / P0 < 1e-10
    assert float(np.sum(w * sol.G)) == pytest.approx(500.0, rel=1e-13)
    # exact answer: G_i = sqrt(Δp / c_i)
    dp = (500.0 / np.sum(w / np.sqrt(c))) ** 2
    np.testing.assert_allclose(sol.G, np.sqrt(dp / c), rtol=1e-10)
    assert sol.p_plenum == pytest.approx(P0 - dp, rel=1e-12)


def test_zero_weight_channel_takes_the_common_pressure_without_entering_the_mass_balance() -> None:
    """The hot channel: it shares the plenum pressures, but is a single channel."""
    w = np.array([1.0, 1.0, 0.0])
    c = np.array([1.0, 1.0, 9.0])
    sol = FlowSplitSolver(w, mdot=200.0, p_scale=P0).solve(_quadratic_rings(c))
    # tol = 1e-10 on pressure; the hot channel's G is less sensitive, so 1e-8 here
    np.testing.assert_allclose(sol.G, [100.0, 100.0, 100.0 / 3.0], rtol=1e-8)


def test_choked_starting_point_is_reported_not_raised() -> None:
    sol = FlowSplitSolver(np.ones(2), mdot=600.0, p_scale=P0).solve(
        _quadratic_rings(np.ones(2), G_choke=250.0)
    )
    assert sol.choked and not sol.converged


def test_newton_steps_back_from_a_choked_trial_point() -> None:
    """A full Newton step would overshoot into choking in the low-resistance ring."""
    w = np.array([1.0, 1.0])
    c = np.array([1.0, 100.0])
    # From G0 = [199, 1] the first full step puts ring 1 at G ≈ 67, past its choke limit of 40
    # (the solution is G ≈ 18).
    rings = _quadratic_rings(c, G_choke=np.array([np.inf, 40.0]))
    sol = FlowSplitSolver(w, mdot=200.0, p_scale=P0).solve(rings, G0=np.array([199.0, 1.0]))
    assert sol.converged and not sol.choked
    assert sol.n_backtracks > 0
    assert sol.residual_history[-1] < 1e-10
