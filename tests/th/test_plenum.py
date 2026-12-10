"""Inlet contraction/orifice losses and exit (Borda–Carnot) recovery."""

from __future__ import annotations

import numpy as np
import pytest

from reactorcore.gas import air
from reactorcore.th.gas_dynamics import CompressibleFlow
from reactorcore.th.plenum import PlenumLosses

FLOW = CompressibleFlow(air())
T0, P0, G = np.array([600.0]), np.array([1e6]), np.array([300.0])


def test_lossless_entrance_is_isentropic() -> None:
    losses = PlenumLosses(FLOW, sigma=1.0)  # no contraction
    s = losses.entrance_state(T0, P0, G, K_extra=np.zeros(1))
    _, p0 = FLOW.stagnation(s.T, s.p, s.V)
    assert float(p0[0]) == pytest.approx(1e6, rel=1e-10)


def test_entrance_loss_equals_K_times_dynamic_pressure() -> None:
    losses = PlenumLosses(FLOW, sigma=0.4)
    K_orifice = np.array([1.5])
    s = losses.entrance_state(T0, P0, G, K_extra=K_orifice)
    _, p0 = FLOW.stagnation(s.T, s.p, s.V)
    rho = s.p / (FLOW.gas.R * s.T)
    K = 0.42 * (1 - 0.4) + 1.5
    assert float(P0[0] - p0[0]) == pytest.approx(float(K * 0.5 * rho[0] * s.V[0] ** 2), rel=1e-9)
    assert float(G[0]) == pytest.approx(float(rho[0] * s.V[0]), rel=1e-10)


@pytest.mark.parametrize(("sigma", "recovery"), [(1.0, 0.0), (0.5, 0.25), (0.3, 0.21)])
def test_borda_carnot_exit_recovery(sigma: float, recovery: float) -> None:
    losses = PlenumLosses(FLOW, sigma=sigma)
    p_pl = losses.plenum_pressure(np.array([9e5]), np.array([5.0]), np.array([60.0]))
    assert float(p_pl[0]) == pytest.approx(9e5 + recovery * 5.0 * 60.0**2, rel=1e-12)
