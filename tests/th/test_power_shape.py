"""Prescribed cosine × J0 power shape and its conservative mapping onto the TH rings."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad, trapezoid
from scipy.special import j0, jn_zeros

from reactorcore.geometry import RingPartition
from reactorcore.th.power_shape import PrescribedPowerShape

R, L = 0.245, 0.5
SHAPE = PrescribedPowerShape(R_channelled=R, L_active=L, delta_r=0.1, delta_z=0.1)
RINGS = RingPartition.equal_area(R, 6)
Z = np.linspace(0.0, L, 61)
CELL_AREA = 1.75e-5
J0_ZERO = float(jn_zeros(0, 1)[0])  # 2.4048..., the spec's '2.405'


def test_ring_powers_sum_exactly_to_P() -> None:
    m = SHAPE.map_to_rings(RINGS, CELL_AREA, Z, P_fuel=19.4e6)
    n_channels = RINGS.areas / CELL_AREA
    total = np.sum(n_channels * trapezoid(m.q_lin_rings, Z, axis=1))
    assert total == pytest.approx(19.4e6, rel=1e-13)


def test_ring_ratios_follow_analytic_J0_integrals() -> None:
    m = SHAPE.map_to_rings(RINGS, CELL_AREA, Z, P_fuel=1.0)
    a = J0_ZERO / (R + 0.1)
    exact = np.array(
        [
            quad(lambda r: j0(a * r) * r, r1, r2)[0] / (0.5 * (r2**2 - r1**2))
            for r1, r2 in zip(RINGS.r_edges[:-1], RINGS.r_edges[1:], strict=True)
        ]
    )
    ratio = m.q_lin_rings[:, 30] / m.q_lin_rings[0, 30]
    np.testing.assert_allclose(ratio, exact / exact[0], rtol=1e-10)


def test_hot_channel_is_the_peak_location() -> None:
    m = SHAPE.map_to_rings(RINGS, CELL_AREA, Z, P_fuel=1e6)
    assert m.r_hot == 0.0
    assert np.all(m.q_lin_hot >= m.q_lin_rings.max(axis=0) - 1e-12)
    # average linear power per channel × F_r F_z ≈ hot-channel peak
    n_ch = RINGS.areas.sum() / CELL_AREA
    q_avg = 1e6 / (n_ch * L)
    assert np.max(m.q_lin_hot) == pytest.approx(
        q_avg * SHAPE.peaking_radial * SHAPE.peaking_axial, rel=2e-3
    )


def test_peaking_factors() -> None:
    aR = J0_ZERO * R / (R + 0.1)
    from scipy.special import j1

    assert SHAPE.peaking_radial == pytest.approx(aR / (2 * j1(aR)), rel=1e-12)
    b = np.pi * L / (L + 0.2)
    assert SHAPE.peaking_axial == pytest.approx(b / (2 * np.sin(b / 2)), rel=1e-12)


def test_density_field_integrates_to_P() -> None:
    r = np.linspace(0, R, 801)
    z = np.linspace(0, L, 801)
    q3 = SHAPE.density(r, z, P_fuel=5e6)
    total = trapezoid(trapezoid(q3, z, axis=1) * 2 * np.pi * r, r)
    assert total == pytest.approx(5e6, rel=1e-5)
