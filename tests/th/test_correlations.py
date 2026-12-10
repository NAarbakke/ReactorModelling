"""Heat-transfer and friction correlations (theory doc §4.3), checked against hand calculations."""

from __future__ import annotations

import numpy as np
import pytest

from reactorcore.th.correlations import (
    ColebrookFriction,
    FrictionConvention,
    GnielinskiHeatTransfer,
    LaminarisationIndicators,
    SmoothTubeFriction,
)


def test_filonenko_hand_values() -> None:
    f = SmoothTubeFriction()
    assert float(f.f_darcy(1e5)) == pytest.approx(0.017992, rel=1e-4)
    assert float(f.f_darcy(1e4)) == pytest.approx(0.031480, rel=1e-4)


def test_gnielinski_hand_values() -> None:
    nu = GnielinskiHeatTransfer()
    assert float(nu.nusselt(1e5, 0.7)) == pytest.approx(178.62, rel=1e-3)
    assert float(nu.nusselt(1e4, 0.7)) == pytest.approx(29.818, rel=1e-3)


def test_laminar_values() -> None:
    assert float(GnielinskiHeatTransfer().nusselt(1000.0, 0.7)) == pytest.approx(4.36)
    assert float(SmoothTubeFriction().f_darcy(1000.0)) == pytest.approx(0.064)


@pytest.mark.parametrize("smooth", [False, True])
def test_transition_blend_is_continuous_at_both_ends(smooth: bool) -> None:
    nu = GnielinskiHeatTransfer(smooth_transition=smooth)
    fr = SmoothTubeFriction(smooth_transition=smooth)
    for Re_edge in (2300.0, 1e4):
        lo, hi = Re_edge * (1 - 1e-9), Re_edge * (1 + 1e-9)
        assert float(nu.nusselt(lo, 0.7)) == pytest.approx(float(nu.nusselt(hi, 0.7)), rel=1e-6)
        assert float(fr.f_darcy(lo)) == pytest.approx(float(fr.f_darcy(hi)), rel=1e-6)


def test_linear_blend_midpoint() -> None:
    nu = GnielinskiHeatTransfer()
    Re_mid = (2300.0 + 1e4) / 2
    expected = 0.5 * 4.36 + 0.5 * float(nu.nusselt(1e4, 0.7))
    assert float(nu.nusselt(Re_mid, 0.7)) == pytest.approx(expected)


def test_gas_property_ratio_corrections() -> None:
    nu = GnielinskiHeatTransfer()
    base = float(nu.nusselt(5e4, 0.7))
    assert float(nu.nusselt(5e4, 0.7, T_bulk=1000.0, T_wall=1250.0)) == pytest.approx(
        base * 0.8**0.45
    )
    fr = SmoothTubeFriction()
    f0 = float(fr.f_darcy(5e4))
    assert float(fr.f_darcy(5e4, T_bulk=1000.0, T_wall=1250.0)) == pytest.approx(f0 * 1.25**-0.1)


def test_colebrook() -> None:
    smooth = ColebrookFriction(relative_roughness=0.0)
    assert float(smooth.f_darcy(1e5)) == pytest.approx(0.01799, rel=1.5e-2)  # ≈ Filonenko
    rough = ColebrookFriction(relative_roughness=1e-3)
    assert float(rough.f_darcy(1e5)) == pytest.approx(0.0222, rel=2e-2)  # Moody chart
    # satisfies the Colebrook equation itself
    f = float(rough.f_darcy(3e4))
    rhs = -2.0 * np.log10(1e-3 / 3.7 + 2.51 / (3e4 * np.sqrt(f)))
    assert 1.0 / np.sqrt(f) == pytest.approx(rhs, rel=1e-10)


def test_darcy_fanning_conversion() -> None:
    assert FrictionConvention.darcy_to_fanning(0.08) == pytest.approx(0.02)
    assert FrictionConvention.fanning_to_darcy(0.02) == pytest.approx(0.08)


def test_vectorised() -> None:
    Re = np.array([1e3, 5e3, 2e4, 1e5])
    assert GnielinskiHeatTransfer().nusselt(Re, 0.7).shape == (4,)
    assert SmoothTubeFriction().f_darcy(Re).shape == (4,)
    assert ColebrookFriction(1e-4).f_darcy(Re).shape == (4,)


def test_laminarisation_indicators() -> None:
    # K_v = (nu/U^2) dU/dx ; q+ = q''/(G cp T_in)
    K_v = LaminarisationIndicators.acceleration_parameter(nu=2e-5, U=50.0, dU_dx=100.0)
    assert float(K_v) == pytest.approx(2e-5 / 2500.0 * 100.0)
    q_plus = LaminarisationIndicators.heating_parameter(q_wall=5e5, G=400.0, cp=1050.0, T_in=600.0)
    assert float(q_plus) == pytest.approx(5e5 / (400.0 * 1050.0 * 600.0))
    assert pytest.approx(3e-6) == LaminarisationIndicators.K_V_THRESHOLD
