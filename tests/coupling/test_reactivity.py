"""Neutronics outputs of a coupled state: reactivity margins, coefficients, inventory, leakage."""

from __future__ import annotations

import numpy as np
import pytest

from reactorcore.coupling.picard import CoupledSolution, CoupledSolver
from reactorcore.coupling.reactivity import FuelInventory, NeutronicsReport, ReactivityAnalysis
from reactorcore.geometry.core_geometry import CoreGeometry
from reactorcore.model.scenario import Scenario


@pytest.fixture(scope="module")
def report(
    solver: CoupledSolver, coupled: CoupledSolution, reference_scenario: Scenario
) -> NeutronicsReport:
    return ReactivityAnalysis(solver).analyse(coupled, reference_scenario.inlet)


def _rho_pcm(k: float) -> float:
    return (k - 1.0) / k * 1e5


def test_hot_excess_is_the_reactivity_with_drums_out(
    report: NeutronicsReport, coupled: CoupledSolution
) -> None:
    assert report.k_hot == coupled.k
    assert report.theta_critical_deg == coupled.theta_deg
    assert report.k_hot_drums_out > coupled.k
    assert report.excess_reactivity_pcm == pytest.approx(_rho_pcm(report.k_hot_drums_out))


def test_cold_shutdown_margin_is_the_negative_reactivity_with_drums_in(
    report: NeutronicsReport,
) -> None:
    assert report.k_cold_shutdown < 1.0
    assert report.shutdown_margin_pcm == pytest.approx(-_rho_pcm(report.k_cold_shutdown))
    assert report.shutdown_margin_pcm > 0.0


def test_negative_feedback_gives_negative_coefficients_and_a_positive_defect(
    report: NeutronicsReport,
) -> None:
    assert report.k_cold_operating > report.k_hot
    assert report.temperature_defect_pcm == pytest.approx(
        _rho_pcm(report.k_cold_operating) - _rho_pcm(report.k_hot)
    )
    assert report.alpha_T_pcm_per_K < 0.0
    assert report.alpha_fuel_pcm_per_K < 0.0
    # the fuel coefficient is part of the total; in the test library only the fuel has feedback
    assert report.alpha_fuel_pcm_per_K == pytest.approx(report.alpha_T_pcm_per_K, rel=0.05)


def test_peaking_factors_come_from_the_coupled_power_shape(
    report: NeutronicsReport, coupled: CoupledSolution
) -> None:
    assert report.peaking_radial == coupled.power.peaking_radial
    assert report.peaking_axial == coupled.power.peaking_axial
    assert report.peaking_total == coupled.power.peaking_total
    assert report.peaking_total >= max(report.peaking_radial, report.peaking_axial)


def test_fuel_and_fissile_mass_match_a_hand_calculation(
    report: NeutronicsReport, reference_scenario: Scenario
) -> None:
    design = reference_scenario.design
    geo = CoreGeometry(
        design.shape,
        design.channels,
        design.L_active,
        design.fuel.coating_thickness,
        design.channels.border_width,
    )
    mass = geo.fuel_volume * 13601.1  # UN card density
    assert report.fuel_mass_kg == pytest.approx(mass, rel=1e-3)
    e = design.fuel.enrichment
    m_u = e * 235.0439 + (1 - e) * 238.0508
    w235 = e * 235.0439 / m_u
    assert report.fissile_mass_kg == pytest.approx(mass * m_u / (m_u + 14.0067) * w235, rel=1e-3)


@pytest.mark.parametrize(
    ("composition", "e", "expected"),
    [("UN", 0.0, 238.0508 / (238.0508 + 14.0067)), ("UO2", 0.0, 238.0508 / (238.0508 + 31.9988))],
)
def test_heavy_metal_mass_fraction(composition: str, e: float, expected: float) -> None:
    assert FuelInventory.heavy_metal_fraction(composition, e) == pytest.approx(expected, rel=1e-6)


def test_leakage_is_positive_and_less_than_production(report: NeutronicsReport) -> None:
    leak = report.leakage_per_group
    assert leak.shape == (report.group_edges_eV.size - 1,)
    assert np.all(leak >= 0.0)
    assert 0.0 < report.leakage_fraction < 1.0
    assert float(np.sum(leak)) == pytest.approx(report.leakage_fraction * report.production_rate)


def test_worth_curve_passes_through_the_report_points(
    solver: CoupledSolver,
    coupled: CoupledSolution,
    reference_scenario: Scenario,
    report: NeutronicsReport,
) -> None:
    thetas = (0.0, 45.0, coupled.theta_deg, 135.0, 180.0)
    curve = ReactivityAnalysis(solver).worth_curve(coupled, reference_scenario.inlet, thetas)
    assert curve.theta_deg == thetas
    assert np.all(np.diff(curve.k_hot) > 0) and np.all(np.diff(curve.k_cold) > 0)
    assert curve.k_hot[2] == pytest.approx(coupled.k, abs=2e-5)  # critical angle
    assert curve.k_hot[-1] == pytest.approx(report.k_hot_drums_out, abs=1e-7)
    assert curve.k_cold[0] == pytest.approx(report.k_cold_shutdown, abs=1e-7)
    assert curve.theta_critical_deg == coupled.theta_deg
