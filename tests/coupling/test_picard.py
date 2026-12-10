"""The coupled neutronics / thermal-hydraulics Picard solver (Phase 4)."""

from __future__ import annotations

import numpy as np
import pytest

from reactorcore.coupling.feedback import TemperatureField
from reactorcore.coupling.picard import CoupledSolution, CoupledSolver
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.scenario import Scenario
from reactorcore.neutronics.critical import CriticalSearch
from reactorcore.neutronics.xslib import XSLibrary
from tests.neutronics.conftest import build_test_library


def _solver(scn: Scenario, materials: MaterialSet, library: XSLibrary) -> CoupledSolver:
    return CoupledSolver(scn.design, scn.settings, scn.hot_channel_factors, materials, library)


def _P(scn: Scenario) -> float:
    assert scn.demand.P is not None
    return scn.demand.P


def test_converges_to_a_critical_state(coupled: CoupledSolution, solver: CoupledSolver) -> None:
    tol = solver.settings
    assert coupled.converged
    assert coupled.outcome == "critical"
    assert 0.0 < coupled.theta_deg < 180.0
    assert abs(coupled.k - 1.0) * 1e5 < tol.picard_tol_k_pcm
    assert coupled.iterations < tol.max_iter
    last = coupled.residual_history[-1]
    assert last["q"] < tol.picard_tol_q
    assert last["theta_deg"] < CoupledSolver.THETA_TOL_DEG


def test_fuel_power_is_the_demanded_power(coupled: CoupledSolution) -> None:
    th = coupled.th
    q = coupled.power_density()
    vol = coupled.neutronics.layout.mesh.volumes
    assert float(np.sum(q * vol)) == pytest.approx(th.P_fuel, rel=1e-12)
    assert th.energy_absorbed == pytest.approx(th.P, rel=1e-6)


def test_coupled_solution_is_deterministic(
    solver: CoupledSolver, coupled: CoupledSolution, reference_scenario: Scenario
) -> None:
    again = solver.solve(reference_scenario.inlet, _P(reference_scenario))
    assert again.theta_deg == coupled.theta_deg
    assert again.k == coupled.k
    assert again.iterations == coupled.iterations


def test_feedback_is_negative_hot_core_needs_drums_further_out(
    solver: CoupledSolver, coupled: CoupledSolution, reference_scenario: Scenario
) -> None:
    """The test library's fuel absorbs more when hot, so the hot critical angle is larger."""
    cold = TemperatureField.isothermal(solver.layout, reference_scenario.inlet.T0)
    cold_search = CriticalSearch(solver.neutronics).solve(cold.for_materials(solver.layout))
    assert cold_search.theta_deg is not None
    assert coupled.theta_deg > cold_search.theta_deg + 0.5
    # and at the hot critical angle, the cold core is supercritical
    k_cold = solver.neutronics.solve(coupled.theta_deg, cold.for_materials(solver.layout)).k
    assert k_cold > 1.0


def test_warm_start_gives_the_same_answer_faster(
    solver: CoupledSolver, coupled: CoupledSolution, reference_scenario: Scenario
) -> None:
    warm = solver.solve(reference_scenario.inlet, _P(reference_scenario), warm_start=coupled)
    assert warm.converged
    assert warm.theta_deg == pytest.approx(coupled.theta_deg, abs=0.02)
    assert warm.k == pytest.approx(coupled.k, abs=2e-4)
    assert warm.iterations < coupled.iterations


def test_more_power_needs_the_drums_further_out(
    solver: CoupledSolver, coupled: CoupledSolution, reference_scenario: Scenario
) -> None:
    higher = solver.solve(reference_scenario.inlet, 1.3 * _P(reference_scenario))
    assert higher.converged
    assert higher.theta_deg > coupled.theta_deg


def test_fixed_drum_angle_iterates_k_only(
    solver: CoupledSolver, reference_scenario: Scenario
) -> None:
    fixed = solver.solve(reference_scenario.inlet, _P(reference_scenario), theta_deg=120.0)
    assert fixed.converged
    assert fixed.outcome == "fixed"
    assert fixed.theta_deg == 120.0
    assert fixed.k > 1.0


def test_a_core_that_cannot_reach_criticality_is_reported_at_drums_out(
    reference_scenario: Scenario, reference_materials: MaterialSet
) -> None:
    weak = build_test_library(fuel_scale=0.5)
    result = _solver(reference_scenario, reference_materials, weak).solve(
        reference_scenario.inlet, _P(reference_scenario)
    )
    assert result.outcome == "insufficient_reactivity"
    assert result.theta_deg == 180.0
    assert result.k < 1.0
    assert result.converged
