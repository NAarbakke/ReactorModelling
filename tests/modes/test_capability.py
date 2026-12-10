"""The capability mode: the largest power a design can take within every limit (Phase 4).

These tests use the prescribed power shape: the search does not depend on how the shape is
computed, and the thermal solve alone keeps them fast. ``test_capability_coupled`` (slow) runs
the coupled path once.
"""

from __future__ import annotations

import dataclasses

import pytest

from reactorcore.model.scenario import Scenario
from reactorcore.modes import capability
from reactorcore.modes.capability import CapabilityResult
from reactorcore.neutronics.xslib import XSLibrary


def _prescribed(scn: Scenario) -> Scenario:
    settings = dataclasses.replace(scn.settings, power_shape="prescribed")
    return dataclasses.replace(scn, settings=settings)


@pytest.fixture(scope="module")
def result(reference_scenario: Scenario) -> CapabilityResult:
    scn = _prescribed(reference_scenario)
    return capability(scn.inlet, scn.design, scn.limits, scn.settings, scn.hot_channel_factors)


def test_capability_finds_the_power_where_the_binding_margin_closes(
    result: CapabilityResult,
) -> None:
    assert result.P_max > 0.0
    assert result.result.feasible
    assert result.P_max == result.result.P
    binding = result.result.margins[result.binding]
    assert binding.binding
    assert 0.0 <= binding.margin_fraction < 5e-3
    assert result.evaluations < 40


def test_slightly_more_power_breaks_the_binding_limit(
    result: CapabilityResult, reference_scenario: Scenario
) -> None:
    from reactorcore.model import Demand
    from reactorcore.modes import CoreModel

    scn = dataclasses.replace(_prescribed(reference_scenario), demand=Demand(P=1.01 * result.P_max))
    above = CoreModel(scn).evaluate()
    assert not above.feasible


def test_capability_history_brackets_the_answer(result: CapabilityResult) -> None:
    feasible = [P for P, ok in result.history if ok]
    infeasible = [P for P, ok in result.history if not ok]
    assert max(feasible) == result.P_max
    assert min(infeasible) > result.P_max
    assert min(infeasible) / result.P_max - 1.0 < 2e-3


def test_a_design_infeasible_at_any_power_reports_zero(reference_scenario: Scenario) -> None:
    scn = _prescribed(reference_scenario)
    cold_limit = dataclasses.replace(scn.limits, T_fuel_max=scn.inlet.T0 - 50.0)
    out = capability(scn.inlet, scn.design, cold_limit, scn.settings, scn.hot_channel_factors)
    assert out.P_max == 0.0
    assert not out.result.feasible
    assert "T_fuel_max" in out.result.infeasible_reason


@pytest.mark.slow
def test_capability_coupled(reference_scenario: Scenario, test_library: XSLibrary) -> None:
    """Thermal limits only: the synthetic library's drums are too weak for the 1 % shutdown margin
    at any power (capability then correctly returns 0)."""
    scn = reference_scenario
    limits = dataclasses.replace(scn.limits, excess_reactivity_min=None, shutdown_margin_min=None)
    out = capability(
        scn.inlet,
        scn.design,
        limits,
        scn.settings,
        scn.hot_channel_factors,
        library=test_library,
    )
    assert out.result.coupled is not None
    assert out.result.feasible
    assert out.result.margins[out.binding].margin_fraction < 5e-3
