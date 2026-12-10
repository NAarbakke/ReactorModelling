"""The evaluate mode: margins, feasibility, demand modes and the edge cases the spec names."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from reactorcore.gas import air
from reactorcore.model import Demand, Limits
from reactorcore.model.scenario import Scenario
from reactorcore.modes import CoreModel, evaluate
from reactorcore.results import CoreResult

PHASE2_MARGINS = {
    "T_fuel_max",
    "T_coating_max",
    "T_reflector_max",
    "T_drum_max",
    "stress_fraction",
    "mach_max",
    "dp0_over_p0",
}


@pytest.fixture(scope="module")
def reference_scenario(reference_scenario: Scenario) -> Scenario:
    """Thermal-hydraulic tests: the Phase 2 prescribed power shape, no neutronics."""
    settings = dataclasses.replace(reference_scenario.settings, power_shape="prescribed")
    return dataclasses.replace(reference_scenario, settings=settings)


@pytest.fixture(scope="module")
def reference_result(reference_scenario: Scenario) -> CoreResult:
    return CoreModel(reference_scenario).evaluate()


def test_reference_result_has_every_phase2_margin_and_one_binding(
    reference_result: CoreResult,
) -> None:
    assert set(reference_result.margins) == PHASE2_MARGINS
    binding = [m.name for m in reference_result.margins.values() if m.binding]
    assert binding == [reference_result.binding]
    assert reference_result.converged
    assert not reference_result.choked


def test_feasible_means_every_margin_satisfied(reference_result: CoreResult) -> None:
    all_ok = all(m.satisfied for m in reference_result.margins.values())
    assert reference_result.feasible == all_ok


def test_fuel_margin_uses_the_hottest_point_including_the_hot_channel(
    reference_result: CoreResult,
) -> None:
    m = reference_result.margins["T_fuel_max"]
    assert m.value == pytest.approx(float(np.nanmax(reference_result.profiles.T_fuel_max)))
    assert m.location.startswith("hot")


def test_provenance_records_code_and_materials(reference_result: CoreResult) -> None:
    prov = reference_result.provenance
    assert prov.code_version
    assert set(prov.material_versions) == {"un", "sic", "beo", "b4c"}
    assert prov.scenario["design"]["L_active"] == 0.5  # type: ignore[index]


def test_function_api_matches_scenario_api(
    reference_scenario: Scenario, reference_result: CoreResult
) -> None:
    s = reference_scenario
    direct = evaluate(s.inlet, s.demand, s.design, s.limits, s.settings, s.hot_channel_factors)
    np.testing.assert_array_equal(direct.profiles.T_fuel_max, reference_result.profiles.T_fuel_max)
    assert direct.margins == reference_result.margins


def test_exit_temperature_demand_sets_the_power(reference_scenario: Scenario) -> None:
    target = 1000.0
    scn = dataclasses.replace(reference_scenario, demand=Demand(T0_out=target))
    result = CoreModel(scn).evaluate()
    assert pytest.approx(target, rel=1e-9) == result.exit.mixed.T0
    inlet = scn.inlet
    assert (
        pytest.approx(inlet.mdot * float(air().h(target) - air().h(inlet.T0)), rel=1e-12)
        == result.P
    )


def test_zero_flow_is_infeasible_not_an_exception(reference_scenario: Scenario) -> None:
    inlet = dataclasses.replace(reference_scenario.inlet, mdot=0.0)
    result = CoreModel(dataclasses.replace(reference_scenario, inlet=inlet)).evaluate()
    assert not result.feasible
    assert "flow" in result.infeasible_reason
    assert result.th is None


def test_zero_power_is_isothermal(reference_scenario: Scenario) -> None:
    result = CoreModel(dataclasses.replace(reference_scenario, demand=Demand(P=0.0))).evaluate()
    assert pytest.approx(reference_scenario.inlet.T0, rel=1e-12) == result.exit.mixed.T0


def test_choking_is_reported_as_infeasible(reference_scenario: Scenario) -> None:
    starved = dataclasses.replace(reference_scenario.inlet, p0=1.5e5)
    result = CoreModel(dataclasses.replace(reference_scenario, inlet=starved)).evaluate()
    assert result.choked and not result.feasible
    assert result.choke_location
    assert "choked" in result.infeasible_reason


def test_violated_limit_is_binding_and_infeasible(reference_scenario: Scenario) -> None:
    limits = dataclasses.replace(reference_scenario.limits, T_fuel_max=700.0)
    result = CoreModel(dataclasses.replace(reference_scenario, limits=limits)).evaluate()
    assert not result.feasible
    assert result.binding == "T_fuel_max"
    assert result.margins["T_fuel_max"].margin < 0


def test_unset_optional_limits_are_left_out(reference_scenario: Scenario) -> None:
    scn = dataclasses.replace(reference_scenario, limits=Limits())
    names = set(CoreModel(scn).evaluate().margins)
    assert "mach_max" not in names and "stress_fraction" not in names
    assert "T_fuel_max" in names  # from the fuel card's T_max


def test_evaluation_is_deterministic(
    reference_scenario: Scenario, reference_result: CoreResult
) -> None:
    again = CoreModel(reference_scenario).evaluate()
    np.testing.assert_array_equal(again.profiles.p, reference_result.profiles.p)


def test_reference_design_fuel_peak_is_in_the_requested_band(reference_result: CoreResult) -> None:
    """User requirement for the illustrative reference: peak fuel temperature 1000-1500 K."""
    assert 1000.0 <= reference_result.margins["T_fuel_max"].value <= 1500.0
    assert reference_result.feasible
