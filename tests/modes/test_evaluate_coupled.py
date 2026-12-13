"""The evaluate mode with coupled neutronics and thermal-hydraulics (Phase 4)."""

from __future__ import annotations

import dataclasses

import pytest

from reactorcore.coupling.reactivity import BurnupAllowance
from reactorcore.errors import WarningCode
from reactorcore.model import Limits
from reactorcore.model.requirements import Mission
from reactorcore.model.scenario import Scenario
from reactorcore.modes import CoreModel
from reactorcore.modes.evaluate import NO_XS_LIBRARY
from reactorcore.neutronics.xslib import XSLibrary
from reactorcore.results import CoreResult
from tests.neutronics.conftest import build_test_library

REACTIVITY_LIMITS = {"excess_reactivity_min": 0.01, "shutdown_margin_min": 0.005}


def _scenario(scn: Scenario, **limits: float) -> Scenario:
    return dataclasses.replace(scn, limits=dataclasses.replace(scn.limits, **limits))


@pytest.fixture(scope="module")
def scenario(reference_scenario: Scenario) -> Scenario:
    """Reference scenario with reactivity limits and no mission (no burnup allowance)."""
    return dataclasses.replace(_scenario(reference_scenario, **REACTIVITY_LIMITS), mission=None)


@pytest.fixture(scope="module")
def result(scenario: Scenario, test_library: XSLibrary) -> CoreResult:
    return CoreModel(scenario, library=test_library).evaluate()


def test_coupled_result_carries_the_neutronics(result: CoreResult) -> None:
    assert result.coupled is not None
    assert result.neutronics is not None
    assert result.converged
    assert result.coupled.outcome == "critical"
    assert result.provenance.xs_library == "test-2g"
    # the thermal solution used the coupled shape
    assert result.th is result.coupled.th
    assert result.th.peaking_radial == result.coupled.power.peaking_radial
    assert result.iterations == result.coupled.iterations
    assert len(result.residual_history) == result.iterations


def test_reactivity_margins_are_checked(result: CoreResult) -> None:
    rep = result.neutronics
    assert rep is not None
    excess = result.margins["excess_reactivity"]
    assert excess.kind == "min"
    assert excess.value == pytest.approx(rep.excess_reactivity_pcm * 1e-5)
    assert excess.limit == REACTIVITY_LIMITS["excess_reactivity_min"]
    sdm = result.margins["shutdown_margin"]
    assert sdm.value == pytest.approx(rep.shutdown_margin_pcm * 1e-5)
    assert sdm.limit == REACTIVITY_LIMITS["shutdown_margin_min"]


def test_mission_energy_raises_the_excess_reactivity_needed(
    scenario: Scenario, test_library: XSLibrary, result: CoreResult
) -> None:
    mission = dataclasses.replace(scenario, mission=Mission(energy_MWd=5000.0))
    with_burnup = CoreModel(mission, library=test_library).evaluate()
    rep = with_burnup.neutronics
    assert rep is not None
    allowance = BurnupAllowance.reactivity(5000.0, rep.fissile_mass_kg)
    assert allowance > 0.0
    assert with_burnup.margins["excess_reactivity"].limit == pytest.approx(
        REACTIVITY_LIMITS["excess_reactivity_min"] + allowance
    )
    codes = {w.code for w in with_burnup.warnings}
    assert WarningCode.PLACEHOLDER_DATA in codes


def test_a_core_short_of_reactivity_is_infeasible_not_an_error(scenario: Scenario) -> None:
    weak = build_test_library(fuel_scale=0.5)
    result = CoreModel(scenario, library=weak).evaluate()
    assert not result.feasible
    assert "insufficient reactivity" in result.infeasible_reason
    assert result.coupled is not None
    assert result.coupled.theta_deg == 180.0
    assert result.th is not None


def test_prescribed_power_shape_skips_the_neutronics(reference_scenario: Scenario) -> None:
    settings = dataclasses.replace(reference_scenario.settings, power_shape="prescribed")
    result = CoreModel(dataclasses.replace(reference_scenario, settings=settings)).evaluate()
    assert result.coupled is None
    assert result.neutronics is None
    assert result.provenance.xs_library == NO_XS_LIBRARY
    assert "excess_reactivity" not in result.margins


def test_reactivity_limits_left_unset_are_not_checked(
    reference_scenario: Scenario, test_library: XSLibrary
) -> None:
    unset = _scenario(reference_scenario, excess_reactivity_min=None, shutdown_margin_min=None)  # type: ignore[arg-type]
    result = CoreModel(unset, library=test_library).evaluate()
    assert "excess_reactivity" not in result.margins
    assert "shutdown_margin" not in result.margins
    assert result.neutronics is not None


def test_default_library_is_the_bundled_one(reference_scenario: Scenario) -> None:
    assert reference_scenario.settings.xs_library == "endfb80_8g"
    assert isinstance(Limits(), Limits)


def test_a_choked_core_is_infeasible_not_an_error(
    scenario: Scenario, test_library: XSLibrary
) -> None:
    """Choked flow leaves NaN temperatures downstream of the choke: the coupled solve stops there
    and the result says 'choked' (it used to crash in the diffusion solver)."""
    fast = dataclasses.replace(scenario, inlet=dataclasses.replace(scenario.inlet, mdot=150.0))
    result = CoreModel(fast, library=test_library).evaluate()
    assert result.choked
    assert not result.feasible
    assert "choked" in result.infeasible_reason
    assert result.coupled is not None and result.coupled.outcome == "choked"
    assert result.neutronics is None  # no reactivity report on a choked state


def test_coupled_results_state_the_diffusion_model_limits(result: CoreResult) -> None:
    codes = [w.code for w in result.warnings]
    assert codes.count(WarningCode.MODEL_UNCERTAINTY) == 2


def test_prescribed_results_do_not_carry_the_neutronics_limits(
    reference_scenario: Scenario,
) -> None:
    scn = dataclasses.replace(
        reference_scenario,
        settings=dataclasses.replace(reference_scenario.settings, power_shape="prescribed"),
    )
    result = CoreModel(scn).evaluate()
    assert WarningCode.MODEL_UNCERTAINTY not in {w.code for w in result.warnings}


def _with_mission(scn: Scenario, energy_MWd: float) -> Scenario:
    return dataclasses.replace(scn, mission=Mission(energy_MWd))


def test_a_mission_is_depleted_when_microscopic_constants_exist(
    scenario: Scenario, test_library: XSLibrary
) -> None:
    from tests.depletion.test_mission import synthetic_micro

    scn = _with_mission(scenario, 12.0 * 2.0)  # 48 h at 12 MW
    result = CoreModel(scn, library=test_library, micro=synthetic_micro()).evaluate()
    burnup = result.neutronics.burnup
    assert burnup is not None
    assert burnup.duration_s == pytest.approx(48 * 3600.0, rel=1e-9)
    excess = result.margins["excess_reactivity"]
    assert excess.limit == pytest.approx(
        REACTIVITY_LIMITS["excess_reactivity_min"] + burnup.allowance_pcm * 1e-5
    )
    codes = {w.code for w in result.warnings}
    assert WarningCode.PLACEHOLDER_DATA not in codes or all(
        "burnup" not in w.message for w in result.warnings if w.code is WarningCode.PLACEHOLDER_DATA
    )
    assert any("burnup over 48.0 h" in w.message for w in result.warnings)


def test_missions_longer_than_48_hours_are_flagged(
    scenario: Scenario, test_library: XSLibrary
) -> None:
    from tests.depletion.test_mission import synthetic_micro

    scn = _with_mission(scenario, 12.0 * 5.0)  # 5 days
    result = CoreModel(scn, library=test_library, micro=synthetic_micro()).evaluate()
    assert any("longer than the 48 h" in w.message for w in result.warnings)


def test_without_matching_microscopic_constants_the_placeholder_is_used(
    scenario: Scenario, test_library: XSLibrary
) -> None:
    """The bundled constants have 8 groups; the synthetic test library has 2."""
    result = CoreModel(_with_mission(scenario, 24.0), library=test_library).evaluate()
    assert result.neutronics.burnup is None
    assert any("placeholder" in w.message and "burnup" in w.message for w in result.warnings)
