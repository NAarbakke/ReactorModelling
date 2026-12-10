"""The size mode: the lightest design that is feasible at every envelope point (Phase 4).

Prescribed power shape and one design variable, for speed: the optimiser logic does not depend
on the power shape.
"""

from __future__ import annotations

import dataclasses

import pytest

from reactorcore.materials.material_set import MaterialSet
from reactorcore.model import Demand
from reactorcore.model.scenario import Scenario
from reactorcore.modes.size import CoreMass, SizingResult, size


@pytest.fixture(scope="module")
def base(reference_scenario: Scenario) -> Scenario:
    settings = dataclasses.replace(reference_scenario.settings, power_shape="prescribed")
    return dataclasses.replace(reference_scenario, settings=settings)


@pytest.fixture(scope="module")
def sized(base: Scenario) -> SizingResult:
    envelope = [(base.inlet, Demand(P=10e6)), (base.inlet, Demand(P=12e6))]
    bounds = {"radial_reflector.thickness": (0.12, 0.20)}
    return size(
        envelope,
        base.design,
        bounds,
        base.limits,
        base.settings,
        base.hot_channel_factors,
        n_initial=5,
        max_iter=10,
    )


def test_core_mass_adds_every_material(base: Scenario) -> None:
    mats = MaterialSet.for_design(base.design)
    total = CoreMass(mats).of(base.design)
    thicker = dataclasses.replace(
        base.design,
        radial_reflector=dataclasses.replace(base.design.radial_reflector, thickness=0.2),
    )
    assert CoreMass(mats).of(thicker) > total > 0.0


@pytest.mark.slow
def test_sizing_returns_a_feasible_design_within_bounds(sized: SizingResult) -> None:
    assert sized.feasible
    t = sized.design.radial_reflector.thickness
    assert 0.12 <= t <= 0.20
    assert sized.variables["radial_reflector.thickness"] == t
    assert len(sized.results) == 2
    assert all(r.feasible for r in sized.results)


@pytest.mark.slow
def test_sizing_is_no_heavier_than_any_feasible_sample(sized: SizingResult) -> None:
    feasible = [s.objective for s in sized.samples if s.feasible]
    assert feasible
    assert sized.objective <= min(feasible) + 1e-9
    # without a reactivity limit (prescribed shape) the thinnest reflector is lightest
    assert sized.design.radial_reflector.thickness == pytest.approx(0.12, abs=2e-3)


def test_infeasible_samples_are_scored_not_raised(base: Scenario) -> None:
    """Drums of 6 cm do not fit a 2 cm reflector: such a sample is infeasible, not an error."""
    out = size(
        [(base.inlet, Demand(P=12e6))],
        base.design,
        {"radial_reflector.thickness": (0.02, 0.03)},
        base.limits,
        base.settings,
        base.hot_channel_factors,
        n_initial=3,
        max_iter=2,
    )
    assert not out.feasible
    assert all(not s.feasible for s in out.samples)
    assert "drum" in out.reason
