"""The sweep mode: a two-variable grid with caching and progress reporting (Phase 4).

Prescribed power shape, for speed: the sweep machinery does not depend on the power shape.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from reactorcore.errors import InputError
from reactorcore.model.scenario import Scenario
from reactorcore.modes.sweep import ScenarioPatch, Sweep, SweepAxis, SweepResult


@pytest.fixture(scope="module")
def base(reference_scenario: Scenario) -> Scenario:
    settings = dataclasses.replace(reference_scenario.settings, power_shape="prescribed")
    return dataclasses.replace(reference_scenario, settings=settings)


@pytest.fixture(scope="module")
def axes() -> tuple[SweepAxis, SweepAxis]:
    return SweepAxis("demand.P", (8e6, 12e6, 16e6)), SweepAxis("inlet.mdot", (35.0, 45.0))


@pytest.fixture(scope="module")
def cache() -> dict[str, object]:
    return {}


@pytest.fixture(scope="module")
def swept(
    base: Scenario, axes: tuple[SweepAxis, SweepAxis], cache: dict[str, object]
) -> tuple[SweepResult, list[tuple[int, int]]]:
    calls: list[tuple[int, int]] = []
    result = Sweep(base, *axes, cache=cache).run(
        progress=lambda done, total: calls.append((done, total))
    )
    return result, calls


def test_scenario_patch_replaces_nested_fields(base: Scenario) -> None:
    patched = ScenarioPatch.apply(base, "design.channels.pitch", 0.005)
    assert patched.design.channels.pitch == 0.005
    assert patched.design.channels.d_channel == base.design.channels.d_channel
    assert ScenarioPatch.apply(base, "demand.P", 1e6).demand.P == 1e6
    with pytest.raises(InputError, match="no_such"):
        ScenarioPatch.apply(base, "design.no_such", 1.0)


def test_sweep_fills_every_output_on_the_grid(
    swept: tuple[SweepResult, list[tuple[int, int]]],
) -> None:
    result, _ = swept
    assert result.feasible.shape == (2, 3)  # (y, x)
    for name in ("binding_margin", "T_fuel_max", "dp0_over_p0", "T0_out"):
        assert result.outputs[name].shape == (2, 3)
        assert np.all(np.isfinite(result.outputs[name]))
    # more power -> hotter fuel; more flow -> cooler fuel
    T = result.outputs["T_fuel_max"]
    assert np.all(np.diff(T, axis=1) > 0)
    assert np.all(np.diff(T, axis=0) < 0)
    assert result.binding.shape == (2, 3)


def test_sweep_reports_progress_once_per_point(
    swept: tuple[SweepResult, list[tuple[int, int]]],
) -> None:
    _, calls = swept
    assert calls == [(i, 6) for i in range(1, 7)]


def test_a_repeated_sweep_comes_from_the_cache(
    base: Scenario,
    axes: tuple[SweepAxis, SweepAxis],
    cache: dict[str, object],
    swept: tuple[SweepResult, list[tuple[int, int]]],
) -> None:
    first, _ = swept
    again = Sweep(base, *axes, cache=cache).run()
    assert first.evaluations == 6
    assert again.evaluations == 0
    assert np.array_equal(again.outputs["T_fuel_max"], first.outputs["T_fuel_max"])


def test_sweep_axis_needs_values() -> None:
    with pytest.raises(InputError):
        SweepAxis("demand.P", ())


def test_invalid_points_are_infeasible_not_fatal(base: Scenario) -> None:
    """Channels wider than the pitch allows are an invalid design: that point is shaded, the
    rest of the map is still solved."""
    pitch = base.design.channels.pitch
    x = SweepAxis("design.channels.d_channel", (0.003, pitch))  # second: zero web
    y = SweepAxis("inlet.mdot", (40.0,))
    result = Sweep(base, x, y).run()
    assert result.feasible[0, 0]
    assert not result.feasible[0, 1]
    assert result.binding[0, 1] == "invalid input"
    assert np.isnan(result.outputs["T_fuel_max"][0, 1])
    assert (0, 1) in result.errors and "web" in result.errors[(0, 1)]
