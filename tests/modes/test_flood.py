"""The flooding analysis, on the synthetic library plus a synthetic water, and on the real one."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from reactorcore.io import ScenarioFile
from reactorcore.io.flood_io import FloodText
from reactorcore.model import Flooding, Rods, Scenario
from reactorcore.modes import FloodAnalysis, FloodReport
from reactorcore.neutronics.layout import CoreNeutronicsLayout
from reactorcore.neutronics.xs import GroupXS
from reactorcore.neutronics.xslib import XSLibrary
from tests.neutronics.conftest import _medium, _table

RODS = Rods(count=12, ring_radius=0.12, radius=0.01, insertion_depth=0.0, material="b4c")


@pytest.fixture(scope="module")
def wet_library(test_library: XSLibrary) -> XSLibrary:
    """The synthetic library with a strongly moderating, weakly absorbing water."""
    water = [_medium((0.012, 0.0016), (0.01, 2.0), 24.0, 8.0, 200.0) for _ in range(3)]
    return dataclasses.replace(
        test_library, tables={**test_library.tables, "water": _table("water", water, 998.0)}
    )


@pytest.fixture(scope="module")
def rodded(reference_scenario: Scenario) -> Scenario:
    design = dataclasses.replace(reference_scenario.design, rods=RODS)
    settings = dataclasses.replace(reference_scenario.settings, nr_neutronics=20, nz_neutronics=14)
    return dataclasses.replace(
        reference_scenario, design=design, settings=settings, flooding=Flooding(1.0, True)
    )


@pytest.fixture(scope="module")
def report(rodded: Scenario, wet_library: XSLibrary) -> FloodReport:
    return FloodAnalysis(rodded, wet_library).run(n_theta=4, n_depth=3, n_water=3)


def test_water_fills_every_open_volume(rodded: Scenario) -> None:
    dry = CoreNeutronicsLayout.from_design(rodded.design)
    wet = CoreNeutronicsLayout.from_design(rodded.design, flooding=Flooding(1.0, False))
    solid = sum(dry.fractions(90.0).values())
    full = sum(wet.fractions(90.0).values())
    assert np.min(solid) < 0.6
    assert full == pytest.approx(np.ones_like(full))
    half = CoreNeutronicsLayout.from_design(rodded.design, flooding=Flooding(0.5, False))
    assert half.fractions(90.0)["water"] == pytest.approx(0.5 * wet.fractions(90.0)["water"])


def test_submerging_adds_water_outside_only(rodded: Scenario) -> None:
    lay = CoreNeutronicsLayout.from_design(rodded.design, flooding=Flooding(0.0, True))
    water = lay.fractions(90.0)["water"]
    outside = lay.mesh.r_centres > lay.R_outer
    assert np.all(water[:, outside] == 1.0)
    inside = (lay.mesh.z_centres > -0.12) & (lay.mesh.z_centres < 0.62)
    assert not np.any(water[np.ix_(inside, ~outside)])


def test_controls_lower_k_and_verdicts_follow(report: FloodReport) -> None:
    out, drums = report.state("drums and rods out"), report.state("drums in")
    rods, both = report.state("rods in"), report.state("drums and rods in")
    assert both.k_flooded < min(drums.k_flooded, rods.k_flooded) < out.k_flooded
    for s in report.states:
        assert s.k_worst >= max(s.k_dry, s.k_flooded)
        assert (s.verdict == "critical") == (s.k_worst >= 1.0)
        if s.verdict == "held":
            assert s.shutdown_margin_pcm > report.required_margin_pcm
    assert out.water_worth_pcm > 0.0


def test_curves_join_the_states(report: FloodReport) -> None:
    assert report.k_drums_dry[0] == report.state("drums in").k_dry
    assert report.k_drums_flooded[-1] == report.state("drums and rods out").k_flooded
    assert report.k_rods_drums_in[-1] == report.state("drums and rods in").k_flooded
    assert np.all(np.diff(report.k_rods_drums_out) < 0.0)
    assert np.all(np.diff(report.k_drums_flooded) > 0.0)


def test_a_design_without_rods(rodded: Scenario, wet_library: XSLibrary) -> None:
    scn = dataclasses.replace(rodded, design=dataclasses.replace(rodded.design, rods=None))
    r = FloodAnalysis(scn, wet_library).run(n_theta=3, n_water=2)
    assert [s.name for s in r.states] == ["drums and rods out", "drums in"]
    assert r.rod_depth.size == 0 and r.k_drums_flooded_rods_in.size == 0
    assert len(FloodText(r).rows()) == 1 + 2 * 3 + 2 * 2


def test_text_and_round_trip(report: FloodReport, rodded: Scenario) -> None:
    assert "drums and rods in" in FloodText(report).render()
    assert ScenarioFile.loads(ScenarioFile.dumps(rodded), "x") == rodded


def test_self_shielding_limits() -> None:
    b4c = _medium((0.012, 0.008), (6.0, 4000.0), 25.0, 0.6, 20.0)
    thin, rod = b4c.self_shielded(1e-12), b4c.self_shielded(0.02)
    assert thin.sigma_a == pytest.approx(b4c.sigma_a)
    assert rod.sigma_a[1] == pytest.approx(4000.0 / 81.0)  # close to the black limit, 1/l
    assert isinstance(rod, GroupXS) and rod.sigma_a[1] < 1 / 0.02
