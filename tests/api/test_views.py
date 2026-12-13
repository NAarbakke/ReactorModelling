"""JSON views of results and geometry: strict JSON, complete, and consistent with the result."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from reactorcore.api.jsonable import to_json
from reactorcore.api.views import GeometryView, ResultView
from reactorcore.model import Scenario
from reactorcore.modes import CoreModel
from reactorcore.neutronics.xslib import XSLibrary
from reactorcore.results import CoreResult


@pytest.fixture(scope="module")
def coupled_result(reference_scenario: Scenario, test_library: XSLibrary) -> CoreResult:
    scn = dataclasses.replace(reference_scenario, mission=None)
    return CoreModel(scn, library=test_library).evaluate()


def _strict(obj: object) -> object:
    """Round-trip through JSON with NaN forbidden: what the browser will receive."""
    return json.loads(json.dumps(to_json(obj), allow_nan=False))


def test_to_json_handles_numpy_nan_and_dataclasses() -> None:
    @dataclasses.dataclass
    class D:
        a: float
        b: np.ndarray

    out = to_json({"x": D(math.nan, np.array([1.0, np.inf, 2.0])), "t": (np.int64(3), True)})
    assert out == {"x": {"a": None, "b": [1.0, None, 2.0]}, "t": [3, True]}


def test_result_view_is_strict_json_with_every_section(
    coupled_result: CoreResult, reference_scenario: Scenario
) -> None:
    view = _strict(ResultView(coupled_result, reference_scenario).to_dict())
    assert isinstance(view, dict)
    assert set(view) >= {
        "summary", "margins", "profiles", "rz", "neutronics", "geometry", "warnings",
    }  # fmt: skip
    assert view["summary"]["feasible"] == coupled_result.feasible
    assert view["summary"]["binding"] == coupled_result.binding


def test_profiles_have_one_row_per_channel(
    coupled_result: CoreResult, reference_scenario: Scenario
) -> None:
    prof = ResultView(coupled_result, reference_scenario).to_dict()["profiles"]
    n, nz = len(prof["labels"]), len(prof["z"])
    assert prof["labels"][-1] == "hot"
    for name in ("T", "T0", "T_wall", "M", "p0", "T_fuel_max", "stress"):
        assert np.shape(prof["series"][name]) == (n, nz), name
    assert prof["units"]["T"] == "K"


def test_margins_carry_the_parsed_location_and_the_profile_they_belong_to(
    coupled_result: CoreResult, reference_scenario: Scenario
) -> None:
    margins = {
        m["name"]: m for m in ResultView(coupled_result, reference_scenario).to_dict()["margins"]
    }
    fuel = margins["T_fuel_max"]
    assert fuel["profile"] == "T_fuel_max"
    assert fuel["channel"] in {"hot", "ring 1"} and 0.0 <= fuel["z"] <= 0.5
    assert margins["mach_max"]["profile"] == "M"
    assert margins["dp0_over_p0"]["profile"] is None
    assert sum(m["binding"] for m in margins.values()) == (coupled_result.binding is not None)


def test_rz_fields_match_the_mesh(coupled_result: CoreResult, reference_scenario: Scenario) -> None:
    rz = ResultView(coupled_result, reference_scenario).to_dict()["rz"]
    nr, nz = len(rz["r_edges"]) - 1, len(rz["z_edges"]) - 1
    assert np.shape(rz["power_density"]) == (nz, nr)
    assert np.shape(rz["T_fuel"]) == (nz, nr)
    G = len(rz["group_edges_eV"]) - 1
    assert np.shape(rz["flux"]) == (G, nz, nr)
    assert np.nanmax(np.asarray(rz["power_density"], dtype=float)) > 0


def test_prescribed_result_has_no_rz_or_neutronics(reference_scenario: Scenario) -> None:
    scn = dataclasses.replace(
        reference_scenario,
        settings=dataclasses.replace(reference_scenario.settings, power_shape="prescribed"),
    )
    view = _strict(ResultView(CoreModel(scn).evaluate(), scn).to_dict())
    assert isinstance(view, dict)
    assert view["rz"] is None and view["neutronics"] is None
    assert view["profiles"] is not None


def test_geometry_needs_no_solve_and_places_the_drums(reference_scenario: Scenario) -> None:
    geo = _strict(GeometryView(reference_scenario).to_dict())
    assert isinstance(geo, dict)
    d = reference_scenario.design
    assert geo["shape"] == {"kind": "round", "D": 0.5}
    assert geo["R_core"] == pytest.approx(d.R_core_equivalent)
    assert geo["R_outer"] == pytest.approx(d.R_core_equivalent + d.radial_reflector.thickness)
    drums = geo["drums"]
    assert drums["n"] == 12 and drums["theta_deg"] == 90.0
    assert drums["center_radius"] == pytest.approx(d.drum_center_radius)
    assert len(geo["th_ring_edges"]) == reference_scenario.settings.n_rings + 1
    names = {z["name"] for z in geo["zones"]}
    assert "border" in names and "axial_reflector_inlet" in names
    for z in geo["zones"]:
        assert z["material"] in {"un", "sic", "beo", "b4c", None}


def test_result_view_flattens_the_burnup() -> None:
    import dataclasses

    import numpy as np

    from reactorcore.api.views import ResultView
    from reactorcore.depletion.mission import BurnupResult
    from reactorcore.io import ScenarioFile
    from reactorcore.modes import CoreModel

    scn = ScenarioFile.load(ScenarioFile.reference_path())
    res = CoreModel(scn).evaluate()
    fake = BurnupResult(
        np.array([0.0, 1.0]),
        np.array([0.0, -5.0]),
        5.0,
        {"xenon": -3.0},
        0.01,
        {"Xe135": 1e-4},
        1e7,
        1.0,
    )
    res = dataclasses.replace(res, neutronics=dataclasses.replace(res.neutronics, burnup=fake))
    b = ResultView(res, scn).to_dict()["neutronics"]["burnup"]
    assert b["delta_rho_pcm"] == [0.0, -5.0]
    assert b["breakdown_pcm"] == {"xenon": -3.0}
    assert b["allowance_pcm"] == 5.0
