"""Input data model validation, scenario round-trip, TOML writer and CLI."""

from __future__ import annotations

import ast
import dataclasses
import math
import tomllib
from pathlib import Path
from typing import Any

import pytest

from reactorcore.cli import main as cli_main
from reactorcore.errors import InputError
from reactorcore.io import ScenarioFile, TomlWriter
from reactorcore.materials import MaterialLibrary
from reactorcore.model import (
    ChannelLattice,
    CoreDesign,
    CoreInlet,
    Demand,
    Drums,
    FuelSpec,
    Limits,
    Rectangular,
    Round,
    Scenario,
    SolverSettings,
)

dumps = TomlWriter().dumps
scenario_from_dict = Scenario.from_dict
reference_scenario_path = ScenarioFile.reference_path

SRC = Path(__file__).resolve().parents[2] / "src" / "reactorcore"


# --- reference design --------------------------------------------------------------------------
def test_reference_design_matches_user_specification(reference_scenario: Scenario) -> None:
    d = reference_scenario.design
    assert isinstance(d.shape, Round)
    assert d.shape.D == 0.5 and d.L_active == 0.5
    assert d.R_core_equivalent == pytest.approx(0.25)
    assert "illustrative" in reference_scenario.description


def test_reference_materials_resolve(reference_scenario: Scenario) -> None:
    cards = MaterialLibrary().get_many(reference_scenario.design.material_ids())
    assert set(cards) == {"un", "sic", "beo", "b4c"}


# --- round trip --------------------------------------------------------------------------------
def test_scenario_round_trip_file(reference_scenario: Scenario, tmp_path: Path) -> None:
    path = tmp_path / "s.toml"
    ScenarioFile.save(reference_scenario, path, header="round-trip test")
    again = ScenarioFile.load(path)
    assert again == reference_scenario
    ScenarioFile.save(again, tmp_path / "s2.toml")
    assert (tmp_path / "s2.toml").read_text(encoding="utf-8") == path.read_text(
        encoding="utf-8"
    ).split("\n", 2)[2]


def test_scenario_round_trip_non_default_shapes(reference_scenario: Scenario) -> None:
    for shape in (Rectangular(W=0.6, H=0.4),):
        s = dataclasses.replace(
            reference_scenario,
            design=dataclasses.replace(
                reference_scenario.design, shape=shape, orifice_K=(1.0,) * 6
            ),
            demand=Demand(T0_out=1200.0),
            mission=None,
        )
        assert scenario_from_dict(tomllib.loads(dumps(s.to_dict()))) == s


def test_warm_start_not_serialised(reference_scenario: Scenario) -> None:
    s = dataclasses.replace(reference_scenario, settings=SolverSettings(warm_start=object()))
    d = s.to_dict()
    assert "warm_start" not in d["settings"]
    assert scenario_from_dict(d) == s  # warm_start is excluded from equality


# --- validation --------------------------------------------------------------------------------
def _ref_dict() -> dict[str, Any]:
    with reference_scenario_path().open("rb") as fh:
        return tomllib.load(fh)


def _set(d: dict[str, Any], dotted: str, value: Any) -> dict[str, Any]:
    *head, last = dotted.split(".")
    node = d
    for k in head:
        node = node.setdefault(k, {})
    if value is _DELETE:
        node.pop(last)
    else:
        node[last] = value
    return d


_DELETE = object()


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("demand.T0_out", 1200.0, "exactly one"),
        ("demand.P", _DELETE, "exactly one"),
        ("design.channels.pitch", 0.0035, "web thickness"),
        ("design.fuel.enrichment_cap", 0.2, "exceeds cap"),
        ("design.fuel.coating_thickness", 0.0, "together"),
        ("design.drums.radius", 0.08, "do not fit"),
        ("design.drums.n", 40, "overlap"),
        ("design.drums.theta_deg", 200.0, r"\[0, 180\]"),
        ("design.shape.kind", "hexagon", "kind"),
        ("design.channels.lattice", "triangular", "not one of"),
        ("design.channels.colour", "red", "unknown keys"),
        ("inlet.p0", True, "expected a number"),
        ("inlet.T0", -5.0, "> 0"),
        ("limits.mach_max", 1.0, "< 1"),
        ("settings.relax", 0.0, "relax"),
        ("inlet.composition", {"N2": 0.5}, "sum"),
        ("design.L_active", _DELETE, "required"),
        ("schema_version", 99, "schema_version"),
    ],
)
def test_invalid_inputs_raise_with_path(key: str, value: Any, match: str) -> None:
    with pytest.raises(InputError, match=match):
        scenario_from_dict(_set(_ref_dict(), key, value))


def test_drums_or_rods_required(reference_scenario: Scenario) -> None:
    with pytest.raises(InputError, match="drums or rods"):
        dataclasses.replace(reference_scenario.design, drums=None)


def test_zero_mass_flow_is_not_an_input_error() -> None:
    assert CoreInlet(p0=1e6, T0=600.0, mdot=0.0).mdot == 0.0  # reported as infeasible later


def test_zero_power_is_allowed() -> None:
    assert Demand(P=0.0).P == 0.0


def test_web_check_boundary() -> None:
    ChannelLattice(d_channel=0.003, pitch=0.0038, lattice="hex", web_min=0.0008)  # exactly at limit
    with pytest.raises(InputError):
        ChannelLattice(d_channel=0.003, pitch=0.00379, lattice="hex", web_min=0.0008)


def test_rectangular_aspect_ratio_and_equivalent_radius() -> None:
    r = Rectangular(W=0.8, H=0.4)
    assert r.aspect_ratio == pytest.approx(2.0)
    assert r.equivalent_radius == pytest.approx(math.sqrt(0.32 / math.pi))


def test_material_ids(reference_scenario: Scenario) -> None:
    assert reference_scenario.design.material_ids() == ["b4c", "beo", "sic", "un"]


def test_limits_defaults_are_unset() -> None:
    lim = Limits()
    assert lim.T_fuel_max is None and not lim.shutdown_one_drum_stuck


def test_drums_default_centre_mid_reflector(reference_scenario: Scenario) -> None:
    d = reference_scenario.design
    assert isinstance(d.drums, Drums) and d.drums.center_radius is None
    assert isinstance(d.fuel, FuelSpec) and isinstance(d, CoreDesign)


# --- TOML writer -------------------------------------------------------------------------------
def test_toml_writer_round_trips_awkward_values() -> None:
    data = {
        "s": 'quote " backslash \\ newline \n tab \t unicode µ° ctrl \x01',
        "i": 3,
        "f": 1.0,
        "tiny": 1e-300,
        "neg": -2.5e-5,
        "big": 1.2345678901234567e300,
        "inf": math.inf,
        "ninf": -math.inf,
        "b": False,
        "arr": [1.0, 2.5, 3.0],
        "strs": ["a", "b c"],
        "mixed_tables": [{"a": 1}, {"a": 2}],
        "key with space": 1,
        "t": {"x": 1, "deep": {"y": [0.1, 0.2]}, "empty": {}},
    }
    back = tomllib.loads(dumps(data))
    assert back == data
    assert isinstance(back["f"], float) and isinstance(back["i"], int)
    assert math.isnan(tomllib.loads(dumps({"n": math.nan}))["n"])


def test_toml_writer_rejects_none() -> None:
    with pytest.raises(TypeError):
        dumps({"a": None})


# --- CLI ---------------------------------------------------------------------------------------
def test_cli_validate(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert cli_main(["validate", str(reference_scenario_path())]) == 0
    out = capsys.readouterr().out
    assert "OK" in out and "PLACEHOLDER" in out
    bad = tmp_path / "bad.toml"
    bad.write_text(dumps(_set(_ref_dict(), "design.channels.pitch", 0.0031)), encoding="utf-8")
    assert cli_main(["validate", str(bad)]) == 2
    assert "web thickness" in capsys.readouterr().err


# --- architecture ------------------------------------------------------------------------------
PHYSICS_PACKAGES = ("gas", "materials", "geometry", "th", "neutronics", "coupling", "modes")
FORBIDDEN = ("reactorcore.io", "reactorcore.viz", "reactorcore.cli")


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_physics_never_imports_io_or_plotting() -> None:
    offenders = []
    for pkg in PHYSICS_PACKAGES:
        for f in (SRC / pkg).rglob("*.py") if (SRC / pkg).exists() else []:
            for name in _imports(f):
                if name.startswith(FORBIDDEN) or name.split(".")[0] in ("matplotlib", "plotly"):
                    offenders.append(f"{f.relative_to(SRC)} imports {name}")
    # materials.loader is I/O by design (reads cards), but must still not import the io package
    assert offenders == []


def test_no_print_in_library() -> None:
    offenders = [
        str(f.relative_to(SRC))
        for f in SRC.rglob("*.py")
        if any(
            isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print"
            for n in ast.walk(ast.parse(f.read_text(encoding="utf-8")))
        )
    ]
    assert offenders == []
