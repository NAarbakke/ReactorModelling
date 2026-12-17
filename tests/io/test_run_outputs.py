"""``reactorcore run``: the files it writes, and that they reproduce the API result."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from reactorcore.cli import main as cli_main
from reactorcore.io import ResultWriter, ScenarioFile
from reactorcore.model.scenario import Scenario
from reactorcore.modes import CoreModel
from reactorcore.results import CoreResult


@pytest.fixture(scope="module")
def api_result(reference_scenario: Scenario) -> CoreResult:
    return CoreModel(reference_scenario).evaluate()


@pytest.fixture(scope="module")
def cli_outdir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("run")
    code = cli_main(["run", str(ScenarioFile.reference_path()), "-o", str(out)])
    assert code in (0, 1)  # 1 = solved but infeasible
    return out


def test_run_writes_the_planned_files(cli_outdir: Path) -> None:
    for name in ("result.npz", "margins.csv", "profiles.csv", "summary.txt", "scenario.toml"):
        assert (cli_outdir / name).is_file(), name


def test_cli_result_reproduces_the_api_result(cli_outdir: Path, api_result: CoreResult) -> None:
    data = np.load(cli_outdir / "result.npz")
    np.testing.assert_array_equal(data["profiles.T_fuel_max"], api_result.profiles.T_fuel_max)
    np.testing.assert_array_equal(data["profiles.p"], api_result.profiles.p)
    np.testing.assert_array_equal(data["exit.T0_rings"], api_result.exit.T0_rings)
    assert float(data["P"]) == api_result.P
    assert list(data["profiles.labels"]) == api_result.profiles.labels


def test_result_npz_carries_the_neutronics_fields(cli_outdir: Path, api_result: CoreResult) -> None:
    """Spec "Fields": power density, flux per group and fuel temperature on the R-Z mesh; and
    the drum angle, k and reactivity outputs."""
    data = np.load(cli_outdir / "result.npz")
    c, rep = api_result.coupled, api_result.neutronics
    assert c is not None
    assert rep is not None
    shape = c.neutronics.layout.mesh.shape
    assert data["neutronics.power_density"].shape == shape
    np.testing.assert_array_equal(data["neutronics.power_density"], c.power_density())
    assert data["neutronics.flux"].shape == (rep.group_edges_eV.size - 1, *shape)
    np.testing.assert_array_equal(data["neutronics.T_fuel"], c.temperatures.fuel)
    assert data["neutronics.r_edges"].size == shape[1] + 1
    assert data["neutronics.z_edges"].size == shape[0] + 1
    assert float(data["neutronics.theta_critical_deg"]) == c.theta_deg
    assert float(data["neutronics.k"]) == c.k
    assert float(data["neutronics.excess_reactivity_pcm"]) == rep.excess_reactivity_pcm
    np.testing.assert_array_equal(data["neutronics.leakage_per_group"], rep.leakage_per_group)


def test_summary_reports_the_coupled_state(cli_outdir: Path, api_result: CoreResult) -> None:
    text = (cli_outdir / "summary.txt").read_text(encoding="utf-8")
    assert api_result.coupled is not None
    assert f"drum angle {api_result.coupled.theta_deg:.2f} deg" in text
    assert "shutdown margin" in text
    assert "temperature coefficient" in text


def test_margins_csv_matches_the_result(cli_outdir: Path, api_result: CoreResult) -> None:
    with (cli_outdir / "margins.csv").open(encoding="utf-8") as fh:
        rows = {r["name"]: r for r in csv.DictReader(fh)}
    assert set(rows) == set(api_result.margins)
    for name, m in api_result.margins.items():
        assert float(rows[name]["value"]) == pytest.approx(m.value, rel=1e-12)
        assert rows[name]["binding"] == str(m.binding)


def test_profiles_csv_has_one_row_per_channel_and_node(
    cli_outdir: Path, api_result: CoreResult
) -> None:
    with (cli_outdir / "profiles.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    prof = api_result.profiles
    assert len(rows) == len(prof.labels) * prof.z.size
    assert {"channel", "z", "T0", "T_fuel_max", "M"} <= set(rows[0])


def test_summary_names_feasibility_and_binding_limit(
    cli_outdir: Path, api_result: CoreResult
) -> None:
    text = (cli_outdir / "summary.txt").read_text(encoding="utf-8")
    assert ("FEASIBLE" in text) or ("INFEASIBLE" in text)
    assert f"binding: {api_result.binding}" in text


def test_saved_scenario_reloads_identically(cli_outdir: Path, reference_scenario: Scenario) -> None:
    assert ScenarioFile.load(cli_outdir / "scenario.toml") == reference_scenario


def test_writer_handles_a_result_without_a_solution(
    reference_scenario: Scenario, tmp_path: Path
) -> None:
    import dataclasses

    scn = dataclasses.replace(
        reference_scenario, inlet=dataclasses.replace(reference_scenario.inlet, mdot=0.0)
    )
    ResultWriter().write(CoreModel(scn).evaluate(), tmp_path, scn)
    assert "no coolant flow" in (tmp_path / "summary.txt").read_text(encoding="utf-8")


def test_outputs_carry_the_mission_burnup(cli_outdir: Path, api_result: CoreResult) -> None:
    burnup = api_result.neutronics.burnup
    assert burnup is not None
    with np.load(cli_outdir / "result.npz") as z:
        assert np.allclose(z["neutronics.burnup.delta_rho_pcm"], burnup.delta_rho_pcm)
        assert float(z["neutronics.burnup.allowance_pcm"]) == pytest.approx(burnup.allowance_pcm)
        assert "neutronics.burnup" not in z.files
    summary = (cli_outdir / "summary.txt").read_text(encoding="utf-8")
    assert "Mission burnup" in summary and "xenon" in summary
