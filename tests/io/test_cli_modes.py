"""``reactorcore run --mode capability|sweep|size`` (Phase 4). Prescribed power shape, for speed."""

from __future__ import annotations

import csv
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from reactorcore.cli import main as cli_main
from reactorcore.io import ScenarioFile
from reactorcore.model.scenario import Scenario


@pytest.fixture(scope="module")
def scenario_path(reference_scenario: Scenario, tmp_path_factory: pytest.TempPathFactory) -> Path:
    settings = dataclasses.replace(reference_scenario.settings, power_shape="prescribed")
    path = tmp_path_factory.mktemp("scn") / "prescribed.toml"
    ScenarioFile.save(dataclasses.replace(reference_scenario, settings=settings), path)
    return path


def test_capability_mode_writes_p_max_and_the_result_there(
    scenario_path: Path, tmp_path: Path
) -> None:
    code = cli_main(["run", str(scenario_path), "--mode", "capability", "-o", str(tmp_path)])
    assert code == 0
    text = (tmp_path / "capability.txt").read_text(encoding="utf-8")
    assert "P_max" in text
    data = np.load(tmp_path / "result.npz")
    assert bool(data["feasible"])
    assert float(data["P"]) > 0.0


def test_sweep_mode_writes_the_grids(scenario_path: Path, tmp_path: Path) -> None:
    code = cli_main(
        [
            "run",
            str(scenario_path),
            "--mode",
            "sweep",
            "--x",
            "demand.P=8e6,12e6",
            "--y",
            "inlet.mdot=35,45",
            "-o",
            str(tmp_path),
        ]
    )
    assert code == 0
    data = np.load(tmp_path / "sweep.npz")
    assert data["feasible"].shape == (2, 2)
    np.testing.assert_array_equal(data["x"], [8e6, 12e6])
    assert data["T_fuel_max"].shape == (2, 2)
    with (tmp_path / "sweep.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert {"demand.P", "inlet.mdot", "feasible", "binding", "T_fuel_max"} <= set(rows[0])


def test_size_mode_writes_the_sized_design(scenario_path: Path, tmp_path: Path) -> None:
    code = cli_main(
        [
            "run",
            str(scenario_path),
            "--mode",
            "size",
            "--var",
            "radial_reflector.thickness=0.12:0.2",
            "--n-initial",
            "3",
            "--max-iter",
            "3",
            "-o",
            str(tmp_path),
        ]
    )
    assert code == 0
    sized = ScenarioFile.load(tmp_path / "scenario.toml")
    assert 0.12 <= sized.design.radial_reflector.thickness <= 0.2
    assert "radial_reflector.thickness" in (tmp_path / "size.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "args",
    [
        ["--mode", "sweep", "--x", "demand.P=1e6"],  # no --y
        ["--mode", "sweep", "--x", "demand.P", "--y", "inlet.mdot=1"],  # no values
        ["--mode", "size"],  # no --var
        ["--mode", "size", "--var", "channels.pitch=0.005"],  # no bounds
    ],
)
def test_mode_arguments_are_checked(scenario_path: Path, tmp_path: Path, args: list[str]) -> None:
    assert cli_main(["run", str(scenario_path), *args, "-o", str(tmp_path)]) == 2
