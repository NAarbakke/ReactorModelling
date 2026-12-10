"""Regression test on the reference design (spec Phase 4): the coupled result must reproduce the
stored record ``tests/data/reference_result.toml``.

After an intended change (new library, physics fix), regenerate the record with
``PYTHONPATH=src python tools/update_regression.py`` and review the diff.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from reactorcore.io.regression import RegressionRecord
from reactorcore.model.scenario import Scenario
from reactorcore.modes import CoreModel

RECORD = Path(__file__).parent / "data" / "reference_result.toml"


def test_record_round_trips(tmp_path: Path) -> None:
    rec = RegressionRecord({"k": 1.0, "binding": "T_fuel_max", "theta_deg": 93.2}, "lib", "x")
    path = tmp_path / "r.toml"
    rec.save(path)
    assert RegressionRecord.load(path) == rec


def test_compare_names_the_quantities_that_moved() -> None:
    ref = RegressionRecord({"k": 1.0, "binding": "a", "T": 1000.0}, "lib", "x")
    new = RegressionRecord({"k": 1.0 + 1e-9, "binding": "b", "T": 1001.0}, "lib", "x")
    diffs = ref.compare(new, rtol=1e-6)
    assert [d.split(":")[0] for d in diffs] == ["binding", "T"]


@pytest.mark.slow
def test_reference_design_reproduces_the_stored_result(reference_scenario: Scenario) -> None:
    stored = RegressionRecord.load(RECORD)
    result = CoreModel(reference_scenario).evaluate()
    new = RegressionRecord.from_result(result, stored.note)
    assert new.library == stored.library, "library changed: regenerate the record"
    # 1e-5: the Picard tolerance (1e-4 on the shape) bounds reproducibility across platforms
    assert stored.compare(new, rtol=1e-5) == []
