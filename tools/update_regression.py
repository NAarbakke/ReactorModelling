"""Regenerate the regression record of the reference design::

    PYTHONPATH=src python tools/update_regression.py

Evaluates the bundled reference scenario (coupled, bundled library) and writes
``tests/data/reference_result.toml``. Run it only after an intended change, and review the diff:
the regression test exists to catch unintended ones.
"""

from __future__ import annotations

from pathlib import Path

from reactorcore.io import ScenarioFile
from reactorcore.io.regression import RegressionRecord
from reactorcore.modes import CoreModel

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "tests" / "data" / "reference_result.toml"


def main() -> None:
    scenario = ScenarioFile.load(ScenarioFile.reference_path())
    result = CoreModel(scenario).evaluate()
    note = "reference scenario, coupled evaluate; written by tools/update_regression.py"
    record = RegressionRecord.from_result(result, note)
    old = RegressionRecord.load(RECORD) if RECORD.exists() else None
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    record.save(RECORD)
    print(f"wrote {RECORD}")
    if old is not None:
        for line in old.compare(record, rtol=1e-6) or ["(no change)"]:
            print("  " + line)


if __name__ == "__main__":
    main()
