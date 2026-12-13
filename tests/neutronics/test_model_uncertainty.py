"""The diffusion-vs-OpenMC gaps are reported with every coupled result, not calibrated away."""

from __future__ import annotations

from reactorcore.errors import Severity, WarningCode
from reactorcore.neutronics.uncertainty import CrossCheckRecord


def test_the_record_holds_the_phase3_crosscheck() -> None:
    rec = CrossCheckRecord.reference()
    assert rec.theta_deg == (0.0, 90.0, 180.0)
    assert rec.k_openmc == (0.93924, 0.99294, 1.05252)
    assert rec.k_diffusion[0] == 0.92834
    assert rec.source  # where the numbers come from
    assert round(rec.drum_worth_ratio, 2) == 0.75  # diffusion / OpenMC total worth


def test_warnings_state_the_gaps_and_what_they_bias() -> None:
    warnings = CrossCheckRecord.reference().warnings()
    assert {w.code for w in warnings} == {WarningCode.MODEL_UNCERTAINTY}
    assert all(w.severity is Severity.WARNING for w in warnings)
    text = " ".join(w.message for w in warnings)
    assert "drum worth" in text and "25 %" in text  # total worth low
    assert "-1 250" in text and "-4 119" in text  # k gap, drums in and out
    assert "shutdown margin" in text and "optimistic" in text
    assert "outer fuel row" in text and "non-conservative" in text  # edge spike
