"""Tabulated drum blend weight w(θ), calibrated against OpenMC (drum worth curve)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from reactorcore.errors import InputError
from reactorcore.io import ScenarioFile
from reactorcore.model.design import CoreDesign, DrumWeightCurve
from reactorcore.model.scenario import Scenario
from reactorcore.neutronics.layout import CoreNeutronicsLayout, drum_weight
from reactorcore.neutronics.model import CoreNeutronics
from reactorcore.neutronics.xslib import XSLibrary

S_CURVE = DrumWeightCurve(
    theta_deg=(0.0, 45.0, 90.0, 135.0, 180.0),
    weight=(0.0, 0.40, 0.75, 0.93, 1.0),
    source="test",
)


def _with_curve(design: CoreDesign, curve: DrumWeightCurve | None) -> CoreDesign:
    assert design.drums is not None
    return dataclasses.replace(design, drums=dataclasses.replace(design.drums, weight_curve=curve))


@pytest.mark.parametrize(
    ("theta", "weight", "match"),
    [
        ((0.0, 180.0), (0.0, 0.9), "w\\(180"),
        ((10.0, 180.0), (0.0, 1.0), "0° to 180°"),
        ((0.0, 90.0, 180.0), (0.0, 0.6), "same length"),
        ((0.0, 90.0, 90.0, 180.0), (0.0, 0.5, 0.6, 1.0), "increasing"),
        ((0.0, 90.0, 180.0), (0.0, 1.1, 1.0), "non-decreasing"),
    ],
)
def test_invalid_curves_are_rejected(
    theta: tuple[float, ...], weight: tuple[float, ...], match: str
) -> None:
    with pytest.raises(InputError, match=match):
        DrumWeightCurve(theta, weight, "test")


def test_curve_passes_through_its_points_and_is_monotone() -> None:
    for t, w in zip(S_CURVE.theta_deg, S_CURVE.weight, strict=True):
        assert S_CURVE(t) == pytest.approx(w)
    fine = np.linspace(0.0, 180.0, 721)
    values = np.array([S_CURVE(t) for t in fine])
    assert np.all(np.diff(values) >= -1e-12)
    assert values.min() >= 0.0
    assert values.max() <= 1.0


def test_without_a_curve_the_cosine_blend_is_used() -> None:
    for t in (0.0, 30.0, 90.0, 150.0, 180.0):
        assert drum_weight(t, None) == pytest.approx(0.5 * (1 - np.cos(np.radians(t))))
    assert drum_weight(90.0, S_CURVE) == pytest.approx(0.75)


def test_layout_blends_the_drum_zones_with_the_curve(reference_scenario: Scenario) -> None:
    design = _with_curve(reference_scenario.design, S_CURVE)
    curved = CoreNeutronicsLayout.from_design(design)
    plain = CoreNeutronicsLayout.from_design(_with_curve(reference_scenario.design, None))
    absorber = "b4c"
    a0, a180 = plain.fractions(0.0)[absorber], plain.fractions(180.0)[absorber]
    w = S_CURVE(90.0)
    expected = (1 - w) * a0 + w * a180
    np.testing.assert_allclose(curved.fractions(90.0)[absorber], expected, atol=1e-15)
    # the end points do not depend on the curve
    np.testing.assert_array_equal(curved.fractions(0.0)[absorber], a0)
    np.testing.assert_array_equal(curved.fractions(180.0)[absorber], a180)


def test_an_s_curve_moves_worth_into_the_first_half_turn(
    reference_scenario: Scenario, test_library: XSLibrary
) -> None:
    def worth_fraction(design: CoreDesign) -> float:
        m = CoreNeutronics(design, test_library)
        T = m.reference_temperatures(900.0)
        k = {t: m.solve(t, T).k for t in (0.0, 90.0, 180.0)}
        rho = {t: (v - 1) / v for t, v in k.items()}
        return (rho[90.0] - rho[0.0]) / (rho[180.0] - rho[0.0])

    assert worth_fraction(_with_curve(reference_scenario.design, S_CURVE)) > worth_fraction(
        _with_curve(reference_scenario.design, None)
    )


def test_curve_round_trips_through_a_scenario_file(
    reference_scenario: Scenario, tmp_path: pytest.TempPathFactory
) -> None:
    scn = dataclasses.replace(
        reference_scenario, design=_with_curve(reference_scenario.design, S_CURVE)
    )
    path = tmp_path / "s.toml"  # type: ignore[operator]
    ScenarioFile.save(scn, path)
    assert ScenarioFile.load(path) == scn


def test_calibration_recovers_a_known_curve(
    reference_scenario: Scenario, test_library: XSLibrary
) -> None:
    """'Reference' k(θ) made by diffusion itself with S_CURVE must calibrate back to S_CURVE."""
    from reactorcore.neutronics.drum_curve import DrumCurveCalibration

    truth = CoreNeutronics(_with_curve(reference_scenario.design, S_CURVE), test_library)
    T = truth.reference_temperatures(900.0)
    k_ref = {t: truth.solve(t, T).k for t in S_CURVE.theta_deg}
    plain = CoreNeutronics(_with_curve(reference_scenario.design, None), test_library)
    curve = DrumCurveCalibration(plain, T).fit(k_ref, source="test")
    assert curve.theta_deg == S_CURVE.theta_deg
    np.testing.assert_allclose(curve.weight, S_CURVE.weight, atol=2e-4)


def test_worth_fractions_run_from_zero_to_one() -> None:
    from reactorcore.neutronics.drum_curve import DrumCurveCalibration

    f = DrumCurveCalibration.worth_fractions({0.0: 0.95, 90.0: 1.0, 180.0: 1.05})
    assert f[0.0] == 0.0
    assert f[180.0] == 1.0
    assert 0.0 < f[90.0] < 1.0
    with pytest.raises(ValueError, match="0° and 180°"):
        DrumCurveCalibration.worth_fractions({0.0: 0.95, 90.0: 1.0})
