"""Shared fixtures."""

from __future__ import annotations

import pytest

from reactorcore.io import ScenarioFile
from reactorcore.model import Scenario
from reactorcore.neutronics.model import CoreNeutronics
from reactorcore.neutronics.xslib import XSLibrary
from tests.neutronics.conftest import build_test_library


@pytest.fixture(scope="session")
def reference_scenario() -> Scenario:
    return ScenarioFile.load(ScenarioFile.reference_path())


@pytest.fixture(scope="session")
def test_library(reference_scenario: Scenario) -> XSLibrary:
    """The synthetic two-group library, calibrated to k = 1 at θ = 90° on the reference design
    at 900 K (see tests/neutronics/conftest.py)."""
    raw = build_test_library()
    model = CoreNeutronics(reference_scenario.design, raw)
    k90 = model.solve(90.0, model.reference_temperatures(900.0)).k
    return build_test_library(fuel_scale=1.0 / k90)
