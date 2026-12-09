"""Shared fixtures."""

from __future__ import annotations

import pytest

from reactorcore.io import ScenarioFile
from reactorcore.model import Scenario


@pytest.fixture(scope="session")
def reference_scenario() -> Scenario:
    return ScenarioFile.load(ScenarioFile.reference_path())
