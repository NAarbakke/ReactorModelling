"""Fixtures for the web API: one session on the synthetic two-group library (fast)."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from fastapi.testclient import TestClient

from reactorcore.api import Session, create_app
from reactorcore.model import Scenario
from reactorcore.neutronics.xslib import XSLibrary


@pytest.fixture(scope="module")
def session(test_library: XSLibrary) -> Session:
    return Session(library_override=test_library)


@pytest.fixture(scope="module")
def client(session: Session) -> TestClient:
    return TestClient(create_app(session, static_dir=None))


@pytest.fixture
def reference_dict(reference_scenario: Scenario) -> dict[str, Any]:
    """The reference scenario as the front end sends it (a fresh copy per test)."""
    return copy.deepcopy(reference_scenario.to_dict())


@pytest.fixture
def prescribed_dict(reference_dict: dict[str, Any]) -> dict[str, Any]:
    reference_dict["settings"]["power_shape"] = "prescribed"
    return reference_dict
