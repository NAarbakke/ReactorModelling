"""The flooding route and the shaft in the geometry view, on the real library."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from reactorcore.api import Session, create_app
from reactorcore.cli import CommandLine
from reactorcore.io import ScenarioFile


@pytest.fixture(scope="module")
def real_client() -> TestClient:
    return TestClient(create_app(Session(), static_dir=None))


def test_flooded_reference_core_goes_critical(
    real_client: TestClient, reference_dict: dict[str, Any]
) -> None:
    res = real_client.post("/api/flood", json={"scenario": reference_dict})
    assert res.status_code == 200
    body = res.json()
    drums_in = next(s for s in body["states"] if s["name"] == "drums in")
    assert drums_in["k_dry"] == pytest.approx(0.930, abs=0.003)
    assert drums_in["k_flooded"] == pytest.approx(1.31, abs=0.02)
    assert body["can_be_held"] is False
    assert body["drums"]["theta_critical_flooded_deg"] is None


def test_geometry_and_schema_know_the_shaft(
    client: TestClient, reference_dict: dict[str, Any]
) -> None:
    reference_dict["design"]["shaft"] = {"diameter": 0.06, "material": "sic"}
    geo = client.post("/api/geometry", json={"scenario": reference_dict}).json()
    assert geo["shaft"] == {"radius": 0.03, "material": "sic"}
    assert geo["th_ring_edges"][0] == pytest.approx(0.03)
    groups = {g["id"] for g in client.get("/api/schema").json()["groups"]}
    assert {"shaft", "flooding"} <= groups


def test_cli_flood_mode(tmp_path: Any) -> None:
    path = str(ScenarioFile.reference_path())
    assert CommandLine().run(["run", path, "--mode", "flood", "-o", str(tmp_path)]) == 1
    assert "drums in" in (tmp_path / "flood.txt").read_text(encoding="utf-8")
    assert (tmp_path / "flood.csv").read_text(encoding="utf-8").startswith("curve,x,k")
