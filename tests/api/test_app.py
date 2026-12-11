"""HTTP round trips through the FastAPI app (synthetic library, so coupled runs are quick)."""

from __future__ import annotations

import io
import time
import zipfile
from typing import Any

from fastapi.testclient import TestClient


def _wait_job(client: TestClient, job_id: str, timeout: float = 120.0) -> dict[str, Any]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        status = client.get(f"/api/jobs/{job_id}").json()
        if status["state"] not in ("queued", "running"):
            return status
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_reference_scenario_and_schema(client: TestClient) -> None:
    ref = client.get("/api/scenario/reference").json()
    assert ref["design"]["shape"]["kind"] == "round"
    schema = client.get("/api/schema").json()
    assert any(g["id"] == "drums" for g in schema["groups"])


def test_validate_reports_the_offending_path(
    client: TestClient, reference_dict: dict[str, Any]
) -> None:
    assert client.post("/api/validate", json={"scenario": reference_dict}).json() == {
        "ok": True,
        "error": None,
        "path": None,
    }
    reference_dict["design"]["channels"]["pitch"] = 0.001  # smaller than the channel
    out = client.post("/api/validate", json={"scenario": reference_dict}).json()
    assert out["ok"] is False
    assert out["path"] is not None and out["path"].startswith("design")


def test_geometry_endpoint(client: TestClient, reference_dict: dict[str, Any]) -> None:
    reference_dict["design"]["drums"]["theta_deg"] = 30.0
    geo = client.post("/api/geometry", json={"scenario": reference_dict}).json()
    assert geo["drums"]["theta_deg"] == 30.0


def test_evaluate_prescribed(client: TestClient, prescribed_dict: dict[str, Any]) -> None:
    out = client.post("/api/evaluate", json={"scenario": prescribed_dict}).json()
    assert out["summary"]["power_shape"] == "prescribed"
    assert out["rz"] is None


def test_evaluate_coupled_is_cached(client: TestClient, reference_dict: dict[str, Any]) -> None:
    reference_dict.pop("mission")
    first = client.post("/api/evaluate", json={"scenario": reference_dict}).json()
    t0 = time.perf_counter()
    second = client.post("/api/evaluate", json={"scenario": reference_dict}).json()
    assert time.perf_counter() - t0 < 1.0
    assert second == first
    assert first["neutronics"]["theta_critical_deg"] is not None


def test_invalid_scenario_is_a_422_with_the_path(
    client: TestClient, reference_dict: dict[str, Any]
) -> None:
    reference_dict["design"]["unknown_key"] = 1
    r = client.post("/api/evaluate", json={"scenario": reference_dict})
    assert r.status_code == 422
    assert "unknown_key" in r.json()["detail"]["error"]


def test_worth_curve(client: TestClient, reference_dict: dict[str, Any]) -> None:
    out = client.post("/api/worth-curve", json={"scenario": reference_dict, "n_points": 5}).json()
    assert out["theta_deg"] == [0.0, 45.0, 90.0, 135.0, 180.0]
    assert len(out["k_hot"]) == 5 and len(out["k_cold"]) == 5
    assert out["theta_critical_deg"] is not None


def test_sweep_job(client: TestClient, prescribed_dict: dict[str, Any]) -> None:
    body = {
        "scenario": prescribed_dict,
        "x": {"path": "inlet.mdot", "values": [35.0, 45.0]},
        "y": {"path": "demand.P", "values": [1.0e7, 1.4e7]},
    }
    job = client.post("/api/sweep", json=body).json()
    status = _wait_job(client, job["id"])
    assert status["state"] == "done", status
    res = client.get(f"/api/jobs/{job['id']}/result").json()
    assert res["x"]["values"] == [35.0, 45.0]
    assert len(res["feasible"]) == 2 and len(res["feasible"][0]) == 2
    assert set(res["outputs"]) >= {"T_fuel_max", "dp0_over_p0", "binding_margin"}


def test_scenario_toml_round_trip(client: TestClient, reference_dict: dict[str, Any]) -> None:
    text = client.post("/api/scenario/toml", json={"scenario": reference_dict}).text
    assert "[design.drums]" in text
    back = client.post("/api/scenario/parse", content=text.encode()).json()
    assert back == reference_dict


def test_export_zip(client: TestClient, prescribed_dict: dict[str, Any]) -> None:
    r = client.post("/api/export", json={"scenario": prescribed_dict})
    assert r.headers["content-type"] == "application/zip"
    names = set(zipfile.ZipFile(io.BytesIO(r.content)).namelist())
    assert {"result.npz", "margins.csv", "summary.txt", "profiles.csv", "scenario.toml"} <= names
