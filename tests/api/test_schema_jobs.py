"""The input schema the forms are built from, and the background job runner."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from reactorcore.api.jobs import JobCancelledError, JobManager
from reactorcore.api.schema import InputSchema
from reactorcore.model import Scenario


def _lookup(data: dict[str, Any], path: str) -> Any:
    for part in path.split("."):
        data = data[part]
    return data


def test_every_schema_field_exists_in_the_scenario(reference_scenario: Scenario) -> None:
    schema = InputSchema.build(["un", "sic", "beo", "b4c", "uo2"], ["un", "sic", "beo", "b4c"])
    data = reference_scenario.to_dict()
    seen = set()
    for group in schema.groups:
        for f in group.fields:
            assert f.path not in seen, f.path
            seen.add(f.path)
            if group.optional is not None and _absent(data, group.optional):
                continue
            if f.when is not None:  # e.g. shape.side only for a square core
                key, value = f.when
                if _lookup(data, key) != value:
                    continue
            if f.nullable and _absent(data, f.path):
                continue  # null values are left out of the dict (TOML has no null)
            _lookup(data, f.path)  # raises KeyError if the schema is out of date


def _absent(data: dict[str, Any], path: str) -> bool:
    try:
        _lookup(data, path)
    except KeyError:
        return True
    return False


def test_design_groups_follow_the_data_model() -> None:
    schema = InputSchema.build(["un", "sic", "beo", "b4c"], ["un", "sic", "beo", "b4c"])
    names = [g.id for g in schema.groups]
    for a, b in [("shape", "channels"), ("channels", "fuel"), ("fuel", "radial_reflector")]:
        assert names.index(a) < names.index(b)
    assert {"operating_point", "drums", "limits", "settings"} <= set(names)


def test_materials_without_cross_sections_are_flagged() -> None:
    schema = InputSchema.build(["un", "uo2", "sic"], ["un", "sic"])
    fuel = next(f for g in schema.groups for f in g.fields if f.path == "design.fuel.material")
    opts = {o.value: o for o in fuel.options or []}
    assert opts["un"].needs_prescribed is False
    assert opts["uo2"].needs_prescribed is True


def test_scales_convert_si_to_display_units() -> None:
    schema = InputSchema.build(["un"], ["un"])
    d = next(f for g in schema.groups for f in g.fields if f.path == "design.channels.d_channel")
    assert d.unit == "mm" and d.scale == 1e3


# --- jobs --------------------------------------------------------------------------------------
def _wait(jobs: JobManager, job_id: str, state: str, timeout: float = 5.0) -> dict[str, Any]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        status = jobs.status(job_id)
        if status["state"] == state:
            return status
        time.sleep(0.01)
    raise AssertionError(f"job stayed {jobs.status(job_id)['state']}")


def test_job_reports_progress_and_result() -> None:
    jobs = JobManager()

    def work(progress: Any) -> dict[str, int]:
        for i in range(3):
            progress(i + 1, 3)
        return {"answer": 42}

    job_id = jobs.submit("demo", work)
    status = _wait(jobs, job_id, "done")
    assert status["progress"] == [3, 3]
    assert jobs.result(job_id) == {"answer": 42}


def test_job_failure_is_reported_not_raised() -> None:
    jobs = JobManager()

    def work(progress: Any) -> None:
        raise ValueError("boom")

    status = _wait(jobs, jobs.submit("demo", work), "failed")
    assert "boom" in status["error"]


def test_cancel_stops_a_running_job_at_its_next_progress_call() -> None:
    jobs = JobManager()
    started = threading.Event()

    def work(progress: Any) -> None:
        started.set()
        for i in range(1000):
            progress(i, 1000)
            time.sleep(0.005)

    job_id = jobs.submit("demo", work)
    assert started.wait(2)
    jobs.cancel(job_id)
    _wait(jobs, job_id, "cancelled")
    with pytest.raises(KeyError):
        jobs.status("nope")
    assert issubclass(JobCancelledError, Exception)
