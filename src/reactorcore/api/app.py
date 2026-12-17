"""The HTTP API of the local site (FastAPI), plus the built front end as static files.

Routes (JSON unless noted):

=======================  ====================================================================
GET  /api/scenario/reference   the bundled reference scenario
GET  /api/schema               the input forms (:mod:`reactorcore.api.schema`)
POST /api/validate             {scenario} → {ok, error, path}
POST /api/geometry             {scenario} → drawing geometry, no solve
POST /api/evaluate             {scenario} → the result view (cached by scenario)
POST /api/worth-curve          {scenario, n_points} → k(θ) hot and cold
POST /api/sweep                {scenario, x, y} → {id} of a background job
GET  /api/jobs/{id}            job status and progress; DELETE cancels
GET  /api/jobs/{id}/result     the finished job's result
POST /api/scenario/toml        {scenario} → scenario file text (text/plain)
POST /api/scenario/parse       scenario file text → scenario dict
POST /api/export               {scenario} → zip of the result files
=======================  ====================================================================

Invalid scenarios give HTTP 422 with ``{"error": message, "path": dotted key path or null}``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from reactorcore.api.jsonable import to_json
from reactorcore.api.session import Session
from reactorcore.api.views import GeometryView, ResultView
from reactorcore.errors import InputError
from reactorcore.io import ScenarioFile
from reactorcore.model.scenario import Scenario
from reactorcore.modes.sweep import SweepAxis

__all__ = ["create_app"]

_PATH = re.compile(r"^(?:[^:]*\.toml: )?(?P<path>[A-Za-z_][\w]*(?:\.[\w]+)*)(?:\[\d+\])?:")
#: Top-level scenario keys; an error path that starts elsewhere is inside the design.
_TOP = {"inlet", "demand", "design", "limits", "settings", "hot_channel_factors", "mission",
        "name", "description", "schema_version"}  # fmt: skip


def error_path(message: str) -> str | None:
    """The dotted scenario path an InputError message starts with, if any."""
    m = _PATH.match(message)
    if m is None:
        return None
    path = m["path"]
    return path if path.split(".")[0] in _TOP else f"design.{path}"


class ScenarioBody(BaseModel):
    scenario: dict[str, Any]


class WorthBody(ScenarioBody):
    n_points: int = Field(19, ge=3, le=181)


class AxisBody(BaseModel):
    path: str
    values: list[float] = Field(min_length=1, max_length=60)


class SweepBody(ScenarioBody):
    x: AxisBody
    y: AxisBody


def _scenario(session: Session, data: dict[str, Any]) -> Scenario:
    try:
        return session.parse(data)
    except InputError as exc:
        raise HTTPException(422, {"error": str(exc), "path": error_path(str(exc))}) from exc


def create_app(session: Session | None = None, static_dir: Path | None = None) -> FastAPI:
    """The app. ``static_dir``: the built front end (``web/dist``) to serve at ``/``."""
    session = session or Session()
    app = FastAPI(title="reactorcore", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.session = session

    @app.exception_handler(InputError)
    async def input_error(_: Request, exc: InputError) -> JSONResponse:
        return JSONResponse(
            {"detail": {"error": str(exc), "path": error_path(str(exc))}}, status_code=422
        )

    @app.get("/api/scenario/reference")
    def reference() -> dict[str, Any]:
        return ScenarioFile.load(ScenarioFile.reference_path()).to_dict()

    @app.get("/api/schema")
    def schema() -> Any:
        return to_json(session.schema())

    @app.post("/api/validate")
    def validate(body: ScenarioBody) -> dict[str, Any]:
        try:
            session.parse(body.scenario)
        except InputError as exc:
            return {"ok": False, "error": str(exc), "path": error_path(str(exc))}
        return {"ok": True, "error": None, "path": None}

    @app.post("/api/geometry")
    def geometry(body: ScenarioBody) -> Any:
        return to_json(GeometryView(_scenario(session, body.scenario)).to_dict())

    @app.post("/api/evaluate")
    def evaluate(body: ScenarioBody) -> Any:
        scn = _scenario(session, body.scenario)
        return to_json(ResultView(session.evaluate(scn), scn).to_dict())

    @app.post("/api/worth-curve")
    def worth_curve(body: WorthBody) -> Any:
        return session.worth_curve(_scenario(session, body.scenario), body.n_points)

    @app.post("/api/flood")
    def flood(body: ScenarioBody) -> Any:
        return session.flood(_scenario(session, body.scenario))

    @app.post("/api/sweep")
    def sweep(body: SweepBody) -> dict[str, str]:
        scn = _scenario(session, body.scenario)
        x = SweepAxis(body.x.path, tuple(body.x.values))
        y = SweepAxis(body.y.path, tuple(body.y.values))
        return {"id": session.start_sweep(scn, x, y)}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict[str, Any]:
        try:
            return session.jobs.status(job_id)
        except KeyError as exc:
            raise HTTPException(404, "unknown job") from exc

    @app.delete("/api/jobs/{job_id}")
    def job_cancel(job_id: str) -> dict[str, Any]:
        try:
            session.jobs.cancel(job_id)
            return session.jobs.status(job_id)
        except KeyError as exc:
            raise HTTPException(404, "unknown job") from exc

    @app.get("/api/jobs/{job_id}/result")
    def job_result(job_id: str) -> Any:
        try:
            status = session.jobs.status(job_id)
        except KeyError as exc:
            raise HTTPException(404, "unknown job") from exc
        if status["state"] != "done":
            raise HTTPException(409, f"job is {status['state']}")
        return session.jobs.result(job_id)

    @app.post("/api/scenario/toml", response_class=PlainTextResponse)
    def scenario_toml(body: ScenarioBody) -> str:
        return ScenarioFile.dumps(_scenario(session, body.scenario))

    @app.post("/api/scenario/parse")
    def scenario_parse(text: bytes = Body(..., media_type="text/plain")) -> dict[str, Any]:
        return ScenarioFile.loads(text.decode("utf-8"), "scenario file").to_dict()

    @app.post("/api/export")
    def export(body: ScenarioBody) -> Response:
        scn = _scenario(session, body.scenario)
        name = re.sub(r"[^\w.-]+", "_", scn.name) or "scenario"
        return Response(
            session.export_zip(scn),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{name}-result.zip"'},
        )

    if static_dir is not None and static_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def front_end(path: str) -> FileResponse:
            file = (static_dir / path).resolve()
            if path and file.is_file() and static_dir.resolve() in file.parents:
                return FileResponse(file)
            return FileResponse(static_dir / "index.html")

    return app
