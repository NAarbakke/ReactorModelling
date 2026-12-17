"""The ``reactorcore serve`` command (uvicorn is stubbed out)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from reactorcore.cli import CommandLine


def test_serve_builds_the_app_and_binds_to_localhost(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import uvicorn

    calls: dict[str, Any] = {}

    def fake_run(app: Any, host: str, port: int, **kw: Any) -> None:
        calls.update(app=app, host=host, port=port)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>t</title>", encoding="utf-8")
    out = io.StringIO()
    code = CommandLine(out=out).run(
        ["serve", "--port", "9123", "--static", str(dist), "--no-browser", "--no-warmup"]
    )
    assert code == 0
    assert calls["host"] == "127.0.0.1" and calls["port"] == 9123
    paths = {getattr(r, "path", "") for r in calls["app"].routes}
    assert "/api/evaluate" in paths
    assert "http://127.0.0.1:9123" in out.getvalue()


def test_serve_without_a_built_front_end_still_serves_the_api(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, host, port, **kw: None)
    out = io.StringIO()
    code = CommandLine(out=out).run(
        ["serve", "--static", str(tmp_path / "missing"), "--no-browser", "--no-warmup"]
    )
    assert code == 0
    assert "npm run build" in out.getvalue()
