"""Integration tests for the complete live simulation lifecycle and frame persistence."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fireline.api import create_app
from fireline.application import RunManager
from fireline.persistence import RunStore


class _Resp:
    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
        self.content = body

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))


class _Client:
    def __init__(self, app: Any) -> None:
        self.app = app

    def request(self, method: str, url: str, json_body: Any | None = None) -> _Resp:
        async def _send() -> _Resp:
            parts = urlsplit(url)
            body = b""
            headers = []
            if json_body is not None:
                body = json.dumps(json_body).encode("utf-8")
                headers.append((b"content-type", b"application/json"))
                headers.append((b"content-length", str(len(body)).encode("ascii")))
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method.upper(),
                "scheme": "http",
                "path": parts.path,
                "raw_path": parts.path.encode("ascii"),
                "query_string": parts.query.encode("ascii"),
                "headers": headers,
                "client": ("127.0.0.1", 50000),
                "server": ("testserver", 80),
            }
            sent = False
            status_code = 500
            chunks: list[bytes] = []

            async def receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(msg):
                nonlocal status_code
                if msg["type"] == "http.response.start":
                    status_code = msg["status"]
                elif msg["type"] == "http.response.body":
                    chunks.append(msg.get("body", b""))

            await self.app(scope, receive, send)
            return _Resp(status_code, b"".join(chunks))

        return asyncio.run(_send())

    def get(self, url: str) -> _Resp:
        return self.request("GET", url)

    def post(self, url: str, json: Any | None = None) -> _Resp:
        return self.request("POST", url, json_body=json)


def test_created_step_reset_start_and_frame_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "live_sim.db"
    app = create_app(db_path=str(db_path))
    client = _Client(app)

    create = client.post(
        "/api/runs",
        json={
            "scenario": {"seed": 7, "steps": 4},
            "policy": "risk_aware",
            "auto_start": False,
        },
    )
    assert create.status_code == 202
    run_id = create.json()["run_id"]
    assert create.json()["status"] == "created"

    # Initial tick-0 frame persisted immediately with full 64x64 layers.
    f0 = client.get(f"/api/runs/{run_id}/frames?from_tick=0&include_grids=true")
    assert f0.status_code == 200
    f0_body = f0.json()
    assert f0_body["count"] == 1
    assert f0_body["frames"][0]["tick"] == 0
    assert len(f0_body["frames"][0]["layers"]["burn_state"]) == 64 * 64

    # Step 1 tick deterministically from 'created'.
    s1 = client.post(f"/api/runs/{run_id}/step")
    assert s1.status_code == 200
    s1_body = s1.json()
    assert s1_body["tick"] == 1
    assert s1_body["metrics"]["sim_minutes"] == 10.0

    # Reset back to tick 0 and step again — must match s1 deterministically!
    rst = client.post(f"/api/runs/{run_id}/reset")
    assert rst.status_code == 200
    assert rst.json()["tick"] == 0
    assert rst.json()["status"] == "created"

    s1_again = client.post(f"/api/runs/{run_id}/step")
    assert s1_again.status_code == 200
    assert s1_again.json()["metrics"]["burned_cells"] == s1_body["metrics"]["burned_cells"]
    assert s1_again.json()["metrics"]["active_cells"] == s1_body["metrics"]["active_cells"]
    assert s1_again.json()["layers"]["burn_state"] == s1_body["layers"]["burn_state"]

    # Now start background execution to completion.
    started = client.post(f"/api/runs/{run_id}/start")
    assert started.status_code == 200
    assert app.state.run_manager.wait_for_run(run_id, timeout=10.0)

    # Cannot step or restart completed run -> 409 Conflict.
    assert client.post(f"/api/runs/{run_id}/step").status_code == 409
    assert client.post(f"/api/runs/{run_id}/start").status_code == 409

    # All 5 frames (ticks 0..4) persisted in SQLite.
    all_frames = client.get(f"/api/runs/{run_id}/frames?from_tick=0&include_grids=false")
    assert all_frames.status_code == 200
    assert all_frames.json()["total_frames"] == 5
    assert [f["tick"] for f in all_frames.json()["frames"]] == [0, 1, 2, 3, 4]

    # Close and reopen DB: frames still readable after backend restart!
    app.state.store.close()
    app2 = create_app(db_path=str(db_path))
    client2 = _Client(app2)
    persisted = client2.get(f"/api/runs/{run_id}/frames?from_tick=2&include_grids=true")
    assert persisted.status_code == 200
    assert [f["tick"] for f in persisted.json()["frames"]] == [2, 3, 4]
    app2.state.store.close()


def test_interrupted_runs_reconciled_on_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "restart.db"
    store = RunStore(db_path)
    store.save_run(
        run_id="stale-running-1",
        scenario_id="sc",
        config_hash="h",
        scenario_config={"seed": 7, "steps": 10},
        policy="risk_aware",
        status="running",
        current_tick=3,
        total_ticks=10,
        progress=30.0,
        created_at="2026-12-19T12:00:00+00:00",
    )
    store.close()

    reopened = RunStore(db_path)
    RunManager(store=reopened)
    row = reopened.get_run("stale-running-1")
    assert row is not None
    assert row["status"] == "failed"
    assert "restart" in (row["error"] or "").lower()
    reopened.close()
