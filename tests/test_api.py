"""End-to-end FastAPI integration tests using a zero-dependency ASGI client.

Tests the full stack: FastAPI -> RunManager -> Orchestrator -> SimulationKernel
-> Results -> SQLite Persistence, plus OpenAPI/Swagger documentation and errors.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from fireline.api import create_app


class _ASGIResponse:
    def __init__(self, status_code: int, headers: dict[str, str], body: bytes) -> None:
        self.status_code = status_code
        self.headers = headers
        self.content = body

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))


class _ASGIClient:
    """Minimal offline ASGI caller compatible with FastAPI without requiring httpx."""

    def __init__(self, app: Any) -> None:
        self.app = app

    def request(
        self,
        method: str,
        url: str,
        json_body: Any | None = None,
    ) -> _ASGIResponse:
        async def _send() -> _ASGIResponse:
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
            resp_headers: dict[str, str] = {}
            chunks: list[bytes] = []

            async def receive() -> dict[str, Any]:
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(message: dict[str, Any]) -> None:
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = message["status"]
                    for k, v in message.get("headers", []):
                        resp_headers[k.decode("latin1").lower()] = v.decode("latin1")
                elif message["type"] == "http.response.body":
                    chunks.append(message.get("body", b""))

            await self.app(scope, receive, send)
            return _ASGIResponse(status_code, resp_headers, b"".join(chunks))

        return asyncio.run(_send())

    def get(self, url: str) -> _ASGIResponse:
        return self.request("GET", url)

    def post(self, url: str, json: Any | None = None) -> _ASGIResponse:
        return self.request("POST", url, json_body=json)


@pytest.fixture()
def api_client(tmp_path: Path):
    app = create_app(db_path=str(tmp_path / "test_api.db"))
    client = _ASGIClient(app)
    yield client, app
    if app.state.store is not None:
        app.state.store.close()


def test_health_and_docs(api_client) -> None:
    client, _ = api_client
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["offline_core"] is True

    docs = client.get("/docs")
    assert docs.status_code == 200

    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    paths = openapi.json()["paths"]
    for expected in (
        "/api/health",
        "/api/runs",
        "/api/runs/{run_id}",
        "/api/runs/{run_id}/status",
        "/api/runs/{run_id}/results",
        "/api/runs/{run_id}/pause",
        "/api/runs/{run_id}/resume",
        "/api/runs/{run_id}/cancel",
        "/api/benchmark",
        "/api/mission/compile",
    ):
        assert expected in paths


def test_full_run_lifecycle_and_persistence(api_client) -> None:
    client, app = api_client

    create = client.post(
        "/api/runs",
        json={"scenario": {"seed": 7, "steps": 3}, "policy": "risk_aware"},
    )
    assert create.status_code == 202
    run_id = create.json()["run_id"]

    assert app.state.run_manager.wait_for_run(run_id, timeout=10.0)

    status = client.get(f"/api/runs/{run_id}/status")
    assert status.status_code == 200
    assert status.json()["status"] == "completed"
    assert status.json()["progress"] == 100.0

    summary = client.get(f"/api/runs/{run_id}")
    assert summary.status_code == 200
    assert summary.json()["policy"] == "risk_aware"

    results = client.get(f"/api/runs/{run_id}/results")
    assert results.status_code == 200
    body = results.json()
    assert body["run_id"] == run_id
    assert body["tick"] == 3
    assert body["burned_cells"] >= 1

    metrics = client.get(f"/api/runs/{run_id}/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["count"] == 3

    state = client.get(f"/api/runs/{run_id}/state")
    assert state.status_code == 200
    assert state.json()["tick"] == 3

    history = client.get("/api/runs")
    assert history.status_code == 200
    assert history.json()["count"] >= 1
    assert any(r["run_id"] == run_id for r in history.json()["runs"])

    # Invalid lifecycle controls on completed run return 409 Conflict.
    assert client.post(f"/api/runs/{run_id}/pause").status_code == 409
    assert client.post(f"/api/runs/{run_id}/resume").status_code == 409
    assert client.post(f"/api/runs/{run_id}/cancel").status_code == 409


def test_unknown_run_and_validation_errors(api_client) -> None:
    client, _ = api_client

    assert client.get("/api/runs/missing-id").status_code == 404
    assert client.get("/api/runs/missing-id/status").status_code == 404
    assert client.get("/api/runs/missing-id/results").status_code == 404
    assert client.post("/api/runs/missing-id/pause").status_code == 404
    assert client.post("/api/runs/missing-id/resume").status_code == 404
    assert client.post("/api/runs/missing-id/cancel").status_code == 404

    bad_policy = client.post("/api/runs", json={"policy": "invalid"})
    assert bad_policy.status_code == 422

    bad_extra = client.post("/api/runs", json={"extra_field": 123})
    assert bad_extra.status_code == 422


def test_benchmark_and_mission_compile_endpoints(api_client) -> None:
    client, _ = api_client

    bench = client.post("/api/benchmark", json={"seed": 7, "steps": 2})
    assert bench.status_code == 200
    rows = bench.json()
    assert len(rows) == 3
    assert {r["policy"] for r in rows} == {"freeburn", "greedy", "risk_aware"}

    mission = client.post(
        "/api/mission/compile",
        json={
            "brief_text": "Increase wind speed to 8.0 and add asset A_CLINIC at (26, 46).",
        },
    )
    assert mission.status_code == 200
    data = mission.json()
    assert data["updated_config"]["wind_speed"] == 8.0
    assert "A_CLINIC" in data["updated_config"]["asset_ids"]
