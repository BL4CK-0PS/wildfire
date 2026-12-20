"""FastAPI endpoint tests for NASA FIRMS satellite intelligence routes."""

from __future__ import annotations

import asyncio
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fireline.api import create_app
from fireline.persistence import RunStore
from fireline.satellite import (
    BoundingBox,
    NasaFirmsProvider,
    SatelliteConfig,
    SatelliteService,
)

FAKE_KEY = "super_secret_api_key_for_tests_00"

SAMPLE_CSV = """latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight
11.4125,76.6952,344.2,0.41,0.37,2026-12-19,0900,N,VIIRS,h,2.0NRT,295.0,19.5,D
11.3200,76.7800,331.0,0.49,0.40,2026-12-19,2100,N20,VIIRS,n,2.0NRT,290.2,6.8,N
"""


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


def test_satellite_unconfigured_status_and_refresh(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "unconf.db")
    cfg = SatelliteConfig(api_key=None)
    sat = SatelliteService(store=store, config=cfg)
    app = create_app(store=store, satellite_service=sat)
    client = _Client(app)

    status = client.get("/api/satellite/status")
    assert status.status_code == 200
    body = status.json()
    assert body["api_configured"] is False
    assert body["state"] == "not_configured"
    assert body["state_label"] == "NOT CONFIGURED"
    assert body["observation_count"] == 0

    refresh = client.post("/api/satellite/refresh")
    assert refresh.status_code == 503
    assert refresh.json()["status"] == "not_configured"
    store.close()


def test_satellite_full_refresh_query_and_no_secret_leak(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "sat_api.db")
    cfg = SatelliteConfig(
        api_key=FAKE_KEY,
        sources=("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT"),
        bbox=BoundingBox(76.45, 11.15, 76.95, 11.55),
    )

    def mock_http(url: str, timeout: float):
        assert FAKE_KEY in url
        if "VIIRS_SNPP_NRT" in url:
            return 200, SAMPLE_CSV.splitlines()[0] + "\n" + SAMPLE_CSV.splitlines()[1] + "\n", {}
        return 200, SAMPLE_CSV.splitlines()[0] + "\n" + SAMPLE_CSV.splitlines()[2] + "\n", {}

    fixed_now = datetime(2026, 12, 19, 22, 0, tzinfo=timezone.utc)
    sat = SatelliteService(
        store=store,
        config=cfg,
        provider=NasaFirmsProvider(cfg, http_get=mock_http),
        now_fn=lambda: fixed_now,
    )
    app = create_app(store=store, satellite_service=sat)
    client = _Client(app)

    # OpenAPI registers all 3 satellite routes.
    openapi = client.get("/openapi.json").json()
    for p in ("/api/satellite/status", "/api/satellite/observations", "/api/satellite/refresh"):
        assert p in openapi["paths"]

    refresh = client.post("/api/satellite/refresh")
    assert refresh.status_code == 200
    rbody = refresh.json()
    assert rbody["status"] == "ok"
    assert rbody["total_inserted"] == 2
    assert FAKE_KEY not in json.dumps(rbody)

    # Second refresh deduplicates cleanly.
    refresh2 = client.post("/api/satellite/refresh")
    assert refresh2.status_code == 200
    assert refresh2.json()["total_inserted"] == 0
    assert refresh2.json()["total_duplicates"] == 2

    status = client.get("/api/satellite/status")
    assert status.status_code == 200
    sb = status.json()
    assert sb["provider_reachable"] is True
    assert sb["observation_count"] == 2
    assert sb["state"] == "recent"
    assert sb["state_label"] == "RECENT PASS"
    assert "LIVE" not in sb["state_label"]
    assert FAKE_KEY not in json.dumps(sb)

    # Query all observations
    obs = client.get("/api/satellite/observations?limit=10")
    assert obs.status_code == 200
    assert obs.json()["count"] == 2

    # Bbox + hours + satellite filtering
    filtered = client.get(
        "/api/satellite/observations?west=76.6&south=11.38&east=76.75&north=11.5&hours=24&satellite=N&limit=10"
    )
    assert filtered.status_code == 200
    fb = filtered.json()
    assert fb["count"] == 1
    assert fb["observations"][0]["satellite"] == "N"

    # Invalid query params return 422
    assert client.get("/api/satellite/observations?west=76.5").status_code == 422
    assert client.get("/api/satellite/observations?west=77&south=11&east=76&north=12").status_code == 422
    assert client.get("/api/satellite/observations?limit=5000").status_code == 422
    assert client.post("/api/satellite/refresh", json={"sources": ["INVALID_SRC"]}).status_code == 422
    assert client.post("/api/satellite/refresh", json={"west": 76.5}).status_code == 422
    assert client.post("/api/satellite/refresh", json={"day_range": 6}).status_code == 422
    store.close()


def test_satellite_refresh_partial_failure_and_busy_conflict(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "sat_err.db")
    cfg = SatelliteConfig(
        api_key=FAKE_KEY,
        sources=("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT"),
        max_retries=0,
    )

    def partial_http(url: str, timeout: float):
        if "VIIRS_SNPP_NRT" in url:
            return 200, SAMPLE_CSV.splitlines()[0] + "\n", {}  # valid empty
        return 500, f"server error {FAKE_KEY}", {}

    sat = SatelliteService(store=store, config=cfg, provider=NasaFirmsProvider(cfg, http_get=partial_http))
    app = create_app(store=store, satellite_service=sat)
    client = _Client(app)

    res = client.post("/api/satellite/refresh")
    assert res.status_code == 207
    assert res.json()["status"] == "partial"
    assert FAKE_KEY not in json.dumps(res.json())

    # Test 409 Conflict when refresh is already running.
    entered = threading.Event()
    release = threading.Event()

    def slow_http(url: str, timeout: float):
        entered.set()
        release.wait(timeout=5.0)
        return 200, SAMPLE_CSV.splitlines()[0] + "\n", {}

    cfg_slow = SatelliteConfig(api_key=FAKE_KEY, sources=("VIIRS_SNPP_NRT",))
    sat_slow = SatelliteService(store=store, config=cfg_slow, provider=NasaFirmsProvider(cfg_slow, http_get=slow_http))
    app_slow = create_app(store=store, satellite_service=sat_slow)
    client_slow = _Client(app_slow)

    t = threading.Thread(target=lambda: sat_slow.refresh())
    t.start()
    assert entered.wait(timeout=2.0)

    busy_resp = client_slow.post("/api/satellite/refresh")
    assert busy_resp.status_code == 409
    assert busy_resp.json()["status"] == "busy"

    release.set()
    t.join(timeout=5.0)
    store.close()
