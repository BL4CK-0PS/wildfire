"""Unit and API tests for Open-Meteo weather integration (mocked HTTP)."""

from __future__ import annotations

import asyncio
import json
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fireline.api import create_app
from fireline.persistence import RunStore
from fireline.weather import WeatherConfig, WeatherService

SAMPLE_OPEN_METEO = {
    "current": {
        "time": "2026-12-19T22:30",
        "temperature_2m": 14.2,
        "relative_humidity_2m": 78,
        "precipitation": 0.0,
        "wind_speed_10m": 2.4,
        "wind_direction_10m": 85,
    },
    "hourly": {
        "time": ["2026-12-19T22:00", "2026-12-19T23:00", "2026-12-20T00:00"],
        "temperature_2m": [14.5, 13.8, 13.2],
        "relative_humidity_2m": [76, 80, 82],
        "precipitation": [0.0, 0.2, 0.0],
        "wind_speed_10m": [2.5, 2.1, 1.9],
        "wind_direction_10m": [80, 90, 95],
    },
}


class _Resp:
    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
        self.content = body

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))


class _Client:
    def __init__(self, app: Any) -> None:
        self.app = app

    def request(self, method: str, url: str) -> _Resp:
        async def _send() -> _Resp:
            parts = urlsplit(url)
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method.upper(),
                "scheme": "http",
                "path": parts.path,
                "raw_path": parts.path.encode("ascii"),
                "query_string": parts.query.encode("ascii"),
                "headers": [],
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
                    return {"type": "http.request", "body": b"", "more_body": False}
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

    def post(self, url: str) -> _Resp:
        return self.request("POST", url)


def test_weather_refresh_cache_freshness_and_offline(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "wx.db")
    now = [datetime(2026, 12, 19, 23, 0, tzinfo=timezone.utc)]
    cfg = WeatherConfig(latitude=11.4102, longitude=76.6950)
    wx = WeatherService(
        store=store,
        config=cfg,
        http_get_json=lambda url, t: SAMPLE_OPEN_METEO,
        now_fn=lambda: now[0],
    )
    app = create_app(store=store, weather_service=wx)
    client = _Client(app)

    # Initially empty
    s0 = client.get("/api/weather/status").json()
    assert s0["state"] == "no_data"
    assert s0["current"] is None

    # Refresh succeeds and separates observed vs forecast
    ref = client.post("/api/weather/refresh")
    assert ref.status_code == 200
    assert ref.json()["observed_count"] == 1
    assert ref.json()["forecast_count"] == 3

    cur = client.get("/api/weather/current").json()
    assert cur["state"] == "recent"
    assert cur["current"]["temperature_c"] == 14.2
    assert cur["current"]["wind_speed_ms"] == 2.4
    assert cur["current"]["record_kind"] == "observed"
    assert len(cur["forecast"]) >= 1
    assert all(r["record_kind"] == "forecast" for r in cur["forecast"])

    # Advance clock by 4h -> DELAYED; by 10h -> STALE
    now[0] = datetime(2026, 12, 20, 3, 0, tzinfo=timezone.utc)
    assert client.get("/api/weather/current").json()["state"] == "delayed"
    now[0] = datetime(2026, 12, 20, 9, 0, tzinfo=timezone.utc)
    assert client.get("/api/weather/current").json()["state"] == "stale"

    # Network failure reports OFFLINE cleanly without erasing cached observation
    def fail_http(url: str, t: float):
        raise urllib.error.URLError("down")

    wx_fail = WeatherService(store=store, config=cfg, http_get_json=fail_http, now_fn=lambda: now[0])
    res_fail = wx_fail.refresh()
    assert res_fail["status"] == "failed"
    st_fail = wx_fail.get_current()
    assert st_fail["state"] == "offline"
    assert st_fail["provider_reachable"] is False
    assert st_fail["current"] is not None  # cached preserved transparently

    # Disabled config returns 503
    wx_dis = WeatherService(store=store, config=WeatherConfig(enabled=False))
    app_dis = create_app(store=store, weather_service=wx_dis)
    assert _Client(app_dis).post("/api/weather/refresh").status_code == 503
    store.close()
