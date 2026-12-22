"""FIRMS data-integrity tests: detection identity, auth classification, source availability,
honest status states, ingestion history and database-unavailable handling.

All HTTP is scripted (controlled fixtures); the CSV layouts match real FIRMS Area API
responses observed during live verification. Live checks: tests/test_live_integration.py.
"""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
import urllib.error
from datetime import datetime, timezone
from email.message import Message
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from fireline.api import create_app
from fireline.persistence import RunStore
from fireline.satellite import (
    BoundingBox,
    FirmsAuthError,
    NasaFirmsProvider,
    SatelliteConfig,
    SatelliteService,
    compute_observation_id,
    normalize_firms_csv,
)
from fireline.satellite.imagery import ImageryConfig, ImageryService
from fireline.satellite.providers.nasa_firms import (
    availability_url_from_area_url,
    parse_data_availability_csv,
)

KEY = "integrity_test_key_000000000000a"
HEADER = "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight\n"
# The ingestion window is computed from the wall clock (fireline/satellite/ingestion.py), not the
# service's injected clock, so the still-current sources must report data up to the real today;
# otherwise this fixture silently turns into "ended source" data a few days after it was written.
_REAL_TODAY = datetime.now(timezone.utc).date().isoformat()
AVAIL = f"""data_id,min_date,max_date
VIIRS_NOAA20_NRT,2026-10-01,{_REAL_TODAY}
VIIRS_NOAA21_NRT,2024-01-17,{_REAL_TODAY}
VIIRS_SNPP_NRT,2026-10-01,2026-11-02
"""
NOW = datetime(2026, 12, 20, 0, 30, tzinfo=timezone.utc)


def _cfg(**kw: Any) -> SatelliteConfig:
    base = dict(api_key=KEY, bbox=BoundingBox(76.45, 11.15, 76.95, 11.55), max_retries=0,
                backoff_base_s=0.05, backoff_max_s=0.1, scheduler_enabled=False)
    base.update(kw)
    return SatelliteConfig(**base)


class Http:
    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes, self.calls = routes, []

    def __call__(self, url: str, timeout: float) -> tuple[int, str, dict[str, str]]:
        self.calls.append(url)
        for k, v in self.routes.items():
            if k in url:
                if isinstance(v, BaseException):
                    raise v
                return v
        return (200, HEADER, {})


# ----------------------------------------------------------------------
# Detection identity / dedup
# ----------------------------------------------------------------------
def test_same_detection_with_revised_values_deduplicates() -> None:
    a = HEADER + "10.79433,76.71304,295.69,0.59,0.53,2026-12-19,2001,N20,VIIRS,n,2.0NRT,275.17,1.16,N\n"
    b = HEADER + "10.79433,76.71304,296.10,0.59,0.53,2026-12-19,2001,N20,VIIRS,h,2.0NRT,275.30,1.40,N\n"
    ida = normalize_firms_csv(a, "VIIRS_NOAA20_NRT").observations[0].observation_id
    idb = normalize_firms_csv(b, "VIIRS_NOAA20_NRT").observations[0].observation_id
    assert ida == idb  # revised FRP/brightness/confidence must not create a second "fire pixel"


def test_distinct_pixels_times_sources_get_distinct_ids() -> None:
    base = dict(source_dataset="VIIRS_NOAA21_NRT", satellite="N21", acq_timestamp_utc="2026-12-19T08:09:00+00:00",
                latitude=9.89706, longitude=76.87144)
    ids = {
        compute_observation_id(**base),
        compute_observation_id(**{**base, "latitude": 9.90036, "longitude": 76.87092}),  # real adjacent pixel
        compute_observation_id(**{**base, "acq_timestamp_utc": "2026-12-19T20:01:00+00:00"}),
        compute_observation_id(**{**base, "source_dataset": "VIIRS_NOAA20_NRT", "satellite": "N20"}),
    }
    assert len(ids) == 4


def test_repeated_ingestion_persists_once(tmp_path: Path) -> None:
    csv = HEADER + "11.30,76.70,330.0,0.40,0.37,2026-12-19,0809,N21,VIIRS,n,2.0NRT,290.0,5.0,D\n"
    store = RunStore(tmp_path / "db.sqlite")
    http = Http({"data_availability": (200, AVAIL, {}), "VIIRS_NOAA21_NRT": (200, csv, {})})
    svc = SatelliteService(store=store, config=_cfg(sources=("VIIRS_NOAA21_NRT",)),
                           provider=NasaFirmsProvider(_cfg(sources=("VIIRS_NOAA21_NRT",)), http_get=http, sleep_fn=lambda s: None))
    r1, r2 = svc.refresh(), svc.refresh()
    assert (r1.total_inserted, r1.total_duplicates) == (1, 0)
    assert (r2.total_inserted, r2.total_duplicates) == (0, 1)
    assert store.count_satellite_observations() == 1
    store.close()


# ----------------------------------------------------------------------
# Auth classification (live FIRMS answers an invalid key with HTTP 400 "Invalid MAP_KEY.")
# ----------------------------------------------------------------------
def _http_error(code: int, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://firms/x", code, "err", Message(), io.BytesIO(body))


def test_invalid_key_http_400_is_auth_error_and_not_retried() -> None:
    http = Http({"/area/csv/": _http_error(400, b"Invalid MAP_KEY.")})
    p = NasaFirmsProvider(_cfg(max_retries=3), http_get=http, sleep_fn=lambda s: None)
    with pytest.raises(FirmsAuthError):
        p.fetch_area_csv("VIIRS_NOAA20_NRT")
    assert len(http.calls) == 1


def test_other_http_400_is_not_misreported_as_auth() -> None:
    http = Http({"/area/csv/": _http_error(400, b"Invalid area coordinates.")})
    p = NasaFirmsProvider(_cfg(), http_get=http, sleep_fn=lambda s: None)
    with pytest.raises(Exception) as exc:
        p.fetch_area_csv("VIIRS_NOAA20_NRT")
    assert not isinstance(exc.value, FirmsAuthError)


def test_auth_failure_surfaces_as_key_rejected_state(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "db.sqlite")
    http = Http({"data_availability": (200, "Invalid MAP_KEY.", {}), "/area/csv/": _http_error(400, b"Invalid MAP_KEY.")})
    svc = SatelliteService(store=store, config=_cfg(), provider=NasaFirmsProvider(_cfg(), http_get=http, sleep_fn=lambda s: None),
                           now_fn=lambda: NOW)
    res = svc.refresh()
    assert res.status == "failed"
    st = svc.get_status()
    assert st["state"] == "auth_error" and st["state_label"] == "KEY REJECTED"
    assert KEY not in json.dumps(st)
    store.close()


# ----------------------------------------------------------------------
# Source availability
# ----------------------------------------------------------------------
def test_parse_data_availability_and_url() -> None:
    parsed = parse_data_availability_csv(AVAIL + "BROKEN,notadate,2026-01-01\n")
    assert parsed["VIIRS_SNPP_NRT"] == {"min_date": "2026-10-01", "max_date": "2026-11-02"}
    assert "BROKEN" not in parsed
    assert availability_url_from_area_url("https://firms.modaps.eosdis.nasa.gov/api/area/csv") == \
        "https://firms.modaps.eosdis.nasa.gov/api/data_availability/csv"
    with pytest.raises(Exception):
        parse_data_availability_csv("foo,bar\n1,2\n")


def test_ended_source_is_annotated_and_reported_not_current(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "db.sqlite")
    http = Http({"data_availability": (200, AVAIL, {})})  # all area queries -> header-only (valid empty)
    svc = SatelliteService(store=store, config=_cfg(), provider=NasaFirmsProvider(_cfg(), http_get=http, sleep_fn=lambda s: None),
                           now_fn=lambda: NOW)
    res = svc.refresh()
    assert res.status == "empty"  # an empty FIRMS answer is a valid result, not a failure
    by_src = {s.source: s for s in res.sources}
    assert by_src["VIIRS_SNPP_NRT"].data_max_date == "2026-11-02" and "no VIIRS_SNPP_NRT data after" in by_src["VIIRS_SNPP_NRT"].note
    assert by_src["VIIRS_NOAA20_NRT"].note is None
    avail = {a["source"]: a for a in svc.get_status()["source_availability"]}
    assert avail["VIIRS_SNPP_NRT"]["current"] is False and avail["VIIRS_SNPP_NRT"]["lag_days"] == 48
    assert avail["VIIRS_NOAA21_NRT"]["current"] is True
    store.close()


def test_availability_probe_failure_does_not_break_ingestion(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "db.sqlite")
    http = Http({"data_availability": (503, "", {})})
    svc = SatelliteService(store=store, config=_cfg(), provider=NasaFirmsProvider(_cfg(), http_get=http, sleep_fn=lambda s: None))
    assert svc.refresh().status == "empty"
    store.close()


# ----------------------------------------------------------------------
# Status honesty
# ----------------------------------------------------------------------
def test_freshness_uses_monitored_bbox_only(tmp_path: Path) -> None:
    """A recent detection far outside the monitored region must not make the region look 'recent'."""
    csv = HEADER + "9.81801,77.37476,351.28,0.38,0.36,2026-12-20,0010,N21,VIIRS,n,2.0NRT,300.0,16.07,N\n"
    store = RunStore(tmp_path / "db.sqlite")
    http = Http({"data_availability": (200, AVAIL, {}), "VIIRS_NOAA21_NRT": (200, csv, {})})
    cfg = _cfg(sources=("VIIRS_NOAA21_NRT",))
    svc = SatelliteService(store=store, config=cfg, provider=NasaFirmsProvider(cfg, http_get=http, sleep_fn=lambda s: None),
                           now_fn=lambda: NOW)
    svc.refresh(bbox=BoundingBox(76.0, 9.0, 78.0, 11.6))
    st = svc.get_status()
    assert st["observation_count"] == 1 and st["observation_count_in_bbox"] == 0
    assert st["latest_observation_utc"] is None and st["latest_observation_any_region_utc"] is not None
    assert st["state"] == "no_data"
    assert "LIVE" not in st["state_label"]
    store.close()


# ----------------------------------------------------------------------
# API: ingestion history, DB unavailable
# ----------------------------------------------------------------------
def _get(app: Any, url: str) -> tuple[int, Any]:
    async def run() -> tuple[int, Any]:
        parts = urlsplit(url)
        status, chunks = 500, []

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg: dict[str, Any]) -> None:
            nonlocal status
            if msg["type"] == "http.response.start":
                status = msg["status"]
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))

        await app({"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http",
                   "path": parts.path, "raw_path": parts.path.encode(), "query_string": parts.query.encode(),
                   "headers": [], "client": ("127.0.0.1", 1), "server": ("t", 80)}, receive, send)
        return status, json.loads(b"".join(chunks) or b"null")

    return asyncio.run(run())


def test_ingestion_history_endpoint(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "db.sqlite")
    http = Http({"data_availability": (200, AVAIL, {})})
    svc = SatelliteService(store=store, config=_cfg(), provider=NasaFirmsProvider(_cfg(), http_get=http, sleep_fn=lambda s: None))
    svc.refresh()
    svc.refresh()
    app = create_app(store=store, satellite_service=svc, imagery_service=ImageryService(ImageryConfig(cache_dir=None)))
    st, body = _get(app, "/api/satellite/ingestions?limit=1")
    assert st == 200 and body["count"] == 1 and body["total"] == 2
    assert body["ingestions"][0]["status"] == "empty"
    st, _ = _get(app, "/api/satellite/ingestions?status=bogus")
    assert st == 422
    store.close()


def test_database_unavailable_returns_503(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "db.sqlite")
    svc = SatelliteService(store=store, config=_cfg())

    def broken(*a: Any, **k: Any) -> Any:
        raise sqlite3.OperationalError("database is locked")

    store.query_satellite_observations = broken  # type: ignore[method-assign]
    app = create_app(store=store, satellite_service=svc, imagery_service=ImageryService(ImageryConfig(cache_dir=None)))
    st, body = _get(app, "/api/satellite/observations")
    assert st == 503 and body == {"detail": "Database unavailable"}
    store.close()
