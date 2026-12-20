"""Unit tests for NASA FIRMS satellite subsystem (no live network required)."""

from __future__ import annotations

import socket
import threading
import time
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from fireline.persistence import RunStore
from fireline.satellite import (
    BoundingBox,
    FirmsAuthError,
    FirmsConfigError,
    FirmsConnectionError,
    FirmsHTTPError,
    FirmsInvalidResponseError,
    FirmsRateLimitError,
    FirmsTimeoutError,
    GeoGridTransform,
    InvalidCSVError,
    NasaFirmsProvider,
    SatelliteConfig,
    SatelliteIngestionPipeline,
    SatelliteScheduler,
    SatelliteService,
    approx_bbox_dimensions_km,
    compute_observation_id,
    haversine_distance_m,
    normalize_firms_csv,
    scrub_secret,
)

FAKE_KEY = "test_secret_map_key_1234567890ab"

VIIRS_SNPP_SAMPLE = """latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight
11.4102,76.6950,342.5,0.41,0.37,2026-12-19,0815,N,VIIRS,h,2.0NRT,294.1,18.4,D
11.3510,76.7215,328.2,0.52,0.40,2026-12-19,0815,N,VIIRS,n,2.0NRT,291.7,7.2,D
"""

VIIRS_NOAA20_SAMPLE = """latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight
11.4102,76.6950,339.0,0.40,0.36,2026-12-19,2045,N20,VIIRS,l,2.0NRT,289.5,3.1,N
"""

VIIRS_NOAA21_MINIMAL = """latitude,longitude,brightness,acq_date,acq_time,confidence,frp
11.2900,76.5500,331.4,2026-12-19,0905,nominal,
"""


def _make_config(**overrides) -> SatelliteConfig:
    defaults = dict(
        api_key=FAKE_KEY,
        sources=("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"),
        bbox=BoundingBox(76.45, 11.15, 76.95, 11.55),
        day_range=1,
        timeout_s=5.0,
        max_retries=2,
        backoff_base_s=0.05,
        backoff_max_s=0.2,
    )
    defaults.update(overrides)
    return SatelliteConfig(**defaults)


def test_config_and_secret_scrubbing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NASA_FIRMS_MAP_KEY", raising=False)
    cfg = SatelliteConfig.from_env()
    assert not cfg.is_configured
    assert cfg.bbox.west == 76.45
    assert cfg.bbox.north == 11.55
    assert cfg.poll_interval_s == 900.0
    assert cfg.scheduler_enabled is True
    monkeypatch.setenv("NASA_FIRMS_SCHEDULER_ENABLED", "false")
    assert SatelliteConfig.from_env().scheduler_enabled is False
    with pytest.raises(ValueError):
        SatelliteConfig(api_key=FAKE_KEY, day_range=6)

    cfg_with_key = _make_config()
    assert FAKE_KEY not in repr(cfg_with_key)
    msg = f"GET https://example.com/{FAKE_KEY}/VIIRS_SNPP_NRT failed"
    assert FAKE_KEY not in scrub_secret(msg, FAKE_KEY)
    assert "[REDACTED]" in scrub_secret(msg, FAKE_KEY)

    with pytest.raises(ValueError):
        BoundingBox(west=77.0, south=11.0, east=76.0, north=12.0)
    with pytest.raises(ValueError):
        BoundingBox(west=76.0, south=12.0, east=77.0, north=11.0)
    with pytest.raises(ValueError):
        BoundingBox(west=float("nan"), south=11.0, east=77.0, north=12.0)


def test_normalize_multiple_viirs_sources_and_missing_fields() -> None:
    r1 = normalize_firms_csv(VIIRS_SNPP_SAMPLE, "VIIRS_SNPP_NRT")
    assert r1.total_rows == 2
    assert len(r1.observations) == 2
    assert r1.quarantined == []
    assert r1.duplicate_count == 0
    obs = r1.observations[0]
    assert obs.source_dataset == "VIIRS_SNPP_NRT"
    assert obs.satellite == "N"
    assert obs.instrument == "VIIRS"
    assert obs.acq_timestamp_utc == "2026-12-19T08:15:00+00:00"
    assert obs.bright_ti4 == 342.5
    assert obs.brightness == 342.5
    assert obs.bright_ti5 == 294.1
    assert obs.frp == 18.4
    assert obs.confidence == "h"
    assert obs.daynight == "D"
    assert "bright_ti4" in obs.raw_attributes

    r2 = normalize_firms_csv(VIIRS_NOAA20_SAMPLE, "VIIRS_NOAA20_NRT")
    assert len(r2.observations) == 1
    assert r2.observations[0].satellite == "N20"
    # Same lat/lon as r1[0], but different satellite pass/timestamp => distinct ID!
    assert r2.observations[0].observation_id != r1.observations[0].observation_id

    r3 = normalize_firms_csv(VIIRS_NOAA21_MINIMAL, "VIIRS_NOAA21_NRT")
    assert len(r3.observations) == 1
    o3 = r3.observations[0]
    assert o3.satellite == "N21"
    assert o3.instrument == "VIIRS"
    assert o3.brightness == 331.4
    assert o3.bright_ti4 is None
    assert o3.bright_ti5 is None
    assert o3.frp is None
    assert o3.scan is None
    assert o3.track is None
    assert o3.confidence == "n"


def test_normalize_quarantines_invalid_rows() -> None:
    bad_csv = """latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight
95.0,76.5,330.0,0.4,0.4,2026-12-19,0815,N,VIIRS,n,2.0NRT,290.0,5.0,D
11.4,185.0,330.0,0.4,0.4,2026-12-19,0815,N,VIIRS,n,2.0NRT,290.0,5.0,D
11.4,76.5,330.0,0.4,0.4,2026-13-40,0815,N,VIIRS,n,2.0NRT,290.0,5.0,D
11.4,76.5,330.0,0.4,0.4,2026-12-19,2599,N,VIIRS,n,2.0NRT,290.0,5.0,D
11.4,76.5,NaN,0.4,0.4,2026-12-19,0815,N,VIIRS,n,2.0NRT,290.0,5.0,D
11.4,76.5,330.0,0.4,0.4,2026-12-19,0815,N,VIIRS,n,2.0NRT,290.0,inf,D
11.4,76.5,330.0,0.4,0.4,2026-12-19,0815,N,VIIRS,n,2.0NRT,290.0,-2.5,D
11.4,76.5,50.0,0.4,0.4,2026-12-19,0815,N,VIIRS,n,2.0NRT,290.0,5.0,D
11.4,76.5,330.0,0.4,0.4,2026-12-19,0815,N,VIIRS,n,2.0NRT,290.0,5.0,X
11.4,76.5,330.0,0.4,0.4,2026-12-19,0815,N,VIIRS,n,2.0NRT,290.0,5.0,D
"""
    res = normalize_firms_csv(bad_csv, "VIIRS_SNPP_NRT")
    assert res.total_rows == 10
    assert len(res.observations) == 1
    assert len(res.quarantined) == 9


def test_normalize_deduplicates_identical_rows_and_preserves_distinct_ids() -> None:
    dup_csv = VIIRS_SNPP_SAMPLE + "11.4102,76.6950,342.5,0.41,0.37,2026-12-19,0815,N,VIIRS,h,2.0NRT,294.1,18.4,D\n"
    res = normalize_firms_csv(dup_csv, "VIIRS_SNPP_NRT")
    assert res.total_rows == 3
    assert len(res.observations) == 2
    assert res.duplicate_count == 1

    id_a = compute_observation_id(
        source_dataset="VIIRS_SNPP_NRT",
        satellite="N",
        acq_timestamp_utc="2026-12-19T08:15:00+00:00",
        latitude=11.4102,
        longitude=76.6950,
        bright_ti4=342.5,
        bright_ti5=294.1,
        brightness=342.5,
        frp=18.4,
        scan=0.41,
        track=0.37,
        confidence="h",
        version="2.0NRT",
        daynight="D",
    )
    id_b = compute_observation_id(
        source_dataset="VIIRS_SNPP_NRT",
        satellite="N",
        acq_timestamp_utc="2026-12-19T19:45:00+00:00",
        latitude=11.4102,
        longitude=76.6950,
        bright_ti4=342.5,
        bright_ti5=294.1,
        brightness=342.5,
        frp=18.4,
        scan=0.41,
        track=0.37,
        confidence="h",
        version="2.0NRT",
        daynight="N",
    )
    assert id_a != id_b


def test_normalize_empty_and_invalid_csv() -> None:
    empty_res = normalize_firms_csv("", "VIIRS_SNPP_NRT")
    assert empty_res.observations == []
    assert empty_res.total_rows == 0

    header_only = "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight\n"
    h_res = normalize_firms_csv(header_only, "VIIRS_SNPP_NRT")
    assert h_res.observations == []
    assert h_res.total_rows == 0

    with pytest.raises(InvalidCSVError):
        normalize_firms_csv("<html><body>Error</body></html>", "VIIRS_SNPP_NRT")
    with pytest.raises(InvalidCSVError):
        normalize_firms_csv('{"error":"bad"}', "VIIRS_SNPP_NRT")
    with pytest.raises(InvalidCSVError):
        normalize_firms_csv("foo,bar\n1,2\n", "VIIRS_SNPP_NRT")


def test_provider_missing_key_and_auth_no_retry() -> None:
    provider_no_key = NasaFirmsProvider(_make_config(api_key=None))
    with pytest.raises(FirmsConfigError):
        provider_no_key.fetch_area_csv("VIIRS_SNPP_NRT")

    calls = 0

    def auth_fail_http(url: str, timeout: float):
        nonlocal calls
        calls += 1
        return 403, f"Forbidden {FAKE_KEY}", {}

    provider = NasaFirmsProvider(_make_config(max_retries=3), http_get=auth_fail_http, sleep_fn=lambda _: None)
    with pytest.raises(FirmsAuthError) as exc_info:
        provider.fetch_area_csv("VIIRS_SNPP_NRT")
    assert calls == 1  # Never retry auth failures!
    assert FAKE_KEY not in str(exc_info.value)

    # HTTP 200 plain-text Invalid MAP_KEY payload must also raise FirmsAuthError without retry.
    calls = 0

    def body_auth_fail(url: str, timeout: float):
        nonlocal calls
        calls += 1
        return 200, f"Invalid MAP_KEY {FAKE_KEY}.", {}

    provider2 = NasaFirmsProvider(_make_config(max_retries=3), http_get=body_auth_fail, sleep_fn=lambda _: None)
    with pytest.raises(FirmsAuthError) as exc_info2:
        provider2.fetch_area_csv("VIIRS_SNPP_NRT")
    assert calls == 1
    assert FAKE_KEY not in str(exc_info2.value)


def test_provider_retries_rate_limit_5xx_timeout_and_connection() -> None:
    sleeps: list[float] = []
    attempts = 0

    def flaky_http(url: str, timeout: float):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return 429, "Too Many Requests", {"retry-after": "0.1"}
        if attempts == 2:
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", None, None)  # type: ignore[arg-type]
        return 200, VIIRS_SNPP_SAMPLE, {}

    provider = NasaFirmsProvider(_make_config(max_retries=2), http_get=flaky_http, sleep_fn=sleeps.append)
    res = provider.fetch_area_csv("VIIRS_SNPP_NRT")
    assert attempts == 3
    assert len(sleeps) == 2
    assert res.row_count == 2

    # Timeout exhausted
    def always_timeout(url: str, timeout: float):
        raise socket.timeout("timed out")

    p_to = NasaFirmsProvider(_make_config(max_retries=1), http_get=always_timeout, sleep_fn=lambda _: None)
    with pytest.raises(FirmsTimeoutError):
        p_to.fetch_area_csv("VIIRS_SNPP_NRT")

    # Connection error exhausted with secret scrubbed
    def always_conn_fail(url: str, timeout: float):
        raise urllib.error.URLError(f"cannot connect using {FAKE_KEY}")

    p_conn = NasaFirmsProvider(_make_config(max_retries=1), http_get=always_conn_fail, sleep_fn=lambda _: None)
    with pytest.raises(FirmsConnectionError) as exc_info:
        p_conn.fetch_area_csv("VIIRS_SNPP_NRT")
    assert FAKE_KEY not in str(exc_info.value)

    # 400 non-retryable
    def bad_req(url: str, timeout: float):
        return 400, "Bad request", {}

    p_400 = NasaFirmsProvider(_make_config(max_retries=2), http_get=bad_req, sleep_fn=lambda _: None)
    with pytest.raises(FirmsHTTPError):
        p_400.fetch_area_csv("VIIRS_SNPP_NRT")

    # HTML non-CSV response
    def html_resp(url: str, timeout: float):
        return 200, "<!DOCTYPE html><html>oops</html>", {}

    p_html = NasaFirmsProvider(_make_config(max_retries=2), http_get=html_resp, sleep_fn=lambda _: None)
    with pytest.raises(FirmsInvalidResponseError):
        p_html.fetch_area_csv("VIIRS_SNPP_NRT")

    # Rate limit exhausted
    def always_429(url: str, timeout: float):
        return 429, "limit", {}

    p_rl = NasaFirmsProvider(_make_config(max_retries=1), http_get=always_429, sleep_fn=lambda _: None)
    with pytest.raises(FirmsRateLimitError):
        p_rl.fetch_area_csv("VIIRS_SNPP_NRT")


def test_sqlite_persistence_queries_and_deduplication(tmp_path: Path) -> None:
    db_path = tmp_path / "sat_test.db"
    store = RunStore(db_path)

    r1 = normalize_firms_csv(VIIRS_SNPP_SAMPLE, "VIIRS_SNPP_NRT")
    r2 = normalize_firms_csv(VIIRS_NOAA20_SAMPLE, "VIIRS_NOAA20_NRT")

    ins1, dup1 = store.save_satellite_observations(r1.observations)
    assert (ins1, dup1) == (2, 0)
    ins2, dup2 = store.save_satellite_observations(r1.observations)
    assert (ins2, dup2) == (0, 2)
    ins3, dup3 = store.save_satellite_observations(r2.observations)
    assert (ins3, dup3) == (1, 0)

    store.save_satellite_ingestion(
        ingestion_id="ing_ok",
        started_at="2026-12-19T21:00:00+00:00",
        finished_at="2026-12-19T21:00:05+00:00",
        status="ok",
        provider_reachable=True,
        bbox={"west": 76.45, "south": 11.15, "east": 76.95, "north": 11.55},
        day_range=1,
        sources=[],
        total_fetched=3,
        total_valid=3,
        total_inserted=3,
        total_duplicates=0,
        total_quarantined=0,
    )
    store.save_satellite_ingestion(
        ingestion_id="ing_fail",
        started_at="2026-12-19T21:15:00+00:00",
        finished_at="2026-12-19T21:15:02+00:00",
        status="failed",
        provider_reachable=False,
        bbox=None,
        day_range=1,
        sources=[],
        error="timeout",
    )
    store.close()

    # Reopen from disk to prove durability across restart.
    reopened = RunStore(db_path)
    assert reopened.count_satellite_observations() == 3
    assert reopened.get_latest_satellite_observation_timestamp() == "2026-12-19T20:45:00+00:00"

    # Bounding-box filter excludes south observation at 11.3510
    north_rows = reopened.query_satellite_observations(west=76.60, south=11.40, east=76.80, north=11.50)
    assert len(north_rows) == 2

    # Time window filter
    recent_rows = reopened.query_satellite_observations(since_utc="2026-12-19T18:00:00+00:00")
    assert len(recent_rows) == 1
    assert recent_rows[0]["satellite"] == "N20"

    # Satellite filter
    n_rows = reopened.query_satellite_observations(satellite="n")
    assert len(n_rows) == 2

    assert reopened.get_latest_satellite_ingestion(successful_only=False)["ingestion_id"] == "ing_fail"
    assert reopened.get_latest_satellite_ingestion(successful_only=True)["ingestion_id"] == "ing_ok"
    reopened.close()


def test_overlapping_refresh_prevention(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "busy.db")
    entered = threading.Event()
    release = threading.Event()

    def slow_http(url: str, timeout: float):
        entered.set()
        release.wait(timeout=5.0)
        return 200, VIIRS_SNPP_SAMPLE, {}

    cfg = _make_config(sources=("VIIRS_SNPP_NRT",))
    pipeline = SatelliteIngestionPipeline(cfg, store, NasaFirmsProvider(cfg, http_get=slow_http))

    first_result = []
    t = threading.Thread(target=lambda: first_result.append(pipeline.run()))
    t.start()
    assert entered.wait(timeout=2.0)

    second_result = pipeline.run()
    assert second_result.status == "busy"
    assert pipeline.in_progress is True

    release.set()
    t.join(timeout=5.0)
    assert first_result[0].status == "ok"
    assert first_result[0].total_inserted == 2
    store.close()


def test_freshness_distinguishes_fetch_time_and_acquisition_age(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "fresh.db")
    obs_dt = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
    obs_csv = (
        "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight\n"
        "11.41,76.69,340.0,0.4,0.4,2026-12-19,1000,N,VIIRS,h,2.0NRT,292.0,10.0,D\n"
    )
    norm = normalize_firms_csv(obs_csv, "VIIRS_SNPP_NRT")
    store.save_satellite_observations(norm.observations)

    # Even if fetch just succeeded, a 1-hour-old pass => RECENT PASS, 6h => DELAYED, 20h => STALE.
    current_time = [obs_dt + timedelta(hours=1)]
    svc = SatelliteService(
        store=store,
        config=_make_config(sources=("VIIRS_SNPP_NRT",)),
        provider=NasaFirmsProvider(_make_config(), http_get=lambda u, t: (200, obs_csv, {})),
        now_fn=lambda: current_time[0],
    )
    svc.refresh()

    s_recent = svc.get_status()
    assert s_recent["state"] == "recent"
    assert s_recent["state_label"] == "RECENT PASS"

    current_time[0] = obs_dt + timedelta(hours=6)
    s_delayed = svc.get_status()
    assert s_delayed["state"] == "delayed"
    assert s_delayed["state_label"] == "DELAYED"

    current_time[0] = obs_dt + timedelta(hours=20)
    s_stale = svc.get_status()
    assert s_stale["state"] == "stale"
    assert s_stale["state_label"] == "STALE"
    store.close()


def test_scheduler_lifecycle_and_idempotency() -> None:
    calls = 0
    done = threading.Event()

    class _DummyRes:
        status = "ok"

    def run_fn():
        nonlocal calls
        calls += 1
        if calls >= 1:
            done.set()
        return _DummyRes()  # type: ignore[return-value]

    sched = SatelliteScheduler(run_fn, interval_s=1.0, run_immediately=True)
    assert sched.start() is True
    assert sched.start() is False  # Never spawn duplicate threads.
    assert done.wait(timeout=2.0)
    assert sched.is_running is True
    sched.stop(timeout=2.0)
    assert sched.is_running is False
    assert calls >= 1


def test_geo_transform_stays_unaligned_by_default() -> None:
    bbox = BoundingBox(76.45, 11.15, 76.95, 11.55)
    dims = approx_bbox_dimensions_km(bbox)
    assert dims["width_km"] > 40.0
    assert dims["height_km"] > 35.0
    assert haversine_distance_m(11.15, 76.45, 11.15, 76.95) > 40_000.0

    unaligned = GeoGridTransform(bbox=bbox, aligned=False)
    assert unaligned.latlon_to_grid(11.35, 76.70) is None
    assert unaligned.latlon_to_normalized(11.35, 76.70) is not None

    aligned = GeoGridTransform(bbox=bbox, aligned=True)
    rc = aligned.latlon_to_grid(11.35, 76.70)
    assert rc is not None
    assert 0 <= rc[0] < 64 and 0 <= rc[1] < 64
    center = aligned.grid_to_latlon(*rc)
    assert center is not None
    assert aligned.latlon_to_grid(*center) == rc
    assert aligned.latlon_to_grid(20.0, 80.0) is None
    assert aligned.grid_to_latlon(-1, 0) is None
    assert aligned.grid_to_latlon(64, 0) is None
    assert unaligned.grid_to_latlon(0, 0) is None
    cell_dims = aligned.cell_dimensions_m()
    assert cell_dims["width_m"] > 800.0  # ~851 m per cell across 54.5 km, NOT 100 m!
    assert cell_dims["height_m"] > 650.0  # ~695 m per cell across 44.5 km, NOT 100 m!
    clipped = aligned.clip_bbox(BoundingBox(76.60, 11.20, 77.50, 12.00))
    assert clipped == BoundingBox(76.60, 11.20, 76.95, 11.55)
    assert aligned.clip_bbox(BoundingBox(78.0, 12.0, 79.0, 13.0)) is None


def test_scheduler_multi_worker_lock_prevents_duplicates(tmp_path: Path) -> None:
    lock_file = tmp_path / "sat.scheduler.lock"

    class _DummyRes:
        status = "empty"

    s1 = SatelliteScheduler(lambda: _DummyRes(), interval_s=60.0, lock_path=lock_file)  # type: ignore[return-value]
    s2 = SatelliteScheduler(lambda: _DummyRes(), interval_s=60.0, lock_path=lock_file)  # type: ignore[return-value]
    try:
        assert s1.start() is True
        assert s1.role == "leader"
        assert s2.start() is False
        assert s2.role == "standby"
        assert s2.is_running is False
    finally:
        s1.stop(timeout=2.0)
        s2.stop(timeout=2.0)

    # After leader releases lock, standby worker can become leader.
    assert s2.start() is True
    assert s2.role == "leader"
    s2.stop(timeout=2.0)


def test_provider_day_range_limit_and_http200_errors() -> None:
    provider = NasaFirmsProvider(_make_config(), http_get=lambda u, t: (200, "Invalid day range", {}))
    with pytest.raises(FirmsConfigError):
        provider.fetch_area_csv("VIIRS_SNPP_NRT", day_range=6)
    with pytest.raises(FirmsInvalidResponseError):
        provider.fetch_area_csv("VIIRS_SNPP_NRT", day_range=1)
