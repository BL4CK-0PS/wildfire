"""Fixture-based unit tests for the environmental data provider (no network).

Fixtures reproduce the *shape* of real ORNL DAAC and Open-Meteo responses recorded on
2026-12-22 (headers, field names, units, ordering). They test parsing, normalization,
validation and delivery logic; live behaviour is covered by tests/test_live_environment.py.
"""

from __future__ import annotations

import csv
import io
import json
import math
import socket
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from fireline.api import create_app
from fireline.environment import EnvironmentConfig, EnvironmentService, EnvRecord, EnvStore
from fireline.environment import ml
from fireline.environment.http import JsonClient, SourceError
from fireline.environment.modis_lst import ModisLstProvider, decode_qc, latlon_to_sinusoidal, pixel_centres, region_request
from fireline.environment.open_meteo import OpenMeteoProvider
from fireline.environment.service import EnvironmentError_
from fireline.persistence.store import RunStore
from fireline.satellite import SatelliteConfig, SatelliteService
from tests.test_imagery import _asgi

NOW = datetime(2026, 12, 22, 16, 5, tzinfo=timezone.utc)
REGION = (76.45, 11.15, 76.95, 11.55)


class FakeHttp:
    """Routes URL substrings to (status, body) or an exception; records requested URLs."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.urls: list[str] = []

    def __call__(self, url: str, timeout: float) -> tuple[int, bytes]:
        self.urls.append(url)
        for key in sorted(self.routes, key=len, reverse=True):
            if key in url:
                r = self.routes[key]
                if isinstance(r, BaseException):
                    raise r
                if callable(r):
                    r = r(url)
                status, body = r
                return status, body if isinstance(body, bytes) else json.dumps(body).encode()
        return 404, b'{"reason":"no fixture"}'


def client(routes: dict[str, Any]) -> tuple[JsonClient, FakeHttp]:
    http = FakeHttp(routes)
    return JsonClient(http_get=http, timeout_s=5, retries=1, sleep=lambda s: None), http


# ---------------------------------------------------------------- MODIS LST (ORNL)
# Header copied from a real ORNL MOD11A2 subset response centred on 11.41N 76.70E (3x3 pixels).
HEADER = {"xllcorner": "8359087.98", "yllcorner": "1267623.59", "cellsize": 926.6254330558338,
          "nrows": 3, "ncols": 3, "band": "", "units": "", "scale": "", "latitude": 11.41, "longitude": 76.7}


def test_decode_qc_bits_match_users_guide_table_18() -> None:
    assert decode_qc(0)["flag"] == "good" and decode_qc(0)["lst_error"] == "average LST error <= 1K"
    q = decode_qc(0b01_10_00_01)  # LST err <=2K, emis <=0.04, good data quality, other quality
    assert q["flag"] == "other_quality" and q["lst_error_max_k"] == 2.0
    assert q["emissivity_error"] == "average emissivity error <= 0.04"
    assert decode_qc(2)["flag"] == "not_produced_cloud" and decode_qc(3)["flag"] == "not_produced_other"
    assert decode_qc(0b11_00_00_00)["lst_error_max_k"] is None
    with pytest.raises(ValueError):
        decode_qc(256)


def test_pixel_centres_follow_verified_ornl_order() -> None:
    c = pixel_centres(HEADER)
    assert len(c) == 9
    # Row 0 is north: latitude decreases by row, longitude increases by column.
    assert c[0][0] > c[3][0] > c[6][0] and c[0][1] < c[1][1] < c[2][1]
    lat, lon = c[4]  # centre pixel contains the requested point
    assert abs(lat - 11.41) < 0.005 and abs(lon - 76.70) < 0.005
    # One sinusoidal cell is ~926.6 m: ~0.00833 deg of latitude.
    assert math.isclose(c[0][0] - c[3][0], 926.6254330558338 / 6371007.181 * 180 / math.pi, rel_tol=1e-9)


def test_region_request_covers_bbox() -> None:
    r = region_request(REGION)
    assert (r["latitude"], r["longitude"]) == (11.35, 76.7)
    # Every bbox corner must fall inside the requested sinusoidal box (shear included).
    xc, yc = latlon_to_sinusoidal(r["latitude"], r["longitude"])
    for la in (REGION[1], REGION[3]):
        for lo in (REGION[0], REGION[2]):
            x, y = latlon_to_sinusoidal(la, lo)
            assert abs(x - xc) <= (r["kmLeftRight"] - 1) * 1000 and abs(y - yc) <= (r["kmAboveBelow"] - 1) * 1000
    assert r["kmLeftRight"] > 28  # wider than the naive centre-latitude estimate (missed the corners)


def _subset(band: str, data_by_date: dict[str, list[int]]) -> dict[str, Any]:
    return {**HEADER, "band": band, "subset": [
        {"modis_date": md, "calendar_date": f"2026-{'12-03' if md == 'A2026337' else '11-25'}", "band": band,
         "tile": "h25v07", "proc_date": "2026341145945", "data": data} for md, data in data_by_date.items()]}


def modis_routes() -> dict[str, Any]:
    dates = {"dates": [{"modis_date": "A2026321", "calendar_date": "2026-11-17"},
                       {"modis_date": "A2026329", "calendar_date": "2026-11-25"},
                       {"modis_date": "A2026337", "calendar_date": "2026-12-03"}]}
    lst = {"A2026329": [14332, 14343, 14323, 14540, 14410, 14393, 14533, 14426, 0],
           "A2026337": [14557, 0, 14547, 14514, 14480, 14563, 14575, 14598, 14580]}
    qc = {"A2026329": [0, 0, 0, 65, 0, 0, 0, 0, 2], "A2026337": [0, 3, 0, 0, 0, 0, 0, 0, 0]}
    vt = {k: [107] * 9 for k in lst}
    cs = {k: [7] * 9 for k in lst}

    def band(url: str) -> tuple[int, Any]:
        for name, data in (("LST_Day_1km", lst), ("LST_Night_1km", lst), ("QC_Day", qc), ("QC_Night", qc),
                           ("Day_view_time", vt), ("Night_view_time", vt), ("Clear_sky_days", cs),
                           ("Clear_sky_nights", cs)):
            if f"band={name}" in url:
                return 200, _subset(name, data)
        return 400, {"reason": "bad band"}

    return {"/MYD11A2/dates": (200, dates), "/MYD11A2/subset": band}


def test_modis_provider_scales_flags_and_clips() -> None:
    c, http = client(modis_routes())
    bbox = (76.68, 11.39, 76.72, 11.43)  # contains all 9 fixture pixels
    recs = ModisLstProvider(c).fetch("MYD11A2", bbox, date(2026, 11, 20), date(2026, 12, 22), retrieved=NOW)
    day = [r for r in recs if r.variable == "land_surface_temperature_day"]
    assert len(day) == 18 and len(recs) == 36  # 2 composites x 9 pixels x day/night
    first = next(r for r in day if r.source_meta["modis_date"] == "A2026329" and r.source_meta["pixel_index"] == 0)
    assert first.value == round(14332 * 0.02 - 273.15, 2) and first.unit == "°C"
    assert first.source_meta["kelvin"] == 286.64 and first.quality_flag == "good" and first.quality_ok
    assert first.observation_time_utc == "2026-11-25T00:00:00Z" and first.observation_end_utc == "2026-12-02T23:59:59Z"
    assert first.quality_detail["mean_view_time_local_solar_h"] == 10.7
    assert math.isclose(first.quality_detail["mean_view_time_utc_h"], (10.7 - first.longitude / 15) % 24, abs_tol=0.01)
    assert first.quality_detail["clear_sky_bits_set"] == 3
    cloud = next(r for r in day if r.source_meta["modis_date"] == "A2026329" and r.source_meta["pixel_index"] == 8)
    assert cloud.value is None and cloud.missing and cloud.quality_flag == "not_produced_cloud"
    assert "cloud" in cloud.missing_reason and not cloud.quality_ok
    other = next(r for r in day if r.source_meta["modis_date"] == "A2026337" and r.source_meta["pixel_index"] == 1)
    assert other.quality_flag == "not_produced_other" and other.value is None
    q65 = next(r for r in day if r.source_meta["modis_date"] == "A2026329" and r.source_meta["pixel_index"] == 3)
    assert q65.quality_flag == "other_quality" and q65.quality_ok  # 65 = 01 000 001: other quality, LST err <=2K
    assert all("startDate=A2026329" in u for u in http.urls if "/subset" in u)  # 11-17 outside the range
    # A smaller bbox keeps only pixels whose centre is inside it.
    few = ModisLstProvider(client(modis_routes())[0]).fetch("MYD11A2", (76.700, 11.408, 76.708, 11.416),
                                                           date(2026, 11, 20), date(2026, 12, 22), retrieved=NOW)
    assert {r.source_meta["pixel_index"] for r in few} == {4}


def test_modis_provider_rejects_incomplete_bands() -> None:
    routes = modis_routes()
    inner = routes["/MYD11A2/subset"]
    routes["/MYD11A2/subset"] = lambda url: (200, {**HEADER, "subset": []}) if "QC_Day" in url else inner(url)
    with pytest.raises(SourceError) as e:
        ModisLstProvider(client(routes)[0]).fetch("MYD11A2", REGION, date(2026, 11, 20), date(2026, 12, 22),
                                                  retrieved=NOW)
    assert e.value.code == "incomplete_bands"


# ---------------------------------------------------------------- Open-Meteo
VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "apparent_temperature", "rain", "precipitation",
        "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m", "pressure_msl", "surface_pressure", "cloud_cover",
        "shortwave_radiation"]
UNITS = {"temperature_2m": "°C", "relative_humidity_2m": "%", "dew_point_2m": "°C", "apparent_temperature": "°C",
         "rain": "mm", "precipitation": "mm", "wind_speed_10m": "m/s", "wind_direction_10m": "°",
         "wind_gusts_10m": "m/s", "pressure_msl": "hPa", "surface_pressure": "hPa", "cloud_cover": "%",
         "shortwave_radiation": "W/m²"}
DAILY = ["temperature_2m_max", "temperature_2m_min", "apparent_temperature_max", "apparent_temperature_min",
         "precipitation_sum", "rain_sum", "precipitation_hours", "wind_speed_10m_max", "wind_gusts_10m_max",
         "wind_direction_10m_dominant", "shortwave_radiation_sum"]


def forecast_body(offset: int = 19800) -> dict[str, Any]:
    # Local times at UTC+5:30 (timezone=auto for Ooty), as Open-Meteo returns them.
    times = ["2026-12-22T21:00", "2026-12-22T22:00", "2026-12-22T23:00"]
    hourly = {"time": times, **{v: [12.5, 12.4, None] for v in VARS}}
    hourly["wind_direction_10m"] = [79, 90, 100]
    hourly["relative_humidity_2m"] = [73, 140, 80]  # 140 % must be flagged by the range check
    return {"latitude": 11.353251, "longitude": 76.69635, "elevation": 1966.0, "utc_offset_seconds": offset,
            "timezone": "Asia/Kolkata",
            "current_units": {"time": "iso8601", "interval": "seconds", **UNITS},
            "current": {"time": "2026-12-22T21:30", "interval": 900, **{v: 13.6 for v in VARS},
                        "wind_speed_10m": 0.51, "wind_direction_10m": 79},
            "hourly_units": {"time": "iso8601", **UNITS}, "hourly": hourly,
            "daily_units": {"time": "iso8601", **{d: "°C" for d in DAILY[:4]}, "precipitation_sum": "mm",
                            "rain_sum": "mm", "precipitation_hours": "h", "wind_speed_10m_max": "m/s",
                            "wind_gusts_10m_max": "m/s", "wind_direction_10m_dominant": "°",
                            "shortwave_radiation_sum": "MJ/m²"},
            "daily": {"time": ["2026-12-22", "2026-12-23"], **{d: [20.3, 19.7] for d in DAILY}}}


def archive_body() -> dict[str, Any]:
    times = [f"2026-12-16T{h:02d}:00" for h in (22, 23)] + ["2026-12-17T00:00"]
    hourly = {"time": times, **{v: [11.0, 10.8, None] for v in VARS}}
    hourly["cloud_cover"] = [None, 40, None]  # interior null = source null, trailing null = not yet published
    return {"latitude": 11.25, "longitude": 76.75, "elevation": 1966.0, "utc_offset_seconds": 0, "timezone": "GMT",
            "hourly_units": {"time": "iso8601", **UNITS}, "hourly": hourly}


def test_forecast_parsing_utc_kinds_and_aggregations() -> None:
    c, _ = client({"api.open-meteo.com/v1/forecast": (200, forecast_body())})
    out = OpenMeteoProvider(c).forecast(11.35, 76.70, days=2, retrieved=NOW)
    cur = {r.variable: r for r in out["current"]}
    assert cur["temperature_2m"].observation_time_utc == "2026-12-22T16:00:00Z"  # 21:30 IST
    assert cur["temperature_2m"].record_kind == "model_estimate" and cur["temperature_2m"].dataset == "weather_current"
    assert cur["rain"].aggregation == "preceding_900s_sum"
    assert cur["temperature_2m"].latitude == 11.353251  # grid-cell centre, not the requested point
    assert cur["temperature_2m"].source_meta["requested_latitude"] == 11.35
    hourly = [r for r in out["hourly"] if r.variable == "temperature_2m"]
    assert [r.observation_time_utc for r in hourly] == ["2026-12-22T15:30:00Z", "2026-12-22T16:30:00Z",
                                                         "2026-12-22T17:30:00Z"]
    assert hourly[2].missing and hourly[2].value is None and hourly[2].missing_reason == "null in Open-Meteo response"
    rh = [r for r in out["hourly"] if r.variable == "relative_humidity_2m"]
    assert rh[1].quality_flag == "failed_range_check" and rh[1].value == 140 and not rh[1].quality_ok
    gust = next(r for r in out["hourly"] if r.variable == "wind_gusts_10m")
    assert gust.aggregation == "preceding_hour_max" and gust.record_kind == "model_forecast"
    day = next(r for r in out["daily"] if r.variable == "temperature_2m_max")
    assert day.observation_time_utc == "2026-12-21T18:30:00Z" and day.observation_end_utc == "2026-12-22T18:29:59Z"
    assert day.aggregation == "daily_max"


def test_forecast_unit_mismatch_is_rejected() -> None:
    body = forecast_body()
    body["hourly_units"]["wind_speed_10m"] = "km/h"
    c, _ = client({"api.open-meteo.com/v1/forecast": (200, body)})
    with pytest.raises(SourceError) as e:
        OpenMeteoProvider(c).forecast(11.35, 76.70, days=2, retrieved=NOW)
    assert e.value.code == "unit_mismatch"


def test_archive_missing_reasons_and_gust_instant() -> None:
    c, http = client({"archive-api.open-meteo.com": (200, archive_body())})
    recs = OpenMeteoProvider(c).archive(11.35, 76.70, date(2026, 12, 16), date(2026, 12, 17), model="era5",
                                        retrieved=NOW)
    assert "models=era5" in http.urls[0]
    cc = [r for r in recs if r.variable == "cloud_cover"]
    assert "null in ERA5 reanalysis response" in cc[0].missing_reason
    assert cc[2].missing_reason.startswith("not yet published")
    assert all(r.record_kind == "reanalysis" and r.dataset == "historical" for r in recs)
    assert next(r for r in recs if r.variable == "wind_gusts_10m").aggregation == "instant"
    assert recs[0].spatial_resolution.startswith("0.25°")
    with pytest.raises(ValueError):
        OpenMeteoProvider(c).archive(11.35, 76.70, date(2025, 1, 1), date(2026, 12, 1), model="era5", retrieved=NOW)


def test_http_client_retries_then_reports() -> None:
    calls = {"n": 0}

    def flaky(url: str) -> tuple[int, bytes]:
        calls["n"] += 1
        return (200, b"") if calls["n"] == 1 else (200, b'{"ok": 1}')

    c, _ = client({"x": flaky})
    assert c.get_json("https://x", {})[0] == {"ok": 1}
    c2, _ = client({"x": socket.timeout("t")})
    with pytest.raises(SourceError) as e:
        c2.get_json("https://x", {})
    assert e.value.code == "timeout"
    c3, _ = client({"x": (400, b'{"reason": "Subset time period exceeds maximum"}')})
    with pytest.raises(SourceError) as e:
        c3.get_json("https://x", {})
    assert "maximum" in str(e.value)


# ---------------------------------------------------------------- records / store
def rec(**kw: Any) -> EnvRecord:
    base = dict(dataset="historical", record_kind="reanalysis", source="s", product_id="era5", variable="temperature_2m",
                value=10.0, unit="°C", latitude=11.25, longitude=76.75, observation_time_utc="2026-12-01T00:00:00Z",
                retrieval_time_utc="2026-12-22T00:00:00Z", spatial_resolution="0.25°", temporal_resolution="hourly")
    return EnvRecord(**{**base, **kw})


def test_record_validation_and_normalization() -> None:
    r = rec(observation_time_utc="2026-12-01T05:30:00+05:30")
    assert r.observation_time_utc == "2026-12-01T00:00:00Z"
    with pytest.raises(ValueError):
        rec(observation_time_utc="2026-12-01T00:00:00")  # naive timestamps are never guessed
    with pytest.raises(ValueError):
        rec(latitude=95.0)
    with pytest.raises(ValueError):
        rec(dataset="weather_observations")
    assert rec(value=float("nan")).missing
    assert rec(value=120.0).quality_flag == "failed_range_check"
    assert rec(value=None).quality_flag == "missing"


def test_store_upsert_prevents_duplicates(tmp_path: Path) -> None:
    st = EnvStore(tmp_path / "e.db")
    assert st.upsert([rec(), rec(value=11.0)]) == (1, 0)  # same identity in one batch
    assert st.upsert([rec(value=12.0)]) == (0, 1)
    rows = st.query("historical")
    assert len(rows) == 1 and rows[0]["value"] == 12.0
    st.close()


# ---------------------------------------------------------------- service, export, ML, routes
def make_svc(tmp_path: Path, routes: dict[str, Any] | None = None) -> EnvironmentService:
    c, _ = client(routes or {"api.open-meteo.com/v1/forecast": (200, forecast_body()),
                             "archive-api.open-meteo.com": (200, archive_body()), **modis_routes()})
    return EnvironmentService(EnvironmentConfig(db_path=str(tmp_path / "env.db"), region=(76.68, 11.39, 76.72, 11.43),
                                                point=(11.35, 76.70)),
                              open_meteo=OpenMeteoProvider(c), modis=ModisLstProvider(c), now_fn=lambda: NOW)


def test_collection_keeps_datasets_separate_and_filters(tmp_path: Path) -> None:
    svc = make_svc(tmp_path)
    res = svc.collect_forecast()
    assert [r["dataset"] for r in res] == ["weather_current", "weather_forecast", "weather_forecast"]
    svc.collect_historical(date(2026, 12, 16), date(2026, 12, 17), "era5")
    hist = svc.records("historical", limit=10000)
    assert hist["total"] == 3 * 13 and all(r["record_kind"] == "reanalysis" for r in hist["records"])
    fc = svc.records("weather_forecast", limit=10000)
    assert all(r["record_kind"] == "model_forecast" for r in fc["records"])
    only = svc.records("historical", variables="temperature_2m", start="2026-12-16T23:00:00Z", quality="ok")
    assert only["total"] == 1 and only["records"][0]["value"] == 10.8
    assert svc.records("historical", bbox="70,10,71,11")["total"] == 0
    with pytest.raises(EnvironmentError_):
        svc.records("historical", bbox="77,10,76,11")
    with pytest.raises(EnvironmentError_):
        svc.collect_historical(date(2026, 12, 20), date(2026, 12, 23), "era5")  # future end → forecast dataset
    svc.collect_thermal(date(2026, 11, 20), date(2026, 12, 22), products=["MYD11A2"])
    summ = svc.thermal_summary(product="MYD11A2.061", part="day", quality="ok")
    p = summ["periods"][0]
    assert p["pixels"] == 9 and p["valid_pixels"] == 8 and p["flags"]["not_produced_cloud"] == 1
    assert p["min_c"] == round(14323 * 0.02 - 273.15, 2)
    ds = {(d["dataset"], d["product_id"]): d for d in svc.datasets()["datasets"]}
    assert ds[("thermal", "MYD11A2.061")]["freshness"]["state"] == "fresh"
    assert ds[("historical", "era5")]["missing"] >= 13


def test_failed_retrieval_is_logged_not_hidden(tmp_path: Path) -> None:
    svc = make_svc(tmp_path, {"api.open-meteo.com": socket.timeout("t")})
    with pytest.raises(SourceError):
        svc.collect_forecast()
    retr = svc.sources()["retrievals"]
    assert retr and retr[0]["ok"] is False and "timeout" in retr[0]["error"]
    assert svc.ensure_forecast()["code"] == "timeout"


def test_export_csv_and_parquet_round_trip(tmp_path: Path) -> None:
    svc = make_svc(tmp_path)
    svc.collect_historical(date(2026, 12, 16), date(2026, 12, 17), "era5")
    body, media, name = svc.export("historical", "csv", variables="temperature_2m,cloud_cover")
    rows = list(csv.DictReader(io.StringIO(body.decode())))
    assert media.startswith("text/csv") and name.endswith(".csv") and len(rows) == 6
    assert rows[0]["observation_time_utc"].endswith("Z") and json.loads(rows[0]["source_meta"])["model"] == "era5"
    pq = pytest.importorskip("pyarrow.parquet")
    body, media, name = svc.export("historical", "parquet")
    table = pq.read_table(io.BytesIO(body))
    assert table.num_rows == 39 and table.schema.field("value").type.equals(__import__("pyarrow").float64())
    assert b"fireline.dataset" in table.schema.metadata
    assert table.column("missing").to_pylist().count(True) >= 13
    with pytest.raises(EnvironmentError_):
        svc.export("historical", "xlsx")


def test_ml_mission_inputs_match_contract(tmp_path: Path) -> None:
    svc = make_svc(tmp_path)
    svc.collect_forecast()
    out = ml.mission_inputs(svc)
    assert out["fields"] == {"wind_speed": 0.51, "wind_dir_deg": 259.0}  # from 79° → toward 259°
    assert "moisture" in out["not_provided"] and out["validated_against_contract"]
    fc = ml.mission_inputs(svc, source="forecast", at="2026-12-22T16:40:00Z")
    assert fc["valid_time_utc"] == "2026-12-22T16:30:00Z" and fc["fields"]["wind_dir_deg"] == 270.0
    with pytest.raises(EnvironmentError_):
        ml.mission_inputs(svc, source="forecast", at="2026-12-30T00:00:00Z")
    feats = ml.features(svc, "weather_forecast", products="open-meteo:best_match:hourly")
    assert len(feats["rows"]) == 3 and feats["columns"]["wind_speed_10m"]["unit"] == "m/s"
    assert feats["rows"][2]["temperature_2m"] is None  # missing stays null


def test_environment_routes(tmp_path: Path) -> None:
    svc = make_svc(tmp_path)
    store = RunStore(tmp_path / "db.sqlite")
    sat = SatelliteService(store=store, config=SatelliteConfig(api_key=None, scheduler_enabled=False))
    app = create_app(store=store, satellite_service=sat, environment_service=svc)
    st, _, body = _asgi(app, "GET", "/api/environment/weather/current")
    cur = json.loads(body)
    assert st == 200 and cur["record_kind"] == "model_estimate" and cur["variables"]["temperature_2m"]["unit"] == "°C"
    st, _, body = _asgi(app, "GET", "/api/environment/weather/forecast?part=daily")
    assert st == 200 and json.loads(body)["times_utc"] == ["2026-12-21T18:30:00Z", "2026-12-22T18:30:00Z"]
    st, _, body = _asgi(app, "GET", "/api/environment/historical?start=2026-12-16&end=2026-12-17")
    hist = json.loads(body)
    assert st == 200 and hist["record_kind"] == "reanalysis" and "not yet published" in " ".join(hist["missing_reasons"])
    st, h, body = _asgi(app, "GET", "/api/environment/export?dataset=historical&format=csv")
    assert st == 200 and "attachment" in h["content-disposition"] and body.startswith(b"record_id,")
    st, _, body = _asgi(app, "GET", "/api/environment/records?dataset=nope")
    assert st == 400 and json.loads(body)["code"] == "invalid_dataset"
    st, _, body = _asgi(app, "GET", "/api/environment/ml/mission-inputs")
    assert st == 200 and json.loads(body)["target_contract"] == "fireline.contracts.MissionConfig"
    st, _, body = _asgi(app, "GET", "/api/environment/ml/schema")
    assert st == 200 and "moisture" in json.loads(body)["ml_system_inputs_inspected"]["fireline.contracts.MissionConfig"]
    st, _, body = _asgi(app, "GET", "/api/environment/datasets")
    assert st == 200 and json.loads(body)["datasets"]
    store.close()


def test_thermal_collection_is_incremental(tmp_path: Path) -> None:
    svc = make_svc(tmp_path)
    http = svc.modis.client._get
    svc.collect_thermal(date(2026, 11, 20), date(2026, 12, 22), products=["MYD11A2"])
    n_first = sum("/subset" in u for u in http.urls)
    http.urls.clear()
    res = svc.collect_thermal(date(2026, 11, 20), date(2026, 12, 22), products=["MYD11A2"])
    # Second run re-fetches only the newest stored composite (2026-12-03), not 2026-11-25.
    subs = [u for u in http.urls if "/subset" in u]
    assert subs and all("startDate=A2026337" in u for u in subs) and len(subs) == n_first
    assert res[0]["inserted"] == 0 and res[0]["updated"] == 18 and res[0]["records"] == 18  # 9 px x day/night


def test_pixel_identity_is_independent_of_header_rounding() -> None:
    from fireline.environment.modis_lst import pixel_grid
    # Same pixels requested with a different extent: ORNL's centimetre rounding of the corner differs.
    shifted = {**HEADER, "xllcorner": "8359087.984", "yllcorner": "1267623.586"}
    a, b = pixel_grid(HEADER), pixel_grid(shifted)
    assert a == b
    gr, gc, _, _ = a[4]
    assert (gc // 1200, gr // 1200) == (25, 7)  # ORNL reported tile h25v07 for this location
    bigger = {**HEADER, "xllcorner": str(8359087.98 - 926.6254330558338), "ncols": 5}
    assert pixel_grid(bigger)[1][:2] == a[0][:2]  # one column further west: same global pixel
