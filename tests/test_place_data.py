"""Every live-data endpoint answers for the requested place, and places never share readings."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from fireline.api import create_app
from fireline.environment.http import JsonClient
from fireline.environment.open_meteo import HOURLY_VARS, OpenMeteoProvider
from fireline.environment.service import EnvironmentConfig, EnvironmentService
from fireline.persistence import RunStore
from fireline.satellite.config import BoundingBox, SatelliteConfig
from fireline.satellite.imagery import ImageryConfig, ImageryService
from fireline.satellite.service import SatelliteService
from fireline.weather.service import WeatherConfig, WeatherService

OOTY, PARADISE = (11.41, 76.70), (39.76, -121.62)
PARIS = {"lat": 48.85, "lon": 2.35}


@pytest.fixture
def env(tmp_path):
    asked = []

    def get(url, timeout):
        q = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
        lat, lon = float(q["latitude"]), float(q["longitude"])
        asked.append((lat, lon))
        now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        hours = [(now + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(3)]
        units = {"temperature_2m": "°C", "apparent_temperature": "°C", "dew_point_2m": "°C", "relative_humidity_2m": "%"}
        body = {"latitude": lat, "longitude": lon, "utc_offset_seconds": 0, "elevation": 1.0, "timezone": "UTC",
                "current": {"time": hours[0], "interval": 900, "temperature_2m": lat}, "current_units": units,
                "hourly": {"time": hours, "temperature_2m": [lat] * 3}, "hourly_units": units,
                "daily": {"time": [hours[0][:10]]}, "daily_units": {}}
        return 200, json.dumps(body).encode()

    svc = EnvironmentService(EnvironmentConfig(db_path=str(tmp_path / "environment.db"), point=OOTY),
                             open_meteo=OpenMeteoProvider(JsonClient(http_get=get, retries=0)))
    svc.asked = asked
    return svc


def test_each_place_collects_and_reads_only_its_own_weather(env) -> None:
    there = env.at(*PARADISE)
    env.collect_forecast()
    there.collect_forecast()
    assert env.asked == [OOTY, PARADISE]
    for svc, (lat, _) in ((env, OOTY), (there, PARADISE)):
        rows = svc.store.query("weather_current", limit=None)
        assert {r["latitude"] for r in rows} == {lat}


def test_the_same_place_reuses_its_service_and_region_surrounds_it(env) -> None:
    there = env.at(*PARADISE)
    assert env.at(*PARADISE) is there and env.at(None, None) is env
    west, south, east, north = there.config.region
    assert west < PARADISE[1] < east and south < PARADISE[0] < north
    assert there.config.point == PARADISE and not there.config.collector_enabled


def test_environment_and_imagery_routes_answer_for_the_place(env, tmp_path) -> None:
    imagery = ImageryService(ImageryConfig(cache_dir=None))
    client = TestClient(create_app(db_path=":memory:", environment_service=env, imagery_service=imagery))
    here = client.get("/api/environment/datasets").json()
    there = client.get("/api/environment/datasets", params=PARIS).json()
    assert here["point"]["latitude"] == OOTY[0]
    assert there["point"] == {"latitude": 48.85, "longitude": 2.35}
    region = client.get("/api/satellite/imagery/status", params=PARIS).json()["region"]
    assert region["west"] < 2.35 < region["east"] and region["south"] < 48.85 < region["north"]
    assert client.get("/api/environment/datasets", params={"lat": 95, "lon": 0}).status_code == 422
    assert client.get("/api/environment/datasets", params={"lat": 10}).status_code == 422


def test_dashboard_weather_never_shows_another_places_reading() -> None:
    now = datetime.now(timezone.utc)

    def fake(url, timeout):
        q = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
        t = now.strftime("%Y-%m-%dT%H:%M")
        values = {"temperature_2m": float(q["latitude"]), "relative_humidity_2m": 50, "precipitation": 0,
                  "wind_speed_10m": 1, "wind_direction_10m": 90}
        return {"current": {"time": t, **values}, "hourly": {"time": [t], **{k: [v] for k, v in values.items()}}}

    svc = WeatherService(store=RunStore(":memory:"), config=WeatherConfig(latitude=OOTY[0], longitude=OOTY[1]), http_get_json=fake)
    svc.refresh()
    assert svc.get_current(lat=PARADISE[0], lon=PARADISE[1])["current"] is None
    svc.refresh(lat=PARADISE[0], lon=PARADISE[1])
    assert svc.get_current(lat=PARADISE[0], lon=PARADISE[1])["current"]["temperature_c"] == PARADISE[0]
    assert svc.get_current()["current"]["temperature_c"] == OOTY[0]


def test_satellite_status_says_no_detections_only_where_a_check_was_made() -> None:
    store = RunStore(":memory:")
    svc = SatelliteService(store=store, config=SatelliteConfig(api_key="x" * 32, scheduler_enabled=False))
    now = datetime.now(timezone.utc)
    store.save_satellite_ingestion(ingestion_id="a", started_at=now, finished_at=now, status="empty", provider_reachable=True,
                                   bbox=svc.config.bbox.to_dict(), day_range=1, sources=[])
    assert svc.get_status()["state_label"] == "NO DETECTIONS"
    paris = svc.get_status(BoundingBox(west=2, south=48, east=3, north=49))
    assert paris["state_label"] == "NO DATA YET" and paris["default_bbox"]["west"] == 2


def test_place_scenarios_name_their_place() -> None:
    scenarios = json.loads((Path(__file__).resolve().parent.parent / "frontend/data/scenarios.json").read_text(encoding="utf-8"))
    assert all(s["place"] and s["lat"] and s["lon"] for s in scenarios["scenarios"])
