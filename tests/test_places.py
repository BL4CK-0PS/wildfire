"""A user-entered place becomes a simulation with that location's elevation and weather."""
import io
import json
import math
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from fireline.api import create_app
from fireline.environment.http import JsonClient
from fireline.eval import run
from fireline.models import Scenario, State
from fireline.places import PlaceError, build_place_scenario


FOREST, WATER, TOWN = (33, 138, 33), (134, 202, 227), (255, 0, 0)


def land_png(colour, centre=None) -> bytes:
    image = Image.new("RGB", (64, 64), colour)
    if centre:
        image.paste(centre, (28, 28, 37, 37))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def terrain_png(tile_y: int, height) -> bytes:
    """Terrarium tile: fixed height, or 1 m lower per pixel southward from 1000 m at 11.67 N."""
    origin = (1 - math.asinh(math.tan(math.radians(11.67))) / math.pi) / 2 * 4096 * 256
    image = Image.new("RGB", (256, 256))
    for j in range(256):
        value = round(height if height is not None else 1000 - (tile_y * 256 + j - origin)) + 32768
        image.paste((value // 256, value % 256, 0), (0, j, 256, j + 1))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def fake_client(*, places=True, height=None, land=None) -> JsonClient:
    """Map and weather services stand-in: land rises to the north unless ``height`` is fixed."""

    def get(url: str, timeout: float):
        u, q = urlparse(url), parse_qs(urlparse(url).query)
        if u.hostname.startswith("gibs"):
            return 200, land or land_png(FOREST)
        if "terrarium" in u.path:
            return 200, terrain_png(int(u.path.split("/")[-1].removesuffix(".png")), height)
        if u.hostname.startswith("geocoding"):
            hits = [{"name": "Bandipur", "admin1": "Elsewhere", "country": "Nepal", "latitude": 27.9, "longitude": 84.4},
                    {"name": "Bandipur", "admin1": "Karnataka", "country": "India", "latitude": 11.67, "longitude": 76.63}]
            body = {"results": hits} if places else {}
        else:
            values = {"temperature_2m": 30.0, "relative_humidity_2m": 20.0,
                      "wind_speed_10m": 4.0, "wind_direction_10m": 270.0}
            body = ({"hourly": {k: [v] * 24 for k, v in values.items()}} if "start_date" in q
                    else {"current": values})
        return 200, json.dumps(body).encode()

    return JsonClient(http_get=get, retries=0)


def test_named_place_uses_the_matching_region_weather_and_elevation() -> None:
    s = build_place_scenario("Bandipur, Karnataka", None, fake_client())
    assert "11.670" in s["description"] and "76.630" in s["description"]
    assert s["wind_speed"] == 4.0 and s["wind_dir_deg"] == 90  # wind FROM west pushes fire east
    assert 0.05 <= s["moisture"] < 0.10
    assert s["ignitions"] == [[32, 32]]
    assert all(col > 32 for _, col in s["assets"])
    assert s["elevation"][0][0] > s["elevation"][-1][0]  # row 0 is north
    assert s["elevation"][32][32] == pytest.approx(1000, abs=5)  # the place itself, at its own height


def test_coordinates_and_date_are_accepted_without_geocoding() -> None:
    s = build_place_scenario("11.67, 76.63", "2019-02-24", fake_client(places=False))
    assert "2019-02-24" in s["name"]


@pytest.mark.parametrize("query,client", [
    ("Nowhereville", fake_client(places=False)),
    ("95, 10", fake_client()),
    ("0.0, -30.0", fake_client(height=0.0)),
])
def test_unusable_places_are_rejected(query, client) -> None:
    with pytest.raises(PlaceError):
        build_place_scenario(query, None, client)


def test_supplied_elevation_drives_the_simulation_terrain() -> None:
    sc = Scenario(elevation=((100.0, 100.0), (500.0, 500.0)))
    elevation = State.create(sc).elevation
    assert np.allclose(elevation[0], 100.0) and np.allclose(elevation[-1], 500.0)
    assert sc.config_hash() != Scenario().config_hash()


def test_route_returns_a_runnable_scenario_and_reports_unknown_places() -> None:
    app = create_app()
    client = TestClient(app)
    app.state.place_client = fake_client()
    s = client.post("/api/places/scenario", json={"query": "Bandipur, Karnataka"})
    assert s.status_code == 200, s.text
    payload = {k: s.json()[k] for k in ("seed", "steps", "wind_speed", "wind_dir_deg", "moisture", "elevation", "fuel", "ignitions")}
    payload["ignitions"] = [{"row": r, "col": c} for r, c in payload["ignitions"]]
    run = client.post("/api/benchmark", json={"scenario": {**payload, "steps": 2, "scenario_id": "p"}})
    assert run.status_code == 200, run.text
    app.state.place_client = fake_client(places=False)
    assert client.post("/api/places/scenario", json={"query": "Nowhereville"}).status_code == 404


def test_land_cover_becomes_fuel_and_fire_starts_on_the_nearest_land() -> None:
    s = build_place_scenario("11.67, 76.63", None, fake_client(land=land_png(FOREST, centre=WATER)))
    row, col = s["ignitions"][0]
    assert s["fuel"][32][32] == 0.0 and s["fuel"][0][0] == 1.0
    assert s["fuel"][row][col] == 1.0 and (row, col) != (32, 32)
    assert all(s["fuel"][r][c] > 0.05 for r, c in s["assets"])
    assert s["lat"] == 11.67 and s["weather"]["temperature_c"] == 30.0


def test_a_place_with_nothing_to_burn_is_rejected() -> None:
    with pytest.raises(PlaceError):
        build_place_scenario("11.67, 76.63", None, fake_client(land=land_png(WATER)))


def test_supplied_fuel_drives_the_simulation() -> None:
    sc = Scenario(fuel=((0.0, 0.0), (1.0, 1.0)))
    fuel = State.create(sc).fuel
    assert fuel[0, 0] == 0.0 and fuel[-1, -1] == 1.0
    assert sc.config_hash() != Scenario().config_hash()


def test_fire_in_a_town_starts_on_nearby_vegetation_and_spreads() -> None:
    """Built-up ground cannot carry a fire, so starting there left the map frozen at 1 ha."""
    s = build_place_scenario("11.67, 76.63", None, fake_client(land=land_png(FOREST, centre=TOWN)))
    row, col = s["ignitions"][0]
    assert s["fuel"][row][col] == 1.0
    assert "km from the centre" in s["description"]
    scenario = Scenario(steps=12, wind_speed=s["wind_speed"], moisture=s["moisture"], ignitions=((row, col),),
                        fuel=tuple(map(tuple, s["fuel"])))
    assert run(scenario, "freeburn")["burned_area_ha"] > 10


def test_ambiguous_names_list_the_other_matches() -> None:
    assert "Bandipur, Karnataka, India" in build_place_scenario("Bandipur", None, fake_client())["description"]
    assert "Also found" not in build_place_scenario("Bandipur, Karnataka", None, fake_client())["description"]


def test_fire_stays_near_the_place_even_when_better_fuel_is_far_away() -> None:
    farmland = Image.new("RGB", (64, 64), (153, 147, 86))
    farmland.paste(TOWN, (28, 28, 37, 37))
    farmland.paste(FOREST, (0, 0, 8, 8))
    buffer = io.BytesIO()
    farmland.save(buffer, "PNG")
    s = build_place_scenario("11.67, 76.63", None, fake_client(land=buffer.getvalue()))
    row, col = s["ignitions"][0]
    assert max(abs(row - 32), abs(col - 32)) <= 16
    assert "burns poorly" in s["description"]
    assert all(c > col for _, c in s["assets"])  # downwind (east) of the fire itself


def limited_client(*blocked: str) -> JsonClient:
    """Services stand-in where the named weather paths have run out of quota."""
    working = fake_client()._get
    now = datetime.now(timezone.utc) + timedelta(hours=5.5)
    times = [(now + timedelta(hours=h)).strftime("%Y-%m-%dT%H:00") for h in range(-30, 6)]
    hourly = {"time": times, "temperature_2m": [float(i) for i in range(36)], "relative_humidity_2m": [40.0] * 36,
              "wind_speed_10m": [3.0] * 36, "wind_direction_10m": [270.0] * 36}

    def get(url, timeout):
        if any(path in url for path in blocked):
            return 429, b"{}"
        if "/v1/archive" in url:
            return 200, json.dumps({"utc_offset_seconds": 19800, "hourly": hourly}).encode()
        return working(url, timeout)

    return JsonClient(http_get=get, retries=0)


def test_current_weather_falls_back_to_todays_hourly_record_when_the_live_quota_is_used_up() -> None:
    s = build_place_scenario("11.67, 76.63", None, limited_client("/v1/forecast"))
    assert s["weather"]["temperature_c"] == 30.0  # index 30 is the current local hour, not a later one
    assert "local" in s["weather"]["when"] and s["name"].endswith("(now)")


def test_a_clear_message_is_shown_only_when_every_weather_source_is_out_of_quota() -> None:
    app = create_app()
    app.state.place_client = limited_client("/v1/forecast", "/v1/archive")
    reply = TestClient(app).post("/api/places/scenario", json={"query": "11.67, 76.63"})
    assert reply.status_code == 503 and "hourly limit" in reply.json()["detail"]
