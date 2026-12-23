"""A user-entered place becomes a simulation with that location's elevation and weather."""
import io
import json
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from fireline.api import create_app
from fireline.environment.http import JsonClient
from fireline.models import Scenario, State
from fireline.places import PlaceError, build_place_scenario


FOREST, WATER = (33, 138, 33), (134, 202, 227)


def land_png(colour, centre=None) -> bytes:
    image = Image.new("RGB", (64, 64), colour)
    if centre:
        image.paste(centre, (28, 28, 37, 37))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def fake_client(*, places=True, height=None, land=None) -> JsonClient:
    """Open-Meteo stand-in: elevation rises to the north unless ``height`` is fixed."""

    def get(url: str, timeout: float):
        u, q = urlparse(url), parse_qs(urlparse(url).query)
        if u.hostname.startswith("gibs"):
            return 200, land or land_png(FOREST)
        if u.hostname.startswith("geocoding"):
            hits = [{"name": "Bandipur", "admin1": "Elsewhere", "country": "Nepal", "latitude": 27.9, "longitude": 84.4},
                    {"name": "Bandipur", "admin1": "Karnataka", "country": "India", "latitude": 11.67, "longitude": 76.63}]
            body = {"results": hits} if places else {}
        elif u.path.endswith("elevation"):
            lats = [float(v) for v in q["latitude"][0].split(",")]
            assert len(lats) <= 100
            body = {"elevation": [height if height is not None else (v - 11) * 1000 for v in lats]}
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
