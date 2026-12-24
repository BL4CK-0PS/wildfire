"""Turn a place a user types into a simulation scenario for that location.

Location and weather come from Open-Meteo, elevation from the AWS open terrain tiles (which have
no per-point quota, unlike Open-Meteo's), and vegetation, water and towns from NASA's MODIS land
cover (500 m, so small ponds are missed). Protected assets are synthetic.
"""
from __future__ import annotations

import io
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any

from PIL import Image

from .environment.http import JsonClient, SourceError
from .models import CELL_SIZE_M, N

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
TERRAIN_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
LOWEST_LAND_M = -430.0  # Dead Sea shore
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
LAND_COVER_URL = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"
LAND_COVER_LAYER = "MODIS_Combined_L3_IGBP_Land_Cover_Type_Annual"
LAND_COVER_YEAR = "2022-01-01"

# GIBS IGBP colour -> relative fuel load. Unlisted colours (no data) get DEFAULT_FUEL.
FUEL_BY_COLOUR = {
    (33, 138, 33): 1.0, (49, 204, 49): 1.0, (152, 204, 49): 1.0, (150, 250, 150): 1.0,
    (141, 186, 141): 1.0,  # forests
    (186, 141, 141): 0.8, (245, 222, 179): 0.6,  # closed and open shrubland
    (218, 235, 157): 0.8, (255, 213, 0): 0.7, (240, 185, 103): 0.7,  # savanna, grassland
    (71, 131, 181): 0.3,  # wetland
    (250, 239, 115): 0.45, (153, 147, 86): 0.55,  # cropland and crop mosaic
    (255, 0, 0): 0.15,  # built-up
    (255, 255, 255): 0.0, (134, 202, 227): 0.0,  # snow and ice, water
    (191, 191, 189): 0.1,  # barren
}
DEFAULT_FUEL = 0.5
BURNABLE = 0.05  # the fire model cannot ignite cells at or below this
# Measured with unsuppressed fires: 0.7 and up always spreads, 0.55 usually does, towns (0.15) die at 1 ha.
SUSTAINS_FIRE, CARRIES_FIRE = 0.7, 0.55
NEAR_CELLS = 16  # 1.6 km: how far a fire may start from the place before nearness wins over fuel

WEATHER_VARS = ("temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m")
AFTERNOON_HOUR = 13  # local time, when fire weather is usually worst


class PlaceError(ValueError):
    """The place cannot be found or cannot be simulated."""


def _locate(query: str, client: JsonClient) -> tuple[str, float, float, list[str]]:
    """Label, latitude, longitude and, for a bare name, other places that share it."""
    parts = [p.strip() for p in query.split(",")]
    try:
        lat, lon = (float(p) for p in parts)
    except ValueError:
        pass
    else:
        if not (-85.0 <= lat <= 85.0 and -180.0 <= lon <= 180.0):
            raise PlaceError("Latitude must be within ±85 and longitude within ±180.")
        return f"{lat:.3f}, {lon:.3f}", lat, lon, []

    data, _ = client.get_json(GEOCODE_URL, {"name": parts[0], "count": 10})
    hits = data.get("results") or []
    if not hits:
        raise PlaceError(f"No place found for '{query}'. Try a town name or 'lat, lon'.")
    wanted = [p.lower() for p in parts[1:] if p]

    def score(hit: dict[str, Any]) -> int:
        region = " ".join(str(hit.get(k, "")) for k in ("admin1", "admin2", "country")).lower()
        return sum(w in region for w in wanted)

    best = max(hits, key=score)  # ties keep the geocoder's own ranking

    def label(hit: dict[str, Any]) -> str:
        return ", ".join(str(hit[k]) for k in ("name", "admin1", "country") if hit.get(k))

    others = [] if wanted else [label(h) for h in hits if h is not best][:3]
    return label(best), float(best["latitude"]), float(best["longitude"]), others


@lru_cache(maxsize=64)  # terrain does not change
def _elevation(lat: float, lon: float, client: JsonClient) -> list[list[float]]:
    """Height of every grid cell, from Terrarium tiles (metres = R * 256 + G + B / 256 - 32768)."""
    half_lat = N * CELL_SIZE_M / 2 / 111_320
    half_lon = half_lat / math.cos(math.radians(lat))
    # About 38 m per pixel at the equator; coarser zoom near the poles, where tiles cover less ground.
    zoom = 12 + math.floor(math.log2(math.cos(math.radians(lat))) + 1e-9) if abs(lat) > 60 else 12
    size = 2 ** zoom * 256
    at = [-1 + (2 * i + 1) / N for i in range(N)]  # cell centres, west to east and north to south
    xs = [int(((lon + half_lon * d + 180) % 360) / 360 * size) for d in at]
    ys = [int((1 - math.asinh(math.tan(math.radians(lat - half_lat * d))) / math.pi) / 2 * size) for d in at]

    def tile(key: tuple[int, int]) -> Image.Image:
        body = client.get_bytes(TERRAIN_URL.format(z=zoom, x=key[0], y=key[1]), {})
        try:
            return Image.open(io.BytesIO(body)).convert("RGB")
        except OSError as exc:
            raise SourceError("terrain reply was not an image", code="invalid") from exc

    keys = sorted({(x // 256, y // 256) for x in xs for y in ys})
    with ThreadPoolExecutor(4) as pool:
        tiles = dict(zip(keys, pool.map(tile, keys)))

    def height(x: int, y: int) -> float:
        r, g, b = tiles[x // 256, y // 256].getpixel((x % 256, y % 256))
        return round(max(LOWEST_LAND_M, r * 256 + g + b / 256 - 32768), 1)  # tiles include the sea floor

    rows = [[height(x, y) for x in xs] for y in ys]
    if max(map(max, rows)) <= 0.0:
        raise PlaceError("That location looks like open sea, so there is nothing to burn.")
    return rows


def _weather(lat: float, lon: float, date: str | None, client: JsonClient) -> tuple[dict[str, float], str]:
    """Weather values and a phrase saying when they apply."""
    params: dict[str, Any] = {"latitude": lat, "longitude": lon, "wind_speed_unit": "ms", "timezone": "auto"}
    if date:
        data, _ = client.get_json(ARCHIVE_URL, {**params, "start_date": date, "end_date": date,
                                                "hourly": ",".join(WEATHER_VARS)})
        values, when = {k: data["hourly"][k][AFTERNOON_HOUR] for k in WEATHER_VARS}, f"{date} 13:00 local"
    else:
        try:
            data, _ = client.get_json(FORECAST_URL, {**params, "current": ",".join(WEATHER_VARS)})
            values, when = {k: data["current"][k] for k in WEATHER_VARS}, "current conditions"
        except SourceError:  # over quota or down: the archive service has its own quota and covers today
            values, when = _this_hour(params, client)
    if any(v is None for v in values.values()):
        raise PlaceError("No weather record for that date yet. Pick an earlier date or leave it blank.")
    return {k: float(v) for k, v in values.items()}, when


def _this_hour(params: dict[str, Any], client: JsonClient) -> tuple[dict[str, float | None], str]:
    now = datetime.now(timezone.utc)
    data, _ = client.get_json(ARCHIVE_URL, {**params, "start_date": f"{now - timedelta(days=1):%Y-%m-%d}",
                                            "end_date": f"{now:%Y-%m-%d}", "hourly": ",".join(WEATHER_VARS)})
    local_now = f"{now + timedelta(seconds=data['utc_offset_seconds']):%Y-%m-%dT%H:%M}"
    hourly = data["hourly"]
    past = [i for i, t in enumerate(hourly["time"])
            if t <= local_now and all(hourly[k][i] is not None for k in WEATHER_VARS)]
    if not past:
        return dict.fromkeys(WEATHER_VARS), ""
    return {k: hourly[k][past[-1]] for k in WEATHER_VARS}, f"{hourly['time'][past[-1]].replace('T', ' ')} local"


@lru_cache(maxsize=64)
def _fuel(lat: float, lon: float, client: JsonClient) -> list[list[float]]:
    half_lat = N * CELL_SIZE_M / 2 / 111_320
    half_lon = half_lat / math.cos(math.radians(lat))
    body = client.get_bytes(LAND_COVER_URL, {
        "SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "LAYERS": LAND_COVER_LAYER,
        "CRS": "EPSG:4326", "WIDTH": N, "HEIGHT": N, "FORMAT": "image/png", "TIME": LAND_COVER_YEAR,
        "BBOX": f"{lat - half_lat:.5f},{lon - half_lon:.5f},{lat + half_lat:.5f},{lon + half_lon:.5f}",
    })
    try:
        image = Image.open(io.BytesIO(body)).convert("RGB")
    except OSError as exc:
        raise SourceError("land cover reply was not an image", code="invalid") from exc
    return [[FUEL_BY_COLOUR.get(image.getpixel((c, r)), DEFAULT_FUEL) for c in range(N)] for r in range(N)]


def _nearest_burnable(fuel: list[list[float]], row: int, col: int) -> list[int]:
    cells = [(r, c) for r in range(1, N - 1) for c in range(1, N - 1) if fuel[r][c] > BURNABLE]
    if not cells:
        raise PlaceError("Nothing there can burn (water, ice or bare ground). Try another place.")
    return list(min(cells, key=lambda p: (p[0] - row) ** 2 + (p[1] - col) ** 2))


def _ignition(fuel: list[list[float]]) -> list[int]:
    """Cell near the centre inside vegetation that can carry a fire, falling back to farther or poorer land."""
    inner = range(1, N - 1)
    # Weakest cell of each 3x3 block, so the fire has somewhere to go.
    patch = {(r, c): min(fuel[r + i][c + j] for i in (-1, 0, 1) for j in (-1, 0, 1)) for r in inner for c in inner}

    def off(p: tuple[int, int]) -> float:
        return math.dist(p, (N // 2, N // 2))

    for need, reach in ((SUSTAINS_FIRE, NEAR_CELLS), (CARRIES_FIRE, NEAR_CELLS), (SUSTAINS_FIRE, N), (CARRIES_FIRE, N)):
        cells = [p for p, v in patch.items() if v >= need and off(p) <= reach]
        if cells:
            return list(min(cells, key=off))
    return _nearest_burnable(fuel, N // 2, N // 2)


def fuel_moisture(temp_c: float, humidity: float) -> float:
    """Fine-fuel equilibrium moisture (Simard 1968) as a fraction, clamped to the model range."""
    f, h = temp_c * 9 / 5 + 32, humidity
    if h < 10:
        emc = 0.03229 + 0.281073 * h - 0.000578 * h * f
    elif h < 50:
        emc = 2.22749 + 0.160107 * h - 0.01478 * f
    else:
        emc = 21.0606 + 0.005565 * h * h - 0.00035 * h * f - 0.483199 * h
    return max(0.05, min(0.8, emc / 100))


def build_place_scenario(query: str, date: str | None, client: JsonClient) -> dict[str, Any]:
    """Scenario preset (same shape as frontend/data/scenarios.json, plus elevation)."""
    label, lat, lon, others = _locate(query.strip(), client)
    elevation = _elevation(lat, lon, client)
    fuel = _fuel(lat, lon, client)
    w, when = _weather(lat, lon, date, client)

    toward = (w["wind_direction_10m"] + 180) % 360  # weather reports where wind comes FROM
    east, north = math.sin(math.radians(toward)), math.cos(math.radians(toward))
    centre = N // 2

    def cell(value: float) -> int:
        return max(1, min(N - 2, round(value)))

    ignition = _ignition(fuel)
    row, col = ignition
    assets = [[cell(row - north * d + side * east), cell(col + east * d + side * north)]
              for d, side in ((14, 0), (18, 8), (18, -8))]
    assets = [_nearest_burnable(fuel, *a) for a in assets]
    moved_km = math.dist(ignition, (centre, centre)) * CELL_SIZE_M / 1000
    moved = f" The fire starts in vegetation {moved_km:.1f} km from the centre." if moved_km else ""
    if fuel[row][col] < SUSTAINS_FIRE:
        moved += " The land here burns poorly, so expect a small fire."
    also = f" Also found: {'; '.join(others)}." if others else ""
    return {
        "id": f"place_{lat:.3f}_{lon:.3f}",
        "name": f"{label} ({date or 'now'})",
        "description": (
            f"Centred on {lat:.3f}, {lon:.3f}. Real elevation, land cover and weather ({when}: "
            f"{w['temperature_2m']:.0f} °C, {w['relative_humidity_2m']:.0f}% humidity). "
            f"Protected assets are synthetic.{moved}{also}"
        ),
        "place": label,
        "lat": lat,
        "lon": lon,
        "weather": {
            "temperature_c": w["temperature_2m"], "humidity_pct": w["relative_humidity_2m"],
            "wind_ms": w["wind_speed_10m"], "wind_from_deg": w["wind_direction_10m"], "when": when,
        },
        "seed": 7,
        "steps": 48,
        "wind_speed": round(w["wind_speed_10m"], 1),
        "wind_dir_deg": round(toward) % 360,
        "moisture": round(fuel_moisture(w["temperature_2m"], w["relative_humidity_2m"]), 2),
        "ignitions": [ignition],
        "assets": assets,
        "asset_ids": ["A_HUB", "A_NORTH", "A_SOUTH"],
        "elevation": elevation,
        "fuel": fuel,
    }
