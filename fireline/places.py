"""Turn a place a user types into a simulation scenario for that location.

Location, elevation and weather come from Open-Meteo; vegetation, water and towns from
NASA's MODIS land cover (500 m, so small ponds are missed). Protected assets are synthetic.
"""
from __future__ import annotations

import io
import math
from functools import lru_cache
from typing import Any

from PIL import Image

from .environment.http import JsonClient, SourceError
from .models import CELL_SIZE_M, N

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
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

WEATHER_VARS = ("temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m")
SAMPLES = 10  # elevation samples per side: 100 points is one Open-Meteo request
AFTERNOON_HOUR = 13  # local time, when fire weather is usually worst


class PlaceError(ValueError):
    """The place cannot be found or cannot be simulated."""


def _locate(query: str, client: JsonClient) -> tuple[str, float, float]:
    parts = [p.strip() for p in query.split(",")]
    try:
        lat, lon = (float(p) for p in parts)
    except ValueError:
        pass
    else:
        if not (-85.0 <= lat <= 85.0 and -180.0 <= lon <= 180.0):
            raise PlaceError("Latitude must be within ±85 and longitude within ±180.")
        return f"{lat:.3f}, {lon:.3f}", lat, lon

    data, _ = client.get_json(GEOCODE_URL, {"name": parts[0], "count": 10})
    hits = data.get("results") or []
    if not hits:
        raise PlaceError(f"No place found for '{query}'. Try a town name or 'lat, lon'.")
    wanted = [p.lower() for p in parts[1:] if p]

    def score(hit: dict[str, Any]) -> int:
        region = " ".join(str(hit.get(k, "")) for k in ("admin1", "admin2", "country")).lower()
        return sum(w in region for w in wanted)

    best = max(hits, key=score)  # ties keep the geocoder's own ranking
    label = ", ".join(str(best[k]) for k in ("name", "admin1", "country") if best.get(k))
    return label, float(best["latitude"]), float(best["longitude"])


@lru_cache(maxsize=64)  # terrain does not change, and Open-Meteo limits requests per minute
def _elevation(lat: float, lon: float, client: JsonClient) -> list[list[float]]:
    half_lat = N * CELL_SIZE_M / 2 / 111_320
    half_lon = half_lat / math.cos(math.radians(lat))
    step = [-1 + 2 * i / (SAMPLES - 1) for i in range(SAMPLES)]
    points = [(lat - half_lat * dy, lon + half_lon * dx) for dy in step for dx in step]  # north row first
    values: list[float] = []
    for i in range(0, len(points), 100):
        chunk = points[i:i + 100]
        data, _ = client.get_json(ELEVATION_URL, {
            "latitude": ",".join(f"{p[0]:.5f}" for p in chunk),
            "longitude": ",".join(f"{p[1]:.5f}" for p in chunk),
        })
        values.extend(float(v) for v in data["elevation"])
    if max(values) <= 0.0:
        raise PlaceError("That location looks like open sea, so there is nothing to burn.")
    return [values[r * SAMPLES:(r + 1) * SAMPLES] for r in range(SAMPLES)]


def _weather(lat: float, lon: float, date: str | None, client: JsonClient) -> dict[str, float]:
    params: dict[str, Any] = {"latitude": lat, "longitude": lon, "wind_speed_unit": "ms", "timezone": "auto"}
    if date:
        data, _ = client.get_json(ARCHIVE_URL, {**params, "start_date": date, "end_date": date,
                                                "hourly": ",".join(WEATHER_VARS)})
        values = {k: data["hourly"][k][AFTERNOON_HOUR] for k in WEATHER_VARS}
    else:
        data, _ = client.get_json(FORECAST_URL, {**params, "current": ",".join(WEATHER_VARS)})
        values = {k: data["current"][k] for k in WEATHER_VARS}
    if any(v is None for v in values.values()):
        raise PlaceError("No weather record for that date yet. Pick an earlier date or leave it blank.")
    return {k: float(v) for k, v in values.items()}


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
    label, lat, lon = _locate(query.strip(), client)
    elevation = _elevation(lat, lon, client)
    fuel = _fuel(lat, lon, client)
    w = _weather(lat, lon, date, client)

    toward = (w["wind_direction_10m"] + 180) % 360  # weather reports where wind comes FROM
    east, north = math.sin(math.radians(toward)), math.cos(math.radians(toward))
    centre = N // 2

    def cell(value: float) -> int:
        return max(1, min(N - 2, round(value)))

    assets = [[cell(centre - north * d + side * east), cell(centre + east * d + side * north)]
              for d, side in ((14, 0), (18, 8), (18, -8))]
    ignition = _nearest_burnable(fuel, centre, centre)
    assets = [_nearest_burnable(fuel, *a) for a in assets]
    moved = "" if ignition == [centre, centre] else " The centre cannot burn, so the fire starts beside it."
    when = f"{date} 13:00 local" if date else "current conditions"
    return {
        "id": f"place_{lat:.3f}_{lon:.3f}",
        "name": f"{label} ({date or 'now'})",
        "description": (
            f"Centred on {lat:.3f}, {lon:.3f}. Real elevation, land cover and weather ({when}: "
            f"{w['temperature_2m']:.0f} °C, {w['relative_humidity_2m']:.0f}% humidity). "
            f"Protected assets are synthetic.{moved}"
        ),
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
