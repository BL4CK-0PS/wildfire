"""Open-Meteo forecast (current, hourly, daily) and historical reanalysis (ERA5 / ERA5-Land).

Verified from the Open-Meteo documentation (quotes in docs/ENVIRONMENTAL_DATA.md):
- "Current conditions are based on 15-minutely weather model data." → model estimate, not a station.
- best_match "automatically combines the most suitable weather models"; the response does not
  report which model or resolution was used. Response latitude/longitude is "the center of the
  weather grid-cell which was used".
- Historical: ERA5 0.25° (~25 km), hourly, 1940 to present, "Daily with 5 days delay";
  ERA5-Land 0.1° (~11 km), hourly, 1950 to present, same delay.
- Aggregations: precipitation / rain = preceding hour sum; shortwave_radiation = preceding hour
  mean; wind_gusts_10m = preceding hour max (forecast) but instant (historical ERA5).
- Data licence: CC BY 4.0.
Wind direction convention is not stated by Open-Meteo; values are stored exactly as returned.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

from .http import JsonClient, SourceError
from .records import EnvRecord, iso_utc

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
SOURCE_FORECAST = "Open-Meteo Forecast API (CC BY 4.0)"
SOURCE_ARCHIVE = "Open-Meteo Historical Weather API (CC BY 4.0); Copernicus Climate Change Service ERA5"

HOURLY_VARS = ("temperature_2m", "relative_humidity_2m", "dew_point_2m", "apparent_temperature", "rain",
               "precipitation", "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m", "pressure_msl",
               "surface_pressure", "cloud_cover", "shortwave_radiation")
DAILY_VARS = ("temperature_2m_max", "temperature_2m_min", "apparent_temperature_max", "apparent_temperature_min",
              "precipitation_sum", "rain_sum", "precipitation_hours", "wind_speed_10m_max", "wind_gusts_10m_max",
              "wind_direction_10m_dominant", "shortwave_radiation_sum")

_HOURLY_AGG = {"rain": "preceding_hour_sum", "precipitation": "preceding_hour_sum",
               "shortwave_radiation": "preceding_hour_mean", "wind_gusts_10m": "preceding_hour_max"}
_DAILY_AGG = {"temperature_2m_max": "daily_max", "temperature_2m_min": "daily_min",
              "apparent_temperature_max": "daily_max", "apparent_temperature_min": "daily_min",
              "precipitation_sum": "daily_sum", "rain_sum": "daily_sum", "precipitation_hours": "daily_count_hours",
              "wind_speed_10m_max": "daily_max", "wind_gusts_10m_max": "daily_max",
              "wind_direction_10m_dominant": "daily_dominant", "shortwave_radiation_sum": "daily_sum"}

ARCHIVE_MODELS: dict[str, dict[str, str]] = {
    "era5": {"resolution": "0.25° (~25 km) ERA5 grid", "period": "1940 to present",
             "title": "ERA5 reanalysis"},
    "era5_land": {"resolution": "0.1° (~11 km) ERA5-Land grid", "period": "1950 to present",
                  "title": "ERA5-Land reanalysis"},
}
FORECAST_RES = "Not reported by Open-Meteo (best_match: highest-resolution available model per variable and hour)"
MAX_ARCHIVE_DAYS = 366

_UNIT_FIX = {"°": "°", "W/m²": "W/m²", "MJ/m²": "MJ/m²", "h": "h"}


def _unit(u: str | None) -> str | None:
    if u is None:
        return None
    return {"%": "%", "°C": "°C", "mm": "mm", "m/s": "m/s", "hPa": "hPa"}.get(u, _UNIT_FIX.get(u, u))


def _check_units(units: dict[str, str], names: tuple[str, ...]) -> None:
    expected = {"temperature": "°C", "apparent": "°C", "dew_point": "°C", "relative_humidity": "%",
                "rain": "mm", "precipitation_sum": "mm", "precipitation": "mm", "wind_speed": "m/s",
                "wind_gusts": "m/s", "pressure": "hPa", "cloud_cover": "%"}
    for n in names:
        u = units.get(n)
        for prefix, exp in expected.items():
            if n.startswith(prefix) and n != "precipitation_hours" and u is not None and u != exp:
                raise SourceError(f"unexpected unit for {n}: {u!r} (expected {exp})", code="unit_mismatch")


def _local_to_utc(text: str, offset_s: int) -> datetime:
    """Open-Meteo times are local wall time at utc_offset_seconds (we request GMT for hourly)."""
    dt = datetime.fromisoformat(text)
    return (dt - timedelta(seconds=offset_s)).replace(tzinfo=timezone.utc)


class OpenMeteoProvider:
    def __init__(self, client: JsonClient | None = None) -> None:
        self.client = client or JsonClient(timeout_s=30.0, retries=2)

    @staticmethod
    def _base_meta(data: dict[str, Any], lat: float, lon: float, url: str) -> dict[str, Any]:
        return {"requested_latitude": lat, "requested_longitude": lon, "grid_elevation_m": data.get("elevation"),
                "utc_offset_seconds": data.get("utc_offset_seconds"), "timezone": data.get("timezone"),
                "request": url}

    def forecast(self, lat: float, lon: float, *, days: int, retrieved: datetime) -> dict[str, list[EnvRecord]]:
        """One call → current (model estimate), hourly and daily forecast records."""
        params = {"latitude": lat, "longitude": lon, "current": ",".join(HOURLY_VARS),
                  "hourly": ",".join(HOURLY_VARS), "daily": ",".join(DAILY_VARS), "forecast_days": days,
                  "timezone": "auto", "wind_speed_unit": "ms", "precipitation_unit": "mm",
                  "temperature_unit": "celsius", "timeformat": "iso8601"}
        data, url = self.client.get_json(FORECAST_URL, params)
        for key in ("current", "hourly", "daily", "latitude", "longitude", "utc_offset_seconds"):
            if key not in data:
                raise SourceError(f"Open-Meteo forecast response missing {key!r}", code="invalid_response")
        off = int(data["utc_offset_seconds"])
        glat, glon = float(data["latitude"]), float(data["longitude"])
        meta = self._base_meta(data, lat, lon, url)
        _check_units(data.get("hourly_units", {}), HOURLY_VARS)
        _check_units(data.get("current_units", {}), HOURLY_VARS)
        out: dict[str, list[EnvRecord]] = {"current": [], "hourly": [], "daily": []}

        cur = data["current"]
        interval = int(cur.get("interval", 900))
        t_cur = _local_to_utc(cur["time"], off)
        for v in HOURLY_VARS:
            agg = _HOURLY_AGG.get(v, "instant").replace("preceding_hour", f"preceding_{interval}s")
            out["current"].append(EnvRecord(
                dataset="weather_current", record_kind="model_estimate", source=SOURCE_FORECAST,
                product_id="open-meteo:best_match:current", variable=v, value=cur.get(v),
                unit=_unit(data["current_units"].get(v)), latitude=glat, longitude=glon,
                observation_time_utc=iso_utc(t_cur), retrieval_time_utc=iso_utc(retrieved),
                spatial_resolution=FORECAST_RES, temporal_resolution=f"15-minutely model data (interval {interval} s)",
                aggregation=agg, missing_reason=None if cur.get(v) is not None else "null in Open-Meteo response",
                source_meta={**meta, "interval_s": interval, "raw_time": cur["time"]}))

        h = data["hourly"]
        for i, t in enumerate(h["time"]):
            tu = _local_to_utc(t, off)
            lead = round((tu - retrieved).total_seconds() / 3600.0, 2)
            for v in HOURLY_VARS:
                val = h.get(v, [None] * len(h["time"]))[i]
                out["hourly"].append(EnvRecord(
                    dataset="weather_forecast", record_kind="model_forecast", source=SOURCE_FORECAST,
                    product_id="open-meteo:best_match:hourly", variable=v, value=val,
                    unit=_unit(data["hourly_units"].get(v)), latitude=glat, longitude=glon,
                    observation_time_utc=iso_utc(tu), retrieval_time_utc=iso_utc(retrieved),
                    spatial_resolution=FORECAST_RES, temporal_resolution="hourly",
                    aggregation=_HOURLY_AGG.get(v, "instant"),
                    missing_reason=None if val is not None else "null in Open-Meteo response",
                    source_meta={**meta, "lead_hours": lead, "raw_time": t}))

        d = data["daily"]
        for i, t in enumerate(d["time"]):
            day_start = _local_to_utc(t + "T00:00", off)
            day_end = day_start + timedelta(days=1) - timedelta(seconds=1)
            for v in DAILY_VARS:
                val = d.get(v, [None] * len(d["time"]))[i]
                out["daily"].append(EnvRecord(
                    dataset="weather_forecast", record_kind="model_forecast", source=SOURCE_FORECAST,
                    product_id="open-meteo:best_match:daily", variable=v, value=val,
                    unit=_unit(data.get("daily_units", {}).get(v)), latitude=glat, longitude=glon,
                    observation_time_utc=iso_utc(day_start), observation_end_utc=iso_utc(day_end),
                    retrieval_time_utc=iso_utc(retrieved), spatial_resolution=FORECAST_RES,
                    temporal_resolution=f"daily (local day, {data.get('timezone')})",
                    aggregation=_DAILY_AGG[v],
                    missing_reason=None if val is not None else "null in Open-Meteo response",
                    source_meta={**meta, "local_date": t}))
        return out

    def archive(self, lat: float, lon: float, start: date, end: date, *, model: str,
                retrieved: datetime) -> list[EnvRecord]:
        if model not in ARCHIVE_MODELS:
            raise ValueError(f"unsupported reanalysis model {model!r}")
        if end < start:
            raise ValueError("end before start")
        if (end - start).days + 1 > MAX_ARCHIVE_DAYS:
            raise ValueError(f"at most {MAX_ARCHIVE_DAYS} days per request")
        params = {"latitude": lat, "longitude": lon, "start_date": start.isoformat(), "end_date": end.isoformat(),
                  "hourly": ",".join(HOURLY_VARS), "models": model, "timezone": "GMT", "wind_speed_unit": "ms",
                  "precipitation_unit": "mm", "temperature_unit": "celsius"}
        data, url = self.client.get_json(ARCHIVE_URL, params)
        if "hourly" not in data:
            raise SourceError("Open-Meteo archive response missing 'hourly'", code="invalid_response")
        _check_units(data.get("hourly_units", {}), HOURLY_VARS)
        off = int(data.get("utc_offset_seconds", 0))
        glat, glon = float(data["latitude"]), float(data["longitude"])
        meta = {**self._base_meta(data, lat, lon, url), "model": model}
        h = data["hourly"]
        times = h["time"]
        last_valid: dict[str, int] = {}
        for v in HOURLY_VARS:
            col = h.get(v) or []
            idx = [i for i, x in enumerate(col) if x is not None]
            last_valid[v] = idx[-1] if idx else -1
        info = ARCHIVE_MODELS[model]
        out: list[EnvRecord] = []
        for i, t in enumerate(times):
            tu = _local_to_utc(t, off)
            for v in HOURLY_VARS:
                col = h.get(v)
                val = col[i] if col else None
                if val is None:
                    reason = ("not yet published (Open-Meteo states ERA5 updates daily with about 5 days delay)"
                              if i > last_valid[v] else f"null in {info['title']} response for this variable")
                else:
                    reason = None
                agg = _HOURLY_AGG.get(v, "instant")
                if v == "wind_gusts_10m":
                    agg = "instant"  # historical API documents ERA5 gusts as instant
                out.append(EnvRecord(
                    dataset="historical", record_kind="reanalysis", source=SOURCE_ARCHIVE, product_id=model,
                    variable=v, value=val, unit=_unit(data["hourly_units"].get(v)), latitude=glat, longitude=glon,
                    observation_time_utc=iso_utc(tu), retrieval_time_utc=iso_utc(retrieved),
                    spatial_resolution=info["resolution"], temporal_resolution="hourly", aggregation=agg,
                    missing_reason=reason, source_meta={**meta, "raw_time": t}))
        return out
