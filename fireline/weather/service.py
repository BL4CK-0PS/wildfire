"""Real meteorological observation & forecast integration (Open-Meteo provider).

Design guarantees:
- Distinguishes current/observed weather (`record_kind='observed'`) from forecast
  weather (`record_kind='forecast'`) with explicit UTC timestamps.
- Persists fetched records in SQLite so offline status and cache age are honest.
- Never invents current weather values and never labels stale cached weather LIVE.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Callable

from ..persistence.store import RunStore

logger = logging.getLogger(__name__)

DEFAULT_WEATHER_BASE_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_WEATHER_LAT = 11.4102   # Ooty / Nilgiris, Tamil Nadu, India
DEFAULT_WEATHER_LON = 76.6950
DEFAULT_WEATHER_TIMEOUT_S = 10.0
DEFAULT_WEATHER_RECENT_MINUTES = 90.0
DEFAULT_WEATHER_STALE_MINUTES = 360.0

WEATHER_NOTE = (
    "Meteorological data from Open-Meteo (model-assimilated current analysis and hourly forecast). "
    "Weather context does not scientifically validate simulation physics."
)


class WeatherError(RuntimeError):
    """Raised when the external weather provider fails or returns invalid data."""


def _parse_float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value.strip())
    except ValueError:
        return default
    return parsed if math.isfinite(parsed) else default


def _parse_bool(value: str | None, default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _opt_finite(value: Any) -> float | None:
    if value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return round(val, 3) if math.isfinite(val) else None


def _record_id(provider: str, kind: str, lat: float, lon: float, ts_utc: str) -> str:
    raw = f"{provider}|{kind}|{lat:.4f}|{lon:.4f}|{ts_utc}".encode("utf-8")
    return f"wx_{hashlib.sha256(raw).hexdigest()[:24]}"


@dataclass(frozen=True)
class WeatherConfig:
    enabled: bool = True
    base_url: str = DEFAULT_WEATHER_BASE_URL
    latitude: float = DEFAULT_WEATHER_LAT
    longitude: float = DEFAULT_WEATHER_LON
    timeout_s: float = DEFAULT_WEATHER_TIMEOUT_S
    recent_minutes: float = DEFAULT_WEATHER_RECENT_MINUTES
    stale_minutes: float = DEFAULT_WEATHER_STALE_MINUTES
    forecast_hours: int = 12

    def __post_init__(self) -> None:
        if not (-90.0 <= float(self.latitude) <= 90.0):
            raise ValueError("Weather latitude must be within [-90, 90].")
        if not (-180.0 <= float(self.longitude) <= 180.0):
            raise ValueError("Weather longitude must be within [-180, 180].")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("Weather base_url must start with http:// or https://")

    @classmethod
    def from_env(cls) -> "WeatherConfig":
        return cls(
            enabled=_parse_bool(os.environ.get("WEATHER_ENABLED"), default=True),
            base_url=os.environ.get("WEATHER_BASE_URL", DEFAULT_WEATHER_BASE_URL).strip().rstrip("/"),
            latitude=_parse_float(os.environ.get("WEATHER_LAT"), DEFAULT_WEATHER_LAT),
            longitude=_parse_float(os.environ.get("WEATHER_LON"), DEFAULT_WEATHER_LON),
            timeout_s=max(1.0, min(_parse_float(os.environ.get("WEATHER_TIMEOUT_S"), DEFAULT_WEATHER_TIMEOUT_S), 30.0)),
            recent_minutes=max(15.0, min(_parse_float(os.environ.get("WEATHER_RECENT_MINUTES"), DEFAULT_WEATHER_RECENT_MINUTES), 720.0)),
            stale_minutes=max(60.0, min(_parse_float(os.environ.get("WEATHER_STALE_MINUTES"), DEFAULT_WEATHER_STALE_MINUTES), 2880.0)),
            forecast_hours=max(1, min(int(_parse_float(os.environ.get("WEATHER_FORECAST_HOURS"), 12.0)), 48)),
        )


HttpGetJsonFn = Callable[[str, float], dict[str, Any]]


def _default_http_get_json(url: str, timeout_s: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        method="GET",
        headers={
            "Accept": "application/json",
            "User-Agent": "TheFireline-Weather/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise WeatherError("Weather provider returned non-object JSON payload.")
    return parsed


class WeatherService:
    """Fetches, normalizes, caches, and serves genuine Open-Meteo weather data."""

    PROVIDER_NAME = "open-meteo"

    def __init__(
        self,
        *,
        store: RunStore,
        config: WeatherConfig | None = None,
        http_get_json: HttpGetJsonFn | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.store = store
        self.config = config or WeatherConfig.from_env()
        self._http_get_json = http_get_json or _default_http_get_json
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._lock = Lock()
        self._refresh_lock = Lock()
        self._last_error: str | None = None
        self._provider_reachable: bool | None = None
        self._last_attempt_utc: str | None = None
        self._last_success_utc: str | None = None

    def build_url(self, *, lat: float | None = None, lon: float | None = None) -> str:
        q_lat = self.config.latitude if lat is None else float(lat)
        q_lon = self.config.longitude if lon is None else float(lon)
        if not (-90.0 <= q_lat <= 90.0 and -180.0 <= q_lon <= 180.0):
            raise ValueError("Invalid coordinates for weather query.")
        params = urllib.parse.urlencode(
            {
                "latitude": f"{q_lat:.4f}",
                "longitude": f"{q_lon:.4f}",
                "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m",
                "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m",
                "wind_speed_unit": "ms",
                "timezone": "UTC",
                "forecast_hours": str(int(self.config.forecast_hours)),
            }
        )
        return f"{self.config.base_url}?{params}"

    def _normalize_payload(
        self,
        data: dict[str, Any],
        *,
        lat: float,
        lon: float,
        fetched_at: str,
    ) -> list[dict[str, Any]]:
        if data.get("error"):
            raise WeatherError(str(data.get("reason") or "Weather provider reported an error."))

        records: list[dict[str, Any]] = []
        current = data.get("current")
        if isinstance(current, dict):
            ts_dt = _parse_iso_utc(current.get("time"))
            if ts_dt is None:
                raise WeatherError("Weather provider current payload missing valid UTC timestamp.")
            ts_iso = ts_dt.isoformat()
            records.append(
                {
                    "record_id": _record_id(self.PROVIDER_NAME, "observed", lat, lon, ts_iso),
                    "provider": self.PROVIDER_NAME,
                    "latitude": round(lat, 5),
                    "longitude": round(lon, 5),
                    "record_kind": "observed",
                    "observed_at_utc": ts_iso,
                    "fetched_at_utc": fetched_at,
                    "temperature_c": _opt_finite(current.get("temperature_2m")),
                    "relative_humidity_pct": _opt_finite(current.get("relative_humidity_2m")),
                    "precipitation_mm": _opt_finite(current.get("precipitation")),
                    "wind_speed_ms": _opt_finite(current.get("wind_speed_10m")),
                    "wind_direction_deg": _opt_finite(current.get("wind_direction_10m")),
                    "raw": current,
                }
            )

        hourly = data.get("hourly")
        if isinstance(hourly, dict):
            times = hourly.get("time") or []
            temps = hourly.get("temperature_2m") or []
            hums = hourly.get("relative_humidity_2m") or []
            precips = hourly.get("precipitation") or []
            winds = hourly.get("wind_speed_10m") or []
            dirs = hourly.get("wind_direction_10m") or []
            for i, raw_ts in enumerate(times[: self.config.forecast_hours]):
                ts_dt = _parse_iso_utc(str(raw_ts))
                if ts_dt is None:
                    continue
                ts_iso = ts_dt.isoformat()
                row_raw = {
                    "time": raw_ts,
                    "temperature_2m": temps[i] if i < len(temps) else None,
                    "relative_humidity_2m": hums[i] if i < len(hums) else None,
                    "precipitation": precips[i] if i < len(precips) else None,
                    "wind_speed_10m": winds[i] if i < len(winds) else None,
                    "wind_direction_10m": dirs[i] if i < len(dirs) else None,
                }
                records.append(
                    {
                        "record_id": _record_id(self.PROVIDER_NAME, "forecast", lat, lon, ts_iso),
                        "provider": self.PROVIDER_NAME,
                        "latitude": round(lat, 5),
                        "longitude": round(lon, 5),
                        "record_kind": "forecast",
                        "observed_at_utc": ts_iso,
                        "fetched_at_utc": fetched_at,
                        "temperature_c": _opt_finite(row_raw["temperature_2m"]),
                        "relative_humidity_pct": _opt_finite(row_raw["relative_humidity_2m"]),
                        "precipitation_mm": _opt_finite(row_raw["precipitation"]),
                        "wind_speed_ms": _opt_finite(row_raw["wind_speed_10m"]),
                        "wind_direction_deg": _opt_finite(row_raw["wind_direction_10m"]),
                        "raw": row_raw,
                    }
                )

        if not records:
            raise WeatherError("Weather provider returned no valid current or forecast entries.")
        return records

    def refresh(self, *, lat: float | None = None, lon: float | None = None) -> dict[str, Any]:
        """Fetch real weather data from Open-Meteo and persist it to SQLite."""
        now_iso = self._now_fn().astimezone(timezone.utc).isoformat()
        if not self.config.enabled:
            return {
                "status": "disabled",
                "provider": self.PROVIDER_NAME,
                "provider_reachable": None,
                "saved_records": 0,
                "error": "Weather integration is disabled (WEATHER_ENABLED=false).",
            }
        if not self._refresh_lock.acquire(blocking=False):
            return {
                "status": "busy",
                "provider": self.PROVIDER_NAME,
                "provider_reachable": self._provider_reachable,
                "saved_records": 0,
                "error": "Weather refresh already in progress.",
            }
        try:
            q_lat = self.config.latitude if lat is None else float(lat)
            q_lon = self.config.longitude if lon is None else float(lon)
            url = self.build_url(lat=q_lat, lon=q_lon)
            try:
                raw_payload = self._http_get_json(url, self.config.timeout_s)
                records = self._normalize_payload(
                    raw_payload,
                    lat=q_lat,
                    lon=q_lon,
                    fetched_at=now_iso,
                )
            except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
                err = f"Weather provider unreachable ({type(exc).__name__})."
                with self._lock:
                    self._last_attempt_utc = now_iso
                    self._provider_reachable = False
                    self._last_error = err
                return {
                    "status": "failed",
                    "provider": self.PROVIDER_NAME,
                    "provider_reachable": False,
                    "saved_records": 0,
                    "error": err,
                }
            except (WeatherError, json.JSONDecodeError, ValueError) as exc:
                err = f"Invalid weather response: {exc}"
                with self._lock:
                    self._last_attempt_utc = now_iso
                    self._provider_reachable = True
                    self._last_error = err
                return {
                    "status": "failed",
                    "provider": self.PROVIDER_NAME,
                    "provider_reachable": True,
                    "saved_records": 0,
                    "error": err,
                }

            saved = self.store.save_weather_records(records)
            with self._lock:
                self._last_attempt_utc = now_iso
                self._last_success_utc = now_iso
                self._provider_reachable = True
                self._last_error = None
            observed_count = sum(1 for r in records if r["record_kind"] == "observed")
            forecast_count = sum(1 for r in records if r["record_kind"] == "forecast")
            return {
                "status": "ok",
                "provider": self.PROVIDER_NAME,
                "provider_reachable": True,
                "saved_records": saved,
                "observed_count": observed_count,
                "forecast_count": forecast_count,
                "fetched_at_utc": now_iso,
                "error": None,
            }
        finally:
            self._refresh_lock.release()

    def _classify_freshness(self, observed_at_utc: str | None) -> tuple[str, float | None]:
        obs_dt = _parse_iso_utc(observed_at_utc)
        if obs_dt is None:
            return ("none", None)
        now = self._now_fn()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        age_min = max(0.0, (now - obs_dt).total_seconds() / 60.0)
        if age_min <= self.config.recent_minutes:
            return ("recent", round(age_min, 1))
        if age_min <= self.config.stale_minutes:
            return ("delayed", round(age_min, 1))
        return ("stale", round(age_min, 1))

    def get_current(self, *, lat: float | None = None, lon: float | None = None) -> dict[str, Any]:
        """Latest stored weather and upcoming forecast for a place (default: the configured one)."""
        lat = self.config.latitude if lat is None else float(lat)
        lon = self.config.longitude if lon is None else float(lon)
        observed_rows = self.store.get_weather_records(record_kind="observed", limit=1, place=(lat, lon))
        current = observed_rows[0] if observed_rows else None
        freshness, age_min = self._classify_freshness(current["observed_at_utc"] if current else None)

        now_iso = self._now_fn().astimezone(timezone.utc).isoformat()
        forecast_rows = [
            r for r in self.store.get_weather_records(record_kind="forecast", limit=48, place=(lat, lon))
            if r["observed_at_utc"] >= now_iso[:13]  # keep current hour onward
        ][: self.config.forecast_hours]

        with self._lock:
            reachable = self._provider_reachable
            last_error = self._last_error
            last_attempt = self._last_attempt_utc
            last_success = self._last_success_utc

        if not self.config.enabled:
            state = "disabled"
            state_label = "DISABLED"
        elif reachable is False:
            state = "offline"
            state_label = "OFFLINE"
        elif current is None:
            state = "no_data"
            state_label = "NO DATA"
        elif freshness == "recent":
            state = "recent"
            state_label = "CURRENT / RECENT"
        elif freshness == "delayed":
            state = "delayed"
            state_label = "DELAYED"
        else:
            state = "stale"
            state_label = "STALE"

        return {
            "provider": self.PROVIDER_NAME,
            "enabled": self.config.enabled,
            "provider_reachable": reachable,
            "state": state,
            "state_label": state_label,
            "freshness": freshness,
            "age_minutes": age_min,
            "latitude": lat,
            "longitude": lon,
            "last_attempt_utc": last_attempt,
            "last_success_utc": last_success,
            "current": current,
            "forecast": forecast_rows,
            "error": last_error,
            "note": WEATHER_NOTE,
        }
