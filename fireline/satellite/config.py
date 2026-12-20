"""Configuration for NASA FIRMS satellite fire intelligence integration.

Reads settings exclusively from environment variables so credentials are never
hardcoded, committed, or exposed to the frontend or logs.
"""

from __future__ import annotations

import math
import os
import urllib.parse
from dataclasses import dataclass, field

SUPPORTED_VIIRS_SOURCES: tuple[str, ...] = (
    "VIIRS_SNPP_NRT",
    "VIIRS_NOAA20_NRT",
    "VIIRS_NOAA21_NRT",
)

DEFAULT_FIRMS_BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"

# Default Phase 1 demonstration region: Ooty / Nilgiris, Tamil Nadu, India.
DEFAULT_WEST = 76.45
DEFAULT_SOUTH = 11.15
DEFAULT_EAST = 76.95
DEFAULT_NORTH = 11.55

DEFAULT_DAY_RANGE = 1
MAX_FIRMS_DAY_RANGE = 5  # Official NASA FIRMS Area API limit (1-5 days)
DEFAULT_TIMEOUT_S = 15.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_BACKOFF_BASE_S = 0.5
DEFAULT_BACKOFF_MAX_S = 8.0
DEFAULT_POLL_INTERVAL_S = 900.0  # 15 minutes

# Freshness windows based on actual satellite acquisition timestamp age.
DEFAULT_RECENT_THRESHOLD_HOURS = 3.0
DEFAULT_DELAYED_THRESHOLD_HOURS = 12.0


def scrub_secret(text: str, secret: str | None) -> str:
    """Remove any raw or URL-encoded occurrences of a secret from text."""
    if not text or not secret:
        return text
    cleaned = text.replace(secret, "[REDACTED]")
    encoded = urllib.parse.quote(secret, safe="")
    if encoded and encoded != secret:
        cleaned = cleaned.replace(encoded, "[REDACTED]")
    return cleaned


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value.strip())
    except ValueError:
        return default
    return parsed if math.isfinite(parsed) else default


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    try:
        return int(value.strip())
    except ValueError:
        return default


def parse_sources(raw: str | None) -> tuple[str, ...]:
    """Parse a comma-separated list of VIIRS source names and validate them."""
    if raw is None or not raw.strip():
        return SUPPORTED_VIIRS_SOURCES
    items = tuple(dict.fromkeys(part.strip().upper() for part in raw.split(",") if part.strip()))
    if not items:
        return SUPPORTED_VIIRS_SOURCES
    invalid = [s for s in items if s not in SUPPORTED_VIIRS_SOURCES]
    if invalid:
        raise ValueError(
            f"Unsupported NASA FIRMS source(s): {', '.join(invalid)}. "
            f"Supported: {', '.join(SUPPORTED_VIIRS_SOURCES)}"
        )
    return items


@dataclass(frozen=True)
class BoundingBox:
    """Geographic bounding box in WGS-84 decimal degrees."""

    west: float = DEFAULT_WEST
    south: float = DEFAULT_SOUTH
    east: float = DEFAULT_EAST
    north: float = DEFAULT_NORTH

    def __post_init__(self) -> None:
        for name, val in (
            ("west", self.west),
            ("south", self.south),
            ("east", self.east),
            ("north", self.north),
        ):
            if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Bounding box {name} must be a finite number.")
        if not (-180.0 <= float(self.west) < float(self.east) <= 180.0):
            raise ValueError(
                f"Invalid longitude range: west={self.west}, east={self.east} "
                "(must satisfy -180 <= west < east <= 180)."
            )
        if not (-90.0 <= float(self.south) < float(self.north) <= 90.0):
            raise ValueError(
                f"Invalid latitude range: south={self.south}, north={self.north} "
                "(must satisfy -90 <= south < north <= 90)."
            )

    def as_firms_param(self) -> str:
        return f"{self.west:.4f},{self.south:.4f},{self.east:.4f},{self.north:.4f}"

    def to_dict(self) -> dict[str, float]:
        return {
            "west": float(self.west),
            "south": float(self.south),
            "east": float(self.east),
            "north": float(self.north),
        }


@dataclass(frozen=True)
class SatelliteConfig:
    """Runtime configuration for NASA FIRMS ingestion and status evaluation."""

    api_key: str | None = field(default=None, repr=False)
    base_url: str = DEFAULT_FIRMS_BASE_URL
    sources: tuple[str, ...] = SUPPORTED_VIIRS_SOURCES
    bbox: BoundingBox = field(default_factory=BoundingBox)
    day_range: int = DEFAULT_DAY_RANGE
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_retries: int = DEFAULT_MAX_RETRIES
    backoff_base_s: float = DEFAULT_BACKOFF_BASE_S
    backoff_max_s: float = DEFAULT_BACKOFF_MAX_S
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S
    scheduler_enabled: bool = True
    recent_threshold_hours: float = DEFAULT_RECENT_THRESHOLD_HOURS
    delayed_threshold_hours: float = DEFAULT_DELAYED_THRESHOLD_HOURS

    def __post_init__(self) -> None:
        if not self.sources:
            raise ValueError("At least one FIRMS source must be configured.")
        invalid = [s for s in self.sources if s not in SUPPORTED_VIIRS_SOURCES]
        if invalid:
            raise ValueError(f"Unsupported FIRMS source(s): {', '.join(invalid)}")
        if not (1 <= int(self.day_range) <= MAX_FIRMS_DAY_RANGE):
            raise ValueError(f"day_range must be between 1 and {MAX_FIRMS_DAY_RANGE}.")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    def scrub(self, text: str) -> str:
        return scrub_secret(text, self.api_key)

    @classmethod
    def from_env(cls) -> "SatelliteConfig":
        """Build SatelliteConfig from process environment variables only."""
        raw_key = os.environ.get("NASA_FIRMS_MAP_KEY")
        api_key = raw_key.strip() if raw_key and raw_key.strip() else None

        base_url = os.environ.get("NASA_FIRMS_BASE_URL", DEFAULT_FIRMS_BASE_URL).strip().rstrip("/")
        sources = parse_sources(os.environ.get("NASA_FIRMS_SOURCES"))

        bbox = BoundingBox(
            west=_parse_float(os.environ.get("NASA_FIRMS_WEST"), DEFAULT_WEST),
            south=_parse_float(os.environ.get("NASA_FIRMS_SOUTH"), DEFAULT_SOUTH),
            east=_parse_float(os.environ.get("NASA_FIRMS_EAST"), DEFAULT_EAST),
            north=_parse_float(os.environ.get("NASA_FIRMS_NORTH"), DEFAULT_NORTH),
        )

        day_range = max(1, min(_parse_int(os.environ.get("NASA_FIRMS_DAY_RANGE"), DEFAULT_DAY_RANGE), MAX_FIRMS_DAY_RANGE))
        timeout_s = max(0.5, min(_parse_float(os.environ.get("NASA_FIRMS_TIMEOUT_S"), DEFAULT_TIMEOUT_S), 60.0))
        max_retries = max(0, min(_parse_int(os.environ.get("NASA_FIRMS_MAX_RETRIES"), DEFAULT_MAX_RETRIES), 5))
        backoff_base_s = max(0.05, min(_parse_float(os.environ.get("NASA_FIRMS_BACKOFF_BASE_S"), DEFAULT_BACKOFF_BASE_S), 10.0))
        backoff_max_s = max(backoff_base_s, min(_parse_float(os.environ.get("NASA_FIRMS_BACKOFF_MAX_S"), DEFAULT_BACKOFF_MAX_S), 60.0))
        poll_interval_s = max(60.0, min(_parse_float(os.environ.get("NASA_FIRMS_POLL_INTERVAL_S"), DEFAULT_POLL_INTERVAL_S), 86400.0))
        scheduler_enabled = _parse_bool(os.environ.get("NASA_FIRMS_SCHEDULER_ENABLED"), default=True)
        recent_h = max(0.25, min(_parse_float(os.environ.get("NASA_FIRMS_RECENT_HOURS"), DEFAULT_RECENT_THRESHOLD_HOURS), 24.0))
        delayed_h = max(recent_h, min(_parse_float(os.environ.get("NASA_FIRMS_DELAYED_HOURS"), DEFAULT_DELAYED_THRESHOLD_HOURS), 168.0))

        return cls(
            api_key=api_key,
            base_url=base_url,
            sources=sources,
            bbox=bbox,
            day_range=day_range,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            backoff_max_s=backoff_max_s,
            poll_interval_s=poll_interval_s,
            scheduler_enabled=scheduler_enabled,
            recent_threshold_hours=recent_h,
            delayed_threshold_hours=delayed_h,
        )
