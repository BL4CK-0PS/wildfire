"""Canonical environmental record: one value of one variable at one place and time.

Every dataset supplied to the ML team (thermal, weather, forecast, reanalysis, imagery
references) is normalized to this single long-format schema. Nothing is interpolated or
filled: a value the source did not provide is stored as ``value=None`` with ``missing=True``
and a ``missing_reason``. The original source values and metadata are kept in ``source_meta``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

# The five delivery categories. Forecasts and historical data are never mixed: each record
# belongs to exactly one dataset and queries are always scoped to one dataset.
DATASETS: dict[str, str] = {
    "satellite_imagery": "Satellite imagery metadata and imagery references (NASA GIBS)",
    "thermal": "Satellite land surface temperature measurements (MODIS MOD11A2 / MYD11A2 v6.1)",
    "weather_current": "Current weather — model estimate, not a station observation (Open-Meteo)",
    "weather_forecast": "Weather forecasts, hourly and daily (Open-Meteo)",
    "historical": "Historical weather reanalysis (ERA5 / ERA5-Land via Open-Meteo)",
}

# What kind of number a record is. Lets consumers separate measurements from model output.
RECORD_KINDS: dict[str, str] = {
    "satellite_retrieval": "Retrieved from satellite radiances by the NASA product algorithm",
    "imagery_reference": "Reference to NASA imagery tiles (no numeric measurement)",
    "model_estimate": "Numerical weather model estimate of current conditions",
    "model_forecast": "Numerical weather model forecast",
    "reanalysis": "Historical reanalysis (model + assimilated observations)",
}

QUALITY_FLAGS = (
    "good",                  # source says good quality (e.g. MODIS mandatory QA 00)
    "other_quality",         # produced, source recommends checking detailed QA (MODIS QA 01)
    "not_produced_cloud",    # MODIS QA 10
    "not_produced_other",    # MODIS QA 11
    "not_assessed",          # source provides no per-value quality flag (model data)
    "failed_range_check",    # value outside the physically plausible range for the variable
    "missing",               # the source returned no value
    "reference",             # imagery reference records
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_utc(dt: datetime) -> str:
    """Canonical UTC timestamp text: 2026-12-22T16:00:00Z."""
    if dt.tzinfo is None:
        raise ValueError("naive datetime: every timestamp must carry a timezone")
    return dt.astimezone(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(text: str) -> datetime:
    """Parse an ISO timestamp; a value without offset is rejected rather than guessed."""
    t = text.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(t)
    if dt.tzinfo is None:
        raise ValueError(f"timestamp without timezone: {text!r}")
    return dt.astimezone(timezone.utc)


# Physically plausible bounds (unit as stored). Values outside are kept but flagged.
PLAUSIBLE: dict[str, tuple[float, float]] = {
    "°C": (-90.0, 75.0),
    "%": (0.0, 100.0),
    "mm": (0.0, 500.0),
    "m/s": (0.0, 120.0),
    "°": (0.0, 360.0),
    "hPa": (300.0, 1100.0),
    "W/m²": (0.0, 1500.0),
    "MJ/m²": (0.0, 50.0),
    "h": (0.0, 24.0),
}


@dataclass
class EnvRecord:
    dataset: str
    record_kind: str
    source: str
    product_id: str
    variable: str
    value: float | None
    unit: str | None
    latitude: float
    longitude: float
    observation_time_utc: str
    retrieval_time_utc: str
    spatial_resolution: str
    temporal_resolution: str
    aggregation: str = "instant"
    observation_end_utc: str | None = None
    quality_flag: str = "not_assessed"
    quality_ok: bool = True
    quality_detail: dict[str, Any] = field(default_factory=dict)
    missing: bool = False
    missing_reason: str | None = None
    source_meta: dict[str, Any] = field(default_factory=dict)
    record_id: str = ""

    def __post_init__(self) -> None:
        if self.dataset not in DATASETS:
            raise ValueError(f"unknown dataset {self.dataset!r}")
        if self.record_kind not in RECORD_KINDS:
            raise ValueError(f"unknown record_kind {self.record_kind!r}")
        if self.quality_flag not in QUALITY_FLAGS:
            raise ValueError(f"unknown quality_flag {self.quality_flag!r}")
        if not (-90.0 <= self.latitude <= 90.0) or not (-180.0 <= self.longitude <= 180.0):
            raise ValueError(f"invalid coordinates {self.latitude}, {self.longitude}")
        # Timestamps are normalized to canonical UTC text (raises on naive / malformed input).
        self.observation_time_utc = iso_utc(parse_utc(self.observation_time_utc))
        self.retrieval_time_utc = iso_utc(parse_utc(self.retrieval_time_utc))
        if self.observation_end_utc:
            self.observation_end_utc = iso_utc(parse_utc(self.observation_end_utc))
        if self.value is not None:
            v = float(self.value)
            if not math.isfinite(v):
                self.value = None
                self.missing, self.missing_reason = True, self.missing_reason or "non-finite value from source"
            else:
                self.value = v
        if self.value is None and self.record_kind != "imagery_reference":
            self.missing = True
            if self.quality_flag in ("good", "other_quality", "not_assessed"):
                self.quality_flag = "missing"
            self.quality_ok = False
            self.missing_reason = self.missing_reason or "no value from source"
        elif self.value is not None and self.unit in PLAUSIBLE:
            lo, hi = PLAUSIBLE[self.unit]
            if not (lo <= self.value <= hi):
                self.quality_flag, self.quality_ok = "failed_range_check", False
                self.quality_detail = {**self.quality_detail, "plausible_range": [lo, hi]}
        if not self.record_id:
            self.record_id = make_record_id(self.dataset, self.product_id, self.variable,
                                            self.latitude, self.longitude, self.observation_time_utc)

    def to_row(self) -> dict[str, Any]:
        d = asdict(self)
        d["quality_detail"] = json.dumps(self.quality_detail, sort_keys=True, ensure_ascii=False)
        d["source_meta"] = json.dumps(self.source_meta, sort_keys=True, ensure_ascii=False)
        d["quality_ok"] = int(self.quality_ok)
        d["missing"] = int(self.missing)
        return d


def make_record_id(dataset: str, product_id: str, variable: str, lat: float, lon: float, obs: str) -> str:
    """Deterministic identity: re-retrieving the same value updates it instead of duplicating it."""
    raw = f"{dataset}|{product_id}|{variable}|{lat:.5f}|{lon:.5f}|{obs}".encode()
    return "env_" + hashlib.sha256(raw).hexdigest()[:32]


# Columns of the canonical schema, in export order.
COLUMNS: tuple[str, ...] = (
    "record_id", "dataset", "record_kind", "source", "product_id", "variable", "value", "unit",
    "latitude", "longitude", "observation_time_utc", "observation_end_utc", "retrieval_time_utc",
    "spatial_resolution", "temporal_resolution", "aggregation", "quality_flag", "quality_ok",
    "quality_detail", "missing", "missing_reason", "source_meta",
)

COLUMN_DOCS: dict[str, str] = {
    "record_id": "Deterministic id from dataset, product, variable, coordinates and observation time",
    "dataset": "One of: " + ", ".join(DATASETS),
    "record_kind": "One of: " + ", ".join(RECORD_KINDS),
    "source": "Organisation / service the value came from",
    "product_id": "Source product identifier (e.g. MOD11A2.061, era5, open-meteo best_match)",
    "variable": "Variable name (snake_case, source-derived)",
    "value": "Numeric value in `unit`; null when the source provided none (never filled)",
    "unit": "Unit of `value` after normalization (°C, %, mm, m/s, °, hPa, W/m², MJ/m²)",
    "latitude": "WGS84 latitude of the value: pixel centre or model grid-cell centre",
    "longitude": "WGS84 longitude of the value: pixel centre or model grid-cell centre",
    "observation_time_utc": "Valid time (instant) or start of the period the value represents, UTC",
    "observation_end_utc": "End of the period for period values (8-day composite, daily), UTC",
    "retrieval_time_utc": "When this platform retrieved the value from the source, UTC",
    "spatial_resolution": "Resolution of the source product as stated by the source",
    "temporal_resolution": "Time step / compositing period of the source product",
    "aggregation": "instant, preceding_hour_mean, preceding_hour_sum, 8_day_mean_of_daily, daily_max, ...",
    "quality_flag": "One of: " + ", ".join(QUALITY_FLAGS),
    "quality_ok": "True when the value passed the source quality flags and range checks",
    "quality_detail": "JSON: decoded source quality bits and checks",
    "missing": "True when the source provided no value",
    "missing_reason": "Why the value is missing (cloud, not yet published, null in source, ...)",
    "source_meta": "JSON: original source values (raw integers, scale factors, request) and metadata",
}
