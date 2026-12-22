"""Delivery interface for the existing ML / simulation system.

What the existing system consumes (inspected, not modified):
- ``fireline.contracts.MissionConfig`` (→ ``models.Scenario``) takes environmental inputs
  ``wind_speed`` (m/s, 0-60), ``wind_dir_deg`` (0-360, "clockwise_from_north_toward_vector",
  see ``fireline.data.schema.CoordinateConvention.wind_dir_convention``) and ``moisture``
  (gravimetric fuel moisture fraction 0.05-0.80).
- ``fireline.data.pipeline.ingest_and_audit`` takes 64x64 cell records with fuel, moisture,
  elevation and firebreak; ``intelligence.risk`` features are derived from State + Scenario.

This provider supplies wind speed and wind direction from Open-Meteo. It does not supply fuel
moisture: that is a property of vegetation, and deriving it from weather would require a fuel
moisture model, which is outside a data provider's responsibility. It is never invented.
Satellite LST (1 km) is not resampled onto the 100 m simulation grid, because that would claim
a resolution the data does not have; it is delivered at its native pixel locations instead.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .records import COLUMN_DOCS, DATASETS, RECORD_KINDS, parse_utc
from .service import EnvironmentError_, EnvironmentService

WIND_CONVERSION = (
    "Open-Meteo wind_direction_10m is stored as returned. Open-Meteo does not state its convention; "
    "the standard meteorological convention (direction the wind blows FROM) is assumed, so the "
    "MissionConfig direction (TOWARD which the wind blows) is (from + 180) mod 360."
)


def to_toward(direction_from_deg: float) -> float:
    return round((float(direction_from_deg) + 180.0) % 360.0, 1)


def mission_inputs(svc: EnvironmentService, *, source: str = "current", at: str | None = None) -> dict[str, Any]:
    if source not in ("current", "forecast"):
        raise EnvironmentError_("source must be current or forecast", code="invalid_source")
    if source == "current":
        svc.ensure_forecast()
        rows = svc.store.query("weather_current", limit=None, variables=["wind_speed_10m", "wind_direction_10m"])
        if not rows:
            raise EnvironmentError_("no current weather retrieved yet", code="no_data", status=503)
        latest = max(r["observation_time_utc"] for r in rows)
        pick = {r["variable"]: r for r in rows if r["observation_time_utc"] == latest}
    else:
        if not at:
            raise EnvironmentError_("forecast source needs ?at=<UTC time>", code="missing_time")
        target = parse_utc(at)
        rows = svc.store.query("weather_forecast", limit=None, products=["open-meteo:best_match:hourly"],
                               variables=["wind_speed_10m", "wind_direction_10m"])
        if not rows:
            raise EnvironmentError_("no forecast retrieved yet", code="no_data", status=503)
        times = sorted({r["observation_time_utc"] for r in rows})
        best = min(times, key=lambda t: abs((parse_utc(t) - target).total_seconds()))
        if abs((parse_utc(best) - target).total_seconds()) > 3600:
            raise EnvironmentError_(f"no hourly forecast within 1 h of {at} (have {times[0]} to {times[-1]})",
                                    code="outside_forecast")
        pick = {r["variable"]: r for r in rows if r["observation_time_utc"] == best}
    ws, wd = pick.get("wind_speed_10m"), pick.get("wind_direction_10m")
    if not ws or not wd or ws["value"] is None or wd["value"] is None:
        raise EnvironmentError_("wind values missing in the source for that time", code="missing_values", status=503)
    fields = {"wind_speed": round(float(ws["value"]), 2), "wind_dir_deg": to_toward(wd["value"])}
    # Validate against the team's actual contract (imported read-only).
    from ..contracts import MissionConfig
    MissionConfig(wind_speed=fields["wind_speed"], wind_dir_deg=fields["wind_dir_deg"])
    return {
        "target_contract": "fireline.contracts.MissionConfig",
        "fields": fields,
        "not_provided": {"moisture": "Fuel moisture is not derivable from the provided datasets without a fuel "
                                     "moisture model; the provider does not invent it."},
        "valid_time_utc": ws["observation_time_utc"],
        "record_kind": ws["record_kind"],
        "dataset": ws["dataset"],
        "conversions": {"wind_speed": "m/s from Open-Meteo (wind_speed_unit=ms), 10 m above ground",
                        "wind_dir_deg": WIND_CONVERSION},
        "source_values": {"wind_speed_10m": ws["value"], "wind_direction_10m_from": wd["value"]},
        "provenance": {"record_ids": [ws["record_id"], wd["record_id"]], "source": ws["source"],
                       "retrieval_time_utc": ws["retrieval_time_utc"], "latitude": ws["latitude"],
                       "longitude": ws["longitude"], "spatial_resolution": ws["spatial_resolution"]},
        "validated_against_contract": True,
    }


def features(svc: EnvironmentService, dataset: str, **raw: Any) -> dict[str, Any]:
    """Wide table: one row per (time, location, product), one column per variable; units listed once."""
    f = svc.filters(dataset=dataset, **raw)
    n = svc.store.count(dataset, **f)
    if n > 200_000:
        raise EnvironmentError_(f"{n} records match; narrow the filters", code="too_many_records")
    rows: dict[tuple, dict[str, Any]] = {}
    columns: dict[str, dict[str, Any]] = {}
    for r in svc.store.iter_query(dataset, **f):
        key = (r["observation_time_utc"], r["latitude"], r["longitude"], r["product_id"])
        row = rows.setdefault(key, {"observation_time_utc": key[0], "observation_end_utc": r["observation_end_utc"],
                                    "latitude": key[1], "longitude": key[2], "product_id": key[3],
                                    "record_kind": r["record_kind"], "quality_ok": {}})
        row[r["variable"]] = r["value"]
        row["quality_ok"][r["variable"]] = r["quality_ok"]
        columns.setdefault(r["variable"], {"unit": r["unit"], "aggregation": r["aggregation"], "source": r["source"],
                                           "spatial_resolution": r["spatial_resolution"],
                                           "temporal_resolution": r["temporal_resolution"]})
    return {"dataset": dataset, "description": DATASETS[dataset], "rows": list(rows.values()), "columns": columns,
            "note": "Missing values are null (never filled). quality_ok per variable mirrors the canonical records.",
            "filters": {k: v for k, v in f.items() if v}}


def schema() -> dict[str, Any]:
    return {
        "canonical_record_columns": COLUMN_DOCS,
        "datasets": DATASETS,
        "record_kinds": RECORD_KINDS,
        "timestamps": "All timestamps are UTC ISO-8601 with Z suffix.",
        "ml_system_inputs_inspected": {
            "fireline.contracts.MissionConfig": {
                "wind_speed": "m/s, 0-60 — PROVIDED from Open-Meteo wind_speed_10m",
                "wind_dir_deg": "deg clockwise from north TOWARD which wind blows — PROVIDED (converted)",
                "moisture": "gravimetric fuel moisture fraction 0.05-0.8 — NOT PROVIDED (no measured source)",
            },
            "fireline.data.pipeline.ingest_and_audit": "64x64 cell records {row, col, fuel, moisture, elevation, "
                                                       "firebreak} — not provided by this module (no fuel/terrain sources).",
        },
        "endpoints": {
            "mission_inputs": "GET /api/environment/ml/mission-inputs?source=current|forecast&at=<UTC>",
            "features": "GET /api/environment/ml/features?dataset=...&variables=&start=&end=&bbox=&quality=",
            "records": "GET /api/environment/records?dataset=...",
            "export": "GET /api/environment/export?dataset=...&format=csv|parquet",
        },
        "wind_direction_conversion": WIND_CONVERSION,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
