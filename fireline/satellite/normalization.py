"""CSV parsing, schema normalization, validation, and deduplication for NASA FIRMS."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from typing import Any

from .models import NormalizationResult, QuarantinedRecord, SatelliteObservation

REQUIRED_COLUMNS: frozenset[str] = frozenset({"latitude", "longitude", "acq_date", "acq_time"})

_CONFIDENCE_TEXT_VALUES: frozenset[str] = frozenset({"l", "n", "h", "low", "nominal", "high"})
_CONFIDENCE_CANONICAL: dict[str, str] = {
    "l": "l",
    "low": "l",
    "n": "n",
    "nominal": "n",
    "h": "h",
    "high": "h",
}

_MIN_BRIGHTNESS_K = 100.0
_MAX_BRIGHTNESS_K = 1000.0
_MAX_SCAN_TRACK_KM = 50.0


class InvalidCSVError(ValueError):
    """Raised when a FIRMS CSV payload is malformed or missing required columns."""


def _clean_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text != "" else None


def _parse_finite_float(raw: str | None, field_name: str) -> float | None:
    if raw is None:
        return None
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"Non-numeric {field_name}: {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite {field_name}: {raw!r}")
    return val


def _parse_brightness(raw: str | None, field_name: str) -> float | None:
    val = _parse_finite_float(raw, field_name)
    if val is None:
        return None
    if not (_MIN_BRIGHTNESS_K <= val <= _MAX_BRIGHTNESS_K):
        raise ValueError(
            f"{field_name} out of physical Kelvin bounds "
            f"[{_MIN_BRIGHTNESS_K}, {_MAX_BRIGHTNESS_K}]: {val}"
        )
    return val


def _parse_positive_dim(raw: str | None, field_name: str) -> float | None:
    val = _parse_finite_float(raw, field_name)
    if val is None:
        return None
    if not (0.0 < val <= _MAX_SCAN_TRACK_KM):
        raise ValueError(f"{field_name} out of bounds (0, {_MAX_SCAN_TRACK_KM}]: {val}")
    return val


def _parse_frp(raw: str | None) -> float | None:
    val = _parse_finite_float(raw, "frp")
    if val is None:
        return None
    if val < 0.0:
        raise ValueError(f"frp must be non-negative: {val}")
    return val


def _parse_acq_timestamp(acq_date_raw: str | None, acq_time_raw: str | None) -> tuple[str, str, str]:
    if acq_date_raw is None:
        raise ValueError("Missing acq_date")
    if acq_time_raw is None:
        raise ValueError("Missing acq_time")

    try:
        parsed_date = datetime.strptime(acq_date_raw, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"Invalid acq_date format: {acq_date_raw!r}") from exc

    if not acq_time_raw.isdigit() or len(acq_time_raw) > 4:
        raise ValueError(f"Invalid acq_time format: {acq_time_raw!r}")
    time_padded = acq_time_raw.zfill(4)
    hour = int(time_padded[:2])
    minute = int(time_padded[2:])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"acq_time out of range: {acq_time_raw!r}")

    dt = datetime(
        parsed_date.year,
        parsed_date.month,
        parsed_date.day,
        hour,
        minute,
        tzinfo=timezone.utc,
    )
    return (parsed_date.isoformat(), time_padded, dt.isoformat())


def _normalize_confidence(raw: str | None) -> str | None:
    if raw is None:
        return None
    lower = raw.lower()
    if lower in _CONFIDENCE_TEXT_VALUES:
        return _CONFIDENCE_CANONICAL[lower]
    try:
        num = float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid confidence value: {raw!r}") from exc
    if not math.isfinite(num) or not (0.0 <= num <= 100.0):
        raise ValueError(f"Numeric confidence out of [0, 100]: {raw!r}")
    return str(int(num)) if num.is_integer() else str(num)


def _normalize_daynight(raw: str | None) -> str | None:
    if raw is None:
        return None
    upper = raw.upper()
    if upper not in {"D", "N"}:
        raise ValueError(f"Invalid daynight flag: {raw!r}")
    return upper


def _infer_instrument(source_dataset: str, raw_instrument: str | None) -> str:
    if raw_instrument is not None:
        return raw_instrument.upper()
    if source_dataset.upper().startswith("VIIRS"):
        return "VIIRS"
    if source_dataset.upper().startswith("MODIS"):
        return "MODIS"
    return "UNKNOWN"


def _infer_satellite(source_dataset: str, raw_satellite: str | None) -> str:
    if raw_satellite is not None:
        return raw_satellite.upper()
    upper = source_dataset.upper()
    if "NOAA21" in upper:
        return "N21"
    if "NOAA20" in upper:
        return "N20"
    if "SNPP" in upper:
        return "N"
    return "UNKNOWN"


def _fmt_id_num(val: float | None, decimals: int) -> str:
    return "" if val is None else f"{val:.{decimals}f}"


def compute_observation_id(
    *,
    source_dataset: str,
    satellite: str,
    acq_timestamp_utc: str,
    latitude: float,
    longitude: float,
    **_measurements: Any,
) -> str:
    """Stable ID from the detection's identity, not from its measured values.

    A FIRMS active-fire record is one detection pixel: one source dataset, one
    satellite, one acquisition time (minute precision), one pixel-centre location.
    Measured attributes (FRP, brightness, confidence, version, scan/track) are
    deliberately excluded: if FIRMS re-serves the same detection with revised
    values, it must deduplicate rather than be counted as a second fire pixel.
    Coordinates are keyed at 5 decimals (~1.1 m), far finer than the ~375 m
    VIIRS pixel, so distinct neighbouring pixels never collide.
    Extra keyword arguments are accepted for backward compatibility and ignored.
    """
    key_material = [
        source_dataset.upper(),
        satellite.upper(),
        acq_timestamp_utc,
        _fmt_id_num(latitude, 5),
        _fmt_id_num(longitude, 5),
    ]
    raw = json.dumps(key_material, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return f"firms_{digest[:32]}"


def normalize_firms_csv(
    raw_csv: str,
    source_dataset: str,
    *,
    ingested_at: str | None = None,
) -> NormalizationResult:
    """Parse, validate, normalize, and deduplicate a NASA FIRMS CSV response."""
    if not isinstance(raw_csv, str):
        raise InvalidCSVError("FIRMS payload must be text.")

    stripped = raw_csv.strip("\ufeff \t\r\n")
    if not stripped:
        return NormalizationResult(
            source_dataset=source_dataset,
            observations=[],
            quarantined=[],
            duplicate_count=0,
            total_rows=0,
        )

    first_line = stripped.splitlines()[0].strip()
    lower_first = first_line.lower()
    if lower_first.startswith(("<!doctype", "<html", "{", "[")):
        raise InvalidCSVError("FIRMS response is not valid CSV (received HTML/JSON).")
    if "," not in first_line:
        raise InvalidCSVError(f"FIRMS response lacks CSV header delimiters: {first_line[:120]!r}")

    reader = csv.DictReader(io.StringIO(stripped))
    if not reader.fieldnames:
        raise InvalidCSVError("FIRMS CSV is missing header row.")

    header_map = {h.strip().lower(): h for h in reader.fieldnames if h is not None}
    missing = sorted(REQUIRED_COLUMNS - set(header_map.keys()))
    if missing:
        raise InvalidCSVError(f"FIRMS CSV missing required column(s): {', '.join(missing)}")

    resolved_ingested_at = ingested_at or datetime.now(timezone.utc).isoformat()
    observations: list[SatelliteObservation] = []
    quarantined: list[QuarantinedRecord] = []
    seen_ids: set[str] = set()
    duplicate_count = 0
    total_rows = 0

    for row_number, raw_row in enumerate(reader, start=2):
        total_rows += 1
        # Map keys to trimmed lowercase names; preserve raw strings for auditability.
        norm_row: dict[str, str] = {}
        for k, v in raw_row.items():
            if k is None:
                continue
            norm_row[k.strip().lower()] = "" if v is None else str(v).strip()

        try:
            lat = _parse_finite_float(_clean_str(norm_row.get("latitude")), "latitude")
            if lat is None or not (-90.0 <= lat <= 90.0):
                raise ValueError(f"Invalid latitude: {norm_row.get('latitude')!r}")

            lon = _parse_finite_float(_clean_str(norm_row.get("longitude")), "longitude")
            if lon is None or not (-180.0 <= lon <= 180.0):
                raise ValueError(f"Invalid longitude: {norm_row.get('longitude')!r}")

            acq_date, acq_time, acq_timestamp_utc = _parse_acq_timestamp(
                _clean_str(norm_row.get("acq_date")),
                _clean_str(norm_row.get("acq_time")),
            )

            bright_ti4 = _parse_brightness(_clean_str(norm_row.get("bright_ti4")), "bright_ti4")
            bright_ti5 = _parse_brightness(_clean_str(norm_row.get("bright_ti5")), "bright_ti5")
            raw_brightness = _parse_brightness(_clean_str(norm_row.get("brightness")), "brightness")
            if bright_ti5 is None and "bright_t31" in norm_row:
                # Validate MODIS/alternate secondary thermal band and preserve in raw_attributes.
                _ = _parse_brightness(_clean_str(norm_row.get("bright_t31")), "bright_t31")

            brightness = bright_ti4 if bright_ti4 is not None else raw_brightness
            scan = _parse_positive_dim(_clean_str(norm_row.get("scan")), "scan")
            track = _parse_positive_dim(_clean_str(norm_row.get("track")), "track")
            frp = _parse_frp(_clean_str(norm_row.get("frp")))
            confidence = _normalize_confidence(_clean_str(norm_row.get("confidence")))
            version = _clean_str(norm_row.get("version"))
            daynight = _normalize_daynight(_clean_str(norm_row.get("daynight")))
            satellite = _infer_satellite(source_dataset, _clean_str(norm_row.get("satellite")))
            instrument = _infer_instrument(source_dataset, _clean_str(norm_row.get("instrument")))

            obs_id = compute_observation_id(
                source_dataset=source_dataset,
                satellite=satellite,
                acq_timestamp_utc=acq_timestamp_utc,
                latitude=lat,
                longitude=lon,
            )
        except ValueError as exc:
            quarantined.append(
                QuarantinedRecord(
                    source_dataset=source_dataset,
                    row_number=row_number,
                    reason=str(exc),
                    raw_row=dict(norm_row),
                )
            )
            continue

        if obs_id in seen_ids:
            duplicate_count += 1
            continue
        seen_ids.add(obs_id)

        observations.append(
            SatelliteObservation(
                observation_id=obs_id,
                source_dataset=source_dataset,
                satellite=satellite,
                instrument=instrument,
                latitude=round(lat, 6),
                longitude=round(lon, 6),
                acq_date=acq_date,
                acq_time=acq_time,
                acq_timestamp_utc=acq_timestamp_utc,
                brightness=brightness,
                bright_ti4=bright_ti4,
                bright_ti5=bright_ti5,
                scan=scan,
                track=track,
                frp=frp,
                confidence=confidence,
                version=version,
                daynight=daynight,
                raw_attributes=dict(norm_row),
                ingested_at=resolved_ingested_at,
            )
        )

    return NormalizationResult(
        source_dataset=source_dataset,
        observations=observations,
        quarantined=quarantined,
        duplicate_count=duplicate_count,
        total_rows=total_rows,
    )
