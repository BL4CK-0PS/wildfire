"""Data ingestion, validation, quarantine, normalization, and canonical mapping.

Shared rule compliance:
- Never silently drops bad or duplicate records; every anomaly is counted and
  either quarantined or clipped with explicit provenance in DatasetAuditReport.
- Maps clean records onto canonical 64x64 tensors with valid_mask marking observed
  vs imputed cells.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

from ..contracts import GRID_SIZE
from ..models import State
from .schema import (
    CanonicalGridTensors,
    CoordinateConvention,
    DatasetAuditReport,
    DatasetProvenance,
    QuarantinedRecord,
)

FUEL_MIN, FUEL_MAX = 0.0, 1.0
MOIST_MIN, MOIST_MAX = 0.05, 0.80
ELEV_MIN, ELEV_MAX = -20.0, 5000.0


def _checksum_records(records: list[dict[str, Any]]) -> str:
    payload = json.dumps(records, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def ingest_and_audit(
    records: list[dict[str, Any]],
    *,
    dataset_id: str = "ooty_synthetic_64x64",
    source_kind: str = "synthetic_benchmark",
    source_description: str = (
        "Synthetic ridge/fuel/moisture benchmark grid (not real-world observed data)."
    ),
    seed: int | None = 7,
    license_note: str = "Project-generated synthetic test dataset.",
    real_world_validated: bool = False,
) -> tuple[CanonicalGridTensors, DatasetAuditReport, list[QuarantinedRecord]]:
    """Validate raw cell records, quarantine anomalies, impute gaps, and audit.

    Returns:
      (tensors, audit_report, quarantined_list)
    """
    shape = (GRID_SIZE, GRID_SIZE)
    fuel = np.full(shape, np.nan, dtype=np.float32)
    moisture = np.full(shape, np.nan, dtype=np.float32)
    elevation = np.full(shape, np.nan, dtype=np.float32)
    firebreak = np.zeros(shape, dtype=bool)
    valid_mask = np.zeros(shape, dtype=bool)

    seen_coords: set[tuple[int, int]] = set()
    quarantined: list[QuarantinedRecord] = []
    duplicate_count = 0
    missing_count = 0
    clipped_count = 0
    valid_count = 0
    warnings: list[str] = []

    for idx, rec in enumerate(records):
        row = rec.get("row")
        col = rec.get("col")
        if (
            not isinstance(row, int)
            or isinstance(row, bool)
            or not isinstance(col, int)
            or isinstance(col, bool)
            or not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE)
        ):
            quarantined.append(
                QuarantinedRecord(idx, "invalid_or_out_of_bounds_coord", dict(rec))
            )
            continue

        coord = (row, col)
        if coord in seen_coords:
            duplicate_count += 1
            quarantined.append(
                QuarantinedRecord(idx, "duplicate_coordinate", dict(rec))
            )
            continue
        seen_coords.add(coord)

        raw_fuel = rec.get("fuel")
        raw_moist = rec.get("moisture")
        raw_elev = rec.get("elevation")

        if (
            not _is_finite_number(raw_fuel)
            or not _is_finite_number(raw_moist)
            or not _is_finite_number(raw_elev)
        ):
            missing_count += 1
            quarantined.append(
                QuarantinedRecord(idx, "missing_or_non_finite_value", dict(rec))
            )
            continue

        f_val = float(raw_fuel)
        m_val = float(raw_moist)
        e_val = float(raw_elev)

        was_clipped = False
        if not (FUEL_MIN <= f_val <= FUEL_MAX):
            f_val = max(FUEL_MIN, min(FUEL_MAX, f_val))
            was_clipped = True
        if not (MOIST_MIN <= m_val <= MOIST_MAX):
            m_val = max(MOIST_MIN, min(MOIST_MAX, m_val))
            was_clipped = True
        if not (ELEV_MIN <= e_val <= ELEV_MAX):
            e_val = max(ELEV_MIN, min(ELEV_MAX, e_val))
            was_clipped = True
        if was_clipped:
            clipped_count += 1

        fuel[row, col] = np.float32(f_val)
        moisture[row, col] = np.float32(m_val)
        elevation[row, col] = np.float32(e_val)
        firebreak[row, col] = bool(rec.get("firebreak", False))
        valid_mask[row, col] = True
        valid_count += 1

    # Median imputation strictly for cells missing valid observations; tracked via valid_mask
    imputed_cells = int((~valid_mask).sum())
    if valid_count == 0:
        raise ValueError("Zero valid cell records after validation; cannot build tensors.")

    for name, arr, lo, hi in [
        ("fuel", fuel, FUEL_MIN, FUEL_MAX),
        ("moisture", moisture, MOIST_MIN, MOIST_MAX),
        ("elevation", elevation, ELEV_MIN, ELEV_MAX),
    ]:
        median_val = float(np.nanmedian(arr))
        if not math.isfinite(median_val):
            median_val = lo
        arr[~valid_mask] = np.float32(max(lo, min(hi, median_val)))

    if imputed_cells > 0:
        warnings.append(
            f"{imputed_cells} cells imputed with channel median; marked False in valid_mask."
        )
    if duplicate_count > 0:
        warnings.append(f"{duplicate_count} duplicate coordinate records quarantined.")
    if clipped_count > 0:
        warnings.append(f"{clipped_count} records clipped to physical domain bounds.")
    if not real_world_validated:
        warnings.append(
            "Dataset is not validated against real-world observed wildfire telemetry."
        )

    tensors = CanonicalGridTensors(
        fuel=fuel,
        moisture=moisture,
        elevation=elevation,
        firebreak=firebreak,
        valid_mask=valid_mask,
    )
    tensors.validate()

    channel_stats = {}
    for name, arr in [
        ("fuel", tensors.fuel),
        ("moisture", tensors.moisture),
        ("elevation", tensors.elevation),
    ]:
        channel_stats[name] = {
            "min": round(float(arr.min()), 5),
            "median": round(float(np.median(arr)), 5),
            "mean": round(float(arr.mean()), 5),
            "max": round(float(arr.max()), 5),
            "std": round(float(arr.std()), 5),
        }

    provenance = DatasetProvenance(
        dataset_id=dataset_id,
        source_kind=source_kind,
        source_description=source_description,
        seed=seed,
        checksum_sha256=_checksum_records(records),
        license_note=license_note,
        real_world_validated=real_world_validated,
    )

    sample = [
        {"index": q.record_index, "reason": q.reason, "record": q.raw_record}
        for q in quarantined[:10]
    ]

    report = DatasetAuditReport(
        provenance=provenance,
        convention=CoordinateConvention(),
        total_records=len(records),
        valid_records=valid_count,
        duplicate_records=duplicate_count,
        missing_value_records=missing_count,
        clipped_records=clipped_count,
        quarantined_records=len(quarantined),
        valid_cell_coverage=float(valid_mask.mean()),
        imputed_cells=imputed_cells,
        channel_stats=channel_stats,
        quarantine_sample=sample,
        warnings=warnings,
    )
    return tensors, report, quarantined


def tensors_to_state(tensors: CanonicalGridTensors) -> State:
    """Convert validated CanonicalGridTensors into Dharshan's State dataclass."""
    tensors.validate()
    return State(
        fuel=tensors.fuel.copy(),
        moisture=tensors.moisture.copy(),
        elevation=tensors.elevation.copy(),
        burn=np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32),
        intensity=np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32),
        burned=np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool),
        firebreak=tensors.firebreak.copy(),
        suppression=np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32),
        tick=0,
    )
