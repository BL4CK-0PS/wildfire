"""Canonical 64x64 geospatial tensor schema, units, and audit record models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..contracts import CELL_SIZE_M, GRID_SIZE


@dataclass(frozen=True)
class CoordinateConvention:
    """Explicit grid coordinate convention shared across all modules."""

    grid_size: int = GRID_SIZE
    cell_size_m: float = CELL_SIZE_M
    row_axis: str = "north_to_south_increasing (0=north, 63=south)"
    col_axis: str = "west_to_east_increasing (0=west, 63=east)"
    wind_dir_convention: str = (
        "clockwise_from_north_toward_vector (0=N, 90=E, 180=S, 270=W); matches physics.py"
    )
    units: dict[str, str] = field(
        default_factory=lambda: {
            "fuel": "normalized_load [0.0, 1.0]",
            "moisture": "gravimetric_fraction [0.05, 0.80]",
            "elevation": "relative_elevation_m_or_zscore (finite float32)",
            "firebreak": "boolean_barrier (0 or 1)",
            "valid_mask": "boolean_observed_cell (True=valid input, False=imputed/missing)",
        }
    )


@dataclass(frozen=True)
class DatasetProvenance:
    dataset_id: str
    source_kind: str  # e.g. "synthetic_benchmark" or "observed_csv"
    source_description: str
    seed: int | None
    checksum_sha256: str
    license_note: str
    real_world_validated: bool = False


@dataclass(frozen=True)
class QuarantinedRecord:
    record_index: int
    reason: str
    raw_record: dict[str, Any]


@dataclass
class DatasetAuditReport:
    provenance: DatasetProvenance
    convention: CoordinateConvention
    total_records: int
    valid_records: int
    duplicate_records: int
    missing_value_records: int
    clipped_records: int
    quarantined_records: int
    valid_cell_coverage: float
    imputed_cells: int
    channel_stats: dict[str, dict[str, float]]
    quarantine_sample: list[dict[str, Any]]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "provenance": {
                "dataset_id": self.provenance.dataset_id,
                "source_kind": self.provenance.source_kind,
                "source_description": self.provenance.source_description,
                "seed": self.provenance.seed,
                "checksum_sha256": self.provenance.checksum_sha256,
                "license_note": self.provenance.license_note,
                "real_world_validated": self.provenance.real_world_validated,
            },
            "coordinate_convention": {
                "grid_size": self.convention.grid_size,
                "cell_size_m": self.convention.cell_size_m,
                "row_axis": self.convention.row_axis,
                "col_axis": self.convention.col_axis,
                "wind_dir_convention": self.convention.wind_dir_convention,
                "units": self.convention.units,
            },
            "counts": {
                "total_records": self.total_records,
                "valid_records": self.valid_records,
                "duplicate_records": self.duplicate_records,
                "missing_value_records": self.missing_value_records,
                "clipped_records": self.clipped_records,
                "quarantined_records": self.quarantined_records,
                "imputed_cells": self.imputed_cells,
            },
            "valid_cell_coverage": round(self.valid_cell_coverage, 4),
            "channel_stats": self.channel_stats,
            "quarantine_sample": self.quarantine_sample,
            "warnings": self.warnings,
        }


@dataclass
class CanonicalGridTensors:
    """Validated canonical 64x64 float32/bool arrays with explicit valid mask."""

    fuel: np.ndarray  # (64, 64) float32 in [0, 1]
    moisture: np.ndarray  # (64, 64) float32 in [0.05, 0.8]
    elevation: np.ndarray  # (64, 64) float32 finite
    firebreak: np.ndarray  # (64, 64) bool
    valid_mask: np.ndarray  # (64, 64) bool
    convention: CoordinateConvention = field(default_factory=CoordinateConvention)

    def validate(self) -> None:
        shape = (GRID_SIZE, GRID_SIZE)
        for name, arr, dtype in [
            ("fuel", self.fuel, np.float32),
            ("moisture", self.moisture, np.float32),
            ("elevation", self.elevation, np.float32),
            ("firebreak", self.firebreak, np.bool_),
            ("valid_mask", self.valid_mask, np.bool_),
        ]:
            if arr.shape != shape:
                raise ValueError(f"{name} shape {arr.shape} != {shape}")
            if arr.dtype != dtype:
                raise ValueError(f"{name} dtype {arr.dtype} != {dtype}")
            if np.issubdtype(dtype, np.floating) and not np.isfinite(arr).all():
                raise ValueError(f"{name} contains NaN or Inf values")
        if self.fuel.min() < 0.0 or self.fuel.max() > 1.0:
            raise ValueError("fuel out of [0, 1]")
        if self.moisture.min() < 0.05 or self.moisture.max() > 0.8:
            raise ValueError("moisture out of [0.05, 0.8]")
