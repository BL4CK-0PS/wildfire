"""Deterministic synthetic geospatial dataset generator with labeled provenance.

Clearly marked as synthetic_benchmark data for offline verification and pipeline
audit testing. Not claimed to be real-world satellite or field observations.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contracts import GRID_SIZE


def generate_synthetic_records(
    seed: int = 7,
    base_moisture: float = 0.25,
    inject_anomalies: bool = True,
) -> list[dict[str, Any]]:
    """Generate 64x64 terrain/fuel/moisture records with optional dirty test rows.

    Returns a list of dicts matching raw ingestion schema:
      {row, col, fuel, moisture, elevation, firebreak}
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:GRID_SIZE, 0:GRID_SIZE]

    # Smooth ridge + valley elevation (more realistic than iid noise)
    ridge = 1.4 * np.exp(-((yy - 28.0) ** 2) / (2 * 14.0**2)) * np.sin(xx / 10.0)
    slope = 0.04 * (xx - 32.0)
    elevation = (ridge + slope + rng.normal(0.0, 0.15, (GRID_SIZE, GRID_SIZE))).astype(
        np.float32
    )

    # Fuel correlated with elevation bands (lower/mid slopes denser canopy)
    fuel_base = 0.72 + 0.18 * np.cos((yy - 20.0) / 11.0) - 0.08 * np.abs(elevation)
    fuel = np.clip(fuel_base + rng.normal(0.0, 0.08, (GRID_SIZE, GRID_SIZE)), 0.35, 1.0)

    # Moisture slightly higher in valleys/east side
    moisture = np.clip(
        base_moisture - 0.03 * elevation + rng.normal(0.0, 0.045, (GRID_SIZE, GRID_SIZE)),
        0.05,
        0.80,
    )

    # One pre-existing ridge road / natural break strip
    firebreak = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    firebreak[18:46, 42] = True
    firebreak[30:34, 42] = False  # gap representing road breach/unprotected saddle

    records: list[dict[str, Any]] = []
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            records.append(
                {
                    "row": int(r),
                    "col": int(c),
                    "fuel": round(float(fuel[r, c]), 5),
                    "moisture": round(float(moisture[r, c]), 5),
                    "elevation": round(float(elevation[r, c]), 5),
                    "firebreak": bool(firebreak[r, c]),
                }
            )

    if inject_anomalies:
        # 1. Duplicate records (exact duplicates should be deduplicated & counted)
        records.append(dict(records[100]))
        records.append(dict(records[205]))
        # 2. Out-of-bounds coordinates (must be quarantined, never silently dropped)
        records.append(
            {"row": -1, "col": 5, "fuel": 0.7, "moisture": 0.2, "elevation": 0.1, "firebreak": False}
        )
        records.append(
            {"row": 70, "col": 12, "fuel": 0.6, "moisture": 0.3, "elevation": 0.2, "firebreak": False}
        )
        # 3. Missing / NaN / Inf values (must be quarantined or imputed & flagged)
        records[500]["fuel"] = None
        records[501]["moisture"] = float("nan")
        records[502]["elevation"] = float("inf")
        # 4. Out-of-range physical values (clipped & counted, flagged in audit)
        records[600]["moisture"] = 1.45
        records[601]["fuel"] = -0.2

    return records
