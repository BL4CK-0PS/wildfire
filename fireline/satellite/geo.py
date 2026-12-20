"""Configurable geographic coordinate mapping utility (decoupled from simulation grid).

Important geospatial caveat:
- THE FIRELINE simulation kernel uses a 64 x 64 grid with 100 m cells (6.4 km x 6.4 km).
- The default NASA FIRMS Nilgiris bounding box spans ~54 km x 44 km.
- VIIRS active-fire detections have a nominal pixel resolution of ~375 m.

Therefore, satellite observations are NOT assumed to align with the simulation grid and
are NOT converted into exact burning-cell assertions. This module provides explicit
opt-in transforms only when a real geographic origin/extent is configured.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import BoundingBox

EARTH_RADIUS_M = 6_371_000.0
VIIRS_NOMINAL_RESOLUTION_M = 375.0


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS-84 points in meters."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def approx_bbox_dimensions_km(bbox: BoundingBox) -> dict[str, float]:
    """Approximate east-west and north-south dimensions of a bounding box in km."""
    mid_lat = (bbox.south + bbox.north) / 2.0
    width_m = haversine_distance_m(mid_lat, bbox.west, mid_lat, bbox.east)
    height_m = haversine_distance_m(bbox.south, bbox.west, bbox.north, bbox.west)
    return {
        "width_km": round(width_m / 1000.0, 2),
        "height_km": round(height_m / 1000.0, 2),
    }


@dataclass(frozen=True)
class GeoGridTransform:
    """Explicit linear WGS-84 <-> grid transform (never implicitly assumed)."""

    bbox: BoundingBox
    grid_rows: int = 64
    grid_cols: int = 64
    cell_size_m: float = 100.0
    aligned: bool = False

    def __post_init__(self) -> None:
        if self.grid_rows < 1 or self.grid_cols < 1:
            raise ValueError("grid_rows and grid_cols must be >= 1.")
        if self.cell_size_m <= 0:
            raise ValueError("cell_size_m must be > 0.")

    def contains(self, lat: float, lon: float) -> bool:
        return (
            self.bbox.south <= lat <= self.bbox.north
            and self.bbox.west <= lon <= self.bbox.east
        )

    def latlon_to_normalized(self, lat: float, lon: float) -> tuple[float, float] | None:
        """Map (lat, lon) to normalized [0, 1] x [0, 1] viewport coords (north=0, south=1)."""
        if not self.contains(lat, lon):
            return None
        nx = (lon - self.bbox.west) / (self.bbox.east - self.bbox.west)
        ny = (self.bbox.north - lat) / (self.bbox.north - self.bbox.south)
        return (nx, ny)

    def latlon_to_grid(self, lat: float, lon: float) -> tuple[int, int] | None:
        """Project (lat, lon) to (row, col) only if transform is explicitly aligned."""
        if not self.aligned:
            return None
        norm = self.latlon_to_normalized(lat, lon)
        if norm is None:
            return None
        nx, ny = norm
        col = min(self.grid_cols - 1, max(0, int(nx * self.grid_cols)))
        row = min(self.grid_rows - 1, max(0, int(ny * self.grid_rows)))
        return (row, col)

    def grid_to_latlon(self, row: int, col: int) -> tuple[float, float] | None:
        """Inverse transform returning the WGS-84 cell center (lat, lon) if explicitly aligned."""
        if not self.aligned:
            return None
        if not (0 <= row < self.grid_rows and 0 <= col < self.grid_cols):
            return None
        nx = (col + 0.5) / self.grid_cols
        ny = (row + 0.5) / self.grid_rows
        lon = self.bbox.west + nx * (self.bbox.east - self.bbox.west)
        lat = self.bbox.north - ny * (self.bbox.north - self.bbox.south)
        return (round(lat, 6), round(lon, 6))

    def cell_dimensions_m(self) -> dict[str, float]:
        """Actual east-west and north-south cell dimensions implied by mapping bbox to grid."""
        dims = approx_bbox_dimensions_km(self.bbox)
        return {
            "width_m": round((dims["width_km"] * 1000.0) / self.grid_cols, 2),
            "height_m": round((dims["height_km"] * 1000.0) / self.grid_rows, 2),
        }

    def clip_bbox(self, other: BoundingBox) -> BoundingBox | None:
        """Return the intersection of another BoundingBox with this transform, or None if disjoint."""
        west = max(self.bbox.west, other.west)
        south = max(self.bbox.south, other.south)
        east = min(self.bbox.east, other.east)
        north = min(self.bbox.north, other.north)
        if west >= east or south >= north:
            return None
        return BoundingBox(west=west, south=south, east=east, north=north)

    def resolution_ratio_to_viirs(self) -> dict[str, float]:
        """Compare configured grid cell size against nominal VIIRS pixel size (~375 m)."""
        dims = approx_bbox_dimensions_km(self.bbox)
        return {
            "viirs_nominal_resolution_m": VIIRS_NOMINAL_RESOLUTION_M,
            "grid_cell_size_m": float(self.cell_size_m),
            "grid_extent_km": round((self.grid_cols * self.cell_size_m) / 1000.0, 2),
            "bbox_width_km": dims["width_km"],
            "bbox_height_km": dims["height_km"],
            "viirs_pixels_per_cell_width": round(VIIRS_NOMINAL_RESOLUTION_M / self.cell_size_m, 2),
        }
