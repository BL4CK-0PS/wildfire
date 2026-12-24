"""NASA GIBS (Global Imagery Browse Services) satellite imagery integration.

Real satellite base imagery for the dashboard map, served through a validating,
caching tile proxy.

Design rules:
- Every layer identifier, tile URL template, tile matrix set, zoom level and
  available-date range comes from the live GIBS WMTS GetCapabilities document
  (EPSG:4326 "best" endpoint). Nothing in this module invents a layer or URL.
  The curated catalog below only lists candidate identifiers plus descriptive
  metadata; a candidate the live capabilities do not list is reported unavailable.
- EPSG:4326 (geographic WGS-84, plate carree) tiles are used because they are
  linear in longitude/latitude: FIRMS hotspot coordinates (WGS-84) can be drawn
  on the same linear transform without reprojection.
- Requests for dates outside the advertised Time ranges, or tiles outside the
  advertised matrix, are rejected locally (never forwarded upstream).
- Tile cache keys include product and date, so a different date can never be
  served from another date's cache. Tiles for recent dates (still being filled
  in by NRT processing) expire quickly; when a refetch fails the cached tile is
  served but explicitly flagged stale in the response headers.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

DEFAULT_GIBS_CAPABILITIES_URL = "https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/1.0.0/WMTSCapabilities.xml"
ALLOWED_GIBS_HOSTS = frozenset({"gibs.earthdata.nasa.gov"})

DEFAULT_CAPABILITIES_TTL_S = 1800.0  # GIBS serves capabilities with max-age=1800
DEFAULT_TIMEOUT_S = 20.0
DEFAULT_CAPABILITIES_TIMEOUT_S = 60.0  # document is ~6 MB
DEFAULT_RECENT_TILE_TTL_S = 3600.0  # tiles for dates still being filled in
DEFAULT_ARCHIVE_TILE_TTL_S = 30 * 86400.0
RECENT_DATE_WINDOW_DAYS = 2  # dates within N days of today UTC count as "still filling"
DEFAULT_CACHE_DIR = Path("artifacts") / "cache" / "gibs"
DEFAULT_CACHE_MAX_MB = 300.0
MAX_DATES_WINDOW_DAYS = 366
MAX_COVERAGE_WINDOW_DAYS = 62
COVERAGE_MIN_REGION_PX = 24  # coverage is measured at the coarsest level giving the region >= this width
COVERAGE_RECENT_DAYS = 10  # HLS dates can still be filled in for days after overpass
COVERAGE_RECENT_TTL_S = 6 * 3600.0
CONNECTIVITY_TTL_S = 60.0
DEFAULT_REGION = (76.45, 11.15, 76.95, 11.55)  # W, S, E, N (Nilgiris / Ooty monitoring region)
METERS_PER_DEGREE_CRS84 = 6378137.0 * 2.0 * 3.141592653589793 / 360.0
OGC_PIXEL_SIZE_M = 0.00028  # standardized rendering pixel size used by WMTS ScaleDenominator

_NS = {"w": "http://www.opengis.net/wmts/1.0", "ows": "http://www.opengis.net/ows/1.1"}
_LAYER_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,128}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Source sensor facts quoted from the NASA Worldview layer descriptions
# (nasa-gibs/worldview config/.../metadata/layers): MODIS bands 1-2 are 250 m,
# bands 3-7 are 500 m; VIIRS I-bands 375 m, M-bands 750 m; Corrected Reflectance
# imagery resolution is 250 m, daily, near-real-time only, not science quality.
_MODIS_TC = "MODIS bands 1 (250 m), 4 and 3 (500 m); GIBS imagery resolution 250 m"
_MODIS_721 = "MODIS bands 7 (500 m), 2 and 1 (250 m); GIBS imagery resolution 250 m"
_VIIRS_TC = "VIIRS bands I1 (375 m), M4 and M3 (750 m); GIBS imagery resolution 250 m"
_VIIRS_M11 = "VIIRS bands M11 (750 m), I2 and I1 (375 m); GIBS imagery resolution 250 m"
# HLS facts quoted from the Worldview layer descriptions
# (config/default/common/config/metadata/layers/multi-mission/hls/HLS_[S|L]30_...md):
# S30: MSI sensor resolution 10, 20 and 60 m, imagery resampled to 30 m, 5-day revisit;
# L30: OLI sensor resolution 30 m, imagery 30 m, 8-day revisit; both appear in GIBS
# approximately 2-4 days after overpass. The RGB band mapping is not documented there.
_HLS_S30_RES = "MSI sensor resolution 10, 20 and 60 m; imagery resampled to 30 m"
_HLS_L30_RES = "OLI sensor resolution 30 m; imagery resolution 30 m"
_VIIRS_FULL = "Visible Infrared Imaging Radiometer Suite (VIIRS)"
_MODIS_FULL = "Moderate Resolution Imaging Spectroradiometer (MODIS)"
_TC_DESC = ("Natural colour, close to what the eye would see from orbit. Good for clouds, smoke plumes, "
            "vegetation and terrain context.")
_FC_DESC = ("False colour that separates burned land from naturally low vegetation or bare soil: "
            "burn scars appear deep or bright red. Also highlights flooding.")
_NRT_DAILY = "Near-real-time; each date is a daily composite of that UTC day's passes."
# Thermal facts quoted from the Worldview layer descriptions (viirs/noaa20|noaa21/
# VIIRS_*_Brightness_Temp_BandI5_{Day,Night}.md, viirs/noaa20/VIIRS_NOAA20_Land_Surface_Temp_*.md,
# modis/aqua/MODIS_Aqua_Land_Surface_Temp_Day.md). Not stated there, so never claimed here:
# the I5 wavelength, latency, overpass times, and the reason a land-surface pixel is blank.
_BT_DESC = ("Thermal-infrared brightness temperature in kelvin, calculated from top-of-atmosphere radiances. "
            "Shows relative warm and cool areas over clouds and clear land; NASA notes it is not an accurate "
            "temperature of either clouds or the land surface.")
_LST_DESC = ("Land surface temperature in kelvin: the temperature of the ground surface itself (not the air). "
             "Only places with a valid retrieval on that date have values; other areas are blank.")
_LATENCY_NOT_STATED = ""  # NASA's layer description does not state a latency


def _thermal(layer_id: str, name: str, platform: str, instrument: str, *, kind: str, bands: str,
             sensor_res: str, imagery_res: str, instrument_full: str) -> CatalogEntry:
    return CatalogEntry(
        layer_id, name, platform, instrument, "thermal", bands, sensor_res,
        "Heat: relative temperature differences." if kind == "bt" else "Heat: ground surface temperature.",
        description=_BT_DESC if kind == "bt" else _LST_DESC, instrument_full=instrument_full,
        imagery_resolution=imagery_res, coverage="masked", revisit="Daily", latency=_LATENCY_NOT_STATED,
        measurement="brightness_temperature" if kind == "bt" else "land_surface_temperature",
    )
_HLS_LATENCY = "Appears in NASA GIBS about 2-4 days after the satellite overpass."


@dataclass(frozen=True)
class CatalogEntry:
    """Candidate GIBS product. Availability is decided by live capabilities only."""

    layer_id: str
    short_name: str
    platform: str
    instrument: str
    composite: str  # true_color | false_color
    bands: str
    sensor_resolution: str
    intended_use: str
    description: str = ""
    instrument_full: str = ""
    imagery_resolution: str = "250 m"
    coverage: str = "daily"  # daily: global daily composite | acquisition: only dates/places a satellite imaged
    revisit: str = "Daily (global coverage)"
    latency: str = _NRT_DAILY
    measurement: str = "reflectance"  # reflectance | brightness_temperature | land_surface_temperature


def _viirs(layer_id: str, name: str, platform: str, tc: bool) -> CatalogEntry:
    return CatalogEntry(
        layer_id, name, platform, "VIIRS", "true_color" if tc else "false_color",
        "I1 / M4 / M3" if tc else "M11 / I2 / I1", _VIIRS_TC if tc else _VIIRS_M11,
        "Natural-colour context: clouds, smoke, terrain." if tc else "False colour: burn scars appear red/brown.",
        description=_TC_DESC if tc else _FC_DESC, instrument_full=_VIIRS_FULL,
    )


def _modis(layer_id: str, name: str, platform: str, tc: bool) -> CatalogEntry:
    return CatalogEntry(
        layer_id, name, platform, "MODIS", "true_color" if tc else "false_color",
        "1 / 4 / 3" if tc else "7 / 2 / 1", _MODIS_TC if tc else _MODIS_721,
        "Natural-colour context: clouds, smoke, terrain." if tc else "False colour: burn scars appear red/brown.",
        description=_TC_DESC if tc else _FC_DESC, instrument_full=_MODIS_FULL,
    )


CATALOG: tuple[CatalogEntry, ...] = (
    _viirs("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "NOAA-20 VIIRS True Color", "NOAA-20", True),
    _viirs("VIIRS_NOAA21_CorrectedReflectance_TrueColor", "NOAA-21 VIIRS True Color", "NOAA-21", True),
    _viirs("VIIRS_SNPP_CorrectedReflectance_TrueColor", "Suomi NPP VIIRS True Color", "Suomi NPP", True),
    _modis("MODIS_Aqua_CorrectedReflectance_TrueColor", "Aqua MODIS True Color", "Aqua", True),
    _modis("MODIS_Terra_CorrectedReflectance_TrueColor", "Terra MODIS True Color", "Terra", True),
    CatalogEntry(
        "HLS_S30_Nadir_BRDF_Adjusted_Reflectance", "Sentinel-2 HLS True Color (30 m)", "Sentinel-2", "MSI",
        "true_color", "", _HLS_S30_RES, "Detailed natural colour on days a Sentinel-2 satellite passed over.",
        description=("Harmonized Landsat Sentinel-2 (HLS) natural-colour reflectance from Sentinel-2. About 8x "
                     "sharper than the daily products, but only available on days a satellite imaged the area; "
                     "other days are blank."),
        instrument_full="Multi-Spectral Instrument (MSI)", imagery_resolution="30 m", coverage="acquisition",
        revisit="5-day revisit", latency=_HLS_LATENCY,
    ),
    CatalogEntry(
        "HLS_L30_Nadir_BRDF_Adjusted_Reflectance", "Landsat 8/9 HLS True Color (30 m)", "Landsat 8/9", "OLI",
        "true_color", "", _HLS_L30_RES, "Detailed natural colour on days a Landsat satellite passed over.",
        description=("Harmonized Landsat Sentinel-2 (HLS) natural-colour reflectance from Landsat 8 and 9. About "
                     "8x sharper than the daily products, but only available on days a satellite imaged the area; "
                     "other days are blank."),
        instrument_full="Operational Land Imager (OLI)", imagery_resolution="30 m", coverage="acquisition",
        revisit="8-day revisit", latency=_HLS_LATENCY,
    ),
    _thermal("VIIRS_NOAA20_Brightness_Temp_BandI5_Day", "NOAA-20 VIIRS Thermal Infrared · Day", "NOAA-20", "VIIRS",
             kind="bt", bands="I5", sensor_res="VIIRS band I5 375 m; GIBS imagery resolution 250 m",
             imagery_res="250 m", instrument_full=_VIIRS_FULL),
    _thermal("VIIRS_NOAA20_Brightness_Temp_BandI5_Night", "NOAA-20 VIIRS Thermal Infrared · Night", "NOAA-20", "VIIRS",
             kind="bt", bands="I5", sensor_res="VIIRS band I5 375 m; GIBS imagery resolution 250 m",
             imagery_res="250 m", instrument_full=_VIIRS_FULL),
    _thermal("VIIRS_NOAA21_Brightness_Temp_BandI5_Day", "NOAA-21 VIIRS Thermal Infrared · Day", "NOAA-21", "VIIRS",
             kind="bt", bands="I5", sensor_res="VIIRS band I5 375 m; GIBS imagery resolution 250 m",
             imagery_res="250 m", instrument_full=_VIIRS_FULL),
    _thermal("VIIRS_NOAA20_Land_Surface_Temp_Day", "NOAA-20 VIIRS Land Surface Temperature · Day", "NOAA-20", "VIIRS",
             kind="lst", bands="M14 (8.55 µm) / M15 (10.76 µm) / M16 (12 µm), TES algorithm",
             sensor_res="VIIRS sensor resolution 750 m; GIBS imagery resolution 1 km", imagery_res="1 km",
             instrument_full=_VIIRS_FULL),
    _thermal("VIIRS_NOAA20_Land_Surface_Temp_Night", "NOAA-20 VIIRS Land Surface Temperature · Night", "NOAA-20", "VIIRS",
             kind="lst", bands="M14 (8.55 µm) / M15 (10.76 µm) / M16 (12 µm), TES algorithm",
             sensor_res="VIIRS sensor resolution 750 m; GIBS imagery resolution 1 km", imagery_res="1 km",
             instrument_full=_VIIRS_FULL),
    _thermal("MODIS_Aqua_Land_Surface_Temp_Day", "Aqua MODIS Land Surface Temperature · Day", "Aqua", "MODIS",
             kind="lst", bands="", sensor_res="MODIS sensor and imagery resolution 1 km", imagery_res="1 km",
             instrument_full=_MODIS_FULL),
    _viirs("VIIRS_NOAA20_CorrectedReflectance_BandsM11-I2-I1", "NOAA-20 VIIRS M11-I2-I1", "NOAA-20", False),
    _viirs("VIIRS_NOAA21_CorrectedReflectance_BandsM11-I2-I1", "NOAA-21 VIIRS M11-I2-I1", "NOAA-21", False),
    _modis("MODIS_Aqua_CorrectedReflectance_Bands721", "Aqua MODIS Bands 7-2-1", "Aqua", False),
    _modis("MODIS_Terra_CorrectedReflectance_Bands721", "Terra MODIS Bands 7-2-1", "Terra", False),
)
CATALOG_BY_ID = {c.layer_id: c for c in CATALOG}
DEFAULT_PRODUCT_ID = "VIIRS_NOAA20_CorrectedReflectance_TrueColor"


# ----------------------------------------------------------------------
# Errors
# ----------------------------------------------------------------------
class ImageryError(RuntimeError):
    """Base imagery error. `http_status` is the status our API should return."""

    http_status = 502

    def __init__(self, message: str, *, code: str = "imagery_error") -> None:
        super().__init__(message)
        self.code = code


class ImageryDisabledError(ImageryError):
    http_status = 503


class ImageryUnavailableError(ImageryError):
    """Capabilities could not be fetched and no cached copy exists."""

    http_status = 503


class ImageryRequestError(ImageryError):
    """Client asked for an unknown product, an unavailable date or an out-of-range tile."""

    http_status = 404


class ImageryValidationError(ImageryError):
    http_status = 422


class ImageryUpstreamError(ImageryError):
    http_status = 502


class ImageryTimeoutError(ImageryError):
    http_status = 504


class ImageryNotFoundError(ImageryError):
    """GIBS itself has no tile for this valid request (HTTP 404 upstream)."""

    http_status = 404


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name)
    try:
        val = float(raw) if raw and raw.strip() else default
    except ValueError:
        val = default
    return max(lo, min(val, hi))


def validate_gibs_url(url: str) -> str:
    """Only https URLs on the official GIBS host are accepted."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in ALLOWED_GIBS_HOSTS:
        raise ValueError(f"GIBS URL must be https on {', '.join(sorted(ALLOWED_GIBS_HOSTS))}: {url!r}")
    return url


@dataclass(frozen=True)
class ImageryConfig:
    enabled: bool = True
    capabilities_url: str = DEFAULT_GIBS_CAPABILITIES_URL
    timeout_s: float = DEFAULT_TIMEOUT_S
    capabilities_timeout_s: float = DEFAULT_CAPABILITIES_TIMEOUT_S
    capabilities_ttl_s: float = DEFAULT_CAPABILITIES_TTL_S
    recent_tile_ttl_s: float = DEFAULT_RECENT_TILE_TTL_S
    archive_tile_ttl_s: float = DEFAULT_ARCHIVE_TILE_TTL_S
    cache_dir: Path | None = DEFAULT_CACHE_DIR
    cache_max_mb: float = DEFAULT_CACHE_MAX_MB
    region: tuple[float, float, float, float] = DEFAULT_REGION  # west, south, east, north

    def __post_init__(self) -> None:
        validate_gibs_url(self.capabilities_url)
        w, so, e, n = self.region
        if not (-180.0 <= w < e <= 180.0 and -90.0 <= so < n <= 90.0):
            raise ValueError(f"Invalid imagery region (west, south, east, north): {self.region!r}")

    @property
    def region_dict(self) -> dict[str, float]:
        w, so, e, n = self.region
        return {"west": w, "south": so, "east": e, "north": n}

    @classmethod
    def from_env(cls) -> "ImageryConfig":
        enabled = (os.environ.get("GIBS_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"})
        cache_raw = os.environ.get("GIBS_CACHE_DIR")
        cache_dir: Path | None = DEFAULT_CACHE_DIR
        if cache_raw is not None:
            cache_dir = Path(cache_raw) if cache_raw.strip() else None
        return cls(
            enabled=enabled,
            capabilities_url=os.environ.get("GIBS_CAPABILITIES_URL", DEFAULT_GIBS_CAPABILITIES_URL).strip(),
            timeout_s=_env_float("GIBS_TIMEOUT_S", DEFAULT_TIMEOUT_S, 1.0, 120.0),
            capabilities_timeout_s=_env_float("GIBS_CAPABILITIES_TIMEOUT_S", DEFAULT_CAPABILITIES_TIMEOUT_S, 5.0, 300.0),
            capabilities_ttl_s=_env_float("GIBS_CAPABILITIES_TTL_S", DEFAULT_CAPABILITIES_TTL_S, 60.0, 86400.0),
            recent_tile_ttl_s=_env_float("GIBS_RECENT_TILE_TTL_S", DEFAULT_RECENT_TILE_TTL_S, 60.0, 86400.0),
            archive_tile_ttl_s=_env_float("GIBS_ARCHIVE_TILE_TTL_S", DEFAULT_ARCHIVE_TILE_TTL_S, 3600.0, 365 * 86400.0),
            cache_dir=cache_dir,
            cache_max_mb=_env_float("GIBS_CACHE_MAX_MB", DEFAULT_CACHE_MAX_MB, 10.0, 10000.0),
            region=_region_from_env(),
        )


def _region_from_env() -> tuple[float, float, float, float]:
    names = ("GIBS_REGION_WEST", "GIBS_REGION_SOUTH", "GIBS_REGION_EAST", "GIBS_REGION_NORTH")
    vals = []
    for name, default in zip(names, DEFAULT_REGION):
        raw = os.environ.get(name)
        try:
            vals.append(float(raw) if raw and raw.strip() else default)
        except ValueError:
            vals.append(default)
    w, so, e, n = vals
    if not (-180.0 <= w < e <= 180.0 and -90.0 <= so < n <= 90.0):
        logger.warning("Ignoring invalid GIBS_REGION_* values; using the default monitoring region.")
        return DEFAULT_REGION
    return (w, so, e, n)


# ----------------------------------------------------------------------
# Capabilities model + parser
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class TileMatrix:
    level: int
    scale_denominator: float
    top_left_lon: float
    top_left_lat: float
    tile_width: int
    tile_height: int
    matrix_width: int
    matrix_height: int

    @property
    def deg_per_px(self) -> float:
        # GIBS EPSG:4326 pixel sizes are exact binary fractions (0.5625 / 2**level). The
        # ScaleDenominator round-trip introduces ~1e-16 error; rounding removes it so tile
        # indices for points on exact tile edges are computed correctly.
        return round(self.scale_denominator * OGC_PIXEL_SIZE_M / METERS_PER_DEGREE_CRS84, 15)

    @property
    def tile_span_deg(self) -> float:
        return self.deg_per_px * self.tile_width

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "scale_denominator": self.scale_denominator,
            "top_left_lon": self.top_left_lon,
            "top_left_lat": self.top_left_lat,
            "tile_width": self.tile_width,
            "tile_height": self.tile_height,
            "matrix_width": self.matrix_width,
            "matrix_height": self.matrix_height,
            "deg_per_px": self.deg_per_px,
            "tile_span_deg": self.tile_span_deg,
            "approx_m_per_px_equator": round(self.deg_per_px * METERS_PER_DEGREE_CRS84, 1),
        }


@dataclass(frozen=True)
class DateRange:
    start: date
    end: date
    period_days: int = 1

    def contains(self, d: date) -> bool:
        if not (self.start <= d <= self.end):
            return False
        return (d - self.start).days % self.period_days == 0

    def to_dict(self) -> dict[str, Any]:
        return {"start": self.start.isoformat(), "end": self.end.isoformat(), "period": f"P{self.period_days}D"}


@dataclass(frozen=True)
class LayerCapabilities:
    layer_id: str
    title: str
    tile_matrix_set: str
    format: str
    tile_template: str  # template containing {Time}
    default_date: date | None
    date_ranges: tuple[DateRange, ...]
    colormap_url: str | None = None  # GIBS colormap XML (value <-> colour), from layer ows:Metadata

    def has_date(self, d: date) -> bool:
        return any(r.contains(d) for r in self.date_ranges)

    @property
    def earliest_date(self) -> date | None:
        return min((r.start for r in self.date_ranges), default=None)

    @property
    def latest_date(self) -> date | None:
        return max((r.end for r in self.date_ranges), default=None)


@dataclass(frozen=True)
class CapabilitiesSnapshot:
    layers: dict[str, LayerCapabilities]
    tile_matrix_sets: dict[str, tuple[TileMatrix, ...]]
    fetched_at: str
    source_url: str


def _parse_iso_duration_days(text: str) -> int | None:
    m = re.fullmatch(r"P(\d+)D", text.strip())
    return int(m.group(1)) if m else None


def parse_time_values(values: list[str]) -> tuple[DateRange, ...]:
    """Parse WMTS Time Dimension values (YYYY-MM-DD[/YYYY-MM-DD/PnD]) for daily layers."""
    ranges: list[DateRange] = []
    for raw in values:
        text = (raw or "").strip()
        if not text:
            continue
        parts = text.split("/")
        try:
            if len(parts) == 1:
                d = date.fromisoformat(parts[0][:10])
                ranges.append(DateRange(d, d, 1))
            elif len(parts) == 3:
                period = _parse_iso_duration_days(parts[2])
                if period is None or period < 1:
                    continue  # sub-daily (granule) layers are not handled by this daily catalog
                start = date.fromisoformat(parts[0][:10])
                end = date.fromisoformat(parts[1][:10])
                if end >= start:
                    ranges.append(DateRange(start, end, period))
        except ValueError:
            continue
    return tuple(sorted(ranges, key=lambda r: r.start))


def parse_capabilities(xml_bytes: bytes, wanted_layers: set[str], *, source_url: str, fetched_at: str) -> CapabilitiesSnapshot:
    """Stream-parse a GIBS WMTS capabilities document keeping only wanted layers."""
    layers: dict[str, LayerCapabilities] = {}
    tms_defs: dict[str, tuple[TileMatrix, ...]] = {}
    w = "{%s}" % _NS["w"]
    try:
        for _event, elem in ET.iterparse(BytesIO(xml_bytes), events=("end",)):
            if elem.tag == w + "Layer":
                ident = elem.findtext("ows:Identifier", namespaces=_NS)
                if ident in wanted_layers:
                    parsed = _parse_layer(elem, ident)
                    if parsed is not None:
                        layers[ident] = parsed
                elem.clear()
            elif elem.tag == w + "TileMatrixSet" and elem.find("ows:Identifier", _NS) is not None:
                ident = elem.findtext("ows:Identifier", namespaces=_NS) or ""
                matrices = []
                for m in elem.findall("w:TileMatrix", _NS):
                    try:
                        tl = (m.findtext("w:TopLeftCorner", namespaces=_NS) or "").split()
                        matrices.append(TileMatrix(
                            level=int(m.findtext("ows:Identifier", namespaces=_NS) or ""),
                            scale_denominator=float(m.findtext("w:ScaleDenominator", namespaces=_NS) or ""),
                            top_left_lon=float(tl[0]),
                            top_left_lat=float(tl[1]),
                            tile_width=int(m.findtext("w:TileWidth", namespaces=_NS) or ""),
                            tile_height=int(m.findtext("w:TileHeight", namespaces=_NS) or ""),
                            matrix_width=int(m.findtext("w:MatrixWidth", namespaces=_NS) or ""),
                            matrix_height=int(m.findtext("w:MatrixHeight", namespaces=_NS) or ""),
                        ))
                    except (ValueError, IndexError):
                        continue
                if matrices:
                    tms_defs[ident] = tuple(sorted(matrices, key=lambda t: t.level))
                elem.clear()
    except ET.ParseError as exc:
        raise ImageryUpstreamError(f"GIBS capabilities XML is malformed: {exc}", code="capabilities_malformed") from None
    if not tms_defs:
        raise ImageryUpstreamError("GIBS capabilities contained no TileMatrixSet definitions.", code="capabilities_malformed")
    return CapabilitiesSnapshot(layers=layers, tile_matrix_sets=tms_defs, fetched_at=fetched_at, source_url=source_url)


def _parse_layer(elem: ET.Element, ident: str) -> LayerCapabilities | None:
    tms = elem.findtext("w:TileMatrixSetLink/w:TileMatrixSet", namespaces=_NS)
    template = None
    fmt = None
    for res in elem.findall("w:ResourceURL", _NS):
        tpl = res.get("template") or ""
        if res.get("resourceType") == "tile" and "{Time}" in tpl:
            template, fmt = tpl, res.get("format")
            break
    if not tms or not template or fmt not in ("image/jpeg", "image/png"):
        return None
    try:
        validate_gibs_url(template.replace("{", "").replace("}", ""))
    except ValueError:
        logger.warning("Ignoring GIBS layer %s: tile template not on the official host.", ident)
        return None
    dim = elem.find("w:Dimension", _NS)
    values: list[str] = []
    default_date: date | None = None
    if dim is not None and (dim.findtext("ows:Identifier", namespaces=_NS) or "").lower() == "time":
        values = [v.text or "" for v in dim.findall("w:Value", _NS)]
        try:
            raw_default = dim.findtext("w:Default", namespaces=_NS)
            default_date = date.fromisoformat(raw_default[:10]) if raw_default else None
        except ValueError:
            default_date = None
    ranges = parse_time_values(values)
    if not ranges:
        return None
    colormap_url = None
    for md in elem.findall("ows:Metadata", _NS):
        href = md.get("{http://www.w3.org/1999/xlink}href") or ""
        role = md.get("{http://www.w3.org/1999/xlink}role") or ""
        if "/colormaps/" in href and href.endswith(".xml"):
            try:
                validate_gibs_url(href)
            except ValueError:
                continue
            if colormap_url is None or role.endswith("/1.3"):
                colormap_url = href
    return LayerCapabilities(
        layer_id=ident,
        title=elem.findtext("ows:Title", namespaces=_NS) or ident,
        tile_matrix_set=tms,
        format=fmt,
        tile_template=template,
        default_date=default_date,
        date_ranges=ranges,
        colormap_url=colormap_url,
    )


# ----------------------------------------------------------------------
# Colormaps (GIBS ColorMap v1.3 XML: exact RGB <-> value interval)
# ----------------------------------------------------------------------
_INTERVAL_RE = re.compile(r"^\s*([\[(])\s*([^,\s]*)\s*,\s*([^,\s]*)\s*([\])])\s*$")
COLORMAP_TTL_S = 7 * 86400.0


def _parse_bound(text: str) -> float | None:
    t = text.strip().upper()
    if t in ("", "-INF", "INF", "+INF"):
        return None
    return float(t)


def parse_value_interval(text: str) -> tuple[float | None, float | None, bool, bool]:
    """'(180.0,180.6]' -> (180.0, 180.6, False, True); a bare number is a closed point interval."""
    m = _INTERVAL_RE.match(text or "")
    if m:
        return _parse_bound(m.group(2)), _parse_bound(m.group(3)), m.group(1) == "[", m.group(4) == "]"
    v = float(text)
    return v, v, True, True


def parse_colormap(xml_bytes: bytes, *, source_url: str) -> dict[str, Any]:
    """Parse a GIBS colormap into data classes and no-data colours. Raises ImageryUpstreamError."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ImageryUpstreamError(f"GIBS colormap XML is malformed: {exc}", code="colormap_malformed") from None
    entries: list[dict[str, Any]] = []
    nodata: list[dict[str, Any]] = []
    title = units = None
    for cmap in root.iter("ColorMap"):
        for e in cmap.iter("ColorMapEntry"):
            try:
                rgb = [int(x) for x in (e.get("rgb") or "").split(",")]
            except ValueError:
                continue
            if len(rgb) != 3:
                continue
            transparent = (e.get("transparent") or "false").lower() == "true"
            if (e.get("nodata") or "false").lower() == "true" or e.get("value") is None:
                nodata.append({"rgb": rgb, "transparent": transparent})
                continue
            try:
                lo, hi, lo_inc, hi_inc = parse_value_interval(e.get("value") or "")
            except ValueError:
                continue
            if title is None:
                title, units = cmap.get("title"), cmap.get("units")
            entries.append({"rgb": rgb, "min": lo, "max": hi, "min_inclusive": lo_inc, "max_inclusive": hi_inc,
                            "transparent": transparent})
    if not entries:
        raise ImageryUpstreamError("GIBS colormap contains no value entries.", code="colormap_malformed")
    return {"source_url": source_url, "title": title, "units": units, "entries": entries, "nodata": nodata}


# ----------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------
# Signature: (url, timeout_s) -> (status, body_bytes, headers_lowercase)
HttpGetBytes = Callable[[str, float], tuple[int, bytes, dict[str, str]]]


def _default_http_get(url: str, timeout_s: float) -> tuple[int, bytes, dict[str, str]]:
    req = urllib.request.Request(url, headers={"User-Agent": "TheFireline-Imagery/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read(), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        body = b""
        try:
            body = exc.read(4096)
        except Exception:
            pass
        headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        exc.close()
        return int(exc.code), body, headers


def _default_http_head(url: str, timeout_s: float) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "TheFireline-Imagery/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        exc.close()
        return int(exc.code)


def _is_image(body: bytes, fmt: str) -> bool:
    if fmt == "image/jpeg":
        return body[:3] == b"\xff\xd8\xff"
    if fmt == "image/png":
        return body[:8] == b"\x89PNG\r\n\x1a\n"
    return False


def png_alpha_coverage(body: bytes, x0: int, y0: int, x1: int, y1: int) -> tuple[int, int]:
    """Count (pixels_with_alpha>0, pixels) inside the inclusive pixel rectangle of a PNG.

    Minimal stdlib decoder for non-interlaced 8-bit PNGs (greyscale, RGB, palette, grey+alpha,
    RGBA), which is what GIBS serves. Images without an alpha channel or tRNS chunk count as
    fully covered. Raises ValueError for anything it cannot decode.
    """
    if body[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat, trns = 8, [], None
    width = height = bit_depth = color_type = interlace = None
    while pos + 8 <= len(body):
        length = int.from_bytes(body[pos:pos + 4], "big")
        ctype = body[pos + 4:pos + 8]
        data = body[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height = int.from_bytes(data[0:4], "big"), int.from_bytes(data[4:8], "big")
            bit_depth, color_type, interlace = data[8], data[9], data[12]
        elif ctype == b"tRNS":
            trns = data
        elif ctype == b"IDAT":
            idat.append(data)
        elif ctype == b"IEND":
            break
    if width is None or bit_depth != 8 or interlace != 0 or color_type not in (0, 2, 3, 4, 6):
        raise ValueError("unsupported PNG layout")
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    x0, x1 = max(0, x0), min(width - 1, x1)
    y0, y1 = max(0, y0), min(height - 1, y1)
    total = max(0, x1 - x0 + 1) * max(0, y1 - y0 + 1)
    if total == 0:
        return 0, 0
    if color_type in (0, 2) or (color_type == 3 and trns is None):
        return total, total  # no transparency information: every pixel is data
    raw = zlib.decompress(b"".join(idat))
    stride = width * channels
    prev = bytearray(stride)
    covered = 0
    off = 0
    for y in range(height):
        ftype = raw[off]
        line = bytearray(raw[off + 1:off + 1 + stride])
        off += 1 + stride
        if ftype == 1:
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 0xFF
        elif ftype != 0:
            raise ValueError("bad PNG filter")
        prev = line
        if y0 <= y <= y1:
            for x in range(x0, x1 + 1):
                if color_type == 6:
                    alpha = line[x * 4 + 3]
                elif color_type == 4:
                    alpha = line[x * 2 + 1]
                else:  # palette with tRNS
                    idx = line[x]
                    alpha = trns[idx] if idx < len(trns) else 255
                if alpha:
                    covered += 1
        if y >= y1:
            break
    return covered, total


# ----------------------------------------------------------------------
# Service
# ----------------------------------------------------------------------
@dataclass
class TileResult:
    body: bytes
    content_type: str
    cache_state: str  # hit | miss | stale
    fetched_at: str
    upstream_url: str
    is_recent_date: bool


@dataclass
class _CapsState:
    snapshot: CapabilitiesSnapshot | None = None
    loaded_monotonic: float = 0.0
    from_disk: bool = False
    last_error: str | None = None
    last_attempt_at: str | None = None


class ImageryService:
    """Capabilities-driven GIBS product catalog, date availability and tile proxy."""

    def __init__(
        self,
        config: ImageryConfig | None = None,
        *,
        http_get: HttpGetBytes | None = None,
        http_head: Callable[[str, float], int] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or ImageryConfig.from_env()
        self._http_get = http_get or _default_http_get
        self._http_head = http_head or _default_http_head
        self._connectivity: dict[str, Any] | None = None
        self._connectivity_mono = 0.0
        self._connectivity_lock = threading.Lock()
        self._coverage: dict[str, tuple[float, dict[str, Any]]] = {}
        self._coverage_lock = threading.Lock()
        self._coverage_loaded: set[str] = set()
        self._now = now_fn or (lambda: datetime.now(timezone.utc))
        self._mono = monotonic_fn
        self._caps = _CapsState()
        self._caps_lock = threading.Lock()
        self._memory_tiles: dict[str, tuple[float, TileResult]] = {}
        self._mem_lock = threading.Lock()
        self._mem_max = 256
        self._places: dict[tuple[float, float], ImageryService] = {}
        self.stats = {"tile_hits": 0, "tile_misses": 0, "tile_stale": 0, "tile_errors": 0, "upstream_404": 0}

    def at(self, lat: float | None, lon: float | None) -> "ImageryService":
        """This service with its monitoring region around a place; catalogue and tile caches are shared."""
        if lat is None or lon is None:
            return self
        key = (round(lat, 3), round(lon, 3))
        if key not in self._places:
            other = copy.copy(self)
            lat, lon = key
            other.config = replace(self.config, region=(
                round(max(-180.0, lon - 0.25), 3), round(max(-90.0, lat - 0.2), 3),
                round(min(180.0, lon + 0.25), 3), round(min(90.0, lat + 0.2), 3)))
            self._places[key] = other
        return self._places[key]

    # ---------------- capabilities ----------------
    def _caps_cache_file(self) -> Path | None:
        return (self.config.cache_dir / "capabilities_epsg4326.json") if self.config.cache_dir else None

    def _save_caps_to_disk(self, snap: CapabilitiesSnapshot) -> None:
        path = self._caps_cache_file()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "fetched_at": snap.fetched_at,
                "source_url": snap.source_url,
                "tile_matrix_sets": {k: [m.__dict__ for m in v] for k, v in snap.tile_matrix_sets.items()},
                "layers": {
                    k: {
                        "layer_id": v.layer_id, "title": v.title, "tile_matrix_set": v.tile_matrix_set,
                        "format": v.format, "tile_template": v.tile_template,
                        "default_date": v.default_date.isoformat() if v.default_date else None,
                        "date_ranges": [[r.start.isoformat(), r.end.isoformat(), r.period_days] for r in v.date_ranges],
                        "colormap_url": v.colormap_url,
                    } for k, v in snap.layers.items()
                },
            }
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:
            logger.warning("Could not persist GIBS capabilities cache: %s", type(exc).__name__)

    def _load_caps_from_disk(self) -> CapabilitiesSnapshot | None:
        path = self._caps_cache_file()
        if path is None or not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            tms = {k: tuple(TileMatrix(**m) for m in v) for k, v in raw["tile_matrix_sets"].items()}
            layers = {}
            for k, v in raw["layers"].items():
                validate_gibs_url(v["tile_template"].replace("{", "").replace("}", ""))
                layers[k] = LayerCapabilities(
                    layer_id=v["layer_id"], title=v["title"], tile_matrix_set=v["tile_matrix_set"],
                    format=v["format"], tile_template=v["tile_template"],
                    default_date=date.fromisoformat(v["default_date"]) if v["default_date"] else None,
                    date_ranges=tuple(DateRange(date.fromisoformat(a), date.fromisoformat(b), int(p)) for a, b, p in v["date_ranges"]),
                    colormap_url=validate_gibs_url(v["colormap_url"]) if v.get("colormap_url") else None,
                )
            return CapabilitiesSnapshot(layers=layers, tile_matrix_sets=tms, fetched_at=raw["fetched_at"], source_url=raw["source_url"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ignoring unreadable GIBS capabilities cache: %s", type(exc).__name__)
            return None

    def _fetch_capabilities(self) -> CapabilitiesSnapshot:
        url = self.config.capabilities_url
        try:
            status, body, _headers = self._http_get(url, self.config.capabilities_timeout_s)
        except (TimeoutError, socket.timeout):
            raise ImageryTimeoutError("Timed out fetching GIBS capabilities.", code="capabilities_timeout") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise ImageryTimeoutError("Timed out fetching GIBS capabilities.", code="capabilities_timeout") from None
            raise ImageryUpstreamError(f"Cannot reach GIBS: {str(exc.reason)[:160]}", code="capabilities_unreachable") from None
        except OSError as exc:
            raise ImageryUpstreamError(f"Network error reaching GIBS: {type(exc).__name__}", code="capabilities_unreachable") from None
        if status != 200:
            raise ImageryUpstreamError(f"GIBS capabilities returned HTTP {status}.", code="capabilities_http_error")
        if b"<Capabilities" not in body[:4096]:
            raise ImageryUpstreamError("GIBS capabilities response is not a WMTS Capabilities document.", code="capabilities_malformed")
        snap = parse_capabilities(body, set(CATALOG_BY_ID), source_url=url, fetched_at=self._now().isoformat())
        if not snap.layers:
            raise ImageryUpstreamError("None of the catalog layers are present in GIBS capabilities.", code="capabilities_no_layers")
        return snap

    def get_capabilities(self, *, force: bool = False) -> tuple[CapabilitiesSnapshot, bool]:
        """Return (snapshot, is_stale). Raises ImageryUnavailableError when nothing is usable."""
        if not self.config.enabled:
            raise ImageryDisabledError("NASA GIBS imagery is disabled (GIBS_ENABLED=false).", code="disabled")
        with self._caps_lock:
            st = self._caps
            fresh = (
                st.snapshot is not None
                and not st.from_disk
                and (self._mono() - st.loaded_monotonic) < self.config.capabilities_ttl_s
            )
            if fresh and not force:
                return st.snapshot, False  # type: ignore[return-value]
            if st.snapshot is None:
                disk = self._load_caps_from_disk()
                if disk is not None:
                    st.snapshot, st.from_disk, st.loaded_monotonic = disk, True, 0.0
            st.last_attempt_at = self._now().isoformat()
            try:
                snap = self._fetch_capabilities()
            except ImageryError as exc:
                st.last_error = str(exc)
                logger.warning("GIBS capabilities refresh failed: %s", exc)
                if st.snapshot is not None:
                    # Serve last known capabilities, explicitly flagged stale.
                    # Retry no sooner than 2 minutes to avoid hammering GIBS.
                    st.loaded_monotonic = self._mono() - self.config.capabilities_ttl_s + 120.0
                    st.from_disk = False
                    return st.snapshot, True
                raise ImageryUnavailableError(f"NASA GIBS capabilities unavailable: {exc}", code=exc.code) from None
            st.snapshot, st.loaded_monotonic, st.from_disk, st.last_error = snap, self._mono(), False, None
            self._save_caps_to_disk(snap)
            return snap, False

    # ---------------- catalog ----------------
    def _product_dict(self, entry: CatalogEntry, snap: CapabilitiesSnapshot) -> dict[str, Any]:
        layer = snap.layers.get(entry.layer_id)
        base = {
            "id": entry.layer_id,
            "name": entry.short_name,
            "platform": entry.platform,
            "instrument": entry.instrument,
            "composite": entry.composite,
            "bands": entry.bands,
            "sensor_resolution": entry.sensor_resolution,
            "intended_use": entry.intended_use,
            "description": entry.description or entry.intended_use,
            "instrument_full": entry.instrument_full or entry.instrument,
            "imagery_resolution": entry.imagery_resolution,
            "coverage": entry.coverage,
            "measurement": entry.measurement,
            "revisit": entry.revisit,
            "latency": entry.latency,
            "temporal_resolution": {
                "daily": "daily (UTC data day composite of NRT granules)",
                "acquisition": "per acquisition (blank where/when the satellite did not image)",
            }.get(entry.coverage, "daily (blank where there is no value for that date)"),
            "source": "NASA GIBS WMTS (EPSG:4326, best)",
            "attribution": "Imagery: NASA Global Imagery Browse Services (GIBS), part of NASA ESDIS",
        }
        if layer is None:
            return {**base, "available": False, "unavailable_reason": "Not listed in live GIBS capabilities."}
        matrices = snap.tile_matrix_sets.get(layer.tile_matrix_set)
        if not matrices:
            return {**base, "available": False, "unavailable_reason": f"Tile matrix set {layer.tile_matrix_set} not defined."}
        today = self._now().date()
        latest = layer.latest_date
        return {
            **base,
            "available": True,
            "unavailable_reason": None,
            "has_legend": layer.colormap_url is not None,
            "title": layer.title,
            "format": layer.format,
            "tile_matrix_set": layer.tile_matrix_set,
            "tile_matrices": [m.to_dict() for m in matrices],
            "max_level": matrices[-1].level,
            "finest_deg_per_px": matrices[-1].deg_per_px,
            "date_ranges": [r.to_dict() for r in layer.date_ranges],
            "default_date": layer.default_date.isoformat() if layer.default_date else None,
            "earliest_date": layer.earliest_date.isoformat() if layer.earliest_date else None,
            "latest_date": latest.isoformat() if latest else None,
            "latest_date_age_days": (today - latest).days if latest else None,
        }

    def list_products(self) -> dict[str, Any]:
        snap, stale = self.get_capabilities()
        products = [self._product_dict(e, snap) for e in CATALOG]
        available = [p for p in products if p["available"]]
        default_id = DEFAULT_PRODUCT_ID if any(p["id"] == DEFAULT_PRODUCT_ID for p in available) else (
            available[0]["id"] if available else None
        )
        return {
            "capabilities": self.capabilities_status(snap, stale),
            "region": self.config.region_dict,
            "default_product": default_id,
            "products": products,
        }

    def capabilities_status(self, snap: CapabilitiesSnapshot | None = None, stale: bool | None = None) -> dict[str, Any]:
        st = self._caps
        snap = snap or st.snapshot
        return {
            "source_url": self.config.capabilities_url,
            "fetched_at": snap.fetched_at if snap else None,
            "stale": bool(stale) if stale is not None else (snap is not None and st.last_error is not None),
            "last_error": st.last_error,
            "last_attempt_at": st.last_attempt_at,
            "ttl_seconds": self.config.capabilities_ttl_s,
        }

    def status(self) -> dict[str, Any]:
        """Non-blocking imagery status (does not fetch)."""
        st = self._caps
        return {
            "enabled": self.config.enabled,
            "capabilities_loaded": st.snapshot is not None,
            **self.capabilities_status(),
            "region": self.config.region_dict,
            "cache": {
                "enabled": self.config.cache_dir is not None,
                "max_mb": self.config.cache_max_mb,
                "recent_tile_ttl_seconds": self.config.recent_tile_ttl_s,
                "archive_tile_ttl_seconds": self.config.archive_tile_ttl_s,
                "recent_date_window_days": RECENT_DATE_WINDOW_DAYS,
            },
            "connectivity": dict(self._connectivity) if self._connectivity else None,
            "tile_stats": dict(self.stats),
        }

    # ---------------- connectivity ----------------
    def check_connectivity(self, *, force: bool = False) -> dict[str, Any]:
        """Actively probe NASA GIBS (HTTP HEAD of the capabilities URL, no body transferred).

        Bypasses every cache. Results are reused for CONNECTIVITY_TTL_S to avoid hammering GIBS.
        """
        if not self.config.enabled:
            raise ImageryDisabledError("NASA GIBS imagery is disabled (GIBS_ENABLED=false).", code="disabled")
        with self._connectivity_lock:
            if (not force and self._connectivity is not None
                    and (self._mono() - self._connectivity_mono) < CONNECTIVITY_TTL_S):
                return {**self._connectivity, "reused": True}
            url = self.config.capabilities_url
            started = time.perf_counter()
            status: int | None = None
            error: str | None = None
            try:
                status = self._http_head(url, min(self.config.timeout_s, 15.0))
                if status != 200:
                    error = f"GIBS answered HTTP {status}."
            except (TimeoutError, socket.timeout):
                error = "Timed out contacting GIBS."
            except urllib.error.URLError as exc:
                error = ("Timed out contacting GIBS." if isinstance(exc.reason, (TimeoutError, socket.timeout))
                         else f"Cannot reach GIBS: {str(exc.reason)[:160]}")
            except OSError as exc:
                error = f"Network error reaching GIBS: {type(exc).__name__}"
            result = {
                "reachable": status == 200,
                "http_status": status,
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
                "checked_at": self._now().isoformat(),
                "target": url,
                "method": "HEAD",
                "error": error,
            }
            self._connectivity, self._connectivity_mono = result, self._mono()
            return {**result, "reused": False}

    def _require_layer(self, product_id: str) -> tuple[LayerCapabilities, tuple[TileMatrix, ...], CapabilitiesSnapshot]:
        if not _LAYER_ID_RE.match(product_id or "") or product_id not in CATALOG_BY_ID:
            raise ImageryRequestError(f"Unknown imagery product: {product_id!r}.", code="unknown_product")
        snap, _stale = self.get_capabilities()
        layer = snap.layers.get(product_id)
        matrices = snap.tile_matrix_sets.get(layer.tile_matrix_set) if layer else None
        if layer is None or not matrices:
            raise ImageryRequestError(f"Product {product_id} is not available in current GIBS capabilities.", code="product_unavailable")
        return layer, matrices, snap

    @staticmethod
    def parse_date(raw: str) -> date:
        if not raw or not _DATE_RE.match(raw):
            raise ImageryValidationError("Date must be formatted YYYY-MM-DD.", code="invalid_date")
        try:
            return date.fromisoformat(raw)
        except ValueError:
            raise ImageryValidationError(f"Invalid calendar date: {raw!r}.", code="invalid_date") from None

    def list_dates(self, product_id: str, *, start: str | None = None, end: str | None = None) -> dict[str, Any]:
        layer, _m, snap = self._require_layer(product_id)
        latest = layer.latest_date
        assert latest is not None
        end_d = self.parse_date(end) if end else latest
        start_d = self.parse_date(start) if start else end_d - timedelta(days=59)
        if start_d > end_d:
            raise ImageryValidationError("start must be on or before end.", code="invalid_range")
        if (end_d - start_d).days + 1 > MAX_DATES_WINDOW_DAYS:
            raise ImageryValidationError(f"Date window may not exceed {MAX_DATES_WINDOW_DAYS} days.", code="invalid_range")
        dates = []
        d = end_d
        while d >= start_d:
            if layer.has_date(d):
                dates.append(d.isoformat())
            d -= timedelta(days=1)
        return {
            "product": product_id,
            "start": start_d.isoformat(),
            "end": end_d.isoformat(),
            "count": len(dates),
            "dates": dates,  # newest first
            "date_ranges": [r.to_dict() for r in layer.date_ranges],
            "latest_date": latest.isoformat(),
            "earliest_date": layer.earliest_date.isoformat() if layer.earliest_date else None,
            "capabilities_fetched_at": snap.fetched_at,
        }

    def metadata(self, product_id: str, date_str: str, *, bbox: dict[str, float] | None = None) -> dict[str, Any]:
        bbox = bbox or self.config.region_dict
        layer, matrices, snap = self._require_layer(product_id)
        d = self.parse_date(date_str)
        entry = CATALOG_BY_ID[product_id]
        today = self._now().date()
        available = layer.has_date(d)
        out: dict[str, Any] = {
            "product": self._product_dict(entry, snap),
            "date": d.isoformat(),
            "available": available,
            "is_latest_available": available and d == layer.latest_date,
            "age_days": (today - d).days,
            "still_processing_possible": (today - d).days <= RECENT_DATE_WINDOW_DAYS,
            "observation_time_note": (
                "GIBS daily Corrected Reflectance is a composite of the NRT granules from this data day; "
                "no single acquisition time applies to the whole image. Areas not yet observed/processed are black."
            ),
        }
        out["region"] = bbox
        out["tiles_for_bbox"] = self.tiles_for_bbox(matrices[-1], bbox)
        if entry.coverage == "masked":
            out["observation_time_note"] = (
                "Daily GIBS layer; pixels with no value for this date are transparent (blank). Values are "
                "temperatures in kelvin from NASA's colour scale (see the legend endpoint)."
            )
        if entry.coverage == "acquisition":
            out["observation_time_note"] = (
                "HLS imagery shows only the scenes a satellite acquired on this date; areas it did not image "
                "are transparent (blank). Cloud is not masked."
            )
        return out

    @staticmethod
    def tiles_for_bbox(m: TileMatrix, bbox: dict[str, float]) -> dict[str, Any]:
        span = m.tile_span_deg
        c0 = int((bbox["west"] - m.top_left_lon) // span)
        c1 = int((bbox["east"] - m.top_left_lon) // span)
        r0 = int((m.top_left_lat - bbox["north"]) // span)
        r1 = int((m.top_left_lat - bbox["south"]) // span)
        return {"level": m.level, "col_min": c0, "col_max": c1, "row_min": r0, "row_max": r1, "tile_span_deg": span}

    # ---------------- region coverage (acquisition products) ----------------
    @staticmethod
    def coverage_level(matrices: tuple[TileMatrix, ...], bbox: dict[str, float]) -> TileMatrix:
        width = bbox["east"] - bbox["west"]
        for m in matrices:
            if width / m.deg_per_px >= COVERAGE_MIN_REGION_PX:
                return m
        return matrices[-1]

    def _coverage_cache_file(self, product_id: str) -> Path | None:
        return (self.config.cache_dir / "coverage" / f"{product_id}.json") if self.config.cache_dir else None

    def _load_coverage_disk(self, product_id: str) -> None:
        if product_id in self._coverage_loaded:
            return
        self._coverage_loaded.add(product_id)
        path = self._coverage_cache_file(product_id)
        if path is None or not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            today = self._now().date()
            for key, rec in raw.items():
                d = date.fromisoformat(rec["date"])
                # Only settled (older) dates are trusted from disk; recent ones are re-measured.
                if rec.get("status") == "ok" and (today - d).days > COVERAGE_RECENT_DAYS:
                    self._coverage[key] = (float("-inf"), rec)
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("Ignoring unreadable GIBS coverage cache for %s.", product_id)

    def _save_coverage_disk(self, product_id: str) -> None:
        path = self._coverage_cache_file(product_id)
        if path is None:
            return
        prefix = product_id + "|"
        with self._coverage_lock:
            data = {k: v[1] for k, v in self._coverage.items() if k.startswith(prefix) and v[1].get("status") == "ok"}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:
            logger.warning("Could not persist GIBS coverage cache: %s", type(exc).__name__)

    def _measure_coverage(self, product_id: str, d: date, m: TileMatrix, bbox: dict[str, float]) -> dict[str, Any]:
        t = self.tiles_for_bbox(m, bbox)
        span, dpp = m.tile_span_deg, m.deg_per_px
        covered = total = 0
        tiles = 0
        try:
            for row in range(t["row_min"], t["row_max"] + 1):
                for col in range(t["col_min"], t["col_max"] + 1):
                    tile_w = m.top_left_lon + col * span
                    tile_n = m.top_left_lat - row * span
                    x0 = int((bbox["west"] - tile_w) / dpp)
                    x1 = int((bbox["east"] - tile_w) / dpp)
                    y0 = int((tile_n - bbox["north"]) / dpp)
                    y1 = int((tile_n - bbox["south"]) / dpp)
                    tile = self.get_tile(product_id, d.isoformat(), m.level, row, col)
                    c, n = png_alpha_coverage(tile.body, x0, y0, x1, y1)
                    covered, total, tiles = covered + c, total + n, tiles + 1
        except ImageryNotFoundError:
            return {"date": d.isoformat(), "status": "ok", "coverage_fraction": 0.0, "tiles": tiles,
                    "note": "GIBS has no tile for this date (HTTP 404)."}
        except ImageryError as exc:
            return {"date": d.isoformat(), "status": "error", "coverage_fraction": None, "error": str(exc)[:200]}
        except ValueError as exc:
            return {"date": d.isoformat(), "status": "error", "coverage_fraction": None,
                    "error": f"Could not decode tile: {exc}"}
        frac = round(covered / total, 4) if total else 0.0
        return {"date": d.isoformat(), "status": "ok", "coverage_fraction": frac, "tiles": tiles,
                "measured_at": self._now().isoformat()}

    def region_coverage(self, product_id: str, *, start: str | None = None, end: str | None = None) -> dict[str, Any]:
        """Per-date fraction of the monitoring region that actually contains imagery pixels.

        Only for acquisition products (HLS PNG layers), whose GIBS date list is daily but whose
        tiles are transparent wherever/whenever no scene was acquired. Measured from the alpha
        channel of real GIBS tiles at the coarsest level giving the region >= 24 px of width.
        """
        layer, matrices, snap = self._require_layer(product_id)
        entry = CATALOG_BY_ID[product_id]
        if entry.coverage not in ("acquisition", "masked") or layer.format != "image/png":
            raise ImageryValidationError(
                f"Region coverage is only measured for products with transparent no-data areas (PNG); "
                f"{product_id} is a daily global composite.", code="coverage_not_supported")
        latest = layer.latest_date
        assert latest is not None
        end_d = min(self.parse_date(end), latest) if end else latest
        start_d = self.parse_date(start) if start else end_d - timedelta(days=29)
        if start_d > end_d:
            raise ImageryValidationError("start must be on or before end.", code="invalid_range")
        if (end_d - start_d).days + 1 > MAX_COVERAGE_WINDOW_DAYS:
            raise ImageryValidationError(f"Coverage window may not exceed {MAX_COVERAGE_WINDOW_DAYS} days.",
                                         code="invalid_range")
        bbox = self.config.region_dict
        m = self.coverage_level(matrices, bbox)
        bkey = "{west},{south},{east},{north}".format(**bbox)
        today = self._now().date()
        self._load_coverage_disk(product_id)

        dates = []
        d = end_d
        while d >= start_d:
            if layer.has_date(d):
                dates.append(d)
            d -= timedelta(days=1)

        results: dict[date, dict[str, Any]] = {}
        todo: list[date] = []
        now_mono = self._mono()
        for d in dates:
            key = f"{product_id}|{d.isoformat()}|{bkey}|{m.level}"
            with self._coverage_lock:
                hit = self._coverage.get(key)
            recent = (today - d).days <= COVERAGE_RECENT_DAYS
            if hit is not None and hit[1].get("status") == "ok" and (not recent or now_mono - hit[0] < COVERAGE_RECENT_TTL_S):
                results[d] = {**hit[1], "cached": True}
            else:
                todo.append(d)
        if todo:
            with ThreadPoolExecutor(max_workers=4, thread_name_prefix="gibs-coverage") as pool:
                for d, rec in zip(todo, pool.map(lambda dd: self._measure_coverage(product_id, dd, m, bbox), todo)):
                    key = f"{product_id}|{d.isoformat()}|{bkey}|{m.level}"
                    if rec["status"] == "ok":
                        with self._coverage_lock:
                            self._coverage[key] = (self._mono(), rec)
                    results[d] = {**rec, "cached": False}
            self._save_coverage_disk(product_id)

        items = [results[d] for d in dates]
        ok = [r for r in items if r["status"] == "ok"]
        with_data = [r for r in ok if (r["coverage_fraction"] or 0) > 0]
        return {
            "product": product_id,
            "region": bbox,
            "start": start_d.isoformat(),
            "end": end_d.isoformat(),
            "level": m.level,
            "deg_per_px": m.deg_per_px,
            "method": (f"Fraction of the region's pixels with non-zero alpha in GIBS tiles at level {m.level} "
                       f"({m.deg_per_px:.6f} deg/px). Coverage means imagery pixels exist; cloud is not detected."),
            "dates": items,  # newest first
            "dates_with_imagery": [r["date"] for r in with_data],
            "errors": sum(1 for r in items if r["status"] == "error"),
            "capabilities_fetched_at": snap.fetched_at,
        }

    # ---------------- legend (colormap) ----------------
    def get_legend(self, product_id: str) -> dict[str, Any]:
        """NASA's colour scale for a product: exact RGB -> value interval (e.g. kelvin)."""
        layer, _m, _snap = self._require_layer(product_id)
        url = layer.colormap_url
        if not url:
            raise ImageryRequestError(f"GIBS lists no colormap for {product_id}.", code="no_legend")
        validate_gibs_url(url)
        now_mono = self._mono()
        cache = getattr(self, "_colormaps", None)
        if cache is None:
            cache = self._colormaps = {}
        hit = cache.get(url)
        if hit is not None and now_mono - hit[0] < COLORMAP_TTL_S:
            return {**hit[1], "product": product_id, "stale": False}
        path = (self.config.cache_dir / "colormaps" / url.rsplit("/", 1)[-1]) if self.config.cache_dir else None
        if hit is None and path is not None and path.exists():
            try:
                if time.time() - path.stat().st_mtime < COLORMAP_TTL_S:
                    parsed = parse_colormap(path.read_bytes(), source_url=url)
                    cache[url] = (now_mono, parsed)
                    return {**parsed, "product": product_id, "stale": False}
            except (OSError, ImageryError):
                pass
        try:
            try:
                status, body, _h = self._http_get(url, self.config.timeout_s)
            except (TimeoutError, socket.timeout):
                raise ImageryTimeoutError("Timed out fetching the GIBS colormap.", code="colormap_timeout") from None
            except (urllib.error.URLError, OSError) as exc:
                raise ImageryUpstreamError(f"Cannot reach GIBS for the colormap: {type(exc).__name__}",
                                           code="colormap_unreachable") from None
            if status != 200:
                raise ImageryUpstreamError(f"GIBS colormap request failed (HTTP {status}).", code="colormap_http_error")
            parsed = parse_colormap(body, source_url=url)
        except ImageryError:
            fallback = hit[1] if hit else None
            if fallback is None and path is not None and path.exists():
                try:
                    fallback = parse_colormap(path.read_bytes(), source_url=url)
                except (OSError, ImageryError):
                    fallback = None
            if fallback is not None:
                return {**fallback, "product": product_id, "stale": True}
            raise
        cache[url] = (now_mono, parsed)
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(body)
                tmp.replace(path)
            except OSError as exc:
                logger.warning("Could not cache GIBS colormap: %s", type(exc).__name__)
        return {**parsed, "product": product_id, "stale": False}

    # ---------------- tiles ----------------
    def _tile_ttl(self, d: date) -> tuple[float, bool]:
        recent = (self._now().date() - d).days <= RECENT_DATE_WINDOW_DAYS
        return (self.config.recent_tile_ttl_s if recent else self.config.archive_tile_ttl_s), recent

    def _tile_path(self, product_id: str, d: date, tms: str, z: int, row: int, col: int, fmt: str) -> Path | None:
        if self.config.cache_dir is None:
            return None
        ext = "jpg" if fmt == "image/jpeg" else "png"
        return self.config.cache_dir / "tiles" / product_id / d.isoformat() / tms / str(z) / str(row) / f"{col}.{ext}"

    def get_tile(self, product_id: str, date_str: str, z: int, row: int, col: int) -> TileResult:
        layer, matrices, _snap = self._require_layer(product_id)
        d = self.parse_date(date_str)
        if not layer.has_date(d):
            raise ImageryRequestError(
                f"No {product_id} imagery is advertised by GIBS for {d.isoformat()} "
                f"(available {layer.earliest_date} to {layer.latest_date}, with gaps).",
                code="date_unavailable",
            )
        matrix = next((m for m in matrices if m.level == z), None)
        if matrix is None:
            raise ImageryRequestError(f"Zoom level {z} not in tile matrix set {layer.tile_matrix_set}.", code="invalid_level")
        if not (0 <= row < matrix.matrix_height and 0 <= col < matrix.matrix_width):
            raise ImageryRequestError(f"Tile row/col ({row},{col}) outside matrix at level {z}.", code="invalid_tile")

        ttl, recent = self._tile_ttl(d)
        url = (
            layer.tile_template.replace("{Time}", d.isoformat())
            .replace("{TileMatrixSet}", layer.tile_matrix_set)
            .replace("{TileMatrix}", str(z))
            .replace("{TileRow}", str(row))
            .replace("{TileCol}", str(col))
        )
        validate_gibs_url(url)
        key = url
        now_mono = self._mono()

        with self._mem_lock:
            mem = self._memory_tiles.get(key)
        if mem is not None and (now_mono - mem[0]) < ttl:
            self.stats["tile_hits"] += 1
            r = mem[1]
            return TileResult(r.body, r.content_type, "hit", r.fetched_at, url, recent)

        path = self._tile_path(product_id, d, layer.tile_matrix_set, z, row, col, layer.format)
        cached: TileResult | None = None
        if path is not None and path.exists():
            try:
                age = time.time() - path.stat().st_mtime
                body = path.read_bytes()
                if _is_image(body, layer.format):
                    fetched_at = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
                    cached = TileResult(body, layer.format, "hit", fetched_at, url, recent)
                    if age < ttl:
                        self.stats["tile_hits"] += 1
                        self._remember(key, cached)
                        return cached
            except OSError:
                cached = None

        try:
            result = self._fetch_tile(url, layer.format, recent)
        except ImageryNotFoundError:
            raise
        except ImageryError:
            self.stats["tile_errors"] += 1
            if cached is not None:
                self.stats["tile_stale"] += 1
                cached.cache_state = "stale"
                return cached
            raise
        self.stats["tile_misses"] += 1
        self._remember(key, result)
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(path.suffix + ".tmp")
                tmp.write_bytes(result.body)
                tmp.replace(path)
                self._maybe_prune()
            except OSError as exc:
                logger.warning("Could not write GIBS tile cache: %s", type(exc).__name__)
        return result

    def _remember(self, key: str, result: TileResult) -> None:
        with self._mem_lock:
            if len(self._memory_tiles) >= self._mem_max:
                oldest = min(self._memory_tiles, key=lambda k: self._memory_tiles[k][0])
                self._memory_tiles.pop(oldest, None)
            self._memory_tiles[key] = (self._mono(), result)

    def _fetch_tile(self, url: str, fmt: str, recent: bool) -> TileResult:
        try:
            status, body, headers = self._http_get(url, self.config.timeout_s)
        except (TimeoutError, socket.timeout):
            raise ImageryTimeoutError(f"GIBS tile request timed out after {self.config.timeout_s}s.", code="tile_timeout") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise ImageryTimeoutError(f"GIBS tile request timed out after {self.config.timeout_s}s.", code="tile_timeout") from None
            raise ImageryUpstreamError(f"Cannot reach GIBS: {str(exc.reason)[:160]}", code="tile_unreachable") from None
        except OSError as exc:
            raise ImageryUpstreamError(f"Network error reaching GIBS: {type(exc).__name__}", code="tile_unreachable") from None
        if status == 404:
            self.stats["upstream_404"] += 1
            raise ImageryNotFoundError("GIBS has no tile for this product/date/location (HTTP 404).", code="tile_not_found")
        if status == 400:
            snippet = body[:400].decode("utf-8", "replace")
            m = re.search(r"<ExceptionText>(.*?)</ExceptionText>", snippet, re.S)
            raise ImageryUpstreamError(f"GIBS rejected tile request: {(m.group(1) if m else 'HTTP 400').strip()[:160]}", code="tile_rejected")
        if status != 200:
            raise ImageryUpstreamError(f"GIBS tile request failed (HTTP {status}).", code="tile_http_error")
        ctype = (headers.get("content-type") or "").split(";")[0].strip().lower()
        if ctype != fmt or not _is_image(body, fmt):
            raise ImageryUpstreamError(f"GIBS returned non-image content ({ctype or 'unknown'}) for a tile.", code="tile_invalid")
        return TileResult(body, fmt, "miss", self._now().isoformat(), url, recent)

    def _maybe_prune(self) -> None:
        """Bound disk cache size by deleting oldest tiles (cheap check, every ~200 writes)."""
        self._writes = getattr(self, "_writes", 0) + 1
        if self._writes % 200 or self.config.cache_dir is None:
            return
        root = self.config.cache_dir / "tiles"
        try:
            files = [(p.stat().st_mtime, p.stat().st_size, p) for p in root.rglob("*") if p.is_file()]
        except OSError:
            return
        total = sum(s for _, s, _ in files)
        limit = self.config.cache_max_mb * 1024 * 1024
        for _mt, size, p in sorted(files):
            if total <= limit:
                break
            try:
                p.unlink()
                total -= size
            except OSError:
                pass
