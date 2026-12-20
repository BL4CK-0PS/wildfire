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
from dataclasses import dataclass, field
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


CATALOG: tuple[CatalogEntry, ...] = (
    CatalogEntry("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "NOAA-20 VIIRS True Color", "NOAA-20", "VIIRS",
                 "true_color", "I1 / M4 / M3", _VIIRS_TC, "Natural-colour context: clouds, smoke, terrain."),
    CatalogEntry("VIIRS_NOAA21_CorrectedReflectance_TrueColor", "NOAA-21 VIIRS True Color", "NOAA-21", "VIIRS",
                 "true_color", "I1 / M4 / M3", _VIIRS_TC, "Natural-colour context: clouds, smoke, terrain."),
    CatalogEntry("VIIRS_SNPP_CorrectedReflectance_TrueColor", "Suomi NPP VIIRS True Color", "Suomi NPP", "VIIRS",
                 "true_color", "I1 / M4 / M3", _VIIRS_TC, "Natural-colour context: clouds, smoke, terrain."),
    CatalogEntry("MODIS_Aqua_CorrectedReflectance_TrueColor", "Aqua MODIS True Color", "Aqua", "MODIS",
                 "true_color", "1 / 4 / 3", _MODIS_TC, "Natural-colour context: clouds, smoke, terrain."),
    CatalogEntry("MODIS_Terra_CorrectedReflectance_TrueColor", "Terra MODIS True Color", "Terra", "MODIS",
                 "true_color", "1 / 4 / 3", _MODIS_TC, "Natural-colour context: clouds, smoke, terrain."),
    CatalogEntry("VIIRS_NOAA20_CorrectedReflectance_BandsM11-I2-I1", "NOAA-20 VIIRS M11-I2-I1", "NOAA-20", "VIIRS",
                 "false_color", "M11 / I2 / I1", _VIIRS_M11, "False colour: burn scars appear red/brown."),
    CatalogEntry("VIIRS_NOAA21_CorrectedReflectance_BandsM11-I2-I1", "NOAA-21 VIIRS M11-I2-I1", "NOAA-21", "VIIRS",
                 "false_color", "M11 / I2 / I1", _VIIRS_M11, "False colour: burn scars appear red/brown."),
    CatalogEntry("MODIS_Aqua_CorrectedReflectance_Bands721", "Aqua MODIS Bands 7-2-1", "Aqua", "MODIS",
                 "false_color", "7 / 2 / 1", _MODIS_721, "False colour: burn scars appear red/brown."),
    CatalogEntry("MODIS_Terra_CorrectedReflectance_Bands721", "Terra MODIS Bands 7-2-1", "Terra", "MODIS",
                 "false_color", "7 / 2 / 1", _MODIS_721, "False colour: burn scars appear red/brown."),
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

    def __post_init__(self) -> None:
        validate_gibs_url(self.capabilities_url)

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
        )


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
    return LayerCapabilities(
        layer_id=ident,
        title=elem.findtext("ows:Title", namespaces=_NS) or ident,
        tile_matrix_set=tms,
        format=fmt,
        tile_template=template,
        default_date=default_date,
        date_ranges=ranges,
    )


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


def _is_image(body: bytes, fmt: str) -> bool:
    if fmt == "image/jpeg":
        return body[:3] == b"\xff\xd8\xff"
    if fmt == "image/png":
        return body[:8] == b"\x89PNG\r\n\x1a\n"
    return False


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
        now_fn: Callable[[], datetime] | None = None,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or ImageryConfig.from_env()
        self._http_get = http_get or _default_http_get
        self._now = now_fn or (lambda: datetime.now(timezone.utc))
        self._mono = monotonic_fn
        self._caps = _CapsState()
        self._caps_lock = threading.Lock()
        self._memory_tiles: dict[str, tuple[float, TileResult]] = {}
        self._mem_lock = threading.Lock()
        self._mem_max = 256
        self.stats = {"tile_hits": 0, "tile_misses": 0, "tile_stale": 0, "tile_errors": 0, "upstream_404": 0}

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
            "temporal_resolution": "daily (UTC data day composite of NRT granules)",
            "source": "NASA GIBS WMTS (EPSG:4326, best)",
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
            "tile_stats": dict(self.stats),
        }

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
        if bbox is not None:
            out["tiles_for_bbox"] = self.tiles_for_bbox(matrices[-1], bbox)
        return out

    @staticmethod
    def tiles_for_bbox(m: TileMatrix, bbox: dict[str, float]) -> dict[str, Any]:
        span = m.tile_span_deg
        c0 = int((bbox["west"] - m.top_left_lon) // span)
        c1 = int((bbox["east"] - m.top_left_lon) // span)
        r0 = int((m.top_left_lat - bbox["north"]) // span)
        r1 = int((m.top_left_lat - bbox["south"]) // span)
        return {"level": m.level, "col_min": c0, "col_max": c1, "row_min": r0, "row_max": r1, "tile_span_deg": span}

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
