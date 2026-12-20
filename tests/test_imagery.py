"""Unit tests for the NASA GIBS imagery subsystem (controlled fixtures, no network).

The capabilities fixture mirrors the structure of the real GIBS EPSG:4326 WMTSCapabilities.xml
(layer/TileMatrixSet elements as observed in the live document); it is test input only and is
never presented as live evidence. Live checks are in tests/test_live_integration.py.
"""

from __future__ import annotations

import asyncio
import json
import socket
import urllib.error
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from fireline.api import create_app
from fireline.persistence import RunStore
from fireline.satellite import SatelliteConfig, SatelliteService
from fireline.satellite.imagery import (
    CATALOG,
    DateRange,
    ImageryConfig,
    ImageryNotFoundError,
    ImageryRequestError,
    ImageryService,
    ImageryTimeoutError,
    ImageryUnavailableError,
    ImageryUpstreamError,
    ImageryValidationError,
    parse_capabilities,
    parse_time_values,
    validate_gibs_url,
)

GIBS = "https://gibs.earthdata.nasa.gov/wmts/epsg4326/best"
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 200
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 200
NOW = datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)


def _layer(ident: str, values: list[str], default: str, host: str = "gibs.earthdata.nasa.gov") -> str:
    vals = "".join(f"<Value>{v}</Value>" for v in values)
    return f"""
    <Layer>
      <ows:Title xml:lang="en">{ident} title</ows:Title>
      <ows:Identifier>{ident}</ows:Identifier>
      <Dimension><ows:Identifier>Time</ows:Identifier><ows:UOM>ISO8601</ows:UOM>
        <Default>{default}</Default><Current>false</Current>{vals}</Dimension>
      <TileMatrixSetLink><TileMatrixSet>250m</TileMatrixSet></TileMatrixSetLink>
      <Format>image/jpeg</Format>
      <ResourceURL template="https://{host}/wmts/epsg4326/best/{ident}/default/{{Time}}/{{TileMatrixSet}}/{{TileMatrix}}/{{TileRow}}/{{TileCol}}.jpeg" format="image/jpeg" resourceType="tile"/>
      <ResourceURL template="https://{host}/wmts/epsg4326/best/{ident}/default/{{TileMatrixSet}}/{{TileMatrix}}/{{TileRow}}/{{TileCol}}.jpeg" format="image/jpeg" resourceType="tile"/>
    </Layer>"""


def _tms() -> str:
    rows = []
    scale0 = 223632905.6114871
    widths = [2, 3, 5, 10, 20, 40, 80, 160, 320]
    for z, w in enumerate(widths):
        rows.append(
            f"<TileMatrix><ows:Identifier>{z}</ows:Identifier><ScaleDenominator>{scale0 / 2**z}</ScaleDenominator>"
            f"<TopLeftCorner>-180 90</TopLeftCorner><TileWidth>512</TileWidth><TileHeight>512</TileHeight>"
            f"<MatrixWidth>{w}</MatrixWidth><MatrixHeight>{max(1, w // 2)}</MatrixHeight></TileMatrix>"
        )
    return f"<TileMatrixSet><ows:Identifier>250m</ows:Identifier><ows:SupportedCRS>urn:ogc:def:crs:OGC:1.3:CRS84</ows:SupportedCRS>{''.join(rows)}</TileMatrixSet>"


def caps_xml(extra_layers: str = "", omit: tuple[str, ...] = ()) -> bytes:
    layers = [
        _layer("VIIRS_NOAA20_CorrectedReflectance_TrueColor",
               ["2018-01-05/2018-02-21/P1D", "2022-01-14/2026-12-19/P1D"], "2026-12-19"),
        _layer("MODIS_Terra_CorrectedReflectance_TrueColor", ["2022-10-23/2026-12-02/P1D"], "2026-12-02"),
        _layer("VIIRS_NOAA20_CorrectedReflectance_TrueColor_Granule",
               ["2026-09-20T19:24:00Z/2026-12-19T19:24:00Z/PT6M"], "2026-12-19T19:24:00Z"),
    ]
    layers = [l for l in layers if not any(f"<ows:Identifier>{o}</ows:Identifier>" in l for o in omit)]
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Capabilities xmlns="http://www.opengis.net/wmts/1.0" xmlns:ows="http://www.opengis.net/ows/1.1" version="1.0.0">'
        f"<Contents>{''.join(layers)}{extra_layers}{_tms()}</Contents></Capabilities>"
    ).encode()


class FakeHttp:
    """Scripted HTTP: maps URL substrings to responses or exceptions and records calls."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.calls: list[str] = []

    def __call__(self, url: str, timeout: float) -> tuple[int, bytes, dict[str, str]]:
        self.calls.append(url)
        for key, resp in self.routes.items():
            if key in url:
                if isinstance(resp, BaseException):
                    raise resp
                if callable(resp):
                    resp = resp()
                return resp
        return (404, b"Not Found", {"content-type": "text/html"})


def make_service(tmp_path: Path | None, routes: dict[str, Any], clock: list[float] | None = None) -> tuple[ImageryService, FakeHttp]:
    http = FakeHttp({"WMTSCapabilities.xml": (200, caps_xml(), {"content-type": "text/xml"}), **routes})
    clock = clock if clock is not None else [1000.0]
    svc = ImageryService(
        ImageryConfig(cache_dir=tmp_path),
        http_get=http,
        now_fn=lambda: NOW,
        monotonic_fn=lambda: clock[0],
    )
    return svc, http


# ----------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------
def test_parse_time_values_handles_gaps_singles_and_skips_subdaily() -> None:
    ranges = parse_time_values(["2026-01-01/2026-01-10/P1D", "2026-01-15", "2026-01-20T00:00:00Z/2026-01-21T00:00:00Z/PT6M", "garbage"])
    assert [(r.start.isoformat(), r.end.isoformat()) for r in ranges] == [("2026-01-01", "2026-01-10"), ("2026-01-15", "2026-01-15")]
    r = DateRange(date(2026, 1, 1), date(2026, 1, 31), 7)
    assert r.contains(date(2026, 1, 8)) and not r.contains(date(2026, 1, 9))


def test_parse_capabilities_keeps_only_wanted_daily_layers_and_tile_matrices() -> None:
    snap = parse_capabilities(
        caps_xml(),
        {c.layer_id for c in CATALOG} | {"VIIRS_NOAA20_CorrectedReflectance_TrueColor_Granule"},
        source_url="x",
        fetched_at="t",
    )
    assert "VIIRS_NOAA20_CorrectedReflectance_TrueColor" in snap.layers
    assert "VIIRS_NOAA20_CorrectedReflectance_TrueColor_Granule" not in snap.layers  # PT6M, not daily
    layer = snap.layers["VIIRS_NOAA20_CorrectedReflectance_TrueColor"]
    assert "{Time}" in layer.tile_template and layer.format == "image/jpeg"
    assert layer.has_date(date(2026, 12, 19)) and not layer.has_date(date(2022, 1, 13))  # documented gap
    matrices = snap.tile_matrix_sets["250m"]
    assert matrices[-1].level == 8
    # Pixel size derived from ScaleDenominator matches GIBS' published 0.002197265625 deg/px at level 8.
    assert matrices[-1].deg_per_px == pytest.approx(0.002197265625, rel=1e-9)
    assert matrices[-1].tile_span_deg == pytest.approx(1.125, rel=1e-9)


def test_layer_with_template_on_foreign_host_is_ignored() -> None:
    xml = caps_xml(omit=("VIIRS_NOAA20_CorrectedReflectance_TrueColor",), extra_layers=_layer(
        "VIIRS_NOAA20_CorrectedReflectance_TrueColor", ["2026-12-01/2026-12-19/P1D"], "2026-12-19", host="evil.example.com"))
    snap = parse_capabilities(xml, {c.layer_id for c in CATALOG}, source_url="x", fetched_at="t")
    assert "VIIRS_NOAA20_CorrectedReflectance_TrueColor" not in snap.layers


def test_malformed_capabilities_raise_upstream_error() -> None:
    with pytest.raises(ImageryUpstreamError):
        parse_capabilities(b"<Capabilities><oops", set(), source_url="x", fetched_at="t")


def test_validate_gibs_url_only_allows_official_https_host() -> None:
    validate_gibs_url(f"{GIBS}/1.0.0/WMTSCapabilities.xml")
    for bad in ("http://gibs.earthdata.nasa.gov/x", "https://gibs.earthdata.nasa.gov.evil.com/x", "file:///etc/passwd"):
        with pytest.raises(ValueError):
            validate_gibs_url(bad)
    with pytest.raises(ValueError):
        ImageryConfig(capabilities_url="https://example.com/caps.xml")


# ----------------------------------------------------------------------
# Catalog / dates
# ----------------------------------------------------------------------
def test_products_reflect_live_capabilities_and_mark_missing_unavailable(tmp_path: Path) -> None:
    svc, _ = make_service(tmp_path, {})
    out = svc.list_products()
    by_id = {p["id"]: p for p in out["products"]}
    assert out["default_product"] == "VIIRS_NOAA20_CorrectedReflectance_TrueColor"
    noaa20 = by_id["VIIRS_NOAA20_CorrectedReflectance_TrueColor"]
    assert noaa20["available"] and noaa20["latest_date"] == "2026-12-19" and noaa20["latest_date_age_days"] == 1
    assert noaa20["max_level"] == 8
    assert by_id["MODIS_Terra_CorrectedReflectance_TrueColor"]["latest_date"] == "2026-12-02"
    missing = by_id["VIIRS_NOAA21_CorrectedReflectance_TrueColor"]
    assert missing["available"] is False and "Not listed" in missing["unavailable_reason"]
    assert out["capabilities"]["stale"] is False


def test_list_dates_respects_gaps_and_validates_input(tmp_path: Path) -> None:
    svc, _ = make_service(tmp_path, {})
    d = svc.list_dates("VIIRS_NOAA20_CorrectedReflectance_TrueColor", start="2022-01-10", end="2022-01-16")
    assert d["dates"] == ["2022-01-16", "2022-01-15", "2022-01-14"]  # nothing advertised 2022-01-10..13
    with pytest.raises(ImageryValidationError):
        svc.list_dates("VIIRS_NOAA20_CorrectedReflectance_TrueColor", start="2026-13-01")
    with pytest.raises(ImageryValidationError):
        svc.list_dates("VIIRS_NOAA20_CorrectedReflectance_TrueColor", start="2020-01-01", end="2026-01-01")
    with pytest.raises(ImageryRequestError):
        svc.list_dates("NOT_A_LAYER")


def test_metadata_reports_bbox_tiles_and_age(tmp_path: Path) -> None:
    svc, _ = make_service(tmp_path, {})
    m = svc.metadata("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "2026-12-19",
                     bbox={"west": 76.45, "south": 11.15, "east": 76.95, "north": 11.55})
    # Same tiles independently verified against live GIBS during integration.
    assert m["tiles_for_bbox"] == {"level": 8, "col_min": 227, "col_max": 228, "row_min": 69, "row_max": 70, "tile_span_deg": 1.125}
    assert m["available"] and m["is_latest_available"] and m["age_days"] == 1


# ----------------------------------------------------------------------
# Tiles
# ----------------------------------------------------------------------
TILE = "VIIRS_NOAA20_CorrectedReflectance_TrueColor/default/2026-12-19/250m/8/69/227.jpeg"


def test_tile_fetch_uses_capabilities_template_and_caches(tmp_path: Path) -> None:
    svc, http = make_service(tmp_path, {TILE: (200, JPEG, {"content-type": "image/jpeg"})})
    t1 = svc.get_tile("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "2026-12-19", 8, 69, 227)
    assert t1.cache_state == "miss" and t1.body == JPEG
    assert t1.upstream_url == f"{GIBS}/{TILE}"
    t2 = svc.get_tile("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "2026-12-19", 8, 69, 227)
    assert t2.cache_state == "hit"
    assert sum(1 for c in http.calls if TILE in c) == 1
    assert (tmp_path / "tiles" / "VIIRS_NOAA20_CorrectedReflectance_TrueColor" / "2026-12-19").exists()


def test_tile_requests_rejected_locally_without_upstream_call(tmp_path: Path) -> None:
    svc, http = make_service(tmp_path, {})
    svc.get_capabilities()
    before = len(http.calls)
    cases = [
        ("MODIS_Terra_CorrectedReflectance_TrueColor", "2026-12-10", 8, 69, 227, "date_unavailable"),
        ("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "2022-01-13", 8, 69, 227, "date_unavailable"),
        ("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "2026-12-19", 9, 69, 227, "invalid_level"),
        ("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "2026-12-19", 8, 160, 0, "invalid_tile"),
        ("../../etc/passwd", "2026-12-19", 8, 69, 227, "unknown_product"),
        ("VIIRS_NOAA21_CorrectedReflectance_TrueColor", "2026-12-19", 8, 69, 227, "product_unavailable"),
    ]
    for pid, d, z, r, c, code in cases:
        with pytest.raises(ImageryRequestError) as exc:
            svc.get_tile(pid, d, z, r, c)
        assert exc.value.code == code
    with pytest.raises(ImageryValidationError):
        svc.get_tile("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "2026/12/19", 8, 69, 227)
    assert len(http.calls) == before


@pytest.mark.parametrize(
    "response,exc_type,code",
    [
        ((404, b"Not Found", {"content-type": "text/html"}), ImageryNotFoundError, "tile_not_found"),
        ((400, b"<ExceptionReport><Exception><ExceptionText>LAYER does not exist</ExceptionText></Exception></ExceptionReport>",
          {"content-type": "text/xml"}), ImageryUpstreamError, "tile_rejected"),
        ((503, b"", {}), ImageryUpstreamError, "tile_http_error"),
        ((200, b"<html>maintenance</html>", {"content-type": "text/html"}), ImageryUpstreamError, "tile_invalid"),
        ((200, PNG, {"content-type": "image/jpeg"}), ImageryUpstreamError, "tile_invalid"),  # bytes don't match format
        (socket.timeout("timed out"), ImageryTimeoutError, "tile_timeout"),
        (urllib.error.URLError(ConnectionRefusedError("refused")), ImageryUpstreamError, "tile_unreachable"),
    ],
)
def test_tile_upstream_failures_are_classified(tmp_path: Path, response: Any, exc_type: type, code: str) -> None:
    svc, _ = make_service(tmp_path, {TILE: response})
    with pytest.raises(exc_type) as exc:
        svc.get_tile("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "2026-12-19", 8, 69, 227)
    assert exc.value.code == code


def test_recent_tile_expires_and_failed_refetch_is_served_flagged_stale(tmp_path: Path) -> None:
    clock = [1000.0]
    state = {"fail": False}

    def tile_resp() -> Any:
        if state["fail"]:
            raise socket.timeout("timed out")
        return (200, JPEG, {"content-type": "image/jpeg"})

    svc, http = make_service(tmp_path, {TILE: tile_resp}, clock)
    assert svc.get_tile("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "2026-12-19", 8, 69, 227).cache_state == "miss"
    # 2026-12-19 is within the "still filling" window -> short TTL. Age the disk + memory cache.
    clock[0] += svc.config.recent_tile_ttl_s + 1
    for p in tmp_path.rglob("*.jpg"):
        import os
        st = p.stat()
        os.utime(p, (st.st_atime - svc.config.recent_tile_ttl_s - 5, st.st_mtime - svc.config.recent_tile_ttl_s - 5))
    state["fail"] = True
    t = svc.get_tile("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "2026-12-19", 8, 69, 227)
    assert t.cache_state == "stale"  # never presented as a fresh fetch
    assert sum(1 for c in http.calls if TILE in c) == 2


def test_different_dates_never_share_cache(tmp_path: Path) -> None:
    other = TILE.replace("2026-12-19", "2026-12-18")
    svc, http = make_service(tmp_path, {TILE: (200, JPEG, {"content-type": "image/jpeg"}),
                                        other: (200, JPEG + b"x", {"content-type": "image/jpeg"})})
    a = svc.get_tile("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "2026-12-19", 8, 69, 227)
    b = svc.get_tile("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "2026-12-18", 8, 69, 227)
    assert a.body != b.body and b.cache_state == "miss"


# ----------------------------------------------------------------------
# Capabilities failure handling
# ----------------------------------------------------------------------
def test_capabilities_failure_without_cache_is_unavailable(tmp_path: Path) -> None:
    svc, _ = make_service(tmp_path, {"WMTSCapabilities.xml": socket.timeout("timed out")})
    with pytest.raises(ImageryUnavailableError):
        svc.list_products()


def test_capabilities_failure_falls_back_to_disk_copy_flagged_stale(tmp_path: Path) -> None:
    good, _ = make_service(tmp_path, {})
    good.list_products()  # writes disk copy
    bad, _ = make_service(tmp_path, {"WMTSCapabilities.xml": (503, b"", {})})
    out = bad.list_products()
    assert out["capabilities"]["stale"] is True
    assert "503" in out["capabilities"]["last_error"]
    assert out["default_product"] == "VIIRS_NOAA20_CorrectedReflectance_TrueColor"


def test_capabilities_non_wmts_document_rejected(tmp_path: Path) -> None:
    svc, _ = make_service(tmp_path, {"WMTSCapabilities.xml": (200, b"<html>login</html>", {"content-type": "text/html"})})
    with pytest.raises(ImageryUnavailableError):
        svc.list_products()


def test_disabled_imagery(tmp_path: Path) -> None:
    svc = ImageryService(ImageryConfig(enabled=False, cache_dir=tmp_path), http_get=FakeHttp({}))
    with pytest.raises(Exception) as exc:
        svc.list_products()
    assert getattr(exc.value, "http_status", None) == 503


# ----------------------------------------------------------------------
# API routes
# ----------------------------------------------------------------------
def _asgi(app: Any, method: str, url: str) -> tuple[int, dict[str, str], bytes]:
    async def run() -> tuple[int, dict[str, str], bytes]:
        parts = urlsplit(url)
        status, headers, chunks = 500, {}, []

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg: dict[str, Any]) -> None:
            nonlocal status, headers
            if msg["type"] == "http.response.start":
                status = msg["status"]
                headers = {k.decode().lower(): v.decode() for k, v in msg.get("headers", [])}
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))

        await app({"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
                   "scheme": "http", "path": parts.path, "raw_path": parts.path.encode(),
                   "query_string": parts.query.encode(), "headers": [], "client": ("127.0.0.1", 1),
                   "server": ("testserver", 80)}, receive, send)
        return status, headers, b"".join(chunks)

    return asyncio.run(run())


def test_imagery_api_routes(tmp_path: Path) -> None:
    svc, _ = make_service(tmp_path / "cache", {TILE: (200, JPEG, {"content-type": "image/jpeg"})})
    store = RunStore(tmp_path / "db.sqlite")
    sat = SatelliteService(store=store, config=SatelliteConfig(api_key=None, scheduler_enabled=False))
    app = create_app(store=store, satellite_service=sat, imagery_service=svc)

    st, _, body = _asgi(app, "GET", "/api/satellite/imagery/products")
    assert st == 200 and json.loads(body)["default_product"] == "VIIRS_NOAA20_CorrectedReflectance_TrueColor"

    st, _, body = _asgi(app, "GET", "/api/satellite/imagery/products/VIIRS_NOAA20_CorrectedReflectance_TrueColor/dates?start=2026-12-17&end=2026-12-19")
    assert st == 200 and json.loads(body)["dates"] == ["2026-12-19", "2026-12-18", "2026-12-17"]

    st, _, body = _asgi(app, "GET", "/api/satellite/imagery/metadata?product=VIIRS_NOAA20_CorrectedReflectance_TrueColor&date=2026-12-19")
    assert st == 200 and json.loads(body)["tiles_for_bbox"]["col_min"] == 227

    st, hdr, body = _asgi(app, "GET", "/api/satellite/imagery/tiles/VIIRS_NOAA20_CorrectedReflectance_TrueColor/2026-12-19/8/69/227")
    assert st == 200 and body == JPEG and hdr["content-type"] == "image/jpeg"
    assert hdr["x-imagery-cache"] == "miss" and hdr["x-imagery-date"] == "2026-12-19"
    assert hdr["cache-control"] == "public, max-age=300"  # recent date: short browser cache

    st, _, body = _asgi(app, "GET", "/api/satellite/imagery/tiles/MODIS_Terra_CorrectedReflectance_TrueColor/2026-12-10/8/69/227")
    assert st == 404 and json.loads(body)["code"] == "date_unavailable"
    st, _, body = _asgi(app, "GET", "/api/satellite/imagery/tiles/VIIRS_NOAA20_CorrectedReflectance_TrueColor/2026-02-30/8/69/227")
    assert st == 422
    st, _, body = _asgi(app, "GET", "/api/satellite/imagery/tiles/VIIRS_NOAA20_CorrectedReflectance_TrueColor/2026-12-19/8/69/228")
    assert st == 404 and json.loads(body)["code"] == "tile_not_found"  # upstream 404 passed through honestly

    st, _, body = _asgi(app, "GET", "/api/satellite/imagery/status")
    assert st == 200 and json.loads(body)["tile_stats"]["upstream_404"] == 1
    store.close()


def test_imagery_api_reports_unavailable_capabilities(tmp_path: Path) -> None:
    svc, _ = make_service(tmp_path / "cache", {"WMTSCapabilities.xml": socket.timeout("t")})
    store = RunStore(tmp_path / "db.sqlite")
    app = create_app(store=store, imagery_service=svc,
                     satellite_service=SatelliteService(store=store, config=SatelliteConfig(api_key=None)))
    st, _, body = _asgi(app, "GET", "/api/satellite/imagery/products")
    assert st == 503 and "unavailable" in json.loads(body)["detail"].lower()
    store.close()
