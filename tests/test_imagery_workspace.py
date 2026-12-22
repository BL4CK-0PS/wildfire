"""Unit tests for the satellite imagery workspace backend additions (no network).

Covers: the stdlib PNG alpha decoder used for HLS region coverage, measured region coverage for
acquisition products, the active connectivity probe, the imagery-owned monitoring region, and
independence of the imagery routes from the FIRMS satellite service. Capabilities/tiles are
controlled fixtures shaped like the real GIBS responses; live checks are in
tests/test_live_integration.py.
"""

from __future__ import annotations

import json
import socket
import struct
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from fireline.api import create_app
from fireline.persistence import RunStore
from fireline.satellite import SatelliteConfig, SatelliteService
from fireline.satellite.imagery import (
    CATALOG_BY_ID,
    DEFAULT_REGION,
    ImageryConfig,
    ImageryDisabledError,
    ImageryService,
    ImageryValidationError,
    png_alpha_coverage,
)
from tests.test_imagery import FakeHttp, _asgi, _layer, _tms

NOW = datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)
HLS = "HLS_S30_Nadir_BRDF_Adjusted_Reflectance"
VIIRS = "VIIRS_NOAA20_CorrectedReflectance_TrueColor"


# ----------------------------------------------------------------------
# PNG fixtures (encoder with every PNG filter type, to exercise the decoder)
# ----------------------------------------------------------------------
def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)


def encode_png(pixels: list[list[tuple[int, ...]]], color_type: int, *, plte: bytes = b"", trns: bytes | None = None) -> bytes:
    h, w = len(pixels), len(pixels[0])
    ch = len(pixels[0][0])
    raw = bytearray()
    prev = bytes(w * ch)
    for y, row in enumerate(pixels):
        line = bytes(v for px in row for v in px)
        ftype = y % 5  # cycle through None, Sub, Up, Average, Paeth
        out = bytearray()
        for i, v in enumerate(line):
            a = line[i - ch] if i >= ch else 0
            b = prev[i]
            c = prev[i - ch] if i >= ch else 0
            pred = [0, a, b, (a + b) >> 1, _paeth(a, b, c)][ftype]
            out.append((v - pred) & 0xFF)
        raw += bytes([ftype]) + out
        prev = line
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    body = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr)
    if plte:
        body += _chunk(b"PLTE", plte)
    if trns is not None:
        body += _chunk(b"tRNS", trns)
    return body + _chunk(b"IDAT", zlib.compress(bytes(raw))) + _chunk(b"IEND", b"")


def rgba_png(w: int, h: int, opaque: Any) -> bytes:
    """opaque(x, y) -> bool decides alpha; colour values vary so filters produce real work."""
    return encode_png([[((x * 7) & 255, (y * 5) & 255, (x + y) & 255, 255 if opaque(x, y) else 0)
                        for x in range(w)] for y in range(h)], 6)


def test_png_alpha_coverage_rgba_all_filters() -> None:
    body = rgba_png(40, 30, lambda x, y: x < 20)
    assert png_alpha_coverage(body, 0, 0, 39, 29) == (20 * 30, 40 * 30)
    assert png_alpha_coverage(body, 10, 5, 29, 14) == (10 * 10, 20 * 10)
    assert png_alpha_coverage(body, 25, 0, 39, 29) == (0, 15 * 30)
    # rectangle clipped to the image
    assert png_alpha_coverage(body, -5, -5, 4, 4) == (25, 25)


def test_png_alpha_coverage_palette_grey_alpha_and_opaque_types() -> None:
    plte = bytes([0, 0, 0, 200, 100, 50])
    pal = encode_png([[(1 if x % 2 else 0,) for x in range(10)] for _ in range(4)], 3, plte=plte, trns=bytes([0]))
    assert png_alpha_coverage(pal, 0, 0, 9, 3) == (20, 40)
    ga = encode_png([[(128, 255 if y == 0 else 0) for _ in range(6)] for y in range(3)], 4)
    assert png_alpha_coverage(ga, 0, 0, 5, 2) == (6, 18)
    rgb = encode_png([[(1, 2, 3) for _ in range(5)] for _ in range(5)], 2)
    assert png_alpha_coverage(rgb, 0, 0, 4, 4) == (25, 25)  # no alpha channel: all data


def test_png_alpha_coverage_rejects_non_png_and_unsupported() -> None:
    with pytest.raises(ValueError):
        png_alpha_coverage(b"\xff\xd8\xff" + b"\x00" * 50, 0, 0, 1, 1)
    sixteen = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 16, 6, 0, 0, 0)) + _chunk(b"IEND", b"")
    with pytest.raises(ValueError):
        png_alpha_coverage(sixteen, 0, 0, 1, 1)


# ----------------------------------------------------------------------
# Fixture capabilities including an HLS (31.25m, PNG) layer
# ----------------------------------------------------------------------
def _tms_3125() -> str:
    scale0 = 223632905.6114871
    rows = []
    for z in range(12):
        w = [2, 3, 5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560][z]
        rows.append(
            f"<TileMatrix><ows:Identifier>{z}</ows:Identifier><ScaleDenominator>{scale0 / 2**z}</ScaleDenominator>"
            f"<TopLeftCorner>-180 90</TopLeftCorner><TileWidth>512</TileWidth><TileHeight>512</TileHeight>"
            f"<MatrixWidth>{w}</MatrixWidth><MatrixHeight>{max(1, w // 2)}</MatrixHeight></TileMatrix>"
        )
    return f"<TileMatrixSet><ows:Identifier>31.25m</ows:Identifier>{''.join(rows)}</TileMatrixSet>"


def _hls_layer() -> str:
    return f"""
    <Layer>
      <ows:Title xml:lang="en">Reflectance (Nadir BRDF-Adjusted,  Sentinel-2 / MSI)</ows:Title>
      <ows:Identifier>{HLS}</ows:Identifier>
      <Dimension><ows:Identifier>Time</ows:Identifier><Default>2026-12-19</Default>
        <Value>2026-03-02/2026-12-19/P1D</Value></Dimension>
      <TileMatrixSetLink><TileMatrixSet>31.25m</TileMatrixSet></TileMatrixSetLink>
      <Format>image/png</Format>
      <ResourceURL template="https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/{HLS}/default/{{Time}}/{{TileMatrixSet}}/{{TileMatrix}}/{{TileRow}}/{{TileCol}}.png" format="image/png" resourceType="tile"/>
    </Layer>"""


def caps_with_hls() -> bytes:
    viirs = _layer(VIIRS, ["2022-01-14/2026-12-19/P1D"], "2026-12-19")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Capabilities xmlns="http://www.opengis.net/wmts/1.0" xmlns:ows="http://www.opengis.net/ows/1.1" version="1.0.0">'
        f"<Contents>{viirs}{_hls_layer()}{_tms()}{_tms_3125()}</Contents></Capabilities>"
    ).encode()


# Level 5 (0.017578125 deg/px, 9 deg tiles): the default region lies in tile row 8, col 28,
# whose top-left is (72 E, 18 N). Region pixels: x 253..281, y 366..389.
L5_TILE = "/2026-12-{d}/31.25m/5/8/28.png"
REGION_X = (int((76.45 - 72) / 0.017578125), int((76.95 - 72) / 0.017578125))


def _full_png() -> bytes:
    return rgba_png(512, 512, lambda x, y: True)


def _half_region_png() -> bytes:
    mid = (REGION_X[0] + REGION_X[1]) // 2
    return rgba_png(512, 512, lambda x, y: x <= mid)


def make_svc(tmp_path: Path, routes: dict[str, Any], clock: list[float] | None = None,
             head: Any = None, **cfg: Any) -> tuple[ImageryService, FakeHttp]:
    http = FakeHttp({"WMTSCapabilities.xml": (200, caps_with_hls(), {"content-type": "text/xml"}), **routes})
    clock = clock if clock is not None else [1000.0]
    svc = ImageryService(ImageryConfig(cache_dir=tmp_path, **cfg), http_get=http, http_head=head,
                         now_fn=lambda: NOW, monotonic_fn=lambda: clock[0])
    return svc, http


def png_resp(body: bytes) -> tuple[int, bytes, dict[str, str]]:
    return (200, body, {"content-type": "image/png"})


def test_hls_products_listed_with_documented_metadata(tmp_path: Path) -> None:
    svc, _ = make_svc(tmp_path, {})
    prods = {p["id"]: p for p in svc.list_products()["products"]}
    hls = prods[HLS]
    assert hls["available"] and hls["coverage"] == "acquisition" and hls["imagery_resolution"] == "30 m"
    assert hls["platform"] == "Sentinel-2" and hls["instrument_full"] == "Multi-Spectral Instrument (MSI)"
    assert hls["bands"] == ""  # band mapping not documented by NASA: never invented
    assert hls["finest_deg_per_px"] == pytest.approx(0.5625 / 2**11)
    assert prods[VIIRS]["coverage"] == "daily" and prods[VIIRS]["imagery_resolution"] == "250 m"
    assert not prods["HLS_L30_Nadir_BRDF_Adjusted_Reflectance"]["available"]  # absent from these caps
    assert all(p["attribution"].startswith("Imagery: NASA") for p in prods.values())


def test_region_coverage_measures_alpha_inside_region(tmp_path: Path) -> None:
    routes = {
        L5_TILE.format(d=19): png_resp(_full_png()),
        L5_TILE.format(d=18): png_resp(rgba_png(512, 512, lambda x, y: False)),
        L5_TILE.format(d=17): png_resp(_half_region_png()),
        L5_TILE.format(d=16): socket.timeout("t"),
        # 2026-12-15 falls through to FakeHttp's default upstream 404
    }
    svc, http = make_svc(tmp_path, routes)
    cov = svc.region_coverage(HLS, start="2026-12-15", end="2026-12-19")
    assert cov["level"] == 5 and cov["region"] == dict(zip(("west", "south", "east", "north"), DEFAULT_REGION))
    by = {r["date"]: r for r in cov["dates"]}
    assert [r["date"] for r in cov["dates"]] == ["2026-12-19", "2026-12-18", "2026-12-17", "2026-12-16", "2026-12-15"]
    assert by["2026-12-19"]["coverage_fraction"] == 1.0
    assert by["2026-12-18"]["coverage_fraction"] == 0.0
    assert 0.45 < by["2026-12-17"]["coverage_fraction"] < 0.55
    assert by["2026-12-16"]["status"] == "error" and by["2026-12-16"]["coverage_fraction"] is None
    assert by["2026-12-15"]["status"] == "ok" and by["2026-12-15"]["coverage_fraction"] == 0.0
    assert cov["dates_with_imagery"] == ["2026-12-19", "2026-12-17"] and cov["errors"] == 1
    assert "cloud is not detected" in cov["method"]
    # Only level-5 tiles for the region were requested (one tile per date)
    tile_calls = [c for c in http.calls if c.endswith(".png")]
    assert tile_calls and all("/31.25m/5/8/28.png" in c for c in tile_calls)


def test_region_coverage_caches_and_remeasures_recent_dates(tmp_path: Path) -> None:
    clock = [1000.0]
    svc, http = make_svc(tmp_path, {L5_TILE.format(d=19): png_resp(_full_png())}, clock=clock)
    svc.region_coverage(HLS, start="2026-12-19", end="2026-12-19")
    n = len(http.calls)
    again = svc.region_coverage(HLS, start="2026-12-19", end="2026-12-19")
    assert len(http.calls) == n and again["dates"][0]["cached"] is True
    clock[0] += 7 * 3600  # past the recent-coverage TTL and the recent tile TTL
    svc.region_coverage(HLS, start="2026-12-19", end="2026-12-19")
    assert len(http.calls) > n  # recent date re-measured from GIBS


def test_region_coverage_settled_dates_persist_to_disk(tmp_path: Path) -> None:
    svc, _ = make_svc(tmp_path, {"/2026-11-01/31.25m/5/8/28.png": png_resp(_full_png())})
    assert svc.region_coverage(HLS, start="2026-11-01", end="2026-11-01")["dates"][0]["coverage_fraction"] == 1.0
    svc2, http2 = make_svc(tmp_path, {})
    res = svc2.region_coverage(HLS, start="2026-11-01", end="2026-11-01")
    assert res["dates"][0]["cached"] is True and res["dates"][0]["coverage_fraction"] == 1.0
    assert not [c for c in http2.calls if c.endswith(".png")]


def test_region_coverage_validation(tmp_path: Path) -> None:
    svc, _ = make_svc(tmp_path, {})
    with pytest.raises(ImageryValidationError) as e:
        svc.region_coverage(VIIRS)
    assert e.value.code == "coverage_not_supported"
    with pytest.raises(ImageryValidationError):
        svc.region_coverage(HLS, start="2026-09-01", end="2026-12-19")  # > 62 days
    with pytest.raises(ImageryValidationError):
        svc.region_coverage(HLS, start="2026-12-19", end="2026-12-01")


# ----------------------------------------------------------------------
# Connectivity probe
# ----------------------------------------------------------------------
def test_connectivity_probe_reports_and_reuses(tmp_path: Path) -> None:
    clock = [1000.0]
    heads: list[str] = []

    def head(url: str, timeout: float) -> int:
        heads.append(url)
        return 200

    svc, http = make_svc(tmp_path, {}, clock=clock, head=head)
    r = svc.check_connectivity()
    assert r["reachable"] and r["http_status"] == 200 and r["method"] == "HEAD" and not r["reused"]
    assert heads == [svc.config.capabilities_url] and http.calls == []  # no body download
    assert svc.check_connectivity()["reused"] is True and len(heads) == 1
    svc.check_connectivity(force=True)
    assert len(heads) == 2
    clock[0] += 61
    svc.check_connectivity()
    assert len(heads) == 3
    assert svc.status()["connectivity"]["reachable"] is True


@pytest.mark.parametrize("behaviour, expect", [
    (socket.timeout("t"), "Timed out"),
    (OSError("boom"), "Network error"),
    (503, "HTTP 503"),
])
def test_connectivity_probe_failures_are_reported(tmp_path: Path, behaviour: Any, expect: str) -> None:
    def head(url: str, timeout: float) -> int:
        if isinstance(behaviour, BaseException):
            raise behaviour
        return behaviour

    svc, _ = make_svc(tmp_path, {}, head=head)
    r = svc.check_connectivity()
    assert r["reachable"] is False and expect in r["error"]


def test_connectivity_disabled(tmp_path: Path) -> None:
    svc, _ = make_svc(tmp_path, {}, enabled=False)
    with pytest.raises(ImageryDisabledError):
        svc.check_connectivity()


# ----------------------------------------------------------------------
# Region config + FIRMS independence
# ----------------------------------------------------------------------
def test_region_from_env_and_invalid_values(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("GIBS_REGION_WEST", "GIBS_REGION_SOUTH", "GIBS_REGION_EAST", "GIBS_REGION_NORTH"):
        monkeypatch.delenv(k, raising=False)
    assert ImageryConfig.from_env().region == DEFAULT_REGION
    monkeypatch.setenv("GIBS_REGION_WEST", "76.0")
    assert ImageryConfig.from_env().region[0] == 76.0
    monkeypatch.setenv("GIBS_REGION_WEST", "80.0")  # west > east: rejected, default used
    assert ImageryConfig.from_env().region == DEFAULT_REGION
    with pytest.raises(ValueError):
        ImageryConfig(region=(10.0, 0.0, 5.0, 1.0))


def test_metadata_uses_imagery_region_by_default(tmp_path: Path) -> None:
    svc, _ = make_svc(tmp_path, {})
    m = svc.metadata(VIIRS, "2026-12-19")
    assert m["region"]["west"] == 76.45
    assert m["tiles_for_bbox"] == {"level": 8, "col_min": 227, "col_max": 228, "row_min": 69, "row_max": 70, "tile_span_deg": 1.125}
    hls = svc.metadata(HLS, "2026-12-19")
    assert "transparent" in hls["observation_time_note"]


def test_imagery_routes_work_without_firms_service(tmp_path: Path) -> None:
    routes = {L5_TILE.format(d=19): png_resp(_full_png()),
              "/2026-12-19/250m/8/69/227.jpeg": (200, b"\xff\xd8\xff\xe0" + b"\x00" * 64, {"content-type": "image/jpeg"})}
    svc, _ = make_svc(tmp_path / "cache", routes, head=lambda u, t: 200)
    store = RunStore(tmp_path / "db.sqlite")
    sat = SatelliteService(store=store, config=SatelliteConfig(api_key=None, scheduler_enabled=False))
    app = create_app(store=store, satellite_service=sat, imagery_service=svc)
    app.state.satellite_service = None  # FIRMS subsystem unavailable: imagery must not care

    st, _, body = _asgi(app, "GET", f"/api/satellite/imagery/metadata?product={VIIRS}&date=2026-12-19")
    assert st == 200 and json.loads(body)["region"]["north"] == 11.55
    st, _, body = _asgi(app, "GET", "/api/satellite/imagery/connectivity")
    assert st == 200 and json.loads(body)["reachable"] is True
    st, _, body = _asgi(app, "GET", f"/api/satellite/imagery/products/{HLS}/coverage?start=2026-12-19&end=2026-12-19")
    assert st == 200 and json.loads(body)["dates"][0]["coverage_fraction"] == 1.0
    st, _, body = _asgi(app, "GET", f"/api/satellite/imagery/products/{VIIRS}/coverage")
    assert st == 422 and json.loads(body)["code"] == "coverage_not_supported"
    st, hdr, _ = _asgi(app, "GET", f"/api/satellite/imagery/tiles/{VIIRS}/2026-12-19/8/69/227")
    assert st == 200 and hdr["x-imagery-upstream"].startswith("https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/")
    st, _, body = _asgi(app, "GET", "/api/satellite/imagery/status")
    status = json.loads(body)
    assert st == 200 and status["cache"]["enabled"] is True and status["region"]["east"] == 76.95
    store.close()


def test_catalog_descriptions_present_for_every_product() -> None:
    for entry in CATALOG_BY_ID.values():
        assert entry.description and entry.instrument_full and entry.imagery_resolution


# ----------------------------------------------------------------------
# Thermal imagery: colormap-backed legend, measured coverage
# ----------------------------------------------------------------------
from fireline.satellite.imagery import (  # noqa: E402
    ImageryRequestError,
    ImageryUpstreamError,
    parse_colormap,
    parse_value_interval,
)

BT = "VIIRS_NOAA20_Brightness_Temp_BandI5_Day"
CMAP_URL = "https://gibs.earthdata.nasa.gov/colormaps/v1.3/VIIRS_Brightness_Temp_BandI5.xml"
# Shape of the real GIBS ColorMap v1.3 document (abridged to three classes).
CMAP_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<ColorMaps>
  <ColorMap title="No Data"><Entries>
    <ColorMapEntry rgb="0,0,0" transparent="true" sourceValue="[65527,65535]" nodata="true" ref="0"/>
  </Entries></ColorMap>
  <ColorMap title="Brightness Temperature" units="K"><Entries>
    <ColorMapEntry rgb="0,0,22" transparent="false" sourceValue="(8547,8718]" value="(180.0,180.6]" ref="1"/>
    <ColorMapEntry rgb="1,2,27" transparent="false" sourceValue="(8718,8889]" value="(180.6,181.2]" ref="2"/>
    <ColorMapEntry rgb="255,255,255" transparent="false" sourceValue="(53932,54131]" value="(339.3,340.0]" ref="255"/>
  </Entries></ColorMap>
</ColorMaps>"""


def _bt_layer() -> str:
    return f"""
    <Layer>
      <ows:Title xml:lang="en">Brightness Temperature (Band I5, Day, VIIRS, NOAA-20)</ows:Title>
      <ows:Identifier>{BT}</ows:Identifier>
      <ows:Metadata xlink:type="simple" xlink:role="http://earthdata.nasa.gov/gibs/metadata-type/colormap/1.0" xlink:href="https://gibs.earthdata.nasa.gov/colormaps/v1.0/VIIRS_Brightness_Temp_BandI5.xml" xmlns:xlink="http://www.w3.org/1999/xlink"/>
      <ows:Metadata xlink:type="simple" xlink:role="http://earthdata.nasa.gov/gibs/metadata-type/colormap/1.3" xlink:href="{CMAP_URL}" xmlns:xlink="http://www.w3.org/1999/xlink"/>
      <Dimension><ows:Identifier>Time</ows:Identifier><Default>2026-12-19</Default>
        <Value>2022-01-14/2026-12-19/P1D</Value></Dimension>
      <TileMatrixSetLink><TileMatrixSet>250m</TileMatrixSet></TileMatrixSetLink>
      <Format>image/png</Format>
      <ResourceURL template="https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/{BT}/default/{{Time}}/{{TileMatrixSet}}/{{TileMatrix}}/{{TileRow}}/{{TileCol}}.png" format="image/png" resourceType="tile"/>
    </Layer>"""


def caps_with_thermal() -> bytes:
    viirs = _layer(VIIRS, ["2022-01-14/2026-12-19/P1D"], "2026-12-19")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Capabilities xmlns="http://www.opengis.net/wmts/1.0" xmlns:ows="http://www.opengis.net/ows/1.1" version="1.0.0">'
        f"<Contents>{viirs}{_bt_layer()}{_tms()}</Contents></Capabilities>"
    ).encode()


def make_thermal_svc(tmp_path: Path, routes: dict[str, Any], clock: list[float] | None = None) -> tuple[ImageryService, FakeHttp]:
    http = FakeHttp({"WMTSCapabilities.xml": (200, caps_with_thermal(), {"content-type": "text/xml"}), **routes})
    clock = clock if clock is not None else [1000.0]
    return ImageryService(ImageryConfig(cache_dir=tmp_path), http_get=http, now_fn=lambda: NOW,
                          monotonic_fn=lambda: clock[0]), http


def test_parse_value_interval_forms() -> None:
    assert parse_value_interval("(180.0,180.6]") == (180.0, 180.6, False, True)
    assert parse_value_interval("[0.02,200.00)") == (0.02, 200.0, True, False)
    assert parse_value_interval("[350,INF)") == (350.0, None, True, False)
    assert parse_value_interval("305.5") == (305.5, 305.5, True, True)


def test_parse_colormap_separates_nodata_and_values() -> None:
    cm = parse_colormap(CMAP_XML, source_url=CMAP_URL)
    assert cm["units"] == "K" and cm["title"] == "Brightness Temperature"
    assert [e["rgb"] for e in cm["entries"]] == [[0, 0, 22], [1, 2, 27], [255, 255, 255]]
    assert cm["entries"][0]["min"] == 180.0 and cm["entries"][-1]["max"] == 340.0
    assert cm["nodata"] == [{"rgb": [0, 0, 0], "transparent": True}]
    with pytest.raises(ImageryUpstreamError):
        parse_colormap(b"<ColorMaps><ColorMap/></ColorMaps>", source_url=CMAP_URL)
    with pytest.raises(ImageryUpstreamError):
        parse_colormap(b"<not-xml", source_url=CMAP_URL)


def test_thermal_product_uses_v13_colormap_from_capabilities(tmp_path: Path) -> None:
    svc, _ = make_thermal_svc(tmp_path, {})
    prods = {p["id"]: p for p in svc.list_products()["products"]}
    bt = prods[BT]
    assert bt["available"] and bt["has_legend"] and bt["composite"] == "thermal"
    assert bt["measurement"] == "brightness_temperature" and bt["coverage"] == "masked" and bt["format"] == "image/png"
    assert bt["latency"] == ""  # not stated by NASA: shown as "Not available", never invented
    assert prods[VIIRS]["has_legend"] is False
    snap, _ = svc.get_capabilities()
    assert snap.layers[BT].colormap_url == CMAP_URL  # 1.3 preferred over 1.0


def test_legend_fetch_cache_and_stale_fallback(tmp_path: Path) -> None:
    clock = [1000.0]
    calls = {"n": 0}

    def cmap() -> tuple[int, bytes, dict[str, str]]:
        calls["n"] += 1
        return (200, CMAP_XML, {"content-type": "text/xml"})

    svc, _ = make_thermal_svc(tmp_path, {"colormaps/v1.3": cmap}, clock=clock)
    lg = svc.get_legend(BT)
    assert lg["product"] == BT and lg["stale"] is False and len(lg["entries"]) == 3 and lg["source_url"] == CMAP_URL
    svc.get_legend(BT)
    assert calls["n"] == 1  # memory cache
    # New process, upstream down: the disk copy (within TTL) is used without a fetch.
    svc2, _ = make_thermal_svc(tmp_path, {"colormaps/v1.3": socket.timeout("t")})
    assert svc2.get_legend(BT)["stale"] is False
    # Past the TTL with upstream down: served, explicitly flagged stale.
    clock[0] += 8 * 86400
    svc._http_get.routes["colormaps/v1.3"] = socket.timeout("t")  # type: ignore[attr-defined]
    assert svc.get_legend(BT)["stale"] is True
    with pytest.raises(ImageryRequestError) as e:
        svc.get_legend(VIIRS)
    assert e.value.code == "no_legend"


def test_legend_unavailable_without_any_copy(tmp_path: Path) -> None:
    svc, _ = make_thermal_svc(tmp_path, {"colormaps/v1.3": (503, b"", {})})
    with pytest.raises(ImageryUpstreamError):
        svc.get_legend(BT)


def test_thermal_coverage_measured_and_legend_route(tmp_path: Path) -> None:
    # Level 5 of the 250m set is the coarsest giving the region >= 24 px: same tile as HLS.
    routes = {"/2026-12-19/250m/5/8/28.png": png_resp(_half_region_png()),
              "colormaps/v1.3": (200, CMAP_XML, {"content-type": "text/xml"})}
    svc, _ = make_thermal_svc(tmp_path / "cache", routes)
    cov = svc.region_coverage(BT, start="2026-12-19", end="2026-12-19")
    assert 0.45 < cov["dates"][0]["coverage_fraction"] < 0.55
    store = RunStore(tmp_path / "db.sqlite")
    app = create_app(store=store, imagery_service=svc,
                     satellite_service=SatelliteService(store=store, config=SatelliteConfig(api_key=None, scheduler_enabled=False)))
    st, _, body = _asgi(app, "GET", f"/api/satellite/imagery/products/{BT}/legend")
    assert st == 200 and json.loads(body)["units"] == "K"
    st, _, body = _asgi(app, "GET", f"/api/satellite/imagery/products/{VIIRS}/legend")
    assert st == 404 and json.loads(body)["code"] == "no_legend"
    st, _, body = _asgi(app, "GET", f"/api/satellite/imagery/metadata?product={BT}&date=2026-12-19")
    assert st == 200 and "kelvin" in json.loads(body)["observation_time_note"]
    store.close()
