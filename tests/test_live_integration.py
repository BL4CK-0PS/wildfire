"""LIVE integration tests against the real NASA GIBS and NASA FIRMS services.

Opt-in (network + credentials):  FIRELINE_LIVE_TESTS=1 .venv/bin/python -m pytest tests/test_live_integration.py -v
FIRMS tests additionally need NASA_FIRMS_MAP_KEY in the environment (e.g. `set -a; . ./.env; set +a`).

Nothing here is mocked. An empty FIRMS result for the Nilgiris box is a valid outcome and is
asserted as such, not treated as failure.
"""

from __future__ import annotations

import os
import struct
from datetime import date
from pathlib import Path

import pytest

from fireline.persistence import RunStore
from fireline.satellite import BoundingBox, NasaFirmsProvider, SatelliteConfig, SatelliteService
from fireline.satellite.imagery import ImageryConfig, ImageryRequestError, ImageryService
from fireline.satellite.providers.nasa_firms import FirmsAuthError

LIVE = os.environ.get("FIRELINE_LIVE_TESTS") == "1"
pytestmark = pytest.mark.skipif(not LIVE, reason="set FIRELINE_LIVE_TESTS=1 to run live NASA integration tests")
NILGIRIS = {"west": 76.45, "south": 11.15, "east": 76.95, "north": 11.55}


def _jpeg_size(data: bytes) -> tuple[int, int]:
    i = 2
    while i < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        seg_len = struct.unpack(">H", data[i + 2:i + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h
        i += 2 + seg_len
    raise ValueError("no SOF marker")


@pytest.fixture(scope="module")
def imagery(tmp_path_factory: pytest.TempPathFactory) -> ImageryService:
    return ImageryService(ImageryConfig(cache_dir=tmp_path_factory.mktemp("gibs")))


def test_gibs_capabilities_list_catalog_products(imagery: ImageryService) -> None:
    out = imagery.list_products()
    available = [p for p in out["products"] if p["available"]]
    assert out["capabilities"]["stale"] is False
    assert len(available) >= 1
    for p in available:
        assert p["tile_matrix_set"] == "250m" and p["max_level"] == 8
        assert p["finest_deg_per_px"] == 0.002197265625
        assert date.fromisoformat(p["latest_date"]) <= date.today()


def test_gibs_real_tile_for_nilgiris(imagery: ImageryService) -> None:
    out = imagery.list_products()
    pid = out["default_product"]
    prod = next(p for p in out["products"] if p["id"] == pid)
    meta = imagery.metadata(pid, prod["latest_date"], bbox=NILGIRIS)
    t = meta["tiles_for_bbox"]
    assert (t["level"], t["col_min"], t["col_max"], t["row_min"], t["row_max"]) == (8, 227, 228, 69, 70)
    tile = imagery.get_tile(pid, prod["latest_date"], 8, 69, 227)
    assert tile.content_type == "image/jpeg" and _jpeg_size(tile.body) == (512, 512)
    assert tile.upstream_url.startswith("https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/")
    again = imagery.get_tile(pid, prod["latest_date"], 8, 69, 227)
    assert again.cache_state == "hit"


def test_gibs_unadvertised_date_is_rejected(imagery: ImageryService) -> None:
    out = imagery.list_products()
    prod = next(p for p in out["products"] if p["available"])
    after_latest = date.fromordinal(date.fromisoformat(prod["latest_date"]).toordinal() + 30).isoformat()
    with pytest.raises(ImageryRequestError):
        imagery.get_tile(prod["id"], after_latest, 8, 69, 227)


needs_key = pytest.mark.skipif(not os.environ.get("NASA_FIRMS_MAP_KEY"), reason="NASA_FIRMS_MAP_KEY not set")


@needs_key
def test_firms_data_availability_lists_configured_sources() -> None:
    p = NasaFirmsProvider(SatelliteConfig.from_env())
    avail = p.fetch_data_availability()
    for src in ("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"):
        assert src in avail and avail[src]["min_date"] <= avail[src]["max_date"]


@needs_key
def test_firms_area_query_returns_valid_csv_for_each_source() -> None:
    cfg = SatelliteConfig.from_env()
    p = NasaFirmsProvider(cfg)
    for src in cfg.sources:
        res = p.fetch_area_csv(src, bbox=BoundingBox(**NILGIRIS), day_range=1)
        header = res.raw_csv.strip().splitlines()[0].split(",")
        for col in ("latitude", "longitude", "acq_date", "acq_time", "satellite", "confidence", "frp", "daynight"):
            assert col in header
        assert res.row_count >= 0  # zero detections is a valid answer


@needs_key
def test_firms_invalid_key_is_auth_error() -> None:
    p = NasaFirmsProvider(SatelliteConfig(api_key="INVALIDKEY00000000000000000000000", max_retries=0))
    with pytest.raises(FirmsAuthError):
        p.fetch_area_csv("VIIRS_NOAA20_NRT", day_range=1)


@needs_key
def test_firms_real_ingestion_persists_and_deduplicates(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "live.sqlite")
    svc = SatelliteService(store=store, config=SatelliteConfig.from_env())
    region = BoundingBox(76.0, 9.0, 78.0, 11.6)  # wider than Nilgiris to make real detections likely
    first = svc.refresh(bbox=region, day_range=2)
    assert first.status in ("ok", "empty", "partial"), first.error
    second = svc.refresh(bbox=region, day_range=2)
    # Every row of the repeat fetch is either a duplicate of a stored detection or a genuinely new
    # pass that arrived between the two calls; nothing is inserted twice.
    assert second.total_inserted + second.total_duplicates == second.total_valid
    if first.total_valid and second.total_valid:
        assert second.total_duplicates > 0
    assert store.count_satellite_observations() == first.total_inserted + second.total_inserted
    for row in store.query_satellite_observations(limit=50):
        assert 9.0 <= row["latitude"] <= 11.6 and 76.0 <= row["longitude"] <= 78.0
        assert row["acq_timestamp_utc"].endswith("+00:00")
    assert svc.config.api_key not in str(svc.get_status())
    store.close()
