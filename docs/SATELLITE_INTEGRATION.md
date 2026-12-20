# Satellite Integration — NASA GIBS imagery + NASA FIRMS active-fire detections

Status as verified on **2026-12-20 (UTC)**. This document separates what was *verified by
execution* from known limitations. Nothing in the satellite subsystem is mocked at runtime,
and no synthetic data is ever substituted for missing data.

## 1. What the dashboard shows — three different kinds of data

| Layer | Source | Nature | Where shown |
|---|---|---|---|
| Satellite imagery | NASA GIBS, Corrected Reflectance (MODIS / VIIRS) | Real satellite reflectance imagery, **daily** composite of near-real-time (NRT) granules for a UTC data day. Browse imagery at 250 m, not commercial high-resolution imagery. | Satellite map (base layer) |
| Fire hotspots | NASA FIRMS VIIRS NRT (S-NPP, NOAA-20, NOAA-21) | Real thermal-anomaly detections. Each point is the **centre of a ~375 m detection pixel** at one overpass time. | Satellite map, detections list |
| Simulated fire | THE FIRELINE kernel | Model output on a 64×64, 100 m grid. **Not georeferenced.** | Sim Grid only, never on the satellite map |

## 2. Architecture and data flow

```
NASA GIBS WMTS (EPSG:4326 "best")                 NASA FIRMS API
   │ WMTSCapabilities.xml (~6 MB)                   │ /api/area/csv/{KEY}/{SRC}/{bbox}/{days}
   │ tiles .../{Time}/{TMS}/{z}/{row}/{col}.jpeg    │ /api/data_availability/csv/{KEY}/all
   ▼                                                ▼
fireline/satellite/imagery.py                    providers/nasa_firms.py
  ImageryService                                   NasaFirmsProvider (timeouts, retry, auth detection)
  - capabilities parse (streaming)                 normalization.py (validate, quarantine, identity)
  - product catalog + date ranges                  ingestion.py (non-overlapping lock, per-source result,
  - tile validation + proxy + cache                              availability annotation)
                                                   persistence/store.py (SQLite)
   │                                                │
   └──────────── fireline/api.py (FastAPI) ─────────┘
                       │  /api/satellite/*
                       ▼
           frontend/app.js — geographic canvas map
           (GIBS tiles + FIRMS points, same lon/lat → pixel transform)
```

External clients (`urllib`, in worker threads), business logic (services/pipeline) and route
handlers are separate. Network calls from async handlers run through `asyncio.to_thread`;
sync handlers run in FastAPI's threadpool.

## 3. NASA GIBS integration

### Products
The catalog (`CATALOG` in `imagery.py`) lists **candidate** layer identifiers only. A product
is offered **only if the live GetCapabilities document lists it**; its tile URL template,
tile matrix set, zoom levels and available dates all come from that document.

Live capabilities on 2026-12-20 (all in tile matrix set `250m`, levels 0–8, JPEG):

| Product (GIBS layer id) | Bands | Latest date listed | Note |
|---|---|---|---|
| `VIIRS_NOAA20_CorrectedReflectance_TrueColor` (default) | I1 / M4 / M3 | 2026-12-19 | |
| `VIIRS_NOAA21_CorrectedReflectance_TrueColor` | I1 / M4 / M3 | 2026-12-20 | partial-day coverage likely on the current day |
| `VIIRS_SNPP_CorrectedReflectance_TrueColor` | I1 / M4 / M3 | **2026-11-02** | no newer S-NPP imagery listed |
| `MODIS_Aqua_CorrectedReflectance_TrueColor` | 1 / 4 / 3 | 2026-12-19 | |
| `MODIS_Terra_CorrectedReflectance_TrueColor` | 1 / 4 / 3 | **2026-12-02** | no newer Terra imagery listed |
| `VIIRS_NOAA20_CorrectedReflectance_BandsM11-I2-I1` | M11 / I2 / I1 | 2026-12-19 | false colour, burn scars |
| `VIIRS_NOAA21_CorrectedReflectance_BandsM11-I2-I1` | M11 / I2 / I1 | 2026-12-20 | false colour, burn scars |
| `MODIS_Aqua_CorrectedReflectance_Bands721` | 7 / 2 / 1 | 2026-12-19 | false colour, burn scars |
| `MODIS_Terra_CorrectedReflectance_Bands721` | 7 / 2 / 1 | 2026-12-02 | false colour, burn scars |

Date ranges contain real gaps (e.g. NOAA-20 has no imagery for 2022-01-13); the UI and the
backend both reject unadvertised dates.

### Resolution facts (sources)
From the NASA Worldview layer descriptions (`nasa-gibs/worldview` repo,
`config/default/common/config/metadata/layers/`), read for the Terra MODIS and S-NPP VIIRS files:
- MODIS: bands 1–2 are 250 m, bands 3–7 are 500 m. True Color = bands 1/4/3; Bands 7-2-1 is
  "most useful for distinguishing burn scars".
- VIIRS: I-bands 375 m, M-bands 750 m. True Color = I1/M4/M3; M11-I2-I1 for burn scars.
- Corrected Reflectance "imagery resolution is 250 m, and the temporal resolution is daily",
  "available only as near real-time imagery", and "not a standard, science quality product".
- GIBS docs: NRT visualizations are generally available within ~3.5 h of observation; for the
  current date "much of the world may be empty" until processing completes.

*Not separately verified:* the Aqua, NOAA-20 and NOAA-21 layer description files were not read.
Those products use the same layer naming and band composition, but their descriptions were not
checked one by one.

GIBS tile matrix set `250m`, level 8 = **0.002197265625°/px** (GIBS-published value; ~245 m
at the equator, ~240 m E-W at 11°N), 512-px tiles, 1.125° per tile.

### Tiles for the Nilgiris box
Bbox 76.45–76.95°E, 11.15–11.55°N → level 8, columns 227–228, rows 69–70 (4 tiles).
Verified by hand calculation, by the service, and against live tiles: the mosaic shows the
Kerala coast at ~75.8°E / 11.25°N where the tile math puts it.

At the default Nilgiris view the map displays ~80 m per screen pixel, finer than the 245 m
native tile resolution. The UI labels this as **"overzoomed beyond native tile resolution"**,
and the imagery looks soft.

## 4. NASA FIRMS integration

- Sources: `VIIRS_SNPP_NRT`, `VIIRS_NOAA20_NRT`, `VIIRS_NOAA21_NRT` (configurable).
- Key from `NASA_FIRMS_MAP_KEY` only. It is never put in logs, responses, the DB or the
  frontend; error text is scrubbed. Verified by grepping the log, the DB, every satellite
  endpoint and the frontend after live runs: 0 occurrences.
- **Source availability:** on each refresh the pipeline calls FIRMS `data_availability`
  and stores it in `satellite_source_availability`. Live result on 2026-12-20:
  `VIIRS_SNPP_NRT` max_date **2026-11-02** (48 days old). NOAA-20 and NOAA-21 are current
  (2026-12-19). The status and dashboard report S-NPP as "not currently delivering", and
  each S-NPP refresh result carries a note that an empty result for that source does not
  mean the area has no fires.
- **Invalid key:** live FIRMS returns **HTTP 400 `Invalid MAP_KEY.`** The original provider
  treated this as a generic HTTP error. It is now an auth error: never retried, the
  remaining sources are skipped, and the status shows `KEY REJECTED`.
- **Validation:** malformed rows are quarantined with a reason (bounds, numeric parsing,
  Kelvin range, scan/track range, confidence/daynight vocab, timestamp format). HTML/JSON or
  text error payloads sent with HTTP 200 are rejected. A header-only CSV is a valid empty result.
- **Identity / deduplication:** `observation_id = sha256(source, satellite, acq timestamp,
  lat 5 dp, lon 5 dp)`. The original implementation also hashed FRP, brightness, confidence,
  version and scan/track, so a re-served detection with revised values would have been stored
  as a second fire pixel. Stored via `INSERT OR IGNORE` on the primary key.
- **Safety:** ingestion is insert-only, so a failed refresh never deletes or overwrites stored
  data. Each attempt is audited in `satellite_ingestions`. Concurrent refreshes in one process
  return `409`. Across processes, the scheduler uses a file lock and primary-key dedup
  protects the data.

Metadata retained per detection: latitude, longitude, satellite (`N`, `N20`, `N21`),
instrument, acquisition date/time/UTC timestamp, `bright_ti4`, `bright_ti5`, `brightness`,
`scan`, `track`, `frp`, `confidence`, `version`, `daynight`, all raw CSV attributes, and
`ingested_at`. Missing values stay `null` (never defaulted).

## 5. Geographic handling

- FIRMS: WGS-84 decimal degrees from the `latitude`, `longitude` columns.
- GIBS EPSG:4326 / CRS84: axis order lon,lat, TopLeftCorner (−180, 90).
- Map projection: plate carrée (linear lon/lat). This is the native grid of the GIBS tiles,
  so imagery and hotspots share one transform
  (`x = left + (lon − west)/dpp`, `y = top + (north − lat)/dpp`) and stay aligned at every
  zoom, pan and date. At 11°N, plate carrée stretches E-W by about 2% (cos 11° ≈ 0.98).
  This is accepted and documented, not corrected.
- Hotspots are never snapped to simulation cells. When zoomed in, each hotspot is drawn with
  its `scan × track` km footprint. The rectangle is axis-aligned, which approximates the true
  pixel orientation because the VIIRS scan and track directions are rotated a few degrees from
  E-W/N-S.
- Freshness/state is computed from detections **inside the monitored bbox**. Detections
  ingested for other regions are counted separately (`latest_observation_any_region_utc`).

## 6. API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/satellite/status` | FIRMS config, reachability, honest state, freshness, per-source availability, last attempt/success |
| GET | `/api/satellite/observations` | Stored detections; filters `west,south,east,north` (pairs), `hours` (≤720), `satellite`, `limit` (≤2000) |
| POST | `/api/satellite/refresh` | Controlled ingestion. Optional body: bbox, `day_range` (1–5), `sources`. Returns 200 ok/empty, 207 partial, 409 busy, 422 invalid, 502 failed, 503 not configured |
| GET | `/api/satellite/ingestions` | Ingestion history (`limit` ≤200, `status`) |
| GET | `/api/satellite/imagery/status` | Imagery health. Does not fetch. Includes capabilities age, last error and tile stats |
| GET | `/api/satellite/imagery/products` | Verified product catalog with date ranges, tile matrices, resolution facts |
| GET | `/api/satellite/imagery/products/{id}/dates?start&end` | Available dates in a ≤366-day window, newest first |
| GET | `/api/satellite/imagery/metadata?product&date` | Availability, age, latest flag, bbox tile indices |
| GET | `/api/satellite/imagery/tiles/{id}/{date}/{z}/{row}/{col}` | Validated tile proxy. Headers `X-Imagery-Cache` (`hit`/`miss`/`stale`), `X-Imagery-Fetched-At`, `X-Imagery-Date`, `X-Imagery-Product` |

Imagery error codes: 404 for an unknown product, unadvertised date, invalid level/tile, or a
GIBS 404 (`tile_not_found`); 422 for a malformed date; 502 for upstream errors or non-image
content; 503 when imagery is disabled or capabilities are unavailable; 504 for a timeout.
Database errors return 503 `Database unavailable`.

## 7. Caching

- **Capabilities:** kept in memory for 30 min (GIBS sends `max-age=1800`) and persisted to
  `artifacts/cache/gibs/capabilities_epsg4326.json`. If a refresh fails, the last copy is
  served and flagged `stale: true` with its `fetched_at` and the error; the UI shows this.
  Without any copy, the API returns 503.
- **Tiles:** keyed by product + date + level + row + col, so one date can never be served for
  another. Dates within 2 days of today can still change while NRT processing fills them in,
  so they get a 1 h TTL; older dates get 30 days. If a refetch fails, the cached tile is
  served with `X-Imagery-Cache: stale` and `Cache-Control: max-age=0`. Disk cache is
  size-bounded (`GIBS_CACHE_MAX_MB`, oldest deleted first).

## 8. Failure handling (verified)

| Scenario | Behaviour | How verified |
|---|---|---|
| GIBS capabilities down, no cache | 503 + message in UI | unit test |
| GIBS capabilities down, cached copy | served, flagged stale + error | unit test |
| Missing tile (GIBS 404) | 404 `tile_not_found`, counted in UI | unit test + live probe |
| Unadvertised / gap date | rejected locally (no upstream call); UI keeps current date and explains | unit + browser (Terra 2026-12-10) |
| Malformed date / out-of-matrix tile / unknown product | 422 / 404, no upstream call | unit + live curl |
| Non-image or wrong-format tile body | 502 `tile_invalid` | unit test |
| Tile timeout | 504; UI shows "NO TILES" pill + failure count | unit + browser (injected 504) |
| FIRMS invalid key | auth error, not retried, `KEY REJECTED` | unit + live (bad key) |
| FIRMS rate limit / 5xx / timeout / connection | bounded retry with backoff | existing unit tests |
| Empty FIRMS response | valid `empty` (200) | live (Nilgiris, all sources) |
| Malformed CSV rows | quarantined, others kept | existing unit tests |
| Partial source failure | 207 `partial` | existing unit tests |
| Simultaneous refreshes | 409 for the second | live (two concurrent POSTs → 409 + 200) |
| Database unavailable | 503 `Database unavailable` | unit test |
| `data_availability` probe fails | ingestion continues, last stored values used | unit test |

## 9. Testing

```bash
# unit / API / persistence / frontend (scripted HTTP, no network)
.venv/bin/python -m pytest -q

# live NASA GIBS + FIRMS integration (real network + key)
set -a && . ./.env && set +a
FIRELINE_LIVE_TESTS=1 .venv/bin/python -m pytest tests/test_live_integration.py -v

# real-browser verification (Chromium via playwright-core)
cd scripts/browser && npm install
# needs a running API + UI; example on separate ports with a separate DB:
#   FIRELINE_DB_PATH=artifacts/verify/verify.db FIRELINE_CORS_ORIGINS=http://127.0.0.1:8081 \
#     .venv/bin/uvicorn fireline.api:app --port 8001
#   .venv/bin/python -m http.server 8081 --directory frontend
FIRELINE_API_URL=http://127.0.0.1:8001 FIRELINE_UI_URL=http://127.0.0.1:8081 \
  node verify_satellite.js ../../artifacts/verify/browser
```

The frontend accepts `?api=http://host:port` to target a specific backend.

## 10. Live verification results (2026-12-20)

**Test runs:** `pytest -q` → 115 passed, 7 skipped (the live tests). Live suite → 7/7 passed.
Browser suite → 19/19 checks passed.

**FIRMS (real API):**
- Key status: valid. The Nilgiris bbox returned **0 detections** for all three sources over the
  last 1–5 days (valid empty result; December is post-monsoon there).
- To check ingestion with real detections, a bbox override over the adjacent region
  (76.0–78.0°E, 9.0–11.6°N, 2 days) was run against a **separate verification DB**
  (`artifacts/verify/verify.db`, not the main DB). Results:
  12 fetched, 12 valid, 12 inserted, 0 quarantined. A repeat run gave 0 inserted and
  12 duplicates. Example record: `VIIRS_NOAA20_NRT N20 10.79433, 76.71304,
  2026-12-19T20:01Z, bright_ti4 295.69 K, conf n, FRP 1.16 MW, night, scan/track 0.59/0.53 km`.
- A bbox query for Nilgiris on that DB correctly returned 0.

**GIBS (real service):** capabilities fetched and parsed (all 9 catalog products listed).
Real 512×512 JPEG tiles were retrieved for the Nilgiris tiles. Live responses: a gap date
returns 404 text, an unknown layer or tile returns 400 OWS ExceptionReport, and the proxy
classifies both.

**Browser (Chromium, real backend, real NASA data):**
- 4/4 imagery tiles render for NOAA-20 True Color 2026-12-19. 100% of plot pixels are
  non-black; mean RGB 153,154,146 (cloudy scene).
- **Pixel alignment against NASA directly:** the script fetched the same tiles straight from
  `gibs.earthdata.nasa.gov` (bypassing the proxy), computed each lon/lat's pixel with the
  published tile-matrix formula, and compared it with the dashboard's rendered pixel.
  Median difference was **2/255** at the initial view and **0/255** after zooming in.
  Negative control: shifting the location by ~5 km gives a median difference of 60.
  One sample point fell exactly on a graticule line (difference 87, an overlay, as expected).
- Date change 2026-12-19 → 12-18: new tile URLs carry the new date, rendered pixels change,
  and they still match direct GIBS (median 2).
- Product change → Aqua MODIS Bands 7-2-1: new tile URLs carry the new product, rendered
  pixels change (false colour), and they still match direct GIBS (median 3).
- Unavailable date (Terra 2026-12-10) is rejected with an explanation, and the displayed date
  stays 2026-12-02.
- A FIRMS hotspot was clicked at the canvas position computed from its **backend** lat/lon.
  The inspection panel showed the same observation id, coordinates and timestamp as the
  backend record.
- Drag pan, zoom, the empty-detections state for a date with no stored detections, the
  injected tile-failure state, and the Sim Grid view with its Step control all work.
  No console errors.

## 11. Limitations

- GIBS Corrected Reflectance is a **daily composite**. No single acquisition time applies to
  the whole image, and pixels come from different granules. Swath edges and clouds are
  visible as captured. Areas not yet observed or processed render black; the UI reports the
  non-black fraction of the view.
- Imagery is 250 m browse imagery and the default Nilgiris view is overzoomed (labelled).
  Small fires and burn scars below the resolution are not visible.
- FIRMS points are pixel centres with nominal 375 m resolution at nadir; pixels are larger
  toward the swath edge. Detections are overpass snapshots, a few per day per satellite, not
  continuous monitoring. NRT latency is typically ~3 h.
- S-NPP (FIRMS and GIBS) and Terra (GIBS) had no data after 2026-11-02 and 2026-12-02
  respectively at verification time. They remain configured and are reported honestly.
- Hotspot footprints are drawn axis-aligned (see §5).
- The refresh lock is per process. With several workers, two manual refreshes can run
  together; primary-key dedup keeps the data correct.
- Real hotspot rendering was verified with detections **outside** the Nilgiris box, because
  there were none inside it during testing.
- The browser test's alignment check must use the same plot padding constants as
  `MAP_PAD` in `frontend/app.js`.
