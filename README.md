# THE FIRELINE — Full Build Documentation & NASA FIRMS Satellite Intelligence
Ooty Hacks 2026 · Mission 01

Team:
- Kishanth: AI, Adaption AI, data pipeline, tactical intelligence, optimizer, evaluation.
- Dharshan: simulation kernel, physics, state transitions, firefighting units.
- Mithra: FastAPI integration, run manager, contracts, persistence, supporting backend.
- Harsath: frontend dashboard, Canvas grid, controls, visualization.

Learned policies (Foundry, Adaptive) are wired into the API and dashboard: see **[docs/INTEGRATION.md](docs/INTEGRATION.md)**.

Read docs in order: project spec, architecture, team workstreams, shared contracts, 24-hour plan, Adaption integration, testing/evaluation, demo/submission.

This is a build specification, not a claim that every listed feature already exists. Preserve working code and add only what is needed.

---

## Satellite Integration: NASA FIRMS hotspots + NASA GIBS imagery

Full details (architecture, products, resolutions, coordinate handling, caching, failure behaviour, live verification results): **[docs/SATELLITE_INTEGRATION.md](docs/SATELLITE_INTEGRATION.md)**.

THE FIRELINE integrates genuine **NASA FIRMS VIIRS Near Real-Time (NRT)** active-fire observations alongside the offline wildfire simulation engine.

Supported sources (configured by default):
- `VIIRS_SNPP_NRT` (Suomi NPP) — **as of 2026-12-20 FIRMS reports no S-NPP NRT data after 2026-11-02**; the dashboard flags it as not currently delivering
- `VIIRS_NOAA20_NRT` (NOAA-20)
- `VIIRS_NOAA21_NRT` (NOAA-21)

### Important Data Limitations
- **Near-Real-Time (NRT), not continuous live imagery:** Polar-orbiting VIIRS satellites pass over a given location periodically (typically every ~4–12 hours, subject to latency). A successful API fetch does not guarantee current detections.
- **Spatial resolution:** VIIRS nominal active-fire pixel resolution is approximately **375 m**. It does **not** provide 100 m ground truth.
- **Coordinate alignment:** The simulation kernel runs on a `64 × 64` grid (`100 m` cells, `6.4 km × 6.4 km`). The default Nilgiris bounding box (`76.45–76.95°E, 11.15–11.55°N`) spans roughly **54 km × 44 km**. Satellite detections are displayed in their **original WGS-84 coordinates** and are **not** converted into exact burning-cell assertions.
- **No synthetic fallback:** When `NASA_FIRMS_MAP_KEY` is missing or the NASA API is unreachable, the dashboard clearly reports `NOT CONFIGURED` or `OFFLINE` and never substitutes fake detections.

### 1. Register for a NASA FIRMS MAP_KEY
1. Visit [https://firms.modaps.eosdis.nasa.gov/api/map_key/](https://firms.modaps.eosdis.nasa.gov/api/map_key/).
2. Submit your email address to receive a free 32-character `MAP_KEY`.
3. Keep your key strictly server-side; never commit it or expose it to frontend code.

### 2. Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Environment Configuration
Copy `.env.example` to `.env` (already gitignored) and configure your values:
```bash
cp .env.example .env
# Edit .env and set NASA_FIRMS_MAP_KEY=<your-key>
```

Export environment variables before starting the backend (so secrets are never read from frontend code):
```bash
set -a
source .env
set +a
```

Key environment variables:
| Variable | Default | Description |
|---|---|---|
| `NASA_FIRMS_MAP_KEY` | *(unset)* | Required server-side NASA FIRMS API key |
| `NASA_FIRMS_SOURCES` | `VIIRS_SNPP_NRT,VIIRS_NOAA20_NRT,VIIRS_NOAA21_NRT` | Comma-separated VIIRS NRT feeds |
| `NASA_FIRMS_WEST` / `SOUTH` / `EAST` / `NORTH` | `76.45 / 11.15 / 76.95 / 11.55` | Default bounding box (Ooty / Nilgiris, TN, India) |
| `NASA_FIRMS_DAY_RANGE` | `1` | Days of history per FIRMS request (official Area API limit: `1–5`) |
| `NASA_FIRMS_TIMEOUT_S` | `15.0` | HTTP request timeout in seconds |
| `NASA_FIRMS_MAX_RETRIES` | `2` | Bounded retries for transient errors (never auth errors) |
| `NASA_FIRMS_SCHEDULER_ENABLED` | `true` | Enable background polling thread when `MAP_KEY` is configured |
| `NASA_FIRMS_POLL_INTERVAL_S` | `900.0` | Polling interval in seconds (default: 15 minutes) |
| `NASA_FIRMS_RECENT_HOURS` | `3.0` | Max acquisition age for `RECENT PASS` |
| `NASA_FIRMS_DELAYED_HOURS` | `12.0` | Max acquisition age for `DELAYED` (older = `STALE`) |
| `GIBS_ENABLED` | `true` | NASA GIBS imagery (no key needed) |
| `GIBS_CACHE_DIR` | `artifacts/cache/gibs` | Tile + capabilities cache (empty value disables disk cache) |
| `GIBS_REGION_WEST/SOUTH/EAST/NORTH` | `76.45/11.15/76.95/11.55` | Imagery monitoring region (independent of FIRMS) |
| `ENV_SERVICE_ENABLED` | `true` | Environmental data provider (`/api/environment/*`) |
| `ENV_COLLECTOR_ENABLED` | `false` | Background retrieval of forecast / thermal / reanalysis / imagery references |
| `FIRELINE_ENV_DB_PATH` | `artifacts/environment/environment.db` | Environmental records database |
| `GIBS_*` | see `.env.example` | Timeouts, cache TTLs, cache size |
| `FIRELINE_DB_PATH` | `artifacts/fireline_runs.db` | SQLite path |
| `FIRELINE_CORS_ORIGINS` | *(unset)* | Extra allowed browser origins, comma-separated |

### 4. Running the Backend & Frontend
Recommended single-command detached launcher (validates `.venv`, dependencies, and ports; safely loads `.env` without echoing secrets; launches persistent backend & frontend; verifies health, satellite, weather, and UI readiness):
```bash
./scripts/start.sh
```

Stop cleanly:
```bash
./scripts/stop.sh
```

Logs:
- Backend: `artifacts/logs/backend.log`
- Frontend: `artifacts/logs/frontend.log`

URLs:
- Dashboard: `http://127.0.0.1:8080`
- Backend API: `http://127.0.0.1:8000` (OpenAPI docs: `http://127.0.0.1:8000/docs`)

Or run manually in two terminals:

Terminal 1 — FastAPI backend:
```bash
source .venv/bin/activate
set -a && source .env && set +a
uvicorn fireline.api:app --host 127.0.0.1 --port 8000
```

Terminal 2 — Offline Canvas dashboard:
```bash
python3 scripts/serve_ui.py 127.0.0.1 8080 frontend
```

On Windows, run the scripts from Git Bash. The older React dashboard is opt-in: `FIRELINE_UI=react ./scripts/start.sh` (needs Bun and `bun install` in `frontend/`).

#### Simulating a place
Type a town or `lat, lon` in **Place to simulate**, optionally pick a weather date, and press **Simulate this place**. The backend (`POST /api/places/scenario`) builds the scenario from:

| Input | Source |
|---|---|
| Location, weather | Open-Meteo (no key, hourly limit) |
| Elevation | AWS open terrain tiles (no key), one height per 100 m cell |
| Vegetation, water, towns | NASA MODIS land cover, 500 m (small ponds are missed) |
| Protected assets | Synthetic |

The Bandipur, Similipal and Uttarakhand scenarios use the same sources, with ignition points from VIIRS detections.

To run every test: `pip install -r requirements.txt -r requirements-ml.txt`.

### 5. Satellite API Endpoints

#### `GET /api/satellite/status`
Returns operational status cleanly separating provider reachability, last fetch time, latest satellite acquisition timestamp, and actual observation freshness:
- `api_configured`: whether `NASA_FIRMS_MAP_KEY` is present (key itself is never returned).
- `provider_reachable`: `true`, `false`, or `null` (unchecked).
- `state` / `state_label`: `recent`/`RECENT PASS`, `DELAYED`, `STALE`, `NO DETECTIONS`, `OFFLINE`, `auth_error`/`KEY REJECTED`, or `NOT CONFIGURED`. Never "LIVE": FIRMS VIIRS data are polar-orbit overpass detections. Freshness is computed from detections inside the monitored bbox.
- `source_availability`: per configured source, the date range FIRMS reports via its `data_availability` API and whether it is current.
- `last_ingestion_attempt` / `last_successful_ingestion`: audit records (scrubbed).
- `latest_observation_utc` / `observation_age_minutes` / `observation_freshness`.
- `observation_count` / `observation_count_in_bbox`.

#### `GET /api/satellite/observations`
Returns persisted SQLite observations with optional filters:
- `west`, `south`, `east`, `north` (WGS-84 bounding box; provide pairs together)
- `hours` (`> 0` and `<= 720`, filters `acq_timestamp_utc`)
- `satellite` (e.g. `N`, `N20`, `N21`)
- `limit` (`1–2000`, default `500`)

#### `POST /api/satellite/refresh`
Triggers a non-blocking, non-overlapping ingestion job against NASA FIRMS and persists validated observations to SQLite. Accepts an optional JSON body overriding `west`, `south`, `east`, `north`, `day_range`, or `sources`.

Status codes:
- `200 OK`: ingestion succeeded (`ok`) or returned valid zero detections (`empty`).
- `207 Multi-Status`: partial success across configured sources.
- `409 Conflict`: another ingestion job is already running.
- `422 Unprocessable Entity`: invalid bounding box, source name, or day range.
- `502 Bad Gateway`: provider request failed (timeout, auth, HTTP, or invalid CSV).
- `503 Service Unavailable`: `NASA_FIRMS_MAP_KEY` is not configured.

#### Other satellite endpoints
- `GET /api/satellite/ingestions?limit=&status=` — ingestion audit history.
- `GET /api/satellite/imagery/status` · `GET /api/satellite/imagery/connectivity` · `GET /api/satellite/imagery/products` · `GET /api/satellite/imagery/products/{id}/dates` · `GET /api/satellite/imagery/products/{id}/coverage` · `GET /api/satellite/imagery/metadata?product=&date=` · `GET /api/satellite/imagery/tiles/{id}/{date}/{z}/{row}/{col}` — NASA GIBS imagery (see docs/SATELLITE_INTEGRATION.md).

### 6. Live Simulation Lifecycle API
When the backend is online, the dashboard drives real kernel simulations persisted in SQLite (`runs`, `run_metrics`, and zlib-compressed `run_frames`):
- `POST /api/runs` — create a run (`auto_start: false` returns `created` with tick-0 frame persisted; `tick_interval_ms` paces live playback separately from `10 min` simulated ticks).
- `POST /api/runs/{run_id}/start` — start a `created` run.
- `POST /api/runs/{run_id}/pause` / `resume` / `cancel` — lifecycle transitions (`409` on invalid transitions).
- `POST /api/runs/{run_id}/step` — advance one atomic external tick on a `created`/`paused` run.
- `POST /api/runs/{run_id}/reset` — cancel active worker and deterministically reset back to tick 0.
- `GET /api/runs/{run_id}/frames?from_tick=0&limit=100&include_grids=true` — fetch real persisted frame history.
- Leftover active runs from a previous process are automatically marked `failed` (`"Interrupted by backend restart"`) on startup.

### 7. Weather Integration (Open-Meteo)
- `GET /api/weather/status` / `GET /api/weather/current` — returns latest cached **observed** weather analysis separately from upcoming hourly **forecast** entries, with explicit UTC timestamps and freshness (`recent`, `delayed`, `stale`, `no_data`, `offline`, `disabled`).
- `POST /api/weather/refresh` — fetches fresh data from Open-Meteo (no API key required) using `WEATHER_LAT` / `WEATHER_LON` (default Ooty `11.4102, 76.6950`). Never invents weather values when offline.

### 8. Dashboard Usage
- **Satellite Intelligence Panel (right column):** Displays provider reachability, last fetch time, latest acquisition timestamp, observation freshness badge, stored counts, time-window and satellite filters, `Refresh FIRMS` trigger, and clickable recent detections list.
- **Map View Toggle:** Switch between `Sim Grid` (`64 × 64` simulation with optional unaligned WGS-84 satellite inset minimap) and `Satellite map`: real NASA GIBS imagery as the base layer (EPSG:4326) with NASA FIRMS hotspots at their WGS-84 coordinates; drag to pan, wheel/buttons to zoom, `Nilgiris` to reset. Product selector, date picker (only dates GIBS advertises; ◀/▶ skip gaps), `Latest`, and an "imagery date only" hotspot filter. Simulated fire is never drawn on the satellite map.
- **Satellite Monitoring workspace (`satellite.html`, header link "SATELLITE MONITORING ↗"):** imagery-only Leaflet map of NASA GIBS products (daily 250 m VIIRS/MODIS, 30 m Sentinel-2/Landsat HLS on measured pass days), date strip, layer controls with swipe comparison, metadata and separate service / metadata / tile status. No FIRMS or simulation dependency. See docs/SATELLITE_INTEGRATION.md §12.
- **Environmental Data workspace (`environment.html`, header link "ENVIRONMENTAL DATA ↗"):** Thermal Data (MODIS MOD11A2/MYD11A2 v6.1 land surface temperature per 1 km pixel with QC, day/night, history chart), Weather (Open-Meteo current model estimate, 48 h hourly and 7-day daily forecast), Historical Data (ERA5 / ERA5-Land reanalysis with CSV/Parquet export) and Data Sources (dataset catalogue, freshness, collect-now, ML delivery interface). API under `/api/environment/*`. See docs/ENVIRONMENTAL_DATA.md.
- **Layer Toggle:** `Satellite hotspots (NASA FIRMS)` and `Satellite imagery (NASA GIBS)` toggle independently of all simulation layers.
- **Inspection Panel:** Click any hotspot marker or detection row to inspect acquisition timestamp UTC, satellite/instrument, data source, confidence, FRP, brightness (`bright_ti4`/`bright_ti5`), scan/track, day/night, coordinates, and observation ID.

### 7. Polling Configuration
Background polling is enabled by default whenever `NASA_FIRMS_MAP_KEY` is configured (`NASA_FIRMS_SCHEDULER_ENABLED=true`, override with `false` to disable). The scheduler waits one full interval (`NASA_FIRMS_POLL_INTERVAL_S`, default `900` s / 15 min) before the first automatic poll so startup stays fast and non-blocking, uses exponential backoff on failures, shuts down cleanly during API lifespan exit, and acquires a cross-process advisory file lock (`<db>.scheduler.lock`) so multi-worker deployments (`uvicorn --workers N`) run at most one leader scheduler. Manual `POST /api/satellite/refresh` calls always work independently of the scheduler.

### 8. Running Tests
```bash
.venv/bin/python -m pytest -q            # unit/API/persistence/frontend tests: scripted HTTP, no network
set -a && . ./.env && set +a
FIRELINE_LIVE_TESTS=1 .venv/bin/python -m pytest tests/test_live_integration.py -v   # real NASA GIBS + FIRMS
FIRELINE_LIVE_TESTS=1 .venv/bin/python -m pytest tests/test_live_environment.py -v  # real Open-Meteo + ORNL MODIS LST
```
Real-browser verification (Chromium via playwright-core): see docs/SATELLITE_INTEGRATION.md §Testing.

### 9. Troubleshooting
- **`NOT CONFIGURED`:** Confirm `NASA_FIRMS_MAP_KEY` is exported into the backend process environment and restart `uvicorn`.
- **`KEY REJECTED`:** FIRMS answered the key with `Invalid MAP_KEY` (HTTP 400/401/403). Verify your `MAP_KEY` is active and valid. Authentication errors are intentionally not retried.
- **`NO DETECTIONS` / `empty`:** A valid empty result is normal when there are no active fires inside the Nilgiris bounding box during the configured `day_range`.
- **`409 Conflict` on refresh:** Wait for the in-flight ingestion request to complete before triggering another refresh.
- **Stale status after refresh:** `RECENT PASS` reflects the *satellite overpass acquisition time*, not when you clicked refresh. If the latest pass is older than `NASA_FIRMS_RECENT_HOURS`, status accurately shows `DELAYED` or `STALE`.
