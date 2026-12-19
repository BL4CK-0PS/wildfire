# THE FIRELINE Frontend (Harsath)

Offline-capable wildfire operations dashboard for the OOTY HACKS 2026 project.

## What this frontend provides
- Professional dashboard layout (scenario/config, map, metrics, results, Adaption history).
- 64x64 wildfire grid rendered on HTML Canvas (100 m/cell).
- Layer toggles: terrain, fuel, active fire/intensity, burned, firebreaks, risk heat (UI heuristic), assets, units, routes/targets, suppression, gridlines.
- Simulation controls: load scenario, start, pause, resume, reset.
- Timeline scrubber + playback for local demo frames.
- Cell inspection panel (terrain/fuel/moisture/intensity/suppression/burn state/asset/unit).
- Baseline vs optimized results panel (live API benchmark or saved artifact).
- Adaption directive/history panel (artifact/demo format; clearly labeled when not live).

## Important integration note (current backend state)
The current backend (`fireline/api.py`) exposes only:
- `GET /api/health`
- `POST /api/run` (final metrics only)
- `POST /api/benchmark` (final metrics for freeburn/greedy/risk_aware)

It does **not** currently expose per-tick state snapshots, run control, or Adaption trace endpoints.
Because of that, the map/timeline uses **clearly labeled local demo playback data** in `frontend/data/demo_playback.json`.
Live API is used for real benchmark/run metrics when available.

No backend files were modified by the frontend.

## Run (frontend only, static)
Use the local server below. Opening `frontend/index.html` directly with `file://` will not work because the dashboard loads its local JSON data with `fetch()`.

### PowerShell static server (required, supports API proxy)
From the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File .\frontend\serve.ps1 -Port 8080 -ApiBase http://127.0.0.1:8000
```

Then open:
- http://127.0.0.1:8080

The server also proxies `/api/*` to `http://127.0.0.1:8000` to avoid browser CORS issues.

## Run with live backend metrics (optional)
In a separate terminal, start the existing FastAPI backend (from repo root):

```powershell
python -m uvicorn fireline.api:app --reload --port 8000
```

Then refresh the frontend page. The dashboard will detect `/api/health` and enable:
- **Run Benchmark (API)** (real engine comparison)
- **Start** also triggers a real `/api/run` final-metrics request (summary shown in status/metrics)

## Files
- `frontend/index.html` – dashboard structure
- `frontend/styles.css` – styling (local fonts, no CDN)
- `frontend/app.js` – rendering, controls, API integration, timeline/inspection
- `frontend/serve.ps1` – local static server + `/api` proxy
- `frontend/data/scenarios.json` – scenario presets
- `frontend/data/demo_playback.json` – labeled local demo playback frames (UI integration placeholder)
- `frontend/data/benchmark_artifact.json` – copied real benchmark artifact for offline comparison display
- `frontend/data/adaption_trace_artifact.json` – copied project adaption trace artifact
- `frontend/data/adaption_history_demo.json` – labeled demo history format
- `frontend/assets/` – local SVG assets

## Notes
- No external CDN dependencies.
- No simulation physics are implemented in the frontend.
- UI clearly labels demo playback vs live API results.
