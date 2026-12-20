# THE FIRELINE — React Operations Dashboard

Converted from static HTML/CSS/JS to **React 19 + TypeScript + Bun** while preserving offline capability, local assets, zero CDN dependencies, and the dark tactical wildfire operations design.

## Features
- **Live FastAPI Integration:** Automatically detects `/api/health` and `/api/runs`.
  - Full background runs (`POST /api/runs`) with live 64×64 grid polling (`/api/runs/{id}/state?include_grids=true`).
  - Real `Pause`, `Resume`, and `Reset` (`/cancel`) controls against the backend `SimulationKernel`.
  - Live **Mission Brief Adaptation** panel calling `POST /api/mission/compile`.
  - Live benchmark table calling `POST /api/benchmark` with toggle to saved artifact (`/data/benchmark_artifact.json`).
- **Offline Demo Fallback:** When FastAPI is offline, seamlessly plays labeled local demo frames (`/data/demo_playback.json`) with zero network calls.
- **64×64 Interactive Canvas:** 11 layer toggles (terrain, fuel, active fire/intensity, burned/extinguished, firebreaks, local UI risk heat, assets, units, routes, suppression, 400 m gridlines), hover readout, click & arrow-key cell inspection.

## Run

### Development (with HMR + `/api/*` proxy to FastAPI)
```bash
cd frontend
bun install
bun run dev
```
Open `http://127.0.0.1:5173`. Set `API_BASE_URL` (default `http://127.0.0.1:8000`) if the FastAPI server runs elsewhere.

### Typecheck & Production Build
```bash
cd frontend
bun run typecheck
bun run build
```
Outputs a self-contained offline bundle (including `assets/` and `data/`) in `frontend/dist/`.

### Start Backend (optional, for live simulation/benchmark/mission compile)
From repo root:
```bash
./venv/bin/python -m uvicorn fireline.api:app --port 8000
```

## Structure
- `src/App.tsx` — dashboard state, API polling, demo fallback, mission adaptation
- `src/components/` — `TopBar`, `ControlSidebar`, `MetricsStrip`, `GridCanvas`, `InspectPanel`, `TimelineBar`, `ResultsPanel`, `AdaptionPanel`, `SystemNotesPanel`
- `src/lib/api.ts` — typed FastAPI client
- `src/lib/normalizers.ts` — grid flatteners (2D live grids + flat/PowerShell demo frames), local risk overlay, benchmark/history normalizers
- `src/types/fireline.ts` — TypeScript contracts
- `src/index.ts` — Bun server + `/api/*` reverse proxy + `/assets/*` & `/data/*` static serving
- `public/assets/` & `public/data/` — offline SVG assets, scenarios, demo frames, and saved artifacts
