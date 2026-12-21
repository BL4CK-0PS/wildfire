# Learned-policy integration (Forge · Foundry · Adaptive → API → dashboard)

Foundry (supervised MLP) and Adaptive (PPO) checkpoints now drive live runs through the same
`SimulationOrchestrator` and authoritative kernel validator as every other policy.

## Dashboard
The React app (`frontend/`, `bun run dev`, or `./scripts/start.sh`) covers the whole API:

| Area | What you can do | Endpoints |
|---|---|---|
| Run controls | Start, Pause, Resume, Step +1, Reset | `/api/runs/*` |
| Sim Grid / Satellite map | NASA GIBS imagery by product and date, FIRMS dots, pan and zoom | `/api/satellite/imagery/*` |
| Satellite Intelligence | Feed status, time and satellite filters, Refresh FIRMS | `/api/satellite/*` |
| Weather Conditions | Current and forecast; "Use wind in scenario" | `/api/weather/*` |
| Learned Intelligence | Model status, registries, promotions, policy compare | `/api/intelligence/*`, `/api/foundry/*`, `/api/adaptive/*`, `/api/forge/*` |

FIRMS needs `NASA_FIRMS_MAP_KEY` on the backend. The newest imagery date can be blank until NASA fills it.
The old static page in `frontend/index.html` is used only when Bun is unavailable.

## Policies
| Policy id | Source | Notes |
|---|---|---|
| `foundry_learned` | `fireline/foundry` MLP checkpoint | strategy/sector/task heads → optimizer → kernel |
| `adaptive_ppo` | `fireline/adaptive` PPO checkpoint | masked action → validated plan |

Both are selectable in `POST /api/runs`, the dashboard Policy dropdown, and the compare endpoint.

## Checkpoint resolution (first hit wins)
1. `FIRELINE_FOUNDRY_CHECKPOINT` / `FIRELINE_ADAPTIVE_CHECKPOINT` (directory with `metadata.json` + `weights.pt`)
2. Registry `champion` row in `FIRELINE_FORGE_DB` (default `artifacts/forge/forge.sqlite3`) — `promoted: true`
3. Newest local checkpoint under `artifacts/<family>/checkpoints` — **`promoted: false`** (unpromoted candidate)

`FIRELINE_ARTIFACTS_ROOT` overrides the repo root used for steps 2–3. As of the v0.6 report,
`risk_aware` is still the champion; learned policies are inspection candidates, not promoted.

## Failure behaviour
Missing PyTorch, missing/corrupt checkpoint, or a bad prediction never fails a run: it falls back to
`risk_aware`. Run results carry `learned_policy` (`model_id`, `origin`, `promoted`, `active`,
`decisions`, `fallbacks`, `error`) so a fallback is never silent.

## Endpoints (read-only unless noted)
- `GET /api/intelligence/status` — policy availability, torch, registry/checkpoint counts
- `GET /api/forge/experiments` · `GET /api/foundry/models|promotions` · `GET /api/adaptive/models|promotions`
- `POST /api/intelligence/compare` — bounded offline comparison (≤6 policies, ≤5 seeds, ≤96 steps)
