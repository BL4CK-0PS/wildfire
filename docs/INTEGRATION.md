# Learned-policy integration (Forge · Foundry · Adaptive → API → dashboard)

Foundry (supervised MLP) and Adaptive (PPO) checkpoints now drive live runs through the same
`SimulationOrchestrator` and authoritative kernel validator as every other policy.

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
