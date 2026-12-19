# Team Workstreams

## Kishanth — AI, Adaption, Data, Tactical Intelligence
Owns `src/fireline/data/`, `intelligence/`, `adaption/`, `evaluation/`.
- Dataset inspection, normalization, validation, missing/duplicate handling, quarantine, provenance and audit.
- Map data to canonical 64×64 tensors with units, coordinate conventions and valid masks.
- LightGBM risk baseline if data/time permit; spatial/incident validation, not random cell split.
- Evaluate PR-AUC, Brier, IoU/F1, calibration, predicted/observed area ratio.
- Tactical policy, active-frontier priorities and optimizer.
- Adaption structured directive and mission brief compiler; validate all outputs.
- Compare deterministic vs Adaption-guided policies on matched seeds.
Deliverables: data audit, risk evaluation if model trained, Adaption adapter/directive/validator, optimizer, benchmark artifacts, AI/Adaption docs.
Acceptance: AI output bounded/validated, changes real behavior, fallback works, measurable policy comparison.

## Dharshan — Simulation & Physical Modeling
Owns `kernel/`, `physics/`, `agents/`.
- Maintain canonical state and deterministic transitions.
- Stabilize existing continuous-progress CA; do not rewrite without measured need.
- Verify 64×64, 100 m cells, 10-minute tick and internal substeps.
- Model wind, slope, fuel, moisture, firebreak resistance/breach, spotting and fuel consumption.
- Unit models: crew, engine/tanker, dozer, aerial resource as feasible.
- Movement, terrain cost, capacity, cooldown, refill, suppression, availability.
- Execute only validated action plans.
- Add invariants, fixed-seed regressions and physical sanity checks.
Acceptance: engine runs without UI/API; one state owner; no invalid values/impossible actions; deterministic; assumptions documented; spread plausibility checked.

## Mithra — Backend & Integration
Owns `api/`, `application/`, `persistence/`.
- FastAPI scenario, run start/status, state, metrics, comparison endpoints.
- Run manager, lifecycle, errors, cancellation, IDs, collision prevention.
- Keep CPU-bound simulation out of async request handlers.
- Pydantic contracts coordinated with team.
- Persist metadata, results, metrics, checkpoints and artifacts.
- CLI launcher, config validation, integration tests, clean run instructions.
Acceptance: one documented launch command; clear errors; UI retrieves real data; offline-capable.

## Harsath — UI & Visualization
Owns `frontend/`.
- Dashboard: sim time, burned area, perimeter, containment, environment, units, objectives, strategy.
- Canvas grid layers: terrain, fuel, fire, burned area, firebreak, risk, assets, units, routes, suppression.
- Controls: scenario, start, pause/resume, reset, policy, layers, cell inspect, timeline.
- Baseline vs optimized results and Adaption directive history.
- Bundle assets locally; no CDN; coordinate payload/update cadence with Mithra.
Acceptance: actual data only, clear visualization, responsive grid, offline assets.

## Shared rules
No duplicate schemas, frontend physics, AI direct state mutation, unvalidated AI output, silent data dropping, or uncoordinated contract changes.
