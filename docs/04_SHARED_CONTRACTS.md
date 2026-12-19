# Shared Contracts — Freeze by Hour 2

These are interface sketches. Agree exact types, units, ranges, serialization and required fields before coding.

## SimulationState
Owner Dharshan; consumers Kishanth/Mithra/Harsath.
Fields: tick, state_version, scenario_id, burn_state, burn_progress, fuel_load, fuel_moisture, fire_intensity, elevation, wind_u/v, firebreak_resistance, suppression/wetness state if modeled, unit/resource state. Agree shape/dtype/layout/value semantics.

## MissionConfig
Owner Mithra; parser Kishanth; consumer Dharshan.
Fields: grid size, cell size, tick duration, seed, environment maps, ignition points, assets, unit inventory/capabilities, objectives/constraints, provenance, physics/policy version. Validate ranges and grid compatibility.

## TacticalContext
Owner Kishanth. Compact state version/tick, fire-front summary, environment, risk/assets, unit positions/capabilities/resources, objectives and previous outcomes. Avoid sending full grids to hosted AI unnecessarily.

## TacticalDirective
Owner Kishanth. Fixed strategy enum, bounded objective weights, prioritized sectors/assets, planning horizon, rationale. Reject unknown modes, out-of-range values and invalid coordinates.

## ActionPlan
Owner Kishanth; executor Dharshan; API Mithra; UI Harsath.
Fields: based_on_state_version, valid_until_tick, assignments (unit, task, target, resource cost). Validate unit, capability, reachability, capacity, cooldown and mission constraints. Reject stale plans or revalidate.

## Minimum API
- `POST /api/scenarios`
- `POST /api/runs`
- `GET /api/runs/{run_id}`
- `GET /api/runs/{run_id}/state`
- `GET /api/runs/{run_id}/metrics`
- `GET /api/runs/{run_id}/comparison`
- `POST /api/runs/{run_id}/control` only if control semantics are defined

Return run ID, status, schema version, tick/time and clear errors. Keep grid payloads compact.
