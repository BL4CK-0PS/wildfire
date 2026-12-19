# Simulation Kernel & Physics Assumptions (Dharshan Workstream)

This document records the authoritative state contract, physics equations, unit models, calibration checks, and known limitations for `fireline/models.py`, `fireline/physics.py`, `fireline/agents.py`, and `fireline/kernel.py`.

## Grid, Time & Coordinate Conventions
- **Grid:** 64 × 64 cells (`N = 64`), `100 m × 100 m` per cell (`1.0 ha` per cell, `4,096 ha` total domain).
- **External tick:** `10.0` minutes per committed `SimulationKernel.step()`. `state.tick` and `state.state_version` increment once per external tick.
- **Internal substeps:** `scenario.substeps` (default `4`, `2.5 min` each). `state.substep` tracks total substeps executed. Substep hazard rates and progress updates scale by `dt_frac = 1 / substeps`.
- **Coordinates:** `(row, col)` with row increasing South (`+y` down), col increasing East (`+x` right).
- **Wind convention:** `wind_dir_deg` is compass direction **toward which** wind blows (`0° = North`, `90° = East`, `180° = South`, `270° = West`):
  - `wind_u = wind_speed * sin(theta)` (eastward, `+col`, m/s)
  - `wind_v = wind_speed * cos(theta)` (northward, `-row`, m/s)

## Authoritative State Contract (`State` / `SimulationSnapshot`)
`SimulationKernel` is the single owner of `State`. Consumers (decision layer, API, UI) read immutable snapshots created by `state.snapshot()` where all NumPy arrays are copied with `writeable = False` and units are deep-copied.

| Field | Alias | Shape / Dtype | Range / Meaning |
|---|---|---|---|
| `burn_state` | — | `(64, 64) uint8` | `0=UNBURNED`, `1=BURNING`, `2=BURNED`, `3=EXTINGUISHED` |
| `burn` | `burn_progress` | `(64, 64) float32` | `[0, 1]` continuous burn progress |
| `fuel` | `fuel_load` | `(64, 64) float32` | `[0, 1]` normalized remaining fuel load |
| `moisture` | `fuel_moisture` | `(64, 64) float32` | `[0, 1]` fuel moisture fraction |
| `intensity` | `fire_intensity` | `(64, 64) float32` | `>= 0` relative fire intensity (`0` for non-burning cells) |
| `elevation` | — | `(64, 64) float32` | Elevation in meters (smooth seeded terrain by default) |
| `wind_u`, `wind_v` | — | `(64, 64) float32` | Vector wind components (m/s) |
| `firebreak_resistance` | — | `(64, 64) float32` | `[0, 1]` structural durability of firebreak |
| `firebreak` | — | `(64, 64) bool` | Consistent with `firebreak_resistance > 0` |
| `suppression` | — | `(64, 64) float32` | `[0, 1]` surface wetness / retardant |
| `burned` | — | `(64, 64) bool` | Irreversible burned mask (`burn_state == BURNED` or `burn >= 0.2`) |

## Physics Model (Continuous-Progress Stochastic CA)
- **Spread neighborhood:** 8-connected `(dr, dc)` with distance weighting `1` (cardinal) and `√2` (diagonal).
- **Preheat threshold:** Newly ignited cells (`burn = 0.02`) must reach `burn >= 0.12` before radiating fire to neighbors. Initial manual ignitions start at `burn = 0.14` to radiate immediately. This models ignition delay and keeps macro spread speed stable across substep counts.
- **Directional wind multiplier:** `exp(clip(0.16 * w_align, -0.8, 1.35))` using the burning source cell's `(wind_u, wind_v)`.
- **Slope multiplier (fixed sign):** `dz = elev_target - elev_source`, `slope_grade = dz / (dist * cell_size_m)`, multiplier `exp(clip(3.2 * slope_grade, -0.7, 1.2))`. Uphill spread accelerates; downhill spread slows.
- **Hazard integration:** `p_ign = 1 - exp(-hazard_sum * dt_frac)`.
- **Suppression / wetness:** Directly damps ignition probability (`1 - 0.92 * suppression`), slows burn progress, lowers flame intensity, and extinguishes burning cells (`EXTINGUISHED`) when `suppression >= 0.70` and `intensity <= 0.40`. Evaporates slowly (`0.97 ** dt_frac` per substep).
- **Firebreak resistance & breach:** Firebreaks block normal spread while `firebreak_resistance > 0`. Incoming fire erodes resistance proportional to intensity-weighted hazard. When resistance reaches `0`, the break breaches (`breach_count += 1`) and ignites.
- **Spotting (ember transport):** Enabled via `scenario.enable_spotting`. High-intensity active cells (`intensity >= 1.45`) in wind `>= 4.5 m/s` can loft embers downwind across firebreaks; tracked in `spot_ignitions`.
- **Fuel consumption:** Only `BURNING` cells consume fuel and advance `burn_progress`. Unburned cells retain untouched fuel. `BURNED` and `EXTINGUISHED` cells have zero intensity and never revert.
- **Determinism:** Spread and spotting use explicit `np.random.default_rng([seed, substep, stream])` streams.

## Firefighting Unit Models & Action Validation
All policies and external planners execute strictly through `validate_action_plan()` → `execute_action_plan()`:
- **`crew`:** speed 1, capacity 70, direct suppress (`0.50`, cost 10) and light firebreak (`0.55`, cost 12), slope penalty 2.0, avoids intensity `> 0.8`.
- **`engine`:** speed 2, capacity 100, strong suppress (`0.68`, cost 15), cannot build firebreaks, slope penalty 3.0, avoids intensity `> 1.0`.
- **`dozer`:** speed 1, capacity 140, strong firebreak (`0.90`, cost 14) and light suppress (`0.25`, cost 14), slope penalty 1.6, avoids intensity `> 1.2`.
- **`aerial`:** speed 4, capacity 160, splash suppress (`0.85` center + `0.55×` cardinal neighbors, cost 35), cannot build firebreaks, ignores terrain slope and ground flame hazards.
- **Refill:** Units must move within Chebyshev distance 1 of a station in `scenario.refill_locations` and refill incrementally at `refill_rate` per tick.
- **Validation checks:** `STALE_PLAN`, `EXPIRED_PLAN`, `DUPLICATE_UNIT`, `UNKNOWN_UNIT`, `UNIT_UNAVAILABLE`, `UNIT_COOLDOWN`, `INVALID_TASK`, `MISSING_TARGET`, `OUT_OF_BOUNDS`, `CAPABILITY_MISMATCH`, `INSUFFICIENT_RESOURCE`, `HAZARDOUS_TARGET`, `INVALID_TARGET_STATE`.

## Measured Sanity Checks & Calibration
Verified on Python 3.12 with `tests/test_physics_and_kernel.py` and `fireline/cli.py`:
- **Wind speed (seed 7, 30 ticks, freeburn):** `0 m/s → 48 ha (0 spots)`, `5 m/s → 266 ha (0 spots)`, `12 m/s → 797 ha (16 spots)`.
- **Moisture (seed 7, 30 ticks, freeburn):** `0.10 → 346 ha`, `0.30 → 123 ha`, `0.65 → 2 ha`.
- **Slope (+25% rising East, calm wind, 25 ticks):** uphill East reach `12` cells vs downhill West reach `4` cells.
- **Firebreak (vertical line, seed 7):** low wind (`2 m/s`) held with `0` breaches / `0` cells past line; extreme wind (`14 m/s`, `moisture=0.08`) breached `28` cells / `736` cells past line.
- **Substep stability (seed 7, 36 ticks, freeburn):** `substeps=4 → 386 ha`, `substeps=8 → 385 ha`.
- **48-tick (8 h) benchmark (`seed=7`, `artifacts/benchmark.json`):**
  - `freeburn`: `722 ha`, `0` drops, `0` firebreaks
  - `greedy`: `665 ha`, `14` drops, `8` extinguished
  - `risk_aware`: `627 ha`, `15` drops, `2` firebreaks built, `1` breach, `8` extinguished

## Known Limitations
- This is a heuristic continuous-progress cellular automaton, **not** a validated Rothermel, FARSITE, or Prometheus operational wildfire model.
- `containment_ratio = 1 - active / (burned + active + extinguished)` reflects the inactive fraction of affected cells; on unconstrained freeburn where cells naturally burn out behind the front, it can still be high. Interpret alongside `burned_area_ha` and `active_cells`.
- Single-cell initial ignitions can occasionally be extinguished in 1 aerial drop under favorable seeds (e.g., `seed=19`). Always evaluate across multiple paired seeds.
- Not validated against real-world historical wildfire observations; do not use for real emergency response.
