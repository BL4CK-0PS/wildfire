# FIRELINE Forge v0.1 — Scenarios & Mutation

`ForgeScenario` wraps the existing `fireline.contracts.MissionConfig` by composition and adds terrain slope/fuel profiles, firebreak segments with explicit resistance, scheduled wind shifts, resource specs, water limits, asset priorities, uncertainty indicators, and mutation lineage.

## 15 Supported Scenario Families
1. `baseline_wildfire` — moderate easterly wind and balanced assets.
2. `wind_driven_wildfire` — sustained high wind push.
3. `steep_terrain_wildfire` — strong uphill slope bias.
4. `dry_fuel_wildfire` — low moisture and heavy chaparral fuel.
5. `firebreak_defense` — pre-built ridge firebreak with a saddle gap.
6. `residential_asset_protection` — high-priority residential cluster.
7. `critical_infrastructure_protection` — priority substation (`priority=8.0`).
8. `multiple_simultaneous_fronts` — 2–3 concurrent ignitions.
9. `limited_resource` — reduced fleet (2 ground units, max 2 drops/tick).
10. `spotting_and_secondary_ignition` — high wind + dry fuel + ember spotting across breaks.
11. `wind_shift` — scheduled mid-run wind direction/speed shifts.
12. `resource_exhaustion` — low starting water/capacity and tight supply cap.
13. `conflicting_tactical_objectives` — competing high-priority assets + aerial restrictions on harder tiers.
14. `fire_containment_failure` — larger initial ignition radius and weak break resistance.
15. `high_uncertainty` — elevated uncertainty score and abrupt wind shift.

Each family supports `easy`, `medium`, `hard`, and `extreme` difficulty scaling.

## Controlled Mutation Engine
`mutate_scenario(parent, mutation_seed=..., intensity="low|medium|high", targets=[...], hard_case_bias=...)` supports:
`wind_dir`, `wind_speed`, `moisture`, `slope`, `ignition`, `firebreak_strength`, `asset_location`, `asset_priority`, `resources`, `water_supply`, `fire_intensity`, `horizon`.

Every mutated child records `parent_scenario_id`, `root_scenario_id`, `mutation_seed`, `mutation_version`, `intensity`, and exact `parameters_changed`, rejects no-op duplicates, and passes full `validate_scenario()` before being returned.

## Validation Rules
- Finite numeric checks on all weather, terrain, water, and uncertainty fields.
- Zero ignition/asset overlap; zero ignition/firebreak overlap.
- Valid `[0, 63]` coordinates and unique IDs for assets, resources, and firebreak cells.
- Cross-check against `Scenario.validate()` from `fireline/models.py`.
