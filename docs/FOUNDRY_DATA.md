# FIRELINE Foundry v0.1 — Data & Target Design

## Supported Inputs
`load_forge_jsonl()` loads Forge `observation_action`, `supervised_instruction`, `raw_experience`, and `evaluation` JSONL exports. Malformed JSON, non-finite numbers, unsupported schema versions, missing observations/targets, and missing provenance are quarantined (never silently dropped).

## Teacher Policy Filtering
Default teacher: **`risk_aware`** (current champion).
- Filters out unapproved policies, episode summary rows, `hard_constraint_violated=True`, rejected actions, and duplicate `experience_id`s.
- Asserts zero `root_scenario_id` and zero `scenario_seed` overlap across `train` / `val` / `test`.

## Feature Vector (`FEATURE_DIM = 106`)
Constructed strictly from actual `ForgeObservation` and `TacticalContext` fields (no raw 64×64 grids, no future state):
- Global fire/weather/state scalars (16): tick, burned/active/perimeter/firebreak ratios, spread rate, wind speed/sin/cos, moisture, fleet ratio, water ratio, firebreak condition & breach risk, active/max intensity.
- Extra Forge indicators (5): extinguished ratio, spots, breaches, uncertainty, wind shift count.
- Mission objectives (3) + previous directive mode one-hot (4).
- Asset summary (10): burned fraction, max/mean threat, min distance, top-3 threat & distance.
- Unit summary (4): count, available fraction, mean remaining fraction, cooldown fraction.
- 4×4 sector summaries (64): active cells, risk score, max intensity, asset count per sector `S00..S33`.

Z-score normalization (`mean`, `std`) is fit **strictly on the training split** and serialized inside `metadata.json`.

## Why Multi-Head Targets?
Repository audit of Forge's `observation_action_train.jsonl` showed that kernel-native `risk_aware` sets a constant `directive.strategy = "flank_containment"`, while its real spatial/tactical decisions live in `planned_actions`. Foundry therefore trains **4 heads**:
1. `strategy` (4 classes): `StrategyMode`
2. `primary_sector` (16 classes): `S00..S33` sector targeted by the teacher's highest-priority action
3. `primary_task` (5 classes): `hold`, `move`, `suppress`, `firebreak`, `refill`
4. `priority_asset_idx` (5 classes): `none`, `asset_0..asset_3` closest defended asset
