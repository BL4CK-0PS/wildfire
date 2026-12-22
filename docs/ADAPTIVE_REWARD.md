# FIRELINE Adaptive Intelligence v0.1 — Reward Design

Implemented in `fireline/adaptive/reward.py` (`config_version = "adaptive_reward_v0.1"`):

- **Dense step terms:**
  - `burned_delta`: `-0.15` per ha
  - `asset_loss_delta`: `-12.0` per lost asset priority unit
  - `exposure_reduction`: `+1.5` per reduced `threat × priority`
  - `containment_progress`: `+4.0 × delta_containment_ratio`
  - `effective_suppression`: `+0.08` per cell affected
  - `firebreak_breach`: `-1.5` per breach
  - `water_cost`: `-0.01` per water unit
  - `drop_cost`: `-0.05` per drop
- **Hard constraints (tracked separately via `hard_violation=True`):**
  - `invalid_action`: `-2.0`
  - `crew_hazard` (`intensity > 1.2`): `-3.0`
- **Terminal terms:**
  - `terminal_extinguished`: `+8.0`
  - `terminal_assets_saved`: `+6.0` (only when not catastrophic)
  - `terminal_catastrophe` (`burned >= 85%`): `-15.0`
- Step rewards are clipped to `[-25.0, +25.0]` for gradient stability while preserving unclipped `raw_reward` and full `components`.

Run `python -m fireline.adaptive sanity-check` to verify reward ordering across `freeburn`, `greedy`, `risk_aware`, `deterministic_fallback`, and `random_valid`.
