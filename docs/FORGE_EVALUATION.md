# FIRELINE Forge v0.1 — Reward Model & Evaluation

## Utility Function (`fireline/forge/reward.py`)
Forge separates **hard safety/feasibility constraints** from **soft utility terms**:

### Hard Constraints (not overrideable by high reward)
- `rejected_actions > max_rejected_actions_allowed` (default `3` per episode, `0` per supervised decision)
- `max_crew_hazard_seen > max_crew_hazard_intensity` (default `1.5`)
- Optional `require_positive_asset_survival`

### Soft Utility Components (explicit configurable defaults)
| Term | Default Weight | Unit |
|---|---:|---|
| `burned_area` | `-1.0` | per ha |
| `asset_loss` | `-150.0` | per lost priority unit |
| `critical_exposure` | `-12.0` | per max `threat × priority` |
| `containment` | `+80.0` | × `containment_ratio` |
| `containment_time` | `-0.5` | per tick until extinguished |
| `firebreak_breach` | `-8.0` | per breach |
| `water_consumption` | `-0.08` | per water unit |
| `resource_drops` | `-0.6` | per drop |
| `travel_distance` | `-0.02` | per cell |
| `objective_completion` | `+60.0` | boolean bonus |

Raw outcome metrics are always preserved alongside `total_utility` and `reward_components`.

## Matched-Scenario Policy Evaluation
`ExperimentRunner` evaluates every selected policy against the exact same scenarios and seeds. `aggregate_policy_metrics()` reports:
- `n`, `mean`, `median`, `std`, `min`, `max`
- `ci95` (reported only when `n >= 5`)
- `hard_violation_rate`, `mission_completion_rate`, `directive_rejection_rate`

## Known Limitations
1. Uses the stochastic CA in `fireline/physics.py`, not a validated Rothermel/WFDS model.
2. Offline v0.1 policy `adaption_guided` uses `DeterministicTacticalPolicy` (zero hosted AI calls inside simulation loops).
3. `pyarrow` is not installed in the offline venv; exports are deterministic JSONL.
4. `ExperimentRunner` executes rollouts deterministically with optional `ProcessPoolExecutor` parallelism; results are sorted by `(scenario_id, policy_name)` before aggregation and export.
