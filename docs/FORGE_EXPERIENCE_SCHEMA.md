# FIRELINE Forge v0.1 — Experience Schema

Every rollout emits both **decision-level** and **episode-level** `ExperienceRecord` records (`schema_version = "0.1.0"`).

## Decision-Level Linkage (Zero Temporal Leakage)
```text
Observation(t) -> TacticalDirective(t) -> ActionPlan(t) -> Kernel Validation -> ExecutedAction(t) -> Measured Outcome(t -> t+H) -> Reward
```

- Observations come strictly from committed `SimulationKernel.snapshot()` **before** stepping tick `t`.
- Outcome deltas are computed strictly after `outcome_horizon_ticks` (capped at `final_tick`) have elapsed.
- `is_supervised_target` is `True` only when validation succeeded, no hard constraint was violated, policy is not `freeburn`, and a valid `TacticalDirective` exists. Failed/rejected actions are preserved for negative/preference analysis with `is_supervised_target = False`.

## Key Fields
- Identity: `experience_id` (deterministic SHA-256 prefix), `schema_version`, `level` (`decision` | `episode`).
- Scenario & policy: `scenario_id`, `scenario_version`, `scenario_seed`, `policy_name`, `policy_version`.
- Timing: `tick`, `state_version`, `outcome_horizon_ticks`.
- Payload: `observation` (`ForgeObservation` wrapping compact `TacticalContext`), `directive` (`TacticalDirective`), `planned_actions`, `validation`, `executed_actions`, `outcome_metrics`.
- Evaluation: `reward`, `reward_components`, `hard_constraint_violated`, `is_supervised_target`, `rationale`, `decision_latency_ms`.
- Lineage: `provenance` (`scenario_hash`, `root_scenario_id`, `parent_scenario_id`, `scenario_family`, `difficulty`, `experiment_id`, `source`).
