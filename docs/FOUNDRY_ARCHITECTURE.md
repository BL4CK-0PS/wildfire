# FIRELINE Foundry v0.1 — Architecture

**Foundry v0.1** trains, versions, evaluates, and gates neural wildfire tactical policies using validated **Forge v0.1** simulation-derived experiences.

> **Scope note:** Foundry v0.1 implements **supervised imitation learning** (teacher: deterministic `risk_aware`). It is **not** reinforcement learning and **not** self-improving — candidates require explicit evaluation and promotion through the auditable gate.

```text
Forge JSONL -> dataset_loader -> dataset_inspector -> training_data (teacher filter + leakage check)
                                                              |
                                                              v
                               FeatureEncoder (train-only z-score) + TargetEncoder (multi-head)
                                                              |
                                                              v
                               TacticalPolicyMLP (PyTorch CPU/CUDA, AdamW, early stopping)
                                                              |
                                                              v
                         Safe Checkpoint (weights.pt weights_only=True + metadata.json + SHA-256)
                                                              |
                                                              v
                       FoundryInferenceEngine -> FoundryPolicyAdapter (risk_aware fallback)
                                                              |
                                                              v
                 build_action_plan -> SimulationKernel (authoritative validator & executor)
                                                              |
                                                              v
                      evaluate_policies_in_simulation -> promotion gate -> FoundryRegistry (SQLite)
```

## Existing Contracts & Modules Reused
- `fireline/contracts.py`: `TacticalDirective`, `StrategyMode`, `ObjectiveWeights`, `ActionPlan`.
- `fireline/application/adapters.py`: `contract_plan_to_model_plan`.
- `fireline/intelligence/`: `build_action_plan`.
- `fireline/agents.py`: `plan_for_policy(..., "risk_aware", ...)` fallback.
- `fireline/forge/`: `ForgeObservation`, `ForgeScenario`, `run_rollout`, `generate_scenario_batch`, `aggregate_policy_metrics`, `forge.sqlite3` database.
