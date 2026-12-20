# FIRELINE Adaptive Intelligence v0.1 — Architecture

**Adaptive Intelligence v0.1** implements a masked multi-categorical **Proximal Policy Optimization (PPO)** RL subsystem integrated directly with THE FIRELINE's authoritative `SimulationKernel`, Forge scenario engine, and Foundry feature pipeline.

```text
ForgeScenario -> FirelineRLEnv (wraps SimulationKernel, zero duplicate physics)
                      |
        +-------------+-------------+
        |                           |
  StateEncoder (106-dim)     ActionMask (bool per head)
        |                           |
        +-------------+-------------+
                      |
                      v
         MaskedActorCritic (PyTorch MLP)
         heads: strategy(4), sector(16), task(5), resource_mode(3)
                      |
                      v
    ActionEncoder -> TacticalDirective -> build_action_plan -> Kernel Validator
                      |
                      v
         StepReward (bounded, decomposed, hard constraints separated)
                      |
                      v
       RolloutBuffer (terminated vs truncated GAE-lambda) -> PPO Update
                      |
                      v
    Atomic Checkpoints (weights_only=True + optimizer.pt + metadata.json)
                      |
                      v
   Held-Out Evaluation -> Promotion Gate -> AdaptiveRegistry (SQLite)
```

## Existing Modules Reused
- `fireline/kernel.py`: authoritative single-owner `SimulationKernel`.
- `fireline/contracts.py`: `TacticalDirective`, `StrategyMode`, `ObjectiveWeights`, `MissionObjectives`.
- `fireline/application/adapters.py`: `contract_plan_to_model_plan`.
- `fireline/intelligence/`: `build_action_plan`, `build_tactical_context`, `heuristic_risk_map`.
- `fireline/forge/`: `ForgeScenario`, `ForgeObservation`, `generate_scenario_batch`, `run_rollout`, `aggregate_policy_metrics`, `forge.sqlite3`.
- `fireline/foundry/`: `extract_raw_features`, `FeatureEncoder`, `_paired_delta_stats`.
