# FIRELINE Forge v0.1 — Architecture

**FIRELINE Forge v0.1** is a simulation-driven wildfire scenario generation, tactical experience collection, data validation, and dataset preparation engine. It replaces the external Adaption Labs dataset-preparation dependency with an offline, deterministic, repository-integrated pipeline.

> **Scope note:** Forge v0.1 is a *data and experience generation engine*, not a reinforcement learning trainer or model-serving platform.

## Data Flow

```text
ScenarioGenerator / Mutator -> ScenarioValidator -> ForgeScenario (wraps MissionConfig)
                                                         |
                                                         v
                                               SimulationKernel (authoritative)
                                                         |
                                                         v
                                  ForgeObservation (compact TacticalContext, immutable)
                                                         |
                                                         v
                                         ForgePolicyRunner (offline policies)
                                                         |
                                                         v
                                 ActionPlan -> Kernel validate/execute -> Outcome
                                                         |
                                                         v
                                RewardModel (hard constraints + soft utility)
                                                         |
                                                         v
                              ExperienceCollector -> DatasetValidator (quarantine)
                                                         |
                                                         v
                           DatasetSplitter (grouped, leakage-safe) -> JSONL export
                                                         |
                                                         v
                                          ForgeStore (SQLite metadata + SHA-256)
```

## Existing Modules Reused (No Duplication)
- `fireline/contracts.py` — `MissionConfig`, `TacticalContext`, `TacticalDirective`, `ActionPlan`, `StrategyMode`, `Coordinate`.
- `fireline/models.py` — `Scenario`, `State`, `BurnState`, `Unit`, `wind_components`.
- `fireline/kernel.py` — `SimulationKernel` (single authoritative owner of simulation state, invariants, and tick commit).
- `fireline/agents.py` — `fleet`, `plan_for_policy`, `validate_action_plan`, `execute_action_plan`.
- `fireline/application/adapters.py` — `mission_config_to_scenario`, `contract_plan_to_model_plan`.
- `fireline/intelligence/` — `build_tactical_context`, `heuristic_risk_map`, `build_action_plan`.
- `fireline/adaption/` — `TacticalReasoner`, `AdaptionClient(offline_mode=True)`, `scrub_secrets`.

## Module Responsibilities (`fireline/forge/`)
- `errors.py` — typed exception hierarchy.
- `config.py` — `ScenarioFamily`, `DifficultyLevel`, `DatasetFormat`, `RewardConfig`, `SplitConfig`, `RolloutConfig`, `ForgeConfig`.
- `scenario.py` — `ForgeScenario` (composition over `MissionConfig`) + `WindShiftEvent`, `FirebreakSegment`, `ResourceSpec`, `TerrainSpec`, `MutationProvenance`.
- `scenario_validator.py` — pre-simulation bounds, overlap, reference, and kernel cross-validation.
- `scenario_generator.py` — seeded procedural generator across 15 scenario families.
- `scenario_mutator.py` — controlled reproducible mutation engine preserving constraints and lineage.
- `observation_builder.py` — compact immutable `ForgeObservation` envelope (never exposes raw 64×64 grids).
- `policy_runner.py` — unified runner for built-in (`freeburn`, `greedy`, `risk_aware`, `deterministic_optimized`, `adaption_guided`) and external policies.
- `rollout.py` — executes policies on `SimulationKernel`, handles wind shifts, firebreak resistance, outcome horizon lag, checkpoints, and early termination.
- `reward.py` — explicit-unit utility model separating hard safety/feasibility constraints from soft utility terms.
- `experience.py` — versioned `ExperienceRecord` schema connecting Observation → Directive → Action → Outcome.
- `collector.py` — deduplicating collector preserving labeled negative/rejected examples.
- `dataset_validator.py` — schema/NaN/Inf/coord/tick/provenance validator with quarantine and SHA-256 audit report.
- `dataset_splitter.py` — grouped deterministic splitter (`root_scenario` or `scenario_family`) with leakage assertions.
- `dataset_builder.py` — exports 5 deterministic JSONL formats (plus optional Parquet when `pyarrow` is installed).
- `provenance.py` — SHA-256 hashing, manifest creation, and secret redaction.
- `metrics.py` — mean, median, std, min, max, and 95% CI (only when `n >= 5`).
- `storage.py` — atomic JSON/JSONL writes + SQLite metadata registry with resume support.
- `experiment.py` — matched-scenario multi-policy `ExperimentRunner` with optional `ProcessPoolExecutor`.
- `cli.py` / `__main__.py` — full CLI entry point (`python -m fireline.forge`).

## Repository Audit Difference Noted
During the initial audit on `main` (`364a905`), `tests/test_kishanth.py::test_end_to_end_reproducible_and_mission_demo` was already failing (`56 passed, 1 failed`) because Dharshan's physics stabilization (`4a639f2`) changed spread speed relative to that legacy test assertion. Forge itself does not modify or break any existing modules.
