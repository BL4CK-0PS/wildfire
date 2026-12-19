# AI, Adaption AI, Tactical Intelligence & Integration Handoff

Owner: **Kishanth**  
Modules: `fireline/contracts.py`, `fireline/data/`, `fireline/intelligence/`, `fireline/adaption/`, `fireline/evaluation/`

## 1. Architecture Summary

```text
State (read-only) -> build_tactical_context() -> TacticalContext (compact, no raw 64x64 grid)
                                                     |
                                                     v
                                           TacticalReasoner
                                      (Adaption AI / offline fallback)
                                                     |
                                                     v
                                           TacticalDirective (validated)
                                                     |
                                                     v
Risk Map (LogisticRiskModel / heuristic) -> build_action_plan() -> ActionPlan (validated)
                                                                       |
                                                                       v
                                                              execute_action_plan()
```

- **Simulation safety:** Decision services never mutate `State` arrays directly and never call hosted AI inside physics substeps. Planning happens only at external planning windows (`planning_interval=2`).
- **Offline safety:** Core execution runs end-to-end with zero internet connection and zero API keys using `DeterministicTacticalPolicy` and the pure-NumPy `LogisticRiskModel`.
- **Zero extra runtime dependencies:** Uses `numpy` + `pydantic` + Python stdlib (`urllib.request`, `json`, `hashlib`, `re`).

## 2. Adaption AI Integration

Configuration via environment variables only (never hardcoded, committed, or exposed to the frontend):

```bash
export ADAPTION_API_KEY="your-api-key"
export ADAPTION_BASE_URL="https://api.adaptionlabs.ai/v1"
export ADAPTION_MODEL="stack:fireline-tactical"
export ADAPTION_TIMEOUT_S="4.0"
```

### Two Meaningful Roles
1. **Tactical Intelligence (`fireline/adaption/reasoner.py`):** Receives compact `TacticalContext` (active count, burned area, wind, moisture, 4×4 sector summaries, asset threats, unit status, objectives) and emits a structured `TacticalDirective` choosing one of four fixed strategies (`asset_protection`, `head_fire`, `flank_containment`, `resource_conservation`), bounded objective weights, prioritized sectors/assets/cells, planning horizon, and rationale.
2. **Mission Brief Compiler (`fireline/adaption/mission.py`):** Parses natural-language secret mission updates into a bounded `MissionDelta` applied to `MissionConfig`. No `eval`/`exec`, no arbitrary code, no grid resizing, no direct state mutation.

### Optional SDK / Dataset Optimization Workflow
`AdaptionClient.export_training_dataset_manifest()` writes JSONL compatible with the official `adaption` Python SDK (`pip install adaption`). When credits and connectivity are available, upload via `client.datasets.upload_file(...)` and run optimization via `client.datasets.run(...)`.

### Reliability & Security
- Strict Pydantic validation (`extra="forbid"`, enum validation, coordinate bounds `[0, 63]`, weight sum `[0.5, 1.5]`, sector whitelist `S00..S33`).
- Freshness check rejects stale `based_on_state_version` or `based_on_tick`.
- Timeout, network outage, malformed JSON, or invalid directive automatically falls back to `DeterministicTacticalPolicy`.
- `scrub_secrets()` redacts bearer tokens, `api_key=...`, `sk-...`, `adp_...`, and active configured secrets from all trace logs.
- Every benchmark artifact explicitly discloses `adaption_mode: "hosted_adaption"` vs `"offline_fallback"` and `adaption_api_key_present_in_env`.

## 3. Team Integration Handoff

- **Dharshan (`physics.py`, `models.py`, `agents.py`):** Unmodified. `tensors_to_state()` produces exact `fireline.models.State` arrays. `execute_action_plan()` respects `Unit` fields and never reverts `burned` cells.
- **Mithra (`api.py`, `cli.py`):** Unmodified. Import directly from `fireline.contracts`, `fireline.intelligence`, `fireline.adaption`, and `fireline.evaluation` to expose `POST /api/scenarios`, `POST /api/runs`, `GET /api/runs/{id}/metrics`, `GET /api/runs/{id}/comparison`, and mission update endpoints.
- **Harsath (`frontend/`):** Consume `artifacts/benchmark_kishanth.json`, `artifacts/adaption_trace.json`, `artifacts/data_audit.json`, `artifacts/risk_evaluation.json`, and `artifacts/mission_adaptation_demo.json` for real charts, directive history, and audit panels. Never pass `ADAPTION_API_KEY` to the frontend.

## 4. Reproducing Artifacts & Tests

```bash
./venv/bin/python -m fireline.evaluation
./venv/bin/python -m pytest -v
```
