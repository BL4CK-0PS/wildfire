# FIRELINE Forge v0.1 — Dataset Pipeline & Leakage Prevention

## Export Formats
All exports are deterministic JSONL sorted by `experience_id`. Optional Parquet export activates automatically when `pyarrow` is installed (currently not installed in the offline venv; Forge cleanly exports JSONL and notes it in the manifest).

1. `raw_experience` — full `ExperienceRecord` JSONL.
2. `supervised_instruction` — `prompt` / `completion` pairs (only `is_supervised_target=True`; concise rationale inside the validated directive JSON, **zero fabricated chain-of-thought**).
3. `observation_action` — compact observation, directive, planned/executed actions, outcomes, and reward.
4. `preference` — matched `(scenario_id, tick)` `chosen` vs `rejected` directive pairs ranked by feasibility first, then utility margin.
5. `evaluation` — episode-level metrics, reward breakdown, and constraint flags.

## Validation & Quarantine
`validate_experiences()` checks:
- Non-finite floats (`NaN`, `Inf`).
- Required fields & Pydantic schema compliance.
- Schema version match (`0.1.0`).
- Duplicate `experience_id` detection.
- Coordinate bounds (`[0, 63]`).
- Provenance completeness (`scenario_hash`, `root_scenario_id`).
- Directive/observation tick consistency.

Invalid records are **never silently dropped** — they are emitted to `quarantined.jsonl` with reasons and summarized in `audit_report.json` alongside family, policy, and difficulty distributions plus a SHA-256 `dataset_sha256`.

## Leakage-Safe Grouped Splitting
Default `70% / 15% / 15%` split uses deterministic SHA-256 hash ranking of group keys:
- `group_by="root_scenario"` (default): keeps every base scenario, all of its mutations, all policies, and all ticks in the exact same split.
- `group_by="scenario_family"`: holds out entire scenario families for out-of-distribution testing.

`verify_no_leakage()` asserts zero overlap across `train`, `val`, and `test` for group keys, `root_scenario_id`, and (under `root_scenario` grouping) `scenario_seed`. Any violation raises `DatasetLeakageError`.
