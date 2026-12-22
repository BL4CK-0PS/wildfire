# Foundry v0.1 Evaluation Report — `mdl_a0e452261e55`

- **Model version:** `foundry_mlp_v0.1` (imitation learning, NOT reinforcement learning)
- **Teacher policy:** `risk_aware`
- **Champion baseline:** `risk_aware`
- **Promotion decision:** **REJECTED**
- **Rationale:** Candidate mdl_a0e452261e55 rejected (3/9 checks failed): asset_survival_vs_champion: Candidate survival=0.9639 vs champion=0.9667 (delta=-0.0028).; burned_area_vs_champion: Candidate burned=328.97 ha vs champion=303.29 ha (delta=+25.68 ha).; utility_vs_champion: Candidate utility=-292.91 vs champion=-260.05 (delta=-32.86).

## Dataset & Training Summary
- Train records: `1055` | Val records: `219`
- Training duration: `1.106 s` on `cuda`
- Best epoch: `9 / 17` | Best val loss: `1.51247`

## Held-Out Simulation Benchmark
Matched scenarios: **120** (zero overlap with training scenarios)

| Policy | Mean Burned (ha) | Median Burned (ha) | Asset Survival | Mean Utility | Drops | Feasibility | Rejection Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `adaption_guided` | 332.55 | 237.5 | 0.9639 | -295.96 | 12.46 | 1.0000 | 0.0000 |
| `foundry_learned` | 328.97 | 234.0 | 0.9639 | -292.91 | 12.17 | 1.0000 | 0.0000 |
| `freeburn` | 347.27 | 263.5 | 0.9611 | -286.19 | 0.00 | 0.0000 | 0.0000 |
| `greedy` | 310.60 | 227.5 | 0.9611 | -268.62 | 6.83 | 1.0000 | 0.0000 |
| `risk_aware` | 303.29 | 226.0 | 0.9667 | -260.05 | 7.59 | 1.0000 | 0.0000 |

## Promotion Checks

| Check | Passed | Value | Threshold | Detail |
|---|---|---|---|---|
| `min_eval_scenarios` | **PASS** | `120` | `>= 30` | Evaluated on 120 scenarios (min 30). |
| `val_sector_macro_f1` | **PASS** | `0.4441` | `>= 0.1` | Validation primary_sector macro-F1=0.4441. |
| `action_feasibility_rate` | **PASS** | `1.0` | `>= 0.95` | Action feasibility rate=1.0000. |
| `hard_violation_rate` | **PASS** | `0.0083` | `<= 0.05` | Hard constraint violation rate=0.0083. |
| `fallback_rate` | **PASS** | `0.0` | `<= 0.05` | Inference fallback rate=0.0000. |
| `avg_inference_latency_ms` | **PASS** | `0.5044` | `<= 25.0` | Avg decision latency=0.5044 ms. |
| `asset_survival_vs_champion` | **FAIL** | `-0.0028` | `>= -0.0` | Candidate survival=0.9639 vs champion=0.9667 (delta=-0.0028). |
| `burned_area_vs_champion` | **FAIL** | `25.68` | `<= 0.0 ha` | Candidate burned=328.97 ha vs champion=303.29 ha (delta=+25.68 ha). |
| `utility_vs_champion` | **FAIL** | `-32.86` | `>= 0.0` | Candidate utility=-292.91 vs champion=-260.05 (delta=-32.86). |
