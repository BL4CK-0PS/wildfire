# FIRELINE Foundry v0.1 — Evaluation & Candidate Promotion

## Simulation Evaluation Protocol
Every candidate is evaluated through the **authoritative `SimulationKernel`** on a **disjoint held-out scenario batch** (default seed band `90000+`, zero overlap with Forge training/validation seeds). Policies compared on matched scenarios:
- `freeburn`, `greedy`, `risk_aware` (current champion), `adaption_guided`, and `foundry_learned`.

Reports: mean, median, std, min/max, worst-case burned area, `ci95` (when `n >= 5`), paired deltas (`candidate - champion`) with win rates, action feasibility, rejection rate, fallback rate, inference latency, and generalization slices by `family` and `difficulty`.

## Promotion Gate (`evaluate_promotion`)
A candidate is **REJECTED** if **any** check fails:
1. `min_eval_scenarios` (`>= 30`)
2. `val_sector_macro_f1` (`>= 0.10`)
3. `action_feasibility_rate` (`>= 0.95`)
4. `hard_violation_rate` (`<= 0.05`)
5. `fallback_rate` (`<= 0.05`)
6. `avg_inference_latency_ms` (`<= 25.0 ms`)
7. `asset_survival_vs_champion` (no regression allowed by default)
8. `burned_area_vs_champion` (must be `<= champion`)
9. `utility_vs_champion` (must be `>= champion`)

All models, evaluations, promotions, and rejections are recorded in SQLite (`foundry_models`, `foundry_promotions`) inside the existing `artifacts/forge/forge.sqlite3` database.

## Verified GPU Benchmark Results (`mdl_a0e452261e55`, RTX 3050 CUDA)
- **Dataset:** `exp_foundry_train_2000_n120` (`1,055` train / `219` val / `224` test `risk_aware` decisions, `0` quarantined, `leakage_verified: true`).
- **Training:** `device="cuda"`, `best_epoch=9 / 17`, `val_loss_best=1.5125`, `duration=1.106 s`, `val_sector_acc=0.7945` (`macro-F1=0.4441`), `val_task_acc=0.9954`.
- **Held-out 120 scenarios (`base_seed=90000`, `steps=28`, disjoint from training):**

| Policy | Mean Burned (ha) | Median Burned (ha) | Asset Survival | Mean Utility | Drops | Feasibility | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `risk_aware` (champion) | **303.29** | **226.0** | **0.9667** | **-260.05** | 7.59 | 1.0000 | 0.467 |
| `greedy` | 310.60 | 227.5 | 0.9611 | -268.62 | **6.83** | 1.0000 | 0.449 |
| `foundry_learned` (`mdl_a0e452261e55`) | 328.97 | 234.0 | 0.9639 | -292.91 | 12.17 | 1.0000 | 0.504 |
| `adaption_guided` | 332.55 | 237.5 | 0.9639 | -295.96 | 12.46 | 1.0000 | 1.172 |
| `freeburn` | 347.27 | 263.5 | 0.9611 | -286.20 | 0.00 | 0.0000 | 0.037 |

- **Promotion decision:** **REJECTED** (passed `6/9` checks; failed survival `-0.0028`, burned `+25.68 ha`, utility `-32.86`). `risk_aware` remains champion.

## Verified v0.2 Benchmark Results (`mdl_a0e452261e55` + Action-Fidelity Fix, Zero Retraining)
Re-evaluating the **exact same** `mdl_a0e452261e55` checkpoint after fixing [optimizer.py](file:///home/ir0k/Projects/ootyhack/fireline/intelligence/optimizer.py) (authoritative `UNIT_SPECS` costs, fire-front-grounded candidates, `_asset_alignment`, same-task separation; see [ADAPTIVE_V02_AUDIT.md](file:///home/ir0k/Projects/ootyhack/docs/ADAPTIVE_V02_AUDIT.md)):
- **Held-out 120 scenarios (`base_seed=90000`, `steps=28`, [eval_report_v02_final.json](file:///home/ir0k/Projects/ootyhack/artifacts/foundry/eval_report_v02_final.json)):**

| Policy | Mean Burned (ha) | Median Burned (ha) | Asset Survival | Mean Utility | Drops | Hard Viol. | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `greedy` | **307.63** | **228.5** | 0.9639 | -258.79 | **5.78** | 0.033 | 0.464 |
| `foundry_learned` (`mdl_a0e452261e55`) | 307.74 | 232.5 | 0.9639 | -263.49 | 7.73 | 0.050 | 0.599 |
| `adaption_guided` | 309.24 | 240.5 | **0.9750** | **-255.44** | 7.25 | 0.058 | 1.450 |
| `risk_aware` (champion) | 310.76 | 236.5 | 0.9667 | -262.53 | 6.62 | 0.058 | 0.488 |
| `freeburn` | 356.70 | 275.0 | 0.9590 | -300.54 | 0.00 | 0.008 | 0.038 |

- **Paired vs champion:** burned **`-3.02 ha`** (median `0.00`, CI95 `[-13.99, +7.95]`, lower `46.7%` vs `40.0%`), survival `-0.0028`, utility **`-0.96`** (median `0.00`, CI95 `[-15.40, +13.48]`), drops `+1.11`, fallback/rejection `0.000`.
- **Promotion decision:** **REJECTED** (passed burned area `-3.02 ha`, feasibility `1.0`, safety `0.050`, fallback `0.0`, latency `0.599 ms`, val macro-F1 `0.4441`; narrowly failed survival `-0.0028` and utility `-0.96`). `risk_aware` remains champion.

## Known Limitations
1. Supervised imitation learning cannot automatically surpass its teacher without broader data, better action representations, or future offline/online RL.
2. Uses the stabilized stochastic CA in `fireline/physics.py` (not a validated real-world wildfire simulator).
3. `risk_aware` sets a constant `directive.strategy = "flank_containment"`, so learning richness comes mainly from the `primary_sector`, `primary_task`, and `priority_asset_idx` heads.
