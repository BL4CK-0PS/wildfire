# Data Audit, Risk Model Evaluation & Benchmark Methodology

Owner: **Kishanth**  
Artifacts: `artifacts/data_audit.json`, `artifacts/risk_evaluation.json`, `artifacts/benchmark_kishanth.json`, `artifacts/benchmark_kishanth.csv`, `artifacts/adaption_trace.json`, `artifacts/mission_adaptation_demo.json`, `artifacts/run_manifest.json`

## 1. Canonical 64×64 Grid Convention

| Property | Convention |
|---|---|
| Grid size | `64 × 64` cells (`100 m × 100 m` = `1.0 ha/cell`) |
| Row axis | North → South increasing (`0 = north`, `63 = south`) |
| Col axis | West → East increasing (`0 = west`, `63 = east`) |
| Wind direction | Clockwise from north toward-vector (`0=N, 90=E, 180=S, 270=W`), matching `fireline/physics.py` |
| External tick | `10 minutes` (`4` internal physics substeps in default config) |
| Channels | `fuel` `float32 [0,1]`, `moisture` `float32 [0.05,0.80]`, `elevation` `float32 finite`, `firebreak` `bool`, `valid_mask` `bool` |

## 2. Data Pipeline & Audit (`artifacts/data_audit.json`)

The audit pipeline never silently drops records. Exercised on `generate_synthetic_records(seed=7, inject_anomalies=True)`:
- **Total input records:** `4100`
- **Valid records loaded:** `4093` (`99.93%` observed grid coverage)
- **Quarantined records:** `7` (`2` duplicates, `3` missing/NaN/Inf values, `2` out-of-bounds coordinates)
- **Clipped records:** `2` (physical domain enforcement with warning)
- **Imputed cells:** `3` (channel-median fill; explicitly marked `False` in `valid_mask`)
- **Provenance:** `synthetic_benchmark`, SHA-256 recorded, `real_world_validated: false`.

## 3. Risk Forecast Evaluation (`artifacts/risk_evaluation.json`)

- **Split strategy:** Strict **incident & spatial holdout** (train incidents `[101, 102, 103, 104]` → test incidents `[201, 202]`, `23,004` unseen unburned cells, **zero cell or incident overlap**).
- **LightGBM note:** `lightgbm` is not installed in the offline venv; `LogisticRiskModel` (pure NumPy, L2-regularized) provides the offline baseline.

| Model | PR-AUC | Brier | IoU @ 0.35 | F1 @ 0.35 | ECE | Pred/Obs Area Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `logistic_risk_numpy_v1` | **0.3140** | 0.0147 | **0.1577** | **0.2725** | **0.0074** | 1.243 |
| `heuristic_front_baseline` | 0.2768 | 0.0147 | 0.0521 | 0.0990 | 0.0094 | 0.487 |
| `random_baseline` | 0.0188 | 0.3335 | 0.0187 | 0.0368 | 0.4832 | 27.463 |

Learned standardized weights confirm physically coherent drivers: `wind_aligned_pressure (+0.3047)`, `log_dist_active (-0.2947)`, `active_nbr_pressure (+0.1251)`, `slope_advantage (+0.1083)`, `fuel (+0.0540)`, `dryness (+0.0107)`.

## 4. Controlled Multi-Seed Policy Benchmark (`artifacts/benchmark_kishanth.json`)

All 5 policies were executed on the **exact same audited initial state, wind/moisture config, suppression fuel factor, and matched seeds `(7, 11, 19, 23, 31)`** (`steps=36`).

| Policy | Mode | Median Burned (ha) | Median Asset Survival | Median Drops | Median Firebreaks | Median Runtime (ms) |
|---|---|---:|---:|---:|---:|---:|
| `freeburn` | `baseline_legacy` | 3244.0 | 0.000 | 0.0 | 0.0 | 113.5 |
| `greedy` | `baseline_legacy` | 3244.0 | 0.000 | 2.0 | 0.0 | 130.2 |
| `risk_aware` | `baseline_legacy` | 3244.0 | 0.000 | 2.0 | 0.0 | 117.3 |
| `deterministic_optimized` | `offline_fallback` (fixed flank) | **3213.0** | 0.000 | 12.0 | 22.0 | 443.6 |
| `adaption_guided` | `offline_fallback` (dynamic) | 3222.0 | **0.333** | 7.0 | 13.0 | 435.6 |

## 5. Honest Limitations

1. **Synthetic data only:** All terrain, fuel, moisture, and incident datasets are synthetic CA benchmarks; no real-world wildfire telemetry accuracy claim is made.
2. **Offline Adaption run:** `ADAPTION_API_KEY` was not configured in this environment, so `adaption_guided` exercised the verified `offline_fallback` path. Hosted inference acceptance, rejection, timeout, and secret-scrubbing paths are unit-tested with stubs and ready for live activation once `ADAPTION_API_KEY` is exported.
3. **Reference physics kernel:** Uses the unmodified stochastic CA in `fireline/physics.py` (not a validated Rothermel/WFDS model). Do not use for real emergency response.
4. **Heuristic optimizer:** Uses deterministic multi-objective frontier scoring and greedy constrained assignment, not exact MILP or formal MPC.
5. **Small seed sample:** 5 matched seeds are reported with median/min/max/IQR; expand seed count for formal confidence intervals.
