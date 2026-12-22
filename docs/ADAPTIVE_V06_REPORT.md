# FIRELINE Adaptive Intelligence v0.6 — Continuous Tactical Objective Learning Report

## 1. Executive Summary & Final Verdict: **`REJECT`** (`risk_aware` Remains Champion, Ceiling Broken!)

Replacing the coarse discrete `(flank_containment-locked, single sector, 3-way resource_mode, dead task)` action space with the contract-native continuous representation used by `adaption_guided` (`StrategyMode` + normalized `ObjectiveWeights` simplex + top-3 `priority_sectors` + top-2 unburned `priority_assets`) **decisively broke the v0.1–v0.5 neural performance ceiling**:

- **First learned policy in THE FIRELINE to beat `risk_aware` on ALL 4 primary outcomes on an untouched `n=500` benchmark (`base_seed=1100000`, `3,500` real-kernel episodes, `0` overlaps vs all 17 prior bands):**
  - `v06_teacher_bc`: **`299.44 ha`** vs `301.37 ha` (`−1.92 ha`, med `200.5` vs `207.5`), **`0.9695`** vs `0.9683` survival (**`34` vs `36` asset losses**), **`−255.74`** vs `−256.49` utility (**`+0.75`**), **`0.024`** vs `0.030` HVR, `0` rejections, `0` fallbacks.
- **Every continuous v0.6 policy (`v06_teacher_bc`, `v06_teacher_ppo`, `v06_scratch`) beat BOTH old discrete models (`foundry_learned`, `v05`):**
  - `v06_teacher_bc − v05`: **`+4.64`** utility, **`+0.0038`** survival (`34` vs `39` losses), **statistically significantly LESS water (`−6.80`, `p=0.0140`) and FEWER drops (`−0.50`, `p=0.0004`)**.
  - `wind_driven_wildfire` regression collapsed from `−47.28` (`v03`) / `−37.99` (`v05`) to **`−0.56` (`v06_teacher_bc`)**.
- **Why `risk_aware` remains champion:**
  1. Numeric promotion gate **`REJECTED` (`6/7` passed)** — missed **only** `worst_family_regression` (`conflicting_tactical_objectives: −54.72` vs `>= −50.0`).
  2. Paired 95% CIs vs `risk_aware` still overlap zero (utility CI95 `[−6.80, +8.25]`, `p=0.846`; burned `p=0.448`; survival `p=0.780`), while using **`+19.23` more water (`+1.28` drops, `p<10⁻⁵`)** and `2.752 ms` vs `0.462 ms` latency.

---

## 2. Root Architectural Discovery (`adaption_guided` Audit)
Collecting `1,680` real decisions from `DeterministicTacticalPolicy` ([manifest.json](file:///home/ir0k/Projects/ootyhack/artifacts/foundry/continuous_teacher_v06/manifest.json), `0` quarantined, `0` root overlap) revealed why every prior learned model stalled:
- **`adaption_guided` strategy distribution:** **`head_fire`: `77.0%` (`1,294`)**, `flank_containment`: `15.2%` (`256`), `asset_protection`: `7.7%` (`130`).
- **Prior Foundry/v03/v05 models** were trained from `risk_aware` (which emits constant `flank_containment`), locking strategy entropy near `0.03` and starving downwind head attack.
- **`adaption_guided` has now led `risk_aware` on ALL THREE independent `n=500` confirmatory bands (`1,500` scenarios total):**
  - `500k`: `317.32 ha / 0.9740 surv / −270.73 util` (vs `RA`: `319.96 / 0.9730 / −274.48`)
  - `900k`: `307.10 ha / 0.9702 surv / −263.10 util` (vs `RA`: `310.01 / 0.9678 / −265.62`)
  - `1100k`: `299.01 ha / 0.9708 surv / −254.93 util` (vs `RA`: `301.37 / 0.9683 / −256.49`, **`32` vs `36` losses**)

---

## 3. Implementation & Checkpoints
- **Module:** [continuous_policy.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/continuous_policy.py) (`ContinuousObjectiveActorCritic`, `84,531` params, `LayerNorm+GELU` actor + `[256, 128]` unit-loss critic, `decode_continuous_to_directive()`, `validate_continuous_action()`, `ContinuousInferenceAdapter` with safe `risk_aware` fallback, `collect_adaption_teacher_dataset()`, `supervised_warmstart_continuous()`, `train_continuous_ppo()`). Zero changes to `SimulationKernel` or `fireline.contracts`.
- **Teacher Dataset:** [artifacts/foundry/continuous_teacher_v06/](file:///home/ir0k/Projects/ootyhack/artifacts/foundry/continuous_teacher_v06/) (`train.jsonl`: `1,344`, `val.jsonl`: `336`, `quarantined.jsonl`: `0`, SHA-256 verified in `manifest.json`).
- **Tests:** [test_adaptive_v06.py](file:///home/ir0k/Projects/ootyhack/tests/test_adaptive_v06.py) — full Adaptive suite (`v0.1–v0.6`): **`23 passed in 8.10s`**.
- **Checkpoints (SHA-256 verified unchanged during eval):**
  - `v06_teacher_bc`: `18a24d309690ef496b8136d9ff9d7b6f212e9a8c7ecd75fe49cadd11a8c5c15c` (`99.82%` train strategy acc, `0.0096` weight MAE, `75.12%` top-1 sector acc)
  - `v06_scratch_best`: `7b666ff3a0bcde656ce7d1b045758e312548e8a22952d753558ddd1a0d026384`
  - `v06_teacher_ppo_best`: `67203fb799516aeb27b168a1902d6f106ac52be1c2f0816b192b1da18b59ce56` (`ev_mean=0.2203`, `ev_max=0.8018`)

---

## 4. Dev Benchmark (`n=100`, `base_seed=1040000`, `steps=28`)
Artifact: [v06_dev_report_n100.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v06/v06_dev_report_n100.json).

| Policy | Mean Burned (ha) | Med (ha) | Survival | Mean Utility | Cat. | Drops | Water | HVR | Lat (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v06_teacher_bc`** | **274.82** | 170.5 | **0.9833** | **−211.54** | **3** | 7.80 | 196.3 | 0.040 | 2.875 |
| `risk_aware` | 281.29 | 177.5 | 0.9800 | −214.36 | **3** | **6.42** | **173.4** | 0.040 | **0.472** |
| `adaption_guided` | 275.10 | 172.5 | 0.9767 | −214.77 | 4 | 7.87 | 198.3 | 0.030 | 1.334 |
| `v06_scratch` | 277.24 | **170.0** | 0.9767 | −217.19 | 5 | 8.11 | 197.6 | 0.040 | 2.876 |
| `v06_teacher_ppo` | 276.37 | 171.5 | 0.9733 | −219.39 | 5 | 7.92 | 198.2 | 0.030 | 2.881 |
| `v03` | 281.18 | 182.5 | 0.9600 | −229.93 | 9 | 8.05 | 198.9 | 0.020 | 3.100 |
| `foundry_learned` | 280.78 | 184.5 | 0.9600 | −230.31 | 7 | 8.10 | 199.0 | 0.020 | 0.536 |
| `v05` | 285.30 | 178.5 | 0.9567 | −236.59 | 9 | 8.15 | 199.6 | 0.020 | 3.124 |

---

## 5. Untouched Final Confirmatory Benchmark (`n=500`, `base_seed=1100000`, `steps=28`)
Artifacts: [confirmatory_report_n500.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v06_confirmatory/confirmatory_report_n500.json), [episodes_n500.jsonl](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v06_confirmatory/episodes_n500.jsonl). `0` overlaps vs all 17 prior bands; `553.92 s`.

| Policy | Mean Burned (ha) | Med (ha) | Survival | Mean Utility | Cat. | Drops | Water | Rej | HVR | Lat (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adaption_guided` | **299.01** | 202.5 | **0.9708** | **−254.93** | **32** | 8.48 | 210.1 | 0.000 | 0.026 | 1.371 |
| **`v06_teacher_bc`** | 299.44 | **200.5** | 0.9695 | −255.74 | 34 | 8.29 | 206.4 | 0.000 | 0.024 | 2.752 |
| `risk_aware` (champion) | 301.37 | 207.5 | 0.9683 | −256.49 | 36 | **7.00** | **187.2** | 0.000 | 0.030 | **0.462** |
| `v06_teacher_ppo` | 300.08 | 202.5 | 0.9688 | −257.17 | 34 | 8.31 | 206.9 | 0.000 | 0.024 | 2.751 |
| `v06_scratch` | 301.25 | **200.5** | 0.9668 | −257.87 | 35 | 8.43 | 203.8 | 0.000 | 0.022 | 2.765 |
| `foundry_learned` | 300.07 | 201.0 | 0.9650 | −259.43 | 41 | 8.46 | 207.2 | 0.000 | 0.024 | 0.464 |
| `v05` | 300.19 | 202.5 | 0.9657 | −260.39 | 39 | 8.79 | 213.2 | 0.000 | **0.020** | 2.959 |

- **Paired `v06_teacher_bc − risk_aware` (`10,000` bootstrap resamples):**
  - `burned_area_ha`: `−1.92 ha` (CI95 `[−6.92, +2.98]`, `p=0.448`)
  - `asset_survival`: `+0.0012` (CI95 `[−0.0047, +0.0070]`, `p=0.780`)
  - `total_utility`: `+0.75` (CI95 `[−6.80, +8.25]`, `p=0.846`)
  - `resource_drops` / `water`: `+1.28` / `+19.23` (`p<10⁻⁵`)
- **Paired `v06_teacher_bc − v05`:** utility `+4.64` (`p=0.173`), survival `+0.0038` (`p=0.253`), **drops `−0.50` (`p=0.0004`)**, **water `−6.80` (`p=0.0140`)**.
- **Worst 3 families (`v06_teacher_bc − risk_aware`):** `conflicting_tactical_objectives` (**`−54.72`**), `fire_containment_failure` (`−14.25`), `limited_resource` (`−1.15`).
- **Best 3 families:** `residential_asset_protection` (**`+17.69`**), `baseline_wildfire` (`+15.47`), `wind_shift` (`+12.33`).
- **Promotion Gate (`artifacts/forge/forge.sqlite3`):** **`REJECTED`** (`6/7` passed; only failure: `conflicting_tactical_objectives: −54.72 < −50.0`).

---

## 6. Recommended Next Step (v0.7)
1. **Fix `conflicting_tactical_objectives` (`−54.72`):** Oversample/enrich the `adaption_guided` teacher dataset specifically with `conflicting_tactical_objectives` and `fire_containment_failure` scenarios (`n=500+` teacher episodes) and verify on a fresh `n=500` band.
2. **Test `adaption_guided` directly as a deterministic champion candidate** — it outperformed `risk_aware` on **all three independent `n=500` bands (`1,500` scenarios)**!
3. **Add `v06` batch/ONNX or TorchScript inference optimization** if production latency needs to drop from `2.75 ms` toward `0.5 ms`.
