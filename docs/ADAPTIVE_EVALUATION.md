# FIRELINE Adaptive Intelligence v0.1 — Evaluation & Promotion

`evaluate_adaptive_policies()` compares `freeburn`, `greedy`, `risk_aware` (champion), `adaption_guided`, and `adaptive_ppo` on matched held-out Forge scenarios (default seed band `120000+`, zero overlap with Forge/Foundry training seeds).

Promotion gate (`evaluate_adaptive_promotion`) rejects candidates failing any check:
- `min_eval_scenarios >= 50`
- No regression in `asset_survival` vs champion
- `invalid_action_rate <= 0.02`
- `safety_violation_rate <= 0.05`
- `utility_improvement >= 0.0`
- `burned_area_vs_champion <= 0.0 ha`
- Worst per-family utility regression `>= -50.0`

## Verified GPU Benchmark Results (`ppo_gpu_v01`, RTX 3050 CUDA)
- **Runtime:** Python `3.14.10`, PyTorch `2.16.0+cu132`, CUDA `13.2`, `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6.11 GB`).
- **Training:** `25` updates × `128` steps (`235` episodes, `35.44 s`, `device="cuda"`), `entropy=5.37`, `approx_kl=0.00134`, `explained_variance=0.0028` (early baseline — critic still underfit due to high return variance across 15 families).
- **Held-out 100 scenarios (`base_seed=120000`, `steps=28`, disjoint from training):**

| Policy | Mean Burned (ha) | Median Burned (ha) | Asset Survival | Mean Utility | Drops | Rejection Rate | Hard Viol. | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `risk_aware` (champion) | **276.64** | 176.5 | 0.9633 | -237.28 | 7.18 | 0.0000 | 0.020 | 0.450 |
| `greedy` | 280.01 | **170.0** | **0.9667** | **-236.70** | **6.74** | 0.0000 | 0.030 | 0.431 |
| `adaption_guided` | 310.44 | 199.0 | **0.9667** | -275.75 | 12.13 | 0.0000 | 0.010 | 1.124 |
| `adaptive_ppo` (`ppo_gpu_v01`) | 315.01 | 199.5 | 0.9633 | -278.51 | 10.95 | 0.0000 | 0.030 | 2.661 |
| `freeburn` | 327.66 | 213.0 | 0.9567 | -274.64 | 0.00 | 0.0000 | 0.010 | 0.035 |

- **Notable family wins vs champion:** `spotting_and_secondary_ignition` (**+41.91** utility), `fire_containment_failure` (**+7.49** utility). Worst regression: `wind_driven_wildfire` (**-111.48** utility).
- **Promotion decision:** **REJECTED** (passed `4/7` checks: scenarios, survival tie `0.9633`, rejection `0.0`, safety `0.03`; failed utility `-41.23`, burned `+38.37 ha`, worst family `-111.48`). `risk_aware` remains champion.

## Verified v0.2 Benchmark Results (`ppo_gpu_v02` + Action-Fidelity Fix, Final)
See full root-cause audit in [ADAPTIVE_V02_AUDIT.md](file:///home/ir0k/Projects/ootyhack/docs/ADAPTIVE_V02_AUDIT.md).
- **Training:** `30` updates × `128` steps (`297` episodes, `48.82 s`, `device="cuda"`), `SmoothL1` scaled critic + separated actor/critic grad clipping; `grad_norm_actor=1.569`, `grad_norm_critic=0.099`, `explained_variance` peaked at `0.1555` (update 16) then `−0.0001` (update 30), `entropy=5.412`.
- **Held-out 100 scenarios (`base_seed=120000`, `steps=28`, final [optimizer.py](file:///home/ir0k/Projects/ootyhack/fireline/intelligence/optimizer.py)):**

| Policy | Mean Burned (ha) | Median Burned (ha) | Asset Survival | Mean Utility | Drops | Rejection Rate | Hard Viol. | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `risk_aware` (champion) | **255.15** | **174.5** | **0.9767** | **-199.76** | 6.70 | 0.0000 | 0.040 | 0.439 |
| `greedy` | 255.96 | 175.0 | **0.9767** | -200.53 | **6.48** | 0.0000 | 0.040 | 0.414 |
| `adaption_guided` | 260.48 | 175.5 | 0.9733 | -210.46 | 7.52 | 0.0000 | 0.040 | 1.246 |
| `adaptive_ppo` (`ppo_gpu_v02`) | 266.37 | 186.0 | 0.9667 | -220.72 | 8.08 | 0.0000 | 0.020 | 2.728 |
| `freeburn` | 300.62 | 207.0 | 0.9700 | -233.59 | 0.00 | 0.0000 | 0.010 | 0.036 |

- **Paired vs champion:** burned `+11.22 ha` (median `0.00`, CI95 `[+1.95, +20.49]`), survival `-0.0100`, utility `-20.96` (median `-1.94`, CI95 `[-36.33, -5.59]`), drops `+1.38`.
- **Promotion decision (`eval_report_ppo_gpu_v02_final.json`):** **REJECTED** (`3/7` passed: scenarios, rejection `0.0`, safety `0.020`; failed survival, utility, burned area, worst family `spotting_and_secondary_ignition: -132.53`). `risk_aware` remains champion.

## Verified v0.3 Teacher-Guided Results (`adaptive_v03_teacher_guided_best`)
See full report in [ADAPTIVE_V03_REPORT.md](file:///home/ir0k/Projects/ootyhack/docs/ADAPTIVE_V03_REPORT.md).
- **Training:** `50` updates × `128` steps (`535` balanced episodes, `106.57 s`, RTX 3050 CUDA), `bc_init_teacher_aux` from `mdl_a0e452261e55` (`0.0` max logit diff / `1.0` agreement), `family_scaled` advantage norm; best disjoint validation reward `-35.39` (`218.67 ha`, `0.9778` survival) at update 50.
- **Main held-out `n=100` (`base_seed=120000`, `steps=28`, [eval_report_v03_main.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/eval_report_v03_main.json)):** `ppo_v03` **297.39 ha** (med `195.0`) / **0.9633** surv / **-259.04** util vs `risk_aware` **298.27 ha** (med `203.0`) / **0.9567** surv / **-260.78** util, and vs `ppo_v02` **305.19 ha** / **0.9567** / **-269.46** (statistically significant utility win over `ppo_v02`: **`+10.42`**, CI95 `[+0.07, +20.77]`). `0` invalid actions, `0` fallbacks.
- **Targeted `spotting_and_secondary_ignition` (`n=30`, `base_seed=240000`, [eval_report_v03_spotting.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/eval_report_v03_spotting.json)):** `ppo_v03` `784.60 ha` / **`0.8222` surv** / `-1017.62 util` vs `risk_aware` `767.27 ha` / `0.8000` surv / `-1010.30 util` vs `ppo_v02` `794.33 ha` / `0.8000` surv / `-1054.22 util`.
- **Promotion gate:** Passed `7/7` numeric checks (`worst_family=-36.04 >= -50.0`); **production recommendation: keep `risk_aware` as champion** until a confirmatory `n=300–500` evaluation yields 95% CIs strictly excluding zero.

## Verified v0.4 Confirmatory Evaluation (`n=500`, Final Verdict: **`REJECT`**)
See full report in [ADAPTIVE_V04_REPORT.md](file:///home/ir0k/Projects/ootyhack/docs/ADAPTIVE_V04_REPORT.md) and raw records in [episodes_n500.jsonl](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v04_confirmatory/episodes_n500.jsonl).
- **Confirmatory `n=500` (`base_seed=500000`, `steps=28`, `10,000` paired bootstrap resamples):** `adaptive_v03_teacher_guided_best` **lost significantly** to `risk_aware` on **asset survival** (`−0.0067`, CI95 `[−0.0120, −0.0020]`, `p=0.0164`, `44` vs `35` asset-loss episodes) and **utility** (`−6.58`, CI95 `[−12.74, −0.44]`, `p=0.0373`), with null burned-area diff (`−0.96 ha`, `p=0.649`) and **`+21.83` water / `+1.54` drops** (`p<10⁻⁵`).
- **Numeric gate:** **`REJECTED` (`5/7`)**. **`risk_aware` remains champion.**
- **Key v0.5 lead:** `cand_b_critic` (`critic_hidden_dims=[256, 128]`, `critic_lr=8e-4`, `value_loss_scale_mode="unit"`) lifted critic `explained_variance` **11.6×** (`0.0216 → 0.2513`, max `0.5125`) and was the top learned policy on `n=60` held-out (`272.17 ha`, `−213.40` util).

## Verified v0.5 Confirmatory Evaluation (`n=500`, Final Verdict: **`REJECT`**)
See full report in [ADAPTIVE_V05_REPORT.md](file:///home/ir0k/Projects/ootyhack/docs/ADAPTIVE_V05_REPORT.md) and raw records in [episodes_n500.jsonl](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v05_confirmatory/episodes_n500.jsonl).
- **Training:** `120` updates × `128` steps (`1,198` episodes, `253.24 s`, RTX 3050 CUDA, `9.83 MB` peak VRAM); critic **`explained_variance` mean `0.3897` / max `0.8766`** (**>11×** v0.3), `1.0000` validation survival across all 8 checkpoints, `0` invalid/fallback actions.
- **Untouched confirmatory `n=500` (`base_seed=900000`, `2,500` episodes, `0` overlaps vs all 13 prior bands):** `v05` **310.23 ha** / **0.9652** surv / **−271.95** util (`40` cat. losses, `210.3` water) vs `risk_aware` **310.01 ha** / **0.9678** surv / **−265.62** util (`37` losses, `185.7` water) vs `adaption_guided` **307.10 ha** / **0.9702** surv / **−263.10** util (`37` losses).
- **Paired `v05 − risk_aware`:** burned `+0.22 ha` (`p=0.915`), survival `−0.0027` (`p=0.451`), utility **`−6.34`** (CI95 `[−12.67, −0.19]`, **`p=0.0440`**), water **`+24.65`** (`p<10⁻⁵`).
- **Numeric gate:** **`REJECTED` (`4/7`)**. **`risk_aware` remains champion.** Key diagnosis across `n=1,000` confirmatory scenarios: all 3 neural policies (`foundry`, `v03`, `v05`) plateau at the same coarse `(strategy, 4×4 sector, 3-mode)` action-space ceiling.

## Verified v0.6 Continuous Tactical Objective Results (`n=500`, Ceiling Broken!)
See full report in [ADAPTIVE_V06_REPORT.md](file:///home/ir0k/Projects/ootyhack/docs/ADAPTIVE_V06_REPORT.md), teacher dataset [manifest.json](file:///home/ir0k/Projects/ootyhack/artifacts/foundry/continuous_teacher_v06/manifest.json), and confirmatory records [episodes_n500.jsonl](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v06_confirmatory/episodes_n500.jsonl).
- **Breakthrough:** Replacing the coarse discrete action space with contract-native continuous `ObjectiveWeights` + dynamic `StrategyMode` (`head_fire: 77%`) + top-3 `priority_sectors` + top-2 `priority_assets` broke the v0.1–v0.5 ceiling — **`v06_teacher_bc` is the first learned policy to beat `risk_aware` on all 4 primary outcomes on an untouched `n=500` benchmark (`base_seed=1100000`):**
  - `v06_teacher_bc`: **299.44 ha** (med `200.5`) / **0.9695** surv / **−255.74** util (`34` losses, `206.4` water, `0.024` HVR, `0` rej/fallback) vs `risk_aware`: **301.37 ha** / **0.9683** surv / **−256.49** util (`36` losses, `187.2` water, `0.030` HVR) vs `v05`: `300.19 ha` / `0.9657` / `−260.39` (`39` losses, `213.2` water).
- **Significant efficiency gain vs `v05`:** **`−6.80` water (`p=0.0140`)**, **`−0.50` drops (`p=0.0004`)**, `+4.64` utility, `+0.0038` survival. `wind_driven_wildfire` regression dropped from `−37.99` to **`−0.56`**.
- **Promotion gate:** **`REJECTED` (`6/7` passed)** — missed only `worst_family_regression` (`conflicting_tactical_objectives: −54.72 < −50.0`), and paired CIs vs `risk_aware` overlap zero (`p=0.846` util). **`risk_aware` remains champion.** Note `adaption_guided` has led `risk_aware` on **all three independent `n=500` bands (`500k`, `900k`, `1100k`)**.
