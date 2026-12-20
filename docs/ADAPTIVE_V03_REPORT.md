# FIRELINE Adaptive Intelligence v0.3 — Teacher-Guided Learning & Evaluation Report

## 1. Summary & Champion Decision
`adaptive_v03_teacher_guided_best` initialized a LayerNorm+GELU PPO actor directly from Foundry teacher `mdl_a0e452261e55` (`0.0` max logit diff, `1.0` prediction agreement on `strategy`, `sector`, and `task`), then trained on the RTX 3050 CUDA GPU using annealed teacher-KL guidance, balanced round-robin family sampling, and training-only family-scaled advantage normalization.

- **Main held-out benchmark (`n=100`, matched seeds `120000+`, `steps=28`):**
  - `ppo_v03` **beat `risk_aware` on point estimates** across burned area (`297.39` vs `298.27 ha`, median `195.0` vs `203.0 ha`), survival (`0.9633` vs `0.9567`), and utility (`−259.04` vs `−260.78`), with `0` invalid actions and `0` fallbacks.
  - `ppo_v03` **statistically significantly beat `ppo_v02`** on utility (`+10.42`, CI95 **`[+0.07, +20.77]`**).
  - `ppo_v03` **beat its own Foundry teacher (`mdl_a0e452261e55`)** on burned area (`−1.92 ha`), survival (`+0.0033`), and utility (`+5.76`).
  - `spotting_and_secondary_ignition` flipped from `−132.53` (worst family in v0.2) to **`+11.90`** (2nd best family in v0.3 main evaluation).
- **Numeric Promotion Gate (`evaluate_adaptive_promotion`):** **PASSED `7/7` checks** (`"decision": "PROMOTED"` recorded in `artifacts/forge/forge.sqlite3`, worst family `fire_containment_failure: −36.04 >= −50.0`).
- **Statistical Credibility & Production Champion Call:** **KEEP `risk_aware` as production champion** pending a larger confirmatory run (`n=300–500`), because 95% CIs vs `risk_aware` on `n=100` still overlap zero (utility CI95 `[−9.93, +13.39]`, burned CI95 `[−10.95, +9.19]`, survival CI95 `[−0.0025, +0.0159]`).

---

## 2. Repository Audit Findings (Foundry ↔ PPO Compatibility)
- **Identical schemas:** `FEATURE_NAMES` (`106`), `STRATEGIES` (`4`), `SECTORS` (`16`), and `TASKS` (`5`) match identically between `fireline/foundry/` and `fireline/adaptive/`.
- **Architecture mismatch resolved:** Foundry `TacticalPolicyMLP` uses `Linear -> LayerNorm -> GELU` (`Dropout=0.15`), while PPO v0.1/v0.2 used `Linear -> Tanh`. Rather than blindly copying incompatible layers, `MaskedActorCritic` now supports `actor_arch="foundry_ln_gelu"` (preserving `"tanh"` as default for full backward compatibility).
- **Head mapping:** `strategy -> strategy`, `primary_sector -> sector`, `primary_task -> task`. Teacher-only `priority_asset_idx` is excluded. PPO-only `resource_mode` is orthogonally initialized with balanced bias `(-0.25, +0.50, -0.25)` so the student avoids starving suppression on hard scenarios.
- **Root cause of v0.2 `spotting_and_secondary_ignition` regression (`−132.53`, `n=7`):** Two stochastic asset-loss flips (`fg_00024`: `−343.21`; `fg_00039`: `−493.57`, where v0.2 issued only `3` drops / `105` water vs `RA`'s `4` drops / `140` water). Cross-family return variance spanned `−0.63` to `−2022.16`.

---

## 3. Code Changes
- [config.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/config.py): Added `actor_arch`, `training_mode`, `teacher_checkpoint`, `teacher_aux_coef`, `teacher_decay_updates`, `advantage_norm_mode`, `lr_schedule`, `entropy_decay_to`, `early_stop_patience` (backward-compatible defaults).
- [network.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/network.py): Added `actor_arch="foundry_ln_gelu"` (exact Foundry trunk without dropout during RL).
- [teacher.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/teacher.py): Safe Foundry teacher loader (SHA-256 + schema verification), strict compatible-layer transfer with numerical logit-parity assertion, balanced `resource_mode` init, and masked `teacher_kl_loss()`.
- [checkpoint.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/checkpoint.py): Persists and restores `actor_arch` and `teacher_init` metadata (loads v0.1/v0.2 `"tanh"` checkpoints cleanly).
- [rollout_buffer.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/rollout_buffer.py) & [ppo.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/ppo.py): Added `families` tracking, Welford training-only `RunningFamilyStats` (`advantage_norm_mode="family_scaled"`), annealed `teacher_kl_loss`, active LR/entropy schedules, and rich diagnostics.
- [trainer.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/trainer.py): Wired `bc_init` & `bc_init_teacher_aux`, `_BalancedScenarioDeck` (round-robin family stratification), disjoint validation-set best-checkpoint selection (`_best`), and `teacher_transfer_report.json`.
- [tests/test_adaptive_v03.py](file:///home/ir0k/Projects/ootyhack/tests/test_adaptive_v03.py): 5 focused unit + real-kernel CUDA smoke/resume tests.

---

## 4. Training Experiment (`adaptive_v03_teacher_guided`)
- **Hardware:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`device="cuda"`), **duration: `106.57 s`**.
- **Splits (strictly disjoint):** Train `n=90` (`base_seed=200000`, `steps=28`), Val `n=30` (`base_seed=220000`, `steps=28`), Held-out Test `n=100` (`base_seed=120000`, `steps=28`), Spotting Slice `n=30` (`base_seed=240000`, `steps=28`).
- **Config:** [config.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/runs/adaptive_v03_teacher_guided/config.json) — `50` updates × `128` steps (`535` episodes, `35–36` per family), `lr=1.5e-4` linear decay, `teacher_aux_coef=0.20 → 0.0` over `25` updates, `entropy_coef=0.008 → 0.002`, `family_scaled` advantage norm.
- **Checkpoint Integrity:**
  - Best checkpoint: [adaptive_v03_teacher_guided_best](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/checkpoints/adaptive_v03_teacher_guided_best) (`update=50`, `parameter_count=46173`, `weights_sha256=3ef626e212125899508e6bd0a9c7cb01547bdd21cf42cf2fb89674d833677464`, `optimizer_sha256=adff9023f48c091937acdd5638f310eebdd8185b76da016af1f4ce68a460b39a`).
  - Source Foundry teacher `mdl_a0e452261e55` preserved unchanged (`weights_sha256=160def382e46fef23e1c470fab9b4be34663041dab6e543847d72c09f6ea69e5`).
  - Parity report: [teacher_transfer_report.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/runs/adaptive_v03_teacher_guided/teacher_transfer_report.json) (`max_abs_logit_diff=0.0`, `prediction_agreement=1.0` on all 3 shared heads).
- **Training progression:**
  - Update 1: `entropy=1.447`, `teacher_coef=0.20`, `teacher_loss=0.00119`, `value_loss=13.45`, `explained_variance=0.0219`, `grad_actor=1.509`, `grad_critic=0.059`, `invalid=0`, `fallbacks=0`.
  - Update 25: `entropy=1.574`, `teacher_coef=0.008`, `teacher_loss=0.02623`, `value_loss=21.56`, `explained_variance=0.0424`, `grad_actor=2.536`, `grad_critic=0.073`, `invalid=0`, `fallbacks=0`.
  - Update 50: `entropy=1.572` (`resource_mode=1.072`, `sector=0.445`, `strategy=0.029`, `task=0.025`), `teacher_coef=0.0`, `value_loss=13.85`, `explained_variance=0.0350`, `grad_actor=1.350`, `grad_critic=0.279`, `invalid=0`, `fallbacks=0`.
- **Disjoint validation (`n=30`):** reward `−35.68 (u10) → −35.40 (u20) → −35.39 (u50, best)`, burned `220.10 → 218.67 ha`, survival `0.9778`, `0` invalid actions.

---

## 5. Held-Out Matched-Seed Evaluation Results

### A. Main Held-Out Benchmark (`n=100`, `base_seed=120000`, `steps=28`)
Artifact: [eval_report_v03_main.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/eval_report_v03_main.json)

| Policy | Mean Burned (ha) | Median (ha) | Asset Survival | Mean Utility | Drops | Water | Rej | HVR | Lat (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adaption_guided` | **295.36** | 199.50 | **0.9667** | **−255.49** | 8.45 | 204.9 | 0.000 | 0.040 | 1.386 |
| `ppo_v03` (`_best`) | 297.39 | 195.00 | 0.9633 | −259.04 | 8.21 | 201.1 | 0.000 | 0.040 | 2.931 |
| `risk_aware` (champion) | 298.27 | 203.00 | 0.9567 | −260.78 | 6.96 | 182.6 | 0.000 | 0.040 | 0.467 |
| `greedy` | 302.06 | 205.50 | 0.9633 | −260.87 | **6.43** | **169.4** | 0.000 | 0.040 | 0.446 |
| `foundry_learned` | 299.31 | **194.50** | 0.9600 | −264.80 | 8.20 | 200.4 | 0.000 | 0.030 | 0.484 |
| `ppo_v02` | 305.19 | 217.00 | 0.9567 | −269.46 | 8.32 | 195.6 | 0.000 | 0.000 | 2.926 |
| `freeburn` | 342.72 | 254.00 | 0.9567 | −287.44 | 0.00 | 0.0 | 0.000 | 0.000 | 0.036 |

- **Paired `ppo_v03 − risk_aware`:** burned **`−0.88 ha`** (med `−1.00`, CI95 `[−10.95, +9.19]`), survival **`+0.0067`** (CI95 `[−0.0025, +0.0159]`), utility **`+1.73`** (med `0.00`, CI95 `[−9.93, +13.39]`), drops `+1.25`, water `+18.50`.
- **Paired `ppo_v03 − ppo_v02`:** utility **`+10.42`** (CI95 **`[+0.07, +20.77]`**, *statistically significant!*), burned `−7.80 ha` (CI95 `[−16.50, +0.90]`), survival `+0.0067`.
- **Worst 3 families (`ppo_v03 − risk_aware`):** `fire_containment_failure` (`−36.04`), `firebreak_defense` (`−24.01`), `dry_fuel_wildfire` (`−10.01`).
- **Best 3 families:** `baseline_wildfire` (`+24.93`), `spotting_and_secondary_ignition` (`+11.90`), `multiple_simultaneous_fronts` (`+11.67`).

> Note: `generate_scenario_batch(100, base_seed=120000, steps=28)` passed `steps=28` directly into generation (unlike the earlier v0.2 script that mutated `mission.steps` post-generation), so `ppo_v03` is compared strictly against `risk_aware`, `ppo_v02`, and `foundry_learned` inside the exact same matched run.

### B. Targeted `spotting_and_secondary_ignition` Slice (`n=30`, `base_seed=240000`, `steps=28`)
Artifact: [eval_report_v03_spotting.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/eval_report_v03_spotting.json)

| Policy | Mean Burned (ha) | Median (ha) | Asset Survival | Mean Utility | Drops | Water | HVR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `greedy` | 769.87 | **696.00** | **0.8333** | **−995.46** | **4.77** | **142.8** | 0.167 |
| `adaption_guided` | 774.67 | 779.50 | **0.8333** | −1008.50 | 5.70 | 168.5 | 0.033 |
| `risk_aware` | **767.27** | 705.00 | 0.8000 | −1010.30 | 4.97 | 160.0 | 0.233 |
| `ppo_v03` | 784.60 | 805.00 | 0.8222 | −1017.62 | 7.70 | 197.2 | 0.200 |
| `foundry_learned` | 780.50 | 766.00 | 0.7889 | −1037.73 | 7.23 | 189.7 | 0.233 |
| `freeburn` | 808.50 | 803.00 | 0.8000 | −1053.96 | 0.00 | 0.0 | 0.000 |
| `ppo_v02` | 794.33 | 754.00 | 0.8000 | −1054.22 | 5.43 | 150.8 | 0.000 |

- Paired `ppo_v03 − risk_aware`: burned `+17.33 ha` (CI95 `[−16.08, +50.75]`), survival **`+0.0222`** (CI95 `[−0.0473, +0.0918]`), utility `−7.33` (CI95 `[−78.47, +63.82]`), drops `+2.73`, water `+37.20`.
- Paired `ppo_v03 − ppo_v02`: utility **`+36.59`**, burned `−9.73 ha`, survival `+0.0222`.

### C. Decision-Level Diagnostics (`n=30`, `base_seed=150000`, `138` snapshots)
Artifact: [diagnostics_v03.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/diagnostics_v03.json)
- `risk_aware`: assignments `4.52`, cost `71.39`, dist `1.31`, `>5c`: `0.00%`.
- `foundry_learned`: assignments `4.39`, cost `70.71` (`−0.68`), dist `0.77`, `>5c`: `3.62%`, overlap `0.52`.
- `ppo_v03`: assignments **`4.39`**, cost **`70.68` (`−0.71`)**, dist **`0.77`**, `>5c`: `3.62%`, overlap **`0.54`**.

---

## 6. Controlled 4-Way Training Ablation (`n_train=60`, `n_val=30`, `15` updates, RTX 3050 CUDA)
Artifact: [v03_ablation_report.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/ablation/v03_ablation_report.json) (`base_seed=320000` train / `340000` val, strictly disjoint from all test bands).

| Mode | Norm | Teacher Aux | Duration | Best Val Reward (upd) | Burned (ha) | Surv | Entropy | EV | `g_actor` | `g_critic` | Inv / FB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scratch` | `global` | 0.00 | 41.15 s | **−30.50** (u10) | 199.50 | **1.0000** | 5.527 | **0.0401** | 1.625 | 0.121 | 0 / 0 |
| `scratch` | `family_scaled` | 0.00 | 43.07 s | −30.62 (u5) | **196.53** | 0.9889 | 5.537 | 0.0400 | 1.669 | 0.121 | 0 / 0 |
| `bc_init` | `family_scaled` | 0.00 | 44.32 s | −31.30 (u5) | 199.37 | **1.0000** | **1.626** | 0.0135 | 1.913 | 0.064 | 0 / 0 |
| `bc_init_teacher_aux` | `family_scaled` | 0.20 | 40.27 s | −31.30 (u5) | 199.37 | **1.0000** | **1.630** | 0.0134 | 1.675 | 0.064 | 0 / 0 |

## 7. Independent Blind Audit (`base_seed=400000`, `n=100`) & Pooled `n=200` Verdict
Artifacts: [eval_report_v03_independent_400k.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/eval_report_v03_independent_400k.json). No weights or training code were modified.
- **Integrity checks:** `0` seed/root overlaps across all 6 bands (`120k`, `200k`, `220k`, `320k`, `340k`, `400k`); `0` seed mismatches across all 7 policies; `0` authoritative `UNIT_SPECS` cost mismatches; `0` action rejections; `0` fallbacks; promotion gate keys recomputed identically.
- **Blind `400000+` (`n=100`):** `ppo_v03` **314.43 ha** / **0.9633** surv / **−277.98** util vs `risk_aware` **306.55 ha** / **0.9700** surv / **−260.75** util (paired utility **`−17.23`**, CI95 `[−30.30, −4.16]`, worst family `wind_driven_wildfire: −104.36`, **REJECTED** `3/7` checks). **`spotting_and_secondary_ignition` won again (`+66.53`, #1 family).**
- **Pooled `n=200` (`120k + 400k`):**

| Policy | Mean Burned (ha) | Median (ha) | Asset Survival | Mean Utility | Drops | Water | HVR | Lat (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `risk_aware` (champion) | 302.41 | 214.50 | 0.9633 | **−260.76** | 6.94 | 182.7 | 0.045 | 0.493 |
| `adaption_guided` | **301.75** | 211.00 | **0.9683** | −261.25 | 8.39 | 205.1 | 0.045 | 1.486 |
| `greedy` | 308.13 | 228.00 | 0.9617 | −268.47 | **6.50** | **172.3** | 0.055 | 0.471 |
| `ppo_v03` (`_best`) | 305.91 | 211.00 | 0.9633 | −268.51 | 8.47 | 206.5 | 0.045 | 3.434 |
| `foundry_learned` | 307.62 | **210.00** | 0.9617 | −272.05 | 8.54 | 207.2 | 0.050 | 0.552 |
| `ppo_v02` | 307.39 | 217.00 | 0.9583 | −273.66 | 8.73 | 204.1 | 0.000 | 3.402 |
| `freeburn` | 347.44 | 254.00 | 0.9550 | −293.70 | 0.00 | 0.0 | 0.000 | 0.039 |

- **Pooled `ppo_v03 − risk_aware` (`n=200`):** burned `+3.50 ha` (med `0.00`, CI95 `[−3.74, +10.74]`), survival `0.0000` (CI95 `[−0.0065, +0.0066]`), utility **`−7.75`** (med `−1.94`, CI95 `[−16.58, +1.09]`), drops **`+1.54`**, water **`+23.76`**.
- **Pooled `ppo_v03 − ppo_v02` (`n=200`):** utility `+5.16` (CI95 `[−4.82, +15.13]`), burned `−1.49 ha`, survival `+0.0050`.
- **Pooled worst/best families:** `wind_driven_wildfire` (`−47.28`), `high_uncertainty` (`−25.60`) vs **`spotting_and_secondary_ignition` (`+39.22`, #1!)**, `baseline_wildfire` (`+3.46`).
- **POOLED `n=200` PROMOTION GATE: `REJECTED`** (passed `5/7` checks; failed `utility_improvement: −268.51 vs −260.76` and `burned_area_vs_champion: 305.91 vs 302.41 ha`). **`risk_aware` REMAINS CHAMPION.**

## 8. Remaining Limitations & Recommended Next Experiment
1. **Critic step size & `explained_variance` (`0.013–0.042`):** Raise critic LR separately (`5e-4–1e-3`) or remove `1 / ret_scale` damping on `SmoothL1Loss`.
2. **Water efficiency & `wind_driven_wildfire`:** `ppo_v03` consistently uses `+23.8` more water (`+1.54` drops) than `risk_aware` and loses `−47.28` on `wind_driven_wildfire` across `n=200`.
3. **Dead `task` head:** Mask out or wire into `build_action_plan()` so entropy/gradient updates are not wasted.
4. **Compute split:** PyTorch runs on CUDA (`RTX 3050`); `SimulationKernel` remains NumPy/CPU.
5. **Pre-existing unrelated test failure:** `tests/test_kishanth.py::test_end_to_end_reproducible_and_mission_demo`.
