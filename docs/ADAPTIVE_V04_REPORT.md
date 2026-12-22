# FIRELINE Adaptive Intelligence v0.4 — Confirmatory Validation, Resource/Critic Matrix & Stress Taxonomy

## 1. Final Verdict: **`REJECT`** (`risk_aware` Remains Champion)

On a strictly independent, matched-seed confirmatory benchmark of **`n=500` scenarios** (`base_seed=500000`, `steps=28`, `1,500` real-kernel episodes, `0` seed/root overlaps with all 6 prior bands, `adaptive_v03_teacher_guided_best` weights SHA-256 verified unchanged):

| Dimension | Verdict | Key Evidence |
|---|---|---|
| **A. Numeric Promotion Gate** | **REJECTED (`5/7`)** | Failed `asset_survival_vs_champion` (`0.9663 vs 0.9730`) and `utility_improvement` (`−281.06 vs −274.48`) |
| **B. Statistical Evidence** | **Significantly Worse** | Survival **`−0.0067`** (`p=0.0164`), utility **`−6.58`** (`p=0.0373`), burned area null (`−0.96 ha`, `p=0.649`) |
| **C. Operational Suitability** | **Inferior** | Uses **`+21.83` water / `+1.54` drops** (`p<10⁻⁵`) and runs **7.4× slower** (`3.850` vs `0.520 ms`) |
| **D. Safety & Robustness** | **Feasible, More Asset Losses** | `0.000` rejection rate, `0` fallbacks, `0.028` HVR, **44** vs **35** asset-loss episodes (`8.8%` vs `7.0%`) |

---

## 2. Confirmatory Benchmark (`n=500`, `base_seed=500000`, `steps=28`)
Artifacts: [confirmatory_report_n500.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v04_confirmatory/confirmatory_report_n500.json), [episodes_n500.jsonl](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v04_confirmatory/episodes_n500.jsonl).
Checkpoint SHA-256 (verified identical before & after): `3ef626e212125899508e6bd0a9c7cb01547bdd21cf42cf2fb89674d833677464`.

| Policy | Mean Burned (ha) | Median (ha) | Asset Survival | Mean Utility | Drops | Water | Cat. Loss (`<1.0`) | HVR | Lat (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adaption_guided` | **317.32** | 230.0 | **0.9740** | **−270.73** | 8.37 | 207.6 | **6.60%** (33) | 0.032 | 1.569 |
| `risk_aware` (champion) | 319.96 | 232.0 | 0.9730 | −274.48 | **6.85** | **184.5** | 7.00% (35) | **0.026** | **0.520** |
| `adaptive_v03_teacher_guided_best` | 318.99 | **224.5** | 0.9663 | −281.06 | 8.40 | 206.3 | 8.80% (44) | 0.028 | 3.850 |

### Paired Bootstrap Analysis (`10,000` resamples, scenario-level pairs, seed `20261220`)
- **`v0.3 − risk_aware`:**
  - `burned_area_ha`: `−0.96 ha` | boot CI95 `[−5.05, +3.22]` | $d_z = -0.0204$ | `p = 0.6491` | W/T/L `44.4% / 9.4% / 46.2%`
  - `asset_survival`: **`−0.0067`** | boot CI95 **`[−0.0120, −0.0020]`** | $d_z = -0.1124$ | **`p = 0.0164`** | W/T/L `0.6% / 96.8% / 2.6%`
  - `total_utility`: **`−6.58`** | boot CI95 **`[−12.74, −0.44]`** | $d_z = -0.0936$ | **`p = 0.0373`** | W/T/L `44.6% / 2.2% / 53.2%`
  - `resource_drops`: **`+1.54`** | boot CI95 `[+1.24, +1.84]` | $d_z = +0.4445$ | `p < 1e-5`
  - `water_consumed`: **`+21.83`** | boot CI95 `[+15.43, +28.33]` | $d_z = +0.2985$ | `p < 1e-5`
- **Catastrophic Sensitivity (`n=453`, excluding 47 episodes where either policy lost an asset):**
  - `burned_area_ha`: `−1.56 ha` (CI95 `[−5.79, +2.59]`, `p = 0.4649`)
  - `total_utility`: `−2.05` (CI95 `[−6.82, +2.70]`, `p = 0.4049`)
  - **Finding:** **69% (`−4.53` of `−6.58`)** of v0.3's utility loss comes directly from losing **9 more assets** (`44` vs `35`); the remaining `−2.05` reflects paying `+22.49` more water for no significant burned-area gain.
- **`adaption_guided − risk_aware` (exploratory note):** `burned −2.64 ha` (`p=0.165`), `survival +0.0010` (`p=0.740`), `utility +3.75` (`p=0.378`, CI95 `[−3.67, +12.28]`), `water +23.13` (`p<1e-5`). Point estimates slightly lead `risk_aware`, CIs overlap zero.

### Per-Family Highlights (`n=33–34` per family, `5,000` bootstrap resamples)
- **Worst 5 (`v0.3 − risk_aware` utility):**
  - `conflicting_tactical_objectives` (`n=33`): **`−22.79`** (CI95 `[−48.04, −2.03]`, `p=0.0654`, surv `0.990` vs `1.000`)
  - `wind_driven_wildfire` (`n=34`): `−19.81` (CI95 `[−56.00, +15.14]`, `p=0.2854`, surv `0.902` vs `0.912`)
  - `multiple_simultaneous_fronts` (`n=33`): `−17.26` (CI95 `[−38.50, +1.23]`, `p=0.0998`, surv `0.970` vs `1.000`)
  - `firebreak_defense` (`n=34`): `−13.00` (CI95 `[−43.44, +17.87]`, `p=0.4318`, surv `0.990` vs `1.000`)
  - `wind_shift` (`n=33`): `−12.12` (CI95 `[−38.21, +11.69]`, `p=0.3586`)
- **Best win:** `critical_infrastructure_protection` (`n=33`): **`+16.83`** (CI95 **`[+2.74, +31.48]`**, **`p=0.0298`**).

---

## 3. Resource-Efficiency & Critic Stability Matrix
Artifact: [matrix_report.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v04_matrix/matrix_report.json) (train `n=60` `700k` / val `n=30` `720k` / held-out eval `n=60` `740k`, `20` updates × `128` steps, RTX 3050 CUDA).
Code support added (100% backward compatible): `critic_hidden_dims`, `critic_lr`, `value_loss_scale_mode`, `value_mae`, `per_family_value_mae` across [config.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/config.py), [network.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/network.py), [checkpoint.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/checkpoint.py), [ppo.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/ppo.py), and [trainer.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/trainer.py).

| Candidate | Change | `ev_mean` | `ev_max` | `MAE (u1→u20)` | `g_critic` | Eval Burned (ha) | Surv | Eval Util | Drops | Water |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `risk_aware` | Champion | — | — | — | — | 267.70 | 0.9833 | −206.07 | **6.52** | **176.9** |
| `adaption_guided` | Deterministic offline | — | — | — | — | **266.28** | **0.9944** | **−197.88** | 8.32 | 206.1 |
| `foundry_learned` | Teacher | — | — | — | — | 273.82 | 0.9833 | −216.18 | 8.15 | 198.5 |
| `v03_baseline` | Untouched v0.3 | — | — | — | — | 274.07 | 0.9833 | −215.48 | 8.15 | 200.2 |
| `cand_a_res_eff` | Water `−0.025`, drop `−0.15` | 0.0153 | 0.0457 | 20.69→37.10 | 0.033 | 272.48 | 0.9833 | −213.67 | 8.03 | 197.0 |
| **`cand_b_critic`** | `[256,128]`, `critic_lr=8e-4`, `unit` loss | **0.2513** | **0.5125** | 19.55→**29.64** | **4.324** | **272.17** | 0.9833 | **−213.40** | 8.05 | 197.7 |
| `cand_c_both` | A + B | 0.2116 | 0.4198 | 21.07→31.05 | 4.319 | 272.47 | 0.9833 | −213.68 | 8.07 | 197.2 |
| `cand_d_control` | Extra training only | 0.0216 | 0.0558 | 19.17→35.87 | 0.032 | 274.05 | 0.9833 | −214.67 | 7.97 | 195.8 |

- **Key finding:** Fixing critic scaling & capacity (`cand_b_critic`) produced an **`11.6×` jump in `explained_variance` (`0.0216 → 0.2513`, peaking at `0.5125`!)**, reduced `fire_containment_failure` value MAE from **`123.6 → 96.3`**, and yielded the **best learned policy** on `n=60` held-out (`−1.90 ha`, `+2.08` utility vs `v03_baseline`).
- **Mild resource shaping (`cand_a_res_eff`)** trimmed water by `−3.2` (`200.2 → 197.0`) and drops (`8.15 → 8.03`) with zero survival loss.

---

## 4. Hard/Extreme Stress Suite & Failure Taxonomy (`n=60`, `base_seed=600000`)
Artifacts: [stress_scenarios.jsonl](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v04_stress/stress_scenarios.jsonl), [stress_report_n60.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v04_stress/stress_report_n60.json).

| Policy | Overall Burned (max) | Survival | Fail Rate (`<1.0`) | Mean Util (min) | Drops | Water | Rej |
|---|---:|---:|---:|---:|---:|---:|---:|
| `risk_aware` | 518.0 (1651) | 0.9222 | **15.00%** | **−540.7** (−2050.5) | **5.93** | **161.3** | 0.000 |
| `adaption_guided` | 525.1 (1645) | **0.9333** | **15.00%** | −548.1 (−2011.2) | 7.07 | 181.1 | 0.000 |
| `foundry_learned` | **515.0** (1626) | 0.9167 | 16.67% | −548.6 (−2045.3) | 7.80 | 192.4 | 0.000 |
| `adaptive_v03_teacher_guided_best` | 521.2 (1620) | 0.9167 | 16.67% | −554.6 (−2051.6) | 7.67 | 189.8 | 0.000 |

- **Failure taxonomy (100% concentrated in 2 physics-dominated regimes):**
  - `high_spotting`: **`70–80%` fail rate** (burned `937.8–977.0 ha`, survival `0.600–0.667`, util `−1340` to `−1385`) — secondary ignitions overwhelm finite suppression fleet across **all** policies.
  - `containment_failure`: **`20%` fail rate** (burned `1090.0–1107.2 ha`, survival `0.900–0.933`, util `−1190` to `−1215`).
  - `dry_low_moisture`, `firebreak_breach`, `limited_water`, `rapid_wind_shift`: **`0%` fail rate (`100.0%` asset survival)** across **all 4 policies**. Notably, `ppo_v03` **beat `risk_aware`** on `dry_low_moisture` (`482.8` vs `506.2 ha`, `−23.4 ha`).

---

## 5. Recommended Next Configuration (v0.5)
1. **Adopt `cand_b_critic` architecture (`critic_hidden_dims=[256, 128]`, `critic_lr=8e-4`, `value_loss_scale_mode="unit"`)** with mild resource shaping (`water_penalty=-0.025`, `drop_penalty=-0.15`) and longer training (`100–200` updates) on the final decoder.
2. **Eliminate or wire the dead `task` head** so entropy/gradient budget is spent only on active tactical decisions (`strategy`, `sector`, `resource_mode`).
3. **Require statistical significance (boot CI95 excluding zero) inside `evaluate_adaptive_promotion`** before promoting any future learned candidate over `risk_aware`.
