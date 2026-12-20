# FIRELINE Adaptive Intelligence v0.5 — Critic Stability, Task-Head Exclusion & Confirmatory Evaluation

## 1. Final Verdict: **`REJECT`** (`risk_aware` Remains Champion)

`adaptive_v05_candidate_best` achieved the strongest RL training quality yet (`critic explained_variance` **`0.390` mean / `0.877` peak** — **>11×** higher than v0.3 — with `1.0000` validation survival across all 8 checkpoints and `0` invalid/fallback actions). **However**, on a completely untouched, matched-seed **`n=500` confirmatory benchmark** (`base_seed=900000`, `2,500` real-kernel episodes, `0` overlaps with all 13 prior bands), it failed to beat `risk_aware` and was **rejected (`4/7` checks passed)**:

- **Burned area:** `310.23` vs `310.01 ha` (`+0.22 ha`, boot CI95 `[−3.75, +4.27]`, `p=0.915` — null).
- **Asset survival:** `0.9652` vs `0.9678` (`−0.0027`, boot CI95 `[−0.0087, +0.0033]`, `p=0.451`, `40` vs `37` asset losses).
- **Utility:** `−271.95` vs `−265.62` (**`−6.34`**, boot CI95 **`[−12.67, −0.19]`**, **`p=0.0440`** — significantly worse).
- **Water / drops:** `210.3` / `8.66` vs `185.7` / `6.97` (**`+24.65` water / `+1.69` drops**, `p<10⁻⁵`).
- **Latency:** `2.902 ms` vs `0.459 ms` (6.3× slower).

**Major architectural conclusion (across `n=1,000` confirmatory scenarios: `500k` + `900k`):**
Improving the decoder (v0.2), teacher transfer (v0.3), and critic EV **>11×** (v0.5) all converged onto the **same neural plateau** (`~−269` to `−272` utility, `~205–210` water, `40–41` asset losses). Meanwhile, **`adaption_guided`** (deterministic offline policy outputting `StrategyMode` + continuous `ObjectiveWeights` + `priority_assets` directly without `4×4` sector quantization or coarse 3-way drop caps) **beat `risk_aware` on point estimates on BOTH independent `n=500` bands** (`500k`: `317.32 ha / 0.9740 / −270.73`; `900k`: `307.10 ha / 0.9702 / −263.10`). **The remaining bottleneck is the coarse discrete action space, not the PPO optimizer.**

---

## 2. Implementation Changes
- [config.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/config.py): Added backward-compatible `exclude_task_head_from_loss: bool = False`.
- [network.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/network.py): Added optional `active_heads` argument to `evaluate_actions()` (preserves full 4-head architecture and checkpoint compatibility).
- [teacher.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/teacher.py): Added `is_adaptive_teacher_checkpoint()` and `transfer_adaptive_actor_to_actor()` (SHA-256 + schema verified actor-only transfer preserving a fresh wider `[256, 128]` critic untouched; extended `teacher_kl_loss()` for Adaptive teachers).
- [ppo.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/ppo.py) & [trainer.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/trainer.py): Excluded `task` from policy loss, entropy, and `old_lp` (exact PPO importance ratios!) when `exclude_task_head_from_loss=True`; added `reward_component_means`, `catastrophic_episodes`, `active_heads_in_loss`, `cuda_mem_allocated_mb`, and `cuda_mem_peak_mb` logging.
- [tests/test_adaptive_v05.py](file:///home/ir0k/Projects/ootyhack/tests/test_adaptive_v05.py): 3 focused tests (v0.3 actor-only transfer preserving `[256, 128]` critic & source SHA-256; zero gradient on excluded `task` head; real-kernel CUDA smoke + diagnostics).

---

## 3. Forensic Catastrophic Divergence Summary (`v0.4` `n=500`)
Artifact: [catastrophic_divergence_report.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v04_confirmatory/catastrophic_divergence_report.json).
- **32 / 47 (`68.1%`)** asset-loss episodes were **unavoidable** (both `risk_aware` and `v0.3` lost assets: `19` spotting, `6` wind-driven, `4` containment failure, `3` other).
- **12 / 47** were saved by `risk_aware` and lost by `v0.3`; **3 / 47** were saved by `v0.3` and lost by `risk_aware`.
- **15 / 15 divergent episodes diverged at `t = 0`** with the same strategy (`flank_containment`), differing solely in `priority_sectors` / `resource_mode`.

---

## 4. Controlled 5-Way v0.5 Experiment Matrix
Artifact: [v05_matrix_report.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v05_matrix/v05_matrix_report.json) (train `n=90` `800k` / val `n=30` `820k` / dev eval `n=60` `840k`, `30` updates × `128` steps, RTX 3050 CUDA, peak VRAM `9.23–9.84 MB`).

| Variant | Change | `ev_mean` (max) | `MAE` | Best Val Reward (u) | Dev Burned (ha) | Surv | Dev Util | Drops | Water | HVR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `risk_aware` | Champion | — | — | — | **315.50** | **0.9681** | **−285.45** | **7.00** | **185.6** | 0.050 |
| `v03_baseline` | Teacher | — | — | — | 320.80 | 0.9583 | −323.78 | 8.27 | 200.8 | 0.050 |
| `v05_a_baseline` | Control | −0.0129 (0.020) | 15.5→22.3 | −33.58 (u20) | 322.28 | 0.9528 | −326.51 | 8.43 | 203.5 | 0.050 |
| **`v05_b_critic`** | `[256,128]`, `8e-4`, `unit` | **+0.1246 (0.351)** | 15.8→**22.2** | **−32.82 (u30)** | **319.50** | **0.9583** | **−320.80** | 8.40 | 203.1 | 0.050 |
| `v05_c_res_eff` | Water `−0.025`, drop `−0.15` | −0.0213 (0.018) | 17.8→23.9 | −37.53 (u20) | 322.42 | 0.9528 | −326.81 | 8.48 | 204.3 | 0.050 |
| `v05_d_critic_res` | B + C | +0.0856 (0.334) | 18.1→23.7 | −36.94 (u20) | 320.62 | 0.9583 | −321.10 | 8.38 | 202.9 | 0.067 |
| `v05_e_critic_res_notask` | B + C + excl. `task` | +0.0764 (0.328) | 18.1→23.8 | −36.97 (u30) | 320.97 | 0.9583 | −321.68 | 8.38 | 203.5 | 0.067 |

Resource shaping hurt validation reward and did not reduce water in either `v05_c` or `v05_d`, so it was dropped for the full run.

---

## 5. Full Training (`adaptive_v05_candidate`)
- **Config:** [config.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/runs/adaptive_v05_candidate/config.json) — `120` updates × `128` steps (`1,198` episodes, `253.24 s`, RTX 3050 CUDA, **`9.83 MB` peak VRAM**), `critic_hidden_dims=[256, 128]`, `critic_lr=8e-4`, `value_loss_scale_mode="unit"`, `exclude_task_head_from_loss=True`, unmodified reward, `teacher_aux_coef=0.08 → 0.0` over `30` updates.
- **Checkpoint:** [adaptive_v05_candidate_best](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/checkpoints/adaptive_v05_candidate_best) (`update=120`, `parameter_count=84573`, `weights_sha256=b6924d431c92d40b4da7aa420edcdec0fb339e72499f9821c85994c5292afc89`, `optimizer_sha256=287931a3ca04a5d1b080809c07956d3dd916370a393176292576266adb85a992`).
- **Diagnostics:** `ev_mean=0.3897`, **`ev_max=0.8766`**, `ev_last=0.3635`, `value_mae: 37.66 → 31.83`, `0` invalid actions, `0` fallbacks, `70` catastrophic episodes during training. Disjoint validation (`n=30`, `820k`): **`1.0000` survival on all 8 checkpoints**, `−44.01 / 269.03 ha (u30) → −43.10 / 264.87 ha (u120, best)`.

---

## 6. Untouched Final Confirmatory Benchmark (`n=500`, `base_seed=900000`, `steps=28`)
Artifacts: [confirmatory_report_n500.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v05_confirmatory/confirmatory_report_n500.json), [episodes_n500.jsonl](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/v05_confirmatory/episodes_n500.jsonl). `0` seed/root overlaps vs all 13 prior bands; all 3 model SHA-256s verified unchanged before & after.

| Policy | Mean Burned (ha) | Median (ha) | Survival | Mean Utility | Cat. Losses | Drops | Water | Rej | HVR | Lat (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adaption_guided` | **307.10** | 211.5 | **0.9702** | **−263.10** | **37** | 8.30 | 205.3 | 0.000 | **0.024** | 1.369 |
| `risk_aware` (champion) | 310.01 | 219.0 | 0.9678 | −265.62 | **37** | **6.97** | **185.7** | 0.000 | 0.032 | 0.459 |
| `v03` | 308.61 | 209.0 | 0.9657 | −268.68 | 41 | 8.51 | 207.3 | 0.000 | 0.030 | 2.903 |
| `foundry_learned` | 309.79 | **206.5** | 0.9650 | −269.92 | 41 | 8.45 | 205.2 | 0.000 | 0.030 | **0.448** |
| `v05` (`_best`) | 310.23 | 211.5 | 0.9652 | −271.95 | 40 | 8.66 | 210.3 | 0.000 | 0.030 | 2.902 |

- **`v05 − risk_aware` (`10,000` bootstrap resamples):** burned `+0.22 ha` (CI95 `[−3.75, +4.27]`, `p=0.915`), survival `−0.0027` (CI95 `[−0.0087, +0.0033]`, `p=0.451`), utility **`−6.34`** (CI95 **`[−12.67, −0.19]`**, **`p=0.0440`**), drops `+1.69`, water `+24.65` (`p<10⁻⁵`).
- **`v05 − v03`:** burned `+1.62 ha` (`p=0.166`), survival `−0.0005` (`p=0.838`), utility `−3.27` (`p=0.256`), water `+3.04` (`p=0.026`).
- **Worst 3 families (`v05 − risk_aware`):** `wind_driven_wildfire` (`−37.99`), `firebreak_defense` (`−16.56`), `conflicting_tactical_objectives` (`−15.67`).
- **Best 3 families:** `multiple_simultaneous_fronts` (`+12.41`), `fire_containment_failure` (`+9.69`), `steep_terrain_wildfire` (`+1.65`).
- **Promotion Gate:** **`REJECTED`** (`4/7` passed; failed survival, utility, burned area). **`risk_aware` remains champion.**

---

## 7. Next Architectural Step (v0.6 Direction)
Replace the coarse `(strategy, 4×4 sector, 3-mode resource)` action space with a **continuous `ObjectiveWeights` + per-asset/front priority head** matching the interface that already allows `adaption_guided` to outperform `risk_aware` across both independent `n=500` bands (`500k` and `900k`). Keep the `[256, 128]` critic (`critic_lr=8e-4`, `unit` loss, `ev_max=0.877`).
