# FIRELINE Adaptive Intelligence v0.2 — Action Fidelity Audit & Policy Diagnostics

## 1. Executive Summary
The v0.1 held-out regressions (`adaptive_ppo` **+38.37 ha / −41.23 utility**, `foundry_learned` **+25.68 ha / −32.86 utility**, both issuing ~11–12 resource drops vs `risk_aware`'s ~7) were caused primarily by **action-decoding bugs in [optimizer.py](file:///home/ir0k/Projects/ootyhack/fireline/intelligence/optimizer.py)**, compounded by **PPO credit-assignment and critic-gradient starvation** in [environment.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/environment.py) and [ppo.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/ppo.py).

After fixing the decoder, sub-tick execution semantics, and PPO critic loss/clipping (without rewriting `SimulationKernel` or retraining `mdl_a0e452261e55`):
- **Target fidelity** (`n=30` matched snapshots, `base_seed=150000`):
  - `foundry_learned` mean target distance to active fire dropped **13.01 → 0.82 cells** (`74.65% → 0.75%` >5 cells away); exact target overlap with `risk_aware` rose **0.13 → 0.62**.
  - `adaptive_ppo` mean target distance dropped **14.86 → 1.04 cells** (`75.35% → 3.01%` >5 cells away); overlap rose **0.06 → 0.59**.
- **Foundry v0.2 (`mdl_a0e452261e55`, zero retraining, `n=120`, `base_seed=90000`, `steps=28`)**:
  - Burned area dropped **328.97 → 307.74 ha** (**−3.02 ha vs `risk_aware` `310.76 ha`**, median delta `0.00 ha`).
  - Utility improved **−292.91 → −263.49** (gap vs `risk_aware` narrowed **−32.86 → −0.96**, median `0.00`, CI95 `[−15.40, +13.48]`).
  - Resource drops dropped **12.17 → 7.73**.
- **Adaptive PPO v0.2 (`ppo_gpu_v02`, `n=100`, `base_seed=120000`, `steps=28`)**:
  - `risk_aware` itself improved **276.64 → 255.15 ha** (utility **−237.28 → −199.76**) once firebreaks stopped being shoved upwind behind the fire, despite now paying true authoritative aerial water cost (`35` vs `18`).
  - `adaptive_ppo` improved **315.01 → 266.37 ha** (**−48.64 ha** absolute; utility **−278.51 → −220.72**).
  - Paired gap vs champion narrowed **+38.37 → +11.22 ha** (median `0.00 ha`) and **−41.23 → −20.96 utility** (drops delta **+3.77 → +1.38**, hard violations **0.020** vs champion `0.040`).
- **Promotion decisions:** Both `mdl_a0e452261e55` and `ppo_gpu_v02` remain **REJECTED** under the strict promotion gate. **`risk_aware` remains champion.**

---

## 2. Root Causes & Evidence (Phase 1 & 2)

1. **Authoritative water-cost mismatch (`UNIT_CAPABILITIES` vs `UNIT_SPECS`)**
   - `fireline/intelligence/optimizer.py` previously underpriced task drops compared to `fireline/agents.py`'s authoritative `UNIT_SPECS`: `aerial` (`18` vs `35`), `engine` (`10` vs `15`), `dozer` (`12` vs `14`), `crew` (`8` vs `10`). Because `execute_action_plan()` honored `asg.resource_cost`, aerial drops received a hidden ~2× water discount.
2. **Unconditional empty-grass asset rings & idle `HOLD_ASSET`**
   - `build_action_plan()` added unburned 4-neighbor rings around every unburned asset regardless of fire distance, and weighted `asset_prox * 2.4` heavily. Across `142` exact same committed snapshots ([diagnostics_v01_before.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/diagnostics_v01_before.json)):
     - `foundry_learned`: **74.65%** of decisions targeted >5 cells from active fire (mean **13.01 cells**).
     - `adaptive_ppo`: **75.35%** targeted >5 cells from active fire (mean **14.86 cells**).
     - `risk_aware`: **0.70%** targeted >5 cells (mean **1.38 cells**).
   - `ActionTask.HOLD_ASSET` mapped to idle `TaskType.HOLD` in `adapters.py`, parking `C1`.
3. **Cross-task separation pushed firebreaks upwind behind the fire**
   - A global 2-cell Chebyshev separation check against all `used_targets` (regardless of task) blocked high-risk downwind perimeter cells adjacent to `SUPPRESS` units. On `_warm_state(7)` (`wind_dir_deg=90°` east), dozer `D1` was forced to upwind rear cell `(32, 19)` (`risk=0.0564`, `head=0.000`) instead of `(31, 23)` (`risk=0.0888`, `head=0.970`) or `(30, 22)` (`risk=0.1090`, `align_A_NORTH=0.937`).
4. **PPO credit assignment & critic starvation (Phase 3)**
   - `FirelineRLEnv.step()` ran `risk_aware` on odd sub-ticks instead of holding the RL action.
   - `ppo_gpu_v01` used unscaled MSE `value_loss=694.31` with a single shared `clip_grad_norm_(0.5)`, starving actor gradients (`explained_variance=0.0028`, `approx_kl=0.00134`, `entropy=5.365`).
   - Across 15 scenario families, returns spanned roughly `−2242` to `+129` (huge variance in `spotting_and_secondary_ignition` and `containment_failure`).

---

## 3. Changes Implemented (Phase 4)

- **[optimizer.py](file:///home/ir0k/Projects/ootyhack/fireline/intelligence/optimizer.py)**:
  - Synced `UNIT_CAPABILITIES` directly from `fireline.agents.UNIT_SPECS` and resolved exact `suppress_cost` vs `firebreak_cost`.
  - Grounded candidates strictly on burning front + adjacent perimeter (`risk_map > 0.01`); only add asset rings when active fire is `<= 8.0` cells away.
  - Added `_asset_alignment()` so `ASSET_PROTECTION` steers along the active perimeter toward priority assets without leaving the fire; removed competing `head_score` from `ASSET_PROTECTION`.
  - Avoided idling `crew` on `HOLD_ASSET`; ordered assignment `aerial > engine > dozer > crew` with active-cell fallback so high-impact tankers/engines are not left idle.
  - Changed minimum separation (`< 2` cells) to apply per **same task** (`used_targets_by_task`) so `FIREBREAK` units stay ahead of the fire instead of behind it.
- **[environment.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/environment.py)**: Added `_last_rl_action` and `"hold_action"` sub-tick mode so odd sub-ticks re-decode the RL policy's own action instead of silently calling `risk_aware`.
- **[ppo.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/ppo.py)**: Switched critic to `nn.SmoothL1Loss(beta=10.0)` scaled by `1 / max(1.0, ret_std)`, separated `clip_grad_norm_` for actor (`max_grad_norm`) vs critic (`2.0`), and added logging for `head_entropies`, `grad_norm_actor`, `grad_norm_critic`, `return_mean`, `return_std`.
- **[diagnostics.py](file:///home/ir0k/Projects/ootyhack/fireline/adaptive/diagnostics.py)**: Compact zero-grid decision-level diagnostic harness comparing `risk_aware`, `foundry_learned`, and `adaptive_ppo` on identical states.
- **[tests/test_adaptive.py](file:///home/ir0k/Projects/ootyhack/tests/test_adaptive.py)**: Added `test_optimizer_costs_match_authoritative_unit_specs` and `test_decoder_keeps_units_on_fire_front_not_empty_grass`.

---

## 4. Decision-Level Diagnostics (Before vs After)

| Snapshot Set | Policy | `n` | Mean Assign. | Mean Cost | Mean Dist to Fire | `% >5 Cells` | Target Overlap vs `risk_aware` |
|---|---|---:|---:|---:|---:|---:|---:|
| v0.1 Before | `risk_aware` | 142 | 4.56 | 72.31 | 1.38 | 0.70% | — |
| v0.1 Before | `foundry_learned` | 142 | 4.42 | 49.72 | 13.01 | 74.65% | 0.13 |
| v0.1 Before | `adaptive_ppo` | 142 | 4.43 | 49.83 | 14.86 | 75.35% | 0.06 |
| v0.2 Final | `risk_aware` | 133 | 4.55 | 71.86 | 1.33 | 0.00% | — |
| v0.2 Final | `foundry_learned` | 133 | 4.43 | 71.22 | **0.82** | **0.75%** | **0.62** |
| v0.2 Final | `adaptive_ppo` | 133 | 3.53 | 58.73 | **1.04** | **3.01%** | **0.59** |

Artifacts: [diagnostics_v01_before.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/diagnostics_v01_before.json), [diagnostics_v02_after.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/diagnostics_v02_after.json), [diagnostics_v02_final.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/diagnostics_v02_final.json).

---

## 5. PPO Training Diagnostics (`ppo_gpu_v02`)
- **Hardware:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`device="cuda"`, `48.82 s`, `30` updates × `128` steps, `297` episodes).
- **Update progression** ([train_report.json](file:///home/ir0k/Projects/ootyhack/artifacts/adaptive/runs/ppo_gpu_v02/train_report.json)):
  - Update 1: `value_loss=19.81`, `explained_variance=0.0060`, `grad_norm_actor=1.467`, `grad_norm_critic=0.170`, `clip_fraction=0.0508`, `entropy=5.509`
  - Update 16: `value_loss=22.61`, `explained_variance=0.1555`, `grad_norm_actor=1.769`, `grad_norm_critic=0.127`, `clip_fraction=0.0801`, `entropy=5.370`
  - Update 30: `value_loss=23.45`, `explained_variance=-0.0001`, `grad_norm_actor=1.569`, `grad_norm_critic=0.099`, `clip_fraction=0.0371`, `entropy=5.412` (`strategy=1.212`, `sector=1.719`, `task=1.422`, `resource_mode=1.065`)
- **Diagnosis:** Critic gradient starvation is fixed (actor and critic norms are cleanly balanced), and `explained_variance` briefly peaked at `0.1555` mid-run, but **cross-family return variance remains very high** (`return_std=33.82`, `mean_episode_reward=-75.74` on late batch) for only `297` episodes across 15 families. Policy entropy stayed near-uniform (`5.412`), showing undertraining / high-variance value targets rather than policy collapse.

---

## 6. Matched-Seed Held-Out Benchmarks (v0.1 vs v0.2 Final)

### Adaptive PPO (`n=100`, `base_seed=120000`, `steps=28`)
| Run | Policy | Mean Burned (ha) | Median (ha) | Asset Surv. | Mean Utility | Drops | Hard Viol. | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v0.1 | `risk_aware` | 276.64 | 176.5 | 0.9633 | −237.28 | 7.18 | 0.020 | 0.450 |
| v0.1 | `adaptive_ppo` (`ppo_gpu_v01`) | 315.01 | 199.5 | 0.9633 | −278.51 | 10.95 | 0.030 | 2.661 |
| v0.2 Final | `risk_aware` (champion) | **255.15** | **174.5** | **0.9767** | **−199.76** | 6.70 | 0.040 | 0.439 |
| v0.2 Final | `greedy` | 255.96 | 175.0 | **0.9767** | −200.53 | **6.48** | 0.040 | 0.414 |
| v0.2 Final | `adaption_guided` | 260.48 | 175.5 | 0.9733 | −210.46 | 7.52 | 0.040 | 1.246 |
| v0.2 Final | `adaptive_ppo` (`ppo_gpu_v02`) | 266.37 | 186.0 | 0.9667 | −220.72 | 8.08 | 0.020 | 2.728 |
| v0.2 Final | `freeburn` | 300.62 | 207.0 | 0.9700 | −233.59 | 0.00 | 0.010 | 0.036 |

- Paired v0.2 Final (`adaptive_ppo − risk_aware`): burned **+11.22 ha** (med `0.00`, CI95 `[+1.95, +20.49]`), survival **−0.0100** (CI95 `[−0.0212, +0.0012]`), utility **−20.96** (med `−1.94`, CI95 `[−36.33, −5.59]`), drops **+1.38**.
- Worst family: `spotting_and_secondary_ignition` (**−132.53**). Best families: `fire_containment_failure` (**+23.70**), `baseline_wildfire` (**+19.58**).
- **Promotion (`artifacts/forge/forge.sqlite3`):** **REJECTED** (3/7 passed: scenarios, rejection `0.0`, safety `0.020`; failed survival, utility, burned area, worst family).

### Foundry Supervised (`mdl_a0e452261e55`, `n=120`, `base_seed=90000`, `steps=28`, zero retraining)
| Run | Policy | Mean Burned (ha) | Median (ha) | Asset Surv. | Mean Utility | Drops | Hard Viol. | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v0.1 | `risk_aware` | 303.29 | 226.0 | 0.9667 | −260.05 | 7.59 | 0.033 | 0.467 |
| v0.1 | `foundry_learned` | 328.97 | 234.0 | 0.9639 | −292.91 | 12.17 | 0.008 | 0.504 |
| v0.2 Final | `risk_aware` (champion) | 310.76 | 236.5 | **0.9667** | −262.53 | 6.62 | 0.058 | 0.488 |
| v0.2 Final | `greedy` | **307.63** | **228.5** | 0.9639 | −258.79 | **5.78** | 0.033 | 0.464 |
| v0.2 Final | `adaption_guided` | 309.24 | 240.5 | 0.9750 | **−255.44** | 7.25 | 0.058 | 1.450 |
| v0.2 Final | `foundry_learned` | 307.74 | 232.5 | 0.9639 | −263.49 | 7.73 | 0.050 | 0.599 |
| v0.2 Final | `freeburn` | 356.70 | 275.0 | 0.9590 | −300.54 | 0.00 | 0.008 | 0.038 |

- Paired v0.2 Final (`foundry_learned − risk_aware`): burned **−3.02 ha** (med `0.00`, CI95 `[−13.99, +7.95]`, candidate lower `46.7%` vs `40.0%`), survival **−0.0028** (CI95 `[−0.0122, +0.0067]`), utility **−0.96** (med `0.00`, CI95 `[−15.40, +13.48]`), drops **+1.11**, fallback/rejection `0.000`.
- **Promotion:** **REJECTED** (passed burned area `−3.02 ha`, feasibility `1.0`, safety `0.050`, fallback `0.0`, latency `0.599 ms`, val macro-F1 `0.4441`; narrowly failed survival `−0.0028` and utility `−0.96`).

---

## 7. Remaining Limitations
1. `ppo_gpu_v02` was trained on the intermediate `optimizer.py` (just prior to `used_targets_by_task` and `_asset_alignment`) for only `30` updates (`297` episodes). Retraining longer on the final decoder with family-conditioned/normalized advantages or BC warm-start from `mdl_a0e452261e55` is the highest-leverage next experiment.
2. `ppo_gpu_v02` still has near-zero `explained_variance` on its final update batch and high variance on `spotting_and_secondary_ignition`.
3. `SimulationKernel` (`fireline/physics.py`) runs on CPU (NumPy); PyTorch training/inference runs on CUDA (`RTX 3050`).
4. Pre-existing unrelated failure: `tests/test_kishanth.py::test_end_to_end_reproducible_and_mission_demo` (`before_strategies != after_strategies`, predates Forge/Foundry/Adaptive).
