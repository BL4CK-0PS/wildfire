# BLACKOUT Phase 2 & 3 Evaluation

Synthetic benchmark only (`PS1_THE_BLACKOUT_Wind_Shift_Datasets`). Only `CAL01` carries ground-truth labels; `BLIND01` and `BLIND02` accuracy is unknown. Nothing in this report is evidence of real-world wildfire accuracy.

## Model Selection Rule (fixed before inspection)

Per target (`affected`, `burning`, `new3`, `new6`), choose the variant and post-calibration with the lowest mean Brier score across leave-one-checkpoint-out (`loco`) folds on `CAL01`, adopted over `current` / `none` only if forward-in-time (`forward`) Brier is not worse (`fireline/blackout/experiments.py`).

### Selected configuration (`artifacts/blackout/phase2/selection.json`)

| Target | Chosen variant | Post-calibration | LOCO Brier | Forward Brier | Δ Brier vs current (95% spatial block CI) |
|---|---|---|---|---|---|
| `affected` | `current` | `none` | 0.0706 | 0.1697 | 0.0000 [0.0000, 0.0000] |
| `burning` | `current` | `isotonic` | 0.0624 | 0.0783 | -0.0017 [-0.0032, -0.0004] |
| `new3` (30 m) | `combined` | `none` | 0.0443 | 0.0497 | -0.0002 [-0.0007, +0.0002] |
| `new6` (60 m) | `combined` | `none` | 0.0779 | 0.0871 | -0.0004 [-0.0014, +0.0006] |

Notes:
- For `new3` and `new6`, the `combined` variant improves LOCO and forward point estimates slightly, but the 95% block-bootstrap CIs span zero.
- For `burning`, isotonic post-calibration improves both LOCO (0.0641 → 0.0624) and forward (0.0796 → 0.0783) Brier, with CI entirely below zero. It caps predicted `p_burning_now` at **0.270**.
- Uncalibrated raw forecasters have very low recall at 0.5: `kernel_ensemble_raw` achieves recall 0.003 (30 m) and 0.010 (60 m); `markov_raw` achieves 0.000 at both horizons.

## CAL01 Aggregate Results (mean over 5 checkpoints)

Because `CAL01` is the only labelled fire, in-sample scores are optimistic and even LOCO shares the same fire trajectory.

| Model | burning Brier / F1 | affected Brier / F1 | new 30m Brier / F1 | new 60m Brier / F1 |
|---|---|---|---|---|
| `base_rate_reference` (uses truth) | 0.0677 / 0.000 | 0.1635 / 0.310 | 0.0437 / 0.000 | 0.0788 / 0.000 |
| `thermal_threshold` | 0.0950 / 0.146 | 0.2873 / 0.416 | 0.1787 / 0.105 | 0.3450 / 0.182 |
| `reliability_fusion` | 0.0895 / 0.140 | 0.2419 / 0.337 | 0.1470 / 0.107 | 0.2795 / 0.183 |
| `filter_uncalibrated` | 0.0686 / 0.005 | 0.1627 / 0.429 | 0.0453 / 0.000 | 0.0838 / 0.000 |
| Phase 1 `blackout` (in-sample) | 0.0624 / 0.355 | 0.0700 / 0.774 | 0.0438 / 0.127 | 0.0772 / 0.221 |
| Phase 2 `candidate` (in-sample) | **0.0608** / 0.355 | **0.0700** / 0.774 | **0.0433** / 0.158 | **0.0759** / 0.252 |
| Phase 1 LOCO (`phase2/loco.json`) | 0.0635 / 0.345 | 0.0706 / 0.728 | 0.0445 / 0.113 | 0.0782 / 0.222 |

Per-checkpoint Phase 2 candidate (in-sample, `artifacts/blackout/phase2/candidate_run/metrics.json`):
- `t=18` (180 min): burning F1 0.301, affected F1 0.492 (Brier 0.030, err 434 m), new30 F1 0.142, new60 F1 0.121
- `t=30` (300 min): burning F1 0.436, affected F1 0.834 (Brier 0.040, err 63 m), new30 F1 0.116, new60 F1 0.220
- `t=42` (420 min): burning F1 0.385, affected F1 0.792 (Brier 0.075, err 102 m), new30 F1 0.148, new60 F1 0.248
- `t=54` (540 min): burning F1 0.352, affected F1 0.830 (Brier 0.126, err 61 m), new30 F1 0.151, new60 F1 0.278
- `t=66` (660 min): burning F1 0.300, affected F1 0.920 (Brier 0.079, err 24 m), new30 F1 0.233, new60 F1 0.393

### Interpretation
- **Affected-state reconstruction** is the strongest output (LOCO Brier 0.0706 vs 0.1635 base rate, F1 0.728 vs 0.337–0.429 baselines).
- **Burning-now** improves moderately over base rate (0.0624 LOCO vs 0.0677 base rate; F1 0.341–0.355).
- **30 m and 60 m new-spread forecasts** have minimal Brier skill over the truth base rate (new30 LOCO 0.0443 vs 0.0437 base rate; new60 LOCO 0.0779 vs 0.0788 base rate). Ranking/F1 improves over baselines (in-sample F1 0.158/0.252 vs 0.105/0.182), and ECE is low (0.013–0.018 in-sample, 0.024–0.035 LOCO), but absolute cell-level spread forecasting remains weak—especially under wind shifts that cannot be anticipated from past packets.

## Robustness (Held-out LOCO Checkpoints, `artifacts/blackout/phase2/robustness.json`)

| Condition | Candidate aff Brier | Candidate aff F1 | Candidate burn F1 | Candidate new60 Brier | `reliability_fusion` aff Brier | `thermal_threshold` aff Brier |
|---|---|---|---|---|---|---|
| `clean` | 0.071 | 0.728 | 0.344 | 0.078 | 0.242 | 0.287 |
| `dropout_25` | 0.080 | 0.695 | 0.324 | 0.079 | 0.258 | 0.295 |
| `dropout_50` | 0.101 | 0.650 | 0.295 | 0.079 | 0.280 | 0.310 |
| `dropout_75` | 0.157 | 0.552 | 0.211 | 0.082 | 0.312 | 0.330 |
| `delay_3` | 0.085 | 0.665 | 0.191 | 0.078 | 0.248 | 0.290 |
| `delay_6` | 0.102 | 0.636 | 0.108 | 0.078 | 0.254 | 0.295 |
| `delay_12` | 0.131 | 0.535 | 0.028 | 0.078 | 0.267 | 0.303 |
| `conflict_10` | 0.126 | 0.650 | 0.311 | 0.082 | 0.250 | 0.310 |
| `conflict_20` | 0.211 | 0.576 | 0.213 | 0.082 | 0.251 | 0.321 |
| `conflict_30` | 0.325 | 0.506 | 0.168 | 0.085 | 0.256 | 0.342 |
| `region_fire_16` | 0.095 | 0.614 | 0.278 | 0.079 | 0.263 | 0.308 |
| `region_fire_32` | 0.195 | 0.380 | 0.205 | 0.081 | 0.314 | 0.355 |
| `region_random_24` | 0.133 | 0.555 | 0.274 | 0.079 | 0.278 | 0.318 |
| `drop_source_SAT_A` | 0.095 | 0.698 | 0.331 | 0.078 | 0.260 | 0.292 |
| `drop_source_DRONE_A` | 0.093 | 0.678 | 0.311 | 0.080 | 0.265 | 0.305 |
| `drop_source_DRONE_B` | 0.082 | 0.713 | 0.314 | 0.079 | 0.275 | 0.317 |
| `drop_source_GROUND_A` | 0.092 | 0.653 | 0.274 | 0.079 | 0.246 | 0.282 |
| `source_noise_drone_a` | 0.081 | 0.700 | 0.322 | 0.078 | 0.240 | 0.287 |
| `stale_weather_12` | 0.070 | 0.725 | 0.340 | 0.078 | 0.242 | 0.287 |
| `weather_blackout` | 0.074 | 0.727 | 0.336 | 0.079 | 0.242 | 0.287 |
| `wind_direction_missing_50` | 0.071 | 0.728 | 0.345 | 0.078 | 0.242 | 0.287 |
| `combined` | 0.151 | 0.518 | 0.144 | 0.079 | 0.291 | 0.330 |

Key failure modes:
- Under heavy packet inversion (`conflict_20`: 0.211, `conflict_30`: 0.325), affected Brier degrades below the base-rate guess (0.1635) and at `conflict_30` below `reliability_fusion` (0.256).
- Under 12-step delay (`delay_12`), burning F1 collapses to 0.028 because active fronts move faster than delayed reports arrive.
- Under `region_fire_32`, affected F1 drops to 0.380.

## Closed-Loop Tactical Evaluation (`artifacts/blackout/phase2/tactical.json`)

Evaluated on 16 fresh paired synthetic kernel fires (`seeds 200–215`, 30 ticks) after selecting tactical mode and hold threshold on 6 development seeds (`100–105`). No kernel, physics, action contract, or unit limit was modified.

### Why `expected_count` replaced fixed threshold

With `tactical_mode="threshold"` (`artifacts/blackout/phase2/tactical_threshold_only.json`), isotonic post-calibration caps `p_burning_now` at **0.270**, so `tactical_burning=0.3` marked zero cells as burning and executed **0 actions** across every blackout episode (identical to `freeburn`). Adding `tactical_mode="expected_count"` (marking the top `k = round(sum p_burning_now)` cells) outperformed both fixed thresholds on development seeds:
- `expected_count`: **-551.1**
- `threshold_0.3`: -561.3
- `threshold_0.1`: -578.2

Selected `hold_uncertainty`: **0.9** (dev utility -538.5 vs -542.9 at 0.5 and -570.4 at 0.7).

### Paired evaluation summary (16 seeds × 30 ticks)

| Arm \| Sensing | Burned ha | Utility | Utility − oracle (95% CI) | Executed | Held | Rejected | Asset survival | Hard violation rate |
|---|---|---|---|---|---|---|---|---|
| `oracle \| normal` | 204.2 | -341.5 | 0.0 [0.0, 0.0] | 124.6 | 0.0 | 0.0 | 0.625 | 0.25 |
| `freeburn \| normal` | 258.6 | -409.0 | -67.4 [-125.2, -18.5] | 0.0 | 0.0 | 0.0 | 0.542 | 0.25 |
| `blackout \| normal` | 249.9 | -419.2 | -77.6 [-131.2, -23.5] | 129.8 | 0.0 | 11.2 | 0.563 | 0.94 |
| `blackout_uncertainty \| normal` | 251.7 | -400.4 | -58.9 [-111.7, -4.5] | 83.9 | 51.1 | 9.8 | 0.583 | 0.94 |
| `blackout \| dropout_50` | 249.5 | -428.2 | -86.7 [-145.1, -36.1] | 130.1 | 0.0 | 10.4 | 0.542 | 0.88 |
| `blackout_uncertainty \| dropout_50` | 257.9 | -409.5 | -67.9 [-129.4, -10.8] | 77.6 | 57.4 | 11.4 | 0.563 | 1.00 |
| `blackout \| region_fire_16` | 248.8 | -425.4 | -83.8 [-143.4, -32.0] | 136.6 | 0.0 | 4.6 | 0.542 | 0.69 |
| `blackout_uncertainty \| region_fire_16` | 257.8 | -416.1 | -74.5 [-137.5, -15.7] | 102.6 | 36.8 | 4.6 | 0.563 | 0.69 |
| `blackout \| conflict_20` | 242.9 | -412.3 | -70.7 [-128.9, -17.8] | 139.2 | 0.0 | 2.1 | 0.563 | 0.44 |
| `blackout_uncertainty \| conflict_20` | 257.2 | -418.4 | -76.8 [-132.0, -28.7] | 62.6 | 82.8 | 2.0 | 0.542 | 0.44 |
| `blackout \| delay_6` | 255.1 | -400.2 | -58.7 [-123.9, +2.8] | 103.8 | 0.0 | 9.4 | 0.604 | 0.94 |
| `blackout_uncertainty \| delay_6` | 257.5 | -406.7 | -65.2 [-126.2, -8.0] | 59.7 | 49.1 | 9.1 | 0.563 | 0.88 |

Takeaways:
- Uncertainty-aware holding (`blackout_uncertainty`) improves utility over plain `blackout` under `normal` (-400.4 vs -419.2), `dropout_50` (-409.5 vs -428.2), and `region_fire_16` (-416.1 vs -425.4), and slightly beats `freeburn` under `normal` sensing (-400.4 vs -409.0; 251.7 vs 258.6 ha).
- Under `conflict_20` and `delay_6`, plain `blackout` scores slightly higher utility than `blackout_uncertainty` because holding suppresses action when errors are widespread.
- All blackout arms have far higher crew safety hazard violations (0.44–1.00) and action rejections (2.0–11.4) than `oracle` (0.25, 0.0), reflecting genuine uncertainty about exact front intensity.

## Phase 3: Freeze, Isolated Blind Inference & Acceptance

`python -m fireline.blackout freeze` locks the calibrated parameters, `BlackoutConfig`, code SHA-256 hashes, and input data SHA-256 hashes into `artifacts/blackout/candidate/`.

`python -m fireline.blackout submit` runs `fireline.blackout.offline` in a guarded subprocess (network sockets blocked, `calibration_truth*` file access blocked, staged inputs without the truth file), packages `artifacts/blackout/submission/`, hashes every file into `MANIFEST.json`, and runs `acceptance()` — which re-executes inference purely from `submission/code/` and `submission/model/` and verifies identical prediction hashes.

## Known Limitations

1. Only one labelled scenario (`CAL01`) exists; calibration transfer to `BLIND01` and `BLIND02` is unverified.
2. Mean-field propagation is not a full joint particle/ensemble filter, so spatial correlation and isolated-observation echoes remain approximate.
3. Short-horizon new-spread forecasts (30 m / 60 m) cannot anticipate unannounced wind shifts from past packets alone.
4. High crew-hazard violation rate in closed-loop evaluation under partial observability; `hold_uncertainty` reduces unnecessary exposure/resource spend but does not eliminate misplaced crew risk.
5. `resources.csv` (U1–U5) is unused; existing FIRELINE fleet and operational limits are preserved.
6. Tactical planning on the supplied benchmark is open loop per checkpoint (no assets or prior unit positions in the dataset).
