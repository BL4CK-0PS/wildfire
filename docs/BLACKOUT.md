# BLACKOUT (Phase 1)

State reconstruction and 30/60-minute spread forecasting under partial observability.
Synthetic benchmark only; nothing here is evidence of real-world wildfire accuracy.

## Reproduce (offline)

```bash
python -m pytest tests/test_blackout.py -q
python -m fireline.blackout all     # calibrate, predict, evaluate, stress, LOCO; over 10 minutes
# single stages
python -m fireline.blackout calibrate
python -m fireline.blackout run --scenarios BLIND01 BLIND02
python -m fireline.blackout evaluate
```

Defaults: `--data PS1_THE_BLACKOUT_Wind_Shift_Datasets --out artifacts/blackout --seed 7`.
The dataset is read only and is not tracked in git.

## Data flow

```
CSV packets -> normalization (per row) -> PacketStore (dedup, quarantine)
  -> view(scenario, t): only available_step <= t
  -> quality (reliability) -> reconstruction (Bayesian filter)
  -> forecasting (mean-field roll-forward + kernel-physics ensemble)
  -> calibration model -> predictions, baselines, tactical plan, SHA-256 manifest
                                   |
        evaluation.py (separate; verifies hashes, then reads CAL01 truth)
```

## Method

- **Reliability**: smoothed per-source agreement with neighbouring readings x consistency of this
  reading x a small `quality_hint` factor. Disagreement lowers weight; it never discards.
- **Reconstruction**: per-cell unaffected / burning / burnt filter. The spread prior is logistic
  regression on `historical_transitions.csv`. Readings apply at their `event_step`, so delayed
  packets revise history. Unobserved cells keep the prior and are never set to zero.
- **Forecast**: the filter rolled forward, plus 24 members of the kernel's own `spread_step` on
  private state copies. A small logistic model fitted on CAL01 combines them. Wind is persisted
  from the last visible packets, so future wind shifts are not anticipated.
- **Uncertainty / confidence**: heuristic scores (entropy, forecaster disagreement, staleness,
  source conflict), not probabilities.
- **Tactical**: rows flipped to kernel orientation, existing `build_tactical_context` and
  `risk_aware` policy, fresh `fleet()`. Uncertain or hazardous targets become `hold`.
  No kernel, physics, action contract or unit limit changed.

## Leakage safeguards

- Estimators receive a `CheckpointView`; later packets are not in it.
- Normalisation is per row; duplicate resolution keeps the earliest arrival.
- A test changes not-yet-arrived packets and requires identical predictions.
- Truth is read only by `calibration.py` (CAL01 only, enforced) and `evaluation.py`.
- No parameter was chosen using BLIND01 or BLIND02.

## CAL01 results (mean of 5 checkpoints)

The calibrated model was fitted on these same checkpoints, including later ones, so the Blackout
row is in-sample. LOCO refits without the scored checkpoint's labels; it is the same fire, so
it is still optimistic. No independent labelled scenario exists.

| Brier (lower is better) | burning | affected | new 30m | new 60m |
|---|---|---|---|---|
| base-rate guess (uses truth) | 0.068 | 0.164 | 0.044 | 0.079 |
| thermal threshold | 0.095 | 0.287 | 0.179 | 0.345 |
| reliability fusion | 0.090 | 0.242 | 0.147 | 0.280 |
| filter, uncalibrated | 0.069 | 0.163 | 0.045 | 0.084 |
| **Blackout** | **0.062** | **0.070** | **0.044** | **0.077** |
| Blackout LOCO | 0.064 | 0.071 | 0.045 | 0.078 |

| Blackout | precision | recall | F1 | worst F1 | ECE | spatial error |
|---|---|---|---|---|---|---|
| burning | 0.27 | 0.60 | 0.36 | 0.30 | 0.025 | 244 m |
| affected | 0.76 | 0.83 | 0.77 | 0.49 | 0.034 | 137 m |
| new 30m | 0.07 | 0.63 | 0.13 | 0.07 | 0.015 | 375 m |
| new 60m | 0.14 | 0.66 | 0.22 | 0.11 | 0.020 | 344 m |

Baseline F1: burning 0.14-0.15, affected 0.34-0.42, new 30m 0.11, new 60m 0.18.

**Reading this:** affected-state reconstruction is the useful output. Burning-now is only
slightly better than the base rate. **The 30-minute new-spread forecast has no skill over the
base rate, and the 60-minute one about 2%.** Its probabilities rank some cells higher but
should not drive decisions on their own.

Per-checkpoint rows, coverage and confidence-versus-accuracy bins: `artifacts/blackout/run/metrics.json`.

## Stress (CAL01, Blackout)

| condition | burning F1 | affected F1 | affected Brier | new 60m Brier |
|---|---|---|---|---|
| none | 0.36 | 0.77 | 0.070 | 0.077 |
| 50% dropout | 0.28 | 0.66 | 0.100 | 0.079 |
| 20% readings inverted | 0.22 | 0.57 | 0.207 | 0.082 |
| +6 steps delay | 0.11 | 0.66 | 0.098 | 0.076 |
| one source removed (range) | 0.28-0.34 | 0.68-0.74 | 0.081-0.093 | 0.078-0.079 |

With 20% of readings inverted, affected Brier (0.207) is worse than the base-rate guess.

## Known limitations

1. One labelled fire. Calibration may not transfer to the blind scenarios.
2. Mean-field spread can echo probability back to the cell that seeded it, so an isolated
   detection's probability can rise while unobserved.
3. `resources.csv` (units U1-U5) is **not** used; the existing FIRELINE fleet and limits are kept.
   Confirm which fleet the mission intends.
4. Tactical planning is open loop (fresh fleet per checkpoint, no assets in the dataset).
   No units were held for uncertainty on the real data (0 of 75 assignments); the hold
   threshold is untuned. Confidence is not part of `TacticalContext`.
5. Uncalibrated filter output almost never crosses 0.5, so calibration is required.
6. Temperature and humidity packets are unused; fuel moisture is static terrain data.

## Phase 2

1. Replace mean-field propagation with a joint particle or ensemble filter (fixes limitation 2
   and gives honest spatial uncertainty).
2. Improve the forecast: front-distance features, wind-shift scenarios, and more labelled fires
   (simulated through the kernel) so calibration can be tested out of sample.
3. Then tune the tactical hold threshold in closed loop.
