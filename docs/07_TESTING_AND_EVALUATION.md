# Testing, Calibration & Evaluation

## Unit tests
State transitions, fuel use, spread weights, suppression, movement/capabilities, schemas, metrics.

## Invariants
No NaN/Inf; fuel/resources valid; burn progress in declared range; burned cells don't revert unless defined; invalid actions rejected; arrays preserve shape/dtype; time advances consistently.

## Deterministic regression
Fixed scenario + seed + policy + action sequence should reproduce outputs within documented tolerance. Record versions/config hashes.

## Integration
Scenario compile → run → observation → directive → optimizer → validator → engine → metrics.
API job → simulation → state/metrics → UI.
Adaption failure → fallback and successful run.
Invalid directive → rejection.

## Calibration
Simulator is ground truth only for its modeled world. Real-world realism needs observed fire data. Check spread rate, burned area, wind/slope/moisture/fuel sensitivity, firebreak effectiveness, spotting and parameter sensitivity. Excessive area growth is a calibration warning, not proof of accuracy.

## Metrics
Operational: burned area, containment time, asset damage/survival, resource consumption, travel distance, suppression success, breach count, runtime.
Forecast: PR-AUC, Brier, IoU, F1 at defined threshold, predicted/observed area ratio, spatial/incident holdout.
Adaption: directive acceptance, mission parser validity, strategy change, outcome delta vs deterministic, latency, fallback, offline test.

## Experimental design
Matched scenarios and common seeds; multiple seeds where possible; report median/spread; include resource tradeoffs; avoid random cell split leakage; keep baseline transparent.
