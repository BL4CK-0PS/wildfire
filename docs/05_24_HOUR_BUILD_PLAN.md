# 24-Hour Build Plan

## Hours 0–2: Contracts/setup (all)
Inspect current code/data, agree state/mission/directive/action/API schemas, units, coordinates, array shapes, environment, launch command, Adaption registration. Save known-good simulator baseline.
**Gate 1:** shared imports work; existing engine runs.

## Hours 2–6: Parallel foundations
- Kishanth: data audit/validation, Adaption SDK smoke test.
- Dharshan: physics regression/invariants, state interface, unit capability model.
- Mithra: API scaffold, schemas, run manager, mock state endpoint.
- Harsath: Canvas grid, layout, mock payload rendering.
**Gate 2:** simulator, clean scenario, valid API sample and UI grid.

## Hours 6–10: Functional integration
- Kishanth: risk baseline if feasible, heuristic, Adaption directive.
- Dharshan: suppression, unit movement/action execution.
- Mithra: connect engine, job lifecycle, metrics and persistence.
- Harsath: real API, controls, fire/resource/risk layers.
**Gate 3:** full run executes actions and produces metrics.

## Hours 10–12: MVP freeze
Integrate optimizer and Adaption strategy; run baseline and optimized matched-seed cases; show directive → validated plan → action; save artifacts.
**Gate 4:** end-to-end demo before mission adaptation.

## Hours 12–15: Secret mission adaptation
Kishanth parses objectives into validated config; Dharshan verifies simulation behavior; Mithra exposes update/run endpoint; Harsath displays changed objectives/priorities.
**Gate 5:** mission changes behavior without source rewrite.

## Hours 15–18: Reliability/offline
Test Adaption outage/timeout/invalid response and fallback, invalid config/action, reproducibility, integration, offline core, no CDN/API key leaks.
**Gate 6:** offline simulation and demo drill pass.

## Hours 18–22: Evidence/polish
Benchmark, documentation, limitations, data audit, Adaption evidence, critical UI fixes, clean setup/regression.

## Hours 22–24: Submission/demo
Freeze features, clean setup, rehearse, verify deliverables. No risky late rewrite or new model experiment.
