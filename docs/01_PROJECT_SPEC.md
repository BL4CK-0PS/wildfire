# Project Specification

## Objective
Build a wildfire simulation and containment platform that preprocesses environmental/geospatial data, simulates spread on a 64×64 grid (100 m cells, 10-minute external ticks), accounts for wind/slope/fuel/moisture/firebreaks/spotting/suppression, forecasts risk, coordinates constrained firefighting resources, meaningfully integrates Adaption AI, visualizes outcomes, compares baseline vs optimized strategies, and runs its core offline with deterministic fallback.

## Definition of Done
1. Validated scenario input.
2. Reproducible 64×64 simulation.
3. Physics responds to environmental variables.
4. Resource units respect capabilities and limits.
5. Planner produces feasible actions.
6. Adaption affects tactical strategy or mission configuration demonstrably.
7. Quantitative baseline/optimized comparison.
8. UI shows actual state, forecasts, resources and metrics.
9. Offline simulation works without hosted AI.
10. Clean setup, run instructions, limitations, evidence.

## Scope
Must-have: stable simulator, feasible actions, baseline and optimized policies, Adaption integration, dashboard, metrics, reproducible demo.
Stretch: local fine-tuned model, advanced MPC, deep neural forecast, MARL. Do not make stretch features critical.
