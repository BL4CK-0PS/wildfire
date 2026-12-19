# Architecture

Use a modular Python monolith—not microservices. Keep a synchronous deterministic simulation kernel, bounded decision services, and independent evaluation.

```mermaid
flowchart TB
 UI[Offline Dashboard] <--> API[FastAPI]
 API --> APP[Mission Supervisor / Run Manager]
 APP --> SC[Scenario Compiler + Validation]
 SC --> K[Deterministic Simulation Kernel]
 K --> S[Authoritative State]
 S --> O[Immutable Observation Builder]
 O --> R[Risk Forecast]
 O --> A[Adaption AI Tactical Reasoner]
 R --> C[Tactical Coordinator]
 A --> D[Validated Directive]
 D --> C
 C --> OPT[Local Tactical Optimizer]
 OPT --> V[Action / Capability Validator]
 V --> K
 K --> E[Experiment & Metrics]
 E --> P[Artifacts / Replay / Checkpoints]
 P --> UI
```

## Planes
- **Simulation:** sole owner of world state; deterministic ticks; reusable NumPy buffers; validate before commit.
- **Decision:** consumes immutable snapshots, emits forecasts/directives/plans; never mutates arrays; deterministic fallback.
- **Experiment:** matched scenario/seed policy benchmarks, manifests, metrics, replay and regression.

## Tick protocol
Read committed S(t) → advance environment/fire physics → resolve action effects in a documented order → validate invariants → commit S(t+1) → publish versioned observation → plan next action window → validate/schedule plan → record metrics/events.

## Fault isolation
Adaption timeout/invalid output → deterministic policy. Forecast failure → heuristic. UI failure does not stop simulation. Invalid state aborts with diagnostics rather than silently continuing.

## Performance
NumPy first; profile before Numba. Process workers for independent scenarios. Avoid Python cell loops in hot kernels. Cache static terrain/fuel/distance calculations. Send compact AI observations, not full grids. Store per-tick metrics and periodic snapshots.
