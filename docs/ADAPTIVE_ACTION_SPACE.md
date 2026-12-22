# FIRELINE Adaptive Intelligence v0.1 — Action Space & Masking

Structured multi-categorical discrete action space (`ACTION_SCHEMA_VERSION = "adaptive_action_v0.1"`):

| Head | Dim | Meaning | Mask Rule |
|---|---:|---|---|
| `strategy` | 4 | `asset_protection`, `head_fire`, `flank_containment`, `resource_conservation` | Masks `resource_conservation` at full fleet/water reserves unless objective demands it |
| `sector` | 16 | `S00..S33` priority quadrant | Masks sectors with zero active fire, zero risk, and zero assets |
| `task` | 5 | `hold`, `move`, `suppress`, `firebreak`, `refill` | Masks `firebreak` if no dozer/crew available; masks `refill` if all units >= 65% capacity |
| `resource_mode` | 3 | `conservative`, `balanced`, `aggressive` | Masks `aggressive` when water < 15% or fleet ratio < 20% |

Every decoded action becomes a validated `TacticalDirective` + adjusted `MissionObjectives` → `build_action_plan` → `contract_plan_to_model_plan` → `SimulationKernel.step(action_plan=...)`. Invalid or masked actions are **rejected, penalized (`-2.0`), logged as hard violations, and routed safely to `risk_aware` fallback**.
