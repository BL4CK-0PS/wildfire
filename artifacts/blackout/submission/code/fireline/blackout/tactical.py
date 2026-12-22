"""Turns predictions into the existing FIRELINE observation and policy formats.

Works on a private State and a fresh fleet(); nothing here mutates a SimulationKernel.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..agents import UNIT_SPECS, fleet, plan_for_policy, validate_action_plan
from ..contracts import TacticalContext
from ..intelligence import build_tactical_context
from ..models import ActionAssignment, ActionPlan, Scenario, State, TaskType, UnitKind
from .forecasting import kernel_state
from .reconstruction import StaticContext
from .schemas import GRID, BlackoutConfig


def kernel_cell(cell: int) -> tuple[int, int]:
    """Dataset cell index (row 0 = south) -> kernel (row, col) with row 0 = north."""
    y, x = divmod(int(cell), GRID)
    return GRID - 1 - y, x


@dataclass
class TacticalResult:
    plan: ActionPlan
    state: State
    scenario: Scenario
    context: TacticalContext
    held: list[str]
    fallback: str | None = None
    rejected: tuple = ()


def plan_from_prediction(pred: dict, static: StaticContext, wind_uv, cfg: BlackoutConfig | None = None, *,
                         uncertainty_aware: bool | None = None, base_scenario: Scenario | None = None,
                         units=None, known: dict | None = None, tick: int = 0,
                         state_version: int = 0) -> TacticalResult:
    """`known` holds the operator's own firebreak/suppression grids (their actions, not fire truth)."""
    cfg = cfg or BlackoutConfig()
    if uncertainty_aware is None:
        uncertainty_aware = cfg.uncertainty_aware

    def grid(key):
        return np.asarray(pred[key], dtype=float).reshape(GRID, GRID)

    p_burn, p_aff = grid("p_burning_now"), grid("p_affected_now")
    if cfg.tactical_mode == "expected_count":
        k = int(round(p_burn.sum()))
        order = np.argsort(-p_burn.ravel(), kind="stable")[:k]
        burning = np.zeros(p_burn.size, dtype=bool)
        burning[order] = p_burn.ravel()[order] > 0.0
        burning = burning.reshape(p_burn.shape)
    else:
        burning = p_burn >= cfg.tactical_burning
    state = kernel_state(burning, (p_aff >= 0.5) & ~burning, static, wind_uv)
    state.units = [unit.copy() for unit in units] if units is not None else fleet()
    state.tick, state.state_version = tick, state_version
    for name, array in (known or {}).items():
        setattr(state, name, array.copy())
    u, v = float(wind_uv[0]), float(wind_uv[1])
    scenario = replace(base_scenario or Scenario(assets=(), ignitions=()),
                       wind_speed=float(np.hypot(u, v)), wind_u=u, wind_v=v,
                       wind_dir_deg=float(np.degrees(np.arctan2(u, v)) % 360.0))
    context = build_tactical_context(state, scenario, state.units, scenario_id="blackout",
                                     risk_map=grid("p_new_affected_60m")[::-1])

    uncertainty = grid("uncertainty_30m")[::-1]
    burn_k = p_burn[::-1]
    confidence = grid("confidence")[::-1]
    kinds = {unit.id: unit.kind for unit in state.units}
    held: list[str] = []
    fallback = None
    rejected: tuple = ()
    try:
        proposed = plan_for_policy(state.snapshot(), "risk_aware", scenario)
        checked = []
        for a in proposed.assignments:
            if uncertainty_aware and a.task in (TaskType.SUPPRESS.value, TaskType.FIREBREAK.value) and a.target:
                r, c = a.target
                unsafe = burn_k[r, c] >= cfg.tactical_burning and (
                    a.task == TaskType.FIREBREAK.value or kinds[a.unit_id] == UnitKind.CREW.value)
                unsure = uncertainty[r, c] > cfg.hold_uncertainty or (
                    a.task == TaskType.SUPPRESS.value and confidence[r, c] < cfg.min_confidence)
                if unsure or unsafe:
                    held.append(a.unit_id)
                    a = ActionAssignment(a.unit_id, TaskType.HOLD.value, None)
            checked.append(a)
        plan = replace(proposed, assignments=tuple(checked), source="deterministic")
        check = validate_action_plan(plan, state, scenario)
        rejected = check.rejected
        plan = replace(plan, assignments=check.accepted)
    except Exception as exc:  # deterministic fallback: do nothing rather than act on bad input
        fallback = f"{type(exc).__name__}: {exc}"
        plan = ActionPlan(state.state_version, state.tick, ())
    return TacticalResult(plan, state, scenario, context, held, fallback, rejected)


def tactical_record(result: TacticalResult) -> dict:
    kinds = {unit.id: unit.kind for unit in result.state.units}
    assignments = []
    for a in result.plan.assignments:
        spec = UNIT_SPECS[kinds[a.unit_id]]
        cost = {TaskType.SUPPRESS.value: spec.suppress_cost,
                TaskType.FIREBREAK.value: spec.firebreak_cost}.get(a.task, 0.0)
        # plan targets are north-up (row, col); cell ids are the dataset's south-up numbering
        cell = f"C{(GRID - 1 - a.target[0]) * GRID + a.target[1]:04d}" if a.target else None
        assignments.append({"unit_id": a.unit_id, "task": a.task, "target_cell_id": cell,
                            "target_row_col_north_up": list(a.target) if a.target else None,
                            "resource_cost": float(cost)})
    return {
        "strategy": "risk_aware" + (" + uncertainty holds" if result.held else ""),
        "assignments": assignments,
        "planned_resource_total": float(sum(a["resource_cost"] for a in assignments)),
        "feasible": not result.rejected and result.fallback is None,
        "rejected": [{"unit_id": i.unit_id, "code": i.code, "message": i.message} for i in result.rejected],
        "held_for_uncertainty_or_safety": result.held, "fallback": result.fallback,
        "context": {"active_cells": result.context.active_cells,
                    "burned_cells": result.context.burned_cells,
                    "wind_speed": result.context.wind_speed,
                    "wind_dir_deg": result.context.wind_dir_deg},
    }
