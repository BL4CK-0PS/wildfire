"""Structured multi-categorical RL action space -> FIRELINE tactical contracts."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..application.adapters import contract_plan_to_model_plan
from ..contracts import (
    ActionPlan as ContractActionPlan,
    MissionObjectives,
    ObjectiveWeights,
    StrategyMode,
    TacticalDirective,
)
from ..forge.observation_builder import ForgeObservation
from ..intelligence import build_action_plan
from ..models import ActionPlan as ModelActionPlan, Scenario, State
from .config import ACTION_SCHEMA_VERSION

STRATEGIES: list[str] = [m.value for m in StrategyMode]
SECTORS: list[str] = [f"S{r}{c}" for r in range(4) for c in range(4)]
TASKS: list[str] = ["hold", "move", "suppress", "firebreak", "refill"]
RESOURCE_MODES: list[str] = ["conservative", "balanced", "aggressive"]

ACTION_DIMS: dict[str, int] = {
    "strategy": len(STRATEGIES),
    "sector": len(SECTORS),
    "task": len(TASKS),
    "resource_mode": len(RESOURCE_MODES),
}

_STRATEGY_WEIGHTS = {
    StrategyMode.ASSET_PROTECTION: (0.65, 0.25, 0.10),
    StrategyMode.HEAD_FIRE: (0.25, 0.65, 0.10),
    StrategyMode.FLANK_CONTAINMENT: (0.35, 0.50, 0.15),
    StrategyMode.RESOURCE_CONSERVATION: (0.40, 0.25, 0.35),
}


def decode_action_to_directive(
    action: dict[str, int],
    obs: ForgeObservation,
) -> tuple[TacticalDirective, MissionObjectives]:
    """Decode structured discrete indices into a validated TacticalDirective + Objectives."""
    s_idx = int(action["strategy"])
    sec_idx = int(action["sector"])
    t_idx = int(action["task"])
    rm_idx = int(action["resource_mode"])

    strategy = StrategyMode(STRATEGIES[s_idx])
    sector = SECTORS[sec_idx]
    task = TASKS[t_idx]
    res_mode = RESOURCE_MODES[rm_idx]

    wa, wc, wr = _STRATEGY_WEIGHTS[strategy]
    if res_mode == "conservative":
        wr = min(0.55, wr + 0.18)
        wc = max(0.15, wc - 0.10)
        max_drops = max(1, min(3, obs.context.objectives.max_active_drops_per_tick))
    elif res_mode == "aggressive":
        wc = min(0.75, wc + 0.15)
        wr = max(0.05, wr - 0.08)
        max_drops = max(obs.context.objectives.max_active_drops_per_tick, 6)
    else:
        max_drops = obs.context.objectives.max_active_drops_per_tick

    # Prioritize unburned assets inside the chosen sector (if any)
    prio_assets = list(obs.context.objectives.priority_assets)
    step = 16
    sr, sc = int(sector[1]), int(sector[2])
    r0, r1 = sr * step, (sr + 1) * step
    c0, c1 = sc * step, (sc + 1) * step
    for a in obs.context.assets:
        if not a.burned and r0 <= a.row < r1 and c0 <= a.col < c1:
            if a.asset_id not in prio_assets:
                prio_assets.append(a.asset_id)

    adjusted_objectives = obs.context.objectives.model_copy(
        update={
            "max_active_drops_per_tick": max_drops,
            "priority_assets": prio_assets[:16],
        }
    )

    directive = TacticalDirective(
        based_on_state_version=obs.context.state_version,
        based_on_tick=obs.context.tick,
        strategy=strategy,
        weights=ObjectiveWeights(
            asset_protection=round(wa, 4),
            area_containment=round(wc, 4),
            resource_conservation=round(wr, 4),
        ),
        priority_sectors=[sector],
        priority_assets=prio_assets[:16],
        planning_horizon_ticks=2,
        rationale=(
            f"Adaptive PPO ({ACTION_SCHEMA_VERSION}): strategy={strategy.value}, "
            f"sector={sector}, task={task}, mode={res_mode}"
        ),
        source="adaption_local",
        confidence=0.65,
    )
    return directive, adjusted_objectives


def build_model_plan_from_action(
    action: dict[str, int],
    obs: ForgeObservation,
    ro_state: State,
    kernel_scenario: Scenario,
    risk_map: np.ndarray,
    asset_ids: list[str],
) -> tuple[TacticalDirective, ContractActionPlan, ModelActionPlan]:
    """Convert structured RL action -> TacticalDirective -> ActionPlan -> kernel ModelActionPlan."""
    directive, adj_obj = decode_action_to_directive(action, obs)
    c_plan = build_action_plan(
        ro_state,
        kernel_scenario,
        ro_state.units,
        directive,
        risk_map,
        state_version=obs.context.state_version,
        external_tick=obs.context.tick,
        asset_ids=asset_ids,
        objectives=adj_obj,
    )
    m_plan = contract_plan_to_model_plan(c_plan)
    return directive, c_plan, m_plan


def action_schema_dict() -> dict[str, Any]:
    return {
        "schema_version": ACTION_SCHEMA_VERSION,
        "dims": dict(ACTION_DIMS),
        "strategies": list(STRATEGIES),
        "sectors": list(SECTORS),
        "tasks": list(TASKS),
        "resource_modes": list(RESOURCE_MODES),
    }
