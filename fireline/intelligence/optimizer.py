"""Tactical optimizer, capability/action validator, and safe plan executor.

Design rules:
- Consumes immutable State/Scenario/Units + validated TacticalDirective + risk map.
- Produces a validated ActionPlan respecting unit capabilities, speed, capacity,
  cooldown, mission restrictions, and stale-state checks.
- Executes validated plans deterministically against State WITHOUT modifying physics.py.
- Different StrategyModes demonstrably alter target scoring and task allocation.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..contracts import (
    ActionAssignment,
    ActionPlan,
    ActionTask,
    Coordinate,
    GRID_SIZE,
    MissionObjectives,
    StrategyMode,
    TacticalDirective,
)
from ..agents import UNIT_SPECS
from ..models import BurnState, Scenario, State, Unit

# Single source of truth synced directly with fireline.agents.UNIT_SPECS
UNIT_CAPABILITIES: dict[str, dict[str, Any]] = {
    "engine": {"tasks": {ActionTask.SUPPRESS, ActionTask.HOLD_ASSET, ActionTask.REFILL, ActionTask.TRANSIT}, "drop_cost": float(UNIT_SPECS["engine"].suppress_cost), "suppression_power": float(UNIT_SPECS["engine"].suppression_power), "radius": 1, "cooldown": int(UNIT_SPECS["engine"].cooldown_suppress)},
    "dozer": {"tasks": {ActionTask.FIREBREAK, ActionTask.SUPPRESS, ActionTask.REFILL, ActionTask.TRANSIT}, "drop_cost": float(UNIT_SPECS["dozer"].firebreak_cost), "suppression_power": float(UNIT_SPECS["dozer"].suppression_power), "radius": 1, "cooldown": int(UNIT_SPECS["dozer"].cooldown_firebreak)},
    "crew": {"tasks": {ActionTask.FIREBREAK, ActionTask.HOLD_ASSET, ActionTask.SUPPRESS, ActionTask.REFILL, ActionTask.TRANSIT}, "drop_cost": float(UNIT_SPECS["crew"].suppress_cost), "suppression_power": float(UNIT_SPECS["crew"].suppression_power), "radius": 1, "cooldown": int(UNIT_SPECS["crew"].cooldown_suppress)},
    "aerial": {"tasks": {ActionTask.SUPPRESS, ActionTask.REFILL, ActionTask.TRANSIT}, "drop_cost": float(UNIT_SPECS["aerial"].suppress_cost), "suppression_power": float(UNIT_SPECS["aerial"].suppression_power), "radius": 2, "cooldown": int(UNIT_SPECS["aerial"].cooldown_suppress)},
}

REFUEL_DEPOTS: dict[str, tuple[int, int]] = {
    "engine": (8, 8),
    "dozer": (8, 55),
    "crew": (55, 55),
    "aerial": (32, 4),
}


def _chebyshev_dist(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _sector_id(r: int, c: int) -> str:
    step = GRID_SIZE // 4
    return f"S{r // step}{c // step}"


def _head_fire_alignment(r: int, c: int, active_coords: np.ndarray, wind_dir_deg: float) -> float:
    """High score when cell (r, c) lies downwind of the active fire centroid."""
    if len(active_coords) == 0:
        return 0.0
    cy, cx = float(active_coords[:, 0].mean()), float(active_coords[:, 1].mean())
    if r == round(cy) and c == round(cx):
        return 0.5
    bearing = math.atan2(c - cx, -(r - cy))
    theta = math.radians(wind_dir_deg)
    return float(max(0.0, math.cos(bearing - theta)))


def _flank_alignment(r: int, c: int, active_coords: np.ndarray, wind_dir_deg: float) -> float:
    """High score when cell (r, c) lies perpendicular (flanking) to wind direction."""
    if len(active_coords) == 0:
        return 0.0
    cy, cx = float(active_coords[:, 0].mean()), float(active_coords[:, 1].mean())
    bearing = math.atan2(c - cx, -(r - cy))
    theta = math.radians(wind_dir_deg)
    return float(abs(math.sin(bearing - theta)))


def _asset_alignment(
    r: int, c: int, active_coords: np.ndarray, asset_points: list[tuple[int, int, float]]
) -> float:
    """Directional alignment from fire centroid toward highest-priority threatened asset."""
    if len(active_coords) == 0 or not asset_points:
        return 0.0
    cy, cx = float(active_coords[:, 0].mean()), float(active_coords[:, 1].mean())
    vy, vx = r - cy, c - cx
    vn = math.hypot(vy, vx)
    if vn < 1e-6:
        return 0.0
    best = 0.0
    for ar, ac, boost in asset_points:
        ay, ax = ar - cy, ac - cx
        an = math.hypot(ay, ax)
        if an < 1e-6:
            continue
        cos_sim = max(0.0, (vy * ay + vx * ax) / (vn * an))
        best = max(best, (boost / 2.6) * cos_sim)
    return float(best)


def build_action_plan(
    state: State,
    scenario: Scenario,
    units: list[Unit],
    directive: TacticalDirective,
    risk_map: np.ndarray,
    *,
    state_version: int,
    external_tick: int,
    asset_ids: list[str] | None = None,
    objectives: MissionObjectives | None = None,
) -> ActionPlan:
    """Convert a validated TacticalDirective + risk map into a feasible ActionPlan."""
    objectives = objectives or MissionObjectives()
    ids = asset_ids or [f"A{i}" for i in range(len(scenario.assets))]
    w_asset, w_contain, w_conserve = directive.weights.normalized()

    active_mask = (state.burn > 0.0) & (state.burn < 1.0)
    if state.burn_state is not None:
        active_mask = state.burn_state == BurnState.BURNING
    active_coords = np.argwhere(active_mask)

    # Candidate cells strictly on the ACTIVE FIRE FRONT + adjacent unburned perimeter!
    # Never drag firefighting units to empty unburned grass rings far from the fire.
    adj_mask = np.zeros_like(active_mask)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        r0, r1 = max(0, dr), GRID_SIZE + min(0, dr)
        c0, c1 = max(0, dc), GRID_SIZE + min(0, dc)
        adj_mask[r0:r1, c0:c1] |= active_mask[r0 - dr : r1 - dr, c0 - dc : c1 - dc]

    cand_mask = (active_mask | (adj_mask & (risk_map > 0.01))) & (~state.burned) & (~state.firebreak)

    # Only include close protective ring cells when active fire is ACTUALLY threatening that asset (<= 8 cells)
    if len(active_coords) > 0:
        for ar, ac in scenario.assets:
            if state.burned[ar, ac]:
                continue
            min_fire_d = float(np.hypot(active_coords[:, 0] - ar, active_coords[:, 1] - ac).min())
            if min_fire_d <= 8.0:
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    rr, cc = ar + dr, ac + dc
                    if 0 <= rr < GRID_SIZE and 0 <= cc < GRID_SIZE and not state.burned[rr, cc] and not state.firebreak[rr, cc]:
                        cand_mask[rr, cc] = True

    if not cand_mask.any():
        cand_mask = active_mask & (~state.burned)

    raw_coords = np.argwhere(cand_mask)
    priority_sectors = set(directive.priority_sectors)
    priority_assets = set(directive.priority_assets) | set(objectives.priority_assets)
    priority_cells = {c.as_tuple() for c in directive.priority_cells}

    # Build asset lookup for proximity bonus
    asset_points = []
    for idx, (ar, ac) in enumerate(scenario.assets):
        if state.burned[ar, ac]:
            continue
        aid = ids[idx] if idx < len(ids) else f"A{idx}"
        boost = 2.6 if aid in priority_assets else 1.0
        asset_points.append((ar, ac, boost))

    # Score candidate cells according to directive strategy & weights
    scored: list[tuple[float, int, int, bool, bool]] = []
    for r_np, c_np in raw_coords:
        r, c = int(r_np), int(c_np)
        r_score = float(risk_map[r, c])
        is_active = bool(active_mask[r, c])

        asset_prox = 0.0
        near_asset = False
        for ar, ac, boost in asset_points:
            d = math.hypot(r - ar, c - ac)
            if d <= 5.0:
                near_asset = True
            asset_prox = max(asset_prox, boost * math.exp(-d / 10.0))

        head_score = _head_fire_alignment(r, c, active_coords, scenario.wind_dir_deg)
        flank_score = _flank_alignment(r, c, active_coords, scenario.wind_dir_deg)
        asset_align = _asset_alignment(r, c, active_coords, asset_points)
        sector_bonus = 0.45 if _sector_id(r, c) in priority_sectors else 0.0
        cell_bonus = 0.8 if (r, c) in priority_cells else 0.0

        # Score candidate cells: ALWAYS keep fire intensity/risk primary; directive shifts focus along the front
        intensity_term = float(state.intensity[r, c]) if is_active else 0.0
        if directive.strategy == StrategyMode.ASSET_PROTECTION:
            score = (
                1.4 * w_contain * (r_score + 0.65 * intensity_term + 0.55 * float(is_active))
                + 1.6 * w_asset * (asset_prox + 0.85 * asset_align)
                + sector_bonus
                + cell_bonus
            )
        elif directive.strategy == StrategyMode.HEAD_FIRE:
            score = (
                2.0 * w_contain * (r_score + 0.65 * intensity_term + 0.60 * float(is_active))
                + 1.4 * head_score
                + 0.55 * w_asset * asset_prox
                + sector_bonus
                + cell_bonus
            )
        elif directive.strategy == StrategyMode.FLANK_CONTAINMENT:
            score = (
                1.8 * w_contain * (r_score + 0.55 * intensity_term + 0.45 * float(is_active))
                + 1.2 * flank_score
                + 0.85 * w_asset * asset_prox
                + sector_bonus
                + cell_bonus
            )
        else:  # RESOURCE_CONSERVATION
            score = (
                1.5 * w_contain * (r_score + 0.55 * intensity_term + 0.45 * float(is_active))
                + 1.1 * w_asset * asset_prox
                + 0.5 * float(state.fuel[r, c])
                + sector_bonus
                + cell_bonus
            ) - 0.10 * w_conserve

        if score > 0.05:
            scored.append((score, r, c, is_active, near_asset))

    scored.sort(key=lambda t: t[0], reverse=True)
    # Limit candidate pool for fast deterministic assignment
    top_candidates = scored[:120]

    assignments: list[ActionAssignment] = []
    rejected: list[str] = []
    used_targets: set[tuple[int, int]] = set()
    used_targets_by_task: dict[ActionTask, set[tuple[int, int]]] = {}
    active_drops = 0

    # Prioritize strongest units (aerial/engine) first so scarce active front cells go to highest-impact units
    kind_order = {"aerial": 0, "engine": 1, "dozer": 2, "crew": 3}
    ordered_units = sorted(units, key=lambda u: (kind_order.get(u.kind, 4), u.id))

    for u in ordered_units:
        caps = UNIT_CAPABILITIES.get(u.kind)
        if caps is None:
            rejected.append(f"{u.id}: unknown unit kind '{u.kind}'")
            continue
        if u.kind in objectives.restricted_kinds:
            rejected.append(f"{u.id}: restricted by mission objectives")
            continue
        if u.cooldown > 0:
            rejected.append(f"{u.id}: on cooldown ({u.cooldown})")
            continue
        if u.remaining < caps["drop_cost"]:
            depot = REFUEL_DEPOTS.get(u.kind, (u.row, u.col))
            dist = _chebyshev_dist((u.row, u.col), depot)
            assignments.append(
                ActionAssignment(
                    unit_id=u.id,
                    task=ActionTask.REFILL,
                    target=Coordinate(row=depot[0], col=depot[1]),
                    estimated_travel_ticks=int(math.ceil(dist / max(1, u.speed))),
                    resource_cost=0.0,
                    priority_score=1.0,
                    rationale=f"Low capacity ({u.remaining:.1f}); returning to depot to refill.",
                )
            )
            continue
        if active_drops >= objectives.max_active_drops_per_tick:
            rejected.append(f"{u.id}: capped by max_active_drops_per_tick={objectives.max_active_drops_per_tick}")
            continue
        if directive.strategy == StrategyMode.RESOURCE_CONSERVATION and u.remaining < 0.35 * u.capacity:
            depot = REFUEL_DEPOTS.get(u.kind, (u.row, u.col))
            dist = _chebyshev_dist((u.row, u.col), depot)
            assignments.append(
                ActionAssignment(
                    unit_id=u.id,
                    task=ActionTask.REFILL,
                    target=Coordinate(row=depot[0], col=depot[1]),
                    estimated_travel_ticks=int(math.ceil(dist / max(1, u.speed))),
                    resource_cost=0.0,
                    priority_score=0.6,
                    rationale="Conservation directive: proactive refill below 35% capacity.",
                )
            )
            continue

        best_choice = None
        best_val = -1e9
        for score, r, c, is_active, near_asset in top_candidates:
            # Never assign two units to the exact same cell
            if (r, c) in used_targets:
                continue
            dist = _chebyshev_dist((u.row, u.col), (r, c))
            travel_ticks = dist / max(1, u.speed)
            dist_penalty = 0.04 * w_conserve * travel_ticks + 0.015 * travel_ticks

            # Choose executable, non-idle task strictly matching SimulationKernel semantics
            # (Note: ActionTask.HOLD_ASSET maps to idle TaskType.HOLD in adapters.py — avoid idling crew!)
            if u.kind == "dozer" and not is_active and ActionTask.FIREBREAK in caps["tasks"]:
                task = ActionTask.FIREBREAK
                task_bonus = 0.55
            elif u.kind in ("engine", "aerial") and not is_active:
                # Engines & aerial tankers should attack BURNING cells directly
                continue
            elif u.kind == "crew" and not is_active and ActionTask.FIREBREAK in caps["tasks"]:
                task = ActionTask.FIREBREAK
                task_bonus = 0.30
            else:
                task = ActionTask.SUPPRESS
                task_bonus = 0.60 if is_active else 0.0

            # Keep minimum separation of 2 cells among SAME-task units so firebreaks are not
            # forced upwind behind the fire by adjacent active-front suppression units.
            same_task_targets = used_targets_by_task.get(task, set())
            if any(_chebyshev_dist((r, c), t) < 2 for t in same_task_targets) and len(top_candidates) > 12:
                continue

            if task not in caps["tasks"]:
                continue

            # Resolve exact authoritative unit task cost (suppress vs firebreak)
            unit_spec = UNIT_SPECS[u.kind]
            exact_cost = (
                float(unit_spec.firebreak_cost)
                if task == ActionTask.FIREBREAK
                else float(unit_spec.suppress_cost)
            )
            if u.remaining < exact_cost:
                continue

            val = score + task_bonus - dist_penalty
            if val > best_val:
                best_val = val
                best_choice = (val, score, r, c, task, int(math.ceil(travel_ticks)), exact_cost)

        # Fallback pass: if separation/active-only filter left aerial/engine unassigned, allow targeting any active cell
        if best_choice is None and u.kind in ("aerial", "engine"):
            unit_spec = UNIT_SPECS[u.kind]
            exact_cost = float(unit_spec.suppress_cost)
            if u.remaining >= exact_cost:
                for score, r, c, is_active, near_asset in top_candidates:
                    if not is_active:
                        continue
                    if (r, c) in used_targets:
                        continue
                    dist = _chebyshev_dist((u.row, u.col), (r, c))
                    travel_ticks = dist / max(1, u.speed)
                    val = score + 0.60 - 0.015 * travel_ticks
                    if val > best_val:
                        best_val = val
                        best_choice = (val, score, r, c, ActionTask.SUPPRESS, int(math.ceil(travel_ticks)), exact_cost)
                # Last resort: share highest-intensity active cell rather than idling aerial tanker
                if best_choice is None and len(active_coords) > 0:
                    ar, ac = int(active_coords[0][0]), int(active_coords[0][1])
                    dist = _chebyshev_dist((u.row, u.col), (ar, ac))
                    best_choice = (0.5, 0.5, ar, ac, ActionTask.SUPPRESS, int(math.ceil(dist / max(1, u.speed))), exact_cost)

        if best_choice is None:
            rejected.append(f"{u.id}: no feasible unallocated target")
            continue

        _, raw_score, r, c, task, travel_ticks, exact_cost = best_choice
        used_targets.add((r, c))
        used_targets_by_task.setdefault(task, set()).add((r, c))
        active_drops += 1
        assignments.append(
            ActionAssignment(
                unit_id=u.id,
                task=task,
                target=Coordinate(row=r, col=c),
                estimated_travel_ticks=travel_ticks,
                resource_cost=exact_cost,
                priority_score=round(max(0.0, float(best_val)), 4),
                rationale=(
                    f"{directive.strategy.value}: {task.value} ({r},{c}) "
                    f"risk={float(risk_map[r, c]):.2f} travel={travel_ticks}t"
                ),
            )
        )

    plan = ActionPlan(
        based_on_state_version=state_version,
        based_on_tick=external_tick,
        valid_until_tick=external_tick + directive.planning_horizon_ticks,
        directive_strategy=directive.strategy,
        directive_source=directive.source,
        assignments=assignments,
        rejected_candidates=rejected,
    )
    ok, errors = validate_action_plan(plan, state, units, state_version=state_version, current_tick=external_tick)
    if not ok:
        raise ValueError(f"Optimizer emitted invalid plan: {errors}")
    return plan


def validate_action_plan(
    plan: ActionPlan,
    state: State,
    units: list[Unit],
    *,
    state_version: int,
    current_tick: int,
) -> tuple[bool, list[str]]:
    """Strictly validate an ActionPlan before execution. Rejects stale/illegal actions."""
    errors: list[str] = []
    if plan.based_on_state_version != state_version:
        errors.append(
            f"Stale plan: based_on_state_version={plan.based_on_state_version} != current={state_version}"
        )
    if plan.valid_until_tick < current_tick:
        errors.append(
            f"Expired plan: valid_until_tick={plan.valid_until_tick} < current_tick={current_tick}"
        )

    unit_map = {u.id: u for u in units}
    seen_units: set[str] = set()
    for a in plan.assignments:
        if a.unit_id in seen_units:
            errors.append(f"Duplicate assignment for unit {a.unit_id}")
            continue
        seen_units.add(a.unit_id)

        u = unit_map.get(a.unit_id)
        if u is None:
            errors.append(f"Unknown unit id {a.unit_id}")
            continue
        caps = UNIT_CAPABILITIES.get(u.kind)
        if caps is None:
            errors.append(f"Unit {u.id} has unsupported kind {u.kind}")
            continue
        if a.task not in caps["tasks"]:
            errors.append(f"Unit {u.id} ({u.kind}) cannot perform task {a.task.value}")
        if u.cooldown > 0:
            errors.append(f"Unit {u.id} is on cooldown ({u.cooldown})")
        if a.task != ActionTask.REFILL and u.remaining < a.resource_cost:
            errors.append(
                f"Unit {u.id} lacks capacity ({u.remaining:.1f} < {a.resource_cost:.1f})"
            )
        r, c = a.target.row, a.target.col
        if not (0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE):
            errors.append(f"Target ({r},{c}) out of grid bounds")
        if state.fuel.shape != (GRID_SIZE, GRID_SIZE):
            errors.append("Invalid state grid shape")

    return (len(errors) == 0, errors)


def execute_action_plan(
    state: State,
    units: list[Unit],
    plan: ActionPlan,
    *,
    state_version: int,
    current_tick: int,
) -> dict[str, Any]:
    """Deterministically execute a validated ActionPlan against State & Units.

    Never alters physics.py; mutates only unit positions/resources and bounded
    suppression/firebreak/intensity arrays within declared invariants.
    """
    ok, errors = validate_action_plan(
        plan, state, units, state_version=state_version, current_tick=current_tick
    )
    if not ok:
        raise ValueError(f"Refusing to execute invalid ActionPlan: {errors}")

    unit_map = {u.id: u for u in units}
    assigned_ids = {a.unit_id for a in plan.assignments}
    travel_distance = 0
    drops = 0
    firebreaks_built = 0
    suppressed_cells = 0

    # Tick down cooldown for idle units
    # Prioritize strongest units (aerial/engine) first so scarce active front cells go to highest-impact units
    for u in units:
        if u.id not in assigned_ids and u.cooldown > 0:
            u.cooldown -= 1

    for a in plan.assignments:
        u = unit_map[a.unit_id]
        caps = UNIT_CAPABILITIES[u.kind]
        tr, tc = a.target.row, a.target.col
        u.target = (tr, tc)

        dr = int(np.sign(tr - u.row)) * min(u.speed, abs(tr - u.row))
        dc = int(np.sign(tc - u.col)) * min(u.speed, abs(tc - u.col))
        u.row += dr
        u.col += dc
        travel_distance += abs(dr) + abs(dc)

        if (u.row, u.col) != (tr, tc):
            continue

        if a.task == ActionTask.REFILL:
            u.remaining = u.capacity
            u.cooldown = 2
            u.target = None
            continue

        rad = int(caps["radius"])
        power = float(caps["suppression_power"])

        if a.task in (ActionTask.FIREBREAK, ActionTask.HOLD_ASSET):
            # Construct a real firebreak line/pad on unburned cells
            for rr in range(max(0, tr - rad), min(GRID_SIZE, tr + rad + 1)):
                for cc in range(max(0, tc - rad), min(GRID_SIZE, tc + rad + 1)):
                    if not state.burned[rr, cc] and state.burn[rr, cc] == 0.0:
                        if not state.firebreak[rr, cc]:
                            state.firebreak[rr, cc] = True
                            firebreaks_built += 1
                    state.suppression[rr, cc] = np.float32(min(1.0, state.suppression[rr, cc] + 0.5 * power))
                    state.moisture[rr, cc] = np.float32(min(0.8, state.moisture[rr, cc] + 0.12))
            u.remaining = max(0.0, u.remaining - a.resource_cost)
            u.drops += 1
            u.cooldown = int(caps["cooldown"])
            drops += 1
            u.target = None
        elif a.task == ActionTask.SUPPRESS:
            for rr in range(max(0, tr - rad), min(GRID_SIZE, tr + rad + 1)):
                for cc in range(max(0, tc - rad), min(GRID_SIZE, tc + rad + 1)):
                    if abs(rr - tr) + abs(cc - tc) <= rad + 1:
                        state.suppression[rr, cc] = np.float32(min(1.0, state.suppression[rr, cc] + 0.6 * power))
                        state.moisture[rr, cc] = np.float32(min(0.8, state.moisture[rr, cc] + 0.18 * power))
                        state.intensity[rr, cc] = np.float32(state.intensity[rr, cc] * max(0.15, 1.0 - 0.65 * power))
                        if (
                            not state.burned[rr, cc]
                            and 0.0 < state.burn[rr, cc] < 0.25
                            and power >= 0.75
                        ):
                            # Heavy direct attack on incipient flame can knock it out without reverting burned cells
                            state.burn[rr, cc] = np.float32(0.0)
                            state.firebreak[rr, cc] = True
                            firebreaks_built += 1
                        suppressed_cells += 1
            u.remaining = max(0.0, u.remaining - a.resource_cost)
            u.drops += 1
            u.cooldown = int(caps["cooldown"])
            drops += 1
            u.target = None

    return {
        "travel_distance": travel_distance,
        "drops": drops,
        "firebreaks_built": firebreaks_built,
        "suppressed_cells": suppressed_cells,
    }
