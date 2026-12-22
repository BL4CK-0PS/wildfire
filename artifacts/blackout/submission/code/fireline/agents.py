from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .models import (
    ActionAssignment,
    ActionOutcome,
    ActionPlan,
    BurnState,
    Scenario,
    SimulationSnapshot,
    State,
    TaskType,
    Unit,
    UnitKind,
    ValidationIssue,
    ValidationResult,
)
from .physics import EXTINGUISH_INTENSITY_MAX, EXTINGUISH_SUPPRESSION_MIN, shift


@dataclass(frozen=True)
class UnitSpec:
    kind: str
    speed: int
    capacity: float
    suppression_power: float
    suppression_radius: int
    attack_range: int
    can_suppress: bool
    can_firebreak: bool
    firebreak_resistance: float
    suppress_cost: float
    firebreak_cost: float
    cooldown_suppress: int
    cooldown_firebreak: int
    refill_rate: float
    slope_penalty: float
    hazard_intensity_limit: float | None  # None = immune (aerial)

    @property
    def min_action_cost(self) -> float:
        costs = []
        if self.can_suppress:
            costs.append(self.suppress_cost)
        if self.can_firebreak:
            costs.append(self.firebreak_cost)
        return min(costs) if costs else 0.0


UNIT_SPECS: dict[str, UnitSpec] = {
    UnitKind.CREW.value: UnitSpec(
        kind=UnitKind.CREW.value,
        speed=1,
        capacity=70.0,
        suppression_power=0.50,
        suppression_radius=0,
        attack_range=1,
        can_suppress=True,
        can_firebreak=True,
        firebreak_resistance=0.55,
        suppress_cost=10.0,
        firebreak_cost=12.0,
        cooldown_suppress=1,
        cooldown_firebreak=1,
        refill_rate=35.0,
        slope_penalty=2.0,
        hazard_intensity_limit=0.8,
    ),
    UnitKind.ENGINE.value: UnitSpec(
        kind=UnitKind.ENGINE.value,
        speed=2,
        capacity=100.0,
        suppression_power=0.68,
        suppression_radius=0,
        attack_range=1,
        can_suppress=True,
        can_firebreak=False,
        firebreak_resistance=0.0,
        suppress_cost=15.0,
        firebreak_cost=0.0,
        cooldown_suppress=1,
        cooldown_firebreak=0,
        refill_rate=50.0,
        slope_penalty=3.0,
        hazard_intensity_limit=1.0,
    ),
    UnitKind.DOZER.value: UnitSpec(
        kind=UnitKind.DOZER.value,
        speed=1,
        capacity=140.0,
        suppression_power=0.25,
        suppression_radius=0,
        attack_range=1,
        can_suppress=True,
        can_firebreak=True,
        firebreak_resistance=0.90,
        suppress_cost=14.0,
        firebreak_cost=14.0,
        cooldown_suppress=1,
        cooldown_firebreak=1,
        refill_rate=45.0,
        slope_penalty=1.6,
        hazard_intensity_limit=1.2,
    ),
    UnitKind.AERIAL.value: UnitSpec(
        kind=UnitKind.AERIAL.value,
        speed=4,
        capacity=160.0,
        suppression_power=0.85,
        suppression_radius=1,
        attack_range=0,
        can_suppress=True,
        can_firebreak=False,
        firebreak_resistance=0.0,
        suppress_cost=35.0,
        firebreak_cost=0.0,
        cooldown_suppress=1,
        cooldown_firebreak=0,
        refill_rate=80.0,
        slope_penalty=0.0,
        hazard_intensity_limit=None,
    ),
}


def get_unit_spec(kind: str) -> UnitSpec:
    if kind not in UNIT_SPECS:
        raise ValueError(f"Unknown unit kind: {kind!r}")
    return UNIT_SPECS[kind]


def fleet() -> list[Unit]:
    """Create the default balanced firefighting fleet with distinct capabilities."""
    defs = [
        ("E1", UnitKind.ENGINE.value, 18, 12),
        ("E2", UnitKind.ENGINE.value, 46, 12),
        ("D1", UnitKind.DOZER.value, 26, 36),
        ("C1", UnitKind.CREW.value, 42, 34),
        ("A1", UnitKind.AERIAL.value, 32, 4),
    ]
    units: list[Unit] = []
    for uid, kind, r, c in defs:
        spec = UNIT_SPECS[kind]
        units.append(
            Unit(
                id=uid,
                kind=kind,
                row=r,
                col=c,
                speed=spec.speed,
                capacity=spec.capacity,
                remaining=spec.capacity,
                home=(r, c),
            )
        )
    return units


def risk(s: State | SimulationSnapshot) -> np.ndarray:
    """Local heuristic front risk on unburned cells adjacent to active burning cells."""
    if isinstance(s, SimulationSnapshot):
        burn_state = s.burn_state
        fuel = s.fuel_load
        moisture = s.fuel_moisture
        suppression = s.suppression
        firebreak = s.firebreak
        wind_u = s.wind_u
        wind_v = s.wind_v
    else:
        burn_state = s.burn_state
        fuel = s.fuel
        moisture = s.moisture
        suppression = s.suppression
        firebreak = s.firebreak
        wind_u = s.wind_u
        wind_v = s.wind_v

    hot = (burn_state == BurnState.BURNING).astype(np.float32)
    if not np.any(hot):
        return np.zeros_like(fuel, dtype=np.float32)

    score = np.zeros_like(fuel, dtype=np.float32)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nbr_hot = shift(hot, dr, dc)
        if not np.any(nbr_hot):
            continue
        align = shift(wind_u, dr, dc) * dc + shift(wind_v, dr, dc) * (-dr)
        wind_w = np.clip(1.0 + 0.18 * align, 0.4, 2.5).astype(np.float32)
        score += nbr_hot * wind_w

    unburned = (burn_state == BurnState.UNBURNED) & (~firebreak)
    wet_damp = np.clip(1.0 - 0.7 * suppression, 0.1, 1.0).astype(np.float32)
    return (score * fuel * (1.0 - moisture) * wet_damp * unburned.astype(np.float32)).astype(
        np.float32
    )


def _chebyshev(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _nearest_refill(u: Unit, sc: Scenario) -> tuple[int, int]:
    candidates = sc.refill_locations or (sc.base_location,)
    return min(candidates, key=lambda p: (abs(p[0] - u.row) + abs(p[1] - u.col), p[0], p[1]))


def compute_move_cost(
    s: State,
    r0: int,
    c0: int,
    r1: int,
    c1: int,
    spec: UnitSpec,
    cell_size_m: float,
) -> float:
    """Compute step movement cost incorporating distance and uphill slope penalty."""
    step_dist = math.hypot(r1 - r0, c1 - c0)
    if step_dist == 0.0:
        return 0.0
    if spec.slope_penalty <= 0.0:
        return step_dist
    dz = float(s.elevation[r1, c1]) - float(s.elevation[r0, c0])
    grade = max(0.0, dz / (step_dist * cell_size_m))
    return step_dist * (1.0 + spec.slope_penalty * grade)


def _move_unit_toward(
    u: Unit,
    target: tuple[int, int],
    s: State,
    sc: Scenario,
    spec: UnitSpec,
    stop_range: int = 0,
) -> int:
    """Advance unit toward target respecting speed, terrain cost, and fire safety.

    Returns number of cell transitions taken this tick.
    """
    if _chebyshev((u.row, u.col), target) <= stop_range:
        return 0

    size = s.burn.shape[0]
    budget = float(u.move_budget) + float(spec.speed)
    steps_taken = 0
    visited: set[tuple[int, int]] = {(u.row, u.col)}

    while budget >= 0.99 and _chebyshev((u.row, u.col), target) > stop_range:
        candidates: list[tuple[float, float, int, int]] = []
        cur_dist = math.hypot(target[0] - u.row, target[1] - u.col)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = u.row + dr, u.col + dc
                if not (0 <= nr < size and 0 <= nc < size):
                    continue
                if (nr, nc) in visited:
                    continue
                # Ground units refuse to walk through active high-intensity flames.
                if (
                    spec.hazard_intensity_limit is not None
                    and s.burn_state[nr, nc] == BurnState.BURNING
                    and float(s.intensity[nr, nc]) > spec.hazard_intensity_limit
                ):
                    continue
                cost = compute_move_cost(s, u.row, u.col, nr, nc, spec, sc.cell_size_m)
                new_dist = math.hypot(target[0] - nr, target[1] - nc)
                if new_dist < cur_dist + 0.05:
                    # Slight preference for reducing distance, then lower cost, deterministic tiebreak.
                    candidates.append((new_dist + 0.05 * cost, cost, nr, nc))
        if not candidates:
            break
        candidates.sort()
        _, cost, nr, nc = candidates[0]
        if cost > budget + 1e-6:
            break
        budget -= cost
        u.travel_distance += math.hypot(nr - u.row, nc - u.col)
        u.row, u.col = nr, nc
        visited.add((nr, nc))
        steps_taken += 1

    u.move_budget = min(budget, float(spec.speed) * 0.5)
    return steps_taken


def _is_valid_task(task: str) -> bool:
    return task in {t.value for t in TaskType}


def validate_action_plan(
    plan: ActionPlan,
    state: State,
    scenario: Scenario,
) -> ValidationResult:
    """Validate an ActionPlan against current authoritative State and Scenario."""
    issues: list[ValidationIssue] = []
    accepted: list[ActionAssignment] = []

    if plan.based_on_state_version != state.state_version:
        issues.append(
            ValidationIssue(
                unit_id=None,
                code="STALE_PLAN",
                message=(
                    f"Plan based on state_version {plan.based_on_state_version}, "
                    f"current is {state.state_version}"
                ),
            )
        )
        return ValidationResult(valid=False, accepted=(), rejected=tuple(issues))

    if state.tick > plan.valid_until_tick:
        issues.append(
            ValidationIssue(
                unit_id=None,
                code="EXPIRED_PLAN",
                message=f"Plan valid_until_tick {plan.valid_until_tick} < current tick {state.tick}",
            )
        )
        return ValidationResult(valid=False, accepted=(), rejected=tuple(issues))

    unit_map = {u.id: u for u in state.units}
    size = state.burn.shape[0]
    seen_units: set[str] = set()

    for asg in plan.assignments:
        if asg.unit_id in seen_units:
            issues.append(
                ValidationIssue(asg.unit_id, "DUPLICATE_UNIT", "Unit assigned more than once")
            )
            continue
        seen_units.add(asg.unit_id)

        unit = unit_map.get(asg.unit_id)
        if unit is None:
            issues.append(ValidationIssue(asg.unit_id, "UNKNOWN_UNIT", "Unit not found in fleet"))
            continue
        if not unit.available:
            issues.append(ValidationIssue(unit.id, "UNIT_UNAVAILABLE", "Unit is unavailable"))
            continue
        if not _is_valid_task(asg.task):
            issues.append(ValidationIssue(unit.id, "INVALID_TASK", f"Unknown task {asg.task!r}"))
            continue
        if unit.cooldown > 0 and asg.task != TaskType.HOLD.value:
            issues.append(
                ValidationIssue(unit.id, "UNIT_COOLDOWN", f"Unit on cooldown ({unit.cooldown})")
            )
            continue

        spec = get_unit_spec(unit.kind)

        if asg.task == TaskType.HOLD.value:
            accepted.append(asg)
            continue

        if asg.task == TaskType.REFILL.value:
            accepted.append(asg)
            continue

        # MOVE, SUPPRESS, FIREBREAK require an in-bounds target coordinate.
        if asg.target is None or len(asg.target) != 2:
            issues.append(
                ValidationIssue(unit.id, "MISSING_TARGET", f"Task {asg.task} requires target")
            )
            continue
        tr, tc = int(asg.target[0]), int(asg.target[1])
        if not (0 <= tr < size and 0 <= tc < size):
            issues.append(
                ValidationIssue(unit.id, "OUT_OF_BOUNDS", f"Target {(tr, tc)} out of bounds")
            )
            continue

        if asg.task == TaskType.MOVE.value:
            if (
                spec.hazard_intensity_limit is not None
                and state.burn_state[tr, tc] == BurnState.BURNING
                and float(state.intensity[tr, tc]) > spec.hazard_intensity_limit
            ):
                issues.append(
                    ValidationIssue(
                        unit.id,
                        "HAZARDOUS_TARGET",
                        f"Ground unit cannot enter high-intensity fire at {(tr, tc)}",
                    )
                )
                continue
            accepted.append(asg)
            continue

        if asg.task == TaskType.SUPPRESS.value:
            if not spec.can_suppress:
                issues.append(
                    ValidationIssue(unit.id, "CAPABILITY_MISMATCH", f"{unit.kind} cannot suppress")
                )
                continue
            cost = spec.suppress_cost if asg.resource_cost is None else float(asg.resource_cost)
            if cost < 0 or unit.remaining + 1e-6 < cost:
                issues.append(
                    ValidationIssue(
                        unit.id,
                        "INSUFFICIENT_RESOURCE",
                        f"Remaining {unit.remaining:.1f} < suppress cost {cost:.1f}",
                    )
                )
                continue
            accepted.append(asg)
            continue

        if asg.task == TaskType.FIREBREAK.value:
            if not spec.can_firebreak:
                issues.append(
                    ValidationIssue(
                        unit.id, "CAPABILITY_MISMATCH", f"{unit.kind} cannot build firebreaks"
                    )
                )
                continue
            cost = spec.firebreak_cost if asg.resource_cost is None else float(asg.resource_cost)
            if cost < 0 or unit.remaining + 1e-6 < cost:
                issues.append(
                    ValidationIssue(
                        unit.id,
                        "INSUFFICIENT_RESOURCE",
                        f"Remaining {unit.remaining:.1f} < firebreak cost {cost:.1f}",
                    )
                )
                continue
            if state.burn_state[tr, tc] != BurnState.UNBURNED:
                issues.append(
                    ValidationIssue(
                        unit.id,
                        "INVALID_TARGET_STATE",
                        f"Cannot build firebreak on non-unburned cell {(tr, tc)}",
                    )
                )
                continue
            accepted.append(asg)
            continue

    return ValidationResult(
        valid=len(issues) == 0,
        accepted=tuple(accepted),
        rejected=tuple(issues),
    )


def _apply_suppression_drop(state: State, tr: int, tc: int, spec: UnitSpec) -> int:
    """Apply unit suppression/retardant effect and knock down low-intensity flame."""
    size = state.burn.shape[0]
    affected = 0
    offsets = [(0, 0, 1.0)]
    if spec.suppression_radius >= 1:
        offsets.extend([(-1, 0, 0.55), (1, 0, 0.55), (0, -1, 0.55), (0, 1, 0.55)])

    for dr, dc, weight in offsets:
        r, c = tr + dr, tc + dc
        if not (0 <= r < size and 0 <= c < size):
            continue
        power = spec.suppression_power * weight
        state.suppression[r, c] = np.float32(min(1.0, float(state.suppression[r, c]) + power))
        if state.burn_state[r, c] == BurnState.BURNING:
            state.intensity[r, c] = np.float32(float(state.intensity[r, c]) * (1.0 - 0.60 * weight))
            if (
                float(state.suppression[r, c]) >= EXTINGUISH_SUPPRESSION_MIN
                and float(state.intensity[r, c]) <= EXTINGUISH_INTENSITY_MAX
            ):
                state.burn_state[r, c] = BurnState.EXTINGUISHED
                state.intensity[r, c] = 0.0
        affected += 1
    return affected


def execute_action_plan(
    plan: ActionPlan,
    state: State,
    scenario: Scenario,
) -> tuple[ValidationResult, list[ActionOutcome]]:
    """Validate and execute an ActionPlan against the authoritative State.

    Only accepted assignments are executed. Cooldowns tick down once per step for
    every unit before executing accepted assignments.
    """
    # Tick down cooldowns once per external tick prior to validating assignments?
    # Better: validate against current committed state first, then tick cooldowns
    # for idle/cooling units that were not executed.
    validation = validate_action_plan(plan, state, scenario)
    unit_map = {u.id: u for u in state.units}
    outcomes: list[ActionOutcome] = []

    assigned_ids = {a.unit_id for a in validation.accepted}
    for u in state.units:
        if u.cooldown > 0 and u.id not in assigned_ids:
            u.cooldown -= 1
            if u.cooldown == 0 and u.status == "acting":
                u.status = "idle"

    for asg in sorted(validation.accepted, key=lambda a: a.unit_id):
        u = unit_map[asg.unit_id]
        spec = get_unit_spec(u.kind)

        if asg.task == TaskType.HOLD.value:
            u.status = "idle"
            outcomes.append(ActionOutcome(u.id, asg.task, None, True, "holding"))
            continue

        if asg.task == TaskType.REFILL.value:
            station = asg.target if asg.target is not None else _nearest_refill(u, scenario)
            u.target = (int(station[0]), int(station[1]))
            if _chebyshev((u.row, u.col), u.target) <= 1:
                added = min(spec.refill_rate, u.capacity - u.remaining)
                u.remaining = min(u.capacity, u.remaining + spec.refill_rate)
                u.status = "refilling" if u.remaining < u.capacity else "idle"
                if added > 0 and u.remaining >= u.capacity:
                    u.refills += 1
                    u.target = None
                outcomes.append(
                    ActionOutcome(u.id, asg.task, u.target, True, "refilled", 0.0, 0)
                )
            else:
                _move_unit_toward(u, u.target, state, scenario, spec, stop_range=1)
                u.status = "moving"
                outcomes.append(
                    ActionOutcome(u.id, asg.task, u.target, True, "moving_to_refill", 0.0, 0)
                )
            continue

        tr, tc = int(asg.target[0]), int(asg.target[1])
        u.target = (tr, tc)

        if asg.task == TaskType.MOVE.value:
            _move_unit_toward(u, (tr, tc), state, scenario, spec, stop_range=0)
            u.status = "idle" if (u.row, u.col) == (tr, tc) else "moving"
            outcomes.append(ActionOutcome(u.id, asg.task, (tr, tc), True, "moved", 0.0, 0))
            continue

        if asg.task == TaskType.SUPPRESS.value:
            cost = spec.suppress_cost if asg.resource_cost is None else float(asg.resource_cost)
            if _chebyshev((u.row, u.col), (tr, tc)) > spec.attack_range:
                _move_unit_toward(u, (tr, tc), state, scenario, spec, stop_range=spec.attack_range)
            if _chebyshev((u.row, u.col), (tr, tc)) <= spec.attack_range:
                affected = _apply_suppression_drop(state, tr, tc, spec)
                u.remaining = max(0.0, u.remaining - cost)
                u.resource_used += cost
                u.drops += 1
                u.cooldown = spec.cooldown_suppress
                u.status = "acting"
                if state.burn_state[tr, tc] != BurnState.BURNING and state.suppression[tr, tc] >= 0.7:
                    u.target = None
                outcomes.append(
                    ActionOutcome(u.id, asg.task, (tr, tc), True, "suppressed", cost, affected)
                )
            else:
                u.status = "moving"
                outcomes.append(
                    ActionOutcome(u.id, asg.task, (tr, tc), True, "en_route", 0.0, 0)
                )
            continue

        if asg.task == TaskType.FIREBREAK.value:
            cost = spec.firebreak_cost if asg.resource_cost is None else float(asg.resource_cost)
            if _chebyshev((u.row, u.col), (tr, tc)) > spec.attack_range:
                _move_unit_toward(u, (tr, tc), state, scenario, spec, stop_range=spec.attack_range)
            if _chebyshev((u.row, u.col), (tr, tc)) <= spec.attack_range:
                state.firebreak_resistance[tr, tc] = np.float32(
                    max(float(state.firebreak_resistance[tr, tc]), spec.firebreak_resistance)
                )
                state.firebreak[tr, tc] = True
                u.remaining = max(0.0, u.remaining - cost)
                u.resource_used += cost
                u.firebreaks_built += 1
                u.cooldown = spec.cooldown_firebreak
                u.status = "acting"
                u.target = None
                outcomes.append(
                    ActionOutcome(u.id, asg.task, (tr, tc), True, "firebreak_built", cost, 1)
                )
            else:
                u.status = "moving"
                outcomes.append(
                    ActionOutcome(u.id, asg.task, (tr, tc), True, "en_route", 0.0, 0)
                )
            continue

    for issue in validation.rejected:
        outcomes.append(
            ActionOutcome(
                unit_id=issue.unit_id or "",
                task="",
                target=None,
                executed=False,
                reason=f"{issue.code}: {issue.message}",
            )
        )

    return validation, outcomes


def _asset_weight_map(shape: tuple[int, int], assets: tuple) -> np.ndarray:
    if not assets:
        return np.ones(shape, dtype=np.float32)
    ys, xs = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    w = np.ones(shape, dtype=np.float32)
    for r, c in assets:
        dist2 = (ys - float(r)) ** 2 + (xs - float(c)) ** 2
        w += 3.0 * np.exp(-dist2 / (2.0 * 9.0 * 9.0)).astype(np.float32)
    return w


def plan_for_policy(
    snapshot: SimulationSnapshot,
    policy: str,
    scenario: Scenario,
) -> ActionPlan:
    """Build a bounded deterministic ActionPlan from an immutable snapshot."""
    if policy == "freeburn":
        return ActionPlan(
            based_on_state_version=snapshot.state_version,
            valid_until_tick=snapshot.tick,
            assignments=(),
            plan_id=f"freeburn-{snapshot.tick}",
            source="deterministic",
        )

    burning_cells = np.argwhere(snapshot.burn_state == BurnState.BURNING)
    r_map = risk(snapshot)
    risk_cells = np.argwhere(r_map > 0.0)

    if len(burning_cells) == 0 and len(risk_cells) == 0:
        return ActionPlan(
            based_on_state_version=snapshot.state_version,
            valid_until_tick=snapshot.tick,
            assignments=(),
            plan_id=f"{policy}-{snapshot.tick}",
            source="deterministic",
        )

    asset_w = _asset_weight_map(snapshot.fuel_load.shape, scenario.assets)
    assignments: list[ActionAssignment] = []
    used_targets: set[tuple[int, int]] = set()

    for u in sorted(snapshot.units, key=lambda x: x.id):
        if not u.available or u.cooldown > 0:
            continue
        spec = get_unit_spec(u.kind)

        # Refill at nearest station when too low to perform an action.
        if u.remaining < spec.min_action_cost:
            station = _nearest_refill(u, scenario)
            assignments.append(ActionAssignment(u.id, TaskType.REFILL.value, station))
            continue

        if policy == "greedy":
            # Greedy: direct attack on highest-intensity active cell (no asset weighting, no firebreaks).
            if len(burning_cells) == 0:
                continue
            scored = sorted(
                (
                    (
                        -float(snapshot.fire_intensity[int(y), int(x)]),
                        abs(int(y) - u.row) + abs(int(x) - u.col),
                        int(y),
                        int(x),
                    )
                    for y, x in burning_cells
                    if (int(y), int(x)) not in used_targets
                )
            )
            if not scored:
                scored = sorted(
                    (
                        (
                            -float(snapshot.fire_intensity[int(y), int(x)]),
                            abs(int(y) - u.row) + abs(int(x) - u.col),
                            int(y),
                            int(x),
                        )
                        for y, x in burning_cells
                    )
                )
            _, _, ty, tx = scored[0]
            used_targets.add((ty, tx))
            assignments.append(
                ActionAssignment(u.id, TaskType.SUPPRESS.value, (ty, tx), spec.suppress_cost)
            )
            continue

        # risk_aware: role-specialized, wind- and asset-weighted containment.
        if u.kind == UnitKind.DOZER.value and spec.can_firebreak and u.remaining >= spec.firebreak_cost:
            # Cut firebreaks on highest asset-weighted downwind risk cells not yet reinforced.
            fb_candidates = [
                (
                    -float(r_map[int(y), int(x)] * asset_w[int(y), int(x)]),
                    abs(int(y) - u.row) + abs(int(x) - u.col),
                    int(y),
                    int(x),
                )
                for y, x in risk_cells
                if snapshot.burn_state[int(y), int(x)] == BurnState.UNBURNED
                and not snapshot.firebreak[int(y), int(x)]
                and (int(y), int(x)) not in used_targets
            ]
            if fb_candidates:
                fb_candidates.sort()
                _, _, ty, tx = fb_candidates[0]
                used_targets.add((ty, tx))
                assignments.append(
                    ActionAssignment(u.id, TaskType.FIREBREAK.value, (ty, tx), spec.firebreak_cost)
                )
                continue

        if u.kind == UnitKind.AERIAL.value and len(burning_cells) > 0:
            # Aerial prioritizes hottest head-fire cells threatening assets.
            air_candidates = sorted(
                (
                    (
                        -float(snapshot.fire_intensity[int(y), int(x)] * asset_w[int(y), int(x)])
                        * (1.0 - 0.6 * float(snapshot.suppression[int(y), int(x)])),
                        int(y),
                        int(x),
                    )
                    for y, x in burning_cells
                    if (int(y), int(x)) not in used_targets
                )
            )
            if air_candidates:
                _, ty, tx = air_candidates[0]
                used_targets.add((ty, tx))
                assignments.append(
                    ActionAssignment(u.id, TaskType.SUPPRESS.value, (ty, tx), spec.suppress_cost)
                )
                continue

        # Engines and crews suppress high-risk unburned front cells or intense reachable burning cells.
        sup_candidates = [
            (
                -float(r_map[int(y), int(x)] * asset_w[int(y), int(x)]),
                abs(int(y) - u.row) + abs(int(x) - u.col),
                int(y),
                int(x),
            )
            for y, x in risk_cells
            if (int(y), int(x)) not in used_targets
            and float(snapshot.suppression[int(y), int(x)]) < 0.75
        ]
        if not sup_candidates and len(burning_cells) > 0:
            sup_candidates = [
                (
                    -float(snapshot.fire_intensity[int(y), int(x)] * asset_w[int(y), int(x)]),
                    abs(int(y) - u.row) + abs(int(x) - u.col),
                    int(y),
                    int(x),
                )
                for y, x in burning_cells
                if (int(y), int(x)) not in used_targets
                and float(snapshot.suppression[int(y), int(x)]) < 0.75
            ]
        if sup_candidates:
            sup_candidates.sort()
            _, _, ty, tx = sup_candidates[0]
            used_targets.add((ty, tx))
            assignments.append(
                ActionAssignment(u.id, TaskType.SUPPRESS.value, (ty, tx), spec.suppress_cost)
            )

    return ActionPlan(
        based_on_state_version=snapshot.state_version,
        valid_until_tick=snapshot.tick,
        assignments=tuple(assignments),
        plan_id=f"{policy}-{snapshot.tick}",
        source="deterministic",
    )


def dispatch(
    s: State,
    units: list[Unit],
    policy: str,
    scenario: Scenario | None = None,
) -> list[ActionOutcome]:
    """Backward-compatible wrapper that routes dispatch through ActionPlan validation."""
    if policy == "freeburn":
        return []
    sc = scenario if scenario is not None else Scenario()
    s.units = units
    snap = s.snapshot()
    plan = plan_for_policy(snap, policy, sc)
    _, outcomes = execute_action_plan(plan, s, sc)
    return outcomes
