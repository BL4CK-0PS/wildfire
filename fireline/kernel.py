from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .agents import execute_action_plan, fleet, plan_for_policy
from .models import (
    ActionOutcome,
    ActionPlan,
    BurnState,
    CELL_AREA_HA,
    Scenario,
    SimulationSnapshot,
    State,
    Unit,
    ValidationResult,
)
from .physics import ignite, spread_step


class StateInvariantError(RuntimeError):
    """Raised when committed simulation state violates physical or contract invariants."""

    def __init__(self, violations: list[str]):
        self.violations = list(violations)
        super().__init__("State invariant violation(s): " + "; ".join(self.violations))


@dataclass(frozen=True)
class TickMetrics:
    tick: int
    sim_minutes: float
    state_version: int
    burned_cells: int
    burned_area_ha: float
    active_cells: int
    extinguished_cells: int
    firebreak_cells: int
    breach_count: int
    spot_ignitions: int
    asset_survival: float
    containment_ratio: float
    resource_drops: int
    firebreaks_built: int
    rejected_actions: int


@dataclass(frozen=True)
class StepResult:
    tick: int
    state_version: int
    validation: ValidationResult
    outcomes: tuple[ActionOutcome, ...]
    metrics: TickMetrics


def validate_state_invariants(
    state: State,
    scenario: Scenario,
    prev_burned: np.ndarray | None = None,
) -> None:
    """Verify all structural, numeric, physical, and unit invariants. Raises on violation."""
    violations: list[str] = []
    expected_shape = (scenario.grid_size, scenario.grid_size)

    float_fields = {
        "fuel": (state.fuel, 0.0, 1.0),
        "moisture": (state.moisture, 0.0, 1.0),
        "burn": (state.burn, 0.0, 1.0),
        "intensity": (state.intensity, 0.0, 20.0),
        "suppression": (state.suppression, 0.0, 1.0),
        "firebreak_resistance": (state.firebreak_resistance, 0.0, 1.0),
    }
    for name, (arr, lo, hi) in float_fields.items():
        if arr.shape != expected_shape:
            violations.append(f"{name} shape {arr.shape} != {expected_shape}")
            continue
        if arr.dtype != np.float32:
            violations.append(f"{name} dtype {arr.dtype} != float32")
        if not np.all(np.isfinite(arr)):
            violations.append(f"{name} contains NaN or Inf")
            continue
        min_v = float(arr.min())
        max_v = float(arr.max())
        if min_v < lo - 1e-6 or max_v > hi + 1e-6:
            violations.append(f"{name} out of range [{lo}, {hi}]: [{min_v:.4f}, {max_v:.4f}]")

    for name, arr in (("elevation", state.elevation), ("wind_u", state.wind_u), ("wind_v", state.wind_v)):
        if arr.shape != expected_shape:
            violations.append(f"{name} shape {arr.shape} != {expected_shape}")
            continue
        if arr.dtype != np.float32:
            violations.append(f"{name} dtype {arr.dtype} != float32")
        if not np.all(np.isfinite(arr)):
            violations.append(f"{name} contains NaN or Inf")

    for name, arr in (("burned", state.burned), ("firebreak", state.firebreak)):
        if arr.shape != expected_shape:
            violations.append(f"{name} shape {arr.shape} != {expected_shape}")
        elif arr.dtype != np.bool_:
            violations.append(f"{name} dtype {arr.dtype} != bool")

    if state.burn_state.shape != expected_shape:
        violations.append(f"burn_state shape {state.burn_state.shape} != {expected_shape}")
    elif state.burn_state.dtype != np.uint8:
        violations.append(f"burn_state dtype {state.burn_state.dtype} != uint8")
    elif not np.all(np.isin(state.burn_state, [0, 1, 2, 3])):
        violations.append("burn_state contains invalid enum values")

    if (
        state.firebreak.shape == expected_shape
        and state.firebreak_resistance.shape == expected_shape
        and np.any(state.firebreak != (state.firebreak_resistance > 0.0))
    ):
        violations.append("firebreak mask inconsistent with firebreak_resistance > 0")

    if prev_burned is not None and state.burned.shape == prev_burned.shape:
        if np.any(prev_burned & (~state.burned)):
            violations.append("burned cell reverted from True to False")

    if state.tick < 0:
        violations.append(f"tick must be >= 0, got {state.tick}")
    if state.state_version < 0:
        violations.append(f"state_version must be >= 0, got {state.state_version}")

    for u in state.units:
        if not (0 <= u.row < scenario.grid_size and 0 <= u.col < scenario.grid_size):
            violations.append(f"unit {u.id} out of bounds at {(u.row, u.col)}")
        if u.capacity <= 0 or not np.isfinite(u.capacity):
            violations.append(f"unit {u.id} invalid capacity {u.capacity}")
        if not np.isfinite(u.remaining) or u.remaining < -1e-6 or u.remaining > u.capacity + 1e-6:
            violations.append(f"unit {u.id} remaining {u.remaining} outside [0, {u.capacity}]")
        if u.cooldown < 0:
            violations.append(f"unit {u.id} negative cooldown {u.cooldown}")
        if u.drops < 0 or u.firebreaks_built < 0:
            violations.append(f"unit {u.id} negative action counter")

    if violations:
        raise StateInvariantError(violations)


def compute_metrics(state: State, scenario: Scenario, rejected_actions: int = 0) -> TickMetrics:
    burned_cells = int(state.burned.sum())
    active_cells = int((state.burn_state == BurnState.BURNING).sum())
    extinguished_cells = int((state.burn_state == BurnState.EXTINGUISHED).sum())
    firebreak_cells = int(state.firebreak.sum())
    total_affected = burned_cells + active_cells + extinguished_cells
    if total_affected == 0:
        containment = 1.0
    else:
        containment = float(np.clip(1.0 - (active_cells / total_affected), 0.0, 1.0))

    if scenario.assets:
        surv = sum(1 for r, c in scenario.assets if not bool(state.burned[r, c])) / len(
            scenario.assets
        )
    else:
        surv = 1.0

    return TickMetrics(
        tick=int(state.tick),
        sim_minutes=float(state.tick * scenario.tick_minutes),
        state_version=int(state.state_version),
        burned_cells=burned_cells,
        burned_area_ha=float(burned_cells * CELL_AREA_HA),
        active_cells=active_cells,
        extinguished_cells=extinguished_cells,
        firebreak_cells=firebreak_cells,
        breach_count=int(state.breach_count),
        spot_ignitions=int(state.spot_ignitions),
        asset_survival=float(surv),
        containment_ratio=containment,
        resource_drops=int(sum(u.drops for u in state.units)),
        firebreaks_built=int(sum(u.firebreaks_built for u in state.units)),
        rejected_actions=int(rejected_actions),
    )


class SimulationKernel:
    """Authoritative, deterministic single owner of SimulationState.

    Tick protocol:
      1. Read committed S(t)
      2. Validate & execute ActionPlan (supplied or generated from policy on snapshot)
      3. Advance fire physics over `scenario.substeps` substeps (dt_frac = 1 / substeps)
      4. Validate all state invariants (raises StateInvariantError on failure)
      5. Commit S(t+1) with incremented tick and state_version
      6. Record and return per-tick metrics & outcomes
    """

    def __init__(
        self,
        scenario: Scenario,
        units: list[Unit] | None = None,
        *,
        ignite_initial: bool = True,
    ) -> None:
        scenario.validate()
        self.scenario = scenario
        self._state = State.create(scenario)
        self._state.units = [u.copy() for u in (units if units is not None else fleet())]
        if ignite_initial and scenario.ignitions:
            ignite(self._state, scenario.ignitions)
        self._prev_burned = self._state.burned.copy()
        validate_state_invariants(self._state, self.scenario)
        self.history: list[TickMetrics] = []
        self.config_hash = scenario.config_hash()

    @property
    def state(self) -> State:
        """Direct access to authoritative state (intended for tests/kernel-owned consumers)."""
        return self._state

    @property
    def tick(self) -> int:
        return self._state.tick

    @property
    def state_version(self) -> int:
        return self._state.state_version

    def snapshot(self) -> SimulationSnapshot:
        """Return an immutable snapshot with read-only array copies."""
        return self._state.snapshot()

    def observe(self) -> dict:
        """Return a compact JSON-serializable observation summary."""
        m = compute_metrics(self._state, self.scenario)
        wu, wv = float(self._state.wind_u.mean()), float(self._state.wind_v.mean())
        return {
            "scenario_id": self.scenario.scenario_id,
            "config_hash": self.config_hash,
            "tick": m.tick,
            "sim_minutes": m.sim_minutes,
            "state_version": m.state_version,
            "burned_cells": m.burned_cells,
            "burned_area_ha": m.burned_area_ha,
            "active_cells": m.active_cells,
            "extinguished_cells": m.extinguished_cells,
            "firebreak_cells": m.firebreak_cells,
            "breach_count": m.breach_count,
            "spot_ignitions": m.spot_ignitions,
            "asset_survival": m.asset_survival,
            "containment_ratio": m.containment_ratio,
            "resource_drops": m.resource_drops,
            "firebreaks_built": m.firebreaks_built,
            "wind_mean_u": wu,
            "wind_mean_v": wv,
            "units": [u.to_dict() for u in self._state.units],
        }

    def step(
        self,
        action_plan: ActionPlan | None = None,
        *,
        policy: str = "risk_aware",
    ) -> StepResult:
        """Execute one deterministic 10-minute external tick."""
        np.copyto(self._prev_burned, self._state.burned)

        # Resolve action plan: validate supplied plan, or generate deterministic policy plan.
        if action_plan is None:
            snap = self._state.snapshot()
            plan = plan_for_policy(snap, policy, self.scenario)
        else:
            plan = action_plan

        validation, outcomes = execute_action_plan(plan, self._state, self.scenario)

        # Advance continuous-progress CA over internal substeps.
        dt_frac = 1.0 / float(self.scenario.substeps)
        for _ in range(self.scenario.substeps):
            spread_step(self._state, self.scenario, dt_frac=dt_frac, advance_tick=False)

        # Commit external tick and state version after invariants pass.
        self._state.tick += 1
        self._state.state_version += 1
        validate_state_invariants(self._state, self.scenario, prev_burned=self._prev_burned)

        metrics = compute_metrics(
            self._state, self.scenario, rejected_actions=len(validation.rejected)
        )
        self.history.append(metrics)
        return StepResult(
            tick=self._state.tick,
            state_version=self._state.state_version,
            validation=validation,
            outcomes=tuple(outcomes),
            metrics=metrics,
        )

    def run(self, steps: int | None = None, *, policy: str = "risk_aware") -> TickMetrics:
        """Run `steps` ticks (defaults to `scenario.steps`) headlessly without UI/API."""
        total = self.scenario.steps if steps is None else int(steps)
        for _ in range(total):
            self.step(policy=policy)
        return compute_metrics(self._state, self.scenario)
