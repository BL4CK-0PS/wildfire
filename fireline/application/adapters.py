"""Adapters translating between shared Pydantic contracts and kernel dataclasses.

Keeps Kishanth's Pydantic boundary models (`fireline.contracts`) cleanly decoupled
from Dharshan's authoritative simulation dataclasses (`fireline.models`) without
modifying either teammate's module.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from ..contracts import (
    ActionPlan as ContractActionPlan,
    ActionTask,
    MissionConfig,
)
from ..models import (
    ActionAssignment as ModelActionAssignment,
    ActionPlan as ModelActionPlan,
    Scenario,
    SimulationSnapshot,
    TaskType,
)

# Explicit mapping from contracts.ActionTask -> models.TaskType values.
TASK_MAPPING: dict[ActionTask, TaskType] = {
    ActionTask.SUPPRESS: TaskType.SUPPRESS,
    ActionTask.FIREBREAK: TaskType.FIREBREAK,
    ActionTask.HOLD_ASSET: TaskType.HOLD,
    ActionTask.REFILL: TaskType.REFILL,
    ActionTask.TRANSIT: TaskType.MOVE,
}


def action_task_to_task_type(task: ActionTask) -> str:
    """Convert a Pydantic ActionTask enum value to the kernel TaskType string."""
    mapped = TASK_MAPPING.get(task)
    if mapped is None:
        raise ValueError(f"Unsupported ActionTask for kernel translation: {task!r}")
    return mapped.value


def mission_config_to_scenario(config: MissionConfig) -> Scenario:
    """Translate a validated MissionConfig into Dharshan's Scenario dataclass."""
    scenario = Scenario(
        seed=int(config.seed),
        steps=int(config.steps),
        wind_speed=float(config.wind_speed),
        wind_dir_deg=float(config.wind_dir_deg),
        moisture=float(config.moisture),
        substeps=int(config.substeps),
        ignitions=tuple(c.as_tuple() for c in config.ignitions),
        assets=tuple(c.as_tuple() for c in config.assets),
        scenario_id=config.scenario_id,
        grid_size=int(config.grid_size),
        cell_size_m=float(config.cell_size_m),
        tick_minutes=float(config.tick_duration_min),
        elevation=tuple(map(tuple, config.elevation)) if config.elevation else None,
        fuel=tuple(map(tuple, config.fuel)) if config.fuel else None,
    )
    scenario.validate()
    return scenario


def contract_plan_to_model_plan(
    plan: ContractActionPlan,
    *,
    plan_id: str = "",
) -> ModelActionPlan:
    """Translate a validated contracts.ActionPlan into a models.ActionPlan.

    Preserves state_version freshness, planning horizon, target (row, col) tuples,
    and mapped task strings so SimulationKernel.step(action_plan=...) can validate
    and execute the plan directly without double execution.
    """
    converted: list[ModelActionAssignment] = []
    for item in plan.assignments:
        task_value = action_task_to_task_type(item.task)
        target_tuple = item.target.as_tuple() if item.target is not None else None
        converted.append(
            ModelActionAssignment(
                unit_id=item.unit_id,
                task=task_value,
                target=target_tuple,
                resource_cost=float(item.resource_cost),
            )
        )

    resolved_plan_id = plan_id or f"{plan.directive_strategy.value}_t{plan.based_on_tick}_v{plan.based_on_state_version}"
    return ModelActionPlan(
        based_on_state_version=int(plan.based_on_state_version),
        valid_until_tick=int(plan.valid_until_tick),
        assignments=tuple(converted),
        plan_id=resolved_plan_id,
        source=plan.directive_source,
    )


def mission_config_hash(config: MissionConfig) -> str:
    """Compute a deterministic short SHA-256 hash of a MissionConfig."""
    raw = json.dumps(
        config.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _compact_grid(arr: np.ndarray, decimals: int = 3) -> list[list[float | int | bool]]:
    if arr.dtype == np.bool_:
        return arr.astype(int).tolist()
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(int).tolist()
    return np.round(arr.astype(np.float32), decimals).tolist()


def snapshot_to_dict(
    snapshot: SimulationSnapshot,
    *,
    include_grids: bool = False,
) -> dict[str, Any]:
    """Serialize an immutable SimulationSnapshot into a JSON-safe dictionary."""
    active_coords = np.argwhere(snapshot.burn_state == 1)
    burned_coords = np.argwhere(snapshot.burned)
    firebreak_coords = np.argwhere(snapshot.firebreak)

    payload: dict[str, Any] = {
        "scenario_id": snapshot.scenario_id,
        "tick": int(snapshot.tick),
        "state_version": int(snapshot.state_version),
        "substep": int(snapshot.substep),
        "active_cells": int(len(active_coords)),
        "burned_cells": int(len(burned_coords)),
        "firebreak_cells": int(len(firebreak_coords)),
        "breach_count": int(snapshot.breach_count),
        "spot_ignitions": int(snapshot.spot_ignitions),
        "units": [u.to_dict() for u in snapshot.units],
    }

    if include_grids:
        payload["grids"] = {
            "burn_state": _compact_grid(snapshot.burn_state),
            "burn_progress": _compact_grid(snapshot.burn_progress),
            "fire_intensity": _compact_grid(snapshot.fire_intensity),
            "suppression": _compact_grid(snapshot.suppression),
            "firebreak": _compact_grid(snapshot.firebreak),
            "fuel_load": _compact_grid(snapshot.fuel_load),
            "fuel_moisture": _compact_grid(snapshot.fuel_moisture),
            "elevation": _compact_grid(snapshot.elevation, decimals=1),
        }

    return payload


def snapshot_to_frame_dict(
    snapshot: SimulationSnapshot,
    scenario: Scenario,
    *,
    run_id: str,
    status: str,
    metrics: dict[str, Any],
    asset_ids: list[str] | None = None,
    include_grids: bool = True,
) -> dict[str, Any]:
    """Serialize an authoritative SimulationSnapshot into a compact dashboard frame."""
    rows, cols = snapshot.burn_state.shape
    resolved_ids = asset_ids or [f"A{i+1}" for i in range(len(scenario.assets))]
    assets = [
        {
            "id": resolved_ids[i] if i < len(resolved_ids) else f"A{i+1}",
            "row": int(r),
            "col": int(c),
            "burned": bool(snapshot.burned[r, c]),
        }
        for i, (r, c) in enumerate(scenario.assets)
    ]

    frame: dict[str, Any] = {
        "run_id": run_id,
        "scenario_id": snapshot.scenario_id,
        "tick": int(snapshot.tick),
        "sim_minutes": float(metrics.get("sim_minutes", snapshot.tick * scenario.tick_minutes)),
        "state_version": int(snapshot.state_version),
        "status": status,
        "grid_size": [int(rows), int(cols)],
        "cell_size_m": float(scenario.cell_size_m),
        "wind": {
            "speed_ms": float(scenario.wind_speed),
            "dir_deg": float(scenario.wind_dir_deg),
        },
        "assets": assets,
        "units": [u.to_dict() for u in snapshot.units],
        "metrics": dict(metrics),
    }

    if include_grids:
        frame["layers"] = {
            "burn_state": snapshot.burn_state.astype(int).ravel().tolist(),
            "intensity": np.round(snapshot.fire_intensity.astype(np.float32), 2).ravel().tolist(),
            "fuel": np.round(snapshot.fuel_load.astype(np.float32), 3).ravel().tolist(),
            "moisture": np.round(snapshot.fuel_moisture.astype(np.float32), 3).ravel().tolist(),
            "elevation": np.round(snapshot.elevation.astype(np.float32), 1).ravel().tolist(),
            "firebreak": snapshot.firebreak.astype(int).ravel().tolist(),
            "suppression": np.round(snapshot.suppression.astype(np.float32), 2).ravel().tolist(),
        }

    return frame
