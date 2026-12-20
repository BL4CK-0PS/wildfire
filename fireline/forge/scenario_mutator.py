"""Controlled, reproducible scenario mutation engine preserving constraints & lineage."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from ..contracts import Coordinate, GRID_SIZE
from .config import MUTATION_VERSION
from .errors import MutationError
from .scenario import ForgeScenario, MutationProvenance
from .scenario_validator import validate_scenario

MutationIntensity = Literal["low", "medium", "high"]
MutationTarget = Literal[
    "wind_dir",
    "wind_speed",
    "moisture",
    "slope",
    "ignition",
    "firebreak_strength",
    "asset_location",
    "asset_priority",
    "resources",
    "water_supply",
    "fire_intensity",
    "horizon",
]

_INTENSITY_SCALE: dict[MutationIntensity, float] = {
    "low": 0.4,
    "medium": 0.85,
    "high": 1.35,
}


def mutate_scenario(
    parent: ForgeScenario,
    *,
    mutation_seed: int,
    intensity: MutationIntensity = "medium",
    targets: list[MutationTarget] | None = None,
    hard_case_bias: bool = False,
) -> ForgeScenario:
    """Produce a valid, lineage-tracked variant of `parent`."""
    validate_scenario(parent, raise_on_error=True)
    rng = np.random.default_rng(int(mutation_seed))
    scale = _INTENSITY_SCALE[intensity]
    chosen = targets or [
        "wind_dir",
        "wind_speed",
        "moisture",
        "slope",
        "firebreak_strength",
    ]
    if not chosen:
        raise MutationError("At least one mutation target must be specified.")

    m = parent.mission.model_copy(deep=True)
    terrain = parent.terrain.model_copy(deep=True)
    firebreaks = [fb.model_copy(deep=True) for fb in parent.firebreaks]
    resources = [r.model_copy(deep=True) for r in parent.resources]
    asset_priorities = dict(parent.asset_priorities)
    water_limit = parent.water_supply_limit
    init_radius = parent.initial_fire_radius
    changed: dict[str, Any] = {}

    for t in chosen:
        if t == "wind_dir":
            delta = float(rng.uniform(-45.0, 45.0) * scale)
            new_dir = round((m.wind_dir_deg + delta) % 360.0, 3)
            changed["wind_dir_deg"] = {"from": m.wind_dir_deg, "to": new_dir}
            m.wind_dir_deg = new_dir
        elif t == "wind_speed":
            delta = float((rng.uniform(0.5, 4.0) if hard_case_bias else rng.uniform(-2.5, 3.0)) * scale)
            new_ws = round(float(np.clip(m.wind_speed + delta, 0.5, 22.0)), 3)
            changed["wind_speed"] = {"from": m.wind_speed, "to": new_ws}
            m.wind_speed = new_ws
        elif t == "moisture":
            delta = float((rng.uniform(-0.10, -0.02) if hard_case_bias else rng.uniform(-0.08, 0.08)) * scale)
            new_mo = round(float(np.clip(m.moisture + delta, 0.06, 0.70)), 4)
            changed["moisture"] = {"from": m.moisture, "to": new_mo}
            m.moisture = new_mo
        elif t == "slope":
            de = float(rng.uniform(-0.12, 0.15) * scale)
            ds = float(rng.uniform(-0.10, 0.10) * scale)
            new_e = round(float(np.clip(terrain.slope_bias_east + de, -0.42, 0.42)), 4)
            new_s = round(float(np.clip(terrain.slope_bias_south + ds, -0.42, 0.42)), 4)
            changed["slope_bias"] = {
                "from": [terrain.slope_bias_east, terrain.slope_bias_south],
                "to": [new_e, new_s],
            }
            terrain.slope_bias_east = new_e
            terrain.slope_bias_south = new_s
        elif t == "ignition":
            ign = m.ignitions[0]
            dr = int(np.clip(rng.integers(-6, 7) * scale, -10, 10))
            dc = int(np.clip(rng.integers(-6, 7) * scale, -10, 10))
            nr = max(2, min(GRID_SIZE - 3, ign.row + dr))
            nc = max(2, min(GRID_SIZE - 3, ign.col + dc))
            asset_coords = {a.as_tuple() for a in m.assets}
            fb_coords = {(fb.row, fb.col) for fb in firebreaks}
            if (nr, nc) not in asset_coords and (nr, nc) not in fb_coords:
                changed["ignition_0"] = {"from": [ign.row, ign.col], "to": [nr, nc]}
                m.ignitions[0] = Coordinate(row=nr, col=nc)
        elif t == "firebreak_strength" and firebreaks:
            mult = float(rng.uniform(0.55, 0.90) if hard_case_bias else rng.uniform(0.65, 1.25))
            old_mean = round(sum(fb.resistance for fb in firebreaks) / len(firebreaks), 3)
            for fb in firebreaks:
                fb.resistance = round(float(np.clip(fb.resistance * mult, 0.15, 1.0)), 3)
            new_mean = round(sum(fb.resistance for fb in firebreaks) / len(firebreaks), 3)
            changed["firebreak_resistance_mean"] = {"from": old_mean, "to": new_mean}
        elif t == "asset_location" and m.assets:
            idx = int(rng.integers(0, len(m.assets)))
            a = m.assets[idx]
            nr = max(2, min(GRID_SIZE - 3, a.row + int(rng.integers(-4, 5))))
            nc = max(2, min(GRID_SIZE - 3, a.col + int(rng.integers(-4, 5))))
            if (nr, nc) not in {x.as_tuple() for x in m.ignitions}:
                changed[f"asset_{m.asset_ids[idx]}"] = {"from": [a.row, a.col], "to": [nr, nc]}
                m.assets[idx] = Coordinate(row=nr, col=nc)
        elif t == "asset_priority" and m.asset_ids:
            aid = m.asset_ids[int(rng.integers(0, len(m.asset_ids)))]
            old_p = asset_priorities.get(aid, 1.0)
            new_p = round(float(np.clip(old_p + rng.uniform(-1.0, 2.5) * scale, 0.5, 10.0)), 2)
            asset_priorities[aid] = new_p
            changed[f"priority_{aid}"] = {"from": old_p, "to": new_p}
        elif t == "resources" and resources:
            if hard_case_bias and len(resources) > 2:
                drop_idx = int(rng.integers(0, len(resources)))
                removed = resources.pop(drop_idx)
                changed["removed_resource"] = removed.id
            else:
                r_item = resources[int(rng.integers(0, len(resources)))]
                old_cap = r_item.capacity
                new_cap = round(float(np.clip(old_cap * rng.uniform(0.65, 1.25), 30.0, 300.0)), 1)
                r_item.capacity = new_cap
                if r_item.remaining is not None:
                    r_item.remaining = min(r_item.remaining, new_cap)
                changed[f"resource_capacity_{r_item.id}"] = {"from": old_cap, "to": new_cap}
        elif t == "water_supply":
            mult = float(rng.uniform(0.35, 0.75) if hard_case_bias else rng.uniform(0.5, 1.3))
            new_w = round(float(np.clip(water_limit * mult, 60.0, 1_000_000.0)), 1)
            changed["water_supply_limit"] = {"from": water_limit, "to": new_w}
            water_limit = new_w
        elif t == "fire_intensity":
            new_r = int(np.clip(init_radius + (1 if hard_case_bias else int(rng.integers(-1, 2))), 0, 3))
            if new_r != init_radius:
                changed["initial_fire_radius"] = {"from": init_radius, "to": new_r}
                init_radius = new_r
        elif t == "horizon":
            delta_s = int(rng.integers(-6, 10) * scale)
            new_steps = int(np.clip(m.steps + delta_s, 10, 120))
            changed["steps"] = {"from": m.steps, "to": new_steps}
            m.steps = new_steps

    m.scenario_id = f"{parent.scenario_id[:46]}_m{int(mutation_seed) % 99999:05d}"
    child = parent.model_copy(
        update={
            "mission": m,
            "terrain": terrain,
            "firebreaks": firebreaks,
            "resources": resources,
            "asset_priorities": asset_priorities,
            "water_supply_limit": water_limit,
            "initial_fire_radius": init_radius,
            "mutation": MutationProvenance(
                parent_scenario_id=parent.scenario_id,
                root_scenario_id=parent.root_scenario_id,
                mutation_seed=int(mutation_seed),
                mutation_version=MUTATION_VERSION,
                intensity=intensity,
                parameters_changed=changed,
            ),
        }
    )
    if child.content_hash() == parent.content_hash():
        raise MutationError(f"Mutation with seed {mutation_seed} produced duplicate of {parent.scenario_id}")
    validate_scenario(child, raise_on_error=True)
    return child
