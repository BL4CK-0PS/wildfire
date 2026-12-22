"""Pre-simulation validation for ForgeScenario configurations."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..contracts import GRID_SIZE
from .errors import ScenarioValidationError
from .scenario import ForgeScenario


@dataclass(frozen=True)
class ScenarioValidationResult:
    scenario_id: str
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "scenario_id": self.scenario_id,
            "valid": self.valid,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def validate_scenario(sc: ForgeScenario, *, raise_on_error: bool = False) -> ScenarioValidationResult:
    """Validate physical, operational, and structural consistency of a ForgeScenario."""
    errors: list[str] = []
    warnings: list[str] = []
    m = sc.mission

    # Numeric finiteness
    for label, val in [
        ("wind_speed", m.wind_speed),
        ("wind_dir_deg", m.wind_dir_deg),
        ("moisture", m.moisture),
        ("cell_size_m", m.cell_size_m),
        ("tick_duration_min", m.tick_duration_min),
        ("water_supply_limit", sc.water_supply_limit),
        ("uncertainty_level", sc.uncertainty_level),
        ("terrain.slope_bias_east", sc.terrain.slope_bias_east),
        ("terrain.slope_bias_south", sc.terrain.slope_bias_south),
        ("terrain.fuel_scale", sc.terrain.fuel_scale),
    ]:
        if not math.isfinite(val):
            errors.append(f"{label} must be finite, got {val}")

    # Assets / ignitions checks
    ign_set = {c.as_tuple() for c in m.ignitions}
    asset_set = {c.as_tuple() for c in m.assets}
    if len(set(m.asset_ids)) != len(m.asset_ids):
        errors.append("Duplicate asset_ids detected")
    if len(asset_set) != len(m.assets):
        warnings.append("Two or more assets share identical coordinates")
    if ign_set & asset_set:
        errors.append("Ignition coordinate cannot start directly on a vulnerable asset")

    # Asset priority keys
    known_assets = set(m.asset_ids)
    for aid, prio in sc.asset_priorities.items():
        if aid not in known_assets:
            errors.append(f"asset_priorities references unknown asset '{aid}'")
        if not math.isfinite(prio) or prio < 0.0 or prio > 10.0:
            errors.append(f"asset_priorities[{aid}] must be finite in [0, 10], got {prio}")

    # Objective priority asset references
    for aid in m.objectives.priority_assets:
        if aid not in known_assets:
            errors.append(f"objectives.priority_assets references unknown asset '{aid}'")

    # Firebreaks checks
    fb_coords = set()
    for fb in sc.firebreaks:
        if not (0 <= fb.row < GRID_SIZE and 0 <= fb.col < GRID_SIZE):
            errors.append(f"Firebreak {(fb.row, fb.col)} out of bounds")
        if (fb.row, fb.col) in fb_coords:
            errors.append(f"Duplicate firebreak cell {(fb.row, fb.col)}")
        fb_coords.add((fb.row, fb.col))
        if (fb.row, fb.col) in ign_set:
            errors.append(f"Firebreak cannot sit directly on ignition cell {(fb.row, fb.col)}")

    # Resources checks
    unit_ids = set()
    for u in sc.resources:
        if u.id in unit_ids:
            errors.append(f"Duplicate resource id '{u.id}'")
        unit_ids.add(u.id)
        if not (0 <= u.row < GRID_SIZE and 0 <= u.col < GRID_SIZE):
            errors.append(f"Resource '{u.id}' out of bounds at {(u.row, u.col)}")
        if u.remaining is not None and u.remaining > u.capacity:
            errors.append(f"Resource '{u.id}' remaining > capacity")

    # Wind shift horizon checks
    for ws in sc.wind_shifts:
        if ws.at_tick >= m.steps:
            warnings.append(f"Wind shift at tick {ws.at_tick} is >= scenario steps ({m.steps})")

    # Extreme/trivial warnings
    if m.wind_speed > 25.0 and m.moisture < 0.10:
        warnings.append("Extreme wind + very dry fuel combo may cause rapid full-grid burn")
    if m.moisture > 0.65 and m.wind_speed < 1.0:
        warnings.append("Very wet + calm scenario may fail to spread noticeably")

    # Cross-check kernel Scenario validation
    if not errors:
        try:
            sc.to_kernel_scenario()
        except Exception as exc:
            errors.append(f"Kernel Scenario validation failed: {exc}")

    valid = len(errors) == 0
    if not valid and raise_on_error:
        raise ScenarioValidationError(errors, scenario_id=sc.scenario_id)
    return ScenarioValidationResult(
        scenario_id=sc.scenario_id, valid=valid, errors=errors, warnings=warnings
    )
