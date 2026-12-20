"""Compact, immutable observation builder producing TacticalContext + Forge metadata."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contracts import TacticalContext
from ..intelligence import build_tactical_context, heuristic_risk_map
from ..kernel import SimulationKernel
from ..models import BurnState, State
from .config import StrictForgeModel
from .scenario import ForgeScenario


class ForgeObservation(StrictForgeModel):
    """Compact observation envelope passed to policies and stored in experiences.

    Never contains raw 64x64 grid tensors or future state information.
    """

    context: TacticalContext
    firebreak_condition_mean: float = 0.0
    firebreak_breach_risk: float = 0.0
    water_remaining: float = 0.0
    water_limit: float = 0.0
    burn_intensity_mean_active: float = 0.0
    burn_intensity_max: float = 0.0
    extinguished_cells: int = 0
    spot_ignitions: int = 0
    breach_count: int = 0
    uncertainty_level: float = 0.0
    active_wind_shift_count: int = 0


def snapshot_to_readonly_state(kernel: SimulationKernel) -> State:
    """Create a read-only models.State copy from kernel.snapshot() (never mutates kernel)."""
    snap = kernel.snapshot()
    return State(
        fuel=snap.fuel_load,
        moisture=snap.fuel_moisture,
        elevation=snap.elevation,
        burn=snap.burn_progress,
        intensity=snap.fire_intensity,
        burned=snap.burned,
        firebreak=snap.firebreak,
        suppression=snap.suppression,
        tick=snap.tick,
        burn_state=snap.burn_state,
        firebreak_resistance=snap.firebreak_resistance,
        wind_u=snap.wind_u,
        wind_v=snap.wind_v,
        state_version=snap.state_version,
        substep=snap.substep,
        scenario_id=snap.scenario_id,
        breach_count=snap.breach_count,
        spot_ignitions=snap.spot_ignitions,
        units=list(snap.units),
    )


def build_forge_observation(
    kernel: SimulationKernel,
    forge_scenario: ForgeScenario,
    *,
    prev_burned_cells: int = 0,
    previous_directive_mode: Any = None,
    previous_outcome_note: str = "",
    water_consumed: float = 0.0,
    active_wind_shift_count: int = 0,
) -> tuple[ForgeObservation, State, np.ndarray]:
    """Build immutable compact ForgeObservation plus read-only state & risk map."""
    ro_state = snapshot_to_readonly_state(kernel)
    k_sc = kernel.scenario
    risk_map = heuristic_risk_map(ro_state, k_sc)

    ctx = build_tactical_context(
        ro_state,
        k_sc,
        ro_state.units,
        scenario_id=forge_scenario.scenario_id,
        state_version=ro_state.state_version,
        external_tick=ro_state.tick,
        asset_ids=forge_scenario.mission.asset_ids,
        objectives=forge_scenario.mission.objectives,
        risk_map=risk_map,
        prev_burned_cells=prev_burned_cells,
        previous_directive_mode=previous_directive_mode,
        previous_outcome_note=previous_outcome_note,
    )

    fb_mask = ro_state.firebreak
    fb_cond = float(ro_state.firebreak_resistance[fb_mask].mean()) if fb_mask.any() else 1.0
    # Breach risk: fraction of firebreak cells adjacent to active fire
    if fb_mask.any():
        active_f = ro_state.burn_state == BurnState.BURNING
        adj_count = 0
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            shifted = np.zeros_like(active_f)
            r0, r1 = max(0, dr), active_f.shape[0] + min(0, dr)
            c0, c1 = max(0, dc), active_f.shape[1] + min(0, dc)
            shifted[r0:r1, c0:c1] = active_f[r0 - dr : r1 - dr, c0 - dc : c1 - dc]
            adj_count += int((fb_mask & shifted).sum())
        fb_breach_risk = float(min(1.0, adj_count / max(1, int(fb_mask.sum()))))
    else:
        fb_breach_risk = 0.0

    active_mask = ro_state.burn_state == BurnState.BURNING
    mean_int = float(ro_state.intensity[active_mask].mean()) if active_mask.any() else 0.0
    max_int = float(ro_state.intensity.max())
    ext_cells = int((ro_state.burn_state == BurnState.EXTINGUISHED).sum())

    obs = ForgeObservation(
        context=ctx,
        firebreak_condition_mean=round(fb_cond, 4),
        firebreak_breach_risk=round(fb_breach_risk, 4),
        water_remaining=round(max(0.0, forge_scenario.water_supply_limit - water_consumed), 3),
        water_limit=round(forge_scenario.water_supply_limit, 3),
        burn_intensity_mean_active=round(mean_int, 4),
        burn_intensity_max=round(max_int, 4),
        extinguished_cells=ext_cells,
        spot_ignitions=int(ro_state.spot_ignitions),
        breach_count=int(ro_state.breach_count),
        uncertainty_level=float(forge_scenario.uncertainty_level),
        active_wind_shift_count=int(active_wind_shift_count),
    )
    return obs, ro_state, risk_map
