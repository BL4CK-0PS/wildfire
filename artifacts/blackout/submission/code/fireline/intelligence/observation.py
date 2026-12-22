"""Immutable observation builder producing compact TacticalContext snapshots.

Never mutates simulation arrays and never leaks raw 64x64 grids into Adaption AI.
"""

from __future__ import annotations

import numpy as np

from ..contracts import (
    AssetStatus,
    CELL_AREA_HA,
    GRID_SIZE,
    MissionObjectives,
    SectorSummary,
    StrategyMode,
    TICK_DURATION_MIN,
    TacticalContext,
    UnitSnapshot,
)
from ..models import Scenario, State, Unit
from ..physics import shift


def active_frontier_mask(s: State) -> np.ndarray:
    """Boolean mask of actively burning cells (0 < burn < 1)."""
    return (s.burn > 0.0) & (s.burn < 1.0)


def perimeter_mask(s: State) -> np.ndarray:
    """Unburned cells adjacent (4-neighbor) to actively burning or burned cells."""
    burning_or_burned = (s.burn > 0.0) | s.burned
    adj = np.zeros_like(burning_or_burned)
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        adj |= shift(burning_or_burned, dr, dc)
    return adj & (~burning_or_burned)


def build_tactical_context(
    state: State,
    scenario: Scenario,
    units: list[Unit],
    *,
    scenario_id: str = "default_ooty_64x64",
    state_version: int = 0,
    external_tick: int = 0,
    asset_ids: list[str] | None = None,
    objectives: MissionObjectives | None = None,
    risk_map: np.ndarray | None = None,
    prev_burned_cells: int = 0,
    previous_directive_mode: StrategyMode | None = None,
    previous_outcome_note: str = "",
) -> TacticalContext:
    """Create a read-only compact TacticalContext from committed simulation state."""
    objectives = objectives or MissionObjectives()
    ids = asset_ids or [f"A{i}" for i in range(len(scenario.assets))]

    active = active_frontier_mask(state)
    perim = perimeter_mask(state)
    active_coords = np.argwhere(active)
    burned_cells = int(state.burned.sum())

    if risk_map is None:
        hot = active.astype(np.float32)
        nbr = np.zeros_like(hot)
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nbr += shift(hot, dr, dc)
        risk_view = nbr * state.fuel * (1.0 - state.moisture)
    else:
        risk_view = np.asarray(risk_map, dtype=np.float32)

    assets: list[AssetStatus] = []
    priority_set = set(objectives.priority_assets)
    for idx, (r, c) in enumerate(scenario.assets):
        aid = ids[idx] if idx < len(ids) else f"A{idx}"
        is_burned = bool(state.burned[r, c])
        if len(active_coords) > 0:
            dists = np.hypot(active_coords[:, 0] - r, active_coords[:, 1] - c)
            min_dist = float(dists.min())
        else:
            min_dist = float(GRID_SIZE * 2)
        # Wind-aware threat score in [0, 1]
        theta = np.deg2rad(scenario.wind_dir_deg)
        if len(active_coords) > 0:
            nearest = active_coords[int(np.argmin(np.hypot(active_coords[:, 0] - r, active_coords[:, 1] - c)))]
            bearing = np.arctan2(c - nearest[1], -(r - nearest[0]))
            wind_factor = float(np.clip(0.6 + 0.4 * np.cos(bearing - theta), 0.2, 1.0))
        else:
            wind_factor = 0.5
        threat = 1.0 if is_burned else float(np.clip(np.exp(-min_dist / 12.0) * wind_factor, 0.0, 1.0))
        prio = 3.0 if aid in priority_set else 1.0
        assets.append(
            AssetStatus(
                asset_id=aid,
                row=int(r),
                col=int(c),
                priority=prio,
                burned=is_burned,
                distance_to_fire_cells=round(min_dist, 3),
                threat_score=round(threat, 4),
            )
        )

    sectors: list[SectorSummary] = []
    step = GRID_SIZE // 4  # 16 cells per sector edge (4x4 = 16 sectors)
    for sr in range(4):
        for sc in range(4):
            r0, r1 = sr * step, (sr + 1) * step
            c0, c1 = sc * step, (sc + 1) * step
            a_count = sum(1 for r, c in scenario.assets if r0 <= r < r1 and c0 <= c < c1)
            sectors.append(
                SectorSummary(
                    sector_id=f"S{sr}{sc}",
                    row_range=(r0, r1),
                    col_range=(c0, c1),
                    active_cells=int(active[r0:r1, c0:c1].sum()),
                    burned_cells=int(state.burned[r0:r1, c0:c1].sum()),
                    mean_fuel=round(float(np.clip(state.fuel[r0:r1, c0:c1].mean(), 0.0, 1.0)), 4),
                    mean_moisture=round(float(np.clip(state.moisture[r0:r1, c0:c1].mean(), 0.05, 0.8)), 4),
                    max_intensity=round(float(max(0.0, state.intensity[r0:r1, c0:c1].max())), 4),
                    risk_score=round(float(max(0.0, risk_view[r0:r1, c0:c1].sum())), 4),
                    assets_in_sector=a_count,
                )
            )

    unit_snaps: list[UnitSnapshot] = []
    total_cap = 0.0
    total_rem = 0.0
    for u in units:
        total_cap += float(u.capacity)
        total_rem += max(0.0, float(u.remaining))
        unit_snaps.append(
            UnitSnapshot(
                id=u.id,
                kind=u.kind,  # type: ignore[arg-type]
                row=int(u.row),
                col=int(u.col),
                speed=int(u.speed),
                capacity=float(u.capacity),
                remaining=round(max(0.0, float(u.remaining)), 3),
                cooldown=int(u.cooldown),
                drops=int(u.drops),
                available=(u.cooldown == 0 and u.remaining > 0 and u.kind not in objectives.restricted_kinds),
            )
        )

    fleet_ratio = float(np.clip(total_rem / total_cap, 0.0, 1.0)) if total_cap > 0 else 0.0
    spread_rate = float(max(0, burned_cells - prev_burned_cells))

    return TacticalContext(
        scenario_id=scenario_id,
        state_version=state_version,
        tick=external_tick,
        sim_time_min=round(external_tick * TICK_DURATION_MIN, 2),
        wind_speed=round(float(scenario.wind_speed), 3),
        wind_dir_deg=round(float(scenario.wind_dir_deg) % 360.0, 3),
        mean_moisture=round(float(np.clip(state.moisture.mean(), 0.0, 1.0)), 4),
        active_cells=int(active.sum()),
        burned_cells=burned_cells,
        burned_area_ha=round(burned_cells * CELL_AREA_HA, 2),
        perimeter_cells=int(perim.sum()),
        firebreak_cells=int(state.firebreak.sum()),
        spread_rate_cells_per_tick=round(spread_rate, 3),
        fleet_remaining_ratio=round(fleet_ratio, 4),
        assets=assets,
        sectors=sectors,
        units=unit_snaps,
        objectives=objectives,
        previous_directive_mode=previous_directive_mode,
        previous_outcome_note=previous_outcome_note,
    )
