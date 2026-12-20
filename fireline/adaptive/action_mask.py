"""Valid action masking for FIRELINE's multi-categorical tactical RL action space."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contracts import StrategyMode
from ..forge.observation_builder import ForgeObservation
from .action_encoder import ACTION_DIMS, RESOURCE_MODES, SECTORS, STRATEGIES, TASKS


def compute_action_mask(obs: ForgeObservation) -> dict[str, np.ndarray]:
    """Compute boolean masks (True = valid action) for all 4 categorical heads.

    Guarantees at least one valid choice per head so categorical distributions
    are always well-defined and properly normalized.
    """
    ctx = obs.context
    restricted = set(ctx.objectives.restricted_kinds)
    avail_units = [u for u in ctx.units if u.available and u.kind not in restricted]
    avail_kinds = {u.kind for u in avail_units}

    # 1. Strategy mask (4)
    strat_mask = np.ones(len(STRATEGIES), dtype=bool)
    if ctx.fleet_remaining_ratio >= 0.85 and obs.water_remaining >= 0.85 * max(1.0, obs.water_limit):
        # Avoid pointless conservation posture at full reserves unless objective demands it
        if ctx.objectives.resource_conservation_weight < 0.30:
            idx_cons = STRATEGIES.index(StrategyMode.RESOURCE_CONSERVATION.value)
            strat_mask[idx_cons] = False
    if not strat_mask.any():
        strat_mask[:] = True

    # 2. Target sector mask (16): sectors with active fire, risk, or unburned assets
    sec_mask = np.zeros(len(SECTORS), dtype=bool)
    for s in ctx.sectors:
        if s.sector_id in SECTORS:
            idx_s = SECTORS.index(s.sector_id)
            if s.active_cells > 0 or s.risk_score > 0.01 or s.assets_in_sector > 0:
                sec_mask[idx_s] = True
    if not sec_mask.any():
        sec_mask[:] = True

    # 3. Primary task mask (5): hold, move, suppress, firebreak, refill
    task_mask = np.zeros(len(TASKS), dtype=bool)
    task_mask[TASKS.index("hold")] = True
    task_mask[TASKS.index("move")] = len(avail_units) > 0
    task_mask[TASKS.index("suppress")] = len(avail_units) > 0
    task_mask[TASKS.index("firebreak")] = bool(avail_kinds & {"dozer", "crew"})
    need_refill = any(u.remaining < 0.65 * u.capacity for u in ctx.units)
    task_mask[TASKS.index("refill")] = need_refill
    if not task_mask.any():
        task_mask[TASKS.index("hold")] = True

    # 4. Resource allocation mode mask (3): conservative, balanced, aggressive
    rm_mask = np.ones(len(RESOURCE_MODES), dtype=bool)
    water_ratio = obs.water_remaining / max(1e-6, obs.water_limit)
    if water_ratio < 0.15 or ctx.fleet_remaining_ratio < 0.20:
        rm_mask[RESOURCE_MODES.index("aggressive")] = False
    if not rm_mask.any():
        rm_mask[RESOURCE_MODES.index("conservative")] = True

    return {
        "strategy": strat_mask,
        "sector": sec_mask,
        "task": task_mask,
        "resource_mode": rm_mask,
    }


def flat_mask_dict(masks: dict[str, np.ndarray]) -> dict[str, list[bool]]:
    return {k: [bool(x) for x in masks[k].tolist()] for k in ACTION_DIMS}


def is_action_valid(action: dict[str, int], masks: dict[str, np.ndarray]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    for head, dim in ACTION_DIMS.items():
        if head not in action:
            errors.append(f"missing_head:{head}")
            continue
        idx = int(action[head])
        if not (0 <= idx < dim):
            errors.append(f"out_of_range:{head}={idx}")
            continue
        if not bool(masks[head][idx]):
            errors.append(f"masked_invalid:{head}={idx}")
    return (len(errors) == 0, errors)
