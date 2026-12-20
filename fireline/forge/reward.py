"""Configurable, explicit-unit multi-objective reward and utility model.

Separates hard safety/feasibility constraints from soft utility terms so a high
burned-area reward can never mask critical safety or feasibility violations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import RewardConfig


@dataclass(frozen=True)
class RewardBreakdown:
    total_utility: float
    components: dict[str, float]
    hard_constraint_violated: bool
    hard_violations: list[str] = field(default_factory=list)
    config_version: str = "reward_v0.1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_utility": round(self.total_utility, 4),
            "components": {k: round(v, 4) for k, v in self.components.items()},
            "hard_constraint_violated": self.hard_constraint_violated,
            "hard_violations": list(self.hard_violations),
            "config_version": self.config_version,
        }


def compute_episode_reward(
    *,
    burned_area_ha: float,
    lost_asset_priority: float,
    asset_survival_ratio: float,
    max_threat_exposure: float,
    containment_ratio: float,
    containment_tick: int | None,
    breach_count: int,
    water_consumed: float,
    resource_drops: int,
    travel_distance: int,
    rejected_actions: int,
    max_crew_hazard_seen: float,
    mission_completed: bool,
    config: RewardConfig | None = None,
) -> RewardBreakdown:
    """Compute episode-level utility with full component breakdown."""
    cfg = config or RewardConfig()
    comps = {
        "burned_area": cfg.burned_area_penalty_per_ha * max(0.0, burned_area_ha),
        "asset_loss": cfg.asset_loss_penalty_per_priority_unit * max(0.0, lost_asset_priority),
        "critical_exposure": cfg.critical_exposure_penalty_per_threat_unit * max(0.0, max_threat_exposure),
        "containment": cfg.containment_bonus * max(0.0, min(1.0, containment_ratio)),
        "containment_time": cfg.containment_time_penalty_per_tick * float(containment_tick or 0),
        "firebreak_breach": cfg.firebreak_breach_penalty * float(max(0, breach_count)),
        "water_consumption": cfg.water_penalty_per_unit * max(0.0, water_consumed),
        "resource_drops": cfg.resource_drop_penalty * float(max(0, resource_drops)),
        "travel_distance": cfg.travel_penalty_per_cell * float(max(0, travel_distance)),
        "objective_completion": cfg.objective_completion_bonus if mission_completed else 0.0,
    }
    violations: list[str] = []
    if rejected_actions > cfg.max_rejected_actions_allowed:
        violations.append(
            f"rejected_actions={rejected_actions} > max={cfg.max_rejected_actions_allowed}"
        )
    if max_crew_hazard_seen > cfg.max_crew_hazard_intensity:
        violations.append(
            f"crew_hazard={max_crew_hazard_seen:.2f} > max={cfg.max_crew_hazard_intensity:.2f}"
        )
    if cfg.require_positive_asset_survival and asset_survival_ratio <= 0.0:
        violations.append("asset_survival_ratio == 0.0")

    return RewardBreakdown(
        total_utility=float(sum(comps.values())),
        components=comps,
        hard_constraint_violated=len(violations) > 0,
        hard_violations=violations,
        config_version=cfg.config_version,
    )


def compute_decision_reward(
    *,
    burned_delta_ha: float,
    asset_loss_delta_priority: float,
    breach_delta: int,
    water_delta: float,
    drops_delta: int,
    rejected_count: int,
    config: RewardConfig | None = None,
) -> RewardBreakdown:
    """Compute horizon-scoped utility for a single decision record."""
    cfg = config or RewardConfig()
    comps = {
        "burned_area_delta": cfg.burned_area_penalty_per_ha * max(0.0, burned_delta_ha),
        "asset_loss_delta": cfg.asset_loss_penalty_per_priority_unit * max(0.0, asset_loss_delta_priority),
        "firebreak_breach_delta": cfg.firebreak_breach_penalty * float(max(0, breach_delta)),
        "water_delta": cfg.water_penalty_per_unit * max(0.0, water_delta),
        "drops_delta": cfg.resource_drop_penalty * float(max(0, drops_delta)),
    }
    violations: list[str] = []
    if rejected_count > 0:
        violations.append(f"rejected_actions_in_step={rejected_count}")

    return RewardBreakdown(
        total_utility=float(sum(comps.values())),
        components=comps,
        hard_constraint_violated=len(violations) > 0,
        hard_violations=violations,
        config_version=cfg.config_version,
    )
