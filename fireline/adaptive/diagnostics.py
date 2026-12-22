"""Compact decision-level diagnostics comparing risk_aware, Foundry, and PPO on identical observations."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from ..forge.observation_builder import build_forge_observation
from ..forge.policy_runner import ForgePolicyRunner
from ..forge.rollout import _apply_terrain_modifiers, _units_from_scenario
from ..forge.scenario import ForgeScenario
from ..kernel import SimulationKernel


def _summarize_plan(plan: Any) -> dict[str, Any]:
    tasks = Counter(str(a.task) for a in plan.assignments)
    total_cost = round(sum(float(a.resource_cost or 0.0) for a in plan.assignments), 2)
    targets = [list(a.target) if a.target is not None else None for a in plan.assignments]
    sectors = sorted(
        {
            f"S{max(0, min(3, int(t[0]) // 16))}{max(0, min(3, int(t[1]) // 16))}"
            for t in targets
            if t is not None
        }
    )
    return {
        "n_assignments": len(plan.assignments),
        "tasks": dict(sorted(tasks.items())),
        "total_planned_cost": total_cost,
        "sectors_covered": sectors,
        "targets": {a.unit_id: (list(a.target) if a.target is not None else None) for a in plan.assignments},
        "costs": {a.unit_id: float(a.resource_cost or 0.0) for a in plan.assignments},
    }


def _target_distance_to_fire(plan: Any, state: Any) -> float | None:
    active = np.argwhere(state.burn_state == 1)
    if len(active) == 0:
        return None
    dists = []
    for a in plan.assignments:
        if a.target is None:
            continue
        r, c = int(a.target[0]), int(a.target[1])
        d = float(np.hypot(active[:, 0] - r, active[:, 1] - c).min())
        dists.append(d)
    return round(float(np.mean(dists)), 2) if dists else None


def run_decision_diagnostics(
    scenarios: list[ForgeScenario],
    *,
    foundry_adapter: Any | None = None,
    ppo_adapter: Any | None = None,
    sample_ticks: tuple[int, ...] = (0, 4, 8, 12, 16),
) -> dict[str, Any]:
    """Compare policy decisions on EXACT SAME committed states (zero grid serialization)."""
    ra_runner = ForgePolicyRunner("risk_aware")
    records: list[dict[str, Any]] = []
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for sc in scenarios:
        k = SimulationKernel(sc.to_kernel_scenario(), units=_units_from_scenario(sc))
        _apply_terrain_modifiers(k, sc)
        max_t = min(sc.mission.steps, max(sample_ticks) + 1)
        for t in range(max_t):
            if t in sample_ticks:
                obs, ro, rmap = build_forge_observation(k, sc)
                d_ra = ra_runner.decide(obs, ro, k.scenario, sc, rmap)
                s_ra = _summarize_plan(d_ra.model_plan)
                dist_ra = _target_distance_to_fire(d_ra.model_plan, ro)

                entry: dict[str, Any] = {
                    "scenario_id": sc.scenario_id,
                    "family": sc.family.value,
                    "difficulty": sc.difficulty.value,
                    "tick": t,
                    "wind_speed": obs.context.wind_speed,
                    "active_cells": obs.context.active_cells,
                    "burned_cells": obs.context.burned_cells,
                    "min_asset_dist": round(min((a.distance_to_fire_cells for a in obs.context.assets), default=99.0), 2),
                    "has_firebreaks": obs.context.firebreak_cells > 0,
                    "fleet_rem_ratio": obs.context.fleet_remaining_ratio,
                    "risk_aware": {**s_ra, "mean_dist_to_fire": dist_ra},
                }

                if foundry_adapter is not None:
                    d_f = foundry_adapter.decide(obs, ro, k.scenario, sc, rmap)
                    s_f = _summarize_plan(d_f.model_plan)
                    entry["foundry_learned"] = {
                        **s_f,
                        "mean_dist_to_fire": _target_distance_to_fire(d_f.model_plan, ro),
                        "predicted_sector": d_f.metadata.get("primary_sector"),
                        "cost_delta_vs_ra": round(s_f["total_planned_cost"] - s_ra["total_planned_cost"], 2),
                        "target_overlap_count": sum(
                            1 for uid, tgt in s_f["targets"].items() if s_ra["targets"].get(uid) == tgt
                        ),
                    }

                if ppo_adapter is not None:
                    d_p = ppo_adapter.decide(obs, ro, k.scenario, sc, rmap)
                    s_p = _summarize_plan(d_p.model_plan)
                    entry["adaptive_ppo"] = {
                        **s_p,
                        "mean_dist_to_fire": _target_distance_to_fire(d_p.model_plan, ro),
                        "action": d_p.metadata.get("action"),
                        "cost_delta_vs_ra": round(s_p["total_planned_cost"] - s_ra["total_planned_cost"], 2),
                        "target_overlap_count": sum(
                            1 for uid, tgt in s_p["targets"].items() if s_ra["targets"].get(uid) == tgt
                        ),
                    }

                records.append(entry)
                by_family[sc.family.value].append(entry)

            sr = k.step(policy="risk_aware")
            if sr.metrics.active_cells == 0:
                break

    def _agg(policy_key: str) -> dict[str, Any]:
        sub = [r[policy_key] for r in records if policy_key in r]
        if not sub:
            return {}
        dists = [x["mean_dist_to_fire"] for x in sub if x["mean_dist_to_fire"] is not None]
        costs = [x["total_planned_cost"] for x in sub]
        assigns = [x["n_assignments"] for x in sub]
        out: dict[str, Any] = {
            "n_decisions": len(sub),
            "mean_assignments": round(float(np.mean(assigns)), 2),
            "mean_planned_cost": round(float(np.mean(costs)), 2),
            "mean_target_dist_to_fire": round(float(np.mean(dists)), 2) if dists else None,
            "pct_far_from_fire_gt5": round(float(np.mean([d > 5.0 for d in dists])), 4) if dists else 0.0,
        }
        if "cost_delta_vs_ra" in sub[0]:
            out["mean_cost_delta_vs_ra"] = round(float(np.mean([x["cost_delta_vs_ra"] for x in sub])), 2)
            out["mean_target_overlap"] = round(float(np.mean([x["target_overlap_count"] for x in sub])), 2)
        return out

    return {
        "n_scenarios": len(scenarios),
        "n_decisions": len(records),
        "summary": {
            "risk_aware": _agg("risk_aware"),
            "foundry_learned": _agg("foundry_learned"),
            "adaptive_ppo": _agg("adaptive_ppo"),
        },
        "by_family": {
            fam: {
                "n": len(items),
                "ra_dist": round(float(np.mean([x["risk_aware"]["mean_dist_to_fire"] for x in items if x["risk_aware"]["mean_dist_to_fire"] is not None])), 2)
                if any(x["risk_aware"]["mean_dist_to_fire"] is not None for x in items) else None,
                "foundry_dist": round(float(np.mean([x["foundry_learned"]["mean_dist_to_fire"] for x in items if "foundry_learned" in x and x["foundry_learned"]["mean_dist_to_fire"] is not None])), 2)
                if any("foundry_learned" in x and x["foundry_learned"]["mean_dist_to_fire"] is not None for x in items) else None,
                "ppo_dist": round(float(np.mean([x["adaptive_ppo"]["mean_dist_to_fire"] for x in items if "adaptive_ppo" in x and x["adaptive_ppo"]["mean_dist_to_fire"] is not None])), 2)
                if any("adaptive_ppo" in x and x["adaptive_ppo"]["mean_dist_to_fire"] is not None for x in items) else None,
            }
            for fam, items in sorted(by_family.items())
        },
        "sample_records": records[:10],
    }
