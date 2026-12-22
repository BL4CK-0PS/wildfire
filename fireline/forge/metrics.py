"""Operational and AI metric aggregation with honest statistics & CIs."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

NUMERIC_KEYS = (
    "burned_area_ha",
    "burned_area_ratio",
    "asset_survival",
    "lost_asset_priority",
    "containment_ratio",
    "firebreaks_built",
    "breach_count",
    "spot_ignitions",
    "water_consumed",
    "resource_drops",
    "travel_distance",
    "action_feasibility_rate",
    "rejected_actions",
    "strategy_changes",
    "avg_decision_latency_ms",
    "runtime_ms",
    "total_utility",
)


def summarize_values(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None, "ci95": None}
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n >= 2 else 0.0
    # 95% normal-approx CI reported ONLY when n >= 5 (honest statistical restraint)
    ci95 = None
    if n >= 5:
        half = 1.96 * (std / math.sqrt(n))
        ci95 = [round(mean - half, 4), round(mean + half, 4)]
    return {
        "n": n,
        "mean": round(mean, 4),
        "median": round(float(np.median(arr)), 4),
        "std": round(std, 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "ci95": ci95,
    }


def aggregate_policy_metrics(episode_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Group matched episode metrics by policy and compute summary statistics."""
    by_policy: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in episode_metrics:
        by_policy[str(row["policy"])].append(row)

    summaries: dict[str, Any] = {}
    for policy in sorted(by_policy.keys()):
        rows = by_policy[policy]
        stats: dict[str, Any] = {"n_episodes": len(rows)}
        for k in NUMERIC_KEYS:
            vals = [float(r[k]) for r in rows if r.get(k) is not None and math.isfinite(float(r[k]))]
            stats[k] = summarize_values(vals)
        containment_ticks = [float(r["containment_tick"]) for r in rows if r.get("containment_tick") is not None]
        stats["containment_tick"] = summarize_values(containment_ticks)
        stats["hard_violation_rate"] = round(
            sum(1 for r in rows if r.get("hard_constraint_violated")) / max(1, len(rows)), 4
        )
        stats["mission_completion_rate"] = round(
            sum(1 for r in rows if r.get("mission_completed")) / max(1, len(rows)), 4
        )
        total_acts = sum(int(r.get("accepted_actions", 0)) + int(r.get("rejected_actions", 0)) for r in rows)
        total_rej = sum(int(r.get("rejected_actions", 0)) for r in rows)
        stats["directive_rejection_rate"] = round(total_rej / max(1, total_acts), 4)
        summaries[policy] = stats

    return {
        "n_total_episodes": len(episode_metrics),
        "policies": summaries,
    }
