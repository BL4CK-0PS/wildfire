"""Held-out matched-seed evaluation harness for Adaptive RL vs FIRELINE baselines."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from ..forge.config import RolloutConfig
from ..forge.metrics import aggregate_policy_metrics
from ..forge.policy_runner import ForgePolicyRunner
from ..forge.rollout import run_rollout
from ..forge.scenario import ForgeScenario


def _paired_delta_stats(
    cand_rows: list[dict[str, Any]],
    champ_rows: list[dict[str, Any]],
    metric_key: str,
) -> dict[str, Any]:
    c_map = {r["scenario_id"]: float(r[metric_key]) for r in cand_rows if r.get(metric_key) is not None}
    ch_map = {r["scenario_id"]: float(r[metric_key]) for r in champ_rows if r.get(metric_key) is not None}
    common = sorted(set(c_map) & set(ch_map))
    if not common:
        return {"n": 0, "mean_delta": None, "median_delta": None, "ci95": None}
    diffs = np.asarray([c_map[s] - ch_map[s] for s in common], dtype=np.float64)
    n = len(diffs)
    mean_d = float(diffs.mean())
    std_d = float(diffs.std(ddof=1)) if n >= 2 else 0.0
    ci95 = None
    if n >= 5:
        half = 1.96 * (std_d / math.sqrt(n))
        ci95 = [round(mean_d - half, 4), round(mean_d + half, 4)]
    return {
        "n": n,
        "mean_delta": round(mean_d, 4),
        "median_delta": round(float(np.median(diffs)), 4),
        "std_delta": round(std_d, 4),
        "ci95": ci95,
        "pct_candidate_lower": round(float((diffs < 0).mean()), 4),
        "pct_candidate_higher": round(float((diffs > 0).mean()), 4),
    }


def evaluate_adaptive_policies(
    scenarios: list[ForgeScenario],
    policies: list[str],
    *,
    adaptive_adapter: Any | None = None,
    champion_policy: str = "risk_aware",
    planning_interval: int = 2,
) -> dict[str, Any]:
    r_cfg = RolloutConfig(
        planning_interval=planning_interval,
        collect_decision_experiences=False,
        collect_episode_experiences=False,
    )
    rows: list[dict[str, Any]] = []
    for sc in scenarios:
        for pol in policies:
            if pol == "adaptive_ppo":
                if adaptive_adapter is None:
                    raise ValueError("adaptive_adapter required to evaluate 'adaptive_ppo'.")
                res = run_rollout(sc, adaptive_adapter, rollout_config=r_cfg)
            else:
                res = run_rollout(sc, ForgePolicyRunner(pol), rollout_config=r_cfg)
            rows.append(res.metrics)

    agg = aggregate_policy_metrics(rows)
    paired: dict[str, Any] = {}
    family_deltas: dict[str, float] = {}
    if "adaptive_ppo" in policies and champion_policy in policies:
        c_rows = [r for r in rows if r["policy"] == "adaptive_ppo"]
        ch_rows = [r for r in rows if r["policy"] == champion_policy]
        paired = {
            "burned_area_ha": _paired_delta_stats(c_rows, ch_rows, "burned_area_ha"),
            "asset_survival": _paired_delta_stats(c_rows, ch_rows, "asset_survival"),
            "total_utility": _paired_delta_stats(c_rows, ch_rows, "total_utility"),
            "resource_drops": _paired_delta_stats(c_rows, ch_rows, "resource_drops"),
        }
        fam_c: dict[str, list[float]] = defaultdict(list)
        fam_ch: dict[str, list[float]] = defaultdict(list)
        for r in c_rows:
            fam_c[r["family"]].append(float(r["total_utility"]))
        for r in ch_rows:
            fam_ch[r["family"]].append(float(r["total_utility"]))
        for fam in sorted(set(fam_c) & set(fam_ch)):
            family_deltas[fam] = round(float(np.mean(fam_c[fam]) - np.mean(fam_ch[fam])), 4)

    return {
        "scenario_count": len(scenarios),
        "policies": list(policies),
        "champion_policy": champion_policy,
        "policy_summary": agg,
        "paired_vs_champion": paired,
        "family_utility_deltas": family_deltas,
        "episodes": rows,
    }
