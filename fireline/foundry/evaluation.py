"""Matched-scenario simulation evaluation through authoritative SimulationKernel."""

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
from .inference import FoundryInferenceEngine
from .policy_adapter import FoundryPolicyAdapter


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
    win_rate_lower = float((diffs < 0).mean())
    win_rate_higher = float((diffs > 0).mean())
    return {
        "n": n,
        "mean_delta": round(mean_d, 4),
        "median_delta": round(float(np.median(diffs)), 4),
        "std_delta": round(std_d, 4),
        "ci95": ci95,
        "pct_candidate_lower": round(win_rate_lower, 4),
        "pct_candidate_higher": round(win_rate_higher, 4),
    }


def _generalization_slices(rows: list[dict[str, Any]], policy: str) -> dict[str, Any]:
    sub = [r for r in rows if r["policy"] == policy]
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_difficulty: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sub:
        by_family[str(r["family"])].append(r)
        by_difficulty[str(r["difficulty"])].append(r)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        burns = np.asarray([float(x["burned_area_ha"]) for x in items], dtype=np.float64)
        survs = np.asarray([float(x["asset_survival"]) for x in items], dtype=np.float64)
        utils = np.asarray([float(x["total_utility"]) for x in items], dtype=np.float64)
        return {
            "n": len(items),
            "burned_mean": round(float(burns.mean()), 2),
            "burned_median": round(float(np.median(burns)), 2),
            "burned_worst_max": round(float(burns.max()), 2),
            "survival_mean": round(float(survs.mean()), 4),
            "utility_mean": round(float(utils.mean()), 2),
        }

    return {
        "by_family": {k: _agg(v) for k, v in sorted(by_family.items())},
        "by_difficulty": {k: _agg(v) for k, v in sorted(by_difficulty.items())},
    }


def evaluate_policies_in_simulation(
    scenarios: list[ForgeScenario],
    policies: list[str],
    *,
    engine: FoundryInferenceEngine | None = None,
    champion_policy: str = "risk_aware",
    planning_interval: int = 2,
) -> dict[str, Any]:
    """Run matched SimulationKernel rollouts comparing learned candidate vs baselines."""
    r_cfg = RolloutConfig(
        planning_interval=planning_interval,
        collect_decision_experiences=False,
        collect_episode_experiences=False,
    )
    adapter: FoundryPolicyAdapter | None = None
    if "foundry_learned" in policies:
        if engine is None:
            raise ValueError("FoundryInferenceEngine required to evaluate 'foundry_learned'.")
        adapter = FoundryPolicyAdapter(engine, policy_name="foundry_learned")

    episode_rows: list[dict[str, Any]] = []
    for sc in scenarios:
        for pol in policies:
            if pol == "foundry_learned":
                assert adapter is not None
                res = run_rollout(sc, adapter, rollout_config=r_cfg)  # type: ignore[arg-type]
            else:
                res = run_rollout(sc, ForgePolicyRunner(pol), rollout_config=r_cfg)
            episode_rows.append(res.metrics)

    agg = aggregate_policy_metrics(episode_rows)
    paired: dict[str, Any] = {}
    if "foundry_learned" in policies and champion_policy in policies:
        cand_rows = [r for r in episode_rows if r["policy"] == "foundry_learned"]
        champ_rows = [r for r in episode_rows if r["policy"] == champion_policy]
        paired = {
            "candidate": "foundry_learned",
            "champion": champion_policy,
            "burned_area_ha": _paired_delta_stats(cand_rows, champ_rows, "burned_area_ha"),
            "asset_survival": _paired_delta_stats(cand_rows, champ_rows, "asset_survival"),
            "total_utility": _paired_delta_stats(cand_rows, champ_rows, "total_utility"),
            "resource_drops": _paired_delta_stats(cand_rows, champ_rows, "resource_drops"),
            "water_consumed": _paired_delta_stats(cand_rows, champ_rows, "water_consumed"),
        }

    gen_slices = {
        pol: _generalization_slices(episode_rows, pol)
        for pol in (["foundry_learned", champion_policy] if "foundry_learned" in policies else policies)
        if pol in policies
    }

    return {
        "scenario_count": len(scenarios),
        "policies": list(policies),
        "champion_policy": champion_policy,
        "policy_summary": agg,
        "paired_vs_champion": paired,
        "generalization_slices": gen_slices,
        "fallback_rate": round(adapter.fallback_rate, 5) if adapter is not None else 0.0,
        "fallback_count": adapter.fallback_count if adapter is not None else 0,
        "learned_decision_count": adapter.decision_count if adapter is not None else 0,
        "episodes": episode_rows,
    }
