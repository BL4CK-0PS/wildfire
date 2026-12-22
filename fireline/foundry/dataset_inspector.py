"""Dataset inspection and distribution reporting for Foundry v0.1."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .dataset_loader import LoadedDataset
from .target_encoder import extract_raw_targets


def inspect_dataset(loaded: LoadedDataset) -> dict[str, Any]:
    """Produce detailed audit statistics including policy, target, family & imbalance."""
    policies: Counter[str] = Counter()
    families: Counter[str] = Counter()
    difficulties: Counter[str] = Counter()
    strategies: Counter[str] = Counter()
    sectors: Counter[str] = Counter()
    tasks: Counter[str] = Counter()
    assets: Counter[str] = Counter()
    seen_ids: set[str] = set()
    dup_count = 0
    supervised_count = 0
    hard_viol_count = 0

    for rec in loaded.records:
        eid = str(rec.get("experience_id", ""))
        if eid:
            if eid in seen_ids:
                dup_count += 1
            seen_ids.add(eid)
        policies[str(rec.get("policy_name", "unknown"))] += 1
        prov = rec.get("provenance") or {}
        families[str(prov.get("scenario_family", "unknown"))] += 1
        difficulties[str(prov.get("difficulty", "unknown"))] += 1
        if rec.get("is_supervised_target"):
            supervised_count += 1
        if rec.get("hard_constraint_violated"):
            hard_viol_count += 1
        if loaded.format_detected != "evaluation":
            try:
                t = extract_raw_targets(rec)
                strategies[t["strategy"]] += 1
                sectors[t["primary_sector"]] += 1
                tasks[t["primary_task"]] += 1
                assets[t["priority_asset_label"]] += 1
            except Exception:
                pass

    def imbalance_ratio(c: Counter[str]) -> float | None:
        if len(c) <= 1:
            return None
        vals = list(c.values())
        return round(max(vals) / max(1, min(vals)), 3)

    return {
        **loaded.audit_summary(),
        "duplicate_experience_ids": dup_count,
        "supervised_target_count": supervised_count,
        "hard_constraint_violation_count": hard_viol_count,
        "policy_distribution": dict(sorted(policies.items())),
        "scenario_family_distribution": dict(sorted(families.items())),
        "difficulty_distribution": dict(sorted(difficulties.items())),
        "strategy_distribution": dict(sorted(strategies.items())),
        "primary_sector_distribution": dict(sorted(sectors.items())),
        "primary_task_distribution": dict(sorted(tasks.items())),
        "priority_asset_distribution": dict(sorted(assets.items())),
        "imbalance_ratios": {
            "strategy": imbalance_ratio(strategies),
            "primary_sector": imbalance_ratio(sectors),
            "primary_task": imbalance_ratio(tasks),
            "priority_asset": imbalance_ratio(assets),
        },
    }
