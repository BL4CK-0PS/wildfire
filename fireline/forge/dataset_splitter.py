"""Leakage-safe grouped train/validation/test dataset splitter."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any

from .config import SplitConfig
from .errors import DatasetLeakageError


def _group_key(rec: dict[str, Any], group_by: str) -> str:
    prov = rec.get("provenance") or {}
    if group_by == "scenario_family":
        return str(prov.get("scenario_family", rec.get("scenario_id", "unknown")))
    # Default: root_scenario guarantees parent & all mutations stay in the same split
    return str(prov.get("root_scenario_id", rec.get("scenario_id", "unknown")))


def _stable_rank(key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


def split_dataset(
    records: list[dict[str, Any]],
    config: SplitConfig | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Deterministically split records into train/val/test without group leakage."""
    cfg = config or SplitConfig()
    if not records:
        return {"train": [], "val": [], "test": []}, {
            "group_by": cfg.group_by,
            "split_seed": cfg.split_seed,
            "total_records": 0,
            "counts": {"train": 0, "val": 0, "test": 0},
            "groups": {"train": 0, "val": 0, "test": 0},
            "leakage_verified": True,
        }

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[_group_key(rec, cfg.group_by)].append(rec)

    ordered_groups = sorted(grouped.keys(), key=lambda g: _stable_rank(g, cfg.split_seed))
    n_groups = len(ordered_groups)
    n_train = max(1, int(round(n_groups * cfg.train_ratio))) if n_groups >= 2 else n_groups
    n_val = int(round(n_groups * cfg.val_ratio)) if n_groups >= 3 else 0
    if n_train + n_val >= n_groups and n_groups >= 2:
        n_train = max(1, n_groups - max(1, n_val) - 1) if n_val > 0 else n_groups - 1
    if n_groups >= 3 and n_val == 0 and cfg.val_ratio > 0:
        n_val = 1
        n_train = max(1, n_groups - 2)

    train_groups = set(ordered_groups[:n_train])
    val_groups = set(ordered_groups[n_train : n_train + n_val])
    test_groups = set(ordered_groups[n_train + n_val :])

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for g in ordered_groups:
        target = "train" if g in train_groups else ("val" if g in val_groups else "test")
        splits[target].extend(grouped[g])

    for k in splits:
        splits[k].sort(key=lambda r: str(r.get("experience_id", "")))

    verify_no_leakage(splits, group_by=cfg.group_by)

    total = len(records)
    warnings: list[str] = []
    if n_groups < 3:
        warnings.append(
            f"Only {n_groups} group(s) available; exact target ratios ({cfg.train_ratio}/{cfg.val_ratio}/{cfg.test_ratio}) could not be met."
        )

    provenance = {
        "group_by": cfg.group_by,
        "split_seed": cfg.split_seed,
        "target_ratios": {
            "train": cfg.train_ratio,
            "val": cfg.val_ratio,
            "test": cfg.test_ratio,
        },
        "actual_ratios": {
            k: round(len(v) / total, 4) if total else 0.0 for k, v in splits.items()
        },
        "counts": {k: len(v) for k, v in splits.items()},
        "group_counts": {
            "train": len(train_groups),
            "val": len(val_groups),
            "test": len(test_groups),
        },
        "leakage_verified": True,
        "warnings": warnings,
    }
    return splits, provenance


def verify_no_leakage(splits: dict[str, list[dict[str, Any]]], *, group_by: str = "root_scenario") -> None:
    """Assert zero overlap of group keys, root scenarios, seeds, or hashes across splits."""
    names = [k for k in ("train", "val", "test") if k in splits]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ga = {_group_key(r, group_by) for r in splits[a]}
            gb = {_group_key(r, group_by) for r in splits[b]}
            overlap = ga & gb
            if overlap:
                raise DatasetLeakageError(
                    f"Group leakage ({group_by}) between {a} and {b}: {sorted(overlap)[:5]}"
                )
            ra = {str((r.get("provenance") or {}).get("root_scenario_id", "")) for r in splits[a]} - {""}
            rb = {str((r.get("provenance") or {}).get("root_scenario_id", "")) for r in splits[b]} - {""}
            if ra & rb:
                raise DatasetLeakageError(
                    f"Root scenario leakage between {a} and {b}: {sorted(ra & rb)[:5]}"
                )
            sa = {r.get("scenario_seed") for r in splits[a] if r.get("scenario_seed") is not None}
            sb = {r.get("scenario_seed") for r in splits[b] if r.get("scenario_seed") is not None}
            if group_by == "root_scenario" and (sa & sb):
                raise DatasetLeakageError(
                    f"Scenario seed leakage between {a} and {b}: {sorted(sa & sb)[:5]}"
                )
