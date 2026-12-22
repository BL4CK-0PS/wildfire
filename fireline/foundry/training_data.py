"""Teacher-filtered, deduplicated, leakage-checked training data preparation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import TrainingDataConfig
from .dataset_loader import LoadedDataset
from .errors import DatasetError
from .target_encoder import TargetEncoder


@dataclass
class PreparedSplit:
    name: str
    records: list[dict[str, Any]]
    skipped: list[dict[str, Any]]
    root_scenarios: set[str]
    seeds: set[int]


def filter_teacher_records(
    loaded: LoadedDataset,
    config: TrainingDataConfig,
    *,
    split_name: str,
) -> PreparedSplit:
    """Filter strictly approved, valid, non-duplicate teacher decision records."""
    approved = set(config.approved_teachers)
    seen_ids: set[str] = set()
    kept: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    roots: set[str] = set()
    seeds: set[int] = set()

    for rec in loaded.records:
        eid = str(rec.get("experience_id", ""))
        pol = str(rec.get("policy_name", ""))
        if pol not in approved:
            skipped.append({"experience_id": eid, "reason": f"teacher_not_approved:{pol}"})
            continue
        if rec.get("level") == "episode":
            skipped.append({"experience_id": eid, "reason": "episode_level_not_decision"})
            continue
        if config.exclude_hard_constraint_violations and rec.get("hard_constraint_violated"):
            skipped.append({"experience_id": eid, "reason": "hard_constraint_violated"})
            continue
        if config.require_supervised_target and not rec.get("is_supervised_target", False):
            skipped.append({"experience_id": eid, "reason": "not_supervised_target"})
            continue
        if config.exclude_rejected_actions:
            val = rec.get("validation") or {}
            if isinstance(val, dict) and int(val.get("rejected_count", 0)) > 0:
                skipped.append({"experience_id": eid, "reason": "has_rejected_actions"})
                continue
        if eid and eid in seen_ids:
            skipped.append({"experience_id": eid, "reason": "duplicate_experience_id"})
            continue
        if eid:
            seen_ids.add(eid)

        # Verify record has decodable targets
        try:
            TargetEncoder.encode_record(rec)
        except Exception as exc:
            skipped.append({"experience_id": eid, "reason": f"invalid_target:{exc}"})
            continue

        kept.append(rec)
        prov = rec.get("provenance") or {}
        roots.add(str(prov.get("root_scenario_id", rec.get("scenario_id", ""))))
        if rec.get("scenario_seed") is not None:
            seeds.add(int(rec["scenario_seed"]))

    # Deterministic sort + optional sampling
    kept.sort(key=lambda r: str(r.get("experience_id", "")))
    if config.max_samples is not None and len(kept) > config.max_samples:
        rng = np.random.default_rng(config.sample_seed)
        idx = np.sort(rng.choice(len(kept), size=config.max_samples, replace=False))
        kept = [kept[int(i)] for i in idx]

    return PreparedSplit(
        name=split_name,
        records=kept,
        skipped=skipped,
        root_scenarios=roots,
        seeds=seeds,
    )


def assert_no_split_contamination(
    train_split: PreparedSplit,
    val_split: PreparedSplit,
    test_split: PreparedSplit | None = None,
) -> None:
    """Reject any overlap of root scenarios or scenario seeds across splits."""
    pairs = [("train", train_split, "val", val_split)]
    if test_split is not None:
        pairs.append(("train", train_split, "test", test_split))
        pairs.append(("val", val_split, "test", test_split))

    for na, sa, nb, sb in pairs:
        overlap_roots = sa.root_scenarios & sb.root_scenarios
        if overlap_roots:
            raise DatasetError(
                f"Root scenario leakage between {na} and {nb}: {sorted(overlap_roots)[:5]}"
            )
        overlap_seeds = sa.seeds & sb.seeds
        if overlap_seeds:
            raise DatasetError(
                f"Scenario seed leakage between {na} and {nb}: {sorted(overlap_seeds)[:5]}"
            )
