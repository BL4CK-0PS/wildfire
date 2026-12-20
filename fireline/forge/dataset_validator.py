"""Strict experience dataset validator, quarantine handler, and audit reporter."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from pydantic import ValidationError

from ..contracts import GRID_SIZE
from .config import EXPERIENCE_SCHEMA_VERSION
from .experience import ExperienceRecord
from .provenance import sha256_json


def _has_non_finite(obj: Any) -> bool:
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_has_non_finite(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_non_finite(v) for v in obj)
    return False


def validate_experiences(
    raw_records: list[dict[str, Any] | ExperienceRecord],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Validate and quarantine invalid experience records (never silently drops).

    Returns: (valid_dicts, quarantined_entries, audit_report)
    """
    valid: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    error_cats: Counter[str] = Counter()
    seen_ids: set[str] = set()
    dup_count = 0
    missing_count = 0
    invalid_count = 0

    scenarios: Counter[str] = Counter()
    policies: Counter[str] = Counter()
    difficulties: Counter[str] = Counter()

    for idx, item in enumerate(raw_records):
        data = item.model_dump(mode="json") if isinstance(item, ExperienceRecord) else dict(item)
        if _has_non_finite(data):
            error_cats["non_finite_value"] += 1
            invalid_count += 1
            quarantined.append({"index": idx, "reason": "non_finite_value", "experience_id": data.get("experience_id")})
            continue

        required = ("experience_id", "schema_version", "scenario_id", "policy_name", "observation", "reward", "provenance")
        missing = [k for k in required if k not in data or data[k] is None]
        if missing:
            missing_count += 1
            error_cats["missing_required_field"] += 1
            quarantined.append({"index": idx, "reason": f"missing_fields:{','.join(missing)}", "experience_id": data.get("experience_id")})
            continue

        try:
            rec = ExperienceRecord.model_validate(data)
        except ValidationError as exc:
            error_cats["schema_validation_error"] += 1
            invalid_count += 1
            quarantined.append(
                {
                    "index": idx,
                    "reason": "schema_validation_error",
                    "experience_id": data.get("experience_id"),
                    "errors": [str(e.get("msg", "invalid")) for e in exc.errors()[:5]],
                }
            )
            continue

        if rec.schema_version != EXPERIENCE_SCHEMA_VERSION:
            error_cats["schema_version_mismatch"] += 1
            invalid_count += 1
            quarantined.append({"index": idx, "reason": "schema_version_mismatch", "experience_id": rec.experience_id})
            continue

        if rec.experience_id in seen_ids:
            dup_count += 1
            error_cats["duplicate_experience_id"] += 1
            quarantined.append({"index": idx, "reason": "duplicate_experience_id", "experience_id": rec.experience_id})
            continue
        seen_ids.add(rec.experience_id)

        # Check asset/unit coordinate consistency
        bad_coord = any(
            not (0 <= a.row < GRID_SIZE and 0 <= a.col < GRID_SIZE)
            for a in rec.observation.context.assets
        ) or any(
            not (0 <= u.row < GRID_SIZE and 0 <= u.col < GRID_SIZE)
            for u in rec.observation.context.units
        )
        if bad_coord:
            error_cats["out_of_bounds_coordinate"] += 1
            invalid_count += 1
            quarantined.append({"index": idx, "reason": "out_of_bounds_coordinate", "experience_id": rec.experience_id})
            continue

        # Check provenance completeness
        if not rec.provenance.scenario_hash or not rec.provenance.root_scenario_id:
            error_cats["incomplete_provenance"] += 1
            invalid_count += 1
            quarantined.append({"index": idx, "reason": "incomplete_provenance", "experience_id": rec.experience_id})
            continue

        # Check decision-level temporal consistency (observation tick <= horizon)
        if rec.level == "decision" and rec.directive is not None:
            if rec.directive.based_on_tick != rec.tick:
                error_cats["directive_tick_mismatch"] += 1
                invalid_count += 1
                quarantined.append({"index": idx, "reason": "directive_tick_mismatch", "experience_id": rec.experience_id})
                continue

        dumped = rec.model_dump(mode="json")
        valid.append(dumped)
        scenarios[rec.provenance.scenario_family.value] += 1
        policies[rec.policy_name] += 1
        difficulties[rec.provenance.difficulty.value] += 1

    valid.sort(key=lambda r: r["experience_id"])
    report = {
        "total_records": len(raw_records),
        "valid_records": len(valid),
        "invalid_records": invalid_count,
        "quarantined_records": len(quarantined),
        "duplicate_records": dup_count,
        "missing_value_records": missing_count,
        "error_categories": dict(error_cats),
        "scenario_family_distribution": dict(sorted(scenarios.items())),
        "policy_distribution": dict(sorted(policies.items())),
        "difficulty_distribution": dict(sorted(difficulties.items())),
        "dataset_sha256": sha256_json(valid),
    }
    return valid, quarantined, report
