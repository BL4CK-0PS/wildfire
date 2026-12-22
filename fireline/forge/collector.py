"""Experience collector with deduplication, normalization, and incremental stats."""

from __future__ import annotations

from collections import Counter
from typing import Any

from pydantic import ValidationError

from .experience import ExperienceRecord
from .rollout import RolloutResult


class ExperienceCollector:
    """Collects valid & failed/labeled rollout experiences without duplicate IDs."""

    def __init__(self) -> None:
        self.records: list[ExperienceRecord] = []
        self.invalid_records: list[dict[str, Any]] = []
        self._seen_ids: set[str] = set()
        self.duplicate_count: int = 0

    def add_record(self, rec: ExperienceRecord | dict[str, Any]) -> bool:
        try:
            model = rec if isinstance(rec, ExperienceRecord) else ExperienceRecord.model_validate(rec)
        except ValidationError as exc:
            self.invalid_records.append(
                {
                    "reason": "schema_validation_failed",
                    "errors": [str(e.get("msg", "invalid")) for e in exc.errors()],
                }
            )
            return False

        if model.experience_id in self._seen_ids:
            self.duplicate_count += 1
            return False

        self._seen_ids.add(model.experience_id)
        self.records.append(model)
        return True

    def add_rollout(self, result: RolloutResult) -> int:
        added = 0
        for rec in result.experiences:
            if self.add_record(rec):
                added += 1
        return added

    def stats(self) -> dict[str, Any]:
        levels = Counter(r.level for r in self.records)
        policies = Counter(r.policy_name for r in self.records)
        families = Counter(r.provenance.scenario_family.value for r in self.records)
        difficulties = Counter(r.provenance.difficulty.value for r in self.records)
        supervised_targets = sum(1 for r in self.records if r.is_supervised_target)
        rejected_exps = sum(1 for r in self.records if r.validation.rejected_count > 0)
        hard_viol = sum(1 for r in self.records if r.hard_constraint_violated)
        return {
            "total_valid": len(self.records),
            "invalid_dropped_to_quarantine": len(self.invalid_records),
            "duplicates_skipped": self.duplicate_count,
            "supervised_targets": supervised_targets,
            "negative_or_rejected_experiences": rejected_exps,
            "hard_constraint_violations": hard_viol,
            "levels": dict(levels),
            "policies": dict(policies),
            "families": dict(families),
            "difficulties": dict(difficulties),
        }

    def sorted_dicts(self) -> list[dict[str, Any]]:
        """Deterministic export ordering by experience_id."""
        return [
            r.model_dump(mode="json")
            for r in sorted(self.records, key=lambda x: x.experience_id)
        ]
