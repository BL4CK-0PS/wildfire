"""Validated loader for Forge JSONL dataset exports (never silently drops bad rows)."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..forge.config import DATASET_SCHEMA_VERSION, EXPERIENCE_SCHEMA_VERSION
from .errors import DatasetError

SUPPORTED_VERSIONS = {DATASET_SCHEMA_VERSION, EXPERIENCE_SCHEMA_VERSION}


def _has_non_finite(obj: Any) -> bool:
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_has_non_finite(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_non_finite(v) for v in obj)
    return False


@dataclass
class LoadedDataset:
    path: str
    format_detected: str
    dataset_sha256: str
    records: list[dict[str, Any]]
    quarantined: list[dict[str, Any]] = field(default_factory=list)
    error_counts: dict[str, int] = field(default_factory=dict)

    def audit_summary(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "format_detected": self.format_detected,
            "dataset_sha256": self.dataset_sha256,
            "total_lines": len(self.records) + len(self.quarantined),
            "valid_loaded": len(self.records),
            "quarantined": len(self.quarantined),
            "error_counts": self.error_counts,
        }


def load_forge_jsonl(path: str | Path) -> LoadedDataset:
    """Load and validate a Forge JSONL dataset (`observation_action`, `supervised_instruction`,
    `raw_experience`, or `evaluation`)."""
    p = Path(path)
    if not p.exists():
        raise DatasetError(f"Dataset file not found: {p}")

    records: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    errors: Counter[str] = Counter()
    h = hashlib.sha256()
    detected_format = "unknown"

    with open(p, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            h.update(raw_line.encode("utf-8"))
            s = raw_line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except json.JSONDecodeError as exc:
                errors["malformed_json"] += 1
                quarantined.append({"line": line_no, "reason": f"malformed_json:{exc.msg}"})
                continue

            if not isinstance(row, dict):
                errors["non_object_row"] += 1
                quarantined.append({"line": line_no, "reason": "non_object_row"})
                continue

            if _has_non_finite(row):
                errors["non_finite_value"] += 1
                quarantined.append({"line": line_no, "reason": "non_finite_value", "experience_id": row.get("experience_id")})
                continue

            sv = str(row.get("schema_version", ""))
            if sv not in SUPPORTED_VERSIONS:
                errors["unsupported_schema_version"] += 1
                quarantined.append({"line": line_no, "reason": f"schema_version:{sv}", "experience_id": row.get("experience_id")})
                continue

            fmt = str(row.get("format", "raw_experience"))
            if detected_format == "unknown":
                detected_format = fmt

            # Unpack supervised_instruction prompt/completion into structured obs/directive if needed
            if fmt == "supervised_instruction":
                prompt = row.get("prompt", "")
                comp = row.get("completion", "")
                if "Observation:\n" not in prompt or not comp:
                    errors["missing_prompt_or_completion"] += 1
                    quarantined.append({"line": line_no, "reason": "missing_prompt_or_completion"})
                    continue
                try:
                    obs = json.loads(prompt.split("Observation:\n", 1)[1])
                    directive = json.loads(comp)
                except json.JSONDecodeError:
                    errors["malformed_embedded_json"] += 1
                    quarantined.append({"line": line_no, "reason": "malformed_embedded_json"})
                    continue
                row = dict(row)
                row["observation"] = obs
                row["directive"] = directive
                row["is_supervised_target"] = True

            # Required common fields
            if not row.get("scenario_id") or not row.get("policy_name") or not row.get("provenance"):
                errors["missing_provenance_or_id"] += 1
                quarantined.append({"line": line_no, "reason": "missing_provenance_or_id", "experience_id": row.get("experience_id")})
                continue

            if fmt != "evaluation" and row.get("level") != "episode":
                if not isinstance(row.get("observation"), dict) or "context" not in row["observation"]:
                    errors["missing_observation"] += 1
                    quarantined.append({"line": line_no, "reason": "missing_observation", "experience_id": row.get("experience_id")})
                    continue
                if row.get("directive") is None and not row.get("planned_actions"):
                    errors["missing_action_target"] += 1
                    quarantined.append({"line": line_no, "reason": "missing_action_target", "experience_id": row.get("experience_id")})
                    continue

            records.append(row)

    return LoadedDataset(
        path=str(p),
        format_detected=detected_format,
        dataset_sha256=h.hexdigest(),
        records=records,
        quarantined=quarantined,
        error_counts=dict(errors),
    )
