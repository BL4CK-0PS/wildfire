"""Deterministic dataset builder exporting 5 structured ML-ready formats."""

from __future__ import annotations

import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import DATASET_SCHEMA_VERSION, DatasetFormat
from .provenance import build_manifest, sha256_json

INSTRUCTION_PROMPT_HEADER = (
    "You are FIRELINE Tactical Intelligence.\n\n"
    "Analyze the following wildfire operational observation.\n\n"
    "Return a tactical directive using the required schema.\n\n"
    "Observation:\n"
)


def parquet_available() -> bool:
    return importlib.util.find_spec("pyarrow") is not None


def _to_supervised_instruction(rec: dict[str, Any]) -> dict[str, Any] | None:
    if not rec.get("is_supervised_target") or not rec.get("directive"):
        return None
    obs_json = json.dumps(rec["observation"], sort_keys=True, separators=(",", ":"))
    completion_json = json.dumps(rec["directive"], sort_keys=True, separators=(",", ":"))
    return {
        "schema_version": DATASET_SCHEMA_VERSION,
        "format": DatasetFormat.SUPERVISED_INSTRUCTION.value,
        "experience_id": rec["experience_id"],
        "scenario_id": rec["scenario_id"],
        "policy_name": rec["policy_name"],
        "prompt": INSTRUCTION_PROMPT_HEADER + obs_json,
        "completion": completion_json,
        "reward": rec["reward"],
        "provenance": rec["provenance"],
    }


def _to_observation_action(rec: dict[str, Any]) -> dict[str, Any] | None:
    if rec.get("level") != "decision":
        return None
    return {
        "schema_version": DATASET_SCHEMA_VERSION,
        "format": DatasetFormat.OBSERVATION_ACTION.value,
        "experience_id": rec["experience_id"],
        "scenario_id": rec["scenario_id"],
        "policy_name": rec["policy_name"],
        "tick": rec["tick"],
        "observation": rec["observation"],
        "directive": rec.get("directive"),
        "planned_actions": rec.get("planned_actions", []),
        "executed_actions": rec.get("executed_actions", []),
        "outcome_metrics": rec.get("outcome_metrics", {}),
        "reward": rec["reward"],
        "hard_constraint_violated": rec.get("hard_constraint_violated", False),
        "is_supervised_target": rec.get("is_supervised_target", False),
        "provenance": rec["provenance"],
    }


def _build_preference_pairs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build matched (scenario_id, tick) preference pairs ranked by utility & feasibility."""
    by_slot: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec.get("level") == "decision" and rec.get("directive"):
            by_slot[(str(rec["scenario_id"]), int(rec["tick"]))].append(rec)

    pairs: list[dict[str, Any]] = []
    for (sid, tick), group in sorted(by_slot.items()):
        if len(group) < 2:
            continue
        # Rank valid feasible decisions above violated ones, then by higher reward
        ranked = sorted(
            group,
            key=lambda r: (
                0 if r.get("hard_constraint_violated") else 1,
                float(r.get("reward", 0.0)),
                str(r.get("policy_name", "")),
            ),
            reverse=True,
        )
        chosen, rejected = ranked[0], ranked[-1]
        if chosen["policy_name"] == rejected["policy_name"]:
            continue
        if abs(float(chosen["reward"]) - float(rejected["reward"])) < 1e-6 and (
            chosen.get("hard_constraint_violated") == rejected.get("hard_constraint_violated")
        ):
            continue
        obs_json = json.dumps(chosen["observation"], sort_keys=True, separators=(",", ":"))
        pairs.append(
            {
                "schema_version": DATASET_SCHEMA_VERSION,
                "format": DatasetFormat.PREFERENCE.value,
                "scenario_id": sid,
                "tick": tick,
                "prompt": INSTRUCTION_PROMPT_HEADER + obs_json,
                "chosen": json.dumps(chosen["directive"], sort_keys=True, separators=(",", ":")),
                "rejected": json.dumps(rejected["directive"], sort_keys=True, separators=(",", ":")),
                "chosen_policy": chosen["policy_name"],
                "rejected_policy": rejected["policy_name"],
                "reward_margin": round(float(chosen["reward"]) - float(rejected["reward"]), 4),
                "provenance": chosen["provenance"],
            }
        )
    return pairs


def _to_evaluation_row(rec: dict[str, Any]) -> dict[str, Any] | None:
    if rec.get("level") != "episode":
        return None
    return {
        "schema_version": DATASET_SCHEMA_VERSION,
        "format": DatasetFormat.EVALUATION.value,
        "experience_id": rec["experience_id"],
        "scenario_id": rec["scenario_id"],
        "policy_name": rec["policy_name"],
        "metrics": rec.get("outcome_metrics", {}),
        "reward": rec["reward"],
        "reward_components": rec.get("reward_components", {}),
        "hard_constraint_violated": rec.get("hard_constraint_violated", False),
        "provenance": rec["provenance"],
    }


def format_records(
    records: list[dict[str, Any]], fmt: DatasetFormat
) -> list[dict[str, Any]]:
    """Transform validated experience dicts into the requested ML dataset format."""
    if fmt == DatasetFormat.RAW_EXPERIENCE:
        return list(records)
    if fmt == DatasetFormat.SUPERVISED_INSTRUCTION:
        return [x for r in records if (x := _to_supervised_instruction(r)) is not None]
    if fmt == DatasetFormat.OBSERVATION_ACTION:
        return [x for r in records if (x := _to_observation_action(r)) is not None]
    if fmt == DatasetFormat.PREFERENCE:
        return _build_preference_pairs(records)
    if fmt == DatasetFormat.EVALUATION:
        return [x for r in records if (x := _to_evaluation_row(r)) is not None]
    raise ValueError(f"Unsupported DatasetFormat: {fmt}")


def export_dataset(
    records: list[dict[str, Any]],
    output_path: str | Path,
    *,
    fmt: DatasetFormat = DatasetFormat.RAW_EXPERIENCE,
    write_parquet: bool = False,
) -> dict[str, Any]:
    """Deterministically write dataset JSONL (and optional Parquet if pyarrow exists)."""
    from .storage import write_jsonl_atomic

    rows = format_records(records, fmt)
    out = Path(output_path)
    write_jsonl_atomic(out, rows)

    parquet_path: str | None = None
    parquet_note = ""
    if write_parquet:
        if parquet_available():
            import pyarrow as pa  # type: ignore[import-not-found]
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            flat = [json.dumps(r, sort_keys=True) for r in rows]
            table = pa.table({"record_json": flat})
            p_out = out.with_suffix(".parquet")
            pq.write_table(table, p_out)
            parquet_path = str(p_out)
        else:
            parquet_note = "pyarrow not installed; exported JSONL only."

    return build_manifest(
        artifact_kind=f"dataset_{fmt.value}",
        record_count=len(rows),
        content_hash=sha256_json(rows),
        sources=[str(out)],
        extra={
            "format": fmt.value,
            "parquet_path": parquet_path,
            "parquet_note": parquet_note,
        },
    )
