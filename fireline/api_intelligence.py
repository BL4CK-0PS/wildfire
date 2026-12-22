"""Read-only intelligence endpoints: Forge datasets, Foundry/Adaptive registries, policy comparison.

Everything here reads existing artifacts (never trains, never writes) except
``POST /api/intelligence/compare`` which runs short, bounded, offline simulations.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .application.learned_policies import (
    ADAPTIVE_POLICY,
    FOUNDRY_POLICY,
    _forge_db,
    _repo_root,
    resolve_adaptive_source,
    resolve_foundry_source,
    torch_available,
)

COMPARE_MAX_POLICIES = 6
COMPARE_MAX_STEPS = 96
COMPARE_MAX_SEEDS = 5
_JSON_CAP_BYTES = 2_000_000


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policies: list[str] = Field(
        default_factory=lambda: ["freeburn", "greedy", "risk_aware", FOUNDRY_POLICY, ADAPTIVE_POLICY],
        min_length=1,
        max_length=COMPARE_MAX_POLICIES,
    )
    seeds: list[int] = Field(default_factory=lambda: [7], min_length=1, max_length=COMPARE_MAX_SEEDS)
    steps: int = Field(28, ge=1, le=COMPARE_MAX_STEPS)
    wind_speed: float = Field(5.0, ge=0.0, le=60.0)
    wind_dir_deg: float = Field(90.0, ge=0.0, lt=360.0)
    moisture: float = Field(0.25, ge=0.05, le=0.8)


def _rows(table: str, order: str) -> list[dict[str, Any]]:
    """Read all rows of a registry table through a read-only connection (never creates the DB)."""
    db = _forge_db()
    if not db.is_file():
        return []
    try:
        conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    except sqlite3.Error:
        return []
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY {order}")]  # noqa: S608
    except sqlite3.Error:
        return []  # table not created yet
    finally:
        conn.close()


def _loads(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _decode(rows: list[dict[str, Any]], *json_cols: str) -> list[dict[str, Any]]:
    for row in rows:
        for col in json_cols:
            if col in row:
                row[col.removesuffix("_json")] = _loads(row.pop(col))
    return rows


def _read_json(path: Path) -> Any:
    try:
        if path.is_file() and path.stat().st_size <= _JSON_CAP_BYTES:
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return None


def _disk_checkpoints(family: str) -> list[dict[str, Any]]:
    root = _repo_root() / "artifacts" / family / "checkpoints"
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(root.iterdir()):
        meta = _read_json(p / "metadata.json") if p.is_dir() else None
        if isinstance(meta, dict):
            out.append(
                {
                    "name": p.name,
                    "model_id": meta.get("model_id", p.name),
                    "created_at": meta.get("created_at_utc") or meta.get("created_at"),
                    "dataset_id": meta.get("dataset_id"),
                    "has_weights": (p / "weights.pt").is_file(),
                }
            )
    return out


def _forge_experiments() -> list[dict[str, Any]]:
    root = _repo_root() / "artifacts" / "forge"
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(root.glob("exp_*")):
        summary = _read_json(p / "experiment_summary.json")
        if not isinstance(summary, dict):
            continue
        out.append(
            {
                "experiment_id": summary.get("experiment_id", p.name),
                "name": summary.get("name"),
                "status": summary.get("status"),
                "scenario_count": summary.get("scenario_count"),
                "total_episodes": summary.get("total_episodes"),
                "policies": summary.get("policies"),
                "runtime_ms": summary.get("runtime_ms"),
                "datasets": summary.get("datasets"),
            }
        )
    return out


def _source_status(src: Any, family: str) -> dict[str, Any]:
    d = src.to_dict()
    d["family"] = family
    d["torch_available"] = torch_available()
    d["runnable"] = bool(src.available and d["torch_available"])
    return d


def build_intelligence_router() -> APIRouter:
    router = APIRouter()

    @router.get("/api/intelligence/status", tags=["Intelligence"])
    def intelligence_status() -> dict[str, Any]:
        return {
            "torch_available": torch_available(),
            "registry_db": str(_forge_db()),
            "registry_present": _forge_db().is_file(),
            "policies": {
                FOUNDRY_POLICY: _source_status(resolve_foundry_source(), "foundry"),
                ADAPTIVE_POLICY: _source_status(resolve_adaptive_source(), "adaptive"),
            },
            "counts": {
                "forge_experiments": len(_forge_experiments()),
                "foundry_models": len(_rows("foundry_models", "created_at DESC")),
                "adaptive_models": len(_rows("adaptive_models", "created_at DESC")),
                "foundry_checkpoints": len(_disk_checkpoints("foundry")),
                "adaptive_checkpoints": len(_disk_checkpoints("adaptive")),
            },
            "champion_note": (
                "A learned policy is a promoted champion only when `promoted` is true; "
                "otherwise it is an unpromoted candidate and risk_aware remains the reference."
            ),
        }

    @router.get("/api/forge/experiments", tags=["Forge"])
    def forge_experiments() -> dict[str, Any]:
        return {"experiments": _forge_experiments()}

    @router.get("/api/foundry/models", tags=["Foundry"])
    def foundry_models() -> dict[str, Any]:
        rows = _decode(
            _rows("foundry_models", "created_at DESC"),
            "training_config_json",
            "train_metrics_json",
            "eval_metrics_json",
        )
        return {"models": rows, "checkpoints": _disk_checkpoints("foundry")}

    @router.get("/api/foundry/promotions", tags=["Foundry"])
    def foundry_promotions() -> dict[str, Any]:
        return {"promotions": _decode(_rows("foundry_promotions", "id DESC"), "report_json")}

    @router.get("/api/adaptive/models", tags=["Adaptive"])
    def adaptive_models() -> dict[str, Any]:
        rows = _decode(_rows("adaptive_models", "created_at DESC"), "metrics_json")
        return {"models": rows, "checkpoints": _disk_checkpoints("adaptive")}

    @router.get("/api/adaptive/promotions", tags=["Adaptive"])
    def adaptive_promotions() -> dict[str, Any]:
        return {"promotions": _decode(_rows("adaptive_promotions", "id DESC"), "report_json")}

    @router.post("/api/intelligence/compare", tags=["Intelligence"])
    def compare_policies(req: CompareRequest) -> dict[str, Any]:
        """Run each policy on identical seeds (offline, bounded) and aggregate the kernel metrics."""
        from .application import SUPPORTED_POLICIES, SimulationOrchestrator
        from .contracts import MissionConfig

        unknown = [p for p in req.policies if p not in SUPPORTED_POLICIES]
        if unknown:
            raise HTTPException(status_code=422, detail=f"Unsupported policies: {sorted(unknown)}")
        if len(set(req.policies)) != len(req.policies):
            raise HTTPException(status_code=422, detail="policies must be unique")

        keys = ("burned_area_ha", "asset_survival", "containment_ratio", "breach_count",
                "resource_drops", "rejected_actions")
        results: list[dict[str, Any]] = []
        for policy in req.policies:
            per_seed: list[dict[str, Any]] = []
            learned_note: dict[str, Any] | None = None
            for seed in req.seeds:
                cfg = MissionConfig(
                    seed=seed, steps=req.steps, wind_speed=req.wind_speed,
                    wind_dir_deg=req.wind_dir_deg, moisture=req.moisture,
                    provenance="intelligence_compare",
                )
                orch = SimulationOrchestrator(config=cfg, policy=policy, offline_mode=True)
                for _ in range(cfg.steps):
                    orch.step()
                summary = orch.build_result_summary()
                per_seed.append({"seed": seed, **{k: summary.get(k) for k in keys},
                                 "fallback_count": summary.get("fallback_count", 0)})
                learned_note = summary.get("learned_policy", learned_note)
            means = {
                k: round(sum(float(r[k] or 0.0) for r in per_seed) / len(per_seed), 4) for k in keys
            }
            results.append({"policy": policy, "mean": means, "runs": per_seed, "learned_policy": learned_note})
        return {
            "steps": req.steps,
            "seeds": req.seeds,
            "results": results,
            "note": "Short offline comparison for inspection; held-out promotion evidence lives in the Foundry/Adaptive reports.",
        }

    return router
