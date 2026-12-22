"""Lightweight SQLite registry & promotion gate for Adaptive RL models."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import AdaptivePromotionCriteria


@dataclass
class AdaptivePromotionDecision:
    promoted: bool
    decision: str
    candidate_model_id: str
    champion_name: str
    checks: list[dict[str, Any]]
    regressions: list[str] = field(default_factory=list)
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "decision": self.decision,
            "candidate_model_id": self.candidate_model_id,
            "champion_name": self.champion_name,
            "checks": self.checks,
            "regressions": self.regressions,
            "rationale": self.rationale,
        }


def evaluate_adaptive_promotion(
    *,
    candidate_model_id: str,
    champion_name: str,
    candidate_summary: dict[str, Any],
    champion_summary: dict[str, Any],
    scenario_count: int,
    family_deltas: dict[str, float] | None = None,
    criteria: AdaptivePromotionCriteria | None = None,
) -> AdaptivePromotionDecision:
    crit = criteria or AdaptivePromotionCriteria()
    checks: list[dict[str, Any]] = []
    regressions: list[str] = []

    def add(name: str, ok: bool, val: Any, thr: Any, detail: str) -> None:
        checks.append({"name": name, "passed": ok, "value": val, "threshold": thr, "detail": detail})
        if not ok:
            regressions.append(f"{name}: {detail}")

    add("min_eval_scenarios", scenario_count >= crit.min_eval_scenarios, scenario_count, f">= {crit.min_eval_scenarios}", f"Evaluated on {scenario_count} held-out scenarios.")

    c_surv = float((candidate_summary.get("asset_survival") or {}).get("mean") or 0.0)
    ch_surv = float((champion_summary.get("asset_survival") or {}).get("mean") or 0.0)
    add("asset_survival_vs_champion", (c_surv - ch_surv) >= -crit.max_asset_survival_regression, round(c_surv - ch_surv, 4), f">= {-crit.max_asset_survival_regression}", f"{c_surv:.4f} vs {ch_surv:.4f}.")

    inv = float(candidate_summary.get("directive_rejection_rate", 0.0))
    add("invalid_action_rate", inv <= crit.max_invalid_action_rate, round(inv, 4), f"<= {crit.max_invalid_action_rate}", f"Rejection rate={inv:.4f}.")

    hvr = float(candidate_summary.get("hard_violation_rate", 0.0))
    add("safety_violation_rate", hvr <= crit.max_safety_violation_rate, round(hvr, 4), f"<= {crit.max_safety_violation_rate}", f"Hard violation rate={hvr:.4f}.")

    c_util = float((candidate_summary.get("total_utility") or {}).get("mean") or 0.0)
    ch_util = float((champion_summary.get("total_utility") or {}).get("mean") or 0.0)
    add("utility_improvement", (c_util - ch_util) >= crit.min_utility_improvement, round(c_util - ch_util, 2), f">= {crit.min_utility_improvement}", f"{c_util:.2f} vs {ch_util:.2f}.")

    c_burn = float((candidate_summary.get("burned_area_ha") or {}).get("mean") or 0.0)
    ch_burn = float((champion_summary.get("burned_area_ha") or {}).get("mean") or 0.0)
    add("burned_area_vs_champion", (c_burn - ch_burn) <= crit.max_burned_area_regression_ha, round(c_burn - ch_burn, 2), f"<= {crit.max_burned_area_regression_ha}", f"{c_burn:.2f} ha vs {ch_burn:.2f} ha.")

    if family_deltas:
        worst_fam = min(family_deltas, key=lambda k: family_deltas[k])
        worst_val = family_deltas[worst_fam]
        add("worst_family_regression", worst_val >= -crit.max_family_utility_regression, round(worst_val, 2), f">= {-crit.max_family_utility_regression}", f"Worst family {worst_fam}: {worst_val:+.2f}.")

    promoted = len(regressions) == 0
    return AdaptivePromotionDecision(
        promoted=promoted,
        decision="PROMOTED" if promoted else "REJECTED",
        candidate_model_id=candidate_model_id,
        champion_name=champion_name,
        checks=checks,
        regressions=regressions,
        rationale="Passed all promotion checks." if promoted else f"Rejected ({len(regressions)} failed): " + "; ".join(regressions),
    )


class AdaptiveRegistry:
    """Extends existing Forge SQLite DB with adaptive_models & adaptive_promotions."""

    def __init__(self, db_path: str | Path = "artifacts/forge/forge.sqlite3") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS adaptive_models (
                model_id TEXT PRIMARY KEY,
                checkpoint_path TEXT NOT NULL,
                dataset_hash TEXT NOT NULL,
                update_count INTEGER NOT NULL,
                status TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS adaptive_promotions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_model_id TEXT NOT NULL,
                champion_name TEXT NOT NULL,
                decision TEXT NOT NULL,
                report_json TEXT NOT NULL,
                decided_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def register(self, model_id: str, checkpoint_path: str, dataset_hash: str, update_count: int, metrics: dict[str, Any], status: str = "candidate") -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "INSERT OR REPLACE INTO adaptive_models (model_id, checkpoint_path, dataset_hash, update_count, status, metrics_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (model_id, checkpoint_path, dataset_hash, int(update_count), status, json.dumps(metrics, sort_keys=True), now),
        )
        self._conn.commit()

    def record_decision(self, decision: AdaptivePromotionDecision) -> None:
        now = datetime.now(timezone.utc).isoformat()
        new_status = "champion" if decision.promoted else "rejected"
        if decision.promoted:
            self._conn.execute("UPDATE adaptive_models SET status='retired' WHERE status='champion'")
        self._conn.execute("UPDATE adaptive_models SET status=? WHERE model_id=?", (new_status, decision.candidate_model_id))
        self._conn.execute(
            "INSERT INTO adaptive_promotions (candidate_model_id, champion_name, decision, report_json, decided_at) VALUES (?, ?, ?, ?, ?)",
            (decision.candidate_model_id, decision.champion_name, decision.decision, json.dumps(decision.to_dict(), sort_keys=True), now),
        )
        self._conn.commit()

    def list_models(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._conn.execute("SELECT * FROM adaptive_models ORDER BY created_at DESC").fetchall()]

    def list_promotions(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._conn.execute("SELECT * FROM adaptive_promotions ORDER BY id DESC").fetchall()]

    def close(self) -> None:
        self._conn.close()
