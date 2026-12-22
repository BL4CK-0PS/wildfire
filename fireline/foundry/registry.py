"""Lightweight SQLite model registry extending existing Forge SQLite database."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .errors import PromotionError


class FoundryRegistry:
    """Tracks candidate/champion models, evaluations, promotions & rejections."""

    def __init__(self, db_path: str | Path = "artifacts/forge/forge.sqlite3") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS foundry_models (
                model_id TEXT PRIMARY KEY,
                model_version TEXT NOT NULL,
                model_type TEXT NOT NULL,
                checkpoint_path TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                dataset_sha256 TEXT NOT NULL,
                teacher_policy TEXT NOT NULL,
                status TEXT NOT NULL,
                training_config_json TEXT NOT NULL,
                train_metrics_json TEXT NOT NULL,
                eval_metrics_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS foundry_promotions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_model_id TEXT NOT NULL,
                champion_before TEXT NOT NULL,
                decision TEXT NOT NULL,
                rationale TEXT NOT NULL,
                report_json TEXT NOT NULL,
                decided_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def register_candidate(
        self,
        *,
        model_id: str,
        model_version: str,
        model_type: str,
        checkpoint_path: str,
        dataset_id: str,
        dataset_sha256: str,
        teacher_policy: str,
        training_config: dict[str, Any],
        train_metrics: dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO foundry_models
            (model_id, model_version, model_type, checkpoint_path, dataset_id, dataset_sha256,
             teacher_policy, status, training_config_json, train_metrics_json, eval_metrics_json,
             created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'candidate', ?, ?, NULL, ?, ?)
            """,
            (
                model_id,
                model_version,
                model_type,
                checkpoint_path,
                dataset_id,
                dataset_sha256,
                teacher_policy,
                json.dumps(training_config, sort_keys=True),
                json.dumps(train_metrics, sort_keys=True),
                now,
                now,
            ),
        )
        self._conn.commit()

    def record_evaluation(self, model_id: str, eval_metrics: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        cur = self._conn.execute(
            "UPDATE foundry_models SET eval_metrics_json=?, updated_at=? WHERE model_id=?",
            (json.dumps(eval_metrics, sort_keys=True), now, model_id),
        )
        if cur.rowcount == 0:
            raise PromotionError(f"Model not registered: {model_id}")
        self._conn.commit()

    def record_decision(
        self,
        *,
        candidate_model_id: str,
        champion_before: str,
        promoted: bool,
        rationale: str,
        report: dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        decision = "PROMOTED" if promoted else "REJECTED"
        row = self._conn.execute(
            "SELECT model_id FROM foundry_models WHERE model_id=?", (candidate_model_id,)
        ).fetchone()
        if row is None:
            raise PromotionError(f"Model not registered: {candidate_model_id}")

        if promoted:
            self._conn.execute(
                "UPDATE foundry_models SET status='retired', updated_at=? WHERE status='champion'",
                (now,),
            )
            self._conn.execute(
                "UPDATE foundry_models SET status='champion', updated_at=? WHERE model_id=?",
                (now, candidate_model_id),
            )
        else:
            self._conn.execute(
                "UPDATE foundry_models SET status='rejected', updated_at=? WHERE model_id=?",
                (now, candidate_model_id),
            )

        self._conn.execute(
            """
            INSERT INTO foundry_promotions
            (candidate_model_id, champion_before, decision, rationale, report_json, decided_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                candidate_model_id,
                champion_before,
                decision,
                rationale,
                json.dumps(report, sort_keys=True),
                now,
            ),
        )
        self._conn.commit()

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM foundry_models WHERE model_id=?", (model_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_champion(self) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM foundry_models WHERE status='champion' ORDER BY updated_at DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def list_models(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM foundry_models ORDER BY created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def list_promotions(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM foundry_promotions ORDER BY id DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self._conn.close()
