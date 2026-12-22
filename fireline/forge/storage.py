"""Atomic JSON/JSONL persistence and SQLite metadata store for Forge v0.1."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .errors import StorageError


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True, default=str)
    fd, tmp_name = tempfile.mkstemp(prefix=".forge_", suffix=".tmp", dir=dest.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, dest)
    except Exception as exc:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise StorageError(f"Atomic JSON write failed for {dest}: {exc}") from exc
    return dest


def write_jsonl_atomic(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".forge_", suffix=".tmp", dir=dest.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True, separators=(",", ":"), default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, dest)
    except Exception as exc:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise StorageError(f"Atomic JSONL write failed for {dest}: {exc}") from exc
    return dest


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


class ForgeStore:
    """Lightweight SQLite registry tracking Forge experiments, runs, and datasets."""

    def __init__(self, db_path: str | Path = "artifacts/forge/forge.sqlite3") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                status TEXT NOT NULL,
                config_json TEXT NOT NULL,
                summary_json TEXT,
                created_at TEXT NOT NULL,
                finished_at TEXT
            );
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                experiment_id TEXT,
                scenario_id TEXT NOT NULL,
                policy_name TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                seed INTEGER NOT NULL,
                status TEXT NOT NULL,
                metrics_json TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS datasets (
                dataset_id TEXT PRIMARY KEY,
                format TEXT NOT NULL,
                path TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                record_count INTEGER NOT NULL,
                manifest_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def save_experiment(
        self, experiment_id: str, name: str, status: str, config: dict[str, Any], summary: dict[str, Any] | None = None
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        finished = now if status in ("completed", "failed", "interrupted") else None
        self._conn.execute(
            """
            INSERT INTO experiments (experiment_id, name, status, config_json, summary_json, created_at, finished_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(experiment_id) DO UPDATE SET
                status=excluded.status,
                summary_json=excluded.summary_json,
                finished_at=excluded.finished_at
            """,
            (
                experiment_id,
                name,
                status,
                json.dumps(config, sort_keys=True),
                json.dumps(summary, sort_keys=True) if summary is not None else None,
                now,
                finished,
            ),
        )
        self._conn.commit()

    def save_run(
        self,
        run_id: str,
        experiment_id: str | None,
        scenario_id: str,
        policy_name: str,
        policy_version: str,
        seed: int,
        status: str,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO runs
            (run_id, experiment_id, scenario_id, policy_name, policy_version, seed, status, metrics_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                experiment_id,
                scenario_id,
                policy_name,
                policy_version,
                int(seed),
                status,
                json.dumps(metrics, sort_keys=True) if metrics is not None else None,
                now,
            ),
        )
        self._conn.commit()

    def save_dataset(
        self, dataset_id: str, fmt: str, path: str, sha256: str, record_count: int, manifest: dict[str, Any]
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO datasets
            (dataset_id, format, path, sha256, record_count, manifest_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (dataset_id, fmt, path, sha256, int(record_count), json.dumps(manifest, sort_keys=True), now),
        )
        self._conn.commit()

    def list_experiments(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM experiments ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def list_datasets(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def completed_run_keys(self, experiment_id: str) -> set[tuple[str, str]]:
        rows = self._conn.execute(
            "SELECT scenario_id, policy_name FROM runs WHERE experiment_id=? AND status='completed'",
            (experiment_id,),
        ).fetchall()
        return {(str(r["scenario_id"]), str(r["policy_name"])) for r in rows}

    def close(self) -> None:
        self._conn.close()
