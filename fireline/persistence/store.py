"""Lightweight offline SQLite persistence layer for simulation runs and metrics.

Stores run metadata, validated scenario configs, configuration hashes, lifecycle
timestamps, final scalar metrics, errors, and compact per-tick metric histories.
Never stores large raw 64x64 grid arrays.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("artifacts") / "fireline_runs.db"


def _dt_to_iso(value: datetime | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


class RunStore:
    """Thread-safe SQLite repository for wildfire simulation run records."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._lock = Lock()
        self._conn: sqlite3.Connection | None = None
        self.initialize()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            if str(self.db_path) != ":memory:":
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
                timeout=10.0,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            self._conn = conn
        return self._conn

    def initialize(self) -> None:
        """Create database tables and indexes if they do not exist."""
        with self._lock:
            conn = self._get_conn()
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    scenario_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    scenario_json TEXT NOT NULL,
                    policy TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_tick INTEGER NOT NULL DEFAULT 0,
                    total_ticks INTEGER NOT NULL,
                    progress REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    result_json TEXT,
                    error TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_runs_created_at
                    ON runs (created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_runs_status
                    ON runs (status);

                CREATE TABLE IF NOT EXISTS run_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    tick INTEGER NOT NULL,
                    sim_minutes REAL NOT NULL,
                    state_version INTEGER NOT NULL,
                    burned_cells INTEGER NOT NULL,
                    burned_area_ha REAL NOT NULL,
                    active_cells INTEGER NOT NULL,
                    extinguished_cells INTEGER NOT NULL,
                    asset_survival REAL NOT NULL,
                    containment_ratio REAL NOT NULL,
                    resource_drops INTEGER NOT NULL,
                    firebreaks_built INTEGER NOT NULL,
                    breach_count INTEGER NOT NULL,
                    spot_ignitions INTEGER NOT NULL,
                    rejected_actions INTEGER NOT NULL,
                    UNIQUE (run_id, tick),
                    FOREIGN KEY (run_id) REFERENCES runs (run_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_run_metrics_run_tick
                    ON run_metrics (run_id, tick);
                """
            )
            conn.commit()

    def save_run(
        self,
        *,
        run_id: str,
        scenario_id: str,
        config_hash: str,
        scenario_config: dict[str, Any],
        policy: str,
        status: str,
        current_tick: int,
        total_ticks: int,
        progress: float,
        created_at: datetime | str,
        started_at: datetime | str | None = None,
        finished_at: datetime | str | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        """Insert a new run record into the database."""
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, scenario_id, config_hash, scenario_json, policy,
                    status, current_tick, total_ticks, progress,
                    created_at, started_at, finished_at, result_json, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    scenario_id,
                    config_hash,
                    json.dumps(scenario_config, sort_keys=True),
                    policy,
                    status,
                    int(current_tick),
                    int(total_ticks),
                    float(progress),
                    _dt_to_iso(created_at),
                    _dt_to_iso(started_at),
                    _dt_to_iso(finished_at),
                    json.dumps(result) if result is not None else None,
                    error,
                ),
            )
            conn.commit()

    def update_status(
        self,
        run_id: str,
        status: str,
        *,
        started_at: datetime | str | None = None,
        finished_at: datetime | str | None = None,
        error: str | None = None,
    ) -> bool:
        """Update lifecycle status and optional timestamps/error for a run."""
        with self._lock:
            conn = self._get_conn()
            sets = ["status = ?"]
            params: list[Any] = [status]
            if started_at is not None:
                sets.append("started_at = ?")
                params.append(_dt_to_iso(started_at))
            if finished_at is not None:
                sets.append("finished_at = ?")
                params.append(_dt_to_iso(finished_at))
            if error is not None:
                sets.append("error = ?")
                params.append(error)
            params.append(run_id)
            cur = conn.execute(
                f"UPDATE runs SET {', '.join(sets)} WHERE run_id = ?",
                tuple(params),
            )
            conn.commit()
            return cur.rowcount > 0

    def update_progress(
        self,
        run_id: str,
        *,
        current_tick: int,
        progress: float,
    ) -> bool:
        """Update tick progress for an active run."""
        with self._lock:
            conn = self._get_conn()
            cur = conn.execute(
                "UPDATE runs SET current_tick = ?, progress = ? WHERE run_id = ?",
                (int(current_tick), float(progress), run_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def save_result(
        self,
        run_id: str,
        *,
        status: str,
        current_tick: int,
        progress: float,
        finished_at: datetime | str,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> bool:
        """Persist final run status, progress, finish timestamp, result JSON, and error."""
        with self._lock:
            conn = self._get_conn()
            cur = conn.execute(
                """
                UPDATE runs
                SET status = ?,
                    current_tick = ?,
                    progress = ?,
                    finished_at = ?,
                    result_json = ?,
                    error = ?
                WHERE run_id = ?
                """,
                (
                    status,
                    int(current_tick),
                    float(progress),
                    _dt_to_iso(finished_at),
                    json.dumps(result) if result is not None else None,
                    error,
                    run_id,
                ),
            )
            conn.commit()
            return cur.rowcount > 0

    def save_tick_metric(self, run_id: str, metric: dict[str, Any]) -> None:
        """Persist a compact per-tick scalar metric row."""
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT OR REPLACE INTO run_metrics (
                    run_id, tick, sim_minutes, state_version,
                    burned_cells, burned_area_ha, active_cells, extinguished_cells,
                    asset_survival, containment_ratio, resource_drops,
                    firebreaks_built, breach_count, spot_ignitions, rejected_actions
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    int(metric["tick"]),
                    float(metric["sim_minutes"]),
                    int(metric["state_version"]),
                    int(metric["burned_cells"]),
                    float(metric["burned_area_ha"]),
                    int(metric["active_cells"]),
                    int(metric["extinguished_cells"]),
                    float(metric["asset_survival"]),
                    float(metric["containment_ratio"]),
                    int(metric["resource_drops"]),
                    int(metric["firebreaks_built"]),
                    int(metric["breach_count"]),
                    int(metric["spot_ignitions"]),
                    int(metric.get("rejected_actions", 0)),
                ),
            )
            conn.commit()

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        scenario_data = json.loads(row["scenario_json"])
        result_data = json.loads(row["result_json"]) if row["result_json"] is not None else None
        return {
            "run_id": row["run_id"],
            "scenario_id": row["scenario_id"],
            "config_hash": row["config_hash"],
            "scenario": scenario_data,
            "policy": row["policy"],
            "status": row["status"],
            "current_tick": int(row["current_tick"]),
            "total_ticks": int(row["total_ticks"]),
            "progress": float(row["progress"]),
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "result": result_data,
            "error": row["error"],
        }

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Retrieve a single run record by ID, or None if not found."""
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def list_runs(
        self,
        *,
        limit: int = 100,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return historical runs ordered newest-first."""
        safe_limit = max(1, min(int(limit), 500))
        with self._lock:
            conn = self._get_conn()
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM runs WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_tick_metrics(self, run_id: str) -> list[dict[str, Any]]:
        """Return ordered per-tick scalar metrics for a run."""
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                """
                SELECT tick, sim_minutes, state_version,
                       burned_cells, burned_area_ha, active_cells, extinguished_cells,
                       asset_survival, containment_ratio, resource_drops,
                       firebreaks_built, breach_count, spot_ignitions, rejected_actions
                FROM run_metrics
                WHERE run_id = ?
                ORDER BY tick ASC
                """,
                (run_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
