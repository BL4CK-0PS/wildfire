"""Lightweight offline SQLite persistence layer for simulation runs and metrics.

Stores run metadata, validated scenario configs, configuration hashes, lifecycle
timestamps, final scalar metrics, errors, and compact per-tick metric histories.
Never stores large raw 64x64 grid arrays.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import zlib
from datetime import datetime, timezone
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
            conn.execute("PRAGMA busy_timeout=10000;")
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

                CREATE TABLE IF NOT EXISTS satellite_observations (
                    observation_id TEXT PRIMARY KEY,
                    source_dataset TEXT NOT NULL,
                    satellite TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    acq_date TEXT NOT NULL,
                    acq_time TEXT NOT NULL,
                    acq_timestamp_utc TEXT NOT NULL,
                    brightness REAL,
                    bright_ti4 REAL,
                    bright_ti5 REAL,
                    scan REAL,
                    track REAL,
                    frp REAL,
                    confidence TEXT,
                    version TEXT,
                    daynight TEXT,
                    raw_attributes_json TEXT NOT NULL,
                    ingested_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sat_obs_acq_time
                    ON satellite_observations (acq_timestamp_utc DESC);

                CREATE INDEX IF NOT EXISTS idx_sat_obs_coords
                    ON satellite_observations (latitude, longitude);

                CREATE INDEX IF NOT EXISTS idx_sat_obs_satellite
                    ON satellite_observations (satellite);

                CREATE INDEX IF NOT EXISTS idx_sat_obs_source
                    ON satellite_observations (source_dataset);

                CREATE TABLE IF NOT EXISTS satellite_ingestions (
                    ingestion_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    provider_reachable INTEGER,
                    bbox_json TEXT,
                    day_range INTEGER,
                    sources_json TEXT NOT NULL,
                    total_fetched INTEGER NOT NULL DEFAULT 0,
                    total_valid INTEGER NOT NULL DEFAULT 0,
                    total_inserted INTEGER NOT NULL DEFAULT 0,
                    total_duplicates INTEGER NOT NULL DEFAULT 0,
                    total_quarantined INTEGER NOT NULL DEFAULT 0,
                    error TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_sat_ing_finished
                    ON satellite_ingestions (finished_at DESC);

                CREATE INDEX IF NOT EXISTS idx_sat_ing_status
                    ON satellite_ingestions (status);

                CREATE TABLE IF NOT EXISTS satellite_source_availability (
                    source TEXT PRIMARY KEY,
                    min_date TEXT NOT NULL,
                    max_date TEXT NOT NULL,
                    checked_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS run_frames (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    tick INTEGER NOT NULL,
                    sim_minutes REAL NOT NULL,
                    state_version INTEGER NOT NULL,
                    summary_json TEXT NOT NULL,
                    grids_zlib BLOB,
                    created_at TEXT NOT NULL,
                    UNIQUE (run_id, tick),
                    FOREIGN KEY (run_id) REFERENCES runs (run_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_run_frames_run_tick
                    ON run_frames (run_id, tick ASC);

                CREATE TABLE IF NOT EXISTS weather_records (
                    record_id TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    record_kind TEXT NOT NULL,
                    observed_at_utc TEXT NOT NULL,
                    fetched_at_utc TEXT NOT NULL,
                    temperature_c REAL,
                    relative_humidity_pct REAL,
                    precipitation_mm REAL,
                    wind_speed_ms REAL,
                    wind_direction_deg REAL,
                    raw_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_weather_lookup
                    ON weather_records (record_kind, observed_at_utc DESC);

                CREATE INDEX IF NOT EXISTS idx_weather_coords
                    ON weather_records (latitude, longitude);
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

    # ------------------------------------------------------------------
    # Satellite Observation Persistence (Phase 1 NASA FIRMS)
    # ------------------------------------------------------------------
    def save_satellite_observations(self, observations: list[Any]) -> tuple[int, int]:
        """Insert normalized satellite observations with deduplication.

        Returns (inserted_count, duplicate_count) using unique observation_id.
        """
        if not observations:
            return (0, 0)
        inserted = 0
        duplicates = 0
        with self._lock:
            conn = self._get_conn()
            try:
                for obs in observations:
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO satellite_observations (
                            observation_id, source_dataset, satellite, instrument,
                            latitude, longitude, acq_date, acq_time, acq_timestamp_utc,
                            brightness, bright_ti4, bright_ti5, scan, track,
                            frp, confidence, version, daynight,
                            raw_attributes_json, ingested_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            obs.observation_id,
                            obs.source_dataset,
                            obs.satellite,
                            obs.instrument,
                            float(obs.latitude),
                            float(obs.longitude),
                            obs.acq_date,
                            obs.acq_time,
                            obs.acq_timestamp_utc,
                            obs.brightness,
                            obs.bright_ti4,
                            obs.bright_ti5,
                            obs.scan,
                            obs.track,
                            obs.frp,
                            obs.confidence,
                            obs.version,
                            obs.daynight,
                            json.dumps(obs.raw_attributes, sort_keys=True),
                            _dt_to_iso(obs.ingested_at) or "",
                        ),
                    )
                    if cur.rowcount == 1:
                        inserted += 1
                    else:
                        duplicates += 1
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        return (inserted, duplicates)

    def _sat_row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "observation_id": row["observation_id"],
            "source_dataset": row["source_dataset"],
            "satellite": row["satellite"],
            "instrument": row["instrument"],
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "acq_date": row["acq_date"],
            "acq_time": row["acq_time"],
            "acq_timestamp_utc": row["acq_timestamp_utc"],
            "brightness": float(row["brightness"]) if row["brightness"] is not None else None,
            "bright_ti4": float(row["bright_ti4"]) if row["bright_ti4"] is not None else None,
            "bright_ti5": float(row["bright_ti5"]) if row["bright_ti5"] is not None else None,
            "scan": float(row["scan"]) if row["scan"] is not None else None,
            "track": float(row["track"]) if row["track"] is not None else None,
            "frp": float(row["frp"]) if row["frp"] is not None else None,
            "confidence": row["confidence"],
            "version": row["version"],
            "daynight": row["daynight"],
            "raw_attributes": json.loads(row["raw_attributes_json"]) if row["raw_attributes_json"] else {},
            "ingested_at": row["ingested_at"],
        }

    def _build_sat_filter_clause(
        self,
        *,
        west: float | None = None,
        south: float | None = None,
        east: float | None = None,
        north: float | None = None,
        since_utc: datetime | str | None = None,
        satellite: str | None = None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if west is not None:
            clauses.append("longitude >= ?")
            params.append(float(west))
        if east is not None:
            clauses.append("longitude <= ?")
            params.append(float(east))
        if south is not None:
            clauses.append("latitude >= ?")
            params.append(float(south))
        if north is not None:
            clauses.append("latitude <= ?")
            params.append(float(north))
        if since_utc is not None:
            clauses.append("acq_timestamp_utc >= ?")
            params.append(_dt_to_iso(since_utc))
        if satellite is not None and satellite.strip():
            clauses.append("UPPER(satellite) = ?")
            params.append(satellite.strip().upper())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, params

    def query_satellite_observations(
        self,
        *,
        west: float | None = None,
        south: float | None = None,
        east: float | None = None,
        north: float | None = None,
        since_utc: datetime | str | None = None,
        satellite: str | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Query persisted satellite observations filtered by bbox, time, and satellite."""
        safe_limit = max(1, min(int(limit), 2000))
        where_sql, params = self._build_sat_filter_clause(
            west=west,
            south=south,
            east=east,
            north=north,
            since_utc=since_utc,
            satellite=satellite,
        )
        params.append(safe_limit)
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                f"""
                SELECT *
                FROM satellite_observations
                {where_sql}
                ORDER BY acq_timestamp_utc DESC, observation_id ASC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
            return [self._sat_row_to_dict(r) for r in rows]

    def count_satellite_observations(
        self,
        *,
        west: float | None = None,
        south: float | None = None,
        east: float | None = None,
        north: float | None = None,
        since_utc: datetime | str | None = None,
        satellite: str | None = None,
    ) -> int:
        """Count persisted satellite observations matching optional filters."""
        where_sql, params = self._build_sat_filter_clause(
            west=west,
            south=south,
            east=east,
            north=north,
            since_utc=since_utc,
            satellite=satellite,
        )
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM satellite_observations {where_sql}",
                tuple(params),
            ).fetchone()
            return int(row["cnt"]) if row is not None else 0

    def get_latest_satellite_observation_timestamp(self) -> str | None:
        """Return the latest UTC acquisition timestamp across persisted observations."""
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT MAX(acq_timestamp_utc) AS latest_ts FROM satellite_observations"
            ).fetchone()
            if row is None or row["latest_ts"] is None:
                return None
            return str(row["latest_ts"])

    def save_satellite_ingestion(
        self,
        *,
        ingestion_id: str,
        started_at: datetime | str,
        finished_at: datetime | str,
        status: str,
        provider_reachable: bool | None,
        bbox: dict[str, float] | None,
        day_range: int | None,
        sources: list[dict[str, Any]],
        total_fetched: int = 0,
        total_valid: int = 0,
        total_inserted: int = 0,
        total_duplicates: int = 0,
        total_quarantined: int = 0,
        error: str | None = None,
    ) -> None:
        """Record a satellite ingestion attempt for observability and freshness tracking."""
        reachable_int = None if provider_reachable is None else (1 if provider_reachable else 0)
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO satellite_ingestions (
                    ingestion_id, started_at, finished_at, status,
                    provider_reachable, bbox_json, day_range, sources_json,
                    total_fetched, total_valid, total_inserted,
                    total_duplicates, total_quarantined, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ingestion_id,
                    _dt_to_iso(started_at),
                    _dt_to_iso(finished_at),
                    status,
                    reachable_int,
                    json.dumps(bbox, sort_keys=True) if bbox is not None else None,
                    int(day_range) if day_range is not None else None,
                    json.dumps(sources),
                    int(total_fetched),
                    int(total_valid),
                    int(total_inserted),
                    int(total_duplicates),
                    int(total_quarantined),
                    error,
                ),
            )
            conn.commit()

    def _sat_ing_row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        reachable = None if row["provider_reachable"] is None else bool(row["provider_reachable"])
        return {
            "ingestion_id": row["ingestion_id"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "status": row["status"],
            "provider_reachable": reachable,
            "bbox": json.loads(row["bbox_json"]) if row["bbox_json"] else None,
            "day_range": int(row["day_range"]) if row["day_range"] is not None else None,
            "sources": json.loads(row["sources_json"]) if row["sources_json"] else [],
            "total_fetched": int(row["total_fetched"]),
            "total_valid": int(row["total_valid"]),
            "total_inserted": int(row["total_inserted"]),
            "total_duplicates": int(row["total_duplicates"]),
            "total_quarantined": int(row["total_quarantined"]),
            "error": row["error"],
        }

    def get_latest_satellite_ingestion(
        self,
        *,
        successful_only: bool = False,
    ) -> dict[str, Any] | None:
        """Return the most recent ingestion audit record (optionally successful only)."""
        with self._lock:
            conn = self._get_conn()
            if successful_only:
                row = conn.execute(
                    """
                    SELECT * FROM satellite_ingestions
                    WHERE status IN ('ok', 'empty', 'partial')
                    ORDER BY finished_at DESC
                    LIMIT 1
                    """
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM satellite_ingestions
                    ORDER BY finished_at DESC
                    LIMIT 1
                    """
                ).fetchone()
            return self._sat_ing_row_to_dict(row) if row is not None else None

    def list_satellite_ingestions(
        self,
        *,
        limit: int = 20,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return recent ingestion audit records, newest first."""
        safe_limit = max(1, min(int(limit), 200))
        with self._lock:
            conn = self._get_conn()
            if status:
                rows = conn.execute(
                    "SELECT * FROM satellite_ingestions WHERE status = ? ORDER BY finished_at DESC LIMIT ?",
                    (status, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM satellite_ingestions ORDER BY finished_at DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
            return [self._sat_ing_row_to_dict(r) for r in rows]

    def count_satellite_ingestions(self, *, status: str | None = None) -> int:
        with self._lock:
            conn = self._get_conn()
            if status:
                row = conn.execute("SELECT COUNT(*) AS c FROM satellite_ingestions WHERE status = ?", (status,)).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS c FROM satellite_ingestions").fetchone()
            return int(row["c"]) if row else 0

    def save_satellite_source_availability(self, availability: dict[str, dict[str, str]], checked_at: str) -> None:
        """Upsert FIRMS per-dataset date coverage (from the data_availability API)."""
        if not availability:
            return
        with self._lock:
            conn = self._get_conn()
            try:
                for source, rng in availability.items():
                    conn.execute(
                        """
                        INSERT INTO satellite_source_availability (source, min_date, max_date, checked_at)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(source) DO UPDATE SET
                            min_date = excluded.min_date,
                            max_date = excluded.max_date,
                            checked_at = excluded.checked_at
                        """,
                        (source, rng["min_date"], rng["max_date"], checked_at),
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def get_satellite_source_availability(self) -> dict[str, dict[str, str]]:
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute("SELECT * FROM satellite_source_availability").fetchall()
            return {
                r["source"]: {"min_date": r["min_date"], "max_date": r["max_date"], "checked_at": r["checked_at"]}
                for r in rows
            }

    def get_latest_satellite_observation_timestamp_in_bbox(
        self, *, west: float, south: float, east: float, north: float
    ) -> str | None:
        where_sql, params = self._build_sat_filter_clause(west=west, south=south, east=east, north=north)
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                f"SELECT MAX(acq_timestamp_utc) AS latest_ts FROM satellite_observations {where_sql}",
                tuple(params),
            ).fetchone()
            return str(row["latest_ts"]) if row is not None and row["latest_ts"] is not None else None

    # ------------------------------------------------------------------
    # Simulation Frame History & Restart Reconciliation
    # ------------------------------------------------------------------
    def reconcile_interrupted_runs(self) -> int:
        """Mark leftover active runs from a previous process as failed on startup."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._get_conn()
            cur = conn.execute(
                """
                UPDATE runs
                SET status = 'failed',
                    finished_at = COALESCE(finished_at, ?),
                    error = COALESCE(error, 'Interrupted by backend restart before completion.')
                WHERE status IN ('queued', 'running', 'paused')
                """,
                (now_iso,),
            )
            conn.commit()
            return int(cur.rowcount)

    def save_run_frame(
        self,
        run_id: str,
        *,
        tick: int,
        sim_minutes: float,
        state_version: int,
        frame: dict[str, Any],
    ) -> None:
        """Persist a compact frame snapshot (grids zlib-compressed for fast storage)."""
        summary = {k: v for k, v in frame.items() if k != "layers"}
        layers = frame.get("layers")
        grids_blob = (
            zlib.compress(json.dumps(layers, separators=(",", ":")).encode("utf-8"), level=4)
            if layers is not None
            else None
        )
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO run_frames (
                        run_id, tick, sim_minutes, state_version,
                        summary_json, grids_zlib, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        int(tick),
                        float(sim_minutes),
                        int(state_version),
                        json.dumps(summary, separators=(",", ":")),
                        grids_blob,
                        now_iso,
                    ),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def _frame_row_to_dict(self, row: sqlite3.Row, *, include_grids: bool = True) -> dict[str, Any]:
        payload = json.loads(row["summary_json"])
        if include_grids and row["grids_zlib"] is not None:
            payload["layers"] = json.loads(zlib.decompress(row["grids_zlib"]).decode("utf-8"))
        return payload

    def get_run_frames(
        self,
        run_id: str,
        *,
        from_tick: int = 0,
        limit: int = 100,
        include_grids: bool = True,
    ) -> list[dict[str, Any]]:
        """Return ordered persisted frames for a run starting at `from_tick`."""
        safe_limit = max(1, min(int(limit), 500))
        safe_from = max(0, int(from_tick))
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                """
                SELECT summary_json, grids_zlib
                FROM run_frames
                WHERE run_id = ? AND tick >= ?
                ORDER BY tick ASC
                LIMIT ?
                """,
                (run_id, safe_from, safe_limit),
            ).fetchall()
            return [self._frame_row_to_dict(r, include_grids=include_grids) for r in rows]

    def get_latest_run_frame(
        self,
        run_id: str,
        *,
        include_grids: bool = True,
    ) -> dict[str, Any] | None:
        """Return the latest persisted frame snapshot for a run, or None."""
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                """
                SELECT summary_json, grids_zlib
                FROM run_frames
                WHERE run_id = ?
                ORDER BY tick DESC
                LIMIT 1
                """,
                (run_id,),
            ).fetchone()
            return self._frame_row_to_dict(row, include_grids=include_grids) if row is not None else None

    def count_run_frames(self, run_id: str) -> int:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM run_frames WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            return int(row["cnt"]) if row is not None else 0

    def reset_run_record(self, run_id: str) -> bool:
        """Clear saved frames/metrics and reset a run back to tick 0 ('created')."""
        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute("DELETE FROM run_metrics WHERE run_id = ?", (run_id,))
                conn.execute("DELETE FROM run_frames WHERE run_id = ?", (run_id,))
                cur = conn.execute(
                    """
                    UPDATE runs
                    SET status = 'created',
                        current_tick = 0,
                        progress = 0.0,
                        started_at = NULL,
                        finished_at = NULL,
                        result_json = NULL,
                        error = NULL
                    WHERE run_id = ?
                    """,
                    (run_id,),
                )
                conn.commit()
                return cur.rowcount > 0
            except Exception:
                conn.rollback()
                raise

    # ------------------------------------------------------------------
    # Weather Observation & Forecast Persistence
    # ------------------------------------------------------------------
    def save_weather_records(self, records: list[dict[str, Any]]) -> int:
        if not records:
            return 0
        saved = 0
        with self._lock:
            conn = self._get_conn()
            try:
                for rec in records:
                    cur = conn.execute(
                        """
                        INSERT OR REPLACE INTO weather_records (
                            record_id, provider, latitude, longitude, record_kind,
                            observed_at_utc, fetched_at_utc,
                            temperature_c, relative_humidity_pct, precipitation_mm,
                            wind_speed_ms, wind_direction_deg, raw_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec["record_id"],
                            rec["provider"],
                            float(rec["latitude"]),
                            float(rec["longitude"]),
                            rec["record_kind"],
                            rec["observed_at_utc"],
                            rec["fetched_at_utc"],
                            rec.get("temperature_c"),
                            rec.get("relative_humidity_pct"),
                            rec.get("precipitation_mm"),
                            rec.get("wind_speed_ms"),
                            rec.get("wind_direction_deg"),
                            json.dumps(rec.get("raw", {}), sort_keys=True),
                        ),
                    )
                    if cur.rowcount >= 1:
                        saved += 1
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        return saved

    def get_weather_records(
        self,
        *,
        record_kind: str | None = None,
        limit: int = 24,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 168))
        order_dir = "DESC" if record_kind == "observed" else "ASC"
        with self._lock:
            conn = self._get_conn()
            if record_kind is not None:
                rows = conn.execute(
                    f"""
                    SELECT * FROM weather_records
                    WHERE record_kind = ?
                    ORDER BY observed_at_utc {order_dir}
                    LIMIT ?
                    """,
                    (record_kind, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM weather_records
                    ORDER BY observed_at_utc DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
            return [
                {
                    "record_id": r["record_id"],
                    "provider": r["provider"],
                    "latitude": float(r["latitude"]),
                    "longitude": float(r["longitude"]),
                    "record_kind": r["record_kind"],
                    "observed_at_utc": r["observed_at_utc"],
                    "fetched_at_utc": r["fetched_at_utc"],
                    "temperature_c": float(r["temperature_c"]) if r["temperature_c"] is not None else None,
                    "relative_humidity_pct": float(r["relative_humidity_pct"]) if r["relative_humidity_pct"] is not None else None,
                    "precipitation_mm": float(r["precipitation_mm"]) if r["precipitation_mm"] is not None else None,
                    "wind_speed_ms": float(r["wind_speed_ms"]) if r["wind_speed_ms"] is not None else None,
                    "wind_direction_deg": float(r["wind_direction_deg"]) if r["wind_direction_deg"] is not None else None,
                    "raw": json.loads(r["raw_json"]) if r["raw_json"] else {},
                }
                for r in rows
            ]

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
