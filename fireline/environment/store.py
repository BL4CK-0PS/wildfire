"""SQLite persistence for environmental records and retrieval history (own database file)."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable, Iterator

from .records import COLUMNS, EnvRecord

DEFAULT_ENV_DB_PATH = Path("artifacts") / "environment" / "environment.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS env_records (
    record_id TEXT PRIMARY KEY,
    dataset TEXT NOT NULL,
    record_kind TEXT NOT NULL,
    source TEXT NOT NULL,
    product_id TEXT NOT NULL,
    variable TEXT NOT NULL,
    value REAL,
    unit TEXT,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    observation_time_utc TEXT NOT NULL,
    observation_end_utc TEXT,
    retrieval_time_utc TEXT NOT NULL,
    spatial_resolution TEXT NOT NULL,
    temporal_resolution TEXT NOT NULL,
    aggregation TEXT NOT NULL,
    quality_flag TEXT NOT NULL,
    quality_ok INTEGER NOT NULL,
    quality_detail TEXT NOT NULL,
    missing INTEGER NOT NULL,
    missing_reason TEXT,
    source_meta TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_env_ds_var_time ON env_records(dataset, variable, observation_time_utc);
CREATE INDEX IF NOT EXISTS ix_env_ds_product_time ON env_records(dataset, product_id, observation_time_utc);
CREATE TABLE IF NOT EXISTS env_retrievals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset TEXT NOT NULL,
    source TEXT NOT NULL,
    product_id TEXT NOT NULL,
    started_utc TEXT NOT NULL,
    finished_utc TEXT NOT NULL,
    ok INTEGER NOT NULL,
    records INTEGER NOT NULL,
    inserted INTEGER NOT NULL,
    updated INTEGER NOT NULL,
    error TEXT,
    request TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_env_retr ON env_retrievals(dataset, product_id, finished_utc);
"""


class EnvStore:
    def __init__(self, db_path: str | Path = DEFAULT_ENV_DB_PATH) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL") if self.db_path != ":memory:" else None
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------------- writes ----------------
    def upsert(self, records: Iterable[EnvRecord]) -> tuple[int, int]:
        """Insert or update by record_id. Returns (inserted, updated). Never duplicates."""
        rows = [r.to_row() for r in records]
        if not rows:
            return 0, 0
        cols = ", ".join(COLUMNS)
        ph = ", ".join(f":{c}" for c in COLUMNS)
        upd = ", ".join(f"{c}=excluded.{c}" for c in COLUMNS if c != "record_id")
        with self._lock:
            ids = [r["record_id"] for r in rows]
            existing = 0
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                q = f"SELECT COUNT(*) FROM env_records WHERE record_id IN ({','.join('?' * len(chunk))})"
                existing += self._conn.execute(q, chunk).fetchone()[0]
            self._conn.executemany(
                f"INSERT INTO env_records ({cols}) VALUES ({ph}) ON CONFLICT(record_id) DO UPDATE SET {upd}", rows)
            self._conn.commit()
        unique = len(set(ids))
        return unique - existing, existing

    def log_retrieval(self, *, dataset: str, source: str, product_id: str, started: str, finished: str,
                      ok: bool, records: int, inserted: int, updated: int, error: str | None,
                      request: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO env_retrievals (dataset, source, product_id, started_utc, finished_utc, ok, records,"
                " inserted, updated, error, request) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (dataset, source, product_id, started, finished, int(ok), records, inserted, updated, error,
                 json.dumps(request, sort_keys=True)))
            self._conn.commit()

    # ---------------- reads ----------------
    @staticmethod
    def _where(dataset: str, *, variables: list[str] | None = None, products: list[str] | None = None,
               start: str | None = None, end: str | None = None,
               bbox: tuple[float, float, float, float] | None = None, quality: str = "all",
               kinds: list[str] | None = None) -> tuple[str, list[Any]]:
        clauses, args = ["dataset = ?"], [dataset]
        if variables:
            clauses.append(f"variable IN ({','.join('?' * len(variables))})"); args += variables
        if products:
            clauses.append(f"product_id IN ({','.join('?' * len(products))})"); args += products
        if kinds:
            clauses.append(f"record_kind IN ({','.join('?' * len(kinds))})"); args += kinds
        if start:
            clauses.append("observation_time_utc >= ?"); args.append(start)
        if end:
            clauses.append("observation_time_utc <= ?"); args.append(end)
        if bbox:
            w, s, e, n = bbox
            clauses.append("longitude BETWEEN ? AND ? AND latitude BETWEEN ? AND ?"); args += [w, e, s, n]
        if quality == "ok":
            clauses.append("quality_ok = 1")
        elif quality == "good":
            clauses.append("quality_flag = 'good'")
        elif quality == "present":
            clauses.append("missing = 0")
        return " AND ".join(clauses), args

    def query(self, dataset: str, *, limit: int | None = 1000, offset: int = 0, **filters: Any) -> list[dict[str, Any]]:
        where, args = self._where(dataset, **filters)
        sql = (f"SELECT {', '.join(COLUMNS)} FROM env_records WHERE {where} "
               "ORDER BY observation_time_utc, variable, latitude DESC, longitude")
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"; args += [int(limit), int(offset)]
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [self._decode(r) for r in rows]

    def iter_query(self, dataset: str, *, batch: int = 5000, **filters: Any) -> Iterator[dict[str, Any]]:
        offset = 0
        while True:
            rows = self.query(dataset, limit=batch, offset=offset, **filters)
            yield from rows
            if len(rows) < batch:
                return
            offset += batch

    def distinct_times(self, dataset: str, product_id: str) -> list[str]:
        with self._lock:
            return [r[0] for r in self._conn.execute(
                "SELECT DISTINCT observation_time_utc FROM env_records WHERE dataset=? AND product_id=? ORDER BY 1",
                (dataset, product_id)).fetchall()]

    def count(self, dataset: str, **filters: Any) -> int:
        where, args = self._where(dataset, **filters)
        with self._lock:
            return int(self._conn.execute(f"SELECT COUNT(*) FROM env_records WHERE {where}", args).fetchone()[0])

    def summary(self) -> list[dict[str, Any]]:
        """Per dataset/product: counts, period, bbox, quality and variables."""
        sql = """
        SELECT dataset, product_id, source, record_kind, spatial_resolution, temporal_resolution,
               COUNT(*) AS records, SUM(missing) AS missing, SUM(quality_ok) AS quality_ok,
               MIN(observation_time_utc) AS first_obs, MAX(COALESCE(observation_end_utc, observation_time_utc)) AS last_obs,
               MAX(retrieval_time_utc) AS last_retrieval,
               MIN(latitude) AS south, MAX(latitude) AS north, MIN(longitude) AS west, MAX(longitude) AS east,
               COUNT(DISTINCT latitude || ',' || longitude) AS locations,
               GROUP_CONCAT(DISTINCT variable) AS variables
        FROM env_records GROUP BY dataset, product_id ORDER BY dataset, product_id"""
        with self._lock:
            out = [dict(r) for r in self._conn.execute(sql).fetchall()]
            flags = self._conn.execute(
                "SELECT dataset, product_id, quality_flag, COUNT(*) FROM env_records GROUP BY 1, 2, 3").fetchall()
        fmap: dict[tuple[str, str], dict[str, int]] = {}
        for ds, pid, flag, n in flags:
            fmap.setdefault((ds, pid), {})[flag] = n
        for r in out:
            r["variables"] = sorted((r["variables"] or "").split(","))
            r["quality_flags"] = fmap.get((r["dataset"], r["product_id"]), {})
        return out

    def latest_retrievals(self) -> list[dict[str, Any]]:
        sql = """
        SELECT r.* FROM env_retrievals r JOIN (
            SELECT dataset, product_id, MAX(id) AS id FROM env_retrievals GROUP BY dataset, product_id
        ) m ON r.id = m.id ORDER BY r.dataset, r.product_id"""
        ok_sql = """SELECT dataset, product_id, MAX(finished_utc) FROM env_retrievals WHERE ok = 1
                    GROUP BY dataset, product_id"""
        with self._lock:
            rows = [dict(r) for r in self._conn.execute(sql).fetchall()]
            ok = {(a, b): c for a, b, c in self._conn.execute(ok_sql).fetchall()}
        for r in rows:
            r["last_success_utc"] = ok.get((r["dataset"], r["product_id"]))
            r["ok"] = bool(r["ok"])
            r["request"] = json.loads(r["request"])
        return rows

    def last_success(self, dataset: str, product_id: str, request_key: str | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT finished_utc, request FROM env_retrievals WHERE dataset=? AND product_id=? AND ok=1 "
                "ORDER BY id DESC LIMIT 50", (dataset, product_id)).fetchall()
        for finished, req in row:
            if request_key is None or json.loads(req).get("key") == request_key:
                return finished
        return None

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["quality_detail"] = json.loads(d["quality_detail"])
        d["source_meta"] = json.loads(d["source_meta"])
        d["quality_ok"] = bool(d["quality_ok"])
        d["missing"] = bool(d["missing"])
        return d
