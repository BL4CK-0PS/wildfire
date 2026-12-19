"""Thread-safe background RunManager for wildfire simulation executions.

Guarantees:
- Each run owns an independent SimulationKernel instance (never shared across workers).
- Simulation ticks execute atomically with respect to pause/resume/cancel controls.
- Cancellation wakes paused workers promptly and prevents queued runs from starting.
- Status/result reads always return thread-safe snapshots/copies.
- Optional SQLite RunStore persists run lifecycle metadata and per-tick metrics.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from threading import Event, Lock, Thread
from typing import Any
from uuid import uuid4

from ..contracts import MissionConfig
from ..kernel import SimulationKernel
from ..persistence.store import RunStore
from .adapters import mission_config_hash, snapshot_to_dict
from .orchestrator import SUPPORTED_POLICIES, SimulationOrchestrator

logger = logging.getLogger(__name__)


@dataclass
class RunRecord:
    run_id: str
    kernel: SimulationKernel
    policy: str
    total_ticks: int

    scenario_id: str = "default_ooty_64x64"
    config_hash: str = ""
    scenario_config: dict[str, Any] = field(default_factory=dict)
    orchestrator: SimulationOrchestrator | None = None

    status: str = "queued"
    current_tick: int = 0
    initial_tick: int = 0

    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: datetime | None = None
    finished_at: datetime | None = None

    result: dict[str, Any] | None = None
    error: str | None = None

    pause_event: Event = field(default_factory=Event)
    cancel_event: Event = field(default_factory=Event)
    done_event: Event = field(default_factory=Event)
    lock: Lock = field(default_factory=Lock)

    worker: Thread | None = None

    def __post_init__(self) -> None:
        self.pause_event.set()
        if not self.config_hash:
            self.config_hash = self.kernel.config_hash
        if self.initial_tick == 0 and self.kernel.tick > 0:
            self.initial_tick = self.kernel.tick
            self.current_tick = self.kernel.tick


def _compute_progress(current_tick: int, initial_tick: int, total_ticks: int) -> float:
    if total_ticks <= 0:
        return 100.0
    completed = max(0, current_tick - initial_tick)
    return round(min(100.0, (completed / total_ticks) * 100.0), 2)


class RunManager:
    """Manages lifecycle, concurrency, control signals, and persistence of simulation runs."""

    def __init__(self, store: RunStore | None = None) -> None:
        self._runs: dict[str, RunRecord] = {}
        self._lock = Lock()
        self._store = store

    @property
    def store(self) -> RunStore | None:
        return self._store

    def start(
        self,
        kernel: SimulationKernel,
        policy: str = "risk_aware",
        total_ticks: int | None = None,
        *,
        config: MissionConfig | None = None,
        orchestrator: SimulationOrchestrator | None = None,
        offline_mode: bool = True,
    ) -> RunRecord:
        """Create and start a new background simulation run."""
        resolved_ticks = int(kernel.scenario.steps if total_ticks is None else total_ticks)
        if resolved_ticks < 1:
            raise ValueError("total_ticks must be at least 1")

        if policy not in SUPPORTED_POLICIES:
            raise ValueError(
                f"Unsupported simulation policy {policy!r}; expected one of {sorted(SUPPORTED_POLICIES)}"
            )

        if orchestrator is None:
            orchestrator = SimulationOrchestrator(
                config=config,
                policy=policy,
                kernel=kernel,
                offline_mode=offline_mode,
            )

        scenario_cfg = (
            config.model_dump(mode="json")
            if config is not None
            else {
                "scenario_id": kernel.scenario.scenario_id,
                "seed": kernel.scenario.seed,
                "steps": resolved_ticks,
                "wind_speed": kernel.scenario.wind_speed,
                "wind_dir_deg": kernel.scenario.wind_dir_deg,
                "moisture": kernel.scenario.moisture,
                "substeps": kernel.scenario.substeps,
                "ignitions": [list(c) for c in kernel.scenario.ignitions],
                "assets": [list(c) for c in kernel.scenario.assets],
            }
        )
        cfg_hash = mission_config_hash(config) if config is not None else kernel.config_hash
        scenario_id = config.scenario_id if config is not None else kernel.scenario.scenario_id

        run = RunRecord(
            run_id=str(uuid4()),
            kernel=kernel,
            policy=policy,
            total_ticks=resolved_ticks,
            scenario_id=scenario_id,
            config_hash=cfg_hash,
            scenario_config=scenario_cfg,
            orchestrator=orchestrator,
            initial_tick=kernel.tick,
            current_tick=kernel.tick,
        )

        self._persist_safe(
            "save_run",
            run_id=run.run_id,
            scenario_id=run.scenario_id,
            config_hash=run.config_hash,
            scenario_config=run.scenario_config,
            policy=run.policy,
            status=run.status,
            current_tick=run.current_tick,
            total_ticks=run.total_ticks,
            progress=0.0,
            created_at=run.created_at,
        )

        worker = Thread(
            target=self._execute,
            args=(run,),
            name=f"fireline-run-{run.run_id[:8]}",
            daemon=True,
        )
        run.worker = worker

        with self._lock:
            self._runs[run.run_id] = run

        worker.start()
        return run

    def _persist_safe(self, method: str, *args: Any, **kwargs: Any) -> None:
        if self._store is None:
            return
        try:
            getattr(self._store, method)(*args, **kwargs)
        except Exception as exc:
            logger.warning("Persistence call %s failed: %s", method, exc)

    def _execute(self, run: RunRecord) -> None:
        target_tick = run.initial_tick + run.total_ticks

        try:
            with run.lock:
                # Honor cancellation requested while queued before transitioning to running.
                if run.cancel_event.is_set():
                    run.status = "cancelled"
                    run.finished_at = datetime.now(timezone.utc)
                    cancelled_early = True
                    finished_at = run.finished_at
                else:
                    run.status = "running"
                    run.started_at = datetime.now(timezone.utc)
                    cancelled_early = False
                    started_at = run.started_at

            if cancelled_early:
                self._persist_safe(
                    "update_status",
                    run.run_id,
                    "cancelled",
                    finished_at=finished_at,
                )
                return

            self._persist_safe(
                "update_status",
                run.run_id,
                "running",
                started_at=started_at,
            )

            while True:
                with run.lock:
                    if run.current_tick >= target_tick or run.cancel_event.is_set():
                        break

                run.pause_event.wait()

                with run.lock:
                    if run.cancel_event.is_set():
                        break

                # Advance one atomic external tick via orchestrator (or direct kernel fallback).
                if run.orchestrator is not None:
                    step_result = run.orchestrator.step()
                else:
                    step_result = run.kernel.step(policy=run.policy)

                metric_dict = asdict(step_result.metrics)
                with run.lock:
                    run.current_tick = step_result.tick
                    progress = _compute_progress(run.current_tick, run.initial_tick, run.total_ticks)

                self._persist_safe("save_tick_metric", run.run_id, metric_dict)
                self._persist_safe(
                    "update_progress",
                    run.run_id,
                    current_tick=step_result.tick,
                    progress=progress,
                )

            with run.lock:
                final_cancelled = run.cancel_event.is_set()
                final_status = "cancelled" if final_cancelled else "completed"
                run.status = final_status
                run.finished_at = datetime.now(timezone.utc)
                final_tick = run.current_tick
                final_progress = _compute_progress(final_tick, run.initial_tick, run.total_ticks)

                if not final_cancelled:
                    if run.orchestrator is not None:
                        result_payload = run.orchestrator.build_result_summary()
                    else:
                        result_payload = dict(metric_dict)  # type: ignore[possibly-undefined]
                        result_payload.setdefault("policy", run.policy)
                        result_payload.setdefault("seed", int(run.kernel.scenario.seed))
                    run.result = result_payload
                else:
                    result_payload = None

                finished_at = run.finished_at

            self._persist_safe(
                "save_result",
                run.run_id,
                status=final_status,
                current_tick=final_tick,
                progress=final_progress,
                finished_at=finished_at,
                result=result_payload,
                error=None,
            )

        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.exception("Simulation run %s failed", run.run_id)
            with run.lock:
                run.status = "failed"
                run.error = err_msg
                run.finished_at = datetime.now(timezone.utc)
                final_tick = run.current_tick
                final_progress = _compute_progress(final_tick, run.initial_tick, run.total_ticks)
                finished_at = run.finished_at

            self._persist_safe(
                "save_result",
                run.run_id,
                status="failed",
                current_tick=final_tick,
                progress=final_progress,
                finished_at=finished_at,
                result=None,
                error=err_msg,
            )
        finally:
            run.done_event.set()

    def get_run(self, run_id: str) -> RunRecord:
        with self._lock:
            run = self._runs.get(run_id)
        if run is None:
            raise KeyError(f"Run not found: {run_id}")
        return run

    def pause(self, run_id: str) -> RunRecord:
        run = self.get_run(run_id)
        with run.lock:
            if run.status != "running":
                raise ValueError(f"Only running simulations can be paused (current status: {run.status})")
            run.pause_event.clear()
            run.status = "paused"
            status = run.status
        self._persist_safe("update_status", run.run_id, status)
        return run

    def resume(self, run_id: str) -> RunRecord:
        run = self.get_run(run_id)
        with run.lock:
            if run.status != "paused":
                raise ValueError(f"Only paused simulations can be resumed (current status: {run.status})")
            run.status = "running"
            run.pause_event.set()
            status = run.status
        self._persist_safe("update_status", run.run_id, status)
        return run

    def cancel(self, run_id: str) -> RunRecord:
        run = self.get_run(run_id)
        with run.lock:
            if run.status not in {"queued", "running", "paused"}:
                raise ValueError(f"Simulation cannot be cancelled (current status: {run.status})")
            run.cancel_event.set()
            run.pause_event.set()
            run.status = "cancelled"
            status = run.status
        self._persist_safe("update_status", run.run_id, status)
        return run

    def wait_for_run(self, run_id: str, timeout: float | None = 10.0) -> bool:
        """Wait for a run's worker thread to finish. Returns True if completed in time."""
        run = self.get_run(run_id)
        return run.done_event.wait(timeout=timeout)

    def get_status(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            run = self._runs.get(run_id)
        if run is not None:
            with run.lock:
                completed_ticks = max(0, run.current_tick - run.initial_tick)
                return {
                    "run_id": run.run_id,
                    "status": run.status,
                    "current_tick": completed_ticks,
                    "total_ticks": run.total_ticks,
                    "progress": _compute_progress(run.current_tick, run.initial_tick, run.total_ticks),
                    "created_at": run.created_at,
                    "started_at": run.started_at,
                    "finished_at": run.finished_at,
                    "error": run.error,
                }

        if self._store is not None:
            stored = self._store.get_run(run_id)
            if stored is not None:
                return {
                    "run_id": stored["run_id"],
                    "status": stored["status"],
                    "current_tick": stored["current_tick"],
                    "total_ticks": stored["total_ticks"],
                    "progress": stored["progress"],
                    "created_at": stored["created_at"],
                    "started_at": stored["started_at"],
                    "finished_at": stored["finished_at"],
                    "error": stored["error"],
                }

        raise KeyError(f"Run not found: {run_id}")

    def get_run_summary(self, run_id: str) -> dict[str, Any]:
        """Return full run metadata including status, policy, config hash, and result."""
        with self._lock:
            run = self._runs.get(run_id)
        if run is not None:
            with run.lock:
                completed_ticks = max(0, run.current_tick - run.initial_tick)
                return {
                    "run_id": run.run_id,
                    "scenario_id": run.scenario_id,
                    "config_hash": run.config_hash,
                    "scenario": dict(run.scenario_config),
                    "policy": run.policy,
                    "status": run.status,
                    "current_tick": completed_ticks,
                    "total_ticks": run.total_ticks,
                    "progress": _compute_progress(run.current_tick, run.initial_tick, run.total_ticks),
                    "created_at": run.created_at.isoformat(),
                    "started_at": run.started_at.isoformat() if run.started_at else None,
                    "finished_at": run.finished_at.isoformat() if run.finished_at else None,
                    "result": dict(run.result) if run.result is not None else None,
                    "error": run.error,
                }

        if self._store is not None:
            stored = self._store.get_run(run_id)
            if stored is not None:
                return stored

        raise KeyError(f"Run not found: {run_id}")

    def get_result(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            run = self._runs.get(run_id)
        if run is not None:
            with run.lock:
                return dict(run.result) if run.result is not None else None

        if self._store is not None:
            stored = self._store.get_run(run_id)
            if stored is not None:
                res = stored.get("result")
                return dict(res) if res is not None else None

        raise KeyError(f"Run not found: {run_id}")

    def get_snapshot(self, run_id: str, *, include_grids: bool = False) -> dict[str, Any]:
        """Return an immutable serialized snapshot of an in-memory run's current state."""
        run = self.get_run(run_id)
        snap = run.kernel.snapshot()
        return snapshot_to_dict(snap, include_grids=include_grids)

    def get_tick_metrics(self, run_id: str) -> list[dict[str, Any]]:
        """Return per-tick metric history from persistence or kernel history."""
        if self._store is not None:
            rows = self._store.get_tick_metrics(run_id)
            if rows:
                return rows
        run = self.get_run(run_id)
        return [asdict(m) for m in run.kernel.history]

    def list_runs(self, *, limit: int = 100, status: str | None = None) -> list[dict[str, Any]]:
        """List runs combining active in-memory runs and persisted historical runs."""
        combined: dict[str, dict[str, Any]] = {}
        if self._store is not None:
            for row in self._store.list_runs(limit=limit, status=status):
                combined[row["run_id"]] = row

        with self._lock:
            active_ids = list(self._runs.keys())
        for rid in active_ids:
            try:
                summary = self.get_run_summary(rid)
                if status is None or summary["status"] == status:
                    combined[rid] = summary
            except KeyError:
                continue

        ordered = sorted(
            combined.values(),
            key=lambda r: str(r.get("created_at", "")),
            reverse=True,
        )
        return ordered[: max(1, min(int(limit), 500))]
