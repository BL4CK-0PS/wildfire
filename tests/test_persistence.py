"""Unit tests for SQLite RunStore persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fireline.persistence import RunStore


def test_store_crud_and_history(tmp_path: Path) -> None:
    db_path = tmp_path / "runs.db"
    store = RunStore(db_path)

    now = datetime.now(timezone.utc)
    store.save_run(
        run_id="run-1",
        scenario_id="sc-1",
        config_hash="abc123",
        scenario_config={"seed": 7, "steps": 4},
        policy="risk_aware",
        status="queued",
        current_tick=0,
        total_ticks=4,
        progress=0.0,
        created_at=now,
    )

    assert store.update_status("run-1", "running", started_at=now)
    assert store.update_progress("run-1", current_tick=2, progress=50.0)
    store.save_tick_metric(
        "run-1",
        {
            "tick": 2,
            "sim_minutes": 20.0,
            "state_version": 2,
            "burned_cells": 5,
            "burned_area_ha": 5.0,
            "active_cells": 4,
            "extinguished_cells": 0,
            "asset_survival": 1.0,
            "containment_ratio": 0.55,
            "resource_drops": 1,
            "firebreaks_built": 0,
            "breach_count": 0,
            "spot_ignitions": 0,
            "rejected_actions": 0,
        },
    )
    assert store.save_result(
        "run-1",
        status="completed",
        current_tick=4,
        progress=100.0,
        finished_at=now,
        result={"burned_cells": 9, "burned_area_ha": 9.0},
    )
    store.close()

    # Re-open from disk to verify durable persistence.
    reopened = RunStore(db_path)
    rec = reopened.get_run("run-1")
    assert rec is not None
    assert rec["status"] == "completed"
    assert rec["config_hash"] == "abc123"
    assert rec["progress"] == 100.0
    assert rec["result"]["burned_cells"] == 9
    assert len(reopened.list_runs()) == 1
    assert len(reopened.list_runs(status="completed")) == 1
    assert len(reopened.list_runs(status="failed")) == 0

    metrics = reopened.get_tick_metrics("run-1")
    assert len(metrics) == 1
    assert metrics[0]["tick"] == 2

    assert reopened.get_run("missing") is None
    assert reopened.update_status("missing", "failed") is False
    reopened.close()
