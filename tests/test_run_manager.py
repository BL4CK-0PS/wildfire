"""Unit tests for RunManager concurrency, lifecycle, adapters, and orchestration."""

from __future__ import annotations

import threading
import time

import pytest

from fireline.application import (
    RunManager,
    SimulationOrchestrator,
    action_task_to_task_type,
    contract_plan_to_model_plan,
    mission_config_to_scenario,
)
from fireline.contracts import (
    ActionAssignment,
    ActionPlan as ContractActionPlan,
    ActionTask,
    Coordinate,
    MissionConfig,
    StrategyMode,
)
from fireline.kernel import SimulationKernel
from fireline.models import Scenario, TaskType
from fireline.persistence import RunStore


class _SlowKernel(SimulationKernel):
    """Test double adding a tiny delay per step for deterministic pause/cancel tests."""

    def __init__(self, scenario: Scenario, delay_s: float = 0.03) -> None:
        super().__init__(scenario)
        self.delay_s = delay_s
        self.entered_step = threading.Event()

    def step(self, action_plan=None, *, policy: str = "risk_aware"):
        self.entered_step.set()
        time.sleep(self.delay_s)
        return super().step(action_plan=action_plan, policy=policy)


class _FailingKernel(SimulationKernel):
    def step(self, action_plan=None, *, policy: str = "risk_aware"):
        raise RuntimeError("Simulated physics failure")


def test_adapters_task_and_plan_translation() -> None:
    assert action_task_to_task_type(ActionTask.HOLD_ASSET) == TaskType.HOLD.value
    assert action_task_to_task_type(ActionTask.TRANSIT) == TaskType.MOVE.value
    assert action_task_to_task_type(ActionTask.SUPPRESS) == TaskType.SUPPRESS.value
    assert action_task_to_task_type(ActionTask.FIREBREAK) == TaskType.FIREBREAK.value
    assert action_task_to_task_type(ActionTask.REFILL) == TaskType.REFILL.value

    contract_plan = ContractActionPlan(
        based_on_state_version=0,
        based_on_tick=0,
        valid_until_tick=3,
        directive_strategy=StrategyMode.ASSET_PROTECTION,
        directive_source="deterministic_fallback",
        assignments=[
            ActionAssignment(
                unit_id="C1",
                task=ActionTask.HOLD_ASSET,
                target=Coordinate(row=32, col=52),
                estimated_travel_ticks=2,
                resource_cost=8.0,
                priority_score=0.9,
                rationale="defend hub",
            ),
            ActionAssignment(
                unit_id="E1",
                task=ActionTask.TRANSIT,
                target=Coordinate(row=20, col=20),
                estimated_travel_ticks=3,
                resource_cost=0.0,
                priority_score=0.5,
                rationale="reposition",
            ),
        ],
    )
    model_plan = contract_plan_to_model_plan(contract_plan)
    assert model_plan.based_on_state_version == 0
    assert model_plan.valid_until_tick == 3
    assert model_plan.assignments[0].task == "hold"
    assert model_plan.assignments[0].target == (32, 52)
    assert model_plan.assignments[1].task == "move"
    assert model_plan.assignments[1].target == (20, 20)


def test_run_manager_completes_and_tracks_progress() -> None:
    store = RunStore(":memory:")
    manager = RunManager(store=store)
    cfg = MissionConfig(seed=7, steps=3)
    kernel = SimulationKernel(mission_config_to_scenario(cfg))

    rec = manager.start(kernel, policy="risk_aware", total_ticks=3, config=cfg)
    assert manager.wait_for_run(rec.run_id, timeout=10.0)

    status = manager.get_status(rec.run_id)
    assert status["status"] == "completed"
    assert status["current_tick"] == 3
    assert status["total_ticks"] == 3
    assert status["progress"] == 100.0
    assert status["error"] is None

    result = manager.get_result(rec.run_id)
    assert result is not None
    assert result["tick"] == 3
    assert result["burned_cells"] >= 1
    assert result["burned_area_ha"] == float(result["burned_cells"])

    # Returned copy must not mutate internal state.
    result["burned_cells"] = -999
    assert manager.get_result(rec.run_id)["burned_cells"] != -999  # type: ignore[index]

    metrics = manager.get_tick_metrics(rec.run_id)
    assert len(metrics) == 3
    assert [m["tick"] for m in metrics] == [1, 2, 3]
    store.close()


def test_run_manager_pause_resume_and_cancel() -> None:
    manager = RunManager()
    kernel = _SlowKernel(Scenario(seed=7, steps=12), delay_s=0.04)
    rec = manager.start(kernel, policy="freeburn", total_ticks=12)
    assert kernel.entered_step.wait(timeout=3.0)

    paused = manager.pause(rec.run_id)
    assert paused.status == "paused"

    # Pausing twice must fail with ValueError.
    with pytest.raises(ValueError):
        manager.pause(rec.run_id)

    resumed = manager.resume(rec.run_id)
    assert resumed.status == "running"

    # Resuming a running run must fail.
    with pytest.raises(ValueError):
        manager.resume(rec.run_id)

    # Pause again and cancel while paused.
    manager.pause(rec.run_id)
    cancelled = manager.cancel(rec.run_id)
    assert cancelled.status == "cancelled"
    assert manager.wait_for_run(rec.run_id, timeout=5.0)
    assert manager.get_status(rec.run_id)["status"] == "cancelled"

    # Cancelling an already finished/cancelled run must fail.
    with pytest.raises(ValueError):
        manager.cancel(rec.run_id)


def test_run_manager_unknown_id_and_failure() -> None:
    manager = RunManager()
    with pytest.raises(KeyError):
        manager.get_status("does-not-exist")

    kernel = _FailingKernel(Scenario(seed=7, steps=2))
    rec = manager.start(kernel, policy="risk_aware", total_ticks=2)
    assert manager.wait_for_run(rec.run_id, timeout=5.0)

    status = manager.get_status(rec.run_id)
    assert status["status"] == "failed"
    assert "Simulated physics failure" in (status["error"] or "")
    assert manager.get_result(rec.run_id) is None


def test_run_manager_concurrent_independent_runs() -> None:
    store = RunStore(":memory:")
    manager = RunManager(store=store)
    ids = []
    for seed in (3, 7, 11):
        cfg = MissionConfig(seed=seed, steps=4)
        k = SimulationKernel(mission_config_to_scenario(cfg))
        rec = manager.start(k, policy="risk_aware", total_ticks=4, config=cfg)
        ids.append(rec.run_id)

    assert len(set(ids)) == 3
    for rid in ids:
        assert manager.wait_for_run(rid, timeout=10.0)
        assert manager.get_status(rid)["status"] == "completed"
        assert manager.get_status(rid)["current_tick"] == 4

    assert len(manager.list_runs()) == 3
    store.close()


def test_orchestrator_adaption_guided_offline_executes_via_kernel() -> None:
    cfg = MissionConfig(seed=7, steps=4)
    orch = SimulationOrchestrator(config=cfg, policy="adaption_guided", offline_mode=True)
    for _ in range(4):
        step_res = orch.step()
        assert step_res.tick >= 1

    summary = orch.build_result_summary()
    assert summary["policy"] == "adaption_guided"
    assert summary["tick"] == 4
    assert summary["burned_cells"] >= 1
    assert len(orch.get_trace_records()) >= 1
