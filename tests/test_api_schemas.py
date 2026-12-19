"""Unit tests for Mithra's API Pydantic schemas and MissionConfig validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fireline.api_schemas import (
    BenchmarkRequest,
    MissionBriefRequest,
    RunCreateRequest,
    RunStatusResponse,
)
from fireline.contracts import Coordinate, MissionConfig


def test_run_create_request_defaults() -> None:
    req = RunCreateRequest()
    assert req.policy == "risk_aware"
    assert req.scenario.grid_size == 64
    assert req.scenario.steps == 48
    assert req.scenario.seed == 7


@pytest.mark.parametrize(
    "policy",
    ["risk_aware", "greedy", "freeburn", "deterministic_optimized", "adaption_guided"],
)
def test_run_create_request_valid_policies(policy: str) -> None:
    req = RunCreateRequest(policy=policy)  # type: ignore[arg-type]
    assert req.policy == policy


def test_run_create_request_invalid_policy() -> None:
    with pytest.raises(ValidationError):
        RunCreateRequest(policy="unsupported_policy")  # type: ignore[arg-type]


def test_run_create_request_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        RunCreateRequest(unexpected_field="boom")  # type: ignore[call-arg]


def test_benchmark_request_tick_bounds() -> None:
    assert BenchmarkRequest().steps == 48
    with pytest.raises(ValidationError):
        BenchmarkRequest(steps=0)
    with pytest.raises(ValidationError):
        BenchmarkRequest(steps=501)


def test_mission_config_validation() -> None:
    cfg = MissionConfig(seed=42, steps=10, ignitions=[Coordinate(row=10, col=10)])
    assert cfg.seed == 42
    assert cfg.steps == 10

    with pytest.raises(ValidationError):
        MissionConfig(steps=0)

    with pytest.raises(ValidationError):
        MissionConfig(ignitions=[Coordinate(row=64, col=0)])

    with pytest.raises(ValidationError):
        MissionConfig(asset_ids=["ONLY_ONE"])


def test_mission_brief_request_validation() -> None:
    req = MissionBriefRequest(brief_text="Increase wind speed to 8.0")
    assert req.base_config.grid_size == 64
    with pytest.raises(ValidationError):
        MissionBriefRequest(brief_text="")


def test_run_status_response_progress_bounds() -> None:
    with pytest.raises(ValidationError):
        RunStatusResponse(
            run_id="r1",
            status="running",
            current_tick=1,
            total_ticks=2,
            progress=150.0,
            created_at="2026-12-19T00:00:00+00:00",  # type: ignore[arg-type]
        )
