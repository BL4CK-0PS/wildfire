from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .contracts import MissionConfig, MissionDelta


PolicyLiteral = Literal[
    "risk_aware",
    "greedy",
    "freeburn",
    "deterministic_optimized",
    "adaption_guided",
]


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunCreateRequest(APIModel):
    scenario: MissionConfig = Field(default_factory=MissionConfig)
    policy: PolicyLiteral = "risk_aware"


class RunCreateResponse(APIModel):
    run_id: str
    status: Literal["queued", "running"]
    message: str


class RunStatusResponse(APIModel):
    run_id: str
    status: Literal[
        "queued", "running", "paused",
        "completed", "failed", "cancelled"
    ]
    current_tick: int = Field(ge=0)
    total_ticks: int = Field(ge=0)
    progress: float = Field(ge=0.0, le=100.0)
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None


class RunResultResponse(APIModel):
    run_id: str
    policy: str
    seed: int
    tick: int
    burned_cells: int
    burned_area_ha: float
    active_cells: int
    extinguished_cells: int
    asset_survival: float
    containment_ratio: float
    resource_drops: int
    firebreak_cells: int = 0
    firebreaks_built: int = 0
    breach_count: int = 0
    spot_ignitions: int = 0
    rejected_actions: int = 0
    fallback_count: int = 0
    config_hash: str | None = None
    sim_minutes: float | None = None
    state_version: int | None = None
    adaption_metrics: dict[str, Any] | None = None


class RunSummaryResponse(APIModel):
    run_id: str
    scenario_id: str
    config_hash: str
    policy: str
    status: str
    current_tick: int = Field(ge=0)
    total_ticks: int = Field(ge=0)
    progress: float = Field(ge=0.0, le=100.0)
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    scenario: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None


class RunListResponse(APIModel):
    count: int
    runs: list[RunSummaryResponse]


class RunControlResponse(APIModel):
    run_id: str
    status: str
    message: str


class BenchmarkRequest(APIModel):
    seed: int = 7
    steps: int = Field(default=48, ge=1, le=500)


class MissionBriefRequest(APIModel):
    brief_text: str = Field(..., min_length=1, max_length=2000)
    base_config: MissionConfig = Field(default_factory=MissionConfig)


class MissionBriefResponse(APIModel):
    updated_config: MissionConfig
    delta: MissionDelta
    fallback_notes: list[str] = Field(default_factory=list)
