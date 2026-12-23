"""Shared contracts owned/coordinated by Kishanth (AI, Adaption, Data, Evaluation).

These Pydantic v2 models define validated, bounded, JSON-serializable boundaries
between the simulation kernel, decision services, Adaption AI reasoner, API, and UI.
Coordinate changes with Dharshan (simulation), Mithra (API), and Harsath (UI).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

GRID_SIZE = 64
CELL_SIZE_M = 100.0
CELL_AREA_HA = (CELL_SIZE_M * CELL_SIZE_M) / 10_000.0  # 1.0 ha
TICK_DURATION_MIN = 10.0
SCHEMA_VERSION = "1.0.0"


class StrategyMode(str, Enum):
    """Fixed tactical strategy enum accepted from Adaption AI or fallback."""

    ASSET_PROTECTION = "asset_protection"
    HEAD_FIRE = "head_fire"
    FLANK_CONTAINMENT = "flank_containment"
    RESOURCE_CONSERVATION = "resource_conservation"


class ActionTask(str, Enum):
    """Bounded set of executable firefighting unit tasks."""

    SUPPRESS = "suppress"
    FIREBREAK = "firebreak"
    HOLD_ASSET = "hold_asset"
    REFILL = "refill"
    TRANSIT = "transit"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


class Coordinate(StrictModel):
    row: int = Field(..., ge=0, lt=GRID_SIZE)
    col: int = Field(..., ge=0, lt=GRID_SIZE)

    def as_tuple(self) -> tuple[int, int]:
        return (self.row, self.col)


class SectorSummary(StrictModel):
    """Compact summary for one quadrant/sector of the 64x64 grid."""

    sector_id: str
    row_range: tuple[int, int]
    col_range: tuple[int, int]
    active_cells: int = Field(..., ge=0)
    burned_cells: int = Field(..., ge=0)
    mean_fuel: float = Field(..., ge=0.0, le=1.0)
    mean_moisture: float = Field(..., ge=0.0, le=1.0)
    max_intensity: float = Field(..., ge=0.0)
    risk_score: float = Field(..., ge=0.0)
    assets_in_sector: int = Field(..., ge=0)


class AssetStatus(StrictModel):
    asset_id: str
    row: int = Field(..., ge=0, lt=GRID_SIZE)
    col: int = Field(..., ge=0, lt=GRID_SIZE)
    priority: float = Field(1.0, ge=0.0, le=10.0)
    burned: bool
    distance_to_fire_cells: float = Field(..., ge=0.0)
    threat_score: float = Field(..., ge=0.0, le=1.0)


class UnitSnapshot(StrictModel):
    id: str
    kind: Literal["engine", "dozer", "crew", "aerial"]
    row: int = Field(..., ge=0, lt=GRID_SIZE)
    col: int = Field(..., ge=0, lt=GRID_SIZE)
    speed: int = Field(..., ge=1, le=10)
    capacity: float = Field(..., gt=0.0)
    remaining: float = Field(..., ge=0.0)
    cooldown: int = Field(..., ge=0)
    drops: int = Field(..., ge=0)
    available: bool


class MissionObjectives(StrictModel):
    """Bounded operational objectives used by both optimizer and mission compiler."""

    asset_protection_weight: float = Field(0.45, ge=0.0, le=1.0)
    area_containment_weight: float = Field(0.35, ge=0.0, le=1.0)
    resource_conservation_weight: float = Field(0.20, ge=0.0, le=1.0)
    priority_assets: list[str] = Field(default_factory=list, max_length=32)
    restricted_kinds: list[Literal["engine", "dozer", "crew", "aerial"]] = Field(
        default_factory=list
    )
    max_active_drops_per_tick: int = Field(5, ge=0, le=50)
    notes: str = Field("", max_length=500)

    @model_validator(mode="after")
    def validate_weights_nonzero(self) -> "MissionObjectives":
        total = (
            self.asset_protection_weight
            + self.area_containment_weight
            + self.resource_conservation_weight
        )
        if total <= 0.0:
            raise ValueError("At least one objective weight must be > 0")
        return self


class TacticalContext(StrictModel):
    """Compact observation sent to Adaption AI or deterministic reasoner.

    Intentionally excludes raw 64x64 arrays to keep hosted AI prompts compact,
    bounded, and auditable.
    """

    schema_version: str = SCHEMA_VERSION
    scenario_id: str
    state_version: int = Field(..., ge=0)
    tick: int = Field(..., ge=0)
    sim_time_min: float = Field(..., ge=0.0)
    wind_speed: float = Field(..., ge=0.0, le=60.0)
    wind_dir_deg: float = Field(..., ge=0.0, lt=360.0)
    mean_moisture: float = Field(..., ge=0.0, le=1.0)
    active_cells: int = Field(..., ge=0)
    burned_cells: int = Field(..., ge=0)
    burned_area_ha: float = Field(..., ge=0.0)
    perimeter_cells: int = Field(..., ge=0)
    firebreak_cells: int = Field(..., ge=0)
    spread_rate_cells_per_tick: float = Field(0.0, ge=0.0)
    fleet_remaining_ratio: float = Field(..., ge=0.0, le=1.0)
    assets: list[AssetStatus]
    sectors: list[SectorSummary]
    units: list[UnitSnapshot]
    objectives: MissionObjectives
    previous_directive_mode: StrategyMode | None = None
    previous_outcome_note: str = ""


class ObjectiveWeights(StrictModel):
    """Bounded objective weights emitted inside a TacticalDirective."""

    asset_protection: float = Field(..., ge=0.0, le=1.0)
    area_containment: float = Field(..., ge=0.0, le=1.0)
    resource_conservation: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_sum(self) -> "ObjectiveWeights":
        total = self.asset_protection + self.area_containment + self.resource_conservation
        if not (0.5 <= total <= 1.5):
            raise ValueError(
                f"Objective weights sum ({total:.3f}) must be within [0.5, 1.5]"
            )
        return self

    def normalized(self) -> tuple[float, float, float]:
        total = self.asset_protection + self.area_containment + self.resource_conservation
        return (
            self.asset_protection / total,
            self.area_containment / total,
            self.resource_conservation / total,
        )


class TacticalDirective(StrictModel):
    """Validated strategic directive produced by Adaption AI or fallback."""

    schema_version: str = SCHEMA_VERSION
    based_on_state_version: int = Field(..., ge=0)
    based_on_tick: int = Field(..., ge=0)
    strategy: StrategyMode
    weights: ObjectiveWeights
    priority_sectors: list[str] = Field(default_factory=list, max_length=16)
    priority_assets: list[str] = Field(default_factory=list, max_length=16)
    priority_cells: list[Coordinate] = Field(default_factory=list, max_length=12)
    planning_horizon_ticks: int = Field(4, ge=1, le=24)
    rationale: str = Field(..., min_length=1, max_length=600)
    source: Literal["adaption_hosted", "adaption_local", "deterministic_fallback"] = (
        "deterministic_fallback"
    )
    confidence: float = Field(0.5, ge=0.0, le=1.0)

    @field_validator("priority_sectors")
    @classmethod
    def validate_sector_ids(cls, values: list[str]) -> list[str]:
        valid = {f"S{r}{c}" for r in range(4) for c in range(4)}
        for v in values:
            if v not in valid:
                raise ValueError(f"Unknown sector id '{v}'; expected one of S00..S33")
        return values


class ActionAssignment(StrictModel):
    unit_id: str = Field(..., min_length=1, max_length=32)
    task: ActionTask
    target: Coordinate
    estimated_travel_ticks: int = Field(..., ge=0, le=200)
    resource_cost: float = Field(..., ge=0.0, le=500.0)
    priority_score: float = Field(..., ge=0.0)
    rationale: str = Field(..., max_length=240)


class ActionPlan(StrictModel):
    """Validated executable action plan emitted by the local tactical optimizer."""

    schema_version: str = SCHEMA_VERSION
    based_on_state_version: int = Field(..., ge=0)
    based_on_tick: int = Field(..., ge=0)
    valid_until_tick: int = Field(..., ge=0)
    directive_strategy: StrategyMode
    directive_source: str
    assignments: list[ActionAssignment] = Field(default_factory=list)
    rejected_candidates: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_horizon(self) -> "ActionPlan":
        if self.valid_until_tick < self.based_on_tick:
            raise ValueError("valid_until_tick must be >= based_on_tick")
        return self


class MissionConfig(StrictModel):
    """Validated mission configuration unifying Scenario params & objectives."""

    schema_version: str = SCHEMA_VERSION
    scenario_id: str = Field("default_ooty_64x64", min_length=1, max_length=64)
    grid_size: int = Field(GRID_SIZE, ge=GRID_SIZE, le=GRID_SIZE)
    cell_size_m: float = Field(CELL_SIZE_M, gt=0.0)
    tick_duration_min: float = Field(TICK_DURATION_MIN, gt=0.0)
    seed: int = Field(7, ge=0, le=2**31 - 1)
    steps: int = Field(48, ge=1, le=500)
    substeps: int = Field(4, ge=1, le=16)
    wind_speed: float = Field(5.0, ge=0.0, le=60.0)
    wind_dir_deg: float = Field(90.0, ge=0.0, lt=360.0)
    moisture: float = Field(0.25, ge=0.05, le=0.8)
    ignitions: list[Coordinate] = Field(
        default_factory=lambda: [Coordinate(row=32, col=20)], min_length=1, max_length=16
    )
    assets: list[Coordinate] = Field(
        default_factory=lambda: [
            Coordinate(row=32, col=52),
            Coordinate(row=12, col=48),
            Coordinate(row=50, col=48),
        ],
        min_length=1,
        max_length=32,
    )
    asset_ids: list[str] = Field(
        default_factory=lambda: ["A_HUB", "A_NORTH", "A_SOUTH"]
    )
    objectives: MissionObjectives = Field(default_factory=MissionObjectives)
    provenance: str = "synthetic_benchmark"
    physics_version: str = "ca_ref_v1"
    policy_version: str = "kishanth_v1"
    elevation: list[list[float]] | None = Field(None, min_length=2, max_length=64)
    fuel: list[list[float]] | None = Field(None, min_length=2, max_length=64)

    @model_validator(mode="after")
    def validate_fuel(self) -> "MissionConfig":
        if self.fuel is not None:
            n = len(self.fuel)
            if any(len(row) != n or not all(0.0 <= v <= 1.0 for v in row) for row in self.fuel):
                raise ValueError("fuel must be a square grid of values between 0 and 1")
        return self

    @model_validator(mode="after")
    def validate_elevation(self) -> "MissionConfig":
        if self.elevation is not None:
            n = len(self.elevation)
            if any(len(row) != n or not all(-500.0 <= v <= 9000.0 for v in row) for row in self.elevation):
                raise ValueError("elevation must be a square grid of metres between -500 and 9000")
        return self

    @model_validator(mode="after")
    def validate_asset_ids(self) -> "MissionConfig":
        if len(self.asset_ids) != len(self.assets):
            raise ValueError("asset_ids length must match assets length")
        return self


class MissionDelta(StrictModel):
    """Bounded configuration delta proposed by Adaption or mission brief parser.

    Never allows arbitrary code execution, grid resize, or direct state mutation.
    """

    wind_speed: float | None = Field(None, ge=0.0, le=60.0)
    wind_dir_deg: float | None = Field(None, ge=0.0, lt=360.0)
    moisture: float | None = Field(None, ge=0.05, le=0.8)
    add_assets: list[Coordinate] = Field(default_factory=list, max_length=8)
    add_asset_ids: list[str] = Field(default_factory=list, max_length=8)
    add_ignitions: list[Coordinate] = Field(default_factory=list, max_length=4)
    objectives: MissionObjectives | None = None
    rationale: str = Field(..., min_length=1, max_length=600)
    source: Literal["adaption_hosted", "deterministic_parser"] = "deterministic_parser"

    @model_validator(mode="after")
    def validate_added_assets(self) -> "MissionDelta":
        if len(self.add_assets) != len(self.add_asset_ids):
            raise ValueError("add_asset_ids length must match add_assets length")
        return self


class AdaptionTraceRecord(StrictModel):
    """Auditable trace of a single Adaption AI / fallback decision."""

    tick: int
    state_version: int
    mode: Literal["hosted_adaption", "offline_fallback"]
    accepted: bool
    fallback_used: bool
    latency_ms: float = Field(..., ge=0.0)
    context_summary: dict[str, Any]
    raw_response_sanitized: str = ""
    validation_errors: list[str] = Field(default_factory=list)
    directive_strategy: StrategyMode | None = None
    directive_source: str = ""
    plan_assignment_count: int = 0
    outcome_note: str = ""
