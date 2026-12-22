"""ForgeScenario wrapping existing MissionConfig without schema duplication."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from ..application.adapters import mission_config_to_scenario
from ..contracts import Coordinate, GRID_SIZE, MissionConfig, MissionObjectives
from ..models import Scenario
from .config import DifficultyLevel, SCENARIO_VERSION, ScenarioFamily, StrictForgeModel


class WindShiftEvent(StrictForgeModel):
    """Scheduled wind change applied at a specific external tick during rollout."""

    at_tick: int = Field(..., ge=1, le=500)
    wind_speed: float = Field(..., ge=0.0, le=60.0)
    wind_dir_deg: float = Field(..., ge=0.0, lt=360.0)


class FirebreakSegment(StrictForgeModel):
    """Pre-existing firebreak cell with explicit structural resistance [0, 1]."""

    row: int = Field(..., ge=0, lt=GRID_SIZE)
    col: int = Field(..., ge=0, lt=GRID_SIZE)
    resistance: float = Field(0.85, gt=0.0, le=1.0)


class ResourceSpec(StrictForgeModel):
    """Explicit unit specification for Forge scenarios."""

    id: str = Field(..., min_length=1, max_length=24)
    kind: Literal["engine", "dozer", "crew", "aerial"]
    row: int = Field(..., ge=0, lt=GRID_SIZE)
    col: int = Field(..., ge=0, lt=GRID_SIZE)
    speed: int = Field(..., ge=1, le=10)
    capacity: float = Field(..., gt=0.0, le=1000.0)
    remaining: float | None = Field(None, ge=0.0, le=1000.0)
    refill_rate: float = Field(35.0, gt=0.0, le=500.0)

    @model_validator(mode="after")
    def validate_remaining(self) -> "ResourceSpec":
        if self.remaining is not None and self.remaining > self.capacity:
            raise ValueError(f"remaining ({self.remaining}) > capacity ({self.capacity})")
        return self


class MutationProvenance(StrictForgeModel):
    parent_scenario_id: str
    root_scenario_id: str
    mutation_seed: int
    mutation_version: str
    intensity: Literal["low", "medium", "high"]
    parameters_changed: dict[str, Any] = Field(default_factory=dict)


class TerrainSpec(StrictForgeModel):
    profile: Literal["rolling", "ridge", "steep_slope", "valley", "flat"] = "rolling"
    slope_bias_east: float = Field(0.0, ge=-0.45, le=0.45)
    slope_bias_south: float = Field(0.0, ge=-0.45, le=0.45)
    fuel_scale: float = Field(1.0, ge=0.2, le=1.6)
    fuel_type: Literal["mixed_forest", "grassland", "shrub_chaparral", "timber", "sparse"] = (
        "mixed_forest"
    )
    moisture_variance: float = Field(0.06, ge=0.0, le=0.25)


class ForgeScenario(StrictForgeModel):
    """Canonical versioned Forge scenario extending MissionConfig by composition."""

    scenario_version: str = SCENARIO_VERSION
    mission: MissionConfig
    family: ScenarioFamily = ScenarioFamily.BASELINE
    difficulty: DifficultyLevel = DifficultyLevel.MEDIUM
    terrain: TerrainSpec = Field(default_factory=TerrainSpec)
    initial_fire_radius: int = Field(0, ge=0, le=4)
    enable_spotting: bool = True
    wind_shifts: list[WindShiftEvent] = Field(default_factory=list, max_length=12)
    firebreaks: list[FirebreakSegment] = Field(default_factory=list, max_length=512)
    asset_priorities: dict[str, float] = Field(default_factory=dict)
    resources: list[ResourceSpec] = Field(default_factory=list, max_length=32)
    water_supply_limit: float = Field(10_000.0, gt=0.0, le=1_000_000.0)
    refill_locations: list[Coordinate] = Field(
        default_factory=lambda: [
            Coordinate(row=8, col=8),
            Coordinate(row=55, col=8),
            Coordinate(row=8, col=55),
            Coordinate(row=55, col=55),
            Coordinate(row=32, col=4),
        ],
        min_length=1,
        max_length=16,
    )
    base_location: Coordinate = Field(default_factory=lambda: Coordinate(row=32, col=4))
    uncertainty_level: float = Field(0.0, ge=0.0, le=1.0)
    mutation: MutationProvenance | None = None
    tags: list[str] = Field(default_factory=list, max_length=16)

    @field_validator("wind_shifts")
    @classmethod
    def check_sorted_shifts(cls, shifts: list[WindShiftEvent]) -> list[WindShiftEvent]:
        ticks = [s.at_tick for s in shifts]
        if len(ticks) != len(set(ticks)):
            raise ValueError("wind_shifts must not contain duplicate at_tick values")
        return sorted(shifts, key=lambda s: s.at_tick)

    @property
    def scenario_id(self) -> str:
        return self.mission.scenario_id

    @property
    def root_scenario_id(self) -> str:
        if self.mutation is not None:
            return self.mutation.root_scenario_id
        return self.mission.scenario_id

    @property
    def seed(self) -> int:
        return self.mission.seed

    def expanded_ignitions(self) -> list[Coordinate]:
        """Expand initial ignition centers by initial_fire_radius inside grid bounds."""
        pts: set[tuple[int, int]] = set()
        r_rad = self.initial_fire_radius
        for c in self.mission.ignitions:
            for dr in range(-r_rad, r_rad + 1):
                for dc in range(-r_rad, r_rad + 1):
                    if abs(dr) + abs(dc) <= r_rad:
                        rr, cc = c.row + dr, c.col + dc
                        if 0 <= rr < GRID_SIZE and 0 <= cc < GRID_SIZE:
                            pts.add((rr, cc))
        return [Coordinate(row=r, col=c) for r, c in sorted(pts)]

    def to_kernel_scenario(self) -> Scenario:
        """Convert to Dharshan's authoritative `fireline.models.Scenario`."""
        expanded = self.expanded_ignitions()
        sc = mission_config_to_scenario(self.mission)
        sc.ignitions = tuple(c.as_tuple() for c in expanded)
        sc.enable_spotting = bool(self.enable_spotting)
        sc.initial_firebreaks = tuple((fb.row, fb.col) for fb in self.firebreaks)
        sc.refill_locations = tuple(c.as_tuple() for c in self.refill_locations)
        sc.base_location = self.base_location.as_tuple()
        sc.smooth_terrain = self.terrain.profile != "flat"
        sc.validate()
        return sc

    def content_hash(self) -> str:
        """Deterministic SHA-256 fingerprint excluding mutable timestamps."""
        raw = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(raw).hexdigest()

    def short_hash(self) -> str:
        return self.content_hash()[:16]

    def summary(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "root_scenario_id": self.root_scenario_id,
            "family": self.family.value,
            "difficulty": self.difficulty.value,
            "seed": self.seed,
            "steps": self.mission.steps,
            "wind_speed": self.mission.wind_speed,
            "wind_dir_deg": self.mission.wind_dir_deg,
            "moisture": self.mission.moisture,
            "ignitions": len(self.mission.ignitions),
            "assets": len(self.mission.assets),
            "firebreaks": len(self.firebreaks),
            "resources": len(self.resources),
            "wind_shifts": len(self.wind_shifts),
            "hash": self.short_hash(),
        }


def default_resources_from_fleet() -> list[ResourceSpec]:
    """Mirror Dharshan's default fleet as explicit ResourceSpec records."""
    return [
        ResourceSpec(id="E1", kind="engine", row=8, col=8, speed=2, capacity=100.0, refill_rate=40.0),
        ResourceSpec(id="E2", kind="engine", row=55, col=8, speed=2, capacity=100.0, refill_rate=40.0),
        ResourceSpec(id="D1", kind="dozer", row=8, col=55, speed=1, capacity=140.0, refill_rate=45.0),
        ResourceSpec(id="C1", kind="crew", row=55, col=55, speed=1, capacity=70.0, refill_rate=30.0),
        ResourceSpec(id="A1", kind="aerial", row=32, col=4, speed=4, capacity=160.0, refill_rate=60.0),
    ]
