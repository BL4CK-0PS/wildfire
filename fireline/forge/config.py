"""Versioned configuration models, scenario families, and reward/split configs."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

FORGE_SCHEMA_VERSION = "0.1.0"
SCENARIO_VERSION = "0.1.0"
EXPERIENCE_SCHEMA_VERSION = "0.1.0"
DATASET_SCHEMA_VERSION = "0.1.0"
MUTATION_VERSION = "0.1.0"


class StrictForgeModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScenarioFamily(str, Enum):
    """15 structured wildfire scenario families supported by Forge v0.1."""

    BASELINE = "baseline_wildfire"
    WIND_DRIVEN = "wind_driven_wildfire"
    STEEP_TERRAIN = "steep_terrain_wildfire"
    DRY_FUEL = "dry_fuel_wildfire"
    FIREBREAK_DEFENSE = "firebreak_defense"
    RESIDENTIAL_ASSET = "residential_asset_protection"
    CRITICAL_INFRASTRUCTURE = "critical_infrastructure_protection"
    MULTI_FRONT = "multiple_simultaneous_fronts"
    LIMITED_RESOURCE = "limited_resource"
    SPOTTING_EMBERS = "spotting_and_secondary_ignition"
    WIND_SHIFT = "wind_shift"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    CONFLICTING_OBJECTIVES = "conflicting_tactical_objectives"
    CONTAINMENT_FAILURE = "fire_containment_failure"
    HIGH_UNCERTAINTY = "high_uncertainty"


class DifficultyLevel(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    EXTREME = "extreme"


class DatasetFormat(str, Enum):
    RAW_EXPERIENCE = "raw_experience"
    SUPERVISED_INSTRUCTION = "supervised_instruction"
    OBSERVATION_ACTION = "observation_action"
    PREFERENCE = "preference"
    EVALUATION = "evaluation"


class RewardConfig(StrictForgeModel):
    """Explicit, unit-aware multi-objective utility configuration.

    Hard constraints are tracked and enforced separately from soft utility terms:
    any safety/feasibility violation marks `hard_constraint_violated=True` and
    prevents the decision from being labeled as an optimal supervised target.
    """

    config_version: str = "reward_v0.1"
    # Soft utility weights (negative = penalty per unit)
    burned_area_penalty_per_ha: float = Field(-1.0, le=0.0)
    asset_loss_penalty_per_priority_unit: float = Field(-150.0, le=0.0)
    critical_exposure_penalty_per_threat_unit: float = Field(-12.0, le=0.0)
    containment_bonus: float = Field(80.0, ge=0.0)
    containment_time_penalty_per_tick: float = Field(-0.5, le=0.0)
    firebreak_breach_penalty: float = Field(-8.0, le=0.0)
    water_penalty_per_unit: float = Field(-0.08, le=0.0)
    resource_drop_penalty: float = Field(-0.6, le=0.0)
    travel_penalty_per_cell: float = Field(-0.02, le=0.0)
    objective_completion_bonus: float = Field(60.0, ge=0.0)
    # Hard safety/feasibility limits (separate from soft utility)
    max_rejected_actions_allowed: int = Field(3, ge=0)
    max_crew_hazard_intensity: float = Field(1.5, gt=0.0)
    require_positive_asset_survival: bool = False


class SplitConfig(StrictForgeModel):
    """Grouped leakage-safe dataset splitting configuration."""

    train_ratio: float = Field(0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(0.15, ge=0.0, lt=1.0)
    test_ratio: float = Field(0.15, gt=0.0, lt=1.0)
    split_seed: int = Field(42, ge=0)
    group_by: Literal["root_scenario", "scenario_family"] = "root_scenario"

    @model_validator(mode="after")
    def validate_ratios(self) -> "SplitConfig":
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        return self


class RolloutConfig(StrictForgeModel):
    planning_interval: int = Field(2, ge=1, le=20)
    outcome_horizon_ticks: int = Field(4, ge=1, le=48)
    early_stop_when_extinguished: bool = True
    checkpoint_interval: int = Field(0, ge=0, le=100)  # 0 = no full-grid checkpoints
    collect_decision_experiences: bool = True
    collect_episode_experiences: bool = True


class ForgeConfig(StrictForgeModel):
    schema_version: str = FORGE_SCHEMA_VERSION
    output_dir: str = "artifacts/forge"
    db_path: str = "artifacts/forge/forge.sqlite3"
    reward: RewardConfig = Field(default_factory=RewardConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    rollout: RolloutConfig = Field(default_factory=RolloutConfig)
    default_policies: list[str] = Field(
        default_factory=lambda: ["freeburn", "greedy", "risk_aware", "adaption_guided"]
    )
    max_workers: int = Field(1, ge=1, le=16)
