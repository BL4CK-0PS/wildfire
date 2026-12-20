"""Versioned experience record schemas connecting Observation -> Directive -> Action -> Outcome."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from ..contracts import TacticalDirective
from .config import DifficultyLevel, EXPERIENCE_SCHEMA_VERSION, ScenarioFamily, StrictForgeModel
from .observation_builder import ForgeObservation


class ActionRecord(StrictForgeModel):
    unit_id: str
    task: str
    target: tuple[int, int] | None = None
    resource_cost: float = 0.0
    accepted: bool = True
    rejection_reason: str = ""
    effect_summary: str = ""


class ValidationOutcome(StrictForgeModel):
    valid: bool
    accepted_count: int = Field(..., ge=0)
    rejected_count: int = Field(..., ge=0)
    error_codes: list[str] = Field(default_factory=list)


class ExperienceProvenance(StrictForgeModel):
    scenario_hash: str
    root_scenario_id: str
    parent_scenario_id: str | None = None
    scenario_family: ScenarioFamily
    difficulty: DifficultyLevel
    experiment_id: str = ""
    config_version: str = EXPERIENCE_SCHEMA_VERSION
    source: str = "forge_rollout_v0.1"


class ExperienceRecord(StrictForgeModel):
    """Decision-level or episode-level validated training experience."""

    experience_id: str = Field(..., min_length=4, max_length=128)
    schema_version: str = EXPERIENCE_SCHEMA_VERSION
    level: Literal["decision", "episode"] = "decision"
    scenario_id: str
    scenario_version: str
    scenario_seed: int = Field(..., ge=0)
    policy_name: str
    policy_version: str
    tick: int = Field(..., ge=0)
    state_version: int = Field(..., ge=0)
    outcome_horizon_ticks: int = Field(0, ge=0)
    observation: ForgeObservation
    directive: TacticalDirective | None = None
    planned_actions: list[ActionRecord] = Field(default_factory=list)
    validation: ValidationOutcome
    executed_actions: list[ActionRecord] = Field(default_factory=list)
    outcome_metrics: dict[str, Any] = Field(default_factory=dict)
    reward: float
    reward_components: dict[str, float] = Field(default_factory=dict)
    hard_constraint_violated: bool = False
    is_supervised_target: bool = True
    rationale: str = ""
    decision_latency_ms: float = Field(0.0, ge=0.0)
    provenance: ExperienceProvenance
