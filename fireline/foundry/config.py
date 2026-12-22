"""Versioned configuration schemas for FIRELINE Foundry v0.1."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

FOUNDRY_SCHEMA_VERSION = "0.1.0"
DEFAULT_MODEL_VERSION = "foundry_mlp_v0.1"
CHAMPION_POLICY_NAME = "risk_aware"


class StrictFoundryModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TrainingDataConfig(StrictFoundryModel):
    """Controls teacher policy selection and data hygiene."""

    approved_teachers: list[str] = Field(default_factory=lambda: ["risk_aware"], min_length=1)
    require_supervised_target: bool = True
    exclude_hard_constraint_violations: bool = True
    exclude_rejected_actions: bool = True
    max_samples: int | None = Field(None, ge=1)
    sample_seed: int = Field(42, ge=0)
    use_class_weights: bool = False  # Documented: off by default to preserve operational priors


class ModelConfig(StrictFoundryModel):
    """Compact CPU-friendly multi-head MLP configuration."""

    hidden_dims: list[int] = Field(default_factory=lambda: [128, 64], min_length=1, max_length=4)
    dropout: float = Field(0.15, ge=0.0, lt=0.6)
    use_layer_norm: bool = True


class TrainerConfig(StrictFoundryModel):
    epochs: int = Field(40, ge=1, le=500)
    batch_size: int = Field(32, ge=4, le=1024)
    learning_rate: float = Field(1e-3, gt=0.0, le=0.1)
    weight_decay: float = Field(1e-4, ge=0.0, le=0.1)
    early_stopping_patience: int = Field(8, ge=1, le=100)
    seed: int = Field(42, ge=0)
    device: Literal["auto", "cpu", "cuda"] = "cuda"
    # Multi-head loss weights (strategy, primary_sector, primary_task, priority_asset)
    strategy_loss_weight: float = Field(0.5, ge=0.0)
    sector_loss_weight: float = Field(1.5, gt=0.0)
    task_loss_weight: float = Field(1.0, gt=0.0)
    asset_loss_weight: float = Field(0.8, ge=0.0)


class PromotionCriteria(StrictFoundryModel):
    """Explicit, auditable acceptance criteria for promoting candidate -> champion."""

    min_eval_scenarios: int = Field(30, ge=5)
    min_action_feasibility_rate: float = Field(0.95, ge=0.0, le=1.0)
    max_asset_survival_regression: float = Field(0.0, ge=0.0, le=1.0)  # no regression allowed by default
    require_non_worse_burned_area: bool = True
    require_non_worse_utility: bool = True
    max_hard_violation_rate: float = Field(0.05, ge=0.0, le=1.0)
    max_fallback_rate: float = Field(0.05, ge=0.0, le=1.0)
    max_avg_inference_ms: float = Field(25.0, gt=0.0)
    min_sector_macro_f1: float = Field(0.10, ge=0.0, le=1.0)


class EvalConfig(StrictFoundryModel):
    scenario_count: int = Field(120, ge=10, le=1000)
    base_seed: int = Field(90000, ge=0)  # Disjoint seed band from Forge training scenarios
    steps: int = Field(28, ge=8, le=120)
    policies: list[str] = Field(
        default_factory=lambda: ["freeburn", "greedy", "risk_aware", "adaption_guided", "foundry_learned"]
    )
    planning_interval: int = Field(2, ge=1, le=10)
    champion_policy: str = CHAMPION_POLICY_NAME


class FoundryConfig(StrictFoundryModel):
    schema_version: str = FOUNDRY_SCHEMA_VERSION
    output_dir: str = "artifacts/foundry"
    registry_db_path: str = "artifacts/forge/forge.sqlite3"
    data: TrainingDataConfig = Field(default_factory=TrainingDataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
    promotion: PromotionCriteria = Field(default_factory=PromotionCriteria)
    evaluation: EvalConfig = Field(default_factory=EvalConfig)
