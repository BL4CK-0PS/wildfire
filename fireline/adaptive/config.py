"""Versioned configuration models for FIRELINE Adaptive Intelligence v0.1 (PPO)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ADAPTIVE_SCHEMA_VERSION = "0.1.0"
STATE_SCHEMA_VERSION = "adaptive_state_v0.1"
ACTION_SCHEMA_VERSION = "adaptive_action_v0.1"
CHAMPION_POLICY_NAME = "risk_aware"


class StrictAdaptiveModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AdaptiveEnvConfig(StrictAdaptiveModel):
    planning_interval: int = Field(2, ge=1, le=10)
    max_ticks: int = Field(28, ge=4, le=120)
    terminate_on_extinguished: bool = True
    terminate_on_catastrophe_burned_ratio: float = Field(0.85, gt=0.1, le=1.0)
    seed: int = Field(1000, ge=0)


class AdaptiveRewardConfig(StrictAdaptiveModel):
    """Explicit-unit dense step + terminal reward configuration.

    Hard safety/feasibility penalties are tracked separately from soft utility
    terms and never masked by positive shaping.
    """

    config_version: str = "adaptive_reward_v0.1"
    # Per-step dense shaping terms
    burned_delta_penalty_per_ha: float = Field(-0.15, le=0.0)
    asset_loss_delta_penalty_per_priority: float = Field(-12.0, le=0.0)
    exposure_reduction_bonus: float = Field(1.5, ge=0.0)
    containment_progress_bonus: float = Field(4.0, ge=0.0)
    effective_suppression_bonus_per_cell: float = Field(0.08, ge=0.0)
    firebreak_breach_penalty: float = Field(-1.5, le=0.0)
    water_penalty_per_unit: float = Field(-0.01, le=0.0)
    drop_penalty: float = Field(-0.05, le=0.0)
    invalid_action_penalty: float = Field(-2.0, le=0.0)
    crew_hazard_penalty: float = Field(-3.0, le=0.0)
    crew_hazard_threshold: float = Field(1.2, gt=0.0)
    # Terminal bonuses / penalties
    terminal_extinguished_bonus: float = Field(8.0, ge=0.0)
    terminal_all_assets_saved_bonus: float = Field(6.0, ge=0.0)
    terminal_catastrophe_penalty: float = Field(-15.0, le=0.0)
    # Clipping bound for PPO stability (raw unclipped components always preserved!)
    step_reward_clip: float = Field(25.0, gt=0.0)


class PPOConfig(StrictAdaptiveModel):
    seed: int = Field(42, ge=0)
    device: Literal["auto", "cpu", "cuda"] = "cuda"
    hidden_dims: list[int] = Field(default_factory=lambda: [128, 64], min_length=1, max_length=4)
    critic_hidden_dims: list[int] | None = None
    critic_lr: float | None = Field(None, gt=0.0, le=0.05)
    value_loss_scale_mode: Literal["div_ret_std", "unit"] = "div_ret_std"
    actor_arch: Literal["tanh", "foundry_ln_gelu"] = "tanh"
    training_mode: Literal["scratch", "bc_init", "bc_init_teacher_aux"] = "scratch"
    teacher_checkpoint: str | None = None
    teacher_aux_coef: float = Field(0.0, ge=0.0, le=5.0)
    teacher_decay_updates: int = Field(20, ge=1)
    advantage_norm_mode: Literal["global", "family_scaled"] = "global"
    exclude_task_head_from_loss: bool = False
    lr_schedule: Literal["constant", "linear"] = "constant"
    entropy_decay_to: float | None = Field(None, ge=0.0, le=0.5)
    rollout_steps: int = Field(128, ge=16, le=8192)
    total_updates: int = Field(20, ge=1, le=10000)
    ppo_epochs: int = Field(4, ge=1, le=20)
    batch_size: int = Field(32, ge=4, le=1024)
    learning_rate: float = Field(3e-4, gt=0.0, le=0.05)
    gamma: float = Field(0.99, gt=0.0, le=1.0)
    gae_lambda: float = Field(0.95, ge=0.0, le=1.0)
    clip_range: float = Field(0.2, gt=0.0, lt=1.0)
    entropy_coef: float = Field(0.01, ge=0.0, le=0.5)
    value_coef: float = Field(0.5, gt=0.0, le=5.0)
    max_grad_norm: float = Field(0.5, gt=0.0, le=10.0)
    target_kl: float | None = Field(0.03, gt=0.0)
    eval_every_updates: int = Field(5, ge=1)
    checkpoint_every_updates: int = Field(5, ge=1)
    early_stop_patience: int | None = Field(None, ge=1)


class AdaptivePromotionCriteria(StrictAdaptiveModel):
    min_eval_scenarios: int = Field(50, ge=5)
    max_asset_survival_regression: float = Field(0.0, ge=0.0, le=1.0)
    max_invalid_action_rate: float = Field(0.02, ge=0.0, le=1.0)
    max_safety_violation_rate: float = Field(0.05, ge=0.0, le=1.0)
    min_utility_improvement: float = Field(0.0, ge=-100.0)
    max_burned_area_regression_ha: float = Field(0.0, ge=0.0)
    max_family_utility_regression: float = Field(50.0, ge=0.0)


class AdaptiveEvalConfig(StrictAdaptiveModel):
    scenario_count: int = Field(100, ge=5, le=1000)
    base_seed: int = Field(120000, ge=0)  # Strictly disjoint from Forge & Foundry seeds
    steps: int = Field(28, ge=6, le=120)
    planning_interval: int = Field(2, ge=1, le=10)
    policies: list[str] = Field(
        default_factory=lambda: [
            "freeburn",
            "greedy",
            "risk_aware",
            "adaption_guided",
            "adaptive_ppo",
        ]
    )
    champion_policy: str = CHAMPION_POLICY_NAME


class AdaptiveConfig(StrictAdaptiveModel):
    schema_version: str = ADAPTIVE_SCHEMA_VERSION
    output_dir: str = "artifacts/adaptive"
    registry_db_path: str = "artifacts/forge/forge.sqlite3"
    env: AdaptiveEnvConfig = Field(default_factory=AdaptiveEnvConfig)
    reward: AdaptiveRewardConfig = Field(default_factory=AdaptiveRewardConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    evaluation: AdaptiveEvalConfig = Field(default_factory=AdaptiveEvalConfig)
    promotion: AdaptivePromotionCriteria = Field(default_factory=AdaptivePromotionCriteria)
