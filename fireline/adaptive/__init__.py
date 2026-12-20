"""FIRELINE Adaptive Intelligence v0.1 — PPO RL tactical agent.

Pure-NumPy/Pydantic components (config, environment, encoders, masks, reward,
rollout buffer, registry, evaluation) import cleanly without PyTorch. PyTorch
components (network, ppo, checkpoint, inference, trainer) are loaded on demand.
"""

from .config import (
    ACTION_SCHEMA_VERSION,
    ADAPTIVE_SCHEMA_VERSION,
    AdaptiveConfig,
    AdaptiveEnvConfig,
    AdaptiveEvalConfig,
    AdaptivePromotionCriteria,
    AdaptiveRewardConfig,
    PPOConfig,
    STATE_SCHEMA_VERSION,
)
from .action_encoder import ACTION_DIMS, action_schema_dict, build_model_plan_from_action, decode_action_to_directive
from .action_mask import compute_action_mask, flat_mask_dict, is_action_valid
from .state_encoder import StateEncoder
from .reward import StepRewardResult, compute_step_reward, run_reward_sanity_check
from .environment import FirelineRLEnv
from .rollout_buffer import RolloutBuffer
from .registry import AdaptivePromotionDecision, AdaptiveRegistry, evaluate_adaptive_promotion
from .evaluation import evaluate_adaptive_policies

__all__ = [
    "ADAPTIVE_SCHEMA_VERSION",
    "STATE_SCHEMA_VERSION",
    "ACTION_SCHEMA_VERSION",
    "AdaptiveEnvConfig",
    "AdaptiveRewardConfig",
    "PPOConfig",
    "AdaptivePromotionCriteria",
    "AdaptiveEvalConfig",
    "AdaptiveConfig",
    "ACTION_DIMS",
    "action_schema_dict",
    "decode_action_to_directive",
    "build_model_plan_from_action",
    "compute_action_mask",
    "flat_mask_dict",
    "is_action_valid",
    "StateEncoder",
    "StepRewardResult",
    "compute_step_reward",
    "run_reward_sanity_check",
    "FirelineRLEnv",
    "RolloutBuffer",
    "AdaptivePromotionDecision",
    "evaluate_adaptive_promotion",
    "AdaptiveRegistry",
    "evaluate_adaptive_policies",
]
