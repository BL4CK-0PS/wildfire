"""Tactical observation builder, risk forecasting/evaluation, and optimizer."""

from .observation import build_tactical_context, active_frontier_mask, perimeter_mask
from .risk import (
    FEATURE_NAMES,
    LogisticRiskModel,
    RiskEvaluationMetrics,
    heuristic_risk_map,
    evaluate_risk_predictions,
    train_and_evaluate_risk_model,
)
from .optimizer import (
    UNIT_CAPABILITIES,
    build_action_plan,
    validate_action_plan,
    execute_action_plan,
)

__all__ = [
    "build_tactical_context",
    "active_frontier_mask",
    "perimeter_mask",
    "FEATURE_NAMES",
    "LogisticRiskModel",
    "RiskEvaluationMetrics",
    "heuristic_risk_map",
    "evaluate_risk_predictions",
    "train_and_evaluate_risk_model",
    "UNIT_CAPABILITIES",
    "build_action_plan",
    "validate_action_plan",
    "execute_action_plan",
]
