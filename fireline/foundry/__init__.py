"""FIRELINE Foundry v0.1 — Tactical policy training, evaluation & champion registry.

Pure-data modules import cleanly without PyTorch; PyTorch modules are loaded lazily
via PEP 562 `__getattr__` so non-training workflows remain dependency-light.
"""

from __future__ import annotations

from typing import Any

from .config import (
    CHAMPION_POLICY_NAME,
    DEFAULT_MODEL_VERSION,
    EvalConfig,
    FOUNDRY_SCHEMA_VERSION,
    FoundryConfig,
    ModelConfig,
    PromotionCriteria,
    TrainerConfig,
    TrainingDataConfig,
)
from .dataset_loader import LoadedDataset, load_forge_jsonl
from .dataset_inspector import inspect_dataset
from .training_data import PreparedSplit, assert_no_split_contamination, filter_teacher_records
from .feature_encoder import FEATURE_DIM, FEATURE_NAMES, FeatureEncoder, extract_raw_features
from .target_encoder import HEAD_SIZES, TargetEncoder, extract_raw_targets
from .promotion import PromotionDecision, evaluate_promotion
from .registry import FoundryRegistry

_LAZY_TORCH_EXPORTS = {
    "TacticalPolicyMLP": ".model",
    "resolve_device": ".model",
    "TrainResult": ".trainer",
    "train_tactical_policy": ".trainer",
    "save_checkpoint": ".checkpoint",
    "load_checkpoint": ".checkpoint",
    "PolicyPrediction": ".inference",
    "FoundryInferenceEngine": ".inference",
    "FoundryPolicyAdapter": ".policy_adapter",
    "evaluate_policies_in_simulation": ".evaluation",
    "run_foundry_pipeline": ".experiment",
}


def __getattr__(name: str) -> Any:
    mod_rel = _LAZY_TORCH_EXPORTS.get(name)
    if mod_rel is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod = importlib.import_module(mod_rel, package=__name__)
    return getattr(mod, name)


__all__ = [
    "FOUNDRY_SCHEMA_VERSION",
    "DEFAULT_MODEL_VERSION",
    "CHAMPION_POLICY_NAME",
    "TrainingDataConfig",
    "ModelConfig",
    "TrainerConfig",
    "PromotionCriteria",
    "EvalConfig",
    "FoundryConfig",
    "LoadedDataset",
    "load_forge_jsonl",
    "inspect_dataset",
    "PreparedSplit",
    "filter_teacher_records",
    "assert_no_split_contamination",
    "FEATURE_NAMES",
    "FEATURE_DIM",
    "FeatureEncoder",
    "extract_raw_features",
    "HEAD_SIZES",
    "TargetEncoder",
    "extract_raw_targets",
    "PromotionDecision",
    "evaluate_promotion",
    "FoundryRegistry",
    *_LAZY_TORCH_EXPORTS.keys(),
]
