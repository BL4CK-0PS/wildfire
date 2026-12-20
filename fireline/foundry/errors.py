"""Typed exception hierarchy for FIRELINE Foundry v0.1."""

from __future__ import annotations


class FoundryError(Exception):
    """Base error for Foundry operations."""


class DatasetError(FoundryError):
    """Raised when Forge dataset loading or integrity verification fails."""


class FeatureEncodingError(FoundryError):
    """Raised when observation encoding encounters missing or non-finite values."""


class TargetEncodingError(FoundryError):
    """Raised when a training target cannot be encoded validly."""


class CheckpointError(FoundryError):
    """Raised when saving, loading, or validating a model checkpoint fails."""


class InferenceError(FoundryError):
    """Raised when learned policy inference fails outside fallback handling."""


class PromotionError(FoundryError):
    """Raised when a candidate fails explicit promotion rules or invalid model ID."""
