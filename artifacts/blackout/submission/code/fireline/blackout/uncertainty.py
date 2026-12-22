"""Heuristic uncertainty and confidence scores in [0, 1]. These are not probabilities."""

from __future__ import annotations

import numpy as np


def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def staleness(freshness: np.ndarray) -> np.ndarray:
    """0 for a just-measured cell, 1 for one never observed."""
    return np.where(np.isnan(freshness), 1.0, 1.0 - np.exp(-np.nan_to_num(freshness) / 12.0))


def forecast_uncertainty(p: np.ndarray, disagreement: np.ndarray, freshness: np.ndarray) -> np.ndarray:
    base = np.maximum(entropy(p), disagreement)
    return np.clip(1.0 - (1.0 - base) * (1.0 - 0.3 * staleness(freshness)), 0.0, 1.0)


def confidence(p_affected: np.ndarray, freshness: np.ndarray, agreement: np.ndarray) -> np.ndarray:
    agree = 0.25 + 0.75 * np.nan_to_num(agreement, nan=1.0)
    return np.clip((1 - entropy(p_affected)) * (1 - 0.5 * staleness(freshness)) * agree, 0.0, 1.0)
