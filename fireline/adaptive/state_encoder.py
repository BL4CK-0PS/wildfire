"""State encoder reusing Foundry's 106-dim observation features (zero duplication/leakage)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..forge.observation_builder import ForgeObservation
from ..foundry.feature_encoder import FEATURE_DIM, FEATURE_NAMES, FeatureEncoder, extract_raw_features
from .config import STATE_SCHEMA_VERSION


@dataclass
class StateEncoder:
    """Compact numerical encoder with train-only running/fitted normalization."""

    schema_version: str = STATE_SCHEMA_VERSION
    feature_dim: int = FEATURE_DIM
    _inner: FeatureEncoder | None = None

    def __post_init__(self) -> None:
        if self._inner is None:
            self._inner = FeatureEncoder()

    def encode_raw(self, obs: ForgeObservation | dict[str, Any]) -> np.ndarray:
        obs_dict = obs.model_dump(mode="json") if isinstance(obs, ForgeObservation) else obs
        arr = extract_raw_features(obs_dict)
        if arr.shape != (self.feature_dim,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Invalid encoded state vector shape={arr.shape}")
        return arr

    def fit(self, raw_matrix: np.ndarray) -> "StateEncoder":
        assert self._inner is not None
        self._inner.fit(raw_matrix)
        return self

    def encode(self, obs: ForgeObservation | dict[str, Any]) -> np.ndarray:
        assert self._inner is not None
        raw = self.encode_raw(obs)
        if self._inner.mean is None:
            return np.clip(raw, -10.0, 10.0).astype(np.float32)
        return self._inner.transform(raw.reshape(1, -1))[0]

    @property
    def is_fitted(self) -> bool:
        return self._inner is not None and self._inner.mean is not None

    def to_dict(self) -> dict[str, Any]:
        assert self._inner is not None
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "feature_dim": self.feature_dim,
            "feature_names": list(FEATURE_NAMES),
            "fitted": self.is_fitted,
        }
        if self.is_fitted:
            payload["normalization"] = self._inner.to_dict()
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StateEncoder":
        if data.get("schema_version") != STATE_SCHEMA_VERSION:
            raise ValueError(
                f"StateEncoder schema mismatch: {data.get('schema_version')} != {STATE_SCHEMA_VERSION}"
            )
        if int(data.get("feature_dim", -1)) != FEATURE_DIM:
            raise ValueError(f"Feature dim mismatch: {data.get('feature_dim')} != {FEATURE_DIM}")
        inner = (
            FeatureEncoder.from_dict(data["normalization"])
            if data.get("fitted") and data.get("normalization")
            else FeatureEncoder()
        )
        return cls(schema_version=STATE_SCHEMA_VERSION, feature_dim=FEATURE_DIM, _inner=inner)
