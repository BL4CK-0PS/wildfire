"""Compact numerical feature encoder using strictly actual ForgeObservation fields.

Fits mean/std normalization ONLY on the training split and stores parameters in
the model checkpoint. Rejects non-finite values and missing required fields.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..contracts import GRID_SIZE, StrategyMode
from .errors import FeatureEncodingError

SECTOR_IDS = [f"S{r}{c}" for r in range(4) for c in range(4)]
STRATEGY_MODES = [m.value for m in StrategyMode]


def _build_feature_names() -> list[str]:
    names = [
        # Global fire / weather / state (16)
        "tick_norm",
        "burned_ratio",
        "active_ratio",
        "perimeter_ratio",
        "firebreak_ratio",
        "spread_rate_norm",
        "wind_speed_norm",
        "wind_dir_sin",
        "wind_dir_cos",
        "mean_moisture",
        "fleet_remaining_ratio",
        "water_ratio",
        "firebreak_condition_mean",
        "firebreak_breach_risk",
        "burn_intensity_mean",
        "burn_intensity_max",
        # Extra Forge indicators (5)
        "extinguished_ratio",
        "spot_ignitions_norm",
        "breach_count_norm",
        "uncertainty_level",
        "active_wind_shift_norm",
        # Objectives (3)
        "obj_asset_weight",
        "obj_contain_weight",
        "obj_conserve_weight",
        # Previous directive mode one-hot (4)
        *[f"prev_mode_{m}" for m in STRATEGY_MODES],
        # Assets summary: count + top-3 sorted threat/dist/priority (10)
        "assets_burned_frac",
        "asset_max_threat",
        "asset_mean_threat",
        "asset_min_dist_norm",
        "asset_threat_0",
        "asset_threat_1",
        "asset_threat_2",
        "asset_dist_0",
        "asset_dist_1",
        "asset_dist_2",
        # Units summary (4)
        "units_total_norm",
        "units_available_frac",
        "units_mean_rem_frac",
        "units_cooldown_frac",
    ]
    # 4x4 sector summaries: active, risk, max_intensity, assets (16 * 4 = 64)
    for sid in SECTOR_IDS:
        names.extend(
            [
                f"{sid}_active_norm",
                f"{sid}_risk_norm",
                f"{sid}_intensity_norm",
                f"{sid}_assets_norm",
            ]
        )
    return names


FEATURE_NAMES: list[str] = _build_feature_names()
FEATURE_DIM: int = len(FEATURE_NAMES)


def extract_raw_features(observation: dict[str, Any]) -> np.ndarray:
    """Convert a single ForgeObservation dict into an unnormalized float32 vector."""
    if not isinstance(observation, dict) or not isinstance(observation.get("context"), dict):
        raise FeatureEncodingError("Observation missing required 'context' dict.")
    ctx = observation["context"]
    n_cells = float(GRID_SIZE * GRID_SIZE)

    wind_dir_rad = math.radians(float(ctx["wind_dir_deg"]))
    water_limit = float(observation.get("water_limit", 1.0))
    water_rem = float(observation.get("water_remaining", water_limit))
    water_ratio = water_rem / max(1e-6, water_limit)

    obj = ctx.get("objectives") or {}
    prev_mode = ctx.get("previous_directive_mode")

    assets = list(ctx.get("assets") or [])
    if assets:
        burned_frac = sum(1 for a in assets if a.get("burned")) / len(assets)
        threats = [float(a.get("threat_score", 0.0)) for a in assets]
        dists = [float(a.get("distance_to_fire_cells", GRID_SIZE)) / float(GRID_SIZE) for a in assets]
        max_threat = max(threats)
        mean_threat = sum(threats) / len(threats)
        min_dist = min(dists)
    else:
        burned_frac, threats, dists, max_threat, mean_threat, min_dist = 0.0, [], [], 0.0, 0.0, 1.0
    t_pad = (threats + [0.0, 0.0, 0.0])[:3]
    d_pad = (dists + [1.0, 1.0, 1.0])[:3]

    units = list(ctx.get("units") or [])
    if units:
        u_avail = sum(1 for u in units if u.get("available")) / len(units)
        u_rem = sum(float(u.get("remaining", 0.0)) / max(1e-6, float(u.get("capacity", 1.0))) for u in units) / len(units)
        u_cool = sum(1 for u in units if int(u.get("cooldown", 0)) > 0) / len(units)
    else:
        u_avail, u_rem, u_cool = 0.0, 0.0, 0.0

    vec: list[float] = [
        float(ctx["tick"]) / 64.0,
        float(ctx["burned_cells"]) / n_cells,
        float(ctx["active_cells"]) / n_cells,
        float(ctx["perimeter_cells"]) / n_cells,
        float(ctx["firebreak_cells"]) / n_cells,
        float(ctx.get("spread_rate_cells_per_tick", 0.0)) / 50.0,
        float(ctx["wind_speed"]) / 20.0,
        math.sin(wind_dir_rad),
        math.cos(wind_dir_rad),
        float(ctx["mean_moisture"]),
        float(ctx["fleet_remaining_ratio"]),
        water_ratio,
        float(observation.get("firebreak_condition_mean", 1.0)),
        float(observation.get("firebreak_breach_risk", 0.0)),
        float(observation.get("burn_intensity_mean_active", 0.0)) / 5.0,
        float(observation.get("burn_intensity_max", 0.0)) / 5.0,
        float(observation.get("extinguished_cells", 0)) / 100.0,
        float(observation.get("spot_ignitions", 0)) / 25.0,
        float(observation.get("breach_count", 0)) / 25.0,
        float(observation.get("uncertainty_level", 0.0)),
        float(observation.get("active_wind_shift_count", 0)) / 4.0,
        float(obj.get("asset_protection_weight", 0.45)),
        float(obj.get("area_containment_weight", 0.35)),
        float(obj.get("resource_conservation_weight", 0.20)),
        *[1.0 if prev_mode == m else 0.0 for m in STRATEGY_MODES],
        burned_frac,
        max_threat,
        mean_threat,
        min_dist,
        *t_pad,
        *d_pad,
        len(units) / 10.0,
        u_avail,
        u_rem,
        u_cool,
    ]

    sector_map = {str(s["sector_id"]): s for s in (ctx.get("sectors") or [])}
    for sid in SECTOR_IDS:
        s = sector_map.get(sid)
        if s is None:
            vec.extend([0.0, 0.0, 0.0, 0.0])
        else:
            vec.extend(
                [
                    float(s.get("active_cells", 0)) / 256.0,
                    float(s.get("risk_score", 0.0)) / 25.0,
                    float(s.get("max_intensity", 0.0)) / 5.0,
                    float(s.get("assets_in_sector", 0)) / 4.0,
                ]
            )

    arr = np.asarray(vec, dtype=np.float32)
    if arr.shape != (FEATURE_DIM,):
        raise FeatureEncodingError(f"Expected feature dim {FEATURE_DIM}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise FeatureEncodingError("Encoded feature vector contains NaN or Inf.")
    return arr


@dataclass
class FeatureEncoder:
    """Stores train-only z-score normalization statistics for checkpoint serialization."""

    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    feature_names: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.feature_names is None:
            self.feature_names = list(FEATURE_NAMES)

    def fit(self, X: np.ndarray) -> "FeatureEncoder":
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM:
            raise FeatureEncodingError(f"Expected (N, {FEATURE_DIM}), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise FeatureEncodingError("Training feature matrix contains NaN or Inf.")
        self.mean = arr.mean(axis=0).astype(np.float32)
        raw_std = arr.std(axis=0)
        self.std = np.where(raw_std > 1e-6, raw_std, 1.0).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise FeatureEncodingError("FeatureEncoder must be fitted before transform().")
        arr = np.asarray(X, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise FeatureEncodingError("Input features contain NaN or Inf.")
        out = (arr - self.mean) / self.std
        return np.clip(out, -10.0, 10.0).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def encode_one(self, observation: dict[str, Any]) -> np.ndarray:
        raw = extract_raw_features(observation)
        return self.transform(raw.reshape(1, -1))[0]

    def encode_records(self, records: list[dict[str, Any]]) -> np.ndarray:
        return np.vstack([extract_raw_features(r["observation"]) for r in records])

    def to_dict(self) -> dict[str, Any]:
        if self.mean is None or self.std is None:
            raise FeatureEncodingError("Cannot serialize unfitted FeatureEncoder.")
        return {
            "feature_dim": FEATURE_DIM,
            "feature_names": self.feature_names,
            "mean": [round(float(x), 8) for x in self.mean],
            "std": [round(float(x), 8) for x in self.std],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeatureEncoder":
        if int(data.get("feature_dim", -1)) != FEATURE_DIM:
            raise FeatureEncodingError(
                f"Checkpoint feature_dim {data.get('feature_dim')} != expected {FEATURE_DIM}"
            )
        mean = np.asarray(data["mean"], dtype=np.float32)
        std = np.asarray(data["std"], dtype=np.float32)
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0)):
            raise FeatureEncodingError("Invalid normalization parameters in checkpoint.")
        return cls(mean=mean, std=std, feature_names=list(data["feature_names"]))
