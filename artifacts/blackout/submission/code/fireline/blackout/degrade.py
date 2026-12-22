"""Deterministic observation degradation. Works on a CheckpointView copy, so the dataset is
never modified and nothing that arrives after the checkpoint can appear."""

from __future__ import annotations

import zlib
from dataclasses import replace

import numpy as np

from .packet_store import CheckpointView
from .schemas import GRID

DEGRADATIONS: dict[str, dict] = {
    "dropout_25": {"dropout": 0.25},
    "dropout_50": {"dropout": 0.5},
    "dropout_75": {"dropout": 0.75},
    "region_fire_16": {"region": 16, "centre": "ignition"},
    "region_fire_32": {"region": 32, "centre": "ignition"},
    "region_random_24": {"region": 24, "centre": "random"},
    "delay_3": {"delay": 3},
    "delay_6": {"delay": 6},
    "delay_12": {"delay": 12},
    "conflict_10": {"invert": 0.1},
    "conflict_20": {"invert": 0.2},
    "conflict_30": {"invert": 0.3},
    "stale_weather_12": {"weather_stale": 12},
    "wind_direction_missing_50": {"drop_direction": 0.5},
    "weather_blackout": {"drop_weather": True},
    "source_noise_drone_a": {"noisy_source": "DRONE_A", "noise_sd": 0.3},
    "drop_source_SAT_A": {"drop_source": "SAT_A"},
    "drop_source_DRONE_A": {"drop_source": "DRONE_A"},
    "drop_source_DRONE_B": {"drop_source": "DRONE_B"},
    "drop_source_GROUND_A": {"drop_source": "GROUND_A"},
    "combined": {"dropout": 0.4, "region": 16, "centre": "ignition", "delay": 3,
                 "invert": 0.1, "weather_stale": 6, "drop_direction": 0.5},
}


def degrade(view: CheckpointView, name: str, seed: int = 7) -> CheckpointView:
    spec = DEGRADATIONS[name]
    rng = np.random.default_rng([seed, view.step, zlib.crc32(name.encode())])
    th, w = view.thermal.copy(), view.weather.copy()
    if "drop_source" in spec:
        th = th[th["source_id"] != spec["drop_source"]]
    if "dropout" in spec:
        th = th[rng.random(len(th)) >= spec["dropout"]]
    if "region" in spec:
        half = spec["region"] // 2
        if spec["centre"] == "ignition":
            cy, cx = divmod(view.ignition_cell, GRID)
        else:
            cy, cx = np.random.default_rng([seed, zlib.crc32(name.encode())]).integers(half, GRID - half, 2)
        inside = ((th["cell"] // GRID - cy).abs() < half) & ((th["cell"] % GRID - cx).abs() < half)
        th = th[~inside]
    if "invert" in spec:
        flip = rng.random(len(th)) < spec["invert"]
        th.loc[flip, "value"] = 1.0 - th.loc[flip, "value"]
    if "noisy_source" in spec:
        hit = th["source_id"] == spec["noisy_source"]
        th.loc[hit, "value"] = np.clip(th.loc[hit, "value"] + rng.normal(0, spec["noise_sd"], hit.sum()), 0, 1)
    if "delay" in spec:
        th["available_step"] += spec["delay"]
        w["available_step"] += spec["delay"]
        th, w = th[th["available_step"] <= view.step], w[w["available_step"] <= view.step]
    if "weather_stale" in spec:
        w = w[w["event_step"] <= view.step - spec["weather_stale"]]
    if "drop_direction" in spec:
        w.loc[rng.random(len(w)) < spec["drop_direction"], "from_deg"] = np.nan
    if spec.get("drop_weather"):
        w = w.iloc[0:0]
    return replace(view, thermal=th.reset_index(drop=True), weather=w.reset_index(drop=True))
