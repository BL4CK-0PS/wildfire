"""Validated packet ingestion and the arrival-time gate.

`PacketStore.view(scenario, t)` is the only way estimators obtain packets: it returns a
`CheckpointView` holding copies of rows with available_step <= t and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .normalization import normalize_thermal, normalize_weather


@dataclass(frozen=True)
class CheckpointView:
    scenario_id: str
    step: int
    ignition_cell: int
    thermal: pd.DataFrame
    weather: pd.DataFrame


def _deduplicate(good: pd.DataFrame):
    """Keep the earliest-arriving copy of each packet id (ties broken by content)."""
    if good.empty:
        return good, good.assign(reason="")[["scenario_id", "packet_id", "reason"]]
    order = ["scenario_id", "packet_id", "available_step"]
    order += [c for c in good.columns if c not in order]
    good = good.sort_values(order, kind="mergesort").reset_index(drop=True)
    keys = ["scenario_id", "packet_id"]
    dup = good.duplicated(keys)
    exact = good.duplicated(list(good.columns))
    bad = good.loc[dup, keys].copy()
    bad["reason"] = np.where(exact[dup], "duplicate", "conflicting_duplicate")
    return good.loc[~dup].reset_index(drop=True), bad


class PacketStore:
    def __init__(self, thermal, weather, quarantine, ignitions):
        self._thermal, self._weather = thermal, weather
        self.quarantine = quarantine
        self._ignitions = ignitions

    @classmethod
    def load(cls, data_dir) -> "PacketStore":
        root = Path(data_dir)
        catalog = pd.read_csv(root / "scenario_catalog.csv")
        ignitions = {r.scenario_id: int(r.initial_ignition_cell[1:]) for r in catalog.itertuples()}
        frames, bad = [], []
        for name, normalise in (("thermal_packets.csv", normalize_thermal),
                                ("weather_packets.csv", normalize_weather)):
            good, rejected = normalise(pd.read_csv(root / name), set(ignitions))
            good, dups = _deduplicate(good)
            frames.append(good)
            bad += [rejected.assign(file=name), dups.assign(file=name)]
        return cls(frames[0], frames[1], pd.concat(bad, ignore_index=True), ignitions)

    def view(self, scenario_id: str, step: int) -> CheckpointView:
        def gate(df):
            part = df[(df["scenario_id"] == scenario_id) & (df["available_step"] <= step)]
            return part.sort_values(["event_step", "available_step", "packet_id"],
                                    kind="mergesort").reset_index(drop=True)

        return CheckpointView(scenario_id, int(step), self._ignitions[scenario_id],
                              gate(self._thermal), gate(self._weather))
