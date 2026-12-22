"""Per-cell Bayesian filter over {unaffected, burning, burnt}.

Prior: a mean-field spread model learned from historical_transitions.csv.
Update: reliability-weighted thermal likelihoods, applied at each packet's event_step, so a
delayed packet revises history. Cells with no packet keep the prior; silence is not evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..intelligence.risk import LogisticRiskModel
from ..physics import NEIGHBORS_8, shift
from .packet_store import CheckpointView
from .quality import packet_reliability
from .schemas import BIN_EDGES, CELL_M, DEFAULT_SENSOR, GRID, N_CELLS, BlackoutConfig


@dataclass
class StaticContext:
    """Terrain, reference weather and the transition model. Contains nothing scenario-specific."""

    fuel: np.ndarray
    moisture: np.ndarray
    elevation: np.ndarray
    burnable: np.ndarray
    reference_weather: pd.DataFrame
    transition: LogisticRiskModel

    @classmethod
    def load(cls, data_dir) -> "StaticContext":
        ref = Path(data_dir) / "core_reference"
        t = pd.read_csv(ref / "terrain.csv").drop_duplicates("cell_id", keep="first").copy()
        t["cell"] = t["cell_id"].str[1:].astype(int)
        t = t.set_index("cell").sort_index().reindex(range(N_CELLS))
        t["elevation"] = np.where(t["elevation_unit"] == "ft", t["elevation"] * 0.3048, t["elevation"])
        for col in ("fuel_density", "fuel_moisture"):
            clean = t[col].where(t[col].between(0, 1))
            filled = clean.fillna(clean.groupby(t["land_cover"]).transform("median"))
            t[col] = filled.fillna(clean.median())
        elevation = t["elevation"].fillna(t["elevation"].median())

        h = pd.read_csv(ref / "historical_transitions.csv").dropna()
        X = np.column_stack([h["fuel_density"], h["moisture"], h["slope_deg"],
                             h["wind_toward_target_ms"], h["distance_m"] / CELL_M])
        model = LogisticRiskModel(l2=1e-3, lr=0.5, epochs=600).fit(X, h["ignited_next_step"])

        def grid(s):
            return np.asarray(s, dtype=float).reshape(GRID, GRID)

        return cls(grid(t["fuel_density"]), grid(t["fuel_moisture"]), grid(elevation),
                   grid(t["land_cover"] != "rock").astype(bool),
                   pd.read_csv(ref / "weather.csv"), model)


def wind_series(view: CheckpointView, static: StaticContext) -> np.ndarray:
    """(step+1, 2) array of (east, north) wind TOWARD direction in m/s, from visible packets."""
    def vector(speed, from_deg):
        rad = np.radians(from_deg)
        return -speed * np.sin(rad), -speed * np.cos(rad)

    w = view.weather.dropna(subset=["speed_ms", "from_deg"])
    u, v = vector(w["speed_ms"].to_numpy(), w["from_deg"].to_numpy())
    steps = w["event_step"].to_numpy()
    out = np.full((view.step + 1, 2), np.nan)
    for s in range(view.step + 1):
        here = steps == s
        if here.any():
            out[s] = np.median(u[here]), np.median(v[here])  # median resists bad stations
    for s in range(1, view.step + 1):
        if np.isnan(out[s, 0]):
            out[s] = out[s - 1]
    if np.isnan(out[:, 0]).any():
        # No packet yet: background reference, restricted to the first hour (never a later one).
        r = static.reference_weather
        r = r[(r["hour"] == 0) & r["wind_speed"].notna()]
        speed = np.where(r["speed_unit"] == "km/h", r["wind_speed"] / 3.6, r["wind_speed"])
        ru, rv = vector(speed, r["wind_from_deg"].to_numpy())
        out[np.isnan(out[:, 0])] = np.median(ru), np.median(rv)
    return out


def edge_probabilities(static: StaticContext, wind: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """For each neighbour offset, P(cell ignites next step | that neighbour is burning)."""
    out = []
    for dy, dx in NEIGHBORS_8:  # source cell is at (y - dy, x - dx)
        dist = float(np.hypot(dy, dx))
        rise = static.elevation - shift(static.elevation, dy, dx)
        slope = np.degrees(np.arctan(rise / (dist * CELL_M)))
        toward = (wind[0] * dx + wind[1] * dy) / dist
        X = np.column_stack([static.fuel.ravel(), static.moisture.ravel(), slope.ravel(),
                             np.full(N_CELLS, toward), np.full(N_CELLS, dist)])
        p = static.transition.predict_proba(X).reshape(GRID, GRID).astype(float)
        out.append((dy, dx, p * static.burnable))
    return out


def advance(u, b, x, edges, static: StaticContext, cfg: BlackoutConfig):
    """One 10-minute step of the mean-field chain."""
    survive = np.ones_like(u)
    for dy, dx, p in edges:
        survive *= 1.0 - np.minimum(cfg.spread_scale * p * shift(b, dy, dx), 0.99)
    ignite = 1.0 - survive * (1.0 - cfg.noise_rate)
    new = u * ignite * static.burnable
    out = b / cfg.burn_steps
    return u - new, b + new - out, x + out


def _log_likelihoods(values, reliability, sensor):
    edges = np.asarray(BIN_EDGES)
    idx = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)
    width = np.diff(edges)
    out = []
    for state in ("unaffected", "burning", "burnt"):
        density = np.asarray(sensor[state]) / width
        out.append(np.log(reliability * density[idx] + (1.0 - reliability)))  # contamination mix
    return out


@dataclass
class Reconstruction:
    step: int
    p_unaffected: np.ndarray
    p_burning: np.ndarray
    p_burnt: np.ndarray
    observed: np.ndarray
    freshness: np.ndarray        # steps since the latest measurement; NaN if never observed
    agreement: np.ndarray        # 1 - spread between sources; NaN with fewer than two
    heat: np.ndarray             # reliability-weighted, time-decayed thermal mean (0 if unobserved)
    weight: np.ndarray
    wind: np.ndarray             # latest (east, north) toward-vector
    packets: pd.DataFrame

    @property
    def p_affected(self) -> np.ndarray:
        return self.p_burning + self.p_burnt


def reconstruct(view: CheckpointView, static: StaticContext, cfg: BlackoutConfig,
                sensor: dict | None = None, packets: pd.DataFrame | None = None) -> Reconstruction:
    th = packet_reliability(view.thermal) if packets is None else packets
    winds = wind_series(view, static)
    cells = th["cell"].to_numpy(dtype=int)
    steps = th["event_step"].to_numpy(dtype=int)
    values = th["value"].to_numpy(dtype=float)
    rel = th["reliability"].to_numpy(dtype=float)
    logs = _log_likelihoods(values, rel, sensor or DEFAULT_SENSOR)

    u, b, x = np.ones((GRID, GRID)), np.zeros((GRID, GRID)), np.zeros((GRID, GRID))
    iy, ix = divmod(view.ignition_cell, GRID)
    u[iy, ix], b[iy, ix] = 0.0, 1.0
    edge_cache: dict[tuple, list] = {}
    for s in range(view.step + 1):
        if s:
            key = tuple(np.round(winds[s], 1))
            if key not in edge_cache:
                edge_cache[key] = edge_probabilities(static, np.asarray(key))
            u, b, x = advance(u, b, x, edge_cache[key], static, cfg)
        now = steps == s
        if not now.any():
            continue
        acc = [np.bincount(cells[now], weights=l[now], minlength=N_CELLS).reshape(GRID, GRID)
               for l in logs]
        reporting = (np.bincount(cells[now], minlength=N_CELLS).reshape(GRID, GRID) > 0) & static.burnable
        # Allow that the spread model is wrong where a sensor actually looked.
        lift = np.where(reporting, np.minimum(u, np.maximum(cfg.prior_floor - b, 0.0)), 0.0)
        u, b = u - lift, b + lift
        post = [p * np.exp(a) for p, a in zip((u, b, x), acc)]
        total = post[0] + post[1] + post[2]
        u, b, x = (np.where(reporting, post[i] / total, old) for i, old in enumerate((u, b, x)))

    age = view.step - steps
    w = rel * np.exp(-age / cfg.heat_decay_steps)
    weight = np.bincount(cells, weights=w, minlength=N_CELLS)
    heat = np.bincount(cells, weights=w * values, minlength=N_CELLS) / np.maximum(weight, 1e-12)
    freshness = np.full(N_CELLS, np.inf)
    np.minimum.at(freshness, cells, age)
    observed = np.isfinite(freshness)
    freshness[~observed] = np.nan

    recent = th[age <= cfg.recent_window]
    per_source = recent.groupby(["cell", "source_id"])["value"].mean().groupby("cell")
    spread = per_source.agg(["max", "min", "size"])
    spread = spread[spread["size"] >= 2]
    agreement = np.full(N_CELLS, np.nan)
    agreement[spread.index.to_numpy(dtype=int)] = 1.0 - (spread["max"] - spread["min"]).to_numpy()

    shape = (GRID, GRID)
    return Reconstruction(view.step, u, b, x, observed.reshape(shape), freshness.reshape(shape),
                          agreement.reshape(shape), heat.reshape(shape), weight.reshape(shape),
                          winds[-1], th)
