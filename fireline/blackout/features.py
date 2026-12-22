"""Named per-cell features (64x64, dataset orientation) and the candidate feature sets.

Everything is derived from a `Reconstruction` and the two raw forecasts, so it can only use
packets that had arrived at the checkpoint.
"""

from __future__ import annotations

import numpy as np

from ..physics import shift
from .reconstruction import Reconstruction, StaticContext
from .schemas import CELL_M, GRID, HORIZONS

_CURRENT_STATE = ["l_pb", "l_pa", "pb3", "pa3", "pa7", "heat", "observed", "weight", "near1", "near3", "step"]
_EVIDENCE = ["heat", "observed", "weight", "near1", "near3", "step"]
_HISTORY = ["hot_w", "cold_w", "mean_ever", "hotfrac1", "hotfrac3", "hot_age"]
_CURRENT_FORECAST = ["l_mk{h}", "l_kn{h}", "kn{h}_5", "l_pa", "pb5", "pa5", "near1"]
_FRONT = ["front_dist", "upwind_burn", "upwind_aff", "l_pa", "fuel", "dryness", "slope_wind", "observed"]

STATE_SETS = {
    "current": _CURRENT_STATE,
    "filter_only": ["l_pb", "l_pa"],
    "evidence_only": _EVIDENCE,
    "history": _CURRENT_STATE + _HISTORY,
    "history_uniform": _CURRENT_STATE + [f"u_{n}" for n in _HISTORY],
}
FORECAST_SETS = {
    "current": _CURRENT_FORECAST,
    "kernel_only": ["l_kn{h}"],
    "markov_only": ["l_mk{h}"],
    "front_distance": ["front_dist"],
    "front_wind_terrain": _FRONT,
    "combined": _CURRENT_FORECAST + [n for n in _FRONT if n not in _CURRENT_FORECAST],
}
TARGETS = ("burning", "affected", "new3", "new6")


def feature_names(target: str, variant: str) -> list[str]:
    if target.startswith("new"):
        return [n.format(h=target[3:]) for n in FORECAST_SETS[variant]]
    return STATE_SETS[variant]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _box_mean(a: np.ndarray, radius: int) -> np.ndarray:
    k = 2 * radius + 1
    total = np.cumsum(np.cumsum(np.pad(a, ((radius + 1, radius),) * 2, mode="edge"), 0), 1)
    return (total[k:, k:] - total[:-k, k:] - total[k:, :-k] + total[:-k, :-k]) / (k * k)


def _history(rec: Reconstruction, uniform: bool) -> dict[str, np.ndarray]:
    th = rec.packets
    cells = th["cell"].to_numpy(dtype=int)
    values = th["value"].to_numpy(dtype=float)
    r = np.ones(len(th)) if uniform else th["reliability"].to_numpy(dtype=float)

    def total(w):
        return np.bincount(cells, weights=w, minlength=GRID * GRID).reshape(GRID, GRID).astype(float)

    hot, n = total(r * (values >= 0.6)), total(r)
    age = np.full(GRID * GRID, 72.0)
    np.minimum.at(age, cells[values >= 0.6], (rec.step - th["event_step"].to_numpy())[values >= 0.6])
    out = {
        "hot_w": np.minimum(hot, 4.0), "cold_w": np.minimum(total(r * (values < 0.2)), 4.0),
        "mean_ever": total(r * values) / np.maximum(n, 1e-9),
        "hotfrac1": _box_mean(hot, 1) / np.maximum(_box_mean(n, 1), 1e-9),
        "hotfrac3": _box_mean(hot, 3) / np.maximum(_box_mean(n, 3), 1e-9),
        "hot_age": np.log1p(age).reshape(GRID, GRID),
    }
    return {f"u_{k}": v for k, v in out.items()} if uniform else out


def _front(rec: Reconstruction, static: StaticContext) -> dict[str, np.ndarray]:
    """Distance to the estimated fire and exposure to it from upwind."""
    front = np.argwhere(rec.p_affected >= 0.5)
    if not len(front):
        front = np.argwhere(rec.p_affected >= rec.p_affected.max())
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    nearest = np.full((GRID, GRID), np.inf)
    for part in np.array_split(front, max(1, len(front) // 256)):
        d = np.min((yy[..., None] - part[:, 0]) ** 2 + (xx[..., None] - part[:, 1]) ** 2, axis=-1)
        nearest = np.minimum(nearest, d)

    speed = float(np.hypot(*rec.wind))
    east, north = (rec.wind / speed) if speed > 0 else (0.0, 0.0)
    burn, aff = np.zeros((GRID, GRID)), np.zeros((GRID, GRID))
    for k in range(1, 9):
        dy, dx = int(round(north * k)), int(round(east * k))  # source is k cells upwind
        burn += shift(rec.p_burning, dy, dx) / k
        aff += shift(rec.p_affected, dy, dx) / k
    dy, dx = int(round(north)), int(round(east))
    rise = (static.elevation - shift(static.elevation, dy, dx)) / CELL_M
    edge = shift(np.ones((GRID, GRID)), dy, dx) > 0  # no slope across the grid boundary
    return {
        "front_dist": np.log1p(np.sqrt(nearest)), "upwind_burn": burn, "upwind_aff": aff,
        "fuel": static.fuel, "dryness": 1.0 - static.moisture,
        "slope_wind": np.where(edge, rise, 0.0),
    }


def feature_bank(rec: Reconstruction, markov: dict, kernel: dict, static: StaticContext) -> dict[str, np.ndarray]:
    heat = np.where(rec.observed, rec.heat, 0.0)
    w = np.where(rec.observed, rec.weight, 0.0)

    def near(radius):
        return _box_mean(heat * w, radius) / np.maximum(_box_mean(w, radius), 1e-9)

    bank = {
        "l_pb": _logit(rec.p_burning), "l_pa": _logit(rec.p_affected),
        "pb3": _box_mean(rec.p_burning, 1), "pa3": _box_mean(rec.p_affected, 1),
        "pa7": _box_mean(rec.p_affected, 3), "pb5": _box_mean(rec.p_burning, 2),
        "pa5": _box_mean(rec.p_affected, 2), "heat": heat, "observed": rec.observed.astype(float),
        "weight": np.minimum(w, 3.0), "near1": near(1), "near3": near(3),
        "step": np.full((GRID, GRID), rec.step / 72.0),
    }
    for h in HORIZONS:
        bank[f"l_mk{h}"] = _logit(markov[h])
        bank[f"l_kn{h}"] = _logit(kernel[h])
        bank[f"kn{h}_5"] = _box_mean(kernel[h], 2)
    bank |= _history(rec, False) | _history(rec, True) | _front(rec, static)
    return bank


def design(bank: dict, names: list[str]) -> np.ndarray:
    return np.column_stack([bank[n].ravel() for n in names])
