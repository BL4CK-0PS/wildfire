"""Evaluate FIRELINE on the organisers' core dataset: python scripts/core_benchmark.py [RUNS]

Cleans core_reference/*.csv, cross-validates the ignition model on unseen fires, and compares
policies under identical terrain, ignition, hourly wind and random seed. Needs no network.
Writes artifacts/core_benchmark.json.
"""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fireline.blackout.reconstruction import StaticContext  # noqa: E402
from fireline.intelligence.risk import LogisticRiskModel  # noqa: E402
from fireline.kernel import SimulationKernel  # noqa: E402
from fireline.models import Scenario  # noqa: E402

DATA = ROOT / "PS1_THE_BLACKOUT_Wind_Shift_Datasets"
REF = DATA / "core_reference"
POLICIES = ("freeburn", "greedy", "risk_aware")
TICKS, TICKS_PER_HOUR = 48, 6
CONDITIONS = {"as recorded": (1.0, 1.0), "wind +50%": (1.5, 1.0), "40% drier": (1.0, 0.6), "both": (1.5, 0.6)}


def audit() -> dict:
    t, w, h = (pd.read_csv(REF / f"{n}.csv") for n in ("terrain", "weather", "historical_transitions"))
    return {
        "terrain": {"rows": len(t), "duplicate_cells": int(t.duplicated("cell_id").sum()),
                    "elevation_in_feet": int((t["elevation_unit"] == "ft").sum()),
                    "invalid_fuel": int((~t["fuel_density"].between(0, 1)).sum()),
                    "missing_moisture": int(t["fuel_moisture"].isna().sum()), "clean_cells": int(t["cell_id"].nunique())},
        "weather": {"rows": len(w), "duplicates": int(w.duplicated().sum()),
                    "speed_in_kmh": int((w["speed_unit"] == "km/h").sum()), "missing_wind": int(w["wind_speed"].isna().sum())},
        "transitions": {"rows": len(h), "duplicates": int(h.duplicated().sum()),
                        "missing_moisture": int(h["moisture"].isna().sum())},
    }


def hourly_wind() -> np.ndarray:
    """(24, 2) median east/north wind in m/s, direction the wind blows TOWARD."""
    w = pd.read_csv(REF / "weather.csv").drop_duplicates().dropna(subset=["wind_speed", "wind_from_deg"])
    speed = np.where(w["speed_unit"] == "km/h", w["wind_speed"] / 3.6, w["wind_speed"])
    rad = np.radians(w["wind_from_deg"])
    uv = pd.DataFrame({"hour": w["hour"], "u": -speed * np.sin(rad), "v": -speed * np.cos(rad)})
    return uv.groupby("hour").median().reindex(range(24)).interpolate().to_numpy()


def roc_auc(y, p) -> float:
    ranks = pd.Series(p).rank().to_numpy()
    pos = y.sum()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos)))


def average_precision(y, p) -> float:
    hit = y[np.argsort(-p, kind="stable")]
    return float((np.cumsum(hit) / np.arange(1, len(hit) + 1))[hit == 1].mean())


def validate_model(folds: int = 5) -> dict:
    """Out-of-fold scores with whole fires held out, so no fire is in both train and test."""
    h = pd.read_csv(REF / "historical_transitions.csv").drop_duplicates().dropna()
    names = ["fuel density", "fuel moisture", "slope", "wind toward cell", "distance"]
    X = np.column_stack([h["fuel_density"], h["moisture"], h["slope_deg"], h["wind_toward_target_ms"], h["distance_m"] / 100])
    y, fire = h["ignited_next_step"].to_numpy(), h["scenario_id"].to_numpy()
    fold = np.random.default_rng(0).permutation(np.unique(fire).size) % folds
    fold = fold[np.searchsorted(np.unique(fire), fire)]
    p, base, aucs = np.zeros(len(y)), np.zeros(len(y)), []
    for k in range(folds):
        test = fold == k
        p[test] = LogisticRiskModel(l2=1e-3, lr=0.5, epochs=600).fit(X[~test], y[~test]).predict_proba(X[test])
        base[test] = y[~test].mean()
        aucs.append(roc_auc(y[test], p[test]))
    edges = np.quantile(p, np.linspace(0, 1, 11))
    bins = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
    importance = {}
    rng = np.random.default_rng(1)
    full = LogisticRiskModel(l2=1e-3, lr=0.5, epochs=600).fit(X, y)
    whole = roc_auc(y, full.predict_proba(X))
    for i, name in enumerate(names):
        shuffled = X.copy()
        shuffled[:, i] = rng.permutation(shuffled[:, i])
        importance[name] = round(whole - roc_auc(y, full.predict_proba(shuffled)), 4)
    return {"records": len(y), "fires": int(np.unique(fire).size), "folds": folds, "base_rate": round(float(y.mean()), 4),
            "roc_auc": round(roc_auc(y, p), 4), "roc_auc_by_fold": [round(a, 4) for a in aucs],
            "average_precision": round(average_precision(y, p), 4),
            "brier": round(float(np.mean((p - y) ** 2)), 4), "brier_base_rate": round(float(np.mean((base - y) ** 2)), 4),
            "calibration": [[round(float(p[bins == b].mean()), 4), round(float(y[bins == b].mean()), 4)] for b in range(10)],
            "auc_drop_when_shuffled": importance}


@lru_cache(maxsize=1)
def load_grid():
    # Core data counts rows northward; the engine's row 0 is north.
    s = StaticContext.load(DATA)
    return tuple(np.flipud(g) for g in (np.where(s.burnable, s.fuel, 0.0), s.moisture, s.elevation))


def one_case(job: tuple[int, float, float]) -> dict:
    seed, wind_scale, moisture_scale = job
    fuel, moisture, elevation = load_grid()
    moisture = moisture * moisture_scale
    wind = hourly_wind() * wind_scale
    rng = np.random.default_rng([2026, seed])
    cells = np.argwhere(fuel[12:52, 12:52] > 0.2) + 12
    r, c = (int(v) for v in cells[rng.integers(len(cells))])
    hour = int(rng.integers(24))
    u, v = wind[hour]
    e, n = np.array([u, v]) / max(1e-6, math.hypot(u, v))
    clip = lambda x: int(np.clip(round(x), 1, 62))  # noqa: E731
    assets = tuple((clip(r - n * d + e * s), clip(c + e * d + n * s)) for d, s in ((14, 0), (18, 8), (18, -8)))
    scenario = Scenario(seed=seed, steps=TICKS, wind_u=float(u), wind_v=float(v), moisture=float(moisture.mean()),
                        ignitions=((r, c),), assets=assets, elevation=tuple(map(tuple, elevation)), fuel=tuple(map(tuple, fuel)))
    out = {"seed": seed, "ignition": [r, c], "start_hour": hour}
    for policy in POLICIES:
        k = SimulationKernel(scenario)
        k.state.moisture[:] = np.clip(moisture, 0.05, 0.9)
        contained, burned = None, []
        for tick in range(TICKS):
            k.state.wind_u[:], k.state.wind_v[:] = wind[(hour + tick // TICKS_PER_HOUR) % 24]
            m = k.step(policy=policy).metrics
            burned.append(m.burned_area_ha)
            if contained is None and m.active_cells == 0:
                contained = (tick + 1) * 10
        units = k.state.units
        out[policy] = {"burned_ha": m.burned_area_ha, "assets": m.asset_survival, "contained_min": contained,
                       "drops": m.resource_drops, "firebreaks": m.firebreaks_built,
                       "resource_used": round(sum(x.resource_used for x in units), 1),
                       "travel_km": round(sum(x.travel_distance for x in units) * 0.1, 2), "curve": burned}
    return out


def summarise(cases: list[dict]) -> dict:
    rng = np.random.default_rng(3)
    pick = rng.integers(len(cases), size=(4000, len(cases)))
    get = lambda p, k: np.array([c[p][k] for c in cases], dtype=float)  # noqa: E731
    out = {}
    for p in POLICIES:
        times = [c[p]["contained_min"] for c in cases]
        done = [t for t in times if t is not None]
        out[p] = {k: round(float(get(p, k).mean()), 2) for k in ("burned_ha", "assets", "drops", "firebreaks", "resource_used", "travel_km")}
        out[p] |= {"contained_runs": len(done), "median_contained_min": float(np.median(done)) if done else None,
                   # runs still burning count as the full 8 h, so the mean is a lower bound
                   "mean_burning_min": round(float(np.mean([t or TICKS * 10 for t in times])), 1),
                   "mean_curve": np.round(np.mean([c[p]["curve"] for c in cases], axis=0), 1).tolist()}
        for other in POLICIES:
            if other != p and p != "freeburn":
                a, b = get(p, "burned_ha"), get(other, "burned_ha")
                ratio = 1 - a[pick].mean(1) / b[pick].mean(1)
                out[p][f"less_burned_than_{other}_pct"] = [round(100 * (1 - a.mean() / b.mean()), 1),
                                                           *np.round(100 * np.quantile(ratio, [0.025, 0.975]), 1).tolist()]
                out[p][f"better_worse_than_{other}"] = [int((a < b).sum()), int((a > b).sum())]
    return out


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    with ProcessPoolExecutor(4) as pool:
        model = pool.submit(validate_model)
        cases = list(pool.map(one_case, [(i, 1.0, 1.0) for i in range(runs)], chunksize=5))
        harder = {name: summarise(list(pool.map(one_case, [(i, *scale) for i in range(max(20, runs // 3))], chunksize=5)))
                  for name, scale in CONDITIONS.items()}
        for policies in harder.values():
            for row in policies.values():
                row.pop("mean_curve")
        report = {"runs": runs, "hours": TICKS / TICKS_PER_HOUR, "audit": audit(), "model": model.result(),
                  "policies": summarise(cases), "conditions": harder, "cases": [{**c, **{p: {k: v for k, v in c[p].items() if k != "curve"} for p in POLICIES}} for c in cases]}
    (ROOT / "artifacts" / "core_benchmark.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=1))
