"""Development-time fitting on CAL01 only: sensor model, filter parameters, output calibrators."""

from __future__ import annotations

import itertools
from dataclasses import asdict

import numpy as np

from .evaluation import TRUTH_SCENARIO, aggregate, load_truth, score_checkpoint
from .features import TARGETS, design, feature_bank, feature_names
from .forecasting import markov_forecast
from .packet_store import PacketStore
from .pipeline import assemble, run_model
from .probability import apply_logistic, fit_logistic, fit_post
from .quality import packet_reliability
from .reconstruction import StaticContext, reconstruct
from .schemas import BIN_EDGES, DEFAULT_SENSOR, MODEL_VERSION, BlackoutConfig

FILTER_GRID = {"spread_scale": (0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.7, 1.0), "burn_steps": (3.0, 4.0, 6.0, 12.0, 24.0),
               "prior_floor": (0.02, 0.1, 0.25)}
MIN_SENSOR_SAMPLES = 30


def fit_sensor(store: PacketStore, truth: dict) -> dict:
    packets = store.view(TRUTH_SCENARIO, 10**9).thermal
    values = {name: [] for name in DEFAULT_SENSOR}
    for step, t in truth.items():
        now = packets[packets["event_step"] == step]
        cells, v = now["cell"].to_numpy(), now["value"].to_numpy()
        burning, affected = t["burning_now"][cells] == 1, t["affected_now"][cells] == 1
        values["unaffected"] += list(v[~affected])
        values["burning"] += list(v[burning])
        values["burnt"] += list(v[affected & ~burning])
    out = {}
    for name, v in values.items():
        if len(v) < MIN_SENSOR_SAMPLES:
            out[name] = list(DEFAULT_SENSOR[name])
            continue
        counts = np.histogram(v, bins=BIN_EDGES)[0] + 1.0
        out[name] = [float(c) for c in counts / counts.sum()]
    return out


def _fit_filter(views, static, truth, sensor, cfg) -> dict:
    def loss(params):
        trial = BlackoutConfig(**{**asdict(cfg), **params})
        total = 0.0
        for step, (view, packets) in views.items():
            rec = reconstruct(view, static, trial, sensor, packets)
            t, m = truth[step], truth[step]["burnable"]
            for p, y in ((rec.p_burning, "burning_now"), (rec.p_affected, "affected_now"),
                         (markov_forecast(rec, static, trial)[6], "new_affected_6")):
                total += float(np.mean((p.ravel()[m] - t[y][m]) ** 2))
        return total

    candidates = [dict(zip(FILTER_GRID, combo)) for combo in itertools.product(*FILTER_GRID.values())]
    return min(candidates, key=loss)


LABELS = {"burning": "burning_now", "affected": "affected_now",
          "new3": "new_affected_3", "new6": "new_affected_6"}
CURRENT_CHOICE = {t: {"variant": "current", "post": "none"} for t in TARGETS}


def prepare(data_dir, static: StaticContext, cfg: BlackoutConfig, exclude_steps=()):
    """Fit sensor and filter on the allowed checkpoints; build features for ALL checkpoints.

    Labels of excluded checkpoints influence nothing returned except `truth` itself.
    """
    store = PacketStore.load(data_dir)
    everything = load_truth(data_dir)
    fit_truth = {s: t for s, t in everything.items() if s not in set(exclude_steps)}
    views = {s: store.view(TRUTH_SCENARIO, s) for s in sorted(everything)}
    packets = {s: packet_reliability(v.thermal) for s, v in views.items()}
    sensor = fit_sensor(store, fit_truth)
    params = _fit_filter({s: (views[s], packets[s]) for s in sorted(fit_truth)},
                         static, fit_truth, sensor, cfg)
    base = {"sensor": sensor, "filter": params}
    runs = {s: run_model(v, static, base, cfg) for s, v in views.items()}
    banks = {s: feature_bank(*runs[s], static) for s in runs}
    return base, runs, banks, everything


def training_rows(banks, truth, steps, target, names):
    X, y = [], []
    for s in steps:
        t = truth[s]
        mask = t["burnable"]
        if target.startswith("new"):  # conditional model: P(affected within h | unaffected now)
            mask = mask & (t["affected_now"] == 0)
        X.append(design(banks[s], names)[mask])
        y.append(t[LABELS[target]][mask])
    return np.vstack(X), np.concatenate(y)


def fit_target(banks, truth, steps, target: str, variant: str, post: str) -> dict:
    """Logistic model; post-calibration is fitted on inner held-out-checkpoint predictions."""
    names = feature_names(target, variant)
    model = fit_logistic(*training_rows(banks, truth, steps, target, names))
    model |= {"features": names, "variant": variant, "post": {"type": "none"}}
    if post != "none" and len(steps) >= 2:
        scores, labels = [], []
        for held in steps:
            inner = fit_logistic(*training_rows(banks, truth, [s for s in steps if s != held], target, names))
            X, y = training_rows(banks, truth, [held], target, names)
            scores.append(apply_logistic(inner, X))
            labels.append(y)
        model["post"] = fit_post(post, np.concatenate(scores), np.concatenate(labels))
    return model


def fit_calibration(data_dir, static: StaticContext, cfg: BlackoutConfig,
                    scenario_id: str = TRUTH_SCENARIO, exclude_steps=(), choice: dict | None = None) -> dict:
    if scenario_id != TRUTH_SCENARIO:
        raise ValueError(f"Calibration is only permitted on {TRUTH_SCENARIO}, not {scenario_id}")
    choice = choice or CURRENT_CHOICE
    base, runs, banks, everything = prepare(data_dir, static, cfg, exclude_steps)
    steps = [s for s in sorted(everything) if s not in set(exclude_steps)]
    truth = {s: everything[s] for s in steps}
    return build(static, cfg, base, runs, banks, truth, steps, choice)


def build(static, cfg, base, runs, banks, truth, steps, choice) -> dict:
    """Fit the output models and decision thresholds on `steps` from prepared features."""
    cal = {"model_version": MODEL_VERSION, "scenario_id": TRUTH_SCENARIO, "fit_steps": list(steps), **base,
           "models": {t: fit_target(banks, truth, steps, t, **choice[t]) for t in TARGETS}}
    preds = {s: assemble(*runs[s], static, cal) for s in steps}
    cal["thresholds"] = {}
    for name in ("burning", "affected", "new30", "new60"):
        cal["thresholds"][name] = max(
            (round(float(th), 2) for th in np.arange(0.02, 0.96, 0.02)),
            key=lambda th: np.mean([score_checkpoint(preds[s], truth[s], {name: th})[f"{name}_f1"]
                                    for s in preds]))
    return cal


def leave_one_checkpoint_out(data_dir, static: StaticContext, cfg: BlackoutConfig) -> dict:
    """Refit without one checkpoint's labels, score that checkpoint. Same fire, so optimistic."""
    store = PacketStore.load(data_dir)
    rows = []
    for step, t in sorted(load_truth(data_dir).items()):
        cal = fit_calibration(data_dir, static, cfg, exclude_steps=(step,))
        view = store.view(TRUTH_SCENARIO, step)
        pred = assemble(*run_model(view, static, cal, cfg), static, cal)
        rows.append({"model": "blackout_loco", "scenario_id": TRUTH_SCENARIO, "cutoff_step": step,
                     **score_checkpoint(pred, t, cal["thresholds"])})
    return {"per_checkpoint": rows, "aggregate": aggregate(rows)}
