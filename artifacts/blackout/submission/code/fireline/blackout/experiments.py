"""CAL01-only Phase 2 experiments: variant selection, post-calibration and robustness.

Selection rule, fixed before looking at results: per target, the lowest mean Brier on the
held-out checkpoint (leave-one-out), adopted only if forward-in-time Brier is not worse.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .calibration import CURRENT_CHOICE, build, fit_target, prepare
from .degrade import DEGRADATIONS, degrade
from .evaluation import TARGETS as SCORED, load_truth, score
from .features import FORECAST_SETS, STATE_SETS
from .packet_store import PacketStore
from .pipeline import _write_csv, apply_model, assemble, baseline_predictions, run_model, write_json
from .reconstruction import StaticContext
from .schemas import CELL_M, GRID, BlackoutConfig

SCORE_NAME = {"burning": "burning", "affected": "affected", "new3": "new30", "new6": "new60"}


def choose(scores: dict[str, dict], current: str = "current") -> str:
    base = scores[current]
    better = [v for v, s in scores.items()
              if v != current and s["loco"] < base["loco"] and s["forward"] <= base["forward"]]
    return min(better, key=lambda v: scores[v]["loco"]) if better else current


def make_folds(data_dir, static, cfg):
    """prepare() once per fold; every variant then reuses identical checkpoint inputs."""
    steps = sorted(load_truth(data_dir))
    plans = {("loco", s): [t for t in steps if t != s] for s in steps}
    plans |= {("forward", s): [t for t in steps if t < s] for s in steps[1:]}
    plans[("full", None)] = steps
    cache, folds = {}, {}
    for key, fit in plans.items():
        fit_key = tuple(fit)
        if fit_key not in cache:
            cache[fit_key] = prepare(data_dir, static, cfg, [t for t in steps if t not in fit])
        base, runs, banks, truth = cache[fit_key]
        folds[key] = {"fit": fit, "base": base, "runs": runs, "banks": banks, "truth": truth}
    return folds, steps


def _probability(fold, static, target, model, step, affected_model):
    """Joint probability over all cells, as the pipeline would emit it."""
    bank, burnable = fold["banks"][step], static.burnable.ravel()
    p = apply_model(model, bank)
    if target.startswith("new"):
        p = (1 - apply_model(affected_model, bank)) * p
    return np.where(burnable, p, 0.0)


def _threshold(fold, static, target, model, affected_model):
    truth, column = fold["truth"], SCORED[SCORE_NAME[target]][1]
    preds = {s: _probability(fold, static, target, model, s, affected_model) for s in fold["fit"]}
    grid = np.arange(0.02, 0.96, 0.02)
    return float(max(grid, key=lambda th: np.mean(
        [score(p, truth[s][column], truth[s]["burnable"], th)["f1"] for s, p in preds.items()])))


def _detail(p, truth_t, column, threshold) -> dict:
    y, mask = truth_t[column].astype(float), truth_t["burnable"]
    row = score(p, y, mask, threshold)
    q = np.clip(p[mask], 1e-6, 1 - 1e-6)
    row["log_loss"] = float(-np.mean(y[mask] * np.log(q) + (1 - y[mask]) * np.log(1 - q)))
    positive = (p >= threshold) & mask
    row["false_positives_unaffected"] = int((positive & (y == 0) & (truth_t["affected_now"] == 0)).sum())
    row["missed_cells"] = int((~positive & (y == 1) & mask).sum())
    return row


def _direction_error_deg(p, truth_t, column):
    """Angle between predicted and true new-spread centroids, seen from the current fire."""
    now = np.argwhere(truth_t["affected_now"].reshape(GRID, GRID) == 1)
    new = np.argwhere(truth_t[column].reshape(GRID, GRID) == 1)
    if not len(now) or not len(new) or p.sum() <= 0:
        return None
    centre = now.mean(0)
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    predicted = np.array([(yy.ravel() * p).sum(), (xx.ravel() * p).sum()]) / p.sum() - centre
    actual = new.mean(0) - centre
    norm = np.linalg.norm(predicted) * np.linalg.norm(actual)
    return float(np.degrees(np.arccos(np.clip(predicted @ actual / norm, -1, 1)))) if norm else None


def evaluate_variant(folds, steps, static, target, variant, post, affected_choice, keep_predictions=False):
    out = {"per_checkpoint": [], "predictions": {}}
    column = SCORED[SCORE_NAME[target]][1]
    for scheme in ("loco", "forward"):
        for step in steps:
            if (scheme, step) not in folds:
                continue
            fold = folds[(scheme, step)]
            fit, banks, truth = fold["fit"], fold["banks"], fold["truth"]
            model = fit_target(banks, truth, fit, target, variant, post)
            affected = fit_target(banks, truth, fit, "affected", **affected_choice) if target.startswith("new") else None
            p = _probability(fold, static, target, model, step, affected)
            row = _detail(p, truth[step], column, _threshold(fold, static, target, model, affected))
            if target.startswith("new"):
                row["direction_error_deg"] = _direction_error_deg(p, truth[step], column)
            out["per_checkpoint"].append({"scheme": scheme, "cutoff_step": step, **row})
            if keep_predictions and scheme == "loco":
                out["predictions"][step] = p
    for scheme in ("loco", "forward"):
        part = [r for r in out["per_checkpoint"] if r["scheme"] == scheme]
        out[scheme] = float(np.mean([r["brier"] for r in part]))
        out[f"{scheme}_mean"] = {k: (float(np.mean([r[k] for r in part if r[k] is not None]))
                                     if any(r[k] is not None for r in part) else None)
                                 for k in part[0] if k not in ("scheme", "cutoff_step")}
    return out


def _block_bootstrap(a: dict, b: dict, truth, column, draws: int = 2000) -> dict:
    """CI of mean Brier(a) - Brier(b), resampling 8x8 spatial blocks within checkpoints."""
    y_i, x_i = np.divmod(np.arange(GRID * GRID), GRID)
    block = (y_i // 8) * 8 + x_i // 8
    sums, counts = [], []
    for step in a:
        mask = truth[step]["burnable"]
        diff = (a[step] - truth[step][column]) ** 2 - (b[step] - truth[step][column]) ** 2
        sums.append(np.bincount(block[mask], weights=diff[mask], minlength=64))
        counts.append(np.bincount(block[mask], minlength=64))
    sums, counts = np.concatenate(sums), np.concatenate(counts)
    pick = np.random.default_rng(0).integers(0, len(sums), (draws, len(sums)))
    values = sums[pick].sum(1) / counts[pick].sum(1)
    return {"mean_difference": float(sums.sum() / counts.sum()),
            "ci95": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]}


def select(folds, steps, static) -> tuple[dict, dict]:
    """Stage 1: current-state targets. Stage 2: forecasts, using the chosen affected model."""
    choice, report = dict(CURRENT_CHOICE), {}
    for target in ("affected", "burning", "new3", "new6"):
        sets = FORECAST_SETS if target.startswith("new") else STATE_SETS
        results = {v: evaluate_variant(folds, steps, static, target, v, "none", choice["affected"], True)
                   for v in sets}
        variant = choose(results)
        posts = {"none": results[variant]}
        posts |= {k: evaluate_variant(folds, steps, static, target, variant, k, choice["affected"], True)
                  for k in ("temperature", "isotonic")}
        post = choose(posts, "none")
        choice[target] = {"variant": variant, "post": post}
        column = SCORED[SCORE_NAME[target]][1]
        truth = folds[("full", None)]["truth"]
        report[target] = {
            "variants": {v: {k: r[k] for k in ("loco", "forward", "loco_mean", "forward_mean", "per_checkpoint")}
                         for v, r in results.items()},
            "post_calibration": {k: {"loco": r["loco"], "forward": r["forward"], "loco_mean": r["loco_mean"]}
                                 for k, r in posts.items()},
            "chosen": choice[target],
            "candidate_minus_current_brier": _block_bootstrap(
                posts[post]["predictions"], results["current"]["predictions"], truth, column),
        }
        print(f"{target}: chose {choice[target]}", flush=True)
    return choice, report


def raw_forecaster_scores(folds, steps, static) -> dict:
    """Uncalibrated kernel-ensemble and mean-field frequencies (not probabilities)."""
    out = {}
    for name, index in (("kernel_ensemble_raw", 2), ("markov_raw", 1)):
        for h, column in ((3, "new_affected_3"), (6, "new_affected_6")):
            rows = [_detail(np.where(static.burnable, folds[("loco", s)]["runs"][s][index][h], 0).ravel(),
                            folds[("loco", s)]["truth"][s], column, 0.5) for s in steps]
            out[f"{name}_{h * 10}m"] = {k: float(np.mean([r[k] for r in rows if r[k] is not None]))
                                        for k in ("brier", "ece", "recall", "false_positives_unaffected")}
    return out


def _fold_calibrations(folds, steps, static, cfg, choice) -> dict:
    out = {}
    for step in steps:
        f = folds[("loco", step)]
        out[step] = build(static, cfg, f["base"], f["runs"], f["banks"], f["truth"], f["fit"], choice)
    return out


def _summary(pred: dict, truth_t, thresholds, recent_window=6) -> dict:
    row = {}
    for name, (p_col, y_col) in SCORED.items():
        s = score(np.asarray(pred[p_col], float), truth_t[y_col].astype(float), truth_t["burnable"],
                  (thresholds or {}).get(name, 0.5))
        row |= {f"{name}_brier": s["brier"], f"{name}_f1": s["f1"], f"{name}_ece": s["ece"]}
    if "confidence" in pred:
        m = truth_t["burnable"]
        row["mean_confidence"] = float(pred["confidence"][m].mean())
        row["mean_uncertainty_30m"] = float(pred["uncertainty_30m"][m].mean())
        row["coverage_recent"] = float(np.mean(pred["freshness_steps"][m] <= recent_window))
    return row


def robustness(data_dir, static, cfg, folds, steps, choice) -> dict:
    """Each checkpoint is scored with models fitted without its labels."""
    store = PacketStore.load(data_dir)
    cals = {"current": _fold_calibrations(folds, steps, static, cfg, CURRENT_CHOICE),
            "candidate": _fold_calibrations(folds, steps, static, cfg, choice)}
    out = {}
    for name in (None, *DEGRADATIONS):
        rows: dict[str, list] = {}
        for step in steps:
            view = store.view("CAL01", step)
            if name:
                view = degrade(view, name, cfg.seed)
            truth = folds[("loco", step)]["truth"][step]
            runs = run_model(view, static, cals["current"][step], cfg)
            for model, cal in cals.items():
                pred = assemble(*runs, static, cal[step])
                rows.setdefault(model, []).append(_summary(pred, truth, cal[step]["thresholds"]))
            baselines = baseline_predictions(view, static, cfg)
            for model in ("thermal_threshold", "reliability_fusion"):
                rows.setdefault(model, []).append(_summary(baselines[model], truth, None))
        out[name or "clean"] = {model: {k: float(np.mean([r[k] for r in part])) for k in part[0]}
                                | {"per_checkpoint": dict(zip(map(str, steps), part))}
                                for model, part in rows.items()}
        print(f"robustness {name or 'clean'} done", flush=True)
    return out


def save_loco_predictions(folds, steps, static, cfg, choice, out: Path) -> None:
    for model, pick in (("current", CURRENT_CHOICE), ("candidate", choice)):
        for step, cal in _fold_calibrations(folds, steps, static, cfg, pick).items():
            _write_csv(out / "loco_predictions" / model / f"CAL01_t{step:03d}.csv",
                       assemble(*folds[("loco", step)]["runs"][step], static, cal))


def run_experiments(data_dir, out, cfg: BlackoutConfig) -> dict:
    out = Path(out)
    static = StaticContext.load(data_dir)
    folds, steps = make_folds(data_dir, static, cfg)
    print("folds prepared", flush=True)
    choice, selection = select(folds, steps, static)
    write_json(out / "selection.json", {"choice": choice, "targets": selection,
                                        "raw_forecasters": raw_forecaster_scores(folds, steps, static),
                                        "cell_size_m": CELL_M})
    save_loco_predictions(folds, steps, static, cfg, choice, out)
    full = folds[("full", None)]
    candidate = build(static, cfg, full["base"], full["runs"], full["banks"], full["truth"], full["fit"], choice)
    write_json(out / "candidate_calibration.json", candidate)
    write_json(out / "robustness.json", {
        "seed": cfg.seed, "degradations": DEGRADATIONS,
        "results": robustness(data_dir, static, cfg, folds, steps, choice)})
    return choice
