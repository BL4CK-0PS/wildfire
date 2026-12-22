"""Scores SAVED predictions against CAL01 truth. Never imported by inference modules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..intelligence.risk import _ece
from .pipeline import BASELINES, write_json
from .schemas import CELL_M, N_CELLS

TARGETS = {"burning": ("p_burning_now", "burning_now"), "affected": ("p_affected_now", "affected_now"),
           "new30": ("p_new_affected_30m", "new_affected_3"), "new60": ("p_new_affected_60m", "new_affected_6")}
TRUTH_SCENARIO = "CAL01"


class TamperedRunError(RuntimeError):
    """A saved artifact no longer matches its recorded SHA-256."""


def load_truth(data_dir) -> dict[int, dict[str, np.ndarray]]:
    df = pd.read_csv(Path(data_dir) / "calibration_truth.csv")
    df = df[df["scenario_id"] == TRUTH_SCENARIO].assign(cell=lambda d: d["cell_id"].str[1:].astype(int))
    out = {}
    for step, part in df.groupby("cutoff_step"):
        part = part.sort_values("cell")
        if len(part) != N_CELLS:
            raise ValueError(f"truth at step {step} has {len(part)} cells")
        out[int(step)] = {c: part[c].to_numpy() for _, c in TARGETS.values()}
        out[int(step)]["burnable"] = part["burnable"].to_numpy() == 1
    return out


def _spatial_error_m(pred: np.ndarray, true: np.ndarray):
    a, b = (np.argwhere(m.reshape(64, 64)).astype(float) for m in (pred, true))
    if not len(a) or not len(b):
        return None
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    return float(0.5 * (d.min(1).mean() + d.min(0).mean()) * CELL_M)


def score(p: np.ndarray, y: np.ndarray, mask: np.ndarray, threshold: float) -> dict:
    positive = (p >= threshold) & mask
    true = (y == 1) & mask
    tp = int((positive & true).sum())
    precision = tp / positive.sum() if positive.sum() else 0.0
    recall = tp / true.sum() if true.sum() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"brier": float(np.mean((p[mask] - y[mask]) ** 2)), "precision": float(precision),
            "recall": float(recall), "f1": float(f1), "ece": _ece(y[mask], p[mask]),
            "spatial_error_m": _spatial_error_m(positive, true)}


def score_checkpoint(pred, truth: dict, thresholds: dict | None = None) -> dict:
    row = {}
    for name, (p_col, y_col) in TARGETS.items():
        s = score(np.asarray(pred[p_col], float), truth[y_col].astype(float), truth["burnable"],
                  (thresholds or {}).get(name, 0.5))
        row.update({f"{name}_{k}": v for k, v in s.items()})
    return row


def _diagnostics(pred: pd.DataFrame, truth: dict, threshold: float) -> dict:
    """Affected-state quality by evidence condition, and confidence against realised accuracy."""
    mask = truth["burnable"]
    p, y = pred["p_affected_now"].to_numpy(), truth["affected_now"]
    error = (p - y) ** 2
    correct = (p >= threshold) == (y == 1)
    agreement = pred["source_agreement"].to_numpy()

    def mean(values, sel):
        return float(values[sel & mask].mean()) if (sel & mask).any() else None

    observed = pred["observed"].to_numpy() == 1
    conflict = np.nan_to_num(agreement, nan=1.0) < 0.6
    bins = np.clip((pred["confidence"].to_numpy() * 5).astype(int), 0, 4)
    return {
        "coverage_ever": float(observed[mask].mean()),
        "affected_brier_observed": mean(error, observed),
        "affected_brier_unobserved": mean(error, ~observed),
        "affected_brier_conflicting": mean(error, conflict),
        "affected_brier_not_conflicting": mean(error, ~conflict),
        "confidence_bins": [{"confidence": f"{i / 5:.1f}-{(i + 1) / 5:.1f}",
                             "cells": int(((bins == i) & mask).sum()),
                             "accuracy": mean(correct.astype(float), bins == i)} for i in range(5)],
    }


def aggregate(rows: list[dict]) -> dict:
    """Unweighted mean over checkpoints, plus the worst checkpoint so none is hidden."""
    out: dict = {}
    for model in sorted({r["model"] for r in rows}):
        part = [r for r in rows if r["model"] == model]
        out[model] = {}
        for key in part[0]:
            if key in ("model", "scenario_id", "cutoff_step"):
                continue
            values = [r[key] for r in part if r[key] is not None]
            out[model][key] = float(np.mean(values)) if values else None
            if values and key.endswith(("_brier", "_f1")):
                out[model][f"{key}_worst"] = float((max if key.endswith("_brier") else min)(values))
    return out


def verify_run(run_dir: Path) -> dict:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    for rel, digest in manifest["artifacts"].items():
        path = run_dir / rel
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise TamperedRunError(f"{rel} does not match the manifest")
    return manifest


def evaluate_run(run_dir, data_dir) -> dict:
    run_dir = Path(run_dir)
    manifest = verify_run(run_dir)  # predictions must be saved and intact before truth is read
    calibration = json.loads((run_dir / "calibration.json").read_text(encoding="utf-8"))
    truth = load_truth(data_dir)
    rows, diagnostics = [], []
    for step, t in sorted(truth.items()):
        tag = f"{TRUTH_SCENARIO}_t{step:03d}.csv"
        if f"predictions/{tag}" not in manifest["artifacts"]:
            continue
        # Constant guess at the true base rate (uses truth): the bar a forecast must beat.
        reference = {p_col: np.full(N_CELLS, t[y_col][t["burnable"]].mean())
                     for p_col, y_col in TARGETS.values()}
        rows.append({"model": "base_rate_reference", "scenario_id": TRUTH_SCENARIO, "cutoff_step": step,
                     **score_checkpoint(reference, t)})
        for model in ("blackout", *BASELINES):
            path = run_dir / ("predictions" if model == "blackout" else f"baselines/{model}") / tag
            pred = pd.read_csv(path)
            thresholds = calibration.get("thresholds") if model == "blackout" else None
            rows.append({"model": model, "scenario_id": TRUTH_SCENARIO, "cutoff_step": step,
                         **score_checkpoint(pred, t, thresholds)})
            if model == "blackout":
                diagnostics.append({"cutoff_step": step, **_diagnostics(
                    pred, t, (thresholds or {}).get("affected", 0.5))})
    if not rows:
        raise ValueError(f"{run_dir} holds no {TRUTH_SCENARIO} predictions to score")
    report = {
        "note": "Synthetic benchmark, one calibration scenario. Calibrated models were fitted on "
                "these checkpoints: treat as in-sample.",
        "per_checkpoint": rows, "aggregate": aggregate(rows), "diagnostics": diagnostics,
    }
    write_json(run_dir / "metrics.json", report)
    write_json(run_dir / "metrics_manifest.json", {
        "metrics.json": hashlib.sha256((run_dir / "metrics.json").read_bytes()).hexdigest(),
        "scored_manifest": hashlib.sha256((run_dir / "manifest.json").read_bytes()).hexdigest(),
    })
    return report
