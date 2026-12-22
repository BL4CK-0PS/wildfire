"""Multi-head classification, calibration, imbalance, and slice metrics."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from .target_encoder import HEAD_SIZES


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n = len(y_true)
    if n == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "per_class": {}, "confusion_matrix": []}

    acc = float((y_true == y_pred).mean())
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    f1s: list[float] = []
    per_class: dict[str, dict[str, float]] = {}
    present_classes = set(int(x) for x in np.unique(y_true))
    for c in range(num_classes):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        if c in present_classes:
            f1s.append(f1)
            per_class[str(c)] = {
                "support": int(cm[c, :].sum()),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "present_class_count": len(present_classes),
        "class_distribution": {str(k): int(v) for k, v in sorted(Counter(y_true.tolist()).items())},
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def compute_multihead_metrics(
    targets: dict[str, np.ndarray],
    preds: dict[str, np.ndarray],
    records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute overall + per-family + per-difficulty metrics across all heads."""
    out: dict[str, Any] = {"heads": {}}
    invalid_preds = 0
    total_preds = 0
    for head, n_cls in HEAD_SIZES.items():
        yt = targets[head]
        yp = preds[head]
        total_preds += len(yp)
        invalid_preds += int(((yp < 0) | (yp >= n_cls)).sum())
        out["heads"][head] = _classification_metrics(yt, yp, n_cls)

    out["invalid_prediction_rate"] = round(invalid_preds / max(1, total_preds), 5)

    # Slice breakdown on primary_sector & primary_task if records provided
    if records is not None and len(records) == len(targets["primary_sector"]):
        by_fam: dict[str, list[int]] = defaultdict(list)
        by_diff: dict[str, list[int]] = defaultdict(list)
        for i, rec in enumerate(records):
            prov = rec.get("provenance") or {}
            by_fam[str(prov.get("scenario_family", "unknown"))].append(i)
            by_diff[str(prov.get("difficulty", "unknown"))].append(i)

        out["by_family"] = {
            fam: {
                "n": len(idxs),
                "sector_acc": round(
                    float((targets["primary_sector"][idxs] == preds["primary_sector"][idxs]).mean()), 4
                ),
                "task_acc": round(
                    float((targets["primary_task"][idxs] == preds["primary_task"][idxs]).mean()), 4
                ),
            }
            for fam, idxs in sorted(by_fam.items())
        }
        out["by_difficulty"] = {
            diff: {
                "n": len(idxs),
                "sector_acc": round(
                    float((targets["primary_sector"][idxs] == preds["primary_sector"][idxs]).mean()), 4
                ),
                "task_acc": round(
                    float((targets["primary_task"][idxs] == preds["primary_task"][idxs]).mean()), 4
                ),
            }
            for diff, idxs in sorted(by_diff.items())
        }
    return out
