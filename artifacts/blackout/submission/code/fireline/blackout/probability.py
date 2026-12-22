"""Small calibrated-probability tools: logistic fit/apply plus monotone post-calibration.

Nothing here reads files; the caller supplies scores and labels.
"""

from __future__ import annotations

import numpy as np

from ..intelligence.risk import LogisticRiskModel


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_logistic(X: np.ndarray, y: np.ndarray) -> dict:
    m = LogisticRiskModel(l2=1e-3, lr=0.3, epochs=800).fit(X, y)
    return {"mean": m.mean.tolist(), "std": m.std.tolist(), "weights": m.weights.tolist(), "bias": m.bias}


def apply_logistic(model: dict, X: np.ndarray) -> np.ndarray:
    z = (X - np.asarray(model["mean"])) / np.asarray(model["std"]) @ np.asarray(model["weights"])
    return _sigmoid(z + model["bias"])


def _isotonic(p: np.ndarray, y: np.ndarray, bins: int = 60):
    """Pool-adjacent-violators over quantile bins; returns interpolation knots."""
    order = np.argsort(p, kind="mergesort")
    blocks: list[list[float]] = []  # [sum_p, sum_y, n]
    for part in np.array_split(order, min(bins, len(order))):
        blocks.append([float(p[part].sum()), float(y[part].sum()), float(len(part))])
        while len(blocks) > 1 and blocks[-2][1] / blocks[-2][2] >= blocks[-1][1] / blocks[-1][2]:
            top = blocks.pop()
            blocks[-1] = [a + b for a, b in zip(blocks[-1], top)]
    return [b[0] / b[2] for b in blocks], [b[1] / b[2] for b in blocks]


def fit_post(kind: str, p: np.ndarray, y: np.ndarray) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, float)
    if kind == "none":
        return {"type": "none"}
    if kind == "temperature":
        def loss(t):
            q = np.clip(_sigmoid(_logit(p) / t), 1e-9, 1 - 1e-9)
            return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

        return {"type": kind, "t": float(min(np.exp(np.linspace(np.log(0.25), np.log(4), 81)), key=loss))}
    if kind == "isotonic":
        x, fitted = _isotonic(p, y)
        return {"type": kind, "x": x, "y": fitted}
    raise ValueError(f"Unknown post-calibration {kind!r}")


def apply_post(post: dict | None, p: np.ndarray) -> np.ndarray:
    if not post or post["type"] == "none":
        return p
    if post["type"] == "temperature":
        return _sigmoid(_logit(p) / post["t"])
    return np.interp(p, post["x"], post["y"])
