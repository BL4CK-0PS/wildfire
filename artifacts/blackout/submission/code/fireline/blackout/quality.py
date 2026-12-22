"""Transparent, causal packet reliability: uses only the packets passed in.

reliability = source_reliability x spatial_consistency x quality_hint factor
Disagreeing packets are down-weighted, never discarded.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .schemas import GRID


def _neighbour_medians(th: pd.DataFrame):
    """Median of other readings within a 3x3 neighbourhood and +/-1 step, and their count."""
    cells, steps, values = th["cell"].tolist(), th["event_step"].tolist(), th["value"].tolist()
    index = defaultdict(list)
    for i, (c, s) in enumerate(zip(cells, steps)):
        index[(c, s)].append(i)
    med, count = np.full(len(th), np.nan), np.zeros(len(th), dtype=int)
    for i, (c, s) in enumerate(zip(cells, steps)):
        y, x = divmod(c, GRID)
        near = []
        for yy in range(max(0, y - 1), min(GRID, y + 2)):
            for xx in range(max(0, x - 1), min(GRID, x + 2)):
                for ds in (-1, 0, 1):
                    near += [values[j] for j in index.get((yy * GRID + xx, s + ds), ()) if j != i]
        if near:
            med[i], count[i] = float(np.median(near)), len(near)
    return med, count


def source_reliability(th: pd.DataFrame, med: np.ndarray, count: np.ndarray) -> dict[str, float]:
    """Smoothed fraction of a source's readings that agree with their neighbours (prior 0.8)."""
    checked = count >= 2
    agree = checked & (np.abs(th["value"].to_numpy() - med) < 0.3)
    source = th["source_id"].to_numpy()
    return {s: float((agree[source == s].sum() + 8) / (checked[source == s].sum() + 10))
            for s in sorted(set(source))}


def packet_reliability(th: pd.DataFrame) -> pd.DataFrame:
    """Add `reliability` and `n_support` columns."""
    out = th.copy()
    if out.empty:
        return out.assign(reliability=[], n_support=[])
    med, count = _neighbour_medians(out)
    by_source = source_reliability(out, med, count)
    consistency = np.where(count > 0, 0.5 + 0.5 * (1 - np.abs(out["value"].to_numpy() - med)), 0.85)
    r = out["source_id"].map(by_source).to_numpy() * consistency
    r = r * (0.8 + 0.2 * out["quality_hint"].to_numpy())
    out["reliability"] = np.clip(r, 0.05, 0.97)
    out["n_support"] = count
    return out
