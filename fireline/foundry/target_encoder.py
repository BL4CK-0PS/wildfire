"""Multi-head operational target encoder grounded in real teacher ActionPlans.

Heads:
- strategy (4 classes): StrategyMode enum from directive.strategy
- primary_sector (16 classes): S00..S33 sector targeted by teacher's highest-priority
  active action (suppress/firebreak/hold), so the model learns REAL spatial deployment!
- primary_task (5 classes): hold, move, suppress, firebreak, refill
- priority_asset_idx (5 classes): none, asset_0, asset_1, asset_2, asset_3
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..contracts import GRID_SIZE, StrategyMode
from .errors import TargetEncodingError

STRATEGIES: list[str] = [m.value for m in StrategyMode]
SECTORS: list[str] = [f"S{r}{c}" for r in range(4) for c in range(4)]
TASKS: list[str] = ["hold", "move", "suppress", "firebreak", "refill"]
ASSET_SLOTS: list[str] = ["none", "asset_0", "asset_1", "asset_2", "asset_3"]

HEAD_SIZES: dict[str, int] = {
    "strategy": len(STRATEGIES),
    "primary_sector": len(SECTORS),
    "primary_task": len(TASKS),
    "priority_asset_idx": len(ASSET_SLOTS),
}


def _coord_to_sector(row: int, col: int) -> str:
    step = GRID_SIZE // 4
    sr = max(0, min(3, int(row) // step))
    sc = max(0, min(3, int(col) // step))
    return f"S{sr}{sc}"


def _pick_primary_action(planned_actions: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not planned_actions:
        return None
    # Prefer suppress/firebreak/hold actions with highest resource_cost
    prio_rank = {"suppress": 3, "firebreak": 3, "hold": 2, "refill": 1, "move": 0}
    return max(
        planned_actions,
        key=lambda a: (
            prio_rank.get(str(a.get("task", "")).lower(), 0),
            float(a.get("resource_cost", 0.0)),
        ),
    )


def extract_raw_targets(rec: dict[str, Any]) -> dict[str, Any]:
    directive = rec.get("directive") or {}
    obs_ctx = (rec.get("observation") or {}).get("context") or {}
    planned = list(rec.get("planned_actions") or [])

    strategy = str(directive.get("strategy", "flank_containment"))
    if strategy not in STRATEGIES:
        raise TargetEncodingError(f"Unknown strategy '{strategy}'")

    primary = _pick_primary_action(planned)
    if primary is not None:
        raw_task = str(primary.get("task", "hold")).lower()
        primary_task = raw_task if raw_task in TASKS else "hold"
        tgt = primary.get("target")
        if isinstance(tgt, (list, tuple)) and len(tgt) == 2:
            primary_sector = _coord_to_sector(int(tgt[0]), int(tgt[1]))
            tr, tc = int(tgt[0]), int(tgt[1])
        else:
            # Fallback to highest-risk sector in observation
            secs = obs_ctx.get("sectors") or []
            primary_sector = (
                str(max(secs, key=lambda s: float(s.get("risk_score", 0.0)))["sector_id"])
                if secs
                else "S11"
            )
            tr, tc = None, None
    else:
        primary_task = "hold"
        secs = obs_ctx.get("sectors") or []
        primary_sector = (
            str(max(secs, key=lambda s: float(s.get("risk_score", 0.0)))["sector_id"])
            if secs
            else "S11"
        )
        tr, tc = None, None

    # Closest unburned asset to teacher's primary action target (within 20 cells)
    asset_label = "none"
    assets = list(obs_ctx.get("assets") or [])
    if tr is not None and tc is not None and assets:
        best_i, best_d = -1, 20.0
        for idx, a in enumerate(assets[:4]):
            if a.get("burned"):
                continue
            d = math.hypot(tr - int(a["row"]), tc - int(a["col"]))
            if d < best_d:
                best_d = d
                best_i = idx
        if best_i >= 0:
            asset_label = f"asset_{best_i}"

    return {
        "strategy": strategy,
        "primary_sector": primary_sector,
        "primary_task": primary_task,
        "priority_asset_label": asset_label,
    }


class TargetEncoder:
    """Stateless fixed-vocabulary target encoder/decoder matching FIRELINE contracts."""

    @staticmethod
    def encode_record(rec: dict[str, Any]) -> dict[str, int]:
        raw = extract_raw_targets(rec)
        return {
            "strategy": STRATEGIES.index(raw["strategy"]),
            "primary_sector": SECTORS.index(raw["primary_sector"]),
            "primary_task": TASKS.index(raw["primary_task"]),
            "priority_asset_idx": ASSET_SLOTS.index(raw["priority_asset_label"]),
        }

    @staticmethod
    def encode_records(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        encoded = [TargetEncoder.encode_record(r) for r in records]
        return {
            head: np.asarray([e[head] for e in encoded], dtype=np.int64)
            for head in HEAD_SIZES
        }

    @staticmethod
    def decode_logits(logits: dict[str, np.ndarray]) -> dict[str, Any]:
        """Decode single-sample numpy logits into typed strategy/sector/task/asset + confidence."""
        out: dict[str, Any] = {}
        vocab = {
            "strategy": STRATEGIES,
            "primary_sector": SECTORS,
            "primary_task": TASKS,
            "priority_asset_idx": ASSET_SLOTS,
        }
        confs: dict[str, float] = {}
        for head, classes in vocab.items():
            z = np.asarray(logits[head], dtype=np.float64).ravel()
            z = z - np.max(z)
            probs = np.exp(z) / np.sum(np.exp(z))
            idx = int(np.argmax(probs))
            out[head] = classes[idx]
            confs[head] = round(float(probs[idx]), 4)
        out["confidences"] = confs
        return out

    @staticmethod
    def config_dict() -> dict[str, Any]:
        return {
            "strategies": STRATEGIES,
            "sectors": SECTORS,
            "tasks": TASKS,
            "asset_slots": ASSET_SLOTS,
            "head_sizes": HEAD_SIZES,
        }
