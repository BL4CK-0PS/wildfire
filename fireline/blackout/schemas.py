"""Shared constants and configuration. Grid arrays are in dataset orientation [y, x] (y = north)."""

from __future__ import annotations

from dataclasses import dataclass

MODEL_VERSION = "blackout-0.1.0"
GRID = 64
N_CELLS = GRID * GRID
CELL_M = 100.0
HORIZONS = (3, 6)  # 30 and 60 minutes

# Thermal sensor model: probability mass per value bin, by true state (rounded from CAL01).
BIN_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
DEFAULT_SENSOR = {
    "unaffected": (0.608, 0.249, 0.069, 0.026, 0.048),
    "burning": (0.048, 0.012, 0.089, 0.327, 0.524),
    "burnt": (0.374, 0.403, 0.127, 0.049, 0.047),
}


class SchemaError(ValueError):
    """An input file is missing required columns."""


@dataclass(frozen=True)
class BlackoutConfig:
    seed: int = 7
    ensemble_members: int = 24
    spread_scale: float = 0.5       # multiplier on the historical transition probability
    burn_steps: float = 12.0        # mean burning duration in 10-minute steps
    prior_floor: float = 0.05       # model-error floor on P(burning) for cells that report
    noise_rate: float = 5e-4        # per-step spontaneous ignition (spotting / model error)
    heat_decay_steps: float = 4.0
    recent_window: int = 6
    hold_uncertainty: float = 0.7   # tactical: hold units whose target is more uncertain than this
    tactical_mode: str = "threshold"  # or "expected_count": top-k cells, k = round(sum of P(burning))
    uncertainty_aware: bool = True  # tactical: apply the hold rules
    min_confidence: float = 0.2     # tactical: hold suppression where current-state confidence is below this
    tactical_burning: float = 0.3   # tactical: treat a cell as burning at or above this probability
