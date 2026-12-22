"""Raw 30/60-minute forecasts.

Two independent forecasters, both persisting the last causal wind estimate:
  markov: roll the reconstruction filter forward with no observations;
  kernel: Monte Carlo ensemble of the SimulationKernel's own `spread_step` on private State
          copies sampled from the reconstruction (the authoritative kernel is never touched).
Neither is a calibrated probability by itself; see calibration.
"""

from __future__ import annotations

import numpy as np

from ..models import BurnState, Scenario, State
from ..physics import spread_step
from .reconstruction import Reconstruction, StaticContext, advance, edge_probabilities
from .schemas import GRID, HORIZONS, BlackoutConfig


def markov_forecast(rec: Reconstruction, static: StaticContext, cfg: BlackoutConfig) -> dict:
    """P(unaffected now and affected within h steps)."""
    edges = edge_probabilities(static, rec.wind)
    u, b, x = rec.p_unaffected, rec.p_burning, rec.p_burnt
    out = {}
    for step in range(1, max(HORIZONS) + 1):
        u, b, x = advance(u, b, x, edges, static, cfg)
        if step in HORIZONS:
            out[step] = np.clip(rec.p_unaffected - u, 0.0, 1.0)
    return out


def _correlated_uniform(rng: np.random.Generator) -> np.ndarray:
    """Spatially smooth uniform(0,1) field, so sampled fires are contiguous rather than speckle."""
    noise = rng.standard_normal((GRID + 4, GRID + 4))
    smooth = sum(np.roll(np.roll(noise, i, 0), j, 1) for i in range(-2, 3) for j in range(-2, 3))
    smooth = smooth[2:-2, 2:-2].ravel()
    ranks = np.empty(smooth.size)
    ranks[np.argsort(smooth, kind="mergesort")] = (np.arange(smooth.size) + 0.5) / smooth.size
    return ranks.reshape(GRID, GRID)


def kernel_state(burning, burnt, static: StaticContext, wind) -> State:
    """Build a kernel-orientation State (row 0 = north) from dataset-orientation arrays."""
    burning, burnt = burning[::-1], burnt[::-1]
    fuel = np.where(static.burnable, static.fuel, 0.0)[::-1].astype(np.float32)
    zeros = np.zeros((GRID, GRID), dtype=np.float32)
    burn_state = np.zeros((GRID, GRID), dtype=np.uint8)
    burn_state[burning] = BurnState.BURNING
    burn_state[burnt] = BurnState.BURNED
    return State(
        fuel=np.where(burnt, 0.05, fuel).astype(np.float32),
        moisture=static.moisture[::-1].astype(np.float32).copy(),
        elevation=static.elevation[::-1].astype(np.float32).copy(),
        burn=np.where(burnt, 1.0, np.where(burning, 0.5, 0.0)).astype(np.float32),
        intensity=np.where(burning, 1.5, 0.0).astype(np.float32),
        burned=burning | burnt,
        firebreak=np.zeros((GRID, GRID), dtype=bool),
        suppression=zeros.copy(),
        burn_state=burn_state,
        firebreak_resistance=zeros.copy(),
        wind_u=np.full((GRID, GRID), wind[0], dtype=np.float32),
        wind_v=np.full((GRID, GRID), wind[1], dtype=np.float32),
    )


def kernel_forecast(rec: Reconstruction, static: StaticContext, cfg: BlackoutConfig) -> dict:
    wind = rec.wind
    speed = float(np.hypot(*wind))
    totals = {h: np.zeros((GRID, GRID)) for h in HORIZONS}
    rng = np.random.default_rng([cfg.seed, rec.step])
    for member in range(cfg.ensemble_members):
        draw = _correlated_uniform(rng)
        burning = (draw < rec.p_burning) & static.burnable
        burnt = (draw < rec.p_affected) & ~burning & static.burnable
        state = kernel_state(burning, burnt, static, wind)
        scenario = Scenario(seed=cfg.seed + 1000 * rec.step + member, wind_speed=speed,
                            wind_u=float(wind[0]), wind_v=float(wind[1]), ignitions=())
        start = state.burn_state != BurnState.UNBURNED
        for tick in range(1, max(HORIZONS) + 1):
            for _ in range(scenario.substeps):
                spread_step(state, scenario, dt_frac=1.0 / scenario.substeps, advance_tick=False)
            if tick in totals:
                totals[tick] += ((state.burn_state != BurnState.UNBURNED) & ~start)[::-1]
    return {h: totals[h] / cfg.ensemble_members for h in HORIZONS}
