import csv
import json
from pathlib import Path
import numpy as np

from .kernel import SimulationKernel
from .models import Scenario


def np_clip(a):
    return np.clip(a, 0, 0.05)


def run(sc: Scenario, policy: str):
    kernel = SimulationKernel(sc)
    metrics = kernel.run(sc.steps, policy=policy)
    return {
        "policy": policy,
        "seed": sc.seed,
        "tick": metrics.tick,
        "state_version": metrics.state_version,
        "burned_cells": metrics.burned_cells,
        "burned_area_ha": metrics.burned_area_ha,
        "active_cells": metrics.active_cells,
        "extinguished_cells": metrics.extinguished_cells,
        "firebreak_cells": metrics.firebreak_cells,
        "breach_count": metrics.breach_count,
        "spot_ignitions": metrics.spot_ignitions,
        "asset_survival": metrics.asset_survival,
        "containment_ratio": metrics.containment_ratio,
        "resource_drops": metrics.resource_drops,
        "firebreaks_built": metrics.firebreaks_built,
        "config_hash": kernel.config_hash,
        "state": kernel.state,
    }


def benchmark(steps: int = 48, seed: int = 7, out: str = "artifacts", *, write_artifacts: bool = True,
              scenario: Scenario | None = None):
    rows = []
    sc = scenario or Scenario(seed=seed, steps=steps)
    for p in ["freeburn", "greedy", "risk_aware"]:
        z = run(sc, p)
        rows.append({k: v for k, v in z.items() if k != "state"})
    if write_artifacts:
        Path(out).mkdir(exist_ok=True, parents=True)
        (Path(out) / "benchmark.json").write_text(json.dumps(rows, indent=2) + "\n")
        with open(Path(out) / "benchmark.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows
