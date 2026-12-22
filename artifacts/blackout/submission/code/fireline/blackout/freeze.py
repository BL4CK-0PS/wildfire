"""Freeze a candidate (parameters, code, data hashes) and run blind inference only from it."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .pipeline import INPUT_FILES, run_inference, write_json
from .schemas import HORIZONS, MODEL_VERSION, BlackoutConfig

SCHEMA_VERSION = "blackout-data-1"
PACKAGE = Path(__file__).resolve().parent
SHARED_CODE = ("physics.py", "models.py", "agents.py", "intelligence/risk.py")


class FrozenCandidateError(RuntimeError):
    """The candidate, its code or its input data changed after freezing."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _code_hashes() -> dict[str, str]:
    paths = [*sorted(PACKAGE.glob("*.py")), *(PACKAGE.parent / n for n in SHARED_CODE)]
    return {p.relative_to(PACKAGE.parent).as_posix(): _sha(p) for p in paths}


def freeze(data_dir, calibration: dict, cfg: BlackoutConfig, out_dir) -> Path:
    data_dir, out = Path(data_dir), Path(out_dir)
    write_json(out / "candidate.json", {
        "model_version": MODEL_VERSION, "data_schema_version": SCHEMA_VERSION,
        "config": asdict(cfg), "calibration": calibration,
        "checkpoint_handling": {"source": "checkpoints.csv", "gate": "available_step <= cutoff_step",
                                "horizons_steps": list(HORIZONS)},
        "data_sha256": {n: _sha(data_dir / n) for n in INPUT_FILES if (data_dir / n).exists()},
        "code_sha256": _code_hashes(),
        "reproduce": "python -m fireline.blackout blind --data <dataset> --out artifacts/blackout",
    })
    (out / "candidate.sha256").write_text(_sha(out / "candidate.json") + "\n", encoding="utf-8", newline="\n")
    return out


def verify(frozen_dir, data_dir) -> dict:
    frozen, data_dir = Path(frozen_dir), Path(data_dir)
    path = frozen / "candidate.json"
    if _sha(path) != (frozen / "candidate.sha256").read_text(encoding="utf-8").strip():
        raise FrozenCandidateError("candidate.json does not match candidate.sha256")
    spec = json.loads(path.read_text(encoding="utf-8"))
    changed = [n for n, h in spec["data_sha256"].items() if _sha(data_dir / n) != h]
    changed += [n for n, h in _code_hashes().items() if spec["code_sha256"].get(n) != h]
    if changed:
        raise FrozenCandidateError(f"Changed since freeze: {', '.join(changed)}")
    return spec


def run_blind(frozen_dir, data_dir, out_dir, on_checkpoint=None) -> Path:
    spec = verify(frozen_dir, data_dir)
    catalog = pd.read_csv(Path(data_dir) / "scenario_catalog.csv")
    blind = sorted(catalog.loc[catalog["split"] == "blind", "scenario_id"])
    out = run_inference(data_dir, blind, out_dir, BlackoutConfig(**spec["config"]), spec["calibration"],
                        on_checkpoint=on_checkpoint)
    write_json(out / "frozen_from.json", {"candidate_sha256": _sha(Path(frozen_dir) / "candidate.json")})
    return out
