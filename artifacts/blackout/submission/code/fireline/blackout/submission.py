"""Isolated blind inference, submission packaging and acceptance checks. Never reads truth."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..agents import UNIT_SPECS, fleet
from .evaluation import verify_run
from .freeze import PACKAGE, SHARED_CODE
from .pipeline import INPUT_FILES, write_json
from .schemas import GRID, N_CELLS

PROBABILITIES = ("p_burning_now", "p_affected_now", "p_new_affected_30m", "p_new_affected_60m")
SUBMISSION_COLUMNS = ("scenario_id", "checkpoint_id", "checkpoint_step", "grid_size", "cell_id",
                      *PROBABILITIES, "uncertainty_30m", "uncertainty_60m", "observation_coverage",
                      "source_agreement", "confidence", "model_version", "configuration_hash")
REPO = PACKAGE.parents[1]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_offline(code_root: Path, candidate, data_dir, out) -> str:
    env = {**os.environ, "PYTHONPATH": str(code_root), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-m", "fireline.blackout.offline", str(Path(candidate).resolve()),
         str(Path(data_dir).resolve()), str(Path(out).resolve())],
        cwd=code_root, env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"offline inference failed:\n{result.stderr[-3000:]}")
    return result.stdout


def _stage_inputs(data_dir, stage) -> None:
    for name in INPUT_FILES:
        source = Path(data_dir) / name
        if source.exists():
            target = Path(stage) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


def isolated_inference(candidate, data_dir, out_dir, code_root: Path = REPO) -> Path:
    """Run blind inference in a guarded subprocess over a copy of the inputs that has no truth."""
    out = Path(out_dir)
    with tempfile.TemporaryDirectory() as stage:
        _stage_inputs(data_dir, stage)
        log = _run_offline(code_root, candidate, stage, out)
    (out / "execution.log").write_text(log, encoding="utf-8", newline="\n")
    return out


def _png(path: Path, panels: list[np.ndarray], scale: int = 4) -> None:
    """Side-by-side north-up heat maps of 64x64 probability grids (white 0 -> dark red 1)."""
    gap = np.full((GRID, 2), np.nan)
    image = np.hstack([x for p in panels for x in (p.reshape(GRID, GRID)[::-1], gap)][:-1])
    image = np.repeat(np.repeat(image, scale, 0), scale, 1)
    v = np.clip(np.nan_to_num(image, nan=0.0), 0, 1)
    rgb = np.stack([255 - 115 * v, 255 * (1 - v) ** 1.5, 255 * (1 - v) ** 3], -1).astype(np.uint8)
    rgb[np.isnan(image)] = 0

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    raw = b"".join(b"\x00" + row.tobytes() for row in rgb)
    path.write_bytes(b"\x89PNG\r\n\x1a\n"
                     + chunk(b"IHDR", struct.pack(">IIBBBBB", rgb.shape[1], rgb.shape[0], 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _sectors(values: np.ndarray, reducer) -> dict[str, float]:
    """4x4 sectors named S<row><col> with row 0 = north, matching TacticalContext."""
    north_up = values.reshape(GRID, GRID)[::-1]
    return {f"S{r}{c}": round(float(reducer(north_up[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16])), 4)
            for r in range(4) for c in range(4)}


def _decision(tag: str, pred: pd.DataFrame, tactic: dict, summary: dict) -> dict:
    p30, p60 = pred["p_new_affected_30m"].to_numpy(), pred["p_new_affected_60m"].to_numpy()
    unc = pred["uncertainty_60m"].to_numpy()
    spread = _sectors(p60, np.sum)
    top = pred.sort_values(["p_new_affected_60m", "cell_id"], ascending=[False, True]).head(20)
    return {
        "checkpoint_id": tag,
        "state_summary": {k: summary[k] for k in ("coverage_ever", "coverage_recent", "wind_toward_uv_ms")},
        "probabilistic": {  # expected values of the probability fields; 1 cell = 1 ha
            "expected_active_fire_ha": round(float(pred["p_burning_now"].sum()), 2),
            "expected_affected_ha": round(float(pred["p_affected_now"].sum()), 2),
            "expected_new_spread_30m_ha": round(float(p30.sum()), 2),
            "expected_new_spread_60m_ha": round(float(p60.sum()), 2),
            "high_risk_cells": [{"cell_id": r.cell_id, "p_new_affected_60m": round(float(r.p_new_affected_60m), 4)}
                                for r in top.itertuples()],
            "high_risk_sectors": sorted(spread, key=lambda s: (-spread[s], s))[:3],
            "uncertainty_hotspot_sectors": sorted(_sectors(unc, np.mean).items(), key=lambda kv: (-kv[1], kv[0]))[:3],
        },
        "tactical": {  # deterministic actions; the policy does not consume the sector ranking above
            "strategy": tactic["strategy"],
            "priority_sectors_reported": sorted(spread, key=lambda s: (-spread[s], s))[:3],
            "priority_assets": [],
            "assignments": tactic["assignments"], "planned_resource_total": tactic["planned_resource_total"],
            "feasible": tactic["feasible"], "rejected": tactic["rejected"],
            "held_for_uncertainty_or_safety": tactic["held_for_uncertainty_or_safety"],
            "fallback": tactic["fallback"],
        },
    }


def build_package(candidate, run_dir, data_dir, out_dir, evidence: dict[str, Path]) -> Path:
    """`evidence` maps a destination path inside the package to a source file."""
    candidate, run, out = Path(candidate), Path(run_dir), Path(out_dir)
    verify_run(run)
    if out.exists():
        if not (out / "MANIFEST.json").exists() and any(out.iterdir()):
            raise FileExistsError(f"{out} is not empty and is not a submission package")
        shutil.rmtree(out)

    def copy(source: Path, rel: str):
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out / rel)

    for name in ("candidate.json", "candidate.sha256"):
        copy(candidate / name, f"model/{name}")
    for name in ("audit.json", "data_manifest.json", "manifest.json", "offline_report.json",
                 "execution.log", "uncertainty_summary.json"):
        copy(run / name, f"audit/{name}")
    copy(run / "config.json", "config/inference_config.json")
    for rel, source in evidence.items():
        copy(Path(source), rel)

    offline = json.loads((run / "offline_report.json").read_text(encoding="utf-8"))
    code = set(offline["fireline_files"]) | {f"fireline/{n}" for n in SHARED_CODE}
    code |= {p.relative_to(REPO).as_posix() for p in PACKAGE.glob("*.py")}
    for rel in sorted(code):
        copy(REPO / rel, f"code/{rel}")
    (out / "code" / "requirements.txt").write_text(
        f"numpy=={offline['numpy']}\npandas=={offline['pandas']}\npydantic>=2.12,<3\n",
        encoding="utf-8", newline="\n")

    config_hash = _sha(candidate / "candidate.json")
    tactics = {f"{t['scenario_id']}_t{t['cutoff_step']:03d}": t
               for t in json.loads((run / "tactical.json").read_text(encoding="utf-8"))}
    summaries = {f"{s['scenario_id']}_t{s['cutoff_step']:03d}": s
                 for s in json.loads((run / "uncertainty_summary.json").read_text(encoding="utf-8"))}
    model_version = json.loads((candidate / "candidate.json").read_text(encoding="utf-8"))["model_version"]
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "demo").mkdir(exist_ok=True)
    for path in sorted((run / "predictions").glob("*.csv")):
        tag = path.stem
        scenario, step = tag.rsplit("_t", 1)
        pred = pd.read_csv(path)
        frame = pred.assign(scenario_id=scenario, checkpoint_id=tag, checkpoint_step=int(step),
                            grid_size=GRID, observation_coverage=pred["observed"],
                            model_version=model_version, configuration_hash=config_hash)
        frame[list(SUBMISSION_COLUMNS)].to_csv(out / "predictions" / path.name, index=False,
                                               float_format="%.6f", lineterminator="\n")
        write_json(out / "decisions" / f"{tag}.json", _decision(tag, pred, tactics[tag], summaries[tag]))
        _png(out / "demo" / f"{tag}.png",
             [pred[c].to_numpy() for c in ("p_affected_now", "p_burning_now", "p_new_affected_60m")])

    audit = json.loads((run / "audit.json").read_text(encoding="utf-8"))
    write_json(out / "audit" / "temporal_leakage_audit.json", {
        "rule": "only packets with available_step <= cutoff_step reach the estimator",
        "checkpoints": [{**c, "passed": c["max_available_step_used"] <= c["cutoff_step"]}
                        for c in audit["checkpoints"]],
        "guard_active": offline["guard_active"],
        "truth_file_present_in_inference_inputs": offline["truth_file_present_in_inference_inputs"],
    })
    (out / "README.md").write_text(f"""# FIRELINE BLACKOUT submission

Model `{model_version}`, candidate SHA-256 `{config_hash}`.
Synthetic benchmark. Blind accuracy is unknown: no authorised truth was available.

## Reproduce offline
Python {offline['python']} with `code/requirements.txt` installed. No network is needed.

    cd code
    python -m fireline.blackout.offline ../model <dataset_dir> <new_output_dir>

`<dataset_dir>` is the supplied dataset (not included). Inference never opens the truth file.
Compare `<new_output_dir>/manifest.json` prediction hashes with `audit/manifest.json`.

## Contents
model/ frozen parameters - config/ inference configuration - predictions/ submission CSVs
(one per scenario and checkpoint; C0000 is the south-west cell) - decisions/ state and action
summaries - metrics/ CAL01 evidence - audit/ - demo/ maps (affected, burning, new 60 min;
north up) - docs/ limitations and assumptions - code/ exactly what inference imports.
""", encoding="utf-8", newline="\n")
    write_json(out / "MANIFEST.json", {p.relative_to(out).as_posix(): _sha(p)
                                       for p in sorted(out.rglob("*")) if p.is_file()})
    return out


def acceptance(package_dir, data_dir) -> dict:
    package, data_dir = Path(package_dir), Path(data_dir)
    catalog = pd.read_csv(data_dir / "scenario_catalog.csv")
    points = pd.read_csv(data_dir / "checkpoints.csv")
    blind = set(catalog.loc[catalog["split"] == "blind", "scenario_id"])
    expected = {f"{r.scenario_id}_t{r.cutoff_step:03d}" for r in points.itertuples() if r.scenario_id in blind}

    def load(rel):
        return json.loads((package / rel).read_text(encoding="utf-8"))

    manifest = load("MANIFEST.json")
    present = {p.relative_to(package).as_posix() for p in package.rglob("*")
               if p.is_file() and p.name not in ("MANIFEST.json", "acceptance_report.json")}
    intact = present == set(manifest) and all(_sha(package / r) == h for r, h in manifest.items())
    frames = {p.stem: pd.read_csv(p) for p in sorted((package / "predictions").glob("*.csv"))}
    decisions = [load(f"decisions/{t}.json")["tactical"] for t in sorted(frames)]
    capacity = {u.id: u.capacity for u in fleet()}
    offline = load("audit/offline_report.json")

    reproduced = False
    with tempfile.TemporaryDirectory() as tmp:
        _stage_inputs(data_dir, Path(tmp) / "data")
        _run_offline(package / "code", package / "model", Path(tmp) / "data", Path(tmp) / "out")
        rerun = json.loads((Path(tmp) / "out" / "manifest.json").read_text(encoding="utf-8"))["artifacts"]
        original = load("audit/manifest.json")["artifacts"]
        reproduced = rerun == original

    checks = {
        "all_blind_checkpoints_processed": set(frames) == expected,
        "all_cells_present": all(len(f) == N_CELLS and f["cell_id"].nunique() == N_CELLS for f in frames.values()),
        "schema_exact": all(tuple(f.columns) == SUBMISSION_COLUMNS for f in frames.values()),
        "probabilities_finite_and_in_unit_interval": all(
            bool(np.isfinite(f[list(PROBABILITIES)].to_numpy()).all()
                 and ((f[list(PROBABILITIES)] >= 0) & (f[list(PROBABILITIES)] <= 1)).all().all())
            for f in frames.values()),
        "no_future_packets": all(c["passed"] for c in load("audit/temporal_leakage_audit.json")["checkpoints"]),
        "truth_not_accessible_to_inference": offline["guard_active"]
        and not offline["truth_file_present_in_inference_inputs"],
        "no_truth_file_in_package": not list(package.rglob("calibration_truth*")),
        "tactical_plans_valid": all(d["feasible"] and d["fallback"] is None for d in decisions),
        "resource_limits_respected": all(
            len({a["unit_id"] for a in d["assignments"]}) == len(d["assignments"])
            and all(a["resource_cost"] <= capacity[a["unit_id"]] for a in d["assignments"])
            for d in decisions),
        "all_artifacts_hashed_and_intact": intact,
        "reproduced_from_package_code": reproduced,
    }
    report = {"passed": all(checks.values()), "checks": checks,
              "artifact_bytes": sum((package / r).stat().st_size for r in present),
              "model_bytes": (package / "model" / "candidate.json").stat().st_size,
              "unit_kinds": sorted(UNIT_SPECS)}
    write_json(package / "acceptance_report.json", report)
    return report
