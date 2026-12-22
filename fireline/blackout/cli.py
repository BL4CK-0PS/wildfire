"""Offline command line: `python -m fireline.blackout all --data <dir>`."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from .calibration import fit_calibration, leave_one_checkpoint_out
from .closedloop import run_tactical
from .experiments import run_experiments
from .freeze import freeze, run_blind
from .evaluation import evaluate_run
from .pipeline import run_inference, write_json
from .reconstruction import StaticContext
from .submission import acceptance, build_package, isolated_inference
from .schemas import BlackoutConfig

DEFAULT_DATA = "PS1_THE_BLACKOUT_Wind_Shift_Datasets"
SCENARIOS = ["CAL01", "BLIND01", "BLIND02"]
STRESS = ("dropout_50", "conflict_20", "delay_6", "drop_source_SAT_A", "drop_source_DRONE_A",
          "drop_source_DRONE_B", "drop_source_GROUND_A")


def hash_reports(out: Path) -> None:
    """Record SHA-256 of the reports that sit outside a run directory."""
    names = ("calibration.json", "stress_summary.json", "loco.json")
    write_json(out / "report_manifest.json", {
        n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in names if (out / n).exists()})


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="fireline.blackout", description=__doc__)
    parser.add_argument("command", choices=["calibrate", "run", "evaluate", "all", "experiments", "tactical", "freeze", "blind", "submit"])
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--out", default="artifacts/blackout")
    parser.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=3, help="processes for the tactical comparison")
    args = parser.parse_args(argv)
    out = Path(args.out)
    cfg = BlackoutConfig(seed=args.seed)
    cal_path = out / "calibration.json"
    phase2 = out / "phase2"

    if args.command == "experiments":
        print(run_experiments(args.data, phase2, cfg))
    if args.command == "tactical":
        candidate = json.loads((phase2 / "candidate_calibration.json").read_text(encoding="utf-8"))
        write_json(phase2 / "tactical.json", run_tactical(args.data, candidate, cfg, workers=args.workers))
    if args.command == "freeze":
        candidate = json.loads((phase2 / "candidate_calibration.json").read_text(encoding="utf-8"))
        chosen = json.loads((phase2 / "tactical.json").read_text(encoding="utf-8"))["chosen"]
        print(freeze(args.data, candidate, replace(cfg, **chosen), out / "candidate"))
    if args.command == "blind":
        print(run_blind(out / "candidate", args.data, out / "blind"))
    if args.command == "submit":
        run = isolated_inference(out / "candidate", args.data, out / "blind")
        evidence = {f"metrics/{p.name}": p for p in (
            phase2 / "selection.json", phase2 / "robustness.json", phase2 / "tactical.json",
            phase2 / "baseline" / "metrics.json") if p.exists()}
        evidence |= {f"docs/{n}": Path("docs") / n for n in ("BLACKOUT.md", "BLACKOUT_EVALUATION.md")
                     if (Path("docs") / n).exists()}
        package = build_package(out / "candidate", run, args.data, out / "submission", evidence)
        report = acceptance(package, args.data)
        print(json.dumps(report, indent=1))
        if not report["passed"]:
            raise SystemExit(1)

    if args.command in ("calibrate", "all"):
        write_json(cal_path, fit_calibration(args.data, StaticContext.load(args.data), cfg))
        print(f"calibration (CAL01 only) -> {cal_path}")
    if args.command in ("run", "all"):
        calibration = json.loads(cal_path.read_text(encoding="utf-8"))
        run_inference(args.data, args.scenarios, out / "run", cfg, calibration)
        print(f"predictions -> {out / 'run'}")
    if args.command in ("evaluate", "all"):
        report = evaluate_run(out / "run", args.data)
        print(json.dumps(report["aggregate"], indent=1))
    if args.command == "all":
        calibration = json.loads(cal_path.read_text(encoding="utf-8"))
        stress = {}
        for kind in STRESS:
            run = run_inference(args.data, ["CAL01"], out / "stress" / kind, cfg, calibration, kind)
            stress[kind] = evaluate_run(run, args.data)["aggregate"]["blackout"]
            print(f"stress {kind} done")
        write_json(out / "stress_summary.json", stress)
        write_json(out / "loco.json",
                   leave_one_checkpoint_out(args.data, StaticContext.load(args.data), cfg))
        hash_reports(out)
        print(f"stress and leave-one-checkpoint-out -> {out}")
