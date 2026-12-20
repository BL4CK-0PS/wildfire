"""Command-line interface for FIRELINE Forge v0.1 (`python -m fireline.forge`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import DatasetFormat, DifficultyLevel, ScenarioFamily, SplitConfig
from .dataset_builder import export_dataset
from .dataset_splitter import split_dataset
from .dataset_validator import validate_experiences
from .experiment import ExperimentRunner, ExperimentSpec
from .policy_runner import ForgePolicyRunner, POLICY_VERSIONS
from .rollout import run_rollout
from .scenario import ForgeScenario
from .scenario_generator import generate_scenario, generate_scenario_batch
from .scenario_validator import validate_scenario
from .storage import ForgeStore, read_jsonl, write_json_atomic, write_jsonl_atomic


def _load_scenarios(path: str) -> list[ForgeScenario]:
    rows = read_jsonl(path)
    return [ForgeScenario.model_validate(r) for r in rows]


def _parse_families(raw: str | None) -> list[ScenarioFamily] | None:
    if not raw:
        return None
    return [ScenarioFamily(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_difficulties(raw: str | None) -> list[DifficultyLevel] | None:
    if not raw:
        return None
    return [DifficultyLevel(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_policies(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="forge",
        description="FIRELINE Forge v0.1 — Simulation-driven wildfire scenario & tactical experience engine.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # 1. scenarios
    sc = sub.add_parser("scenarios", help="Generate reproducible wildfire scenarios to JSONL.")
    sc.add_argument("--count", type=int, default=100)
    sc.add_argument("--seed", type=int, default=1000)
    sc.add_argument("--steps", type=int, default=36)
    sc.add_argument("--families", type=str, default=None, help="Comma-separated ScenarioFamily values.")
    sc.add_argument("--difficulties", type=str, default=None, help="Comma-separated DifficultyLevel values.")
    sc.add_argument("--out", type=str, default="artifacts/forge/scenarios.jsonl")

    # 2. validate-scenarios
    vs = sub.add_parser("validate-scenarios", help="Validate scenarios JSONL file.")
    vs.add_argument("--input", type=str, required=True)
    vs.add_argument("--out", type=str, default=None)

    # 3. run
    rn = sub.add_parser("run", help="Run one policy against one scenario via SimulationKernel.")
    rn.add_argument("--seed", type=int, default=7)
    rn.add_argument("--family", type=str, default=ScenarioFamily.BASELINE.value)
    rn.add_argument("--difficulty", type=str, default=DifficultyLevel.MEDIUM.value)
    rn.add_argument("--steps", type=int, default=36)
    rn.add_argument("--policy", type=str, default="risk_aware", choices=sorted(POLICY_VERSIONS))
    rn.add_argument("--out", type=str, default=None)

    # 4. collect
    cl = sub.add_parser("collect", help="Run policies over scenarios JSONL and collect experiences.")
    cl.add_argument("--scenarios", type=str, required=True)
    cl.add_argument("--policies", type=str, default="freeburn,greedy,risk_aware,adaption_guided")
    cl.add_argument("--out", type=str, default="artifacts/forge/experiences.jsonl")

    # 5. build-dataset
    bd = sub.add_parser("build-dataset", help="Export experiences into an ML-ready dataset format.")
    bd.add_argument("--input", type=str, required=True)
    bd.add_argument(
        "--format",
        type=str,
        default=DatasetFormat.SUPERVISED_INSTRUCTION.value,
        choices=[f.value for f in DatasetFormat],
    )
    bd.add_argument("--parquet", action="store_true")
    bd.add_argument("--out", type=str, required=True)

    # 6. validate-dataset
    vd = sub.add_parser("validate-dataset", help="Validate & quarantine invalid experience records.")
    vd.add_argument("--input", type=str, required=True)
    vd.add_argument("--report", type=str, default="artifacts/forge/audit_report.json")
    vd.add_argument("--quarantine", type=str, default="artifacts/forge/quarantined.jsonl")

    # 7. split-dataset
    sd = sub.add_parser("split-dataset", help="Leakage-safe grouped train/val/test split.")
    sd.add_argument("--input", type=str, required=True)
    sd.add_argument("--out-dir", type=str, default="artifacts/forge/splits")
    sd.add_argument("--split-seed", type=int, default=42)
    sd.add_argument("--group-by", type=str, default="root_scenario", choices=["root_scenario", "scenario_family"])
    sd.add_argument("--train-ratio", type=float, default=0.70)
    sd.add_argument("--val-ratio", type=float, default=0.15)
    sd.add_argument("--test-ratio", type=float, default=0.15)

    # 8. experiment
    ex = sub.add_parser("experiment", help="Run full matched-scenario experiment & dataset pipeline.")
    ex.add_argument("--name", type=str, default="forge_v01_benchmark")
    ex.add_argument("--experiment-id", type=str, default=None)
    ex.add_argument("--count", type=int, default=30)
    ex.add_argument("--seed", type=int, default=1000)
    ex.add_argument("--steps", type=int, default=32)
    ex.add_argument("--families", type=str, default=None)
    ex.add_argument("--policies", type=str, default="freeburn,greedy,risk_aware,adaption_guided")
    ex.add_argument("--workers", type=int, default=1)
    ex.add_argument("--split-seed", type=int, default=42)
    ex.add_argument("--out-dir", type=str, default="artifacts/forge")

    # 9. report
    rp = sub.add_parser("report", help="Show summary report from SQLite store or summary JSON.")
    rp.add_argument("--db", type=str, default="artifacts/forge/forge.sqlite3")
    rp.add_argument("--summary", type=str, default=None)

    # 10. inspect
    ins = sub.add_parser("inspect", help="Inspect first N records of a JSONL file.")
    ins.add_argument("--input", type=str, required=True)
    ins.add_argument("--limit", type=int, default=2)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "scenarios":
        scenarios = generate_scenario_batch(
            count=args.count,
            base_seed=args.seed,
            families=_parse_families(args.families),
            difficulties=_parse_difficulties(args.difficulties),
            steps=args.steps,
        )
        write_jsonl_atomic(args.out, [s.model_dump(mode="json") for s in scenarios])
        print(json.dumps({"generated": len(scenarios), "output": args.out}, indent=2))
        return 0

    if args.cmd == "validate-scenarios":
        scenarios = _load_scenarios(args.input)
        results = [validate_scenario(s).to_dict() for s in scenarios]
        invalid = [r for r in results if not r["valid"]]
        summary = {"total": len(results), "valid": len(results) - len(invalid), "invalid": len(invalid), "failures": invalid[:20]}
        if args.out:
            write_json_atomic(args.out, summary)
        print(json.dumps(summary, indent=2))
        return 1 if invalid else 0

    if args.cmd == "run":
        sc = generate_scenario(
            seed=args.seed,
            family=ScenarioFamily(args.family),
            difficulty=DifficultyLevel(args.difficulty),
            steps=args.steps,
        )
        res = run_rollout(sc, ForgePolicyRunner(args.policy))
        payload = {"metrics": res.metrics, "reward": res.reward.to_dict(), "experiences": len(res.experiences)}
        if args.out:
            write_json_atomic(args.out, payload)
        print(json.dumps(payload, indent=2))
        return 0

    if args.cmd == "collect":
        from .collector import ExperienceCollector

        scenarios = _load_scenarios(args.scenarios)
        policies = _parse_policies(args.policies)
        col = ExperienceCollector()
        for sc in scenarios:
            for pol in policies:
                col.add_rollout(run_rollout(sc, ForgePolicyRunner(pol)))
        write_jsonl_atomic(args.out, col.sorted_dicts())
        print(json.dumps({"output": args.out, "stats": col.stats()}, indent=2))
        return 0

    if args.cmd == "build-dataset":
        records = read_jsonl(args.input)
        manifest = export_dataset(
            records, args.out, fmt=DatasetFormat(args.format), write_parquet=args.parquet
        )
        print(json.dumps(manifest, indent=2))
        return 0

    if args.cmd == "validate-dataset":
        records = read_jsonl(args.input)
        valid, quarantined, report = validate_experiences(records)
        write_json_atomic(args.report, report)
        if quarantined:
            write_jsonl_atomic(args.quarantine, quarantined)
        print(json.dumps(report, indent=2))
        return 0

    if args.cmd == "split-dataset":
        records = read_jsonl(args.input)
        splits, prov = split_dataset(
            records,
            SplitConfig(
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                split_seed=args.split_seed,
                group_by=args.group_by,
            ),
        )
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, rows in splits.items():
            write_jsonl_atomic(out_dir / f"{name}.jsonl", rows)
        write_json_atomic(out_dir / "split_provenance.json", prov)
        print(json.dumps(prov, indent=2))
        return 0

    if args.cmd == "experiment":
        scenarios = generate_scenario_batch(
            count=args.count,
            base_seed=args.seed,
            families=_parse_families(args.families),
            steps=args.steps,
        )
        exp_id = args.experiment_id or f"exp_{args.name}_{args.seed}_n{args.count}"
        spec = ExperimentSpec(
            experiment_id=exp_id,
            name=args.name,
            scenarios=scenarios,
            policies=_parse_policies(args.policies),
            split_config=SplitConfig(split_seed=args.split_seed),
            max_workers=args.workers,
            output_dir=args.out_dir,
        )
        summary = ExperimentRunner().run(spec)
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "report":
        if args.summary:
            print(Path(args.summary).read_text(encoding="utf-8"))
            return 0
        store = ForgeStore(args.db)
        try:
            print(
                json.dumps(
                    {
                        "experiments": store.list_experiments(),
                        "datasets": store.list_datasets(),
                    },
                    indent=2,
                )
            )
        finally:
            store.close()
        return 0

    if args.cmd == "inspect":
        rows = read_jsonl(args.input)[: args.limit]
        print(json.dumps(rows, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
