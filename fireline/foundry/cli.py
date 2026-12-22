"""Command-line interface for FIRELINE Foundry v0.1 (`python -m fireline.foundry`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..forge.config import DifficultyLevel, RolloutConfig, ScenarioFamily
from ..forge.rollout import run_rollout
from ..forge.scenario_generator import generate_scenario, generate_scenario_batch
from ..forge.storage import write_json_atomic
from .checkpoint import save_checkpoint
from .config import (
    CHAMPION_POLICY_NAME,
    DEFAULT_MODEL_VERSION,
    EvalConfig,
    FoundryConfig,
    ModelConfig,
    PromotionCriteria,
    TrainerConfig,
    TrainingDataConfig,
)
from .dataset_inspector import inspect_dataset
from .dataset_loader import load_forge_jsonl
from .evaluation import evaluate_policies_in_simulation
from .experiment import run_foundry_pipeline
from .feature_encoder import FeatureEncoder
from .inference import FoundryInferenceEngine
from .policy_adapter import FoundryPolicyAdapter
from .promotion import evaluate_promotion
from .registry import FoundryRegistry
from .target_encoder import TargetEncoder
from .trainer import train_tactical_policy
from .training_data import assert_no_split_contamination, filter_teacher_records


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="foundry",
        description="FIRELINE Foundry v0.1 — Supervised tactical policy training, evaluation & registry.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # 1. inspect-dataset
    ins = sub.add_parser("inspect-dataset", help="Audit a Forge JSONL dataset.")
    ins.add_argument("--input", required=True)

    # 2. prepare-data
    pd = sub.add_parser("prepare-data", help="Filter & verify teacher splits (zero leakage).")
    pd.add_argument("--train", required=True)
    pd.add_argument("--val", required=True)
    pd.add_argument("--test", default=None)
    pd.add_argument("--teachers", default="risk_aware")

    # 3. train
    tr = sub.add_parser("train", help="Train a PyTorch TacticalPolicyMLP checkpoint.")
    tr.add_argument("--train", required=True)
    tr.add_argument("--val", required=True)
    tr.add_argument("--teachers", default="risk_aware")
    tr.add_argument("--epochs", type=int, default=40)
    tr.add_argument("--batch-size", type=int, default=32)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda"])
    tr.add_argument("--class-weights", action="store_true")
    tr.add_argument("--model-id", default="foundry_candidate_01")
    tr.add_argument("--out", default="artifacts/foundry/checkpoints/foundry_candidate_01")

    # 4. evaluate-model
    ev = sub.add_parser("evaluate-model", help="Evaluate checkpoint on held-out SimulationKernel scenarios.")
    ev.add_argument("--checkpoint", required=True)
    ev.add_argument("--scenarios", type=int, default=120)
    ev.add_argument("--base-seed", type=int, default=90000)
    ev.add_argument("--steps", type=int, default=28)
    ev.add_argument("--policies", default="freeburn,greedy,risk_aware,adaption_guided,foundry_learned")
    ev.add_argument("--champion", default=CHAMPION_POLICY_NAME)
    ev.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda"])
    ev.add_argument("--out", default=None)

    # 5. run-policy
    rp = sub.add_parser("run-policy", help="Run one learned-policy rollout on a scenario.")
    rp.add_argument("--checkpoint", required=True)
    rp.add_argument("--seed", type=int, default=90001)
    rp.add_argument("--family", default=ScenarioFamily.BASELINE.value)
    rp.add_argument("--difficulty", default=DifficultyLevel.MEDIUM.value)
    rp.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda"])
    rp.add_argument("--steps", type=int, default=28)

    # 6. compare (full end-to-end pipeline)
    cm = sub.add_parser("compare", help="Run full train + eval + candidate-vs-champion pipeline.")
    cm.add_argument("--train", required=True)
    cm.add_argument("--val", required=True)
    cm.add_argument("--test", default=None)
    cm.add_argument("--teachers", default="risk_aware")
    cm.add_argument("--epochs", type=int, default=40)
    cm.add_argument("--batch-size", type=int, default=32)
    cm.add_argument("--lr", type=float, default=1e-3)
    cm.add_argument("--seed", type=int, default=42)
    cm.add_argument("--eval-scenarios", type=int, default=120)
    cm.add_argument("--eval-seed", type=int, default=90000)
    cm.add_argument("--eval-steps", type=int, default=28)
    cm.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda"])
    cm.add_argument("--class-weights", action="store_true")
    cm.add_argument("--model-id", default=None)
    cm.add_argument("--out-dir", default="artifacts/foundry")
    cm.add_argument("--db", default="artifacts/forge/forge.sqlite3")

    # 7. promote
    pr = sub.add_parser("promote", help="Run promotion gate on an existing evaluation JSON.")
    pr.add_argument("--eval-json", required=True)
    pr.add_argument("--checkpoint", required=True)
    pr.add_argument("--db", default="artifacts/forge/forge.sqlite3")

    # 8. registry
    rg = sub.add_parser("registry", help="List registered models and promotion history.")
    rg.add_argument("--db", default="artifacts/forge/forge.sqlite3")

    # 9. report
    rpt = sub.add_parser("report", help="Print markdown report from a Foundry run directory.")
    rpt.add_argument("--run-dir", required=True)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "inspect-dataset":
        print(json.dumps(inspect_dataset(load_forge_jsonl(args.input)), indent=2))
        return 0

    if args.cmd == "prepare-data":
        dcfg = TrainingDataConfig(approved_teachers=[x.strip() for x in args.teachers.split(",") if x.strip()])
        tr = filter_teacher_records(load_forge_jsonl(args.train), dcfg, split_name="train")
        va = filter_teacher_records(load_forge_jsonl(args.val), dcfg, split_name="val")
        te = filter_teacher_records(load_forge_jsonl(args.test), dcfg, split_name="test") if args.test else None
        assert_no_split_contamination(tr, va, te)
        print(json.dumps({
            "train_kept": len(tr.records), "train_skipped": len(tr.skipped),
            "val_kept": len(va.records), "val_skipped": len(va.skipped),
            "test_kept": len(te.records) if te else None,
            "leakage_verified": True,
        }, indent=2))
        return 0

    if args.cmd == "train":
        dcfg = TrainingDataConfig(
            approved_teachers=[x.strip() for x in args.teachers.split(",") if x.strip()],
            use_class_weights=args.class_weights,
        )
        tr_loaded = load_forge_jsonl(args.train)
        va_loaded = load_forge_jsonl(args.val)
        tr_sp = filter_teacher_records(tr_loaded, dcfg, split_name="train")
        va_sp = filter_teacher_records(va_loaded, dcfg, split_name="val")
        assert_no_split_contamination(tr_sp, va_sp)
        enc = FeatureEncoder()
        X_tr = enc.fit_transform(enc.encode_records(tr_sp.records))
        X_va = enc.transform(enc.encode_records(va_sp.records))
        res = train_tactical_policy(
            X_tr, TargetEncoder.encode_records(tr_sp.records),
            X_va, TargetEncoder.encode_records(va_sp.records),
            trainer_config=TrainerConfig(
                epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr,
                seed=args.seed, device=args.device,
            ),
            use_class_weights=args.class_weights,
            val_records=va_sp.records,
        )
        ckpt = save_checkpoint(
            args.out, model=res.model, feature_encoder=enc, model_id=args.model_id,
            model_version=DEFAULT_MODEL_VERSION, teacher_policy=args.teachers,
            dataset_id=Path(args.train).stem, dataset_sha256=tr_loaded.dataset_sha256,
            training_config=vars(args), training_seed=args.seed,
            epochs_ran=res.epochs_ran, best_epoch=res.best_epoch, val_metrics=res.val_metrics,
        )
        print(json.dumps({
            "checkpoint": str(ckpt), "best_epoch": res.best_epoch,
            "val_loss_best": res.val_loss_best, "duration_s": res.duration_s,
            "val_sector_macro_f1": res.val_metrics["heads"]["primary_sector"]["macro_f1"],
            "val_task_macro_f1": res.val_metrics["heads"]["primary_task"]["macro_f1"],
        }, indent=2))
        return 0

    if args.cmd == "evaluate-model":
        eng = FoundryInferenceEngine(args.checkpoint, device=args.device)
        scs = generate_scenario_batch(count=args.scenarios, base_seed=args.base_seed, steps=args.steps)
        rep = evaluate_policies_in_simulation(
            scs, [x.strip() for x in args.policies.split(",") if x.strip()],
            engine=eng, champion_policy=args.champion,
        )
        if args.out:
            write_json_atomic(args.out, rep)
        print(json.dumps({k: v for k, v in rep.items() if k != "episodes"}, indent=2))
        return 0

    if args.cmd == "run-policy":
        eng = FoundryInferenceEngine(args.checkpoint, device=args.device)
        sc = generate_scenario(
            seed=args.seed, family=ScenarioFamily(args.family),
            difficulty=DifficultyLevel(args.difficulty), steps=args.steps,
        )
        res = run_rollout(sc, FoundryPolicyAdapter(eng), rollout_config=RolloutConfig(planning_interval=2))  # type: ignore[arg-type]
        print(json.dumps({"metrics": res.metrics, "reward": res.reward.to_dict()}, indent=2))
        return 0

    if args.cmd == "compare":
        cfg = FoundryConfig(
            output_dir=args.out_dir,
            registry_db_path=args.db,
            data=TrainingDataConfig(
                approved_teachers=[x.strip() for x in args.teachers.split(",") if x.strip()],
                use_class_weights=args.class_weights,
            ),
            trainer=TrainerConfig(
                epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr,
                seed=args.seed, device=args.device,
            ),
            evaluation=EvalConfig(
                scenario_count=args.eval_scenarios,
                base_seed=args.eval_seed,
                steps=args.eval_steps,
            ),
            promotion=PromotionCriteria(min_eval_scenarios=min(30, args.eval_scenarios)),
        )
        out = run_foundry_pipeline(
            train_dataset_path=args.train,
            val_dataset_path=args.val,
            test_dataset_path=args.test,
            config=cfg,
            model_id=args.model_id,
        )
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "promote":
        eval_data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
        eng = FoundryInferenceEngine(args.checkpoint, device="cuda")
        champ = eval_data["champion_policy"]
        dec = evaluate_promotion(
            candidate_model_id=eng.model_id,
            champion_name=champ,
            candidate_summary=eval_data["policy_summary"]["policies"]["foundry_learned"],
            champion_summary=eval_data["policy_summary"]["policies"][champ],
            val_metrics=eng.metadata["val_metrics"],
            scenario_count=eval_data["scenario_count"],
            fallback_rate=eval_data["fallback_rate"],
        )
        reg = FoundryRegistry(args.db)
        try:
            if reg.get_model(eng.model_id):
                reg.record_decision(
                    candidate_model_id=eng.model_id, champion_before=champ,
                    promoted=dec.promoted, rationale=dec.rationale, report=dec.to_dict(),
                )
        finally:
            reg.close()
        print(json.dumps(dec.to_dict(), indent=2))
        return 0

    if args.cmd == "registry":
        reg = FoundryRegistry(args.db)
        try:
            print(json.dumps({"models": reg.list_models(), "promotions": reg.list_promotions()}, indent=2))
        finally:
            reg.close()
        return 0

    if args.cmd == "report":
        print((Path(args.run_dir) / "report.md").read_text(encoding="utf-8"))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
