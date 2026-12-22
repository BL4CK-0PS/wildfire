"""End-to-end Foundry v0.1 pipeline orchestrator."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from ..forge.scenario_generator import generate_scenario_batch
from ..forge.storage import write_json_atomic
from .checkpoint import save_checkpoint
from .config import DEFAULT_MODEL_VERSION, FoundryConfig
from .dataset_inspector import inspect_dataset
from .dataset_loader import load_forge_jsonl
from .evaluation import evaluate_policies_in_simulation
from .feature_encoder import FeatureEncoder
from .inference import FoundryInferenceEngine
from .promotion import evaluate_promotion
from .registry import FoundryRegistry
from .report import render_markdown_report
from .target_encoder import TargetEncoder
from .trainer import train_tactical_policy
from .training_data import assert_no_split_contamination, filter_teacher_records


def run_foundry_pipeline(
    *,
    train_dataset_path: str | Path,
    val_dataset_path: str | Path,
    config: FoundryConfig | None = None,
    test_dataset_path: str | Path | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Run prepare -> train -> checkpoint -> register -> simulate eval -> promote/reject."""
    cfg = config or FoundryConfig()
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & inspect Forge datasets
    tr_loaded = load_forge_jsonl(train_dataset_path)
    va_loaded = load_forge_jsonl(val_dataset_path)
    te_loaded = load_forge_jsonl(test_dataset_path) if test_dataset_path else None

    tr_audit = inspect_dataset(tr_loaded)
    va_audit = inspect_dataset(va_loaded)

    # 2. Filter strictly approved teacher decisions & verify zero leakage
    tr_split = filter_teacher_records(tr_loaded, cfg.data, split_name="train")
    va_split = filter_teacher_records(va_loaded, cfg.data, split_name="val")
    te_split = filter_teacher_records(te_loaded, cfg.data, split_name="test") if te_loaded else None
    assert_no_split_contamination(tr_split, va_split, te_split)

    if len(tr_split.records) < 10 or len(va_split.records) < 4:
        raise ValueError(
            f"Insufficient teacher examples after filtering: train={len(tr_split.records)}, val={len(va_split.records)}"
        )

    # 3. Encode features (fit ONLY on train!) & targets
    encoder = FeatureEncoder()
    X_train_raw = encoder.encode_records(tr_split.records)
    X_train = encoder.fit_transform(X_train_raw)
    X_val = encoder.transform(encoder.encode_records(va_split.records))
    y_train = TargetEncoder.encode_records(tr_split.records)
    y_val = TargetEncoder.encode_records(va_split.records)

    # 4. Train PyTorch multi-head MLP
    tr_res = train_tactical_policy(
        X_train,
        y_train,
        X_val,
        y_val,
        model_config=cfg.model,
        trainer_config=cfg.trainer,
        use_class_weights=cfg.data.use_class_weights,
        val_records=va_split.records,
    )

    # 5. Save safe versioned checkpoint (never overwrites champion)
    resolved_id = model_id or (
        "mdl_" + hashlib.sha256(f"{tr_loaded.dataset_sha256}|{cfg.trainer.seed}|{cfg.trainer.epochs}".encode()).hexdigest()[:12]
    )
    ckpt_dir = out_dir / "checkpoints" / resolved_id
    save_checkpoint(
        ckpt_dir,
        model=tr_res.model,
        feature_encoder=encoder,
        model_id=resolved_id,
        model_version=DEFAULT_MODEL_VERSION,
        teacher_policy=",".join(cfg.data.approved_teachers),
        dataset_id=Path(train_dataset_path).stem,
        dataset_sha256=tr_loaded.dataset_sha256,
        training_config=cfg.model_dump(mode="json"),
        training_seed=cfg.trainer.seed,
        epochs_ran=tr_res.epochs_ran,
        best_epoch=tr_res.best_epoch,
        val_metrics=tr_res.val_metrics,
        is_champion=False,
    )

    # 6. Register candidate in SQLite registry
    registry = FoundryRegistry(cfg.registry_db_path)
    try:
        registry.register_candidate(
            model_id=resolved_id,
            model_version=DEFAULT_MODEL_VERSION,
            model_type="TacticalPolicyMLP",
            checkpoint_path=str(ckpt_dir),
            dataset_id=Path(train_dataset_path).stem,
            dataset_sha256=tr_loaded.dataset_sha256,
            teacher_policy=",".join(cfg.data.approved_teachers),
            training_config=cfg.trainer.model_dump(mode="json"),
            train_metrics={
                "best_epoch": tr_res.best_epoch,
                "val_loss_best": tr_res.val_loss_best,
                "val_sector_macro_f1": tr_res.val_metrics["heads"]["primary_sector"]["macro_f1"],
                "val_task_macro_f1": tr_res.val_metrics["heads"]["primary_task"]["macro_f1"],
                "val_sector_acc": tr_res.val_metrics["heads"]["primary_sector"]["accuracy"],
                "val_task_acc": tr_res.val_metrics["heads"]["primary_task"]["accuracy"],
                "duration_s": tr_res.duration_s,
            },
        )

        # 7. Evaluate learned candidate on DISJOINT held-out SimulationKernel scenarios
        engine = FoundryInferenceEngine(ckpt_dir, device=cfg.trainer.device)
        eval_scenarios = generate_scenario_batch(
            count=cfg.evaluation.scenario_count,
            base_seed=cfg.evaluation.base_seed,
            steps=cfg.evaluation.steps,
        )
        # Verify zero seed overlap with training/validation scenarios
        assert set(s.seed for s in eval_scenarios).isdisjoint(tr_split.seeds), "Eval seed leaked into train!"
        assert set(s.seed for s in eval_scenarios).isdisjoint(va_split.seeds), "Eval seed leaked into val!"

        eval_report = evaluate_policies_in_simulation(
            eval_scenarios,
            cfg.evaluation.policies,
            engine=engine,
            champion_policy=cfg.evaluation.champion_policy,
            planning_interval=cfg.evaluation.planning_interval,
        )

        registry.record_evaluation(resolved_id, eval_report["policy_summary"])

        # 8. Candidate-vs-champion promotion gate
        cand_summary = eval_report["policy_summary"]["policies"]["foundry_learned"]
        champ_summary = eval_report["policy_summary"]["policies"][cfg.evaluation.champion_policy]
        decision = evaluate_promotion(
            candidate_model_id=resolved_id,
            champion_name=cfg.evaluation.champion_policy,
            candidate_summary=cand_summary,
            champion_summary=champ_summary,
            val_metrics=tr_res.val_metrics,
            scenario_count=len(eval_scenarios),
            fallback_rate=eval_report["fallback_rate"],
            criteria=cfg.promotion,
        )
        registry.record_decision(
            candidate_model_id=resolved_id,
            champion_before=cfg.evaluation.champion_policy,
            promoted=decision.promoted,
            rationale=decision.rationale,
            report=decision.to_dict(),
        )
    finally:
        registry.close()

    # 9. Persist full reports
    run_dir = out_dir / "runs" / resolved_id
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset_summary = {
        "train_path": str(train_dataset_path),
        "val_path": str(val_dataset_path),
        "train_audit": tr_audit,
        "val_audit": va_audit,
        "train_count": len(tr_split.records),
        "train_skipped_count": len(tr_split.skipped),
        "val_count": len(va_split.records),
        "val_skipped_count": len(va_split.skipped),
        "train_sha256": tr_loaded.dataset_sha256,
    }
    train_summary = {
        "model_id": resolved_id,
        "model_version": DEFAULT_MODEL_VERSION,
        "parameter_count": tr_res.model.parameter_count(),
        "best_epoch": tr_res.best_epoch,
        "epochs_ran": tr_res.epochs_ran,
        "train_loss_final": tr_res.train_loss_final,
        "val_loss_best": tr_res.val_loss_best,
        "overfitting_gap": tr_res.overfitting_gap,
        "duration_s": tr_res.duration_s,
        "device_used": tr_res.device_used,
        "train_metrics": tr_res.train_metrics,
        "val_metrics": tr_res.val_metrics,
        "history": tr_res.history,
    }

    write_json_atomic(run_dir / "dataset_summary.json", dataset_summary)
    write_json_atomic(run_dir / "train_summary.json", train_summary)
    write_json_atomic(run_dir / "evaluation_report.json", eval_report)
    write_json_atomic(run_dir / "promotion_decision.json", decision.to_dict())
    md = render_markdown_report(
        model_id=resolved_id,
        model_version=DEFAULT_MODEL_VERSION,
        teacher_policy=",".join(cfg.data.approved_teachers),
        dataset_summary=dataset_summary,
        train_summary=train_summary,
        eval_report=eval_report,
        promotion_decision=decision.to_dict(),
    )
    (run_dir / "report.md").write_text(md, encoding="utf-8")

    return {
        "model_id": resolved_id,
        "checkpoint_dir": str(ckpt_dir),
        "run_dir": str(run_dir),
        "dataset_summary": {
            "train_count": len(tr_split.records),
            "val_count": len(va_split.records),
            "train_skipped": len(tr_split.skipped),
            "val_skipped": len(va_split.skipped),
        },
        "train_summary": {
            "best_epoch": tr_res.best_epoch,
            "epochs_ran": tr_res.epochs_ran,
            "val_loss_best": tr_res.val_loss_best,
            "overfitting_gap": tr_res.overfitting_gap,
            "duration_s": tr_res.duration_s,
            "device_used": tr_res.device_used,
            "val_sector_acc": tr_res.val_metrics["heads"]["primary_sector"]["accuracy"],
            "val_sector_macro_f1": tr_res.val_metrics["heads"]["primary_sector"]["macro_f1"],
            "val_task_acc": tr_res.val_metrics["heads"]["primary_task"]["accuracy"],
            "val_task_macro_f1": tr_res.val_metrics["heads"]["primary_task"]["macro_f1"],
        },
        "evaluation": {
            "scenario_count": eval_report["scenario_count"],
            "policy_summary": {
                pol: {
                    "burned_mean": s["burned_area_ha"]["mean"],
                    "burned_median": s["burned_area_ha"]["median"],
                    "survival_mean": s["asset_survival"]["mean"],
                    "utility_mean": s["total_utility"]["mean"],
                    "drops_mean": s["resource_drops"]["mean"],
                    "feasibility_mean": s["action_feasibility_rate"]["mean"],
                    "rejection_rate": s["directive_rejection_rate"],
                    "inference_ms_mean": s["avg_decision_latency_ms"]["mean"],
                }
                for pol, s in eval_report["policy_summary"]["policies"].items()
            },
            "paired_vs_champion": eval_report["paired_vs_champion"],
            "fallback_rate": eval_report["fallback_rate"],
        },
        "promotion": decision.to_dict(),
    }
