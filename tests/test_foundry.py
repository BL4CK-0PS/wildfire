"""Comprehensive unit & real-kernel integration tests for FIRELINE Foundry v0.1."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fireline.forge import (
    ExperienceCollector,
    ForgePolicyRunner,
    RolloutConfig,
    ScenarioFamily,
    generate_scenario,
    generate_scenario_batch,
    run_rollout,
)
from fireline.forge.storage import write_jsonl_atomic
from fireline.foundry import (
    FEATURE_DIM,
    FeatureEncoder,
    FoundryConfig,
    FoundryInferenceEngine,
    FoundryPolicyAdapter,
    FoundryRegistry,
    HEAD_SIZES,
    ModelConfig,
    PromotionCriteria,
    TacticalPolicyMLP,
    TargetEncoder,
    TrainerConfig,
    TrainingDataConfig,
    assert_no_split_contamination,
    evaluate_policies_in_simulation,
    evaluate_promotion,
    filter_teacher_records,
    inspect_dataset,
    load_checkpoint,
    load_forge_jsonl,
    resolve_device,
    run_foundry_pipeline,
    save_checkpoint,
    train_tactical_policy,
)
from fireline.foundry.cli import main as foundry_main
from fireline.foundry.errors import CheckpointError, DatasetError


def _make_mini_dataset(tmp_path: Path):
    tr_scs = generate_scenario_batch(count=6, base_seed=100, steps=8)
    va_scs = generate_scenario_batch(count=3, base_seed=500, steps=8)
    tr_col, va_col = ExperienceCollector(), ExperienceCollector()
    for sc in tr_scs:
        for p in ("freeburn", "risk_aware"):
            tr_col.add_rollout(run_rollout(sc, ForgePolicyRunner(p), rollout_config=RolloutConfig(planning_interval=2)))
    for sc in va_scs:
        va_col.add_rollout(run_rollout(sc, ForgePolicyRunner("risk_aware"), rollout_config=RolloutConfig(planning_interval=2)))
    tr_p = tmp_path / "train.jsonl"
    va_p = tmp_path / "val.jsonl"
    write_jsonl_atomic(tr_p, tr_col.sorted_dicts())
    write_jsonl_atomic(va_p, va_col.sorted_dicts())
    return tr_p, va_p


def test_loader_inspector_and_teacher_filtering(tmp_path: Path) -> None:
    tr_p, va_p = _make_mini_dataset(tmp_path)
    # Append malformed line to verify quarantine without silent drop
    with open(tr_p, "a", encoding="utf-8") as f:
        f.write("{broken-json\n")

    loaded = load_forge_jsonl(tr_p)
    assert len(loaded.quarantined) == 1
    assert loaded.error_counts["malformed_json"] == 1

    audit = inspect_dataset(loaded)
    assert "risk_aware" in audit["policy_distribution"]
    assert "primary_sector_distribution" in audit

    dcfg = TrainingDataConfig(approved_teachers=["risk_aware"])
    tr_sp = filter_teacher_records(loaded, dcfg, split_name="train")
    va_sp = filter_teacher_records(load_forge_jsonl(va_p), dcfg, split_name="val")
    assert all(r["policy_name"] == "risk_aware" for r in tr_sp.records)
    assert all(r["level"] == "decision" for r in tr_sp.records)
    assert_no_split_contamination(tr_sp, va_sp)

    # Leakage detection check
    with pytest.raises(DatasetError):
        assert_no_split_contamination(tr_sp, tr_sp)


def test_feature_and_target_encoders(tmp_path: Path) -> None:
    tr_p, va_p = _make_mini_dataset(tmp_path)
    dcfg = TrainingDataConfig(approved_teachers=["risk_aware"])
    tr_sp = filter_teacher_records(load_forge_jsonl(tr_p), dcfg, split_name="train")
    enc = FeatureEncoder()
    X_raw = enc.encode_records(tr_sp.records)
    assert X_raw.shape == (len(tr_sp.records), FEATURE_DIM)
    assert np.all(np.isfinite(X_raw))

    X_norm = enc.fit_transform(X_raw)
    assert np.all(np.isfinite(X_norm))
    rebuilt = FeatureEncoder.from_dict(enc.to_dict())
    assert np.allclose(rebuilt.mean, enc.mean)

    y = TargetEncoder.encode_records(tr_sp.records)
    assert set(y.keys()) == set(HEAD_SIZES.keys())
    for head, n_cls in HEAD_SIZES.items():
        assert y[head].min() >= 0 and y[head].max() < n_cls


def test_model_forward_train_repro_and_safe_checkpoint(tmp_path: Path) -> None:
    tr_p, va_p = _make_mini_dataset(tmp_path)
    dcfg = TrainingDataConfig(approved_teachers=["risk_aware"])
    tr_sp = filter_teacher_records(load_forge_jsonl(tr_p), dcfg, split_name="train")
    va_sp = filter_teacher_records(load_forge_jsonl(va_p), dcfg, split_name="val")
    enc = FeatureEncoder()
    X_tr = enc.fit_transform(enc.encode_records(tr_sp.records))
    X_va = enc.transform(enc.encode_records(va_sp.records))
    y_tr = TargetEncoder.encode_records(tr_sp.records)
    y_va = TargetEncoder.encode_records(va_sp.records)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert resolve_device(dev) == torch.device(dev)
    m = TacticalPolicyMLP(FEATURE_DIM, ModelConfig(hidden_dims=[32, 16]))
    out = m(torch.from_numpy(X_tr[:4]))
    for head, n_cls in HEAD_SIZES.items():
        assert out[head].shape == (4, n_cls)

    tcfg = TrainerConfig(epochs=5, batch_size=8, seed=123, device=dev)
    r1 = train_tactical_policy(X_tr, y_tr, X_va, y_va, model_config=ModelConfig(hidden_dims=[32, 16]), trainer_config=tcfg)
    r2 = train_tactical_policy(X_tr, y_tr, X_va, y_va, model_config=ModelConfig(hidden_dims=[32, 16]), trainer_config=tcfg)
    assert r1.val_loss_best == r2.val_loss_best

    ckpt_dir = tmp_path / "ckpt_01"
    save_checkpoint(
        ckpt_dir, model=r1.model, feature_encoder=enc, model_id="m_test",
        model_version="v0.1", teacher_policy="risk_aware", dataset_id="ds",
        dataset_sha256="abc", training_config={}, training_seed=123,
        epochs_ran=r1.epochs_ran, best_epoch=r1.best_epoch, val_metrics=r1.val_metrics,
    )
    loaded_m, loaded_enc, meta = load_checkpoint(ckpt_dir, device=dev)
    assert meta["model_id"] == "m_test"
    assert loaded_m.parameter_count() == r1.model.parameter_count()

    # Tampered weights must fail SHA-256 verification
    (ckpt_dir / "weights.pt").write_bytes(b"corrupted")
    with pytest.raises(CheckpointError):
        load_checkpoint(ckpt_dir, device=dev)


def test_inference_adapter_fallback_and_real_kernel_eval(tmp_path: Path) -> None:
    tr_p, va_p = _make_mini_dataset(tmp_path)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = FoundryConfig(
        output_dir=str(tmp_path / "foundry"),
        registry_db_path=str(tmp_path / "reg.sqlite3"),
        model=ModelConfig(hidden_dims=[32, 16]),
        trainer=TrainerConfig(epochs=4, batch_size=8, seed=7, device=dev),
        evaluation={"scenario_count": 10, "base_seed": 88000, "steps": 8, "policies": ["freeburn", "risk_aware", "foundry_learned"]},
        promotion=PromotionCriteria(min_eval_scenarios=5),
    )
    out = run_foundry_pipeline(train_dataset_path=tr_p, val_dataset_path=va_p, config=cfg, model_id="mdl_unit_01")
    assert out["model_id"] == "mdl_unit_01"
    assert out["evaluation"]["scenario_count"] == 10
    assert out["promotion"]["decision"] in ("PROMOTED", "REJECTED")
    assert (Path(out["run_dir"]) / "report.md").exists()

    # Fallback test: broken engine must fall back cleanly to deterministic risk_aware
    class _BrokenEngine:
        model_id = "broken"
        model_version = "0.0"

        def predict(self, obs):
            raise RuntimeError("boom")

    sc = generate_scenario(seed=91000, family=ScenarioFamily.BASELINE, steps=6)
    bad_adapter = FoundryPolicyAdapter(_BrokenEngine())  # type: ignore[arg-type]
    res = run_rollout(sc, bad_adapter, rollout_config=RolloutConfig(planning_interval=2))  # type: ignore[arg-type]
    assert bad_adapter.fallback_count >= 1
    assert res.metrics["ticks_executed"] >= 1

    reg = FoundryRegistry(tmp_path / "reg.sqlite3")
    try:
        assert len(reg.list_models()) == 1
        assert len(reg.list_promotions()) == 1
    finally:
        reg.close()


def test_promotion_rejects_underperforming_candidate() -> None:
    dec = evaluate_promotion(
        candidate_model_id="bad_cand",
        champion_name="risk_aware",
        candidate_summary={
            "burned_area_ha": {"mean": 250.0},
            "asset_survival": {"mean": 0.90},
            "total_utility": {"mean": -200.0},
            "action_feasibility_rate": {"mean": 0.80},
            "hard_violation_rate": 0.2,
            "avg_decision_latency_ms": {"mean": 1.0},
        },
        champion_summary={
            "burned_area_ha": {"mean": 180.0},
            "asset_survival": {"mean": 1.0},
            "total_utility": {"mean": -100.0},
        },
        val_metrics={"heads": {"primary_sector": {"macro_f1": 0.02}}},
        scenario_count=100,
        fallback_rate=0.1,
    )
    assert not dec.promoted
    assert dec.decision == "REJECTED"
    assert len(dec.regressions) >= 5


def test_foundry_cli_commands(tmp_path: Path) -> None:
    tr_p, va_p = _make_mini_dataset(tmp_path)
    assert foundry_main(["inspect-dataset", "--input", str(tr_p)]) == 0
    assert foundry_main(["prepare-data", "--train", str(tr_p), "--val", str(va_p)]) == 0
    ckpt = tmp_path / "cli_ckpt"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert foundry_main([
        "train", "--train", str(tr_p), "--val", str(va_p),
        "--epochs", "3", "--batch-size", "8", "--device", dev,
        "--model-id", "cli_m1", "--out", str(ckpt),
    ]) == 0
    assert foundry_main(["run-policy", "--checkpoint", str(ckpt), "--seed", "99999", "--steps", "6", "--device", dev]) == 0
