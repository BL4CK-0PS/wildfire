"""Focused tests for FIRELINE Adaptive Intelligence v0.6 continuous objective actor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fireline.adaptive.continuous_policy import (
    ContinuousInferenceAdapter,
    ContinuousObjectiveActorCritic,
    collect_adaption_teacher_dataset,
    decode_continuous_to_directive,
    load_continuous_checkpoint,
    save_continuous_checkpoint,
    supervised_warmstart_continuous,
    train_continuous_ppo,
    validate_continuous_action,
)
from fireline.adaptive.state_encoder import StateEncoder
from fireline.forge.observation_builder import build_forge_observation
from fireline.forge.rollout import _apply_terrain_modifiers, _units_from_scenario
from fireline.forge.scenario_generator import generate_scenario_batch
from fireline.kernel import SimulationKernel

torch = pytest.importorskip("torch")


def test_continuous_action_validation_and_decoding_contract() -> None:
    bad = {"strategy": 0, "weight_logits": np.array([np.nan, 0.0, 0.0]), "sector_scores": np.zeros(16), "asset_scores": np.zeros(4)}
    ok, errs = validate_continuous_action(bad)
    assert not ok and any("non_finite" in e for e in errs)

    sc = generate_scenario_batch(1, base_seed=1090000, steps=12)[0]
    k = SimulationKernel(sc.to_kernel_scenario(), units=_units_from_scenario(sc))
    _apply_terrain_modifiers(k, sc)
    obs, _, _ = build_forge_observation(k, sc)

    good = {
        "strategy": 1,  # head_fire
        "weight_logits": np.array([-0.5, 1.2, -1.0], dtype=np.float32),
        "sector_scores": np.linspace(0.0, 1.0, 16, dtype=np.float32),
        "asset_scores": np.array([0.1, 0.9, 0.4, 0.2], dtype=np.float32),
    }
    d, obj = decode_continuous_to_directive(good, obs)
    total = d.weights.asset_protection + d.weights.area_containment + d.weights.resource_conservation
    assert abs(total - 1.0) < 1e-3
    assert 1 <= len(d.priority_sectors) <= 3
    assert len(d.priority_assets) >= 1
    assert obj.area_containment_weight == d.weights.area_containment


def test_continuous_model_logprob_match_cpu_and_cuda() -> None:
    for dev_name in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        torch.manual_seed(0)
        m = ContinuousObjectiveActorCritic().to(dev_name)
        x = torch.randn(6, 106, device=dev_name)
        acts, lp1, v1 = m.act(x, deterministic=False)
        lp2, ent, v2 = m.evaluate_actions(x, acts)
        assert torch.allclose(lp1, lp2, atol=1e-5)
        assert torch.allclose(v1, v2, atol=1e-5)
        assert torch.all(torch.isfinite(ent))


def test_v06_teacher_collect_warmstart_ppo_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    train_sc = generate_scenario_batch(4, base_seed=1091000, steps=10)
    val_sc = generate_scenario_batch(2, base_seed=1092000, steps=10)
    ds = collect_adaption_teacher_dataset(train_sc, planning_interval=2)
    assert ds["raw_obs"].shape[0] >= 12
    assert ds["weight_logits"].shape[1] == 3

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ContinuousObjectiveActorCritic().to(dev)
    enc = StateEncoder()
    ws = supervised_warmstart_continuous(model, ds, enc, device=dev, epochs=10, batch_size=8)
    assert ws["loss_last"] < ws["loss_first"]

    rep = train_continuous_ppo(
        model, enc, train_sc, val_sc,
        output_dir=tmp_path / "v06",
        model_id="smoke_v06",
        device=str(dev),
        total_updates=2,
        rollout_steps=16,
        batch_size=8,
        ppo_epochs=2,
        eval_every=1,
    )
    assert len(rep["history"]) == 2
    loaded, l_enc, meta = load_continuous_checkpoint(rep["best_checkpoint_dir"], device="cpu")
    assert l_enc.is_fitted
    assert meta["model_type"] == "ContinuousObjectiveActorCritic"

    # Adapter smoke test + safe fallback check
    ad = ContinuousInferenceAdapter(rep["best_checkpoint_dir"], device="cpu")
    k = SimulationKernel(val_sc[0].to_kernel_scenario(), units=_units_from_scenario(val_sc[0]))
    _apply_terrain_modifiers(k, val_sc[0])
    obs, ro, rmap = build_forge_observation(k, val_sc[0])
    dec = ad.decide(obs, ro, k.scenario, val_sc[0], rmap)
    assert dec.model_plan is not None
    assert ad.fallback_count == 0
