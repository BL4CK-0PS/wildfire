"""Focused tests for FIRELINE Adaptive Intelligence v0.3 (teacher transfer, family norm, CUDA smoke)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from fireline.adaptive.checkpoint import load_adaptive_checkpoint, save_adaptive_checkpoint
from fireline.adaptive.config import AdaptiveConfig, AdaptiveEnvConfig, PPOConfig
from fireline.adaptive.network import MaskedActorCritic, resolve_device
from fireline.adaptive.ppo import RunningFamilyStats
from fireline.adaptive.state_encoder import StateEncoder
from fireline.adaptive.teacher import teacher_kl_loss, transfer_foundry_to_actor
from fireline.adaptive.trainer import train_ppo_agent
from fireline.forge.scenario_generator import generate_scenario_batch

torch = pytest.importorskip("torch")
FOUNDRY_CKPT = Path("artifacts/foundry/checkpoints/mdl_a0e452261e55")
PPO_V02_CKPT = Path("artifacts/adaptive/checkpoints/ppo_gpu_v02")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_teacher_transfer_rejects_incompatible_tanh_actor() -> None:
    if not FOUNDRY_CKPT.exists():
        pytest.skip("Foundry teacher checkpoint not present")
    model = MaskedActorCritic(actor_arch="tanh")
    enc = StateEncoder()
    with pytest.raises(ValueError, match="Incompatible PPO actor_arch"):
        transfer_foundry_to_actor(model, FOUNDRY_CKPT, enc, device="cpu")


def test_teacher_transfer_parity_and_preserves_source_checkpoint() -> None:
    if not FOUNDRY_CKPT.exists():
        pytest.skip("Foundry teacher checkpoint not present")
    weights_path = FOUNDRY_CKPT / "weights.pt"
    sha_before = _sha256(weights_path)

    torch.manual_seed(123)
    dev = resolve_device("auto")
    model = MaskedActorCritic(hidden_dims=[128, 64], actor_arch="foundry_ln_gelu").to(dev)
    critic_before = {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if k.startswith(("critic_net.", "value_head."))
    }

    enc = StateEncoder()
    teacher, report = transfer_foundry_to_actor(model, FOUNDRY_CKPT, enc, device=dev)

    # 1. Source Foundry checkpoint untouched
    assert _sha256(weights_path) == sha_before
    # 2. Critic parameters MUST NOT be overwritten by teacher transfer
    for k, before_t in critic_before.items():
        assert torch.equal(model.state_dict()[k], before_t), f"Critic param '{k}' was mutated!"

    assert enc.is_fitted
    assert report["teacher_model_id"] == "mdl_a0e452261e55"
    assert report["excluded_teacher_heads"] == ["priority_asset_idx"]
    for head in ("strategy", "sector", "task"):
        assert report["max_abs_logit_diff"][head] < 1e-4
        assert report["prediction_agreement"][head] == 1.0

    # 3. Verify resource_mode head starts biased toward 'balanced' (index 1)
    rm_bias = model.actor_heads["resource_mode"].bias.detach().cpu().numpy()
    assert int(np.argmax(rm_bias)) == 1

    # 4. Prove transferred parameters are actually USED in the student forward pass
    x = torch.randn(8, 106, device=dev)
    masks = {
        "strategy": torch.ones(8, 4, dtype=torch.bool, device=dev),
        "sector": torch.ones(8, 16, dtype=torch.bool, device=dev),
        "task": torch.ones(8, 5, dtype=torch.bool, device=dev),
        "resource_mode": torch.ones(8, 3, dtype=torch.bool, device=dev),
    }
    kl = teacher_kl_loss(model, teacher, x, masks)
    assert float(kl.item()) < 1e-5
    with torch.no_grad():
        base_logits = model.actor_heads["sector"](model.actor_net(x)).clone()
        model.actor_heads["sector"].weight.add_(0.5)
        perturbed_logits = model.actor_heads["sector"](model.actor_net(x))
        assert not torch.allclose(base_logits, perturbed_logits)
        model.actor_heads["sector"].weight.sub_(0.5)

    # 5. Prove gradients flow through transferred layers and update the student
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    w_before = model.actor_heads["strategy"].weight.detach().clone()
    # Perturb lightly so KL loss has non-zero gradient to pull back
    with torch.no_grad():
        model.actor_heads["strategy"].weight.add_(0.1)
    w_perturbed = model.actor_heads["strategy"].weight.detach().clone()
    loss = teacher_kl_loss(model, teacher, x, masks)
    opt.zero_grad()
    loss.backward()
    assert model.actor_heads["strategy"].weight.grad is not None
    assert float(model.actor_heads["strategy"].weight.grad.abs().sum().item()) > 0.0
    opt.step()
    assert not torch.equal(model.actor_heads["strategy"].weight.detach(), w_perturbed)
    assert not torch.equal(w_before, w_perturbed)


def test_teacher_transfer_cpu_and_cuda_parity_and_determinism() -> None:
    if not FOUNDRY_CKPT.exists():
        pytest.skip("Foundry teacher checkpoint not present")
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    outputs: dict[str, np.ndarray] = {}
    x_cpu = np.random.default_rng(42).standard_normal((4, 106)).astype(np.float32)

    for dev_name in devices:
        torch.manual_seed(7)
        m1 = MaskedActorCritic(hidden_dims=[128, 64], actor_arch="foundry_ln_gelu").to(dev_name)
        e1 = StateEncoder()
        _, rep = transfer_foundry_to_actor(m1, FOUNDRY_CKPT, e1, device=dev_name, sample_raw_obs=x_cpu)
        assert rep["prediction_agreement"] == {"strategy": 1.0, "sector": 1.0, "task": 1.0}
        xt = torch.from_numpy(x_cpu).to(dev_name)
        with torch.no_grad():
            outputs[dev_name] = m1.actor_heads["sector"](m1.actor_net(xt)).cpu().numpy()

        # Determinism check on same device & seed
        torch.manual_seed(7)
        m2 = MaskedActorCritic(hidden_dims=[128, 64], actor_arch="foundry_ln_gelu").to(dev_name)
        e2 = StateEncoder()
        transfer_foundry_to_actor(m2, FOUNDRY_CKPT, e2, device=dev_name, sample_raw_obs=x_cpu)
        with torch.no_grad():
            out2 = m2.actor_heads["sector"](m2.actor_net(xt)).cpu().numpy()
        assert np.allclose(outputs[dev_name], out2, atol=1e-6)

    if "cuda" in outputs:
        assert np.allclose(outputs["cpu"], outputs["cuda"], atol=1e-4)


def test_family_scaled_advantage_normalization_balances_variance_and_preserves_catastrophe() -> None:
    stats = RunningFamilyStats()
    # Warm up two families with wildly different variance
    rng = np.random.default_rng(7)
    normal_adv = rng.normal(0.0, 20.0, size=64).astype(np.float32)
    spot_adv = rng.normal(0.0, 500.0, size=64).astype(np.float32)
    stats.update("baseline_wildfire", normal_adv)
    stats.update("spotting_and_secondary_ignition", spot_adv)

    # Now evaluate a mild normal win (+20), a normal loss (-20), and a spotting catastrophe (-900)
    batch_adv = np.array([20.0, -20.0, 50.0, -900.0, -50.0, 30.0, -10.0, 0.0], dtype=np.float32)
    batch_fam = [
        "baseline_wildfire",
        "baseline_wildfire",
        "spotting_and_secondary_ignition",
        "spotting_and_secondary_ignition",
        "baseline_wildfire",
        "baseline_wildfire",
        "spotting_and_secondary_ignition",
        "baseline_wildfire",
    ]
    scaled = stats.scale_advantages(batch_adv, batch_fam)
    assert np.all(np.isfinite(scaled))
    # Normal-family signal is NOT crushed to near-zero by spotting's 500 std
    assert abs(float(scaled[0] - scaled[1])) > 0.3
    # Catastrophic spotting outcome remains strongly negative!
    assert float(scaled[3]) < -0.5


def test_checkpoint_roundtrip_and_v02_backward_compat(tmp_path: Path) -> None:
    model = MaskedActorCritic(hidden_dims=[128, 64], actor_arch="foundry_ln_gelu")
    enc = StateEncoder().fit(np.random.randn(20, 106).astype(np.float32))
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    ckpt = tmp_path / "adp_v03"
    save_adaptive_checkpoint(
        ckpt,
        model=model,
        optimizer=opt,
        state_encoder=enc,
        model_id="test_v03",
        ppo_config={"actor_arch": "foundry_ln_gelu"},
        reward_config={},
        training_seed=1,
        dataset_hash="abc",
        episode_count=1,
        update_count=1,
        train_metrics={},
        teacher_init_report={"teacher_model_id": "mdl_test"},
    )
    loaded, loaded_enc, meta, opt_state = load_adaptive_checkpoint(ckpt, device="cpu", load_optimizer=True)
    assert loaded.actor_arch == "foundry_ln_gelu"
    assert meta["teacher_init"]["teacher_model_id"] == "mdl_test"
    assert loaded_enc.is_fitted
    assert opt_state is not None

    if PPO_V02_CKPT.exists():
        v2_model, _, v2_meta, _ = load_adaptive_checkpoint(PPO_V02_CKPT, device="cpu")
        assert v2_model.actor_arch == "tanh"
        assert v2_meta["model_id"] == "ppo_gpu_v02"


def test_v03_smoke_train_and_resume_real_kernel(tmp_path: Path) -> None:
    if not FOUNDRY_CKPT.exists():
        pytest.skip("Foundry teacher checkpoint not present")
    train_sc = generate_scenario_batch(6, base_seed=770000, steps=12)
    val_sc = generate_scenario_batch(2, base_seed=775000, steps=12)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = AdaptiveConfig(
        output_dir=str(tmp_path / "out"),
        registry_db_path=str(tmp_path / "reg.sqlite3"),
        env=AdaptiveEnvConfig(max_ticks=12, planning_interval=2, seed=770000),
        ppo=PPOConfig(
            seed=99,
            device=device,
            actor_arch="foundry_ln_gelu",
            training_mode="bc_init_teacher_aux",
            teacher_checkpoint=str(FOUNDRY_CKPT),
            teacher_aux_coef=0.15,
            teacher_decay_updates=4,
            advantage_norm_mode="family_scaled",
            lr_schedule="linear",
            rollout_steps=32,
            total_updates=2,
            batch_size=16,
            ppo_epochs=2,
            eval_every_updates=1,
            checkpoint_every_updates=1,
        ),
    )
    rep1 = train_ppo_agent(cfg, train_scenarios=train_sc, val_scenarios=val_sc, model_id="smoke_v03")
    assert rep1["updates_completed"] == 2
    assert rep1["best_checkpoint_dir"] is not None
    assert rep1["teacher_init_summary"]["prediction_agreement"]["strategy"] == 1.0
    assert rep1["history"][0]["teacher_coef_active"] > 0.0
    assert rep1["history"][1]["teacher_coef_active"] < rep1["history"][0]["teacher_coef_active"]

    # Resume test: 1 more update from saved checkpoint
    cfg_res = cfg.model_copy(update={"ppo": cfg.ppo.model_copy(update={"total_updates": 1})})
    rep2 = train_ppo_agent(
        cfg_res,
        train_scenarios=train_sc,
        val_scenarios=val_sc,
        resume_from=rep1["checkpoint_dir"],
        model_id="smoke_v03",
    )
    assert rep2["updates_completed"] == 3
