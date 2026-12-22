"""Focused tests for FIRELINE Adaptive Intelligence v0.5 (v0.3 actor init, wider critic, task-head exclusion)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from fireline.adaptive.action_encoder import ACTION_DIMS
from fireline.adaptive.checkpoint import load_adaptive_checkpoint, save_adaptive_checkpoint
from fireline.adaptive.config import AdaptiveConfig, AdaptiveEnvConfig, AdaptiveRewardConfig, PPOConfig
from fireline.adaptive.network import MaskedActorCritic, resolve_device
from fireline.adaptive.ppo import ppo_update
from fireline.adaptive.rollout_buffer import RolloutBuffer
from fireline.adaptive.state_encoder import StateEncoder
from fireline.adaptive.teacher import is_adaptive_teacher_checkpoint, transfer_adaptive_actor_to_actor
from fireline.adaptive.trainer import train_ppo_agent
from fireline.forge.scenario_generator import generate_scenario_batch

torch = pytest.importorskip("torch")
V03_CKPT = Path("artifacts/adaptive/checkpoints/adaptive_v03_teacher_guided_best")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_v03_actor_transfer_preserves_wider_critic_and_source_sha(tmp_path: Path) -> None:
    if not V03_CKPT.exists():
        pytest.skip("v0.3 checkpoint not present")
    assert is_adaptive_teacher_checkpoint(V03_CKPT)
    sha_before = _sha256(V03_CKPT / "weights.pt")

    torch.manual_seed(11)
    dev = resolve_device("auto")
    student = MaskedActorCritic(
        hidden_dims=[128, 64],
        critic_hidden_dims=[256, 128],
        actor_arch="foundry_ln_gelu",
    ).to(dev)
    critic_before = {
        k: v.detach().clone()
        for k, v in student.state_dict().items()
        if k.startswith(("critic_net.", "value_head."))
    }
    enc = StateEncoder()
    _, report = transfer_adaptive_actor_to_actor(student, V03_CKPT, enc, device=dev)

    assert _sha256(V03_CKPT / "weights.pt") == sha_before
    assert report["teacher_model_id"] == "adaptive_v03_teacher_guided_best"
    assert report["student_critic_hidden_dims"] == [256, 128]
    for h in ACTION_DIMS:
        assert report["max_abs_logit_diff"][h] < 1e-4
        assert report["prediction_agreement"][h] == 1.0
    for k, orig in critic_before.items():
        assert torch.equal(student.state_dict()[k], orig)

    # Checkpoint roundtrip preserves wider critic dims
    ckpt = tmp_path / "v05_roundtrip"
    save_adaptive_checkpoint(
        ckpt, model=student, optimizer=None, state_encoder=enc, model_id="v05_rt",
        ppo_config={}, reward_config={}, training_seed=1, dataset_hash="x",
        episode_count=1, update_count=1, train_metrics={}, teacher_init_report=report,
    )
    loaded, _, meta, _ = load_adaptive_checkpoint(ckpt, device="cpu")
    assert loaded.critic_hidden_dims == [256, 128]
    assert meta["architecture"]["critic_hidden_dims"] == [256, 128]


def test_exclude_task_head_from_loss_gives_zero_task_gradient() -> None:
    dev = resolve_device("auto")
    torch.manual_seed(5)
    model = MaskedActorCritic(
        hidden_dims=[128, 64], critic_hidden_dims=[256, 128], actor_arch="foundry_ln_gelu"
    ).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    active = [h for h in ACTION_DIMS if h != "task"]

    buf = RolloutBuffer()
    rng = np.random.default_rng(3)
    for i in range(16):
        obs_np = rng.standard_normal(106).astype(np.float32)
        masks_np = {h: np.ones(d, dtype=bool) for h, d in ACTION_DIMS.items()}
        ot = torch.from_numpy(obs_np).unsqueeze(0).to(dev)
        mt = {h: torch.from_numpy(masks_np[h]).unsqueeze(0).to(dev) for h in ACTION_DIMS}
        with torch.no_grad():
            at, _, vt = model.act(ot, mt, deterministic=False)
            lp, _, _ = model.evaluate_actions(ot, mt, at, active_heads=active)
        buf.add(
            obs=obs_np,
            action={h: int(at[h][0].item()) for h in ACTION_DIMS},
            mask=masks_np,
            reward=-1.0 if i % 2 == 0 else -3.0,
            value=float(vt[0].item()),
            log_prob=float(lp[0].item()),
            terminated=(i == 15),
            truncated=False,
            family="baseline_wildfire",
        )

    task_w_before = model.actor_heads["task"].weight.detach().clone()
    strat_w_before = model.actor_heads["strategy"].weight.detach().clone()
    cfg = PPOConfig(
        device=str(dev),
        exclude_task_head_from_loss=True,
        value_loss_scale_mode="unit",
        batch_size=8,
        ppo_epochs=2,
    )
    stats = ppo_update(model, opt, buf, last_value=0.0, config=cfg, device=dev)
    assert stats["active_heads_in_loss"] == ["strategy", "sector", "resource_mode"]
    assert torch.equal(model.actor_heads["task"].weight.detach(), task_w_before)
    assert not torch.equal(model.actor_heads["strategy"].weight.detach(), strat_w_before)


def test_v05_smoke_train_real_kernel_and_diagnostics(tmp_path: Path) -> None:
    if not V03_CKPT.exists():
        pytest.skip("v0.3 checkpoint not present")
    train_sc = generate_scenario_batch(6, base_seed=880000, steps=12)
    val_sc = generate_scenario_batch(2, base_seed=885000, steps=12)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = AdaptiveConfig(
        output_dir=str(tmp_path / "out"),
        registry_db_path=str(tmp_path / "reg.sqlite3"),
        env=AdaptiveEnvConfig(max_ticks=12, planning_interval=2, seed=880000),
        reward=AdaptiveRewardConfig(water_penalty_per_unit=-0.025, drop_penalty=-0.15),
        ppo=PPOConfig(
            seed=42,
            device=dev,
            actor_arch="foundry_ln_gelu",
            critic_hidden_dims=[256, 128],
            critic_lr=8e-4,
            value_loss_scale_mode="unit",
            exclude_task_head_from_loss=True,
            training_mode="bc_init_teacher_aux",
            teacher_checkpoint=str(V03_CKPT),
            teacher_aux_coef=0.10,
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
    rep = train_ppo_agent(cfg, train_scenarios=train_sc, val_scenarios=val_sc, model_id="smoke_v05")
    assert rep["updates_completed"] == 2
    last = rep["history"][-1]
    assert last["active_heads_in_loss"] == ["strategy", "sector", "resource_mode"]
    assert "reward_component_means" in last and "water_cost" in last["reward_component_means"]
    assert "per_family_value_mae" in last
    assert "catastrophic_episodes" in last
    if dev == "cuda":
        assert last["cuda_mem_peak_mb"] > 0.0
