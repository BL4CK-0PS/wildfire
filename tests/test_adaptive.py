"""Tests for FIRELINE Adaptive Intelligence v0.1 (real kernel + PPO tests)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from fireline.adaptive import (
    ACTION_DIMS,
    AdaptiveEnvConfig,
    AdaptivePromotionCriteria,
    AdaptiveRegistry,
    AdaptiveRewardConfig,
    FirelineRLEnv,
    RolloutBuffer,
    StateEncoder,
    compute_action_mask,
    compute_step_reward,
    decode_action_to_directive,
    evaluate_adaptive_promotion,
    is_action_valid,
    run_reward_sanity_check,
)
from fireline.adaptive.cli import main as adaptive_main
from fireline.forge import ScenarioFamily, generate_scenario

HAS_TORCH = importlib.util.find_spec("torch") is not None


# --- Environment, Encoders, Masking & Determinism (always run, real SimulationKernel) ---


def test_env_reset_step_determinism_and_truncation() -> None:
    sc = generate_scenario(seed=77, family=ScenarioFamily.WIND_SHIFT, steps=8)
    env1 = FirelineRLEnv(env_config=AdaptiveEnvConfig(planning_interval=2, max_ticks=8))
    env2 = FirelineRLEnv(env_config=AdaptiveEnvConfig(planning_interval=2, max_ticks=8))
    obs1, info1 = env1.reset(scenario=sc)
    obs2, info2 = env2.reset(scenario=sc)
    assert np.allclose(obs1, obs2)
    assert obs1.shape == (106,)
    assert np.all(np.isfinite(obs1))

    done1 = False
    while not done1:
        m = env1.get_action_mask()
        act = {h: int(np.flatnonzero(m[h])[0]) for h in ACTION_DIMS}
        o1, r1, t1, tr1, i1 = env1.step(act)
        o2, r2, t2, tr2, i2 = env2.step(act)
        assert np.allclose(o1, o2)
        assert r1 == r2 and t1 == t2 and tr1 == tr2
        done1 = t1 or tr1

    em1 = env1.episode_metrics()
    em2 = env2.episode_metrics()
    assert em1["burned_area_ha"] == em2["burned_area_ha"]
    assert em1["episode_reward"] == em2["episode_reward"]
    assert em1["invalid_actions"] == 0
    # Verify termination and truncation are mutually exclusive
    assert not (i1["terminated"] and i1["truncated"])


def test_invalid_action_rejected_and_falls_back_safely() -> None:
    sc = generate_scenario(seed=15, family=ScenarioFamily.LIMITED_RESOURCE, steps=8)
    env = FirelineRLEnv(env_config=AdaptiveEnvConfig(planning_interval=2, max_ticks=8))
    env.reset(scenario=sc)
    # Out-of-range action must be rejected, penalized, and fall back without crashing
    _, rew, _, _, info = env.step({"strategy": 99, "sector": 0, "task": 0, "resource_mode": 0})
    assert info["invalid_action"] is True
    assert info["fallback_reason"].startswith("invalid_rl_action:")
    assert info["hard_violation"] is True
    assert info["reward_components"]["invalid_action"] < 0.0
    assert env.episode_metrics()["invalid_actions"] == 1


def test_action_mask_and_contract_decoding() -> None:
    sc = generate_scenario(seed=22, family=ScenarioFamily.BASELINE, steps=10)
    env = FirelineRLEnv(env_config=AdaptiveEnvConfig(planning_interval=2, max_ticks=10))
    env.reset(scenario=sc)
    assert env._obs is not None
    masks = compute_action_mask(env._obs)
    assert set(masks.keys()) == set(ACTION_DIMS.keys())
    for h, dim in ACTION_DIMS.items():
        assert masks[h].shape == (dim,)
        assert masks[h].dtype == np.bool_
        assert masks[h].any()

    valid_act = {h: int(np.flatnonzero(masks[h])[0]) for h in ACTION_DIMS}
    ok, errs = is_action_valid(valid_act, masks)
    assert ok and not errs

    directive, adj_obj = decode_action_to_directive(valid_act, env._obs)
    assert directive.based_on_tick == env._obs.context.tick
    assert len(directive.priority_sectors) == 1
    assert adj_obj.max_active_drops_per_tick >= 1


def test_state_encoder_roundtrip_and_mismatch_rejection() -> None:
    sc = generate_scenario(seed=5, family=ScenarioFamily.BASELINE, steps=8)
    env = FirelineRLEnv(env_config=AdaptiveEnvConfig(max_ticks=8))
    env.reset(scenario=sc)
    assert env._obs is not None
    enc = StateEncoder()
    raw = enc.encode_raw(env._obs)
    enc.fit(np.vstack([raw, raw + 0.1]))
    d = enc.to_dict()
    rebuilt = StateEncoder.from_dict(d)
    assert np.allclose(enc.encode(env._obs), rebuilt.encode(env._obs))

    bad = dict(d)
    bad["schema_version"] = "wrong_v99"
    with pytest.raises(ValueError):
        StateEncoder.from_dict(bad)


def test_gae_distinguishes_terminated_vs_truncated() -> None:
    buf = RolloutBuffer()
    dummy_obs = np.zeros(106, dtype=np.float32)
    dummy_act = {h: 0 for h in ACTION_DIMS}
    dummy_mask = {h: np.ones(d, dtype=bool) for h, d in ACTION_DIMS.items()}

    # Step 0: truncated with bootstrap value 10.0
    buf.add(
        obs=dummy_obs, action=dummy_act, mask=dummy_mask,
        reward=1.0, value=2.0, log_prob=-1.0,
        terminated=False, truncated=True, next_value_bootstrap=10.0,
    )
    # Step 1: terminated (no bootstrap -> next_val=0)
    buf.add(
        obs=dummy_obs, action=dummy_act, mask=dummy_mask,
        reward=1.0, value=2.0, log_prob=-1.0,
        terminated=True, truncated=False, next_value_bootstrap=10.0,
    )
    adv, ret = buf.compute_gae(last_value=0.0, gamma=0.9, gae_lambda=0.95)
    # Step 0 delta = 1 + 0.9*10 - 2 = 8.0
    assert np.isclose(adv[0], 8.0)
    # Step 1 delta = 1 + 0 - 2 = -1.0
    assert np.isclose(adv[1], -1.0)
    assert np.allclose(ret, adv + 2.0)


def test_reward_decomposition_and_clipping() -> None:
    r = compute_step_reward(
        burned_delta_ha=5.0, asset_loss_delta_priority=0.0, exposure_delta=-0.2,
        containment_delta=0.1, suppressed_cells=4, breach_delta=0,
        water_delta=20.0, drops_delta=1, invalid_action=False,
        crew_hazard_intensity=0.3, terminated=True, extinguished=True,
        catastrophe=False, all_assets_saved=True,
        config=AdaptiveRewardConfig(step_reward_clip=10.0),
    )
    assert r.clipped is True
    assert r.reward == 10.0
    assert r.raw_reward > 10.0
    assert not r.hard_violation


def test_reward_sanity_check_and_promotion_registry(tmp_path: Path) -> None:
    res = run_reward_sanity_check(scenario_count=4, base_seed=4500, steps=10)
    assert "risk_aware" in res["policies"]
    assert "freeburn" in res["policies"]
    assert "random_valid" in res["policies"]

    dec = evaluate_adaptive_promotion(
        candidate_model_id="ppo_bad",
        champion_name="risk_aware",
        candidate_summary={"asset_survival": {"mean": 0.8}, "directive_rejection_rate": 0.1, "hard_violation_rate": 0.2, "total_utility": {"mean": -300}, "burned_area_ha": {"mean": 400}},
        champion_summary={"asset_survival": {"mean": 1.0}, "total_utility": {"mean": -100}, "burned_area_ha": {"mean": 200}},
        scenario_count=100,
        family_deltas={"wind_shift": -120.0},
        criteria=AdaptivePromotionCriteria(min_eval_scenarios=50),
    )
    assert not dec.promoted and dec.decision == "REJECTED"

    reg = AdaptiveRegistry(tmp_path / "reg.sqlite3")
    try:
        reg.register("ppo_bad", "/tmp/c", "hash", 5, {"reward": 1.0})
        reg.record_decision(dec)
        assert reg.list_models()[0]["status"] == "rejected"
        assert len(reg.list_promotions()) == 1
    finally:
        reg.close()


def test_adaptive_cli_sanity_check_and_compare(tmp_path: Path) -> None:
    assert adaptive_main(["sanity-check", "--scenarios", "3", "--steps", "8", "--out", str(tmp_path / "sc.json")]) == 0
    assert (tmp_path / "sc.json").exists()
    assert adaptive_main(["compare", "--scenarios", "2", "--steps", "8", "--policies", "freeburn,risk_aware", "--out", str(tmp_path / "cmp.json")]) == 0
    assert (tmp_path / "cmp.json").exists()


# --- PyTorch PPO tests (execute automatically once torch is installed) ---


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch (torch) not installed in current venv")
def test_ppo_network_update_checkpoint_and_inference(tmp_path: Path) -> None:
    import torch
    from fireline.adaptive.checkpoint import load_adaptive_checkpoint
    from fireline.adaptive.config import AdaptiveConfig, PPOConfig
    from fireline.adaptive.inference import AdaptiveInferenceAdapter
    from fireline.adaptive.trainer import train_ppo_agent
    from fireline.forge.rollout import run_rollout

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = AdaptiveConfig(
        output_dir=str(tmp_path / "adp"),
        registry_db_path=str(tmp_path / "reg.sqlite3"),
        env=AdaptiveEnvConfig(planning_interval=2, max_ticks=8, seed=100),
        ppo=PPOConfig(rollout_steps=16, total_updates=2, ppo_epochs=2, batch_size=8, device=device, checkpoint_every_updates=1),
    )
    rep = train_ppo_agent(cfg, model_id="ppo_smoke")
    assert rep["device_used"] == device
    assert rep["updates_completed"] == 2
    assert Path(rep["checkpoint_dir"], "weights.pt").exists()
    assert Path(rep["checkpoint_dir"], "optimizer.pt").exists()

    # Verify model parameters ACTUALLY changed after optimizer updates
    m_before, _, _, _ = load_adaptive_checkpoint(rep["checkpoint_dir"], device=device)
    before_params = [p.detach().clone() for p in m_before.parameters()]

    # Resume test
    rep2 = train_ppo_agent(cfg, resume_from=rep["checkpoint_dir"], model_id="ppo_smoke")
    assert rep2["updates_completed"] == 4
    m_after, _, _, _ = load_adaptive_checkpoint(rep2["checkpoint_dir"], device=device)
    deltas = [float((a - b).abs().max().item()) for a, b in zip(m_after.parameters(), before_params)]
    assert max(deltas) > 0.0, "Model parameters did not change after PPO updates!"

    # Inference adapter on real SimulationKernel
    adapter = AdaptiveInferenceAdapter(rep["checkpoint_dir"], device=device, deterministic=True)
    sc = generate_scenario(seed=99999, steps=8)
    roll = run_rollout(sc, adapter)
    assert roll.metrics["ticks_executed"] >= 1
    assert adapter.fallback_count == 0


def test_optimizer_costs_match_authoritative_unit_specs() -> None:
    from fireline.agents import UNIT_SPECS
    from fireline.intelligence.optimizer import UNIT_CAPABILITIES

    assert UNIT_CAPABILITIES["engine"]["drop_cost"] == UNIT_SPECS["engine"].suppress_cost
    assert UNIT_CAPABILITIES["dozer"]["drop_cost"] == UNIT_SPECS["dozer"].firebreak_cost
    assert UNIT_CAPABILITIES["crew"]["drop_cost"] == UNIT_SPECS["crew"].suppress_cost
    assert UNIT_CAPABILITIES["aerial"]["drop_cost"] == UNIT_SPECS["aerial"].suppress_cost


def test_decoder_keeps_units_on_fire_front_not_empty_grass() -> None:
    from fireline.adaptive.diagnostics import run_decision_diagnostics
    from fireline.forge import generate_scenario_batch
    from fireline.intelligence import build_action_plan, heuristic_risk_map
    from fireline.forge.observation_builder import build_forge_observation
    from fireline.forge.rollout import _units_from_scenario, _apply_terrain_modifiers
    from fireline.kernel import SimulationKernel
    from fireline.contracts import ObjectiveWeights, StrategyMode, TacticalDirective

    sc = generate_scenario(seed=120000, family=ScenarioFamily.WIND_DRIVEN, steps=16)
    k = SimulationKernel(sc.to_kernel_scenario(), units=_units_from_scenario(sc))
    _apply_terrain_modifiers(k, sc)
    obs, ro, rmap = build_forge_observation(k, sc)
    d = TacticalDirective(
        based_on_state_version=obs.context.state_version,
        based_on_tick=obs.context.tick,
        strategy=StrategyMode.ASSET_PROTECTION,
        weights=ObjectiveWeights(asset_protection=0.65, area_containment=0.25, resource_conservation=0.10),
        priority_sectors=["S21"],
        rationale="v0.2 regression test",
    )
    plan = build_action_plan(ro, k.scenario, ro.units, d, rmap, state_version=obs.context.state_version, external_tick=obs.context.tick, asset_ids=sc.mission.asset_ids)
    active = np.argwhere(ro.burn_state == 1)
    assert len(plan.assignments) >= 1
    for a in plan.assignments:
        dist = float(np.hypot(active[:, 0] - a.target.row, active[:, 1] - a.target.col).min())
        assert dist <= 2.5, f"{a.unit_id} targeted ({a.target.row},{a.target.col}) {dist:.1f} cells from fire!"
