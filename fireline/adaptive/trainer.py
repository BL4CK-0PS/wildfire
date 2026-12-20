"""Resumable, teacher-guided PPO training pipeline orchestrator."""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..forge.scenario import ForgeScenario
from ..forge.scenario_generator import generate_scenario_batch
from ..forge.storage import write_json_atomic
from .action_encoder import ACTION_DIMS
from .checkpoint import load_adaptive_checkpoint, save_adaptive_checkpoint
from .config import AdaptiveConfig
from .environment import FirelineRLEnv
from .network import MaskedActorCritic, resolve_device
from .ppo import RunningFamilyStats, ppo_update
from .registry import AdaptiveRegistry
from .rollout_buffer import RolloutBuffer
from .state_encoder import StateEncoder
from .teacher import (
    is_adaptive_teacher_checkpoint,
    load_foundry_teacher,
    transfer_adaptive_actor_to_actor,
    transfer_foundry_to_actor,
)


def _build_optimizer(model: MaskedActorCritic, cfg: AdaptiveConfig) -> torch.optim.Optimizer:
    if cfg.ppo.critic_lr is not None:
        actor_params = list(model.actor_net.parameters()) + list(model.actor_heads.parameters())
        critic_params = list(model.critic_net.parameters()) + list(model.value_head.parameters())
        return torch.optim.Adam(
            [
                {"params": actor_params, "lr": cfg.ppo.learning_rate, "base_lr": cfg.ppo.learning_rate},
                {"params": critic_params, "lr": cfg.ppo.critic_lr, "base_lr": cfg.ppo.critic_lr},
            ],
            eps=1e-5,
        )
    return torch.optim.Adam(
        [{"params": list(model.parameters()), "lr": cfg.ppo.learning_rate, "base_lr": cfg.ppo.learning_rate}],
        eps=1e-5,
    )


def _dataset_hash(scenarios: list[ForgeScenario]) -> str:
    raw = "|".join(s.content_hash() for s in scenarios).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class _BalancedScenarioDeck:
    """Shuffled round-robin deck stratified by scenario family for even exposure."""

    def __init__(self, scenarios: list[ForgeScenario], rng: np.random.Generator) -> None:
        self.rng = rng
        self.by_family: dict[str, list[ForgeScenario]] = {}
        for s in scenarios:
            self.by_family.setdefault(s.family.value, []).append(s)
        self.families = sorted(self.by_family.keys())
        self._queue: list[ForgeScenario] = []
        self._refill()

    def _refill(self) -> None:
        fams = list(self.families)
        self.rng.shuffle(fams)
        max_len = max((len(v) for v in self.by_family.values()), default=0)
        pools = {}
        for f in fams:
            arr = list(self.by_family[f])
            self.rng.shuffle(arr)
            pools[f] = arr
        round_items: list[ForgeScenario] = []
        for idx in range(max_len):
            for f in fams:
                pool = pools[f]
                round_items.append(pool[idx % len(pool)])
        self._queue.extend(round_items)

    def next(self) -> ForgeScenario:
        if not self._queue:
            self._refill()
        return self._queue.pop(0)


def _evaluate_on_validation(
    model: MaskedActorCritic,
    encoder: StateEncoder,
    val_scenarios: list[ForgeScenario],
    cfg: AdaptiveConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Deterministic validation pass strictly disjoint from training & test sets."""
    val_env = FirelineRLEnv(env_config=cfg.env, reward_config=cfg.reward, state_encoder=encoder)
    model.eval()
    rewards: list[float] = []
    burned: list[float] = []
    survival: list[float] = []
    invalid = 0
    for sc in val_scenarios:
        obs, info = val_env.reset(seed=sc.seed, scenario=sc)
        masks = info["action_mask"]
        done = False
        while not done:
            obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
            mask_t = {h: torch.from_numpy(masks[h]).unsqueeze(0).to(device) for h in ACTION_DIMS}
            with torch.no_grad():
                act_t, _, _ = model.act(obs_t, mask_t, deterministic=True)
            action = {h: int(act_t[h][0].item()) for h in ACTION_DIMS}
            obs, _, term, trunc, info = val_env.step(action)
            masks = info["action_mask"]
            done = term or trunc
        em = val_env.episode_metrics()
        rewards.append(float(em["episode_reward"]))
        burned.append(float(em.get("burned_area_ha", em.get("burned_cells", 0.0))))
        survival.append(float(em.get("asset_survival", 0.0)))
        invalid += int(em.get("invalid_actions", 0))
    return {
        "n_val_scenarios": len(val_scenarios),
        "mean_val_reward": round(float(np.mean(rewards)), 4),
        "mean_val_burned_ha": round(float(np.mean(burned)), 2),
        "mean_val_asset_survival": round(float(np.mean(survival)), 4),
        "total_val_invalid_actions": invalid,
    }


def train_ppo_agent(
    config: AdaptiveConfig | None = None,
    *,
    train_scenarios: list[ForgeScenario] | None = None,
    val_scenarios: list[ForgeScenario] | None = None,
    resume_from: str | Path | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Run end-to-end PPO training against authoritative SimulationKernel rollouts."""
    cfg = config or AdaptiveConfig()
    np.random.seed(cfg.ppo.seed)
    torch.manual_seed(cfg.ppo.seed)
    device = resolve_device(cfg.ppo.device)

    scenarios = train_scenarios or generate_scenario_batch(
        count=45, base_seed=cfg.env.seed, steps=cfg.env.max_ticks
    )
    ds_hash = _dataset_hash(scenarios)
    encoder = StateEncoder()
    env = FirelineRLEnv(env_config=cfg.env, reward_config=cfg.reward, state_encoder=encoder)

    start_update = 0
    episode_count = 0
    teacher: torch.nn.Module | None = None
    teacher_init_report: dict[str, Any] | None = None

    if resume_from is not None:
        model, encoder, meta, opt_state = load_adaptive_checkpoint(
            resume_from, device=str(device), load_optimizer=True
        )
        env.state_encoder = encoder
        teacher_init_report = meta.get("teacher_init")
        optimizer = _build_optimizer(model, cfg)
        if opt_state is not None:
            optimizer.load_state_dict(opt_state)
        start_update = int(meta.get("update_count", 0))
        episode_count = int(meta.get("episode_count", 0))
        if cfg.ppo.training_mode == "bc_init_teacher_aux" and cfg.ppo.teacher_checkpoint:
            if is_adaptive_teacher_checkpoint(cfg.ppo.teacher_checkpoint):
                teacher, _, _, _ = load_adaptive_checkpoint(cfg.ppo.teacher_checkpoint, device=str(device))
            else:
                teacher, _, _ = load_foundry_teacher(cfg.ppo.teacher_checkpoint, device=device)
    else:
        # Collect initial raw observations strictly from training scenarios
        init_raw = []
        for sc in scenarios[: min(30, len(scenarios))]:
            env.reset(seed=sc.seed, scenario=sc)
            assert env._obs is not None
            init_raw.append(encoder.encode_raw(env._obs))
        init_mat = np.vstack(init_raw)

        model = MaskedActorCritic(
            input_dim=encoder.feature_dim,
            hidden_dims=cfg.ppo.hidden_dims,
            actor_arch=cfg.ppo.actor_arch,
            critic_hidden_dims=cfg.ppo.critic_hidden_dims,
        ).to(device)

        if cfg.ppo.training_mode in ("bc_init", "bc_init_teacher_aux"):
            if not cfg.ppo.teacher_checkpoint:
                raise ValueError(
                    f"training_mode='{cfg.ppo.training_mode}' requires ppo.teacher_checkpoint."
                )
            if is_adaptive_teacher_checkpoint(cfg.ppo.teacher_checkpoint):
                teacher_loaded, teacher_init_report = transfer_adaptive_actor_to_actor(
                    model,
                    cfg.ppo.teacher_checkpoint,
                    encoder,
                    device=device,
                    sample_raw_obs=init_mat,
                )
            else:
                teacher_loaded, teacher_init_report = transfer_foundry_to_actor(
                    model,
                    cfg.ppo.teacher_checkpoint,
                    encoder,
                    device=device,
                    sample_raw_obs=init_mat,
                )
            if cfg.ppo.training_mode == "bc_init_teacher_aux":
                teacher = teacher_loaded
        else:
            encoder.fit(init_mat)

        optimizer = _build_optimizer(model, cfg)

    resolved_id = model_id or f"ppo_{hashlib.sha256(f'{ds_hash}|{cfg.ppo.seed}'.encode()).hexdigest()[:10]}"
    out_dir = Path(cfg.output_dir)
    ckpt_dir = out_dir / "checkpoints" / resolved_id
    best_ckpt_dir = out_dir / "checkpoints" / f"{resolved_id}_best"
    run_dir = out_dir / "runs" / resolved_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if teacher_init_report is not None:
        write_json_atomic(run_dir / "teacher_transfer_report.json", teacher_init_report)

    rng = np.random.default_rng(cfg.ppo.seed)
    deck = _BalancedScenarioDeck(scenarios, rng)
    family_stats = RunningFamilyStats()
    buffer = RolloutBuffer()
    history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    family_episode_counts: Counter[str] = Counter()
    best_val_reward = float("-inf")
    best_update = 0
    no_improve_evals = 0
    t0 = time.perf_counter()

    cur_sc = deck.next()
    obs, info = env.reset(scenario=cur_sc)
    masks = info["action_mask"]
    cur_family = str(info.get("family", cur_sc.family.value))
    ep_start_ticks = 0

    total_target_updates = start_update + cfg.ppo.total_updates
    for upd in range(start_update + 1, total_target_updates + 1):
        # Update learning rate, entropy coef, and teacher aux coef schedules
        frac = (upd - 1) / max(1, total_target_updates - 1)
        if cfg.ppo.lr_schedule == "linear":
            scale = float(max(0.1, 1.0 - 0.9 * frac))
            for pg in optimizer.param_groups:
                base = float(pg.get("base_lr", cfg.ppo.learning_rate))
                pg["lr"] = base * scale

        if cfg.ppo.entropy_decay_to is not None:
            ent_coef_active = float(
                cfg.ppo.entropy_coef + frac * (cfg.ppo.entropy_decay_to - cfg.ppo.entropy_coef)
            )
        else:
            ent_coef_active = float(cfg.ppo.entropy_coef)

        if teacher is not None and cfg.ppo.teacher_aux_coef > 0.0:
            t_frac = min(1.0, (upd - 1) / max(1, cfg.ppo.teacher_decay_updates))
            t_coef_active = float(cfg.ppo.teacher_aux_coef * (1.0 - t_frac))
        else:
            t_coef_active = 0.0

        buffer.clear()
        model.eval()
        step_fam_counts: Counter[str] = Counter()
        rew_comp_lists: dict[str, list[float]] = {}
        cat_eps_in_upd = 0
        invalid_in_upd = 0
        fallback_in_upd = 0
        active_heads = (
            [h for h in ACTION_DIMS if h != "task"]
            if cfg.ppo.exclude_task_head_from_loss
            else list(ACTION_DIMS)
        )

        for _ in range(cfg.ppo.rollout_steps):
            obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
            mask_t = {h: torch.from_numpy(masks[h]).unsqueeze(0).to(device) for h in ACTION_DIMS}
            with torch.no_grad():
                act_t, lp_t, val_t = model.act(obs_t, mask_t, deterministic=False)
                if cfg.ppo.exclude_task_head_from_loss:
                    lp_t, _, _ = model.evaluate_actions(obs_t, mask_t, act_t, active_heads=active_heads)
            action = {h: int(act_t[h][0].item()) for h in ACTION_DIMS}
            next_obs, reward, term, trunc, next_info = env.step(action)
            for ck, cv in env._last_reward_components.items():
                rew_comp_lists.setdefault(ck, []).append(float(cv))
            ep_start_ticks += 1
            step_fam_counts[cur_family] += 1
            if not next_info.get("action_valid", True):
                invalid_in_upd += 1
            if next_info.get("fallback_used", False):
                fallback_in_upd += 1

            bootstrap = 0.0
            if trunc and not term:
                with torch.no_grad():
                    bootstrap = float(
                        model.value(torch.from_numpy(next_obs).unsqueeze(0).to(device)).item()
                    )

            buffer.add(
                obs=obs,
                action=action,
                mask=masks,
                reward=reward,
                value=float(val_t[0].item()),
                log_prob=float(lp_t[0].item()),
                terminated=term,
                truncated=trunc,
                next_value_bootstrap=bootstrap,
                family=cur_family,
            )

            if term or trunc:
                em = env.episode_metrics()
                em["decision_steps"] = ep_start_ticks
                em["family"] = cur_family
                if float(em.get("asset_survival", 1.0)) < 0.9999:
                    cat_eps_in_upd += 1
                buffer.episode_metrics.append(em)
                family_episode_counts[cur_family] += 1
                episode_count += 1
                ep_start_ticks = 0
                cur_sc = deck.next()
                next_obs, next_info = env.reset(scenario=cur_sc)
                cur_family = str(next_info.get("family", cur_sc.family.value))
            obs = next_obs
            masks = next_info["action_mask"]

        with torch.no_grad():
            last_val = float(model.value(torch.from_numpy(obs).unsqueeze(0).to(device)).item())

        stats = ppo_update(
            model,
            optimizer,
            buffer,
            last_value=last_val,
            config=cfg.ppo,
            device=device,
            teacher=teacher,
            teacher_coef=t_coef_active,
            entropy_coef=ent_coef_active,
            family_stats=family_stats,
        )
        ep_rews = [float(m["episode_reward"]) for m in buffer.episode_metrics]
        ep_durs = [int(m.get("decision_steps", 0)) for m in buffer.episode_metrics]
        row: dict[str, Any] = {
            "update": upd,
            "episodes_total": episode_count,
            "mean_episode_reward": round(float(np.mean(ep_rews)), 4) if ep_rews else None,
            "mean_episode_steps": round(float(np.mean(ep_durs)), 2) if ep_durs else None,
            "invalid_actions": invalid_in_upd,
            "fallbacks": fallback_in_upd,
            "catastrophic_episodes": cat_eps_in_upd,
            "reward_component_means": {
                k: round(float(np.mean(v)), 4) for k, v in sorted(rew_comp_lists.items())
            },
            "family_step_counts": dict(sorted(step_fam_counts.items())),
            **stats,
        }

        val_metrics: dict[str, Any] | None = None
        if val_scenarios and (upd % cfg.ppo.eval_every_updates == 0 or upd == total_target_updates):
            val_metrics = _evaluate_on_validation(model, encoder, val_scenarios, cfg, device)
            val_metrics["update"] = upd
            val_history.append(val_metrics)
            row["val_metrics"] = val_metrics
            if float(val_metrics["mean_val_reward"]) > best_val_reward:
                best_val_reward = float(val_metrics["mean_val_reward"])
                best_update = upd
                no_improve_evals = 0
                save_adaptive_checkpoint(
                    best_ckpt_dir,
                    model=model,
                    optimizer=optimizer,
                    state_encoder=encoder,
                    model_id=f"{resolved_id}_best",
                    ppo_config=cfg.ppo.model_dump(mode="json"),
                    reward_config=cfg.reward.model_dump(mode="json"),
                    training_seed=cfg.ppo.seed,
                    dataset_hash=ds_hash,
                    episode_count=episode_count,
                    update_count=upd,
                    train_metrics=row,
                    val_metrics=val_metrics,
                    teacher_init_report=teacher_init_report,
                )
            else:
                no_improve_evals += 1

        history.append(row)

        if upd % cfg.ppo.checkpoint_every_updates == 0 or upd == total_target_updates:
            save_adaptive_checkpoint(
                ckpt_dir,
                model=model,
                optimizer=optimizer,
                state_encoder=encoder,
                model_id=resolved_id,
                ppo_config=cfg.ppo.model_dump(mode="json"),
                reward_config=cfg.reward.model_dump(mode="json"),
                training_seed=cfg.ppo.seed,
                dataset_hash=ds_hash,
                episode_count=episode_count,
                update_count=upd,
                train_metrics=row,
                val_metrics=val_metrics,
                teacher_init_report=teacher_init_report,
            )

        if (
            cfg.ppo.early_stop_patience is not None
            and val_scenarios
            and no_improve_evals >= cfg.ppo.early_stop_patience
        ):
            break

    duration_s = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "model_id": resolved_id,
        "checkpoint_dir": str(ckpt_dir),
        "best_checkpoint_dir": str(best_ckpt_dir) if best_update > 0 else None,
        "best_update": best_update if best_update > 0 else None,
        "best_val_reward": round(best_val_reward, 4) if best_update > 0 else None,
        "device_used": str(device),
        "training_mode": cfg.ppo.training_mode,
        "actor_arch": cfg.ppo.actor_arch,
        "advantage_norm_mode": cfg.ppo.advantage_norm_mode,
        "dataset_hash": ds_hash,
        "updates_completed": history[-1]["update"] if history else start_update,
        "episodes_total": episode_count,
        "duration_s": duration_s,
        "family_episode_counts": dict(sorted(family_episode_counts.items())),
        "teacher_init_summary": (
            {
                "teacher_model_id": teacher_init_report["teacher_model_id"],
                "teacher_weights_sha256": teacher_init_report["teacher_weights_sha256"],
                "max_abs_logit_diff": teacher_init_report["max_abs_logit_diff"],
                "prediction_agreement": teacher_init_report["prediction_agreement"],
            }
            if teacher_init_report
            else None
        ),
        "final_update_stats": history[-1] if history else {},
        "val_history": val_history,
        "history": history,
    }
    write_json_atomic(run_dir / "train_report.json", report)

    reg = AdaptiveRegistry(cfg.registry_db_path)
    try:
        reg.register(
            resolved_id,
            str(ckpt_dir),
            ds_hash,
            report["updates_completed"],
            report["final_update_stats"],
        )
    finally:
        reg.close()
    return report
