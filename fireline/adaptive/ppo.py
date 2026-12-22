"""Proximal Policy Optimization (PPO) update engine (PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from .action_encoder import ACTION_DIMS
from .config import PPOConfig
from .network import MaskedActorCritic
from .rollout_buffer import RolloutBuffer
from .teacher import teacher_kl_loss


@dataclass
class RunningFamilyStats:
    """Training-only per-family running advantage scale tracker.

    Uses Welford's online algorithm so extreme-variance families (e.g.
    `spotting_and_secondary_ignition`) do not drown out normal families
    while preserving negative safety/catastrophe signals within every family.
    """

    counts: dict[str, int] = field(default_factory=dict)
    means: dict[str, float] = field(default_factory=dict)
    m2s: dict[str, float] = field(default_factory=dict)

    def update(self, family: str, values: np.ndarray) -> None:
        for v in values:
            x = float(v)
            n = self.counts.get(family, 0) + 1
            mean = self.means.get(family, 0.0)
            m2 = self.m2s.get(family, 0.0)
            delta = x - mean
            mean += delta / n
            delta2 = x - mean
            m2 += delta * delta2
            self.counts[family] = n
            self.means[family] = mean
            self.m2s[family] = m2

    def scale_advantages(
        self,
        advantages: np.ndarray,
        families: list[str],
        *,
        min_count: int = 8,
    ) -> np.ndarray:
        """Scale each step's advantage softly by its family's running std (training-only)."""
        global_std = float(advantages.std())
        global_std = global_std if global_std > 1e-6 else 1.0
        global_mean = float(advantages.mean())

        # Update running stats strictly with current training rollout advantages
        grouped: dict[str, list[int]] = {}
        for i, fam in enumerate(families):
            grouped.setdefault(fam, []).append(i)
        for fam, idxs in grouped.items():
            self.update(fam, advantages[idxs])

        out = np.empty_like(advantages, dtype=np.float32)
        for i, fam in enumerate(families):
            n = self.counts.get(fam, 0)
            if n >= min_count:
                var = self.m2s[fam] / max(1, n - 1)
                fam_std = float(np.sqrt(max(var, 1e-6)))
                # Clamp relative scale so catastrophic outcomes always stay prominent
                denom = float(np.clip(fam_std, 0.25 * global_std, 4.0 * global_std))
                out[i] = np.float32((advantages[i] - global_mean) / max(denom, 1e-6))
            else:
                out[i] = np.float32((advantages[i] - global_mean) / global_std)

        # Final mild re-centering without destroying relative catastrophic sign
        out_std = float(out.std())
        if out_std > 1e-6:
            out = out / np.float32(max(1.0, out_std))
        return np.clip(out, -6.0, 6.0).astype(np.float32)


def ppo_update(
    model: MaskedActorCritic,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer,
    *,
    last_value: float,
    config: PPOConfig,
    device: torch.device,
    teacher: nn.Module | None = None,
    teacher_coef: float = 0.0,
    entropy_coef: float | None = None,
    family_stats: RunningFamilyStats | None = None,
) -> dict[str, Any]:
    """Perform multi-epoch clipped PPO optimization over collected rollout buffer."""
    advantages, returns = buffer.compute_gae(
        last_value=last_value, gamma=config.gamma, gae_lambda=config.gae_lambda
    )
    batch = buffer.to_numpy()
    adv_std = float(advantages.std())
    adv_mean = float(advantages.mean())

    if config.advantage_norm_mode == "family_scaled" and family_stats is not None:
        adv_norm = family_stats.scale_advantages(advantages, batch["families"])
    else:
        adv_norm = (advantages - adv_mean) / (adv_std if adv_std > 1e-8 else 1.0)

    active_heads = (
        [h for h in ACTION_DIMS if h != "task"]
        if config.exclude_task_head_from_loss
        else list(ACTION_DIMS)
    )
    use_ent_coef = float(config.entropy_coef if entropy_coef is None else entropy_coef)
    use_teacher = teacher is not None and teacher_coef > 0.0

    obs_t = torch.from_numpy(batch["obs"]).to(device)
    act_t = {h: torch.from_numpy(batch["actions"][h]).to(device) for h in ACTION_DIMS}
    mask_t = {h: torch.from_numpy(batch["masks"][h]).to(device) for h in ACTION_DIMS}
    old_lp_t = torch.from_numpy(batch["log_probs"]).to(device)
    adv_t = torch.from_numpy(adv_norm).to(device)
    ret_t = torch.from_numpy(returns).to(device)

    n = obs_t.shape[0]
    bs = min(config.batch_size, n)
    policy_losses: list[float] = []
    value_losses: list[float] = []
    teacher_losses: list[float] = []
    entropies: list[float] = []
    approx_kls: list[float] = []
    clip_fracs: list[float] = []
    grad_norms_actor: list[float] = []
    grad_norms_critic: list[float] = []

    actor_params = list(model.actor_net.parameters()) + list(model.actor_heads.parameters())
    critic_params = list(model.critic_net.parameters()) + list(model.value_head.parameters())
    value_criterion = nn.SmoothL1Loss(beta=10.0)

    ret_mean = float(returns.mean())
    ret_std = float(returns.std())
    ret_scale = ret_std if ret_std > 1e-6 else 1.0

    model.train()
    rng = np.random.default_rng(config.seed + n)
    early_stop_kl = False

    for _ in range(config.ppo_epochs):
        indices = rng.permutation(n)
        for start in range(0, n, bs):
            idx = indices[start : start + bs]
            idx_t = torch.from_numpy(idx).to(device)

            sub_obs = obs_t[idx_t]
            sub_act = {h: act_t[h][idx_t] for h in ACTION_DIMS}
            sub_mask = {h: mask_t[h][idx_t] for h in ACTION_DIMS}
            sub_old_lp = old_lp_t[idx_t]
            sub_adv = adv_t[idx_t]
            sub_ret = ret_t[idx_t]

            new_lp, ent, val = model.evaluate_actions(
                sub_obs, sub_mask, sub_act, active_heads=active_heads
            )
            log_ratio = new_lp - sub_old_lp
            ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))

            surr1 = ratio * sub_adv
            surr2 = torch.clamp(ratio, 1.0 - config.clip_range, 1.0 + config.clip_range) * sub_adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = value_criterion(val, sub_ret)
            entropy_mean = ent.mean()

            v_coef = (
                config.value_coef
                if config.value_loss_scale_mode == "unit"
                else (config.value_coef / max(1.0, ret_scale))
            )
            loss = (
                policy_loss
                + v_coef * value_loss
                - use_ent_coef * entropy_mean
            )
            t_loss_val = 0.0
            if use_teacher:
                t_loss = teacher_kl_loss(
                    model, teacher, sub_obs, sub_mask, heads=active_heads  # type: ignore[arg-type]
                )
                loss = loss + float(teacher_coef) * t_loss
                t_loss_val = float(t_loss.item())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            g_actor = float(nn.utils.clip_grad_norm_(actor_params, max_norm=config.max_grad_norm).item())
            g_critic = float(nn.utils.clip_grad_norm_(critic_params, max_norm=2.0).item())
            optimizer.step()

            with torch.no_grad():
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                clip_frac = float((torch.abs(ratio - 1.0) > config.clip_range).float().mean().item())

            policy_losses.append(float(policy_loss.item()))
            value_losses.append(float(value_loss.item()))
            teacher_losses.append(t_loss_val)
            entropies.append(float(entropy_mean.item()))
            approx_kls.append(approx_kl)
            clip_fracs.append(clip_frac)
            grad_norms_actor.append(g_actor)
            grad_norms_critic.append(g_critic)

            if config.target_kl is not None and approx_kl > 1.5 * config.target_kl:
                early_stop_kl = True
                break
        if early_stop_kl:
            break

    # Explained variance & prediction error diagnostics (overall + per-family)
    var_y = float(np.var(returns))
    vals_arr = batch["values"]
    explained_var = 0.0 if var_y < 1e-8 else float(1.0 - np.var(returns - vals_arr) / var_y)
    value_mae = float(np.mean(np.abs(returns - vals_arr)))
    fam_errs: dict[str, list[float]] = {}
    for err, fam in zip(np.abs(returns - vals_arr), batch["families"]):
        fam_errs.setdefault(fam, []).append(float(err))
    per_family_value_mae = {f: round(float(np.mean(v)), 3) for f, v in sorted(fam_errs.items())}

    # Per-head entropy diagnostic on full batch
    head_entropies: dict[str, float] = {}
    model.eval()
    with torch.no_grad():
        feat = model.actor_net(obs_t)
        for name, head in model.actor_heads.items():
            dist = model._masked_dist(head(feat), mask_t[name])
            head_entropies[name] = round(float(dist.entropy().mean().item()), 4)

    lr_active = float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else float(config.learning_rate)
    return {
        "policy_loss": round(float(np.mean(policy_losses)), 5),
        "value_loss": round(float(np.mean(value_losses)), 5),
        "teacher_loss": round(float(np.mean(teacher_losses)), 5),
        "teacher_coef_active": round(float(teacher_coef if use_teacher else 0.0), 5),
        "entropy_coef_active": round(use_ent_coef, 5),
        "lr_active": round(lr_active, 7),
        "entropy": round(float(np.mean(entropies)), 5),
        "head_entropies": head_entropies,
        "approx_kl": round(float(np.mean(approx_kls)), 5),
        "clip_fraction": round(float(np.mean(clip_fracs)), 4),
        "grad_norm_actor": round(float(np.mean(grad_norms_actor)), 4),
        "grad_norm_critic": round(float(np.mean(grad_norms_critic)), 4),
        "return_mean": round(ret_mean, 4),
        "return_std": round(ret_std, 4),
        "explained_variance": round(explained_var, 4),
        "value_mae": round(value_mae, 4),
        "per_family_value_mae": per_family_value_mae,
        "early_stop_kl": early_stop_kl,
        "active_heads_in_loss": active_heads,
        "cuda_mem_allocated_mb": round(torch.cuda.memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0,
        "cuda_mem_peak_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0,
        "advantage_mean": round(adv_mean, 4),
        "advantage_std": round(adv_std, 4),
        "advantage_norm_mode": config.advantage_norm_mode,
    }
