"""Dense step + terminal RL reward model with explicit decomposition & sanity checker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import AdaptiveRewardConfig


@dataclass(frozen=True)
class StepRewardResult:
    reward: float
    raw_reward: float
    clipped: bool
    components: dict[str, float]
    hard_violation: bool
    hard_reasons: list[str] = field(default_factory=list)


def compute_step_reward(
    *,
    burned_delta_ha: float,
    asset_loss_delta_priority: float,
    exposure_delta: float,
    containment_delta: float,
    suppressed_cells: int,
    breach_delta: int,
    water_delta: float,
    drops_delta: int,
    invalid_action: bool,
    crew_hazard_intensity: float,
    terminated: bool,
    extinguished: bool,
    catastrophe: bool,
    all_assets_saved: bool,
    config: AdaptiveRewardConfig | None = None,
) -> StepRewardResult:
    """Compute bounded step reward preserving raw components & hard violations."""
    cfg = config or AdaptiveRewardConfig()
    comps: dict[str, float] = {
        "burned_delta": cfg.burned_delta_penalty_per_ha * max(0.0, burned_delta_ha),
        "asset_loss_delta": cfg.asset_loss_delta_penalty_per_priority * max(0.0, asset_loss_delta_priority),
        "exposure_reduction": cfg.exposure_reduction_bonus * (-exposure_delta),
        "containment_progress": cfg.containment_progress_bonus * containment_delta,
        "effective_suppression": cfg.effective_suppression_bonus_per_cell * float(max(0, suppressed_cells)),
        "firebreak_breach": cfg.firebreak_breach_penalty * float(max(0, breach_delta)),
        "water_cost": cfg.water_penalty_per_unit * max(0.0, water_delta),
        "drop_cost": cfg.drop_penalty * float(max(0, drops_delta)),
        "invalid_action": cfg.invalid_action_penalty if invalid_action else 0.0,
        "crew_hazard": cfg.crew_hazard_penalty if crew_hazard_intensity > cfg.crew_hazard_threshold else 0.0,
    }
    if terminated:
        if extinguished:
            comps["terminal_extinguished"] = cfg.terminal_extinguished_bonus
        if all_assets_saved and not catastrophe:
            comps["terminal_assets_saved"] = cfg.terminal_all_assets_saved_bonus
        if catastrophe:
            comps["terminal_catastrophe"] = cfg.terminal_catastrophe_penalty

    hard_reasons: list[str] = []
    if invalid_action:
        hard_reasons.append("invalid_action_rejected")
    if crew_hazard_intensity > cfg.crew_hazard_threshold:
        hard_reasons.append(f"crew_hazard={crew_hazard_intensity:.2f}>{cfg.crew_hazard_threshold:.2f}")

    raw_total = float(sum(comps.values()))
    clipped_total = float(np.clip(raw_total, -cfg.step_reward_clip, cfg.step_reward_clip))
    return StepRewardResult(
        reward=round(clipped_total, 5),
        raw_reward=round(raw_total, 5),
        clipped=abs(raw_total - clipped_total) > 1e-6,
        components={k: round(v, 5) for k, v in comps.items()},
        hard_violation=len(hard_reasons) > 0,
        hard_reasons=hard_reasons,
    )


def run_reward_sanity_check(
    *,
    scenario_count: int = 12,
    base_seed: int = 4000,
    steps: int = 24,
    reward_config: AdaptiveRewardConfig | None = None,
) -> dict[str, Any]:
    """Verify reward ranking aligns with mission objectives across 5 policies."""
    from ..forge.scenario_generator import generate_scenario_batch
    from .action_encoder import ACTION_DIMS
    from .config import AdaptiveEnvConfig
    from .environment import FirelineRLEnv

    scenarios = generate_scenario_batch(count=scenario_count, base_seed=base_seed, steps=steps)
    r_cfg = reward_config or AdaptiveRewardConfig()
    env_cfg = AdaptiveEnvConfig(planning_interval=2, max_ticks=steps)

    policies = ["freeburn", "greedy", "risk_aware", "deterministic_fallback", "random_valid"]
    results: dict[str, dict[str, Any]] = {}

    for pol in policies:
        returns: list[float] = []
        burned_list: list[float] = []
        surv_list: list[float] = []
        invalid_list: list[int] = []
        rng = np.random.default_rng(base_seed + hash(pol) % 997)

        for sc in scenarios:
            env = FirelineRLEnv(env_config=env_cfg, reward_config=r_cfg)
            env.reset(seed=sc.seed, scenario=sc)
            ep_ret = 0.0
            done = False
            while not done:
                if pol == "random_valid":
                    masks = env.get_action_mask()
                    act = {
                        h: int(rng.choice(np.flatnonzero(masks[h])))
                        for h in ACTION_DIMS
                    }
                    _, rew, term, trunc, info = env.step(act)
                else:
                    # Execute baseline kernel/fallback policy directly through the same env reward accounting
                    policy_key = "adaption_guided" if pol == "deterministic_fallback" else pol
                    _, rew, term, trunc, info = env.step_with_policy(policy_key)
                ep_ret += rew
                done = term or trunc
            em = env.episode_metrics()
            returns.append(ep_ret)
            burned_list.append(float(em["burned_area_ha"]))
            surv_list.append(float(em["asset_survival"]))
            invalid_list.append(int(em["invalid_actions"]))

        results[pol] = {
            "n_scenarios": scenario_count,
            "mean_return": round(float(np.mean(returns)), 4),
            "median_return": round(float(np.median(returns)), 4),
            "mean_burned_ha": round(float(np.mean(burned_list)), 2),
            "mean_asset_survival": round(float(np.mean(surv_list)), 4),
            "total_invalid_actions": int(sum(invalid_list)),
        }

    ranking = sorted(results.keys(), key=lambda p: results[p]["mean_return"], reverse=True)
    champion_beats_freeburn = results["risk_aware"]["mean_return"] >= results["freeburn"]["mean_return"]
    champion_beats_random = results["risk_aware"]["mean_return"] >= results["random_valid"]["mean_return"]
    return {
        "scenario_count": scenario_count,
        "reward_config_version": r_cfg.config_version,
        "ranking_by_mean_return": ranking,
        "sanity_checks": {
            "risk_aware_beats_or_ties_freeburn": champion_beats_freeburn,
            "risk_aware_beats_or_ties_random_valid": champion_beats_random,
        },
        "policies": results,
    }
