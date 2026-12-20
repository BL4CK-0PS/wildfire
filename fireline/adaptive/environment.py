"""Gymnasium-semantic RL environment wrapping the authoritative SimulationKernel.

Note: `gymnasium` is not installed in this venv, so FirelineRLEnv exposes an
identical clean API: `reset(seed=..., scenario=...) -> (obs, info)` and
`step(action) -> (obs, reward, terminated, truncated, info)` with explicit
separation between true termination and time-limit truncation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..agents import plan_for_policy
from ..forge.observation_builder import ForgeObservation, build_forge_observation
from ..forge.policy_runner import ForgePolicyRunner
from ..forge.rollout import _apply_terrain_modifiers, _units_from_scenario
from ..forge.scenario import ForgeScenario
from ..forge.scenario_generator import generate_scenario
from ..forge.scenario_validator import validate_scenario
from ..kernel import SimulationKernel
from ..models import BurnState, wind_components
from .action_encoder import build_model_plan_from_action
from .action_mask import compute_action_mask, is_action_valid
from .config import AdaptiveEnvConfig, AdaptiveRewardConfig
from .reward import compute_step_reward
from .state_encoder import StateEncoder


class FirelineRLEnv:
    """Authoritative RL environment wrapping SimulationKernel (zero duplicate physics)."""

    def __init__(
        self,
        *,
        env_config: AdaptiveEnvConfig | None = None,
        reward_config: AdaptiveRewardConfig | None = None,
        state_encoder: StateEncoder | None = None,
    ) -> None:
        self.env_config = env_config or AdaptiveEnvConfig()
        self.reward_config = reward_config or AdaptiveRewardConfig()
        self.state_encoder = state_encoder or StateEncoder()

        self.scenario: ForgeScenario | None = None
        self.kernel: SimulationKernel | None = None
        self._obs: ForgeObservation | None = None
        self._ro_state: Any = None
        self._risk_map: np.ndarray | None = None
        self._shift_map: dict[int, Any] = {}
        self._active_shifts = 0
        self._water_consumed = 0.0
        self._prev_burned = 0
        self._prev_mode: Any = None
        self._prev_note = ""
        self._prev_exposure = 0.0
        self._prev_containment = 1.0
        self._invalid_actions = 0
        self._safety_violations = 0
        self._total_drops = 0
        self._total_rejected = 0
        self._episode_reward = 0.0
        self._done = True
        self._last_reward_components: dict[str, float] = {}
        self._last_action_mask: dict[str, np.ndarray] | None = None
        self._last_rl_action: dict[str, int] | None = None

    def reset(
        self,
        *,
        seed: int | None = None,
        scenario: ForgeScenario | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        use_seed = self.env_config.seed if seed is None else int(seed)
        if scenario is None:
            sc = generate_scenario(seed=use_seed, steps=self.env_config.max_ticks)
        else:
            sc = scenario
        validate_scenario(sc, raise_on_error=True)

        self.scenario = sc
        k_sc = sc.to_kernel_scenario()
        units = _units_from_scenario(sc)
        self.kernel = SimulationKernel(k_sc, units=units)
        _apply_terrain_modifiers(self.kernel, sc)

        self._shift_map = {ws.at_tick: ws for ws in sc.wind_shifts}
        self._active_shifts = 0
        self._water_consumed = 0.0
        self._prev_burned = int(self.kernel.state.burned.sum())
        self._prev_mode = None
        self._prev_note = ""
        self._invalid_actions = 0
        self._safety_violations = 0
        self._total_drops = 0
        self._total_rejected = 0
        self._episode_reward = 0.0
        self._done = False
        self._last_reward_components = {}
        self._last_rl_action = None

        self._refresh_observation()
        assert self._obs is not None
        self._prev_exposure = sum(a.threat_score * a.priority for a in self._obs.context.assets if not a.burned)
        self._prev_containment = 1.0
        vec = self.state_encoder.encode(self._obs)
        return vec, {
            "scenario_id": sc.scenario_id,
            "root_scenario_id": sc.root_scenario_id,
            "family": sc.family.value,
            "difficulty": sc.difficulty.value,
            "seed": sc.seed,
            "tick": self.kernel.tick,
            "action_mask": self.get_action_mask(),
        }

    def _refresh_observation(self) -> None:
        assert self.kernel is not None and self.scenario is not None
        obs, ro_state, risk_map = build_forge_observation(
            self.kernel,
            self.scenario,
            prev_burned_cells=self._prev_burned,
            previous_directive_mode=self._prev_mode,
            previous_outcome_note=self._prev_note,
            water_consumed=self._water_consumed,
            active_wind_shift_count=self._active_shifts,
        )
        self._obs = obs
        self._ro_state = ro_state
        self._risk_map = risk_map
        self._last_action_mask = compute_action_mask(obs)

    def get_action_mask(self) -> dict[str, np.ndarray]:
        if self._last_action_mask is None:
            raise RuntimeError("Environment must be reset() before calling get_action_mask().")
        return {k: v.copy() for k, v in self._last_action_mask.items()}

    def _lost_priority(self) -> float:
        assert self.kernel is not None and self.scenario is not None
        total = 0.0
        for idx, c in enumerate(self.scenario.mission.assets):
            if bool(self.kernel.state.burned[c.row, c.col]):
                aid = self.scenario.mission.asset_ids[idx]
                total += float(self.scenario.asset_priorities.get(aid, 1.0))
        return total

    def _apply_wind_shift_if_due(self) -> None:
        assert self.kernel is not None
        t = self.kernel.tick
        if t in self._shift_map:
            ws = self._shift_map[t]
            wu, wv = wind_components(ws.wind_speed, ws.wind_dir_deg)
            self.kernel.scenario.wind_speed = ws.wind_speed
            self.kernel.scenario.wind_dir_deg = ws.wind_dir_deg
            self.kernel.state.wind_u.fill(np.float32(wu))
            self.kernel.state.wind_v.fill(np.float32(wv))
            self._active_shifts += 1

    def _advance_and_score(
        self,
        model_plan: Any,
        *,
        invalid_action: bool,
        fallback_reason: str = "",
        sub_tick_policy: str = "risk_aware",
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.kernel is not None and self.scenario is not None
        burned_before = float(self.kernel.state.burned.sum())
        lost_before = self._lost_priority()
        breach_before = int(self.kernel.state.breach_count)
        drops_before = int(sum(u.drops for u in self.kernel.state.units))
        water_before = self._water_consumed
        max_crew_haz = 0.0
        suppressed_cells = 0

        horizon = min(self.env_config.max_ticks, self.scenario.mission.steps)
        step_rej = 0
        for sub_i in range(self.env_config.planning_interval):
            if self.kernel.tick >= horizon:
                break
            self._apply_wind_shift_if_due()
            if sub_i == 0:
                sr = self.kernel.step(action_plan=model_plan)
            elif sub_tick_policy == "hold_action" and self._last_rl_action is not None:
                # Re-decode the SAME RL action against the committed sub-tick state (pure RL credit assignment!)
                self._refresh_observation()
                assert self._obs is not None and self._ro_state is not None and self._risk_map is not None
                masks_sub = compute_action_mask(self._obs)
                ok_sub, _ = is_action_valid(self._last_rl_action, masks_sub)
                if ok_sub:
                    _, _, sub_plan = build_model_plan_from_action(
                        self._last_rl_action, self._obs, self._ro_state,
                        self.kernel.scenario, self._risk_map, self.scenario.mission.asset_ids,
                    )
                    sr = self.kernel.step(action_plan=sub_plan)
                else:
                    sr = self.kernel.step(policy="risk_aware")
            else:
                sr = self.kernel.step(policy=sub_tick_policy)
            step_rej += len(sr.validation.rejected)
            for o in sr.outcomes:
                if o.executed:
                    self._water_consumed += float(o.resource_spent)
                    suppressed_cells += int(o.cells_affected)
            for u in self.kernel.state.units:
                if u.kind == "crew":
                    max_crew_haz = max(max_crew_haz, float(self.kernel.state.intensity[u.row, u.col]))
            if self.env_config.terminate_on_extinguished and sr.metrics.active_cells == 0:
                break

        self._total_rejected += step_rej
        burned_after = float(self.kernel.state.burned.sum())
        lost_after = self._lost_priority()
        breach_after = int(self.kernel.state.breach_count)
        drops_after = int(sum(u.drops for u in self.kernel.state.units))
        self._total_drops = drops_after
        active_after = int((self.kernel.state.burn_state == BurnState.BURNING).sum())
        ext_after = int((self.kernel.state.burn_state == BurnState.EXTINGUISHED).sum())
        aff = int(burned_after) + active_after + ext_after
        contain_after = 1.0 - (active_after / aff) if aff > 0 else 1.0

        self._prev_burned = int(burned_after)
        self._prev_note = f"t={self.kernel.tick} burned={burned_after:.0f}ha rej={step_rej}"
        self._refresh_observation()
        assert self._obs is not None

        exp_after = sum(a.threat_score * a.priority for a in self._obs.context.assets if not a.burned)
        extinguished = active_after == 0 and self.env_config.terminate_on_extinguished
        catastrophe = (burned_after / 4096.0) >= self.env_config.terminate_on_catastrophe_burned_ratio
        terminated = bool(extinguished or catastrophe)
        truncated = bool((not terminated) and (self.kernel.tick >= horizon))
        all_saved = all(not a.burned for a in self._obs.context.assets)

        sr_rew = compute_step_reward(
            burned_delta_ha=burned_after - burned_before,
            asset_loss_delta_priority=lost_after - lost_before,
            exposure_delta=exp_after - self._prev_exposure,
            containment_delta=contain_after - self._prev_containment,
            suppressed_cells=suppressed_cells,
            breach_delta=breach_after - breach_before,
            water_delta=self._water_consumed - water_before,
            drops_delta=drops_after - drops_before,
            invalid_action=invalid_action,
            crew_hazard_intensity=max_crew_haz,
            terminated=terminated,
            extinguished=extinguished,
            catastrophe=catastrophe,
            all_assets_saved=all_saved,
            config=self.reward_config,
        )
        if sr_rew.hard_violation:
            self._safety_violations += 1
        self._prev_exposure = exp_after
        self._prev_containment = contain_after
        self._episode_reward += sr_rew.reward
        self._last_reward_components = sr_rew.components
        self._done = terminated or truncated

        next_vec = self.state_encoder.encode(self._obs)
        info = {
            "tick": self.kernel.tick,
            "state_version": self.kernel.state_version,
            "terminated": terminated,
            "truncated": truncated,
            "extinguished": extinguished,
            "catastrophe": catastrophe,
            "invalid_action": invalid_action,
            "fallback_reason": fallback_reason,
            "rejected_in_step": step_rej,
            "reward_raw": sr_rew.raw_reward,
            "reward_clipped": sr_rew.clipped,
            "reward_components": sr_rew.components,
            "hard_violation": sr_rew.hard_violation,
            "action_mask": self.get_action_mask(),
            "burned_area_ha": burned_after,
            "active_cells": active_after,
        }
        return next_vec, sr_rew.reward, terminated, truncated, info

    def step(
        self, action: dict[str, int]
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._done or self.kernel is None or self._obs is None or self.scenario is None:
            raise RuntimeError("Call reset() before step() on a finished or uninitialized environment.")
        self._apply_wind_shift_if_due()
        masks = self.get_action_mask()
        valid, errs = is_action_valid(action, masks)
        fallback_reason = ""
        invalid_flag = False
        if not valid:
            invalid_flag = True
            self._invalid_actions += 1
            fallback_reason = f"invalid_rl_action:{','.join(errs)}"
            model_plan = plan_for_policy(self.kernel.snapshot(), "risk_aware", self.kernel.scenario)
        else:
            try:
                assert self._ro_state is not None and self._risk_map is not None
                directive, _, model_plan = build_model_plan_from_action(
                    action,
                    self._obs,
                    self._ro_state,
                    self.kernel.scenario,
                    self._risk_map,
                    self.scenario.mission.asset_ids,
                )
                self._prev_mode = directive.strategy
                self._last_rl_action = dict(action)
            except Exception as exc:
                invalid_flag = True
                self._invalid_actions += 1
                self._last_rl_action = None
                fallback_reason = f"decode_error:{type(exc).__name__}"
                model_plan = plan_for_policy(self.kernel.snapshot(), "risk_aware", self.kernel.scenario)

        return self._advance_and_score(
            model_plan,
            invalid_action=invalid_flag,
            fallback_reason=fallback_reason,
            sub_tick_policy="risk_aware" if invalid_flag else "hold_action",
        )

    def step_with_policy(
        self, policy_name: str
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute a named baseline policy step through the exact same env/reward loop."""
        if self._done or self.kernel is None or self._obs is None or self.scenario is None:
            raise RuntimeError("Call reset() before step_with_policy().")
        assert self._ro_state is not None and self._risk_map is not None
        runner = ForgePolicyRunner(policy_name)
        dec = runner.decide(self._obs, self._ro_state, self.kernel.scenario, self.scenario, self._risk_map)
        if dec.directive is not None:
            self._prev_mode = dec.directive.strategy
        sub_pol = policy_name if policy_name in ("freeburn", "greedy", "risk_aware") else "risk_aware"
        return self._advance_and_score(dec.model_plan, invalid_action=False, sub_tick_policy=sub_pol)

    def episode_metrics(self) -> dict[str, Any]:
        assert self.kernel is not None and self.scenario is not None
        st = self.kernel.state
        burned_ha = float(st.burned.sum())
        active = int((st.burn_state == BurnState.BURNING).sum())
        ext = int((st.burn_state == BurnState.EXTINGUISHED).sum())
        aff = int(burned_ha) + active + ext
        contain = 1.0 - (active / aff) if aff > 0 else 1.0
        saved = sum(1 for c in self.scenario.mission.assets if not bool(st.burned[c.row, c.col]))
        n_assets = len(self.scenario.mission.assets)
        return {
            "scenario_id": self.scenario.scenario_id,
            "root_scenario_id": self.scenario.root_scenario_id,
            "family": self.scenario.family.value,
            "difficulty": self.scenario.difficulty.value,
            "seed": self.scenario.seed,
            "ticks_executed": int(self.kernel.tick),
            "burned_area_ha": round(burned_ha, 2),
            "active_cells": active,
            "extinguished_cells": ext,
            "containment_ratio": round(contain, 4),
            "asset_survival": round(saved / max(1, n_assets), 4),
            "assets_saved": saved,
            "assets_total": n_assets,
            "firebreak_cells": int(st.firebreak.sum()),
            "breach_count": int(st.breach_count),
            "water_consumed": round(self._water_consumed, 2),
            "resource_drops": self._total_drops,
            "invalid_actions": self._invalid_actions,
            "rejected_actions": self._total_rejected,
            "safety_violations": self._safety_violations,
            "episode_reward": round(self._episode_reward, 4),
        }
