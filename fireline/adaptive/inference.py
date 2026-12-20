"""Production-style inference adapter wrapping a PPO checkpoint with safe fallback."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..agents import plan_for_policy
from ..forge.observation_builder import ForgeObservation
from ..forge.policy_runner import PolicyDecision
from ..forge.scenario import ForgeScenario
from ..models import Scenario, State
from .action_encoder import ACTION_DIMS, build_model_plan_from_action
from .action_mask import compute_action_mask, is_action_valid
from .checkpoint import load_adaptive_checkpoint


class AdaptiveInferenceAdapter:
    """Loaded-once PPO inference adapter producing validated FIRELINE ActionPlans."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        device: str = "auto",
        deterministic: bool = True,
        policy_name: str = "adaptive_ppo",
    ) -> None:
        self.model, self.state_encoder, self.metadata, _ = load_adaptive_checkpoint(
            checkpoint_dir, device=device
        )
        self.device = next(self.model.parameters()).device
        self.deterministic = deterministic
        self.policy_name = policy_name
        self.policy_version = str(self.metadata["model_id"])
        self.fallback_count = 0
        self.decision_count = 0
        self.latencies_ms: list[float] = []

    def decide(
        self,
        obs: ForgeObservation,
        ro_state: State,
        kernel_scenario: Scenario,
        forge_scenario: ForgeScenario,
        risk_map: np.ndarray,
    ) -> PolicyDecision:
        self.decision_count += 1
        t0 = time.perf_counter()
        try:
            vec = self.state_encoder.encode(obs)
            masks_np = compute_action_mask(obs)
            obs_t = torch.from_numpy(vec).unsqueeze(0).to(self.device)
            mask_t = {h: torch.from_numpy(masks_np[h]).unsqueeze(0).to(self.device) for h in ACTION_DIMS}
            with torch.no_grad():
                act_t, _, _ = self.model.act(obs_t, mask_t, deterministic=self.deterministic)
            action = {h: int(act_t[h][0].item()) for h in ACTION_DIMS}
            ok, errs = is_action_valid(action, masks_np)
            if not ok:
                raise ValueError(f"Invalid masked action: {errs}")
            directive, c_plan, m_plan = build_model_plan_from_action(
                action, obs, ro_state, kernel_scenario, risk_map, forge_scenario.mission.asset_ids
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.latencies_ms.append(dt_ms)
            return PolicyDecision(
                policy_name=self.policy_name,
                policy_version=self.policy_version,
                directive=directive,
                contract_plan=c_plan,
                model_plan=m_plan,
                latency_ms=round(dt_ms, 4),
                rationale=directive.rationale,
                metadata={"model_id": self.policy_version, "fallback_used": False, "action": action},
            )
        except Exception as exc:
            self.fallback_count += 1
            reason = f"{type(exc).__name__}: {exc}"
            m_plan = plan_for_policy(ro_state.snapshot(), "risk_aware", kernel_scenario)
            return PolicyDecision(
                policy_name=self.policy_name,
                policy_version=self.policy_version,
                directive=None,
                contract_plan=None,
                model_plan=m_plan,
                latency_ms=0.0,
                rationale=f"Adaptive fallback to risk_aware: {reason}",
                metadata={"fallback_used": True, "fallback_reason": reason},
            )
