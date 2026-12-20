"""Policy adapter bridging FoundryInferenceEngine into existing FIRELINE contracts."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..agents import plan_for_policy
from ..application.adapters import contract_plan_to_model_plan
from ..contracts import ObjectiveWeights, StrategyMode, TacticalDirective
from ..forge.observation_builder import ForgeObservation
from ..forge.policy_runner import PolicyDecision
from ..forge.scenario import ForgeScenario
from ..intelligence import build_action_plan
from ..models import Scenario, State
from .inference import FoundryInferenceEngine

_STRATEGY_WEIGHTS = {
    StrategyMode.ASSET_PROTECTION: ObjectiveWeights(
        asset_protection=0.65, area_containment=0.25, resource_conservation=0.10
    ),
    StrategyMode.HEAD_FIRE: ObjectiveWeights(
        asset_protection=0.25, area_containment=0.65, resource_conservation=0.10
    ),
    StrategyMode.FLANK_CONTAINMENT: ObjectiveWeights(
        asset_protection=0.40, area_containment=0.45, resource_conservation=0.15
    ),
    StrategyMode.RESOURCE_CONSERVATION: ObjectiveWeights(
        asset_protection=0.40, area_containment=0.25, resource_conservation=0.35
    ),
}


class FoundryPolicyAdapter:
    """Executes learned model predictions through existing optimizer + kernel validator.

    On any inference or decoding error, automatically falls back to the champion
    deterministic `risk_aware` policy and records the fallback reason.
    """

    def __init__(self, engine: FoundryInferenceEngine, *, policy_name: str = "foundry_learned") -> None:
        self.engine = engine
        self.policy_name = policy_name
        self.policy_version = engine.model_version
        self.fallback_count = 0
        self.decision_count = 0
        self.prediction_log: list[dict[str, Any]] = []

    def decide(
        self,
        obs: ForgeObservation,
        ro_state: State,
        kernel_scenario: Scenario,
        forge_scenario: ForgeScenario,
        risk_map: np.ndarray,
    ) -> PolicyDecision:
        self.decision_count += 1
        ctx = obs.context
        try:
            pred = self.engine.predict(obs)
            strategy = StrategyMode(pred.strategy)

            # Map predicted asset slot safely against actual scenario asset IDs
            priority_assets: list[str] = []
            if pred.priority_asset_slot.startswith("asset_"):
                idx = int(pred.priority_asset_slot.split("_")[1])
                if 0 <= idx < len(forge_scenario.mission.asset_ids):
                    priority_assets.append(forge_scenario.mission.asset_ids[idx])

            directive = TacticalDirective(
                based_on_state_version=ctx.state_version,
                based_on_tick=ctx.tick,
                strategy=strategy,
                weights=_STRATEGY_WEIGHTS[strategy],
                priority_sectors=[pred.primary_sector],
                priority_assets=priority_assets,
                planning_horizon_ticks=2,
                rationale=(
                    f"Learned MLP ({pred.model_id}): strategy={pred.strategy} "
                    f"sector={pred.primary_sector} task={pred.primary_task}"
                ),
                source="adaption_local",
                confidence=float(pred.confidences.get("primary_sector", 0.5)),
            )

            c_plan = build_action_plan(
                ro_state,
                kernel_scenario,
                ro_state.units,
                directive,
                risk_map,
                state_version=ctx.state_version,
                external_tick=ctx.tick,
                asset_ids=forge_scenario.mission.asset_ids,
                objectives=forge_scenario.mission.objectives,
            )
            m_plan = contract_plan_to_model_plan(c_plan)
            self.prediction_log.append(
                {
                    "tick": ctx.tick,
                    "model_id": pred.model_id,
                    "strategy": pred.strategy,
                    "primary_sector": pred.primary_sector,
                    "primary_task": pred.primary_task,
                    "latency_ms": pred.latency_ms,
                    "fallback_used": False,
                }
            )
            return PolicyDecision(
                policy_name=self.policy_name,
                policy_version=self.policy_version,
                directive=directive,
                contract_plan=c_plan,
                model_plan=m_plan,
                latency_ms=pred.latency_ms,
                rationale=directive.rationale,
                metadata={
                    "model_id": pred.model_id,
                    "primary_sector": pred.primary_sector,
                    "primary_task": pred.primary_task,
                    "fallback_used": False,
                },
            )
        except Exception as exc:
            self.fallback_count += 1
            reason = f"{type(exc).__name__}: {exc}"
            m_plan = plan_for_policy(ro_state.snapshot(), "risk_aware", kernel_scenario)
            self.prediction_log.append(
                {
                    "tick": ctx.tick,
                    "model_id": self.engine.model_id,
                    "fallback_used": True,
                    "fallback_reason": reason,
                }
            )
            return PolicyDecision(
                policy_name=self.policy_name,
                policy_version=self.policy_version,
                directive=None,
                contract_plan=None,
                model_plan=m_plan,
                latency_ms=0.0,
                rationale=f"Fallback to deterministic risk_aware: {reason}",
                metadata={"fallback_used": True, "fallback_reason": reason},
            )

    @property
    def fallback_rate(self) -> float:
        return self.fallback_count / max(1, self.decision_count)
