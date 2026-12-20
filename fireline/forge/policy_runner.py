"""Unified policy runner reusing existing kernel, AI reasoner, and optimizer."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..adaption import AdaptionClient, AdaptionConfig, TacticalReasoner, TraceLogger
from ..agents import plan_for_policy
from ..application.adapters import contract_plan_to_model_plan
from ..contracts import (
    ActionPlan as ContractActionPlan,
    ObjectiveWeights,
    StrategyMode,
    TacticalContext,
    TacticalDirective,
)
from ..intelligence import build_action_plan
from ..models import ActionPlan as ModelActionPlan, Scenario, State
from .errors import PolicyError
from .observation_builder import ForgeObservation
from .scenario import ForgeScenario

POLICY_VERSIONS: dict[str, str] = {
    "freeburn": "kernel_freeburn_v1",
    "greedy": "kernel_greedy_v2",
    "risk_aware": "kernel_risk_aware_v2",
    "deterministic_optimized": "kishanth_flank_v1",
    "adaption_guided": "kishanth_adaption_offline_v1",
}

ExternalPolicyFn = Callable[[TacticalContext], tuple[TacticalDirective | None, ContractActionPlan | None]]


@dataclass
class PolicyDecision:
    policy_name: str
    policy_version: str
    directive: TacticalDirective | None
    contract_plan: ContractActionPlan | None
    model_plan: ModelActionPlan
    latency_ms: float
    rationale: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class ForgePolicyRunner:
    """Executes built-in or external policies cleanly without mutating kernel state."""

    def __init__(
        self,
        policy_name: str,
        *,
        external_fn: ExternalPolicyFn | None = None,
        policy_version: str | None = None,
    ) -> None:
        if policy_name not in POLICY_VERSIONS and external_fn is None:
            raise PolicyError(
                f"Unknown policy '{policy_name}'. Supported: {sorted(POLICY_VERSIONS)}"
            )
        self.policy_name = policy_name
        self.policy_version = policy_version or POLICY_VERSIONS.get(policy_name, "external_v0.1")
        self.external_fn = external_fn
        self._trace = TraceLogger()
        self._reasoner: TacticalReasoner | None = None

        if policy_name == "deterministic_optimized":
            self._reasoner = TacticalReasoner(
                client=AdaptionClient(AdaptionConfig(offline_mode=True)),
                trace_logger=self._trace,
                fixed_strategy=StrategyMode.FLANK_CONTAINMENT,
            )
        elif policy_name == "adaption_guided":
            # Forge v0.1 strictly avoids hosted API calls in simulation rollouts
            self._reasoner = TacticalReasoner(
                client=AdaptionClient(AdaptionConfig(offline_mode=True)),
                trace_logger=self._trace,
            )

    def decide(
        self,
        obs: ForgeObservation,
        ro_state: State,
        kernel_scenario: Scenario,
        forge_scenario: ForgeScenario,
        risk_map: np.ndarray,
    ) -> PolicyDecision:
        t0 = time.perf_counter()
        ctx = obs.context

        # 1. External / learned policy adapter
        if self.external_fn is not None:
            directive, c_plan = self.external_fn(ctx)
            if c_plan is not None:
                m_plan = contract_plan_to_model_plan(c_plan)
            elif directive is not None:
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
            else:
                m_plan = plan_for_policy(ro_state.snapshot(), "risk_aware", kernel_scenario)
            dt = (time.perf_counter() - t0) * 1000.0
            return PolicyDecision(
                policy_name=self.policy_name,
                policy_version=self.policy_version,
                directive=directive,
                contract_plan=c_plan,
                model_plan=m_plan,
                latency_ms=round(dt, 4),
                rationale=directive.rationale if directive else "external_policy_plan",
                metadata={"external": True},
            )

        # 2. TacticalReasoner + Optimizer policies (offline deterministic)
        if self._reasoner is not None:
            directive = self._reasoner.decide(ctx)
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
            dt = (time.perf_counter() - t0) * 1000.0
            return PolicyDecision(
                policy_name=self.policy_name,
                policy_version=self.policy_version,
                directive=directive,
                contract_plan=c_plan,
                model_plan=m_plan,
                latency_ms=round(dt, 4),
                rationale=directive.rationale,
                metadata={"source": directive.source, "strategy": directive.strategy.value},
            )

        # 3. Kernel-native baseline policies (freeburn / greedy / risk_aware)
        snap = ro_state.snapshot()
        m_plan = plan_for_policy(snap, self.policy_name, kernel_scenario)
        strategy_map = {
            "freeburn": StrategyMode.RESOURCE_CONSERVATION,
            "greedy": StrategyMode.HEAD_FIRE,
            "risk_aware": StrategyMode.FLANK_CONTAINMENT,
        }
        weights_map = {
            "freeburn": ObjectiveWeights(asset_protection=0.2, area_containment=0.2, resource_conservation=0.6),
            "greedy": ObjectiveWeights(asset_protection=0.2, area_containment=0.7, resource_conservation=0.1),
            "risk_aware": ObjectiveWeights(asset_protection=0.45, area_containment=0.40, resource_conservation=0.15),
        }
        rationale_map = {
            "freeburn": "Baseline no-intervention policy (observe unconstrained fire progression).",
            "greedy": "Kernel greedy baseline assigning units to highest-intensity/nearest active fire.",
            "risk_aware": "Kernel risk-aware baseline balancing front risk, asset proximity, and firebreaks.",
        }
        directive = TacticalDirective(
            based_on_state_version=ctx.state_version,
            based_on_tick=ctx.tick,
            strategy=strategy_map[self.policy_name],
            weights=weights_map[self.policy_name],
            planning_horizon_ticks=1,
            rationale=rationale_map[self.policy_name],
            source="deterministic_fallback",
            confidence=0.65 if self.policy_name == "risk_aware" else 0.5,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        return PolicyDecision(
            policy_name=self.policy_name,
            policy_version=self.policy_version,
            directive=directive,
            contract_plan=None,
            model_plan=m_plan,
            latency_ms=round(dt, 4),
            rationale=directive.rationale,
            metadata={"kernel_native": True, "assignment_count": len(m_plan.assignments)},
        )
