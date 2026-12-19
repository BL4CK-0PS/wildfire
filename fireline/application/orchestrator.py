"""Simulation orchestrator integrating contracts, AI reasoner, optimizer, and kernel.

Ownership boundary:
- Reuses Dharshan's `SimulationKernel` as the single authoritative simulation owner.
- Reuses Kishanth's `build_tactical_context`, `TacticalReasoner`, `heuristic_risk_map`,
  `build_action_plan`, `MissionBriefCompiler`, and `TraceLogger`.
- Never executes optimizer actions outside `SimulationKernel.step()` (no double execution).
- Never requires external network access or hosted AI keys for core simulation execution.
"""

from __future__ import annotations

import logging
from typing import Any

from ..adaption import (
    AdaptionClient,
    AdaptionConfig,
    MissionBriefCompiler,
    TacticalReasoner,
    TraceLogger,
)
from ..contracts import (
    MissionConfig,
    MissionDelta,
    StrategyMode,
)
from ..intelligence import (
    build_action_plan,
    build_tactical_context,
    heuristic_risk_map,
)
from ..kernel import SimulationKernel, StepResult, compute_metrics
from ..models import ActionPlan as ModelActionPlan, Scenario, State
from .adapters import contract_plan_to_model_plan, mission_config_to_scenario

logger = logging.getLogger(__name__)

SUPPORTED_POLICIES: frozenset[str] = frozenset(
    {"freeburn", "greedy", "risk_aware", "deterministic_optimized", "adaption_guided"}
)
AI_POLICIES: frozenset[str] = frozenset({"deterministic_optimized", "adaption_guided"})


def _snapshot_to_readonly_state(kernel: SimulationKernel) -> State:
    """Construct a read-only `models.State` view from `kernel.snapshot()`.

    Kishanth's observation, risk, and optimizer helpers expect a `models.State`
    interface. Passing read-only array copies guarantees they cannot mutate
    the kernel's authoritative state arrays.
    """
    snap = kernel.snapshot()
    return State(
        fuel=snap.fuel_load,
        moisture=snap.fuel_moisture,
        elevation=snap.elevation,
        burn=snap.burn_progress,
        intensity=snap.fire_intensity,
        burned=snap.burned,
        firebreak=snap.firebreak,
        suppression=snap.suppression,
        tick=snap.tick,
        burn_state=snap.burn_state,
        firebreak_resistance=snap.firebreak_resistance,
        wind_u=snap.wind_u,
        wind_v=snap.wind_v,
        state_version=snap.state_version,
        substep=snap.substep,
        scenario_id=snap.scenario_id,
        breach_count=snap.breach_count,
        spot_ignitions=snap.spot_ignitions,
        units=list(snap.units),
    )


class SimulationOrchestrator:
    """Coordinates a single simulation run across planning windows and kernel ticks."""

    def __init__(
        self,
        config: MissionConfig | None = None,
        policy: str = "risk_aware",
        *,
        kernel: SimulationKernel | None = None,
        planning_interval: int = 2,
        offline_mode: bool = True,
        adaption_client: AdaptionClient | None = None,
    ) -> None:
        if policy not in SUPPORTED_POLICIES:
            raise ValueError(
                f"Unsupported policy {policy!r}; expected one of {sorted(SUPPORTED_POLICIES)}"
            )
        if planning_interval < 1:
            raise ValueError("planning_interval must be >= 1")

        self.config: MissionConfig = config or MissionConfig()
        self.policy: str = policy
        self.planning_interval: int = planning_interval
        self.offline_mode: bool = offline_mode

        if kernel is not None:
            self.kernel = kernel
            self.scenario: Scenario = kernel.scenario
        else:
            self.scenario = mission_config_to_scenario(self.config)
            self.kernel = SimulationKernel(self.scenario)

        client = adaption_client or AdaptionClient(
            AdaptionConfig.from_env(offline_mode=offline_mode)
        )
        self.trace_logger = TraceLogger(extra_secrets=client.secrets_to_scrub)
        self.reasoner: TacticalReasoner | None = None
        if policy == "deterministic_optimized":
            self.reasoner = TacticalReasoner(
                client=client,
                trace_logger=self.trace_logger,
                fixed_strategy=StrategyMode.FLANK_CONTAINMENT,
            )
        elif policy == "adaption_guided":
            self.reasoner = TacticalReasoner(
                client=client,
                trace_logger=self.trace_logger,
            )

        self._mission_compiler = MissionBriefCompiler(client=client)
        self._previous_directive_mode: StrategyMode | None = None
        self._previous_outcome_note: str = ""
        self._prev_burned_cells: int = int(self.kernel.snapshot().burned.sum())
        self._active_plan: ModelActionPlan | None = None
        self._fallback_count: int = 0

    def compile_mission_brief(self, brief_text: str) -> tuple[MissionConfig, MissionDelta, list[str]]:
        """Compile a plain-text mission brief into a validated config delta."""
        updated_config, delta, notes = self._mission_compiler.compile(brief_text, self.config)
        return updated_config, delta, notes

    def _plan_next_action(self) -> ModelActionPlan | None:
        """Run tactical reasoning and local optimization for AI-guided policies.

        Returns a translated `models.ActionPlan` for `SimulationKernel.step()`,
        or `None` to trigger deterministic kernel policy fallback.
        """
        if self.reasoner is None:
            return None

        try:
            ro_state = _snapshot_to_readonly_state(self.kernel)
            risk_map = heuristic_risk_map(ro_state, self.scenario)
            ctx = build_tactical_context(
                ro_state,
                self.scenario,
                ro_state.units,
                scenario_id=self.config.scenario_id,
                state_version=ro_state.state_version,
                external_tick=ro_state.tick,
                asset_ids=self.config.asset_ids,
                objectives=self.config.objectives,
                risk_map=risk_map,
                prev_burned_cells=self._prev_burned_cells,
                previous_directive_mode=self._previous_directive_mode,
                previous_outcome_note=self._previous_outcome_note,
            )
            directive = self.reasoner.decide(ctx)
            contract_plan = build_action_plan(
                ro_state,
                self.scenario,
                ro_state.units,
                directive,
                risk_map,
                state_version=ro_state.state_version,
                external_tick=ro_state.tick,
                objectives=self.config.objectives,
            )
            model_plan = contract_plan_to_model_plan(contract_plan)
            self._previous_directive_mode = directive.strategy
            self._previous_outcome_note = (
                f"planned {len(model_plan.assignments)} assignment(s) via {directive.strategy.value}"
            )
            return model_plan
        except Exception as exc:
            self._fallback_count += 1
            logger.warning(
                "Tactical planning failed at tick %s (%s); falling back to deterministic risk_aware.",
                self.kernel.tick,
                type(exc).__name__,
            )
            self._previous_outcome_note = f"fallback after {type(exc).__name__}"
            return None

    def step(self) -> StepResult:
        """Advance the simulation by exactly one external tick via SimulationKernel."""
        if self.policy not in AI_POLICIES:
            result = self.kernel.step(policy=self.policy)
            self._prev_burned_cells = result.metrics.burned_cells
            return result

        # Refresh plan on planning window or if no valid unexpired plan is cached.
        need_replan = (
            self._active_plan is None
            or self.kernel.tick % self.planning_interval == 0
            or self.kernel.tick > self._active_plan.valid_until_tick
            or self._active_plan.based_on_state_version != self.kernel.state_version
        )
        if need_replan:
            self._active_plan = self._plan_next_action()

        if self._active_plan is not None:
            result = self.kernel.step(action_plan=self._active_plan)
        else:
            result = self.kernel.step(policy="risk_aware")

        self._prev_burned_cells = result.metrics.burned_cells
        return result

    def build_result_summary(self) -> dict[str, Any]:
        """Build a JSON-serializable summary of current kernel metrics and traces."""
        metrics = compute_metrics(self.kernel.state, self.scenario)
        summary: dict[str, Any] = {
            "policy": self.policy,
            "seed": int(self.scenario.seed),
            "config_hash": self.kernel.config_hash,
            "tick": metrics.tick,
            "sim_minutes": metrics.sim_minutes,
            "state_version": metrics.state_version,
            "burned_cells": metrics.burned_cells,
            "burned_area_ha": metrics.burned_area_ha,
            "active_cells": metrics.active_cells,
            "extinguished_cells": metrics.extinguished_cells,
            "firebreak_cells": metrics.firebreak_cells,
            "breach_count": metrics.breach_count,
            "spot_ignitions": metrics.spot_ignitions,
            "asset_survival": metrics.asset_survival,
            "containment_ratio": metrics.containment_ratio,
            "resource_drops": metrics.resource_drops,
            "firebreaks_built": metrics.firebreaks_built,
            "rejected_actions": metrics.rejected_actions,
            "fallback_count": self._fallback_count,
        }
        if self.trace_logger.records:
            summary["adaption_metrics"] = self.trace_logger.metrics()
        return summary

    def get_trace_records(self) -> list[dict[str, Any]]:
        """Return sanitized Adaption/fallback trace records."""
        return self.trace_logger.to_list()
