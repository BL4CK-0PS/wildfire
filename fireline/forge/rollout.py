"""Rollout engine executing ForgeScenarios on the authoritative SimulationKernel."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..agents import fleet
from ..contracts import StrategyMode
from ..kernel import SimulationKernel
from ..models import BurnState, Unit, wind_components
from .config import RewardConfig, RolloutConfig
from .experience import (
    ActionRecord,
    ExperienceProvenance,
    ExperienceRecord,
    ValidationOutcome,
)
from .observation_builder import ForgeObservation, build_forge_observation
from .policy_runner import ForgePolicyRunner, PolicyDecision
from .reward import RewardBreakdown, compute_decision_reward, compute_episode_reward
from .scenario import ForgeScenario
from .scenario_validator import validate_scenario


def _units_from_scenario(forge_scenario: ForgeScenario) -> list[Unit]:
    if not forge_scenario.resources:
        return fleet()
    return [
        Unit(
            id=r.id,
            kind=r.kind,
            row=r.row,
            col=r.col,
            speed=r.speed,
            capacity=float(r.capacity),
            remaining=float(r.capacity if r.remaining is None else r.remaining),
            home=(r.row, r.col),
        )
        for r in forge_scenario.resources
    ]


def _apply_terrain_modifiers(kernel: SimulationKernel, sc: ForgeScenario) -> None:
    """Apply scenario terrain slope biases, fuel scale, and explicit firebreak resistance."""
    st = kernel.state
    n = st.elevation.shape[0]
    if sc.terrain.slope_bias_east != 0.0 or sc.terrain.slope_bias_south != 0.0:
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        cell_m = float(kernel.scenario.cell_size_m)
        st.elevation += (
            sc.terrain.slope_bias_east * xx * cell_m
            + sc.terrain.slope_bias_south * yy * cell_m
        ).astype(np.float32)
    if sc.terrain.fuel_scale != 1.0:
        st.fuel = np.clip(st.fuel * np.float32(sc.terrain.fuel_scale), 0.0, 1.0).astype(
            np.float32
        )
    for fb in sc.firebreaks:
        st.firebreak[fb.row, fb.col] = True
        st.firebreak_resistance[fb.row, fb.col] = np.float32(fb.resistance)


def _exp_id(parts: list[Any]) -> str:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return "exp_" + hashlib.sha256(raw).hexdigest()[:20]


@dataclass
class _PendingDecision:
    tick: int
    state_version: int
    obs: ForgeObservation
    decision: PolicyDecision
    planned_records: list[ActionRecord]
    executed_records: list[ActionRecord]
    validation: ValidationOutcome
    burned_ha_before: float
    lost_priority_before: float
    breach_before: int
    water_before: float
    drops_before: int


@dataclass
class RolloutResult:
    scenario_id: str
    root_scenario_id: str
    scenario_family: str
    difficulty: str
    seed: int
    policy_name: str
    policy_version: str
    metrics: dict[str, Any]
    reward: RewardBreakdown
    experiences: list[ExperienceRecord] = field(default_factory=list)
    checkpoints: list[dict[str, Any]] = field(default_factory=list)


def run_rollout(
    forge_scenario: ForgeScenario,
    policy_runner: ForgePolicyRunner,
    *,
    rollout_config: RolloutConfig | None = None,
    reward_config: RewardConfig | None = None,
    experiment_id: str = "",
) -> RolloutResult:
    """Execute one deterministic policy rollout on the authoritative SimulationKernel."""
    validate_scenario(forge_scenario, raise_on_error=True)
    r_cfg = rollout_config or RolloutConfig()
    rew_cfg = reward_config or RewardConfig()
    k_sc = forge_scenario.to_kernel_scenario()
    units = _units_from_scenario(forge_scenario)

    kernel = SimulationKernel(k_sc, units=units)
    _apply_terrain_modifiers(kernel, forge_scenario)

    shift_map = {ws.at_tick: ws for ws in forge_scenario.wind_shifts}
    active_shifts = 0
    prev_burned = int(kernel.state.burned.sum())
    prev_mode: StrategyMode | None = None
    prev_note = ""
    strategy_changes = 0
    total_rejected = 0
    total_accepted = 0
    total_travel = 0
    water_consumed = 0.0
    max_threat_exposure = 0.0
    max_crew_hazard = 0.0
    containment_tick: int | None = None
    decision_latencies: list[float] = []
    checkpoints: list[dict[str, Any]] = []
    pending: list[_PendingDecision] = []
    experiences: list[ExperienceRecord] = []
    tick_history: dict[int, dict[str, float]] = {}

    asset_ids = forge_scenario.mission.asset_ids
    asset_coords = forge_scenario.mission.assets

    def lost_priority() -> float:
        total = 0.0
        for idx, c in enumerate(asset_coords):
            if bool(kernel.state.burned[c.row, c.col]):
                aid = asset_ids[idx] if idx < len(asset_ids) else f"A{idx}"
                total += float(forge_scenario.asset_priorities.get(aid, 1.0))
        return total

    prov = ExperienceProvenance(
        scenario_hash=forge_scenario.content_hash(),
        root_scenario_id=forge_scenario.root_scenario_id,
        parent_scenario_id=forge_scenario.mutation.parent_scenario_id if forge_scenario.mutation else None,
        scenario_family=forge_scenario.family,
        difficulty=forge_scenario.difficulty,
        experiment_id=experiment_id,
    )

    t_start = time.perf_counter()
    horizon = forge_scenario.mission.steps
    final_obs: ForgeObservation | None = None

    for tick in range(horizon):
        # Scheduled wind shift mutation (deterministic, explicit)
        if tick in shift_map:
            ws = shift_map[tick]
            wu, wv = wind_components(ws.wind_speed, ws.wind_dir_deg)
            kernel.scenario.wind_speed = ws.wind_speed
            kernel.scenario.wind_dir_deg = ws.wind_dir_deg
            kernel.state.wind_u.fill(np.float32(wu))
            kernel.state.wind_v.fill(np.float32(wv))
            active_shifts += 1

        is_decision_tick = tick == 0 or (tick % r_cfg.planning_interval == 0)
        obs, ro_state, risk_map = build_forge_observation(
            kernel,
            forge_scenario,
            prev_burned_cells=prev_burned,
            previous_directive_mode=prev_mode,
            previous_outcome_note=prev_note,
            water_consumed=water_consumed,
            active_wind_shift_count=active_shifts,
        )
        final_obs = obs
        max_threat_exposure = max(
            max_threat_exposure,
            max((a.threat_score * a.priority for a in obs.context.assets), default=0.0),
        )

        unit_pos_before = {u.id: (u.row, u.col, u.drops) for u in kernel.state.units}
        burned_before = float(kernel.state.burned.sum())
        lost_prio_before = lost_priority()
        breach_before = int(kernel.state.breach_count)
        drops_before = int(sum(u.drops for u in kernel.state.units))
        water_before = water_consumed

        decision = policy_runner.decide(obs, ro_state, kernel.scenario, forge_scenario, risk_map)
        decision_latencies.append(decision.latency_ms)

        if decision.directive is not None:
            if prev_mode is not None and decision.directive.strategy != prev_mode:
                strategy_changes += 1
            prev_mode = decision.directive.strategy

        step_res = kernel.step(action_plan=decision.model_plan)

        # Measure travel, water consumption, and crew hazard on committed state
        step_water = 0.0
        for u in kernel.state.units:
            br, bc, _ = unit_pos_before.get(u.id, (u.row, u.col, 0))
            total_travel += abs(u.row - br) + abs(u.col - bc)
            if u.kind == "crew":
                max_crew_hazard = max(max_crew_hazard, float(kernel.state.intensity[u.row, u.col]))
        for o in step_res.outcomes:
            if o.executed and o.resource_spent > 0:
                step_water += float(o.resource_spent)
        water_consumed += step_water

        n_acc = len(step_res.validation.accepted)
        n_rej = len(step_res.validation.rejected)
        total_accepted += n_acc
        total_rejected += n_rej

        val_outcome = ValidationOutcome(
            valid=step_res.validation.valid,
            accepted_count=n_acc,
            rejected_count=n_rej,
            error_codes=[r.code for r in step_res.validation.rejected],
        )

        planned_recs = [
            ActionRecord(
                unit_id=a.unit_id,
                task=str(a.task),
                target=tuple(a.target) if a.target is not None else None,  # type: ignore[arg-type]
                resource_cost=float(a.resource_cost or 0.0),
            )
            for a in decision.model_plan.assignments
        ]
        rej_map = {r.unit_id: r.message for r in step_res.validation.rejected}
        exec_recs = [
            ActionRecord(
                unit_id=o.unit_id,
                task=str(o.task),
                target=tuple(o.target) if o.target is not None else None,  # type: ignore[arg-type]
                resource_cost=float(o.resource_spent),
                accepted=bool(o.executed),
                rejection_reason=rej_map.get(o.unit_id, "" if o.executed else o.reason),
                effect_summary=f"{o.reason} (cells={o.cells_affected})",
            )
            for o in step_res.outcomes
        ]

        tick_history[step_res.tick] = {
            "burned_area_ha": step_res.metrics.burned_area_ha,
            "lost_priority": lost_priority(),
            "breach_count": float(step_res.metrics.breach_count),
            "water_consumed": water_consumed,
            "drops": float(step_res.metrics.resource_drops),
            "active_cells": float(step_res.metrics.active_cells),
        }

        if r_cfg.collect_decision_experiences and is_decision_tick:
            pending.append(
                _PendingDecision(
                    tick=obs.context.tick,
                    state_version=obs.context.state_version,
                    obs=obs,
                    decision=decision,
                    planned_records=planned_recs,
                    executed_records=exec_recs,
                    validation=val_outcome,
                    burned_ha_before=burned_before,
                    lost_priority_before=lost_prio_before,
                    breach_before=breach_before,
                    water_before=water_before,
                    drops_before=drops_before,
                )
            )

        if r_cfg.checkpoint_interval > 0 and (step_res.tick % r_cfg.checkpoint_interval == 0):
            checkpoints.append(
                {
                    "tick": step_res.tick,
                    "state_version": step_res.state_version,
                    "burned_area_ha": step_res.metrics.burned_area_ha,
                    "active_cells": step_res.metrics.active_cells,
                    "asset_survival": step_res.metrics.asset_survival,
                    "breach_count": step_res.metrics.breach_count,
                }
            )

        prev_burned = step_res.metrics.burned_cells
        prev_note = f"t={step_res.tick} burned={step_res.metrics.burned_area_ha:.0f}ha rej={n_rej}"

        if containment_tick is None and step_res.metrics.active_cells == 0:
            containment_tick = step_res.tick
            if r_cfg.early_stop_when_extinguished:
                break

    runtime_ms = (time.perf_counter() - t_start) * 1000.0
    final_tick = kernel.tick
    final_stats = tick_history.get(
        final_tick,
        {
            "burned_area_ha": float(kernel.state.burned.sum()),
            "lost_priority": lost_priority(),
            "breach_count": float(kernel.state.breach_count),
            "water_consumed": water_consumed,
            "drops": float(sum(u.drops for u in kernel.state.units)),
            "active_cells": float((kernel.state.burn_state == BurnState.BURNING).sum()),
        },
    )

    # Materialize decision-level experiences ONLY after outcome horizon has elapsed (zero leakage!)
    for pd in pending:
        target_tick = min(final_tick, pd.tick + r_cfg.outcome_horizon_ticks)
        fut = tick_history.get(target_tick, final_stats)
        b_delta = max(0.0, fut["burned_area_ha"] - pd.burned_ha_before)
        lp_delta = max(0.0, fut["lost_priority"] - pd.lost_priority_before)
        br_delta = int(max(0.0, fut["breach_count"] - pd.breach_before))
        w_delta = max(0.0, fut["water_consumed"] - pd.water_before)
        d_delta = int(max(0.0, fut["drops"] - pd.drops_before))

        d_rew = compute_decision_reward(
            burned_delta_ha=b_delta,
            asset_loss_delta_priority=lp_delta,
            breach_delta=br_delta,
            water_delta=w_delta,
            drops_delta=d_delta,
            rejected_count=pd.validation.rejected_count,
            config=rew_cfg,
        )
        # Do NOT treat failed/freeburn/rejected decisions as positive supervised targets
        is_target = (
            pd.validation.valid
            and not d_rew.hard_constraint_violated
            and pd.decision.policy_name != "freeburn"
            and pd.decision.directive is not None
        )
        experiences.append(
            ExperienceRecord(
                experience_id=_exp_id(
                    [forge_scenario.scenario_id, policy_runner.policy_name, "d", pd.tick, pd.state_version]
                ),
                level="decision",
                scenario_id=forge_scenario.scenario_id,
                scenario_version=forge_scenario.scenario_version,
                scenario_seed=forge_scenario.seed,
                policy_name=policy_runner.policy_name,
                policy_version=policy_runner.policy_version,
                tick=pd.tick,
                state_version=pd.state_version,
                outcome_horizon_ticks=max(1, target_tick - pd.tick),
                observation=pd.obs,
                directive=pd.decision.directive,
                planned_actions=pd.planned_records,
                validation=pd.validation,
                executed_actions=pd.executed_records,
                outcome_metrics={
                    "burned_delta_ha": round(b_delta, 3),
                    "asset_loss_delta_priority": round(lp_delta, 3),
                    "breach_delta": br_delta,
                    "water_delta": round(w_delta, 3),
                    "drops_delta": d_delta,
                    "active_cells_after": int(fut["active_cells"]),
                },
                reward=round(d_rew.total_utility, 4),
                reward_components={k: round(v, 4) for k, v in d_rew.components.items()},
                hard_constraint_violated=d_rew.hard_constraint_violated,
                is_supervised_target=is_target,
                rationale=pd.decision.rationale,
                decision_latency_ms=pd.decision.latency_ms,
                provenance=prov,
            )
        )

    # Compute final episode metrics and utility
    burned_ha = float(kernel.state.burned.sum())
    active_end = int((kernel.state.burn_state == BurnState.BURNING).sum())
    ext_end = int((kernel.state.burn_state == BurnState.EXTINGUISHED).sum())
    total_aff = int(burned_ha) + active_end + ext_end
    containment_ratio = 1.0 - (active_end / total_aff) if total_aff > 0 else 1.0
    saved = sum(1 for c in asset_coords if not bool(kernel.state.burned[c.row, c.col]))
    asset_survival = saved / len(asset_coords) if asset_coords else 1.0
    lost_prio_final = lost_priority()
    mission_completed = (asset_survival >= 0.66) and (active_end == 0 or burned_ha < 800.0)
    total_drops = int(sum(u.drops for u in kernel.state.units))
    total_fb = int(sum(u.firebreaks_built for u in kernel.state.units))

    ep_rew = compute_episode_reward(
        burned_area_ha=burned_ha,
        lost_asset_priority=lost_prio_final,
        asset_survival_ratio=asset_survival,
        max_threat_exposure=max_threat_exposure,
        containment_ratio=containment_ratio,
        containment_tick=containment_tick,
        breach_count=int(kernel.state.breach_count),
        water_consumed=water_consumed,
        resource_drops=total_drops,
        travel_distance=total_travel,
        rejected_actions=total_rejected,
        max_crew_hazard_seen=max_crew_hazard,
        mission_completed=mission_completed,
        config=rew_cfg,
    )

    ep_metrics = {
        "scenario_id": forge_scenario.scenario_id,
        "root_scenario_id": forge_scenario.root_scenario_id,
        "family": forge_scenario.family.value,
        "difficulty": forge_scenario.difficulty.value,
        "seed": forge_scenario.seed,
        "policy": policy_runner.policy_name,
        "policy_version": policy_runner.policy_version,
        "ticks_executed": final_tick,
        "burned_area_ha": round(burned_ha, 2),
        "burned_area_ratio": round(burned_ha / (64 * 64), 5),
        "active_cells": active_end,
        "extinguished_cells": ext_end,
        "containment_ratio": round(containment_ratio, 4),
        "containment_tick": containment_tick,
        "asset_survival": round(asset_survival, 4),
        "assets_saved": saved,
        "assets_total": len(asset_coords),
        "lost_asset_priority": round(lost_prio_final, 3),
        "max_threat_exposure": round(max_threat_exposure, 3),
        "firebreak_cells": int(kernel.state.firebreak.sum()),
        "firebreaks_built": total_fb,
        "breach_count": int(kernel.state.breach_count),
        "spot_ignitions": int(kernel.state.spot_ignitions),
        "water_consumed": round(water_consumed, 2),
        "resource_drops": total_drops,
        "travel_distance": total_travel,
        "accepted_actions": total_accepted,
        "rejected_actions": total_rejected,
        "action_feasibility_rate": round(
            total_accepted / max(1, total_accepted + total_rejected), 4
        ),
        "strategy_changes": strategy_changes,
        "avg_decision_latency_ms": round(
            float(np.mean(decision_latencies)) if decision_latencies else 0.0, 4
        ),
        "runtime_ms": round(runtime_ms, 2),
        "total_utility": round(ep_rew.total_utility, 4),
        "hard_constraint_violated": ep_rew.hard_constraint_violated,
        "mission_completed": mission_completed,
    }

    if r_cfg.collect_episode_experiences and final_obs is not None:
        experiences.append(
            ExperienceRecord(
                experience_id=_exp_id(
                    [forge_scenario.scenario_id, policy_runner.policy_name, "ep", final_tick]
                ),
                level="episode",
                scenario_id=forge_scenario.scenario_id,
                scenario_version=forge_scenario.scenario_version,
                scenario_seed=forge_scenario.seed,
                policy_name=policy_runner.policy_name,
                policy_version=policy_runner.policy_version,
                tick=final_tick,
                state_version=kernel.state_version,
                outcome_horizon_ticks=final_tick,
                observation=final_obs,
                directive=None,
                validation=ValidationOutcome(
                    valid=(total_rejected == 0),
                    accepted_count=total_accepted,
                    rejected_count=total_rejected,
                ),
                outcome_metrics=ep_metrics,
                reward=round(ep_rew.total_utility, 4),
                reward_components={k: round(v, 4) for k, v in ep_rew.components.items()},
                hard_constraint_violated=ep_rew.hard_constraint_violated,
                is_supervised_target=False,
                rationale=f"Episode summary for {policy_runner.policy_name} on {forge_scenario.scenario_id}.",
                decision_latency_ms=ep_metrics["avg_decision_latency_ms"],
                provenance=prov,
            )
        )

    return RolloutResult(
        scenario_id=forge_scenario.scenario_id,
        root_scenario_id=forge_scenario.root_scenario_id,
        scenario_family=forge_scenario.family.value,
        difficulty=forge_scenario.difficulty.value,
        seed=forge_scenario.seed,
        policy_name=policy_runner.policy_name,
        policy_version=policy_runner.policy_version,
        metrics=ep_metrics,
        reward=ep_rew,
        experiences=experiences,
        checkpoints=checkpoints,
    )
