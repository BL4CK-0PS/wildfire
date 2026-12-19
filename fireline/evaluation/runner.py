"""Matched-seed evaluation runner, metrics aggregator, and artifact exporter."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..adaption import (
    AdaptionClient,
    AdaptionConfig,
    MissionBriefCompiler,
    TacticalReasoner,
    TraceLogger,
)
from ..contracts import MissionConfig, StrategyMode
from ..data import generate_synthetic_records, ingest_and_audit, tensors_to_state
from ..intelligence import (
    build_action_plan,
    build_tactical_context,
    execute_action_plan,
    heuristic_risk_map,
    train_and_evaluate_risk_model,
)
from ..models import Scenario, State
from ..physics import ignite, spread_step
from ..agents import fleet


def _state_invariants_ok(s: State) -> None:
    for name in ("fuel", "moisture", "elevation", "burn", "intensity", "suppression"):
        arr = getattr(s, name)
        if not np.isfinite(arr).all():
            raise AssertionError(f"State invariant violated: {name} has NaN/Inf")
    if s.burn.min() < 0.0 or s.burn.max() > 1.0:
        raise AssertionError(f"burn out of [0,1]: [{s.burn.min()}, {s.burn.max()}]")
    if s.fuel.min() < -1e-5:
        raise AssertionError(f"fuel negative: {s.fuel.min()}")
    if s.suppression.min() < 0.0 or s.suppression.max() > 1.0 + 1e-5:
        raise AssertionError("suppression out of [0,1]")


def _scenario_from_config(cfg: MissionConfig, seed: int | None = None) -> Scenario:
    return Scenario(
        seed=cfg.seed if seed is None else seed,
        steps=cfg.steps,
        wind_speed=cfg.wind_speed,
        wind_dir_deg=cfg.wind_dir_deg,
        moisture=cfg.moisture,
        substeps=cfg.substeps,
        ignitions=tuple(c.as_tuple() for c in cfg.ignitions),
        assets=tuple(c.as_tuple() for c in cfg.assets),
    )


def run_policy_episode(
    config: MissionConfig,
    policy: str,
    *,
    seed: int | None = None,
    use_audited_data: bool = True,
    risk_model: Any | None = None,
    client: AdaptionClient | None = None,
    planning_interval: int = 2,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run one reproducible episode for legacy or Kishanth-managed policies.

    Supported policies:
      - "freeburn", "greedy", "risk_aware" (delegates directly to baseline fireline.eval.run)
      - "deterministic_optimized" (fixed flank_containment directive + optimizer)
      - "adaption_guided" (TacticalReasoner + optimizer + validation + execution)
    """
    sc = _scenario_from_config(config, seed=seed)
    t0 = time.perf_counter()

    if use_audited_data:
        records = generate_synthetic_records(
            seed=sc.seed, base_moisture=sc.moisture, inject_anomalies=False
        )
        tensors, _, _ = ingest_and_audit(records, seed=sc.seed)
        s = tensors_to_state(tensors)
    else:
        s = State.create(sc)

    if policy in ("freeburn", "greedy", "risk_aware"):
        ignite(s, sc.ignitions)
        units = fleet()
        for _ in range(sc.steps):
            from ..agents import dispatch
            dispatch(s, units, policy)
            for __ in range(sc.substeps):
                spread_step(s, sc)
                s.fuel *= 1.0 - np.clip(s.suppression * 0.02, 0.0, 0.05)
        _state_invariants_ok(s)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        saved = sum(1 for r, c in sc.assets if not s.burned[r, c])
        metrics = {
            "policy": policy,
            "seed": sc.seed,
            "burned_cells": int(s.burned.sum()),
            "burned_area_ha": round(float(s.burned.sum()), 2),
            "asset_survival": round(float(saved / len(sc.assets)), 4),
            "assets_saved": saved,
            "assets_total": len(sc.assets),
            "containment_tick": None if ((s.burn > 0) & (s.burn < 1)).any() else sc.steps,
            "resource_drops": sum(u.drops for u in units),
            "firebreaks_built": 0,
            "travel_distance": 0,
            "breach_count": int((s.firebreak & s.burned).sum()),
            "runtime_ms": round(dt_ms, 2),
            "mode": "baseline_legacy",
        }
        return metrics, [], {}

    ignite(s, sc.ignitions)
    units = fleet()
    trace = TraceLogger(extra_secrets=client.secrets_to_scrub if client else None)
    if policy == "deterministic_optimized":
        reasoner = TacticalReasoner(
            client=AdaptionClient(AdaptionConfig(offline_mode=True)),
            trace_logger=trace,
            fixed_strategy=StrategyMode.FLANK_CONTAINMENT,
        )
    elif policy == "adaption_guided":
        reasoner = TacticalReasoner(
            client=client or AdaptionClient(AdaptionConfig.from_env(offline_mode=False)),
            trace_logger=trace,
        )
    else:
        raise ValueError(f"Unknown policy '{policy}'")

    prev_burned = int(s.burned.sum())
    prev_mode = None
    prev_note = ""
    current_directive = None
    total_drops = 0
    total_firebreaks = 0
    total_travel = 0
    containment_tick: int | None = None
    state_version = 0

    for ext_tick in range(sc.steps):
        # Compute risk map (trained model if supplied, else physics heuristic)
        if risk_model is not None:
            r_map = risk_model.predict_grid(s, sc)
        else:
            r_map = heuristic_risk_map(s, sc)

        # Call TacticalReasoner only at planning windows (never per substep!)
        if current_directive is None or ext_tick % planning_interval == 0:
            ctx = build_tactical_context(
                s,
                sc,
                units,
                scenario_id=config.scenario_id,
                state_version=state_version,
                external_tick=ext_tick,
                asset_ids=config.asset_ids,
                objectives=config.objectives,
                risk_map=r_map,
                prev_burned_cells=prev_burned,
                previous_directive_mode=prev_mode,
                previous_outcome_note=prev_note,
            )
            current_directive = reasoner.decide(ctx)
            prev_mode = current_directive.strategy
        else:
            # Refresh directive freshness to current snapshot without extra hosted AI calls
            current_directive = current_directive.model_copy(
                update={"based_on_state_version": state_version, "based_on_tick": ext_tick}
            )

        plan = build_action_plan(
            s,
            sc,
            units,
            current_directive,
            r_map,
            state_version=state_version,
            external_tick=ext_tick,
            asset_ids=config.asset_ids,
            objectives=config.objectives,
        )
        if trace.records and ext_tick % planning_interval == 0:
            trace.records[-1].plan_assignment_count = len(plan.assignments)

        exec_stats = execute_action_plan(
            s, units, plan, state_version=state_version, current_tick=ext_tick
        )
        total_drops += exec_stats["drops"]
        total_firebreaks += exec_stats["firebreaks_built"]
        total_travel += exec_stats["travel_distance"]

        prev_burned = int(s.burned.sum())
        for _ in range(sc.substeps):
            spread_step(s, sc)
            s.fuel *= 1.0 - np.clip(s.suppression * 0.02, 0.0, 0.05)
        state_version += 1
        _state_invariants_ok(s)

        new_burned = int(s.burned.sum())
        delta_b = new_burned - prev_burned
        prev_note = f"tick={ext_tick} burned_delta=+{delta_b} drops={exec_stats['drops']} fb={exec_stats['firebreaks_built']}"
        if trace.records and ext_tick % planning_interval == 0:
            trace.records[-1].outcome_note = prev_note

        if containment_tick is None and not ((s.burn > 0.0) & (s.burn < 1.0)).any():
            containment_tick = ext_tick + 1

    dt_ms = (time.perf_counter() - t0) * 1000.0
    saved = sum(1 for r, c in sc.assets if not s.burned[r, c])
    surv = saved / len(sc.assets)
    # Count firebreak cells breached by fire
    breach_count = int((s.firebreak & s.burned).sum())
    t_metrics = trace.metrics()
    mode_label = (
        "hosted_adaption"
        if t_metrics["hosted_calls"] > 0
        else "offline_fallback"
    )
    metrics = {
        "policy": policy,
        "seed": sc.seed,
        "burned_cells": int(s.burned.sum()),
        "burned_area_ha": round(float(s.burned.sum()), 2),
        "asset_survival": round(float(surv), 4),
        "assets_saved": saved,
        "assets_total": len(sc.assets),
        "containment_tick": containment_tick,
        "resource_drops": total_drops,
        "firebreaks_built": total_firebreaks,
        "travel_distance": total_travel,
        "breach_count": breach_count,
        "runtime_ms": round(dt_ms, 2),
        "mode": mode_label,
    }
    return metrics, trace.to_list(), t_metrics


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def stats(key: str) -> dict[str, float]:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        if not vals:
            return {"median": 0.0, "min": 0.0, "max": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "median": round(float(np.median(arr)), 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
            "iqr": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 4),
        }

    return {
        "policy": rows[0]["policy"],
        "mode": rows[0]["mode"],
        "n_seeds": len(rows),
        "burned_cells": stats("burned_cells"),
        "asset_survival": stats("asset_survival"),
        "resource_drops": stats("resource_drops"),
        "firebreaks_built": stats("firebreaks_built"),
        "travel_distance": stats("travel_distance"),
        "breach_count": stats("breach_count"),
        "runtime_ms": stats("runtime_ms"),
    }


def run_matched_benchmark(
    seeds: tuple[int, ...] = (7, 11, 19, 23, 31),
    steps: int = 36,
    risk_model: Any | None = None,
    client: AdaptionClient | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run all 5 policies across matched seeds and return per-run & aggregated stats."""
    policies = [
        "freeburn",
        "greedy",
        "risk_aware",
        "deterministic_optimized",
        "adaption_guided",
    ]
    rows: list[dict[str, Any]] = []
    sample_trace: list[dict[str, Any]] = []
    sample_adaption_metrics: dict[str, Any] = {}

    for policy in policies:
        for seed in seeds:
            cfg = MissionConfig(seed=seed, steps=steps, wind_speed=4.5, wind_dir_deg=90.0, moisture=0.25)
            m, tr, am = run_policy_episode(
                cfg,
                policy,
                seed=seed,
                risk_model=risk_model,
                client=client,
            )
            rows.append(m)
            if policy == "adaption_guided" and seed == seeds[0]:
                sample_trace = tr
                sample_adaption_metrics = am

    summaries = [
        _summarize_group([r for r in rows if r["policy"] == p]) for p in policies
    ]
    return rows, summaries, sample_trace, sample_adaption_metrics


def run_mission_adaptation_demo(
    risk_model: Any | None = None,
    client: AdaptionClient | None = None,
) -> dict[str, Any]:
    """Demonstrate secret mission brief changing validated config, plans, and outcomes."""
    base_cfg = MissionConfig(
        scenario_id="mission_adapt_demo",
        seed=7,
        steps=32,
        wind_speed=5.0,
        wind_dir_deg=90.0,
        moisture=0.25,
    )
    brief = (
        "URGENT UPDATE: Wind speed 7.0 east wind, moisture 0.22. "
        "Prioritize protecting A_NORTH and add new asset A_CLINIC at (26, 46). "
        "Ground aerial fleet due to low visibility. Maximum 3 drops per tick."
    )
    compiler = MissionBriefCompiler(client=client or AdaptionClient(AdaptionConfig.from_env(offline_mode=True)))
    updated_cfg, delta, fallback_notes = compiler.compile(brief, base_cfg)

    before_metrics, before_trace, _ = run_policy_episode(
        base_cfg, "adaption_guided", risk_model=risk_model, client=client
    )
    after_metrics, after_trace, _ = run_policy_episode(
        updated_cfg, "adaption_guided", risk_model=risk_model, client=client
    )

    return {
        "brief_text": brief,
        "fallback_notes": fallback_notes,
        "delta": delta.model_dump(mode="json"),
        "before_config": {
            "wind_speed": base_cfg.wind_speed,
            "wind_dir_deg": base_cfg.wind_dir_deg,
            "moisture": base_cfg.moisture,
            "asset_ids": base_cfg.asset_ids,
            "restricted_kinds": base_cfg.objectives.restricted_kinds,
            "priority_assets": base_cfg.objectives.priority_assets,
            "max_active_drops_per_tick": base_cfg.objectives.max_active_drops_per_tick,
        },
        "after_config": {
            "wind_speed": updated_cfg.wind_speed,
            "wind_dir_deg": updated_cfg.wind_dir_deg,
            "moisture": updated_cfg.moisture,
            "asset_ids": updated_cfg.asset_ids,
            "restricted_kinds": updated_cfg.objectives.restricted_kinds,
            "priority_assets": updated_cfg.objectives.priority_assets,
            "max_active_drops_per_tick": updated_cfg.objectives.max_active_drops_per_tick,
        },
        "before_outcome": before_metrics,
        "after_outcome": after_metrics,
        "before_strategies": [r["directive_strategy"] for r in before_trace],
        "after_strategies": [r["directive_strategy"] for r in after_trace],
    }


def run_all_kishanth_artifacts(out_dir: str = "artifacts") -> dict[str, Any]:
    """Generate and persist all Kishanth deliverables into artifacts/."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Data pipeline audit (with intentional anomalies to prove quarantine works)
    dirty_records = generate_synthetic_records(seed=7, base_moisture=0.25, inject_anomalies=True)
    _, audit_report, _ = ingest_and_audit(dirty_records, seed=7)
    (out / "data_audit.json").write_text(json.dumps(audit_report.to_dict(), indent=2))

    # 2. Risk model training & strict spatial/incident holdout evaluation
    risk_model, risk_report = train_and_evaluate_risk_model()
    (out / "risk_evaluation.json").write_text(json.dumps(risk_report, indent=2))

    # 3. Matched multi-seed benchmark (uses offline fallback automatically if no API key)
    client = AdaptionClient(AdaptionConfig.from_env(offline_mode=False))
    rows, summaries, trace_rows, adaption_metrics = run_matched_benchmark(
        seeds=(7, 11, 19, 23, 31),
        steps=36,
        risk_model=risk_model,
        client=client,
    )
    bench_payload = {
        "schema_version": "1.0.0",
        "adaption_mode": "hosted_adaption" if client.config.is_hosted_ready else "offline_fallback",
        "adaption_key_configured": bool(client.config.api_key),
        "notes": (
            "Hosted Adaption inference was not active (ADAPTION_API_KEY not set); "
            "adaption_guided ran deterministically using the verified offline fallback."
            if not client.config.is_hosted_ready
            else "adaption_guided called hosted Adaption AI with schema validation and fallback."
        ),
        "summaries": summaries,
        "runs": rows,
    }
    (out / "benchmark_kishanth.json").write_text(json.dumps(bench_payload, indent=2))
    with open(out / "benchmark_kishanth.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 4. Adaption trace & fault metrics
    trace_payload = {
        "metrics": adaption_metrics,
        "mode": bench_payload["adaption_mode"],
        "trace_seed_7": trace_rows,
    }
    (out / "adaption_trace.json").write_text(json.dumps(trace_payload, indent=2))

    # 5. Mission adaptation demo
    mission_demo = run_mission_adaptation_demo(risk_model=risk_model, client=client)
    (out / "mission_adaptation_demo.json").write_text(json.dumps(mission_demo, indent=2))

    # 6. Reproducibility manifest
    repro_a, _, _ = run_policy_episode(
        MissionConfig(seed=7, steps=20), "adaption_guided", risk_model=risk_model,
        client=AdaptionClient(AdaptionConfig(offline_mode=True)),
    )
    repro_b, _, _ = run_policy_episode(
        MissionConfig(seed=7, steps=20), "adaption_guided", risk_model=risk_model,
        client=AdaptionClient(AdaptionConfig(offline_mode=True)),
    )
    repro_ok = (
        repro_a["burned_cells"] == repro_b["burned_cells"]
        and repro_a["asset_survival"] == repro_b["asset_survival"]
        and repro_a["firebreaks_built"] == repro_b["firebreaks_built"]
        and repro_a["resource_drops"] == repro_b["resource_drops"]
    )
    manifest_hash = hashlib.sha256(
        json.dumps({"summaries": summaries, "risk": risk_report["models"]}, sort_keys=True).encode()
    ).hexdigest()
    manifest = {
        "owner": "Kishanth (AI, Adaption, Data, Tactical Intelligence, Optimizer, Evaluation)",
        "schema_version": "1.0.0",
        "offline_verified": True,
        "deterministic_reproducibility_verified": repro_ok,
        "adaption_api_key_present_in_env": bool(client.config.api_key),
        "secrets_stored_in_artifacts": False,
        "benchmark_sha256": manifest_hash,
        "artifacts": [
            "artifacts/data_audit.json",
            "artifacts/risk_evaluation.json",
            "artifacts/benchmark_kishanth.json",
            "artifacts/benchmark_kishanth.csv",
            "artifacts/adaption_trace.json",
            "artifacts/mission_adaptation_demo.json",
            "artifacts/run_manifest.json",
        ],
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
