"""Comprehensive tests for Kishanth's AI, Data, Adaption, Optimizer & Evaluation modules."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from fireline.adaption import (
    AdaptionClient,
    AdaptionConfig,
    AdaptionError,
    MissionBriefCompiler,
    TacticalReasoner,
    TraceLogger,
    scrub_secrets,
)
from fireline.adaption.reasoner import parse_and_validate_directive
from fireline.agents import fleet
from fireline.contracts import (
    ActionAssignment,
    ActionPlan,
    ActionTask,
    Coordinate,
    GRID_SIZE,
    MissionConfig,
    MissionObjectives,
    ObjectiveWeights,
    StrategyMode,
    TacticalDirective,
)
from fireline.data import generate_synthetic_records, ingest_and_audit, tensors_to_state
from fireline.evaluation import run_mission_adaptation_demo, run_policy_episode
from fireline.intelligence import (
    build_action_plan,
    build_tactical_context,
    execute_action_plan,
    heuristic_risk_map,
    train_and_evaluate_risk_model,
    validate_action_plan,
)
from fireline.models import Scenario, State
from fireline.physics import ignite, spread_step


# --- 1. Contract validation tests ---


def test_directive_rejects_unknown_strategy_and_oob_coords() -> None:
    with pytest.raises(ValidationError):
        TacticalDirective(
            based_on_state_version=0,
            based_on_tick=0,
            strategy="yolo_burn_everything",  # type: ignore[arg-type]
            weights=ObjectiveWeights(
                asset_protection=0.4, area_containment=0.4, resource_conservation=0.2
            ),
            rationale="invalid enum test",
        )
    with pytest.raises(ValidationError):
        Coordinate(row=GRID_SIZE, col=10)
    with pytest.raises(ValidationError):
        ObjectiveWeights(
            asset_protection=0.0, area_containment=0.0, resource_conservation=0.0
        )


def test_directive_rejects_unknown_sector() -> None:
    with pytest.raises(ValidationError):
        TacticalDirective(
            based_on_state_version=0,
            based_on_tick=0,
            strategy=StrategyMode.HEAD_FIRE,
            weights=ObjectiveWeights(
                asset_protection=0.3, area_containment=0.6, resource_conservation=0.1
            ),
            priority_sectors=["S99"],
            rationale="bad sector",
        )


# --- 2. Data pipeline & audit tests ---


def test_data_pipeline_quarantines_anomalies_without_silent_drops() -> None:
    records = generate_synthetic_records(seed=7, base_moisture=0.25, inject_anomalies=True)
    tensors, report, quarantined = ingest_and_audit(records, seed=7)
    tensors.validate()

    assert report.total_records == len(records)
    assert report.valid_records + report.quarantined_records == report.total_records
    assert len(quarantined) == report.quarantined_records
    assert report.duplicate_records == 2
    assert report.missing_value_records == 3
    assert report.clipped_records == 2
    assert report.imputed_cells == 3
    assert int((~tensors.valid_mask).sum()) == 3
    assert report.provenance.real_world_validated is False
    assert tensors.fuel.shape == (GRID_SIZE, GRID_SIZE)
    assert np.isfinite(tensors.fuel).all()
    assert np.isfinite(tensors.moisture).all()
    assert np.isfinite(tensors.elevation).all()

    state = tensors_to_state(tensors)
    assert state.fuel.shape == (GRID_SIZE, GRID_SIZE)


# --- 3. Risk model & spatial holdout tests ---


def test_risk_model_uses_disjoint_incidents_and_beats_random() -> None:
    model, report = train_and_evaluate_risk_model()
    lm = report["models"]["logistic_risk_numpy_v1"]
    rm = report["models"]["random_baseline"]

    assert lm["split_strategy"] == "incident_and_spatial_holdout"
    assert set(lm["train_incidents"]).isdisjoint(set(lm["test_incidents"]))
    assert lm["pr_auc"] > rm["pr_auc"] * 5.0
    assert lm["brier_score"] < rm["brier_score"]
    assert 0.0 <= lm["ece_calibration"] <= 1.0
    assert lm["predicted_to_observed_area_ratio"] > 0.0

    # Grid prediction obeys shape and mask invariants
    sc = Scenario(seed=7)
    s = State.create(sc)
    ignite(s, sc.ignitions)
    grid = model.predict_grid(s, sc)
    assert grid.shape == (GRID_SIZE, GRID_SIZE)
    assert np.isfinite(grid).all()
    assert grid.min() >= 0.0 and grid.max() <= 1.0


# --- 4. Optimizer, strategy differentiation & validator tests ---


def _warm_state(seed: int = 7) -> tuple[Scenario, State]:
    sc = Scenario(seed=seed, wind_speed=6.0, wind_dir_deg=90.0)
    s = State.create(sc)
    ignite(s, sc.ignitions)
    for _ in range(12):
        spread_step(s, sc)
    return sc, s


def test_different_strategies_produce_different_action_plans() -> None:
    sc, s = _warm_state(7)
    rmap = heuristic_risk_map(s, sc)

    d_asset = TacticalDirective(
        based_on_state_version=3,
        based_on_tick=3,
        strategy=StrategyMode.ASSET_PROTECTION,
        weights=ObjectiveWeights(
            asset_protection=0.75, area_containment=0.2, resource_conservation=0.05
        ),
        priority_assets=["A_NORTH"],
        rationale="test asset defense",
    )
    d_head = TacticalDirective(
        based_on_state_version=3,
        based_on_tick=3,
        strategy=StrategyMode.HEAD_FIRE,
        weights=ObjectiveWeights(
            asset_protection=0.15, area_containment=0.75, resource_conservation=0.1
        ),
        rationale="test head attack",
    )
    p_asset = build_action_plan(
        s, sc, fleet(), d_asset, rmap, state_version=3, external_tick=3,
        asset_ids=["A_HUB", "A_NORTH", "A_SOUTH"],
    )
    p_head = build_action_plan(
        s, sc, fleet(), d_head, rmap, state_version=3, external_tick=3,
        asset_ids=["A_HUB", "A_NORTH", "A_SOUTH"],
    )
    t_asset = {(a.unit_id, a.target.row, a.target.col, a.task) for a in p_asset.assignments}
    t_head = {(a.unit_id, a.target.row, a.target.col, a.task) for a in p_head.assignments}
    assert t_asset != t_head


def test_validator_rejects_stale_and_incapable_actions() -> None:
    sc, s = _warm_state(7)
    units = fleet()

    # Stale state version
    stale_plan = ActionPlan(
        based_on_state_version=1,
        based_on_tick=1,
        valid_until_tick=5,
        directive_strategy=StrategyMode.HEAD_FIRE,
        directive_source="deterministic_fallback",
        assignments=[],
    )
    ok, errs = validate_action_plan(stale_plan, s, units, state_version=4, current_tick=4)
    assert not ok and any("Stale plan" in e for e in errs)

    # Aerial cannot build firebreak
    bad_cap_plan = ActionPlan(
        based_on_state_version=4,
        based_on_tick=4,
        valid_until_tick=6,
        directive_strategy=StrategyMode.HEAD_FIRE,
        directive_source="deterministic_fallback",
        assignments=[
            ActionAssignment(
                unit_id="A1",
                task=ActionTask.FIREBREAK,
                target=Coordinate(row=32, col=32),
                estimated_travel_ticks=5,
                resource_cost=18.0,
                priority_score=1.0,
                rationale="illegal capability test",
            )
        ],
    )
    ok2, errs2 = validate_action_plan(bad_cap_plan, s, units, state_version=4, current_tick=4)
    assert not ok2 and any("cannot perform task firebreak" in e for e in errs2)


def test_execute_action_plan_preserves_burned_cells() -> None:
    sc, s = _warm_state(7)
    burned_before = s.burned.copy()
    units = fleet()
    rmap = heuristic_risk_map(s, sc)
    d = TacticalDirective(
        based_on_state_version=1,
        based_on_tick=1,
        strategy=StrategyMode.ASSET_PROTECTION,
        weights=ObjectiveWeights(
            asset_protection=0.7, area_containment=0.2, resource_conservation=0.1
        ),
        rationale="invariant check",
    )
    plan = build_action_plan(s, sc, units, d, rmap, state_version=1, external_tick=1)
    execute_action_plan(s, units, plan, state_version=1, current_tick=1)
    assert np.all(s.burned[burned_before])
    assert s.burn.min() >= 0.0 and s.burn.max() <= 1.0
    assert s.suppression.min() >= 0.0 and s.suppression.max() <= 1.0


# --- 5. Adaption AI fault isolation, secret scrubbing & mission compiler ---


class _StubAdaptionClient(AdaptionClient):
    def __init__(self, response: str | Exception) -> None:
        super().__init__(
            AdaptionConfig(
                api_key="adp_super_secret_test_key_12345",
                base_url="https://example.invalid/v1",
                offline_mode=False,
            )
        )
        self._response = response

    def complete_json(self, system_prompt: str, user_payload: dict) -> str:
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def test_adaption_reasoner_handles_valid_malformed_stale_and_outage() -> None:
    sc, s = _warm_state(7)
    ctx = build_tactical_context(s, sc, fleet(), state_version=2, external_tick=2)

    # 1. Valid hosted response is accepted without fallback
    valid_json = json.dumps(
        {
            "based_on_state_version": 2,
            "based_on_tick": 2,
            "strategy": "asset_protection",
            "weights": {
                "asset_protection": 0.7,
                "area_containment": 0.2,
                "resource_conservation": 0.1,
            },
            "priority_sectors": ["S12"],
            "priority_assets": ["A0"],
            "priority_cells": [{"row": 32, "col": 50}],
            "planning_horizon_ticks": 3,
            "rationale": "Protect eastern hub under east wind.",
            "source": "adaption_hosted",
            "confidence": 0.88,
        }
    )
    tr_ok = TraceLogger(extra_secrets=["adp_super_secret_test_key_12345"])
    r_ok = TacticalReasoner(client=_StubAdaptionClient(valid_json), trace_logger=tr_ok)
    d_ok = r_ok.decide(ctx)
    assert d_ok.source == "adaption_hosted"
    assert d_ok.strategy == StrategyMode.ASSET_PROTECTION
    assert tr_ok.records[-1].accepted is True
    assert tr_ok.records[-1].fallback_used is False

    # 2. Malformed JSON triggers fallback and rejection log
    tr_bad = TraceLogger(extra_secrets=["adp_super_secret_test_key_12345"])
    r_bad = TacticalReasoner(client=_StubAdaptionClient("{not-json"), trace_logger=tr_bad)
    d_bad = r_bad.decide(ctx)
    assert d_bad.source == "deterministic_fallback"
    assert tr_bad.records[-1].accepted is False
    assert tr_bad.records[-1].fallback_used is True

    # 3. Stale directive rejected
    stale_obj = json.loads(valid_json)
    stale_obj["based_on_state_version"] = 999
    parsed, errs = parse_and_validate_directive(json.dumps(stale_obj), ctx)
    assert parsed is None and any("Stale directive" in e for e in errs)

    # 4. Network outage / timeout falls back cleanly without leaking API key
    tr_out = TraceLogger(extra_secrets=["adp_super_secret_test_key_12345"])
    r_out = TacticalReasoner(
        client=_StubAdaptionClient(AdaptionError("timeout adp_super_secret_test_key_12345")),
        trace_logger=tr_out,
    )
    d_out = r_out.decide(ctx)
    assert d_out.source == "deterministic_fallback"
    assert "adp_super_secret_test_key_12345" not in json.dumps(tr_out.to_list())


def test_secret_scrubber_redacts_keys() -> None:
    msg = "Authorization: Bearer mytoken1234567890 api_key=adp_abc123456789 sk-1234567890abcdef"
    clean = scrub_secrets(msg)
    assert "mytoken1234567890" not in clean
    assert "adp_abc123456789" not in clean
    assert "sk-1234567890abcdef" not in clean
    assert "<REDACTED>" in clean


def test_mission_brief_compiler_updates_validated_config() -> None:
    base = MissionConfig(seed=7, steps=16)
    compiler = MissionBriefCompiler(client=AdaptionClient(AdaptionConfig(offline_mode=True)))
    updated, delta, _ = compiler.compile(
        "Wind speed 8.5 west wind, moisture 0.18. Protect A_SOUTH and add asset A_TOWER at (18, 44). No aerial. Max 2 drops.",
        base,
    )
    assert updated.wind_speed == 8.5
    assert updated.wind_dir_deg == 270.0
    assert updated.moisture == 0.18
    assert "A_TOWER" in updated.asset_ids
    assert "aerial" in updated.objectives.restricted_kinds
    assert updated.objectives.max_active_drops_per_tick == 2
    assert delta.source == "deterministic_parser"


# --- 6. End-to-end reproducibility & mission adaptation ---


def test_end_to_end_reproducible_and_mission_demo() -> None:
    cfg = MissionConfig(seed=11, steps=16)
    offline = AdaptionClient(AdaptionConfig(offline_mode=True))
    m1, _, _ = run_policy_episode(cfg, "adaption_guided", client=offline)
    m2, _, _ = run_policy_episode(cfg, "adaption_guided", client=offline)
    assert m1["burned_cells"] == m2["burned_cells"]
    assert m1["asset_survival"] == m2["asset_survival"]
    assert m1["firebreaks_built"] == m2["firebreaks_built"]
    assert m1["mode"] == "offline_fallback"

    demo = run_mission_adaptation_demo(client=offline)
    assert demo["before_config"] != demo["after_config"]
    assert "A_CLINIC" in demo["after_config"]["asset_ids"]
    assert demo["before_strategies"] != demo["after_strategies"]
