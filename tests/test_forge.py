"""Comprehensive tests for FIRELINE Forge v0.1."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fireline.contracts import Coordinate, MissionConfig, ObjectiveWeights, StrategyMode, TacticalDirective
from fireline.forge import (
    DatasetFormat,
    DifficultyLevel,
    ExperienceCollector,
    ExperimentRunner,
    ExperimentSpec,
    ForgePolicyRunner,
    ForgeStore,
    RewardConfig,
    RolloutConfig,
    ScenarioFamily,
    SplitConfig,
    compute_episode_reward,
    export_dataset,
    format_records,
    generate_scenario,
    generate_scenario_batch,
    mutate_scenario,
    read_jsonl,
    run_rollout,
    split_dataset,
    validate_experiences,
    validate_scenario,
    verify_no_leakage,
)
from fireline.forge.cli import main as forge_main
from fireline.forge.errors import DatasetLeakageError, ScenarioValidationError
from fireline.forge.scenario import FirebreakSegment, ForgeScenario


# --- 1. Scenario generation, validation & mutation ---


def test_scenario_reproducibility_and_15_families() -> None:
    assert len(list(ScenarioFamily)) == 15
    for fam in ScenarioFamily:
        s1 = generate_scenario(seed=42, family=fam, difficulty=DifficultyLevel.MEDIUM, steps=24)
        s2 = generate_scenario(seed=42, family=fam, difficulty=DifficultyLevel.MEDIUM, steps=24)
        assert s1.content_hash() == s2.content_hash()
        res = validate_scenario(s1)
        assert res.valid, f"{fam} invalid: {res.errors}"


def test_generate_1000_valid_unique_scenarios() -> None:
    batch = generate_scenario_batch(count=1000, base_seed=5000, steps=32)
    assert len(batch) == 1000
    hashes = {s.content_hash() for s in batch}
    assert len(hashes) == 1000
    families_seen = {s.family for s in batch}
    assert len(families_seen) == 15


def test_invalid_scenario_rejected() -> None:
    bad = ForgeScenario(
        mission=MissionConfig(
            scenario_id="bad_ign_on_asset",
            ignitions=[Coordinate(row=32, col=52)],
            assets=[Coordinate(row=32, col=52)],
            asset_ids=["A_HUB"],
        ),
        firebreaks=[FirebreakSegment(row=32, col=52, resistance=0.8)],
    )
    res = validate_scenario(bad)
    assert not res.valid
    assert len(res.errors) >= 2
    with pytest.raises(ScenarioValidationError):
        validate_scenario(bad, raise_on_error=True)


def test_scenario_mutation_reproducible_and_tracks_lineage() -> None:
    parent = generate_scenario(seed=10, family=ScenarioFamily.FIREBREAK_DEFENSE, steps=30)
    m1 = mutate_scenario(
        parent,
        mutation_seed=99,
        intensity="high",
        targets=["wind_speed", "wind_dir", "moisture", "firebreak_strength"],
        hard_case_bias=True,
    )
    m2 = mutate_scenario(
        parent,
        mutation_seed=99,
        intensity="high",
        targets=["wind_speed", "wind_dir", "moisture", "firebreak_strength"],
        hard_case_bias=True,
    )
    assert m1.content_hash() == m2.content_hash()
    assert m1.content_hash() != parent.content_hash()
    assert m1.mutation is not None
    assert m1.mutation.parent_scenario_id == parent.scenario_id
    assert m1.mutation.root_scenario_id == parent.root_scenario_id
    assert validate_scenario(m1).valid


# --- 2. Rollout determinism, policies & real kernel integration ---


def test_rollout_uses_real_kernel_and_is_deterministic() -> None:
    sc = generate_scenario(seed=7, family=ScenarioFamily.WIND_SHIFT, steps=14)
    r1 = run_rollout(sc, ForgePolicyRunner("risk_aware"), rollout_config=RolloutConfig(planning_interval=2, outcome_horizon_ticks=3, checkpoint_interval=5))
    r2 = run_rollout(sc, ForgePolicyRunner("risk_aware"), rollout_config=RolloutConfig(planning_interval=2, outcome_horizon_ticks=3, checkpoint_interval=5))
    assert r1.metrics["burned_area_ha"] == r2.metrics["burned_area_ha"]
    assert r1.metrics["total_utility"] == r2.metrics["total_utility"]
    assert len(r1.experiences) == len(r2.experiences)
    assert [e.experience_id for e in r1.experiences] == [e.experience_id for e in r2.experiences]
    assert len(r1.checkpoints) >= 1
    assert any(e.level == "decision" for e in r1.experiences)
    assert any(e.level == "episode" for e in r1.experiences)


def test_external_policy_adapter_executes_through_kernel() -> None:
    sc = generate_scenario(seed=13, family=ScenarioFamily.RESIDENTIAL_ASSET, steps=8)

    def custom_policy(ctx):
        return (
            TacticalDirective(
                based_on_state_version=ctx.state_version,
                based_on_tick=ctx.tick,
                strategy=StrategyMode.ASSET_PROTECTION,
                weights=ObjectiveWeights(asset_protection=0.7, area_containment=0.2, resource_conservation=0.1),
                rationale="External custom asset-protection adapter.",
                source="deterministic_fallback",
            ),
            None,
        )

    runner = ForgePolicyRunner("custom_ext", external_fn=custom_policy, policy_version="ext_0.1")
    res = run_rollout(sc, runner, rollout_config=RolloutConfig(planning_interval=2))
    assert res.policy_name == "custom_ext"
    assert res.metrics["ticks_executed"] >= 1


def test_reward_separates_hard_constraints_from_soft_utility() -> None:
    cfg = RewardConfig(max_rejected_actions_allowed=1, max_crew_hazard_intensity=1.0)
    ok = compute_episode_reward(
        burned_area_ha=50, lost_asset_priority=0, asset_survival_ratio=1.0,
        max_threat_exposure=0.2, containment_ratio=0.9, containment_tick=10,
        breach_count=0, water_consumed=40, resource_drops=2, travel_distance=20,
        rejected_actions=0, max_crew_hazard_seen=0.5, mission_completed=True, config=cfg,
    )
    bad = compute_episode_reward(
        burned_area_ha=50, lost_asset_priority=0, asset_survival_ratio=1.0,
        max_threat_exposure=0.2, containment_ratio=0.9, containment_tick=10,
        breach_count=0, water_consumed=40, resource_drops=2, travel_distance=20,
        rejected_actions=4, max_crew_hazard_seen=2.0, mission_completed=True, config=cfg,
    )
    assert not ok.hard_constraint_violated
    assert bad.hard_constraint_violated
    assert len(bad.hard_violations) == 2


# --- 3. Collection, validation, quarantine, export & leakage-safe split ---


def test_collector_validator_quarantine_and_formats(tmp_path: Path) -> None:
    sc = generate_scenario(seed=21, family=ScenarioFamily.BASELINE, steps=10)
    col = ExperienceCollector()
    for pol in ("freeburn", "greedy", "risk_aware"):
        col.add_rollout(run_rollout(sc, ForgePolicyRunner(pol), rollout_config=RolloutConfig(planning_interval=2)))

    # Duplicate check in collector
    dup_added = col.add_record(col.records[0])
    assert not dup_added
    assert col.duplicate_count == 1

    raw = col.sorted_dicts()
    # Inject bad records: duplicate, missing field, non-finite float
    corrupted = list(raw)
    corrupted.append(dict(raw[0]))
    missing = dict(raw[1])
    missing.pop("reward")
    corrupted.append(missing)
    nan_rec = dict(raw[2])
    nan_rec["reward"] = float("nan")
    corrupted.append(nan_rec)

    valid, quarantined, report = validate_experiences(corrupted)
    assert len(valid) == len(raw)
    assert len(quarantined) == 3
    assert report["duplicate_records"] == 1
    assert report["missing_value_records"] == 1
    assert report["error_categories"]["non_finite_value"] == 1

    # Freeburn must not be marked as supervised target
    sup = format_records(valid, DatasetFormat.SUPERVISED_INSTRUCTION)
    assert all(r["policy_name"] != "freeburn" for r in sup)
    assert all("You are FIRELINE Tactical Intelligence." in r["prompt"] for r in sup)

    prefs = format_records(valid, DatasetFormat.PREFERENCE)
    assert len(prefs) >= 1

    out_p = tmp_path / "sup.jsonl"
    mf = export_dataset(valid, out_p, fmt=DatasetFormat.SUPERVISED_INSTRUCTION, write_parquet=True)
    assert mf["record_count"] == len(sup)
    assert out_p.exists()


def test_split_prevents_parent_mutation_and_seed_leakage() -> None:
    base_scenarios = generate_scenario_batch(count=10, base_seed=200, steps=8)
    mutated = [mutate_scenario(base_scenarios[i], mutation_seed=900 + i, intensity="medium") for i in range(4)]
    col = ExperienceCollector()
    for sc in base_scenarios + mutated:
        col.add_rollout(run_rollout(sc, ForgePolicyRunner("risk_aware"), rollout_config=RolloutConfig(planning_interval=4)))

    valid = col.sorted_dicts()
    splits, prov = split_dataset(valid, SplitConfig(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, split_seed=42))
    assert prov["leakage_verified"] is True
    assert sum(len(v) for v in splits.values()) == len(valid)
    verify_no_leakage(splits, group_by="root_scenario")

    # Intentionally inject leakage and verify guard catches it
    leaked = {
        "train": [splits["train"][0]],
        "val": [splits["train"][0]],
        "test": splits["test"],
    }
    with pytest.raises(DatasetLeakageError):
        verify_no_leakage(leaked, group_by="root_scenario")


# --- 4. Experiment runner, storage integrity & CLI ---


def test_experiment_runner_and_sqlite_store(tmp_path: Path) -> None:
    scenarios = generate_scenario_batch(count=4, base_seed=300, steps=8)
    spec = ExperimentSpec(
        experiment_id="exp_test_001",
        name="unit_test_exp",
        scenarios=scenarios,
        policies=["freeburn", "greedy", "risk_aware"],
        rollout_config=RolloutConfig(planning_interval=2, outcome_horizon_ticks=2),
        output_dir=str(tmp_path),
    )
    summary = ExperimentRunner().run(spec)
    assert summary["status"] == "completed"
    assert summary["total_episodes"] == 12
    assert summary["split_provenance"]["leakage_verified"] is True
    assert (tmp_path / "exp_test_001" / "experiment_summary.json").exists()

    store = ForgeStore(tmp_path / "forge.sqlite3")
    try:
        exps = store.list_experiments()
        assert len(exps) == 1
        assert exps[0]["status"] == "completed"
        assert len(store.list_datasets()) == 12
    finally:
        store.close()


def test_cli_end_to_end(tmp_path: Path) -> None:
    sc_path = tmp_path / "sc.jsonl"
    exp_path = tmp_path / "exp.jsonl"
    ds_path = tmp_path / "ds.jsonl"
    assert forge_main(["scenarios", "--count", "3", "--seed", "77", "--steps", "8", "--out", str(sc_path)]) == 0
    assert forge_main(["validate-scenarios", "--input", str(sc_path)]) == 0
    assert forge_main(["collect", "--scenarios", str(sc_path), "--policies", "freeburn,risk_aware", "--out", str(exp_path)]) == 0
    assert forge_main(["validate-dataset", "--input", str(exp_path), "--report", str(tmp_path / "rep.json")]) == 0
    assert forge_main(["build-dataset", "--input", str(exp_path), "--format", "supervised_instruction", "--out", str(ds_path)]) == 0
    assert forge_main(["split-dataset", "--input", str(exp_path), "--out-dir", str(tmp_path / "splits")]) == 0
    assert forge_main(["inspect", "--input", str(ds_path), "--limit", "1"]) == 0
    rows = read_jsonl(ds_path)
    assert len(rows) >= 1
    assert json.loads(rows[0]["completion"])["strategy"]
