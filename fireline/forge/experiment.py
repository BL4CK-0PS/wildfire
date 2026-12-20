"""Matched-scenario multi-policy experiment runner with optional process parallelism."""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .collector import ExperienceCollector
from .config import DatasetFormat, RewardConfig, RolloutConfig, SplitConfig
from .dataset_builder import export_dataset
from .dataset_splitter import split_dataset
from .dataset_validator import validate_experiences
from .metrics import aggregate_policy_metrics
from .policy_runner import ForgePolicyRunner
from .provenance import build_manifest, sha256_json
from .rollout import RolloutResult, run_rollout
from .scenario import ForgeScenario
from .storage import ForgeStore, write_json_atomic, write_jsonl_atomic


def _execute_single_task(
    args: tuple[dict[str, Any], str, dict[str, Any], dict[str, Any], str]
) -> dict[str, Any]:
    """Top-level picklable worker executing one (scenario, policy) rollout."""
    sc_dict, policy_name, rollout_dict, reward_dict, exp_id = args
    sc = ForgeScenario.model_validate(sc_dict)
    r_cfg = RolloutConfig.model_validate(rollout_dict)
    rew_cfg = RewardConfig.model_validate(reward_dict)
    runner = ForgePolicyRunner(policy_name)
    res = run_rollout(sc, runner, rollout_config=r_cfg, reward_config=rew_cfg, experiment_id=exp_id)
    return {
        "scenario_id": res.scenario_id,
        "policy_name": res.policy_name,
        "policy_version": res.policy_version,
        "seed": res.seed,
        "metrics": res.metrics,
        "experiences": [e.model_dump(mode="json") for e in res.experiences],
    }


@dataclass
class ExperimentSpec:
    experiment_id: str
    name: str
    scenarios: list[ForgeScenario]
    policies: list[str] = field(
        default_factory=lambda: ["freeburn", "greedy", "risk_aware", "adaption_guided"]
    )
    rollout_config: RolloutConfig = field(default_factory=RolloutConfig)
    reward_config: RewardConfig = field(default_factory=RewardConfig)
    split_config: SplitConfig = field(default_factory=SplitConfig)
    max_workers: int = 1
    output_dir: str = "artifacts/forge"
    resume: bool = False


class ExperimentRunner:
    """Runs matched-seed policy experiments, collects experiences, and writes audited artifacts."""

    def __init__(self, store: ForgeStore | None = None) -> None:
        self.store = store

    def run(self, spec: ExperimentSpec) -> dict[str, Any]:
        t0 = time.perf_counter()
        out = Path(spec.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        store = self.store or ForgeStore(out / "forge.sqlite3")
        owns_store = self.store is None

        exp_cfg = {
            "experiment_id": spec.experiment_id,
            "name": spec.name,
            "scenario_count": len(spec.scenarios),
            "policies": list(spec.policies),
            "rollout_config": spec.rollout_config.model_dump(mode="json"),
            "reward_config": spec.reward_config.model_dump(mode="json"),
            "split_config": spec.split_config.model_dump(mode="json"),
            "max_workers": spec.max_workers,
        }
        store.save_experiment(spec.experiment_id, spec.name, "running", exp_cfg)

        completed = store.completed_run_keys(spec.experiment_id) if spec.resume else set()
        tasks: list[tuple[dict[str, Any], str, dict[str, Any], dict[str, Any], str]] = []
        for sc in spec.scenarios:
            sc_dict = sc.model_dump(mode="json")
            for pol in spec.policies:
                if (sc.scenario_id, pol) in completed:
                    continue
                tasks.append(
                    (
                        sc_dict,
                        pol,
                        spec.rollout_config.model_dump(mode="json"),
                        spec.reward_config.model_dump(mode="json"),
                        spec.experiment_id,
                    )
                )

        episode_metrics: list[dict[str, Any]] = []
        collector = ExperienceCollector()

        try:
            if spec.max_workers > 1 and len(tasks) > 1:
                with ProcessPoolExecutor(max_workers=spec.max_workers) as pool:
                    results = list(pool.map(_execute_single_task, tasks))
            else:
                results = [_execute_single_task(t) for t in tasks]

            # Deterministic ordering regardless of worker completion order
            results.sort(key=lambda r: (r["scenario_id"], r["policy_name"]))
            for r in results:
                episode_metrics.append(r["metrics"])
                for exp in r["experiences"]:
                    collector.add_record(exp)
                run_id = hashlib.sha256(
                    f"{spec.experiment_id}|{r['scenario_id']}|{r['policy_name']}".encode()
                ).hexdigest()[:16]
                store.save_run(
                    run_id=run_id,
                    experiment_id=spec.experiment_id,
                    scenario_id=r["scenario_id"],
                    policy_name=r["policy_name"],
                    policy_version=r["policy_version"],
                    seed=r["seed"],
                    status="completed",
                    metrics=r["metrics"],
                )
        except Exception:
            store.save_experiment(spec.experiment_id, spec.name, "interrupted", exp_cfg)
            if owns_store:
                store.close()
            raise

        raw_sorted = collector.sorted_dicts()
        valid_records, quarantined, audit_report = validate_experiences(raw_sorted)
        splits, split_prov = split_dataset(valid_records, spec.split_config)
        agg = aggregate_policy_metrics(episode_metrics)

        # Persist artifacts atomically
        exp_dir = out / spec.experiment_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl_atomic(exp_dir / "experiences_raw.jsonl", valid_records)
        if quarantined:
            write_jsonl_atomic(exp_dir / "quarantined.jsonl", quarantined)
        write_json_atomic(exp_dir / "audit_report.json", audit_report)
        write_json_atomic(exp_dir / "split_provenance.json", split_prov)
        write_json_atomic(exp_dir / "episode_metrics.json", episode_metrics)
        write_json_atomic(exp_dir / "policy_summary.json", agg)

        # Export all 5 ML-ready dataset formats across splits
        ds_manifests: dict[str, Any] = {}
        for split_name, split_rows in splits.items():
            for fmt in (
                DatasetFormat.SUPERVISED_INSTRUCTION,
                DatasetFormat.OBSERVATION_ACTION,
                DatasetFormat.PREFERENCE,
                DatasetFormat.EVALUATION,
            ):
                p = exp_dir / f"{fmt.value}_{split_name}.jsonl"
                mf = export_dataset(split_rows, p, fmt=fmt, write_parquet=False)
                ds_manifests[f"{fmt.value}_{split_name}"] = mf
                store.save_dataset(
                    dataset_id=f"{spec.experiment_id}_{fmt.value}_{split_name}",
                    fmt=fmt.value,
                    path=str(p),
                    sha256=mf["sha256"],
                    record_count=mf["record_count"],
                    manifest=mf,
                )

        total_runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        summary = {
            "experiment_id": spec.experiment_id,
            "name": spec.name,
            "status": "completed",
            "scenario_count": len(spec.scenarios),
            "policies": list(spec.policies),
            "total_episodes": len(episode_metrics),
            "runtime_ms": total_runtime_ms,
            "collector_stats": collector.stats(),
            "audit_summary": {
                "total_records": audit_report["total_records"],
                "valid_records": audit_report["valid_records"],
                "quarantined_records": audit_report["quarantined_records"],
                "dataset_sha256": audit_report["dataset_sha256"],
            },
            "split_provenance": split_prov,
            "policy_summary": agg,
            "datasets": {k: {"count": v["record_count"], "sha256": v["sha256"]} for k, v in ds_manifests.items()},
            "output_dir": str(exp_dir),
            "manifest": build_manifest(
                artifact_kind="forge_experiment",
                record_count=len(valid_records),
                content_hash=sha256_json(agg),
                sources=[str(exp_dir / "experiences_raw.jsonl")],
            ),
        }
        write_json_atomic(exp_dir / "experiment_summary.json", summary)
        store.save_experiment(spec.experiment_id, spec.name, "completed", exp_cfg, summary)
        if owns_store:
            store.close()
        return summary
