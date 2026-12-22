"""FIRELINE Forge v0.1 — Simulation-driven scenario & tactical experience engine."""

from .config import (
    DATASET_SCHEMA_VERSION,
    DatasetFormat,
    DifficultyLevel,
    EXPERIENCE_SCHEMA_VERSION,
    FORGE_SCHEMA_VERSION,
    ForgeConfig,
    MUTATION_VERSION,
    RewardConfig,
    RolloutConfig,
    SCENARIO_VERSION,
    ScenarioFamily,
    SplitConfig,
)
from .scenario import (
    FirebreakSegment,
    ForgeScenario,
    MutationProvenance,
    ResourceSpec,
    TerrainSpec,
    WindShiftEvent,
)
from .scenario_generator import generate_scenario, generate_scenario_batch
from .scenario_mutator import mutate_scenario
from .scenario_validator import ScenarioValidationResult, validate_scenario
from .observation_builder import ForgeObservation, build_forge_observation
from .policy_runner import ForgePolicyRunner, POLICY_VERSIONS, PolicyDecision
from .rollout import RolloutResult, run_rollout
from .reward import RewardBreakdown, compute_decision_reward, compute_episode_reward
from .experience import ActionRecord, ExperienceProvenance, ExperienceRecord, ValidationOutcome
from .collector import ExperienceCollector
from .dataset_validator import validate_experiences
from .dataset_splitter import split_dataset, verify_no_leakage
from .dataset_builder import export_dataset, format_records, parquet_available
from .experiment import ExperimentRunner, ExperimentSpec
from .metrics import aggregate_policy_metrics, summarize_values
from .storage import ForgeStore, read_jsonl, write_json_atomic, write_jsonl_atomic

__all__ = [
    "FORGE_SCHEMA_VERSION",
    "SCENARIO_VERSION",
    "EXPERIENCE_SCHEMA_VERSION",
    "DATASET_SCHEMA_VERSION",
    "MUTATION_VERSION",
    "ScenarioFamily",
    "DifficultyLevel",
    "DatasetFormat",
    "RewardConfig",
    "SplitConfig",
    "RolloutConfig",
    "ForgeConfig",
    "WindShiftEvent",
    "FirebreakSegment",
    "ResourceSpec",
    "MutationProvenance",
    "TerrainSpec",
    "ForgeScenario",
    "ScenarioValidationResult",
    "validate_scenario",
    "generate_scenario",
    "generate_scenario_batch",
    "mutate_scenario",
    "ForgeObservation",
    "build_forge_observation",
    "POLICY_VERSIONS",
    "PolicyDecision",
    "ForgePolicyRunner",
    "RolloutResult",
    "run_rollout",
    "RewardBreakdown",
    "compute_episode_reward",
    "compute_decision_reward",
    "ActionRecord",
    "ValidationOutcome",
    "ExperienceProvenance",
    "ExperienceRecord",
    "ExperienceCollector",
    "validate_experiences",
    "split_dataset",
    "verify_no_leakage",
    "format_records",
    "export_dataset",
    "parquet_available",
    "ExperimentSpec",
    "ExperimentRunner",
    "summarize_values",
    "aggregate_policy_metrics",
    "ForgeStore",
    "write_json_atomic",
    "write_jsonl_atomic",
    "read_jsonl",
]
