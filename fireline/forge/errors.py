"""Typed exceptions for FIRELINE Forge v0.1."""

from __future__ import annotations


class ForgeError(Exception):
    """Base error for all Forge operations."""


class ScenarioValidationError(ForgeError):
    """Raised when a ForgeScenario fails validation before simulation."""

    def __init__(self, errors: list[str], scenario_id: str = "") -> None:
        self.errors = list(errors)
        self.scenario_id = scenario_id
        prefix = f"[{scenario_id}] " if scenario_id else ""
        super().__init__(f"{prefix}Scenario validation failed: " + "; ".join(self.errors))


class MutationError(ForgeError):
    """Raised when a requested scenario mutation cannot preserve constraints."""


class ExperienceValidationError(ForgeError):
    """Raised when an experience record fails schema or consistency checks."""


class DatasetLeakageError(ForgeError):
    """Raised when train/val/test split invariants are violated."""


class StorageError(ForgeError):
    """Raised when atomic persistence or SQLite metadata operations fail."""


class PolicyError(ForgeError):
    """Raised when a policy adapter fails invalidly outside safe fallback handling."""
