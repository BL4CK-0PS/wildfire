"""Bridge from trained Foundry (supervised MLP) and Adaptive (PPO) checkpoints to live runs.

Checkpoint resolution order (first hit wins), per family:
  1. explicit environment variable (``FIRELINE_FOUNDRY_CHECKPOINT`` / ``FIRELINE_ADAPTIVE_CHECKPOINT``)
  2. the registry ``champion`` row in ``FIRELINE_FORGE_DB`` (default ``artifacts/forge/forge.sqlite3``)
  3. the newest checkpoint directory under ``artifacts/<family>/checkpoints`` (flagged ``unpromoted``)

A learned policy is never presented as a promoted champion unless the registry says so:
``resolve_*`` returns a ``PolicySource`` whose ``promoted`` flag is the honest answer.
PyTorch is imported lazily so the rest of the API works without it.
"""

from __future__ import annotations

import copy
import logging
import os
import sqlite3
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

FOUNDRY_POLICY = "foundry_learned"
ADAPTIVE_POLICY = "adaptive_ppo"
LEARNED_POLICIES: frozenset[str] = frozenset({FOUNDRY_POLICY, ADAPTIVE_POLICY})

_REQUIRED_FILES = ("metadata.json", "weights.pt")


@dataclass(frozen=True)
class PolicySource:
    """Where a learned policy's weights come from and whether they were promoted."""

    policy: str
    available: bool
    checkpoint: str | None
    model_id: str | None
    origin: str  # env | registry_champion | latest_checkpoint | none
    promoted: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _repo_root() -> Path:
    return Path(os.environ.get("FIRELINE_ARTIFACTS_ROOT") or Path.cwd())


def _forge_db() -> Path:
    return Path(os.environ.get("FIRELINE_FORGE_DB") or _repo_root() / "artifacts" / "forge" / "forge.sqlite3")


def _valid_checkpoint(path: Path) -> bool:
    return path.is_dir() and all((path / f).is_file() for f in _REQUIRED_FILES)


def _registry_champion(table: str) -> tuple[str, str] | None:
    """Return (model_id, checkpoint_path) of the champion row, read-only; never creates the DB."""
    db = _forge_db()
    if not db.is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    try:
        row = conn.execute(
            f"SELECT model_id, checkpoint_path FROM {table} WHERE status='champion' "  # noqa: S608 - fixed table names
            "ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        return (str(row[0]), str(row[1])) if row else None
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def _latest_checkpoint(family: str) -> Path | None:
    root = _repo_root() / "artifacts" / family / "checkpoints"
    if not root.is_dir():
        return None
    candidates = [p for p in root.iterdir() if _valid_checkpoint(p)]
    if not candidates:
        return None
    return max(candidates, key=lambda p: (p / "metadata.json").stat().st_mtime)


def _resolve(policy: str, env_var: str, table: str, family: str) -> PolicySource:
    env = (os.environ.get(env_var) or "").strip()
    if env:
        path = Path(env)
        if _valid_checkpoint(path):
            return PolicySource(policy, True, str(path), path.name, "env", False,
                                f"{env_var} override (promotion status unknown)")
        return PolicySource(policy, False, str(path), None, "env", False,
                            f"{env_var} does not point at a valid checkpoint directory")
    champ = _registry_champion(table)
    if champ is not None:
        model_id, ckpt = champ
        path = Path(ckpt) if Path(ckpt).is_absolute() else _repo_root() / ckpt
        if _valid_checkpoint(path):
            return PolicySource(policy, True, str(path), model_id, "registry_champion", True,
                                "promoted champion from registry")
        logger.warning("Registry champion %s has no valid checkpoint at %s", model_id, path)
    latest = _latest_checkpoint(family)
    if latest is not None:
        return PolicySource(policy, True, str(latest), latest.name, "latest_checkpoint", False,
                            "no promoted champion; newest local checkpoint (unpromoted candidate)")
    return PolicySource(policy, False, None, None, "none", False, f"no {family} checkpoint found")


def resolve_foundry_source() -> PolicySource:
    return _resolve(FOUNDRY_POLICY, "FIRELINE_FOUNDRY_CHECKPOINT", "foundry_models", "foundry")


def resolve_adaptive_source() -> PolicySource:
    return _resolve(ADAPTIVE_POLICY, "FIRELINE_ADAPTIVE_CHECKPOINT", "adaptive_models", "adaptive")


def resolve_source(policy: str) -> PolicySource:
    if policy == FOUNDRY_POLICY:
        return resolve_foundry_source()
    if policy == ADAPTIVE_POLICY:
        return resolve_adaptive_source()
    raise ValueError(f"{policy!r} is not a learned policy")


def torch_available() -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


_CACHE: dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()


def load_learned_adapter(policy: str) -> Any:
    """Load (once per checkpoint) the inference adapter for ``policy``.

    Raises ``RuntimeError`` with an actionable message when torch or a checkpoint is missing.
    Adapters expose ``decide(obs, ro_state, scenario, forge_scenario, risk_map)``.
    """
    source = resolve_source(policy)
    if not source.available or source.checkpoint is None:
        raise RuntimeError(f"{policy} unavailable: {source.detail}")
    if not torch_available():
        raise RuntimeError(f"{policy} unavailable: PyTorch is not installed")
    key = f"{policy}:{source.checkpoint}"
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is None:
            cached = _build_adapter(policy, source.checkpoint)
            _CACHE[key] = cached
    # Per-run shallow copy: shares the loaded torch model, owns its counters/logs.
    run_adapter = copy.copy(cached)
    run_adapter.fallback_count = 0
    run_adapter.decision_count = 0
    if hasattr(run_adapter, "prediction_log"):
        run_adapter.prediction_log = []
    if hasattr(run_adapter, "latencies_ms"):
        run_adapter.latencies_ms = []
    return run_adapter


def _build_adapter(policy: str, checkpoint: str) -> Any:
    if policy == FOUNDRY_POLICY:
        from ..foundry.inference import FoundryInferenceEngine
        from ..foundry.policy_adapter import FoundryPolicyAdapter

        return FoundryPolicyAdapter(
            FoundryInferenceEngine(checkpoint, device="cpu"), policy_name=FOUNDRY_POLICY
        )
    from ..adaptive.inference import AdaptiveInferenceAdapter

    return AdaptiveInferenceAdapter(checkpoint, device="cpu", policy_name=ADAPTIVE_POLICY)


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()
