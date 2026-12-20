"""Atomic versioned checkpoints with optimizer state & strict schema verification."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pydantic
import torch

from .action_encoder import action_schema_dict
from .config import ACTION_SCHEMA_VERSION, ADAPTIVE_SCHEMA_VERSION, STATE_SCHEMA_VERSION
from .network import MaskedActorCritic, resolve_device
from .state_encoder import StateEncoder


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    fd, tmp = tempfile.mkstemp(prefix=".adp_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=2, sort_keys=True))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def save_adaptive_checkpoint(
    checkpoint_dir: str | Path,
    *,
    model: MaskedActorCritic,
    optimizer: torch.optim.Optimizer | None,
    state_encoder: StateEncoder,
    model_id: str,
    ppo_config: dict[str, Any],
    reward_config: dict[str, Any],
    training_seed: int,
    dataset_hash: str,
    episode_count: int,
    update_count: int,
    train_metrics: dict[str, Any],
    val_metrics: dict[str, Any] | None = None,
    teacher_init_report: dict[str, Any] | None = None,
    is_champion: bool = False,
) -> Path:
    dest = Path(checkpoint_dir)
    if is_champion and (dest / "metadata.json").exists():
        raise RuntimeError(f"Refusing to overwrite existing champion checkpoint: {dest}")
    dest.mkdir(parents=True, exist_ok=True)

    weights_path = dest / "weights.pt"
    tmp_w = dest / ".weights.tmp"
    torch.save(model.state_dict(), tmp_w)
    os.replace(tmp_w, weights_path)

    opt_sha = None
    if optimizer is not None:
        opt_path = dest / "optimizer.pt"
        tmp_o = dest / ".opt.tmp"
        torch.save(optimizer.state_dict(), tmp_o)
        os.replace(tmp_o, opt_path)
        opt_sha = _sha256_file(opt_path)

    meta = {
        "schema_version": ADAPTIVE_SCHEMA_VERSION,
        "state_schema_version": STATE_SCHEMA_VERSION,
        "action_schema_version": ACTION_SCHEMA_VERSION,
        "model_id": model_id,
        "model_type": "MaskedActorCritic",
        "status": "champion" if is_champion else "candidate",
        "architecture": {
            "input_dim": model.input_dim,
            "hidden_dims": model.hidden_dims,
            "critic_hidden_dims": model.critic_hidden_dims,
            "action_dims": model.action_dims,
            "actor_arch": model.actor_arch,
            "parameter_count": model.parameter_count(),
        },
        "teacher_init": teacher_init_report,
        "state_encoder": state_encoder.to_dict(),
        "action_schema": action_schema_dict(),
        "ppo_config": ppo_config,
        "reward_config": reward_config,
        "training_seed": int(training_seed),
        "dataset_hash": dataset_hash,
        "episode_count": int(episode_count),
        "update_count": int(update_count),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "weights_sha256": _sha256_file(weights_path),
        "optimizer_sha256": opt_sha,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pydantic_version": pydantic.__version__,
        "git_commit": _git_commit(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(dest / "metadata.json", meta)
    return dest


def load_adaptive_checkpoint(
    checkpoint_dir: str | Path,
    *,
    device: str = "auto",
    load_optimizer: bool = False,
) -> tuple[MaskedActorCritic, StateEncoder, dict[str, Any], dict[str, Any] | None]:
    dest = Path(checkpoint_dir)
    meta_path = dest / "metadata.json"
    weights_path = dest / "weights.pt"
    if not meta_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Incomplete adaptive checkpoint at {dest}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema_version") != ADAPTIVE_SCHEMA_VERSION:
        raise ValueError(f"Adaptive schema mismatch: {meta.get('schema_version')} != {ADAPTIVE_SCHEMA_VERSION}")
    if meta.get("state_schema_version") != STATE_SCHEMA_VERSION:
        raise ValueError(f"State schema mismatch: {meta.get('state_schema_version')} != {STATE_SCHEMA_VERSION}")
    if meta.get("action_schema_version") != ACTION_SCHEMA_VERSION:
        raise ValueError(f"Action schema mismatch: {meta.get('action_schema_version')} != {ACTION_SCHEMA_VERSION}")

    actual_sha = _sha256_file(weights_path)
    if meta.get("weights_sha256") and actual_sha != meta["weights_sha256"]:
        raise ValueError("Adaptive checkpoint weights SHA-256 mismatch!")

    state_encoder = StateEncoder.from_dict(meta["state_encoder"])
    from .action_encoder import ACTION_DIMS

    arch = meta["architecture"]
    resolved = resolve_device(device)
    saved_dims = dict(arch["action_dims"])
    # Preserve canonical head insertion order so resumed Adam parameter indices always match!
    ordered_dims = {k: saved_dims[k] for k in ACTION_DIMS if k in saved_dims}
    for k, v in saved_dims.items():
        if k not in ordered_dims:
            ordered_dims[k] = v
    model = MaskedActorCritic(
        input_dim=int(arch["input_dim"]),
        hidden_dims=list(arch["hidden_dims"]),
        action_dims=ordered_dims,
        actor_arch=str(arch.get("actor_arch", "tanh")),
        critic_hidden_dims=list(arch["critic_hidden_dims"]) if arch.get("critic_hidden_dims") else None,
    ).to(resolved)
    sd = torch.load(weights_path, map_location=resolved, weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()

    opt_state = None
    if load_optimizer and (dest / "optimizer.pt").exists():
        opt_state = torch.load(dest / "optimizer.pt", map_location=resolved, weights_only=True)

    return model, state_encoder, meta, opt_state
