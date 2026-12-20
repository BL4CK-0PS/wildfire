"""Safe, versioned model checkpoints (weights_only=True + JSON metadata manifest)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pydantic
import torch

from .config import FOUNDRY_SCHEMA_VERSION, ModelConfig
from .errors import CheckpointError
from .feature_encoder import FEATURE_DIM, FeatureEncoder
from .model import TacticalPolicyMLP, resolve_device
from .target_encoder import HEAD_SIZES, TargetEncoder


def _git_commit_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint(
    checkpoint_dir: str | Path,
    *,
    model: TacticalPolicyMLP,
    feature_encoder: FeatureEncoder,
    model_id: str,
    model_version: str,
    teacher_policy: str,
    dataset_id: str,
    dataset_sha256: str,
    training_config: dict[str, Any],
    training_seed: int,
    epochs_ran: int,
    best_epoch: int,
    val_metrics: dict[str, Any],
    is_champion: bool = False,
) -> Path:
    """Save state_dict weights + JSON metadata (never overwrites a champion directory blindly)."""
    dest = Path(checkpoint_dir)
    if is_champion and (dest / "metadata.json").exists():
        raise CheckpointError(f"Refusing to overwrite existing champion checkpoint at {dest}")
    dest.mkdir(parents=True, exist_ok=True)

    weights_path = dest / "weights.pt"
    torch.save(model.state_dict(), weights_path)

    meta = {
        "schema_version": FOUNDRY_SCHEMA_VERSION,
        "model_id": model_id,
        "model_version": model_version,
        "model_type": "TacticalPolicyMLP",
        "status": "champion" if is_champion else "candidate",
        "architecture": {
            "input_dim": model.input_dim,
            "hidden_dims": list(model.config.hidden_dims),
            "dropout": model.config.dropout,
            "use_layer_norm": model.config.use_layer_norm,
            "head_sizes": model.head_sizes,
            "parameter_count": model.parameter_count(),
        },
        "feature_encoder": feature_encoder.to_dict(),
        "target_encoder": TargetEncoder.config_dict(),
        "teacher_policy": teacher_policy,
        "dataset_id": dataset_id,
        "dataset_sha256": dataset_sha256,
        "training_config": training_config,
        "training_seed": int(training_seed),
        "epochs_ran": int(epochs_ran),
        "best_epoch": int(best_epoch),
        "val_metrics": val_metrics,
        "weights_sha256": _sha256_file(weights_path),
        "dependencies": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pydantic": pydantic.__version__,
        },
        "git_commit": _git_commit_short(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (dest / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return dest


def load_checkpoint(
    checkpoint_dir: str | Path,
    *,
    device: str = "auto",
) -> tuple[TacticalPolicyMLP, FeatureEncoder, dict[str, Any]]:
    """Safely load checkpoint using weights_only=True and full integrity validation."""
    dest = Path(checkpoint_dir)
    meta_path = dest / "metadata.json"
    weights_path = dest / "weights.pt"
    if not meta_path.exists() or not weights_path.exists():
        raise CheckpointError(f"Incomplete checkpoint at {dest}: missing metadata.json or weights.pt")

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CheckpointError(f"Corrupted metadata.json at {dest}: {exc}") from exc

    if meta.get("model_type") != "TacticalPolicyMLP":
        raise CheckpointError(f"Unsupported model_type: {meta.get('model_type')}")
    if meta.get("schema_version") != FOUNDRY_SCHEMA_VERSION:
        raise CheckpointError(
            f"Checkpoint schema_version {meta.get('schema_version')} != {FOUNDRY_SCHEMA_VERSION}"
        )

    expected_sha = meta.get("weights_sha256")
    actual_sha = _sha256_file(weights_path)
    if expected_sha and actual_sha != expected_sha:
        raise CheckpointError(
            f"Checkpoint weights SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )

    arch = meta.get("architecture") or {}
    if int(arch.get("input_dim", -1)) != FEATURE_DIM:
        raise CheckpointError(f"input_dim mismatch: {arch.get('input_dim')} != {FEATURE_DIM}")
    if arch.get("head_sizes") != HEAD_SIZES:
        raise CheckpointError(f"head_sizes mismatch: {arch.get('head_sizes')} != {HEAD_SIZES}")

    encoder = FeatureEncoder.from_dict(meta["feature_encoder"])
    m_cfg = ModelConfig(
        hidden_dims=list(arch["hidden_dims"]),
        dropout=float(arch["dropout"]),
        use_layer_norm=bool(arch["use_layer_norm"]),
    )
    resolved = resolve_device(device)
    model = TacticalPolicyMLP(input_dim=FEATURE_DIM, config=m_cfg, head_sizes=HEAD_SIZES).to(resolved)

    try:
        state_dict = torch.load(weights_path, map_location=resolved, weights_only=True)
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise CheckpointError(f"Safe weight loading failed at {dest}: {exc}") from exc

    model.eval()
    return model, encoder, meta
