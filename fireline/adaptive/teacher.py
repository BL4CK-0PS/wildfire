"""Verified Foundry-to-PPO actor behavioral-cloning initialization & teacher KL loss."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..foundry.config import ModelConfig
from ..foundry.feature_encoder import FEATURE_NAMES as FOUNDRY_FEATURES, FeatureEncoder
from ..foundry.model import TacticalPolicyMLP
from ..foundry.target_encoder import (
    SECTORS as FOUNDRY_SECTORS,
    STRATEGIES as FOUNDRY_STRATEGIES,
    TASKS as FOUNDRY_TASKS,
)
from .action_encoder import SECTORS, STRATEGIES, TASKS
from .network import MaskedActorCritic
from .state_encoder import StateEncoder

# Verified 1-to-1 semantic mapping from Foundry teacher heads -> PPO actor heads
TEACHER_TO_ACTOR_HEADS: dict[str, str] = {
    "strategy": "strategy",
    "primary_sector": "sector",
    "primary_task": "task",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_foundry_teacher(
    checkpoint_dir: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[TacticalPolicyMLP, FeatureEncoder, dict[str, Any]]:
    """Safely load a frozen Foundry teacher checkpoint and validate schema compatibility."""
    ckpt = Path(checkpoint_dir)
    meta_path = ckpt / "metadata.json"
    weights_path = ckpt / "weights.pt"
    if not meta_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Incomplete Foundry teacher checkpoint at {ckpt}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_sha = _sha256_file(weights_path)
    expected_sha = meta.get("weights_sha256")
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"Foundry teacher SHA-256 mismatch at {ckpt}: {actual_sha} != {expected_sha}"
        )

    fe_meta = meta["feature_encoder"]
    if list(fe_meta.get("feature_names", [])) != list(FOUNDRY_FEATURES):
        raise ValueError("Foundry teacher feature_names do not match adaptive StateEncoder order.")
    if list(FOUNDRY_STRATEGIES) != list(STRATEGIES):
        raise ValueError("Strategy label order mismatch between Foundry and Adaptive.")
    if list(FOUNDRY_SECTORS) != list(SECTORS):
        raise ValueError("Sector label order mismatch between Foundry and Adaptive.")
    if list(FOUNDRY_TASKS) != list(TASKS):
        raise ValueError("Task label order mismatch between Foundry and Adaptive.")

    arch = meta["architecture"]
    if not bool(arch.get("use_layer_norm", False)):
        raise ValueError(
            "Foundry teacher must use LayerNorm+GELU for exact actor transfer "
            f"(got use_layer_norm={arch.get('use_layer_norm')})."
        )

    m_cfg = ModelConfig(
        hidden_dims=list(arch["hidden_dims"]),
        dropout=float(arch.get("dropout", 0.0)),
        use_layer_norm=bool(arch.get("use_layer_norm", True)),
    )
    teacher = TacticalPolicyMLP(
        input_dim=int(arch["input_dim"]),
        config=m_cfg,
        head_sizes=dict(arch["head_sizes"]),
    ).to(device)
    sd = torch.load(weights_path, map_location=device, weights_only=True)
    teacher.load_state_dict(sd, strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    encoder = FeatureEncoder.from_dict(fe_meta)
    meta = dict(meta)
    meta["_verified_weights_sha256"] = actual_sha
    return teacher, encoder, meta


def transfer_foundry_to_actor(
    model: MaskedActorCritic,
    teacher_dir: str | Path,
    state_encoder: StateEncoder,
    *,
    device: torch.device | str = "cpu",
    sample_raw_obs: np.ndarray | None = None,
    balanced_resource_bias: tuple[float, float, float] = (-0.25, 0.50, -0.25),
) -> tuple[TacticalPolicyMLP, dict[str, Any]]:
    """Transfer ONLY verified compatible Foundry weights into a matching PPO actor.

    Raises ValueError on any architectural, shape, feature, or logit-parity mismatch.
    Never modifies the source Foundry checkpoint.
    """
    if model.actor_arch != "foundry_ln_gelu":
        raise ValueError(
            f"Incompatible PPO actor_arch='{model.actor_arch}' for Foundry transfer. "
            "Expected actor_arch='foundry_ln_gelu' (Linear -> LayerNorm -> GELU)."
        )

    teacher, t_encoder, t_meta = load_foundry_teacher(teacher_dir, device=device)
    t_arch = t_meta["architecture"]
    if model.input_dim != teacher.input_dim:
        raise ValueError(f"input_dim mismatch: student={model.input_dim} vs teacher={teacher.input_dim}")
    if list(model.hidden_dims) != list(t_arch["hidden_dims"]):
        raise ValueError(
            f"hidden_dims mismatch: student={model.hidden_dims} vs teacher={t_arch['hidden_dims']}"
        )

    # Copy teacher normalization stats into PPO StateEncoder so input scaling matches identically
    state_encoder._inner = FeatureEncoder.from_dict(t_encoder.to_dict())

    transferred: list[dict[str, Any]] = []
    # Match Linear and LayerNorm modules in exact forward order (skip Dropout & GELU)
    t_param_layers = [m for m in teacher.backbone if isinstance(m, (nn.Linear, nn.LayerNorm))]
    s_param_layers = [m for m in model.actor_net if isinstance(m, (nn.Linear, nn.LayerNorm))]
    if len(t_param_layers) != len(s_param_layers):
        raise ValueError(
            f"Backbone layer count mismatch: teacher={len(t_param_layers)} vs student={len(s_param_layers)}"
        )

    with torch.no_grad():
        for i, (tl, sl) in enumerate(zip(t_param_layers, s_param_layers)):
            if type(tl) is not type(sl):
                raise ValueError(f"Layer {i} type mismatch: teacher={type(tl)} vs student={type(sl)}")
            if tl.weight.shape != sl.weight.shape or tl.bias.shape != sl.bias.shape:
                raise ValueError(
                    f"Layer {i} shape mismatch: teacher={tuple(tl.weight.shape)} vs student={tuple(sl.weight.shape)}"
                )
            sl.weight.copy_(tl.weight)
            sl.bias.copy_(tl.bias)
            transferred.append(
                {
                    "source": f"backbone.{type(tl).__name__}[{i}]",
                    "target": f"actor_net.{type(sl).__name__}[{i}]",
                    "shape": list(sl.weight.shape),
                }
            )

        for t_head_name, s_head_name in TEACHER_TO_ACTOR_HEADS.items():
            if t_head_name not in teacher.heads or s_head_name not in model.actor_heads:
                raise ValueError(f"Missing mapped head: {t_head_name} -> {s_head_name}")
            th = teacher.heads[t_head_name]
            sh = model.actor_heads[s_head_name]
            if th.weight.shape != sh.weight.shape or th.bias.shape != sh.bias.shape:
                raise ValueError(
                    f"Head shape mismatch {t_head_name}->{s_head_name}: "
                    f"{tuple(th.weight.shape)} vs {tuple(sh.weight.shape)}"
                )
            sh.weight.copy_(th.weight)
            sh.bias.copy_(th.bias)
            transferred.append(
                {
                    "source": f"heads.{t_head_name}",
                    "target": f"actor_heads.{s_head_name}",
                    "shape": list(sh.weight.shape),
                }
            )

        # Initialize PPO-only `resource_mode` head gently toward "balanced" (matches risk_aware drop budget)
        if "resource_mode" in model.actor_heads:
            rm_head = model.actor_heads["resource_mode"]
            nn.init.orthogonal_(rm_head.weight, gain=0.01)
            rm_head.bias.copy_(torch.tensor(balanced_resource_bias, device=rm_head.bias.device, dtype=torch.float32))

    # Numerical logit-parity verification on identical observations
    teacher.eval()
    model.eval()
    if sample_raw_obs is not None and len(sample_raw_obs) > 0:
        x_np = t_encoder.transform(sample_raw_obs.astype(np.float32))
    else:
        rng = np.random.default_rng(0)
        x_np = np.clip(rng.standard_normal((16, model.input_dim)), -3.0, 3.0).astype(np.float32)
    x_t = torch.from_numpy(x_np).to(device)

    max_abs_diffs: dict[str, float] = {}
    agreements: dict[str, float] = {}
    with torch.no_grad():
        t_out = teacher(x_t)
        s_feat = model.actor_net(x_t)
        for t_head_name, s_head_name in TEACHER_TO_ACTOR_HEADS.items():
            t_logits = t_out[t_head_name]
            s_logits = model.actor_heads[s_head_name](s_feat)
            diff = float((t_logits - s_logits).abs().max().item())
            agree = float((t_logits.argmax(dim=-1) == s_logits.argmax(dim=-1)).float().mean().item())
            max_abs_diffs[s_head_name] = diff
            agreements[s_head_name] = agree
            if diff > 1e-4:
                raise ValueError(
                    f"Teacher-student logit parity check FAILED for head '{s_head_name}': max_abs_diff={diff}"
                )

    report = {
        "teacher_checkpoint": str(teacher_dir),
        "teacher_model_id": t_meta.get("model_id", "unknown"),
        "teacher_weights_sha256": t_meta["_verified_weights_sha256"],
        "actor_arch": model.actor_arch,
        "hidden_dims": list(model.hidden_dims),
        "input_dim": model.input_dim,
        "transferred_layers": transferred,
        "excluded_teacher_heads": sorted(set(teacher.heads.keys()) - set(TEACHER_TO_ACTOR_HEADS.keys())),
        "freshly_initialized_ppo_modules": [
            "actor_heads.resource_mode (balanced bias)",
            "critic_net",
            "value_head",
        ],
        "balanced_resource_bias": list(balanced_resource_bias),
        "parity_check_samples": int(x_np.shape[0]),
        "max_abs_logit_diff": max_abs_diffs,
        "prediction_agreement": agreements,
        "normalization_copied_from_teacher": True,
    }
    return teacher, report


def teacher_kl_loss(
    model: MaskedActorCritic,
    teacher: nn.Module,
    obs_t: torch.Tensor,
    masks_t: dict[str, torch.Tensor],
    *,
    heads: list[str] | None = None,
) -> torch.Tensor:
    """Masked KL(teacher || student) over shared tactical heads (supports Foundry & Adaptive teachers)."""
    s_feat = model.actor_net(obs_t)
    losses: list[torch.Tensor] = []
    if isinstance(teacher, MaskedActorCritic):
        with torch.no_grad():
            t_feat = teacher.actor_net(obs_t)
            t_logits_map = {h: teacher.actor_heads[h](t_feat) for h in teacher.actor_heads}
        use_heads = heads if heads is not None else [h for h in model.actor_heads if h in t_logits_map]
        for h in use_heads:
            mask = masks_t[h].bool()
            empty = ~mask.any(dim=-1)
            if empty.any():
                mask = mask.clone()
                mask[empty] = True
            t_logits = t_logits_map[h].masked_fill(~mask, -1e9)
            s_logits = model.actor_heads[h](s_feat).masked_fill(~mask, -1e9)
            losses.append(F.kl_div(F.log_softmax(s_logits, dim=-1), F.softmax(t_logits, dim=-1), reduction="batchmean"))
    else:
        with torch.no_grad():
            t_out = teacher(obs_t)
        head_items = [
            (th, sh)
            for th, sh in TEACHER_TO_ACTOR_HEADS.items()
            if heads is None or sh in heads
        ]
        for t_head_name, s_head_name in head_items:
            mask = masks_t[s_head_name].bool()
            empty = ~mask.any(dim=-1)
            if empty.any():
                mask = mask.clone()
                mask[empty] = True
            t_logits = t_out[t_head_name].masked_fill(~mask, -1e9)
            s_logits = model.actor_heads[s_head_name](s_feat).masked_fill(~mask, -1e9)
            losses.append(F.kl_div(F.log_softmax(s_logits, dim=-1), F.softmax(t_logits, dim=-1), reduction="batchmean"))
    return torch.stack(losses).mean()


def is_adaptive_teacher_checkpoint(checkpoint_dir: str | Path) -> bool:
    meta_path = Path(checkpoint_dir) / "metadata.json"
    if not meta_path.exists():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return meta.get("model_type") == "MaskedActorCritic"


def transfer_adaptive_actor_to_actor(
    model: MaskedActorCritic,
    teacher_dir: str | Path,
    state_encoder: StateEncoder,
    *,
    device: torch.device | str = "cpu",
    sample_raw_obs: np.ndarray | None = None,
) -> tuple[MaskedActorCritic, dict[str, Any]]:
    """Transfer ONLY actor trunk + heads + StateEncoder from a prior Adaptive checkpoint.

    Leaves the student's critic_net and value_head completely untouched so a wider
    or freshly initialized critic can be trained without overwriting.
    """
    from .checkpoint import load_adaptive_checkpoint

    teacher, t_encoder, t_meta, _ = load_adaptive_checkpoint(teacher_dir, device=str(device))
    for p in teacher.parameters():
        p.requires_grad_(False)
    if model.actor_arch != teacher.actor_arch:
        raise ValueError(
            f"actor_arch mismatch: student='{model.actor_arch}' vs teacher='{teacher.actor_arch}'"
        )
    if model.input_dim != teacher.input_dim or list(model.hidden_dims) != list(teacher.hidden_dims):
        raise ValueError("Student/teacher actor trunk dimensions do not match.")
    if dict(model.action_dims) != dict(teacher.action_dims):
        raise ValueError(f"action_dims mismatch: {model.action_dims} vs {teacher.action_dims}")

    # Copy exact encoder normalization stats from teacher
    assert t_encoder._inner is not None
    state_encoder._inner = FeatureEncoder.from_dict(t_encoder._inner.to_dict())

    transferred: list[dict[str, Any]] = []
    with torch.no_grad():
        model.actor_net.load_state_dict(teacher.actor_net.state_dict(), strict=True)
        for name in model.actor_heads:
            model.actor_heads[name].load_state_dict(teacher.actor_heads[name].state_dict(), strict=True)
            transferred.append(
                {
                    "source": f"actor_heads.{name}",
                    "target": f"actor_heads.{name}",
                    "shape": list(model.actor_heads[name].weight.shape),
                }
            )

    if sample_raw_obs is not None and len(sample_raw_obs) > 0:
        x_np = t_encoder._inner.transform(sample_raw_obs.astype(np.float32))
    else:
        x_np = np.clip(np.random.default_rng(0).standard_normal((16, model.input_dim)), -3.0, 3.0).astype(np.float32)
    x_t = torch.from_numpy(x_np).to(device)
    model.eval()
    teacher.eval()
    max_abs_diffs: dict[str, float] = {}
    agreements: dict[str, float] = {}
    with torch.no_grad():
        tf, sf = teacher.actor_net(x_t), model.actor_net(x_t)
        for h in model.actor_heads:
            tl = teacher.actor_heads[h](tf)
            sl = model.actor_heads[h](sf)
            diff = float((tl - sl).abs().max().item())
            max_abs_diffs[h] = diff
            agreements[h] = float((tl.argmax(dim=-1) == sl.argmax(dim=-1)).float().mean().item())
            if diff > 1e-4:
                raise ValueError(f"Adaptive actor transfer parity check failed on '{h}': diff={diff}")

    report = {
        "teacher_checkpoint": str(teacher_dir),
        "teacher_model_id": t_meta.get("model_id", "unknown"),
        "teacher_type": "MaskedActorCritic",
        "teacher_weights_sha256": t_meta.get("weights_sha256", "unknown"),
        "actor_arch": model.actor_arch,
        "hidden_dims": list(model.hidden_dims),
        "student_critic_hidden_dims": list(model.critic_hidden_dims),
        "transferred_layers": [{"source": "actor_net", "target": "actor_net", "shape": list(model.hidden_dims)}] + transferred,
        "excluded_teacher_heads": ["critic_net (preserved student)", "value_head (preserved student)"],
        "parity_check_samples": int(x_np.shape[0]),
        "max_abs_logit_diff": max_abs_diffs,
        "prediction_agreement": agreements,
        "normalization_copied_from_teacher": True,
    }
    return teacher, report
