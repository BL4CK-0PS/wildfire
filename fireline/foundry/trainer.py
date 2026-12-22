"""Supervised imitation learning trainer using PyTorch AdamW & early stopping."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import ModelConfig, TrainerConfig
from .model import TacticalPolicyMLP, resolve_device
from .target_encoder import HEAD_SIZES
from .train_metrics import compute_multihead_metrics


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _class_weights(y: np.ndarray, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    present = counts > 0
    weights = np.zeros(num_classes, dtype=np.float32)
    if present.any():
        total = counts[present].sum()
        k = float(present.sum())
        weights[present] = (total / (k * counts[present])).astype(np.float32)
    weights = np.clip(weights, 0.25, 5.0)
    return torch.from_numpy(weights).to(device)


@dataclass
class TrainResult:
    model: TacticalPolicyMLP
    best_epoch: int
    epochs_ran: int
    train_loss_final: float
    val_loss_best: float
    train_metrics: dict[str, Any]
    val_metrics: dict[str, Any]
    history: list[dict[str, float]]
    overfitting_gap: float
    duration_s: float
    device_used: str


def _predict_dataset(
    model: TacticalPolicyMLP, X: np.ndarray, device: torch.device
) -> dict[str, np.ndarray]:
    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(X.astype(np.float32)).to(device)
        out = model(xt)
        return {h: out[h].argmax(dim=-1).cpu().numpy() for h in HEAD_SIZES}


def train_tactical_policy(
    X_train: np.ndarray,
    y_train: dict[str, np.ndarray],
    X_val: np.ndarray,
    y_val: dict[str, np.ndarray],
    *,
    model_config: ModelConfig | None = None,
    trainer_config: TrainerConfig | None = None,
    use_class_weights: bool = False,
    val_records: list[dict[str, Any]] | None = None,
) -> TrainResult:
    """Train TacticalPolicyMLP strictly on train split, selecting best epoch on val."""
    m_cfg = model_config or ModelConfig()
    t_cfg = trainer_config or TrainerConfig()
    _seed_everything(t_cfg.seed)
    device = resolve_device(t_cfg.device)

    model = TacticalPolicyMLP(input_dim=X_train.shape[1], config=m_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=t_cfg.learning_rate, weight_decay=t_cfg.weight_decay
    )

    head_weights = {
        "strategy": t_cfg.strategy_loss_weight,
        "primary_sector": t_cfg.sector_loss_weight,
        "primary_task": t_cfg.task_loss_weight,
        "priority_asset_idx": t_cfg.asset_loss_weight,
    }
    criteria = {
        head: nn.CrossEntropyLoss(
            weight=_class_weights(y_train[head], n_cls, device) if use_class_weights else None
        )
        for head, n_cls in HEAD_SIZES.items()
    }

    ds = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32)),
        torch.from_numpy(y_train["strategy"].astype(np.int64)),
        torch.from_numpy(y_train["primary_sector"].astype(np.int64)),
        torch.from_numpy(y_train["primary_task"].astype(np.int64)),
        torch.from_numpy(y_train["priority_asset_idx"].astype(np.int64)),
    )
    gen = torch.Generator().manual_seed(t_cfg.seed)
    loader = DataLoader(ds, batch_size=min(t_cfg.batch_size, len(ds)), shuffle=True, generator=gen)

    Xv = torch.from_numpy(X_val.astype(np.float32)).to(device)
    yv = {h: torch.from_numpy(y_val[h].astype(np.int64)).to(device) for h in HEAD_SIZES}

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    patience_left = t_cfg.early_stopping_patience
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    last_train_loss = 0.0
    epochs_ran = 0
    for epoch in range(1, t_cfg.epochs + 1):
        epochs_ran = epoch
        model.train()
        running_loss = 0.0
        n_batches = 0
        for bx, bs, bsec, btask, basset in loader:
            bx = bx.to(device)
            targets = {
                "strategy": bs.to(device),
                "primary_sector": bsec.to(device),
                "primary_task": btask.to(device),
                "priority_asset_idx": basset.to(device),
            }
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = sum(head_weights[h] * criteria[h](logits[h], targets[h]) for h in HEAD_SIZES)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1

        last_train_loss = running_loss / max(1, n_batches)

        # Validation pass
        model.eval()
        with torch.no_grad():
            vl = model(Xv)
            val_loss = float(
                sum(head_weights[h] * criteria[h](vl[h], yv[h]) for h in HEAD_SIZES).item()
            )
            val_sec_acc = float((vl["primary_sector"].argmax(dim=-1) == yv["primary_sector"]).float().mean().item())
            val_task_acc = float((vl["primary_task"].argmax(dim=-1) == yv["primary_task"]).float().mean().item())

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(last_train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_sector_acc": round(val_sec_acc, 4),
                "val_task_acc": round(val_task_acc, 4),
            }
        )

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_left = t_cfg.early_stopping_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)
    model.eval()
    duration_s = time.perf_counter() - t0

    train_preds = _predict_dataset(model, X_train, device)
    val_preds = _predict_dataset(model, X_val, device)
    train_metrics = compute_multihead_metrics(y_train, train_preds)
    val_metrics = compute_multihead_metrics(y_val, val_preds, records=val_records)

    best_tr_loss = history[best_epoch - 1]["train_loss"] if best_epoch > 0 else last_train_loss
    return TrainResult(
        model=model,
        best_epoch=best_epoch,
        epochs_ran=epochs_ran,
        train_loss_final=round(last_train_loss, 5),
        val_loss_best=round(best_val_loss, 5),
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        history=history,
        overfitting_gap=round(best_val_loss - best_tr_loss, 5),
        duration_s=round(duration_s, 3),
        device_used=str(device),
    )
