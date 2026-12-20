"""Compact CPU-friendly PyTorch multi-head MLP tactical policy."""

from __future__ import annotations

import torch
from torch import nn

from .config import ModelConfig
from .feature_encoder import FEATURE_DIM
from .target_encoder import HEAD_SIZES


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    if requested == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class TacticalPolicyMLP(nn.Module):
    """Multi-head MLP mapping normalized observation features -> tactical logits.

    Heads:
      - strategy (4): StrategyMode
      - primary_sector (16): S00..S33
      - primary_task (5): hold/move/suppress/firebreak/refill
      - priority_asset_idx (5): none/asset_0..asset_3
    """

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        config: ModelConfig | None = None,
        head_sizes: dict[str, int] | None = None,
    ) -> None:
        super().__init__()
        cfg = config or ModelConfig()
        self.input_dim = int(input_dim)
        self.config = cfg
        self.head_sizes = dict(head_sizes or HEAD_SIZES)

        layers: list[nn.Module] = []
        prev = self.input_dim
        for h_dim in cfg.hidden_dims:
            layers.append(nn.Linear(prev, h_dim))
            if cfg.use_layer_norm:
                layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.GELU())
            if cfg.dropout > 0.0:
                layers.append(nn.Dropout(cfg.dropout))
            prev = h_dim
        self.backbone = nn.Sequential(*layers)

        self.heads = nn.ModuleDict(
            {name: nn.Linear(prev, out_dim) for name, out_dim in self.head_sizes.items()}
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected input shape (B, {self.input_dim}), got {tuple(x.shape)}"
            )
        h = self.backbone(x)
        out = {name: head(h) for name, head in self.heads.items()}
        for name, expected in self.head_sizes.items():
            if out[name].shape != (x.shape[0], expected):
                raise ValueError(
                    f"Head '{name}' shape {tuple(out[name].shape)} != {(x.shape[0], expected)}"
                )
        return out

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
