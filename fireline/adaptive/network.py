"""Masked multi-categorical Actor-Critic MLP network (PyTorch)."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical

from .action_encoder import ACTION_DIMS
from .state_encoder import FEATURE_DIM


def _ortho_init(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if requested == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class MaskedActorCritic(nn.Module):
    """Shared-layer MLP actor-critic supporting multi-head masked categorical actions."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dims: list[int] | None = None,
        action_dims: dict[str, int] | None = None,
        actor_arch: str = "tanh",
        critic_hidden_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        if actor_arch not in ("tanh", "foundry_ln_gelu"):
            raise ValueError(f"Unsupported actor_arch: {actor_arch}")
        dims = hidden_dims or [128, 64]
        c_dims = list(critic_hidden_dims) if critic_hidden_dims else list(dims)
        self.input_dim = int(input_dim)
        self.hidden_dims = list(dims)
        self.critic_hidden_dims = c_dims
        self.action_dims = dict(action_dims or ACTION_DIMS)
        self.actor_arch = actor_arch

        # Actor trunk: exact match to Foundry's LayerNorm+GELU when actor_arch='foundry_ln_gelu'
        actor_layers: list[nn.Module] = []
        prev = self.input_dim
        for h in dims:
            lin = nn.Linear(prev, h)
            _ortho_init(lin, gain=2.0**0.5)
            if actor_arch == "foundry_ln_gelu":
                actor_layers.extend([lin, nn.LayerNorm(h), nn.GELU()])
            else:
                actor_layers.extend([lin, nn.Tanh()])
            prev = h
        self.actor_net = nn.Sequential(*actor_layers)

        self.actor_heads = nn.ModuleDict()
        for name, n_cls in self.action_dims.items():
            head = nn.Linear(prev, n_cls)
            _ortho_init(head, gain=0.01)
            self.actor_heads[name] = head

        # Separate critic trunk (reduces interference between value & policy gradients)
        critic_layers: list[nn.Module] = []
        prev_c = self.input_dim
        for h in c_dims:
            lin = nn.Linear(prev_c, h)
            _ortho_init(lin, gain=2.0**0.5)
            critic_layers.extend([lin, nn.Tanh()])
            prev_c = h
        self.critic_net = nn.Sequential(*critic_layers)
        self.value_head = nn.Linear(prev_c, 1)
        _ortho_init(self.value_head, gain=1.0)

    def _masked_dist(self, logits: torch.Tensor, mask: torch.Tensor) -> Categorical:
        # Ensure at least one valid entry per row to prevent NaN softmax
        safe_mask = mask.bool()
        empty_rows = ~safe_mask.any(dim=-1)
        if empty_rows.any():
            safe_mask = safe_mask.clone()
            safe_mask[empty_rows] = True
        masked_logits = logits.masked_fill(~safe_mask, -1e9)
        return Categorical(logits=masked_logits)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.critic_net(obs)).squeeze(-1)

    def act(
        self,
        obs: torch.Tensor,
        masks: dict[str, torch.Tensor],
        *,
        deterministic: bool = False,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        feat = self.actor_net(obs)
        actions: dict[str, torch.Tensor] = {}
        log_prob = torch.zeros(obs.shape[0], device=obs.device, dtype=torch.float32)
        for name, head in self.actor_heads.items():
            dist = self._masked_dist(head(feat), masks[name])
            act = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
            actions[name] = act
            log_prob = log_prob + dist.log_prob(act)
        val = self.value(obs)
        return actions, log_prob, val

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        masks: dict[str, torch.Tensor],
        actions: dict[str, torch.Tensor],
        *,
        active_heads: list[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.actor_net(obs)
        total_lp = torch.zeros(obs.shape[0], device=obs.device, dtype=torch.float32)
        total_ent = torch.zeros(obs.shape[0], device=obs.device, dtype=torch.float32)
        heads = active_heads if active_heads is not None else list(self.actor_heads.keys())
        for name in heads:
            head = self.actor_heads[name]
            dist = self._masked_dist(head(feat), masks[name])
            total_lp = total_lp + dist.log_prob(actions[name])
            total_ent = total_ent + dist.entropy()
        val = self.value(obs)
        return total_lp, total_ent, val

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
