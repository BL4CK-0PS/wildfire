"""Rollout buffer with proper terminated vs truncated GAE-lambda calculation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .action_encoder import ACTION_DIMS


@dataclass
class RolloutBuffer:
    """Stores on-policy trajectories with masks, log_probs, values, terminated & truncated."""

    obs: list[np.ndarray] = field(default_factory=list)
    actions: dict[str, list[int]] = field(
        default_factory=lambda: {h: [] for h in ACTION_DIMS}
    )
    masks: dict[str, list[np.ndarray]] = field(
        default_factory=lambda: {h: [] for h in ACTION_DIMS}
    )
    rewards: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    terminated: list[bool] = field(default_factory=list)
    truncated: list[bool] = field(default_factory=list)
    # Optional value bootstrap when a rollout stops mid-episode or on time-limit truncation
    bootstrap_values: list[float] = field(default_factory=list)
    families: list[str] = field(default_factory=list)
    episode_metrics: list[dict[str, Any]] = field(default_factory=list)

    def add(
        self,
        *,
        obs: np.ndarray,
        action: dict[str, int],
        mask: dict[str, np.ndarray],
        reward: float,
        value: float,
        log_prob: float,
        terminated: bool,
        truncated: bool,
        next_value_bootstrap: float = 0.0,
        family: str = "unknown",
    ) -> None:
        self.obs.append(np.asarray(obs, dtype=np.float32))
        for h in ACTION_DIMS:
            self.actions[h].append(int(action[h]))
            self.masks[h].append(np.asarray(mask[h], dtype=bool))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.log_probs.append(float(log_prob))
        self.terminated.append(bool(terminated))
        self.truncated.append(bool(truncated))
        self.bootstrap_values.append(float(next_value_bootstrap))
        self.families.append(str(family))

    def __len__(self) -> int:
        return len(self.rewards)

    def compute_gae(
        self,
        *,
        last_value: float = 0.0,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Generalized Advantage Estimation respecting terminated vs truncated.

        Crucial RL semantics:
        - If `terminated=True`: V(s_{t+1}) = 0 (true episode end).
        - If `truncated=True`:  V(s_{t+1}) = bootstrap_values[t] (time limit is NOT death!).
        """
        n = len(self.rewards)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(n)):
            if self.terminated[t]:
                next_non_terminal = 0.0
                next_val = 0.0
            elif self.truncated[t]:
                # Time-limit truncation: bootstrap value from truncated next state, cut GAE recursion
                next_non_terminal = 0.0
                next_val = self.bootstrap_values[t]
            else:
                next_non_terminal = 1.0
                next_val = last_value if t == n - 1 else self.values[t + 1]

            delta = self.rewards[t] + gamma * next_val - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = np.float32(last_gae)

        values_arr = np.asarray(self.values, dtype=np.float32)
        returns = advantages + values_arr
        return advantages, returns

    def to_numpy(self) -> dict[str, Any]:
        return {
            "obs": np.vstack(self.obs).astype(np.float32),
            "actions": {h: np.asarray(self.actions[h], dtype=np.int64) for h in ACTION_DIMS},
            "masks": {h: np.vstack(self.masks[h]).astype(bool) for h in ACTION_DIMS},
            "log_probs": np.asarray(self.log_probs, dtype=np.float32),
            "values": np.asarray(self.values, dtype=np.float32),
            "families": list(self.families),
        }

    def clear(self) -> None:
        self.obs.clear()
        for h in ACTION_DIMS:
            self.actions[h].clear()
            self.masks[h].clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.terminated.clear()
        self.truncated.clear()
        self.bootstrap_values.clear()
        self.families.clear()
        self.episode_metrics.clear()
