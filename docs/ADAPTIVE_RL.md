# FIRELINE Adaptive Intelligence v0.1 — PPO & RL Semantics

- **Environment (`FirelineRLEnv`):** Implements Gymnasium semantics (`reset -> (obs, info)`, `step -> (obs, reward, terminated, truncated, info)`) without requiring `gymnasium` to be installed.
- **Termination vs Truncation:**
  - `terminated=True` when all fire is extinguished or catastrophe threshold (`85%` burned) is reached (`V(s_{t+1}) = 0`).
  - `truncated=True` on time-limit horizon (`V(s_{t+1}) = V_bootstrap(next_obs)` — never falsely treated as terminal death in GAE!).
- **Network (`MaskedActorCritic`):** Separate orthogonal-initialized `Tanh` actor & critic MLP trunks (`[128, 64]`), masked `Categorical` distributions ensuring zero probability mass on invalid choices during both sampling and PPO `log_prob`/`entropy`.
- **PPO (`fireline/adaptive/ppo.py`):** Clipped surrogate objective (`clip_range=0.2`), value MSE loss (`0.5`), entropy bonus (`0.01`), advantage normalization, GAE-λ (`gamma=0.99`, `lambda=0.95`), gradient clipping (`0.5`), optional KL early stopping (`target_kl=0.03`), explained variance logging.
