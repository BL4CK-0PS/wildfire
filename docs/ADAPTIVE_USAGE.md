# FIRELINE Adaptive Intelligence v0.1 — Usage Guide

```bash
# 1. Reward sanity check (works offline immediately, zero PyTorch required)
./venv/bin/python -m fireline.adaptive sanity-check \
  --scenarios 12 --seed 4000 --steps 24 \
  --out artifacts/adaptive/reward_sanity_check.json

# 2. Compare baseline policies on matched held-out scenarios (no PyTorch required)
./venv/bin/python -m fireline.adaptive compare \
  --scenarios 30 --base-seed 120000 --steps 28 \
  --policies freeburn,greedy,risk_aware,adaption_guided \
  --out artifacts/adaptive/baseline_compare.json

# 3. Train PPO agent (requires torch installed in ./venv)
./venv/bin/python -m fireline.adaptive train \
  --updates 20 --rollout-steps 128 --seed 42 --device cpu \
  --out-dir artifacts/adaptive

# 4. Evaluate trained PPO checkpoint on 100 held-out scenarios
./venv/bin/python -m fireline.adaptive evaluate \
  --checkpoint artifacts/adaptive/checkpoints/<model_id> \
  --scenarios 100 --base-seed 120000 --steps 28 \
  --out artifacts/adaptive/eval_report.json

# 5. Inspect checkpoint, run promotion gate, and view registry
./venv/bin/python -m fireline.adaptive inspect --checkpoint artifacts/adaptive/checkpoints/<model_id>
./venv/bin/python -m fireline.adaptive promote --eval-json artifacts/adaptive/eval_report.json --model-id <model_id>
./venv/bin/python -m fireline.adaptive registry --db artifacts/forge/forge.sqlite3
```
