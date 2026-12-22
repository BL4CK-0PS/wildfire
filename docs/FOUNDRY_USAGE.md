# FIRELINE Foundry v0.1 — Usage Guide

All commands run offline from the repository root via `./venv/bin/python -m fireline.foundry`.

```bash
# 1. Inspect a Forge dataset
./venv/bin/python -m fireline.foundry inspect-dataset \
  --input artifacts/forge/exp_forge_v01_benchmark_1000_n30/observation_action_train.jsonl

# 2. Verify teacher filtering & zero split leakage
./venv/bin/python -m fireline.foundry prepare-data \
  --train artifacts/forge/exp_forge_v01_benchmark_1000_n30/observation_action_train.jsonl \
  --val artifacts/forge/exp_forge_v01_benchmark_1000_n30/observation_action_val.jsonl \
  --test artifacts/forge/exp_forge_v01_benchmark_1000_n30/observation_action_test.jsonl \
  --teachers risk_aware

# 3. Full end-to-end: train -> safe checkpoint -> register -> 120-scenario held-out eval -> promote/reject
./venv/bin/python -m fireline.foundry compare \
  --train artifacts/forge/exp_forge_v01_benchmark_1000_n30/observation_action_train.jsonl \
  --val artifacts/forge/exp_forge_v01_benchmark_1000_n30/observation_action_val.jsonl \
  --test artifacts/forge/exp_forge_v01_benchmark_1000_n30/observation_action_test.jsonl \
  --teachers risk_aware --epochs 40 --batch-size 32 --lr 0.001 --seed 42 \
  --eval-scenarios 120 --eval-seed 90000 --eval-steps 28 \
  --out-dir artifacts/foundry --db artifacts/forge/forge.sqlite3

# 4. Run a single scenario with the trained checkpoint
./venv/bin/python -m fireline.foundry run-policy \
  --checkpoint artifacts/foundry/checkpoints/<model_id> --seed 90001 --steps 28

# 5. View model registry & promotion history
./venv/bin/python -m fireline.foundry registry --db artifacts/forge/forge.sqlite3

# 6. View generated markdown report
./venv/bin/python -m fireline.foundry report --run-dir artifacts/foundry/runs/<model_id>
```
