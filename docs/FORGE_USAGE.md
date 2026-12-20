# FIRELINE Forge v0.1 — Usage Guide

All commands run offline from the repository root via `./venv/bin/python -m fireline.forge` (no frontend or hosted API required).

## Complete Workflow Commands

```bash
# 1. Generate 1,000 reproducible wildfire scenarios across all 15 families
./venv/bin/python -m fireline.forge scenarios \
  --count 1000 --seed 1000 --steps 36 \
  --out artifacts/forge/scenarios_1000.jsonl

# 2. Validate generated scenarios
./venv/bin/python -m fireline.forge validate-scenarios \
  --input artifacts/forge/scenarios_1000.jsonl \
  --out artifacts/forge/scenarios_1000_validation.json

# 3. Run one scenario with one policy through SimulationKernel
./venv/bin/python -m fireline.forge run \
  --seed 7 --family wind_shift --difficulty hard --steps 32 --policy adaption_guided

# 4. Run a matched multi-policy experiment (collect, validate, split, export all formats)
./venv/bin/python -m fireline.forge experiment \
  --name forge_v01_benchmark --count 30 --seed 1000 --steps 28 \
  --policies freeburn,greedy,risk_aware,adaption_guided \
  --out-dir artifacts/forge

# 5. Inspect SQLite experiment & dataset registry
./venv/bin/python -m fireline.forge report --db artifacts/forge/forge.sqlite3

# 6. Collect, validate, build specific dataset format, split, and inspect individually
./venv/bin/python -m fireline.forge collect \
  --scenarios artifacts/forge/scenarios_sample.jsonl \
  --policies freeburn,greedy,risk_aware,adaption_guided \
  --out artifacts/forge/experiences.jsonl

./venv/bin/python -m fireline.forge validate-dataset \
  --input artifacts/forge/experiences.jsonl \
  --report artifacts/forge/audit_report.json \
  --quarantine artifacts/forge/quarantined.jsonl

./venv/bin/python -m fireline.forge build-dataset \
  --input artifacts/forge/experiences.jsonl \
  --format supervised_instruction \
  --out artifacts/forge/supervised.jsonl

./venv/bin/python -m fireline.forge split-dataset \
  --input artifacts/forge/experiences.jsonl \
  --group-by root_scenario --split-seed 42 \
  --out-dir artifacts/forge/splits

./venv/bin/python -m fireline.forge inspect \
  --input artifacts/forge/supervised.jsonl --limit 2
```

## Future Training Integration
The exported `supervised_instruction_{train,val,test}.jsonl` and `preference_{train,val,test}.jsonl` files can be fed directly into SFT, DPO, or offline RL pipelines without touching `SimulationKernel`.
