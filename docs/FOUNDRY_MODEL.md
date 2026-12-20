# FIRELINE Foundry v0.1 — Model & Safe Checkpoint Format

## Model (`TacticalPolicyMLP`)
Compact CPU-friendly PyTorch multi-head MLP:
- Input: normalized `106`-dim `float32` observation vector.
- Backbone: `Linear -> LayerNorm -> GELU -> Dropout` (`hidden_dims=[128, 64]`, `dropout=0.15` by default).
- Output heads: `strategy` (4), `primary_sector` (16), `primary_task` (5), `priority_asset_idx` (5).
- Device: CPU by default; optional CUDA auto-detection via `resolve_device("auto")`.

## Safe Versioned Checkpoint
Saved as two files inside `checkpoints/<model_id>/`:
1. `weights.pt` — `model.state_dict()` ONLY, loaded strictly with `torch.load(..., weights_only=True)` (no arbitrary pickle execution).
2. `metadata.json` — schema version, model ID/version, architecture, `feature_encoder` mean/std, `target_encoder` vocab, teacher policy, dataset ID & SHA-256, training config, seed, best/ran epochs, validation metrics, `weights_sha256`, dependency versions, git commit, and UTC timestamp.

Loading verifies schema version, `input_dim`, `head_sizes`, normalization finiteness, and `weights_sha256` before accepting weights. Champion directories cannot be overwritten silently.
