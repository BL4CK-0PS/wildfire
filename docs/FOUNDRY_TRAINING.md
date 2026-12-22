# FIRELINE Foundry v0.1 — Training Protocol

- **Algorithm:** Supervised imitation learning with `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), gradient norm clipping (`max_norm=2.0`), and multi-head weighted Cross-Entropy loss (`strategy=0.5`, `sector=1.5`, `task=1.0`, `asset=0.8`).
- **Class weighting:** Disabled by default (`use_class_weights=False`) to preserve real operational frequencies; toggleable via `--class-weights` and documented in checkpoint metadata.
- **Early stopping:** Tracks validation loss every epoch (`patience=8`), restores best validation weights, records `overfitting_gap = best_val_loss - train_loss_at_best_epoch`.
- **Leakage rule:** Zero test data is used during feature fitting, training, hyperparameter selection, or early stopping.
- **Metrics reported:** Train/val loss, per-head accuracy, macro F1, per-class precision/recall/F1, confusion matrices, invalid prediction rate, class distributions, plus per-family and per-difficulty slices.
