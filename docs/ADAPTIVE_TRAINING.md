# FIRELINE Adaptive Intelligence v0.1 — Training & Checkpoints

- Normalization statistics (`StateEncoder`) are fitted **exclusively on training scenarios** and stored inside checkpoints.
- Training supports resuming seamlessly from atomic checkpoints (`weights.pt` + `optimizer.pt` + `metadata.json` with SHA-256 verification and schema version checks).
- Weights load strictly via `torch.load(..., weights_only=True)`.
- Schema mismatches (`ADAPTIVE_SCHEMA_VERSION`, `STATE_SCHEMA_VERSION`, `ACTION_SCHEMA_VERSION`) and tampered weight hashes are rejected explicitly.
- Candidate models are stored separately and never overwrite champion checkpoints.
