"""BLACKOUT: wildfire state reconstruction and short-horizon forecasting under partial observability.

Inference modules see only a `CheckpointView` (packets that had arrived by the checkpoint).
Truth is read by `calibration` (CAL01 development) and `evaluation` (after predictions are saved).
"""
