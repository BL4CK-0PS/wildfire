"""Deterministic loaded-once inference engine for TacticalPolicyMLP checkpoints."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ..forge.observation_builder import ForgeObservation
from .checkpoint import load_checkpoint
from .errors import InferenceError
from .target_encoder import TargetEncoder


@dataclass(frozen=True)
class PolicyPrediction:
    strategy: str
    primary_sector: str
    primary_task: str
    priority_asset_slot: str
    confidences: dict[str, float]
    latency_ms: float
    model_id: str
    model_version: str


class FoundryInferenceEngine:
    """Holds a validated checkpoint in memory for fast deterministic CPU/CUDA inference."""

    def __init__(self, checkpoint_dir: str | Path, *, device: str = "auto") -> None:
        self.checkpoint_dir = str(checkpoint_dir)
        self.model, self.encoder, self.metadata = load_checkpoint(checkpoint_dir, device=device)
        self.device = next(self.model.parameters()).device
        self.model_id = str(self.metadata["model_id"])
        self.model_version = str(self.metadata["model_version"])

    def predict(self, observation: ForgeObservation | dict[str, Any]) -> PolicyPrediction:
        t0 = time.perf_counter()
        obs_dict = (
            observation.model_dump(mode="json")
            if isinstance(observation, ForgeObservation)
            else observation
        )
        try:
            x = self.encoder.encode_one(obs_dict)
            xt = torch.from_numpy(x).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.model(xt)
            np_logits = {k: v[0].cpu().numpy() for k, v in logits.items()}
            decoded = TargetEncoder.decode_logits(np_logits)
        except Exception as exc:
            raise InferenceError(f"Inference failed for {self.model_id}: {exc}") from exc

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return PolicyPrediction(
            strategy=decoded["strategy"],
            primary_sector=decoded["primary_sector"],
            primary_task=decoded["primary_task"],
            priority_asset_slot=decoded["priority_asset_idx"],
            confidences=decoded["confidences"],
            latency_ms=round(dt_ms, 4),
            model_id=self.model_id,
            model_version=self.model_version,
        )

    def predict_batch(self, observations: list[dict[str, Any]]) -> list[PolicyPrediction]:
        if not observations:
            return []
        t0 = time.perf_counter()
        X = self.encoder.encode_records(
            [{"observation": o} for o in observations]
        )
        Xn = self.encoder.transform(X)
        xt = torch.from_numpy(Xn).to(self.device)
        with torch.no_grad():
            logits = self.model(xt)
        np_batch = {k: v.cpu().numpy() for k, v in logits.items()}
        per_ms = ((time.perf_counter() - t0) * 1000.0) / len(observations)

        results: list[PolicyPrediction] = []
        for i in range(len(observations)):
            decoded = TargetEncoder.decode_logits({k: v[i] for k, v in np_batch.items()})
            results.append(
                PolicyPrediction(
                    strategy=decoded["strategy"],
                    primary_sector=decoded["primary_sector"],
                    primary_task=decoded["primary_task"],
                    priority_asset_slot=decoded["priority_asset_idx"],
                    confidences=decoded["confidences"],
                    latency_ms=round(per_ms, 4),
                    model_id=self.model_id,
                    model_version=self.model_version,
                )
            )
        return results
