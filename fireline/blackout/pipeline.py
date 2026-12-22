"""Inference only: reads packets and static references, writes predictions and audit artifacts."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .degrade import degrade
from .features import design, feature_bank
from .forecasting import kernel_forecast, markov_forecast
from .packet_store import CheckpointView, PacketStore
from .probability import apply_logistic, apply_post
from .quality import packet_reliability
from .reconstruction import StaticContext, reconstruct
from .schemas import GRID, HORIZONS, MODEL_VERSION, N_CELLS, BlackoutConfig
from .tactical import plan_from_prediction, tactical_record
from .uncertainty import confidence, forecast_uncertainty

INPUT_FILES = ("thermal_packets.csv", "weather_packets.csv", "checkpoints.csv",
               "scenario_catalog.csv", "sensor_sources.csv", "core_reference/terrain.csv",
               "core_reference/weather.csv", "core_reference/resources.csv",
               "core_reference/historical_transitions.csv")
BASELINES = ("thermal_threshold", "reliability_fusion", "filter_uncalibrated")


def with_calibration(cfg: BlackoutConfig, calibration: dict | None) -> BlackoutConfig:
    params = (calibration or {}).get("filter", {})
    return BlackoutConfig(**{**asdict(cfg), **params})


def apply_model(model: dict, bank: dict) -> np.ndarray:
    return apply_post(model.get("post"), apply_logistic(model, design(bank, model["features"])))


def run_model(view, static, calibration, cfg):
    """Reconstruction plus both raw forecasters."""
    cfg = with_calibration(cfg, calibration)
    rec = reconstruct(view, static, cfg, (calibration or {}).get("sensor"))
    return rec, markov_forecast(rec, static, cfg), kernel_forecast(rec, static, cfg)


def assemble(rec, markov, kernel, static, calibration) -> dict[str, np.ndarray]:
    burnable = static.burnable.ravel()
    p_aff, p_burn = rec.p_affected.ravel(), rec.p_burning.ravel()
    models = (calibration or {}).get("models")
    if models:
        bank = feature_bank(rec, markov, kernel, static)
        p_aff = apply_model(models["affected"], bank)
        p_burn = apply_model(models["burning"], bank)
        raw = {h: (1 - p_aff) * apply_model(models[f"new{h}"], bank) for h in HORIZONS}
    else:
        raw = {h: 0.5 * (markov[h] + kernel[h]).ravel() for h in HORIZONS}
    p_aff = np.where(burnable, np.clip(p_aff, 0.002, 0.998), 0.0)
    p_burn = np.where(burnable, np.minimum(p_burn, p_aff), 0.0)
    new3 = np.where(burnable, np.minimum(raw[3], 1 - p_aff), 0.0)
    new6 = np.where(burnable, np.minimum(np.maximum(raw[6], new3), 1 - p_aff), 0.0)

    fresh, agree = rec.freshness.ravel(), rec.agreement.ravel()
    unc = {}
    for h, p in ((3, new3), (6, new6)):
        disagreement = np.abs(markov[h] - kernel[h]).ravel()
        unc[h] = np.where(burnable, forecast_uncertainty(p, disagreement, fresh), 0.0)
    return {
        "p_burning_now": p_burn, "p_affected_now": p_aff,
        "p_new_affected_30m": new3, "p_new_affected_60m": new6,
        "uncertainty_30m": unc[3], "uncertainty_60m": unc[6],
        "confidence": np.where(burnable, confidence(p_aff, fresh, agree), 1.0),
        "observed": rec.observed.ravel().astype(int), "freshness_steps": fresh,
        "source_agreement": agree, "burnable": burnable.astype(int),
        "fuel_estimate": np.where(burnable, static.fuel.ravel() * (1 - 0.95 * (p_aff - p_burn)), 0.0),
        "state_timestamp_step": np.full(N_CELLS, rec.step),
    }


def predict_checkpoint(view: CheckpointView, static: StaticContext, calibration: dict | None,
                       cfg: BlackoutConfig) -> dict[str, np.ndarray]:
    return assemble(*run_model(view, static, calibration, cfg), static, calibration)


def _dilate(a: np.ndarray, radius: int) -> np.ndarray:
    padded = np.pad(a, radius)
    k = 2 * radius + 1
    return np.max([padded[i:i + GRID, j:j + GRID] for i in range(k) for j in range(k)], axis=0)


def baseline_predictions(view: CheckpointView, static: StaticContext, cfg: BlackoutConfig) -> dict:
    """Thermal threshold and reliability-weighted fusion. Unobserved cells are 0 by design."""
    th = packet_reliability(view.thermal)
    burnable = static.burnable.ravel()
    age = view.step - th["event_step"]
    recent = th[age <= cfg.recent_window]

    def cells(series) -> np.ndarray:
        out = np.zeros(N_CELLS)
        out[series.index.to_numpy(dtype=int)] = series.to_numpy(dtype=float)
        return out

    latest = cells(recent.groupby("cell")["value"].last())
    hot_ever = cells((th["value"] >= 0.5).groupby(th["cell"]).max())
    b_thr = (latest >= 0.5).astype(float)

    w = recent["reliability"] * np.exp(-(view.step - recent["event_step"]) / cfg.heat_decay_steps)
    heat = cells((w * recent["value"]).groupby(recent["cell"]).sum()
                 / w.groupby(recent["cell"]).sum())
    b_fus = np.clip((heat - 0.2) / 0.6, 0, 1)
    a_fus = cells((th["reliability"] * np.clip((th["value"] - 0.2) / 0.6, 0, 1))
                  .groupby(th["cell"]).max())

    out = {}
    for name, burn, aff in (("thermal_threshold", b_thr, np.maximum(hot_ever, b_thr)),
                            ("reliability_fusion", b_fus, np.maximum(a_fus, b_fus))):
        burn, aff = burn * burnable, aff * burnable
        new = {h: _dilate(burn.reshape(GRID, GRID), h // 3).ravel() * (1 - aff) * burnable
               for h in HORIZONS}
        out[name] = {"p_burning_now": burn, "p_affected_now": aff,
                     "p_new_affected_30m": new[3], "p_new_affected_60m": new[6]}
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def _write_csv(path: Path, columns: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"cell_id": [f"C{i:04d}" for i in range(N_CELLS)], **columns})
    frame.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")


def run_inference(data_dir, scenarios, out_dir, cfg: BlackoutConfig,
                  calibration: dict | None = None, stress: str | None = None, on_checkpoint=None) -> Path:
    data_dir, out = Path(data_dir), Path(out_dir)
    if out.exists() and any(out.iterdir()) and not (out / "manifest.json").exists():
        raise FileExistsError(f"{out} is not empty and is not a BLACKOUT run directory")
    store = PacketStore.load(data_dir)
    static = StaticContext.load(data_dir)
    checkpoints = pd.read_csv(data_dir / "checkpoints.csv")
    audit, summary, tactics, written = [], [], [], []

    def save(rel, writer, obj):
        writer(out / rel, obj)
        written.append(rel)

    for scenario in scenarios:
        for step in sorted(checkpoints.loc[checkpoints["scenario_id"] == scenario, "cutoff_step"]):
            started = time.perf_counter()
            view = store.view(scenario, int(step))
            if stress:
                view = degrade(view, stress, cfg.seed)
            tag = f"{scenario}_t{int(step):03d}.csv"
            rec, markov, kernel = run_model(view, static, calibration, cfg)
            pred = assemble(rec, markov, kernel, static, calibration)
            save(f"predictions/{tag}", _write_csv, pred)
            baselines = baseline_predictions(view, static, cfg)
            baselines["filter_uncalibrated"] = assemble(rec, markov, kernel, static, None)
            for name, values in baselines.items():
                save(f"baselines/{name}/{tag}", _write_csv,
                     {k: v for k, v in values.items() if k.startswith("p_")})
            result = plan_from_prediction(pred, static, tuple(rec.wind), cfg)
            tactics.append({"scenario_id": scenario, "cutoff_step": int(step),
                            **tactical_record(result)})
            if on_checkpoint:
                on_checkpoint(scenario, int(step), time.perf_counter() - started)
            burnable = pred["burnable"] == 1
            summary.append({
                "scenario_id": scenario, "cutoff_step": int(step),
                "coverage_ever": float(pred["observed"][burnable].mean()),
                "coverage_recent": float(np.mean(pred["freshness_steps"][burnable] <= cfg.recent_window)),
                "mean_uncertainty_30m": float(pred["uncertainty_30m"][burnable].mean()),
                "mean_uncertainty_60m": float(pred["uncertainty_60m"][burnable].mean()),
                "expected_affected_cells": float(pred["p_affected_now"].sum()),
                "expected_new_30m": float(pred["p_new_affected_30m"].sum()),
                "expected_new_60m": float(pred["p_new_affected_60m"].sum()),
                "wind_toward_uv_ms": [round(float(v), 3) for v in rec.wind],
            })
            audit.append({
                "scenario_id": scenario, "cutoff_step": int(step),
                "thermal_packets_used": len(view.thermal), "weather_packets_used": len(view.weather),
                "max_available_step_used": int(max(view.thermal["available_step"].max() if len(view.thermal) else 0,
                                                   view.weather["available_step"].max() if len(view.weather) else 0)),
            })

    save("config.json", write_json, {**asdict(with_calibration(cfg, calibration)), "stress": stress,
                                     "scenarios": list(scenarios), "model_version": MODEL_VERSION})
    save("calibration.json", write_json, calibration or {"calibrated": False})
    save("data_manifest.json", write_json,
         {name: _sha256(data_dir / name) for name in INPUT_FILES if (data_dir / name).exists()})
    save("uncertainty_summary.json", write_json, summary)
    save("tactical.json", write_json, tactics)
    save("audit.json", write_json, {
        "checkpoints": audit, "calibrated": bool(calibration),
        "quarantine_counts": {f"{f}:{r}": int(n) for (f, r), n in
                              store.quarantine.groupby(["file", "reason"]).size().items()},
    })
    save("quarantine.csv", lambda p, df: df.to_csv(p, index=False, lineterminator="\n"),
         store.quarantine.sort_values(["file", "scenario_id", "packet_id", "reason"], kind="mergesort"))
    write_json(out / "manifest.json", {
        "model_version": MODEL_VERSION, "seed": cfg.seed,
        "artifacts": {rel: _sha256(out / rel) for rel in sorted(written)},
    })
    return out
