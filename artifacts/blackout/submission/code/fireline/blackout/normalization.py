"""Per-row validation and unit conversion. No statistic here depends on any other row,
so a later-arriving packet can never change how an earlier one is normalised."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schemas import N_CELLS, SchemaError

THERMAL_COLUMNS = ("scenario_id", "packet_id", "source_id", "cell_id", "event_step",
                   "available_step", "thermal_value", "thermal_unit", "quality_hint")
WEATHER_COLUMNS = ("scenario_id", "packet_id", "station_id", "event_step", "available_step",
                   "x_m", "y_m", "wind_speed", "speed_unit", "wind_from_deg", "temp_c",
                   "humidity_pct")
MAX_WIND_MS = 60.0


def require_columns(df: pd.DataFrame, columns, name: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise SchemaError(f"{name} is missing columns: {', '.join(missing)}")


def _number(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)


def _first_reason(n: int, checks) -> np.ndarray:
    reason = np.full(n, "", dtype=object)
    for mask, name in checks:
        reason[mask & (reason == "")] = name
    return reason


def _common_checks(df, scenarios):
    event, avail = _number(df["event_step"]), _number(df["available_step"])
    with np.errstate(invalid="ignore"):
        bad_time = ~(np.isfinite(event) & np.isfinite(avail) & (event >= 0)
                     & (event % 1 == 0) & (avail % 1 == 0))
        checks = []
        if scenarios is not None:
            checks.append((~df["scenario_id"].isin(scenarios).to_numpy(), "unknown_scenario"))
        checks += [(bad_time, "bad_time"), (avail < event, "arrives_before_measured")]
    return event, avail, checks


def _split(df, reason, good: pd.DataFrame):
    keep = reason == ""
    bad = df.loc[~keep, ["scenario_id", "packet_id"]].copy()
    bad["reason"] = reason[~keep]
    good = good.loc[keep].reset_index(drop=True)
    for col in ("event_step", "available_step"):
        good[col] = good[col].astype(int)
    return good, bad.reset_index(drop=True)


def normalize_thermal(df: pd.DataFrame, scenarios=None):
    """Return (good, quarantined). `value` is a fraction in [0, 1]."""
    require_columns(df, THERMAL_COLUMNS, "thermal packets")
    df = df.reset_index(drop=True)
    event, avail, checks = _common_checks(df, scenarios)
    cell_text = df["cell_id"].astype(str)
    ok_cell = cell_text.str.fullmatch(r"C\d{4}").to_numpy(dtype=bool)
    cell = np.where(ok_cell, _number(cell_text.str[1:]), -1)
    raw = _number(df["thermal_value"])
    unit = df["thermal_unit"].astype(str)
    value = np.where(unit == "pct", raw / 100.0, raw)
    with np.errstate(invalid="ignore"):
        checks = checks[:-2] + [((cell < 0) | (cell >= N_CELLS), "bad_cell_id")] + checks[-2:]
        checks += [(~unit.isin(["pct", "fraction"]).to_numpy(), "unknown_unit"),
                   (np.isnan(raw), "value_missing"),
                   ((value < 0) | (value > 1), "value_out_of_range")]
    good = pd.DataFrame({
        "scenario_id": df["scenario_id"], "packet_id": df["packet_id"],
        "source_id": df["source_id"].astype(str), "cell": np.nan_to_num(cell, nan=-1).astype(int),
        "event_step": np.nan_to_num(event), "available_step": np.nan_to_num(avail),
        "value": value,
        "quality_hint": np.clip(np.nan_to_num(_number(df["quality_hint"]), nan=0.5), 0, 1),
    })
    return _split(df, _first_reason(len(df), checks), good)


def normalize_weather(df: pd.DataFrame, scenarios=None):
    """Return (good, quarantined). Speed in m/s; an invalid field becomes NaN."""
    require_columns(df, WEATHER_COLUMNS, "weather packets")
    df = df.reset_index(drop=True)
    event, avail, checks = _common_checks(df, scenarios)
    unit = df["speed_unit"].astype(str)
    speed = _number(df["wind_speed"])
    speed = np.where(unit == "km/h", speed / 3.6, np.where(unit == "m/s", speed, np.nan))
    direction = _number(df["wind_from_deg"])
    with np.errstate(invalid="ignore"):
        speed = np.where((speed >= 0) & (speed <= MAX_WIND_MS), speed, np.nan)
        direction = np.where((direction >= 0) & (direction <= 360), direction, np.nan)
    checks.append((np.isnan(speed) & np.isnan(direction), "no_usable_wind"))
    good = pd.DataFrame({
        "scenario_id": df["scenario_id"], "packet_id": df["packet_id"],
        "station_id": df["station_id"].astype(str),
        "event_step": np.nan_to_num(event), "available_step": np.nan_to_num(avail),
        "speed_ms": speed, "from_deg": direction,
    })
    return _split(df, _first_reason(len(df), checks), good)
