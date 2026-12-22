"""BLACKOUT layer tests. All data is a small synthetic fixture; the supplied dataset is not needed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline.agents import UNIT_SPECS, fleet, validate_action_plan
from fireline.blackout.calibration import fit_calibration
from fireline.blackout.cli import hash_reports
from fireline.blackout.evaluation import TamperedRunError, evaluate_run
from fireline.blackout.normalization import normalize_thermal, normalize_weather
from fireline.blackout.packet_store import PacketStore
from fireline.blackout.pipeline import predict_checkpoint, run_inference
from fireline.blackout.quality import packet_reliability
from fireline.blackout.reconstruction import StaticContext, reconstruct
from fireline.blackout.schemas import BlackoutConfig, SchemaError
from fireline.blackout.tactical import kernel_cell, plan_from_prediction

IGNITION = 31 * 64 + 31
CFG = BlackoutConfig(ensemble_members=4)


def cid(i: int) -> str:
    return f"C{i:04d}"


def thermal(packet_id, cell, event, available, value, *, source="SAT_A", unit="fraction",
            quality=0.9, scenario="CAL01"):
    return dict(scenario_id=scenario, packet_id=packet_id, source_id=source, cell_id=cid(cell),
                event_step=event, available_step=available, thermal_value=value,
                thermal_unit=unit, quality_hint=quality)


def weather(packet_id, event, available, speed=8.0, unit="m/s", wind_from=90.0, scenario="CAL01"):
    return dict(scenario_id=scenario, packet_id=packet_id, station_id="S01", event_step=event,
                available_step=available, x_m=350, y_m=350, wind_speed=speed, speed_unit=unit,
                wind_from_deg=wind_from, temp_c=25.0, humidity_pct=40.0)


def default_thermal() -> list[dict]:
    rows = []
    for scenario in ("CAL01", "BLIND01", "BLIND02"):
        for step in range(0, 13):
            for k, cell in enumerate((IGNITION, IGNITION - 1, IGNITION - 2, 5, 70)):
                hot = k < 3 and step >= 2 * k
                rows.append(thermal(f"{scenario}-{step}-{k}", cell, step, step + 1,
                                    0.85 if hot else 0.05, scenario=scenario,
                                    source=("SAT_A", "DRONE_A")[step % 2]))
    return rows


def write_dataset(root: Path, thermal_rows=None, weather_rows=None) -> Path:
    ref = root / "core_reference"
    ref.mkdir(parents=True, exist_ok=True)
    scenarios = ("CAL01", "BLIND01", "BLIND02")
    pd.DataFrame(thermal_rows if thermal_rows is not None else default_thermal()).to_csv(
        root / "thermal_packets.csv", index=False)
    pd.DataFrame(weather_rows if weather_rows is not None else
                 [weather(f"{s}-w{t}", t, t, scenario=s) for s in scenarios for t in range(13)]
                 ).to_csv(root / "weather_packets.csv", index=False)
    pd.DataFrame([dict(scenario_id=s, cutoff_step=t, cutoff_minute=t * 10,
                       forecast_horizon_steps_1=3, forecast_horizon_steps_2=6)
                  for s in scenarios for t in (6, 12)]).to_csv(root / "checkpoints.csv", index=False)
    pd.DataFrame([dict(scenario_id=s, split="calibration" if s == "CAL01" else "blind",
                       initial_step=0, last_truth_step=72, initial_ignition_cell=cid(IGNITION))
                  for s in scenarios]).to_csv(root / "scenario_catalog.csv", index=False)
    pd.DataFrame([dict(source_id=s, sensor_type="x", thermal_units="fraction or pct", description="x")
                  for s in ("SAT_A", "DRONE_A")]).to_csv(root / "sensor_sources.csv", index=False)
    pd.DataFrame([dict(cell_id=cid(i), x_m=(i % 64) * 100, y_m=(i // 64) * 100, elevation=2000.0,
                       elevation_unit="m", fuel_density=0.7, fuel_moisture=0.2,
                       land_cover="rock" if i == 4095 else "forest")
                  for i in range(4096)]).to_csv(ref / "terrain.csv", index=False)
    pd.DataFrame([dict(station_id="S01", hour=h, x_m=350, y_m=350, wind_speed=8.0, speed_unit="m/s",
                       wind_from_deg=90.0, temp_c=25.0, humidity_pct=40.0)
                  for h in range(24)]).to_csv(ref / "weather.csv", index=False)
    rng = np.random.default_rng(0)
    wind = rng.uniform(-10, 10, 600)
    pd.DataFrame(dict(scenario_id=0, fuel_density=rng.uniform(0.1, 1, 600),
                      moisture=rng.uniform(0.05, 0.5, 600), slope_deg=rng.uniform(-20, 20, 600),
                      wind_toward_target_ms=wind, distance_m=100.0,
                      ignited_next_step=(rng.random(600) < 0.1 + 0.02 * np.clip(wind, 0, None)).astype(int))
                 ).to_csv(ref / "historical_transitions.csv", index=False)
    pd.DataFrame([dict(unit_id="U1", start_cell="C0000", speed_m_per_min=90, capacity_cells=8,
                       cooldown_min=30)]).to_csv(ref / "resources.csv", index=False)
    truth = []
    affected = {IGNITION, IGNITION - 1, IGNITION - 2}
    for t in (6, 12):
        for i in range(4096):
            truth.append(dict(scenario_id="CAL01", cutoff_step=t, cell_id=cid(i),
                              burning_now=int(i in affected), affected_now=int(i in affected),
                              new_affected_3=int(i == IGNITION - 3),
                              new_affected_6=int(i in (IGNITION - 3, IGNITION - 4)),
                              burnable=int(i != 4095)))
    pd.DataFrame(truth).to_csv(root / "calibration_truth.csv", index=False)
    return root


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    return write_dataset(tmp_path_factory.mktemp("blackout"))


@pytest.fixture(scope="module")
def static(data_dir):
    return StaticContext.load(data_dir)


# --- ingestion -------------------------------------------------------------

def test_missing_column_is_rejected(tmp_path):
    rows = default_thermal()
    for r in rows:
        del r["available_step"]
    write_dataset(tmp_path, thermal_rows=rows)
    with pytest.raises(SchemaError, match="available_step"):
        PacketStore.load(tmp_path)


def test_thermal_percent_and_fraction_normalise_to_fraction():
    good, bad = normalize_thermal(pd.DataFrame([
        thermal("a", 1, 0, 0, 80.0, unit="pct"), thermal("b", 1, 0, 0, 0.8)]))
    assert good["value"].tolist() == pytest.approx([0.8, 0.8])
    assert bad.empty


def test_malformed_thermal_packets_are_quarantined_with_reasons():
    rows = [thermal("sentinel", 1, 0, 0, -999.0), thermal("spike", 1, 0, 0, 190.0, unit="pct"),
            thermal("nan", 1, 0, 0, None), thermal("cell", 9999, 0, 0, 0.5),
            thermal("time", 1, 5, 4, 0.5), thermal("scen", 1, 0, 0, 0.5, scenario="NOPE"),
            thermal("unit", 1, 0, 0, 0.5, unit="kelvin"), thermal("ok", 1, 0, 0, 0.5)]
    good, bad = normalize_thermal(pd.DataFrame(rows), {"CAL01"})
    assert good["packet_id"].tolist() == ["ok"]
    reasons = dict(zip(bad["packet_id"], bad["reason"]))
    assert reasons == {"sentinel": "value_out_of_range", "spike": "value_out_of_range",
                       "nan": "value_missing", "cell": "bad_cell_id",
                       "time": "arrives_before_measured", "scen": "unknown_scenario",
                       "unit": "unknown_unit"}


def test_weather_speed_units_convert_and_bad_fields_are_nulled():
    good, _ = normalize_weather(pd.DataFrame([
        weather("a", 0, 0, speed=36.0, unit="km/h"), weather("b", 0, 0, speed=10.0),
        weather("c", 0, 0, speed=-999.0), weather("d", 0, 0, wind_from=721.0)]))
    by_id = good.set_index("packet_id")
    assert by_id.loc["a", "speed_ms"] == pytest.approx(10.0)
    assert by_id.loc["b", "speed_ms"] == pytest.approx(10.0)
    assert np.isnan(by_id.loc["c", "speed_ms"])
    assert np.isnan(by_id.loc["d", "from_deg"])


def test_duplicate_ids_keep_earliest_arrival_regardless_of_file_order(tmp_path):
    rows = [thermal("dup", 1, 0, 5, 0.9), thermal("dup", 1, 0, 2, 0.1), thermal("dup", 1, 0, 2, 0.1)]
    values = []
    for order, name in ((rows, "a"), (rows[::-1], "b")):
        store = PacketStore.load(write_dataset(tmp_path / name, thermal_rows=order))
        view = store.view("CAL01", 10)
        values.append((view.thermal["value"].tolist(), view.thermal["available_step"].tolist()))
        assert sorted(store.quarantine["reason"]) == ["conflicting_duplicate", "duplicate"]
    assert values[0] == values[1] == ([0.1], [2])


# --- temporal isolation ----------------------------------------------------

def test_view_excludes_packets_that_have_not_arrived(tmp_path):
    rows = [thermal("early", 1, 3, 4, 0.2), thermal("late", 2, 3, 9, 0.9)]
    view = PacketStore.load(write_dataset(tmp_path, thermal_rows=rows)).view("CAL01", 6)
    assert view.thermal["packet_id"].tolist() == ["early"]
    assert view.thermal["event_step"].tolist() == [3]
    assert view.thermal["available_step"].tolist() == [4]


def test_changing_unavailable_packets_cannot_change_predictions(tmp_path, static):
    base = default_thermal()
    future = [thermal(f"f{i}", IGNITION + i, 4, 7 + i, 0.99) for i in range(1, 9)]
    garbage = [thermal(f"f{i}", 100 + i, 1, 50, 0.01, source="DRONE_A") for i in range(1, 9)]
    preds = []
    for name, extra in (("a", future), ("b", garbage), ("c", [])):
        store = PacketStore.load(write_dataset(tmp_path / name, thermal_rows=base + extra))
        preds.append(predict_checkpoint(store.view("CAL01", 6), static, None, CFG))
    for other in preds[1:]:
        for key, arr in preds[0].items():
            np.testing.assert_array_equal(arr, other[key], err_msg=key)


def test_delayed_packet_updates_the_state_at_its_event_time(tmp_path, static):
    rows = [thermal("delayed", 40 * 64 + 40, 2, 8, 0.95)]
    store = PacketStore.load(write_dataset(tmp_path, thermal_rows=rows))
    before = reconstruct(store.view("CAL01", 6), static, CFG)
    after = reconstruct(store.view("CAL01", 8), static, CFG)
    assert after.p_affected[40, 40] > max(0.1, 10 * before.p_affected[40, 40])
    assert after.freshness[40, 40] == 6


# --- quality and reconstruction --------------------------------------------

def test_contradicting_reading_is_downweighted_not_discarded(tmp_path):
    rows = [thermal(f"n{i}", c, 3, 3, 0.05) for i, c in enumerate((1000, 1001, 1002, 1064, 1066))]
    rows.append(thermal("odd", 1065, 3, 3, 0.95, source="DRONE_A", quality=1.0))
    view = PacketStore.load(write_dataset(tmp_path, thermal_rows=rows)).view("CAL01", 6)
    r = dict(zip(view.thermal["packet_id"], packet_reliability(view.thermal)["reliability"]))
    assert 0.0 < r["odd"] < r["n0"] < 1.0


def test_contradictory_observations_raise_uncertainty(tmp_path, static):
    cell = 40 * 64 + 40
    agree = [thermal("a", cell, 5, 5, 0.05), thermal("b", cell, 5, 5, 0.05, source="DRONE_A")]
    clash = [thermal("a", cell, 5, 5, 0.9), thermal("b", cell, 5, 5, 0.05, source="DRONE_A")]
    out = {}
    for name, rows in (("agree", agree), ("clash", clash)):
        store = PacketStore.load(write_dataset(tmp_path / name, thermal_rows=rows))
        out[name] = predict_checkpoint(store.view("CAL01", 6), static, None, CFG)
    assert out["clash"]["source_agreement"][cell] < out["agree"]["source_agreement"][cell]
    assert out["clash"]["confidence"][cell] < out["agree"]["confidence"][cell]


def test_missing_sensors_never_mean_certainly_no_fire(tmp_path, static):
    store = PacketStore.load(write_dataset(tmp_path, thermal_rows=[thermal("x", 1, 0, 40, 0.1)]))
    pred = predict_checkpoint(store.view("CAL01", 12), static, None, CFG)
    assert pred["observed"].sum() == 0
    assert np.isnan(pred["freshness_steps"]).all()
    burnable = pred["burnable"] == 1
    assert (pred["p_affected_now"][burnable] > 0).all()
    assert (pred["uncertainty_30m"][burnable] >= 0.3).all()
    assert pred["p_affected_now"][4095] == 0


def test_evidence_decays_as_it_ages(tmp_path, static):
    cell = 45 * 64 + 45
    store = PacketStore.load(write_dataset(tmp_path, thermal_rows=[thermal("x", cell, 2, 2, 0.95)]))
    no_spread = BlackoutConfig(spread_scale=0.0)  # isolate the decay of the belief itself
    fresh = reconstruct(store.view("CAL01", 2), static, no_spread)
    stale = reconstruct(store.view("CAL01", 14), static, no_spread)
    assert stale.p_burning[45, 45] < fresh.p_burning[45, 45] * 0.6
    assert stale.weight[45, 45] < fresh.weight[45, 45] * 0.1


# --- forecasting -----------------------------------------------------------

def test_prediction_outputs_cover_all_cells_and_horizons(data_dir, static):
    view = PacketStore.load(data_dir).view("CAL01", 12)
    pred = predict_checkpoint(view, static, None, CFG)
    for key in ("p_burning_now", "p_affected_now", "p_new_affected_30m", "p_new_affected_60m",
                "uncertainty_30m", "uncertainty_60m", "confidence"):
        assert pred[key].shape == (4096,), key
        assert ((pred[key] >= 0) & (pred[key] <= 1)).all(), key
    assert (pred["p_burning_now"] <= pred["p_affected_now"] + 1e-9).all()
    assert (pred["p_new_affected_30m"] <= pred["p_new_affected_60m"] + 1e-9).all()
    assert (pred["p_new_affected_60m"] <= 1 - pred["p_affected_now"] + 1e-9).all()
    assert pred["p_new_affected_60m"].sum() > 0


def test_inference_is_reproducible_and_needs_no_truth(tmp_path):
    root = write_dataset(tmp_path / "data")
    (root / "calibration_truth.csv").unlink()
    hashes = []
    for name in ("one", "two"):
        out = run_inference(root, ["BLIND01", "BLIND02"], tmp_path / name, CFG, calibration=None)
        manifest = json.loads((out / "manifest.json").read_text())
        hashes.append({k: v for k, v in manifest["artifacts"].items() if k.startswith("predictions")})
    assert hashes[0] == hashes[1]
    assert len(hashes[0]) == 4


# --- calibration and evaluation --------------------------------------------

def test_calibration_refuses_blind_scenarios(data_dir, static):
    with pytest.raises(ValueError, match="CAL01"):
        fit_calibration(data_dir, static, CFG, scenario_id="BLIND01")


def test_evaluation_scores_saved_predictions_and_detects_tampering(data_dir, static, tmp_path):
    cal = fit_calibration(data_dir, static, CFG)
    out = run_inference(data_dir, ["CAL01"], tmp_path / "run", CFG, calibration=cal)
    report = evaluate_run(out, data_dir)
    assert {r["cutoff_step"] for r in report["per_checkpoint"]} == {6, 12}
    assert {"thermal_threshold", "reliability_fusion", "blackout"} <= set(report["aggregate"])
    assert "new30_brier" in report["aggregate"]["blackout"]
    # a constant base-rate guess: 3 affected cells of 4095 burnable
    rate = 3 / 4095
    assert report["aggregate"]["base_rate_reference"]["affected_brier"] == pytest.approx(rate * (1 - rate))
    target = out / "predictions" / "CAL01_t006.csv"
    target.write_text(target.read_text() + "\n")
    with pytest.raises(TamperedRunError):
        evaluate_run(out, data_dir)


def test_inference_modules_never_reference_truth():
    pkg = Path(__file__).resolve().parents[1] / "fireline" / "blackout"
    for name in ("packet_store", "normalization", "quality", "reconstruction", "forecasting",
                 "uncertainty", "pipeline", "tactical"):
        src = (pkg / f"{name}.py").read_text(encoding="utf-8")
        assert "calibration_truth" not in src, name
        assert "from .evaluation" not in src and "fit_calibration" not in src, name


# --- tactical --------------------------------------------------------------

def test_tactical_plan_is_valid_and_leaves_contracts_untouched(data_dir, static):
    specs_before, fleet_before = dict(UNIT_SPECS), [u.to_dict() for u in fleet()]
    pred = predict_checkpoint(PacketStore.load(data_dir).view("CAL01", 12), static, None, CFG)
    result = plan_from_prediction(pred, static, wind_uv=(-8.0, 0.0))
    check = validate_action_plan(result.plan, result.state, result.scenario)
    assert check.valid, check.rejected
    assert dict(UNIT_SPECS) == specs_before
    assert [u.to_dict() for u in fleet()] == fleet_before


def test_tactical_holds_units_whose_targets_are_uncertain(data_dir, static):
    pred = predict_checkpoint(PacketStore.load(data_dir).view("CAL01", 12), static, None, CFG)
    pred = {**pred, "uncertainty_30m": np.ones(4096)}
    result = plan_from_prediction(pred, static, wind_uv=(-8.0, 0.0))
    assert result.plan.assignments
    assert all(a.task in ("hold", "refill") for a in result.plan.assignments)


def test_kernel_cell_flips_rows_between_dataset_and_kernel():
    assert kernel_cell(0) == (63, 0)
    assert kernel_cell(4095) == (0, 63)


def test_top_level_reports_are_hashed(tmp_path):
    (tmp_path / "loco.json").write_text("{}")
    hash_reports(tmp_path)
    recorded = json.loads((tmp_path / "report_manifest.json").read_text())
    assert recorded == {"loco.json": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"}
