"""Phase 2: degradation, post-calibration, selection, freeze and closed-loop safeguards."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fireline.agents import UNIT_SPECS
from fireline.blackout.calibration import fit_calibration
from fireline.blackout.closedloop import run_episode
from fireline.blackout.degrade import DEGRADATIONS, degrade
from fireline.blackout.experiments import choose
from fireline.blackout.freeze import FrozenCandidateError, freeze, run_blind
from fireline.blackout.packet_store import PacketStore
from fireline.blackout.pipeline import predict_checkpoint
from fireline.blackout.probability import apply_post, fit_post
from fireline.blackout.reconstruction import StaticContext
from fireline.blackout.schemas import BlackoutConfig

from test_blackout import CFG, write_dataset

OUTPUT_SCHEMA = {
    "p_burning_now", "p_affected_now", "p_new_affected_30m", "p_new_affected_60m",
    "uncertainty_30m", "uncertainty_60m", "confidence", "observed", "freshness_steps",
    "source_agreement", "burnable", "fuel_estimate", "state_timestamp_step",
}


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("phase2"))


@pytest.fixture(scope="module")
def static(data_dir):
    return StaticContext.load(data_dir)


@pytest.fixture(scope="module")
def calibration(data_dir, static):
    return fit_calibration(data_dir, static, CFG)


@pytest.mark.parametrize("name", sorted(DEGRADATIONS))
def test_degradation_is_deterministic_and_never_reveals_later_packets(data_dir, name):
    view = PacketStore.load(data_dir).view("CAL01", 12)
    original = view.thermal.copy(), view.weather.copy()
    first, second = (degrade(view, name, seed=3) for _ in range(2))
    pd.testing.assert_frame_equal(first.thermal, second.thermal)
    pd.testing.assert_frame_equal(first.weather, second.weather)
    for frame in (first.thermal, first.weather):
        assert (frame["available_step"] <= 12).all()
    pd.testing.assert_frame_equal(view.thermal, original[0])
    pd.testing.assert_frame_equal(view.weather, original[1])


def test_regional_blackout_removes_one_block_only(data_dir):
    view = PacketStore.load(data_dir).view("CAL01", 12)
    out = degrade(view, "region_fire_16", seed=3)
    lost = view.thermal[~view.thermal["packet_id"].isin(out.thermal["packet_id"])]
    iy, ix = divmod(view.ignition_cell, 64)
    assert len(lost) > 0
    assert (np.abs(lost["cell"] // 64 - iy) <= 8).all() and (np.abs(lost["cell"] % 64 - ix) <= 8).all()


@pytest.mark.parametrize("kind", ["temperature", "isotonic"])
def test_post_calibration_is_monotone_and_bounded(kind):
    rng = np.random.default_rng(0)
    p = rng.random(2000)
    y = (rng.random(2000) < p**3).astype(float)
    post = fit_post(kind, p, y)
    out = apply_post(post, np.linspace(0, 1, 101))
    assert ((out >= 0) & (out <= 1)).all()
    assert (np.diff(out) >= -1e-12).all()
    assert np.mean((apply_post(post, p) - y) ** 2) <= np.mean((p - y) ** 2)


def test_truth_of_held_out_checkpoint_cannot_change_the_fit(tmp_path, static, data_dir):
    changed = write_dataset(tmp_path)
    truth = pd.read_csv(changed / "calibration_truth.csv")
    truth.loc[truth["cutoff_step"] == 12, ["burning_now", "affected_now"]] = 1
    truth.to_csv(changed / "calibration_truth.csv", index=False)
    a = fit_calibration(data_dir, static, CFG, exclude_steps=(12,))
    b = fit_calibration(changed, static, CFG, exclude_steps=(12,))
    assert a["models"] == b["models"] and a["filter"] == b["filter"] and a["sensor"] == b["sensor"]


def test_predictions_keep_schema_and_probability_bounds(data_dir, static, calibration):
    pred = predict_checkpoint(PacketStore.load(data_dir).view("BLIND01", 12), static, calibration, CFG)
    assert set(pred) == OUTPUT_SCHEMA
    for key, value in pred.items():
        if key.startswith("p_"):
            assert np.isfinite(value).all() and (value >= 0).all() and (value <= 1).all(), key


def test_confidence_is_lower_where_nothing_was_observed(data_dir, static, calibration):
    pred = predict_checkpoint(PacketStore.load(data_dir).view("CAL01", 12), static, calibration, CFG)
    burnable = pred["burnable"] == 1
    seen, unseen = burnable & (pred["observed"] == 1), burnable & (pred["observed"] == 0)
    assert pred["confidence"][unseen].mean() < pred["confidence"][seen].mean()


def test_selection_requires_both_holdouts():
    scores = {
        "current": {"loco": 0.10, "forward": 0.10},
        "better_loco_only": {"loco": 0.05, "forward": 0.20},
        "better_both": {"loco": 0.08, "forward": 0.09},
    }
    assert choose(scores) == "better_both"
    del scores["better_both"]
    assert choose(scores) == "current"


def test_frozen_candidate_runs_blind_without_truth_and_rejects_tampering(tmp_path, calibration):
    root = write_dataset(tmp_path / "data")
    (root / "calibration_truth.csv").unlink()
    frozen = freeze(root, calibration, CFG, tmp_path / "candidate")
    out = run_blind(frozen, root, tmp_path / "blind")
    assert len(list((out / "predictions").glob("BLIND*.csv"))) == 4
    assert not list((out / "predictions").glob("CAL*.csv"))

    spec = json.loads((frozen / "candidate.json").read_text())
    spec["config"]["seed"] += 1
    (frozen / "candidate.json").write_text(json.dumps(spec))
    with pytest.raises(FrozenCandidateError):
        run_blind(frozen, root, tmp_path / "blind2")


def test_changed_input_data_invalidates_the_frozen_candidate(tmp_path, calibration):
    root = write_dataset(tmp_path / "data")
    frozen = freeze(root, calibration, CFG, tmp_path / "candidate")
    packets = root / "thermal_packets.csv"
    packets.write_text(packets.read_text() + "\n")
    with pytest.raises(FrozenCandidateError, match="thermal_packets"):
        run_blind(frozen, root, tmp_path / "blind")


@pytest.mark.parametrize("arm", ["oracle", "blackout", "blackout_uncertainty"])
def test_closed_loop_episode_is_paired_deterministic_and_respects_contracts(data_dir, calibration, arm):
    before = dict(UNIT_SPECS)
    cfg = BlackoutConfig(ensemble_members=4)
    a = run_episode(arm, seed=5, ticks=6, calibration=calibration, cfg=cfg, data_dir=data_dir)
    b = run_episode(arm, seed=5, ticks=6, calibration=calibration, cfg=cfg, data_dir=data_dir)
    assert a == b
    assert a["proposed_actions"] >= a["rejected_actions"] >= 0
    assert a["burned_area_ha"] > 0
    assert dict(UNIT_SPECS) == before


def test_expected_count_mode_marks_as_many_burning_cells_as_the_probabilities_imply(data_dir, static):
    from fireline.blackout.tactical import plan_from_prediction

    p = np.zeros(4096)
    p[[100, 101, 2000, 3000]] = [0.9, 0.8, 0.45, 0.2]   # expected count 2.35 -> 2 cells
    pred = {"p_burning_now": p, "p_affected_now": np.maximum(p, 0.01), "p_new_affected_60m": p * 0.1,
            "uncertainty_30m": np.zeros(4096), "confidence": np.ones(4096)}
    cfg = BlackoutConfig(tactical_mode="expected_count", tactical_burning=0.99)
    result = plan_from_prediction(pred, static, (-5.0, 0.0), cfg)
    burning = np.argwhere(result.state.burn_state == 1)
    expected = {(63 - 100 // 64, 100 % 64), (63 - 101 // 64, 101 % 64)}
    assert {tuple(c) for c in burning} == expected
    plain = plan_from_prediction(pred, static, (-5.0, 0.0), BlackoutConfig(tactical_burning=0.99))
    assert int((plain.state.burn_state == 1).sum()) == 0
