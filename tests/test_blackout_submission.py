"""Phase 3: isolated offline inference and the submission package (synthetic fixture only)."""

from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd
import pytest

from fireline.blackout.calibration import fit_calibration
from fireline.blackout.freeze import freeze
from fireline.blackout.reconstruction import StaticContext
from fireline.blackout.submission import (SUBMISSION_COLUMNS, acceptance, build_package,
                                          isolated_inference)

from test_blackout import CFG, write_dataset


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("phase3")
    data = write_dataset(root / "data")
    calibration = fit_calibration(data, StaticContext.load(data), CFG)
    frozen = freeze(data, calibration, CFG, root / "candidate")
    run = isolated_inference(frozen, data, root / "blind")
    package = build_package(frozen, run, data, root / "submission", evidence={})
    return data, frozen, run, package


@pytest.mark.parametrize("statement", [
    "open(sys.argv[1]).read()",
    "import socket; socket.socket().connect(('127.0.0.1', 9))",
])
def test_guard_blocks_truth_and_network(tmp_path, statement):
    truth = tmp_path / "calibration_truth.csv"
    truth.write_text("x")
    code = f"import sys; from fireline.blackout.guard import install_guard; install_guard(); {statement}"
    result = subprocess.run([sys.executable, "-c", code, str(truth)], capture_output=True, text=True)
    assert result.returncode != 0 and "BlackoutGuardError" in result.stderr


def test_isolated_inference_reports_every_blind_checkpoint(built):
    _, _, run, _ = built
    report = json.loads((run / "offline_report.json").read_text())
    assert report["truth_file_present_in_inference_inputs"] is False
    assert report["guard_active"] is True
    assert len(report["checkpoints"]) == 4
    assert report["peak_rss_mb"] > 0


def test_submission_has_schema_and_passes_acceptance(built):
    data, _, _, package = built
    files = sorted((package / "predictions").glob("*.csv"))
    assert [f.name for f in files] == ["BLIND01_t006.csv", "BLIND01_t012.csv",
                                       "BLIND02_t006.csv", "BLIND02_t012.csv"]
    frame = pd.read_csv(files[0])
    assert list(frame.columns) == list(SUBMISSION_COLUMNS) and len(frame) == 4096
    assert not list(package.rglob("calibration_truth.csv"))
    report = acceptance(package, data)
    assert report["passed"], report


def test_acceptance_fails_on_an_edited_prediction(built, tmp_path):
    data, frozen, run, _ = built
    package = build_package(frozen, run, data, tmp_path / "copy", evidence={})
    target = next((package / "predictions").glob("*.csv"))
    target.write_text(target.read_text().replace("BLIND0", "BLINDX", 1))
    report = acceptance(package, data)
    assert not report["passed"] and not report["checks"]["all_artifacts_hashed_and_intact"]
