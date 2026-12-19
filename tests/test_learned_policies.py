"""Integration of Foundry / Adaptive learned policies into live runs and the intelligence API."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fireline.api import create_app
from fireline.application import SimulationOrchestrator
from fireline.application import learned_policies as lp
from fireline.contracts import MissionConfig

REPO = Path(__file__).resolve().parents[1]
HAS_FOUNDRY = any((REPO / "artifacts/foundry/checkpoints").glob("*/weights.pt"))


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    """No registry DB and no env overrides unless a test sets them."""
    monkeypatch.setenv("FIRELINE_FORGE_DB", str(tmp_path / "forge.sqlite3"))
    monkeypatch.delenv("FIRELINE_FOUNDRY_CHECKPOINT", raising=False)
    monkeypatch.delenv("FIRELINE_ADAPTIVE_CHECKPOINT", raising=False)
    lp.clear_cache()


@pytest.fixture()
def client(tmp_path):
    with TestClient(create_app(db_path=str(tmp_path / "runs.db"))) as c:
        yield c


def _fake_checkpoint(root: Path, name: str) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "metadata.json").write_text("{}", encoding="utf-8")
    (d / "weights.pt").write_bytes(b"x")
    return d


def test_env_override_must_be_valid_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("FIRELINE_FOUNDRY_CHECKPOINT", str(tmp_path / "nope"))
    src = lp.resolve_foundry_source()
    assert not src.available and src.origin == "env" and not src.promoted


def test_registry_champion_is_promoted_and_beats_latest(tmp_path):
    ckpt = _fake_checkpoint(tmp_path, "champ")
    conn = sqlite3.connect(lp._forge_db())
    conn.execute("CREATE TABLE adaptive_models (model_id TEXT, checkpoint_path TEXT, status TEXT)")
    conn.execute("INSERT INTO adaptive_models VALUES ('m1', ?, 'champion')", (str(ckpt),))
    conn.commit()
    conn.close()
    src = lp.resolve_adaptive_source()
    assert (src.origin, src.promoted, src.model_id) == ("registry_champion", True, "m1")


def test_latest_checkpoint_is_never_labelled_promoted(monkeypatch, tmp_path):
    monkeypatch.setenv("FIRELINE_ARTIFACTS_ROOT", str(tmp_path))
    _fake_checkpoint(tmp_path / "artifacts/foundry/checkpoints", "mdl_x")
    src = lp.resolve_foundry_source()
    assert src.available and src.origin == "latest_checkpoint" and src.promoted is False


def test_missing_checkpoint_falls_back_to_risk_aware(monkeypatch, tmp_path):
    monkeypatch.setenv("FIRELINE_ADAPTIVE_CHECKPOINT", str(tmp_path / "missing"))
    cfg = MissionConfig(seed=7, steps=6)
    learned = SimulationOrchestrator(config=cfg, policy="adaptive_ppo")
    baseline = SimulationOrchestrator(config=cfg, policy="risk_aware")
    for _ in range(cfg.steps):
        learned.step()
        baseline.step()
    summary = learned.build_result_summary()
    assert summary["learned_policy"]["active"] is False
    assert "does not point" in summary["learned_policy"]["error"]
    assert summary["burned_cells"] == baseline.build_result_summary()["burned_cells"]


@pytest.mark.skipif(not (HAS_FOUNDRY and lp.torch_available()), reason="needs torch + foundry checkpoint")
def test_real_foundry_checkpoint_drives_run_without_fallback():
    cfg = MissionConfig(seed=7, steps=8)
    orch = SimulationOrchestrator(config=cfg, policy="foundry_learned")
    for _ in range(cfg.steps):
        orch.step()
    info = orch.build_result_summary()["learned_policy"]
    assert info["active"] is True and info["decisions"] > 0
    assert info["fallbacks"] == 0 and info["promoted"] is False


def test_api_status_and_registries_read_only(client, tmp_path):
    body = client.get("/api/intelligence/status").json()
    assert set(body["policies"]) == {"foundry_learned", "adaptive_ppo"}
    assert body["registry_present"] is False
    for url in ("/api/foundry/models", "/api/foundry/promotions",
                "/api/adaptive/models", "/api/adaptive/promotions", "/api/forge/experiments"):
        assert client.get(url).status_code == 200
    assert not (tmp_path / "forge.sqlite3").exists()  # reading must never create the registry


def test_api_accepts_learned_policy_for_background_run(client):
    r = client.post("/api/runs", json={"scenario": {"seed": 7, "steps": 3}, "policy": "adaptive_ppo"})
    assert r.status_code == 202


def test_compare_validates_input(client):
    assert client.post("/api/intelligence/compare", json={"policies": ["bogus"]}).status_code == 422
    dup = client.post("/api/intelligence/compare", json={"policies": ["greedy", "greedy"]})
    assert dup.status_code == 422
    too_long = client.post("/api/intelligence/compare", json={"steps": 9999})
    assert too_long.status_code == 422


def test_compare_runs_baselines(client):
    r = client.post("/api/intelligence/compare",
                    json={"policies": ["freeburn", "risk_aware"], "steps": 6, "seeds": [7]})
    assert r.status_code == 200
    rows = {x["policy"]: x for x in r.json()["results"]}
    assert rows["risk_aware"]["mean"]["burned_area_ha"] <= rows["freeburn"]["mean"]["burned_area_ha"]


def test_completed_learned_run_results_serialize(client, monkeypatch, tmp_path):
    """Regression: RunResultResponse forbids extras, so learned_policy must be a declared field."""
    import time

    monkeypatch.setenv("FIRELINE_ADAPTIVE_CHECKPOINT", str(tmp_path / "missing"))  # exercise fallback path
    rid = client.post("/api/runs", json={"scenario": {"seed": 7, "steps": 4}, "policy": "adaptive_ppo"}).json()["run_id"]
    for _ in range(100):
        if client.get(f"/api/runs/{rid}/status").json()["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)
    res = client.get(f"/api/runs/{rid}/results")
    assert res.status_code == 200, res.text
    assert res.json()["learned_policy"]["active"] is False
