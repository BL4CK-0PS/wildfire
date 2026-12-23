"""Dashboard scenarios are the documented past fires, and the backend accepts them."""
import json
from pathlib import Path

from fastapi.testclient import TestClient

from fireline.api import create_app
from fireline.contracts import MissionConfig

SCENARIOS = Path(__file__).resolve().parent.parent / "frontend" / "data" / "scenarios.json"


def test_scenarios_are_the_past_fires_and_valid_for_the_backend() -> None:
    scenarios = json.loads(SCENARIOS.read_text(encoding="utf-8"))["scenarios"]
    assert [s["id"] for s in scenarios] == ["bandipur_2019", "similipal_2021", "uttarakhand_2024"]
    for s in scenarios:
        assert "ooty" not in json.dumps(s).lower()
        MissionConfig(
            scenario_id=s["id"], seed=s["seed"], steps=s["steps"], wind_speed=s["wind_speed"],
            wind_dir_deg=s["wind_dir_deg"], moisture=s["moisture"], asset_ids=s["asset_ids"],
            ignitions=[{"row": r, "col": c} for r, c in s["ignitions"]],
            assets=[{"row": r, "col": c} for r, c in s["assets"]],
        )


def test_benchmark_scores_the_requested_scenario() -> None:
    client = TestClient(create_app())
    fire = {"scenario_id": "x", "seed": 7, "steps": 6, "wind_speed": 9.0, "moisture": 0.05,
            "ignitions": [{"row": 10, "col": 10}, {"row": 50, "col": 50}]}
    default = client.post("/api/benchmark", json={"seed": 7, "steps": 6})
    custom = client.post("/api/benchmark", json={"seed": 7, "steps": 6, "scenario": fire})
    assert default.status_code == custom.status_code == 200, custom.text
    assert default.json()[0]["burned_area_ha"] != custom.json()[0]["burned_area_ha"]
