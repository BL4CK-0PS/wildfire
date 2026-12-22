"""LIVE tests of the environmental data provider against the real services (no fixtures).

Opt-in:  FIRELINE_LIVE_TESTS=1 .venv/bin/python -m pytest tests/test_live_environment.py -v
Sources: Open-Meteo Forecast + Historical APIs, ORNL DAAC MODIS Web Service (MOD11A2/MYD11A2 v6.1).
"""

from __future__ import annotations

import csv
import io
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from fireline.environment import EnvironmentConfig, EnvironmentService
from fireline.environment import ml

LIVE = os.environ.get("FIRELINE_LIVE_TESTS") == "1"
pytestmark = pytest.mark.skipif(not LIVE, reason="set FIRELINE_LIVE_TESTS=1 to run live environmental-data tests")

# A ~3 km box at the region centre keeps the ORNL request small (a few pixels).
SMALL = (76.685, 11.335, 76.715, 11.365)


@pytest.fixture()
def svc(tmp_path: Path) -> EnvironmentService:
    s = EnvironmentService(EnvironmentConfig(db_path=str(tmp_path / "live.db"), region=SMALL, point=(11.35, 76.70),
                                             forecast_days=3))
    yield s
    s.shutdown()


def test_live_current_and_forecast(svc: EnvironmentService) -> None:
    res = svc.collect_forecast()
    assert [r["records"] > 0 for r in res] == [True, True, True]
    cur = svc.store.query("weather_current", limit=None)
    by = {r["variable"]: r for r in cur}
    assert set(by) >= {"temperature_2m", "relative_humidity_2m", "dew_point_2m", "apparent_temperature", "rain",
                       "precipitation", "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m", "pressure_msl",
                       "cloud_cover", "shortwave_radiation"}
    t = by["temperature_2m"]
    assert t["unit"] == "°C" and -20 < t["value"] < 45 and t["record_kind"] == "model_estimate"
    age = datetime.now(timezone.utc) - datetime.fromisoformat(t["observation_time_utc"].replace("Z", "+00:00"))
    assert abs(age) < timedelta(hours=2)  # current = within the last 15-minute model step
    assert by["wind_speed_10m"]["unit"] == "m/s" and by["pressure_msl"]["unit"] == "hPa"
    hourly = svc.store.count("weather_forecast", **svc.filters(dataset="weather_forecast",
                                                                products="open-meteo:best_match:hourly",
                                                                variables="temperature_2m"))
    assert hourly == 72  # 3 forecast days x 24 h
    out = ml.mission_inputs(svc)
    assert 0 <= out["fields"]["wind_speed"] <= 60 and 0 <= out["fields"]["wind_dir_deg"] < 360
    assert out["fields"]["wind_dir_deg"] == round((out["source_values"]["wind_direction_10m_from"] + 180) % 360, 1)


def test_live_era5_history_and_export(svc: EnvironmentService) -> None:
    end = date.today() - timedelta(days=10)  # past the documented ~5-day ERA5 delay
    start = end - timedelta(days=2)
    r = svc.collect_historical(start, end, "era5")
    assert r["records"] == 3 * 24 * 13
    rows = svc.store.query("historical", limit=None, variables=["temperature_2m"])
    assert len(rows) == 72 and all(x["value"] is not None for x in rows)
    assert rows[0]["latitude"] % 0.25 == pytest.approx(0, abs=1e-6)  # ERA5 0.25° grid-cell centre
    assert rows[0]["observation_time_utc"] == f"{start.isoformat()}T00:00:00Z"
    body, _, _ = svc.export("historical", "csv", variables="temperature_2m")
    assert len(list(csv.DictReader(io.StringIO(body.decode())))) == 72


def test_live_modis_lst_small_area(svc: EnvironmentService) -> None:
    res = svc.collect_thermal(date.today() - timedelta(days=40), date.today(), products=["MYD11A2"])
    assert "error" not in res[0], res
    rows = svc.store.query("thermal", limit=None)
    assert rows and all(r["product_id"] == "MYD11A2.061" for r in rows)
    w, s, e, n = SMALL
    assert all(w <= r["longitude"] <= e and s <= r["latitude"] <= n for r in rows)
    vals = [r for r in rows if r["value"] is not None]
    assert vals, "every pixel missing in 40 days is implausible for this region"
    for r in vals:
        assert r["value"] == pytest.approx(r["source_meta"]["raw"] * 0.02 - 273.15, abs=0.01)
        assert -30 < r["value"] < 70 and r["quality_detail"]["mandatory_qa"] in ("00", "01")
    for r in rows:
        if r["value"] is None:
            assert r["quality_flag"] in ("not_produced_cloud", "not_produced_other", "missing") and r["missing_reason"]
