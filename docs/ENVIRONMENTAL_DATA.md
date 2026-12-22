# Satellite & Environmental Data Provider

Module: `fireline/environment/` (data supply only). UI: `frontend/environment.html` (Thermal Data, Weather,
Historical Data, Data Sources), linked with `frontend/satellite.html` (Satellite Imagery).

This module **collects, validates, normalizes, stores and delivers** real external data to the existing ML /
simulation system. It does **not** train, run or modify models, detect or predict fire, or touch other
members' modules. (Fire detection — NASA FIRMS — and the simulation are separate modules and are not used here.)

## 1. Sources integrated (all real, no credentials needed)

| Source | What | Endpoint |
|---|---|---|
| NASA GIBS (WMTS EPSG:4326 *best*) | Satellite imagery tiles + metadata: MODIS Terra/Aqua, VIIRS SNPP/NOAA-20/NOAA-21 true & false colour, HLS 30 m, VIIRS/MODIS thermal layers | `gibs.earthdata.nasa.gov` (see `docs/SATELLITE_INTEGRATION.md`) |
| ORNL DAAC MODIS Web Service | **MOD11A2 / MYD11A2 Version 6.1** land surface temperature (8-day, 1 km) with QC, view time, clear-sky fields | `modis.ornl.gov/rst/api/v1/` |
| Open-Meteo Forecast API | Current conditions (model estimate), hourly & daily forecast | `api.open-meteo.com/v1/forecast` |
| Open-Meteo Historical Weather API | ERA5 (0.25°) and ERA5-Land (0.1°) hourly reanalysis | `archive-api.open-meteo.com/v1/archive` |

### Verified facts used (with source)

- **MOD11A2 / MYD11A2 v6.1** (NASA CMR collection records, DOI `10.5067/MODIS/MOD11A2.061`,
  `10.5067/MODIS/MYD11A2.061`): "Each pixel value in the MOD11A2 is a simple average of all the corresponding
  MOD11A1 LST pixels collected within that 8-day period." The same record states **Terra MODIS acquisitions
  ceased on December 1, 2026**, so MOD11A2 ends there; MYD11A2 (Aqua) continues.
- **MOD11 C6.1 User's Guide** (LP DAAC public document `MOD11_User_Guide_V61.pdf`), Table 14: `LST_Day_1km` /
  `LST_Night_1km` uint16, K, valid 7500–65535, fill 0, scale 0.02; `Day_view_time` / `Night_view_time` hrs,
  fill 255, scale 0.1, **local solar time** = UTC + longitude/15 (§3.2); `Clear_sky_days` "the days in
  clear-sky conditions and with validate LSTs". Table 18 (QC bits, bit 0 = LSB): bits 1–0 mandatory QA
  (00 good, 01 other quality, 10 not produced due to cloud, 11 not produced other), bits 3–2 data quality,
  bits 5–4 emissivity error (≤0.01/≤0.02/≤0.04/>0.04), bits 7–6 LST error (≤1 K/≤2 K/≤3 K/>3 K).
- **ORNL**: max 10 composite dates per subset request (error text from the service); subset rows are
  north-to-south, row-major — verified by comparing 4 grid pixels with single-pixel queries (4/4 identical).
  Pixel centres are computed by the inverse sinusoidal projection (sphere radius 6371007.181 m, MOD11A2
  StructMetadata).
- **Open-Meteo** (docs pages): "Current conditions are based on 15-minutely weather model data" (→ stored as
  `model_estimate`, *not* an observation); best_match "automatically combines the most suitable weather models"
  and the response does not report the model/resolution; response lat/lon is the centre of the grid cell used.
  ERA5 "0.25° (~25 km)", hourly, 1940 to present, "Daily with 5 days delay"; ERA5-Land "0.1° (~11 km)", 1950 to
  present, same delay. precipitation/rain = preceding-hour sum, shortwave_radiation = preceding-hour mean,
  wind_gusts_10m = preceding-hour max in the forecast API but **instant** in the historical API. Data licence
  CC BY 4.0. Open-Meteo does **not** state the wind-direction convention.

### Not integrated (and why)

- **Daily MOD11A1 / MYD11A1** are distributed only through NASA Earthdata Login-protected services (LP DAAC
  Data Pool, AppEEARS). No Earthdata credential is configured, so daily values are not retrieved; the 8-day
  products (averages of the daily ones) are. Daily *thermal imagery* (GIBS MODIS/VIIRS LST and brightness
  temperature layers) is available in the Satellite Imagery workspace, with values decoded only from NASA's
  colour table.
- **In-situ station observations**: none of the integrated sources provide them. "Current weather" is a model
  estimate and is labelled as such everywhere.

## 2. Datasets (categories)

| `dataset` | `record_kind` | Product ids | Spatial | Temporal |
|---|---|---|---|---|
| `satellite_imagery` | `imagery_reference` | GIBS layer ids | product's imagery resolution | daily / per acquisition |
| `thermal` | `satellite_retrieval` | `MOD11A2.061`, `MYD11A2.061` | 1 km (926.6 m sinusoidal cell), every pixel centred in the region | 8-day composite |
| `weather_current` | `model_estimate` | `open-meteo:best_match:current` | not reported by Open-Meteo | 15-minutely model data |
| `weather_forecast` | `model_forecast` | `open-meteo:best_match:hourly`, `…:daily` | not reported by Open-Meteo | hourly; daily (local day, UTC bounds) |
| `historical` | `reanalysis` | `era5`, `era5_land` | 0.25° / 0.1° grid cell | hourly |

Forecasts and historical data are separate datasets; every query and export is scoped to exactly one dataset,
so they cannot mix.

**Variables.** Weather / forecast / reanalysis hourly: `temperature_2m`, `relative_humidity_2m`,
`dew_point_2m`, `apparent_temperature`, `rain`, `precipitation`, `wind_speed_10m`, `wind_direction_10m`,
`wind_gusts_10m`, `pressure_msl`, `surface_pressure`, `cloud_cover`, `shortwave_radiation`. Daily forecast:
`temperature_2m_max/min`, `apparent_temperature_max/min`, `precipitation_sum`, `rain_sum`,
`precipitation_hours`, `wind_speed_10m_max`, `wind_gusts_10m_max`, `wind_direction_10m_dominant`,
`shortwave_radiation_sum`. Thermal: `land_surface_temperature_day`, `land_surface_temperature_night` (°C,
land *surface* temperature — kept separate from 2 m *air* temperature).

ERA5-Land through Open-Meteo returned values only for temperature, humidity and dew point for recent dates
(checked 2026-12-22); other variables are stored as missing with the reason. ERA5 is the default.

## 3. Canonical record schema

One row per value (long format). Source: `fireline/environment/records.py`.

| Column | Meaning |
|---|---|
| `record_id` | deterministic id from dataset, product, variable, coordinates, observation time (duplicate prevention) |
| `dataset`, `record_kind` | category and kind (see above) |
| `source`, `product_id` | organisation/service and source product id |
| `variable`, `value`, `unit` | value after unit normalization; `null` when the source gave none (never filled) |
| `latitude`, `longitude` | pixel centre or model grid-cell centre (WGS84) |
| `observation_time_utc`, `observation_end_utc` | valid time, or period start/end (8-day composite, daily) |
| `retrieval_time_utc` | when this platform retrieved it |
| `spatial_resolution`, `temporal_resolution`, `aggregation` | as stated by the source (`instant`, `preceding_hour_sum`, `8_day_mean_of_daily`, `daily_max`, …) |
| `quality_flag`, `quality_ok`, `quality_detail` | decoded source QC (MODIS bits) or `not_assessed`; plausible-range check; JSON detail |
| `missing`, `missing_reason` | e.g. "LST not produced due to cloud effects (QC)", "not yet published (ERA5 ~5 days delay)" |
| `source_meta` | JSON: raw values (e.g. LST integer, scale factor, kelvin), request URL, tile, processing date, requested vs grid coordinates |

Validation: timestamps must carry a timezone (naive timestamps are rejected, not guessed) and are normalized to
`YYYY-MM-DDTHH:MM:SSZ`; coordinates must be valid; non-finite values become missing; unit strings are checked
against the requested units (a mismatch rejects the retrieval); values outside physically plausible ranges are
kept but flagged `failed_range_check`. Re-retrieval upserts by `record_id` (updates, never duplicates). Every
retrieval (success or failure) is logged in `env_retrievals` for freshness tracking.

Storage: own SQLite file `artifacts/environment/environment.db` (`FIRELINE_ENV_DB_PATH`), separate from the run
store.

## 4. API endpoints (`/api/environment`)

| Method & path | Purpose |
|---|---|
| `GET /sources` | sources, latest retrieval per dataset/product, collector state |
| `GET /datasets` | per dataset/product: coverage, observation period, last retrieval, freshness, record/missing/quality counts |
| `GET /records?dataset=&variables=&products=&start=&end=&bbox=W,S,E,N&quality=all\|present\|ok\|good&kind=&limit=&offset=` | canonical records with date-range, geographic, variable, source and quality filters |
| `GET /export?dataset=&format=csv\|parquet&…filters` | download (CSV, or Parquet with per-column descriptions in the schema metadata) |
| `POST /collect/{dataset}` | retrieve now (`weather_current`/`weather_forecast`, `historical?start&end&model`, `thermal?start&end&products`, `satellite_imagery?days`) |
| `GET /weather/current` | latest current conditions (refreshed if older than 15 min) |
| `GET /weather/forecast?part=hourly\|daily&hours=` | latest forecast run (refreshed if older than 1 h) |
| `GET /historical?start&end&model&variables` | reanalysis series (retrieved on demand when not stored) |
| `GET /thermal/periods?product&part=day\|night&quality=ok\|good\|all` | per-composite region statistics of stored LST (collects incrementally when older than 24 h) |
| `GET /thermal/pixels?period&product&part` | every stored pixel of one composite with value, QC, view time |
| `GET /ml/schema` | delivery schema + the inspected ML input requirements |
| `GET /ml/mission-inputs?source=current\|forecast&at=` | `MissionConfig` environmental fields, validated against the contract |
| `GET /ml/features?dataset=…` | wide table (one row per time/location/product, one column per variable, units listed once) |

## 5. Delivery to the ML system

Inspected (not modified): `fireline.contracts.MissionConfig` → `models.Scenario` takes `wind_speed` (m/s, 0–60),
`wind_dir_deg` (clockwise from north **toward** which the wind blows — `CoordinateConvention`) and `moisture`
(gravimetric fuel moisture 0.05–0.8). `fireline.data.pipeline.ingest_and_audit` takes 64×64 cell records
(fuel, moisture, elevation, firebreak).

`/ml/mission-inputs` supplies `wind_speed` (Open-Meteo `wind_speed_10m`, m/s) and `wind_dir_deg`
= (`wind_direction_10m` + 180) mod 360, **assuming** the meteorological "from" convention (Open-Meteo does not
state it; the assumption is returned in the response). The result is validated by constructing
`MissionConfig`. `moisture` is **not provided**: fuel moisture is a vegetation property; producing it from
weather needs a fuel-moisture model, which is outside a data provider's responsibility. The 1 km LST is **not**
resampled to the 100 m grid (that would claim a resolution the data does not have); it is delivered at native
pixel centres through `/records`, `/ml/features` and exports.

## 6. Running

```bash
# start (port 8000 API, 8080 UI); optional background collection
ENV_COLLECTOR_ENABLED=true .venv/bin/uvicorn fireline.api:app --host 127.0.0.1 --port 8000
.venv/bin/python -m http.server 8080 --bind 127.0.0.1 --directory frontend
# open http://127.0.0.1:8080/environment.html#thermal   (or satellite.html)
# stop: Ctrl+C in each terminal (or kill the two PIDs)
```

First thermal retrieval of the whole region takes several minutes (ORNL answers a full-region band request in
~30 s and 8 bands are needed per product per 10 composites); later retrievals are incremental.

## 7. Tests

- Fixture-based unit tests (no network): `tests/test_environment.py`.
- Live tests (real services): `FIRELINE_LIVE_TESTS=1 .venv/bin/python -m pytest tests/test_live_environment.py`.
- Browser verification (running servers, collected data):
  `cd scripts/browser && FIRELINE_API_URL=http://127.0.0.1:8001 FIRELINE_UI_URL=http://127.0.0.1:8081 node verify_environment.js`.

## 8. Limitations

- Daily MOD11A1/MYD11A1 need NASA Earthdata Login (not configured) → 8-day composites only.
- Terra MODIS ended 2026-12-01 (NASA): MOD11A2 has no newer composites.
- ORNL publishes composites after processing (latest MYD11A2 seen: period starting 2026-12-03 on 2026-12-22).
- ERA5/ERA5-Land lag ~5 days; the newest hours are stored as missing ("not yet published"), never filled.
- Open-Meteo forecast resolution/model is not reported by the API; stated as such.
- Single weather point (region centre → nearest model grid cell); thermal covers every 1 km pixel in the region.
- Wind-direction "from" convention is an assumption (stated in every ML response).
