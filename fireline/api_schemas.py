from datetime import date as Date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .contracts import MissionConfig, MissionDelta


PolicyLiteral = Literal[
    "risk_aware",
    "greedy",
    "freeburn",
    "deterministic_optimized",
    "adaption_guided",
    "foundry_learned",
    "adaptive_ppo",
]


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunCreateRequest(APIModel):
    scenario: MissionConfig = Field(default_factory=MissionConfig)
    policy: PolicyLiteral = "risk_aware"
    auto_start: bool = True
    tick_interval_ms: int = Field(default=0, ge=0, le=5000)


class RunCreateResponse(APIModel):
    run_id: str
    status: Literal["created", "queued", "running"]
    message: str


class RunStatusResponse(APIModel):
    run_id: str
    status: Literal[
        "created", "queued", "running", "paused",
        "completed", "failed", "cancelled"
    ]
    current_tick: int = Field(ge=0)
    total_ticks: int = Field(ge=0)
    progress: float = Field(ge=0.0, le=100.0)
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None


class RunResultResponse(APIModel):
    run_id: str
    policy: str
    seed: int
    tick: int
    burned_cells: int
    burned_area_ha: float
    active_cells: int
    extinguished_cells: int
    asset_survival: float
    containment_ratio: float
    resource_drops: int
    firebreak_cells: int = 0
    firebreaks_built: int = 0
    breach_count: int = 0
    spot_ignitions: int = 0
    rejected_actions: int = 0
    fallback_count: int = 0
    config_hash: str | None = None
    sim_minutes: float | None = None
    state_version: int | None = None
    adaption_metrics: dict[str, Any] | None = None
    learned_policy: dict[str, Any] | None = None


class RunSummaryResponse(APIModel):
    run_id: str
    scenario_id: str
    config_hash: str
    policy: str
    status: str
    current_tick: int = Field(ge=0)
    total_ticks: int = Field(ge=0)
    progress: float = Field(ge=0.0, le=100.0)
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    scenario: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None


class RunListResponse(APIModel):
    count: int
    runs: list[RunSummaryResponse]


class RunControlResponse(APIModel):
    run_id: str
    status: str
    message: str


class BenchmarkRequest(APIModel):
    seed: int = 7
    steps: int = Field(default=48, ge=1, le=500)
    # When given, this mission is benchmarked and its own seed/steps apply.
    scenario: MissionConfig | None = None


class PlaceScenarioRequest(APIModel):
    query: str = Field(..., min_length=1, max_length=100)
    date: Date | None = None


class MissionBriefRequest(APIModel):
    brief_text: str = Field(..., min_length=1, max_length=2000)
    base_config: MissionConfig = Field(default_factory=MissionConfig)


class MissionBriefResponse(APIModel):
    updated_config: MissionConfig
    delta: MissionDelta
    fallback_notes: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------
# Satellite Fire Intelligence (Phase 1 NASA FIRMS)
# ------------------------------------------------------------------
class SatelliteBBox(APIModel):
    west: float = Field(ge=-180.0, le=180.0)
    south: float = Field(ge=-90.0, le=90.0)
    east: float = Field(ge=-180.0, le=180.0)
    north: float = Field(ge=-90.0, le=90.0)


class SatelliteSourceResultResponse(APIModel):
    source: str
    status: Literal["ok", "empty", "failed"]
    fetched_rows: int = Field(ge=0)
    valid_rows: int = Field(ge=0)
    inserted_rows: int = Field(ge=0)
    duplicate_rows: int = Field(ge=0)
    quarantined_rows: int = Field(ge=0)
    http_status: int | None = None
    error: str | None = None
    note: str | None = None
    data_max_date: str | None = None


class SatelliteIngestionSummaryResponse(APIModel):
    ingestion_id: str
    started_at: str
    finished_at: str
    status: Literal["ok", "partial", "empty", "failed", "not_configured", "busy"]
    provider_reachable: bool | None = None
    bbox: dict[str, float] | None = None
    day_range: int | None = None
    sources: list[dict[str, Any]] = Field(default_factory=list)
    total_fetched: int = Field(ge=0)
    total_valid: int = Field(ge=0)
    total_inserted: int = Field(ge=0)
    total_duplicates: int = Field(ge=0)
    total_quarantined: int = Field(ge=0)
    error: str | None = None


# ------------------------------------------------------------------
# Weather Observations & Forecast (Open-Meteo)
# ------------------------------------------------------------------
class WeatherRecordResponse(APIModel):
    record_id: str
    provider: str
    latitude: float
    longitude: float
    record_kind: Literal["observed", "forecast"]
    observed_at_utc: str
    fetched_at_utc: str
    temperature_c: float | None = None
    relative_humidity_pct: float | None = None
    precipitation_mm: float | None = None
    wind_speed_ms: float | None = None
    wind_direction_deg: float | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class WeatherStatusResponse(APIModel):
    provider: str
    enabled: bool
    provider_reachable: bool | None = None
    state: Literal["recent", "delayed", "stale", "no_data", "offline", "disabled"]
    state_label: str
    freshness: Literal["recent", "delayed", "stale", "none"]
    age_minutes: float | None = None
    latitude: float
    longitude: float
    last_attempt_utc: str | None = None
    last_success_utc: str | None = None
    current: WeatherRecordResponse | None = None
    forecast: list[WeatherRecordResponse] = Field(default_factory=list)
    error: str | None = None
    note: str


class WeatherRefreshResponse(APIModel):
    status: Literal["ok", "failed", "disabled", "busy"]
    provider: str
    provider_reachable: bool | None = None
    saved_records: int = Field(ge=0)
    observed_count: int = Field(default=0, ge=0)
    forecast_count: int = Field(default=0, ge=0)
    fetched_at_utc: str | None = None
    error: str | None = None


class SatelliteSourceAvailability(APIModel):
    source: str
    min_date: str | None = None
    max_date: str | None = None
    checked_at: str | None = None
    lag_days: int | None = None
    current: bool | None = None
    note: str | None = None


class SatelliteIngestionListResponse(APIModel):
    count: int = Field(ge=0)
    total: int = Field(ge=0)
    ingestions: list[SatelliteIngestionSummaryResponse]


class SatelliteStatusResponse(APIModel):
    api_configured: bool
    provider_reachable: bool | None = None
    state: Literal["recent", "delayed", "stale", "no_data", "offline", "auth_error", "not_configured"]
    state_label: str
    data_freshness: Literal["recent", "delayed", "stale", "none"]
    observation_freshness: Literal["recent", "delayed", "stale", "none"]
    latest_observation_utc: str | None = None
    latest_observation_any_region_utc: str | None = None
    source_availability: list["SatelliteSourceAvailability"] = Field(default_factory=list)
    observation_age_minutes: float | None = None
    last_ingestion_attempt: SatelliteIngestionSummaryResponse | None = None
    last_successful_ingestion: SatelliteIngestionSummaryResponse | None = None
    last_fetch_age_minutes: float | None = None
    observation_count: int = Field(ge=0)
    observation_count_in_bbox: int = Field(ge=0)
    sources: list[str]
    default_bbox: SatelliteBBox
    bbox_dimensions_km: dict[str, float]
    day_range: int = Field(ge=1, le=5)
    poll_interval_seconds: float = Field(gt=0)
    scheduler_enabled: bool
    scheduler_running: bool
    scheduler_role: str = "disabled"
    ingestion_in_progress: bool
    recent_threshold_hours: float = Field(gt=0)
    delayed_threshold_hours: float = Field(gt=0)
    resolution_note: str
    error: str | None = None


class SatelliteObservationResponse(APIModel):
    observation_id: str
    source_dataset: str
    satellite: str
    instrument: str
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    acq_date: str
    acq_time: str
    acq_timestamp_utc: str
    brightness: float | None = None
    bright_ti4: float | None = None
    bright_ti5: float | None = None
    scan: float | None = None
    track: float | None = None
    frp: float | None = None
    confidence: str | None = None
    version: str | None = None
    daynight: str | None = None
    raw_attributes: dict[str, Any] = Field(default_factory=dict)
    ingested_at: str | None = None


class SatelliteObservationsResponse(APIModel):
    count: int = Field(ge=0)
    total_matching: int = Field(ge=0)
    truncated: bool
    limit: int = Field(ge=1, le=2000)
    since_utc: str | None = None
    bbox: SatelliteBBox | None = None
    default_bbox: SatelliteBBox
    satellite_filter: str | None = None
    resolution_note: str
    observations: list[SatelliteObservationResponse]


class SatelliteRefreshRequest(APIModel):
    west: float | None = Field(default=None, ge=-180.0, le=180.0)
    south: float | None = Field(default=None, ge=-90.0, le=90.0)
    east: float | None = Field(default=None, ge=-180.0, le=180.0)
    north: float | None = Field(default=None, ge=-90.0, le=90.0)
    day_range: int | None = Field(default=None, ge=1, le=5)
    sources: list[str] | None = None


class SatelliteRefreshResponse(APIModel):
    ingestion_id: str
    started_at: str
    finished_at: str
    status: Literal["ok", "partial", "empty", "failed", "not_configured", "busy"]
    provider_reachable: bool | None = None
    sources: list[SatelliteSourceResultResponse] = Field(default_factory=list)
    total_fetched: int = Field(ge=0)
    total_valid: int = Field(ge=0)
    total_inserted: int = Field(ge=0)
    total_duplicates: int = Field(ge=0)
    total_quarantined: int = Field(ge=0)
    error: str | None = None


# ------------------------------------------------------------------
# Weather Observations & Forecast (Open-Meteo)
# ------------------------------------------------------------------
class WeatherRecordResponse(APIModel):
    record_id: str
    provider: str
    latitude: float
    longitude: float
    record_kind: Literal["observed", "forecast"]
    observed_at_utc: str
    fetched_at_utc: str
    temperature_c: float | None = None
    relative_humidity_pct: float | None = None
    precipitation_mm: float | None = None
    wind_speed_ms: float | None = None
    wind_direction_deg: float | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class WeatherStatusResponse(APIModel):
    provider: str
    enabled: bool
    provider_reachable: bool | None = None
    state: Literal["recent", "delayed", "stale", "no_data", "offline", "disabled"]
    state_label: str
    freshness: Literal["recent", "delayed", "stale", "none"]
    age_minutes: float | None = None
    latitude: float
    longitude: float
    last_attempt_utc: str | None = None
    last_success_utc: str | None = None
    current: WeatherRecordResponse | None = None
    forecast: list[WeatherRecordResponse] = Field(default_factory=list)
    error: str | None = None
    note: str


class WeatherRefreshResponse(APIModel):
    status: Literal["ok", "failed", "disabled", "busy"]
    provider: str
    provider_reachable: bool | None = None
    saved_records: int = Field(ge=0)
    observed_count: int = Field(default=0, ge=0)
    forecast_count: int = Field(default=0, ge=0)
    fetched_at_utc: str | None = None
    error: str | None = None
