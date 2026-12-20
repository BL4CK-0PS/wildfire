"""Normalized data models for satellite active-fire observations and ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SatelliteObservation:
    """Validated, normalized active-fire detection from a satellite source."""

    observation_id: str
    source_dataset: str
    satellite: str
    instrument: str
    latitude: float
    longitude: float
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
    raw_attributes: dict[str, Any] = field(default_factory=dict)
    ingested_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "source_dataset": self.source_dataset,
            "satellite": self.satellite,
            "instrument": self.instrument,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "acq_date": self.acq_date,
            "acq_time": self.acq_time,
            "acq_timestamp_utc": self.acq_timestamp_utc,
            "brightness": self.brightness,
            "bright_ti4": self.bright_ti4,
            "bright_ti5": self.bright_ti5,
            "scan": self.scan,
            "track": self.track,
            "frp": self.frp,
            "confidence": self.confidence,
            "version": self.version,
            "daynight": self.daynight,
            "raw_attributes": dict(self.raw_attributes),
            "ingested_at": self.ingested_at,
        }


@dataclass(frozen=True)
class QuarantinedRecord:
    """Invalid satellite CSV record rejected during validation."""

    source_dataset: str
    row_number: int
    reason: str
    raw_row: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class NormalizationResult:
    """Outcome of parsing, validating, and deduplicating one FIRMS CSV payload."""

    source_dataset: str
    observations: list[SatelliteObservation]
    quarantined: list[QuarantinedRecord]
    duplicate_count: int
    total_rows: int


@dataclass(frozen=True)
class ProviderFetchResult:
    """Raw HTTP response metadata returned by a satellite data provider."""

    source: str
    raw_csv: str
    row_count: int
    http_status: int
    fetched_at: str
    latency_ms: float


@dataclass(frozen=True)
class IngestionSourceResult:
    """Per-source ingestion summary."""

    source: str
    status: str  # ok | empty | failed
    fetched_rows: int = 0
    valid_rows: int = 0
    inserted_rows: int = 0
    duplicate_rows: int = 0
    quarantined_rows: int = 0
    http_status: int | None = None
    error: str | None = None
    note: str | None = None
    data_max_date: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "note": self.note,
            "data_max_date": self.data_max_date,
            "source": self.source,
            "status": self.status,
            "fetched_rows": self.fetched_rows,
            "valid_rows": self.valid_rows,
            "inserted_rows": self.inserted_rows,
            "duplicate_rows": self.duplicate_rows,
            "quarantined_rows": self.quarantined_rows,
            "http_status": self.http_status,
            "error": self.error,
        }


@dataclass(frozen=True)
class IngestionResult:
    """Aggregate summary of a single satellite ingestion attempt."""

    ingestion_id: str
    started_at: str
    finished_at: str
    status: str  # ok | partial | empty | failed | not_configured | busy
    provider_reachable: bool | None
    sources: list[IngestionSourceResult] = field(default_factory=list)
    total_fetched: int = 0
    total_valid: int = 0
    total_inserted: int = 0
    total_duplicates: int = 0
    total_quarantined: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ingestion_id": self.ingestion_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "provider_reachable": self.provider_reachable,
            "sources": [s.to_dict() for s in self.sources],
            "total_fetched": self.total_fetched,
            "total_valid": self.total_valid,
            "total_inserted": self.total_inserted,
            "total_duplicates": self.total_duplicates,
            "total_quarantined": self.total_quarantined,
            "error": self.error,
        }
