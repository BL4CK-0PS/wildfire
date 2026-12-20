"""Satellite active-fire ingestion pipeline with overlap protection and SQLite persistence."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from threading import Lock
from uuid import uuid4

from ..persistence.store import RunStore
from .config import BoundingBox, SatelliteConfig
from .models import IngestionResult, IngestionSourceResult
from .normalization import InvalidCSVError, normalize_firms_csv
from .providers.nasa_firms import FirmsAuthError, FirmsError, NasaFirmsProvider

logger = logging.getLogger(__name__)


class SatelliteIngestionPipeline:
    """Orchestrates fetch -> validate/normalize -> persist with non-overlapping lock."""

    def __init__(
        self,
        config: SatelliteConfig,
        store: RunStore,
        provider: NasaFirmsProvider | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.provider = provider or NasaFirmsProvider(config)
        self._run_lock = Lock()

    @property
    def in_progress(self) -> bool:
        return self._run_lock.locked()

    def _refresh_availability(self) -> dict[str, dict[str, str]]:
        """Fetch FIRMS per-dataset coverage; on failure fall back to last stored values."""
        fetch = getattr(self.provider, "fetch_data_availability", None)
        if callable(fetch):
            try:
                avail = fetch()
                if avail:
                    self.store.save_satellite_source_availability(avail, datetime.now(timezone.utc).isoformat())
                    return avail
            except FirmsError as exc:
                logger.info("FIRMS data_availability check failed (non-fatal): %s", self.config.scrub(str(exc)))
            except Exception as exc:  # never let the availability probe break ingestion
                logger.info("FIRMS data_availability check error (non-fatal): %s", type(exc).__name__)
        try:
            return self.store.get_satellite_source_availability()
        except Exception:
            return {}

    def run(
        self,
        *,
        sources: tuple[str, ...] | None = None,
        bbox: BoundingBox | None = None,
        day_range: int | None = None,
    ) -> IngestionResult:
        """Execute one controlled ingestion cycle.

        Prevents overlapping jobs via a non-blocking lock; returns status='busy'
        immediately if another ingestion is already executing.
        """
        started_at = datetime.now(timezone.utc).isoformat()
        ingestion_id = f"ing_{uuid4().hex[:16]}"

        if not self._run_lock.acquire(blocking=False):
            finished_at = datetime.now(timezone.utc).isoformat()
            return IngestionResult(
                ingestion_id=ingestion_id,
                started_at=started_at,
                finished_at=finished_at,
                status="busy",
                provider_reachable=None,
                error="Satellite ingestion already in progress.",
            )

        try:
            resolved_sources = sources if sources is not None else self.config.sources
            resolved_bbox = bbox if bbox is not None else self.config.bbox
            resolved_days = self.config.day_range if day_range is None else int(day_range)

            if not self.config.is_configured:
                finished_at = datetime.now(timezone.utc).isoformat()
                return IngestionResult(
                    ingestion_id=ingestion_id,
                    started_at=started_at,
                    finished_at=finished_at,
                    status="not_configured",
                    provider_reachable=None,
                    error="NASA_FIRMS_MAP_KEY is not configured.",
                )

            source_results: list[IngestionSourceResult] = []
            total_fetched = 0
            total_valid = 0
            total_inserted = 0
            total_duplicates = 0
            total_quarantined = 0
            reachable_count = 0
            failed_count = 0
            errors: list[str] = []

            availability = self._refresh_availability()

            for source in resolved_sources:
                avail = availability.get(source.upper())
                data_max_date = avail["max_date"] if avail else None
                note: str | None = None
                if data_max_date is not None:
                    window_start = (datetime.now(timezone.utc) - timedelta(days=resolved_days)).date().isoformat()
                    if data_max_date < window_start:
                        note = (
                            f"FIRMS data_availability reports no {source} data after {data_max_date}; "
                            "an empty result for this source does not mean the area is fire-free."
                        )
                try:
                    fetch_res = self.provider.fetch_area_csv(
                        source,
                        bbox=resolved_bbox,
                        day_range=resolved_days,
                    )
                    reachable_count += 1
                    norm = normalize_firms_csv(
                        fetch_res.raw_csv,
                        source,
                        ingested_at=fetch_res.fetched_at,
                    )
                    inserted, db_dups = self.store.save_satellite_observations(norm.observations)
                    dup_total = norm.duplicate_count + db_dups
                    quarantined_count = len(norm.quarantined)

                    if norm.quarantined:
                        logger.warning(
                            "Quarantined %d invalid FIRMS row(s) from %s (first reason: %s)",
                            quarantined_count,
                            source,
                            self.config.scrub(norm.quarantined[0].reason),
                        )

                    src_status = "ok" if norm.observations else "empty"
                    source_results.append(
                        IngestionSourceResult(
                            source=source,
                            status=src_status,
                            fetched_rows=norm.total_rows,
                            valid_rows=len(norm.observations),
                            inserted_rows=inserted,
                            duplicate_rows=dup_total,
                            quarantined_rows=quarantined_count,
                            http_status=fetch_res.http_status,
                            error=None,
                            note=note,
                            data_max_date=data_max_date,
                        )
                    )
                    total_fetched += norm.total_rows
                    total_valid += len(norm.observations)
                    total_inserted += inserted
                    total_duplicates += dup_total
                    total_quarantined += quarantined_count

                except FirmsAuthError as exc:
                    failed_count += 1
                    msg = self.config.scrub(str(exc))
                    errors.append(f"{source}: {msg}")
                    source_results.append(
                        IngestionSourceResult(
                            source=source,
                            status="failed",
                            http_status=exc.status_code,
                            error=msg,
                        )
                    )
                    # Stop querying remaining sources with the same invalid key.
                    logger.error("NASA FIRMS authentication failed for %s: %s", source, msg)
                    break

                except (FirmsError, InvalidCSVError) as exc:
                    failed_count += 1
                    msg = self.config.scrub(str(exc))
                    errors.append(f"{source}: {msg}")
                    http_status = exc.status_code if isinstance(exc, FirmsError) else 200
                    if isinstance(exc, InvalidCSVError):
                        reachable_count += 1
                    source_results.append(
                        IngestionSourceResult(
                            source=source,
                            status="failed",
                            http_status=http_status,
                            error=msg,
                        )
                    )
                    logger.warning("Satellite ingestion failed for %s: %s", source, msg)

                except Exception as exc:
                    failed_count += 1
                    msg = self.config.scrub(f"Unexpected error: {type(exc).__name__}")
                    errors.append(f"{source}: {msg}")
                    source_results.append(
                        IngestionSourceResult(
                            source=source,
                            status="failed",
                            error=msg,
                        )
                    )
                    logger.exception("Unexpected error during satellite ingestion for %s", source)

            finished_at = datetime.now(timezone.utc).isoformat()
            provider_reachable = reachable_count > 0

            if failed_count == 0 and total_valid == 0:
                status = "empty"
            elif failed_count == 0:
                status = "ok"
            elif reachable_count > 0:
                status = "partial"
            else:
                status = "failed"

            error_summary = "; ".join(errors) if errors else None
            if error_summary:
                error_summary = self.config.scrub(error_summary)

            result = IngestionResult(
                ingestion_id=ingestion_id,
                started_at=started_at,
                finished_at=finished_at,
                status=status,
                provider_reachable=provider_reachable,
                sources=source_results,
                total_fetched=total_fetched,
                total_valid=total_valid,
                total_inserted=total_inserted,
                total_duplicates=total_duplicates,
                total_quarantined=total_quarantined,
                error=error_summary,
            )

            try:
                self.store.save_satellite_ingestion(
                    ingestion_id=result.ingestion_id,
                    started_at=result.started_at,
                    finished_at=result.finished_at,
                    status=result.status,
                    provider_reachable=result.provider_reachable,
                    bbox=resolved_bbox.to_dict(),
                    day_range=resolved_days,
                    sources=[s.to_dict() for s in result.sources],
                    total_fetched=result.total_fetched,
                    total_valid=result.total_valid,
                    total_inserted=result.total_inserted,
                    total_duplicates=result.total_duplicates,
                    total_quarantined=result.total_quarantined,
                    error=result.error,
                )
            except Exception as exc:
                logger.warning("Failed to record satellite ingestion audit row: %s", type(exc).__name__)

            return result
        finally:
            self._run_lock.release()
