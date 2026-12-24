"""Application service facade for NASA FIRMS satellite fire intelligence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from ..persistence.store import RunStore
from .config import BoundingBox, SatelliteConfig
from .geo import VIIRS_NOMINAL_RESOLUTION_M, approx_bbox_dimensions_km
from .ingestion import SatelliteIngestionPipeline
from .models import IngestionResult
from .providers.nasa_firms import NasaFirmsProvider
from .scheduler import SatelliteScheduler

RESOLUTION_NOTE = (
    f"VIIRS active-fire nominal pixel resolution is ~{int(VIIRS_NOMINAL_RESOLUTION_M)} m at nadir "
    "(pixels grow toward the swath edge; see scan/track in km). Each point is the centre of a "
    "detection pixel, not an exact fire location. Data are near-real-time (NRT) polar-orbit "
    "overpass detections, not continuous live monitoring, and are not mapped to 100 m simulation cells."
)


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _is_auth_error_text(text: Any) -> bool:
    """FirmsAuthError messages mention authentication or the MAP_KEY."""
    lower = str(text or "").lower()
    return "authentication" in lower or "map_key" in lower


def _covers(outer: dict[str, float] | None, inner: BoundingBox, tolerance: float = 0.01) -> bool:
    return bool(outer) and (outer["west"] <= inner.west + tolerance and outer["south"] <= inner.south + tolerance
                            and outer["east"] >= inner.east - tolerance and outer["north"] >= inner.north - tolerance)


class SatelliteService:
    """Coordinates configuration, ingestion, persistence queries, status, and scheduler."""

    def __init__(
        self,
        *,
        store: RunStore,
        config: SatelliteConfig | None = None,
        provider: NasaFirmsProvider | None = None,
        now_fn: Any | None = None,
    ) -> None:
        self.config = config or SatelliteConfig.from_env()
        self.store = store
        self.provider = provider or NasaFirmsProvider(self.config)
        self.pipeline = SatelliteIngestionPipeline(self.config, self.store, self.provider)
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        lock_path = None
        if str(self.store.db_path) != ":memory:":
            lock_path = self.store.db_path.with_suffix(".scheduler.lock")
        self.scheduler = SatelliteScheduler(
            run_fn=self.refresh,
            interval_s=self.config.poll_interval_s,
            backoff_base_s=max(1.0, min(self.config.backoff_base_s * 60.0, 60.0)),
            backoff_max_s=self.config.poll_interval_s,
            run_immediately=False,
            lock_path=lock_path,
        )

    def start_scheduler_if_enabled(self) -> bool:
        if self.config.scheduler_enabled and self.config.is_configured:
            return self.scheduler.start()
        return False

    def shutdown(self) -> None:
        self.scheduler.stop()

    @property
    def is_busy(self) -> bool:
        return self.pipeline.in_progress

    def refresh(
        self,
        *,
        sources: tuple[str, ...] | None = None,
        bbox: BoundingBox | None = None,
        day_range: int | None = None,
    ) -> IngestionResult:
        return self.pipeline.run(sources=sources, bbox=bbox, day_range=day_range)

    def _classify_observation_freshness(
        self,
        latest_obs_dt: datetime | None,
        now: datetime,
    ) -> tuple[str, float | None]:
        if latest_obs_dt is None:
            return ("none", None)
        age_minutes = max(0.0, (now - latest_obs_dt).total_seconds() / 60.0)
        age_hours = age_minutes / 60.0
        if age_hours <= self.config.recent_threshold_hours:
            return ("recent", round(age_minutes, 1))
        if age_hours <= self.config.delayed_threshold_hours:
            return ("delayed", round(age_minutes, 1))
        return ("stale", round(age_minutes, 1))

    def get_status(self, bbox: BoundingBox | None = None) -> dict[str, Any]:
        """Compute honest operational status separating reachability, fetch time, and observation age."""
        now = self._now_fn()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        last_attempt = self.store.get_latest_satellite_ingestion(successful_only=False)
        bb = bbox or self.config.bbox
        if bbox is None:
            last_success = self.store.get_latest_satellite_ingestion(successful_only=True)
        else:  # only a check that covered this area says anything about it
            last_success = next((i for i in self.store.list_satellite_ingestions(limit=200)
                                 if i["status"] in ("ok", "empty", "partial") and _covers(i.get("bbox"), bbox)), None)
        # Freshness describes the monitored region, so it is computed from detections inside the bbox.
        latest_obs_utc = self.store.get_latest_satellite_observation_timestamp_in_bbox(
            west=bb.west, south=bb.south, east=bb.east, north=bb.north
        )
        latest_obs_any_utc = self.store.get_latest_satellite_observation_timestamp()
        latest_obs_dt = _parse_iso_utc(latest_obs_utc)
        obs_freshness, obs_age_min = self._classify_observation_freshness(latest_obs_dt, now)

        total_count = self.store.count_satellite_observations()
        bbox_count = self.store.count_satellite_observations(
            west=bb.west, south=bb.south, east=bb.east, north=bb.north
        )

        provider_reachable: bool | None = (
            last_attempt["provider_reachable"] if last_attempt is not None else None
        )
        raw_error = last_attempt.get("error") if last_attempt is not None else None
        safe_error = self.config.scrub(str(raw_error)) if raw_error else None
        last_failed_auth = bool(
            last_attempt is not None
            and last_attempt["status"] == "failed"
            and any(
                s.get("status") == "failed" and _is_auth_error_text(s.get("error"))
                for s in (last_attempt.get("sources") or [])
            )
        )

        # Top-level indicator. Never says LIVE: FIRMS VIIRS data are polar-orbit overpass
        # detections (several passes per day), so the most it can honestly be is a recent pass.
        if not self.config.is_configured:
            state, state_label = "not_configured", "NOT CONFIGURED"
        elif last_failed_auth:
            state, state_label = "auth_error", "KEY REJECTED"
        elif last_attempt is not None and last_attempt["status"] == "failed" and not provider_reachable:
            state, state_label = "offline", "OFFLINE"
        elif latest_obs_dt is not None:
            if obs_freshness == "recent":
                state, state_label = "recent", "RECENT PASS"
            elif obs_freshness == "delayed":
                state, state_label = "delayed", "DELAYED"
            else:
                state, state_label = "stale", "STALE"
        elif last_success is not None:
            state, state_label = "no_data", "NO DETECTIONS"
        else:
            state = "offline" if provider_reachable is False else "no_data"
            state_label = "OFFLINE" if provider_reachable is False else "NO DATA YET"

        source_availability = self._source_availability(now)

        last_fetch_age_min: float | None = None
        if last_success and last_success.get("finished_at"):
            fetch_dt = _parse_iso_utc(last_success["finished_at"])
            if fetch_dt is not None:
                last_fetch_age_min = round(max(0.0, (now - fetch_dt).total_seconds() / 60.0), 1)

        return {
            "api_configured": self.config.is_configured,
            "provider_reachable": provider_reachable,
            "state": state,
            "state_label": state_label,
            "data_freshness": obs_freshness,
            "observation_freshness": obs_freshness,
            "latest_observation_utc": latest_obs_utc,
            "latest_observation_any_region_utc": latest_obs_any_utc,
            "source_availability": source_availability,
            "observation_age_minutes": obs_age_min,
            "last_ingestion_attempt": last_attempt,
            "last_successful_ingestion": last_success,
            "last_fetch_age_minutes": last_fetch_age_min,
            "observation_count": total_count,
            "observation_count_in_bbox": bbox_count,
            "sources": list(self.config.sources),
            "default_bbox": bb.to_dict(),
            "bbox_dimensions_km": approx_bbox_dimensions_km(bb),
            "day_range": self.config.day_range,
            "poll_interval_seconds": self.config.poll_interval_s,
            "scheduler_enabled": self.config.scheduler_enabled,
            "scheduler_running": self.scheduler.is_running,
            "scheduler_role": self.scheduler.role,
            "ingestion_in_progress": self.is_busy,
            "recent_threshold_hours": self.config.recent_threshold_hours,
            "delayed_threshold_hours": self.config.delayed_threshold_hours,
            "resolution_note": RESOLUTION_NOTE,
            "error": safe_error,
        }

    def _source_availability(self, now: datetime) -> list[dict[str, Any]]:
        """Per configured source: FIRMS-reported data coverage and whether it is current."""
        try:
            stored = self.store.get_satellite_source_availability()
        except Exception:
            stored = {}
        today = now.date()
        out = []
        for src in self.config.sources:
            rec = stored.get(src.upper())
            if rec is None:
                out.append({"source": src, "min_date": None, "max_date": None, "checked_at": None,
                            "lag_days": None, "current": None,
                            "note": "Coverage not yet checked (runs with each refresh)."})
                continue
            try:
                lag = (today - datetime.fromisoformat(rec["max_date"]).date()).days
            except ValueError:
                lag = None
            current = lag is not None and lag <= 2
            note = None if current else (
                f"FIRMS reports no {src} data after {rec['max_date']}; this source is not currently delivering."
            )
            out.append({"source": src, **rec, "lag_days": lag, "current": current, "note": note})
        return out

    def list_ingestions(self, *, limit: int = 20, status: str | None = None) -> dict[str, Any]:
        rows = self.store.list_satellite_ingestions(limit=limit, status=status)
        for r in rows:
            if r.get("error"):
                r["error"] = self.config.scrub(str(r["error"]))
        return {
            "count": len(rows),
            "total": self.store.count_satellite_ingestions(status=status),
            "ingestions": rows,
        }

    def get_observations(
        self,
        *,
        west: float | None = None,
        south: float | None = None,
        east: float | None = None,
        north: float | None = None,
        hours: float | None = None,
        satellite: str | None = None,
        limit: int = 500,
    ) -> dict[str, Any]:
        """Validate query parameters and return persisted satellite observations."""
        # Validate partial/complete bounding box pairs.
        if (west is not None) != (east is not None):
            raise ValueError("Both 'west' and 'east' must be provided together.")
        if (south is not None) != (north is not None):
            raise ValueError("Both 'south' and 'north' must be provided together.")
        if west is not None and east is not None:
            if not (-180.0 <= west < east <= 180.0):
                raise ValueError("Invalid longitude bounds: require -180 <= west < east <= 180.")
        if south is not None and north is not None:
            if not (-90.0 <= south < north <= 90.0):
                raise ValueError("Invalid latitude bounds: require -90 <= south < north <= 90.")

        since_utc: str | None = None
        if hours is not None:
            if hours <= 0 or hours > 24 * 30:
                raise ValueError("'hours' must be > 0 and <= 720.")
            now = self._now_fn()
            if now.tzinfo is None:
                now = now.replace(tzinfo=timezone.utc)
            since_utc = (now - timedelta(hours=float(hours))).isoformat()

        safe_limit = max(1, min(int(limit), 2000))
        rows = self.store.query_satellite_observations(
            west=west,
            south=south,
            east=east,
            north=north,
            since_utc=since_utc,
            satellite=satellite,
            limit=safe_limit,
        )
        total_matching = self.store.count_satellite_observations(
            west=west,
            south=south,
            east=east,
            north=north,
            since_utc=since_utc,
            satellite=satellite,
        )

        bbox_out = {
            "west": west if west is not None else self.config.bbox.west,
            "south": south if south is not None else self.config.bbox.south,
            "east": east if east is not None else self.config.bbox.east,
            "north": north if north is not None else self.config.bbox.north,
        }
        return {
            "count": len(rows),
            "total_matching": total_matching,
            "truncated": total_matching > len(rows),
            "limit": safe_limit,
            "since_utc": since_utc,
            "bbox": bbox_out if (west is not None or south is not None) else None,
            "default_bbox": self.config.bbox.to_dict(),
            "satellite_filter": satellite.upper() if satellite else None,
            "resolution_note": RESOLUTION_NOTE,
            "observations": rows,
        }
