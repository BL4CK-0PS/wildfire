"""Environmental data provider: collection, validation, freshness, retrieval, export, ML delivery."""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import threading
from pathlib import Path
import time
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable

from .http import JsonClient, SourceError
from .modis_lst import PRODUCTS as LST_PRODUCTS
from .modis_lst import ModisLstProvider
from .open_meteo import ARCHIVE_MODELS, MAX_ARCHIVE_DAYS, OpenMeteoProvider
from .records import COLUMN_DOCS, COLUMNS, DATASETS, RECORD_KINDS, EnvRecord, iso_utc, parse_utc
from .store import DEFAULT_ENV_DB_PATH, EnvStore

logger = logging.getLogger(__name__)

DEFAULT_REGION = (76.45, 11.15, 76.95, 11.55)  # W, S, E, N (Nilgiris / Ooty)
EXPORT_LIMIT = 500_000

# Age after which a dataset is shown as aging / stale (seconds), with the reason.
FRESHNESS = {
    "weather_current": (30 * 60, 3 * 3600, "Open-Meteo current conditions use 15-minutely model data"),
    "weather_forecast": (3 * 3600, 12 * 3600, "forecasts are re-run several times a day"),
    "historical": (36 * 3600, 4 * 86400, "ERA5 updates daily with about 5 days delay"),
    "thermal": (9 * 86400, 20 * 86400, "MOD11A2/MYD11A2 are 8-day composites published after processing"),
    "satellite_imagery": (24 * 3600, 3 * 86400, "GIBS adds a new daily image per product"),
}


class EnvironmentError_(RuntimeError):
    def __init__(self, message: str, *, code: str, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


def _env_float(name: str, default: float) -> float:
    try:
        v = float(os.environ.get(name, "").strip() or default)
        return v if math.isfinite(v) else default
    except ValueError:
        return default


def region_around(lat: float, lon: float) -> tuple[float, float, float, float]:
    """West, south, east, north of the monitored area around a place: about 50 km by 45 km."""
    return (round(max(-180.0, lon - 0.25), 3), round(max(-90.0, lat - 0.2), 3),
            round(min(180.0, lon + 0.25), 3), round(min(90.0, lat + 0.2), 3))


@dataclass(frozen=True)
class EnvironmentConfig:
    db_path: str = str(DEFAULT_ENV_DB_PATH)
    region: tuple[float, float, float, float] = DEFAULT_REGION
    point: tuple[float, float] = (11.35, 76.70)  # lat, lon for point weather (region centre)
    forecast_days: int = 7
    collector_enabled: bool = False
    current_max_age_s: float = 15 * 60
    forecast_max_age_s: float = 60 * 60
    thermal_max_age_s: float = 24 * 3600
    thermal_default_days: int = 120

    def __post_init__(self) -> None:
        w, s, e, n = self.region
        if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
            raise ValueError(f"invalid region {self.region}")
        lat, lon = self.point
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"invalid point {self.point}")
        if not (1 <= self.forecast_days <= 16):
            raise ValueError("forecast_days must be 1..16")

    @classmethod
    def from_env(cls) -> "EnvironmentConfig":
        region = tuple(_env_float(f"GIBS_REGION_{k}", d) for k, d in zip(("WEST", "SOUTH", "EAST", "NORTH"), DEFAULT_REGION))
        try:
            cls(region=region)  # type: ignore[arg-type]
        except ValueError:
            region = DEFAULT_REGION
        w, s, e, n = region
        return cls(
            db_path=os.environ.get("FIRELINE_ENV_DB_PATH", "").strip() or str(DEFAULT_ENV_DB_PATH),
            region=region,  # type: ignore[arg-type]
            point=(round((s + n) / 2, 4), round((w + e) / 2, 4)),
            forecast_days=int(max(1, min(16, _env_float("ENV_FORECAST_DAYS", 7)))),
            collector_enabled=os.environ.get("ENV_COLLECTOR_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"},
        )


class EnvironmentService:
    def __init__(self, config: EnvironmentConfig | None = None, *, store: EnvStore | None = None,
                 open_meteo: OpenMeteoProvider | None = None, modis: ModisLstProvider | None = None,
                 imagery: Any = None, now_fn: Callable[[], datetime] | None = None) -> None:
        self.config = config or EnvironmentConfig.from_env()
        self.store = store or EnvStore(self.config.db_path)
        self.open_meteo = open_meteo or OpenMeteoProvider()
        self.modis = modis or ModisLstProvider()
        self.imagery = imagery
        self._now = now_fn or (lambda: datetime.now(timezone.utc))
        self._locks = {k: threading.Lock() for k in ("forecast", "thermal", "historical", "imagery")}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._places: dict[tuple[float, float], EnvironmentService] = {}
        self._places_lock = threading.Lock()

    def at(self, lat: float | None, lon: float | None) -> "EnvironmentService":
        """This service for another place, with its own database so readings from two places never mix."""
        if lat is None or lon is None:
            return self
        key = (round(lat, 3), round(lon, 3))
        with self._places_lock:
            if key not in self._places:
                base = self.config.db_path
                path = base if base == ":memory:" else str(Path(base).parent / "places" / f"{key[0]}_{key[1]}.db")
                self._places[key] = EnvironmentService(
                    replace(self.config, db_path=path, region=region_around(*key), point=key, collector_enabled=False),
                    open_meteo=self.open_meteo, modis=self.modis, now_fn=self._now,
                    imagery=self.imagery.at(*key) if self.imagery is not None else None)
            return self._places[key]

    # ------------------------------------------------------------------ collection
    def _run(self, *, dataset: str, source: str, product_id: str, request: dict[str, Any],
             fetch: Callable[[], Iterable[EnvRecord]]) -> dict[str, Any]:
        started = iso_utc(self._now())
        try:
            recs = list(fetch())
        except (SourceError, ValueError) as exc:
            code = getattr(exc, "code", "invalid_request")
            self.store.log_retrieval(dataset=dataset, source=source, product_id=product_id, started=started,
                                     finished=iso_utc(self._now()), ok=False, records=0, inserted=0, updated=0,
                                     error=f"{code}: {exc}", request=request)
            logger.warning("environment retrieval failed: %s %s: %s", dataset, product_id, exc)
            raise
        inserted, updated = self.store.upsert(recs)
        self.store.log_retrieval(dataset=dataset, source=source, product_id=product_id, started=started,
                                 finished=iso_utc(self._now()), ok=True, records=len(recs), inserted=inserted,
                                 updated=updated, error=None, request=request)
        logger.info("environment retrieval ok: %s %s records=%d new=%d updated=%d", dataset, product_id,
                    len(recs), inserted, updated)
        return {"dataset": dataset, "product_id": product_id, "records": len(recs), "inserted": inserted,
                "updated": updated, "missing": sum(r.missing for r in recs),
                "quality_ok": sum(r.quality_ok for r in recs), "retrieved_at": started}

    def collect_forecast(self) -> list[dict[str, Any]]:
        """Current + hourly + daily from one Open-Meteo call (stored as separate datasets/products)."""
        with self._locks["forecast"]:
            lat, lon = self.config.point
            retrieved = self._now()
            holder: dict[str, list[EnvRecord]] = {}

            def fetch_all() -> list[EnvRecord]:
                holder.update(self.open_meteo.forecast(lat, lon, days=self.config.forecast_days, retrieved=retrieved))
                return holder["current"]

            req = {"key": "point", "latitude": lat, "longitude": lon, "forecast_days": self.config.forecast_days}
            out = [self._run(dataset="weather_current", source="Open-Meteo", product_id="open-meteo:best_match:current",
                             request=req, fetch=fetch_all)]
            for part in ("hourly", "daily"):
                out.append(self._run(dataset="weather_forecast", source="Open-Meteo",
                                     product_id=f"open-meteo:best_match:{part}", request=req,
                                     fetch=lambda p=part: holder[p]))
            return out

    def collect_historical(self, start: date, end: date, model: str = "era5") -> dict[str, Any]:
        if model not in ARCHIVE_MODELS:
            raise EnvironmentError_(f"model must be one of {sorted(ARCHIVE_MODELS)}", code="invalid_model")
        today = self._now().date()
        if end > today:
            raise EnvironmentError_("historical end date is in the future; use the forecast dataset",
                                    code="future_date")
        if start < date(1940 if model == "era5" else 1950, 1, 1) or end < start:
            raise EnvironmentError_("invalid historical date range", code="invalid_range")
        if (end - start).days + 1 > MAX_ARCHIVE_DAYS:
            raise EnvironmentError_(f"at most {MAX_ARCHIVE_DAYS} days per collection", code="range_too_large")
        lat, lon = self.config.point
        with self._locks["historical"]:
            return self._run(dataset="historical", source="Open-Meteo archive", product_id=model,
                             request={"key": f"{start}/{end}", "latitude": lat, "longitude": lon, "model": model},
                             fetch=lambda: self.open_meteo.archive(lat, lon, start, end, model=model,
                                                                   retrieved=self._now()))

    def collect_thermal(self, start: date | None = None, end: date | None = None,
                        products: Iterable[str] = ("MOD11A2", "MYD11A2"), *, full: bool = False) -> list[dict[str, Any]]:
        """Incremental by default: composites already stored are skipped, except the newest stored one."""
        end = end or self._now().date()
        start = start or end - timedelta(days=self.config.thermal_default_days)
        if end < start or (end - start).days > 400:
            raise EnvironmentError_("thermal range must be 0-400 days", code="invalid_range")
        out = []
        with self._locks["thermal"]:
            for p in products:
                if p not in LST_PRODUCTS:
                    raise EnvironmentError_(f"unknown thermal product {p}", code="invalid_product")
                stored = [t[:10] for t in self.store.distinct_times("thermal", LST_PRODUCTS[p]["product_id"])]
                skip = set() if full or not stored else set(stored[:-1])
                try:
                    out.append(self._run(dataset="thermal", source="ORNL DAAC", product_id=LST_PRODUCTS[p]["product_id"],
                                         request={"key": "region", "start": str(start), "end": str(end),
                                                  "region": list(self.config.region), "skipped_stored": len(skip)},
                                         fetch=lambda p=p, skip=skip: self.modis.fetch(
                                             p, self.config.region, start, end, retrieved=self._now(), skip_dates=skip)))
                except SourceError as exc:
                    out.append({"dataset": "thermal", "product_id": LST_PRODUCTS[p]["product_id"], "error": str(exc),
                                "code": exc.code})
        return out

    def collect_imagery(self, days: int = 7) -> dict[str, Any]:
        """Imagery references (layer, date, tile addresses) for GIBS products over the region."""
        if self.imagery is None:
            raise EnvironmentError_("imagery service not configured", code="imagery_unavailable", status=503)
        lat = (self.config.region[1] + self.config.region[3]) / 2
        lon = (self.config.region[0] + self.config.region[2]) / 2
        bbox = dict(zip(("west", "south", "east", "north"), self.config.region))

        def fetch() -> list[EnvRecord]:
            from ..satellite.imagery import ImageryError
            try:
                catalog = self.imagery.list_products()
            except ImageryError as exc:
                raise SourceError(f"GIBS capabilities unavailable: {exc}", code="gibs_unavailable") from None
            retrieved = self._now()
            recs: list[EnvRecord] = []
            for p in catalog["products"]:
                if not p.get("available") or not p.get("latest_date"):
                    continue
                latest = date.fromisoformat(p["latest_date"])
                for k in range(days):
                    d = latest - timedelta(days=k)
                    md = self.imagery.metadata(p["id"], d.isoformat(), bbox=bbox)
                    if not md["available"]:
                        continue
                    t = md["tiles_for_bbox"]
                    ext = "png" if p.get("format") == "image/png" else "jpeg"
                    tiles = [f"{p['id']}/default/{d.isoformat()}/{p['tile_matrix_set']}/{t['level']}/{r}/{c}.{ext}"
                             for r in range(t["row_min"], t["row_max"] + 1) for c in range(t["col_min"], t["col_max"] + 1)]
                    start = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
                    recs.append(EnvRecord(
                        dataset="satellite_imagery", record_kind="imagery_reference", source="NASA GIBS (WMTS EPSG:4326 best)",
                        product_id=p["id"], variable="imagery_tiles_for_region", value=None, unit=None,
                        latitude=round(lat, 6), longitude=round(lon, 6), observation_time_utc=iso_utc(start),
                        observation_end_utc=iso_utc(start + timedelta(days=1) - timedelta(seconds=1)),
                        retrieval_time_utc=iso_utc(retrieved),
                        spatial_resolution=f"{p.get('imagery_resolution')} imagery pixels",
                        temporal_resolution=p.get("temporal_resolution") or "daily",
                        aggregation="daily_composite" if p.get("coverage") == "daily" else "per_acquisition",
                        quality_flag="reference", quality_ok=True,
                        quality_detail={"advertised_by_gibs": True, "coverage_model": p.get("coverage")},
                        source_meta={"title": p.get("title"), "name": p.get("name"), "platform": p.get("platform"),
                                     "instrument": p.get("instrument"), "measurement": p.get("measurement"),
                                     "tile_matrix_set": p.get("tile_matrix_set"), "level": t["level"],
                                     "format": p.get("format"), "region": bbox,
                                     "gibs_base": "https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/",
                                     "gibs_tiles": tiles,
                                     "proxy_tile_template": f"/api/satellite/imagery/tiles/{p['id']}/{d.isoformat()}/{{z}}/{{row}}/{{col}}",
                                     "capabilities_fetched_at": catalog.get("capabilities", {}).get("fetched_at")}))
            return recs

        with self._locks["imagery"]:
            return self._run(dataset="satellite_imagery", source="NASA GIBS", product_id="gibs:catalog",
                             request={"key": "region", "days": days}, fetch=fetch)

    # ------------------------------------------------------------------ on-demand freshness
    def _age_s(self, dataset: str, product_id: str) -> float | None:
        t = self.store.last_success(dataset, product_id)
        return None if t is None else (self._now() - parse_utc(t)).total_seconds()

    def ensure_forecast(self, max_age_s: float | None = None) -> dict[str, Any]:
        age = self._age_s("weather_current", "open-meteo:best_match:current")
        limit = self.config.current_max_age_s if max_age_s is None else max_age_s
        if age is not None and age <= limit:
            return {"refreshed": False, "age_s": round(age)}
        try:
            self.collect_forecast()
            return {"refreshed": True, "age_s": 0}
        except SourceError as exc:
            return {"refreshed": False, "age_s": None if age is None else round(age), "error": str(exc), "code": exc.code}

    # ------------------------------------------------------------------ retrieval
    @staticmethod
    def _bbox(text: str | None) -> tuple[float, float, float, float] | None:
        if not text:
            return None
        try:
            w, s, e, n = (float(x) for x in text.split(","))
        except ValueError:
            raise EnvironmentError_("bbox must be west,south,east,north", code="invalid_bbox") from None
        if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
            raise EnvironmentError_("bbox out of range or inverted", code="invalid_bbox")
        return w, s, e, n

    @staticmethod
    def _time(text: str | None, *, end: bool = False) -> str | None:
        if not text:
            return None
        try:
            if len(text) == 10:
                d = date.fromisoformat(text)
                dt = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
                if end:
                    dt += timedelta(days=1) - timedelta(seconds=1)
                return iso_utc(dt)
            return iso_utc(parse_utc(text))
        except ValueError as exc:
            raise EnvironmentError_(f"invalid time {text!r}: {exc}", code="invalid_time") from None

    def filters(self, *, dataset: str, variables: str | None = None, products: str | None = None,
                start: str | None = None, end: str | None = None, bbox: str | None = None,
                quality: str = "all", kind: str | None = None) -> dict[str, Any]:
        if dataset not in DATASETS:
            raise EnvironmentError_(f"dataset must be one of {list(DATASETS)}", code="invalid_dataset")
        if quality not in ("all", "ok", "good", "present"):
            raise EnvironmentError_("quality must be all, present, ok or good", code="invalid_quality")
        f: dict[str, Any] = {
            "variables": [v.strip() for v in variables.split(",") if v.strip()] if variables else None,
            "products": [p.strip() for p in products.split(",") if p.strip()] if products else None,
            "start": self._time(start), "end": self._time(end, end=True), "bbox": self._bbox(bbox),
            "quality": quality, "kinds": [kind] if kind else None,
        }
        if f["start"] and f["end"] and f["start"] > f["end"]:
            raise EnvironmentError_("start is after end", code="invalid_range")
        return f

    def records(self, dataset: str, *, limit: int = 1000, offset: int = 0, **raw: Any) -> dict[str, Any]:
        f = self.filters(dataset=dataset, **raw)
        limit = max(1, min(int(limit), 10_000))
        total = self.store.count(dataset, **f)
        rows = self.store.query(dataset, limit=limit, offset=max(0, int(offset)), **f)
        return {"dataset": dataset, "description": DATASETS[dataset], "total": total, "offset": offset,
                "limit": limit, "returned": len(rows), "filters": {k: v for k, v in f.items() if v},
                "records": rows}

    # ------------------------------------------------------------------ dataset views
    def thermal_summary(self, *, product: str, part: str, quality: str = "ok") -> dict[str, Any]:
        """Per-composite region statistics from stored pixel values (no new values computed beyond stats)."""
        var = f"land_surface_temperature_{part}"
        rows = self.store.query("thermal", limit=None, products=[product], variables=[var])
        periods: dict[str, dict[str, Any]] = {}
        for r in rows:
            p = periods.setdefault(r["observation_time_utc"], {"start": r["observation_time_utc"],
                                                               "end": r["observation_end_utc"], "values": [],
                                                               "pixels": 0, "flags": {}, "retrieved": r["retrieval_time_utc"]})
            p["pixels"] += 1
            p["flags"][r["quality_flag"]] = p["flags"].get(r["quality_flag"], 0) + 1
            use = r["value"] is not None and (quality == "all" or (quality == "ok" and r["quality_ok"])
                                              or (quality == "good" and r["quality_flag"] == "good"))
            if use:
                p["values"].append(r["value"])
        out = []
        for k in sorted(periods):
            p = periods[k]
            v = sorted(p.pop("values"))
            n = len(v)
            p.update({"valid_pixels": n, "valid_fraction": round(n / p["pixels"], 4) if p["pixels"] else 0.0,
                      "min_c": v[0] if n else None, "max_c": v[-1] if n else None,
                      "median_c": (v[n // 2] if n % 2 else round((v[n // 2 - 1] + v[n // 2]) / 2, 2)) if n else None,
                      "mean_c": round(sum(v) / n, 2) if n else None})
            out.append(p)
        return {"product": product, "variable": var, "quality_filter": quality, "periods": out}

    def datasets(self) -> dict[str, Any]:
        summary = self.store.summary()
        retr = {(r["dataset"], r["product_id"]): r for r in self.store.latest_retrievals()}
        now = self._now()
        for s in summary:
            key = (s["dataset"], s["product_id"])
            r = retr.get(key) or retr.get((s["dataset"], "gibs:catalog"))
            s["last_retrieval_attempt"] = r["finished_utc"] if r else None
            s["last_retrieval_ok"] = r["ok"] if r else None
            s["last_error"] = r["error"] if r and not r["ok"] else None
            s["last_success_utc"] = r["last_success_utc"] if r else s["last_retrieval"]
            s["freshness"] = self._freshness(s["dataset"], s["last_success_utc"] or s["last_retrieval"], now)
            s["description"] = DATASETS[s["dataset"]]
        return {"datasets": summary, "categories": DATASETS, "record_kinds": RECORD_KINDS,
                "region": dict(zip(("west", "south", "east", "north"), self.config.region)),
                "point": {"latitude": self.config.point[0], "longitude": self.config.point[1]}}

    @staticmethod
    def _freshness(dataset: str, last: str | None, now: datetime) -> dict[str, Any]:
        if not last:
            return {"state": "never_retrieved", "age_s": None}
        age = (now - parse_utc(last)).total_seconds()
        fresh, stale, why = FRESHNESS[dataset]
        state = "fresh" if age <= fresh else ("aging" if age <= stale else "stale")
        return {"state": state, "age_s": round(age), "fresh_within_s": fresh, "stale_after_s": stale, "basis": why}

    def sources(self) -> dict[str, Any]:
        retr = self.store.latest_retrievals()
        return {
            "sources": [
                {"id": "open_meteo_forecast", "name": "Open-Meteo Forecast API", "url": "https://api.open-meteo.com/v1/forecast",
                 "datasets": ["weather_current", "weather_forecast"], "licence": "CC BY 4.0", "auth": "none"},
                {"id": "open_meteo_archive", "name": "Open-Meteo Historical Weather API (ERA5, ERA5-Land)",
                 "url": "https://archive-api.open-meteo.com/v1/archive", "datasets": ["historical"],
                 "licence": "CC BY 4.0; Copernicus Climate Change Service information", "auth": "none"},
                {"id": "ornl_modis", "name": "ORNL DAAC MODIS Web Service (MOD11A2 / MYD11A2 V061)",
                 "url": "https://modis.ornl.gov/rst/api/v1/", "datasets": ["thermal"],
                 "licence": "NASA EOSDIS data: no restrictions on use", "auth": "none"},
                {"id": "nasa_gibs", "name": "NASA GIBS WMTS (EPSG:4326 best)",
                 "url": "https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/", "datasets": ["satellite_imagery"],
                 "licence": "NASA EOSDIS data: no restrictions on use", "auth": "none"},
            ],
            "retrievals": retr,
            "collector": {"enabled": self.config.collector_enabled,
                          "running": bool(self._thread and self._thread.is_alive())},
        }

    # ------------------------------------------------------------------ export
    def export(self, dataset: str, fmt: str, **raw: Any) -> tuple[bytes, str, str]:
        f = self.filters(dataset=dataset, **raw)
        n = self.store.count(dataset, **f)
        if n > EXPORT_LIMIT:
            raise EnvironmentError_(f"{n} records match; narrow the filters (limit {EXPORT_LIMIT})", code="too_many_records")
        rows = self.store.iter_query(dataset, **f)
        stamp = self._now().strftime("%Y%m%dT%H%M%SZ")
        if fmt == "csv":
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=list(COLUMNS), lineterminator="\n")
            w.writeheader()
            for r in rows:
                r = dict(r)
                r["quality_detail"] = json.dumps(r["quality_detail"], sort_keys=True, ensure_ascii=False)
                r["source_meta"] = json.dumps(r["source_meta"], sort_keys=True, ensure_ascii=False)
                w.writerow(r)
            return buf.getvalue().encode("utf-8"), "text/csv; charset=utf-8", f"fireline_{dataset}_{stamp}.csv"
        if fmt == "parquet":
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq
            except ImportError:
                raise EnvironmentError_("Parquet export needs pyarrow (pip install pyarrow)", code="parquet_unavailable",
                                        status=501) from None
            cols: dict[str, list[Any]] = {c: [] for c in COLUMNS}
            for r in rows:
                for c in COLUMNS:
                    v = r[c]
                    cols[c].append(json.dumps(v, sort_keys=True, ensure_ascii=False) if c in ("quality_detail", "source_meta") else v)
            schema = pa.schema([
                pa.field(c, pa.float64() if c in ("value", "latitude", "longitude") else
                         pa.bool_() if c in ("quality_ok", "missing") else pa.string(),
                         metadata={"description": COLUMN_DOCS[c]}) for c in COLUMNS
            ], metadata={"fireline.dataset": dataset, "fireline.description": DATASETS[dataset],
                         "fireline.filters": json.dumps({k: v for k, v in f.items() if v}, default=str)})
            table = pa.table(cols, schema=schema)
            sink = io.BytesIO()
            pq.write_table(table, sink, compression="zstd")
            return sink.getvalue(), "application/vnd.apache.parquet", f"fireline_{dataset}_{stamp}.parquet"
        raise EnvironmentError_("format must be csv or parquet", code="invalid_format")

    # ------------------------------------------------------------------ background collector
    def start_collector_if_enabled(self) -> bool:
        if not self.config.collector_enabled or (self._thread and self._thread.is_alive()):
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="fireline-env-collector", daemon=True)
        self._thread.start()
        return True

    def _loop(self) -> None:
        schedule = [("forecast", 30 * 60, self.collect_forecast),
                    ("thermal", 24 * 3600, self.collect_thermal),
                    ("historical", 24 * 3600, self._collect_recent_history),
                    ("imagery", 6 * 3600, lambda: self.collect_imagery() if self.imagery is not None else None)]
        last: dict[str, float] = {}
        while not self._stop.is_set():
            for name, every, fn in schedule:
                if time.monotonic() - last.get(name, -1e12) >= every:
                    last[name] = time.monotonic()
                    try:
                        fn()
                    except Exception as exc:  # noqa: BLE001 - keep the collector alive; failure is logged in DB
                        logger.warning("environment collector %s failed: %s", name, exc)
            self._stop.wait(60)

    def _collect_recent_history(self) -> dict[str, Any]:
        end = self._now().date() - timedelta(days=1)
        return self.collect_historical(end - timedelta(days=30), end, "era5")

    def shutdown(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        for service in self._places.values():
            service.store.close()
        self.store.close()
