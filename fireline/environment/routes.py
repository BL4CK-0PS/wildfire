"""FastAPI routes for the environmental data provider (mounted under /api/environment)."""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response

from . import ml
from .http import SourceError
from .modis_lst import PRODUCTS as LST_PRODUCTS
from .service import EnvironmentError_, EnvironmentService

def _place(request: Request, lat: float | None = Query(None, ge=-85, le=85), lon: float | None = Query(None, ge=-180, le=180)) -> None:
    """Optional location for every endpoint here; without it the configured monitoring region is used."""
    if (lat is None) != (lon is None):
        raise HTTPException(status_code=422, detail="lat and lon must be given together")
    request.state.place = (lat, lon)


router = APIRouter(prefix="/api/environment", tags=["Environmental Data"], dependencies=[Depends(_place)])


def _svc(request: Request) -> EnvironmentService:
    svc = getattr(request.app.state, "environment_service", None)
    if svc is None:
        raise EnvironmentError_("environmental data service not configured", code="not_configured", status=503)
    return svc.at(*request.state.place)


def _err(exc: Exception) -> JSONResponse:
    if isinstance(exc, EnvironmentError_):
        return JSONResponse({"error": str(exc), "code": exc.code}, status_code=exc.status)
    if isinstance(exc, SourceError):
        return JSONResponse({"error": f"Data source failed: {exc}", "code": exc.code},
                            status_code=504 if exc.code == "timeout" else 502)
    if isinstance(exc, ValueError):
        return JSONResponse({"error": str(exc), "code": "invalid_request"}, status_code=400)
    raise exc


async def _call(fn: Callable[..., Any], *args: Any, **kw: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args, **kw)
    except (EnvironmentError_, SourceError, ValueError) as exc:
        return _err(exc)


def _date(text: str | None, name: str) -> date | None:
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise EnvironmentError_(f"{name} must be YYYY-MM-DD", code="invalid_date") from None


@router.get("/sources")
async def sources(request: Request) -> Any:
    """Data sources, latest retrieval per dataset/product and collector state."""
    return await _call(lambda: _svc(request).sources())


@router.get("/datasets")
async def datasets(request: Request) -> Any:
    """Collected datasets: source, coverage, observation period, last retrieval, freshness, quality counts."""
    return await _call(lambda: _svc(request).datasets())


@router.get("/records")
async def records(request: Request, dataset: str, variables: str | None = None, products: str | None = None,
                  start: str | None = None, end: str | None = None, bbox: str | None = None,
                  quality: str = "all", kind: str | None = None,
                  limit: int = Query(1000, ge=1, le=10000), offset: int = Query(0, ge=0)) -> Any:
    """Canonical long-format records with date-range, geographic, variable, source and quality filters."""
    return await _call(lambda: _svc(request).records(dataset, limit=limit, offset=offset, variables=variables,
                                                     products=products, start=start, end=end, bbox=bbox,
                                                     quality=quality, kind=kind))


@router.get("/export")
async def export(request: Request, dataset: str, format: str = "csv", variables: str | None = None,
                 products: str | None = None, start: str | None = None, end: str | None = None,
                 bbox: str | None = None, quality: str = "all") -> Any:
    """Download the filtered canonical records as CSV or Parquet."""
    res = await _call(lambda: _svc(request).export(dataset, format, variables=variables, products=products,
                                                   start=start, end=end, bbox=bbox, quality=quality))
    if isinstance(res, Response):
        return res
    body, media, name = res
    return Response(body, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.post("/collect/{dataset}")
async def collect(request: Request, dataset: str, start: str | None = None, end: str | None = None,
                  model: str = "era5", products: str | None = None, days: int = Query(7, ge=1, le=31),
                  full: bool = False) -> Any:
    """Retrieve now from the real source and store (validated, de-duplicated)."""
    def run() -> Any:
        svc = _svc(request)
        if dataset in ("weather_current", "weather_forecast"):
            return {"results": svc.collect_forecast()}
        if dataset == "historical":
            s, e = _date(start, "start"), _date(end, "end")
            if not s or not e:
                raise EnvironmentError_("historical collection needs start and end", code="missing_range")
            return {"results": [svc.collect_historical(s, e, model)]}
        if dataset == "thermal":
            plist = [p.strip() for p in products.split(",")] if products else list(LST_PRODUCTS)
            return {"results": svc.collect_thermal(_date(start, "start"), _date(end, "end"), plist, full=full)}
        if dataset == "satellite_imagery":
            return {"results": [svc.collect_imagery(days)]}
        raise EnvironmentError_(f"unknown dataset {dataset}", code="invalid_dataset", status=404)
    return await _call(run)


@router.get("/weather/current")
async def weather_current(request: Request) -> Any:
    """Latest current conditions (Open-Meteo model estimate), refreshed when older than 15 minutes."""
    def run() -> Any:
        svc = _svc(request)
        refresh = svc.ensure_forecast()
        rows = svc.store.query("weather_current", limit=None)
        if not rows:
            raise EnvironmentError_(f"no current weather available: {refresh.get('error', 'not retrieved')}",
                                    code=refresh.get("code", "no_data"), status=502)
        latest = max(r["observation_time_utc"] for r in rows)
        cur = [r for r in rows if r["observation_time_utc"] == latest]
        return {"valid_time_utc": latest, "record_kind": "model_estimate", "refresh": refresh,
                "retrieval_time_utc": cur[0]["retrieval_time_utc"], "latitude": cur[0]["latitude"],
                "longitude": cur[0]["longitude"], "source": cur[0]["source"],
                "spatial_resolution": cur[0]["spatial_resolution"],
                "note": "Open-Meteo: 'Current conditions are based on 15-minutely weather model data.' Not a station observation.",
                "variables": {r["variable"]: {"value": r["value"], "unit": r["unit"], "aggregation": r["aggregation"],
                                              "missing": r["missing"], "quality_flag": r["quality_flag"],
                                              "record_id": r["record_id"]} for r in cur}}
    return await _call(run)


@router.get("/weather/forecast")
async def weather_forecast(request: Request, part: str = "hourly", hours: int = Query(48, ge=1, le=384)) -> Any:
    """Latest retrieved forecast (hourly from the current hour, or daily), refreshed when older than 1 hour."""
    def run() -> Any:
        svc = _svc(request)
        if part not in ("hourly", "daily"):
            raise EnvironmentError_("part must be hourly or daily", code="invalid_part")
        refresh = svc.ensure_forecast(svc.config.forecast_max_age_s)
        pid = f"open-meteo:best_match:{part}"
        latest_retr = svc.store.last_success("weather_forecast", pid)
        rows = svc.store.query("weather_forecast", limit=None, products=[pid])
        if latest_retr:
            newest = max((r["retrieval_time_utc"] for r in rows), default=None)
            rows = [r for r in rows if r["retrieval_time_utc"] == newest]
        now = svc._now()
        if part == "hourly":
            from .records import iso_utc
            cutoff = iso_utc(now.replace(minute=0, second=0, microsecond=0))
            rows = [r for r in rows if r["observation_time_utc"] >= cutoff]
        times = sorted({r["observation_time_utc"] for r in rows})
        if part == "hourly":
            times = times[:hours]
        series: dict[str, list[Any]] = {}
        units: dict[str, Any] = {}
        idx = {t: i for i, t in enumerate(times)}
        ends: list[Any] = [None] * len(times)
        local_dates: list[Any] = [None] * len(times)
        for r in rows:
            i = idx.get(r["observation_time_utc"])
            if i is None:
                continue
            local_dates[i] = r["source_meta"].get("local_date")
            series.setdefault(r["variable"], [None] * len(times))[i] = r["value"]
            units[r["variable"]] = {"unit": r["unit"], "aggregation": r["aggregation"]}
            ends[i] = r["observation_end_utc"]
        return {"part": part, "record_kind": "model_forecast", "refresh": refresh,
                "retrieval_time_utc": rows[0]["retrieval_time_utc"] if rows else None,
                "source": rows[0]["source"] if rows else None, "spatial_resolution": rows[0]["spatial_resolution"] if rows else None,
                "latitude": rows[0]["latitude"] if rows else None, "longitude": rows[0]["longitude"] if rows else None,
                "temporal_resolution": rows[0]["temporal_resolution"] if rows else None,
                "times_utc": times, "period_end_utc": ends if part == "daily" else None,
                "local_dates": local_dates if part == "daily" else None,
                "series": series, "units": units}
    return await _call(run)


@router.get("/historical")
async def historical(request: Request, start: str, end: str, model: str = "era5", variables: str | None = None,
                     collect_missing: bool = True) -> Any:
    """Stored reanalysis for a date range (retrieved from Open-Meteo on demand when not yet stored)."""
    def run() -> Any:
        svc = _svc(request)
        s, e = _date(start, "start"), _date(end, "end")
        assert s and e
        f = dict(products=model, variables=variables, start=start, end=end)
        expected = ((e - s).days + 1) * 24
        have = svc.store.count("historical", **svc.filters(dataset="historical", products=model,
                                                            variables="temperature_2m", start=start, end=end))
        collected = None
        if collect_missing and have < expected:
            collected = svc.collect_historical(s, e, model)
        rows = svc.store.query("historical", limit=None, **svc.filters(dataset="historical", **f))
        times = sorted({r["observation_time_utc"] for r in rows})
        idx = {t: i for i, t in enumerate(times)}
        series: dict[str, list[Any]] = {}
        units: dict[str, Any] = {}
        missing: dict[str, int] = {}
        for r in rows:
            series.setdefault(r["variable"], [None] * len(times))[idx[r["observation_time_utc"]]] = r["value"]
            units[r["variable"]] = {"unit": r["unit"], "aggregation": r["aggregation"]}
            missing[r["variable"]] = missing.get(r["variable"], 0) + int(r["missing"])
        reasons = sorted({r["missing_reason"] for r in rows if r["missing_reason"]})
        return {"model": model, "record_kind": "reanalysis", "collected": collected, "times_utc": times,
                "series": series, "units": units, "missing_counts": missing, "missing_reasons": reasons,
                "source": rows[0]["source"] if rows else None, "spatial_resolution": rows[0]["spatial_resolution"] if rows else None,
                "latitude": rows[0]["latitude"] if rows else None, "longitude": rows[0]["longitude"] if rows else None,
                "retrieval_time_utc": max((r["retrieval_time_utc"] for r in rows), default=None)}
    return await _call(run)


@router.get("/thermal/periods")
async def thermal_periods(request: Request, product: str = "MYD11A2.061", part: str = "day", quality: str = "ok",
                          refresh: bool = True) -> Any:
    """Per-composite region statistics of stored MODIS LST (°C); collects when older than 24 h."""
    def run() -> Any:
        svc = _svc(request)
        if part not in ("day", "night") or quality not in ("all", "ok", "good"):
            raise EnvironmentError_("part must be day|night and quality all|ok|good", code="invalid_request")
        short = product.split(".")[0]
        if short not in LST_PRODUCTS:
            raise EnvironmentError_(f"unknown thermal product {product}", code="invalid_product", status=404)
        collected = None
        age = svc._age_s("thermal", LST_PRODUCTS[short]["product_id"])
        if refresh and (age is None or age > svc.config.thermal_max_age_s):
            collected = svc.collect_thermal(products=[short])
        out = svc.thermal_summary(product=LST_PRODUCTS[short]["product_id"], part=part, quality=quality)
        out.update({"collected": collected, "product_info": LST_PRODUCTS[short]})
        return out
    return await _call(run)


@router.get("/thermal/pixels")
async def thermal_pixels(request: Request, period: str, product: str = "MYD11A2.061", part: str = "day") -> Any:
    """Every stored 1 km pixel for one composite: value °C, QC, view time, coordinates."""
    def run() -> Any:
        svc = _svc(request)
        f = svc.filters(dataset="thermal", products=product, variables=f"land_surface_temperature_{part}",
                        start=period, end=period)
        rows = svc.store.query("thermal", limit=None, **f)
        return {"product": product, "part": part, "period_start_utc": period, "count": len(rows),
                "cell_deg": None,
                "pixels": [{"lat": r["latitude"], "lon": r["longitude"], "value_c": r["value"],
                            "quality_flag": r["quality_flag"], "quality_ok": r["quality_ok"],
                            "missing_reason": r["missing_reason"], "kelvin": r["source_meta"].get("kelvin"),
                            "raw": r["source_meta"].get("raw"), "qc": r["quality_detail"],
                            "period_end_utc": r["observation_end_utc"], "record_id": r["record_id"]} for r in rows]}
    return await _call(run)


@router.get("/ml/schema")
async def ml_schema() -> Any:
    """Documented delivery schema and the inspected ML-system input requirements."""
    return ml.schema()


@router.get("/ml/mission-inputs")
async def ml_mission_inputs(request: Request, source: str = "current", at: str | None = None) -> Any:
    """Environmental fields for fireline.contracts.MissionConfig, validated against that contract."""
    return await _call(lambda: ml.mission_inputs(_svc(request), source=source, at=at))


@router.get("/ml/features")
async def ml_features(request: Request, dataset: str, variables: str | None = None, products: str | None = None,
                      start: str | None = None, end: str | None = None, bbox: str | None = None,
                      quality: str = "all") -> Any:
    """Wide feature table (one dataset at a time, so forecasts never mix with reanalysis)."""
    return await _call(lambda: ml.features(_svc(request), dataset, variables=variables, products=products,
                                           start=start, end=end, bbox=bbox, quality=quality))
