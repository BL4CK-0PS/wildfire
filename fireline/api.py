"""FastAPI application for THE FIRELINE offline wildfire simulation backend.

Preserves legacy endpoints (`/api/health`, `/api/run`, `/api/benchmark`) while
adding full asynchronous background run lifecycle management, SQLite persistence,
mission brief compilation, and read-only simulation snapshot/metric access.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import threading
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from .adaption import AdaptionClient, AdaptionConfig, MissionBriefCompiler
from .api_intelligence import build_intelligence_router
from .api_schemas import (
    BenchmarkRequest,
    PlaceScenarioRequest,
    MissionBriefRequest,
    MissionBriefResponse,
    RunControlResponse,
    RunCreateRequest,
    RunCreateResponse,
    RunListResponse,
    RunResultResponse,
    RunStatusResponse,
    RunSummaryResponse,
    SatelliteIngestionListResponse,
    SatelliteObservationsResponse,
    SatelliteRefreshRequest,
    SatelliteRefreshResponse,
    SatelliteStatusResponse,
    WeatherRefreshResponse,
    WeatherStatusResponse,
)
from .environment.http import JsonClient, SourceError
from .places import PlaceError, build_place_scenario
from .application import RunManager, SimulationOrchestrator, mission_config_to_scenario
from .contracts import SCHEMA_VERSION
from .eval import benchmark, run
from .kernel import SimulationKernel
from .models import Scenario
from .persistence import DEFAULT_DB_PATH, RunStore
from .satellite.imagery import ImageryConfig, ImageryError, ImageryService
from .satellite import (
    SUPPORTED_VIIRS_SOURCES,
    BoundingBox,
    SatelliteConfig,
    SatelliteService,
)
from .weather import WeatherConfig, WeatherService
from .environment import EnvironmentConfig, EnvironmentService
from .environment.routes import router as environment_router

logger = logging.getLogger(__name__)


class Req(BaseModel):
    """Legacy synchronous run/benchmark request model (preserved for compatibility)."""

    seed: int = 7
    steps: int = Field(48, ge=1, le=500)
    policy: str = "risk_aware"


def create_app(
    *,
    db_path: str | None = None,
    run_manager: RunManager | None = None,
    store: RunStore | None = None,
    satellite_service: SatelliteService | None = None,
    satellite_config: SatelliteConfig | None = None,
    weather_service: WeatherService | None = None,
    weather_config: WeatherConfig | None = None,
    imagery_service: ImageryService | None = None,
    imagery_config: ImageryConfig | None = None,
    environment_service: EnvironmentService | None = None,
) -> FastAPI:
    """Create and configure a FastAPI app with injected persistence and RunManager."""
    owns_store = store is None and run_manager is None
    resolved_store = store if store is not None else (
        None if run_manager is not None else RunStore(db_path or os.environ.get("FIRELINE_DB_PATH") or DEFAULT_DB_PATH)
    )
    resolved_manager = run_manager if run_manager is not None else RunManager(store=resolved_store)

    owns_satellite = satellite_service is None
    resolved_sat_store = resolved_store or getattr(resolved_manager, "store", None)
    if satellite_service is not None:
        resolved_satellite: SatelliteService | None = satellite_service
    elif resolved_sat_store is not None:
        resolved_satellite = SatelliteService(
            store=resolved_sat_store,
            config=satellite_config or SatelliteConfig.from_env(),
        )
    else:
        resolved_satellite = None

    if weather_service is not None:
        resolved_weather: WeatherService | None = weather_service
    elif resolved_sat_store is not None:
        resolved_weather = WeatherService(
            store=resolved_sat_store,
            config=weather_config or WeatherConfig.from_env(),
        )
    else:
        resolved_weather = None

    owns_imagery = imagery_service is None
    resolved_imagery = imagery_service or ImageryService(imagery_config or ImageryConfig.from_env())

    def _warm_imagery() -> None:
        try:
            resolved_imagery.get_capabilities()
        except ImageryError as exc:
            logger.warning("GIBS capabilities warm-up failed: %s", exc)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.imagery_service = resolved_imagery
        warmup = (os.environ.get("GIBS_WARMUP", "true").strip().lower() in {"1", "true", "yes", "on"})
        if owns_imagery and warmup and resolved_imagery.config.enabled:
            # ~6 MB document; load off the request path so the first map view is fast.
            threading.Thread(target=_warm_imagery, name="fireline-gibs-warmup", daemon=True).start()
        owns_env = environment_service is None
        env_svc = environment_service
        if env_svc is None and os.environ.get("ENV_SERVICE_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}:
            env_svc = EnvironmentService(EnvironmentConfig.from_env(), imagery=resolved_imagery)
        application.state.environment_service = env_svc
        if owns_env and env_svc is not None:
            env_svc.start_collector_if_enabled()
        application.state.store = resolved_store
        application.state.run_manager = resolved_manager
        application.state.satellite_service = resolved_satellite
        application.state.weather_service = resolved_weather
        if owns_satellite and resolved_satellite is not None:
            resolved_satellite.start_scheduler_if_enabled()
        yield
        if owns_env and env_svc is not None:
            env_svc.shutdown()
        if owns_satellite and resolved_satellite is not None:
            resolved_satellite.shutdown()
        if owns_store and resolved_store is not None:
            resolved_store.close()

    application = FastAPI(
        title="THE FIRELINE Offline API",
        version=SCHEMA_VERSION,
        description=(
            "Offline-capable wildfire simulation, run management, persistence, "
            "NASA FIRMS satellite fire intelligence, Open-Meteo weather integration, "
            "and tactical intelligence orchestration API for THE FIRELINE."
        ),
        lifespan=lifespan,
    )
    application.state.store = resolved_store
    application.state.run_manager = resolved_manager
    application.state.satellite_service = resolved_satellite
    application.state.weather_service = resolved_weather
    application.state.imagery_service = resolved_imagery
    application.state.environment_service = environment_service
    application.include_router(environment_router)
    application.state.place_client = JsonClient(timeout_s=15.0, retries=1)

    cors_origins = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:8080",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:8080",
    ]
    for origin in (os.environ.get("FIRELINE_CORS_ORIGINS") or "").split(","):
        origin = origin.strip().rstrip("/")
        if origin.startswith(("http://", "https://")) and origin not in cors_origins:
            cors_origins.append(origin)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        expose_headers=["X-Imagery-Cache", "X-Imagery-Fetched-At", "X-Imagery-Date", "X-Imagery-Product", "X-Imagery-Upstream"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(sqlite3.Error)
    async def database_error_handler(request: Request, exc: sqlite3.Error) -> JSONResponse:
        logger.error("Database error on %s %s: %s", request.method, request.url.path, type(exc).__name__)
        return JSONResponse(status_code=503, content={"detail": "Database unavailable"})

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    def get_run_manager(request: Request) -> RunManager:
        return request.app.state.run_manager

    def get_satellite_service(request: Request) -> SatelliteService:
        service = request.app.state.satellite_service
        if service is None:
            raise HTTPException(
                status_code=503,
                detail="Satellite persistence store is unavailable.",
            )
        return service

    def get_imagery_service(
        request: Request,
        lat: float | None = Query(default=None, ge=-85.0, le=85.0),
        lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    ) -> ImageryService:
        return request.app.state.imagery_service.at(lat, lon)

    def imagery_error_response(exc: ImageryError) -> JSONResponse:
        return JSONResponse(status_code=exc.http_status, content={"detail": str(exc), "code": exc.code})

    def get_weather_service(request: Request) -> WeatherService:
        service = request.app.state.weather_service
        if service is None:
            raise HTTPException(
                status_code=503,
                detail="Weather persistence store is unavailable.",
            )
        return service

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
    application.include_router(build_intelligence_router())

    @application.get("/api/health", tags=["Health"])
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "offline_core": True,
            "schema_version": SCHEMA_VERSION,
        }

    # ------------------------------------------------------------------
    # Legacy synchronous endpoints (preserved for backward compatibility)
    # ------------------------------------------------------------------
    @application.post("/api/run", tags=["Legacy"])
    def sim(q: Req) -> dict[str, Any]:
        try:
            x = run(Scenario(seed=q.seed, steps=q.steps), q.policy)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {k: v for k, v in x.items() if k != "state"}

    @application.post("/api/benchmark", tags=["Benchmarks"])
    def bench(q: BenchmarkRequest) -> list[dict[str, Any]]:
        sc = mission_config_to_scenario(q.scenario) if q.scenario else None
        return benchmark(q.steps, q.seed, write_artifacts=False, scenario=sc)

    @application.post("/api/places/scenario", tags=["Places"])
    def place_scenario(q: PlaceScenarioRequest, request: Request) -> dict[str, Any]:
        date = q.date.isoformat() if q.date else None
        try:
            return build_place_scenario(q.query, date, request.app.state.place_client)
        except PlaceError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SourceError as exc:
            if exc.status == 429:
                raise HTTPException(status_code=503, detail="The weather services are over their hourly limit. Try again within the hour.") from exc
            raise HTTPException(status_code=502, detail=f"A map or weather service failed: {exc}") from exc
        except (KeyError, IndexError) as exc:
            raise HTTPException(status_code=502, detail="The weather service sent an incomplete reply.") from exc

    # ------------------------------------------------------------------
    # Background Simulation Runs
    # ------------------------------------------------------------------
    @application.post(
        "/api/runs",
        response_model=RunCreateResponse,
        status_code=202,
        tags=["Runs"],
    )
    def create_run(
        payload: RunCreateRequest,
        manager: RunManager = Depends(get_run_manager),
    ) -> RunCreateResponse:
        try:
            scenario = mission_config_to_scenario(payload.scenario)
            kernel = SimulationKernel(scenario)
            orchestrator = SimulationOrchestrator(
                config=payload.scenario,
                policy=payload.policy,
                kernel=kernel,
                offline_mode=True,
            )
            record = manager.start(
                kernel=kernel,
                policy=payload.policy,
                total_ticks=payload.scenario.steps,
                config=payload.scenario,
                orchestrator=orchestrator,
                offline_mode=True,
                auto_start=payload.auto_start,
                tick_interval_ms=payload.tick_interval_ms,
            )
            initial_status = (
                record.status
                if record.status in ("created", "queued", "running")
                else "queued"
            )
            return RunCreateResponse(
                run_id=record.run_id,
                status=initial_status,  # type: ignore[arg-type]
                message=(
                    f"Simulation run created with policy '{payload.policy}' (awaiting start)."
                    if not payload.auto_start
                    else f"Simulation run scheduled with policy '{payload.policy}'."
                ),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.get(
        "/api/runs",
        response_model=RunListResponse,
        tags=["Runs"],
    )
    def list_runs(
        limit: int = Query(default=50, ge=1, le=500),
        status: str | None = Query(default=None),
        manager: RunManager = Depends(get_run_manager),
    ) -> RunListResponse:
        rows = manager.list_runs(limit=limit, status=status)
        return RunListResponse(
            count=len(rows),
            runs=[RunSummaryResponse.model_validate(r) for r in rows],
        )

    @application.get(
        "/api/runs/{run_id}",
        response_model=RunSummaryResponse,
        tags=["Runs"],
    )
    def get_run(
        run_id: str,
        manager: RunManager = Depends(get_run_manager),
    ) -> RunSummaryResponse:
        try:
            summary = manager.get_run_summary(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}") from exc
        return RunSummaryResponse.model_validate(summary)

    @application.get(
        "/api/runs/{run_id}/status",
        response_model=RunStatusResponse,
        tags=["Runs"],
    )
    def get_run_status(
        run_id: str,
        manager: RunManager = Depends(get_run_manager),
    ) -> RunStatusResponse:
        try:
            status_data = manager.get_status(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}") from exc
        return RunStatusResponse.model_validate(status_data)

    @application.get(
        "/api/runs/{run_id}/results",
        response_model=RunResultResponse,
        tags=["Runs"],
    )
    def get_run_results(
        run_id: str,
        manager: RunManager = Depends(get_run_manager),
    ) -> RunResultResponse:
        try:
            result = manager.get_result(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}") from exc
        if result is None:
            status_data = manager.get_status(run_id)
            raise HTTPException(
                status_code=409,
                detail=f"Results unavailable while run status is '{status_data['status']}'.",
            )
        payload = dict(result)
        payload["run_id"] = run_id
        return RunResultResponse.model_validate(payload)

    @application.get(
        "/api/runs/{run_id}/state",
        tags=["Runs"],
    )
    def get_run_state(
        run_id: str,
        include_grids: bool = Query(default=False),
        manager: RunManager = Depends(get_run_manager),
    ) -> dict[str, Any]:
        try:
            return manager.get_snapshot(run_id, include_grids=include_grids)
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Active in-memory run not found: {run_id}",
            ) from exc

    @application.get(
        "/api/runs/{run_id}/metrics",
        tags=["Runs"],
    )
    def get_run_metrics(
        run_id: str,
        manager: RunManager = Depends(get_run_manager),
    ) -> dict[str, Any]:
        try:
            manager.get_status(run_id)
            metrics = manager.get_tick_metrics(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}") from exc
        return {"run_id": run_id, "count": len(metrics), "metrics": metrics}

    @application.get(
        "/api/runs/{run_id}/frames",
        tags=["Runs"],
    )
    def get_run_frames(
        run_id: str,
        from_tick: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=500),
        include_grids: bool = Query(default=True),
        manager: RunManager = Depends(get_run_manager),
    ) -> dict[str, Any]:
        try:
            status_data = manager.get_status(run_id)
            frames, total = manager.get_frames(
                run_id,
                from_tick=from_tick,
                limit=limit,
                include_grids=include_grids,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}") from exc
        return {
            "run_id": run_id,
            "status": status_data["status"],
            "current_tick": status_data["current_tick"],
            "total_ticks": status_data["total_ticks"],
            "count": len(frames),
            "total_frames": total,
            "frames": frames,
        }

    # ------------------------------------------------------------------
    # Run Lifecycle Controls
    # ------------------------------------------------------------------
    @application.post(
        "/api/runs/{run_id}/start",
        response_model=RunControlResponse,
        tags=["Controls"],
    )
    def start_run(
        run_id: str,
        manager: RunManager = Depends(get_run_manager),
    ) -> RunControlResponse:
        try:
            record = manager.start_run(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return RunControlResponse(
            run_id=record.run_id,
            status=record.status,
            message="Simulation started.",
        )

    @application.post(
        "/api/runs/{run_id}/step",
        tags=["Controls"],
    )
    def step_run(
        run_id: str,
        manager: RunManager = Depends(get_run_manager),
    ) -> dict[str, Any]:
        try:
            frame = manager.step_run(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return frame

    @application.post(
        "/api/runs/{run_id}/reset",
        tags=["Controls"],
    )
    def reset_run(
        run_id: str,
        manager: RunManager = Depends(get_run_manager),
    ) -> dict[str, Any]:
        try:
            frame = manager.reset_run(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return frame
    @application.post(
        "/api/runs/{run_id}/pause",
        response_model=RunControlResponse,
        tags=["Controls"],
    )
    def pause_run(
        run_id: str,
        manager: RunManager = Depends(get_run_manager),
    ) -> RunControlResponse:
        try:
            record = manager.pause(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return RunControlResponse(
            run_id=record.run_id,
            status=record.status,
            message="Simulation paused.",
        )

    @application.post(
        "/api/runs/{run_id}/resume",
        response_model=RunControlResponse,
        tags=["Controls"],
    )
    def resume_run(
        run_id: str,
        manager: RunManager = Depends(get_run_manager),
    ) -> RunControlResponse:
        try:
            record = manager.resume(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return RunControlResponse(
            run_id=record.run_id,
            status=record.status,
            message="Simulation resumed.",
        )

    @application.post(
        "/api/runs/{run_id}/cancel",
        response_model=RunControlResponse,
        tags=["Controls"],
    )
    def cancel_run(
        run_id: str,
        manager: RunManager = Depends(get_run_manager),
    ) -> RunControlResponse:
        try:
            record = manager.cancel(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return RunControlResponse(
            run_id=record.run_id,
            status=record.status,
            message="Simulation cancellation requested.",
        )

    # ------------------------------------------------------------------
    # Mission Adaptation
    # ------------------------------------------------------------------
    @application.post(
        "/api/mission/compile",
        response_model=MissionBriefResponse,
        tags=["Mission"],
    )
    def compile_mission(payload: MissionBriefRequest) -> MissionBriefResponse:
        client = AdaptionClient(AdaptionConfig.from_env(offline_mode=True))
        compiler = MissionBriefCompiler(client=client)
        try:
            updated_config, delta, notes = compiler.compile(
                payload.brief_text,
                payload.base_config,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return MissionBriefResponse(
            updated_config=updated_config,
            delta=delta,
            fallback_notes=notes,
        )

    # ------------------------------------------------------------------
    # Satellite Fire Intelligence (NASA FIRMS VIIRS NRT)
    # ------------------------------------------------------------------
    @application.get(
        "/api/satellite/status",
        response_model=SatelliteStatusResponse,
        tags=["Satellite"],
    )
    def get_satellite_status(
        west: float | None = Query(default=None, ge=-180.0, le=180.0),
        south: float | None = Query(default=None, ge=-90.0, le=90.0),
        east: float | None = Query(default=None, ge=-180.0, le=180.0),
        north: float | None = Query(default=None, ge=-90.0, le=90.0),
        sat: SatelliteService = Depends(get_satellite_service),
    ) -> SatelliteStatusResponse:
        """Feed status for an area (default: the configured region)."""
        area = None
        if None not in (west, south, east, north):
            try:
                area = BoundingBox(west=west, south=south, east=east, north=north)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        return SatelliteStatusResponse.model_validate(sat.get_status(area))

    @application.get(
        "/api/satellite/observations",
        response_model=SatelliteObservationsResponse,
        tags=["Satellite"],
    )
    def get_satellite_observations(
        west: float | None = Query(default=None, ge=-180.0, le=180.0),
        south: float | None = Query(default=None, ge=-90.0, le=90.0),
        east: float | None = Query(default=None, ge=-180.0, le=180.0),
        north: float | None = Query(default=None, ge=-90.0, le=90.0),
        hours: float | None = Query(default=None, gt=0.0, le=720.0),
        satellite: str | None = Query(default=None, max_length=32),
        limit: int = Query(default=500, ge=1, le=2000),
        sat: SatelliteService = Depends(get_satellite_service),
    ) -> SatelliteObservationsResponse:
        try:
            payload = sat.get_observations(
                west=west,
                south=south,
                east=east,
                north=north,
                hours=hours,
                satellite=satellite,
                limit=limit,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return SatelliteObservationsResponse.model_validate(payload)

    @application.post(
        "/api/satellite/refresh",
        response_model=SatelliteRefreshResponse,
        tags=["Satellite"],
    )
    async def refresh_satellite_observations(
        payload: SatelliteRefreshRequest | None = Body(default=None),
        sat: SatelliteService = Depends(get_satellite_service),
    ) -> JSONResponse:
        bbox: BoundingBox | None = None
        sources: tuple[str, ...] | None = None
        day_range: int | None = None

        if payload is not None:
            coords = (payload.west, payload.south, payload.east, payload.north)
            if any(c is not None for c in coords):
                if not all(c is not None for c in coords):
                    raise HTTPException(
                        status_code=422,
                        detail="Provide all four of west, south, east, and north when overriding bbox.",
                    )
                try:
                    bbox = BoundingBox(
                        west=float(payload.west),  # type: ignore[arg-type]
                        south=float(payload.south),  # type: ignore[arg-type]
                        east=float(payload.east),  # type: ignore[arg-type]
                        north=float(payload.north),  # type: ignore[arg-type]
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc

            if payload.sources is not None:
                cleaned = tuple(dict.fromkeys(s.strip().upper() for s in payload.sources if s.strip()))
                invalid = [s for s in cleaned if s not in SUPPORTED_VIIRS_SOURCES]
                if not cleaned or invalid:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            f"Unsupported or empty source list. "
                            f"Supported: {', '.join(SUPPORTED_VIIRS_SOURCES)}"
                        ),
                    )
                sources = cleaned

            day_range = payload.day_range

        result = await asyncio.to_thread(
            sat.refresh,
            sources=sources,
            bbox=bbox,
            day_range=day_range,
        )
        body = SatelliteRefreshResponse.model_validate(result.to_dict()).model_dump(mode="json")

        if result.status == "busy":
            return JSONResponse(status_code=409, content=body)
        if result.status == "not_configured":
            return JSONResponse(status_code=503, content=body)
        if result.status == "failed":
            return JSONResponse(status_code=502, content=body)
        if result.status == "partial":
            return JSONResponse(status_code=207, content=body)
        return JSONResponse(status_code=200, content=body)

    @application.get(
        "/api/satellite/ingestions",
        response_model=SatelliteIngestionListResponse,
        tags=["Satellite"],
    )
    def list_satellite_ingestions(
        limit: int = Query(default=20, ge=1, le=200),
        status: str | None = Query(default=None, pattern="^(ok|partial|empty|failed|not_configured)$"),
        sat: SatelliteService = Depends(get_satellite_service),
    ) -> SatelliteIngestionListResponse:
        return SatelliteIngestionListResponse.model_validate(sat.list_ingestions(limit=limit, status=status))

    # ------------------------------------------------------------------
    # Satellite Imagery (NASA GIBS WMTS, EPSG:4326)
    # ------------------------------------------------------------------
    @application.get("/api/satellite/imagery/status", tags=["Satellite Imagery"])
    def imagery_status(img: ImageryService = Depends(get_imagery_service)) -> dict[str, Any]:
        return img.status()

    @application.get("/api/satellite/imagery/products", tags=["Satellite Imagery"])
    async def imagery_products(img: ImageryService = Depends(get_imagery_service)) -> Any:
        try:
            return await asyncio.to_thread(img.list_products)
        except ImageryError as exc:
            return imagery_error_response(exc)

    @application.get("/api/satellite/imagery/products/{product_id}/dates", tags=["Satellite Imagery"])
    async def imagery_dates(
        product_id: str,
        start: str | None = Query(default=None, max_length=10),
        end: str | None = Query(default=None, max_length=10),
        img: ImageryService = Depends(get_imagery_service),
    ) -> Any:
        try:
            return await asyncio.to_thread(img.list_dates, product_id, start=start, end=end)
        except ImageryError as exc:
            return imagery_error_response(exc)

    @application.get("/api/satellite/imagery/metadata", tags=["Satellite Imagery"])
    async def imagery_metadata(
        product: str = Query(max_length=128),
        date: str = Query(max_length=10),
        img: ImageryService = Depends(get_imagery_service),
    ) -> Any:
        # The imagery subsystem has its own monitoring region (GIBS_REGION_*): no FIRMS dependency.
        try:
            return await asyncio.to_thread(img.metadata, product, date)
        except ImageryError as exc:
            return imagery_error_response(exc)

    @application.get("/api/satellite/imagery/connectivity", tags=["Satellite Imagery"])
    async def imagery_connectivity(
        force: bool = Query(default=False),
        img: ImageryService = Depends(get_imagery_service),
    ) -> Any:
        """Active NASA GIBS reachability probe (HTTP HEAD, bypasses caches; reused for 60 s)."""
        try:
            return await asyncio.to_thread(img.check_connectivity, force=force)
        except ImageryError as exc:
            return imagery_error_response(exc)

    @application.get("/api/satellite/imagery/products/{product_id}/legend", tags=["Satellite Imagery"])
    async def imagery_legend(product_id: str, img: ImageryService = Depends(get_imagery_service)) -> Any:
        """NASA GIBS colour scale for a product (exact RGB -> value interval, units)."""
        try:
            return await asyncio.to_thread(img.get_legend, product_id)
        except ImageryError as exc:
            return imagery_error_response(exc)

    @application.get("/api/satellite/imagery/products/{product_id}/coverage", tags=["Satellite Imagery"])
    async def imagery_coverage(
        product_id: str,
        start: str | None = Query(default=None, max_length=10),
        end: str | None = Query(default=None, max_length=10),
        img: ImageryService = Depends(get_imagery_service),
    ) -> Any:
        """Measured per-date imagery coverage of the monitoring region (acquisition products only)."""
        try:
            return await asyncio.to_thread(img.region_coverage, product_id, start=start, end=end)
        except ImageryError as exc:
            return imagery_error_response(exc)

    @application.get(
        "/api/satellite/imagery/tiles/{product_id}/{date}/{z}/{row}/{col}",
        tags=["Satellite Imagery"],
        response_class=Response,
    )
    async def imagery_tile(
        product_id: str,
        date: str,
        z: int,
        row: int,
        col: int,
        img: ImageryService = Depends(get_imagery_service),
    ) -> Response:
        try:
            tile = await asyncio.to_thread(img.get_tile, product_id, date, z, row, col)
        except ImageryError as exc:
            return imagery_error_response(exc)
        # Browser caching mirrors server policy: short for dates NRT may still be filling.
        max_age = 300 if tile.is_recent_date else 86400
        if tile.cache_state == "stale":
            max_age = 0
        return Response(
            content=tile.body,
            media_type=tile.content_type,
            headers={
                "Cache-Control": f"public, max-age={max_age}",
                "X-Imagery-Cache": tile.cache_state,
                "X-Imagery-Fetched-At": tile.fetched_at,
                "X-Imagery-Date": date,
                "X-Imagery-Product": product_id,
                "X-Imagery-Upstream": tile.upstream_url,
            },
        )

    # ------------------------------------------------------------------
    # Real Weather Observations & Forecast (Open-Meteo)
    # ------------------------------------------------------------------
    @application.get(
        "/api/weather/status",
        response_model=WeatherStatusResponse,
        tags=["Weather"],
    )
    @application.get(
        "/api/weather/current",
        response_model=WeatherStatusResponse,
        tags=["Weather"],
    )
    def get_weather_status(
        lat: float | None = Query(default=None, ge=-90.0, le=90.0),
        lon: float | None = Query(default=None, ge=-180.0, le=180.0),
        wx: WeatherService = Depends(get_weather_service),
    ) -> WeatherStatusResponse:
        return WeatherStatusResponse.model_validate(wx.get_current(lat=lat, lon=lon))

    @application.post(
        "/api/weather/refresh",
        response_model=WeatherRefreshResponse,
        tags=["Weather"],
    )
    async def refresh_weather(
        lat: float | None = Query(default=None, ge=-90.0, le=90.0),
        lon: float | None = Query(default=None, ge=-180.0, le=180.0),
        wx: WeatherService = Depends(get_weather_service),
    ) -> JSONResponse:
        try:
            result = await asyncio.to_thread(wx.refresh, lat=lat, lon=lon)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        body = WeatherRefreshResponse.model_validate(result).model_dump(mode="json")
        if result["status"] == "busy":
            return JSONResponse(status_code=409, content=body)
        if result["status"] == "disabled":
            return JSONResponse(status_code=503, content=body)
        if result["status"] == "failed":
            return JSONResponse(status_code=502, content=body)
        return JSONResponse(status_code=200, content=body)

    return application


app = create_app()
