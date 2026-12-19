"""FastAPI application for THE FIRELINE offline wildfire simulation backend.

Preserves legacy endpoints (`/api/health`, `/api/run`, `/api/benchmark`) while
adding full asynchronous background run lifecycle management, SQLite persistence,
mission brief compilation, and read-only simulation snapshot/metric access.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .adaption import AdaptionClient, AdaptionConfig, MissionBriefCompiler
from .api_schemas import (
    BenchmarkRequest,
    MissionBriefRequest,
    MissionBriefResponse,
    RunControlResponse,
    RunCreateRequest,
    RunCreateResponse,
    RunListResponse,
    RunResultResponse,
    RunStatusResponse,
    RunSummaryResponse,
)
from .application import RunManager, SimulationOrchestrator, mission_config_to_scenario
from .contracts import SCHEMA_VERSION
from .eval import benchmark, run
from .kernel import SimulationKernel
from .models import Scenario
from .persistence import DEFAULT_DB_PATH, RunStore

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
) -> FastAPI:
    """Create and configure a FastAPI app with injected persistence and RunManager."""
    owns_store = store is None and run_manager is None
    resolved_store = store if store is not None else (
        None if run_manager is not None else RunStore(db_path or DEFAULT_DB_PATH)
    )
    resolved_manager = run_manager if run_manager is not None else RunManager(store=resolved_store)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.store = resolved_store
        application.state.run_manager = resolved_manager
        yield
        if owns_store and resolved_store is not None:
            resolved_store.close()

    application = FastAPI(
        title="THE FIRELINE Offline API",
        version=SCHEMA_VERSION,
        description=(
            "Offline-capable wildfire simulation, run management, persistence, "
            "and tactical intelligence orchestration API for THE FIRELINE."
        ),
        lifespan=lifespan,
    )
    application.state.store = resolved_store
    application.state.run_manager = resolved_manager

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    def get_run_manager(request: Request) -> RunManager:
        return request.app.state.run_manager

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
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
        return benchmark(q.steps, q.seed)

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
            )
            initial_status = record.status if record.status in ("queued", "running") else "queued"
            return RunCreateResponse(
                run_id=record.run_id,
                status=initial_status,  # type: ignore[arg-type]
                message=f"Simulation run scheduled with policy '{payload.policy}'.",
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

    # ------------------------------------------------------------------
    # Run Lifecycle Controls
    # ------------------------------------------------------------------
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

    return application


app = create_app()
