import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

import redis.asyncio as redis
import structlog
from arq import create_pool
from arq.connections import RedisSettings
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api.routes.jobs import router as jobs_router
from app.config import get_settings
from app.db.session import close_db, get_engine, get_session_factory
from app.logging_config import configure_logging
from app.services.event_bus import JobEventBus

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    settings = get_settings()
    configure_logging(
        log_level=settings.log_level,
        json_logs=(settings.app_env == "production"),
    )
    logger.info(
        "synapse_api_starting",
        env=settings.app_env,
        fast_model=settings.fast_model,
        reasoning_model=settings.reasoning_model,
    )

    get_engine()
    session_factory = get_session_factory()
    app.state.redis = redis.from_url(settings.redis_url, decode_responses=True)
    app.state.arq_pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    app.state.event_bus = JobEventBus(
        redis_client=app.state.redis,
        session_factory=session_factory,
    )

    yield

    logger.info("synapse_api_shutting_down")
    await app.state.arq_pool.aclose()
    await app.state.redis.aclose()
    await close_db()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Synapse 2.0 API",
        description="Autonomous Multi-Agent Scientific Research & Discovery Engine",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(jobs_router)

    @app.get("/", tags=["meta"])
    async def root() -> dict[str, Any]:
        return {
            "service": "synapse-api",
            "version": "2.0.0",
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health", tags=["meta"])
    async def health_check() -> JSONResponse:
        components: dict[str, Any] = {}
        overall_healthy = True

        # Check PostgreSQL + pgvector
        pg_start = time.perf_counter()
        try:
            async with get_engine().connect() as conn:
                await conn.execute(text("SELECT 1"))
                ext = await conn.execute(
                    text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
                )
                has_vector = ext.scalar_one_or_none() == "vector"
            components["postgres"] = {
                "status": "ok" if has_vector else "degraded_no_pgvector",
                "latency_ms": round((time.perf_counter() - pg_start) * 1000, 2),
                "pgvector_enabled": has_vector,
            }
            if not has_vector:
                overall_healthy = False
        except Exception as exc:
            logger.error("health_postgres_failed", error=str(exc))
            components["postgres"] = {"status": "down"}
            overall_healthy = False

        # Check Redis
        redis_start = time.perf_counter()
        try:
            pong = await app.state.redis.ping()
            components["redis"] = {
                "status": "ok" if pong else "down",
                "latency_ms": round((time.perf_counter() - redis_start) * 1000, 2),
            }
            if not pong:
                overall_healthy = False
        except Exception as exc:
            logger.error("health_redis_failed", error=str(exc))
            components["redis"] = {"status": "down"}
            overall_healthy = False

        http_status = (
            status.HTTP_200_OK if overall_healthy else status.HTTP_503_SERVICE_UNAVAILABLE
        )
        return JSONResponse(
            status_code=http_status,
            content={
                "status": "healthy" if overall_healthy else "degraded",
                "components": components,
            },
        )

    return app


app = create_app()