from __future__ import annotations

import os
import uuid
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import redis.asyncio as redis
import structlog
from arq.connections import RedisSettings
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.factory import PydanticAIAgentBundle
from app.agents.schemas import CandidateSource, FinalResearchReport, ResearchPlan
from app.config import Settings, get_settings
from app.db.models import JobStatus, ResearchJob, Source
from app.db.session import close_db, get_engine, get_session_factory
from app.graph.state import ResearchGraphState
from app.graph.workflow import (
    EventCallback,
    ResearchWorkflowDeps,
    build_research_workflow,
)
from app.logging_config import configure_logging
from app.rag.retriever import HybridRetriever
from app.rag.store import ChunkStore
from app.services.event_bus import JobEventBus
from app.services.mcp_client import MCPResearchClient

logger = structlog.get_logger(__name__)

# Conservative blended estimate ($0.50 per 1M tokens) across fast + reasoning tiers
BLENDED_USD_PER_TOKEN = Decimal("0.0000005")
COST_QUANTIZE = Decimal("0.000001")

WorkflowFactory = Callable[..., Any]


def estimate_cost_usd(total_tokens: int) -> Decimal:
    """Compute a deterministic USD estimate for recorded token usage."""
    safe_tokens = max(0, int(total_tokens))
    return (Decimal(safe_tokens) * BLENDED_USD_PER_TOKEN).quantize(COST_QUANTIZE)


def _default_redis_settings() -> RedisSettings:
    """Parse REDIS_URL without triggering full Settings validation at import time."""
    dsn = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    return RedisSettings.from_dsn(dsn)


def build_production_workflow(
    *,
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    event_callback: EventCallback,
    checkpointer: Any,
    enable_hitl_review: bool,
) -> Any:
    """Construct the production LangGraph workflow wired to DB, MCP, RAG, and EventBus."""
    deps = ResearchWorkflowDeps(
        agents=PydanticAIAgentBundle(settings=settings),
        mcp_client=MCPResearchClient(settings=settings),
        settings=settings,
        session_factory=session_factory,
        chunk_store=ChunkStore(),
        retriever=HybridRetriever(),
        event_callback=event_callback,
    )
    return build_research_workflow(
        deps,
        checkpointer=checkpointer,
        enable_hitl_review=enable_hitl_review,
    )


async def startup(ctx: dict[str, Any]) -> None:
    """Initialize shared Postgres, Redis EventBus, and checkpointer for ARQ tasks."""
    settings = get_settings()
    configure_logging(
        log_level=settings.log_level,
        json_logs=(settings.app_env == "production"),
    )

    get_engine()
    session_factory = get_session_factory()
    event_redis = redis.from_url(settings.redis_url, decode_responses=True)
    event_bus = JobEventBus(redis_client=event_redis, session_factory=session_factory)

    ctx["settings"] = settings
    ctx["session_factory"] = session_factory
    ctx["event_redis"] = event_redis
    ctx["event_bus"] = event_bus
    ctx["checkpointer"] = MemorySaver()
    ctx["workflow_factory"] = build_production_workflow

    logger.info(
        "synapse_worker_started",
        env=settings.app_env,
        mcp_server_url=settings.mcp_server_url,
    )


async def shutdown(ctx: dict[str, Any]) -> None:
    """Release Redis and Postgres connections cleanly on worker shutdown."""
    logger.info("synapse_worker_shutting_down")
    event_redis: redis.Redis | None = ctx.get("event_redis")
    if event_redis is not None:
        await event_redis.aclose()
    await close_db()


def _make_event_callback(event_bus: JobEventBus, job_uuid: uuid.UUID) -> EventCallback:
    async def _callback(event_type: str, event_data: dict[str, Any]) -> None:
        await event_bus.publish(job_uuid, event_type, event_data)

    return _callback


def _extract_job_runtime_options(
    job: ResearchJob,
    settings: Settings,
) -> dict[str, Any]:
    cfg = dict(job.config_json or {})
    return {
        "max_loops": int(cfg.get("max_loops", settings.max_research_loops)),
        "max_papers_per_run": int(cfg.get("max_papers_per_run", settings.max_papers_per_run)),
        "critic_pass_threshold": float(
            cfg.get("critic_pass_threshold", settings.critic_pass_threshold)
        ),
        "enable_hitl_review": bool(cfg.get("enable_hitl_review", False)),
        "allow_pdf_ingestion": bool(cfg.get("allow_pdf_ingestion", True)),
    }


async def _persist_completion(
    session_factory: async_sessionmaker[AsyncSession],
    job_uuid: uuid.UUID,
    result: dict[str, Any],
) -> tuple[float | None, int, int, Decimal]:
    """Ensure final report, metrics, cost, and COMPLETED status are persisted in Postgres."""
    final_report: FinalResearchReport | None = result.get("final_report")
    loop_count = int(result.get("loop_count", 0))
    total_tokens = int(result.get("total_tokens", 0))
    evidence_score = final_report.evidence_score if final_report is not None else None
    cost_usd = estimate_cost_usd(total_tokens)

    async with session_factory() as session:
        job = await session.get(ResearchJob, job_uuid)
        if job is not None:
            job.status = JobStatus.COMPLETED
            job.loop_count = loop_count
            job.total_tokens = total_tokens
            job.estimated_cost_usd = cost_usd
            job.error_message = None
            if final_report is not None:
                job.evidence_score = final_report.evidence_score
                job.final_report_json = final_report.model_dump(mode="json")
            await session.commit()

    return evidence_score, loop_count, total_tokens, cost_usd


async def _persist_failure(
    session_factory: async_sessionmaker[AsyncSession],
    event_bus: JobEventBus,
    job_uuid: uuid.UUID,
    exc: Exception,
) -> dict[str, Any]:
    error_text = str(exc)[:2000]
    async with session_factory() as session:
        job = await session.get(ResearchJob, job_uuid)
        if job is not None:
            job.status = JobStatus.FAILED
            job.error_message = error_text
            await session.commit()

    await event_bus.publish(
        job_uuid,
        "job_failed",
        {"job_id": str(job_uuid), "error": error_text[:500]},
    )
    return {
        "status": JobStatus.FAILED.value,
        "job_id": str(job_uuid),
        "error": error_text[:500],
    }


async def _rehydrate_state_from_db(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    job_uuid: uuid.UUID,
    topic: str,
    config_json: dict[str, Any],
    recorded_tokens: int,
    options: dict[str, Any],
    approved_external_ids: list[str],
) -> ResearchGraphState:
    """Rebuild LangGraph state at the fetch_sources boundary after a worker restart."""
    snapshot = dict(config_json.get("_hitl_snapshot") or {})

    async with session_factory() as session:
        db_sources = list(
            (
                await session.execute(
                    select(Source)
                    .where(Source.job_id == job_uuid)
                    .order_by(Source.created_at.asc())
                )
            )
            .scalars()
            .all()
        )

    candidate_sources = [
        CandidateSource(
            external_id=s.external_id,
            source_type=s.source_type.value,
            title=s.title,
            authors=list(s.authors or []),
            published_year=s.published_year,
            citation_count=s.citation_count,
            url=s.url,
            pdf_url=s.pdf_url,
            abstract=s.abstract,
        )
        for s in db_sources
    ]

    hydrated: ResearchGraphState = {
        "job_id": str(job_uuid),
        "topic": topic,
        "max_loops": options["max_loops"],
        "critic_pass_threshold": options["critic_pass_threshold"],
        "max_papers_per_run": options["max_papers_per_run"],
        "allow_pdf_ingestion": options["allow_pdf_ingestion"],
        "loop_count": int(snapshot.get("loop_count", 0)),
        "total_tokens": int(snapshot.get("total_tokens", recorded_tokens)),
        "active_academic_queries": list(snapshot.get("active_academic_queries") or []),
        "active_web_queries": list(snapshot.get("active_web_queries") or []),
        "candidate_sources": candidate_sources,
        "approved_external_ids": list(approved_external_ids),
        "events": [],
    }
    raw_plan = snapshot.get("plan")
    if isinstance(raw_plan, dict):
        hydrated["plan"] = ResearchPlan.model_validate(raw_plan)
    return hydrated


async def run_research_job(ctx: dict[str, Any], job_id: str) -> dict[str, Any]:
    """Execute a queued research job in autonomous or HITL pause mode."""
    job_uuid = uuid.UUID(job_id)
    settings: Settings = ctx["settings"]
    session_factory: async_sessionmaker[AsyncSession] = ctx["session_factory"]
    event_bus: JobEventBus = ctx["event_bus"]
    checkpointer: Any = ctx["checkpointer"]
    workflow_factory: WorkflowFactory = ctx["workflow_factory"]

    async with session_factory() as session:
        job = await session.get(ResearchJob, job_uuid)
        if job is None:
            logger.warning("research_job_not_found", job_id=job_id)
            return {"status": "not_found", "job_id": job_id}
        if job.status in {JobStatus.COMPLETED, JobStatus.AWAITING_REVIEW}:
            logger.info("research_job_already_processed", job_id=job_id, status=job.status.value)
            return {"status": job.status.value, "job_id": job_id}

        options = _extract_job_runtime_options(job, settings)
        topic = job.topic
        job.status = JobStatus.RUNNING
        job.error_message = None
        await session.commit()

    await event_bus.publish(
        job_uuid,
        "job_started",
        {
            "job_id": job_id,
            "topic": topic,
            "enable_hitl_review": options["enable_hitl_review"],
            "max_loops": options["max_loops"],
        },
    )

    try:
        workflow = workflow_factory(
            settings=settings,
            session_factory=session_factory,
            event_callback=_make_event_callback(event_bus, job_uuid),
            checkpointer=checkpointer,
            enable_hitl_review=options["enable_hitl_review"],
        )
        config = {"configurable": {"thread_id": job_id}}
        initial_state: ResearchGraphState = {
            "job_id": job_id,
            "topic": topic,
            "max_loops": options["max_loops"],
            "critic_pass_threshold": options["critic_pass_threshold"],
            "max_papers_per_run": options["max_papers_per_run"],
            "allow_pdf_ingestion": options["allow_pdf_ingestion"],
            "loop_count": 0,
            "total_tokens": 0,
            "events": [],
        }

        result = await workflow.ainvoke(initial_state, config=config)

        # Detect HITL interrupt before ingest_and_retrieve
        if options["enable_hitl_review"] and "final_report" not in result:
            plan = result.get("plan")
            total_tokens = int(result.get("total_tokens", 0))
            sources_count = len(result.get("candidate_sources") or [])
            hitl_snapshot = {
                "plan": plan.model_dump(mode="json") if plan is not None else None,
                "active_academic_queries": list(result.get("active_academic_queries") or []),
                "active_web_queries": list(result.get("active_web_queries") or []),
                "loop_count": int(result.get("loop_count", 0)),
                "total_tokens": total_tokens,
            }

            async with session_factory() as session:
                job = await session.get(ResearchJob, job_uuid)
                if job is not None:
                    job.status = JobStatus.AWAITING_REVIEW
                    job.total_tokens = total_tokens
                    job.estimated_cost_usd = estimate_cost_usd(total_tokens)
                    job.config_json = {
                        **(job.config_json or {}),
                        "_hitl_snapshot": hitl_snapshot,
                    }
                    await session.commit()

            await event_bus.publish(
                job_uuid,
                "awaiting_review",
                {
                    "job_id": job_id,
                    "sources_count": sources_count,
                    "message": "Sources discovered; awaiting human approval to continue.",
                },
            )
            logger.info(
                "research_job_awaiting_review",
                job_id=job_id,
                sources_count=sources_count,
            )
            return {
                "status": JobStatus.AWAITING_REVIEW.value,
                "job_id": job_id,
                "sources_count": sources_count,
            }

        evidence_score, loop_count, total_tokens, cost_usd = await _persist_completion(
            session_factory,
            job_uuid,
            result,
        )
        await event_bus.publish(
            job_uuid,
            "job_completed",
            {
                "job_id": job_id,
                "evidence_score": evidence_score,
                "loop_count": loop_count,
                "total_tokens": total_tokens,
                "estimated_cost_usd": str(cost_usd),
            },
        )
        logger.info(
            "research_job_completed",
            job_id=job_id,
            evidence_score=evidence_score,
            loop_count=loop_count,
        )
        return {
            "status": JobStatus.COMPLETED.value,
            "job_id": job_id,
            "evidence_score": evidence_score,
            "loop_count": loop_count,
        }
    except Exception as exc:
        logger.exception("research_job_failed", job_id=job_id)
        return await _persist_failure(session_factory, event_bus, job_uuid, exc)


async def resume_research_job(
    ctx: dict[str, Any],
    job_id: str,
    approved_external_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Resume a paused HITL research job after human source approval."""
    job_uuid = uuid.UUID(job_id)
    settings: Settings = ctx["settings"]
    session_factory: async_sessionmaker[AsyncSession] = ctx["session_factory"]
    event_bus: JobEventBus = ctx["event_bus"]
    checkpointer: Any = ctx["checkpointer"]
    workflow_factory: WorkflowFactory = ctx["workflow_factory"]

    async with session_factory() as session:
        job = await session.get(ResearchJob, job_uuid)
        if job is None:
            logger.warning("resume_job_not_found", job_id=job_id)
            return {"status": "not_found", "job_id": job_id}
        if job.status == JobStatus.COMPLETED:
            return {"status": JobStatus.COMPLETED.value, "job_id": job_id}

        options = _extract_job_runtime_options(job, settings)
        job_topic = job.topic
        job_config = dict(job.config_json or {})
        job_tokens = int(job.total_tokens or 0)

        db_sources = list(
            (await session.execute(select(Source).where(Source.job_id == job_uuid)))
            .scalars()
            .all()
        )
        if approved_external_ids is not None:
            approved_set = set(approved_external_ids)
            for db_src in db_sources:
                db_src.approved_by_user = db_src.external_id in approved_set

        effective_approved = [
            db_src.external_id for db_src in db_sources if db_src.approved_by_user
        ]
        job.status = JobStatus.RUNNING
        job.error_message = None
        await session.commit()

    if not effective_approved:
        return await _persist_failure(
            session_factory,
            event_bus,
            job_uuid,
            ValueError("At least one source must be approved to resume research."),
        )

    await event_bus.publish(
        job_uuid,
        "job_resumed",
        {
            "job_id": job_id,
            "approved_count": len(effective_approved),
            "approved_external_ids": effective_approved,
        },
    )

    try:
        # Compile with enable_hitl_review=False so Critic loops run without pausing again
        workflow = workflow_factory(
            settings=settings,
            session_factory=session_factory,
            event_callback=_make_event_callback(event_bus, job_uuid),
            checkpointer=checkpointer,
            enable_hitl_review=False,
        )
        config = {"configurable": {"thread_id": job_id}}

        existing_snapshot = await workflow.aget_state(config)
        if existing_snapshot and existing_snapshot.values and existing_snapshot.next:
            await workflow.aupdate_state(
                config,
                {"approved_external_ids": effective_approved},
            )
        else:
            hydrated = await _rehydrate_state_from_db(
                session_factory,
                job_uuid=job_uuid,
                topic=job_topic,
                config_json=job_config,
                recorded_tokens=job_tokens,
                options=options,
                approved_external_ids=effective_approved,
            )
            await workflow.aupdate_state(config, hydrated, as_node="fetch_sources")

        result = await workflow.ainvoke(None, config=config)

        evidence_score, loop_count, total_tokens, cost_usd = await _persist_completion(
            session_factory,
            job_uuid,
            result,
        )
        await event_bus.publish(
            job_uuid,
            "job_completed",
            {
                "job_id": job_id,
                "evidence_score": evidence_score,
                "loop_count": loop_count,
                "total_tokens": total_tokens,
                "estimated_cost_usd": str(cost_usd),
            },
        )
        logger.info(
            "research_job_resumed_and_completed",
            job_id=job_id,
            evidence_score=evidence_score,
            loop_count=loop_count,
        )
        return {
            "status": JobStatus.COMPLETED.value,
            "job_id": job_id,
            "evidence_score": evidence_score,
            "loop_count": loop_count,
        }
    except Exception as exc:
        logger.exception("resume_research_job_failed", job_id=job_id)
        return await _persist_failure(session_factory, event_bus, job_uuid, exc)


class WorkerSettings:
    """ARQ worker entrypoint: uv run arq app.worker.WorkerSettings."""

    functions = [run_research_job, resume_research_job]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = _default_redis_settings()
    max_jobs = 4
    job_timeout = 900
    keep_result = 3600
    max_tries = 1
    health_check_interval = 30