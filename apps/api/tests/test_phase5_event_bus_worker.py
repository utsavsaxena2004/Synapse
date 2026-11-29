from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncGenerator
from decimal import Decimal
from typing import Any

import pytest
import redis.asyncio as redis
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.agents.schemas import CandidateSource
from app.config import Settings
from app.db.models import JobEvent, JobStatus, ResearchJob, Source, SourceType
from app.graph.state import ResearchGraphState
from app.services.event_bus import JobEventBus, StreamEvent, stream_key_for_job
from app.worker import (
    estimate_cost_usd,
    resume_research_job,
    run_research_job,
)


class _StubFinalReport(BaseModel):
    topic: str
    evidence_score: float
    approved_external_ids: list[str]


def _make_stub_workflow_factory(
    *,
    fail_on_run: bool = False,
    score: float = 8.7,
    tokens_fetch: int = 300,
    tokens_finish: int = 700,
):
    """Build a real LangGraph StateGraph that exercises Postgres sources and HITL checkpoints."""

    def _factory(
        *,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
        event_callback: Any,
        checkpointer: Any,
        enable_hitl_review: bool,
    ) -> Any:
        async def fetch_sources(state: ResearchGraphState) -> dict[str, Any]:
            if fail_on_run:
                raise RuntimeError("Simulated upstream MCP outage")

            job_uuid = uuid.UUID(state["job_id"])
            discovered = [
                CandidateSource(
                    external_id="arxiv:2601.00001",
                    source_type="arxiv",
                    title="Hybrid Graph RAG for Scientific Discovery",
                    authors=["A. Researcher"],
                    published_year=2026,
                    citation_count=42,
                    url="https://arxiv.org/abs/2601.00001",
                    abstract="Demonstrates hybrid vector and lexical retrieval.",
                ),
                CandidateSource(
                    external_id="arxiv:2601.00002",
                    source_type="arxiv",
                    title="Unverified Preprint on Noisy Benchmarks",
                    authors=["B. Author"],
                    published_year=2025,
                    citation_count=2,
                    url="https://arxiv.org/abs/2601.00002",
                    abstract="Preliminary benchmark notes.",
                ),
            ]

            async with session_factory() as session:
                existing = set(
                    (
                        await session.execute(
                            select(Source.external_id).where(Source.job_id == job_uuid)
                        )
                    )
                    .scalars()
                    .all()
                )
                for src in discovered:
                    if src.external_id in existing:
                        continue
                    session.add(
                        Source(
                            job_id=job_uuid,
                            external_id=src.external_id,
                            source_type=SourceType(src.source_type),
                            title=src.title,
                            authors=src.authors,
                            published_year=src.published_year,
                            citation_count=src.citation_count,
                            url=src.url,
                            abstract=src.abstract,
                            approved_by_user=True,
                        )
                    )
                await session.commit()

            await event_callback(
                "sources_fetched",
                {"event_type": "sources_fetched", "total_sources": len(discovered)},
            )
            return {
                "candidate_sources": discovered,
                "active_academic_queries": [state["topic"]],
                "active_web_queries": [],
                "loop_count": 0,
                "total_tokens": state.get("total_tokens", 0) + tokens_fetch,
            }

        async def ingest_and_retrieve(state: ResearchGraphState) -> dict[str, Any]:
            approved = state.get("approved_external_ids")
            sources = list(state.get("candidate_sources") or [])
            if approved is not None:
                approved_set = set(approved)
                sources = [s for s in sources if s.external_id in approved_set]

            await event_callback(
                "evidence_retrieved",
                {"event_type": "evidence_retrieved", "approved_source_count": len(sources)},
            )
            return {"candidate_sources": sources}

        async def finalize_report(state: ResearchGraphState) -> dict[str, Any]:
            used_ids = [s.external_id for s in (state.get("candidate_sources") or [])]
            report = _StubFinalReport(
                topic=state["topic"],
                evidence_score=score,
                approved_external_ids=used_ids,
            )
            await event_callback(
                "report_finalized",
                {"event_type": "report_finalized", "evidence_score": score},
            )
            return {
                "final_report": report,
                "loop_count": state.get("loop_count", 0),
                "total_tokens": state.get("total_tokens", 0) + tokens_finish,
            }

        graph = StateGraph(ResearchGraphState)
        graph.add_node("fetch_sources", fetch_sources)
        graph.add_node("ingest_and_retrieve", ingest_and_retrieve)
        graph.add_node("finalize_report", finalize_report)

        graph.add_edge(START, "fetch_sources")
        graph.add_edge("fetch_sources", "ingest_and_retrieve")
        graph.add_edge("ingest_and_retrieve", "finalize_report")
        graph.add_edge("finalize_report", END)

        interrupt_before = ["ingest_and_retrieve"] if enable_hitl_review else None
        return graph.compile(checkpointer=checkpointer, interrupt_before=interrupt_before)

    return _factory


@pytest.fixture
async def infra_env() -> AsyncGenerator[dict[str, Any], None]:
    """Isolated per-test DB session factory, Redis client, EventBus, and automatic cleanup."""
    settings = Settings(app_env="test")
    engine = create_async_engine(settings.database_url, poolclass=NullPool, echo=False)
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    redis_client = redis.from_url(settings.redis_url, decode_responses=True)
    event_bus = JobEventBus(redis_client=redis_client, session_factory=session_factory)
    created_job_ids: list[uuid.UUID] = []

    async def create_job(
        topic: str = "Sparse attention scaling laws",
        *,
        config_json: dict[str, Any] | None = None,
    ) -> uuid.UUID:
        job_id = uuid.uuid4()
        async with session_factory() as session:
            session.add(
                ResearchJob(
                    id=job_id,
                    topic=topic,
                    status=JobStatus.QUEUED,
                    config_json=config_json or {},
                )
            )
            await session.commit()
        created_job_ids.append(job_id)
        return job_id

    try:
        yield {
            "settings": settings,
            "session_factory": session_factory,
            "redis": redis_client,
            "event_bus": event_bus,
            "create_job": create_job,
        }
    finally:
        for job_id in created_job_ids:
            await redis_client.delete(stream_key_for_job(job_id))
            async with session_factory() as session:
                job = await session.get(ResearchJob, job_id)
                if job is not None:
                    await session.delete(job)
                    await session.commit()
        await redis_client.aclose()
        await engine.dispose()


def test_estimate_cost_usd_precision_and_floor() -> None:
    assert estimate_cost_usd(0) == Decimal("0.000000")
    assert estimate_cost_usd(-50) == Decimal("0.000000")
    assert estimate_cost_usd(1_000_000) == Decimal("0.500000")
    assert estimate_cost_usd(1000) == Decimal("0.000500")


def test_stream_event_sse_formatting() -> None:
    evt = StreamEvent(
        id="1700000000000-0",
        job_id="00000000-0000-0000-0000-000000000001",
        event_type="plan_created",
        payload={"queries": 2},
        created_at="2026-11-29T12:00:00+00:00",
    )
    frame = evt.to_sse()
    assert frame.startswith("id: 1700000000000-0\nevent: plan_created\ndata: ")
    assert '"queries": 2' in frame
    assert frame.endswith("\n\n")


async def test_event_bus_dual_write_and_durable_replay_after_redis_expiry(
    infra_env: dict[str, Any],
) -> None:
    event_bus: JobEventBus = infra_env["event_bus"]
    redis_client: redis.Redis = infra_env["redis"]
    session_factory: async_sessionmaker[AsyncSession] = infra_env["session_factory"]
    job_id = await infra_env["create_job"]()

    e1 = await event_bus.publish(job_id, "job_started", {"step": 1})
    e2 = await event_bus.publish(job_id, "sources_fetched", {"count": 4})
    e3 = await event_bus.publish(job_id, "job_completed", {"score": 9.1})

    # Verify Redis stream received all 3 entries
    redis_entries = await redis_client.xrange(stream_key_for_job(job_id), min="-", max="+")
    assert len(redis_entries) == 3

    # Verify Postgres job_events persisted all 3 rows
    async with session_factory() as session:
        db_rows = list(
            (
                await session.execute(
                    select(JobEvent)
                    .where(JobEvent.job_id == job_id)
                    .order_by(JobEvent.id.asc())
                )
            )
            .scalars()
            .all()
        )
    assert [r.event_type for r in db_rows] == [
        "job_started",
        "sources_fetched",
        "job_completed",
    ]
    assert [r.stream_id for r in db_rows] == [e1.id, e2.id, e3.id]

    # Delete Redis stream to simulate TTL expiry and verify Postgres Last-Event-ID replay
    await redis_client.delete(stream_key_for_job(job_id))
    replayed = await event_bus.list_events(job_id, last_event_id=e1.id)
    assert [e.id for e in replayed] == [e2.id, e3.id]
    assert [e.event_type for e in replayed] == ["sources_fetched", "job_completed"]


async def test_event_bus_subscribe_replays_and_tails_live_without_duplicates(
    infra_env: dict[str, Any],
) -> None:
    event_bus: JobEventBus = infra_env["event_bus"]
    job_id = await infra_env["create_job"]()

    first = await event_bus.publish(job_id, "job_started", {"phase": "init"})
    received: list[StreamEvent] = []

    async def _consumer() -> None:
        async for item in event_bus.subscribe(
            job_id,
            block_ms=500,
            heartbeat_interval_s=30.0,
        ):
            if item is not None:
                received.append(item)

    consumer_task = asyncio.create_task(_consumer())
    await asyncio.sleep(0.1)

    second = await event_bus.publish(job_id, "sources_fetched", {"count": 2})
    third = await event_bus.publish(job_id, "job_completed", {"score": 8.9})

    await asyncio.wait_for(consumer_task, timeout=5.0)

    assert [e.id for e in received] == [first.id, second.id, third.id]
    assert [e.event_type for e in received] == [
        "job_started",
        "sources_fetched",
        "job_completed",
    ]


async def test_worker_run_research_job_autonomous_success(
    infra_env: dict[str, Any],
) -> None:
    job_id = await infra_env["create_job"](
        topic="Autonomous retrieval benchmarks",
        config_json={"enable_hitl_review": False, "max_loops": 1},
    )
    ctx: dict[str, Any] = {
        "settings": infra_env["settings"],
        "session_factory": infra_env["session_factory"],
        "event_bus": infra_env["event_bus"],
        "checkpointer": MemorySaver(),
        "workflow_factory": _make_stub_workflow_factory(score=8.8),
    }

    outcome = await run_research_job(ctx, str(job_id))
    assert outcome["status"] == JobStatus.COMPLETED.value
    assert outcome["evidence_score"] == 8.8

    async with infra_env["session_factory"]() as session:
        job = await session.get(ResearchJob, job_id)
        assert job is not None
        assert job.status == JobStatus.COMPLETED
        assert job.evidence_score == 8.8
        assert job.total_tokens == 1000
        assert job.estimated_cost_usd == Decimal("0.000500")
        assert job.final_report_json is not None
        assert len(job.final_report_json["approved_external_ids"]) == 2

    events = await infra_env["event_bus"].list_events(job_id)
    event_types = [e.event_type for e in events]
    assert event_types[0] == "job_started"
    assert "sources_fetched" in event_types
    assert "evidence_retrieved" in event_types
    assert event_types[-1] == "job_completed"


async def test_worker_hitl_pause_and_restart_safe_resume(
    infra_env: dict[str, Any],
) -> None:
    job_id = await infra_env["create_job"](
        topic="Human-in-the-loop literature verification",
        config_json={"enable_hitl_review": True, "max_loops": 1},
    )
    workflow_factory = _make_stub_workflow_factory(score=9.2)

    # Worker instance 1: runs up to HITL pause
    ctx_before_restart: dict[str, Any] = {
        "settings": infra_env["settings"],
        "session_factory": infra_env["session_factory"],
        "event_bus": infra_env["event_bus"],
        "checkpointer": MemorySaver(),
        "workflow_factory": workflow_factory,
    }
    pause_outcome = await run_research_job(ctx_before_restart, str(job_id))
    assert pause_outcome["status"] == JobStatus.AWAITING_REVIEW.value
    assert pause_outcome["sources_count"] == 2

    async with infra_env["session_factory"]() as session:
        paused_job = await session.get(ResearchJob, job_id)
        assert paused_job is not None
        assert paused_job.status == JobStatus.AWAITING_REVIEW
        assert "_hitl_snapshot" in paused_job.config_json

    # Worker instance 2 (fresh MemorySaver simulating worker restart):
    # approves only the first paper and resumes from Postgres state
    ctx_after_restart: dict[str, Any] = {
        "settings": infra_env["settings"],
        "session_factory": infra_env["session_factory"],
        "event_bus": infra_env["event_bus"],
        "checkpointer": MemorySaver(),
        "workflow_factory": workflow_factory,
    }
    resume_outcome = await resume_research_job(
        ctx_after_restart,
        str(job_id),
        approved_external_ids=["arxiv:2601.00001"],
    )
    assert resume_outcome["status"] == JobStatus.COMPLETED.value
    assert resume_outcome["evidence_score"] == 9.2

    async with infra_env["session_factory"]() as session:
        completed_job = await session.get(ResearchJob, job_id)
        assert completed_job is not None
        assert completed_job.status == JobStatus.COMPLETED
        assert completed_job.final_report_json is not None
        assert completed_job.final_report_json["approved_external_ids"] == ["arxiv:2601.00001"]

        db_sources = list(
            (await session.execute(select(Source).where(Source.job_id == job_id)))
            .scalars()
            .all()
        )
        approval_map = {s.external_id: s.approved_by_user for s in db_sources}
        assert approval_map == {
            "arxiv:2601.00001": True,
            "arxiv:2601.00002": False,
        }

    events = await infra_env["event_bus"].list_events(job_id)
    event_types = [e.event_type for e in events]
    assert "awaiting_review" in event_types
    assert "job_resumed" in event_types
    assert event_types[-1] == "job_completed"


async def test_worker_records_failure_and_emits_job_failed(
    infra_env: dict[str, Any],
) -> None:
    job_id = await infra_env["create_job"](topic="Failure propagation check")
    ctx: dict[str, Any] = {
        "settings": infra_env["settings"],
        "session_factory": infra_env["session_factory"],
        "event_bus": infra_env["event_bus"],
        "checkpointer": MemorySaver(),
        "workflow_factory": _make_stub_workflow_factory(fail_on_run=True),
    }

    outcome = await run_research_job(ctx, str(job_id))
    assert outcome["status"] == JobStatus.FAILED.value
    assert "Simulated upstream MCP outage" in outcome["error"]

    async with infra_env["session_factory"]() as session:
        job = await session.get(ResearchJob, job_id)
        assert job is not None
        assert job.status == JobStatus.FAILED
        assert job.error_message is not None
        assert "Simulated upstream MCP outage" in job.error_message

    events = await infra_env["event_bus"].list_events(job_id)
    assert events[-1].event_type == "job_failed"