from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import pytest
import redis.asyncio as redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.api.routes.jobs import get_arq_pool, get_event_bus
from app.config import Settings
from app.db.models import JobStatus, ResearchJob, Source, SourceType
from app.db.session import get_db
from app.main import create_app
from app.services.event_bus import JobEventBus, stream_key_for_job


class _FakeArqPool:
    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.enqueued: list[dict[str, Any]] = []

    async def enqueue_job(self, function: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if self.should_fail:
            raise ConnectionError("Simulated Redis ARQ outage")
        entry = {"function": function, "args": args, "kwargs": kwargs}
        self.enqueued.append(entry)
        return entry


def _parse_sse_frames(raw_text: str) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip() or block.strip().startswith(":"):
            continue
        frame: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("id: "):
                frame["id"] = line[4:]
            elif line.startswith("event: "):
                frame["event"] = line[7:]
            elif line.startswith("data: "):
                frame["data"] = json.loads(line[6:])
        if frame:
            frames.append(frame)
    return frames


@pytest.fixture
async def api_env() -> AsyncGenerator[dict[str, Any], None]:
    """Isolated FastAPI test harness backed by real Postgres + Redis with fake ARQ queue."""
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
    arq_pool = _FakeArqPool()

    app = create_app()

    async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_event_bus] = lambda: event_bus
    app.dependency_overrides[get_arq_pool] = lambda: arq_pool

    tracked_job_ids: list[uuid.UUID] = []

    def track_job(job_id: uuid.UUID | str) -> uuid.UUID:
        parsed = uuid.UUID(str(job_id))
        tracked_job_ids.append(parsed)
        return parsed

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        try:
            yield {
                "app": app,
                "client": client,
                "session_factory": session_factory,
                "redis": redis_client,
                "event_bus": event_bus,
                "arq_pool": arq_pool,
                "track_job": track_job,
            }
        finally:
            for job_id in tracked_job_ids:
                await redis_client.delete(stream_key_for_job(job_id))
                async with session_factory() as session:
                    job = await session.get(ResearchJob, job_id)
                    if job is not None:
                        await session.delete(job)
                        await session.commit()
            await redis_client.aclose()
            await engine.dispose()


async def test_create_list_get_job_and_events_non_blocking(api_env: dict[str, Any]) -> None:
    client: httpx.AsyncClient = api_env["client"]
    arq_pool: _FakeArqPool = api_env["arq_pool"]

    create_resp = await client.post(
        "/api/v1/jobs",
        json={
            "topic": "FlashAttention-3 FP8 quantization accuracy",
            "max_loops": 2,
            "enable_hitl_review": True,
        },
    )
    assert create_resp.status_code == 202
    body = create_resp.json()
    job_id = api_env["track_job"](body["id"])

    assert body["status"] == "queued"
    assert body["stream_url"] == f"/api/v1/jobs/{job_id}/stream"

    # Verify non-blocking ARQ enqueue with deduplication _job_id
    assert len(arq_pool.enqueued) == 1
    assert arq_pool.enqueued[0]["function"] == "run_research_job"
    assert arq_pool.enqueued[0]["args"] == (str(job_id),)
    assert arq_pool.enqueued[0]["kwargs"]["_job_id"] == f"run:{job_id}"

    # Verify GET /api/v1/jobs/{job_id}
    detail_resp = await client.get(f"/api/v1/jobs/{job_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["topic"] == "FlashAttention-3 FP8 quantization accuracy"
    assert detail["config"]["enable_hitl_review"] is True
    assert detail["config"]["max_loops"] == 2
    assert detail["sources"] == []

    # Verify GET /api/v1/jobs?status=queued includes the new job
    list_resp = await client.get("/api/v1/jobs", params={"status": "queued", "limit": 50})
    assert list_resp.status_code == 200
    listed_ids = [item["id"] for item in list_resp.json()["items"]]
    assert str(job_id) in listed_ids

    # Verify initial job_queued event was recorded
    events_resp = await client.get(f"/api/v1/jobs/{job_id}/events")
    assert events_resp.status_code == 200
    events = events_resp.json()["events"]
    assert len(events) == 1
    assert events[0]["event_type"] == "job_queued"


async def test_validation_and_not_found_guards(api_env: dict[str, Any]) -> None:
    client: httpx.AsyncClient = api_env["client"]

    bad_topic = await client.post("/api/v1/jobs", json={"topic": "   "})
    assert bad_topic.status_code == 422

    missing_id = uuid.uuid4()
    assert (await client.get(f"/api/v1/jobs/{missing_id}")).status_code == 404
    assert (await client.get(f"/api/v1/jobs/{missing_id}/events")).status_code == 404
    assert (await client.get(f"/api/v1/jobs/{missing_id}/stream")).status_code == 404
    assert (
        await client.post(
            f"/api/v1/jobs/{missing_id}/approve-sources",
            json={"approved_external_ids": ["arxiv:1"]},
        )
    ).status_code == 404


async def test_approve_sources_hitl_validation_sanitization_and_conflict(
    api_env: dict[str, Any],
) -> None:
    client: httpx.AsyncClient = api_env["client"]
    session_factory: async_sessionmaker[AsyncSession] = api_env["session_factory"]
    arq_pool: _FakeArqPool = api_env["arq_pool"]

    job_id = api_env["track_job"](uuid.uuid4())
    async with session_factory() as session:
        session.add(
            ResearchJob(
                id=job_id,
                topic="Speculative decoding latency analysis",
                status=JobStatus.AWAITING_REVIEW,
                config_json={
                    "enable_hitl_review": True,
                    "_hitl_snapshot": {"loop_count": 0, "total_tokens": 250},
                },
            )
        )
        session.add_all(
            [
                Source(
                    job_id=job_id,
                    external_id="arxiv:2601.10001",
                    source_type=SourceType.ARXIV,
                    title="Speculative Decoding at Scale",
                    authors=["X. Wang"],
                    url="https://arxiv.org/abs/2601.10001",
                    approved_by_user=True,
                ),
                Source(
                    job_id=job_id,
                    external_id="arxiv:2601.10002",
                    source_type=SourceType.ARXIV,
                    title="Low-Signal Blog Mirror",
                    authors=["Y. Doe"],
                    url="https://arxiv.org/abs/2601.10002",
                    approved_by_user=True,
                ),
            ]
        )
        await session.commit()

    # Internal _hitl_snapshot must never leak in API config response
    detail = (await client.get(f"/api/v1/jobs/{job_id}")).json()
    assert "_hitl_snapshot" not in detail["config"]
    assert len(detail["sources"]) == 2

    # Unknown external_id rejected with 422
    bad_approve = await client.post(
        f"/api/v1/jobs/{job_id}/approve-sources",
        json={"approved_external_ids": ["arxiv:9999.99999"]},
    )
    assert bad_approve.status_code == 422

    # Valid selective approval succeeds with 202 and enqueues resume_research_job
    approve_resp = await client.post(
        f"/api/v1/jobs/{job_id}/approve-sources",
        json={"approved_external_ids": ["arxiv:2601.10001"]},
    )
    assert approve_resp.status_code == 202
    approve_data = approve_resp.json()
    assert approve_data["status"] == "queued"
    assert approve_data["approved_external_ids"] == ["arxiv:2601.10001"]
    assert approve_data["rejected_count"] == 1

    assert len(arq_pool.enqueued) == 1
    assert arq_pool.enqueued[0]["function"] == "resume_research_job"
    assert arq_pool.enqueued[0]["args"] == (str(job_id), ["arxiv:2601.10001"])
    assert arq_pool.enqueued[0]["kwargs"]["_job_id"] == f"resume:{job_id}"

    # Verify DB approval flags persisted
    async with session_factory() as session:
        rows = list(
            (await session.execute(select(Source).where(Source.job_id == job_id)))
            .scalars()
            .all()
        )
        flags = {r.external_id: r.approved_by_user for r in rows}
    assert flags == {"arxiv:2601.10001": True, "arxiv:2601.10002": False}

    # Duplicate approval attempt rejected with 409 Conflict
    dup_resp = await client.post(
        f"/api/v1/jobs/{job_id}/approve-sources",
        json={"approved_external_ids": ["arxiv:2601.10001"]},
    )
    assert dup_resp.status_code == 409


async def test_sse_stream_replays_last_event_id_and_tails_live(
    api_env: dict[str, Any],
) -> None:
    client: httpx.AsyncClient = api_env["client"]
    event_bus: JobEventBus = api_env["event_bus"]
    session_factory: async_sessionmaker[AsyncSession] = api_env["session_factory"]

    job_id = api_env["track_job"](uuid.uuid4())
    async with session_factory() as session:
        session.add(
            ResearchJob(
                id=job_id,
                topic="Streaming SSE verification",
                status=JobStatus.RUNNING,
                config_json={},
            )
        )
        await session.commit()

    e1 = await event_bus.publish(job_id, "job_started", {"step": 1})
    e2 = await event_bus.publish(job_id, "sources_fetched", {"count": 3})

    async def _emit_completion_soon() -> None:
        await asyncio.sleep(0.15)
        await event_bus.publish(job_id, "job_completed", {"evidence_score": 9.0})

    publisher_task = asyncio.create_task(_emit_completion_soon())

    async with client.stream(
        "GET",
        f"/api/v1/jobs/{job_id}/stream",
        headers={"Last-Event-ID": e1.id},
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        raw_body = (await response.aread()).decode("utf-8")

    await asyncio.wait_for(publisher_task, timeout=3.0)

    frames = _parse_sse_frames(raw_body)
    assert [f["event"] for f in frames] == ["sources_fetched", "job_completed"]
    assert frames[0]["id"] == e2.id
    assert frames[0]["data"]["payload"]["count"] == 3
    assert frames[1]["data"]["payload"]["evidence_score"] == 9.0


async def test_sse_stream_closes_cleanly_on_awaiting_review(api_env: dict[str, Any]) -> None:
    client: httpx.AsyncClient = api_env["client"]
    event_bus: JobEventBus = api_env["event_bus"]
    session_factory: async_sessionmaker[AsyncSession] = api_env["session_factory"]

    job_id = api_env["track_job"](uuid.uuid4())
    async with session_factory() as session:
        session.add(
            ResearchJob(
                id=job_id,
                topic="HITL pause SSE check",
                status=JobStatus.AWAITING_REVIEW,
                config_json={"enable_hitl_review": True},
            )
        )
        await session.commit()

    await event_bus.publish(job_id, "job_started", {"step": 1})
    await event_bus.publish(job_id, "awaiting_review", {"sources_count": 2})

    async with client.stream("GET", f"/api/v1/jobs/{job_id}/stream") as response:
        assert response.status_code == 200
        raw_body = (await response.aread()).decode("utf-8")

    frames = _parse_sse_frames(raw_body)
    assert [f["event"] for f in frames] == ["job_started", "awaiting_review"]


async def test_create_job_marks_failed_when_arq_queue_unavailable(
    api_env: dict[str, Any],
) -> None:
    app = api_env["app"]
    client: httpx.AsyncClient = api_env["client"]
    session_factory: async_sessionmaker[AsyncSession] = api_env["session_factory"]
    app.dependency_overrides[get_arq_pool] = lambda: _FakeArqPool(should_fail=True)

    resp = await client.post("/api/v1/jobs", json={"topic": "Queue outage resilience test"})
    assert resp.status_code == 503

    # Verify the DB job was marked FAILED rather than left orphaned in QUEUED
    async with session_factory() as session:
        failed_job = (
            await session.execute(
                select(ResearchJob)
                .where(ResearchJob.topic == "Queue outage resilience test")
                .order_by(ResearchJob.created_at.desc())
                .limit(1)
            )
        ).scalar_one()
    api_env["track_job"](failed_job.id)
    assert failed_job.status == JobStatus.FAILED
    assert failed_job.error_message is not None
    assert "Simulated Redis ARQ outage" in failed_job.error_message