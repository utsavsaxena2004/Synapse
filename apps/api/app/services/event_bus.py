from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncGenerator, Collection
from datetime import UTC, datetime
from typing import Any

import redis.asyncio as redis
import structlog
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import JobEvent, JobStatus, ResearchJob

logger = structlog.get_logger(__name__)

STREAM_PREFIX = "synapse:job"
DEFAULT_STREAM_MAXLEN = 500
DEFAULT_STREAM_TTL_SECONDS = 86_400

TERMINAL_EVENT_TYPES: frozenset[str] = frozenset({"job_completed", "job_failed"})
PAUSE_EVENT_TYPES: frozenset[str] = frozenset({"awaiting_review"})
TERMINAL_JOB_STATUSES: frozenset[JobStatus] = frozenset(
    {JobStatus.COMPLETED, JobStatus.FAILED}
)


def stream_key_for_job(job_id: uuid.UUID | str) -> str:
    return f"{STREAM_PREFIX}:{job_id}:events"


def _decode_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _parse_stream_id(stream_id: str) -> tuple[int, int] | None:
    parts = stream_id.strip().split("-", 1)
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def _is_after_cursor(candidate_id: str, cursor_id: str) -> bool:
    cand = _parse_stream_id(candidate_id)
    curr = _parse_stream_id(cursor_id)
    if cand is not None and curr is not None:
        return cand > curr
    return candidate_id > cursor_id


class StreamEvent(BaseModel):
    """Canonical event envelope shared by Redis Streams, Postgres job_events, and SSE."""

    id: str
    job_id: str
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str

    def to_sse(self) -> str:
        """Format this event as a spec-compliant Server-Sent Events frame."""
        data = json.dumps(self.model_dump(mode="json"), default=str)
        return f"id: {self.id}\nevent: {self.event_type}\ndata: {data}\n\n"


class JobEventBus:
    """Dual-write event bus backed by Redis Streams (live) and Postgres (durable replay)."""

    def __init__(
        self,
        redis_client: redis.Redis | None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        *,
        stream_maxlen: int = DEFAULT_STREAM_MAXLEN,
        stream_ttl_seconds: int = DEFAULT_STREAM_TTL_SECONDS,
    ) -> None:
        self._redis = redis_client
        self._session_factory = session_factory
        self._stream_maxlen = stream_maxlen
        self._stream_ttl_seconds = stream_ttl_seconds

    async def publish(
        self,
        job_id: uuid.UUID | str,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> StreamEvent:
        """Append an event to Redis Streams and durably persist it in Postgres job_events."""
        job_uuid = uuid.UUID(str(job_id))
        job_id_str = str(job_uuid)
        safe_payload = json.loads(json.dumps(payload or {}, default=str))
        created_at = datetime.now(UTC).isoformat()

        stream_id = f"{int(time.time() * 1000)}-0"
        if self._redis is not None:
            key = stream_key_for_job(job_id_str)
            fields = {
                "job_id": job_id_str,
                "event_type": event_type,
                "payload": json.dumps(safe_payload),
                "created_at": created_at,
            }
            try:
                raw_id = await self._redis.xadd(
                    key,
                    fields,
                    maxlen=self._stream_maxlen,
                    approximate=True,
                )
                stream_id = _decode_str(raw_id)
                await self._redis.expire(key, self._stream_ttl_seconds)
            except Exception as exc:
                logger.warning(
                    "event_bus_redis_publish_failed",
                    job_id=job_id_str,
                    event_type=event_type,
                    error=str(exc),
                )

        if self._session_factory is not None:
            async with self._session_factory() as session:
                session.add(
                    JobEvent(
                        job_id=job_uuid,
                        stream_id=stream_id,
                        event_type=event_type,
                        payload=safe_payload,
                    )
                )
                await session.commit()

        return StreamEvent(
            id=stream_id,
            job_id=job_id_str,
            event_type=event_type,
            payload=safe_payload,
            created_at=created_at,
        )

    async def list_events(
        self,
        job_id: uuid.UUID | str,
        *,
        last_event_id: str | None = None,
        limit: int = 500,
    ) -> list[StreamEvent]:
        """Load ordered historical events strictly after last_event_id."""
        job_uuid = uuid.UUID(str(job_id))
        job_id_str = str(job_uuid)
        clean_cursor = (last_event_id or "").strip()
        if clean_cursor in {"", "0", "0-0"}:
            clean_cursor = ""

        if self._session_factory is not None:
            return await self._list_events_from_db(
                job_uuid,
                cursor=clean_cursor or None,
                limit=limit,
            )

        if self._redis is not None:
            return await self._list_events_from_redis(
                job_id_str,
                cursor=clean_cursor or None,
                limit=limit,
            )

        return []

    async def _list_events_from_db(
        self,
        job_uuid: uuid.UUID,
        *,
        cursor: str | None,
        limit: int,
    ) -> list[StreamEvent]:
        assert self._session_factory is not None
        async with self._session_factory() as session:
            stmt = (
                select(JobEvent)
                .where(JobEvent.job_id == job_uuid)
                .order_by(JobEvent.id.asc())
            )
            if cursor is not None:
                anchor_id = (
                    await session.execute(
                        select(JobEvent.id)
                        .where(
                            JobEvent.job_id == job_uuid,
                            JobEvent.stream_id == cursor,
                        )
                        .order_by(JobEvent.id.desc())
                        .limit(1)
                    )
                ).scalar_one_or_none()
                if anchor_id is not None:
                    stmt = stmt.where(JobEvent.id > anchor_id).limit(limit)
                    rows = list((await session.execute(stmt)).scalars().all())
                else:
                    all_rows = list((await session.execute(stmt)).scalars().all())
                    rows = [
                        row for row in all_rows if _is_after_cursor(row.stream_id, cursor)
                    ][:limit]
            else:
                rows = list((await session.execute(stmt.limit(limit))).scalars().all())

        return [
            StreamEvent(
                id=row.stream_id,
                job_id=str(row.job_id),
                event_type=row.event_type,
                payload=dict(row.payload or {}),
                created_at=row.created_at.isoformat(),
            )
            for row in rows
        ]

    async def _list_events_from_redis(
        self,
        job_id_str: str,
        *,
        cursor: str | None,
        limit: int,
    ) -> list[StreamEvent]:
        assert self._redis is not None
        key = stream_key_for_job(job_id_str)
        min_id = f"({cursor}" if cursor else "-"
        entries = await self._redis.xrange(key, min=min_id, max="+", count=limit)
        return [
            self._decode_redis_entry(job_id_str, entry_id, fields)
            for entry_id, fields in entries
        ]

    def _decode_redis_entry(
        self,
        job_id_str: str,
        entry_id: Any,
        raw_fields: dict[Any, Any],
    ) -> StreamEvent:
        fields = {_decode_str(k): _decode_str(v) for k, v in raw_fields.items()}
        raw_payload = fields.get("payload", "{}")
        try:
            payload = json.loads(raw_payload)
            if not isinstance(payload, dict):
                payload = {"value": payload}
        except json.JSONDecodeError:
            payload = {"raw": raw_payload}

        return StreamEvent(
            id=_decode_str(entry_id),
            job_id=fields.get("job_id", job_id_str),
            event_type=fields.get("event_type", "unknown"),
            payload=payload,
            created_at=fields.get("created_at", datetime.now(UTC).isoformat()),
        )

    async def _is_job_stopped_in_db(
        self,
        job_uuid: uuid.UUID,
        *,
        stop_on_pause: bool,
    ) -> bool:
        if self._session_factory is None:
            return False
        async with self._session_factory() as session:
            job_status = (
                await session.execute(
                    select(ResearchJob.status).where(ResearchJob.id == job_uuid)
                )
            ).scalar_one_or_none()
        if job_status is None:
            return True
        if job_status in TERMINAL_JOB_STATUSES:
            return True
        return stop_on_pause and job_status == JobStatus.AWAITING_REVIEW

    async def subscribe(
        self,
        job_id: uuid.UUID | str,
        *,
        last_event_id: str | None = None,
        block_ms: int = 2000,
        heartbeat_interval_s: float = 15.0,
        stop_on_pause: bool = True,
        stop_event_types: Collection[str] | None = None,
    ) -> AsyncGenerator[StreamEvent | None, None]:
        """Replay missed events, then tail live Redis Stream entries.

        Yields StreamEvent for job events and None for keep-alive SSE heartbeats.
        """
        job_uuid = uuid.UUID(str(job_id))
        job_id_str = str(job_uuid)
        effective_stops = (
            set(stop_event_types)
            if stop_event_types is not None
            else (
                set(TERMINAL_EVENT_TYPES | PAUSE_EVENT_TYPES)
                if stop_on_pause
                else set(TERMINAL_EVENT_TYPES)
            )
        )

        seen_ids: set[str] = set()
        cursor = (last_event_id or "").strip() or "0-0"

        # Phase 1: Durable catch-up replay
        history = await self.list_events(job_uuid, last_event_id=last_event_id)
        for event in history:
            seen_ids.add(event.id)
            cursor = event.id
            yield event
            if event.event_type in effective_stops:
                return

        if await self._is_job_stopped_in_db(job_uuid, stop_on_pause=stop_on_pause):
            return

        if self._redis is None:
            return

        # Phase 2: Live tail via Redis Streams XREAD
        key = stream_key_for_job(job_id_str)
        last_heartbeat = time.monotonic()

        try:
            while True:
                response = await self._redis.xread(
                    {key: cursor},
                    block=block_ms,
                    count=50,
                )
                if response:
                    for _, entries in response:
                        for entry_id, raw_fields in entries:
                            event = self._decode_redis_entry(job_id_str, entry_id, raw_fields)
                            cursor = event.id
                            if event.id in seen_ids:
                                continue
                            seen_ids.add(event.id)
                            last_heartbeat = time.monotonic()
                            yield event
                            if event.event_type in effective_stops:
                                return
                    continue

                if await self._is_job_stopped_in_db(job_uuid, stop_on_pause=stop_on_pause):
                    return

                now = time.monotonic()
                if now - last_heartbeat >= heartbeat_interval_s:
                    last_heartbeat = now
                    yield None
        except asyncio.CancelledError:
            logger.debug("event_bus_subscriber_cancelled", job_id=job_id_str)
            return