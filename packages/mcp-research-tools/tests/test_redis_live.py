from __future__ import annotations

import uuid

import pytest

from mcp_research_tools.cache import RedisTTLCache, build_cache_key
from mcp_research_tools.config import MCPSettings
from mcp_research_tools.schemas import PaperRecord, PaperSearchResponse


async def test_live_redis_ttl_cache_roundtrip() -> None:
    prefix = f"synapse:mcp:test:{uuid.uuid4().hex[:8]}"
    settings = MCPSettings(_env_file=None, redis_cache_prefix=prefix)
    cache = RedisTTLCache(settings=settings)
    client = cache._get_client()

    try:
        await client.ping()
    except Exception as exc:
        await cache.close()
        pytest.skip(f"Local Docker Redis unavailable: {exc}")

    payload = {"query": "synapse-live-test", "max_results": 1}
    key = build_cache_key(prefix, "live_check", payload)
    calls = 0

    async def _fetcher() -> PaperSearchResponse:
        nonlocal calls
        calls += 1
        return PaperSearchResponse(
            source="arxiv",
            query="synapse-live-test",
            total_returned=1,
            cached=False,
            latency_ms=1.0,
            papers=[
                PaperRecord(
                    source="arxiv",
                    source_id="2601.00001",
                    title="Live Redis Verification Paper",
                )
            ],
        )

    try:
        first, hit1 = await cache.get_or_fetch(
            namespace="live_check",
            payload=payload,
            model_cls=PaperSearchResponse,
            ttl_seconds=30,
            fetcher=_fetcher,
        )
        second, hit2 = await cache.get_or_fetch(
            namespace="live_check",
            payload=payload,
            model_cls=PaperSearchResponse,
            ttl_seconds=30,
            fetcher=_fetcher,
        )
        ttl_remaining = await client.ttl(key)

        assert calls == 1
        assert hit1 is False
        assert hit2 is True
        assert first.papers[0].source_id == second.papers[0].source_id
        assert 0 < ttl_remaining <= 30
    finally:
        await client.delete(key)
        await cache.close()