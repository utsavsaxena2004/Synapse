from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import redis.asyncio as redis
import structlog
from pydantic import BaseModel

from mcp_research_tools.config import MCPSettings, get_settings

logger = structlog.get_logger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)


def build_cache_key(prefix: str, namespace: str, payload: dict[str, Any]) -> str:
    """Create a deterministic SHA-256 Redis key from a normalized payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{prefix}:{namespace}:{digest}"


class RedisTTLCache:
    """Async Redis TTL cache for Pydantic response models."""

    def __init__(
        self,
        settings: MCPSettings | None = None,
        client: Any | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = redis.from_url(
                self._settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
            )
        return self._client

    async def get_model(self, key: str, model_cls: type[ModelT]) -> ModelT | None:
        try:
            raw = await self._get_client().get(key)
        except Exception as exc:
            logger.warning("redis_cache_get_failed", key=key, error=str(exc))
            return None

        if raw is None:
            return None

        try:
            return model_cls.model_validate_json(raw)
        except Exception as exc:
            logger.warning("redis_cache_deserialize_failed", key=key, error=str(exc))
            return None

    async def set_model(self, key: str, value: BaseModel, ttl_seconds: int) -> None:
        try:
            await self._get_client().set(key, value.model_dump_json(), ex=ttl_seconds)
        except Exception as exc:
            logger.warning("redis_cache_set_failed", key=key, error=str(exc))

    async def get_or_fetch(
        self,
        *,
        namespace: str,
        payload: dict[str, Any],
        model_cls: type[ModelT],
        ttl_seconds: int,
        fetcher: Callable[[], Awaitable[ModelT]],
    ) -> tuple[ModelT, bool]:
        """Return (model, cache_hit). Populates Redis on miss."""
        key = build_cache_key(self._settings.redis_cache_prefix, namespace, payload)
        cached = await self.get_model(key, model_cls)
        if cached is not None:
            return cached, True

        fresh = await fetcher()
        await self.set_model(key, fresh, ttl_seconds)
        return fresh, False

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


_shared_cache: RedisTTLCache | None = None


def get_cache() -> RedisTTLCache:
    global _shared_cache
    if _shared_cache is None:
        _shared_cache = RedisTTLCache()
    return _shared_cache