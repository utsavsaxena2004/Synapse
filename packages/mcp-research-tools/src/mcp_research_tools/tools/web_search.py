from __future__ import annotations

import time
from typing import Literal

from mcp_research_tools.cache import RedisTTLCache, get_cache
from mcp_research_tools.config import MCPSettings, get_settings
from mcp_research_tools.http_client import SharedHTTPClient, get_http_client
from mcp_research_tools.schemas import WebResult, WebSearchInput, WebSearchResponse

SERPER_URL = "https://google.serper.dev/search"
TAVILY_URL = "https://api.tavily.com/search"


class WebSearchConfigError(RuntimeError):
    """Raised when no configured web search API key matches the requested provider."""


def _resolve_provider(
    requested: Literal["auto", "serper", "tavily"],
    settings: MCPSettings,
) -> Literal["serper", "tavily"]:
    if requested == "serper":
        if not settings.serper_api_key:
            raise WebSearchConfigError("SERPER_API_KEY is not configured in .env")
        return "serper"
    if requested == "tavily":
        if not settings.tavily_api_key:
            raise WebSearchConfigError("TAVILY_API_KEY is not configured in .env")
        return "tavily"

    if settings.serper_api_key:
        return "serper"
    if settings.tavily_api_key:
        return "tavily"
    raise WebSearchConfigError("Set SERPER_API_KEY or TAVILY_API_KEY in .env to enable web search")


async def search_web(
    params: WebSearchInput,
    *,
    http_client: SharedHTTPClient | None = None,
    cache: RedisTTLCache | None = None,
    settings: MCPSettings | None = None,
) -> WebSearchResponse:
    cfg = settings or get_settings()
    client = http_client or get_http_client()
    cache_store = cache or get_cache()
    provider = _resolve_provider(params.provider, cfg)
    started = time.perf_counter()

    async def _fetch() -> WebSearchResponse:
        results: list[WebResult] = []
        if provider == "serper":
            response = await client.request(
                "POST",
                SERPER_URL,
                headers={"X-API-KEY": cfg.serper_api_key or "", "Content-Type": "application/json"},
                json={"q": params.query, "num": params.max_results},
            )
            data = response.json()
            for idx, item in enumerate(data.get("organic") or [], start=1):
                if not item.get("link"):
                    continue
                results.append(
                    WebResult(
                        title=item.get("title") or item["link"],
                        url=item["link"],
                        snippet=item.get("snippet") or "",
                        position=item.get("position") or idx,
                        published_date=item.get("date"),
                    )
                )
        else:
            response = await client.request(
                "POST",
                TAVILY_URL,
                headers={"Content-Type": "application/json"},
                json={
                    "api_key": cfg.tavily_api_key or "",
                    "query": params.query,
                    "max_results": params.max_results,
                    "search_depth": "basic",
                },
            )
            data = response.json()
            for idx, item in enumerate(data.get("results") or [], start=1):
                if not item.get("url"):
                    continue
                results.append(
                    WebResult(
                        title=item.get("title") or item["url"],
                        url=item["url"],
                        snippet=item.get("content") or "",
                        position=idx,
                        published_date=item.get("published_date"),
                    )
                )

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return WebSearchResponse(
            provider_used=provider,
            query=params.query,
            total_returned=len(results[: params.max_results]),
            cached=False,
            latency_ms=elapsed_ms,
            results=results[: params.max_results],
        )

    cache_payload = {**params.model_dump(), "resolved_provider": provider}
    result, was_cached = await cache_store.get_or_fetch(
        namespace="web:search",
        payload=cache_payload,
        model_cls=WebSearchResponse,
        ttl_seconds=cfg.ttl_web_search_seconds,
        fetcher=_fetch,
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return result.model_copy(update={"cached": was_cached, "latency_ms": elapsed_ms})