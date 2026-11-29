from __future__ import annotations

import time
from typing import Any
from urllib.parse import quote

from mcp_research_tools.cache import RedisTTLCache, get_cache
from mcp_research_tools.config import MCPSettings, get_settings
from mcp_research_tools.http_client import SharedHTTPClient, get_http_client
from mcp_research_tools.schemas import (
    CitationLookupInput,
    CitationLookupResponse,
    PaperRecord,
    PaperSearchInput,
    PaperSearchResponse,
)

S2_BASE_URL = "https://api.semanticscholar.org/graph/v1"
S2_PAPER_FIELDS = (
    "paperId,title,abstract,year,publicationDate,venue,authors,"
    "externalIds,url,openAccessPdf,citationCount,fieldsOfStudy"
)


def _s2_headers(settings: MCPSettings) -> dict[str, str]:
    if settings.semantic_scholar_api_key:
        return {"x-api-key": settings.semantic_scholar_api_key}
    return {}


def _to_paper_record(item: dict[str, Any]) -> PaperRecord | None:
    paper_id = item.get("paperId")
    title = (item.get("title") or "").strip()
    if not paper_id or not title:
        return None

    external_ids = item.get("externalIds") or {}
    open_access = item.get("openAccessPdf") or {}
    authors = [
        a["name"].strip()
        for a in (item.get("authors") or [])
        if isinstance(a, dict) and a.get("name")
    ]

    return PaperRecord(
        source="semantic_scholar",
        source_id=str(paper_id),
        title=title,
        authors=authors,
        abstract=item.get("abstract"),
        published_year=item.get("year"),
        published_date=item.get("publicationDate"),
        venue=item.get("venue") or None,
        doi=external_ids.get("DOI"),
        url=item.get("url"),
        pdf_url=open_access.get("url") if isinstance(open_access, dict) else None,
        citation_count=item.get("citationCount"),
        fields_of_study=list(item.get("fieldsOfStudy") or []),
    )


async def search_semantic_scholar(
    params: PaperSearchInput,
    *,
    http_client: SharedHTTPClient | None = None,
    cache: RedisTTLCache | None = None,
    settings: MCPSettings | None = None,
) -> PaperSearchResponse:
    cfg = settings or get_settings()
    client = http_client or get_http_client()
    cache_store = cache or get_cache()
    started = time.perf_counter()

    async def _fetch() -> PaperSearchResponse:
        query_params: dict[str, Any] = {
            "query": params.query,
            "limit": params.max_results,
            "fields": S2_PAPER_FIELDS,
        }
        if params.year_from or params.year_to:
            start = str(params.year_from) if params.year_from else ""
            end = str(params.year_to) if params.year_to else ""
            query_params["year"] = f"{start}-{end}"

        response = await client.request(
            "GET",
            f"{S2_BASE_URL}/paper/search",
            params=query_params,
            headers=_s2_headers(cfg),
        )
        data = response.json()
        papers = [
            rec
            for item in (data.get("data") or [])
            if (rec := _to_paper_record(item)) is not None
        ]
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return PaperSearchResponse(
            source="semantic_scholar",
            query=params.query,
            total_returned=len(papers),
            cached=False,
            latency_ms=elapsed_ms,
            papers=papers,
        )

    result, was_cached = await cache_store.get_or_fetch(
        namespace="s2:search",
        payload=params.model_dump(),
        model_cls=PaperSearchResponse,
        ttl_seconds=cfg.ttl_semantic_scholar_seconds,
        fetcher=_fetch,
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return result.model_copy(update={"cached": was_cached, "latency_ms": elapsed_ms})


async def lookup_citations(
    params: CitationLookupInput,
    *,
    http_client: SharedHTTPClient | None = None,
    cache: RedisTTLCache | None = None,
    settings: MCPSettings | None = None,
) -> CitationLookupResponse:
    cfg = settings or get_settings()
    client = http_client or get_http_client()
    cache_store = cache or get_cache()
    started = time.perf_counter()

    async def _fetch() -> CitationLookupResponse:
        encoded_id = quote(params.paper_id, safe=":")
        endpoint = f"{S2_BASE_URL}/paper/{encoded_id}/{params.direction}"
        nested_key = "citingPaper" if params.direction == "citations" else "citedPaper"

        response = await client.request(
            "GET",
            endpoint,
            params={"limit": params.max_results, "fields": S2_PAPER_FIELDS},
            headers=_s2_headers(cfg),
        )
        data = response.json()
        related: list[PaperRecord] = []
        for row in data.get("data") or []:
            nested = row.get(nested_key) if isinstance(row, dict) else None
            if isinstance(nested, dict):
                rec = _to_paper_record(nested)
                if rec is not None:
                    related.append(rec)

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return CitationLookupResponse(
            source="semantic_scholar",
            paper_id=params.paper_id,
            direction=params.direction,
            total_returned=len(related),
            cached=False,
            latency_ms=elapsed_ms,
            related_papers=related,
        )

    result, was_cached = await cache_store.get_or_fetch(
        namespace="s2:citations",
        payload=params.model_dump(),
        model_cls=CitationLookupResponse,
        ttl_seconds=cfg.ttl_semantic_scholar_seconds,
        fetcher=_fetch,
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return result.model_copy(update={"cached": was_cached, "latency_ms": elapsed_ms})