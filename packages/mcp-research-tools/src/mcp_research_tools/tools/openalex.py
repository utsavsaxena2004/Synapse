from __future__ import annotations

import time
from typing import Any

from mcp_research_tools.cache import RedisTTLCache, get_cache
from mcp_research_tools.config import MCPSettings, get_settings
from mcp_research_tools.http_client import SharedHTTPClient, get_http_client
from mcp_research_tools.schemas import PaperRecord, PaperSearchInput, PaperSearchResponse

OPENALEX_WORKS_URL = "https://api.openalex.org/works"


def _reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    if not inverted_index:
        return None
    positions: list[tuple[int, str]] = [
        (idx, word) for word, indices in inverted_index.items() for idx in indices
    ]
    if not positions:
        return None
    positions.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positions)


def _to_paper_record(work: dict[str, Any]) -> PaperRecord | None:
    work_id = work.get("id")
    title = (work.get("display_name") or work.get("title") or "").strip()
    if not work_id or not title:
        return None

    authors = [
        name
        for authorship in (work.get("authorships") or [])
        if isinstance(authorship, dict)
        and (name := ((authorship.get("author") or {}).get("display_name") or "").strip())
    ]

    primary_location = work.get("primary_location") or {}
    source_meta = primary_location.get("source") or {}
    open_access = work.get("open_access") or {}

    raw_doi = work.get("doi")
    doi = raw_doi.replace("https://doi.org/", "") if isinstance(raw_doi, str) else None

    concepts = [
        c["display_name"]
        for c in (work.get("concepts") or [])[:5]
        if isinstance(c, dict) and c.get("display_name")
    ]

    return PaperRecord(
        source="openalex",
        source_id=str(work_id).rsplit("/", maxsplit=1)[-1],
        title=title,
        authors=authors,
        abstract=_reconstruct_abstract(work.get("abstract_inverted_index")),
        published_year=work.get("publication_year"),
        published_date=work.get("publication_date"),
        venue=source_meta.get("display_name"),
        doi=doi,
        url=primary_location.get("landing_page_url") or str(work_id),
        pdf_url=primary_location.get("pdf_url") or open_access.get("oa_url"),
        citation_count=work.get("cited_by_count"),
        fields_of_study=concepts,
    )


async def search_openalex(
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
            "search": params.query,
            "per-page": params.max_results,
        }
        filters: list[str] = []
        if params.year_from is not None:
            filters.append(f"from_publication_date:{params.year_from}-01-01")
        if params.year_to is not None:
            filters.append(f"to_publication_date:{params.year_to}-12-31")
        if filters:
            query_params["filter"] = ",".join(filters)
        if cfg.openalex_mailto:
            query_params["mailto"] = cfg.openalex_mailto

        response = await client.request("GET", OPENALEX_WORKS_URL, params=query_params)
        data = response.json()
        papers = [
            rec
            for work in (data.get("results") or [])
            if (rec := _to_paper_record(work)) is not None
        ]
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return PaperSearchResponse(
            source="openalex",
            query=params.query,
            total_returned=len(papers),
            cached=False,
            latency_ms=elapsed_ms,
            papers=papers,
        )

    result, was_cached = await cache_store.get_or_fetch(
        namespace="openalex:search",
        payload=params.model_dump(),
        model_cls=PaperSearchResponse,
        ttl_seconds=cfg.ttl_openalex_seconds,
        fetcher=_fetch,
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return result.model_copy(update={"cached": was_cached, "latency_ms": elapsed_ms})