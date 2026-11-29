from __future__ import annotations

import time
from typing import Any

from defusedxml import ElementTree as ET

from mcp_research_tools.cache import RedisTTLCache, get_cache
from mcp_research_tools.config import MCPSettings, get_settings
from mcp_research_tools.http_client import SharedHTTPClient, get_http_client
from mcp_research_tools.schemas import PaperRecord, PaperSearchInput, PaperSearchResponse

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


def _clean_text(value: str | None) -> str | None:
    if not value:
        return None
    return " ".join(value.split())


def _parse_arxiv_feed(xml_text: str, year_from: int | None, year_to: int | None) -> list[PaperRecord]:
    root = ET.fromstring(xml_text)
    papers: list[PaperRecord] = []

    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = _clean_text(entry.findtext("atom:id", default="", namespaces=ATOM_NS)) or ""
        arxiv_id = raw_id.rsplit("/abs/", maxsplit=1)[-1] if "/abs/" in raw_id else raw_id
        title = _clean_text(entry.findtext("atom:title", default="", namespaces=ATOM_NS)) or ""
        if not title:
            continue

        published = _clean_text(entry.findtext("atom:published", default="", namespaces=ATOM_NS))
        published_year: int | None = None
        if published and len(published) >= 4 and published[:4].isdigit():
            published_year = int(published[:4])

        if year_from is not None and (published_year is None or published_year < year_from):
            continue
        if year_to is not None and (published_year is None or published_year > year_to):
            continue

        authors = [
            name
            for author in entry.findall("atom:author", ATOM_NS)
            if (name := _clean_text(author.findtext("atom:name", default="", namespaces=ATOM_NS)))
        ]
        abstract = _clean_text(entry.findtext("atom:summary", default="", namespaces=ATOM_NS))
        doi = _clean_text(entry.findtext("arxiv:doi", default="", namespaces=ATOM_NS))

        pdf_url: str | None = None
        for link in entry.findall("atom:link", ATOM_NS):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href")
                break

        categories = [
            term
            for cat in entry.findall("atom:category", ATOM_NS)
            if (term := cat.attrib.get("term"))
        ]

        papers.append(
            PaperRecord(
                source="arxiv",
                source_id=arxiv_id,
                title=title,
                authors=authors,
                abstract=abstract,
                published_year=published_year,
                published_date=published[:10] if published else None,
                venue="arXiv",
                doi=doi,
                url=raw_id or None,
                pdf_url=pdf_url,
                fields_of_study=categories,
            )
        )

    return papers


async def search_arxiv(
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
        # Over-fetch slightly when year filters are set since ArXiv API lacks exact year bounds
        fetch_limit = min(params.max_results * 2, 50) if (params.year_from or params.year_to) else params.max_results
        query_params: dict[str, Any] = {
            "search_query": f"all:{params.query}",
            "start": 0,
            "max_results": fetch_limit,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        response = await client.request("GET", ARXIV_API_URL, params=query_params)
        papers = _parse_arxiv_feed(response.text, params.year_from, params.year_to)[: params.max_results]
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return PaperSearchResponse(
            source="arxiv",
            query=params.query,
            total_returned=len(papers),
            cached=False,
            latency_ms=elapsed_ms,
            papers=papers,
        )

    result, was_cached = await cache_store.get_or_fetch(
        namespace="arxiv:search",
        payload=params.model_dump(),
        model_cls=PaperSearchResponse,
        ttl_seconds=cfg.ttl_arxiv_seconds,
        fetcher=_fetch,
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return result.model_copy(update={"cached": was_cached, "latency_ms": elapsed_ms})