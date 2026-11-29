from __future__ import annotations

import httpx
import pytest
import respx

from mcp_research_tools.cache import RedisTTLCache, build_cache_key
from mcp_research_tools.config import MCPSettings
from mcp_research_tools.http_client import SharedHTTPClient
from mcp_research_tools.schemas import (
    CitationLookupInput,
    PaperSearchInput,
    WebSearchInput,
)
from mcp_research_tools.tools.arxiv import ARXIV_API_URL, search_arxiv
from mcp_research_tools.tools.neo4j_readonly import (
    CypherReadOnlyViolation,
    validate_readonly_cypher,
)
from mcp_research_tools.tools.openalex import OPENALEX_WORKS_URL, search_openalex
from mcp_research_tools.tools.semantic_scholar import (
    S2_BASE_URL,
    lookup_citations,
    search_semantic_scholar,
)
from mcp_research_tools.tools.web_search import SERPER_URL, TAVILY_URL, search_web


class FakeAsyncRedis:
    def __init__(self) -> None:
        self.store: dict[str, tuple[str, int]] = {}

    async def get(self, key: str) -> str | None:
        entry = self.store.get(key)
        return entry[0] if entry else None

    async def set(self, key: str, value: str, ex: int = 60) -> bool:
        self.store[key] = (value, ex)
        return True

    async def aclose(self) -> None:
        return None


ARXIV_SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.12345v1</id>
    <published>2024-01-22T18:00:00Z</published>
    <title>GraphRAG for Autonomous Scientific Discovery</title>
    <summary>We combine knowledge graphs with multi-agent synthesis.</summary>
    <author><name>Jane Doe</name></author>
    <author><name>John Smith</name></author>
    <link title="pdf" href="http://arxiv.org/pdf/2401.12345v1" type="application/pdf"/>
    <category term="cs.AI"/>
  </entry>
</feed>
"""


def test_build_cache_key_is_order_independent() -> None:
    k1 = build_cache_key("synapse", "arxiv", {"query": "rag", "max_results": 5})
    k2 = build_cache_key("synapse", "arxiv", {"max_results": 5, "query": "rag"})
    assert k1 == k2


@respx.mock
async def test_arxiv_search_parses_xml_and_caches() -> None:
    settings = MCPSettings(_env_file=None)
    fake_redis = FakeAsyncRedis()
    cache = RedisTTLCache(settings=settings, client=fake_redis)
    http_client = SharedHTTPClient(settings=settings)

    route = respx.get(ARXIV_API_URL).mock(
        return_value=httpx.Response(200, text=ARXIV_SAMPLE_XML)
    )

    req = PaperSearchInput(query="GraphRAG", max_results=5, year_from=2023)
    first = await search_arxiv(req, http_client=http_client, cache=cache, settings=settings)
    second = await search_arxiv(req, http_client=http_client, cache=cache, settings=settings)

    assert route.call_count == 1
    assert first.cached is False
    assert second.cached is True
    assert first.total_returned == 1
    assert first.papers[0].source_id == "2401.12345v1"
    assert first.papers[0].authors == ["Jane Doe", "John Smith"]
    assert first.papers[0].pdf_url == "http://arxiv.org/pdf/2401.12345v1"
    await http_client.close()


@respx.mock
async def test_semantic_scholar_search_and_citations() -> None:
    settings = MCPSettings(_env_file=None, semantic_scholar_api_key="test-s2-key")
    cache = RedisTTLCache(settings=settings, client=FakeAsyncRedis())
    http_client = SharedHTTPClient(settings=settings)

    respx.get(f"{S2_BASE_URL}/paper/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "paperId": "abc123",
                        "title": "Attention Is All You Need",
                        "year": 2017,
                        "citationCount": 120000,
                        "authors": [{"name": "Ashish Vaswani"}],
                        "externalIds": {"DOI": "10.5555/3295222.3295349"},
                    }
                ]
            },
        )
    )
    respx.get(f"{S2_BASE_URL}/paper/abc123/citations").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "citingPaper": {
                            "paperId": "def456",
                            "title": "BERT",
                            "year": 2018,
                            "authors": [{"name": "Jacob Devlin"}],
                        }
                    }
                ]
            },
        )
    )

    search_res = await search_semantic_scholar(
        PaperSearchInput(query="Attention", max_results=3),
        http_client=http_client,
        cache=cache,
        settings=settings,
    )
    cite_res = await lookup_citations(
        CitationLookupInput(paper_id="abc123", direction="citations", max_results=5),
        http_client=http_client,
        cache=cache,
        settings=settings,
    )

    assert search_res.papers[0].doi == "10.5555/3295222.3295349"
    assert cite_res.total_returned == 1
    assert cite_res.related_papers[0].title == "BERT"
    await http_client.close()


@respx.mock
async def test_openalex_reconstructs_inverted_abstract() -> None:
    settings = MCPSettings(_env_file=None)
    cache = RedisTTLCache(settings=settings, client=FakeAsyncRedis())
    http_client = SharedHTTPClient(settings=settings)

    respx.get(OPENALEX_WORKS_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W99999",
                        "display_name": "Multi-Agent Research Orchestration",
                        "publication_year": 2025,
                        "cited_by_count": 42,
                        "doi": "https://doi.org/10.1234/synapse",
                        "abstract_inverted_index": {"Agents": [0], "verify": [1], "hypotheses.": [2]},
                        "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
                    }
                ]
            },
        )
    )

    res = await search_openalex(
        PaperSearchInput(query="multi-agent", max_results=2),
        http_client=http_client,
        cache=cache,
        settings=settings,
    )
    assert res.papers[0].source_id == "W99999"
    assert res.papers[0].abstract == "Agents verify hypotheses."
    assert res.papers[0].doi == "10.1234/synapse"
    await http_client.close()


@respx.mock
async def test_web_search_serper_and_tavily() -> None:
    http_client = SharedHTTPClient(settings=MCPSettings(_env_file=None))

    serper_settings = MCPSettings(_env_file=None, serper_api_key="serper-secret")
    respx.post(SERPER_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "organic": [
                    {"title": "MCP Spec", "link": "https://modelcontextprotocol.io", "snippet": "Protocol"}
                ]
            },
        )
    )
    s_res = await search_web(
        WebSearchInput(query="MCP spec", max_results=3),
        http_client=http_client,
        cache=RedisTTLCache(settings=serper_settings, client=FakeAsyncRedis()),
        settings=serper_settings,
    )
    assert s_res.provider_used == "serper"
    assert s_res.results[0].url == "https://modelcontextprotocol.io"

    tavily_settings = MCPSettings(_env_file=None, tavily_api_key="tavily-secret")
    respx.post(TAVILY_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {"title": "Synapse Docs", "url": "https://example.com/synapse", "content": "Details"}
                ]
            },
        )
    )
    t_res = await search_web(
        WebSearchInput(query="Synapse", max_results=3, provider="tavily"),
        http_client=http_client,
        cache=RedisTTLCache(settings=tavily_settings, client=FakeAsyncRedis()),
        settings=tavily_settings,
    )
    assert t_res.provider_used == "tavily"
    assert t_res.results[0].snippet == "Details"
    await http_client.close()


def test_neo4j_readonly_guard_allows_safe_reads_and_ignores_string_literals() -> None:
    safe_q = """
    // Search for papers mentioning DELETE or CREATE in their titles
    MATCH (p:Paper)-[:CITES]->(target:Paper)
    WHERE p.title CONTAINS 'DELETE' AND p.summary <> "CREATE graph"
    RETURN p.title, target.title LIMIT 10
    """
    validated = validate_readonly_cypher(safe_q)
    assert "MATCH (p:Paper)" in validated


@pytest.mark.parametrize(
    "malicious_query",
    [
        "CREATE (n:Paper {title: 'hack'}) RETURN n",
        "MATCH (n) DETACH DELETE n RETURN count(n)",
        "MATCH (p:Paper) SET p.title = 'pwned' RETURN p",
        "MATCH (p:Paper) MERGE (a:Author {name: 'x'}) RETURN a",
        "MATCH (p:Paper) RETURN p; DROP INDEX idx_paper",
        "CALL apoc.cypher.doIt('CREATE (n)', {}) YIELD value RETURN value",
        "LOAD CSV FROM 'file:///etc/passwd' AS row RETURN row",
        "MATCH (p:Paper) /* hidden */ REMOVE p.abstract RETURN p",
    ],
)
def test_neo4j_readonly_guard_blocks_mutations(malicious_query: str) -> None:
    with pytest.raises(CypherReadOnlyViolation):
        validate_readonly_cypher(malicious_query)