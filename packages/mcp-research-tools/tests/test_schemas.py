import pytest
from pydantic import ValidationError

from mcp_research_tools.config import MCPSettings
from mcp_research_tools.schemas import (
    CypherQueryInput,
    PaperRecord,
    PaperSearchInput,
    PaperSearchResponse,
    WebSearchInput,
)


def test_settings_loads_defaults() -> None:
    settings = MCPSettings(_env_file=None)
    assert settings.mcp_server_name == "synapse-research-tools"
    assert settings.redis_url.startswith("redis://")
    assert settings.ttl_arxiv_seconds >= 60


def test_paper_search_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        PaperSearchInput(query="graph rag", unknown_param=True)  # type: ignore[call-arg]


def test_paper_search_rejects_inverted_year_range() -> None:
    with pytest.raises(ValidationError):
        PaperSearchInput(query="transformers", year_from=2025, year_to=2020)


def test_paper_search_response_serializes_cleanly() -> None:
    paper = PaperRecord(
        source="arxiv",
        source_id="2310.06825",
        title="Mistral 7B",
        authors=["Albert Q. Jiang"],
        published_year=2023,
    )
    resp = PaperSearchResponse(
        source="arxiv",
        query="Mistral",
        total_returned=1,
        cached=False,
        latency_ms=12.4,
        papers=[paper],
    )
    dumped = resp.model_dump()
    assert dumped["total_returned"] == 1
    assert dumped["papers"][0]["source_id"] == "2310.06825"


def test_web_and_cypher_input_bounds() -> None:
    ws = WebSearchInput(query="  mcp protocol spec  ", max_results=5)
    assert ws.query == "mcp protocol spec"

    cq = CypherQueryInput(cypher="MATCH (p:Paper) RETURN p LIMIT 5")
    assert cq.max_rows == 50