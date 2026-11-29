from __future__ import annotations

import httpx
import respx
from mcp import Client

from mcp_research_tools.server import create_server
from mcp_research_tools.tools.arxiv import ARXIV_API_URL

EXPECTED_TOOLS = {
    "arxiv_search",
    "semantic_scholar_search",
    "semantic_scholar_citations",
    "openalex_search",
    "web_search",
    "neo4j_readonly_query",
}

MOCK_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2602.99999v1</id>
    <published>2026-02-10T00:00:00Z</published>
    <title>Synapse Protocol Verification</title>
    <summary>End-to-end MCP tool contract test.</summary>
    <author><name>Utsav Saxena</name></author>
    <category term="cs.AI"/>
  </entry>
</feed>
"""


async def test_mcp_server_registers_all_research_tools() -> None:
    server = create_server()
    async with Client(server, raise_exceptions=True) as client:
        listed = await client.list_tools()
        tools = listed.tools if hasattr(listed, "tools") else listed
        names = {tool.name for tool in tools}
        assert names == EXPECTED_TOOLS

        for tool in tools:
            assert tool.annotations is not None
            assert tool.annotations.read_only_hint is True
            assert tool.annotations.destructive_hint is False


@respx.mock
async def test_mcp_arxiv_tool_returns_structured_output() -> None:
    respx.get(ARXIV_API_URL).mock(return_value=httpx.Response(200, text=MOCK_ARXIV_XML))

    server = create_server()
    async with Client(server, raise_exceptions=True) as client:
        result = await client.call_tool(
            "arxiv_search",
            {"query": "synapse-mcp-protocol-test", "max_results": 2},
        )
        assert not result.is_error
        assert result.structured_content is not None
        assert result.structured_content["source"] == "arxiv"
        assert result.structured_content["total_returned"] == 1
        assert result.structured_content["papers"][0]["source_id"] == "2602.99999v1"


async def test_mcp_arxiv_tool_reports_validation_error_cleanly() -> None:
    server = create_server()
    async with Client(server, raise_exceptions=True) as client:
        result = await client.call_tool(
            "arxiv_search",
            {"query": "transformers", "year_from": 2026, "year_to": 2020},
        )
        assert result.is_error is True
        assert "year_to" in result.content[0].text


async def test_mcp_neo4j_tool_blocks_write_query_over_protocol() -> None:
    server = create_server()
    async with Client(server, raise_exceptions=True) as client:
        result = await client.call_tool(
            "neo4j_readonly_query",
            {"cypher": "MATCH (n) DETACH DELETE n RETURN count(n)"},
        )
        assert result.is_error is True
        assert "forbidden" in result.content[0].text.lower()