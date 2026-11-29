from __future__ import annotations

import argparse
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

import httpx
import structlog
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field, ValidationError

from mcp_research_tools.cache import get_cache
from mcp_research_tools.config import get_settings
from mcp_research_tools.http_client import get_http_client
from mcp_research_tools.schemas import (
    CitationLookupInput,
    CitationLookupResponse,
    CypherQueryInput,
    CypherQueryResponse,
    PaperSearchInput,
    PaperSearchResponse,
    WebSearchInput,
    WebSearchResponse,
)
from mcp_research_tools.tools import (
    CypherReadOnlyViolation,
    Neo4jConfigError,
    WebSearchConfigError,
    lookup_citations,
    run_readonly_cypher,
    search_arxiv,
    search_openalex,
    search_semantic_scholar,
    search_web,
)

# Stdout is reserved for JSON-RPC frames on stdio transport; always log to stderr.
structlog.configure(
    logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
)
logger = structlog.get_logger(__name__)

EXTERNAL_READONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=True,
)

GRAPH_READONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


@asynccontextmanager
async def _lifespan(_server: MCPServer) -> AsyncIterator[None]:
    logger.info("synapse_mcp_server_starting")
    try:
        yield
    finally:
        await get_http_client().close()
        await get_cache().close()
        logger.info("synapse_mcp_server_stopped")


def create_server() -> MCPServer:
    settings = get_settings()
    server = MCPServer(
        name=settings.mcp_server_name,
        instructions=(
            "Standalone Synapse 2.0 research tool server providing Redis-cached "
            "academic search (ArXiv, Semantic Scholar, OpenAlex), web search, "
            "and read-only Neo4j knowledge graph queries."
        ),
        lifespan=_lifespan,
    )

    @server.tool(
        name="arxiv_search",
        title="Search ArXiv Papers",
        annotations=EXTERNAL_READONLY_ANNOTATIONS,
    )
    async def arxiv_search_tool(
        query: Annotated[str, Field(description="Academic search query for ArXiv")],
        max_results: Annotated[int, Field(default=10, ge=1, le=50)] = 10,
        year_from: Annotated[int | None, Field(default=None, ge=1900, le=2100)] = None,
        year_to: Annotated[int | None, Field(default=None, ge=1900, le=2100)] = None,
    ) -> PaperSearchResponse:
        """Search ArXiv preprints and return normalized, Redis-cached paper records."""
        try:
            payload = PaperSearchInput(
                query=query,
                max_results=max_results,
                year_from=year_from,
                year_to=year_to,
            )
            return await search_arxiv(payload)
        except ValidationError as exc:
            raise ToolError(f"Invalid ArXiv search parameters: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ToolError(f"ArXiv API request failed: {exc}") from exc

    @server.tool(
        name="semantic_scholar_search",
        title="Search Semantic Scholar Papers",
        annotations=EXTERNAL_READONLY_ANNOTATIONS,
    )
    async def semantic_scholar_search_tool(
        query: Annotated[str, Field(description="Search query for Semantic Scholar")],
        max_results: Annotated[int, Field(default=10, ge=1, le=50)] = 10,
        year_from: Annotated[int | None, Field(default=None, ge=1900, le=2100)] = None,
        year_to: Annotated[int | None, Field(default=None, ge=1900, le=2100)] = None,
    ) -> PaperSearchResponse:
        """Search Semantic Scholar for peer-reviewed papers with citation counts and DOIs."""
        try:
            payload = PaperSearchInput(
                query=query,
                max_results=max_results,
                year_from=year_from,
                year_to=year_to,
            )
            return await search_semantic_scholar(payload)
        except ValidationError as exc:
            raise ToolError(f"Invalid Semantic Scholar parameters: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ToolError(f"Semantic Scholar API request failed: {exc}") from exc

    @server.tool(
        name="semantic_scholar_citations",
        title="Lookup Paper Citations or References",
        annotations=EXTERNAL_READONLY_ANNOTATIONS,
    )
    async def semantic_scholar_citations_tool(
        paper_id: Annotated[
            str,
            Field(description="Semantic Scholar paper ID, DOI, or ARXIV:<id>"),
        ],
        direction: Annotated[
            Literal["citations", "references"],
            Field(default="citations"),
        ] = "citations",
        max_results: Annotated[int, Field(default=20, ge=1, le=100)] = 20,
    ) -> CitationLookupResponse:
        """Fetch papers citing or referenced by a target paper via Semantic Scholar."""
        try:
            payload = CitationLookupInput(
                paper_id=paper_id,
                direction=direction,
                max_results=max_results,
            )
            return await lookup_citations(payload)
        except ValidationError as exc:
            raise ToolError(f"Invalid citation lookup parameters: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ToolError(f"Semantic Scholar citation request failed: {exc}") from exc

    @server.tool(
        name="openalex_search",
        title="Search OpenAlex Works",
        annotations=EXTERNAL_READONLY_ANNOTATIONS,
    )
    async def openalex_search_tool(
        query: Annotated[str, Field(description="Academic search query for OpenAlex")],
        max_results: Annotated[int, Field(default=10, ge=1, le=50)] = 10,
        year_from: Annotated[int | None, Field(default=None, ge=1900, le=2100)] = None,
        year_to: Annotated[int | None, Field(default=None, ge=1900, le=2100)] = None,
    ) -> PaperSearchResponse:
        """Search OpenAlex scholarly works with reconstructed abstracts and open-access links."""
        try:
            payload = PaperSearchInput(
                query=query,
                max_results=max_results,
                year_from=year_from,
                year_to=year_to,
            )
            return await search_openalex(payload)
        except ValidationError as exc:
            raise ToolError(f"Invalid OpenAlex search parameters: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ToolError(f"OpenAlex API request failed: {exc}") from exc

    @server.tool(
        name="web_search",
        title="Search the Web",
        annotations=EXTERNAL_READONLY_ANNOTATIONS,
    )
    async def web_search_tool(
        query: Annotated[str, Field(description="Web search query")],
        max_results: Annotated[int, Field(default=8, ge=1, le=20)] = 8,
        provider: Annotated[
            Literal["auto", "serper", "tavily"],
            Field(default="auto"),
        ] = "auto",
    ) -> WebSearchResponse:
        """Run a Redis-cached web search via Serper or Tavily."""
        try:
            payload = WebSearchInput(
                query=query,
                max_results=max_results,
                provider=provider,
            )
            return await search_web(payload)
        except (ValidationError, WebSearchConfigError) as exc:
            raise ToolError(str(exc)) from exc
        except httpx.HTTPError as exc:
            raise ToolError(f"Web search API request failed: {exc}") from exc

    @server.tool(
        name="neo4j_readonly_query",
        title="Run Read-Only Neo4j Cypher Query",
        annotations=GRAPH_READONLY_ANNOTATIONS,
    )
    async def neo4j_readonly_query_tool(
        cypher: Annotated[str, Field(description="Strictly read-only Cypher query ending with RETURN")],
        parameters: Annotated[dict[str, Any] | None, Field(default=None)] = None,
        max_rows: Annotated[int, Field(default=50, ge=1, le=500)] = 50,
    ) -> CypherQueryResponse:
        """Execute a validated read-only Cypher query against the Synapse knowledge graph."""
        try:
            payload = CypherQueryInput(
                cypher=cypher,
                parameters=parameters or {},
                max_rows=max_rows,
            )
            return await run_readonly_cypher(payload)
        except (ValidationError, CypherReadOnlyViolation, Neo4jConfigError) as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Neo4j query execution failed: {exc}") from exc

    return server


mcp = create_server()


def main() -> None:
    parser = argparse.ArgumentParser(description="Synapse 2.0 MCP Research Tool Server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="Transport protocol (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for streamable-http")
    parser.add_argument("--port", type=int, default=8001, help="Bind port for streamable-http")
    args = parser.parse_args()

    if args.transport == "streamable-http":
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()