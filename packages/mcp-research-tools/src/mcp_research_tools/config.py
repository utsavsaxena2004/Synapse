from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolves to E:\Festival\synapse-v2\.env
ROOT_ENV_FILE = Path(__file__).resolve().parents[4] / ".env"


class MCPSettings(BaseSettings):
    """Typed configuration for the standalone MCP research tool server."""

    model_config = SettingsConfigDict(
        env_file=(str(ROOT_ENV_FILE), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Server metadata
    mcp_server_name: str = "synapse-research-tools"
    log_level: str = "INFO"

    # Redis caching
    redis_url: str = "redis://localhost:6379/0"
    redis_cache_prefix: str = "synapse:mcp:v1"
    ttl_arxiv_seconds: int = Field(default=60 * 60 * 24, ge=60)             # 24h
    ttl_semantic_scholar_seconds: int = Field(default=60 * 60 * 12, ge=60)  # 12h
    ttl_openalex_seconds: int = Field(default=60 * 60 * 24, ge=60)          # 24h
    ttl_web_search_seconds: int = Field(default=60 * 30, ge=60)             # 30m

    # Shared async HTTP client
    http_timeout_seconds: float = Field(default=20.0, gt=0)
    http_max_connections: int = Field(default=50, ge=1)
    http_max_retries: int = Field(default=3, ge=0, le=5)
    user_agent: str = "Synapse-Research-MCP/2.0"

    # External research APIs (optional keys enable higher rate limits / web search)
    semantic_scholar_api_key: str | None = None
    openalex_mailto: str | None = None
    serper_api_key: str | None = None
    tavily_api_key: str | None = None

    # Neo4j (read-only knowledge graph queries)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str | None = None
    neo4j_max_rows: int = Field(default=100, ge=1, le=500)


@lru_cache(maxsize=1)
def get_settings() -> MCPSettings:
    """Return cached settings instance."""
    return MCPSettings()