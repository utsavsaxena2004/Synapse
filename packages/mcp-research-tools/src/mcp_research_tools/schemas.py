from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

AcademicSource = Literal["arxiv", "semantic_scholar", "openalex"]
SearchSource = Literal["arxiv", "semantic_scholar", "openalex", "web"]


class StrictInput(BaseModel):
    """Base model for tool inputs: fails fast on typos or unknown fields."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ---------------------------------------------------------------------------
# Academic Paper Search (ArXiv, Semantic Scholar, OpenAlex)
# ---------------------------------------------------------------------------


class PaperSearchInput(StrictInput):
    query: str = Field(..., min_length=2, max_length=500, description="Search query string")
    max_results: int = Field(default=10, ge=1, le=50, description="Maximum papers to return")
    year_from: int | None = Field(default=None, ge=1900, le=2100)
    year_to: int | None = Field(default=None, ge=1900, le=2100)

    @field_validator("year_to")
    @classmethod
    def validate_year_range(cls, value: int | None, info: Any) -> int | None:
        year_from = info.data.get("year_from")
        if value is not None and year_from is not None and value < year_from:
            raise ValueError("year_to must be greater than or equal to year_from")
        return value


class PaperRecord(BaseModel):
    """Normalized academic paper representation across all academic providers."""

    source: AcademicSource
    source_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str | None = None
    published_year: int | None = None
    published_date: str | None = None
    venue: str | None = None
    doi: str | None = None
    url: str | None = None
    pdf_url: str | None = None
    citation_count: int | None = Field(default=None, ge=0)
    fields_of_study: list[str] = Field(default_factory=list)


class PaperSearchResponse(BaseModel):
    source: AcademicSource
    query: str
    total_returned: int = Field(ge=0)
    cached: bool = False
    latency_ms: float = Field(ge=0.0)
    papers: list[PaperRecord] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Citation / Reference Graph Lookup
# ---------------------------------------------------------------------------


class CitationLookupInput(StrictInput):
    paper_id: str = Field(
        ...,
        min_length=2,
        max_length=200,
        description="DOI, ArXiv ID (e.g. ARXIV:2301.00001), or Semantic Scholar paper ID",
    )
    direction: Literal["citations", "references"] = "citations"
    max_results: int = Field(default=20, ge=1, le=100)


class CitationLookupResponse(BaseModel):
    source: AcademicSource = "semantic_scholar"
    paper_id: str
    direction: Literal["citations", "references"]
    total_returned: int = Field(ge=0)
    cached: bool = False
    latency_ms: float = Field(ge=0.0)
    related_papers: list[PaperRecord] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Web Search (Serper / Tavily)
# ---------------------------------------------------------------------------


class WebSearchInput(StrictInput):
    query: str = Field(..., min_length=2, max_length=500)
    max_results: int = Field(default=8, ge=1, le=20)
    provider: Literal["auto", "serper", "tavily"] = "auto"


class WebResult(BaseModel):
    title: str
    url: str
    snippet: str = ""
    position: int = Field(ge=1)
    published_date: str | None = None


class WebSearchResponse(BaseModel):
    source: Literal["web"] = "web"
    provider_used: Literal["serper", "tavily"]
    query: str
    total_returned: int = Field(ge=0)
    cached: bool = False
    latency_ms: float = Field(ge=0.0)
    results: list[WebResult] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Neo4j Read-Only Cypher Query
# ---------------------------------------------------------------------------


class CypherQueryInput(StrictInput):
    cypher: str = Field(..., min_length=6, max_length=4000, description="Read-only Cypher query")
    parameters: dict[str, Any] = Field(default_factory=dict)
    max_rows: int = Field(default=50, ge=1, le=500)


class CypherQueryResponse(BaseModel):
    row_count: int = Field(ge=0)
    truncated: bool = False
    latency_ms: float = Field(ge=0.0)
    rows: list[dict[str, Any]] = Field(default_factory=list)