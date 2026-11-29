from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ParsedChunk(BaseModel):
    """Structure-aware text chunk ready for embedding and DB storage."""

    model_config = ConfigDict(str_strip_whitespace=True)

    section_title: str = Field(default="", max_length=255)
    page_number: int | None = Field(default=None, ge=1)
    content: str = Field(..., min_length=1)
    chunk_index: int = Field(default=0, ge=0)

    @field_validator("section_title", mode="before")
    @classmethod
    def clamp_section_title(cls, value: str | None) -> str:
        if not value:
            return ""
        cleaned = " ".join(str(value).split())
        return cleaned[:255]


class IngestionResult(BaseModel):
    """Summary of ingesting a single paper/source into DocumentChunk rows."""

    source_id: uuid.UUID
    job_id: uuid.UUID
    mode: Literal["pdf_docling", "abstract_fallback"]
    chunks_stored: int = Field(ge=0)
    parsed_full_text: bool
    latency_ms: float = Field(ge=0.0)


class HybridSearchQuery(BaseModel):
    """Parameters for hybrid vector + lexical retrieval with RRF fusion."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    job_id: uuid.UUID
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=8, ge=1, le=50)
    vector_candidates: int = Field(default=30, ge=1, le=100)
    lexical_candidates: int = Field(default=30, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=200)
    approved_only: bool = True


class RetrievedChunk(BaseModel):
    """Ranked chunk returned to agents with full citation provenance."""

    chunk_id: uuid.UUID
    source_id: uuid.UUID
    external_id: str
    source_title: str
    source_url: str
    published_year: int | None = None
    section_title: str = ""
    page_number: int | None = None
    content: str
    rrf_score: float = Field(ge=0.0)
    vector_rank: int | None = None
    lexical_rank: int | None = None
    vector_similarity: float | None = None
    lexical_score: float | None = None


class HybridSearchResponse(BaseModel):
    job_id: uuid.UUID
    query: str
    total_returned: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    chunks: list[RetrievedChunk] = Field(default_factory=list)