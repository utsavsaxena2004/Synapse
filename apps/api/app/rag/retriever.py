from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocumentChunk, Source
from app.rag.embeddings import EmbeddingProvider, get_embedding_service
from app.rag.schemas import HybridSearchQuery, HybridSearchResponse, RetrievedChunk


@dataclass(slots=True)
class RankedCandidate:
    chunk_id: uuid.UUID
    source_id: uuid.UUID
    external_id: str
    source_title: str
    source_url: str
    published_year: int | None
    section_title: str
    page_number: int | None
    content: str
    score: float


def reciprocal_rank_fusion(
    vector_candidates: list[RankedCandidate],
    lexical_candidates: list[RankedCandidate],
    *,
    rrf_k: int = 60,
    top_k: int = 8,
) -> list[RetrievedChunk]:
    """Fuse dense vector and lexical candidate lists via Reciprocal Rank Fusion."""
    merged: dict[uuid.UUID, dict[str, object]] = {}

    for rank, cand in enumerate(vector_candidates, start=1):
        merged[cand.chunk_id] = {
            "candidate": cand,
            "rrf_score": 1.0 / (rrf_k + rank),
            "vector_rank": rank,
            "lexical_rank": None,
            "vector_similarity": round(cand.score, 6),
            "lexical_score": None,
        }

    for rank, cand in enumerate(lexical_candidates, start=1):
        rrf_add = 1.0 / (rrf_k + rank)
        existing = merged.get(cand.chunk_id)
        if existing is None:
            merged[cand.chunk_id] = {
                "candidate": cand,
                "rrf_score": rrf_add,
                "vector_rank": None,
                "lexical_rank": rank,
                "vector_similarity": None,
                "lexical_score": round(cand.score, 6),
            }
        else:
            existing["rrf_score"] = float(existing["rrf_score"]) + rrf_add  # type: ignore[arg-type]
            existing["lexical_rank"] = rank
            existing["lexical_score"] = round(cand.score, 6)

    ordered = sorted(
        merged.values(),
        key=lambda item: (
            -float(item["rrf_score"]),  # type: ignore[arg-type]
            -(float(item["vector_similarity"]) if item["vector_similarity"] is not None else -1.0),  # type: ignore[arg-type]
            -(float(item["lexical_score"]) if item["lexical_score"] is not None else -1.0),  # type: ignore[arg-type]
        ),
    )

    results: list[RetrievedChunk] = []
    for item in ordered[:top_k]:
        cand = item["candidate"]
        assert isinstance(cand, RankedCandidate)
        results.append(
            RetrievedChunk(
                chunk_id=cand.chunk_id,
                source_id=cand.source_id,
                external_id=cand.external_id,
                source_title=cand.source_title,
                source_url=cand.source_url,
                published_year=cand.published_year,
                section_title=cand.section_title,
                page_number=cand.page_number,
                content=cand.content,
                rrf_score=round(float(item["rrf_score"]), 6),  # type: ignore[arg-type]
                vector_rank=item["vector_rank"],  # type: ignore[arg-type]
                lexical_rank=item["lexical_rank"],  # type: ignore[arg-type]
                vector_similarity=item["vector_similarity"],  # type: ignore[arg-type]
                lexical_score=item["lexical_score"],  # type: ignore[arg-type]
            )
        )
    return results


class HybridRetriever:
    """Executes pgvector cosine + PostgreSQL GIN full-text search with RRF fusion."""

    def __init__(self, *, embedder: EmbeddingProvider | None = None) -> None:
        self._embedder = embedder

    def _get_embedder(self) -> EmbeddingProvider:
        if self._embedder is None:
            self._embedder = get_embedding_service()
        return self._embedder

    async def _vector_search(
        self,
        session: AsyncSession,
        params: HybridSearchQuery,
        query_vector: list[float],
    ) -> list[RankedCandidate]:
        distance = DocumentChunk.embedding.cosine_distance(query_vector)
        similarity = (1.0 - distance).label("similarity")

        stmt = (
            select(
                DocumentChunk.id,
                DocumentChunk.source_id,
                Source.external_id,
                Source.title,
                Source.url,
                Source.published_year,
                DocumentChunk.section_title,
                DocumentChunk.page_number,
                DocumentChunk.content,
                similarity,
            )
            .join(Source, DocumentChunk.source_id == Source.id)
            .where(
                DocumentChunk.job_id == params.job_id,
                DocumentChunk.embedding.is_not(None),
            )
        )
        if params.approved_only:
            stmt = stmt.where(Source.approved_by_user.is_(True))

        stmt = stmt.order_by(distance.asc()).limit(params.vector_candidates)
        rows = (await session.execute(stmt)).all()

        return [
            RankedCandidate(
                chunk_id=row.id,
                source_id=row.source_id,
                external_id=row.external_id,
                source_title=row.title,
                source_url=row.url,
                published_year=row.published_year,
                section_title=row.section_title,
                page_number=row.page_number,
                content=row.content,
                score=float(row.similarity),
            )
            for row in rows
        ]

    async def _lexical_search(
        self,
        session: AsyncSession,
        params: HybridSearchQuery,
    ) -> list[RankedCandidate]:
        tsquery = func.websearch_to_tsquery("english", params.query)
        lex_rank = func.ts_rank_cd(DocumentChunk.tsv, tsquery).label("lex_score")

        stmt = (
            select(
                DocumentChunk.id,
                DocumentChunk.source_id,
                Source.external_id,
                Source.title,
                Source.url,
                Source.published_year,
                DocumentChunk.section_title,
                DocumentChunk.page_number,
                DocumentChunk.content,
                lex_rank,
            )
            .join(Source, DocumentChunk.source_id == Source.id)
            .where(
                DocumentChunk.job_id == params.job_id,
                DocumentChunk.tsv.op("@@")(tsquery),
            )
        )
        if params.approved_only:
            stmt = stmt.where(Source.approved_by_user.is_(True))

        stmt = stmt.order_by(lex_rank.desc()).limit(params.lexical_candidates)
        rows = (await session.execute(stmt)).all()

        return [
            RankedCandidate(
                chunk_id=row.id,
                source_id=row.source_id,
                external_id=row.external_id,
                source_title=row.title,
                source_url=row.url,
                published_year=row.published_year,
                section_title=row.section_title,
                page_number=row.page_number,
                content=row.content,
                score=float(row.lex_score),
            )
            for row in rows
        ]

    async def search(
        self,
        session: AsyncSession,
        params: HybridSearchQuery,
    ) -> HybridSearchResponse:
        started = time.perf_counter()
        query_vector = await self._get_embedder().embed_query(params.query)

        # Run sequentially on the shared AsyncSession (asyncpg forbids concurrent queries on one connection)
        vector_hits = await self._vector_search(session, params, query_vector)
        lexical_hits = await self._lexical_search(session, params)

        fused = reciprocal_rank_fusion(
            vector_hits,
            lexical_hits,
            rrf_k=params.rrf_k,
            top_k=params.top_k,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return HybridSearchResponse(
            job_id=params.job_id,
            query=params.query,
            total_returned=len(fused),
            latency_ms=elapsed_ms,
            chunks=fused,
        )