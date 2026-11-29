from __future__ import annotations

import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings
from app.db.models import JobStatus, ResearchJob, Source, SourceType
from app.rag.embeddings import HashEmbeddingService
from app.rag.retriever import HybridRetriever, RankedCandidate, reciprocal_rank_fusion
from app.rag.schemas import HybridSearchQuery, ParsedChunk
from app.rag.store import ChunkStore


def _cand(chunk_id: uuid.UUID, title: str, score: float) -> RankedCandidate:
    return RankedCandidate(
        chunk_id=chunk_id,
        source_id=uuid.uuid4(),
        external_id="2601.00001",
        source_title=title,
        source_url="https://arxiv.org/abs/2601.00001",
        published_year=2026,
        section_title="Results",
        page_number=4,
        content=f"Content for {title}",
        score=score,
    )


def test_rrf_boosts_chunks_present_in_both_vector_and_lexical_rankings() -> None:
    shared_id = uuid.uuid4()
    vec_only_id = uuid.uuid4()
    lex_only_id = uuid.uuid4()

    vector_hits = [
        _cand(vec_only_id, "Vector Top 1", 0.92),
        _cand(shared_id, "Shared Consensus Paper", 0.88),
    ]
    lexical_hits = [
        _cand(lex_only_id, "Lexical Top 1", 0.95),
        _cand(shared_id, "Shared Consensus Paper", 0.80),
    ]

    fused = reciprocal_rank_fusion(vector_hits, lexical_hits, rrf_k=60, top_k=3)
    assert len(fused) == 3
    assert fused[0].chunk_id == shared_id
    assert fused[0].vector_rank == 2
    assert fused[0].lexical_rank == 2
    assert fused[0].rrf_score > fused[1].rrf_score


def test_rrf_respects_top_k_limit() -> None:
    hits = [_cand(uuid.uuid4(), f"Paper {i}", 0.9 - i * 0.05) for i in range(6)]
    fused = reciprocal_rank_fusion(hits, [], top_k=2)
    assert len(fused) == 2


async def test_live_postgres_hybrid_rag_end_to_end() -> None:
    settings = get_settings()
    engine = create_async_engine(settings.database_url, echo=False)
    session_factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)

    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception as exc:
        await engine.dispose()
        pytest.skip(f"Local Docker Postgres unavailable: {exc}")

    job_id = uuid.uuid4()
    embedder = HashEmbeddingService(dimension=768)
    store = ChunkStore(embedder=embedder)
    retriever = HybridRetriever(embedder=embedder)

    try:
        async with session_factory() as session:
            job = ResearchJob(
                id=job_id,
                topic="Hybrid RAG with pgvector and reciprocal rank fusion",
                status=JobStatus.RUNNING,
            )
            approved_source = Source(
                job_id=job_id,
                external_id="arxiv:2601.11111",
                source_type=SourceType.ARXIV,
                title="Hybrid Retrieval with pgvector and Reciprocal Rank Fusion",
                authors=["Ada Lovelace"],
                published_year=2026,
                url="https://arxiv.org/abs/2601.11111",
                abstract="Combining pgvector HNSW dense search with PostgreSQL GIN lexical search.",
                approved_by_user=True,
            )
            rejected_source = Source(
                job_id=job_id,
                external_id="arxiv:2601.22222",
                source_type=SourceType.ARXIV,
                title="Unapproved pgvector Reciprocal Rank Fusion Draft",
                authors=["Unverified Author"],
                published_year=2026,
                url="https://arxiv.org/abs/2601.22222",
                abstract="pgvector reciprocal rank fusion exact keywords but unapproved by user.",
                approved_by_user=False,
            )
            session.add_all([job, approved_source, rejected_source])
            await session.flush()

            await store.replace_source_chunks(
                session,
                job_id=job_id,
                source_id=approved_source.id,
                chunks=[
                    ParsedChunk(
                        section_title="Architecture",
                        page_number=3,
                        content=(
                            "Synapse merges pgvector HNSW cosine similarity with PostgreSQL "
                            "GIN full-text ranking via reciprocal rank fusion."
                        ),
                        chunk_index=0,
                    ),
                    ParsedChunk(
                        section_title="Related Work",
                        page_number=7,
                        content="Earlier pipelines relied solely on single-pass BM25 scoring.",
                        chunk_index=1,
                    ),
                ],
            )
            await store.ingest_source(session, rejected_source, allow_pdf=False)
            await session.commit()

        async with session_factory() as session:
            approved_res = await retriever.search(
                session,
                HybridSearchQuery(
                    job_id=job_id,
                    query="pgvector reciprocal rank fusion",
                    top_k=5,
                    approved_only=True,
                ),
            )
            assert approved_res.total_returned >= 1
            top_chunk = approved_res.chunks[0]
            assert top_chunk.external_id == "arxiv:2601.11111"
            assert top_chunk.section_title == "Architecture"
            assert top_chunk.page_number == 3
            assert top_chunk.vector_rank is not None
            assert top_chunk.lexical_rank is not None
            assert all(c.external_id != "arxiv:2601.22222" for c in approved_res.chunks)

            all_res = await retriever.search(
                session,
                HybridSearchQuery(
                    job_id=job_id,
                    query="pgvector reciprocal rank fusion",
                    top_k=5,
                    approved_only=False,
                ),
            )
            assert any(c.external_id == "arxiv:2601.22222" for c in all_res.chunks)
    finally:
        async with session_factory() as session:
            existing_job = await session.get(ResearchJob, job_id)
            if existing_job is not None:
                await session.delete(existing_job)
                await session.commit()
        await engine.dispose()