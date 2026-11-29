from __future__ import annotations

import time
import uuid

import structlog
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocumentChunk, Source
from app.rag.embeddings import EmbeddingProvider, get_embedding_service
from app.rag.ingestion import DoclingPDFIngestor, PDFIngestionError, chunk_structured_text
from app.rag.schemas import IngestionResult, ParsedChunk

logger = structlog.get_logger(__name__)


class ChunkStore:
    """Async PostgreSQL repository for embedding and storing DocumentChunk rows."""

    def __init__(
        self,
        *,
        embedder: EmbeddingProvider | None = None,
        pdf_ingestor: DoclingPDFIngestor | None = None,
    ) -> None:
        self._embedder = embedder
        self._pdf_ingestor = pdf_ingestor or DoclingPDFIngestor()

    def _get_embedder(self) -> EmbeddingProvider:
        if self._embedder is None:
            self._embedder = get_embedding_service()
        return self._embedder

    async def replace_source_chunks(
        self,
        session: AsyncSession,
        *,
        job_id: uuid.UUID,
        source_id: uuid.UUID,
        chunks: list[ParsedChunk],
    ) -> int:
        """Delete prior chunks for (job_id, source_id), embed new chunks, and bulk insert."""
        await session.execute(
            delete(DocumentChunk).where(
                DocumentChunk.job_id == job_id,
                DocumentChunk.source_id == source_id,
            )
        )

        if not chunks:
            await session.flush()
            return 0

        embedder = self._get_embedder()
        texts = [
            f"{chunk.section_title}\n{chunk.content}".strip() if chunk.section_title else chunk.content
            for chunk in chunks
        ]
        vectors = await embedder.embed_documents(texts)

        rows = [
            DocumentChunk(
                job_id=job_id,
                source_id=source_id,
                section_title=chunk.section_title,
                page_number=chunk.page_number,
                content=chunk.content,
                embedding=vector,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        session.add_all(rows)
        await session.flush()
        return len(rows)

    async def ingest_source(
        self,
        session: AsyncSession,
        source: Source,
        *,
        allow_pdf: bool = True,
    ) -> IngestionResult:
        """Ingest a Source via Docling PDF parsing with automatic abstract fallback."""
        started = time.perf_counter()
        chunks: list[ParsedChunk] = []
        mode: str = "abstract_fallback"
        parsed_full_text = False

        if allow_pdf and source.pdf_url:
            try:
                chunks = await self._pdf_ingestor.ingest_url(source.pdf_url)
                if chunks:
                    mode = "pdf_docling"
                    parsed_full_text = True
            except (PDFIngestionError, Exception) as exc:
                logger.warning(
                    "pdf_ingestion_failed_falling_back_to_abstract",
                    source_id=str(source.id),
                    pdf_url=source.pdf_url,
                    error=str(exc),
                )

        if not chunks:
            fallback_text = (source.abstract or "").strip() or source.title
            chunks = chunk_structured_text(fallback_text, default_section="Abstract")
            mode = "abstract_fallback"
            parsed_full_text = False

        stored = await self.replace_source_chunks(
            session,
            job_id=source.job_id,
            source_id=source.id,
            chunks=chunks,
        )
        source.parsed_full_text = parsed_full_text
        await session.flush()

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return IngestionResult(
            source_id=source.id,
            job_id=source.job_id,
            mode="pdf_docling" if mode == "pdf_docling" else "abstract_fallback",
            chunks_stored=stored,
            parsed_full_text=parsed_full_text,
            latency_ms=elapsed_ms,
        )

    async def ingest_job_sources(
        self,
        session: AsyncSession,
        job_id: uuid.UUID,
        *,
        approved_only: bool = True,
        allow_pdf: bool = True,
    ) -> list[IngestionResult]:
        """Ingest all sources belonging to a ResearchJob."""
        stmt = select(Source).where(Source.job_id == job_id)
        if approved_only:
            stmt = stmt.where(Source.approved_by_user.is_(True))

        sources = list((await session.execute(stmt)).scalars().all())
        results: list[IngestionResult] = []
        for source in sources:
            results.append(await self.ingest_source(session, source, allow_pdf=allow_pdf))
        return results