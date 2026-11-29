from __future__ import annotations

import math
from types import SimpleNamespace

import httpx
import pytest
import respx

from app.config import Settings
from app.rag.embeddings import GeminiEmbeddingService, HashEmbeddingService, l2_normalize
from app.rag.ingestion import DoclingPDFIngestor, PDFIngestionError, chunk_structured_text
from app.rag.schemas import ParsedChunk


def test_parsed_chunk_clamps_long_section_titles() -> None:
    chunk = ParsedChunk(section_title="X" * 400, content="Body text")
    assert len(chunk.section_title) == 255


def test_chunk_structured_text_preserves_headings_and_splits_long_sections() -> None:
    markdown = (
        "# Introduction\n\n"
        "GraphRAG pairs vector retrieval with knowledge graphs.\n\n"
        "## Methodology\n\n"
        + ("Experimental evidence shows hybrid ranking improves recall. " * 40)
    )
    chunks = chunk_structured_text(markdown, max_chars=400, overlap_chars=60)
    assert len(chunks) >= 3
    assert chunks[0].section_title == "Introduction"
    assert all(c.section_title == "Methodology" for c in chunks[1:])
    assert all(len(c.content) <= 400 for c in chunks)


@respx.mock
async def test_pdf_ingestor_rejects_non_pdf_payload() -> None:
    url = "https://arxiv.org/pdf/2401.00001.pdf"
    respx.get(url).mock(return_value=httpx.Response(200, text="<html>Not a PDF</html>"))

    ingestor = DoclingPDFIngestor()
    with pytest.raises(PDFIngestionError, match="missing %PDF- header"):
        await ingestor.download_pdf_bytes(url)


@respx.mock
async def test_pdf_ingestor_enforces_size_limit() -> None:
    url = "https://arxiv.org/pdf/huge.pdf"
    respx.get(url).mock(return_value=httpx.Response(200, content=b"%PDF-1.7\n" + b"A" * 2048))

    ingestor = DoclingPDFIngestor(max_pdf_bytes=512)
    with pytest.raises(PDFIngestionError, match="exceeds max allowed size"):
        await ingestor.download_pdf_bytes(url)


async def test_hash_embedding_service_produces_unit_768_vectors() -> None:
    embedder = HashEmbeddingService(dimension=768)
    vecs = await embedder.embed_documents(["pgvector cosine search", "pgvector hybrid search"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 768
    norm = math.sqrt(sum(v * v for v in vecs[0]))
    assert math.isclose(norm, 1.0, rel_tol=1e-5)

    # Related texts should have higher dot-product similarity than unrelated text
    query_vec = await embedder.embed_query("pgvector search")
    unrelated_vec = await embedder.embed_query("medieval poetry manuscripts")
    sim_related = sum(a * b for a, b in zip(query_vec, vecs[0], strict=True))
    sim_unrelated = sum(a * b for a, b in zip(query_vec, unrelated_vec, strict=True))
    assert sim_related > sim_unrelated


async def test_gemini_embedding_service_batches_and_normalizes() -> None:
    calls: list[tuple[list[str], str]] = []

    class FakeModels:
        async def embed_content(self, *, model: str, contents: list[str], config: object) -> object:
            calls.append((list(contents), getattr(config, "task_type", "")))
            dim = getattr(config, "output_dimensionality", 768)
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[3.0, 4.0] + [0.0] * (dim - 2)) for _ in contents]
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=FakeModels()))
    settings = Settings(app_env="test", gemini_api_key="test-key", embedding_dim=768)
    service = GeminiEmbeddingService(settings=settings, batch_size=2, client=fake_client)  # type: ignore[arg-type]

    vectors = await service.embed_documents(["a", "b", "c"])
    assert len(calls) == 2  # 3 docs with batch_size=2 -> 2 batches
    assert calls[0][1] == "RETRIEVAL_DOCUMENT"
    assert len(vectors) == 3
    assert math.isclose(vectors[0][0], 0.6, rel_tol=1e-5)
    assert math.isclose(vectors[0][1], 0.8, rel_tol=1e-5)

    q_vec = await service.embed_query("test query")
    assert calls[-1][1] == "RETRIEVAL_QUERY"
    assert len(q_vec) == 768
    assert math.isclose(math.sqrt(sum(v * v for v in l2_normalize(q_vec))), 1.0, rel_tol=1e-5)