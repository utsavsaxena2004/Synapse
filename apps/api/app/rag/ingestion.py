from __future__ import annotations

import asyncio
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import httpx
import structlog

from app.rag.schemas import ParsedChunk

logger = structlog.get_logger(__name__)

MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB guardrail
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


class PDFIngestionError(RuntimeError):
    """Raised when downloading or parsing a scientific PDF fails."""


def chunk_structured_text(
    text: str,
    *,
    default_section: str = "Abstract",
    max_chars: int = 1400,
    overlap_chars: int = 180,
) -> list[ParsedChunk]:
    """Split Markdown or plain text into section-aware chunks with controlled overlap."""
    if not text or not text.strip():
        return []
    if overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be strictly less than max_chars")

    sections: list[tuple[str, list[str]]] = []
    current_title = default_section
    current_lines: list[str] = []

    for line in text.splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            if current_lines:
                sections.append((current_title, current_lines))
                current_lines = []
            current_title = match.group(2).strip()
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_title, current_lines))

    chunks: list[ParsedChunk] = []
    idx = 0

    for section_title, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buffer = ""

        for para in paragraphs:
            if len(para) > max_chars:
                if buffer:
                    chunks.append(
                        ParsedChunk(
                            section_title=section_title,
                            page_number=None,
                            content=buffer,
                            chunk_index=idx,
                        )
                    )
                    idx += 1
                    buffer = ""

                step = max_chars - overlap_chars
                for start in range(0, len(para), step):
                    window = para[start : start + max_chars].strip()
                    if window:
                        chunks.append(
                            ParsedChunk(
                                section_title=section_title,
                                page_number=None,
                                content=window,
                                chunk_index=idx,
                            )
                        )
                        idx += 1
                continue

            candidate = f"{buffer}\n\n{para}" if buffer else para
            if len(candidate) <= max_chars:
                buffer = candidate
            else:
                chunks.append(
                    ParsedChunk(
                        section_title=section_title,
                        page_number=None,
                        content=buffer,
                        chunk_index=idx,
                    )
                )
                idx += 1
                tail = buffer[-overlap_chars:].strip() if overlap_chars > 0 else ""
                buffer = f"{tail}\n\n{para}".strip() if tail else para

        if buffer:
            chunks.append(
                ParsedChunk(
                    section_title=section_title,
                    page_number=None,
                    content=buffer,
                    chunk_index=idx,
                )
            )
            idx += 1

    return chunks


def _extract_page_number(docling_chunk: Any) -> int | None:
    meta = getattr(docling_chunk, "meta", None)
    doc_items = getattr(meta, "doc_items", None) or []
    for item in doc_items:
        for prov in getattr(item, "prov", None) or []:
            page_no = getattr(prov, "page_no", None)
            if isinstance(page_no, int) and page_no >= 1:
                return page_no
    return None


def _extract_section_title(docling_chunk: Any) -> str:
    meta = getattr(docling_chunk, "meta", None)
    headings = getattr(meta, "headings", None) or []
    cleaned = [" ".join(str(h).split()) for h in headings if str(h).strip()]
    return " > ".join(cleaned)[:255] if cleaned else "Body"


def _parse_pdf_file_sync(
    pdf_path: Path,
    *,
    max_tokens: int = 512,
) -> list[ParsedChunk]:
    """Run Docling DocumentConverter + HybridChunker synchronously (called via to_thread)."""
    from docling.chunking import HybridChunker
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))
    dl_doc = result.document

    chunker = HybridChunker(max_tokens=max_tokens, merge_peers=True)
    raw_chunks = list(chunker.chunk(dl_doc=dl_doc))

    parsed: list[ParsedChunk] = []
    for idx, chunk in enumerate(raw_chunks):
        text = chunker.contextualize(chunk=chunk).strip()
        if not text:
            continue
        parsed.append(
            ParsedChunk(
                section_title=_extract_section_title(chunk),
                page_number=_extract_page_number(chunk),
                content=text,
                chunk_index=idx,
            )
        )

    if not parsed:
        markdown = dl_doc.export_to_markdown()
        parsed = chunk_structured_text(markdown, default_section="Full Text")

    return parsed


class DoclingPDFIngestor:
    """Downloads scientific PDFs safely and parses them with layout-aware Docling chunking."""

    def __init__(
        self,
        *,
        max_pdf_bytes: int = MAX_PDF_BYTES,
        download_timeout_seconds: float = 45.0,
        max_tokens: int = 512,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._max_pdf_bytes = max_pdf_bytes
        self._timeout = download_timeout_seconds
        self._max_tokens = max_tokens
        self._external_client = http_client

    async def download_pdf_bytes(self, pdf_url: str) -> bytes:
        owns_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout),
            follow_redirects=True,
            headers={"User-Agent": "Synapse-Research-Ingestor/2.0"},
        )
        try:
            async with client.stream("GET", pdf_url) as response:
                response.raise_for_status()
                chunks: list[bytes] = []
                total = 0
                async for part in response.aiter_bytes():
                    total += len(part)
                    if total > self._max_pdf_bytes:
                        raise PDFIngestionError(
                            f"PDF exceeds max allowed size of {self._max_pdf_bytes} bytes"
                        )
                    chunks.append(part)
                data = b"".join(chunks)
        except httpx.HTTPError as exc:
            raise PDFIngestionError(f"Failed to download PDF from {pdf_url}: {exc}") from exc
        finally:
            if owns_client:
                await client.aclose()

        if not data.lstrip()[:5].startswith(b"%PDF-"):
            raise PDFIngestionError(
                f"Downloaded payload from {pdf_url} is not a valid PDF (missing %PDF- header)"
            )
        return data

    async def parse_pdf_path(self, pdf_path: str | Path) -> list[ParsedChunk]:
        path = Path(pdf_path)
        if not path.is_file():
            raise PDFIngestionError(f"PDF file not found: {path}")
        return await asyncio.to_thread(_parse_pdf_file_sync, path, max_tokens=self._max_tokens)

    async def parse_pdf_bytes(self, pdf_bytes: bytes) -> list[ParsedChunk]:
        if not pdf_bytes.lstrip()[:5].startswith(b"%PDF-"):
            raise PDFIngestionError("Input bytes are not a valid PDF (missing %PDF- header)")

        fd, tmp_name = tempfile.mkstemp(suffix=".pdf", prefix="synapse_")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(pdf_bytes)
            return await self.parse_pdf_path(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    async def ingest_url(self, pdf_url: str) -> list[ParsedChunk]:
        logger.info("pdf_download_started", pdf_url=pdf_url)
        pdf_bytes = await self.download_pdf_bytes(pdf_url)
        chunks = await self.parse_pdf_bytes(pdf_bytes)
        logger.info("pdf_ingested_docling", pdf_url=pdf_url, chunk_count=len(chunks))
        return chunks