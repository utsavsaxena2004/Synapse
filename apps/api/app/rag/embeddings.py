from __future__ import annotations

import hashlib
import math
import re
from typing import Literal, Protocol

import structlog
from google import genai
from google.genai import types
from tenacity import AsyncRetrying, stop_after_attempt, wait_exponential, wait_random

from app.config import Settings, get_settings

logger = structlog.get_logger(__name__)

EmbeddingTaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def l2_normalize(vector: list[float]) -> list[float]:
    """Normalize a vector to unit L2 length for consistent pgvector cosine similarity."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


class EmbeddingProvider(Protocol):
    @property
    def dimension(self) -> int: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class GeminiEmbeddingService:
    """Async batched embedding service backed by the Google GenAI SDK."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        batch_size: int = 32,
        max_retries: int = 3,
        client: genai.Client | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._client = client

    @property
    def dimension(self) -> int:
        return self._settings.embedding_dim

    def _get_client(self) -> genai.Client:
        if self._client is None:
            if not self._settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is required for GeminiEmbeddingService")
            self._client = genai.Client(api_key=self._settings.gemini_api_key)
        return self._client

    async def _embed_batch(
        self,
        texts: list[str],
        task_type: EmbeddingTaskType,
    ) -> list[list[float]]:
        client = self._get_client()
        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self._settings.embedding_dim,
        )
        # Wrap each text in its own Content object so gemini-embedding-2 returns
        # one vector per chunk instead of aggregating a flat list[str] into 1 vector.
        contents = [
            types.Content(parts=[types.Part.from_text(text=text)]) for text in texts
        ]

        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self._max_retries + 1),
            wait=wait_exponential(multiplier=0.5, max=8.0) + wait_random(0, 0.5),
            reraise=True,
        ):
            with attempt:
                response = await client.aio.models.embed_content(
                    model=self._settings.embedding_model,
                    contents=contents,
                    config=config,
                )
                embeddings = response.embeddings or []
                if len(embeddings) != len(texts):
                    raise RuntimeError(
                        f"Embedding count mismatch: expected {len(texts)}, got {len(embeddings)}"
                    )
                vectors: list[list[float]] = []
                for emb in embeddings:
                    vals = list(emb.values or [])
                    if len(vals) != self._settings.embedding_dim:
                        raise RuntimeError(
                            f"Embedding dim mismatch: expected {self._settings.embedding_dim}, "
                            f"got {len(vals)}"
                        )
                    vectors.append(l2_normalize(vals))
                return vectors

        raise RuntimeError("Unreachable embedding retry exit")  # pragma: no cover

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            results.extend(await self._embed_batch(batch, "RETRIEVAL_DOCUMENT"))
        return results

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._embed_batch([text], "RETRIEVAL_QUERY")
        return vectors[0]


class HashEmbeddingService:
    """Deterministic local 768-dim bag-of-tokens embedder for fast offline tests."""

    def __init__(self, dimension: int = 768) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        return l2_normalize(vec)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


_embedding_service: EmbeddingProvider | None = None


def get_embedding_service() -> EmbeddingProvider:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = GeminiEmbeddingService()
    return _embedding_service