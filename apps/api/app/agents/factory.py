from __future__ import annotations

import asyncio
import os
from typing import Any, Protocol

import structlog
from pydantic_ai import Agent
from pydantic_ai.models import Model
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.agents.schemas import (
    CitationVerificationReport,
    CriticVerdict,
    ResearchPlan,
    SynthesisOutput,
    TheoristOutput,
)
from app.config import Settings, get_settings
from app.rag.schemas import RetrievedChunk

logger = structlog.get_logger(__name__)

ModelLike = str | Model
RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
AGENT_CALL_TIMEOUT_SECONDS = 60.0


def _is_retryable_llm_error(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code in RETRYABLE_HTTP_STATUSES:
        return True
    msg = str(exc).upper()
    return any(
        code in msg
        for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED")
    )


async def _run_with_retry(agent: Agent[Any, Any], prompt: str) -> Any:
    """Execute a PydanticAI agent call with a per-attempt timeout and exponential backoff."""

    def _log_before_sleep(retry_state: RetryCallState) -> None:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        logger.warning(
            "llm_agent_retrying_transient_error",
            agent=agent.name,
            next_attempt=retry_state.attempt_number + 1,
            error=repr(exc)[:300] if exc else "unknown",
        )

    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2.0, min=2.0, max=20.0),
        retry=retry_if_exception(_is_retryable_llm_error),
        before_sleep=_log_before_sleep,
        reraise=True,
    ):
        with attempt:
            return await asyncio.wait_for(
                agent.run(prompt),
                timeout=AGENT_CALL_TIMEOUT_SECONDS,
            )
    raise RuntimeError("Unreachable retry loop exit")


def _sync_provider_env(settings: Settings) -> None:
    """Expose loaded .env provider keys to PydanticAI 2.x without duplicate Google env vars."""
    if settings.gemini_api_key:
        if not os.environ.get("GOOGLE_API_KEY") and not os.environ.get("GEMINI_API_KEY"):
            os.environ["GOOGLE_API_KEY"] = settings.gemini_api_key
    if settings.openai_api_key:
        os.environ.setdefault("OPENAI_API_KEY", settings.openai_api_key)
    if settings.anthropic_api_key:
        os.environ.setdefault("ANTHROPIC_API_KEY", settings.anthropic_api_key)


def resolve_model_identifier(model_name: str) -> str:
    """Convert bare model names from config.py into PydanticAI 2.x provider-qualified strings."""
    cleaned = model_name.strip()
    if cleaned.startswith("google-gla:"):
        return f"google:{cleaned.removeprefix('google-gla:')}"
    if ":" in cleaned:
        return cleaned
    lower = cleaned.lower()
    if lower.startswith("gemini"):
        return f"google:{cleaned}"
    if lower.startswith("claude"):
        return f"anthropic:{cleaned}"
    if lower.startswith(("gpt-", "o1", "o3", "o4")):
        return f"openai:{cleaned}"
    return f"google:{cleaned}"


def _extract_tokens(run_result: Any) -> int:
    try:
        usage = run_result.usage
        total = getattr(usage, "total_tokens", None)
        if isinstance(total, int):
            return total
        inp = getattr(usage, "input_tokens", None) or getattr(usage, "request_tokens", 0) or 0
        out = getattr(usage, "output_tokens", None) or getattr(usage, "response_tokens", 0) or 0
        return int(inp + out)
    except Exception:
        return 0


def format_chunks_for_prompt(
    chunks: list[RetrievedChunk],
    *,
    max_chars_per_chunk: int = 1200,
) -> str:
    """Format retrieved PostgreSQL chunks with exact IDs for citation-grounded prompting."""
    if not chunks:
        return "No evidence chunks retrieved."
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        page_str = f"p.{chunk.page_number}" if chunk.page_number else "p.N/A"
        snippet = chunk.content[:max_chars_per_chunk].strip()
        blocks.append(
            f"[{idx}] chunk_id={chunk.chunk_id} | external_id={chunk.external_id} | "
            f"title={chunk.source_title} ({chunk.published_year or 'n.d.'}) | "
            f"section={chunk.section_title or 'Body'} | {page_str}\n"
            f"CONTENT: {snippet}"
        )
    return "\n\n".join(blocks)


class ResearchAgentBundle(Protocol):
    """Interface implemented by PydanticAIAgentBundle and deterministic test doubles."""

    async def plan(
        self,
        *,
        topic: str,
        previous_feedback: str | None = None,
    ) -> tuple[ResearchPlan, int]: ...

    async def summarize(
        self,
        *,
        topic: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[SynthesisOutput, int]: ...

    async def theorize(
        self,
        *,
        topic: str,
        synthesis: SynthesisOutput,
        chunks: list[RetrievedChunk],
    ) -> tuple[TheoristOutput, int]: ...

    async def critique(
        self,
        *,
        topic: str,
        synthesis: SynthesisOutput,
        theorist: TheoristOutput,
        citation_report: CitationVerificationReport,
        threshold: float,
    ) -> tuple[CriticVerdict, int]: ...


class PydanticAIAgentBundle:
    """Tiered PydanticAI suite: fast_model for planning/synthesis, reasoning_model for critique."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        fast_model: ModelLike | None = None,
        reasoning_model: ModelLike | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        _sync_provider_env(self._settings)

        resolved_fast: ModelLike = fast_model or resolve_model_identifier(
            self._settings.fast_model
        )
        resolved_reasoning: ModelLike = reasoning_model or resolve_model_identifier(
            self._settings.reasoning_model
        )

        self.planner_agent: Agent[None, ResearchPlan] = Agent(
            model=resolved_fast,
            output_type=ResearchPlan,
            name="synapse_planner",
            instructions=(
                "You are Synapse's Research Planner. Break the user's research topic into "
                "3-5 crisp, non-overlapping academic search queries and 1-2 web queries. "
                "When given Critic feedback from a previous loop, target the exact evidence gaps."
            ),
        )

        self.summarizer_agent: Agent[None, SynthesisOutput] = Agent(
            model=resolved_fast,
            output_type=SynthesisOutput,
            name="synapse_summarizer",
            instructions=(
                "You are Synapse's Evidence Synthesizer. Produce findings strictly grounded in the "
                "provided evidence chunks. Every citation MUST copy the exact chunk_id and "
                "external_id verbatim from the prompt. Never fabricate IDs or uncited claims."
            ),
        )

        self.theorist_agent: Agent[None, TheoristOutput] = Agent(
            model=resolved_reasoning,
            output_type=TheoristOutput,
            name="synapse_theorist",
            instructions=(
                "You are Synapse's Scientific Theorist. Synthesize cross-paper patterns into "
                "concrete, falsifiable hypotheses with measurable predictions. Only list "
                "supporting_external_ids that appear verbatim in the retrieved evidence."
            ),
        )

        self.critic_agent: Agent[None, CriticVerdict] = Agent(
            model=resolved_reasoning,
            output_type=CriticVerdict,
            name="synapse_critic",
            instructions=(
                "You are Synapse's Adversarial Critic. Stress-test the synthesis and hypotheses "
                "for bias, weak evidence, missing counter-evidence, and citation flaws. "
                "Set passed=False whenever evidence_score is below the pass threshold or the "
                "deterministic citation audit failed, and provide targeted follow_up_queries."
            ),
        )

    async def plan(
        self,
        *,
        topic: str,
        previous_feedback: str | None = None,
    ) -> tuple[ResearchPlan, int]:
        prompt = f"Research Topic: {topic}"
        if previous_feedback:
            prompt += f"\n\nPrior Critic Feedback to address:\n{previous_feedback}"
        result = await _run_with_retry(self.planner_agent, prompt)
        return result.output, _extract_tokens(result)

    async def summarize(
        self,
        *,
        topic: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[SynthesisOutput, int]:
        evidence_block = format_chunks_for_prompt(chunks)
        prompt = (
            f"Research Topic: {topic}\n\n"
            f"Retrieved Evidence Chunks:\n{evidence_block}\n\n"
            "Synthesize key findings with verbatim chunk_id and external_id citations."
        )
        result = await _run_with_retry(self.summarizer_agent, prompt)
        return result.output, _extract_tokens(result)

    async def theorize(
        self,
        *,
        topic: str,
        synthesis: SynthesisOutput,
        chunks: list[RetrievedChunk],
    ) -> tuple[TheoristOutput, int]:
        valid_ids = sorted({c.external_id for c in chunks})
        prompt = (
            f"Research Topic: {topic}\n\n"
            f"Valid Source External IDs: {', '.join(valid_ids)}\n\n"
            f"Synthesis JSON:\n{synthesis.model_dump_json(indent=2)}\n\n"
            "Generate testable scientific hypotheses grounded in these findings."
        )
        result = await _run_with_retry(self.theorist_agent, prompt)
        return result.output, _extract_tokens(result)

    async def critique(
        self,
        *,
        topic: str,
        synthesis: SynthesisOutput,
        theorist: TheoristOutput,
        citation_report: CitationVerificationReport,
        threshold: float,
    ) -> tuple[CriticVerdict, int]:
        prompt = (
            f"Research Topic: {topic}\n"
            f"Pass Threshold: {threshold}/10.0\n\n"
            f"Deterministic Citation Verification:\n{citation_report.model_dump_json(indent=2)}\n\n"
            f"Synthesis:\n{synthesis.model_dump_json(indent=2)}\n\n"
            f"Hypotheses:\n{theorist.model_dump_json(indent=2)}\n\n"
            "Evaluate rigor, bias, coverage gaps, and citation accuracy."
        )
        result = await _run_with_retry(self.critic_agent, prompt)
        return result.output, _extract_tokens(result)