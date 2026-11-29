from __future__ import annotations

from typing import Any, TypedDict

from app.agents.schemas import (
    CandidateSource,
    CitationVerificationReport,
    CriticVerdict,
    FinalResearchReport,
    ResearchPlan,
    SynthesisOutput,
    TheoristOutput,
)
from app.rag.schemas import RetrievedChunk


class ResearchGraphState(TypedDict, total=False):
    """Typed state flowing through the cyclic Synapse 2.0 LangGraph workflow."""

    # Core run metadata
    job_id: str
    topic: str
    max_loops: int
    critic_pass_threshold: float
    max_papers_per_run: int
    allow_pdf_ingestion: bool

    # Iteration tracking
    loop_count: int
    total_tokens: int

    # Planner & MCP retrieval
    plan: ResearchPlan
    active_academic_queries: list[str]
    active_web_queries: list[str]
    candidate_sources: list[CandidateSource]
    approved_external_ids: list[str] | None  # Optional HITL override list

    # Hybrid RAG evidence
    retrieved_chunks: list[RetrievedChunk]

    # Multi-agent outputs
    synthesis: SynthesisOutput
    theorist: TheoristOutput
    citation_report: CitationVerificationReport
    critic_verdict: CriticVerdict
    final_report: FinalResearchReport

    # Structured AG-UI-ready event log emitted at each node boundary
    events: list[dict[str, Any]]