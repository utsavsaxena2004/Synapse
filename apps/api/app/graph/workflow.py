from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

import structlog
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.factory import PydanticAIAgentBundle, ResearchAgentBundle
from app.agents.schemas import (
    CandidateSource,
    FinalResearchReport,
)
from app.agents.verification import verify_citations
from app.config import Settings, get_settings
from app.db.models import JobStatus, ResearchJob, Source, SourceType
from app.graph.state import ResearchGraphState
from app.rag.retriever import HybridRetriever
from app.rag.schemas import HybridSearchQuery, RetrievedChunk
from app.rag.store import ChunkStore
from app.services.mcp_client import MCPResearchClient, deduplicate_and_rank_sources

logger = structlog.get_logger(__name__)

EventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]
FallbackRetrieverFn = Callable[
    [str, list[CandidateSource], list[str]],
    Awaitable[list[RetrievedChunk]],
]


@dataclass
class ResearchWorkflowDeps:
    """Injected services so the same LangGraph runs in production (Postgres+MCP) and unit tests."""

    agents: ResearchAgentBundle
    mcp_client: MCPResearchClient
    settings: Settings
    session_factory: async_sessionmaker[AsyncSession] | None = None
    chunk_store: ChunkStore | None = None
    retriever: HybridRetriever | None = None
    fallback_retriever: FallbackRetrieverFn | None = None
    event_callback: EventCallback | None = None


def _merge_sources(
    existing: list[CandidateSource],
    incoming: list[CandidateSource],
    *,
    max_sources: int,
) -> list[CandidateSource]:
    return deduplicate_and_rank_sources([*existing, *incoming], max_sources=max_sources)


def _merge_chunks(
    existing: list[RetrievedChunk],
    incoming: list[RetrievedChunk],
    *,
    max_chunks: int = 16,
) -> list[RetrievedChunk]:
    by_id: dict[uuid.UUID, RetrievedChunk] = {c.chunk_id: c for c in existing}
    for chunk in incoming:
        prev = by_id.get(chunk.chunk_id)
        if prev is None or chunk.rrf_score > prev.rrf_score:
            by_id[chunk.chunk_id] = chunk
    ranked = sorted(by_id.values(), key=lambda c: -c.rrf_score)
    return ranked[:max_chunks]


def _sources_to_fallback_chunks(sources: list[CandidateSource]) -> list[RetrievedChunk]:
    """Deterministic fallback when no DB session or custom retriever is attached."""
    chunks: list[RetrievedChunk] = []
    for idx, src in enumerate(sources, start=1):
        content = (src.abstract or src.title).strip()
        chunks.append(
            RetrievedChunk(
                chunk_id=uuid.uuid5(uuid.NAMESPACE_URL, f"{src.external_id}:0"),
                source_id=uuid.uuid5(uuid.NAMESPACE_URL, src.external_id),
                external_id=src.external_id,
                source_title=src.title,
                source_url=src.url,
                published_year=src.published_year,
                section_title="Abstract",
                page_number=1,
                content=content,
                rrf_score=round(1.0 / (60 + idx), 6),
                vector_rank=idx,
                lexical_rank=idx,
            )
        )
    return chunks


def build_research_workflow(
    deps: ResearchWorkflowDeps,
    *,
    checkpointer: Any | None = None,
    enable_hitl_review: bool = False,
) -> Any:
    """Compile the cyclic, self-correcting Synapse 2.0 LangGraph workflow."""

    async def _emit(
        state: ResearchGraphState,
        event_type: str,
        payload: dict[str, Any],
    ) -> list[dict[str, Any]]:
        events = list(state.get("events") or [])
        event = {
            "event_type": event_type,
            "loop": state.get("loop_count", 0),
            "payload": payload,
        }
        events.append(event)
        if deps.event_callback is not None:
            await deps.event_callback(event_type, event)
        return events

    async def plan_research(state: ResearchGraphState) -> dict[str, Any]:
        topic = state["topic"]
        plan, tokens = await deps.agents.plan(topic=topic)
        events = await _emit(
            state,
            "plan_created",
            {
                "academic_queries": plan.academic_queries,
                "web_queries": plan.web_queries,
                "year_from": plan.year_from,
            },
        )
        return {
            "plan": plan,
            "active_academic_queries": list(plan.academic_queries),
            "active_web_queries": list(plan.web_queries),
            "loop_count": state.get("loop_count", 0),
            "total_tokens": state.get("total_tokens", 0) + tokens,
            "events": events,
        }

    async def fetch_sources(state: ResearchGraphState) -> dict[str, Any]:
        plan = state.get("plan")
        academic_queries = list(state.get("active_academic_queries") or [])
        web_queries = list(state.get("active_web_queries") or [])
        max_papers = state.get("max_papers_per_run", deps.settings.max_papers_per_run)

        incoming = await deps.mcp_client.fan_out_search(
            academic_queries=academic_queries,
            web_queries=web_queries,
            year_from=plan.year_from if plan else None,
            max_total_sources=max_papers,
        )
        merged = _merge_sources(
            list(state.get("candidate_sources") or []),
            incoming,
            max_sources=max_papers,
        )

        # Persist newly discovered sources when DB session factory is wired
        if deps.session_factory is not None and state.get("job_id"):
            job_uuid = uuid.UUID(state["job_id"])
            async with deps.session_factory() as session:
                existing_ids = set(
                    (
                        await session.execute(
                            select(Source.external_id).where(Source.job_id == job_uuid)
                        )
                    )
                    .scalars()
                    .all()
                )
                for src in merged:
                    if src.external_id in existing_ids:
                        continue
                    session.add(
                        Source(
                            job_id=job_uuid,
                            external_id=src.external_id,
                            source_type=SourceType(src.source_type),
                            title=src.title,
                            authors=src.authors,
                            published_year=src.published_year,
                            citation_count=src.citation_count,
                            url=src.url,
                            pdf_url=src.pdf_url,
                            abstract=src.abstract,
                            approved_by_user=True,
                        )
                    )
                await session.commit()

        events = await _emit(
            state,
            "sources_fetched",
            {"new_count": len(incoming), "total_sources": len(merged)},
        )
        return {
            "candidate_sources": merged,
            "events": events,
        }

    async def ingest_and_retrieve(state: ResearchGraphState) -> dict[str, Any]:
        topic = state["topic"]
        sources = list(state.get("candidate_sources") or [])
        approved_override = state.get("approved_external_ids")
        allow_pdf = state.get("allow_pdf_ingestion", True)

        if approved_override is not None:
            approved_set = set(approved_override)
            filtered_sources = [s for s in sources if s.external_id in approved_set]
        else:
            filtered_sources = sources

        retrieval_queries = list(
            dict.fromkeys([topic, *(state.get("active_academic_queries") or [])])
        )[:4]

        retrieved: list[RetrievedChunk] = []
        if (
            deps.session_factory is not None
            and deps.chunk_store is not None
            and deps.retriever is not None
            and state.get("job_id")
        ):
            job_uuid = uuid.UUID(state["job_id"])
            async with deps.session_factory() as session:
                db_sources = list(
                    (await session.execute(select(Source).where(Source.job_id == job_uuid)))
                    .scalars()
                    .all()
                )
                if approved_override is not None:
                    approved_set = set(approved_override)
                    for db_src in db_sources:
                        db_src.approved_by_user = db_src.external_id in approved_set
                    await session.flush()

                await deps.chunk_store.ingest_job_sources(
                    session,
                    job_uuid,
                    approved_only=True,
                    allow_pdf=allow_pdf,
                )
                await session.commit()

                for query in retrieval_queries:
                    res = await deps.retriever.search(
                        session,
                        HybridSearchQuery(
                            job_id=job_uuid,
                            query=query,
                            top_k=8,
                            approved_only=True,
                        ),
                    )
                    retrieved = _merge_chunks(retrieved, res.chunks, max_chunks=16)
        elif deps.fallback_retriever is not None:
            retrieved = await deps.fallback_retriever(topic, filtered_sources, retrieval_queries)
        else:
            retrieved = _sources_to_fallback_chunks(filtered_sources)

        merged_chunks = _merge_chunks(
            list(state.get("retrieved_chunks") or []),
            retrieved,
            max_chunks=16,
        )
        events = await _emit(
            state,
            "evidence_retrieved",
            {
                "approved_source_count": len(filtered_sources),
                "chunk_count": len(merged_chunks),
            },
        )
        return {
            "candidate_sources": filtered_sources,
            "retrieved_chunks": merged_chunks,
            "events": events,
        }

    async def synthesize_evidence(state: ResearchGraphState) -> dict[str, Any]:
        chunks = list(state.get("retrieved_chunks") or [])
        synthesis, tokens = await deps.agents.summarize(topic=state["topic"], chunks=chunks)
        events = await _emit(
            state,
            "synthesis_completed",
            {"findings_count": len(synthesis.findings)},
        )
        return {
            "synthesis": synthesis,
            "total_tokens": state.get("total_tokens", 0) + tokens,
            "events": events,
        }

    async def generate_hypotheses(state: ResearchGraphState) -> dict[str, Any]:
        chunks = list(state.get("retrieved_chunks") or [])
        theorist, tokens = await deps.agents.theorize(
            topic=state["topic"],
            synthesis=state["synthesis"],
            chunks=chunks,
        )
        events = await _emit(
            state,
            "hypotheses_generated",
            {"hypotheses_count": len(theorist.hypotheses)},
        )
        return {
            "theorist": theorist,
            "total_tokens": state.get("total_tokens", 0) + tokens,
            "events": events,
        }

    async def verify_and_critique(state: ResearchGraphState) -> dict[str, Any]:
        threshold = state.get("critic_pass_threshold", deps.settings.critic_pass_threshold)
        chunks = list(state.get("retrieved_chunks") or [])
        synthesis = state["synthesis"]
        theorist = state["theorist"]

        citation_report = verify_citations(chunks, synthesis, theorist)
        verdict, tokens = await deps.agents.critique(
            topic=state["topic"],
            synthesis=synthesis,
            theorist=theorist,
            citation_report=citation_report,
            threshold=threshold,
        )

        # Deterministic guardrail: LLM Critic cannot pass a run with failed citations or sub-threshold score
        enforced_pass = (
            verdict.passed
            and citation_report.passed
            and verdict.evidence_score >= threshold
        )
        if enforced_pass != verdict.passed:
            verdict = verdict.model_copy(update={"passed": enforced_pass})

        events = await _emit(
            state,
            "critique_completed",
            {
                "evidence_score": verdict.evidence_score,
                "citation_integrity": citation_report.integrity_ratio,
                "citations_passed": citation_report.passed,
                "passed": verdict.passed,
                "follow_up_queries": verdict.follow_up_queries,
            },
        )
        return {
            "citation_report": citation_report,
            "critic_verdict": verdict,
            "total_tokens": state.get("total_tokens", 0) + tokens,
            "events": events,
        }

    def route_after_critique(
        state: ResearchGraphState,
    ) -> Literal["prepare_refinement", "finalize_report"]:
        verdict = state["critic_verdict"]
        loop_count = state.get("loop_count", 0)
        max_loops = state.get("max_loops", deps.settings.max_research_loops)

        if verdict.passed:
            return "finalize_report"
        if loop_count < max_loops:
            return "prepare_refinement"
        return "finalize_report"

    async def prepare_refinement(state: ResearchGraphState) -> dict[str, Any]:
        verdict = state["critic_verdict"]
        next_loop = state.get("loop_count", 0) + 1
        tokens_added = 0

        follow_ups = list(verdict.follow_up_queries)
        web_queries: list[str] = []
        if not follow_ups:
            refined_plan, tokens_added = await deps.agents.plan(
                topic=state["topic"],
                previous_feedback=verdict.rationale,
            )
            follow_ups = list(refined_plan.academic_queries)
            web_queries = list(refined_plan.web_queries)

        events = await _emit(
            state,
            "refinement_scheduled",
            {"next_loop": next_loop, "follow_up_queries": follow_ups},
        )
        return {
            "loop_count": next_loop,
            "active_academic_queries": follow_ups,
            "active_web_queries": web_queries,
            "total_tokens": state.get("total_tokens", 0) + tokens_added,
            "events": events,
        }

    async def finalize_report(state: ResearchGraphState) -> dict[str, Any]:
        synthesis = state["synthesis"]
        theorist = state["theorist"]
        verdict = state["critic_verdict"]
        citation_report = state["citation_report"]
        loop_count = state.get("loop_count", 0)
        total_tokens = state.get("total_tokens", 0)

        report = FinalResearchReport(
            topic=state["topic"],
            executive_summary=synthesis.executive_summary,
            findings=synthesis.findings,
            hypotheses=theorist.hypotheses,
            open_research_questions=theorist.open_research_questions,
            contradictions_or_gaps=synthesis.contradictions_or_gaps,
            citation_verification=citation_report,
            critic_verdict=verdict,
            sources_used=list(state.get("candidate_sources") or []),
            loop_count=loop_count,
            evidence_score=verdict.evidence_score,
        )

        if deps.session_factory is not None and state.get("job_id"):
            job_uuid = uuid.UUID(state["job_id"])
            async with deps.session_factory() as session:
                job = await session.get(ResearchJob, job_uuid)
                if job is not None:
                    job.status = JobStatus.COMPLETED
                    job.loop_count = loop_count
                    job.evidence_score = verdict.evidence_score
                    job.total_tokens = total_tokens
                    job.final_report_json = report.model_dump(mode="json")
                    await session.commit()

        events = await _emit(
            state,
            "report_finalized",
            {"evidence_score": report.evidence_score, "loop_count": loop_count},
        )
        return {
            "final_report": report,
            "events": events,
        }

    graph = StateGraph(ResearchGraphState)
    graph.add_node("plan_research", plan_research)
    graph.add_node("fetch_sources", fetch_sources)
    graph.add_node("ingest_and_retrieve", ingest_and_retrieve)
    graph.add_node("synthesize_evidence", synthesize_evidence)
    graph.add_node("generate_hypotheses", generate_hypotheses)
    graph.add_node("verify_and_critique", verify_and_critique)
    graph.add_node("prepare_refinement", prepare_refinement)
    graph.add_node("finalize_report", finalize_report)

    graph.add_edge(START, "plan_research")
    graph.add_edge("plan_research", "fetch_sources")
    graph.add_edge("fetch_sources", "ingest_and_retrieve")
    graph.add_edge("ingest_and_retrieve", "synthesize_evidence")
    graph.add_edge("synthesize_evidence", "generate_hypotheses")
    graph.add_edge("generate_hypotheses", "verify_and_critique")
    graph.add_conditional_edges(
        "verify_and_critique",
        route_after_critique,
        {
            "prepare_refinement": "prepare_refinement",
            "finalize_report": "finalize_report",
        },
    )
    graph.add_edge("prepare_refinement", "fetch_sources")
    graph.add_edge("finalize_report", END)

    active_checkpointer = checkpointer
    if enable_hitl_review and active_checkpointer is None:
        active_checkpointer = MemorySaver()

    interrupt_before = ["ingest_and_retrieve"] if enable_hitl_review else None
    return graph.compile(checkpointer=active_checkpointer, interrupt_before=interrupt_before)


def create_default_workflow(
    *,
    settings: Settings | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    enable_hitl_review: bool = False,
) -> Any:
    """Build the production Synapse 2.0 workflow with PydanticAI agents, MCP client, and Hybrid RAG."""
    cfg = settings or get_settings()
    deps = ResearchWorkflowDeps(
        agents=PydanticAIAgentBundle(settings=cfg),
        mcp_client=MCPResearchClient(settings=cfg),
        settings=cfg,
        session_factory=session_factory,
        chunk_store=ChunkStore(),
        retriever=HybridRetriever(),
    )
    return build_research_workflow(deps, enable_hitl_review=enable_hitl_review)