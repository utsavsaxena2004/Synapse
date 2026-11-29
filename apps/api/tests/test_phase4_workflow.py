from __future__ import annotations

import uuid
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from pydantic_ai.models.test import TestModel

from app.agents.factory import PydanticAIAgentBundle, resolve_model_identifier
from app.agents.schemas import (
    CitationRef,
    CitationVerificationReport,
    CritiqueIssue,
    CriticVerdict,
    EvidenceFinding,
    Hypothesis,
    ResearchPlan,
    SynthesisOutput,
    TheoristOutput,
)
from app.config import Settings
from app.graph.workflow import ResearchWorkflowDeps, build_research_workflow
from app.rag.schemas import RetrievedChunk
from app.services.mcp_client import MCPResearchClient


class FakeMCPCaller:
    """Simulates parallel MCP responses including duplicates and partial tool failures."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((tool_name, arguments))
        query = arguments.get("query", "")

        if tool_name == "openalex_search":
            raise RuntimeError("Simulated OpenAlex transient 503")

        if tool_name == "arxiv_search":
            if "counter-evidence" in query.lower():
                return {
                    "source": "arxiv",
                    "papers": [
                        {
                            "source_id": "2602.55555",
                            "title": "Counter-Evidence on Fixed RRF Weights",
                            "authors": ["Linus Reviewer"],
                            "published_year": 2026,
                            "url": "https://arxiv.org/abs/2602.55555",
                            "pdf_url": "https://arxiv.org/pdf/2602.55555.pdf",
                            "abstract": "Evaluates failure modes of fixed k=60 reciprocal rank fusion.",
                        }
                    ],
                }
            return {
                "source": "arxiv",
                "papers": [
                    {
                        "source_id": "2601.11111",
                        "title": "Hybrid RAG with pgvector",
                        "authors": ["Ada Lovelace"],
                        "published_year": 2026,
                        "url": "https://arxiv.org/abs/2601.11111",
                        "pdf_url": "https://arxiv.org/pdf/2601.11111.pdf",
                        "abstract": "Dense and lexical fusion improves scientific recall.",
                    },
                    {
                        "source_id": "2601.22222",
                        "title": "Low Relevance Blog Paper",
                        "authors": ["Noise Author"],
                        "published_year": 2024,
                        "url": "https://arxiv.org/abs/2601.22222",
                        "abstract": "Peripheral commentary.",
                    },
                ],
            }

        if tool_name == "semantic_scholar_search":
            # Duplicate title to verify deduplication across providers
            return {
                "source": "semantic_scholar",
                "papers": [
                    {
                        "source_id": "s2-dup-1",
                        "title": "Hybrid RAG with pgvector!",
                        "authors": ["Ada Lovelace"],
                        "published_year": 2026,
                        "citation_count": 50,
                        "url": "https://semanticscholar.org/paper/s2-dup-1",
                        "abstract": "Duplicate of ArXiv paper.",
                    }
                ],
            }

        return {
            "source": "web",
            "results": [
                {
                    "title": "pgvector HNSW Benchmarks",
                    "url": "https://example.com/pgvector-bench",
                    "snippet": "Production HNSW latency benchmarks.",
                }
            ],
        }


class ScriptedAgentBundle:
    """Deterministic multi-agent double for verifying LangGraph cycles and guardrails."""

    def __init__(
        self,
        *,
        fail_first_critique: bool = True,
        hallucinate_citations: bool = False,
        critic_tries_to_pass: bool = False,
    ) -> None:
        self.fail_first_critique = fail_first_critique
        self.hallucinate_citations = hallucinate_citations
        self.critic_tries_to_pass = critic_tries_to_pass
        self.critique_calls = 0

    async def plan(
        self,
        *,
        topic: str,
        previous_feedback: str | None = None,
    ) -> tuple[ResearchPlan, int]:
        return (
            ResearchPlan(
                academic_queries=[f"{topic} hybrid retrieval"],
                web_queries=[f"{topic} benchmarks"],
                key_concepts=["pgvector", "RRF"],
                year_from=2024,
                rationale="Cover academic papers and production benchmarks.",
            ),
            120,
        )

    async def summarize(
        self,
        *,
        topic: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[SynthesisOutput, int]:
        top = chunks[0]
        cited_chunk_id = "00000000-0000-0000-0000-000000000000" if self.hallucinate_citations else str(top.chunk_id)
        return (
            SynthesisOutput(
                executive_summary="Hybrid RAG combining pgvector and full-text search boosts recall.",
                findings=[
                    EvidenceFinding(
                        claim="Combining dense and lexical search improves scientific retrieval recall.",
                        citations=[
                            CitationRef(
                                chunk_id=cited_chunk_id,
                                external_id=top.external_id,
                                source_title=top.source_title,
                                section_title=top.section_title,
                                page_number=top.page_number,
                                supporting_quote=top.content[:120],
                            )
                        ],
                        confidence=0.9,
                    )
                ],
                contradictions_or_gaps=["Limited evaluation on multi-hop tables."],
            ),
            240,
        )

    async def theorize(
        self,
        *,
        topic: str,
        synthesis: SynthesisOutput,
        chunks: list[RetrievedChunk],
    ) -> tuple[TheoristOutput, int]:
        ext_ids = [c.external_id for c in chunks[:2]]
        return (
            TheoristOutput(
                hypotheses=[
                    Hypothesis(
                        title="Adaptive RRF Tuning",
                        statement="Query-adaptive RRF weights outperform fixed k=60 on technical queries.",
                        rationale="Short technical acronyms need heavier lexical weighting.",
                        testable_prediction="Adaptive weighting increases nDCG@10 by at least 4%.",
                        supporting_external_ids=ext_ids,
                        novelty_score=8.5,
                    )
                ],
                open_research_questions=["How does HNSW ef_search interact with RRF cutoffs?"],
            ),
            300,
        )

    async def critique(
        self,
        *,
        topic: str,
        synthesis: SynthesisOutput,
        theorist: TheoristOutput,
        citation_report: CitationVerificationReport,
        threshold: float,
    ) -> tuple[CriticVerdict, int]:
        self.critique_calls += 1
        if self.critic_tries_to_pass:
            return (
                CriticVerdict(
                    evidence_score=9.0,
                    citation_accuracy_score=9.0,
                    passed=True,
                    follow_up_queries=["counter-evidence hybrid retrieval"],
                    rationale="Lenient critic attempts to pass despite citation failure.",
                ),
                180,
            )

        if self.fail_first_critique and self.critique_calls == 1:
            return (
                CriticVerdict(
                    evidence_score=6.2,
                    citation_accuracy_score=9.5,
                    passed=False,
                    issues=[
                        CritiqueIssue(
                            severity="high",
                            category="coverage_gap",
                            description="Missing counter-evidence on fixed RRF weights.",
                            suggested_query="counter-evidence RRF weights",
                        )
                    ],
                    follow_up_queries=["counter-evidence RRF weights"],
                    rationale="Score below threshold; fetch counter-evidence and re-synthesize.",
                ),
                200,
            )

        return (
            CriticVerdict(
                evidence_score=8.7,
                citation_accuracy_score=9.8,
                passed=citation_report.passed,
                issues=[],
                follow_up_queries=[],
                rationale="Evidence is balanced, grounded, and passes all citation checks.",
            ),
            200,
        )


def test_pydantic_ai_agent_bundle_constructs_with_model_routing() -> None:
    assert resolve_model_identifier("gemini-4-hydrogen") == "google:gemini-4-hydrogen"
    assert resolve_model_identifier("claude-sonnet-4-5") == "anthropic:claude-sonnet-4-5"
    assert resolve_model_identifier("gpt-4.1-mini") == "openai:gpt-4.1-mini"

    settings = Settings(app_env="test", gemini_api_key="test-key")
    bundle = PydanticAIAgentBundle(
        settings=settings,
        fast_model=TestModel(),
        reasoning_model=TestModel(),
    )
    assert bundle.planner_agent.name == "synapse_planner"
    assert bundle.summarizer_agent.name == "synapse_summarizer"
    assert bundle.theorist_agent.name == "synapse_theorist"
    assert bundle.critic_agent.name == "synapse_critic"


async def test_mcp_client_fan_out_deduplicates_and_survives_partial_failure() -> None:
    settings = Settings(app_env="test", gemini_api_key="test-key")
    caller = FakeMCPCaller()
    client = MCPResearchClient(settings=settings, caller=caller)

    sources = await client.fan_out_search(
        academic_queries=["hybrid rag"],
        web_queries=["pgvector benchmarks"],
        max_total_sources=10,
    )
    titles = [s.title for s in sources]
    assert len(sources) == 3  # 2 unique ArXiv papers + 1 web result; S2 duplicate dropped; OpenAlex error survived
    assert "Hybrid RAG with pgvector" in titles
    assert not any("Hybrid RAG with pgvector!" == t for t in titles)


async def test_workflow_self_corrects_on_low_critic_score_then_passes() -> None:
    settings = Settings(app_env="test", gemini_api_key="test-key", max_research_loops=2)
    caller = FakeMCPCaller()
    agents = ScriptedAgentBundle(fail_first_critique=True)
    emitted: list[str] = []

    async def _on_event(event_type: str, _payload: dict[str, Any]) -> None:
        emitted.append(event_type)

    workflow = build_research_workflow(
        ResearchWorkflowDeps(
            agents=agents,
            mcp_client=MCPResearchClient(settings=settings, caller=caller),
            settings=settings,
            event_callback=_on_event,
        )
    )

    result = await workflow.ainvoke(
        {
            "job_id": str(uuid.uuid4()),
            "topic": "Hybrid RAG with pgvector",
            "max_loops": 2,
            "critic_pass_threshold": 7.5,
        }
    )

    assert result["loop_count"] == 1
    assert agents.critique_calls == 2
    assert result["critic_verdict"].passed is True
    assert result["final_report"].evidence_score == 8.7
    assert any(s.external_id == "arxiv:2602.55555" for s in result["final_report"].sources_used)
    assert "refinement_scheduled" in emitted
    assert emitted[-1] == "report_finalized"


async def test_deterministic_citation_gate_overrides_lenient_critic_and_stops_at_max_loops() -> None:
    settings = Settings(app_env="test", gemini_api_key="test-key", max_research_loops=1)
    agents = ScriptedAgentBundle(
        fail_first_critique=False,
        hallucinate_citations=True,
        critic_tries_to_pass=True,
    )
    workflow = build_research_workflow(
        ResearchWorkflowDeps(
            agents=agents,
            mcp_client=MCPResearchClient(settings=settings, caller=FakeMCPCaller()),
            settings=settings,
        )
    )

    result = await workflow.ainvoke(
        {
            "job_id": str(uuid.uuid4()),
            "topic": "Hallucination Guardrail Test",
            "max_loops": 1,
            "critic_pass_threshold": 7.5,
        }
    )

    assert result["loop_count"] == 1
    assert result["citation_report"].passed is False
    assert result["critic_verdict"].passed is False
    assert result["final_report"].citation_verification.passed is False


async def test_workflow_hitl_pause_and_resume_filters_approved_sources() -> None:
    settings = Settings(app_env="test", gemini_api_key="test-key", max_research_loops=0)
    agents = ScriptedAgentBundle(fail_first_critique=False)
    workflow = build_research_workflow(
        ResearchWorkflowDeps(
            agents=agents,
            mcp_client=MCPResearchClient(settings=settings, caller=FakeMCPCaller()),
            settings=settings,
        ),
        checkpointer=MemorySaver(),
        enable_hitl_review=True,
    )
    config = {"configurable": {"thread_id": f"hitl-{uuid.uuid4().hex[:8]}"}}

    # Step 1: Run until the HITL checkpoint right before ingest_and_retrieve
    paused = await workflow.ainvoke(
        {
            "job_id": str(uuid.uuid4()),
            "topic": "HITL Source Approval Test",
            "max_loops": 0,
            "critic_pass_threshold": 7.5,
        },
        config=config,
    )
    snapshot = workflow.get_state(config)
    assert "ingest_and_retrieve" in snapshot.next
    assert "final_report" not in paused
    assert len(paused["candidate_sources"]) == 3

    # Step 2: User approves only one source and resumes the paused graph
    workflow.update_state(config, {"approved_external_ids": ["arxiv:2601.11111"]})
    completed = await workflow.ainvoke(None, config=config)

    assert completed["final_report"].critic_verdict.passed is True
    used_ids = [s.external_id for s in completed["final_report"].sources_used]
    assert used_ids == ["arxiv:2601.11111"]
