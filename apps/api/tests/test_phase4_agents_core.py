from __future__ import annotations

import uuid

from app.agents.schemas import (
    CitationRef,
    CriticVerdict,
    EvidenceFinding,
    Hypothesis,
    SynthesisOutput,
    TheoristOutput,
)
from app.agents.verification import verify_citations
from app.rag.schemas import RetrievedChunk


def _chunk(external_id: str, title: str = "Paper A") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        source_id=uuid.uuid4(),
        external_id=external_id,
        source_title=title,
        source_url=f"https://arxiv.org/abs/{external_id}",
        published_year=2026,
        section_title="Results",
        page_number=2,
        content="Hybrid retrieval with RRF boosts recall across scientific benchmarks.",
        rrf_score=0.032,
        vector_rank=1,
        lexical_rank=1,
    )


def test_verify_citations_passes_when_all_references_match_retrieved_chunks() -> None:
    c1 = _chunk("2601.10001", "Hybrid RAG Study")
    synthesis = SynthesisOutput(
        executive_summary="Hybrid retrieval consistently outperforms dense-only baselines.",
        findings=[
            EvidenceFinding(
                claim="RRF improves recall across scientific benchmarks.",
                citations=[
                    CitationRef(
                        chunk_id=str(c1.chunk_id),
                        external_id=c1.external_id,
                        source_title=c1.source_title,
                        section_title=c1.section_title,
                        page_number=c1.page_number,
                        supporting_quote="Hybrid retrieval with RRF boosts recall.",
                    )
                ],
                confidence=0.92,
            )
        ],
    )
    theorist = TheoristOutput(
        hypotheses=[
            Hypothesis(
                title="Adaptive RRF k-parameter",
                statement="Query-length adaptive RRF weights outperform fixed k=60.",
                rationale="Short queries favor lexical matches while long queries favor dense vectors.",
                testable_prediction="Adaptive k improves MRR@10 by >3% on SciFact.",
                supporting_external_ids=[c1.external_id],
                novelty_score=8.2,
            )
        ]
    )

    report = verify_citations([c1], synthesis, theorist)
    assert report.passed is True
    assert report.valid_citations == 1
    assert report.integrity_ratio == 1.0


def test_verify_citations_flags_hallucinated_chunk_and_mismatched_source() -> None:
    c1 = _chunk("2601.10001")
    fake_chunk_id = str(uuid.uuid4())

    synthesis = SynthesisOutput(
        executive_summary="Contains hallucinated and mismatched citations for testing.",
        findings=[
            EvidenceFinding(
                claim="Claim citing a non-existent chunk ID.",
                citations=[
                    CitationRef(
                        chunk_id=fake_chunk_id,
                        external_id=c1.external_id,
                        source_title="Paper A",
                        supporting_quote="Fabricated excerpt.",
                    )
                ],
                confidence=0.8,
            ),
            EvidenceFinding(
                claim="Claim pairing a real chunk with the wrong paper ID.",
                citations=[
                    CitationRef(
                        chunk_id=str(c1.chunk_id),
                        external_id="9999.99999",
                        source_title="Wrong Paper",
                        supporting_quote="Mismatched excerpt.",
                    )
                ],
                confidence=0.7,
            ),
            EvidenceFinding(
                claim="Claim completely missing citations.",
                citations=[],
                confidence=0.4,
            ),
        ],
    )
    theorist = TheoristOutput(
        hypotheses=[
            Hypothesis(
                title="Hallucinated paper ref",
                statement="Hypothesis referencing an unretrieved paper ID.",
                rationale="Should be caught deterministically by the verifier.",
                testable_prediction="Verifier flags external ID.",
                supporting_external_ids=["hallucinated-id"],
                novelty_score=5.0,
            )
        ]
    )

    report = verify_citations([c1], synthesis, theorist)
    assert report.passed is False
    assert fake_chunk_id in report.invalid_chunk_ids
    assert len(report.mismatched_external_ids) == 1
    assert report.uncited_findings_count == 1
    assert "hallucinated-id" in report.invalid_hypothesis_external_ids
    assert report.integrity_ratio == 0.0


def test_critic_verdict_deduplicates_follow_up_queries() -> None:
    verdict = CriticVerdict(
        evidence_score=6.5,
        citation_accuracy_score=8.0,
        passed=False,
        follow_up_queries=["GraphRAG benchmarks", "  graphrag   benchmarks  ", "RRF evaluation"],
        rationale="Needs stronger benchmark coverage before passing.",
    )
    assert verdict.follow_up_queries == ["GraphRAG benchmarks", "RRF evaluation"]