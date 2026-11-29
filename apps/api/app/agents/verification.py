from __future__ import annotations

from app.agents.schemas import (
    CitationVerificationReport,
    SynthesisOutput,
    TheoristOutput,
)
from app.rag.schemas import RetrievedChunk


def verify_citations(
    retrieved_chunks: list[RetrievedChunk],
    synthesis: SynthesisOutput,
    theorist: TheoristOutput | None = None,
    *,
    min_integrity_ratio: float = 0.85,
) -> CitationVerificationReport:
    """Deterministically verify all citations against retrieved PostgreSQL chunks."""
    chunk_by_id: dict[str, RetrievedChunk] = {
        str(chunk.chunk_id): chunk for chunk in retrieved_chunks
    }
    valid_external_ids: set[str] = {chunk.external_id for chunk in retrieved_chunks}

    total_checked = 0
    valid_count = 0
    invalid_chunk_ids: list[str] = []
    mismatched_external_ids: list[str] = []
    uncited_findings = 0

    for finding in synthesis.findings:
        if not finding.citations:
            uncited_findings += 1
            continue

        for citation in finding.citations:
            total_checked += 1
            chunk = chunk_by_id.get(citation.chunk_id)
            if chunk is None:
                invalid_chunk_ids.append(citation.chunk_id)
                continue

            if chunk.external_id != citation.external_id:
                mismatched_external_ids.append(
                    f"{citation.chunk_id}: cited={citation.external_id}, actual={chunk.external_id}"
                )
                continue

            valid_count += 1

    invalid_hypothesis_ids: list[str] = []
    if theorist is not None:
        for hyp in theorist.hypotheses:
            for ext_id in hyp.supporting_external_ids:
                if ext_id not in valid_external_ids and ext_id not in invalid_hypothesis_ids:
                    invalid_hypothesis_ids.append(ext_id)

    denominator = total_checked + uncited_findings
    integrity_ratio = round(valid_count / denominator, 4) if denominator > 0 else 0.0
    passed = (
        denominator > 0
        and integrity_ratio >= min_integrity_ratio
        and not invalid_chunk_ids
        and not mismatched_external_ids
        and not invalid_hypothesis_ids
    )

    return CitationVerificationReport(
        total_citations_checked=total_checked,
        valid_citations=valid_count,
        invalid_chunk_ids=invalid_chunk_ids,
        mismatched_external_ids=mismatched_external_ids,
        uncited_findings_count=uncited_findings,
        invalid_hypothesis_external_ids=invalid_hypothesis_ids,
        integrity_ratio=integrity_ratio,
        passed=passed,
    )