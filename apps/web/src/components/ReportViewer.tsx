"use client";

import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ExternalLink,
  FileText,
  Pencil,
  RotateCcw,
  Sparkles,
  XCircle,
} from "lucide-react";
import { useState } from "react";

import {
  buildSourceIndex,
  formatPercent,
  formatScore,
  formatUsd,
} from "@/lib/formatters";
import type { JobDetail } from "@/types/synapse";

interface ReportViewerProps {
  job: JobDetail;
  retrying?: boolean;
  onRetry?: () => void;
  onEditAndRerun?: () => void;
}

export function ReportViewer({
  job,
  retrying = false,
  onRetry,
  onEditAndRerun,
}: ReportViewerProps) {
  const [highlightedExternalId, setHighlightedExternalId] = useState<string | null>(
    null,
  );
  const report = job.final_report;
  const sourceIndex = buildSourceIndex(job.sources);

  function focusSource(externalId: string | null | undefined) {
    if (!externalId) return;
    setHighlightedExternalId(externalId);
    const el = document.getElementById(`source-${externalId}`);
    el?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  return (
    <section className="card">
      <div className="card-header">
        <h2 className="card-title">
          <FileText size={16} color="#10b981" />
          Research Dossier &amp; Citation Verification
        </h2>
        <span className={`badge badge-${job.status}`}>
          {job.status.replace("_", " ")}
        </span>
      </div>

      <div className="metrics-grid">
        <div className="metric-box">
          <div className="metric-label">Evidence Score</div>
          <div className="metric-value" style={{ color: "#22d3ee" }}>
            {formatScore(job.evidence_score ?? report?.evidence_score)}
          </div>
        </div>

        <div className="metric-box">
          <div className="metric-label">Citation Integrity</div>
          <div
            className="metric-value"
            style={{
              color: report?.citation_verification?.passed ? "#10b981" : "#f59e0b",
            }}
          >
            {report
              ? formatPercent(report.citation_verification?.integrity_ratio)
              : "—"}
          </div>
        </div>

        <div className="metric-box">
          <div className="metric-label">Critic Loops</div>
          <div className="metric-value">{job.loop_count}</div>
        </div>

        <div className="metric-box">
          <div className="metric-label">Tokens / Est. Cost</div>
          <div className="metric-value" style={{ fontSize: 16 }}>
            {job.total_tokens.toLocaleString()} · {formatUsd(job.estimated_cost_usd)}
          </div>
        </div>
      </div>

      {job.error_message && (
        <div
          className="error-banner"
          style={{
            marginBottom: 16,
            display: "flex",
            flexDirection: "column",
            gap: 10,
          }}
        >
          <div>
            <strong>Job Error:</strong> {job.error_message}
          </div>
          {(onRetry || onEditAndRerun) && (
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              {onRetry && (
                <button
                  type="button"
                  className="btn btn-amber"
                  style={{ padding: "6px 12px", fontSize: 12 }}
                  disabled={retrying}
                  onClick={onRetry}
                >
                  <RotateCcw size={13} />
                  {retrying ? "Starting Retry..." : "Retry Research"}
                </button>
              )}
              {onEditAndRerun && (
                <button
                  type="button"
                  className="btn btn-ghost"
                  disabled={retrying}
                  onClick={onEditAndRerun}
                >
                  <Pencil size={12} />
                  Load into Form &amp; Edit
                </button>
              )}
            </div>
          )}
        </div>
      )}

      {report ? (
        <>
          <div>
            <h3 className="section-heading">Executive Summary</h3>
            <p style={{ margin: 0, fontSize: 14, lineHeight: 1.65 }}>
              {report.executive_summary}
            </p>
          </div>

          <div className="section-block">
            <h3 className="section-heading">
              Grounded Evidence Findings ({(report.findings ?? []).length})
            </h3>
            {(report.findings ?? []).map((finding, idx) => (
              <div key={idx} className="finding-card">
                <div style={{ fontSize: 13.5, lineHeight: 1.55, marginBottom: 8 }}>
                  {finding.claim}
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                  {(finding.citations ?? []).map((cit, cIdx) => {
                    const matchedSource = cit.external_id
                      ? sourceIndex.get(cit.external_id)
                      : undefined;
                    return (
                      <button
                        key={`${cit.chunk_id}-${cIdx}`}
                        type="button"
                        className="citation-chip"
                        onClick={() => focusSource(cit.external_id)}
                        title={
                          matchedSource
                            ? `${matchedSource.title} (chunk ${cit.chunk_id})`
                            : `chunk ${cit.chunk_id}`
                        }
                      >
                        [{cit.external_id ?? cit.chunk_id.slice(0, 8)}]
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>

          {(report.hypotheses ?? []).length > 0 && (
            <div className="section-block">
              <h3 className="section-heading">
                <Sparkles size={13} style={{ verticalAlign: "middle", marginRight: 6 }} />
                Generated Scientific Hypotheses ({report.hypotheses.length})
              </h3>
              {report.hypotheses.map((hyp, idx) => (
                <div key={idx} className="finding-card">
                  <div style={{ fontWeight: 700, fontSize: 14, marginBottom: 6 }}>
                    {hyp.title}
                  </div>
                  <p style={{ margin: "0 0 6px", fontSize: 13, lineHeight: 1.5 }}>
                    {hyp.statement}
                  </p>
                  {hyp.rationale && (
                    <p className="muted" style={{ margin: "0 0 6px", fontSize: 12.5 }}>
                      <strong>Rationale:</strong> {hyp.rationale}
                    </p>
                  )}
                  {hyp.testable_prediction && (
                    <p className="muted" style={{ margin: "0 0 8px", fontSize: 12.5 }}>
                      <strong>Testable Prediction:</strong> {hyp.testable_prediction}
                    </p>
                  )}
                  {(hyp.supporting_external_ids ?? []).length > 0 && (
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                      {(hyp.supporting_external_ids ?? []).map((extId) => (
                        <button
                          key={extId}
                          type="button"
                          className="citation-chip"
                          onClick={() => focusSource(extId)}
                        >
                          {extId}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}

          {((report.contradictions_or_gaps ?? []).length > 0 ||
            (report.open_research_questions ?? []).length > 0) && (
            <div className="section-block">
              <h3 className="section-heading">Contradictions, Gaps &amp; Open Questions</h3>
              <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13, lineHeight: 1.6 }}>
                {(report.contradictions_or_gaps ?? []).map((gap, idx) => (
                  <li key={`gap-${idx}`} style={{ marginBottom: 4 }}>
                    <AlertTriangle
                      size={12}
                      color="#f59e0b"
                      style={{ verticalAlign: "middle", marginRight: 6 }}
                    />
                    {gap}
                  </li>
                ))}
                {(report.open_research_questions ?? []).map((q, idx) => (
                  <li key={`q-${idx}`} style={{ marginBottom: 4 }}>
                    {q}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {report.critic_verdict && (
            <div className="section-block">
              <h3 className="section-heading">Critic Verdict &amp; Deterministic Gate</h3>
              <div className="finding-card" style={{ marginBottom: 0 }}>
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 10,
                    marginBottom: 6,
                    flexWrap: "wrap",
                  }}
                >
                  {report.critic_verdict.passed ? (
                    <span className="badge badge-completed">
                      <CheckCircle2 size={11} /> Passed
                    </span>
                  ) : (
                    <span className="badge badge-awaiting_review">
                      <XCircle size={11} /> Below Threshold (Max Loops Reached)
                    </span>
                  )}
                  <span className="event-id">
                    Verified citations: {report.citation_verification?.verified_citations ?? 0}/
                    {report.citation_verification?.total_citations ?? 0}
                  </span>
                </div>
                <p className="muted" style={{ margin: 0, fontSize: 13, lineHeight: 1.5 }}>
                  {report.critic_verdict.rationale}
                </p>
              </div>
            </div>
          )}
        </>
      ) : (
        <p className="muted" style={{ margin: 0 }}>
          {job.status === "awaiting_review"
            ? "Approve candidate sources above to generate the verified research report."
            : "Final report will appear here once synthesis, theorizing, and citation verification finish."}
        </p>
      )}

      {job.sources.length > 0 && (
        <div className="section-block">
          <h3 className="section-heading">
            <BookOpen size={13} style={{ verticalAlign: "middle", marginRight: 6 }} />
            Discovered Sources ({job.sources.length})
          </h3>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {job.sources.map((src) => {
              const isHighlighted = highlightedExternalId === src.external_id;
              return (
                <div
                  key={src.id}
                  id={`source-${src.external_id}`}
                  className={`source-card ${
                    isHighlighted ? "source-card-highlighted" : ""
                  }`}
                >
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 8,
                        flexWrap: "wrap",
                        marginBottom: 4,
                      }}
                    >
                      <span
                        className={`badge ${
                          src.approved_by_user ? "badge-completed" : "badge-failed"
                        }`}
                      >
                        {src.approved_by_user ? "Approved" : "Excluded"}
                      </span>
                      <span className="badge badge-queued">{src.source_type}</span>
                      <span className="event-id">{src.external_id}</span>
                      {src.parsed_full_text && (
                        <span className="badge badge-running">PDF Parsed</span>
                      )}
                    </div>
                    <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 4 }}>
                      {src.title}
                    </div>
                    <div style={{ display: "flex", gap: 12, fontSize: 12 }}>
                      <a href={src.url} target="_blank" rel="noreferrer">
                        Paper <ExternalLink size={11} />
                      </a>
                      {src.pdf_url && (
                        <a href={src.pdf_url} target="_blank" rel="noreferrer">
                          PDF <ExternalLink size={11} />
                        </a>
                      )}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}