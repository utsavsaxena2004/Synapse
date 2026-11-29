"use client";

import { CheckCircle2, ExternalLink, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";

import type { SourceItem } from "@/types/synapse";

interface HitlApprovalPanelProps {
  jobId: string;
  sources: SourceItem[];
  submitting: boolean;
  error: string | null;
  onApprove: (approvedExternalIds: string[]) => Promise<void>;
}

export function HitlApprovalPanel({
  jobId,
  sources,
  submitting,
  error,
  onApprove,
}: HitlApprovalPanelProps) {
  const [selected, setSelected] = useState<Set<string>>(
    () => new Set(sources.filter((s) => s.approved_by_user).map((s) => s.external_id)),
  );

  useEffect(() => {
    setSelected(
      new Set(sources.filter((s) => s.approved_by_user).map((s) => s.external_id)),
    );
  }, [jobId, sources]);

  function toggleSource(externalId: string) {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(externalId)) {
        next.delete(externalId);
      } else {
        next.add(externalId);
      }
      return next;
    });
  }

  function selectAll() {
    setSelected(new Set(sources.map((s) => s.external_id)));
  }

  function clearAll() {
    setSelected(new Set());
  }

  async function handleApprove() {
    if (selected.size === 0 || submitting) return;
    await onApprove(Array.from(selected));
  }

  return (
    <section className="card card-highlight-amber">
      <div className="card-header">
        <h2 className="card-title">
          <ShieldCheck size={16} color="#f59e0b" />
          Human-in-the-Loop Source Checkpoint ({selected.size} / {sources.length} selected)
        </h2>

        <div style={{ display: "flex", gap: 8 }}>
          <button type="button" className="btn btn-ghost" onClick={selectAll}>
            Select All
          </button>
          <button type="button" className="btn btn-ghost" onClick={clearAll}>
            Clear
          </button>
        </div>
      </div>

      <p className="muted" style={{ marginTop: 0, marginBottom: 14 }}>
        The LangGraph workflow paused before PDF ingestion &amp; Hybrid RAG indexing. Keep
        high-signal papers and exclude noisy sources before resuming synthesis.
      </p>

      <div style={{ display: "flex", flexDirection: "column", gap: 10, marginBottom: 14 }}>
        {sources.map((src) => {
          const isChecked = selected.has(src.external_id);
          return (
            <label
              key={src.id}
              className={`source-card ${isChecked ? "source-card-selected" : ""}`}
              style={{ cursor: "pointer" }}
            >
              <input
                type="checkbox"
                checked={isChecked}
                onChange={() => toggleSource(src.external_id)}
                style={{ marginTop: 3 }}
              />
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
                  <span className="badge badge-running">{src.source_type}</span>
                  <span className="event-id">{src.external_id}</span>
                  {src.published_year && (
                    <span className="event-id">({src.published_year})</span>
                  )}
                  {typeof src.citation_count === "number" && (
                    <span className="event-id">{src.citation_count} citations</span>
                  )}
                  <a
                    href={src.url}
                    target="_blank"
                    rel="noreferrer"
                    onClick={(e) => e.stopPropagation()}
                    style={{ fontSize: 12, display: "inline-flex", alignItems: "center", gap: 4 }}
                  >
                    Open <ExternalLink size={11} />
                  </a>
                </div>

                <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 4 }}>
                  {src.title}
                </div>

                {src.authors.length > 0 && (
                  <div className="event-id" style={{ marginBottom: 6 }}>
                    {src.authors.slice(0, 4).join(", ")}
                    {src.authors.length > 4 ? " et al." : ""}
                  </div>
                )}

                {src.abstract && (
                  <p
                    className="muted"
                    style={{ margin: 0, fontSize: 12, lineHeight: 1.45 }}
                  >
                    {src.abstract.length > 320
                      ? `${src.abstract.slice(0, 320)}...`
                      : src.abstract}
                  </p>
                )}
              </div>
            </label>
          );
        })}
      </div>

      {error && (
        <div className="error-banner" style={{ marginBottom: 12 }}>
          {error}
        </div>
      )}

      <button
        type="button"
        className="btn btn-amber"
        disabled={selected.size === 0 || submitting}
        onClick={() => void handleApprove()}
      >
        <CheckCircle2 size={15} />
        {submitting
          ? "Resuming Workflow..."
          : `Approve ${selected.size} Source(s) & Resume Research`}
      </button>
    </section>
  );
}