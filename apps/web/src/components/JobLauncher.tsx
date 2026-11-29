"use client";

import { Clock, FlaskConical, Play, RefreshCw } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { formatScore } from "@/lib/formatters";
import type { CreateJobInput, JobSummary } from "@/types/synapse";

interface JobLauncherProps {
  jobs: JobSummary[];
  selectedJobId: string | null;
  submitting: boolean;
  loadingJobs: boolean;
  submitError: string | null;
  draftInput: CreateJobInput | null;
  draftVersion: number;
  onCreateJob: (input: CreateJobInput) => Promise<void>;
  onSelectJob: (jobId: string) => void;
  onRefreshJobs: () => Promise<void>;
}

export function JobLauncher({
  jobs,
  selectedJobId,
  submitting,
  loadingJobs,
  submitError,
  draftInput,
  draftVersion,
  onCreateJob,
  onSelectJob,
  onRefreshJobs,
}: JobLauncherProps) {
  const [topic, setTopic] = useState("");
  const [maxLoops, setMaxLoops] = useState(1);
  const [maxPapers, setMaxPapers] = useState(4);
  const [threshold, setThreshold] = useState(7.5);
  const [enableHitl, setEnableHitl] = useState(true);
  const [allowPdf, setAllowPdf] = useState(false);
  const [hideFailed, setHideFailed] = useState(false);

  const topicRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    if (!draftInput || draftVersion === 0) return;
    setTopic(draftInput.topic);
    if (typeof draftInput.max_loops === "number") setMaxLoops(draftInput.max_loops);
    if (typeof draftInput.max_papers_per_run === "number") {
      setMaxPapers(draftInput.max_papers_per_run);
    }
    if (typeof draftInput.critic_pass_threshold === "number") {
      setThreshold(draftInput.critic_pass_threshold);
    }
    if (typeof draftInput.enable_hitl_review === "boolean") {
      setEnableHitl(draftInput.enable_hitl_review);
    }
    if (typeof draftInput.allow_pdf_ingestion === "boolean") {
      setAllowPdf(draftInput.allow_pdf_ingestion);
    }
    topicRef.current?.focus();
  }, [draftInput, draftVersion]);

  async function handleSubmit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const cleaned = topic.trim();
    if (cleaned.length < 3 || submitting) return;

    await onCreateJob({
      topic: cleaned,
      max_loops: maxLoops,
      max_papers_per_run: maxPapers,
      critic_pass_threshold: threshold,
      enable_hitl_review: enableHitl,
      allow_pdf_ingestion: allowPdf,
    });
    setTopic("");
  }

  const visibleJobs = hideFailed
    ? jobs.filter((job) => job.status !== "failed")
    : jobs;

  return (
    <>
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">
            <FlaskConical size={16} color="#22d3ee" />
            New Research Mission
          </h2>
        </div>

        <form onSubmit={handleSubmit}>
          <label className="field-label" htmlFor="topic-input">
            Scientific Topic or Hypothesis
          </label>
          <textarea
            ref={topicRef}
            id="topic-input"
            className="textarea"
            placeholder="e.g., Reciprocal Rank Fusion vs learned rerankers for dense+lexical scientific RAG"
            value={topic}
            onChange={(e) => setTopic(e.target.value)}
            required
            minLength={3}
          />

          <div className="control-grid">
            <div>
              <label className="field-label" htmlFor="max-loops">
                Max Loops
              </label>
              <input
                id="max-loops"
                type="number"
                min={0}
                max={5}
                className="input"
                value={maxLoops}
                onChange={(e) => setMaxLoops(Number(e.target.value))}
              />
            </div>

            <div>
              <label className="field-label" htmlFor="max-papers">
                Max Papers
              </label>
              <input
                id="max-papers"
                type="number"
                min={1}
                max={25}
                className="input"
                value={maxPapers}
                onChange={(e) => setMaxPapers(Number(e.target.value))}
              />
            </div>

            <div>
              <label className="field-label" htmlFor="critic-threshold">
                Critic Gate
              </label>
              <input
                id="critic-threshold"
                type="number"
                step="0.5"
                min={0}
                max={10}
                className="input"
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
              />
            </div>
          </div>

          <div className="toggle-list">
            <label className="toggle-row">
              <span>Pause for HITL source approval</span>
              <input
                type="checkbox"
                checked={enableHitl}
                onChange={(e) => setEnableHitl(e.target.checked)}
              />
            </label>

            <label className="toggle-row">
              <span>Enable Docling full-text PDF ingestion</span>
              <input
                type="checkbox"
                checked={allowPdf}
                onChange={(e) => setAllowPdf(e.target.checked)}
              />
            </label>
          </div>

          {submitError && (
            <div className="error-banner" style={{ marginTop: 12 }}>
              {submitError}
            </div>
          )}

          <button
            type="submit"
            className="btn btn-primary"
            disabled={submitting || topic.trim().length < 3}
          >
            <Play size={14} />
            {submitting ? "Enqueueing Job..." : "Launch Autonomous Research"}
          </button>
        </form>
      </section>

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">
            <Clock size={16} color="#94a3b8" />
            Recent Jobs ({visibleJobs.length})
          </h2>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => setHideFailed((prev) => !prev)}
            >
              {hideFailed ? "Show Failed" : "Hide Failed"}
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => void onRefreshJobs()}
              disabled={loadingJobs}
            >
              <RefreshCw size={12} />
            </button>
          </div>
        </div>

        {visibleJobs.length === 0 ? (
          <p className="muted" style={{ margin: 0 }}>
            {jobs.length > 0
              ? "All saved jobs are hidden by the filter."
              : "No jobs yet. Launch your first scientific research mission above."}
          </p>
        ) : (
          <div className="job-list">
            {visibleJobs.map((job) => {
              const isSelected = job.id === selectedJobId;
              return (
                <button
                  key={job.id}
                  type="button"
                  onClick={() => onSelectJob(job.id)}
                  className={`job-item ${isSelected ? "job-item-active" : ""}`}
                >
                  <div className="job-item-topic">{job.topic}</div>
                  <div className="job-item-meta">
                    <span className={`badge badge-${job.status}`}>
                      {job.status.replace("_", " ")}
                    </span>
                    <span>Score: {formatScore(job.evidence_score)}</span>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </section>
    </>
  );
}