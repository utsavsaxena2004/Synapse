"use client";

import { Cpu, Pencil, Plus, RotateCcw } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { HitlApprovalPanel } from "@/components/HitlApprovalPanel";
import { JobLauncher } from "@/components/JobLauncher";
import { LiveEventTimeline } from "@/components/LiveEventTimeline";
import { ReportViewer } from "@/components/ReportViewer";
import { useJobStream } from "@/hooks/useJobStream";
import {
  SynapseApiError,
  approveSources,
  createJob,
  getJob,
  listJobEvents,
  listJobs,
} from "@/lib/api";
import { buildRetryJobInput, pickInitialJobId } from "@/lib/formatters";
import type {
  CreateJobInput,
  JobDetail,
  JobSummary,
  StreamEvent,
} from "@/types/synapse";

const REFRESH_TRIGGER_EVENTS = new Set<string>([
  "sources_fetched",
  "awaiting_review",
  "sources_approved",
  "job_resumed",
  "report_finalized",
  "job_completed",
  "job_failed",
]);

export function SynapseWorkbench() {
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [selectedJob, setSelectedJob] = useState<JobDetail | null>(null);
  const [seedEvents, setSeedEvents] = useState<StreamEvent[]>([]);
  const [seedLastEventId, setSeedLastEventId] = useState<string | null>(null);

  const [draftInput, setDraftInput] = useState<CreateJobInput | null>(null);
  const [draftVersion, setDraftVersion] = useState(0);

  const [loadingJobs, setLoadingJobs] = useState(false);
  const [submittingJob, setSubmittingJob] = useState(false);
  const [approving, setApproving] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [approveError, setApproveError] = useState<string | null>(null);

  const refreshJobs = useCallback(async () => {
    setLoadingJobs(true);
    try {
      const res = await listJobs({ limit: 30 });
      setJobs(res.items);
    } catch (err) {
      console.error("Failed to list jobs:", err);
    } finally {
      setLoadingJobs(false);
    }
  }, []);

  const refreshJobDetail = useCallback(async (jobId: string) => {
    try {
      const detail = await getJob(jobId);
      setSelectedJob(detail);
    } catch (err) {
      console.error("Failed to fetch job detail:", err);
    }
  }, []);

  const selectJob = useCallback(async (jobId: string) => {
    setSelectedJobId(jobId);
    setApproveError(null);
    try {
      const [detail, evRes] = await Promise.all([
        getJob(jobId),
        listJobEvents(jobId, { limit: 500 }),
      ]);
      setSelectedJob(detail);
      setSeedEvents(evRes.events);
      setSeedLastEventId(
        evRes.events.length > 0 ? evRes.events[evRes.events.length - 1].id : null,
      );
    } catch (err) {
      console.error("Failed to hydrate selected job:", err);
    }
  }, []);

  useEffect(() => {
    void (async () => {
      setLoadingJobs(true);
      try {
        const res = await listJobs({ limit: 30 });
        setJobs(res.items);
        const initialId = pickInitialJobId(res.items);
        if (initialId) {
          await selectJob(initialId);
        }
      } catch (err) {
        console.error("Initial job load failed:", err);
      } finally {
        setLoadingJobs(false);
      }
    })();
  }, [selectJob]);

  const shouldStream =
    selectedJob !== null &&
    (selectedJob.status === "queued" || selectedJob.status === "running");

  const handleStreamEvent = useCallback(
    (ev: StreamEvent) => {
      if (REFRESH_TRIGGER_EVENTS.has(ev.event_type) && selectedJobId) {
        void refreshJobDetail(selectedJobId);
        void refreshJobs();
      }
    },
    [selectedJobId, refreshJobDetail, refreshJobs],
  );

  const { events, lastEventId, connectionState, error: streamError, reconnect } =
    useJobStream({
      jobId: selectedJobId,
      enabled: shouldStream,
      initialEvents: seedEvents,
      initialLastEventId: seedLastEventId,
      onEvent: handleStreamEvent,
    });

  async function handleCreateJob(input: CreateJobInput) {
    setSubmittingJob(true);
    setSubmitError(null);
    try {
      const created = await createJob(input);
      await refreshJobs();
      await selectJob(created.id);
    } catch (err) {
      const message =
        err instanceof SynapseApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Could not create research job.";
      setSubmitError(message);
    } finally {
      setSubmittingJob(false);
    }
  }

  function handleNewMission() {
    setSelectedJobId(null);
    setSelectedJob(null);
    setSeedEvents([]);
    setSeedLastEventId(null);
    setApproveError(null);
    setSubmitError(null);
  }

  async function handleRetrySelectedJob() {
    if (!selectedJob || submittingJob) return;
    await handleCreateJob(buildRetryJobInput(selectedJob));
  }

  function handleEditSelectedJob() {
    if (!selectedJob) return;
    setDraftInput(buildRetryJobInput(selectedJob));
    setDraftVersion((v) => v + 1);
  }

  async function handleApproveSources(approvedExternalIds: string[]) {
    if (!selectedJobId) return;
    setApproving(true);
    setApproveError(null);
    try {
      await approveSources(selectedJobId, approvedExternalIds);
      await refreshJobDetail(selectedJobId);
      await refreshJobs();
      reconnect();
    } catch (err) {
      const message =
        err instanceof SynapseApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Failed to approve sources.";
      setApproveError(message);
    } finally {
      setApproving(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Cpu size={18} />
          </div>
          <div>
            <div className="brand-title">Synapse 2.0</div>
            <div className="brand-sub">
              LangGraph · MCP Tools · Hybrid pgvector RAG · Deterministic Citations
            </div>
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          {selectedJob && (
            <>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={handleNewMission}
              >
                <Plus size={13} />
                New Mission
              </button>
              <span className={`badge badge-${selectedJob.status}`}>
                Active: {selectedJob.status.replace("_", " ")}
              </span>
            </>
          )}
        </div>
      </header>

      <main className="workspace-grid">
        <aside className="sidebar">
          <JobLauncher
            jobs={jobs}
            selectedJobId={selectedJobId}
            submitting={submittingJob}
            loadingJobs={loadingJobs}
            submitError={submitError}
            draftInput={draftInput}
            draftVersion={draftVersion}
            onCreateJob={handleCreateJob}
            onSelectJob={(id) => void selectJob(id)}
            onRefreshJobs={refreshJobs}
          />
        </aside>

        <section className="main-column">
          {!selectedJob ? (
            <div className="card">
              <h2 className="card-title" style={{ marginBottom: 8 }}>
                Ready for Autonomous Discovery
              </h2>
              <p className="muted" style={{ margin: 0, lineHeight: 1.6 }}>
                Submit a scientific research question on the left, or select any saved run
                from Recent Jobs to inspect or re-run it.
              </p>
            </div>
          ) : (
            <>
              <div className="card">
                <div className="card-header" style={{ marginBottom: 8 }}>
                  <h1 style={{ margin: 0, fontSize: 18, lineHeight: 1.35 }}>
                    {selectedJob.topic}
                  </h1>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
                    <button
                      type="button"
                      className="btn btn-ghost"
                      disabled={submittingJob}
                      onClick={() => void handleRetrySelectedJob()}
                    >
                      <RotateCcw size={12} />
                      {submittingJob ? "Launching..." : "Re-run"}
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost"
                      disabled={submittingJob}
                      onClick={handleEditSelectedJob}
                    >
                      <Pencil size={12} />
                      Edit &amp; Re-run
                    </button>
                  </div>
                </div>
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 8,
                    flexWrap: "wrap",
                  }}
                >
                  <div className="muted" style={{ fontSize: 12 }}>
                    Max loops: {String(selectedJob.config.max_loops ?? 2)} · Max papers:{" "}
                    {String(selectedJob.config.max_papers_per_run ?? 8)} · HITL:{" "}
                    {selectedJob.config.enable_hitl_review ? "Enabled" : "Autonomous"}
                  </div>
                  <span className="event-id">{selectedJob.id}</span>
                </div>
              </div>

              <LiveEventTimeline
                jobStatus={selectedJob.status}
                events={events}
                lastEventId={lastEventId}
                connectionState={connectionState}
                streamError={streamError}
                onReconnect={reconnect}
              />

              {selectedJob.status === "awaiting_review" && (
                <HitlApprovalPanel
                  jobId={selectedJob.id}
                  sources={selectedJob.sources}
                  submitting={approving}
                  error={approveError}
                  onApprove={handleApproveSources}
                />
              )}

              <ReportViewer
                job={selectedJob}
                retrying={submittingJob}
                onRetry={() => void handleRetrySelectedJob()}
                onEditAndRerun={handleEditSelectedJob}
              />
            </>
          )}
        </section>
      </main>
    </div>
  );
}