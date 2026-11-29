import type {
  CreateJobInput,
  JobStatus,
  JobSummary,
  SourceItem,
  StreamEvent,
} from "../types/synapse";

export interface PipelineStage {
  id: string;
  label: string;
  state: "pending" | "active" | "done" | "review";
}

const ACTIVE_JOB_STATUSES = new Set<JobStatus>([
  "queued",
  "running",
  "awaiting_review",
]);

export function pickInitialJobId(jobs: JobSummary[]): string | null {
  if (jobs.length === 0) return null;
  const latest = jobs[0];
  return ACTIVE_JOB_STATUSES.has(latest.status) ? latest.id : null;
}

export function buildRetryJobInput(job: JobSummary): CreateJobInput {
  const cfg = job.config ?? {};
  return {
    topic: job.topic,
    max_loops: typeof cfg.max_loops === "number" ? cfg.max_loops : 2,
    max_papers_per_run:
      typeof cfg.max_papers_per_run === "number" ? cfg.max_papers_per_run : 8,
    critic_pass_threshold:
      typeof cfg.critic_pass_threshold === "number"
        ? cfg.critic_pass_threshold
        : 7.5,
    enable_hitl_review:
      typeof cfg.enable_hitl_review === "boolean"
        ? cfg.enable_hitl_review
        : true,
    allow_pdf_ingestion:
      typeof cfg.allow_pdf_ingestion === "boolean"
        ? cfg.allow_pdf_ingestion
        : true,
  };
}

export function formatUsd(value: string | number | null | undefined): string {
  const num = typeof value === "number" ? value : Number(value ?? 0);
  if (!Number.isFinite(num) || num <= 0) return "$0.0000";
  return `$${num.toFixed(4)}`;
}

export function formatScore(score: number | null | undefined): string {
  if (typeof score !== "number" || !Number.isFinite(score)) return "—";
  return `${score.toFixed(1)} / 10`;
}

export function formatPercent(ratio: number | null | undefined): string {
  if (typeof ratio !== "number" || !Number.isFinite(ratio)) return "—";
  return `${Math.round(ratio * 100)}%`;
}

export function formatTimestamp(iso: string | null | undefined): string {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function summarizeStreamEvent(event: StreamEvent): string {
  const p = event.payload ?? {};
  const inner =
    p.payload && typeof p.payload === "object" && !Array.isArray(p.payload)
      ? (p.payload as Record<string, unknown>)
      : p;

  switch (event.event_type) {
    case "job_queued":
      return `Queued research job${inner.enable_hitl_review ? " (HITL review enabled)" : ""}.`;
    case "job_started":
      return `Worker started pipeline (max ${String(inner.max_loops ?? 2)} Critic loops).`;
    case "plan_created": {
      const aq = Array.isArray(inner.academic_queries) ? inner.academic_queries.length : 0;
      const wq = Array.isArray(inner.web_queries) ? inner.web_queries.length : 0;
      return `Planner generated ${aq} academic and ${wq} web search queries.`;
    }
    case "sources_fetched":
      return `Discovered ${String(inner.total_sources ?? inner.new_count ?? 0)} deduplicated sources via MCP.`;
    case "awaiting_review":
      return `Paused for human review (${String(inner.sources_count ?? 0)} candidate sources ready).`;
    case "sources_approved":
      return `Approved ${Array.isArray(inner.approved_external_ids) ? inner.approved_external_ids.length : 0} sources (${String(inner.rejected_count ?? 0)} excluded).`;
    case "job_resumed":
      return `Worker resumed checkpoint with ${String(inner.approved_count ?? 0)} approved sources.`;
    case "evidence_retrieved":
      return `Hybrid RAG indexed & ranked ${String(inner.chunk_count ?? 0)} evidence chunks.`;
    case "synthesis_completed":
      return `Synthesizer extracted ${String(inner.findings_count ?? 0)} grounded findings.`;
    case "hypotheses_generated":
      return `Theorist proposed ${String(inner.hypotheses_count ?? 0)} testable hypotheses.`;
    case "critique_completed": {
      const score = typeof inner.evidence_score === "number" ? inner.evidence_score.toFixed(1) : "?";
      const passed = Boolean(inner.passed);
      return `Critic scored ${score}/10 — ${passed ? "PASSED quality gate" : "requesting refinement loop"}.`;
    }
    case "refinement_scheduled":
      return `Scheduled autonomous refinement loop #${String(inner.next_loop ?? 1)}.`;
    case "report_finalized":
      return `Final report compiled (score ${String(inner.evidence_score ?? "—")}).`;
    case "job_completed":
      return `Completed in ${String(inner.loop_count ?? 0)} loop(s) — ${String(inner.total_tokens ?? 0)} tokens.`;
    case "job_failed":
      return `Failed: ${String(inner.error ?? "Unknown worker error")}`;
    default:
      return JSON.stringify(inner);
  }
}

export function buildSourceIndex(sources: SourceItem[]): Map<string, SourceItem> {
  const map = new Map<string, SourceItem>();
  for (const src of sources) {
    map.set(src.external_id, src);
  }
  return map;
}

export function computePipelineStages(
  status: JobStatus | null,
  events: StreamEvent[],
): PipelineStage[] {
  const seen = new Set(events.map((e) => e.event_type));
  const stages: Array<{ id: string; label: string; doneBy: string[] }> = [
    { id: "plan", label: "1. Plan", doneBy: ["plan_created", "sources_fetched"] },
    { id: "mcp", label: "2. MCP Search", doneBy: ["sources_fetched"] },
    { id: "rag", label: "3. Hybrid RAG", doneBy: ["evidence_retrieved"] },
    { id: "synth", label: "4. Synthesize", doneBy: ["synthesis_completed"] },
    { id: "critic", label: "5. Theorize & Critic", doneBy: ["critique_completed"] },
    { id: "report", label: "6. Verified Report", doneBy: ["report_finalized", "job_completed"] },
  ];

  let activeAssigned = false;

  return stages.map((stage) => {
    const isDone =
      status === "completed" || stage.doneBy.some((ev) => seen.has(ev));
    if (isDone) {
      return { id: stage.id, label: stage.label, state: "done" };
    }
    if (stage.id === "rag" && status === "awaiting_review") {
      activeAssigned = true;
      return { id: stage.id, label: "3. HITL Review", state: "review" };
    }
    if (!activeAssigned && (status === "running" || status === "queued")) {
      activeAssigned = true;
      return { id: stage.id, label: stage.label, state: "active" };
    }
    return { id: stage.id, label: stage.label, state: "pending" };
  });
}