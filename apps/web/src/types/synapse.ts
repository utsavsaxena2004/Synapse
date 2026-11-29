export type JobStatus =
  | "queued"
  | "running"
  | "awaiting_review"
  | "completed"
  | "failed";

export type SourceType = "arxiv" | "semantic_scholar" | "openalex" | "web";

export interface StreamEvent {
  id: string;
  job_id: string;
  event_type: string;
  payload: Record<string, unknown>;
  created_at: string;
}

export interface CreateJobInput {
  topic: string;
  max_loops?: number | null;
  max_papers_per_run?: number | null;
  critic_pass_threshold?: number | null;
  enable_hitl_review?: boolean;
  allow_pdf_ingestion?: boolean;
}

export interface JobCreateResponse {
  id: string;
  topic: string;
  status: JobStatus;
  stream_url: string;
  created_at: string;
}

export interface JobConfig {
  max_loops?: number;
  max_papers_per_run?: number;
  critic_pass_threshold?: number;
  enable_hitl_review?: boolean;
  allow_pdf_ingestion?: boolean;
  [key: string]: unknown;
}

export interface SourceItem {
  id: string;
  external_id: string;
  source_type: SourceType;
  title: string;
  authors: string[];
  published_year: number | null;
  citation_count: number | null;
  url: string;
  pdf_url: string | null;
  abstract: string | null;
  parsed_full_text: boolean;
  approved_by_user: boolean;
  created_at: string;
}

export interface CitationRef {
  chunk_id: string;
  external_id?: string | null;
  quote_or_claim?: string | null;
}

export interface EvidenceFinding {
  claim: string;
  confidence?: string;
  citations?: CitationRef[];
}

export interface Hypothesis {
  title: string;
  statement: string;
  rationale?: string;
  testable_prediction?: string;
  supporting_external_ids?: string[];
}

export interface CitationVerificationReport {
  passed: boolean;
  integrity_ratio: number;
  total_citations: number;
  verified_citations: number;
  unverified_chunk_ids?: string[];
}

export interface CriticVerdict {
  passed: boolean;
  evidence_score: number;
  rationale: string;
  follow_up_queries?: string[];
}

export interface FinalResearchReport {
  topic: string;
  executive_summary: string;
  findings: EvidenceFinding[];
  hypotheses: Hypothesis[];
  open_research_questions: string[];
  contradictions_or_gaps: string[];
  citation_verification: CitationVerificationReport;
  critic_verdict: CriticVerdict;
  sources_used?: unknown[];
  loop_count: number;
  evidence_score: number;
}

export interface JobSummary {
  id: string;
  topic: string;
  status: JobStatus;
  config: JobConfig;
  loop_count: number;
  evidence_score: number | null;
  total_tokens: number;
  estimated_cost_usd: string | number;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface JobDetail extends JobSummary {
  final_report: FinalResearchReport | null;
  sources: SourceItem[];
}

export interface JobListResponse {
  items: JobSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface ApproveSourcesResponse {
  job_id: string;
  status: JobStatus;
  approved_external_ids: string[];
  rejected_count: number;
  stream_url: string;
}

export interface JobEventListResponse {
  job_id: string;
  events: StreamEvent[];
}