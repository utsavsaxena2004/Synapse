import type {
  ApproveSourcesResponse,
  CreateJobInput,
  JobCreateResponse,
  JobDetail,
  JobEventListResponse,
  JobListResponse,
  JobStatus,
} from "../types/synapse";

export class SynapseApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail || `Request failed with HTTP ${status}`);
    this.name = "SynapseApiError";
    this.status = status;
    this.detail = detail;
  }
}

export function resolveApiBaseUrl(overrideBaseUrl?: string): string {
  const raw =
    overrideBaseUrl ??
    (typeof process !== "undefined" ? process.env.NEXT_PUBLIC_API_BASE_URL : "") ??
    "";
  return raw.trim().replace(/\/+$/, "");
}

export function buildJobStreamUrl(
  jobId: string,
  options?: { lastEventId?: string | null; baseUrl?: string },
): string {
  const base = resolveApiBaseUrl(options?.baseUrl);
  const path = `/api/v1/jobs/${encodeURIComponent(jobId)}/stream`;
  const url = base ? `${base}${path}` : path;
  const cursor = options?.lastEventId?.trim();
  if (!cursor) {
    return url;
  }
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}last_event_id=${encodeURIComponent(cursor)}`;
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
  baseUrl?: string,
): Promise<T> {
  const base = resolveApiBaseUrl(baseUrl);
  const target = base ? `${base}${path}` : path;

  const response = await fetch(target, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init.headers ?? {}),
    },
    cache: "no-store",
  });

  if (!response.ok) {
    let detail = response.statusText || `HTTP ${response.status}`;
    try {
      const errBody = (await response.json()) as { detail?: unknown };
      if (typeof errBody.detail === "string") {
        detail = errBody.detail;
      } else if (errBody.detail !== undefined) {
        detail = JSON.stringify(errBody.detail);
      }
    } catch {
      // Keep statusText fallback when response body is not JSON
    }
    throw new SynapseApiError(response.status, detail);
  }

  return (await response.json()) as T;
}

export function createJob(
  input: CreateJobInput,
  baseUrl?: string,
): Promise<JobCreateResponse> {
  return requestJson<JobCreateResponse>(
    "/api/v1/jobs",
    {
      method: "POST",
      body: JSON.stringify(input),
    },
    baseUrl,
  );
}

export function listJobs(
  options?: { status?: JobStatus; limit?: number; offset?: number; baseUrl?: string },
): Promise<JobListResponse> {
  const params = new URLSearchParams();
  if (options?.status) params.set("status", options.status);
  if (typeof options?.limit === "number") params.set("limit", String(options.limit));
  if (typeof options?.offset === "number") params.set("offset", String(options.offset));
  const query = params.toString();
  return requestJson<JobListResponse>(
    query ? `/api/v1/jobs?${query}` : "/api/v1/jobs",
    { method: "GET" },
    options?.baseUrl,
  );
}

export function getJob(jobId: string, baseUrl?: string): Promise<JobDetail> {
  return requestJson<JobDetail>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}`,
    { method: "GET" },
    baseUrl,
  );
}

export function listJobEvents(
  jobId: string,
  options?: { lastEventId?: string | null; limit?: number; baseUrl?: string },
): Promise<JobEventListResponse> {
  const params = new URLSearchParams();
  if (options?.lastEventId?.trim()) {
    params.set("last_event_id", options.lastEventId.trim());
  }
  if (typeof options?.limit === "number") {
    params.set("limit", String(options.limit));
  }
  const query = params.toString();
  return requestJson<JobEventListResponse>(
    query
      ? `/api/v1/jobs/${encodeURIComponent(jobId)}/events?${query}`
      : `/api/v1/jobs/${encodeURIComponent(jobId)}/events`,
    { method: "GET" },
    options?.baseUrl,
  );
}

export function approveSources(
  jobId: string,
  approvedExternalIds: string[],
  baseUrl?: string,
): Promise<ApproveSourcesResponse> {
  return requestJson<ApproveSourcesResponse>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/approve-sources`,
    {
      method: "POST",
      body: JSON.stringify({ approved_external_ids: approvedExternalIds }),
    },
    baseUrl,
  );
}