import assert from "node:assert/strict";
import { describe, it } from "node:test";

import type { JobSummary, SourceItem, StreamEvent } from "../../types/synapse";
import {
  buildRetryJobInput,
  buildSourceIndex,
  computePipelineStages,
  formatPercent,
  formatScore,
  formatUsd,
  pickInitialJobId,
  summarizeStreamEvent,
} from "../formatters";

function makeJob(overrides: Partial<JobSummary> = {}): JobSummary {
  return {
    id: "job-1",
    topic: "Hybrid RAG evaluation",
    status: "failed",
    config: {
      max_loops: 1,
      max_papers_per_run: 4,
      critic_pass_threshold: 7.5,
      enable_hitl_review: true,
      allow_pdf_ingestion: false,
    },
    loop_count: 0,
    evidence_score: null,
    total_tokens: 0,
    estimated_cost_usd: 0,
    error_message: null,
    created_at: "2026-11-29T16:30:00Z",
    updated_at: "2026-11-29T16:30:00Z",
    ...overrides,
  };
}

describe("Phase 6 Part 2 - Workbench Formatters & Pipeline State", () => {
  it("formats cost, score, and citation integrity percentages cleanly", () => {
    assert.equal(formatUsd("0.000500"), "$0.0005");
    assert.equal(formatUsd(0), "$0.0000");
    assert.equal(formatScore(8.75), "8.8 / 10");
    assert.equal(formatScore(null), "—");
    assert.equal(formatPercent(0.954), "95%");
  });

  it("summarizes nested and flat worker telemetry payloads", () => {
    const critiqueEvent: StreamEvent = {
      id: "1700-0",
      job_id: "job-1",
      event_type: "critique_completed",
      payload: {
        loop: 0,
        payload: { evidence_score: 8.6, passed: true },
      },
      created_at: "2026-11-29T16:30:00Z",
    };

    const summary = summarizeStreamEvent(critiqueEvent);
    assert.match(summary, /8\.6\/10/);
    assert.match(summary, /PASSED/);
  });

  it("derives HITL review stage when paused after sources_fetched", () => {
    const events: StreamEvent[] = [
      {
        id: "1-0",
        job_id: "job-1",
        event_type: "plan_created",
        payload: {},
        created_at: "2026-11-29T16:30:00Z",
      },
      {
        id: "2-0",
        job_id: "job-1",
        event_type: "sources_fetched",
        payload: { total_sources: 4 },
        created_at: "2026-11-29T16:30:01Z",
      },
      {
        id: "3-0",
        job_id: "job-1",
        event_type: "awaiting_review",
        payload: { sources_count: 4 },
        created_at: "2026-11-29T16:30:02Z",
      },
    ];

    const stages = computePipelineStages("awaiting_review", events);
    assert.equal(stages[0].state, "done");
    assert.equal(stages[1].state, "done");
    assert.equal(stages[2].state, "review");
    assert.equal(stages[2].label, "3. HITL Review");
    assert.equal(stages[3].state, "pending");
  });

  it("indexes sources by external_id for citation lookup", () => {
    const sources: SourceItem[] = [
      {
        id: "s1",
        external_id: "arxiv:2601.00001",
        source_type: "arxiv",
        title: "Hybrid RAG Scaling",
        authors: ["A. Dev"],
        published_year: 2026,
        citation_count: 15,
        url: "https://arxiv.org/abs/2601.00001",
        pdf_url: null,
        abstract: null,
        parsed_full_text: false,
        approved_by_user: true,
        created_at: "2026-11-29T16:30:00Z",
      },
    ];

    const index = buildSourceIndex(sources);
    assert.equal(index.get("arxiv:2601.00001")?.title, "Hybrid RAG Scaling");
  });

  it("only auto-selects latest job on load when it is actively in progress", () => {
    assert.equal(pickInitialJobId([]), null);
    assert.equal(pickInitialJobId([makeJob({ status: "failed" })]), null);
    assert.equal(pickInitialJobId([makeJob({ status: "completed" })]), null);
    assert.equal(pickInitialJobId([makeJob({ id: "active-1", status: "running" })]), "active-1");
    assert.equal(
      pickInitialJobId([makeJob({ id: "review-1", status: "awaiting_review" })]),
      "review-1",
    );
  });

  it("builds retry job input preserving topic and original run settings", () => {
    const retry = buildRetryJobInput(makeJob());
    assert.equal(retry.topic, "Hybrid RAG evaluation");
    assert.equal(retry.max_loops, 1);
    assert.equal(retry.max_papers_per_run, 4);
    assert.equal(retry.critic_pass_threshold, 7.5);
    assert.equal(retry.enable_hitl_review, true);
    assert.equal(retry.allow_pdf_ingestion, false);
  });
});