import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { buildJobStreamUrl } from "../../lib/api";
import { normalizeSseMessage, parseSseBuffer } from "../useJobStream";

describe("Phase 6 Part 1 - API URLs & SSE Stream Parser", () => {
  it("builds stream URL with and without last_event_id cursor", () => {
    const plain = buildJobStreamUrl("job-123", { baseUrl: "http://localhost:8000/" });
    assert.equal(plain, "http://localhost:8000/api/v1/jobs/job-123/stream");

    const resumed = buildJobStreamUrl("job-123", {
      baseUrl: "http://localhost:8000",
      lastEventId: "1732890000000-0",
    });
    assert.equal(
      resumed,
      "http://localhost:8000/api/v1/jobs/job-123/stream?last_event_id=1732890000000-0",
    );
  });

  it("parses complete SSE frames, ignores heartbeats, and keeps partial tail", () => {
    const raw = [
      ": heartbeat\n\n",
      'id: 100-0\nevent: job_started\ndata: {"id":"100-0","job_id":"j1","event_type":"job_started","payload":{"step":1},"created_at":"2026-11-29T16:00:00Z"}\n\n',
      'id: 101-0\nevent: awaiting_review\ndata: {"id":"101-0","job_id":"j1","event_type":"awaiting_review","payload":{"sources_count":3},"created_at":"2026-11-29T16:00:02Z"}',
    ].join("");

    const { messages, remainder } = parseSseBuffer(raw);
    assert.equal(messages.length, 1);
    assert.equal(messages[0].id, "100-0");
    assert.equal(messages[0].event, "job_started");
    assert.ok(remainder.includes("101-0"));

    const completed = parseSseBuffer(`${remainder}\n\n`);
    assert.equal(completed.messages.length, 1);
    assert.equal(completed.remainder, "");

    const norm = normalizeSseMessage(completed.messages[0], "j1");
    assert.ok(norm);
    assert.equal(norm.id, "101-0");
    assert.equal(norm.event_type, "awaiting_review");
    assert.equal(norm.payload.sources_count, 3);
  });

  it("returns null for malformed JSON payloads", () => {
    const norm = normalizeSseMessage(
      { id: "bad-1", event: "job_failed", data: "{not-json" },
      "j1",
    );
    assert.equal(norm, null);
  });
});