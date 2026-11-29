"use client";

import { Activity, RefreshCw } from "lucide-react";
import { useEffect, useRef } from "react";

import type { StreamConnectionState } from "@/hooks/useJobStream";
import {
  computePipelineStages,
  formatTimestamp,
  summarizeStreamEvent,
} from "@/lib/formatters";
import type { JobStatus, StreamEvent } from "@/types/synapse";

interface LiveEventTimelineProps {
  jobStatus: JobStatus;
  events: StreamEvent[];
  lastEventId: string | null;
  connectionState: StreamConnectionState;
  streamError: string | null;
  onReconnect: () => void;
}

export function LiveEventTimeline({
  jobStatus,
  events,
  lastEventId,
  connectionState,
  streamError,
  onReconnect,
}: LiveEventTimelineProps) {
  const stages = computePipelineStages(jobStatus, events);
  const feedRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = feedRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [events.length]);

  return (
    <section className="card">
      <div className="card-header">
        <h2 className="card-title">
          <Activity size={16} color="#22d3ee" />
          Live Execution Pipeline &amp; SSE Stream
        </h2>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span className="badge badge-queued">SSE: {connectionState}</span>
          {lastEventId && (
            <span className="event-id" title="Active Redis Stream Last-Event-ID cursor">
              cursor: {lastEventId}
            </span>
          )}
          {(connectionState === "reconnecting" || connectionState === "failed") && (
            <button type="button" className="btn btn-ghost" onClick={onReconnect}>
              <RefreshCw size={12} />
              Reconnect
            </button>
          )}
        </div>
      </div>

      <div className="stage-bar">
        {stages.map((stage) => (
          <div
            key={stage.id}
            className={`stage-pill ${
              stage.state === "done"
                ? "stage-pill-done"
                : stage.state === "active"
                  ? "stage-pill-active"
                  : stage.state === "review"
                    ? "stage-pill-review"
                    : ""
            }`}
          >
            {stage.label}
          </div>
        ))}
      </div>

      {streamError && (
        <div className="error-banner" style={{ marginBottom: 12 }}>
          {streamError}
        </div>
      )}

      {events.length === 0 ? (
        <p className="muted" style={{ margin: 0 }}>
          Waiting for worker telemetry events...
        </p>
      ) : (
        <div ref={feedRef} className="event-feed">
          {events.map((event) => (
            <div key={event.id} className="event-row">
              <div className="event-type">{event.event_type}</div>
              <div className="event-summary">{summarizeStreamEvent(event)}</div>
              <div className="event-id">{formatTimestamp(event.created_at)}</div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}