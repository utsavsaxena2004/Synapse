"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { buildJobStreamUrl } from "../lib/api";
import type { StreamEvent } from "../types/synapse";

export type StreamConnectionState =
  | "idle"
  | "connecting"
  | "streaming"
  | "paused_review"
  | "completed"
  | "failed"
  | "reconnecting";

export const TERMINAL_STREAM_EVENTS = new Set<string>([
  "job_completed",
  "job_failed",
]);

export const PAUSE_STREAM_EVENTS = new Set<string>(["awaiting_review"]);

export interface ParsedSseMessage {
  id: string;
  event: string;
  data: string;
}

/**
 * Parse raw SSE chunks into complete frames, leaving any trailing partial frame in `remainder`.
 */
export function parseSseBuffer(buffer: string): {
  messages: ParsedSseMessage[];
  remainder: string;
} {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const parts = normalized.split("\n\n");
  const remainder = parts.pop() ?? "";
  const messages: ParsedSseMessage[] = [];

  for (const rawBlock of parts) {
    const trimmed = rawBlock.trim();
    if (!trimmed) continue;

    let id = "";
    let event = "message";
    const dataLines: string[] = [];

    for (const line of rawBlock.split("\n")) {
      if (!line || line.startsWith(":")) continue;
      const colonIdx = line.indexOf(":");
      const field = colonIdx === -1 ? line : line.slice(0, colonIdx);
      let value = colonIdx === -1 ? "" : line.slice(colonIdx + 1);
      if (value.startsWith(" ")) value = value.slice(1);

      if (field === "id") {
        id = value;
      } else if (field === "event") {
        event = value || "message";
      } else if (field === "data") {
        dataLines.push(value);
      }
    }

    if (dataLines.length > 0) {
      messages.push({
        id,
        event,
        data: dataLines.join("\n"),
      });
    }
  }

  return { messages, remainder };
}

export function normalizeSseMessage(
  msg: ParsedSseMessage,
  fallbackJobId: string,
): StreamEvent | null {
  try {
    const parsed = JSON.parse(msg.data) as Partial<StreamEvent>;
    const eventId = (typeof parsed.id === "string" && parsed.id) || msg.id;
    if (!eventId) return null;

    const eventType =
      (typeof parsed.event_type === "string" && parsed.event_type) || msg.event;
    const rawPayload = parsed.payload;
    const payload =
      rawPayload && typeof rawPayload === "object" && !Array.isArray(rawPayload)
        ? (rawPayload as Record<string, unknown>)
        : {};

    return {
      id: eventId,
      job_id:
        (typeof parsed.job_id === "string" && parsed.job_id) || fallbackJobId,
      event_type: eventType,
      payload,
      created_at:
        (typeof parsed.created_at === "string" && parsed.created_at) ||
        new Date().toISOString(),
    };
  } catch {
    return null;
  }
}

export interface UseJobStreamOptions {
  jobId: string | null;
  enabled?: boolean;
  initialEvents?: StreamEvent[];
  initialLastEventId?: string | null;
  baseUrl?: string;
  reconnectDelayMs?: number;
  maxReconnectAttempts?: number;
  onEvent?: (event: StreamEvent) => void;
}

export interface UseJobStreamResult {
  events: StreamEvent[];
  lastEventId: string | null;
  connectionState: StreamConnectionState;
  error: string | null;
  reconnect: () => void;
  reset: () => void;
}

export function useJobStream({
  jobId,
  enabled = true,
  initialEvents = [],
  initialLastEventId = null,
  baseUrl,
  reconnectDelayMs = 1000,
  maxReconnectAttempts = 5,
  onEvent,
}: UseJobStreamOptions): UseJobStreamResult {
  const [events, setEvents] = useState<StreamEvent[]>(initialEvents);
  const [lastEventId, setLastEventId] = useState<string | null>(initialLastEventId);
  const [connectionState, setConnectionState] =
    useState<StreamConnectionState>("idle");
  const [error, setError] = useState<string | null>(null);
  const [attemptCounter, setAttemptCounter] = useState<number>(0);

  const seenIdsRef = useRef<Set<string>>(new Set(initialEvents.map((e) => e.id)));
  const lastEventIdRef = useRef<string | null>(initialLastEventId);
  const onEventRef = useRef<typeof onEvent>(onEvent);
  onEventRef.current = onEvent;

  useEffect(() => {
    seenIdsRef.current = new Set(initialEvents.map((e) => e.id));
    setEvents(initialEvents);
  }, [jobId, initialEvents]);

  useEffect(() => {
    lastEventIdRef.current = initialLastEventId;
    setLastEventId(initialLastEventId);
  }, [jobId, initialLastEventId]);

  const reconnect = useCallback(() => {
    setError(null);
    setAttemptCounter((c) => c + 1);
  }, []);

  const reset = useCallback(() => {
    seenIdsRef.current.clear();
    lastEventIdRef.current = null;
    setEvents([]);
    setLastEventId(null);
    setError(null);
    setConnectionState("idle");
  }, []);

  useEffect(() => {
    if (!jobId || !enabled) {
      setConnectionState("idle");
      return;
    }

    const activeJobId = jobId;
    const controller = new AbortController();
    let disposed = false;
    let reachedStopState = false;

    const appendEvent = (ev: StreamEvent): "continue" | "pause" | "terminal" => {
      if (!seenIdsRef.current.has(ev.id)) {
        seenIdsRef.current.add(ev.id);
        setEvents((prev) => [...prev, ev]);
      }
      lastEventIdRef.current = ev.id;
      setLastEventId(ev.id);
      onEventRef.current?.(ev);

      if (ev.event_type === "job_failed") {
        reachedStopState = true;
        setConnectionState("failed");
        return "terminal";
      }
      if (TERMINAL_STREAM_EVENTS.has(ev.event_type)) {
        reachedStopState = true;
        setConnectionState("completed");
        return "terminal";
      }
      if (PAUSE_STREAM_EVENTS.has(ev.event_type)) {
        reachedStopState = true;
        setConnectionState("paused_review");
        return "pause";
      }
      setConnectionState("streaming");
      return "continue";
    };

    async function runStreamLoop(): Promise<void> {
      let retries = 0;

      while (!disposed && !reachedStopState) {
        setConnectionState(retries === 0 ? "connecting" : "reconnecting");
        const url = buildJobStreamUrl(activeJobId, {
          lastEventId: lastEventIdRef.current,
          baseUrl,
        });

        try {
          const response = await fetch(url, {
            method: "GET",
            headers: {
              Accept: "text/event-stream",
              ...(lastEventIdRef.current
                ? { "Last-Event-ID": lastEventIdRef.current }
                : {}),
            },
            signal: controller.signal,
            cache: "no-store",
          });

          if (!response.ok) {
            throw new Error(`SSE stream failed with HTTP ${response.status}`);
          }
          if (!response.body) {
            throw new Error("SSE response body is empty");
          }

          setError(null);
          setConnectionState("streaming");

          const reader = response.body.getReader();
          const decoder = new TextDecoder();
          let buffer = "";

          while (!disposed) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const { messages, remainder } = parseSseBuffer(buffer);
            buffer = remainder;

            for (const msg of messages) {
              const normalized = normalizeSseMessage(msg, activeJobId);
              if (!normalized) continue;
              const action = appendEvent(normalized);
              if (action === "terminal" || action === "pause") {
                return;
              }
            }
          }

          if (disposed || reachedStopState) {
            return;
          }

          retries += 1;
          if (retries > maxReconnectAttempts) {
            setError("SSE stream disconnected before job finished.");
            setConnectionState("failed");
            return;
          }
          await new Promise((r) => setTimeout(r, reconnectDelayMs));
        } catch (err: unknown) {
          if (disposed || controller.signal.aborted) {
            return;
          }
          const message =
            err instanceof Error ? err.message : "SSE connection error";
          retries += 1;
          if (retries > maxReconnectAttempts) {
            setError(message);
            setConnectionState("failed");
            return;
          }
          setError(message);
          setConnectionState("reconnecting");
          await new Promise((r) => setTimeout(r, reconnectDelayMs));
        }
      }
    }

    void runStreamLoop();

    return () => {
      disposed = true;
      controller.abort();
    };
  }, [jobId, enabled, baseUrl, reconnectDelayMs, maxReconnectAttempts, attemptCounter]);

  return {
    events,
    lastEventId,
    connectionState,
    error,
    reconnect,
    reset,
  };
}