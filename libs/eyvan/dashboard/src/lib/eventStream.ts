// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

export class EventStreamHttpError extends Error {
  constructor(
    message: string,
    public readonly status: number,
    public readonly detail = "",
  ) {
    super(message);
    this.name = "EventStreamHttpError";
  }
}

export interface StreamEvent {
  id?: string;
  event: string;
  data: unknown;
}

export interface EventStreamOptions {
  url: string;
  headers: Record<string, string> | (() => Record<string, string>);
  signal: AbortSignal;
  onEvent: (event: StreamEvent) => void;
  onConnectionChange?: (connected: boolean) => void;
  fetchImpl?: typeof fetch;
  delay?: (ms: number) => Promise<void>;
}

const BACKOFF_MS = [1_000, 2_000, 5_000, 10_000, 30_000];
const sleep = (ms: number) => new Promise<void>((resolve) => void globalThis.setTimeout(resolve, ms));

export function splitFrames(buffer: string): { frames: string[]; rest: string } {
  const parts = buffer.replace(/\r\n/g, "\n").split("\n\n");
  const rest = parts.pop() ?? "";
  return { frames: parts.filter((part) => part.trim() !== ""), rest };
}

export function parseFrame(frame: string): StreamEvent | undefined {
  let id: string | undefined;
  let event = "message";
  const dataLines: string[] = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith(":")) continue;
    const sep = line.indexOf(":");
    const field = sep === -1 ? line : line.slice(0, sep);
    const value = sep === -1 ? "" : line.slice(sep + 1).replace(/^ /, "");
    if (field === "id") id = value;
    else if (field === "event") event = value;
    else if (field === "data") dataLines.push(value);
  }
  try {
    return { id, event, data: JSON.parse(dataLines.join("\n")) };
  } catch {
    return undefined;
  }
}

export async function followEventStream(options: EventStreamOptions): Promise<void> {
  const { url, headers, signal, onEvent, onConnectionChange } = options;
  const doFetch = options.fetchImpl ?? globalThis.fetch;
  const pause = options.delay ?? sleep;
  let lastEventId: string | undefined;
  let failures = 0;

  while (!signal.aborted) {
    try {
      const response = await doFetch(url, {
        headers: {
          ...(typeof headers === "function" ? headers() : headers),
          Accept: "text/event-stream",
          ...(lastEventId === undefined ? {} : { "Last-Event-ID": lastEventId }),
        },
        signal,
      });
      if (!response.ok) {
        let detail = "";
        try {
          const payload = (await response.json()) as { detail?: unknown };
          if (typeof payload.detail === "string") detail = payload.detail;
        } catch {
          // Non-JSON error bodies still carry HTTP status.
        }
        throw new EventStreamHttpError(
          `event stream returned ${response.status}${detail ? `: ${detail}` : ""}`,
          response.status,
          detail,
        );
      }
      if (response.body === null) throw new Error("event stream returned no response body");
      failures = 0;
      onConnectionChange?.(true);
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const { frames, rest } = splitFrames(buffer);
        buffer = rest;
        for (const frame of frames) {
          const decoded = parseFrame(frame);
          if (!decoded) continue;
          if (decoded.id !== undefined) lastEventId = decoded.id;
          onEvent(decoded);
        }
      }
    } catch (error) {
      if (signal.aborted) break;
      if (error instanceof EventStreamHttpError && (error.status === 401 || error.status === 403)) {
        onConnectionChange?.(false);
        throw error;
      }
    }
    onConnectionChange?.(false);
    if (signal.aborted) break;
    await pause(BACKOFF_MS[Math.min(failures++, BACKOFF_MS.length - 1)]);
  }
  onConnectionChange?.(false);
}
