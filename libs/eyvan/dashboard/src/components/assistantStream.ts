// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { AssistantConversationMessage, AssistantStreamEvent } from "../types";

export type ToolStatus = "running" | "ok" | "failed" | "interrupted";

export type TraceEntry =
  | { kind: "thinking"; text: string }
  | { kind: "narration"; text: string }
  | {
      kind: "tool";
      id: string;
      name: string;
      arguments: Record<string, unknown> | null;
      status: ToolStatus;
      summary?: string;
    };

export type AnswerStatus = "streaming" | "done" | "stopped" | "error";

export interface AssistantAnswer {
  kind: "assistant";
  id: string;
  content: string;
  trace: TraceEntry[];
  status: AnswerStatus;
  step?: number;
  maxSteps?: number;
  steps?: number;
  error?: string;
  model?: string;
}

export const streamingAnswer = (id: string, model?: string): AssistantAnswer => ({
  kind: "assistant",
  id,
  content: "",
  trace: [],
  status: "streaming",
  model,
});

const interruptTools = (trace: TraceEntry[]): TraceEntry[] =>
  trace.map((e): TraceEntry => (e.kind === "tool" && e.status === "running" ? { ...e, status: "interrupted" } : e));

export function finishAnswer(answer: AssistantAnswer, status: "stopped" | "error", error?: string): AssistantAnswer {
  return { ...answer, status, error: status === "error" ? error : undefined, trace: interruptTools(answer.trace) };
}

export function applyStreamEvent(answer: AssistantAnswer, event: AssistantStreamEvent): AssistantAnswer {
  switch (event.type) {
    case "start":
      return { ...answer, model: event.model ?? answer.model };
    case "step":
      return { ...answer, step: event.step, maxSteps: event.max_steps };
    case "thinking": {
      const last = answer.trace[answer.trace.length - 1];
      return {
        ...answer,
        trace:
          last?.kind === "thinking"
            ? [...answer.trace.slice(0, -1), { kind: "thinking", text: last.text + event.delta }]
            : [...answer.trace, { kind: "thinking", text: event.delta }],
      };
    }
    case "text":
      return { ...answer, content: answer.content + event.delta };
    case "tool_call": {
      const trace: TraceEntry[] = answer.content.trim()
        ? [...answer.trace, { kind: "narration", text: answer.content.trim() }]
        : [...answer.trace];
      const tool: TraceEntry = {
        kind: "tool",
        id: event.id,
        name: event.name,
        arguments: event.arguments ?? null,
        status: "running",
      };
      const known = trace.findIndex((e) => e.kind === "tool" && e.id === event.id);
      if (known >= 0) trace[known] = tool;
      else trace.push(tool);
      return { ...answer, content: "", trace };
    }
    case "tool_result": {
      const trace = [...answer.trace];
      let idx = trace.findIndex((e) => e.kind === "tool" && e.id === event.id);
      if (idx < 0) idx = trace.findIndex((e) => e.kind === "tool" && e.name === event.name && e.status === "running");
      const status: ToolStatus = event.ok ? "ok" : "failed";
      if (idx >= 0) {
        trace[idx] = { ...(trace[idx] as Extract<TraceEntry, { kind: "tool" }>), status, summary: event.summary };
      } else {
        trace.push({ kind: "tool", id: event.id, name: event.name, arguments: null, status, summary: event.summary });
      }
      return { ...answer, trace };
    }
    case "done":
      return {
        ...answer,
        status: "done",
        content: event.reply || answer.content,
        steps: event.steps,
        trace: interruptTools(answer.trace),
      };
    case "error":
      return finishAnswer(answer, "error", event.detail || "The assistant could not answer");
    default:
      return answer;
  }
}

const clip = (text: string, limit: number) => (text.length > limit ? `${text.slice(0, limit - 1)}…` : text);

export function argumentSummary(args: Record<string, unknown> | null | undefined, limit = 80): string {
  if (!args) return "";
  return clip(
    Object.entries(args)
      .map(([k, v]) => `${k}=${clip((typeof v === "string" ? v : JSON.stringify(v)) ?? "null", 32)}`)
      .join(" "),
    limit,
  );
}

export const toolCount = (answer: AssistantAnswer) => answer.trace.filter((e) => e.kind === "tool").length;

const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? "" : "s"}`;

export function traceLabel(answer: AssistantAnswer): string {
  const tools = toolCount(answer);
  const head = tools ? `Used ${plural(tools, "tool")}` : "Show reasoning";
  return answer.steps ? `${head} · ${plural(answer.steps, "step")}` : head;
}

export function answerFromSaved(message: AssistantConversationMessage): AssistantAnswer {
  return {
    kind: "assistant",
    id: message.id,
    content: message.content,
    status: "done",
    model: message.model ?? undefined,
    trace: (message.trace ?? [])
      .filter((e) => e.type === "tool")
      .map(
        (e, i): TraceEntry => ({
          kind: "tool",
          id: `${message.id}-tool-${i}`,
          name: e.name,
          arguments: e.arguments ?? null,
          status: e.ok ? "ok" : "failed",
          summary: e.summary,
        }),
      ),
  };
}
