// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useState } from "react";

import { AssistantMarkdown } from "./AssistantMarkdown";
import { argumentSummary, traceLabel, type AssistantAnswer, type ToolStatus, type TraceEntry } from "./assistantStream";
import * as U from "./ui";

const STATUS_WORD: Record<ToolStatus, string> = {
  running: "running",
  ok: "succeeded",
  failed: "failed",
  interrupted: "interrupted",
};
const STATUS_ICON: Record<Exclude<ToolStatus, "running">, Ic.LucideIcon> = {
  ok: Ic.CircleCheck,
  failed: Ic.CircleX,
  interrupted: Ic.CircleMinus,
};

function ToolRow({ entry }: { entry: Extract<TraceEntry, { kind: "tool" }> }) {
  const [open, setOpen] = useState(false);
  const args = argumentSummary(entry.arguments);
  return (
    <li className={`dock-tool-row dock-tool-row-${entry.status}`}>
      <button
        className="dock-tool-head"
        type="button"
        aria-expanded={open}
        aria-label={`Tool ${entry.name}: ${STATUS_WORD[entry.status]}`}
        title={args || entry.name}
        onClick={() => setOpen((v) => !v)}
      >
        <span className="dock-tool-status" aria-hidden="true">
          {entry.status === "running" ? U.ico(Ic.LoaderCircle, 14, "spin") : U.ico(STATUS_ICON[entry.status], 14)}
        </span>
        <code className="dock-tool-name">{entry.name}</code>
        {args && <span className="dock-tool-args">{args}</span>}
        {U.ico(Ic.ChevronRight, 12, "dock-tool-chevron")}
      </button>
      {open && (
        <dl className="dock-tool-detail">
          <dt className="dock-tool-detail-label">Arguments</dt>
          <dd>
            <pre>{entry.arguments ? JSON.stringify(entry.arguments, null, 2) : "none"}</pre>
          </dd>
          <dt className="dock-tool-detail-label">Result</dt>
          <dd>
            <p>{entry.summary || (entry.status === "running" ? "Running…" : "No result was reported.")}</p>
          </dd>
        </dl>
      )}
    </li>
  );
}

function ThinkingBlock({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  return (
    <li className="dock-thinking">
      <button type="button" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
        <span className="dock-tool-status" aria-hidden="true">
          {U.ico(Ic.Brain, 14)}
        </span>
        <span className="dock-thinking-label">Thinking</span>
        {U.ico(Ic.ChevronRight, 12, "dock-tool-chevron")}
      </button>
      {open && <p>{text}</p>}
    </li>
  );
}

const TraceList = ({ answer }: { answer: AssistantAnswer }) => (
  <ul className="dock-trace" aria-label="Assistant steps">
    {answer.trace.map((e, i) =>
      e.kind === "tool" ? (
        <ToolRow key={`tool-${e.id}-${i}`} entry={e} />
      ) : e.kind === "thinking" ? (
        <ThinkingBlock key={`thinking-${i}`} text={e.text} />
      ) : (
        <li key={`narration-${i}`} className="dock-narration">
          <AssistantMarkdown text={e.text} />
        </li>
      ),
    )}
  </ul>
);

export function AnswerView({ answer }: { answer: AssistantAnswer }) {
  const [expanded, setExpanded] = useState(false);
  const streaming = answer.status === "streaming";
  const content = answer.content || (answer.status === "done" ? "(no answer)" : "");
  return (
    <div
      className={U.cx("dock-message dock-message-assistant", streaming && "dock-answer-streaming")}
      data-testid="assistant-answer"
      aria-busy={streaming}
    >
      <span className="dock-role">Assistant</span>
      {streaming && (
        <div className="dock-step" role="status">
          {U.ico(Ic.LoaderCircle, 12, "spin")}
          <span>{answer.step ? `Step ${answer.step}/${answer.maxSteps ?? "?"}` : "Working…"}</span>
        </div>
      )}
      {answer.trace.length > 0 &&
        (streaming ? (
          <TraceList answer={answer} />
        ) : (
          <>
            <button
              className="dock-trace-toggle"
              type="button"
              aria-expanded={expanded}
              onClick={() => setExpanded((v) => !v)}
            >
              {U.ico(Ic.ChevronRight, 12, "dock-tool-chevron")}
              {traceLabel(answer)}
            </button>
            {expanded && <TraceList answer={answer} />}
          </>
        ))}
      {content && <AssistantMarkdown text={content} />}
      {answer.status === "stopped" && <span className="dock-answer-note">Stopped</span>}
      {answer.status === "error" && (
        <div className="dock-inline-error" role="alert">
          {U.ico(Ic.AlertTriangle, 14)}
          <span>{answer.error}</span>
        </div>
      )}
    </div>
  );
}
