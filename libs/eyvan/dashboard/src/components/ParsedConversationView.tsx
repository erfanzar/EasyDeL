// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  AlertTriangle,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  FileText,
  Layers,
  Terminal,
  Wrench,
} from "lucide-react";
import { useState } from "react";
import { copyTextToClipboard } from "../lib/clipboard";
import {
  cleanHeadline,
  type ChatRole,
  type ParsedBlock,
  type ParsedMessage,
  type ParsedPrompt,
  type ParsedResponse,
  type ParsedToolDef,
  type ParsedTurn,
} from "../lib/completionParser";
import { AssistantMarkdown } from "./AssistantMarkdown";

const FORMAT_LABELS: Record<ParsedPrompt["format"], string> = {
  openai_json: "OpenAI JSON",
  chatml: "ChatML",
  llama3: "Llama 3",
  gemma: "Gemma",
  role_transcript: "Chat transcript",
  plain: "Plain text",
};

const ROLE_LABELS: Record<ChatRole, string> = {
  system: "System",
  developer: "Developer",
  user: "User",
  assistant: "Assistant",
  tool: "Tool",
  function: "Function",
};

function CopyChip({ text, label = "Copy" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      className="parsed-copy-btn"
      aria-label={copied ? "Copied" : label}
      title={label}
      onClick={(event) => {
        event.stopPropagation();
        void copyTextToClipboard(text).then((ok) => {
          if (!ok) return;
          setCopied(true);
          globalThis.setTimeout(() => setCopied(false), 1600);
        });
      }}
    >
      {copied ? <Check size={11} aria-hidden="true" /> : <Copy size={11} aria-hidden="true" />}
      <span>{copied ? "Copied" : label}</span>
    </button>
  );
}

function ThinkingBlock({
  text,
  truncated,
  defaultOpen,
}: {
  text: string;
  truncated?: boolean;
  defaultOpen: boolean;
}) {
  const [localOpen, setLocalOpen] = useState<boolean | null>(null);
  const open = localOpen ?? defaultOpen;
  const wordCount = text.trim() ? text.trim().split(/\s+/).length : 0;
  const preview = cleanHeadline(text, 120);

  return (
    <div className={`parsed-block parsed-thinking${truncated ? " parsed-thinking-truncated" : ""}`}>
      <button
        type="button"
        className="parsed-block-toggle"
        aria-expanded={open}
        onClick={() => setLocalOpen(!open)}
      >
        {open ? <ChevronDown size={13} aria-hidden="true" /> : <ChevronRight size={13} aria-hidden="true" />}
        <Brain size={13} aria-hidden="true" className="parsed-icon-muted" />
        <span className="parsed-block-title">Thinking</span>
        <span className="parsed-block-meta">
          {wordCount.toLocaleString()} {wordCount === 1 ? "word" : "words"} · {text.length.toLocaleString()} chars
        </span>
        {truncated && <span className="truncated-badge">truncated</span>}
        {!open && preview && <span className="parsed-block-preview">{preview}</span>}
      </button>
      {open && (
        <div className="parsed-thinking-body">
          <pre className="parsed-thinking-pre">{text || "(empty thinking block)"}</pre>
        </div>
      )}
    </div>
  );
}

function ToolCallBlock({ block }: { block: Extract<ParsedBlock, { kind: "tool_call" }> }) {
  const inlineParams = block.params.filter((p) => !p.value.includes("\n") && p.value.length <= 72);
  const codeParams = block.params.filter((p) => p.value.includes("\n") || p.value.length > 72);
  const [expandedLong, setExpandedLong] = useState<Record<string, boolean>>({});

  return (
    <div className="parsed-block parsed-tool-call">
      <div className="parsed-tool-head">
        <div className="parsed-tool-head-left">
          <Wrench size={12} aria-hidden="true" className="parsed-icon-accent" />
          <span className="parsed-tool-name">{block.name}</span>
          {block.callId && <span className="parsed-block-meta monospace">{block.callId}</span>}
          {block.truncated && <span className="truncated-badge">truncated</span>}
        </div>
        {block.params.length === 1 && <CopyChip text={block.params[0].value} label="Copy arg" />}
        {block.params.length === 0 && block.rawArgs && <CopyChip text={block.rawArgs} label="Copy args" />}
      </div>
      {inlineParams.length > 0 && (
        <div className="parsed-tool-kv-row">
          {inlineParams.map((param, idx) => (
            <span key={`${param.key}-${idx}`} className="parsed-tool-kv-chip">
              <span className="parsed-tool-kv-key">{param.key}</span>
              <code className="parsed-tool-kv-val">{param.value}</code>
            </span>
          ))}
        </div>
      )}
      {codeParams.map((param, idx) => {
        const lines = param.value.split("\n");
        const isLong = lines.length > 18 || param.value.length > 1400;
        const expanded = Boolean(expandedLong[`${param.key}-${idx}`]);
        const shown = isLong && !expanded ? lines.slice(0, 14).join("\n") : param.value;
        return (
          <div key={`${param.key}-${idx}`} className="parsed-tool-param-block">
            <div className="parsed-tool-param-bar">
              <span className="parsed-tool-kv-key">{param.key}</span>
              <div className="parsed-tool-param-actions">
                {isLong && (
                  <button
                    type="button"
                    className="parsed-inline-link"
                    onClick={() =>
                      setExpandedLong((prev) => ({ ...prev, [`${param.key}-${idx}`]: !expanded }))
                    }
                  >
                    {expanded ? "Collapse" : `Show all ${lines.length} lines`}
                  </button>
                )}
                <CopyChip text={param.value} label="Copy" />
              </div>
            </div>
            <pre className="parsed-code-pre">
              <code>{shown}</code>
            </pre>
          </div>
        );
      })}
      {block.rawArgs && (
        <pre className="parsed-code-pre">
          <code>{block.rawArgs}</code>
        </pre>
      )}
    </div>
  );
}

function ToolResponseBlock({ block }: { block: Extract<ParsedBlock, { kind: "tool_response" }> }) {
  const fullDisplay =
    block.stdout !== undefined || block.stderr !== undefined
      ? [
          block.stdout !== undefined ? block.stdout : "",
          block.stderr ? `--- stderr ---\n${block.stderr}` : "",
        ]
          .filter(Boolean)
          .join("\n")
      : block.body;
  const lineCount = fullDisplay ? fullDisplay.split("\n").length : 0;
  const isLong = lineCount > 10 || fullDisplay.length > 800;
  const [expanded, setExpanded] = useState(!isLong);

  const previewText =
    isLong && !expanded
      ? fullDisplay.split("\n").slice(0, 6).join("\n") + (lineCount > 6 ? "\n…" : "")
      : fullDisplay;

  return (
    <div className="parsed-block parsed-tool-response">
      <div className="parsed-tool-head">
        <button
          type="button"
          className="parsed-block-toggle parsed-tool-resp-toggle"
          aria-expanded={expanded}
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? <ChevronDown size={13} aria-hidden="true" /> : <ChevronRight size={13} aria-hidden="true" />}
          <Terminal size={12} aria-hidden="true" className="parsed-icon-muted" />
          <span className="parsed-block-title">{block.toolName ? `${block.toolName} output` : "Tool output"}</span>
          {block.exitCode !== null && block.exitCode !== undefined && (
            <span className={`parsed-exit-badge${block.exitCode === 0 ? " parsed-exit-ok" : " parsed-exit-err"}`}>
              exit {block.exitCode}
            </span>
          )}
          <span className="parsed-block-meta">
            {lineCount.toLocaleString()} {lineCount === 1 ? "line" : "lines"}
          </span>
        </button>
        {fullDisplay && <CopyChip text={fullDisplay} label="Copy" />}
      </div>
      {expanded ? (
        <div className="parsed-tool-resp-body">
          {block.stdout !== undefined && (
            <pre className="parsed-code-pre parsed-obs-pre">
              <code>{block.stdout || "(empty stdout)"}</code>
            </pre>
          )}
          {block.stderr && (
            <div className="parsed-stderr-section">
              <span className="parsed-stderr-label">stderr</span>
              <pre className="parsed-code-pre parsed-obs-pre parsed-stderr-pre">
                <code>{block.stderr}</code>
              </pre>
            </div>
          )}
          {block.stdout === undefined && !block.stderr && (
            <pre className="parsed-code-pre parsed-obs-pre">
              <code>{block.body || "(empty output)"}</code>
            </pre>
          )}
        </div>
      ) : (
        previewText && (
          <pre className="parsed-code-pre parsed-obs-preview">
            <code>{previewText}</code>
          </pre>
        )
      )}
    </div>
  );
}

export function ParsedBlocksList({
  blocks,
  showThinking,
}: {
  blocks: ParsedBlock[];
  showThinking: boolean;
}) {
  if (!blocks.length) {
    return <p className="parsed-empty-note">(empty)</p>;
  }
  return (
    <div className="parsed-blocks-stack">
      {blocks.map((block, index) => {
        switch (block.kind) {
          case "thinking":
            return (
              <ThinkingBlock
                key={`think-${index}-${showThinking ? "1" : "0"}`}
                text={block.text}
                truncated={block.truncated}
                defaultOpen={showThinking}
              />
            );
          case "tool_call":
            return <ToolCallBlock key={`call-${index}`} block={block} />;
          case "tool_response":
            return <ToolResponseBlock key={`resp-${index}`} block={block} />;
          case "sentinel":
            return (
              <div
                key={`sent-${index}`}
                className={`parsed-sentinel${block.tone === "error" ? " parsed-sentinel-error" : ""}`}
                role={block.tone === "error" ? "status" : undefined}
              >
                {block.tone === "error" && <AlertTriangle size={13} aria-hidden="true" />}
                <span>{block.label}</span>
              </div>
            );
          case "text":
            return (
              <div key={`text-${index}`} className="parsed-prose">
                <AssistantMarkdown text={block.text} />
              </div>
            );
        }
      })}
    </div>
  );
}

function TurnCard({
  turn,
  showThinking,
  defaultOpen,
}: {
  turn: ParsedTurn;
  showThinking: boolean;
  defaultOpen: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const toolNames = turn.actionBlocks
    .filter((b): b is Extract<ParsedBlock, { kind: "tool_call" }> => b.kind === "tool_call")
    .map((b) => b.name);
  const hasFinalProse = turn.actionBlocks.some((b) => b.kind === "text" && b.text.trim().length > 0);
  const rewardNum = turn.reward !== null ? Number(turn.reward) : Number.NaN;
  const rewardTone =
    Number.isFinite(rewardNum) && rewardNum > 0
      ? "parsed-reward-pos"
      : Number.isFinite(rewardNum) && rewardNum < 0
        ? "parsed-reward-neg"
        : "";

  return (
    <div className="parsed-turn-card">
      <button
        type="button"
        className="parsed-turn-head"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        <span className="parsed-turn-head-left">
          {open ? <ChevronDown size={13} aria-hidden="true" /> : <ChevronRight size={13} aria-hidden="true" />}
          <strong className="parsed-turn-label">Turn {turn.turnIndex}</strong>
          {turn.reward !== null && (
            <span className={`parsed-turn-reward ${rewardTone}`}>r={turn.reward}</span>
          )}
          {toolNames.length > 0 && (
            <span className="parsed-turn-tools">
              {toolNames.map((name, i) => (
                <code key={`${name}-${i}`} className="parsed-mini-tool-chip">
                  {name}
                </code>
              ))}
            </span>
          )}
          {hasFinalProse && <span className="parsed-final-chip">response</span>}
        </span>
      </button>
      {open && (
        <div className="parsed-turn-body">
          <ParsedBlocksList blocks={turn.actionBlocks} showThinking={showThinking} />
          {turn.observationBlocks.length > 0 && (
            <div className="parsed-turn-obs">
              <ParsedBlocksList blocks={turn.observationBlocks} showThinking={showThinking} />
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function ParsedResponseView({
  parsed,
  rawText,
  mode,
  showThinking,
}: {
  parsed: ParsedResponse;
  rawText: string;
  mode: "parsed" | "raw";
  showThinking: boolean;
}) {
  if (mode === "raw") {
    return <pre className="response-expanded parsed-raw-pre">{rawText}</pre>;
  }
  if (parsed.format === "agent_turns" && parsed.turns.length > 0) {
    return (
      <div className="parsed-turns-list">
        {parsed.turns.map((turn, idx) => (
          <TurnCard
            key={`turn-${turn.turnIndex}-${idx}`}
            turn={turn}
            showThinking={showThinking}
            defaultOpen={parsed.turns.length <= 6 || idx === 0 || idx === parsed.turns.length - 1}
          />
        ))}
      </div>
    );
  }
  return <ParsedBlocksList blocks={parsed.blocks} showThinking={showThinking} />;
}

function ToolSchemaList({ tools }: { tools: ParsedToolDef[] }) {
  return (
    <div className="parsed-tools-catalog">
      {tools.map((tool) => {
        const propsObj =
          tool.parameters &&
          typeof tool.parameters.properties === "object" &&
          tool.parameters.properties !== null &&
          !Array.isArray(tool.parameters.properties)
            ? (tool.parameters.properties as Record<string, unknown>)
            : null;
        const requiredSet = new Set(tool.required ?? []);
        const paramKeys = propsObj ? Object.keys(propsObj) : [];
        return (
          <div key={tool.name} className="parsed-tool-def-card">
            <div className="parsed-tool-def-head">
              <code className="parsed-tool-name">{tool.name}</code>
              {paramKeys.length > 0 && (
                <span className="parsed-tool-def-params">
                  {paramKeys.map((param) => (
                    <span key={param} className="parsed-tool-param-pill">
                      {param}
                      {requiredSet.has(param) ? "*" : ""}
                    </span>
                  ))}
                </span>
              )}
            </div>
            {tool.description && <p className="parsed-tool-def-desc">{tool.description}</p>}
          </div>
        );
      })}
    </div>
  );
}

function ContextMessagesDrawer({ messages }: { messages: ParsedMessage[] }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="parsed-context-drawer">
      <button
        type="button"
        className="parsed-block-toggle"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        {open ? <ChevronDown size={13} aria-hidden="true" /> : <ChevronRight size={13} aria-hidden="true" />}
        <Layers size={12} aria-hidden="true" className="parsed-icon-muted" />
        <span className="parsed-block-title">
          Prior conversation ({messages.length} {messages.length === 1 ? "message" : "messages"})
        </span>
      </button>
      {open && (
        <div className="parsed-context-list">
          {messages.map((msg, idx) => (
            <div key={`ctx-${idx}`} className={`parsed-context-msg parsed-role-${msg.role}`}>
              <div className="parsed-context-role">
                {ROLE_LABELS[msg.role]}
                {msg.name ? ` · ${msg.name}` : ""}
              </div>
              <ParsedBlocksList blocks={msg.blocks} showThinking={false} />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function ParsedPromptView({
  rawPrompt,
  parsed,
  answer,
  groupLabel,
  mode,
  onModeChange,
  promptExpanded,
  onToggleExpand,
  isLongPrompt,
}: {
  rawPrompt: string;
  parsed: ParsedPrompt;
  answer: string | null;
  groupLabel: string;
  mode: "parsed" | "raw";
  onModeChange: (next: "parsed" | "raw") => void;
  promptExpanded: boolean;
  onToggleExpand: () => void;
  isLongPrompt: boolean;
}) {
  const [systemOpen, setSystemOpen] = useState(false);
  const hasSystemOrTools = Boolean(parsed.systemPrompt || parsed.tools.length > 0);
  const problemLines = parsed.problemText ? parsed.problemText.split("\n").length : 0;
  const shouldClampParsedProblem =
    !promptExpanded &&
    (parsed.format === "plain" ? isLongPrompt : parsed.problemText.length > 1800 || problemLines > 28);

  return (
    <div className="completion-prompt parsed-prompt-card">
      <div className="completion-prompt-head">
        <div className="parsed-prompt-title-row">
          <span className="cell-index">
            Prompt · {groupLabel} · {rawPrompt.length.toLocaleString()} chars
          </span>
          {parsed.format !== "plain" && (
            <span className="parsed-format-pill">{FORMAT_LABELS[parsed.format]}</span>
          )}
          {parsed.tools.length > 0 && (
            <span className="parsed-format-pill">
              {parsed.tools.length} {parsed.tools.length === 1 ? "tool" : "tools"}
            </span>
          )}
          {parsed.opensThinking && <span className="parsed-format-pill">thinking prefill</span>}
        </div>
        <div className="completion-prompt-actions">
          <div className="segmented parsed-mode-switch" role="group" aria-label="Prompt view mode">
            <button
              type="button"
              className={mode === "parsed" ? "segment-active" : undefined}
              aria-pressed={mode === "parsed"}
              onClick={() => onModeChange("parsed")}
            >
              <FileText size={11} aria-hidden="true" />
              Parsed
            </button>
            <button
              type="button"
              className={mode === "raw" ? "segment-active" : undefined}
              aria-pressed={mode === "raw"}
              onClick={() => onModeChange("raw")}
            >
              <Code2 size={11} aria-hidden="true" />
              Raw
            </button>
          </div>
          {isLongPrompt && (
            <button
              type="button"
              className="button button-ghost"
              aria-expanded={promptExpanded}
              onClick={onToggleExpand}
            >
              {promptExpanded ? "Collapse prompt" : "Expand prompt"}
            </button>
          )}
          <CopyChip
            text={mode === "parsed" && parsed.problemText ? parsed.problemText : rawPrompt}
            label={mode === "parsed" && parsed.format !== "plain" ? "Copy problem" : "Copy"}
          />
        </div>
      </div>

      {mode === "raw" ? (
        <pre className={isLongPrompt && !promptExpanded ? "completion-prompt-clamped" : "completion-prompt-full"}>
          {rawPrompt}
        </pre>
      ) : (
        <div className="parsed-prompt-body">
          {hasSystemOrTools && (
            <div className="parsed-system-drawer">
              <button
                type="button"
                className="parsed-block-toggle"
                aria-expanded={systemOpen || promptExpanded}
                onClick={() => setSystemOpen((v) => !v)}
              >
                {systemOpen || promptExpanded ? (
                  <ChevronDown size={13} aria-hidden="true" />
                ) : (
                  <ChevronRight size={13} aria-hidden="true" />
                )}
                <span className="parsed-block-title">System &amp; Tools</span>
                <span className="parsed-block-meta">
                  {parsed.systemPrompt ? `${parsed.systemPrompt.length.toLocaleString()} chars` : "no instructions"}
                  {parsed.tools.length > 0
                    ? ` · ${parsed.tools.map((t) => t.name).slice(0, 6).join(", ")}${parsed.tools.length > 6 ? ` +${parsed.tools.length - 6}` : ""}`
                    : ""}
                </span>
              </button>
              {(systemOpen || promptExpanded) && (
                <div className="parsed-system-body">
                  {parsed.systemPrompt && (
                    <div className="parsed-system-text">
                      <AssistantMarkdown text={parsed.systemPrompt} />
                    </div>
                  )}
                  {parsed.tools.length > 0 && <ToolSchemaList tools={parsed.tools} />}
                </div>
              )}
            </div>
          )}

          {parsed.contextMessages.length > 0 && <ContextMessagesDrawer messages={parsed.contextMessages} />}

          <div className="parsed-problem-section">
            {parsed.format !== "plain" && (
              <div className="parsed-problem-header">
                <span className="parsed-role-badge parsed-role-badge-user">Problem · User</span>
              </div>
            )}
            <div
              className={
                shouldClampParsedProblem ? "parsed-problem-content parsed-problem-clamped" : "parsed-problem-content"
              }
            >
              <AssistantMarkdown text={parsed.problemText || rawPrompt} />
            </div>
          </div>
        </div>
      )}

      {answer !== null && (
        <div className="parsed-answer-box">
          <div className="parsed-answer-head">
            <span className="cell-index">Expected answer</span>
            <CopyChip text={answer} label="Copy answer" />
          </div>
          <pre className="completion-answer">{answer}</pre>
        </div>
      )}
    </div>
  );
}
