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

const Chevron = ({ open }: { open: boolean }) =>
  open ? <ChevronDown size={13} aria-hidden="true" /> : <ChevronRight size={13} aria-hidden="true" />;

function CopyChip({ text, label = "Copy" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      className="parsed-copy-btn"
      aria-label={copied ? "Copied" : label}
      title={label}
      onClick={(e) => {
        e.stopPropagation();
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

function ThinkingBlock({ text, truncated, defaultOpen }: { text: string; truncated?: boolean; defaultOpen: boolean }) {
  const [localOpen, setLocalOpen] = useState<boolean | null>(null);
  const open = localOpen ?? defaultOpen;
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  const preview = cleanHeadline(text, 120);
  return (
    <div className={`parsed-block parsed-thinking${truncated ? " parsed-thinking-truncated" : ""}`}>
      <button type="button" className="parsed-block-toggle" aria-expanded={open} onClick={() => setLocalOpen(!open)}>
        <Chevron open={open} />
        <Brain size={13} aria-hidden="true" className="parsed-icon-muted" />
        <span className="parsed-block-title">Thinking</span>
        <span className="parsed-block-meta">
          {words.toLocaleString()} {words === 1 ? "word" : "words"} · {text.length.toLocaleString()} chars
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
          {inlineParams.map((p, i) => (
            <span key={`${p.key}-${i}`} className="parsed-tool-kv-chip">
              <span className="parsed-tool-kv-key">{p.key}</span>
              <code className="parsed-tool-kv-val">{p.value}</code>
            </span>
          ))}
        </div>
      )}
      {codeParams.map((p, i) => {
        const lines = p.value.split("\n");
        const isLong = lines.length > 18 || p.value.length > 1400;
        const key = `${p.key}-${i}`;
        const expanded = Boolean(expandedLong[key]);
        return (
          <div key={key} className="parsed-tool-param-block">
            <div className="parsed-tool-param-bar">
              <span className="parsed-tool-kv-key">{p.key}</span>
              <div className="parsed-tool-param-actions">
                {isLong && (
                  <button
                    type="button"
                    className="parsed-inline-link"
                    onClick={() => setExpandedLong((prev) => ({ ...prev, [key]: !expanded }))}
                  >
                    {expanded ? "Collapse" : `Show all ${lines.length} lines`}
                  </button>
                )}
                <CopyChip text={p.value} label="Copy" />
              </div>
            </div>
            <pre className="parsed-code-pre">
              <code>{isLong && !expanded ? lines.slice(0, 14).join("\n") : p.value}</code>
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
  const full =
    block.stdout !== undefined || block.stderr !== undefined
      ? [block.stdout ?? "", block.stderr ? `--- stderr ---\n${block.stderr}` : ""].filter(Boolean).join("\n")
      : block.body;
  const lines = full ? full.split("\n") : [];
  const isLong = lines.length > 10 || full.length > 800;
  const [expanded, setExpanded] = useState(!isLong);
  const preview = isLong && !expanded ? lines.slice(0, 6).join("\n") + (lines.length > 6 ? "\n…" : "") : full;
  return (
    <div className="parsed-block parsed-tool-response">
      <div className="parsed-tool-head">
        <button
          type="button"
          className="parsed-block-toggle parsed-tool-resp-toggle"
          aria-expanded={expanded}
          onClick={() => setExpanded((v) => !v)}
        >
          <Chevron open={expanded} />
          <Terminal size={12} aria-hidden="true" className="parsed-icon-muted" />
          <span className="parsed-block-title">{block.toolName ? `${block.toolName} output` : "Tool output"}</span>
          {block.exitCode != null && (
            <span className={`parsed-exit-badge${block.exitCode === 0 ? " parsed-exit-ok" : " parsed-exit-err"}`}>
              exit {block.exitCode}
            </span>
          )}
          <span className="parsed-block-meta">
            {lines.length.toLocaleString()} {lines.length === 1 ? "line" : "lines"}
          </span>
        </button>
        {full && <CopyChip text={full} label="Copy" />}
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
        preview && (
          <pre className="parsed-code-pre parsed-obs-preview">
            <code>{preview}</code>
          </pre>
        )
      )}
    </div>
  );
}

export function ParsedBlocksList({ blocks, showThinking }: { blocks: ParsedBlock[]; showThinking: boolean }) {
  if (!blocks.length) return <p className="parsed-empty-note">(empty)</p>;
  return (
    <div className="parsed-blocks-stack">
      {blocks.map((block, i) => {
        if (block.kind === "thinking")
          return (
            <ThinkingBlock
              key={`think-${i}-${showThinking ? 1 : 0}`}
              text={block.text}
              truncated={block.truncated}
              defaultOpen={showThinking}
            />
          );
        if (block.kind === "tool_call") return <ToolCallBlock key={`call-${i}`} block={block} />;
        if (block.kind === "tool_response") return <ToolResponseBlock key={`resp-${i}`} block={block} />;
        if (block.kind === "sentinel") {
          return (
            <div
              key={`sent-${i}`}
              className={`parsed-sentinel${block.tone === "error" ? " parsed-sentinel-error" : ""}`}
              role={block.tone === "error" ? "status" : undefined}
            >
              {block.tone === "error" && <AlertTriangle size={13} aria-hidden="true" />}
              <span>{block.label}</span>
            </div>
          );
        }
        return (
          <div key={`text-${i}`} className="parsed-prose">
            <AssistantMarkdown text={block.text} />
          </div>
        );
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
  const tools = turn.actionBlocks
    .filter((b): b is Extract<ParsedBlock, { kind: "tool_call" }> => b.kind === "tool_call")
    .map((b) => b.name);
  const hasProse = turn.actionBlocks.some((b) => b.kind === "text" && b.text.trim().length > 0);
  const r = turn.reward !== null ? Number(turn.reward) : NaN;
  const tone =
    Number.isFinite(r) && r > 0 ? "parsed-reward-pos" : Number.isFinite(r) && r < 0 ? "parsed-reward-neg" : "";
  return (
    <div className="parsed-turn-card">
      <button type="button" className="parsed-turn-head" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
        <span className="parsed-turn-head-left">
          <Chevron open={open} />
          <strong className="parsed-turn-label">Turn {turn.turnIndex}</strong>
          {turn.reward !== null && <span className={`parsed-turn-reward ${tone}`}>r={turn.reward}</span>}
          {tools.length > 0 && (
            <span className="parsed-turn-tools">
              {tools.map((n, i) => (
                <code key={`${n}-${i}`} className="parsed-mini-tool-chip">
                  {n}
                </code>
              ))}
            </span>
          )}
          {hasProse && <span className="parsed-final-chip">response</span>}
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
  if (mode === "raw") return <pre className="response-expanded parsed-raw-pre">{rawText}</pre>;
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
        const props =
          tool.parameters &&
          typeof tool.parameters.properties === "object" &&
          tool.parameters.properties &&
          !Array.isArray(tool.parameters.properties)
            ? Object.keys(tool.parameters.properties as Record<string, unknown>)
            : [];
        const req = new Set(tool.required ?? []);
        return (
          <div key={tool.name} className="parsed-tool-def-card">
            <div className="parsed-tool-def-head">
              <code className="parsed-tool-name">{tool.name}</code>
              {props.length > 0 && (
                <span className="parsed-tool-def-params">
                  {props.map((p) => (
                    <span key={p} className="parsed-tool-param-pill">
                      {p}
                      {req.has(p) ? "*" : ""}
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
      <button type="button" className="parsed-block-toggle" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
        <Chevron open={open} />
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
  const problemLines = parsed.problemText ? parsed.problemText.split("\n").length : 0;
  const clampParsed =
    !promptExpanded &&
    (parsed.format === "plain" ? isLongPrompt : parsed.problemText.length > 1800 || problemLines > 28);
  return (
    <div className="completion-prompt parsed-prompt-card">
      <div className="completion-prompt-head">
        <div className="parsed-prompt-title-row">
          <span className="cell-index">
            Prompt · {groupLabel} · {rawPrompt.length.toLocaleString()} chars
          </span>
          {parsed.format !== "plain" && <span className="parsed-format-pill">{FORMAT_LABELS[parsed.format]}</span>}
          {parsed.tools.length > 0 && (
            <span className="parsed-format-pill">
              {parsed.tools.length} {parsed.tools.length === 1 ? "tool" : "tools"}
            </span>
          )}
          {parsed.opensThinking && <span className="parsed-format-pill">thinking prefill</span>}
        </div>
        <div className="completion-prompt-actions">
          <div className="segmented parsed-mode-switch" role="group" aria-label="Prompt view mode">
            {(
              [
                ["parsed", "Parsed", FileText],
                ["raw", "Raw", Code2],
              ] as const
            ).map(([m, label, Icon]) => (
              <button
                key={m}
                type="button"
                className={mode === m ? "segment-active" : undefined}
                aria-pressed={mode === m}
                onClick={() => onModeChange(m)}
              >
                <Icon size={11} aria-hidden="true" />
                {label}
              </button>
            ))}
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
          {(parsed.systemPrompt || parsed.tools.length > 0) && (
            <div className="parsed-system-drawer">
              <button
                type="button"
                className="parsed-block-toggle"
                aria-expanded={systemOpen || promptExpanded}
                onClick={() => setSystemOpen((v) => !v)}
              >
                <Chevron open={systemOpen || promptExpanded} />
                <span className="parsed-block-title">System &amp; Tools</span>
                <span className="parsed-block-meta">
                  {parsed.systemPrompt ? `${parsed.systemPrompt.length.toLocaleString()} chars` : "no instructions"}
                  {parsed.tools.length > 0
                    ? ` · ${parsed.tools
                        .map((t) => t.name)
                        .slice(0, 6)
                        .join(", ")}${parsed.tools.length > 6 ? ` +${parsed.tools.length - 6}` : ""}`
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
            <div className={clampParsed ? "parsed-problem-content parsed-problem-clamped" : "parsed-problem-content"}>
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
