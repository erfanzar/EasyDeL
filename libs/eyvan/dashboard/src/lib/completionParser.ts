// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

/*
 * Pure, XSS-safe parser for LLM completion prompts and responses.
 *
 * Understands:
 *   - OpenAI-compatible JSON message arrays (`[{role, content, tool_calls, reasoning_content}]`)
 *     and request envelopes (`{messages, tools}`)
 *   - ChatML (`<|im_start|>role ... <|im_end|>`)
 *   - Llama 3 (`<|start_header_id|>role<|end_header_id|> ... <|eot_id|>`)
 *   - Gemma (`<start_of_turn>user ... <end_of_turn>`)
 *   - Tokenizer-decoded role transcripts (`system\n...\nuser\n...\nassistant\n<think>`)
 *   - Embedded OpenAI JSON tool definitions (`<tools>...</tools>`)
 *   - Multi-turn RL/agentic trajectories (`[Turn N | r=X]\nAction: ...\nObservation: ...`)
 *   - Reasoning blocks (`<think>...</think>`, `<reasoning>...</reasoning>`, `<thought>...</thought>`,
 *     `<|thought|>...<|/thought|>`, implicit prefilled opening `<think>`, and truncated unclosed blocks)
 *   - Tool calls (Qwen XML `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`
 *     and OpenAI JSON `<tool_call>{"name":..., "arguments":...}</tool_call>`)
 *   - Tool responses (`<tool_response>...</tool_response>` with `exit_code`, stdout/stderr parsing)
 *   - Environment error sentinels (`[env_error: ...]`, `[empty episode]`)
 *
 * Nothing returned here is ever treated as HTML; every string is rendered as React text nodes.
 */

export type ChatRole = "system" | "developer" | "user" | "assistant" | "tool" | "function";

export interface ParsedToolDef {
  name: string;
  description: string;
  parameters?: Record<string, unknown>;
  required?: string[];
}

export interface ParsedToolParam {
  key: string;
  value: string;
}

export type ParsedBlock =
  | { kind: "thinking"; text: string; truncated?: boolean }
  | {
      kind: "tool_call";
      name: string;
      params: ParsedToolParam[];
      rawArgs?: string;
      callId?: string;
      truncated?: boolean;
    }
  | {
      kind: "tool_response";
      body: string;
      exitCode?: number | null;
      stdout?: string;
      stderr?: string;
      toolName?: string;
      callId?: string;
    }
  | { kind: "text"; text: string }
  | { kind: "sentinel"; label: string; tone: "error" | "muted" };

export interface ParsedMessage {
  role: ChatRole;
  name?: string;
  blocks: ParsedBlock[];
  rawText: string;
}

export interface ParsedPrompt {
  format: "openai_json" | "chatml" | "llama3" | "gemma" | "role_transcript" | "plain";
  systemPrompt: string | null;
  tools: ParsedToolDef[];
  contextMessages: ParsedMessage[];
  problemText: string;
  messages: ParsedMessage[];
  opensThinking: boolean;
  headline: string;
}

export interface ParsedTurn {
  turnIndex: number;
  reward: string | null;
  actionBlocks: ParsedBlock[];
  observationBlocks: ParsedBlock[];
}

export interface ParsedResponseStats {
  turnCount: number;
  toolCallCount: number;
  toolResponseCount: number;
  thinkingCount: number;
  thinkingChars: number;
  hasErrorSentinel: boolean;
  hasFinalText: boolean;
}

export interface ParsedResponse {
  format: "openai_json" | "agent_turns" | "structured_blocks" | "sentinel" | "plain";
  turns: ParsedTurn[];
  blocks: ParsedBlock[];
  stats: ParsedResponseStats;
  previewText: string;
}

const VALID_ROLES = new Set<string>(["system", "developer", "user", "assistant", "tool", "function", "model"]);

function normalizeRole(raw: string): ChatRole {
  const lower = raw.trim().toLowerCase();
  if (lower === "model") return "assistant";
  if (lower === "developer") return "developer";
  if (lower === "system") return "system";
  if (lower === "user") return "user";
  if (lower === "tool") return "tool";
  if (lower === "function") return "function";
  return "assistant";
}

function collapseWhitespace(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

export function cleanHeadline(text: string, maxLen = 140): string {
  const normalized = text
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map((line) => line.replace(/^#{1,6}\s+/, "").trim())
    .filter(Boolean)
    .join(" ");
  const collapsed = collapseWhitespace(normalized);
  if (collapsed.length <= maxLen) return collapsed;
  return `${collapsed.slice(0, Math.max(0, maxLen - 1)).trimEnd()}…`;
}

function stringifyContentField(content: unknown): string {
  if (typeof content === "string") return content;
  if (content === null || content === undefined) return "";
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const part of content) {
      if (typeof part === "string") {
        parts.push(part);
      } else if (part && typeof part === "object") {
        const record = part as Record<string, unknown>;
        if (typeof record.text === "string") parts.push(record.text);
        else if (typeof record.content === "string") parts.push(record.content);
        else if (record.type === "image_url" || record.type === "input_image") parts.push("[image]");
        else if (record.type === "input_audio") parts.push("[audio]");
      }
    }
    return parts.join("\n");
  }
  try {
    return JSON.stringify(content, null, 2);
  } catch {
    return String(content);
  }
}

function parseToolDefObject(obj: unknown): ParsedToolDef | null {
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) return null;
  const record = obj as Record<string, unknown>;
  const fn =
    record.type === "function" && record.function && typeof record.function === "object"
      ? (record.function as Record<string, unknown>)
      : record;
  if (typeof fn.name !== "string" || !fn.name.trim()) return null;
  const parameters =
    fn.parameters && typeof fn.parameters === "object" && !Array.isArray(fn.parameters)
      ? (fn.parameters as Record<string, unknown>)
      : undefined;
  const required = Array.isArray(parameters?.required)
    ? parameters.required.filter((item): item is string => typeof item === "string")
    : undefined;
  return {
    name: fn.name.trim(),
    description: typeof fn.description === "string" ? fn.description.trim() : "",
    parameters,
    required,
  };
}

/** Extract OpenAI JSON tool specs from `<tools>...</tools>` blocks inside a system prompt. */
export function extractEmbeddedTools(systemText: string): { cleanedSystem: string; tools: ParsedToolDef[] } {
  const tools: ParsedToolDef[] = [];
  const toolsBlockRe = /<tools>\s*([\s\S]*?)\s*<\/tools>/gi;
  let hasToolTag = false;

  const stripped = systemText.replace(toolsBlockRe, (_full, inner: string) => {
    hasToolTag = true;
    const trimmed = inner.trim();
    if (!trimmed) return "";
    // Try parsing the entire inner body as a JSON array or single tool object first.
    if (trimmed.startsWith("[") || trimmed.startsWith("{")) {
      try {
        const parsed = JSON.parse(trimmed);
        if (Array.isArray(parsed)) {
          for (const item of parsed) {
            const def = parseToolDefObject(item);
            if (def) tools.push(def);
          }
          return "";
        }
        const single = parseToolDefObject(parsed);
        if (single) {
          tools.push(single);
          return "";
        }
      } catch {
        // Fall through to NDJSON line-by-line parsing (Qwen/Hermes standard).
      }
    }
    for (const line of trimmed.split("\n")) {
      const candidate = line.trim();
      if (!candidate.startsWith("{")) continue;
      try {
        const parsed = JSON.parse(candidate);
        const def = parseToolDefObject(parsed);
        if (def) tools.push(def);
      } catch {
        // Ignore non-JSON lines inside <tools>.
      }
    }
    return "";
  });

  if (!hasToolTag) return { cleanedSystem: systemText.trim(), tools };

  // Collapse excess blank lines left behind after removing `<tools>...</tools>`,
  // and trim boilerplate `# Tools\n\nYou have access to the following functions:` if empty.
  const cleaned = stripped
    .replace(/\n{3,}/g, "\n\n")
    .replace(/\n*# Tools\s*\n+You have access to the following functions:\s*(?=\n|$)/gi, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  return { cleanedSystem: cleaned, tools };
}

function parseOpenAiToolCalls(rawCalls: unknown): ParsedBlock[] {
  if (!Array.isArray(rawCalls)) return [];
  const blocks: ParsedBlock[] = [];
  for (const call of rawCalls) {
    if (!call || typeof call !== "object") continue;
    const rec = call as Record<string, unknown>;
    const fn = rec.function && typeof rec.function === "object" ? (rec.function as Record<string, unknown>) : rec;
    const name = typeof fn.name === "string" ? fn.name.trim() : "tool";
    const callId = typeof rec.id === "string" ? rec.id : undefined;
    const rawArgVal = fn.arguments ?? rec.arguments;
    const params: ParsedToolParam[] = [];
    let rawArgs: string | undefined;

    if (typeof rawArgVal === "string") {
      const trimmed = rawArgVal.trim();
      try {
        const obj = JSON.parse(trimmed);
        if (obj && typeof obj === "object" && !Array.isArray(obj)) {
          for (const [k, v] of Object.entries(obj)) {
            params.push({ key: k, value: typeof v === "string" ? v : JSON.stringify(v, null, 2) });
          }
        } else {
          rawArgs = trimmed;
        }
      } catch {
        rawArgs = trimmed;
      }
    } else if (rawArgVal && typeof rawArgVal === "object" && !Array.isArray(rawArgVal)) {
      for (const [k, v] of Object.entries(rawArgVal as Record<string, unknown>)) {
        params.push({ key: k, value: typeof v === "string" ? v : JSON.stringify(v, null, 2) });
      }
    }
    blocks.push({ kind: "tool_call", name, params, rawArgs, callId });
  }
  return blocks;
}

function parseToolResponseBody(
  rawBody: string,
  meta?: { toolName?: string; callId?: string },
): Extract<ParsedBlock, { kind: "tool_response" }> {
  const normalized = rawBody.replace(/\r\n?/g, "\n").trim();
  let exitCode: number | null = null;
  let rest = normalized;

  const exitMatch = /^exit_code\s*=\s*(-?\d+)\s*(?:\n|$)/i.exec(rest);
  if (exitMatch) {
    exitCode = Number(exitMatch[1]);
    rest = rest.slice(exitMatch[0].length);
  }

  let stdout: string | undefined;
  let stderr: string | undefined;
  const stdoutMarker = /^---\s*stdout\s*---\s*\n?/im;
  const stderrMarker = /^---\s*stderr\s*---\s*\n?/im;
  const outMatch = stdoutMarker.exec(rest);
  const errMatch = stderrMarker.exec(rest);

  if (outMatch || errMatch) {
    const outIdx = outMatch ? outMatch.index : -1;
    const errIdx = errMatch ? errMatch.index : -1;
    if (outMatch && errMatch) {
      if (outIdx < errIdx) {
        stdout = rest.slice(outIdx + outMatch[0].length, errIdx).trimEnd();
        stderr = rest.slice(errIdx + errMatch[0].length).trimEnd();
      } else {
        stderr = rest.slice(errIdx + errMatch[0].length, outIdx).trimEnd();
        stdout = rest.slice(outIdx + outMatch[0].length).trimEnd();
      }
    } else if (outMatch) {
      stdout = rest.slice(outIdx + outMatch[0].length).trimEnd();
    } else if (errMatch) {
      stderr = rest.slice(errIdx + errMatch[0].length).trimEnd();
    }
  }

  return {
    kind: "tool_response",
    body: normalized,
    exitCode,
    stdout,
    stderr,
    toolName: meta?.toolName,
    callId: meta?.callId,
  };
}

function parseSingleToolCall(innerRaw: string, truncated = false): Extract<ParsedBlock, { kind: "tool_call" }> {
  const inner = innerRaw.replace(/\r\n?/g, "\n").trim();

  // 1. Qwen3 XML format: <function=name><parameter=k>v</parameter></function>
  const fnOpen = /<function\s*=\s*([^\s>]+)\s*>/i.exec(inner);
  if (fnOpen) {
    const name = fnOpen[1].trim();
    const afterOpen = inner.slice(fnOpen.index + fnOpen[0].length);
    const body = afterOpen.replace(/<\/function>\s*$/i, "");
    const params: ParsedToolParam[] = [];
    const paramRe = /<parameter\s*=\s*([^\s>]+)\s*>([\s\S]*?)(?:<\/parameter>|(?=<parameter\s*=)|$)/gi;
    let match: RegExpExecArray | null;
    while ((match = paramRe.exec(body)) !== null) {
      const key = match[1].trim();
      // Preserve intentional indentation inside code/file edits, stripping only the single surrounding newline.
      const value = match[2].replace(/^\n/, "").replace(/\n$/, "");
      params.push({ key, value });
    }
    const isUnclosed = truncated || !/<\/function>/i.test(inner);
    return {
      kind: "tool_call",
      name,
      params,
      rawArgs: params.length ? undefined : body.trim() || undefined,
      truncated: isUnclosed || undefined,
    };
  }

  // 2. OpenAI / Hermes JSON format: {"name": "bash", "arguments": {...}}
  if (inner.startsWith("{")) {
    try {
      const parsed = JSON.parse(inner) as Record<string, unknown>;
      const name = typeof parsed.name === "string" ? parsed.name.trim() : "tool";
      const rawArgsVal = parsed.arguments ?? parsed.parameters;
      const params: ParsedToolParam[] = [];
      let rawArgs: string | undefined;
      if (typeof rawArgsVal === "string") {
        try {
          const nested = JSON.parse(rawArgsVal);
          if (nested && typeof nested === "object" && !Array.isArray(nested)) {
            for (const [k, v] of Object.entries(nested)) {
              params.push({ key: k, value: typeof v === "string" ? v : JSON.stringify(v, null, 2) });
            }
          } else {
            rawArgs = rawArgsVal;
          }
        } catch {
          rawArgs = rawArgsVal;
        }
      } else if (rawArgsVal && typeof rawArgsVal === "object" && !Array.isArray(rawArgsVal)) {
        for (const [k, v] of Object.entries(rawArgsVal as Record<string, unknown>)) {
          params.push({ key: k, value: typeof v === "string" ? v : JSON.stringify(v, null, 2) });
        }
      }
      return { kind: "tool_call", name, params, rawArgs, truncated: truncated || undefined };
    } catch {
      // Malformed / truncated JSON tool call — keep raw args cleanly.
      const nameGuess = /"name"\s*:\s*"([^"]+)"/.exec(inner)?.[1] ?? "tool";
      return { kind: "tool_call", name: nameGuess, params: [], rawArgs: inner, truncated: true };
    }
  }

  return { kind: "tool_call", name: "tool", params: [], rawArgs: inner, truncated: truncated || undefined };
}

/**
 * Parse assistant/observation text into structured thinking, tool_call, tool_response, and text blocks.
 * Never interprets arbitrary HTML tags (e.g. `<b>x</b>` stays literal text).
 */
export function parseStructuredBlocks(
  rawText: string,
  options: { implicitOpenThink?: boolean; truncated?: boolean } = {},
): ParsedBlock[] {
  let working = rawText.replace(/\r\n?/g, "\n");
  const blocks: ParsedBlock[] = [];

  if (!working.trim()) return [];

  // Handle implicit leading `<think>` (when chat template prefilled `<think>` at the end of the prompt
  // or between turns, so the generation starts directly with thought text and closes with `</think>`).
  const firstCloseThink = /<\/(?:think|thought|reasoning)>|<\/\|thought\|>/i.exec(working);
  const firstOpenThink = /<(?:think|thought|reasoning)>|<\|thought\|>/i.exec(working);
  if (firstCloseThink && (!firstOpenThink || firstCloseThink.index < firstOpenThink.index)) {
    const leadingThought = working.slice(0, firstCloseThink.index).trim();
    if (leadingThought) {
      blocks.push({ kind: "thinking", text: leadingThought });
    }
    working = working.slice(firstCloseThink.index + firstCloseThink[0].length);
  } else if (
    options.implicitOpenThink &&
    !firstOpenThink &&
    !firstCloseThink &&
    !/<tool_call>|<tool_response>/i.test(working) &&
    options.truncated
  ) {
    // Generation started inside `<think>` and hit max tokens before emitting `</think>`.
    return [{ kind: "thinking", text: working.trim(), truncated: true }];
  }

  // Scan sequentially for well-known structural tags: thinking, tool_call, tool_response.
  const openTagRe =
    /<(think|thought|reasoning|tool_call|tool_response)>|<\|thought\|>/gi;

  let cursor = 0;
  while (cursor < working.length) {
    openTagRe.lastIndex = cursor;
    const match = openTagRe.exec(working);
    if (!match) {
      const tail = working.slice(cursor).trim();
      if (tail) blocks.push({ kind: "text", text: tail });
      break;
    }

    const before = working.slice(cursor, match.index).trim();
    if (before) blocks.push({ kind: "text", text: before });

    const fullOpen = match[0];
    const tag = (match[1] ?? "thought").toLowerCase();
    const contentStart = match.index + fullOpen.length;

    const closeRe =
      fullOpen.toLowerCase() === "<|thought|>"
        ? /<\|\/thought\|>|<\/\|thought\|>/i
        : new RegExp(`</${tag}>`, "i");

    const rest = working.slice(contentStart);
    const closeMatch = closeRe.exec(rest);
    const inner = closeMatch ? rest.slice(0, closeMatch.index) : rest;
    const isTruncated = !closeMatch;

    if (tag === "think" || tag === "thought" || tag === "reasoning") {
      const trimmed = inner.trim();
      if (trimmed || isTruncated) {
        blocks.push({ kind: "thinking", text: trimmed, truncated: isTruncated || undefined });
      }
    } else if (tag === "tool_call") {
      blocks.push(parseSingleToolCall(inner, isTruncated));
    } else if (tag === "tool_response") {
      blocks.push(parseToolResponseBody(inner));
    }

    cursor = closeMatch ? contentStart + closeMatch.index + closeMatch[0].length : working.length;
  }

  return blocks;
}

function tryParseOpenAiJsonMessages(
  raw: string,
): { messages: ParsedMessage[]; tools: ParsedToolDef[]; opensThinking: boolean } | null {
  const trimmed = raw.trim();
  if (!(trimmed.startsWith("[") || trimmed.startsWith("{"))) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return null;
  }

  let rawMessages: unknown[] | null = null;
  const tools: ParsedToolDef[] = [];

  if (Array.isArray(parsed)) {
    rawMessages = parsed;
  } else if (parsed && typeof parsed === "object") {
    const obj = parsed as Record<string, unknown>;
    if (Array.isArray(obj.messages)) {
      rawMessages = obj.messages;
      if (Array.isArray(obj.tools)) {
        for (const item of obj.tools) {
          const def = parseToolDefObject(item);
          if (def) tools.push(def);
        }
      }
    } else if (typeof obj.role === "string" && VALID_ROLES.has(obj.role.toLowerCase())) {
      rawMessages = [obj];
    }
  }

  if (!rawMessages || rawMessages.length === 0) return null;
  const validCount = rawMessages.filter(
    (item) =>
      item &&
      typeof item === "object" &&
      typeof (item as Record<string, unknown>).role === "string" &&
      VALID_ROLES.has(((item as Record<string, unknown>).role as string).toLowerCase()),
  ).length;
  if (validCount === 0 || validCount !== rawMessages.length) return null;

  const messages: ParsedMessage[] = [];
  for (const item of rawMessages) {
    const rec = item as Record<string, unknown>;
    const role = normalizeRole(String(rec.role));
    const name = typeof rec.name === "string" ? rec.name : undefined;
    const content = stringifyContentField(rec.content);
    const reasoning =
      typeof rec.reasoning_content === "string"
        ? rec.reasoning_content
        : typeof rec.reasoning === "string"
          ? rec.reasoning
          : "";
    const blocks: ParsedBlock[] = [];
    if (reasoning.trim()) {
      blocks.push({ kind: "thinking", text: reasoning.trim() });
    }
    if (role === "tool" || role === "function") {
      blocks.push(
        parseToolResponseBody(content, {
          toolName: name,
          callId: typeof rec.tool_call_id === "string" ? rec.tool_call_id : undefined,
        }),
      );
    } else if (role === "assistant") {
      blocks.push(...parseStructuredBlocks(content));
      blocks.push(...parseOpenAiToolCalls(rec.tool_calls));
    } else if (content.trim()) {
      blocks.push({ kind: "text", text: content.trim() });
    }
    messages.push({ role, name, blocks, rawText: content });
  }

  return { messages, tools, opensThinking: false };
}

function tryParseChatMl(raw: string): { messages: ParsedMessage[]; opensThinking: boolean } | null {
  if (!raw.includes("<|im_start|>")) return null;
  const re = /<\|im_start\|>([a-zA-Z0-9_-]+)[ \t]*\n?([\s\S]*?)(?:<\|im_end\|>|$)/g;
  const messages: ParsedMessage[] = [];
  let opensThinking = false;
  let match: RegExpExecArray | null;

  while ((match = re.exec(raw)) !== null) {
    const role = normalizeRole(match[1]);
    const body = match[2].replace(/\r\n?/g, "\n").trim();
    if (role === "assistant" && (!body || /^<(?:think|thought|reasoning)>$/i.test(body))) {
      if (/<(?:think|thought|reasoning)>$/i.test(body)) opensThinking = true;
      continue;
    }
    messages.push({
      role,
      rawText: body,
      blocks: role === "assistant" ? parseStructuredBlocks(body) : body ? [{ kind: "text", text: body }] : [],
    });
  }
  return messages.length ? { messages, opensThinking } : null;
}

function tryParseLlama3(raw: string): { messages: ParsedMessage[]; opensThinking: boolean } | null {
  if (!raw.includes("<|start_header_id|>")) return null;
  const re = /<\|start_header_id\|>([^<]+)<\|end_header_id\|>\s*([\s\S]*?)(?:<\|eot_id\|>|$)/g;
  const messages: ParsedMessage[] = [];
  let opensThinking = false;
  let match: RegExpExecArray | null;

  while ((match = re.exec(raw)) !== null) {
    const role = normalizeRole(match[1]);
    const body = match[2].replace(/\r\n?/g, "\n").trim();
    if (role === "assistant" && (!body || /^<(?:think|thought|reasoning)>$/i.test(body))) {
      if (/<(?:think|thought|reasoning)>$/i.test(body)) opensThinking = true;
      continue;
    }
    messages.push({
      role,
      rawText: body,
      blocks: role === "assistant" ? parseStructuredBlocks(body) : body ? [{ kind: "text", text: body }] : [],
    });
  }
  return messages.length ? { messages, opensThinking } : null;
}

function tryParseGemma(raw: string): { messages: ParsedMessage[]; opensThinking: boolean } | null {
  if (!raw.includes("<start_of_turn>")) return null;
  const re = /<start_of_turn>([a-zA-Z0-9_-]+)[ \t]*\n?([\s\S]*?)(?:<end_of_turn>|$)/g;
  const messages: ParsedMessage[] = [];
  let opensThinking = false;
  let match: RegExpExecArray | null;

  while ((match = re.exec(raw)) !== null) {
    const role = normalizeRole(match[1]);
    const body = match[2].replace(/\r\n?/g, "\n").trim();
    if (role === "assistant" && (!body || /^<(?:think|thought|reasoning)>$/i.test(body))) {
      if (/<(?:think|thought|reasoning)>$/i.test(body)) opensThinking = true;
      continue;
    }
    messages.push({
      role,
      rawText: body,
      blocks: role === "assistant" ? parseStructuredBlocks(body) : body ? [{ kind: "text", text: body }] : [],
    });
  }
  return messages.length ? { messages, opensThinking } : null;
}

/**
 * Parse tokenizer-decoded ChatML/Qwen transcripts where special tokens were stripped
 * (`skip_special_tokens=True`), leaving bare role lines:
 *   system\n...\nuser\n...\nassistant\n<think>
 */
function tryParseDecodedRoleTranscript(raw: string): { messages: ParsedMessage[]; opensThinking: boolean } | null {
  const lines = raw.replace(/\r\n?/g, "\n").split("\n");
  if (lines.length < 3) return null;

  const firstRole = lines[0].trim().toLowerCase();
  if (firstRole !== "system" && firstRole !== "developer" && firstRole !== "user") {
    return null;
  }

  const boundaries: Array<{ lineIndex: number; role: ChatRole }> = [];
  let inTools = false;
  let inFence = false;
  let inToolCall = false;
  let inToolResponse = false;

  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (/^(```|~~~)/.test(trimmed)) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    if (/<tools>/i.test(trimmed)) inTools = true;
    if (/<\/tools>/i.test(trimmed)) {
      inTools = false;
      continue;
    }
    if (/<tool_call>/i.test(trimmed)) inToolCall = true;
    if (/<\/tool_call>/i.test(trimmed)) {
      inToolCall = false;
      continue;
    }
    if (/<tool_response>/i.test(trimmed)) inToolResponse = true;
    if (/<\/tool_response>/i.test(trimmed)) {
      inToolResponse = false;
      continue;
    }
    if (inTools || inToolCall || inToolResponse) continue;

    if (
      trimmed === "system" ||
      trimmed === "developer" ||
      trimmed === "user" ||
      trimmed === "assistant" ||
      trimmed === "tool"
    ) {
      boundaries.push({ lineIndex: i, role: normalizeRole(trimmed) });
    }
  }

  // Require at least two role headers (e.g. system+user or user+assistant) so plain text
  // that happens to start with "user" on line 1 is not misclassified.
  if (boundaries.length < 2) return null;
  const distinctRoles = new Set(boundaries.map((b) => b.role));
  if (distinctRoles.size < 2) return null;

  const messages: ParsedMessage[] = [];
  let opensThinking = false;

  for (let b = 0; b < boundaries.length; b++) {
    const start = boundaries[b].lineIndex + 1;
    const end = b + 1 < boundaries.length ? boundaries[b + 1].lineIndex : lines.length;
    const role = boundaries[b].role;
    const body = lines.slice(start, end).join("\n").trim();

    if (
      b === boundaries.length - 1 &&
      role === "assistant" &&
      (!body || /^<(?:think|thought|reasoning)>$/i.test(body))
    ) {
      if (/<(?:think|thought|reasoning)>$/i.test(body)) opensThinking = true;
      continue;
    }
    messages.push({
      role,
      rawText: body,
      blocks:
        role === "assistant"
          ? parseStructuredBlocks(body)
          : role === "tool"
            ? [parseToolResponseBody(body)]
            : body
              ? [{ kind: "text", text: body }]
              : [],
    });
  }

  return messages.length ? { messages, opensThinking } : null;
}

export function parseCompletionPrompt(rawPrompt: string): ParsedPrompt {
  const normalized = rawPrompt.replace(/\r\n?/g, "\n");
  let format: ParsedPrompt["format"] = "plain";
  let messages: ParsedMessage[] = [];
  let tools: ParsedToolDef[] = [];
  let opensThinking = false;

  const openAi = tryParseOpenAiJsonMessages(normalized);
  if (openAi) {
    format = "openai_json";
    messages = openAi.messages;
    tools = [...openAi.tools];
    opensThinking = openAi.opensThinking;
  } else {
    const chatml = tryParseChatMl(normalized);
    if (chatml) {
      format = "chatml";
      messages = chatml.messages;
      opensThinking = chatml.opensThinking;
    } else {
      const llama = tryParseLlama3(normalized);
      if (llama) {
        format = "llama3";
        messages = llama.messages;
        opensThinking = llama.opensThinking;
      } else {
        const gemma = tryParseGemma(normalized);
        if (gemma) {
          format = "gemma";
          messages = gemma.messages;
          opensThinking = gemma.opensThinking;
        } else {
          const transcript = tryParseDecodedRoleTranscript(normalized);
          if (transcript) {
            format = "role_transcript";
            messages = transcript.messages;
            opensThinking = transcript.opensThinking;
          }
        }
      }
    }
  }

  if (format === "plain") {
    const trimmed = normalized.trim();
    return {
      format: "plain",
      systemPrompt: null,
      tools: [],
      contextMessages: [],
      problemText: trimmed,
      messages: trimmed ? [{ role: "user", rawText: trimmed, blocks: [{ kind: "text", text: trimmed }] }] : [],
      opensThinking: false,
      headline: cleanHeadline(trimmed),
    };
  }

  // Separate system/developer messages and extract embedded `<tools>...</tools>` definitions.
  const systemParts: string[] = [];
  const conversation: ParsedMessage[] = [];

  for (const msg of messages) {
    if (msg.role === "system" || msg.role === "developer") {
      const { cleanedSystem, tools: embedded } = extractEmbeddedTools(msg.rawText);
      if (embedded.length) tools.push(...embedded);
      if (cleanedSystem) systemParts.push(cleanedSystem);
    } else {
      conversation.push(msg);
    }
  }

  // Identify the last user message as the primary Problem; earlier messages become contextMessages.
  let lastUserIdx = -1;
  for (let i = conversation.length - 1; i >= 0; i--) {
    if (conversation[i].role === "user") {
      lastUserIdx = i;
      break;
    }
  }

  let problemText = "";
  let contextMessages: ParsedMessage[] = [];
  if (lastUserIdx >= 0) {
    problemText = conversation[lastUserIdx].rawText.trim();
    contextMessages = conversation.filter((_, idx) => idx !== lastUserIdx);
  } else if (conversation.length > 0) {
    problemText = conversation[conversation.length - 1].rawText.trim();
    contextMessages = conversation.slice(0, -1);
  } else {
    problemText = systemParts.join("\n\n").trim();
  }

  // Deduplicate tools by name while preserving order.
  const seenTools = new Set<string>();
  const dedupedTools = tools.filter((tool) => {
    if (seenTools.has(tool.name)) return false;
    seenTools.add(tool.name);
    return true;
  });

  const systemPrompt = systemParts.length ? systemParts.join("\n\n").trim() : null;
  const headline = cleanHeadline(problemText || systemPrompt || normalized);

  return {
    format,
    systemPrompt,
    tools: dedupedTools,
    contextMessages,
    problemText,
    messages: conversation,
    opensThinking,
    headline,
  };
}

/** Extract a clean single-line problem headline directly from a full or partial prompt string. */
export function extractPromptHeadline(rawPrompt: string, promptPreview?: string | null, maxLen = 140): string {
  if (promptPreview && promptPreview.trim()) {
    return cleanHeadline(promptPreview, maxLen);
  }
  const parsed = parseCompletionPrompt(rawPrompt);
  if (parsed.problemText && parsed.format !== "plain") {
    return cleanHeadline(parsed.problemText, maxLen);
  }
  // If rawPrompt was backend-truncated before reaching the `user` section (legacy summaries),
  // avoid showing raw JSON `<tools>` noise in the card snippet.
  const stripped = rawPrompt
    .replace(/^system\s*\n/i, "")
    .replace(/<tools>[\s\S]*$/i, "")
    .replace(/# Tools[\s\S]*$/i, "")
    .trim();
  return cleanHeadline(stripped || rawPrompt, maxLen);
}

function summarizeBlocks(blocks: ParsedBlock[], turnCount: number): { stats: ParsedResponseStats; previewText: string } {
  let toolCallCount = 0;
  let toolResponseCount = 0;
  let thinkingCount = 0;
  let thinkingChars = 0;
  let hasErrorSentinel = false;
  let hasFinalText = false;
  let firstText = "";
  let firstToolSummary = "";
  let firstThought = "";
  let firstSentinel = "";

  for (const block of blocks) {
    switch (block.kind) {
      case "thinking":
        thinkingCount += 1;
        thinkingChars += block.text.length;
        if (!firstThought && block.text) firstThought = block.text;
        break;
      case "tool_call":
        toolCallCount += 1;
        if (!firstToolSummary) {
          const argPreview = block.params[0]?.value ?? block.rawArgs ?? "";
          firstToolSummary = argPreview ? `${block.name}(${cleanHeadline(argPreview, 80)})` : `${block.name}()`;
        }
        break;
      case "tool_response":
        toolResponseCount += 1;
        break;
      case "sentinel":
        if (block.tone === "error") hasErrorSentinel = true;
        if (!firstSentinel) firstSentinel = block.label;
        break;
      case "text":
        if (block.text.trim()) {
          hasFinalText = true;
          firstText = block.text;
        }
        break;
    }
  }

  const previewText = cleanHeadline(firstSentinel || firstText || firstToolSummary || firstThought, 220);
  return {
    stats: {
      turnCount,
      toolCallCount,
      toolResponseCount,
      thinkingCount,
      thinkingChars,
      hasErrorSentinel,
      hasFinalText,
    },
    previewText,
  };
}

function parseObservationText(rawObs: string): ParsedBlock[] {
  const cleaned = rawObs
    .replace(/\r\n?/g, "\n")
    .trim()
    .replace(/^(?:user|tool)\s*\n/i, "")
    .trim();
  if (!cleaned) return [];
  if (/<tool_response>/i.test(cleaned)) {
    return parseStructuredBlocks(cleaned);
  }
  return [parseToolResponseBody(cleaned)];
}

export function parseCompletionResponse(
  rawText: string,
  options: { promptOpensThink?: boolean; truncated?: boolean } = {},
): ParsedResponse {
  const normalized = rawText.replace(/\r\n?/g, "\n");
  const trimmed = normalized.trim();

  // 1. Empty or known environment error sentinels (`[env_error: no turns]`, `[empty episode]`).
  if (!trimmed) {
    const sentinel: ParsedBlock = { kind: "sentinel", label: "Empty response", tone: "muted" };
    return {
      format: "sentinel",
      turns: [],
      blocks: [sentinel],
      ...summarizeBlocks([sentinel], 0),
    };
  }
  const sentinelMatch = /^\[(env_error:\s*[^\]]+|empty episode|error:\s*[^\]]+)\]$/i.exec(trimmed);
  if (sentinelMatch) {
    const label = sentinelMatch[1].trim();
    const isErr = /error/i.test(label);
    const sentinel: ParsedBlock = { kind: "sentinel", label, tone: isErr ? "error" : "muted" };
    return {
      format: "sentinel",
      turns: [],
      blocks: [sentinel],
      ...summarizeBlocks([sentinel], 0),
    };
  }

  // 2. OpenAI JSON message or message array as response.
  const openAi = tryParseOpenAiJsonMessages(trimmed);
  if (openAi) {
    const allBlocks = openAi.messages.flatMap((msg) => msg.blocks);
    return {
      format: "openai_json",
      turns: [],
      blocks: allBlocks,
      ...summarizeBlocks(allBlocks, openAi.messages.length),
    };
  }

  // 3. Multi-turn RL/agentic trajectory (`[Turn 0 | r=0]\nAction: ...\nObservation: ...`).
  const turnHeaderRe = /^\[Turn\s+(\d+)(?:\s*\|\s*r=([^\]]+))?\]\s*$/gm;
  const turnMatches: Array<{ index: number; end: number; turnIndex: number; reward: string | null }> = [];
  let tm: RegExpExecArray | null;
  while ((tm = turnHeaderRe.exec(normalized)) !== null) {
    turnMatches.push({
      index: tm.index,
      end: tm.index + tm[0].length,
      turnIndex: Number(tm[1]),
      reward: tm[2]?.trim() ?? null,
    });
  }

  if (turnMatches.length > 0) {
    const turns: ParsedTurn[] = [];
    const flatBlocks: ParsedBlock[] = [];

    for (let i = 0; i < turnMatches.length; i++) {
      const start = turnMatches[i].end;
      const end = i + 1 < turnMatches.length ? turnMatches[i + 1].index : normalized.length;
      const slice = normalized.slice(start, end).trim();
      const isLastTurn = i === turnMatches.length - 1;

      // Split `Action:` and `Observation:` (top-level line prefix).
      const obsRe = /^Observation:[ \t]*/m;
      const obsMatch = obsRe.exec(slice);
      let actionRaw = obsMatch ? slice.slice(0, obsMatch.index).trim() : slice;
      const obsRaw = obsMatch ? slice.slice(obsMatch.index + obsMatch[0].length).trim() : "";

      actionRaw = actionRaw.replace(/^Action:[ \t]*/i, "");
      const actionBlocks = parseStructuredBlocks(actionRaw, {
        implicitOpenThink: options.promptOpensThink || i === 0,
        truncated: isLastTurn && Boolean(options.truncated),
      });
      const observationBlocks = obsRaw ? parseObservationText(obsRaw) : [];

      turns.push({
        turnIndex: turnMatches[i].turnIndex,
        reward: turnMatches[i].reward,
        actionBlocks,
        observationBlocks,
      });
      flatBlocks.push(...actionBlocks, ...observationBlocks);
    }

    return {
      format: "agent_turns",
      turns,
      blocks: flatBlocks,
      ...summarizeBlocks(flatBlocks, turns.length),
    };
  }

  // 4. Single-turn structured completion (`<think>`, `<tool_call>`, `<tool_response>`, or plain prose).
  const blocks = parseStructuredBlocks(normalized, {
    implicitOpenThink: Boolean(options.promptOpensThink),
    truncated: Boolean(options.truncated),
  });
  const hasStructure = blocks.some((b) => b.kind !== "text");
  return {
    format: hasStructure ? "structured_blocks" : "plain",
    turns: [],
    blocks,
    ...summarizeBlocks(blocks, 0),
  };
}
