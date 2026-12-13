// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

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

const VALID_ROLES = new Set(["system", "developer", "user", "assistant", "tool", "function", "model"]);
const ROLE_MAP: Record<string, ChatRole> = {
  model: "assistant",
  developer: "developer",
  system: "system",
  user: "user",
  tool: "tool",
  function: "function",
};

const normalizeRole = (raw: string): ChatRole => ROLE_MAP[raw.trim().toLowerCase()] ?? "assistant";
const isPlainObject = (v: unknown): v is Record<string, unknown> =>
  Boolean(v && typeof v === "object" && !Array.isArray(v));

export function cleanHeadline(text: string, maxLen = 140): string {
  const collapsed = text
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map((line) => line.replace(/^#{1,6}\s+/, "").trim())
    .filter(Boolean)
    .join(" ")
    .replace(/\s+/g, " ")
    .trim();
  return collapsed.length <= maxLen ? collapsed : `${collapsed.slice(0, Math.max(0, maxLen - 1)).trimEnd()}…`;
}

function stringifyContentField(content: unknown): string {
  if (typeof content === "string") return content;
  if (content == null) return "";
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const part of content) {
      if (typeof part === "string") parts.push(part);
      else if (part && typeof part === "object") {
        const rec = part as Record<string, unknown>;
        if (typeof rec.text === "string") parts.push(rec.text);
        else if (typeof rec.content === "string") parts.push(rec.content);
        else if (rec.type === "image_url" || rec.type === "input_image") parts.push("[image]");
        else if (rec.type === "input_audio") parts.push("[audio]");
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
  if (!isPlainObject(obj)) return null;
  const fn = obj.type === "function" && isPlainObject(obj.function) ? obj.function : obj;
  if (typeof fn.name !== "string" || !fn.name.trim()) return null;
  const parameters = isPlainObject(fn.parameters) ? fn.parameters : undefined;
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

function parseToolArgs(rawArgVal: unknown, trimString = false): { params: ParsedToolParam[]; rawArgs?: string } {
  const params: ParsedToolParam[] = [];
  const pushObj = (obj: Record<string, unknown>) => {
    for (const [k, v] of Object.entries(obj)) {
      params.push({ key: k, value: typeof v === "string" ? v : JSON.stringify(v, null, 2) });
    }
  };
  if (typeof rawArgVal === "string") {
    const text = trimString ? rawArgVal.trim() : rawArgVal;
    try {
      const parsed = JSON.parse(text);
      if (isPlainObject(parsed)) {
        pushObj(parsed);
        return { params };
      }
      return { params, rawArgs: text };
    } catch {
      return { params, rawArgs: text };
    }
  }
  if (isPlainObject(rawArgVal)) pushObj(rawArgVal);
  return { params };
}

export function extractEmbeddedTools(systemText: string): { cleanedSystem: string; tools: ParsedToolDef[] } {
  const tools: ParsedToolDef[] = [];
  let hasToolTag = false;
  const pushItem = (val: unknown) => {
    const def = parseToolDefObject(val);
    if (def) tools.push(def);
  };

  const stripped = systemText.replace(/<tools>\s*([\s\S]*?)\s*<\/tools>/gi, (_full, inner: string) => {
    hasToolTag = true;
    const trimmed = inner.trim();
    if (!trimmed) return "";
    if (trimmed.startsWith("[") || trimmed.startsWith("{")) {
      try {
        const parsed = JSON.parse(trimmed);
        if (Array.isArray(parsed)) {
          parsed.forEach(pushItem);
          return "";
        }
        const single = parseToolDefObject(parsed);
        if (single) {
          tools.push(single);
          return "";
        }
      } catch {
        // Fall through to NDJSON lines.
      }
    }
    for (const line of trimmed.split("\n")) {
      const candidate = line.trim();
      if (!candidate.startsWith("{")) continue;
      try {
        pushItem(JSON.parse(candidate));
      } catch {
        // Ignore non-JSON lines inside <tools>.
      }
    }
    return "";
  });

  if (!hasToolTag) return { cleanedSystem: systemText.trim(), tools };
  const cleanedSystem = stripped
    .replace(/\n{3,}/g, "\n\n")
    .replace(/\n*# Tools\s*\n+You have access to the following functions:\s*(?=\n|$)/gi, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  return { cleanedSystem, tools };
}

function parseOpenAiToolCalls(rawCalls: unknown): ParsedBlock[] {
  if (!Array.isArray(rawCalls)) return [];
  const blocks: ParsedBlock[] = [];
  for (const call of rawCalls) {
    if (!call || typeof call !== "object") continue;
    const rec = call as Record<string, unknown>;
    const fn = isPlainObject(rec.function) ? rec.function : rec;
    const name = typeof fn.name === "string" ? fn.name.trim() : "tool";
    const callId = typeof rec.id === "string" ? rec.id : undefined;
    const { params, rawArgs } = parseToolArgs(fn.arguments ?? rec.arguments, true);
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
  const outMatch = /^---\s*stdout\s*---\s*\n?/im.exec(rest);
  const errMatch = /^---\s*stderr\s*---\s*\n?/im.exec(rest);
  let stdout: string | undefined;
  let stderr: string | undefined;
  if (outMatch && errMatch) {
    if (outMatch.index < errMatch.index) {
      stdout = rest.slice(outMatch.index + outMatch[0].length, errMatch.index).trimEnd();
      stderr = rest.slice(errMatch.index + errMatch[0].length).trimEnd();
    } else {
      stderr = rest.slice(errMatch.index + errMatch[0].length, outMatch.index).trimEnd();
      stdout = rest.slice(outMatch.index + outMatch[0].length).trimEnd();
    }
  } else if (outMatch) {
    stdout = rest.slice(outMatch.index + outMatch[0].length).trimEnd();
  } else if (errMatch) {
    stderr = rest.slice(errMatch.index + errMatch[0].length).trimEnd();
  }
  return { kind: "tool_response", body: normalized, exitCode, stdout, stderr, ...meta };
}

function parseSingleToolCall(innerRaw: string, truncated = false): Extract<ParsedBlock, { kind: "tool_call" }> {
  const inner = innerRaw.replace(/\r\n?/g, "\n").trim();
  const fnOpen = /<function\s*=\s*([^\s>]+)\s*>/i.exec(inner);
  if (fnOpen) {
    const body = inner.slice(fnOpen.index + fnOpen[0].length).replace(/<\/function>\s*$/i, "");
    const params: ParsedToolParam[] = [];
    const paramRe = /<parameter\s*=\s*([^\s>]+)\s*>([\s\S]*?)(?:<\/parameter>|(?=<parameter\s*=)|$)/gi;
    let match: RegExpExecArray | null;
    while ((match = paramRe.exec(body)) !== null) {
      params.push({ key: match[1].trim(), value: match[2].replace(/^\n/, "").replace(/\n$/, "") });
    }
    return {
      kind: "tool_call",
      name: fnOpen[1].trim(),
      params,
      rawArgs: params.length ? undefined : body.trim() || undefined,
      truncated: truncated || !/<\/function>/i.test(inner) || undefined,
    };
  }
  if (inner.startsWith("{")) {
    try {
      const parsed = JSON.parse(inner) as Record<string, unknown>;
      const name = typeof parsed.name === "string" ? parsed.name.trim() : "tool";
      const { params, rawArgs } = parseToolArgs(parsed.arguments ?? parsed.parameters);
      return { kind: "tool_call", name, params, rawArgs, truncated: truncated || undefined };
    } catch {
      const nameGuess = /"name"\s*:\s*"([^"]+)"/.exec(inner)?.[1] ?? "tool";
      return { kind: "tool_call", name: nameGuess, params: [], rawArgs: inner, truncated: true };
    }
  }
  return { kind: "tool_call", name: "tool", params: [], rawArgs: inner, truncated: truncated || undefined };
}

export function parseStructuredBlocks(
  rawText: string,
  options: { implicitOpenThink?: boolean; truncated?: boolean } = {},
): ParsedBlock[] {
  let working = rawText.replace(/\r\n?/g, "\n");
  if (!working.trim()) return [];
  const blocks: ParsedBlock[] = [];

  const firstClose = /<\/(?:think|thought|reasoning)>|<\/\|thought\|>/i.exec(working);
  const firstOpen = /<(?:think|thought|reasoning)>|<\|thought\|>/i.exec(working);
  if (firstClose && (!firstOpen || firstClose.index < firstOpen.index)) {
    const leading = working.slice(0, firstClose.index).trim();
    if (leading) blocks.push({ kind: "thinking", text: leading });
    working = working.slice(firstClose.index + firstClose[0].length);
  } else if (
    options.implicitOpenThink &&
    !firstOpen &&
    !firstClose &&
    !/<tool_call>|<tool_response>/i.test(working) &&
    options.truncated
  ) {
    return [{ kind: "thinking", text: working.trim(), truncated: true }];
  }

  const openTagRe = /<(think|thought|reasoning|tool_call|tool_response)>|<\|thought\|>/gi;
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

    const tag = (match[1] ?? "thought").toLowerCase();
    const contentStart = match.index + match[0].length;
    const closeRe =
      match[0].toLowerCase() === "<|thought|>" ? /<\|\/thought\|>|<\/\|thought\|>/i : new RegExp(`</${tag}>`, "i");
    const rest = working.slice(contentStart);
    const closeMatch = closeRe.exec(rest);
    const inner = closeMatch ? rest.slice(0, closeMatch.index) : rest;
    const isTruncated = !closeMatch;

    if (tag === "tool_call") blocks.push(parseSingleToolCall(inner, isTruncated));
    else if (tag === "tool_response") blocks.push(parseToolResponseBody(inner));
    else if (inner.trim() || isTruncated) {
      blocks.push({ kind: "thinking", text: inner.trim(), truncated: isTruncated || undefined });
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
  if (Array.isArray(parsed)) rawMessages = parsed;
  else if (isPlainObject(parsed)) {
    if (Array.isArray(parsed.messages)) {
      rawMessages = parsed.messages;
      if (Array.isArray(parsed.tools)) {
        for (const item of parsed.tools) {
          const def = parseToolDefObject(item);
          if (def) tools.push(def);
        }
      }
    } else if (typeof parsed.role === "string" && VALID_ROLES.has(parsed.role.toLowerCase())) {
      rawMessages = [parsed];
    }
  }
  if (
    !rawMessages?.length ||
    !rawMessages.every(
      (item) => isPlainObject(item) && typeof item.role === "string" && VALID_ROLES.has(item.role.toLowerCase()),
    )
  ) {
    return null;
  }

  const messages = rawMessages.map((item): ParsedMessage => {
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
    if (reasoning.trim()) blocks.push({ kind: "thinking", text: reasoning.trim() });
    if (role === "tool" || role === "function") {
      blocks.push(
        parseToolResponseBody(content, {
          toolName: name,
          callId: typeof rec.tool_call_id === "string" ? rec.tool_call_id : undefined,
        }),
      );
    } else if (role === "assistant") {
      blocks.push(...parseStructuredBlocks(content), ...parseOpenAiToolCalls(rec.tool_calls));
    } else if (content.trim()) {
      blocks.push({ kind: "text", text: content.trim() });
    }
    return { role, name, blocks, rawText: content };
  });
  return { messages, tools, opensThinking: false };
}

function tryParseDelimitedMessages(
  raw: string,
  marker: string,
  re: RegExp,
): { messages: ParsedMessage[]; opensThinking: boolean } | null {
  if (!raw.includes(marker)) return null;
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

function tryParseDecodedRoleTranscript(raw: string): { messages: ParsedMessage[]; opensThinking: boolean } | null {
  const lines = raw.replace(/\r\n?/g, "\n").split("\n");
  const firstRole = lines[0]?.trim().toLowerCase();
  if (lines.length < 3 || (firstRole !== "system" && firstRole !== "developer" && firstRole !== "user")) return null;

  const boundaries: Array<{ lineIndex: number; role: ChatRole }> = [];
  let inFence = false;
  let inTools = false;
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
    if (!inTools && !inToolCall && !inToolResponse && /^(system|developer|user|assistant|tool)$/.test(trimmed)) {
      boundaries.push({ lineIndex: i, role: normalizeRole(trimmed) });
    }
  }

  if (boundaries.length < 2 || new Set(boundaries.map((b) => b.role)).size < 2) return null;

  const messages: ParsedMessage[] = [];
  let opensThinking = false;
  for (let b = 0; b < boundaries.length; b++) {
    const end = b + 1 < boundaries.length ? boundaries[b + 1].lineIndex : lines.length;
    const role = boundaries[b].role;
    const body = lines
      .slice(boundaries[b].lineIndex + 1, end)
      .join("\n")
      .trim();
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

const PROMPT_PARSERS: Array<{
  format: Exclude<ParsedPrompt["format"], "plain">;
  parse: (raw: string) => { messages: ParsedMessage[]; tools?: ParsedToolDef[]; opensThinking: boolean } | null;
}> = [
  { format: "openai_json", parse: tryParseOpenAiJsonMessages },
  {
    format: "chatml",
    parse: (s) =>
      tryParseDelimitedMessages(
        s,
        "<|im_start|>",
        /<\|im_start\|>([a-zA-Z0-9_-]+)[ \t]*\n?([\s\S]*?)(?:<\|im_end\|>|$)/g,
      ),
  },
  {
    format: "llama3",
    parse: (s) =>
      tryParseDelimitedMessages(
        s,
        "<|start_header_id|>",
        /<\|start_header_id\|>([^<]+)<\|end_header_id\|>\s*([\s\S]*?)(?:<\|eot_id\|>|$)/g,
      ),
  },
  {
    format: "gemma",
    parse: (s) =>
      tryParseDelimitedMessages(
        s,
        "<start_of_turn>",
        /<start_of_turn>([a-zA-Z0-9_-]+)[ \t]*\n?([\s\S]*?)(?:<end_of_turn>|$)/g,
      ),
  },
  { format: "role_transcript", parse: tryParseDecodedRoleTranscript },
];

export function parseCompletionPrompt(rawPrompt: string): ParsedPrompt {
  const normalized = rawPrompt.replace(/\r\n?/g, "\n");
  let format: ParsedPrompt["format"] = "plain";
  let messages: ParsedMessage[] = [];
  const tools: ParsedToolDef[] = [];
  let opensThinking = false;

  for (const entry of PROMPT_PARSERS) {
    const parsed = entry.parse(normalized);
    if (parsed) {
      format = entry.format;
      messages = parsed.messages;
      if (parsed.tools) tools.push(...parsed.tools);
      opensThinking = parsed.opensThinking;
      break;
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

  const systemParts: string[] = [];
  const conversation: ParsedMessage[] = [];
  for (const msg of messages) {
    if (msg.role === "system" || msg.role === "developer") {
      const { cleanedSystem, tools: embedded } = extractEmbeddedTools(msg.rawText);
      tools.push(...embedded);
      if (cleanedSystem) systemParts.push(cleanedSystem);
    } else {
      conversation.push(msg);
    }
  }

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

  const seenTools = new Set<string>();
  const dedupedTools = tools.filter((t) => (seenTools.has(t.name) ? false : (seenTools.add(t.name), true)));
  const systemPrompt = systemParts.length ? systemParts.join("\n\n").trim() : null;
  return {
    format,
    systemPrompt,
    tools: dedupedTools,
    contextMessages,
    problemText,
    messages: conversation,
    opensThinking,
    headline: cleanHeadline(problemText || systemPrompt || normalized),
  };
}

export function extractPromptHeadline(rawPrompt: string, promptPreview?: string | null, maxLen = 140): string {
  if (promptPreview?.trim()) return cleanHeadline(promptPreview, maxLen);
  const parsed = parseCompletionPrompt(rawPrompt);
  if (parsed.problemText && parsed.format !== "plain") return cleanHeadline(parsed.problemText, maxLen);
  const stripped = rawPrompt
    .replace(/^system\s*\n/i, "")
    .replace(/<tools>[\s\S]*$/i, "")
    .replace(/# Tools[\s\S]*$/i, "")
    .trim();
  return cleanHeadline(stripped || rawPrompt, maxLen);
}

function summarizeBlocks(
  blocks: ParsedBlock[],
  turnCount: number,
): { stats: ParsedResponseStats; previewText: string } {
  const stats: ParsedResponseStats = {
    turnCount,
    toolCallCount: 0,
    toolResponseCount: 0,
    thinkingCount: 0,
    thinkingChars: 0,
    hasErrorSentinel: false,
    hasFinalText: false,
  };
  let firstText = "";
  let firstTool = "";
  let firstThought = "";
  let firstSentinel = "";

  for (const block of blocks) {
    if (block.kind === "thinking") {
      stats.thinkingCount += 1;
      stats.thinkingChars += block.text.length;
      if (!firstThought && block.text) firstThought = block.text;
    } else if (block.kind === "tool_call") {
      stats.toolCallCount += 1;
      if (!firstTool) {
        const arg = block.params[0]?.value ?? block.rawArgs ?? "";
        firstTool = arg ? `${block.name}(${cleanHeadline(arg, 80)})` : `${block.name}()`;
      }
    } else if (block.kind === "tool_response") {
      stats.toolResponseCount += 1;
    } else if (block.kind === "sentinel") {
      if (block.tone === "error") stats.hasErrorSentinel = true;
      if (!firstSentinel) firstSentinel = block.label;
    } else if (block.text.trim()) {
      stats.hasFinalText = true;
      firstText = block.text;
    }
  }
  return { stats, previewText: cleanHeadline(firstSentinel || firstText || firstTool || firstThought, 220) };
}

function parseObservationText(rawObs: string): ParsedBlock[] {
  const cleaned = rawObs
    .replace(/\r\n?/g, "\n")
    .trim()
    .replace(/^(?:user|tool)\s*\n/i, "")
    .trim();
  if (!cleaned) return [];
  return /<tool_response>/i.test(cleaned) ? parseStructuredBlocks(cleaned) : [parseToolResponseBody(cleaned)];
}

export function parseCompletionResponse(
  rawText: string,
  options: { promptOpensThink?: boolean; truncated?: boolean } = {},
): ParsedResponse {
  const normalized = rawText.replace(/\r\n?/g, "\n");
  const trimmed = normalized.trim();
  const sentinelResult = (label: string, tone: "error" | "muted"): ParsedResponse => {
    const sentinel: ParsedBlock = { kind: "sentinel", label, tone };
    return { format: "sentinel", turns: [], blocks: [sentinel], ...summarizeBlocks([sentinel], 0) };
  };

  if (!trimmed) return sentinelResult("Empty response", "muted");
  const sentinelMatch = /^\[(env_error:\s*[^\]]+|empty episode|error:\s*[^\]]+)\]$/i.exec(trimmed);
  if (sentinelMatch) {
    const label = sentinelMatch[1].trim();
    return sentinelResult(label, /error/i.test(label) ? "error" : "muted");
  }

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
      const end = i + 1 < turnMatches.length ? turnMatches[i + 1].index : normalized.length;
      const slice = normalized.slice(turnMatches[i].end, end).trim();
      const obsMatch = /^Observation:[ \t]*/m.exec(slice);
      const actionRaw = (obsMatch ? slice.slice(0, obsMatch.index).trim() : slice).replace(/^Action:[ \t]*/i, "");
      const obsRaw = obsMatch ? slice.slice(obsMatch.index + obsMatch[0].length).trim() : "";
      const actionBlocks = parseStructuredBlocks(actionRaw, {
        implicitOpenThink: options.promptOpensThink || i === 0,
        truncated: i === turnMatches.length - 1 && Boolean(options.truncated),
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
    return { format: "agent_turns", turns, blocks: flatBlocks, ...summarizeBlocks(flatBlocks, turns.length) };
  }

  const blocks = parseStructuredBlocks(normalized, {
    implicitOpenThink: Boolean(options.promptOpensThink),
    truncated: Boolean(options.truncated),
  });
  return {
    format: blocks.some((b) => b.kind !== "text") ? "structured_blocks" : "plain",
    turns: [],
    blocks,
    ...summarizeBlocks(blocks, 0),
  };
}
