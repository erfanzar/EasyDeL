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

const ROLE_MAP: Record<string, ChatRole> = {
  model: "assistant",
  assistant: "assistant",
  developer: "developer",
  system: "system",
  user: "user",
  tool: "tool",
  function: "function",
};
const normalizeRole = (raw: string): ChatRole => ROLE_MAP[raw.trim().toLowerCase()] ?? "assistant";
const isRole = (v: unknown): v is string => typeof v === "string" && v.toLowerCase() in ROLE_MAP;
const isObj = (v: unknown): v is Record<string, unknown> => Boolean(v && typeof v === "object" && !Array.isArray(v));
const normNL = (s: string) => s.replace(/\r\n?/g, "\n");
const tryJson = (s: string): { ok: true; val: unknown } | { ok: false } => {
  try {
    return { ok: true, val: JSON.parse(s) };
  } catch {
    return { ok: false };
  }
};
const OPEN_THINK_ONLY_RE = /^<(?:think|thought|reasoning)>$/i;

export function cleanHeadline(text: string, maxLen = 140): string {
  const collapsed = normNL(text)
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
    return content
      .map((p) => {
        if (typeof p === "string") return p;
        if (!isObj(p)) return "";
        if (typeof p.text === "string") return p.text;
        if (typeof p.content === "string") return p.content;
        return p.type === "image_url" || p.type === "input_image"
          ? "[image]"
          : p.type === "input_audio"
            ? "[audio]"
            : "";
      })
      .filter(Boolean)
      .join("\n");
  }
  try {
    return JSON.stringify(content, null, 2);
  } catch {
    return String(content);
  }
}

function parseToolDefObject(obj: unknown): ParsedToolDef | null {
  if (!isObj(obj)) return null;
  const fn = obj.type === "function" && isObj(obj.function) ? obj.function : obj;
  if (typeof fn.name !== "string" || !fn.name.trim()) return null;
  const parameters = isObj(fn.parameters) ? fn.parameters : undefined;
  const required = Array.isArray(parameters?.required)
    ? parameters.required.filter((i): i is string => typeof i === "string")
    : undefined;
  return {
    name: fn.name.trim(),
    description: typeof fn.description === "string" ? fn.description.trim() : "",
    parameters,
    required,
  };
}

function parseToolArgs(rawArgVal: unknown, trimString = false): { params: ParsedToolParam[]; rawArgs?: string } {
  const toParams = (obj: Record<string, unknown>) =>
    Object.entries(obj).map(([key, v]) => ({ key, value: typeof v === "string" ? v : JSON.stringify(v, null, 2) }));
  if (typeof rawArgVal === "string") {
    const text = trimString ? rawArgVal.trim() : rawArgVal;
    const parsed = tryJson(text);
    return parsed.ok && isObj(parsed.val) ? { params: toParams(parsed.val) } : { params: [], rawArgs: text };
  }
  return { params: isObj(rawArgVal) ? toParams(rawArgVal) : [] };
}

export function extractEmbeddedTools(systemText: string): { cleanedSystem: string; tools: ParsedToolDef[] } {
  const tools: ParsedToolDef[] = [];
  let hasToolTag = false;
  const push = (v: unknown) => {
    const d = parseToolDefObject(v);
    if (d) tools.push(d);
  };
  const stripped = systemText.replace(/<tools>\s*([\s\S]*?)\s*<\/tools>/gi, (_full, inner: string) => {
    hasToolTag = true;
    const trimmed = inner.trim();
    if (!trimmed) return "";
    if (trimmed.startsWith("[") || trimmed.startsWith("{")) {
      const p = tryJson(trimmed);
      if (p.ok) {
        if (Array.isArray(p.val)) {
          p.val.forEach(push);
          return "";
        }
        if (parseToolDefObject(p.val)) {
          push(p.val);
          return "";
        }
      }
    }
    for (const line of trimmed.split("\n")) {
      const c = line.trim();
      const p = c.startsWith("{") ? tryJson(c) : null;
      if (p?.ok) push(p.val);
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
  return rawCalls.filter(isObj).map((rec) => {
    const fn = isObj(rec.function) ? rec.function : rec;
    return {
      kind: "tool_call",
      name: typeof fn.name === "string" ? fn.name.trim() : "tool",
      ...parseToolArgs(fn.arguments ?? rec.arguments, true),
      callId: typeof rec.id === "string" ? rec.id : undefined,
    };
  });
}

function parseToolResponseBody(
  rawBody: string,
  meta?: { toolName?: string; callId?: string },
): Extract<ParsedBlock, { kind: "tool_response" }> {
  const normalized = normNL(rawBody).trim();
  const exitMatch = /^exit_code\s*=\s*(-?\d+)\s*(?:\n|$)/i.exec(normalized);
  const exitCode = exitMatch ? Number(exitMatch[1]) : null;
  const rest = exitMatch ? normalized.slice(exitMatch[0].length) : normalized;
  const outM = /^---\s*stdout\s*---\s*\n?/im.exec(rest);
  const errM = /^---\s*stderr\s*---\s*\n?/im.exec(rest);
  const cut = (m: RegExpExecArray | null, other: RegExpExecArray | null) =>
    m
      ? rest.slice(m.index + m[0].length, other && m.index < other.index ? other.index : undefined).trimEnd()
      : undefined;
  return {
    kind: "tool_response",
    body: normalized,
    exitCode,
    stdout: cut(outM, errM),
    stderr: cut(errM, outM),
    ...meta,
  };
}

function parseSingleToolCall(innerRaw: string, truncated = false): Extract<ParsedBlock, { kind: "tool_call" }> {
  const inner = normNL(innerRaw).trim();
  const fnOpen = /<function\s*=\s*([^\s>]+)\s*>/i.exec(inner);
  if (fnOpen) {
    const body = inner.slice(fnOpen.index + fnOpen[0].length).replace(/<\/function>\s*$/i, "");
    const params = [
      ...body.matchAll(/<parameter\s*=\s*([^\s>]+)\s*>([\s\S]*?)(?:<\/parameter>|(?=<parameter\s*=)|$)/gi),
    ].map((m) => ({ key: m[1].trim(), value: m[2].replace(/^\n/, "").replace(/\n$/, "") }));
    return {
      kind: "tool_call",
      name: fnOpen[1].trim(),
      params,
      rawArgs: params.length ? undefined : body.trim() || undefined,
      truncated: truncated || !/<\/function>/i.test(inner) || undefined,
    };
  }
  if (inner.startsWith("{")) {
    const parsed = tryJson(inner);
    if (parsed.ok && isObj(parsed.val)) {
      const name = typeof parsed.val.name === "string" ? parsed.val.name.trim() : "tool";
      return {
        kind: "tool_call",
        name,
        ...parseToolArgs(parsed.val.arguments ?? parsed.val.parameters),
        truncated: truncated || undefined,
      };
    }
    return {
      kind: "tool_call",
      name: /"name"\s*:\s*"([^"]+)"/.exec(inner)?.[1] ?? "tool",
      params: [],
      rawArgs: inner,
      truncated: true,
    };
  }
  return { kind: "tool_call", name: "tool", params: [], rawArgs: inner, truncated: truncated || undefined };
}

export function parseStructuredBlocks(
  rawText: string,
  options: { implicitOpenThink?: boolean; truncated?: boolean } = {},
): ParsedBlock[] {
  let working = normNL(rawText);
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
    const start = match.index + match[0].length;
    const closeRe =
      match[0].toLowerCase() === "<|thought|>" ? /<\|\/thought\|>|<\/\|thought\|>/i : new RegExp(`</${tag}>`, "i");
    const rest = working.slice(start);
    const closeMatch = closeRe.exec(rest);
    const inner = closeMatch ? rest.slice(0, closeMatch.index) : rest;
    if (tag === "tool_call") blocks.push(parseSingleToolCall(inner, !closeMatch));
    else if (tag === "tool_response") blocks.push(parseToolResponseBody(inner));
    else if (inner.trim() || !closeMatch)
      blocks.push({ kind: "thinking", text: inner.trim(), truncated: !closeMatch || undefined });
    cursor = closeMatch ? start + closeMatch.index + closeMatch[0].length : working.length;
  }
  return blocks;
}

function tryParseOpenAiJsonMessages(
  raw: string,
): { messages: ParsedMessage[]; tools: ParsedToolDef[]; opensThinking: boolean } | null {
  const trimmed = raw.trim();
  if (!trimmed.startsWith("[") && !trimmed.startsWith("{")) return null;
  const res = tryJson(trimmed);
  if (!res.ok) return null;
  const parsed = res.val;
  let rawMessages: unknown[] | null = null;
  const tools: ParsedToolDef[] = [];
  if (Array.isArray(parsed)) rawMessages = parsed;
  else if (isObj(parsed)) {
    if (Array.isArray(parsed.messages)) {
      rawMessages = parsed.messages;
      if (Array.isArray(parsed.tools))
        parsed.tools.forEach((i) => {
          const d = parseToolDefObject(i);
          if (d) tools.push(d);
        });
    } else if (isRole(parsed.role)) rawMessages = [parsed];
  }
  if (!rawMessages?.length || !rawMessages.every((i) => isObj(i) && isRole(i.role))) return null;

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
    const blocks: ParsedBlock[] = reasoning.trim() ? [{ kind: "thinking", text: reasoning.trim() }] : [];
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

const msgForRole = (role: ChatRole, body: string, parseTool = false): ParsedMessage => ({
  role,
  rawText: body,
  blocks:
    role === "assistant"
      ? parseStructuredBlocks(body)
      : parseTool && role === "tool"
        ? [parseToolResponseBody(body)]
        : body
          ? [{ kind: "text", text: body }]
          : [],
});

function tryParseDelimitedMessages(raw: string, marker: string, re: RegExp) {
  if (!raw.includes(marker)) return null;
  const messages: ParsedMessage[] = [];
  let opensThinking = false;
  for (const m of raw.matchAll(re)) {
    const role = normalizeRole(m[1]);
    const body = normNL(m[2]).trim();
    if (role === "assistant" && (!body || OPEN_THINK_ONLY_RE.test(body))) {
      if (OPEN_THINK_ONLY_RE.test(body)) opensThinking = true;
      continue;
    }
    messages.push(msgForRole(role, body));
  }
  return messages.length ? { messages, opensThinking } : null;
}

function tryParseDecodedRoleTranscript(raw: string) {
  const lines = normNL(raw).split("\n");
  if (lines.length < 3 || !/^(system|developer|user)$/.test(lines[0]?.trim().toLowerCase() ?? "")) return null;
  const boundaries: Array<{ lineIndex: number; role: ChatRole }> = [];
  let inFence = false;
  let openTag: string | null = null;
  for (let i = 0; i < lines.length; i++) {
    const t = lines[i].trim();
    if (/^(```|~~~)/.test(t)) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    const opened = /<(tools|tool_call|tool_response)>/i.exec(t)?.[1].toLowerCase();
    if (opened && !openTag) openTag = opened;
    if (openTag && new RegExp(`</${openTag}>`, "i").test(t)) {
      openTag = null;
      continue;
    }
    if (!openTag && /^(system|developer|user|assistant|tool)$/.test(t))
      boundaries.push({ lineIndex: i, role: normalizeRole(t) });
  }
  if (boundaries.length < 2 || new Set(boundaries.map((b) => b.role)).size < 2) return null;
  const messages: ParsedMessage[] = [];
  let opensThinking = false;
  boundaries.forEach((b, idx) => {
    const body = lines
      .slice(b.lineIndex + 1, boundaries[idx + 1]?.lineIndex ?? lines.length)
      .join("\n")
      .trim();
    if (idx === boundaries.length - 1 && b.role === "assistant" && (!body || OPEN_THINK_ONLY_RE.test(body))) {
      if (OPEN_THINK_ONLY_RE.test(body)) opensThinking = true;
      return;
    }
    messages.push(msgForRole(b.role, body, true));
  });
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
  const normalized = normNL(rawPrompt);
  const hit = PROMPT_PARSERS.map((e) => ({ format: e.format, parsed: e.parse(normalized) })).find((x) => x.parsed);
  if (!hit?.parsed) {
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
  const tools = [...(hit.parsed.tools ?? [])];
  const systemParts: string[] = [];
  const conversation: ParsedMessage[] = [];
  for (const msg of hit.parsed.messages) {
    if (msg.role === "system" || msg.role === "developer") {
      const { cleanedSystem, tools: embedded } = extractEmbeddedTools(msg.rawText);
      tools.push(...embedded);
      if (cleanedSystem) systemParts.push(cleanedSystem);
    } else conversation.push(msg);
  }
  const lastUserIdx = conversation.map((m) => m.role).lastIndexOf("user");
  const pickIdx = lastUserIdx >= 0 ? lastUserIdx : conversation.length - 1;
  const problemText = pickIdx >= 0 ? conversation[pickIdx].rawText.trim() : systemParts.join("\n\n").trim();
  const contextMessages = pickIdx >= 0 ? conversation.filter((_, i) => i !== pickIdx) : [];
  const seen = new Set<string>();
  const systemPrompt = systemParts.length ? systemParts.join("\n\n").trim() : null;
  return {
    format: hit.format,
    systemPrompt,
    tools: tools.filter((t) => !seen.has(t.name) && Boolean(seen.add(t.name))),
    contextMessages,
    problemText,
    messages: conversation,
    opensThinking: hit.parsed.opensThinking,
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
  let firstText = "",
    firstTool = "",
    firstThought = "",
    firstSentinel = "";
  for (const b of blocks) {
    if (b.kind === "thinking") {
      stats.thinkingCount++;
      stats.thinkingChars += b.text.length;
      if (!firstThought && b.text) firstThought = b.text;
    } else if (b.kind === "tool_call") {
      stats.toolCallCount++;
      if (!firstTool) {
        const arg = b.params[0]?.value ?? b.rawArgs ?? "";
        firstTool = arg ? `${b.name}(${cleanHeadline(arg, 80)})` : `${b.name}()`;
      }
    } else if (b.kind === "tool_response") stats.toolResponseCount++;
    else if (b.kind === "sentinel") {
      if (b.tone === "error") stats.hasErrorSentinel = true;
      if (!firstSentinel) firstSentinel = b.label;
    } else if (b.text.trim()) {
      stats.hasFinalText = true;
      firstText = b.text;
    }
  }
  return { stats, previewText: cleanHeadline(firstSentinel || firstText || firstTool || firstThought, 220) };
}

export function parseCompletionResponse(
  rawText: string,
  options: { promptOpensThink?: boolean; truncated?: boolean } = {},
): ParsedResponse {
  const normalized = normNL(rawText);
  const trimmed = normalized.trim();
  const sentinel = (label: string, tone: "error" | "muted"): ParsedResponse => {
    const b: ParsedBlock = { kind: "sentinel", label, tone };
    return { format: "sentinel", turns: [], blocks: [b], ...summarizeBlocks([b], 0) };
  };
  if (!trimmed) return sentinel("Empty response", "muted");
  const sentinelMatch = /^\[(env_error:\s*[^\]]+|empty episode|error:\s*[^\]]+)\]$/i.exec(trimmed);
  if (sentinelMatch) return sentinel(sentinelMatch[1].trim(), /error/i.test(sentinelMatch[1]) ? "error" : "muted");
  const openAi = tryParseOpenAiJsonMessages(trimmed);
  if (openAi) {
    const blocks = openAi.messages.flatMap((m) => m.blocks);
    return { format: "openai_json", turns: [], blocks, ...summarizeBlocks(blocks, openAi.messages.length) };
  }
  const turnMatches = [...normalized.matchAll(/^\[Turn\s+(\d+)(?:\s*\|\s*r=([^\]]+))?\]\s*$/gm)];
  if (turnMatches.length > 0) {
    const flatBlocks: ParsedBlock[] = [];
    const turns = turnMatches.map((m, i) => {
      const slice = normalized.slice(m.index! + m[0].length, turnMatches[i + 1]?.index ?? normalized.length).trim();
      const obsM = /^Observation:[ \t]*/m.exec(slice);
      const actionRaw = (obsM ? slice.slice(0, obsM.index).trim() : slice).replace(/^Action:[ \t]*/i, "");
      const obsRaw = obsM
        ? slice
            .slice(obsM.index + obsM[0].length)
            .trim()
            .replace(/^(?:user|tool)\s*\n/i, "")
            .trim()
        : "";
      const actionBlocks = parseStructuredBlocks(actionRaw, {
        implicitOpenThink: options.promptOpensThink || i === 0,
        truncated: i === turnMatches.length - 1 && Boolean(options.truncated),
      });
      const observationBlocks = obsRaw
        ? /<tool_response>/i.test(obsRaw)
          ? parseStructuredBlocks(obsRaw)
          : [parseToolResponseBody(obsRaw)]
        : [];
      flatBlocks.push(...actionBlocks, ...observationBlocks);
      return { turnIndex: Number(m[1]), reward: m[2]?.trim() ?? null, actionBlocks, observationBlocks };
    });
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
