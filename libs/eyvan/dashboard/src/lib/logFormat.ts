// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { LogEntry } from "../types";

export interface AnsiSegment {
  text: string;
  color?: string;
  bg?: string;
  bold?: boolean;
  dim?: boolean;
  italic?: boolean;
  underline?: boolean;
}
export interface ProgressBarInfo {
  label: string;
  percent: number;
  detail: string;
  framesFolded: number;
}
export interface EnrichedLogEntry {
  raw: LogEntry;
  id: string;
  timestamp?: string;
  level?: LogEntry["level"];
  rank?: string;
  rankNumber?: number;
  component?: string;
  stream: LogEntry["stream"];
  displayText: string;
  plainText: string;
  progress?: ProgressBarInfo;
  dedupKey: string;
}
export interface ProcessedLogRow {
  id: string;
  entry: EnrichedLogEntry;
  count: number;
  ranks: string[];
  progressUpdates: number;
  mergedEntries: EnrichedLogEntry[];
}
export interface ProcessLogOptions {
  dedupe: boolean;
  collapseProgress: boolean;
}

const LOG_LEVEL_MAP: Record<string, NonNullable<LogEntry["level"]>> = {
  TRACE: "DEBUG",
  DEBUG: "DEBUG",
  INFO: "INFO",
  WARN: "WARN",
  WARNING: "WARN",
  ERROR: "ERROR",
  CRITICAL: "ERROR",
  FATAL: "ERROR",
};
const ANSI_16 =
  "black red green yellow blue magenta cyan white bright-black bright-red bright-green bright-yellow bright-blue bright-magenta bright-cyan bright-white"
    .split(" ")
    .map((n) => `var(--ansi-${n})`);
const ansi16Var = (c: number) =>
  c >= 30 && c <= 37 ? ANSI_16[c - 30] : c >= 90 && c <= 97 ? ANSI_16[c - 82] : undefined;
const CUBE_STEPS = [0, 95, 135, 175, 215, 255];
function ansi256ToCss(code: number): string | undefined {
  if (!Number.isInteger(code) || code < 0 || code > 255) return undefined;
  if (code < 16) return ANSI_16[code];
  if (code >= 232) {
    const c = Math.max(88, Math.min(205, 8 + (code - 232) * 10));
    return `rgb(${c}, ${c}, ${c})`;
  }
  const n = code - 16,
    lift = (v: number) => (v === 0 ? 48 : v);
  return `rgb(${lift(CUBE_STEPS[Math.floor(n / 36)])}, ${lift(CUBE_STEPS[Math.floor((n % 36) / 6)])}, ${lift(CUBE_STEPS[n % 6])})`;
}

const VALID_SINGLE_SGR = new Set([0, 1, 2, 3, 4, 7, 22, 23, 24, 39, 49]);
function isValidSgrParams(params: string): boolean {
  if (!params) return true;
  const parts = params.split(";").map(Number);
  if (parts.some((n) => !Number.isInteger(n) || n < 0 || n > 255)) return false;
  for (let i = 0; i < parts.length; ) {
    const c = parts[i];
    if (c === 38 || c === 48) {
      if (parts[i + 1] === 5 && i + 2 < parts.length) i += 3;
      else if (parts[i + 1] === 2 && i + 4 < parts.length) i += 5;
      else return false;
    } else if (
      VALID_SINGLE_SGR.has(c) ||
      (c >= 30 && c <= 37) ||
      (c >= 40 && c <= 47) ||
      (c >= 90 && c <= 97) ||
      (c >= 100 && c <= 107)
    ) {
      i++;
    } else return false;
  }
  return true;
}

const ESC = String.fromCharCode(27);
const BEL = String.fromCharCode(7);
const SGR_TOKEN_RE = new RegExp(`(?:${ESC}\\[|\\[)([0-9;]*)m`, "g");
const REAL_NON_SGR_ANSI_RE = new RegExp(
  `${ESC}\\][^${BEL}${ESC}]*(?:${BEL}|${ESC}\\\\)|${ESC}\\[[0-9;?]*[A-LN-Za-ln-z]|${ESC}[()][AB012]|${ESC}[=>]`,
  "g",
);
const STRIPPED_CURSOR_RE = /\[(?:\d*[ABCDGJK]|[?]\d+[hl])(?=\s|$|[A-Z])/g;
const TQDM_SINGLE_RE = /^\s*(?:([^|:\n]{1,48}?):\s*)?(\d{1,3})%\|([^|\n]*)\|\s*(.*)$/;
const TQDM_FRAME_START_RE = /[A-Za-z0-9_./()-][A-Za-z0-9_./() -]{0,36}:\s*\d{1,3}%\|/g;
const SGR_OPT = `(?:(?:${ESC}\\[|\\[)[0-9;]*m)*`;
const EASYDEL_PREFIX_RE = new RegExp(
  `^${SGR_OPT}\\((\\d{2}:\\d{2}:\\d{2})\\s+([A-Za-z0-9_.:/-]+)\\)\\s*${SGR_OPT}\\s*`,
);
const LEADING_LEVEL_RE = new RegExp(
  `^${SGR_OPT}(TRACE|DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)${SGR_OPT}[\\s:|-]+`,
  "i",
);
const BRACKET_TS_RE = /^\[(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?)\]\s*/;
const INLINE_DATE_PREFIX_RE = /^\[(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?)\]\s*/;

export const stripCursorControls = (text: string): string =>
  text.replace(REAL_NON_SGR_ANSI_RE, "").replace(STRIPPED_CURSOR_RE, "").trimEnd();
export const stripAllAnsi = (text: string): string =>
  stripCursorControls(text).replace(SGR_TOKEN_RE, (full, params: string) => (isValidSgrParams(params) ? "" : full));

export function parseAnsiSegments(text: string): AnsiSegment[] {
  const cleaned = stripCursorControls(text);
  const segments: AnsiSegment[] = [];
  const st: Omit<AnsiSegment, "text"> = {};
  const push = (chunk: string) => {
    if (!chunk) return;
    const prev = segments.at(-1);
    if (
      prev &&
      prev.color === st.color &&
      prev.bg === st.bg &&
      Boolean(prev.bold) === Boolean(st.bold) &&
      Boolean(prev.dim) === Boolean(st.dim) &&
      Boolean(prev.italic) === Boolean(st.italic) &&
      Boolean(prev.underline) === Boolean(st.underline)
    ) {
      prev.text += chunk;
    } else {
      segments.push({ text: chunk, ...Object.fromEntries(Object.entries(st).filter(([, v]) => Boolean(v))) });
    }
  };
  let lastIndex = 0;
  for (const match of cleaned.matchAll(SGR_TOKEN_RE)) {
    const params = match[1];
    if (!match[0].startsWith("\x1b") && !isValidSgrParams(params)) continue;
    push(cleaned.slice(lastIndex, match.index));
    lastIndex = match.index! + match[0].length;
    const codes = params === "" ? [0] : params.split(";").map(Number);
    for (let i = 0; i < codes.length; i++) {
      const c = codes[i];
      if (c === 0)
        Object.assign(st, {
          color: undefined,
          bg: undefined,
          bold: false,
          dim: false,
          italic: false,
          underline: false,
        });
      else if (c === 1) st.bold = true;
      else if (c === 2) st.dim = true;
      else if (c === 3) st.italic = true;
      else if (c === 4) st.underline = true;
      else if (c === 22) st.bold = st.dim = false;
      else if (c === 23) st.italic = false;
      else if (c === 24) st.underline = false;
      else if (c === 39) st.color = undefined;
      else if (c === 49) st.bg = undefined;
      else if (ansi16Var(c)) st.color = ansi16Var(c);
      else if ((c === 38 || c === 48) && codes[i + 1] === 5 && i + 2 < codes.length) {
        st[c === 38 ? "color" : "bg"] = ansi256ToCss(codes[i + 2]);
        i += 2;
      } else if ((c === 38 || c === 48) && codes[i + 1] === 2 && i + 4 < codes.length) {
        st[c === 38 ? "color" : "bg"] = `rgb(${codes[i + 2]}, ${codes[i + 3]}, ${codes[i + 4]})`;
        i += 4;
      }
    }
  }
  push(cleaned.slice(lastIndex));
  return segments;
}

export function foldInlineProgress(rawText: string): { text: string; progress?: ProgressBarInfo } {
  let current = stripCursorControls(rawText);
  let framesFolded = 1;
  if (current.includes("\r")) {
    const cr = current
      .split("\r")
      .map((p) => p.trim())
      .filter(Boolean);
    if (cr.length) {
      framesFolded = Math.max(framesFolded, cr.length);
      current = cr.at(-1)!;
    }
  }
  const plain = stripAllAnsi(current);
  const frames = [...plain.matchAll(TQDM_FRAME_START_RE)];
  if (frames.length >= 2) {
    framesFolded = Math.max(framesFolded, frames.length);
    current = plain.slice(frames.at(-1)!.index ?? 0).trim();
  }
  const single = TQDM_SINGLE_RE.exec(stripAllAnsi(current));
  return single
    ? {
        text: current,
        progress: {
          label: (single[1] ?? "Progress").trim(),
          percent: Math.max(0, Math.min(100, Number(single[2]))),
          detail: single[4].trim(),
          framesFolded,
        },
      }
    : { text: current };
}

export function extractRankInfo(
  source?: string,
  message?: string,
): { rank?: string; rankNumber?: number; restSource?: string; restMessage?: string } {
  if (source) {
    const parts = source
      .split(" · ")
      .map((p) => p.trim())
      .filter(Boolean);
    const idx = parts.findIndex((p) => /^rank\s+(\d+)$/i.test(p));
    if (idx >= 0) {
      const n = /^rank\s+(\d+)$/i.exec(parts[idx])![1];
      return {
        rank: `rank ${n}`,
        rankNumber: Number(n),
        restSource: parts.filter((_, i) => i !== idx).join(" · ") || undefined,
      };
    }
  }
  const msgRank = message ? /^\[rank\s+(\d+)\]\s*/i.exec(message) : null;
  return msgRank && message
    ? {
        rank: `rank ${msgRank[1]}`,
        rankNumber: Number(msgRank[1]),
        restSource: source,
        restMessage: message.slice(msgRank[0].length),
      }
    : { restSource: source };
}

export function enrichLogEntry(entry: LogEntry): EnrichedLogEntry {
  let { timestamp, level, source, message: working } = entry;
  if (!timestamp && source && /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}/.test(source)) {
    timestamp = source.replace(" ", "T").replace(",", ".");
    source = undefined;
  }
  const bts = BRACKET_TS_RE.exec(working);
  if (bts) {
    timestamp ??= bts[1].replace(" ", "T").replace(",", ".");
    working = working.slice(bts[0].length);
  }
  const rankInfo = extractRankInfo(source, working);
  let component = rankInfo.restSource;
  if (rankInfo.restMessage !== undefined) working = rankInfo.restMessage;
  const folded = foldInlineProgress(working);
  working = folded.text;
  const edPrefix = EASYDEL_PREFIX_RE.exec(working);
  if (edPrefix) {
    component ??= edPrefix[2];
    working = working.slice(edPrefix[0].length);
  }
  const lvlMatch = LEADING_LEVEL_RE.exec(working);
  if (lvlMatch) {
    level ??= LOG_LEVEL_MAP[lvlMatch[1].toUpperCase()];
    working = working.slice(lvlMatch[0].length);
  }
  const inlineDate = timestamp ? INLINE_DATE_PREFIX_RE.exec(working) : null;
  if (inlineDate) working = working.slice(inlineDate[0].length);
  const displayText = working || folded.text;
  const plainText = stripAllAnsi(displayText).trim();
  if (!level && /^(Traceback \(most recent call last\):|[A-Za-z]+Error:|RESOURCE_EXHAUSTED:)/.test(plainText))
    level = "ERROR";
  return {
    raw: entry,
    id: entry.id,
    timestamp,
    level,
    rank: rankInfo.rank,
    rankNumber: rankInfo.rankNumber,
    component,
    stream: entry.stream,
    displayText,
    plainText,
    progress: folded.progress,
    dedupKey: `${level ?? ""}|${component ?? ""}|${entry.stream ?? ""}|${plainText}`,
  };
}

export function processLogEntries(entries: EnrichedLogEntry[], options: ProcessLogOptions): ProcessedLogRow[] {
  const afterProgress: Array<{ entry: EnrichedLogEntry; progressUpdates: number; mergedEntries: EnrichedLogEntry[] }> =
    [];
  if (options.collapseProgress) {
    const active = new Map<string, number>();
    for (const item of entries) {
      if (item.progress) {
        const key = `${item.rank ?? ""}|${item.progress.label}`;
        const prev = active.get(key);
        if (prev !== undefined) {
          afterProgress[prev].entry = item;
          afterProgress[prev].progressUpdates += item.progress.framesFolded;
          afterProgress[prev].mergedEntries.push(item);
          continue;
        }
        active.set(key, afterProgress.length);
        afterProgress.push({ entry: item, progressUpdates: item.progress.framesFolded, mergedEntries: [item] });
      } else {
        const prefix = `${item.rank ?? ""}|`;
        for (const k of [...active.keys()]) if (k.startsWith(prefix)) active.delete(k);
        afterProgress.push({ entry: item, progressUpdates: 0, mergedEntries: [item] });
      }
    }
  } else {
    for (const entry of entries)
      afterProgress.push({ entry, progressUpdates: entry.progress?.framesFolded ?? 0, mergedEntries: [entry] });
  }
  const toRow = (i: (typeof afterProgress)[number]): ProcessedLogRow => ({
    id: i.entry.id,
    entry: i.entry,
    count: i.entry.raw.repeat ?? 1,
    ranks: i.entry.rank ? [i.entry.rank] : [],
    progressUpdates: i.progressUpdates,
    mergedEntries: [...i.mergedEntries],
  });
  if (!options.dedupe) return afterProgress.map(toRow);

  const rows: ProcessedLogRow[] = [];
  for (const item of afterProgress) {
    const incomingRank = item.entry.rank;
    let matchRow: ProcessedLogRow | undefined;
    for (let i = rows.length - 1; i >= Math.max(0, rows.length - 32); i--) {
      const c = rows[i];
      if (c.entry.dedupKey !== item.entry.dedupKey) continue;
      if (incomingRank && c.ranks.includes(incomingRank)) {
        if (i === rows.length - 1) matchRow = c;
        break;
      }
      if (incomingRank || i === rows.length - 1) {
        matchRow = c;
        break;
      }
    }
    if (matchRow) {
      matchRow.count += item.entry.raw.repeat ?? 1;
      matchRow.progressUpdates += item.progressUpdates;
      matchRow.mergedEntries.push(...item.mergedEntries);
      if (incomingRank && !matchRow.ranks.includes(incomingRank)) {
        matchRow.ranks.push(incomingRank);
        matchRow.ranks.sort((a, b) => {
          const na = Number(a.replace(/\D+/g, ""));
          const nb = Number(b.replace(/\D+/g, ""));
          return Number.isFinite(na) && Number.isFinite(nb) ? na - nb : a.localeCompare(b);
        });
      }
      if (item.entry.timestamp) matchRow.entry = { ...matchRow.entry, timestamp: item.entry.timestamp };
    } else rows.push(toRow(item));
  }
  return rows;
}
