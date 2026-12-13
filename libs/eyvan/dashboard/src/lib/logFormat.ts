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

const ANSI_16 = [
  "black",
  "red",
  "green",
  "yellow",
  "blue",
  "magenta",
  "cyan",
  "white",
  "bright-black",
  "bright-red",
  "bright-green",
  "bright-yellow",
  "bright-blue",
  "bright-magenta",
  "bright-cyan",
  "bright-white",
].map((name) => `var(--ansi-${name})`);

const ansi16Var = (code: number): string | undefined =>
  code >= 30 && code <= 37 ? ANSI_16[code - 30] : code >= 90 && code <= 97 ? ANSI_16[code - 82] : undefined;

const CUBE_STEPS = [0, 95, 135, 175, 215, 255];

function ansi256ToCss(code: number): string | undefined {
  if (!Number.isInteger(code) || code < 0 || code > 255) return undefined;
  if (code < 16) return ANSI_16[code];
  if (code >= 232) {
    const c = Math.max(88, Math.min(205, 8 + (code - 232) * 10));
    return `rgb(${c}, ${c}, ${c})`;
  }
  const n = code - 16;
  const lift = (v: number) => (v === 0 ? 48 : v);
  return `rgb(${lift(CUBE_STEPS[Math.floor(n / 36)])}, ${lift(CUBE_STEPS[Math.floor((n % 36) / 6)])}, ${lift(CUBE_STEPS[n % 6])})`;
}

const VALID_SINGLE_SGR = new Set([0, 1, 2, 3, 4, 7, 22, 23, 24, 39, 49]);

function isValidSgrParams(params: string): boolean {
  if (!params) return true;
  const parts = params.split(";").map(Number);
  if (parts.some((n) => !Number.isInteger(n) || n < 0 || n > 255)) return false;
  for (let i = 0; i < parts.length; ) {
    const code = parts[i];
    if (code === 38 || code === 48) {
      if (parts[i + 1] === 5 && i + 2 < parts.length) i += 3;
      else if (parts[i + 1] === 2 && i + 4 < parts.length) i += 5;
      else return false;
    } else if (
      VALID_SINGLE_SGR.has(code) ||
      (code >= 30 && code <= 37) ||
      (code >= 40 && code <= 47) ||
      (code >= 90 && code <= 97) ||
      (code >= 100 && code <= 107)
    ) {
      i += 1;
    } else {
      return false;
    }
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
const EASYDEL_PREFIX_RE = new RegExp(
  `^(?:(?:${ESC}\\[|\\[)[0-9;]*m)*\\((\\d{2}:\\d{2}:\\d{2})\\s+([A-Za-z0-9_.:/-]+)\\)\\s*(?:(?:${ESC}\\[|\\[)[0-9;]*m)*\\s*`,
);
const LEADING_LEVEL_RE = new RegExp(
  `^(?:(?:${ESC}\\[|\\[)[0-9;]*m)*(TRACE|DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)(?:(?:${ESC}\\[|\\[)[0-9;]*m)*[\\s:|-]+`,
  "i",
);
const BRACKET_TS_RE = /^\[(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?)\]\s*/;
const INLINE_DATE_PREFIX_RE = /^\[(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?)\]\s*/;

export function stripCursorControls(text: string): string {
  return text.replace(REAL_NON_SGR_ANSI_RE, "").replace(STRIPPED_CURSOR_RE, "").trimEnd();
}

export function stripAllAnsi(text: string): string {
  return stripCursorControls(text).replace(SGR_TOKEN_RE, (full, params: string) =>
    isValidSgrParams(params) ? "" : full,
  );
}

export function parseAnsiSegments(text: string): AnsiSegment[] {
  const cleaned = stripCursorControls(text);
  const segments: AnsiSegment[] = [];
  let color: string | undefined;
  let bg: string | undefined;
  let bold = false;
  let dim = false;
  let italic = false;
  let underline = false;

  const pushText = (chunk: string) => {
    if (!chunk) return;
    const prev = segments[segments.length - 1];
    if (
      prev &&
      prev.color === color &&
      prev.bg === bg &&
      Boolean(prev.bold) === bold &&
      Boolean(prev.dim) === dim &&
      Boolean(prev.italic) === italic &&
      Boolean(prev.underline) === underline
    ) {
      prev.text += chunk;
      return;
    }
    segments.push({
      text: chunk,
      ...(color ? { color } : {}),
      ...(bg ? { bg } : {}),
      ...(bold ? { bold: true } : {}),
      ...(dim ? { dim: true } : {}),
      ...(italic ? { italic: true } : {}),
      ...(underline ? { underline: true } : {}),
    });
  };

  let lastIndex = 0;
  SGR_TOKEN_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = SGR_TOKEN_RE.exec(cleaned)) !== null) {
    const params = match[1];
    if (!match[0].startsWith("\x1b") && !isValidSgrParams(params)) continue;
    pushText(cleaned.slice(lastIndex, match.index));
    lastIndex = match.index + match[0].length;

    const codes = params === "" ? [0] : params.split(";").map(Number);
    for (let i = 0; i < codes.length; i += 1) {
      const code = codes[i];
      if (code === 0) {
        color = bg = undefined;
        bold = dim = italic = underline = false;
      } else if (code === 1) bold = true;
      else if (code === 2) dim = true;
      else if (code === 3) italic = true;
      else if (code === 4) underline = true;
      else if (code === 22) bold = dim = false;
      else if (code === 23) italic = false;
      else if (code === 24) underline = false;
      else if (code === 39) color = undefined;
      else if (code === 49) bg = undefined;
      else if (ansi16Var(code)) color = ansi16Var(code);
      else if ((code === 38 || code === 48) && codes[i + 1] === 5 && i + 2 < codes.length) {
        const val = ansi256ToCss(codes[i + 2]);
        if (code === 38) color = val;
        else bg = val;
        i += 2;
      } else if ((code === 38 || code === 48) && codes[i + 1] === 2 && i + 4 < codes.length) {
        const val = `rgb(${codes[i + 2]}, ${codes[i + 3]}, ${codes[i + 4]})`;
        if (code === 38) color = val;
        else bg = val;
        i += 4;
      }
    }
  }
  pushText(cleaned.slice(lastIndex));
  return segments;
}

export function foldInlineProgress(rawText: string): { text: string; progress?: ProgressBarInfo } {
  let current = stripCursorControls(rawText);
  let framesFolded = 1;

  if (current.includes("\r")) {
    const crParts = current
      .split("\r")
      .map((p) => p.trim())
      .filter(Boolean);
    if (crParts.length > 0) {
      framesFolded = Math.max(framesFolded, crParts.length);
      current = crParts[crParts.length - 1];
    }
  }

  const plainForScan = stripAllAnsi(current);
  const frameStarts = [...plainForScan.matchAll(TQDM_FRAME_START_RE)];
  if (frameStarts.length >= 2) {
    framesFolded = Math.max(framesFolded, frameStarts.length);
    current = plainForScan.slice(frameStarts[frameStarts.length - 1].index ?? 0).trim();
  }

  const single = TQDM_SINGLE_RE.exec(stripAllAnsi(current));
  if (single) {
    return {
      text: current,
      progress: {
        label: (single[1] ?? "Progress").trim(),
        percent: Math.max(0, Math.min(100, Number(single[2]))),
        detail: single[4].trim(),
        framesFolded,
      },
    };
  }
  return { text: current };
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
    for (let i = 0; i < parts.length; i += 1) {
      const m = /^rank\s+(\d+)$/i.exec(parts[i]);
      if (m) {
        return {
          rank: `rank ${m[1]}`,
          rankNumber: Number(m[1]),
          restSource: parts.filter((_, idx) => idx !== i).join(" · ") || undefined,
        };
      }
    }
  }
  const msgRank = message ? /^\[rank\s+(\d+)\]\s*/i.exec(message) : null;
  if (msgRank && message) {
    return {
      rank: `rank ${msgRank[1]}`,
      rankNumber: Number(msgRank[1]),
      restSource: source,
      restMessage: message.slice(msgRank[0].length),
    };
  }
  return { restSource: source };
}

export function enrichLogEntry(entry: LogEntry): EnrichedLogEntry {
  let timestamp = entry.timestamp;
  let level = entry.level;
  let source = entry.source;
  let working = entry.message;

  if (!timestamp && source && /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}/.test(source)) {
    timestamp = source.replace(" ", "T").replace(",", ".");
    source = undefined;
  }
  const bts = BRACKET_TS_RE.exec(working);
  if (bts) {
    if (!timestamp) timestamp = bts[1].replace(" ", "T").replace(",", ".");
    working = working.slice(bts[0].length);
  }
  const rankInfo = extractRankInfo(source, working);
  let component = rankInfo.restSource;
  if (rankInfo.restMessage !== undefined) working = rankInfo.restMessage;

  const folded = foldInlineProgress(working);
  working = folded.text;

  const edPrefix = EASYDEL_PREFIX_RE.exec(working);
  if (edPrefix) {
    if (!component) component = edPrefix[2];
    working = working.slice(edPrefix[0].length);
  }
  const lvlMatch = LEADING_LEVEL_RE.exec(working);
  if (lvlMatch) {
    if (!level) level = LOG_LEVEL_MAP[lvlMatch[1].toUpperCase()];
    working = working.slice(lvlMatch[0].length);
  }
  if (timestamp) {
    const inlineDate = INLINE_DATE_PREFIX_RE.exec(working);
    if (inlineDate) working = working.slice(inlineDate[0].length);
  }

  const displayText = working || folded.text;
  const plainText = stripAllAnsi(displayText).trim();
  if (!level && /^(Traceback \(most recent call last\):|[A-Za-z]+Error:|RESOURCE_EXHAUSTED:)/.test(plainText)) {
    level = "ERROR";
  }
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
  const afterProgress: Array<{
    entry: EnrichedLogEntry;
    progressUpdates: number;
    mergedEntries: EnrichedLogEntry[];
  }> = [];

  if (options.collapseProgress) {
    const activeByRankLabel = new Map<string, number>();
    for (const item of entries) {
      if (item.progress) {
        const key = `${item.rank ?? ""}|${item.progress.label}`;
        const prevIdx = activeByRankLabel.get(key);
        if (prevIdx !== undefined) {
          const target = afterProgress[prevIdx];
          target.entry = item;
          target.progressUpdates += item.progress.framesFolded;
          target.mergedEntries.push(item);
          continue;
        }
        activeByRankLabel.set(key, afterProgress.length);
        afterProgress.push({ entry: item, progressUpdates: item.progress.framesFolded, mergedEntries: [item] });
      } else {
        const prefix = `${item.rank ?? ""}|`;
        for (const key of [...activeByRankLabel.keys()]) {
          if (key.startsWith(prefix)) activeByRankLabel.delete(key);
        }
        afterProgress.push({ entry: item, progressUpdates: 0, mergedEntries: [item] });
      }
    }
  } else {
    for (const entry of entries) {
      afterProgress.push({ entry, progressUpdates: entry.progress?.framesFolded ?? 0, mergedEntries: [entry] });
    }
  }

  if (!options.dedupe) {
    return afterProgress.map((item) => ({
      id: item.entry.id,
      entry: item.entry,
      count: item.entry.raw.repeat ?? 1,
      ranks: item.entry.rank ? [item.entry.rank] : [],
      progressUpdates: item.progressUpdates,
      mergedEntries: item.mergedEntries,
    }));
  }

  const rows: ProcessedLogRow[] = [];
  for (const item of afterProgress) {
    const incomingRank = item.entry.rank;
    let matchRow: ProcessedLogRow | undefined;
    const startIdx = Math.max(0, rows.length - 32);
    for (let i = rows.length - 1; i >= startIdx; i -= 1) {
      const candidate = rows[i];
      if (candidate.entry.dedupKey !== item.entry.dedupKey) continue;
      if (incomingRank && candidate.ranks.includes(incomingRank)) {
        if (i === rows.length - 1) matchRow = candidate;
        break;
      }
      if (incomingRank || i === rows.length - 1) {
        matchRow = candidate;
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
    } else {
      rows.push({
        id: item.entry.id,
        entry: item.entry,
        count: item.entry.raw.repeat ?? 1,
        ranks: incomingRank ? [incomingRank] : [],
        progressUpdates: item.progressUpdates,
        mergedEntries: [...item.mergedEntries],
      });
    }
  }
  return rows;
}
