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
  /** ANSI-preserving text with cursor junk stripped & carriage returns folded. */
  displayText: string;
  /** Plain text with all ANSI codes stripped (for search, copy, dedupe). */
  plainText: string;
  /** Structured tqdm/progress info when the line is a progress update. */
  progress?: ProgressBarInfo;
  /** Normalized key used for cross-rank and consecutive deduplication. */
  dedupKey: string;
}

export interface ProcessedLogRow {
  id: string;
  entry: EnrichedLogEntry;
  /** Number of raw log lines collapsed into this single displayed row. */
  count: number;
  /** Distinct ranks represented when cross-rank deduplication merged rows. */
  ranks: string[];
  /** Number of progress ticks folded (when sequential progress collapsing applied). */
  progressUpdates: number;
  /** All original entries collapsed into this row (for optional expansion). */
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

// Standard 16 ANSI colors mapped to theme-aware CSS variables (defined in styles.css).
const ANSI_16_VARS: Record<number, string> = {
  30: "var(--ansi-black)",
  31: "var(--ansi-red)",
  32: "var(--ansi-green)",
  33: "var(--ansi-yellow)",
  34: "var(--ansi-blue)",
  35: "var(--ansi-magenta)",
  36: "var(--ansi-cyan)",
  37: "var(--ansi-white)",
  90: "var(--ansi-bright-black)",
  91: "var(--ansi-bright-red)",
  92: "var(--ansi-bright-green)",
  93: "var(--ansi-bright-yellow)",
  94: "var(--ansi-bright-blue)",
  95: "var(--ansi-bright-magenta)",
  96: "var(--ansi-bright-cyan)",
  97: "var(--ansi-bright-white)",
};

const ANSI_256_STANDARD = [
  "var(--ansi-black)",
  "var(--ansi-red)",
  "var(--ansi-green)",
  "var(--ansi-yellow)",
  "var(--ansi-blue)",
  "var(--ansi-magenta)",
  "var(--ansi-cyan)",
  "var(--ansi-white)",
  "var(--ansi-bright-black)",
  "var(--ansi-bright-red)",
  "var(--ansi-bright-green)",
  "var(--ansi-bright-yellow)",
  "var(--ansi-bright-blue)",
  "var(--ansi-bright-magenta)",
  "var(--ansi-bright-cyan)",
  "var(--ansi-bright-white)",
];

function ansi256ToCss(code: number): string | undefined {
  if (!Number.isInteger(code) || code < 0 || code > 255) return undefined;
  if (code < 16) return ANSI_256_STANDARD[code];
  if (code >= 232) {
    const shade = 8 + (code - 232) * 10;
    // Clamp extremes so 256-color grayscale stays readable on dark & light log surfaces.
    const clamped = Math.max(88, Math.min(205, shade));
    return `rgb(${clamped}, ${clamped}, ${clamped})`;
  }
  const n = code - 16;
  const rIdx = Math.floor(n / 36);
  const gIdx = Math.floor((n % 36) / 6);
  const bIdx = n % 6;
  const steps = [0, 95, 135, 175, 215, 255];
  // Gently lift very dark colors so e.g. dark blue/purple stays crisp on dark terminals.
  const lift = (v: number) => (v === 0 ? 48 : v);
  return `rgb(${lift(steps[rIdx])}, ${lift(steps[gIdx])}, ${lift(steps[bIdx])})`;
}

/** Validate that a semicolon-delimited number sequence is genuine SGR (not arbitrary `[0m` prose). */
function isValidSgrParams(params: string): boolean {
  if (!params) return true;
  const parts = params.split(";").map(Number);
  if (parts.some((n) => !Number.isInteger(n) || n < 0 || n > 255)) return false;
  let i = 0;
  while (i < parts.length) {
    const code = parts[i];
    if (code === 38 || code === 48) {
      if (parts[i + 1] === 5 && i + 2 < parts.length) {
        i += 3;
        continue;
      }
      if (parts[i + 1] === 2 && i + 4 < parts.length) {
        i += 5;
        continue;
      }
      return false;
    }
    if (
      code === 0 ||
      code === 1 ||
      code === 2 ||
      code === 3 ||
      code === 4 ||
      code === 7 ||
      code === 22 ||
      code === 23 ||
      code === 24 ||
      (code >= 30 && code <= 37) ||
      code === 39 ||
      (code >= 40 && code <= 47) ||
      code === 49 ||
      (code >= 90 && code <= 97) ||
      (code >= 100 && code <= 107)
    ) {
      i += 1;
      continue;
    }
    return false;
  }
  return true;
}

const ESC = String.fromCharCode(27);
const BEL = String.fromCharCode(7);

// Matches real CSI SGR (`ESC[...m`) OR ESC-stripped SGR (`[38;5;99m`, `[0m`, `[36m`).
const SGR_TOKEN_RE = new RegExp(`(?:${ESC}\\[|\\[)([0-9;]*)m`, "g");

// Non-color CSI/OSC sequences (cursor up/down/erase/mode) both with ESC and common ESC-stripped tqdm remnants.
const REAL_NON_SGR_ANSI_RE = new RegExp(
  `${ESC}\\][^${BEL}${ESC}]*(?:${BEL}|${ESC}\\\\)|${ESC}\\[[0-9;?]*[A-LN-Za-ln-z]|${ESC}[()][AB012]|${ESC}[=>]`,
  "g",
);
const STRIPPED_CURSOR_RE = /\[(?:\d*[ABCDGJK]|[?]\d+[hl])(?=\s|$|[A-Z])/g;

/** Strip cursor-movement/erase control codes while preserving valid SGR color codes. */
export function stripCursorControls(text: string): string {
  return text.replace(REAL_NON_SGR_ANSI_RE, "").replace(STRIPPED_CURSOR_RE, "").trimEnd();
}

/** Strip ALL ANSI escape sequences (real and ESC-stripped SGR/cursor codes). */
export function stripAllAnsi(text: string): string {
  const noCursor = stripCursorControls(text);
  return noCursor.replace(SGR_TOKEN_RE, (full, params: string) => (isValidSgrParams(params) ? "" : full));
}

/** Tokenize a string with real or ESC-stripped ANSI SGR codes into safe React-renderable segments. */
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
    const hasEsc = match[0].startsWith("\x1b");
    if (!hasEsc && !isValidSgrParams(params)) {
      continue;
    }
    pushText(cleaned.slice(lastIndex, match.index));
    lastIndex = match.index + match[0].length;

    const codes = params === "" ? [0] : params.split(";").map(Number);
    for (let i = 0; i < codes.length; i += 1) {
      const code = codes[i];
      if (code === 0) {
        color = undefined;
        bg = undefined;
        bold = false;
        dim = false;
        italic = false;
        underline = false;
      } else if (code === 1) {
        bold = true;
      } else if (code === 2) {
        dim = true;
      } else if (code === 3) {
        italic = true;
      } else if (code === 4) {
        underline = true;
      } else if (code === 22) {
        bold = false;
        dim = false;
      } else if (code === 23) {
        italic = false;
      } else if (code === 24) {
        underline = false;
      } else if (code === 39) {
        color = undefined;
      } else if (code === 49) {
        bg = undefined;
      } else if (ANSI_16_VARS[code]) {
        color = ANSI_16_VARS[code];
      } else if (code === 38 && codes[i + 1] === 5 && i + 2 < codes.length) {
        color = ansi256ToCss(codes[i + 2]);
        i += 2;
      } else if (code === 38 && codes[i + 1] === 2 && i + 4 < codes.length) {
        color = `rgb(${codes[i + 2]}, ${codes[i + 3]}, ${codes[i + 4]})`;
        i += 4;
      } else if (code === 48 && codes[i + 1] === 5 && i + 2 < codes.length) {
        bg = ansi256ToCss(codes[i + 2]);
        i += 2;
      } else if (code === 48 && codes[i + 1] === 2 && i + 4 < codes.length) {
        bg = `rgb(${codes[i + 2]}, ${codes[i + 3]}, ${codes[i + 4]})`;
        i += 4;
      }
    }
  }
  pushText(cleaned.slice(lastIndex));
  return segments;
}

// Matches a tqdm-style progress bar frame: `Generating:  56%|█████     | 5/9 [00:07<00:03, 1.06it/s]`
const TQDM_SINGLE_RE = /^\s*(?:([^|:\n]{1,48}?):\s*)?(\d{1,3})%\|([^|\n]*)\|\s*(.*)$/;
// Matches the start of each concatenated tqdm frame on a single line (e.g. ESC/CR-stripped progress blobs).
const TQDM_FRAME_START_RE = /[A-Za-z0-9_./()-][A-Za-z0-9_./() -]{0,36}:\s*\d{1,3}%\|/g;

/** Fold `\r` carriage returns and concatenated tqdm progress frames on a single line. */
export function foldInlineProgress(rawText: string): { text: string; progress?: ProgressBarInfo } {
  const cleaned = stripCursorControls(rawText);
  let framesFolded = 1;
  let current = cleaned;

  // 1. Fold carriage-return overwrites (`frame1\rframe2\rframe3` -> `frame3`).
  if (current.includes("\r")) {
    const crParts = current
      .split("\r")
      .map((part) => part.trim())
      .filter(Boolean);
    if (crParts.length > 0) {
      framesFolded = Math.max(framesFolded, crParts.length);
      current = crParts[crParts.length - 1];
    }
  }

  // 2. Fold concatenated tqdm frames where `\r` was stripped before storage.
  const plainForScan = stripAllAnsi(current);
  const frameStarts = [...plainForScan.matchAll(TQDM_FRAME_START_RE)];
  if (frameStarts.length >= 2) {
    framesFolded = Math.max(framesFolded, frameStarts.length);
    const lastStart = frameStarts[frameStarts.length - 1].index ?? 0;
    current = plainForScan.slice(lastStart).trim();
  }

  // 3. Extract structured progress metadata if the resulting line is a progress bar.
  const plainFinal = stripAllAnsi(current);
  const single = TQDM_SINGLE_RE.exec(plainFinal);
  if (single) {
    const pct = Math.max(0, Math.min(100, Number(single[2])));
    const label = (single[1] ?? "Progress").trim();
    const detail = single[4].trim();
    return {
      text: current,
      progress: {
        label,
        percent: pct,
        detail,
        framesFolded,
      },
    };
  }

  return { text: current };
}

/** Extract numeric rank index (`rank 10` -> `10`) for natural rank sorting. */
export function extractRankInfo(
  source?: string,
  message?: string,
): {
  rank?: string;
  rankNumber?: number;
  restSource?: string;
  restMessage?: string;
} {
  if (source) {
    const parts = source
      .split(" · ")
      .map((p) => p.trim())
      .filter(Boolean);
    for (let i = 0; i < parts.length; i += 1) {
      const m = /^rank\s+(\d+)$/i.exec(parts[i]);
      if (m) {
        const remaining = parts.filter((_, idx) => idx !== i).join(" · ") || undefined;
        return { rank: `rank ${m[1]}`, rankNumber: Number(m[1]), restSource: remaining };
      }
    }
  }
  if (message) {
    const msgRank = /^\[rank\s+(\d+)\]\s*/i.exec(message);
    if (msgRank) {
      return {
        rank: `rank ${msgRank[1]}`,
        rankNumber: Number(msgRank[1]),
        restSource: source,
        restMessage: message.slice(msgRank[0].length),
      };
    }
  }
  return { restSource: source };
}

// Leading EasyDeL / eFormer logger prefix: `(16:28:23 eSurgeEngine)` or `(16:28:35 GRPOTrainer)`
const EASYDEL_PREFIX_RE = new RegExp(
  `^(?:(?:${ESC}\\[|\\[)[0-9;]*m)*\\((\\d{2}:\\d{2}:\\d{2})\\s+([A-Za-z0-9_.:/-]+)\\)\\s*(?:(?:${ESC}\\[|\\[)[0-9;]*m)*\\s*`,
);

// Leading ANSI-wrapped or plain log level token: `ESC[36mINFOESC[0m ` or `WARNING: `
const LEADING_LEVEL_RE = new RegExp(
  `^(?:(?:${ESC}\\[|\\[)[0-9;]*m)*(TRACE|DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)(?:(?:${ESC}\\[|\\[)[0-9;]*m)*[\\s:|-]+`,
  "i",
);

// Leading bracketed ISO timestamp (snapshot logs formatted as `[2026-11-28T19:00:00.000Z] ...`)
const BRACKET_TS_RE = /^\[(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?)\]\s*/;

// Leading bracketed non-ISO timestamp inside message (`[2026-11-28 16:20:01] ...`)
const INLINE_DATE_PREFIX_RE = /^\[(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?)\]\s*/;

/** Enrich a raw LogEntry into a clean, parsed, ANSI-sanitized representation. */
export function enrichLogEntry(entry: LogEntry): EnrichedLogEntry {
  let timestamp = entry.timestamp;
  let level = entry.level;
  let source = entry.source;
  let working = entry.message;

  // Recover bracketed timestamp mistakenly captured into `source` by naive parsers.
  if (!timestamp && source && /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}/.test(source)) {
    timestamp = source.replace(" ", "T").replace(",", ".");
    source = undefined;
  }

  // Strip leading bracketed ISO timestamp from message if present.
  const bts = BRACKET_TS_RE.exec(working);
  if (bts) {
    if (!timestamp) timestamp = bts[1].replace(" ", "T").replace(",", ".");
    working = working.slice(bts[0].length);
  }

  // Extract rank from source or leading `[rank N]` in message.
  const rankInfo = extractRankInfo(source, working);
  const rank = rankInfo.rank;
  const rankNumber = rankInfo.rankNumber;
  let component = rankInfo.restSource;
  if (rankInfo.restMessage !== undefined) {
    working = rankInfo.restMessage;
  }

  // Fold `\r` and concatenated tqdm bars BEFORE level/component extraction.
  const folded = foldInlineProgress(working);
  working = folded.text;

  // Extract EasyDeL/eFormer `(HH:MM:SS Component)` prefix if present.
  const edPrefix = EASYDEL_PREFIX_RE.exec(working);
  if (edPrefix) {
    if (!component) component = edPrefix[2];
    working = working.slice(edPrefix[0].length);
  }

  // Extract leading ANSI-wrapped or plain log level (`INFO:`, `WARNING:`, `\x1b[36mINFO\x1b[0m`).
  const lvlMatch = LEADING_LEVEL_RE.exec(working);
  if (lvlMatch) {
    if (!level) level = LOG_LEVEL_MAP[lvlMatch[1].toUpperCase()];
    working = working.slice(lvlMatch[0].length);
  }

  // Strip redundant inline `[YYYY-MM-DD HH:MM:SS]` date prefix when we already have a timestamp column.
  if (timestamp) {
    const inlineDate = INLINE_DATE_PREFIX_RE.exec(working);
    if (inlineDate) {
      working = working.slice(inlineDate[0].length);
    }
  }

  const displayText = working || folded.text;
  const plainText = stripAllAnsi(displayText).trim();

  // Infer ERROR level for Python tracebacks/exceptions when unlabelled.
  if (!level && /^(Traceback \(most recent call last\):|[A-Za-z]+Error:|RESOURCE_EXHAUSTED:)/.test(plainText)) {
    level = "ERROR";
  }

  // Build deduplication key: normalize per-rank process index like `(process 3/16` -> `(process */16`?
  // Keep exact message for lossless truthfulness (so rank-specific messages stay distinct),
  // only normalizing whitespace and progress tick counters for clean exact-match dedupe.
  const dedupKey = `${level ?? ""}|${component ?? ""}|${entry.stream ?? ""}|${plainText}`;

  return {
    raw: entry,
    id: entry.id,
    timestamp,
    level,
    rank,
    rankNumber,
    component,
    stream: entry.stream,
    displayText,
    plainText,
    progress: folded.progress,
    dedupKey,
  };
}

/**
 * Collapse sequential progress bar ticks and deduplicate identical lines across ranks
 * or consecutive repeats, preserving chronological ordering.
 */
export function processLogEntries(entries: EnrichedLogEntry[], options: ProcessLogOptions): ProcessedLogRow[] {
  // Pass 1: Collapse sequential progress-bar updates (`Generating: 0%` -> `11%` -> ... -> `100%`).
  let afterProgress: Array<{
    entry: EnrichedLogEntry;
    progressUpdates: number;
    mergedEntries: EnrichedLogEntry[];
  }> = [];

  if (options.collapseProgress) {
    // Track the most recent active progress row per `(rank, label)` while consecutive
    // progress lines arrive (interleaving across ranks is common in multi-host TPU jobs).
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
        afterProgress.push({
          entry: item,
          progressUpdates: item.progress.framesFolded,
          mergedEntries: [item],
        });
      } else {
        // A non-progress line from the same rank closes that rank's active progress bar
        // so a later phase's `Generating:` bar starts a fresh row instead of merging backward.
        for (const key of [...activeByRankLabel.keys()]) {
          if (key.startsWith(`${item.rank ?? ""}|`)) activeByRankLabel.delete(key);
        }
        afterProgress.push({
          entry: item,
          progressUpdates: 0,
          mergedEntries: [item],
        });
      }
    }
  } else {
    afterProgress = entries.map((entry) => ({
      entry,
      progressUpdates: entry.progress ? entry.progress.framesFolded : 0,
      mergedEntries: [entry],
    }));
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

  // Pass 2: Deduplicate identical lines across ranks (within a burst window of 32 recent rows)
  // and consecutive identical repeats from the same rank.
  const rows: ProcessedLogRow[] = [];
  const DEDUPE_WINDOW = 32;

  for (const item of afterProgress) {
    const key = item.entry.dedupKey;
    const incomingRank = item.entry.rank;
    let matchRow: ProcessedLogRow | undefined;

    // Search backward within a short burst window so interleaved multi-rank emissions
    // (e.g. rank 10, 8, 9, 15 printing the exact same line at t=10.0s) merge cleanly,
    // without falsely collapsing an event from 20 minutes ago with a fresh one.
    const startIdx = Math.max(0, rows.length - DEDUPE_WINDOW);
    for (let i = rows.length - 1; i >= startIdx; i -= 1) {
      const candidate = rows[i];
      if (candidate.entry.dedupKey !== key) continue;
      // Same rank: only merge if immediately consecutive.
      if (incomingRank && candidate.ranks.includes(incomingRank)) {
        if (i === rows.length - 1) matchRow = candidate;
        break;
      }
      // Different rank (or rankless consecutive): merge if within burst window!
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
      // Prefer the newest timestamp on the representative row.
      if (item.entry.timestamp) matchRow.entry = { ...matchRow.entry, timestamp: item.entry.timestamp };
      continue;
    }

    rows.push({
      id: item.entry.id,
      entry: item.entry,
      count: item.entry.raw.repeat ?? 1,
      ranks: incomingRank ? [incomingRank] : [],
      progressUpdates: item.progressUpdates,
      mergedEntries: [...item.mergedEntries],
    });
  }

  return rows;
}
