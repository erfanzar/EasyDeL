// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

const moneyFmt = (compact: boolean) =>
  new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: compact ? 1 : 0,
    notation: compact ? "compact" : "standard",
  });

const MONEY_STD = moneyFmt(false);
const MONEY_COMPACT = moneyFmt(true);
const SPEND_FMT = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});
const DATE_TIME_FMT = new Intl.DateTimeFormat("en-US", {
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});
const RELATIVE_FMT = new Intl.RelativeTimeFormat("en", { numeric: "auto" });
const RELATIVE_RANGES: Array<[Intl.RelativeTimeFormatUnit, number]> = [
  ["year", 31_536_000],
  ["month", 2_592_000],
  ["day", 86_400],
  ["hour", 3_600],
  ["minute", 60],
];

export const formatMoney = (value: number, compact = false): string =>
  (compact ? MONEY_COMPACT : MONEY_STD).format(value);
export const formatSpend = (value: number): string => SPEND_FMT.format(value);
export const formatDateTime = (value: string): string => DATE_TIME_FMT.format(new Date(value));

export function formatRelativeTime(value: string): string {
  const deltaSeconds = Math.round((new Date(value).getTime() - Date.now()) / 1000);
  for (const [unit, seconds] of RELATIVE_RANGES) {
    if (Math.abs(deltaSeconds) >= seconds) return RELATIVE_FMT.format(Math.round(deltaSeconds / seconds), unit);
  }
  return RELATIVE_FMT.format(deltaSeconds, "second");
}

export function formatDurationSeconds(seconds: number | null | undefined): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) return "unknown";
  const whole = Math.round(seconds);
  if (whole < 60) return `${whole} s`;
  const minutes = Math.floor(whole / 60);
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return minutes % 60 ? `${hours} h ${minutes % 60} min` : `${hours} h`;
  const days = Math.floor(hours / 24);
  return hours % 24 ? `${days} d ${hours % 24} h` : `${days} d`;
}

function chipHourDigits(value: number, below?: number): number {
  for (let digits = 2; digits < 6; digits += 1) {
    const rounded = Math.round(value * 10 ** digits) / 10 ** digits;
    if (
      !(Number.isInteger(rounded) && !Number.isInteger(value)) &&
      !(below !== undefined && value < below && rounded >= below)
    ) {
      return digits;
    }
  }
  return 6;
}

export function formatChipHours(value: number, unit = true): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return unit ? "unknown chip-hours" : "unknown";
  const text = value.toLocaleString("en-US", { maximumFractionDigits: chipHourDigits(value) });
  return unit ? `${text} chip-hour${text === "1" ? "" : "s"}` : text;
}

export function formatChipHoursAgainst(spent: number, limit: number): [string, string] {
  const limitText = formatChipHours(limit, false);
  if (typeof spent !== "number" || !Number.isFinite(spent)) return ["unknown", limitText];
  const digits = chipHourDigits(spent, Number.isFinite(limit) ? limit : undefined);
  return [spent.toLocaleString("en-US", { maximumFractionDigits: digits }), limitText];
}

export const percent = (value: number, total: number): number =>
  total <= 0 ? 0 : Math.max(0, Math.min(100, Math.round((value / total) * 100)));

export function knownPercent(value: number, total: number): number | null {
  if (typeof value !== "number" || typeof total !== "number" || !Number.isFinite(value) || !Number.isFinite(total)) {
    return null;
  }
  return total <= 0 ? 0 : Math.max(0, Math.min(100, Math.floor((value / total) * 100 + 1e-9)));
}

export const titleCase = (value: string): string =>
  value
    .split(/[_-]/)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");

export function formatAgeSeconds(seconds: number | null | undefined): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) return "unknown";
  if (seconds < 60) return `${Math.floor(seconds)}s ago`;
  return seconds < 5400 ? `${Math.floor(seconds / 60)}m ago` : `${Math.floor(seconds / 3600)}h ago`;
}

export function formatAcceleratorRequest(
  accelerator: string | undefined,
  chips: number | undefined,
  replicas: number,
): string {
  if (!accelerator) return chips ? `${chips} chips` : "None";
  // `chips` is per replica (the client multiplies it by replicas for pending totals), so a
  // multi-replica label states the total explicitly rather than leaving the reader to guess.
  if (replicas > 1)
    return chips ? `${replicas} × ${accelerator} (${chips * replicas} chips total)` : `${replicas} × ${accelerator}`;
  return chips ? `${accelerator} (${chips} chips)` : accelerator;
}

/**
 * The whole hardware request, for example `8 × v6e-8` and 64 chips. `acceleratorCount` is per replica per
 * slice, so a list that prints the accelerator alone understates a multi-slice request.
 */
export function formatHardware(r: {
  accelerator?: string;
  acceleratorCount?: number;
  replicas?: number;
  slices?: number;
  cpu?: number;
}): { label: string; chips?: number } {
  const units = Math.max(1, r.replicas ?? 1) * Math.max(1, r.slices ?? 1);
  const chips = r.acceleratorCount ? r.acceleratorCount * units : undefined;
  if (!r.accelerator) return { label: chips ? `${chips} chips` : `${(r.cpu ?? 0) * units} CPU` };
  return { label: units > 1 ? `${units} × ${r.accelerator}` : r.accelerator, ...(chips ? { chips } : {}) };
}

/** `8 × v6e-8` for several copies of a shape. The shape alone reads as one machine. */
export const formatShape = (shape: string, copies = 1): string => (copies > 1 ? `${copies} × ${shape}` : shape);

/** Estimate total chips for a shape like `v5p-128`, `v6e-8`, `h100-8`, `a100-4`. */
export function inferShapeChips(shape: string | null | undefined, pods = 1): number | null {
  if (!shape) return null;
  const match = /-(\d+)$/.exec(shape.trim());
  const perSlice = match ? Number(match[1]) : 0;
  if (!Number.isFinite(perSlice) || perSlice <= 0) return null;
  const chipsPerSlice = /^(?:v[234]|v5p)-/i.test(shape.trim()) ? Math.max(1, Math.floor(perSlice / 2)) : perSlice;
  return chipsPerSlice * Math.max(1, pods);
}

/** What a "Pods" field asks for: each pod is another whole copy of the shape, not a part of it. */
export function podsHint(shape: string | undefined, pods: number): string {
  if (!shape) return "How many copies of the hardware to use together.";
  // Only a TPU name is sure to end in its size; `n2-standard-8` ends in a CPU count.
  const chips = /^v\d+[a-z]*-\d+$/i.test(shape) ? inferShapeChips(shape, pods) : null;
  const size = chips === null ? "" : `, ${chips.toLocaleString()} ${chips === 1 ? "chip" : "chips"} in total`;
  return `${formatShape(shape, pods)}${size}.${pods > 1 ? ` Use 1 for a single ${shape}.` : ""}`;
}

const MESH_AXES = ["pp", "dp", "fsdp", "ep", "tp", "sp"];
const MESH_AXIS_LABELS: Record<string, string> = {
  pp: "Pipeline parallel",
  dp: "Data parallel",
  fsdp: "Sharded data parallel",
  ep: "Expert parallel",
  tp: "Tensor parallel",
  sp: "Sequence parallel",
};

/** Describe `sharding.axis_dims` in words. `-1` means "all remaining chips", the opposite of one device. */
export function formatMesh(dims: unknown, names?: unknown): string {
  if (!Array.isArray(dims) || !dims.length) return "Auto";
  const axes = Array.isArray(names) && names.length === dims.length ? names.map(String) : MESH_AXES;
  const used = dims.flatMap((raw, i) => {
    const size = Number(raw);
    const label = MESH_AXIS_LABELS[axes[i]] ?? axes[i];
    return size === 1 || !label ? [] : [{ label, size }];
  });
  if (!used.length) return "Single device";
  if (used.length === 1 && used[0].size === -1) return `${used[0].label} across all chips`;
  return used.map(({ label, size }) => `${label} ${size === -1 ? "across remaining chips" : size}`).join(", ");
}

/** Upper bound the control plane accepts for eval `max_tokens` (eyvan/server/api/workflow_routes.py). */
export const MAX_TOKENS_LIMIT = 2_097_152;

export type TokenCountParse = { ok: true; value: number | null } | { ok: false; error: string };

/**
 * Parse a token budget typed by a person. Empty means "Auto" (null). Accepts plain integers with
 * optional thousands separators ("40000", "40,000") and k/M shorthand in either case, using the
 * binary multipliers context sizes are named by (32k = 32,768; 1M = 1,048,576).
 */
export function parseTokenCount(raw: string, max = MAX_TOKENS_LIMIT): TokenCountParse {
  const s = raw.trim().replace(/[,_\s]/g, "");
  if (!s) return { ok: true, value: null };
  const bad = { ok: false as const, error: "Enter a whole number, like 32768 or 32k." };
  const m = /^(\d+(?:\.\d+)?)([kKmM]?)$/.exec(s);
  if (!m) return bad;
  const [, num, unit] = m;
  if (!unit && num.includes(".")) return bad;
  const scale = unit.toLowerCase() === "k" ? 1024 : unit.toLowerCase() === "m" ? 1_048_576 : 1;
  const value = Math.round(Number(num) * scale);
  if (!Number.isFinite(value)) return bad;
  if (value < 1) return { ok: false, error: "Use at least 1 token." };
  if (value > max) return { ok: false, error: `Use 2M (${max.toLocaleString("en-US")}) tokens or fewer.` };
  return { ok: true, value };
}

export const formatTokenCount = (n: number) => n.toLocaleString("en-US");

export const parseCsv = (raw: string): string[] =>
  raw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

export function groupShapeOffers<T extends { fleet: string; shape: string }>(
  shapes: readonly T[],
): Array<[string, T[]]> {
  const grouped = new Map<string, T[]>();
  for (const pool of shapes) {
    const key = `${pool.fleet}/${pool.shape}`;
    const list = grouped.get(key);
    if (list) list.push(pool);
    else grouped.set(key, [pool]);
  }
  return [...grouped.entries()].sort(([a], [b]) => a.localeCompare(b));
}

export const zonesForOffer = (pools: ReadonlyArray<{ zone?: string | null }>): string[] =>
  [...new Set(pools.map((p) => p.zone).filter((z): z is string => Boolean(z)))].sort();

export function summarizeShapes(shapes: readonly string[]): string {
  const grouped = new Map<string, number[]>();
  for (const shape of shapes) {
    const split = shape.lastIndexOf("-");
    const generation = split > 0 ? shape.slice(0, split) : "";
    const size = split > 0 ? shape.slice(split + 1) : "";
    if (generation && /^\d+$/.test(size)) {
      const sizes = grouped.get(generation) ?? [];
      sizes.push(Number(size));
      grouped.set(generation, sizes);
    } else if (!grouped.has(shape)) {
      grouped.set(shape, []);
    }
  }
  return [...grouped.entries()]
    .map(([gen, sizes]) =>
      sizes.length === 0
        ? gen
        : sizes.length === 1
          ? `${gen}-${sizes[0]}`
          : `${gen} ${Math.min(...sizes)}-${Math.max(...sizes)}`,
    )
    .join(", ");
}

export function downloadTextFile(filename: string, content: string, mime = "text/plain;charset=utf-8"): void {
  const url = URL.createObjectURL(new Blob([content], { type: mime }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
