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
  const slices = replicas > 1 ? `${replicas} x ${accelerator}` : accelerator;
  return chips ? `${slices} · ${chips} chips` : slices;
}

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
