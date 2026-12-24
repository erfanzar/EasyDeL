// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type uPlot from "uplot";

import { formatChartValue } from "../../lib/metricGrouping";
import { observeThemeMode } from "../../lib/useThemeMode";

export const INTEGER_STEP_INCRS = [
  1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000, 10000, 25000, 50000, 100000, 250000, 500000, 1000000,
  2000000, 5000000, 10000000,
];

export interface ApplyEmaOptions {
  resetOnGap: boolean;
}

export function applyEma(
  values: ReadonlyArray<number | null | undefined>,
  smoothing: number,
  options: ApplyEmaOptions,
): Array<number | null> {
  let prev: number | null = null;
  return values.map((v) => {
    if (v === null || v === undefined || !Number.isFinite(v)) {
      if (options.resetOnGap) prev = null;
      return null;
    }
    if (smoothing <= 0) return v;
    prev = prev === null ? v : smoothing * prev + (1 - smoothing) * v;
    return prev;
  });
}

const TIME_FMT = new Intl.DateTimeFormat(undefined, {
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
});
const TIME_COMPACT_FMT = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", hour12: false });

export function formatAxisX(value: number | null | undefined, x: string, compact = false): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "-";
  if (x === "time") return (compact ? TIME_COMPACT_FMT : TIME_FMT).format(new Date(value * 1000));
  if (x === "step") {
    if (!Number.isInteger(value) && Math.abs(value - Math.round(value)) > 1e-6) return "";
    return Math.round(value).toLocaleString();
  }
  return formatChartValue(value, compact);
}

export const formatHoverX = (value: number, x: string) =>
  x === "step" ? `step ${Math.round(value).toLocaleString()}` : `${x} ${formatAxisX(value, x)}`;

export const singlePointMarker = (finiteCount: number, fill: string, stroke: string): uPlot.Series.Points =>
  finiteCount > 0 && finiteCount <= 2 ? { show: true, size: 7, fill, stroke, width: 1.5 } : { show: false };

export function computeIntegerStepSplits(min: number, max: number, maxTicks = 6): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [];
  const lo = Math.ceil(min);
  const hi = Math.floor(max);
  if (lo > hi) return [Math.round((min + max) / 2)];
  const span = hi - lo;
  if (span === 0) return [lo];
  const rawStep = span / Math.max(1, maxTicks - 1);
  const step = INTEGER_STEP_INCRS.find((c) => c >= rawStep) ?? Math.ceil(rawStep);
  const ticks: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) ticks.push(v);
  return ticks.length ? ticks : [lo];
}

export function computeYRange(min: number | null, max: number | null): [number, number] {
  if (min === null || max === null || !Number.isFinite(min) || !Number.isFinite(max)) return [-1, 1];
  if (min === max) {
    if (min === 0) return [-0.5, 0.5];
    const pad = Math.max(Math.abs(min) * 0.1, 1e-6);
    const lo = min - pad;
    const hi = max + pad;
    return Number.isFinite(lo) && Number.isFinite(hi) ? [lo, hi] : [min, max];
  }
  const span = max - min;
  if (!Number.isFinite(span)) return [min, max];
  const lo = min - span * 0.08;
  const hi = max + span * 0.08;
  return Number.isFinite(lo) && Number.isFinite(hi) ? [lo, hi] : [min, max];
}

export function computeXRange(min: number, max: number, x: string): [number, number] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  if (min !== max) return [min, max];
  if (x === "step") return [Math.max(0, Math.floor(min) - 1), Math.floor(min) + 1];
  if (x === "time") return [min - 30, max + 30];
  const pad = Math.max(Math.abs(min) * 0.1, 1);
  return [min - pad, max + pad];
}

export function buildUPlotAxes(x: string, token: (name: string) => string): [uPlot.Axis, uPlot.Axis] {
  const base = {
    stroke: token("--text-soft"),
    grid: { stroke: token("--border") },
    ticks: { stroke: token("--border") },
    font: `10px ${token("--mono")}`,
    size: 36,
  };
  const xAxis: uPlot.Axis =
    x === "step"
      ? {
          ...base,
          incrs: INTEGER_STEP_INCRS,
          splits: (_s, _i, lo, hi) => computeIntegerStepSplits(lo, hi, 6),
          values: (_s, splits) => splits.map((v) => formatAxisX(v, "step", true)),
        }
      : x === "time"
        ? { ...base }
        : { ...base, values: (_s, splits) => splits.map((v) => formatChartValue(v, true)) };
  const yAxis: uPlot.Axis = { ...base, size: 56, values: (_s, splits) => splits.map((v) => formatChartValue(v, true)) };
  return [xAxis, yAxis];
}

export const arrEq = <T>(
  a: readonly T[] | undefined,
  b: readonly T[] | undefined,
  eq: (x: T, y: T) => boolean = (x, y) => x === y,
): boolean => a === b || (Boolean(a && b) && a!.length === b!.length && a!.every((v, i) => eq(v, b![i])));

/** Show text, or separate values each in its own span, in a chart's hover badge. `null` hides it. */
export function setHoverBadge(badge: HTMLDivElement | null, content: string | readonly string[] | null) {
  if (!badge) return;
  const parts = content === null ? [] : typeof content === "string" ? [content] : content;
  badge.replaceChildren(
    ...parts.flatMap((part, i) => {
      const span = document.createElement("span");
      span.textContent = part;
      return i ? [" ", span] : [span];
    }),
  );
  badge.hidden = content === null;
}

export const uplotBaseOpts = (
  width: number,
  height: number,
  x: string,
  token: (name: string) => string,
  yRange: uPlot.Scale.Range,
): Pick<uPlot.Options, "width" | "height" | "scales" | "axes" | "legend" | "cursor"> => ({
  width,
  height,
  scales: {
    x: { time: x === "time", range: (_s, min, max) => computeXRange(min, max, x) },
    y: { range: yRange },
  },
  axes: buildUPlotAxes(x, token),
  legend: { show: false },
  cursor: { drag: { x: true, y: false } },
});

export function mountResponsiveUPlot(
  element: HTMLElement,
  height: number,
  createChart: (width: number, token: (name: string) => string) => uPlot,
  onCleanup?: () => void,
): () => void {
  const getWidth = () => Math.max(180, element.clientWidth);
  const mount = () => {
    const style = getComputedStyle(element);
    return createChart(getWidth(), (name) => style.getPropertyValue(name).trim());
  };
  let chart = mount();
  const resize = () => chart.setSize({ width: getWidth(), height });
  const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(resize);
  observer?.observe(element);
  globalThis.addEventListener("resize", resize);
  const disconnectTheme = observeThemeMode(() => {
    chart.destroy();
    chart = mount();
  });
  return () => {
    onCleanup?.();
    observer?.disconnect();
    disconnectTheme();
    globalThis.removeEventListener("resize", resize);
    chart.destroy();
  };
}
