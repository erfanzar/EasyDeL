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
  /**
   * When true, null/non-finite gaps reset the EMA accumulator so the next
   * finite point restarts without blending across missing segments.
   */
  resetOnGap: boolean;
}

/**
 * Exponential moving average over a nullable numeric series.
 * Non-finite inputs normalize to `null`; `smoothing <= 0` preserves finite
 * values verbatim.
 */
export function applyEma(
  values: ReadonlyArray<number | null | undefined>,
  smoothing: number,
  options: ApplyEmaOptions,
): Array<number | null> {
  let previous: number | null = null;
  return values.map((value) => {
    if (value === null || value === undefined || !Number.isFinite(value)) {
      if (options.resetOnGap) previous = null;
      return null;
    }
    if (smoothing <= 0) return value;
    previous = previous === null ? value : smoothing * previous + (1 - smoothing) * value;
    return previous;
  });
}

/** Format an X-axis value according to axis kind (`step`, `time`, or custom numeric). */
export function formatAxisX(value: number | null | undefined, x: string, compact = false): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  if (x === "time") {
    return new Date(value * 1000).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      ...(compact ? {} : { second: "2-digit" }),
      hour12: false,
    });
  }
  if (x === "step") {
    if (!Number.isInteger(value) && Math.abs(value - Math.round(value)) > 1e-6) return "";
    return Math.round(value).toLocaleString();
  }
  return formatChartValue(value, compact);
}

/**
 * Compute clean integer-only tick splits for step axes so short runs (e.g. steps 1..2)
 * never display fractional ticks like 1.1, 1.2, 1.3.
 */
export function computeIntegerStepSplits(min: number, max: number, maxTicks = 6): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [];
  const lo = Math.ceil(min);
  const hi = Math.floor(max);
  if (lo > hi) return [Math.round((min + max) / 2)];
  const span = hi - lo;
  if (span === 0) return [lo];
  const rawStep = span / Math.max(1, maxTicks - 1);
  const step = INTEGER_STEP_INCRS.find((candidate) => candidate >= rawStep) ?? Math.ceil(rawStep);
  const first = Math.ceil(lo / step) * step;
  const ticks: number[] = [];
  for (let v = first; v <= hi; v += step) {
    ticks.push(v);
  }
  if (!ticks.length) ticks.push(lo);
  return ticks;
}

/**
 * Compute a tight, readable Y scale range.
 * Avoids uPlot's default 0..100 void when all values are flat (e.g. constant 0).
 */
export function computeYRange(min: number | null, max: number | null): [number, number] {
  if (min === null || max === null || !Number.isFinite(min) || !Number.isFinite(max)) {
    return [-1, 1];
  }
  if (min === max) {
    if (min === 0) return [-0.5, 0.5];
    const pad = Math.max(Math.abs(min) * 0.1, 1e-6);
    const lo = min - pad;
    const hi = max + pad;
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [min, max];
    return [lo, hi];
  }
  const span = max - min;
  if (!Number.isFinite(span)) return [min, max];
  const pad = span * 0.08;
  const lo = min - pad;
  const hi = max + pad;
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [min, max];
  return [lo, hi];
}

/** Compute a symmetric X range for single-point runs so the point sits centered and visible. */
export function computeXRange(min: number, max: number, x: string): [number, number] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  if (min === max) {
    if (x === "step") return [Math.max(0, Math.floor(min) - 1), Math.floor(min) + 1];
    if (x === "time") return [min - 30, max + 30];
    const pad = Math.max(Math.abs(min) * 0.1, 1);
    return [min - pad, max + pad];
  }
  return [min, max];
}

/** Build the shared X/Y uPlot axis definitions styled from active CSS theme tokens. */
export function buildUPlotAxes(x: string, token: (name: string) => string): [uPlot.Axis, uPlot.Axis] {
  const baseAxis = {
    stroke: token("--text-soft"),
    grid: { stroke: token("--border") },
    ticks: { stroke: token("--border") },
    font: `10px ${token("--mono")}`,
    size: 36,
  };
  const xAxis: uPlot.Axis =
    x === "step"
      ? {
          ...baseAxis,
          incrs: INTEGER_STEP_INCRS,
          splits: (_self, _axisIdx, scaleMin, scaleMax) => computeIntegerStepSplits(scaleMin, scaleMax, 6),
          values: (_self, splits) => splits.map((value) => formatAxisX(value, "step", true)),
        }
      : x === "time"
        ? { ...baseAxis }
        : {
            ...baseAxis,
            values: (_self, splits) => splits.map((value) => formatChartValue(value, true)),
          };
  const yAxis: uPlot.Axis = {
    ...baseAxis,
    size: 56,
    values: (_self, splits) => splits.map((value) => formatChartValue(value, true)),
  };
  return [xAxis, yAxis];
}

/**
 * Own a uPlot instance's responsive sizing (`ResizeObserver` + window resize)
 * and theme-change remounting (`observeThemeMode`), returning a full teardown.
 */
export function mountResponsiveUPlot(
  element: HTMLElement,
  height: number,
  createChart: (width: number, token: (name: string) => string) => uPlot,
  onCleanup?: () => void,
): () => void {
  const getWidth = () => Math.max(180, element.clientWidth);
  const mount = () => {
    const style = getComputedStyle(element);
    const token = (name: string) => style.getPropertyValue(name).trim();
    return createChart(getWidth(), token);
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
