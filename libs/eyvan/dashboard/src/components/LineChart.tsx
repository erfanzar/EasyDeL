// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { memo, useEffect, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import {
  applyEma,
  buildUPlotAxes,
  computeIntegerStepSplits,
  computeXRange,
  computeYRange,
  formatAxisX,
  formatHoverX,
  mountResponsiveUPlot,
  singlePointMarker,
} from "./charts/uplotShared";
import { formatChartValue } from "../lib/metricGrouping";
import type { EpisodeBucket, RunSeries } from "../types";

export { computeIntegerStepSplits, computeXRange, computeYRange, formatAxisX, formatChartValue };

export interface LineChartProps {
  series: RunSeries;
  x: string;
  smoothing: number;
  percentiles?: EpisodeBucket[];
  dots?: Array<[number, number]>;
}

const arrEq = <T,>(a: readonly T[] | undefined, b: readonly T[] | undefined, eq: (x: T, y: T) => boolean): boolean =>
  a === b || (Boolean(a && b) && a!.length === b!.length && a!.every((v, i) => eq(v, b![i])));

const seriesEqual = (a: RunSeries, b: RunSeries) =>
  a === b ||
  (a.key === b.key &&
    a.rank === b.rank &&
    a.total === b.total &&
    a.nonfinite === b.nonfinite &&
    a.downsampled === b.downsampled &&
    arrEq(a.points, b.points, (x, y) => x[0] === y[0] && x[1] === y[1] && x[2] === y[2] && x[3] === y[3]) &&
    arrEq(a.attempts, b.attempts, (x, y) => x.attempt === y.attempt && x.first_x === y.first_x));

const HIDDEN_SERIES = (label: string): uPlot.Series => ({
  label,
  stroke: "transparent",
  width: 0,
  points: { show: false },
});

function LineChartInner({ series, x, smoothing, percentiles, dots }: LineChartProps) {
  const target = useRef<HTMLDivElement>(null);
  const hoverRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const element = target.current;
    if (!element || !series.points.length) return;
    const points = [...series.points].sort((a, b) => a[0] - b[0]);
    const rawValues = points.map((p) => (p[1] !== null && Number.isFinite(p[1]) ? p[1] : null));
    const values = applyEma(rawValues, smoothing, { resetOnGap: true });
    const xs = points.map((p) => p[0]);
    const maxs = points.map((p) => p[3]);
    const mins = points.map((p) => p[2]);
    const data: uPlot.AlignedData = [xs, maxs, mins, values];
    const byX = percentiles ? new Map(percentiles.map((b) => [b.x, b])) : null;
    if (byX) {
      data.push(
        points.map((p) => byX.get(p[0])?.p75 ?? null),
        points.map((p) => byX.get(p[0])?.p25 ?? null),
      );
    }
    const finiteCount = values.reduce<number>((n, v) => (v !== null && Number.isFinite(v) ? n + 1 : n), 0);

    const updateHover = (idx: number | null | undefined) => {
      const badge = hoverRef.current;
      if (!badge) return;
      if (idx == null || idx < 0 || idx >= points.length) {
        badge.textContent = "";
        badge.hidden = true;
        return;
      }
      const xVal = xs[idx];
      const raw = rawValues[idx];
      const smoothed = values[idx];
      const parts = [formatHoverX(xVal, x)];
      if (byX) {
        const b = byX.get(xVal);
        parts.push(`p50 ${formatChartValue(b?.p50 ?? raw)}`);
        if (b?.p25 != null && b?.p75 != null)
          parts.push(`iqr ${formatChartValue(b.p25, true)}..${formatChartValue(b.p75, true)}`);
      } else if (smoothing > 0 && raw !== null && smoothed !== null) {
        parts.push(`ema ${formatChartValue(smoothed)}`, `raw ${formatChartValue(raw)}`);
      } else {
        parts.push(`val ${formatChartValue(raw)}`);
      }
      if (series.downsampled && mins[idx] !== null && maxs[idx] !== null && mins[idx] !== maxs[idx]) {
        parts.push(`[${formatChartValue(mins[idx], true)}..${formatChartValue(maxs[idx], true)}]`);
      }
      badge.textContent = parts.join(" · ");
      badge.hidden = false;
    };

    return mountResponsiveUPlot(
      element,
      210,
      (width, token) => {
        const accent = token("--accent");
        return new uPlot(
          {
            width,
            height: 210,
            scales: {
              x: { time: x === "time", range: (_s, min, max) => computeXRange(min, max, x) },
              y: {
                range: (_s, dataMin, dataMax) => {
                  let lo = Number.isFinite(dataMin) ? dataMin : null;
                  let hi = Number.isFinite(dataMax) ? dataMax : null;
                  for (const [, dotY] of dots ?? []) {
                    if (!Number.isFinite(dotY)) continue;
                    lo = lo === null ? dotY : Math.min(lo, dotY);
                    hi = hi === null ? dotY : Math.max(hi, dotY);
                  }
                  return computeYRange(lo, hi);
                },
              },
            },
            axes: buildUPlotAxes(x, token),
            legend: { show: false },
            cursor: { drag: { x: true, y: false } },
            series: [
              {},
              HIDDEN_SERIES("Max"),
              HIDDEN_SERIES("Min"),
              {
                label: series.key,
                stroke: accent,
                width: 1.5,
                spanGaps: false,
                points: singlePointMarker(finiteCount, accent, token("--bg")),
              },
              ...(percentiles ? [HIDDEN_SERIES("p75"), HIDDEN_SERIES("p25")] : []),
            ],
            bands: percentiles
              ? [
                  { series: [1, 2], fill: token("--accent-soft") },
                  { series: [4, 5], fill: token("--accent-line") },
                ]
              : series.downsampled
                ? [{ series: [1, 2], fill: token("--accent-soft") }]
                : [],
            hooks: {
              setCursor: [(plot) => updateHover(plot.cursor?.idx)],
              draw: [
                (plot) => {
                  const { ctx, bbox } = plot;
                  const px = uPlot.pxRatio;
                  ctx.save();
                  ctx.beginPath();
                  ctx.rect(bbox.left, bbox.top, bbox.width, bbox.height);
                  ctx.clip();
                  ctx.strokeStyle = token("--amber");
                  ctx.fillStyle = token("--text-muted");
                  ctx.lineWidth = px;
                  ctx.setLineDash([3 * px, 4 * px]);
                  ctx.font = `${9 * px}px ${token("--mono")}`;
                  for (let i = 1; i < series.attempts.length; i++) {
                    const a = series.attempts[i];
                    const left = plot.valToPos(a.first_x, "x", true);
                    ctx.beginPath();
                    ctx.moveTo(left, bbox.top);
                    ctx.lineTo(left, bbox.top + bbox.height);
                    ctx.stroke();
                    ctx.fillText(`a.${String(a.attempt).padStart(2, "0")}`, left + 4 * px, bbox.top + 12 * px);
                  }
                  ctx.setLineDash([]);
                  ctx.fillStyle = token("--blue");
                  for (const [xv, yv] of dots ?? []) {
                    ctx.beginPath();
                    ctx.arc(plot.valToPos(xv, "x", true), plot.valToPos(yv, "y", true), 3 * px, 0, Math.PI * 2);
                    ctx.fill();
                  }
                  ctx.restore();
                },
              ],
            },
          },
          data,
          element,
        );
      },
      () => updateHover(null),
    );
  }, [series, smoothing, x, percentiles, dots]);

  return (
    <div className="line-chart-wrap">
      <div className="line-chart-hover" ref={hoverRef} hidden aria-live="polite" />
      <div className="line-chart" ref={target} role="img" aria-label={`${series.key} chart`}>
        {!series.points.length && <span className="chart-empty">No points for this axis</span>}
      </div>
    </div>
  );
}

export const LineChart = memo(
  LineChartInner,
  (p, n) =>
    p.x === n.x &&
    p.smoothing === n.smoothing &&
    seriesEqual(p.series, n.series) &&
    arrEq(
      p.percentiles,
      n.percentiles,
      (a, b) => a.x === b.x && a.p50 === b.p50 && a.p25 === b.p25 && a.p75 === b.p75,
    ) &&
    arrEq(p.dots, n.dots, (a, b) => a[0] === b[0] && a[1] === b[1]),
);
