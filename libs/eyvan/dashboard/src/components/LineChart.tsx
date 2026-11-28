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
  mountResponsiveUPlot,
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

function seriesDataEqual(a: RunSeries, b: RunSeries): boolean {
  if (a === b) return true;
  if (
    a.key !== b.key ||
    a.rank !== b.rank ||
    a.total !== b.total ||
    a.nonfinite !== b.nonfinite ||
    a.downsampled !== b.downsampled ||
    a.points.length !== b.points.length ||
    a.attempts.length !== b.attempts.length
  ) {
    return false;
  }
  for (let i = 0; i < a.points.length; i++) {
    const pa = a.points[i];
    const pb = b.points[i];
    if (pa[0] !== pb[0] || pa[1] !== pb[1] || pa[2] !== pb[2] || pa[3] !== pb[3]) return false;
  }
  for (let i = 0; i < a.attempts.length; i++) {
    if (a.attempts[i].attempt !== b.attempts[i].attempt || a.attempts[i].first_x !== b.attempts[i].first_x) {
      return false;
    }
  }
  return true;
}

function dotsEqual(a?: Array<[number, number]>, b?: Array<[number, number]>): boolean {
  if (a === b) return true;
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i][0] !== b[i][0] || a[i][1] !== b[i][1]) return false;
  }
  return true;
}

function percentilesEqual(a?: EpisodeBucket[], b?: EpisodeBucket[]): boolean {
  if (a === b) return true;
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i].x !== b[i].x || a[i].p50 !== b[i].p50 || a[i].p25 !== b[i].p25 || a[i].p75 !== b[i].p75) return false;
  }
  return true;
}

/** One lifecycle owner for canvas, resize observer, hover readout and theme changes. */
function LineChartInner({ series, x, smoothing, percentiles, dots }: LineChartProps) {
  const target = useRef<HTMLDivElement>(null);
  const hoverRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const element = target.current;
    if (!element || !series.points.length) return;
    const points = [...series.points].sort((a, b) => a[0] - b[0]);
    const rawValues = points.map((point) => (point[1] !== null && Number.isFinite(point[1]) ? point[1] : null));
    const values = applyEma(rawValues, smoothing, { resetOnGap: true });
    const xs = points.map((p) => p[0]);
    const maxs = points.map((p) => p[3]);
    const mins = points.map((p) => p[2]);
    const data: uPlot.AlignedData = [xs, maxs, mins, values];
    const byX = percentiles ? new Map(percentiles.map((bucket) => [bucket.x, bucket])) : null;
    if (percentiles && byX) {
      data.push(
        points.map((p) => byX.get(p[0])?.p75 ?? null),
        points.map((p) => byX.get(p[0])?.p25 ?? null),
      );
    }

    let finiteCount = 0;
    for (const v of values) {
      if (v !== null && Number.isFinite(v)) finiteCount += 1;
    }
    const showPointMarkers = finiteCount > 0 && finiteCount <= 2;

    const updateHoverReadout = (idx: number | null | undefined) => {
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
      const xLabel = x === "step" ? `step ${Math.round(xVal).toLocaleString()}` : `${x} ${formatAxisX(xVal, x)}`;
      const parts: string[] = [xLabel];
      if (percentiles && byX) {
        const bucket = byX.get(xVal);
        parts.push(`p50 ${formatChartValue(bucket?.p50 ?? raw)}`);
        if (bucket?.p25 != null && bucket?.p75 != null) {
          parts.push(`iqr ${formatChartValue(bucket.p25, true)}..${formatChartValue(bucket.p75, true)}`);
        }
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
        const axes = buildUPlotAxes(x, token);
        const accent = token("--accent");
        const bg = token("--bg");

        return new uPlot(
          {
            width,
            height: 210,
            scales: {
              x: {
                time: x === "time",
                range: (_self, min, max) => computeXRange(min, max, x),
              },
              y: {
                range: (_self, dataMin, dataMax) => {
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
            axes,
            legend: { show: false },
            cursor: { drag: { x: true, y: false } },
            series: [
              {},
              { label: "Max", stroke: "transparent", width: 0, points: { show: false } },
              { label: "Min", stroke: "transparent", width: 0, points: { show: false } },
              {
                label: series.key,
                stroke: accent,
                width: 1.5,
                spanGaps: false,
                points: showPointMarkers
                  ? { show: true, size: 7, fill: accent, stroke: bg, width: 1.5 }
                  : { show: false },
              },
              ...(percentiles
                ? [
                    { label: "p75", stroke: "transparent", width: 0, points: { show: false } },
                    { label: "p25", stroke: "transparent", width: 0, points: { show: false } },
                  ]
                : []),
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
              setCursor: [
                (plot) => {
                  updateHoverReadout(plot.cursor?.idx);
                },
              ],
              draw: [
                (plot) => {
                  const { ctx, bbox } = plot;
                  ctx.save();
                  ctx.beginPath();
                  ctx.rect(bbox.left, bbox.top, bbox.width, bbox.height);
                  ctx.clip();
                  ctx.strokeStyle = token("--amber");
                  ctx.fillStyle = token("--text-muted");
                  ctx.lineWidth = uPlot.pxRatio;
                  ctx.setLineDash([3 * uPlot.pxRatio, 4 * uPlot.pxRatio]);
                  ctx.font = `${9 * uPlot.pxRatio}px ${token("--mono")}`;
                  for (const attempt of series.attempts) {
                    if (attempt === series.attempts[0]) continue;
                    const left = plot.valToPos(attempt.first_x, "x", true);
                    ctx.beginPath();
                    ctx.moveTo(left, bbox.top);
                    ctx.lineTo(left, bbox.top + bbox.height);
                    ctx.stroke();
                    ctx.fillText(
                      `a.${String(attempt.attempt).padStart(2, "0")}`,
                      left + 4 * uPlot.pxRatio,
                      bbox.top + 12 * uPlot.pxRatio,
                    );
                  }
                  ctx.setLineDash([]);
                  ctx.fillStyle = token("--blue");
                  for (const [xValue, yValue] of dots ?? []) {
                    ctx.beginPath();
                    ctx.arc(
                      plot.valToPos(xValue, "x", true),
                      plot.valToPos(yValue, "y", true),
                      3 * uPlot.pxRatio,
                      0,
                      Math.PI * 2,
                    );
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
      () => updateHoverReadout(null),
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
  (prev, next) =>
    prev.x === next.x &&
    prev.smoothing === next.smoothing &&
    seriesDataEqual(prev.series, next.series) &&
    percentilesEqual(prev.percentiles, next.percentiles) &&
    dotsEqual(prev.dots, next.dots),
);
