// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { memo, useEffect, useMemo, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import {
  applyEma,
  buildUPlotAxes,
  computeXRange,
  computeYRange,
  formatHoverX,
  mountResponsiveUPlot,
  singlePointMarker,
} from "./charts/uplotShared";
import { compareRunColor, COMPARE_RUN_PALETTE_DARK, COMPARE_RUN_PALETTE_LIGHT } from "../lib/comparePalette";
import { formatChartValue } from "../lib/metricGrouping";
import { readThemeMode } from "../lib/useThemeMode";
import type { RunCompareSeriesData } from "../types";

export { compareRunColor, COMPARE_RUN_PALETTE_DARK, COMPARE_RUN_PALETTE_LIGHT };

export interface CompareChartRun {
  runId: string;
  label: string;
  colorIndex: number;
  series: RunCompareSeriesData;
  visible: boolean;
}

export interface CompareLineChartProps {
  metricKey: string;
  runs: CompareChartRun[];
  x: string;
  smoothing: number;
}

const numsEq = (a: readonly (number | null)[], b: readonly (number | null)[]) =>
  a === b || (a.length === b.length && a.every((v, i) => v === b[i]));

const compareRunsEqual = (a: CompareChartRun[], b: CompareChartRun[]) =>
  a === b ||
  (a.length === b.length &&
    a.every(
      (r, i) =>
        r.runId === b[i].runId &&
        r.label === b[i].label &&
        r.colorIndex === b[i].colorIndex &&
        r.visible === b[i].visible &&
        numsEq(r.series.x, b[i].series.x) &&
        numsEq(r.series.y, b[i].series.y),
    ));

function CompareLineChartInner({ metricKey, runs, x, smoothing }: CompareLineChartProps) {
  const target = useRef<HTMLDivElement>(null);
  const hoverRef = useRef<HTMLDivElement>(null);
  const activeRuns = useMemo(() => runs.filter((item) => item.visible && item.series.x.length > 0), [runs]);

  useEffect(() => {
    const element = target.current;
    if (!element || !activeRuns.length) return;
    const xSet = new Set<number>();
    const perRunMaps = activeRuns.map((run) => {
      const smoothed = applyEma(run.series.y, smoothing, { resetOnGap: false });
      const map = new Map<number, number | null>();
      for (let i = 0; i < run.series.x.length; i++) {
        const xv = run.series.x[i];
        const yv = smoothed[i] ?? null;
        if (!Number.isFinite(xv)) continue;
        xSet.add(xv);
        map.set(xv, yv !== null && Number.isFinite(yv) ? yv : null);
      }
      return map;
    });
    const xs = [...xSet].sort((a, b) => a - b);
    if (!xs.length) return;
    const alignedSeries = perRunMaps.map((m) => xs.map((xv) => m.get(xv) ?? null));
    const data: uPlot.AlignedData = [xs, ...alignedSeries];

    const updateHover = (idx: number | null | undefined) => {
      const badge = hoverRef.current;
      if (!badge) return;
      if (idx == null || idx < 0 || idx >= xs.length) {
        badge.textContent = "";
        badge.hidden = true;
        return;
      }
      const parts = [formatHoverX(xs[idx], x)];
      for (let i = 0; i < activeRuns.length; i++) {
        const val = alignedSeries[i][idx];
        if (val !== null && Number.isFinite(val)) parts.push(`${activeRuns[i].label}: ${formatChartValue(val)}`);
      }
      badge.textContent = parts.join(" · ");
      badge.hidden = false;
    };

    return mountResponsiveUPlot(
      element,
      220,
      (width, token) => {
        const theme = readThemeMode();
        const bg = token("--bg");
        return new uPlot(
          {
            width,
            height: 220,
            scales: {
              x: { time: x === "time", range: (_s, min, max) => computeXRange(min, max, x) },
              y: {
                range: (_s, lo, hi) => computeYRange(Number.isFinite(lo) ? lo : null, Number.isFinite(hi) ? hi : null),
              },
            },
            axes: buildUPlotAxes(x, token),
            legend: { show: false },
            cursor: { drag: { x: true, y: false } },
            series: [
              {},
              ...activeRuns.map((run, idx) => {
                const stroke = compareRunColor(run.colorIndex, theme);
                const finite = alignedSeries[idx].filter((v) => v !== null).length;
                return {
                  label: run.label,
                  stroke,
                  width: 1.75,
                  spanGaps: true,
                  points: singlePointMarker(finite, stroke, bg),
                };
              }),
            ],
            hooks: { setCursor: [(plot) => updateHover(plot.cursor?.idx)] },
          },
          data,
          element,
        );
      },
      () => updateHover(null),
    );
  }, [activeRuns, smoothing, x]);

  return (
    <div className="line-chart-wrap compare-line-chart-wrap">
      <div className="line-chart-hover" ref={hoverRef} hidden aria-live="polite" />
      <div className="line-chart" ref={target} role="img" aria-label={`${metricKey} comparison chart`}>
        {!activeRuns.length && <span className="chart-empty">No visible runs have points for this metric</span>}
      </div>
    </div>
  );
}

export const CompareLineChart = memo(
  CompareLineChartInner,
  (p, n) =>
    p.metricKey === n.metricKey && p.x === n.x && p.smoothing === n.smoothing && compareRunsEqual(p.runs, n.runs),
);
