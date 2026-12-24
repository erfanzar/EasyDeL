// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useEffect, useMemo, useRef, useState } from "react";
import { mountResponsiveCanvas } from "../lib/useThemeMode";
import type { RunHistogramsResponse } from "../types";

const PAD = { left: 48, right: 12, top: 12, bottom: 38 };
const HEIGHT = 260;

const fmtNum = (value: number | null) => {
  if (value === null || !Number.isFinite(value)) return "unknown";
  const abs = Math.abs(value);
  return abs !== 0 && (abs < 1e-3 || abs >= 1e6)
    ? value.toExponential(1)
    : value.toLocaleString(undefined, { maximumFractionDigits: 3 });
};

function fraction(value: number, lo: number, hi: number) {
  if (lo === hi) return 0.5;
  const scale = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
  return (value / scale - lo / scale) / (hi / scale - lo / scale);
}

const fmtX = (value: number, x: string) =>
  x === "time"
    ? new Date(value * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false })
    : x === "step"
      ? Math.round(value).toLocaleString()
      : fmtNum(value);

export function Heatmap({ data }: { data: RunHistogramsResponse }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [hovered, setHovered] = useState<number | null>(null);
  const columns = useMemo(() => [...data.columns].sort((a, b) => a.x - b.x), [data.columns]);
  const positions = useMemo(() => {
    if (!columns.length) return [];
    const first = columns[0].x;
    const last = columns[columns.length - 1].x;
    return columns.map((c) => fraction(c.x, first, last));
  }, [columns]);
  const maxCount = useMemo(() => {
    let max = 0;
    for (const col of columns) for (const count of col.counts) if (count > max) max = count;
    return max;
  }, [columns]);
  const safeHovered = hovered !== null && hovered >= 0 && hovered < columns.length ? hovered : null;

  useEffect(() => {
    const element = canvas.current;
    if (!element || !columns.length || data.edges.length < 2) return;
    return mountResponsiveCanvas(element, HEIGHT, (ctx, width, token) => {
      const first = columns[0].x;
      const last = columns[columns.length - 1].x;
      const lo = data.edges[0];
      const hi = data.edges[data.edges.length - 1];
      const plotWidth = width - PAD.left - PAD.right;
      const plotHeight = HEIGHT - PAD.top - PAD.bottom;
      const sx = (pos: number) => PAD.left + pos * plotWidth;
      const sy = (y: number) => PAD.top + (1 - fraction(y, lo, hi)) * plotHeight;

      ctx.fillStyle = token("--accent");
      columns.forEach((column, i) => {
        const left = i === 0 ? 0 : (positions[i - 1] + positions[i]) / 2;
        const right = i === columns.length - 1 ? 1 : (positions[i] + positions[i + 1]) / 2;
        const w = Math.max(0.5, sx(right) - sx(left));
        column.counts.forEach((count, j) => {
          if (count <= 0 || maxCount <= 0 || j + 1 >= data.edges.length) return;
          ctx.globalAlpha = Math.pow(count / maxCount, 0.6);
          ctx.fillRect(sx(left), sy(data.edges[j + 1]), w, Math.max(0.5, sy(data.edges[j]) - sy(data.edges[j + 1])));
        });
      });

      if (safeHovered !== null) {
        ctx.globalAlpha = 0.28;
        ctx.fillStyle = token("--text");
        ctx.fillRect(sx(positions[safeHovered]) - 1, PAD.top, 2, plotHeight);
      }

      ctx.globalAlpha = 1;
      ctx.fillStyle = token("--text-soft");
      ctx.font = `10px ${token("--mono")}`;
      ctx.textAlign = "right";
      [lo, lo / 2 + hi / 2, hi].forEach((v) => ctx.fillText(fmtNum(v), PAD.left - 7, sy(v) + 3));
      ctx.textAlign = "center";

      if (first === last) {
        ctx.fillText(fmtX(first, data.x), sx(0.5), HEIGHT - 21);
      } else if (data.x === "step") {
        const seen = new Set<number>();
        for (let i = 0; i <= 4; i++) {
          const rounded = Math.round(first * (1 - i / 4) + last * (i / 4));
          if (seen.has(rounded)) continue;
          seen.add(rounded);
          ctx.fillText(rounded.toLocaleString(), sx(fraction(rounded, first, last)), HEIGHT - 21);
        }
      } else {
        for (let i = 0; i <= 4; i++) {
          ctx.fillText(fmtX(first * (1 - i / 4) + last * (i / 4), data.x), sx(i / 4), HEIGHT - 21);
        }
      }
      ctx.fillText(data.x, PAD.left + plotWidth / 2, HEIGHT - 4);
    });
  }, [data, columns, positions, maxCount, safeHovered]);

  const active = safeHovered === null ? null : columns[safeHovered];
  return (
    <>
      <canvas
        ref={canvas}
        className="histogram-heatmap"
        role="img"
        aria-label={`${data.key} histogram heatmap. Hover or use arrow keys to inspect columns.`}
        tabIndex={0}
        onMouseMove={(e) => {
          if (!positions.length) return;
          const bounds = e.currentTarget.getBoundingClientRect();
          const plotWidth = Math.max(1, (bounds.width || e.currentTarget.clientWidth || 220) - PAD.left - PAD.right);
          const p = Math.max(0, Math.min(1, (e.clientX - bounds.left - PAD.left) / plotWidth));
          let loIdx = 0;
          let hiIdx = positions.length - 1;
          while (loIdx < hiIdx) {
            const mid = (loIdx + hiIdx) >> 1;
            if (positions[mid] < p) loIdx = mid + 1;
            else hiIdx = mid;
          }
          const prev = loIdx > 0 ? loIdx - 1 : 0;
          setHovered(Math.abs(positions[prev] - p) <= Math.abs(positions[loIdx] - p) ? prev : loIdx);
        }}
        onMouseLeave={() => setHovered(null)}
        onKeyDown={(e) => {
          if (e.key === "ArrowLeft" || e.key === "ArrowRight" || e.key === "Home" || e.key === "End") {
            e.preventDefault();
            setHovered((v) =>
              e.key === "Home"
                ? 0
                : e.key === "End"
                  ? columns.length - 1
                  : Math.max(0, Math.min(columns.length - 1, (v ?? 0) + (e.key === "ArrowRight" ? 1 : -1))),
            );
          }
        }}
      />
      <div className="chart-readout heatmap-readout" aria-live="polite">
        {active ? (
          <>
            <span>
              Step <b>{fmtNum(active.step)}</b>
            </span>
            <span>
              n <b>{fmtNum(active.n)}</b>
            </span>
            <span>
              Mean <b>{fmtNum(active.mean)}</b>
            </span>
            <span>
              Std <b>{fmtNum(active.std)}</b>
            </span>
            {active.under > 0 && <span>Below range {fmtNum(active.under)}</span>}
            {active.over > 0 && <span>Above range {fmtNum(active.over)}</span>}
            {active.nonfinite > 0 && <span className="run-dropped">Non-finite {fmtNum(active.nonfinite)}</span>}
          </>
        ) : (
          <span>Hover a column, or focus the chart and use the arrow keys. Brighter means more values.</span>
        )}
      </div>
    </>
  );
}
