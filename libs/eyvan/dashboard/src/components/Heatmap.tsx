// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useEffect, useMemo, useRef, useState } from "react";
import { observeThemeMode } from "../lib/useThemeMode";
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
  const safeHovered = hovered !== null && hovered >= 0 && hovered < columns.length ? hovered : null;

  useEffect(() => {
    const element = canvas.current;
    if (!element || !columns.length || data.edges.length < 2) return;
    const draw = () => {
      const width = Math.max(220, element.parentElement?.clientWidth ?? 0);
      const ratio = globalThis.devicePixelRatio || 1;
      element.width = Math.round(width * ratio);
      element.height = Math.round(HEIGHT * ratio);
      element.style.width = `${width}px`;
      element.style.height = `${HEIGHT}px`;
      const ctx = element.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0, 0, width, HEIGHT);
      const style = getComputedStyle(element);
      const token = (name: string) => style.getPropertyValue(name).trim();
      const first = columns[0].x;
      const last = columns[columns.length - 1].x;
      const lo = data.edges[0];
      const hi = data.edges[data.edges.length - 1];
      const plotWidth = width - PAD.left - PAD.right;
      const plotHeight = HEIGHT - PAD.top - PAD.bottom;
      const sx = (pos: number) => PAD.left + pos * plotWidth;
      const sy = (y: number) => PAD.top + (1 - fraction(y, lo, hi)) * plotHeight;
      let max = 0;
      for (const col of columns) for (const count of col.counts) if (count > max) max = count;

      ctx.fillStyle = token("--accent");
      columns.forEach((column, i) => {
        const left = i === 0 ? 0 : (positions[i - 1] + positions[i]) / 2;
        const right = i === columns.length - 1 ? 1 : (positions[i] + positions[i + 1]) / 2;
        const w = Math.max(0.5, sx(right) - sx(left));
        column.counts.forEach((count, j) => {
          if (count <= 0 || max <= 0 || j + 1 >= data.edges.length) return;
          ctx.globalAlpha = Math.pow(count / max, 0.6);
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
    };
    draw();
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(draw);
    if (element.parentElement) observer?.observe(element.parentElement);
    const disconnectTheme = observeThemeMode(draw);
    globalThis.addEventListener("resize", draw);
    return () => {
      observer?.disconnect();
      disconnectTheme();
      globalThis.removeEventListener("resize", draw);
    };
  }, [data, columns, positions, safeHovered]);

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
          let closest = 0;
          for (let i = 1; i < positions.length; i++) {
            if (Math.abs(positions[i] - p) < Math.abs(positions[closest] - p)) closest = i;
          }
          setHovered(closest);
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
            <span>Under {fmtNum(active.under)}</span>
            <span>Over {fmtNum(active.over)}</span>
            <span>Non-finite {fmtNum(active.nonfinite)}</span>
          </>
        ) : (
          <span>Hover a column or focus the heatmap and use arrow keys · brighter = more mass · gamma 0.6</span>
        )}
      </div>
    </>
  );
}
