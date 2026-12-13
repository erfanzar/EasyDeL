// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useEffect, useMemo, useRef, useState } from "react";
import { type BlobLoader, useRunBlob } from "../components/BlobMedia";
import { TrackingState } from "../components/TrackingState";
import { observeThemeMode } from "../lib/useThemeMode";
import type * as T from "../types";
import * as U from "../components/ui";

export interface RolloutLoaders {
  loadRollouts: (id: string, opts: T.RunRolloutsOptions, s: AbortSignal) => Promise<T.RunRolloutsResponse>;
  loadRollout: (id: string, itemId: string, s: AbortSignal) => Promise<T.RunRollout>;
  loadBlob: BlobLoader;
}

const COLORS = ["--accent", "--ok", "--red", "--violet", "--amber", "--text-soft"];
const LEFT = 74,
  RIGHT = 12,
  ROW = 50;
const colorTok = (a: number) => COLORS[((a % COLORS.length) + COLORS.length) % COLORS.length];
const fmt = (v: unknown) => U.fmtNum(v, 3, "unknown");

function RolloutTracks({
  rollout,
  position,
  seek,
}: {
  rollout: T.RunRollout;
  position: number;
  seek: (s: number) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const names = useMemo(
    () => [
      ...new Set([
        ...["reward", "value"].filter((k) => k in rollout.tracks),
        ...(rollout.actions ? ["action"] : []),
        ...Object.keys(rollout.tracks),
      ]),
    ],
    [rollout.actions, rollout.tracks],
  );
  const maxStep = Math.max(0, rollout.length - 1);

  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    const draw = () => {
      const width = Math.max(220, el.parentElement?.clientWidth ?? 0),
        height = Math.max(1, names.length) * ROW + 22,
        ratio = globalThis.devicePixelRatio || 1;
      el.width = Math.round(width * ratio);
      el.height = Math.round(height * ratio);
      el.style.width = `${width}px`;
      el.style.height = `${height}px`;
      const ctx = el.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0, 0, width, height);
      const style = getComputedStyle(el),
        tok = (n: string) => style.getPropertyValue(n).trim();
      const plotW = Math.max(1, width - LEFT - RIGHT),
        safeLen = Math.max(1, rollout.length),
        sx = (s: number) => LEFT + (s / Math.max(1, rollout.length - 1)) * plotW;
      const line = (x1: number, y1: number, x2: number, y2: number, color: string) => {
        ctx.strokeStyle = color;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      };
      ctx.font = `10px ${tok("--mono")}`;
      names.forEach((name, row) => {
        const top = row * ROW;
        ctx.fillStyle = tok("--text-soft");
        ctx.fillText(name, 0, top + 26, LEFT - 8);
        line(LEFT, top + ROW - 1, width - RIGHT, top + ROW - 1, tok("--border"));
        if (name === "action" && rollout.actions) {
          const barW = Math.max(0.6, plotW / safeLen);
          rollout.actions.forEach((a, s) => {
            if (a !== null) {
              ctx.fillStyle = tok(colorTok(a));
              ctx.fillRect(LEFT + (s / safeLen) * plotW, top + 12, barW, ROW - 24);
            }
          });
          return;
        }
        const vals = rollout.tracks[name] ?? [],
          fin = vals.filter((v): v is number => typeof v === "number" && Number.isFinite(v));
        if (!fin.length) return;
        const lo = name === "reward" ? Math.min(0, ...fin) : Math.min(...fin),
          hi = name === "reward" ? Math.max(0, ...fin) : Math.max(...fin),
          scale = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
        const sy = (v: number) =>
          top + 5 + (lo === hi ? 0.5 : (hi / scale - v / scale) / (hi / scale - lo / scale)) * (ROW - 10);
        ctx.strokeStyle = tok(name === "entropy" ? "--violet" : "--accent");
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        let conn = false;
        vals.forEach((v, s) => {
          if (typeof v !== "number" || !Number.isFinite(v)) {
            conn = false;
            return;
          }
          if (name === "reward") {
            ctx.moveTo(sx(s), sy(0));
            ctx.lineTo(sx(s), sy(v));
          } else {
            if (conn) ctx.lineTo(sx(s), sy(v));
            else ctx.moveTo(sx(s), sy(v));
            conn = true;
          }
        });
        ctx.stroke();
      });
      line(sx(position), 0, sx(position), names.length * ROW, tok("--accent"));
      ctx.fillStyle = tok("--text-soft");
      ctx.fillText("0", LEFT, height - 4);
      ctx.fillText(String(maxStep), width - RIGHT - 28, height - 4);
    };
    draw();
    const obs = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(draw);
    if (el.parentElement) obs?.observe(el.parentElement);
    const offTheme = observeThemeMode(draw);
    globalThis.addEventListener("resize", draw);
    return () => {
      obs?.disconnect();
      offTheme();
      globalThis.removeEventListener("resize", draw);
    };
  }, [rollout, position, names, maxStep]);

  return (
    <canvas
      ref={canvas}
      className="rollout-tracks"
      role="img"
      aria-label={`Per-step tracks: ${names.join(", ")}. Click to seek, arrows to step, space to play.`}
      tabIndex={0}
      onClick={(e) => {
        const b = e.currentTarget.getBoundingClientRect();
        seek(
          Math.round(
            ((e.clientX - b.left - LEFT) /
              Math.max(1, (b.width || e.currentTarget.clientWidth || 220) - LEFT - RIGHT)) *
              maxStep,
          ),
        );
      }}
    />
  );
}

function RolloutPlayer({
  runId,
  rollout,
  loadBlob,
  onRetry,
}: {
  runId: string;
  rollout: T.RunRollout;
  loadBlob: BlobLoader;
  revision: number;
  onRetry: () => void;
}) {
  const maxStep = Math.max(0, rollout.length - 1),
    video = useRef<HTMLVideoElement>(null);
  const [pos, setPos] = useState(0);
  const [pb, patchPb] = U.usePatch({ playing: false, err: false, retry: 0 });
  const media = useRunBlob(runId, rollout.video, loadBlob, pb.retry);

  const secPerStep = () => {
    const fpsSec = rollout.fps != null && rollout.fps > 0 ? 1 / rollout.fps : NaN;
    if (Number.isFinite(fpsSec) && fpsSec > 0) return fpsSec;
    const dur = video.current?.duration;
    return dur != null && Number.isFinite(dur) && dur > 0 ? dur / Math.max(1, rollout.length - 1) : 0;
  };
  const playVideo = () => void video.current?.play().catch(() => patchPb({ playing: false, err: true }));
  const seek = (next: number) => {
    const step = Math.max(0, Math.min(maxStep, next));
    setPos(step);
    const sec = secPerStep(),
      target = step * sec;
    if (video.current && sec > 0 && Number.isFinite(target) && target >= 0) video.current.currentTime = target;
  };

  useEffect(() => {
    if (!pb.playing || media?.url) return;
    const ms =
      rollout.fps != null && Number.isFinite(rollout.fps) && rollout.fps > 0
        ? Math.max(4, Math.min(60_000, 1000 / rollout.fps))
        : 1000 / 30;
    const t = globalThis.setTimeout(() => (pos >= maxStep ? patchPb({ playing: false }) : setPos(pos + 1)), ms);
    return () => globalThis.clearTimeout(t);
  }, [pb.playing, pos, media?.url, maxStep, rollout.fps, patchPb]);

  const pending = Boolean(rollout.video && rollout.video.available !== false && !media?.url);
  const toggle = () => {
    if (pending) return;
    if (pb.playing) {
      video.current?.pause();
      patchPb({ playing: false });
      return;
    }
    if (pos === maxStep) seek(0);
    patchPb({ playing: true, err: false });
    playVideo();
  };
  const legend = useMemo(
    () =>
      rollout.actions ? [...new Set(rollout.actions.filter((a): a is number => a !== null))].sort((a, b) => a - b) : [],
    [rollout.actions],
  );
  const curAct = rollout.actions ? rollout.actions[pos] : null;

  return (
    <section
      className="run-chart-cell rollout-player"
      aria-label="Rollout playback"
      onKeyDown={(e) => {
        if ((e.target as HTMLElement).closest("button,input,select,textarea,video")) return;
        if (e.key === " " || e.key === "ArrowLeft" || e.key === "ArrowRight") {
          e.preventDefault();
          if (e.key === " ") toggle();
          else seek(pos + (e.key === "ArrowRight" ? 1 : -1));
        }
      }}
    >
      <div className="chart-cell-heading">
        <span className="cell-index">r.02</span>
        <h4 title={rollout.episode_id}>Per-step tracks · {rollout.episode_id}</h4>
        <span>click to seek · space plays</span>
      </div>
      <div className="rollout-video">
        {!rollout.video || rollout.video.available === false ? (
          <p className="rollout-video-empty">Video not uploaded · no video in demo or this sampled trajectory.</p>
        ) : media?.error ? (
          <TrackingState
            error={media.error}
            onRetry={() => {
              patchPb((prev) => ({ retry: prev.retry + 1 }));
              onRetry();
            }}
          />
        ) : media?.url ? (
          <video
            ref={video}
            className="tracking-media"
            src={media.url}
            controls
            aria-label="Rollout video"
            onPlay={() => patchPb({ playing: true })}
            onPause={() => patchPb({ playing: false })}
            onEnded={() => patchPb({ playing: false })}
            onLoadedMetadata={() => {
              seek(pos);
              if (pb.playing) playVideo();
            }}
            onTimeUpdate={() => {
              const s = secPerStep();
              if (video.current && s > 0)
                setPos(Math.max(0, Math.min(maxStep, Math.round(video.current.currentTime / s))));
            }}
          />
        ) : (
          <p className="run-panel-empty">Loading video…</p>
        )}
        {pb.err && <p className="episode-note">Video playback could not start. Use the video controls to retry.</p>}
      </div>
      <RolloutTracks rollout={rollout} position={pos} seek={seek} />
      <div className="rollout-controls">
        {U.btn(pb.playing ? "Ⅱ pause" : "▶ play", toggle, {
          dis: pending,
          aria: pb.playing ? "Pause rollout" : "Play rollout",
        })}
        <input
          type="range"
          aria-label="Rollout step"
          min={0}
          max={maxStep}
          value={pos}
          onChange={(e) => seek(Number(e.target.value))}
        />
      </div>
      <div className="chart-readout">
        <output data-testid="rollout-position">
          Step {pos} / {maxStep}
        </output>
        {rollout.actions && (
          <span>
            action{" "}
            <strong>
              {curAct == null ? "unknown" : (rollout.action_names?.[curAct] ?? `action ${curAct}`)} · {fmt(curAct)}
            </strong>
          </span>
        )}
        {Object.entries(rollout.tracks).map(([name, vals]) => (
          <span key={name}>
            {name} <strong>{fmt(vals[pos])}</strong>
          </span>
        ))}
      </div>
      {legend.length > 0 && (
        <div className="action-legend" aria-label="Action legend">
          {legend.map((a) => (
            <span key={a}>
              <i style={{ background: `var(${colorTok(a)})` }} />
              {rollout.action_names?.[a] ?? `action ${a}`}
            </span>
          ))}
        </div>
      )}
    </section>
  );
}

export function RunRollouts(p: RolloutLoaders & U.RunSubProps) {
  const { run, loadRollouts, loadRollout, loadBlob, revision, onRetry } = p;
  const [st, patch] = U.usePatch({ sel: "", kind: "" as "" | T.EpisodeKind, offset: 0 });

  const listRes = U.useQuery(
    (s) => loadRollouts(run.run_id, { ...(st.kind ? { kind: st.kind } : {}), limit: 50, offset: st.offset }, s),
    [run.run_id, st.kind, st.offset, loadRollouts],
    { rev: revision, keep: false },
  );
  const id = listRes.data?.rollouts.find((i) => i.id === st.sel)?.id ?? listRes.data?.rollouts[0]?.id;
  const detailRes = U.useQuery((s) => loadRollout(run.run_id, id!, s), [run.run_id, id, loadRollout], {
    enabled: Boolean(id),
    rev: revision,
    keep: false,
  });

  const listGate = U.trackingGate(listRes, "Loading rollouts", onRetry);
  if (listGate) return listGate;
  const { rollouts, total } = listRes.data!,
    detailGate = id ? U.trackingGate(detailRes, "Loading rollout", onRetry) : null;

  return (
    <div className="page-stack">
      <div className="tracking-toolbar">
        {U.sel(
          "Kind",
          st.kind,
          (v) => patch({ kind: v as "" | T.EpisodeKind, sel: "", offset: 0 }),
          [["", "All kinds"], "train", "eval"],
          {
            aria: "Rollout kind",
          },
        )}
        <span>{U.plural(total, "sampled trajectory", "sampled trajectories")}</span>
      </div>
      {!total ? (
        U.empty(
          st.kind ? `No ${st.kind} rollouts` : "No rollouts yet",
          st.kind
            ? "Switch the kind filter back to All kinds to inspect other sampled trajectories."
            : "Log sampled trajectories with run.rollout().",
        )
      ) : (
        <>
          <div className="run-section-header">
            <h3>r.0 · rollouts</h3>
            <span>
              Showing {rollouts.length ? st.offset + 1 : 0}–{st.offset + rollouts.length} of {total.toLocaleString()}
            </span>
          </div>
          <div className="rollout-layout">
            {U.chartCell(
              "r.01",
              "Sampled episodes",
              undefined,
              <>
                <div className="tracking-item-list rollout-item-list">
                  {rollouts.map((item) =>
                    U.rb(
                      <>
                        <span className="rollout-item-id" title={item.episode_id}>
                          {item.episode_id}
                        </span>
                        <small>
                          {item.kind} ·{" "}
                          {item.actor
                            ? /^actor\b/i.test(item.actor)
                              ? item.actor
                              : `actor ${item.actor}`
                            : "actor unknown"}{" "}
                          · v{item.policy_version ?? "?"}
                        </small>
                        <span>
                          return {fmt(item.ret)} · {item.length} steps
                        </span>
                      </>,
                      () => patch({ sel: item.id }),
                      undefined,
                      { key: item.id, pressed: id === item.id },
                    ),
                  )}
                </div>
                {U.pager(st.offset, 50, total, (offset) => patch({ offset }), {
                  cls: "tracking-toolbar rollout-pagination",
                })}
              </>,
              { cls: "rollout-sidebar", aria: "Sampled episodes", as: "section" },
            )}
            {detailGate ??
              (id && detailRes.data && (
                <RolloutPlayer
                  key={`${run.run_id}-${id}`}
                  runId={run.run_id}
                  rollout={detailRes.data}
                  loadBlob={loadBlob}
                  revision={revision}
                  onRetry={onRetry}
                />
              ))}
          </div>
        </>
      )}
    </div>
  );
}
