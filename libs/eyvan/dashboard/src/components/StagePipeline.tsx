// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useMemo } from "react";

import type { TimelineEvent, WorkloadStatus } from "../types";
import * as U from "./ui";

export const PIPELINE_STAGES = [
  { key: "submit", label: "Submitted" },
  { key: "admitted", label: "Admitted" },
  { key: "capacity", label: "Capacity" },
  { key: "provision", label: "Provisioning" },
  { key: "dispatch", label: "Dispatched" },
  { key: "workers", label: "Workers ready" },
  { key: "running", label: "Running" },
  { key: "settled", label: "Settled" },
] as const;
export type PipelineVariant = "rail" | "bar" | "ledger";

const HEAVY_STAGE_SECONDS = 600;
const PHASE_TO_STAGE: Record<string, string> = {
  waiting_for_autoscaler: "capacity",
  requesting_capacity: "capacity",
  waiting_for_capacity: "capacity",
  provider_failure: "capacity",
  provisioning: "provision",
  capacity_allocated: "dispatch",
  waiting_for_scheduler: "dispatch",
  waiting_for_dispatch: "dispatch",
  ready_for_dispatch: "dispatch",
  native_workers_connecting: "workers",
};
const STATE_TO_STAGE: Record<WorkloadStatus, string> & Record<string, string> = {
  pending: "admitted",
  queued: "admitted",
  planning: "admitted",
  provisioning: "provision",
  leased: "capacity",
  dispatching: "dispatch",
  running: "running",
  checkpointing: "running",
  preempting: "running",
  completed: "settled",
  succeeded: "settled",
  failed: "settled",
  cancelled: "settled",
};
const STAGE_TRANSITIONS: Record<string, string[]> = {
  submit: ["submitted"],
  admitted: ["admitted", "queue admission denied"],
  capacity: ["leased capacity", "workload.leased", "lease.activated"],
  provision: ["provisioning"],
  dispatch: ["dispatch reserved", "dispatched to its cells", "workload.dispatched", "dispatched"],
  workers: ["workers ready", "workers_ready"],
  running: ["workload.started", "running", "checkpoint_saved"],
  settled: ["failed", "succeeded", "cancelled", "settled"],
};

interface StageReading {
  key: string;
  label: string;
  done: boolean;
  current: boolean;
  failed: boolean;
  duration?: number;
}

function stageDurations(timeline: TimelineEvent[]): Map<string, number> {
  const stamps = timeline
    .map((e) => ({ action: e.title, at: new Date(e.timestamp).getTime() }))
    .filter((e) => Number.isFinite(e.at))
    .sort((a, b) => a.at - b.at);
  const gaps = new Map<string, number>();
  for (let i = 1; i < stamps.length; i++) {
    const a = stamps[i - 1].action;
    if (![...gaps.keys()].some((seen) => seen.includes(a) || a.includes(seen))) {
      gaps.set(a, Math.round((stamps[i].at - stamps[i - 1].at) / 1000));
    }
  }
  return gaps;
}

const fmt = (s: number) =>
  s < 60
    ? `${s}s`
    : Math.floor(s / 60) < 60
      ? `${Math.floor(s / 60)}m ${s % 60}s`
      : `${Math.floor(s / 3600)}h ${Math.floor(s / 60) % 60}m`;

export function pipelinePosition(status: string, phase?: string): { active: number; activeLabel: string } {
  if (STATE_TO_STAGE[status] === "settled") return { active: PIPELINE_STAGES.length - 1, activeLabel: "Settled" };
  const key = (phase && PHASE_TO_STAGE[phase]) || STATE_TO_STAGE[status] || "submit";
  const idx = Math.max(
    0,
    PIPELINE_STAGES.findIndex((s) => s.key === key),
  );
  return { active: idx, activeLabel: PIPELINE_STAGES[idx].label };
}

function readStages(status: string, phase: string | undefined, timeline: TimelineEvent[]): StageReading[] {
  const terminal = STATE_TO_STAGE[status] === "settled";
  const bad = status === "failed" || status === "lost_agent";
  const { active } = pipelinePosition(status, phase);
  const durations = stageDurations(timeline);
  const latest = timeline.reduce(
    (best, e) => {
      const ms = new Date(e.timestamp).getTime();
      return Number.isFinite(ms) && (best === null || ms > best) ? ms : best;
    },
    null as number | null,
  );
  const activeElapsed =
    !terminal && latest !== null ? Math.max(0, Math.round((Date.now() - latest) / 1000)) : undefined;
  return PIPELINE_STAGES.map((stage, index) => {
    const done = terminal ? index <= active : index < active;
    const current = !terminal && index === active;
    const hits = (STAGE_TRANSITIONS[stage.key] ?? [])
      .map((needle) => {
        if (stage.key === "settled") {
          for (const [a, sec] of durations)
            if (/^(workload )?(failed|succeeded|cancelled|settled)/i.test(a)) return sec;
        }
        let best: number | undefined;
        for (const [a, sec] of durations) {
          if (a.toLowerCase().includes(needle) && (best === undefined || sec < best)) best = sec;
        }
        return best;
      })
      .filter((v): v is number => v !== undefined);
    return {
      key: stage.key,
      label: stage.label,
      done,
      current,
      failed: bad && index === PIPELINE_STAGES.length - 1,
      duration: done && hits.length > 0 ? Math.min(...hits) : current ? activeElapsed : undefined,
    };
  });
}

const toneStyle = (s: StageReading, measured: boolean, heavy: boolean) => ({
  opacity: measured ? (heavy ? 1 : 0.55) : 0.12,
  background: s.failed ? "var(--red)" : heavy ? "var(--amber)" : "var(--accent)",
});

function StageBar({ stages }: { stages: StageReading[] }) {
  const measured = stages.filter((s) => (s.done || s.current) && s.duration !== undefined);
  const total = measured.reduce((sum, s) => sum + (s.duration ?? 0), 0);
  if (!total) {
    return (
      <div className="stage-bar-wrap">
        <p className="stage-bar-note" style={{ marginTop: 0, paddingTop: 0, borderTop: 0 }}>
          The timeline for this run carries no stage durations, so there is nothing to draw to scale yet.
        </p>
      </div>
    );
  }
  const heaviest = measured.reduce((w, s) => ((s.duration ?? 0) > (w.duration ?? 0) ? s : w));
  return (
    <div className="stage-bar-wrap">
      <div className="stage-bar" aria-label="Stage durations to scale">
        {stages.map((s) => {
          const isM = (s.done || s.current) && s.duration !== undefined;
          const heavy = (s.duration ?? 0) > HEAVY_STAGE_SECONDS;
          return (
            <span
              key={s.key}
              title={`${s.label} — ${isM ? `${fmt(s.duration ?? 0)} (${Math.round(((s.duration ?? 0) / total) * 1000) / 10}%)` : s.done ? "unmeasured" : "not reached"}`}
              style={{ flexGrow: isM ? Math.max(s.duration ?? 0, total * 0.006) : 0, ...toneStyle(s, isM, heavy) }}
            />
          );
        })}
      </div>
      <div className="stage-bar-legend">
        {stages.map((s) => {
          const reached = s.done || s.current,
            heavy = (s.duration ?? 0) > HEAVY_STAGE_SECONDS;
          return (
            <span key={s.key}>
              <span
                className="stage-bar-swatch"
                aria-hidden
                style={toneStyle(s, reached && s.duration !== undefined, heavy)}
              />
              <span className={U.cx(reached ? "stage-seg-reached" : "stage-seg-pending", heavy && "stage-seg-heavy")}>
                {s.label}
              </span>
              <span className="stage-bar-duration">
                {!reached ? "pending" : s.duration === undefined ? "—" : s.duration > 0 ? fmt(s.duration) : "<1s"}
              </span>
            </span>
          );
        })}
      </div>
      <div className="stage-bar-note">
        {`${heaviest.label} held ${Math.round(((heaviest.duration ?? 0) / total) * 100)}% of the elapsed time. Every other measured stage together took ${fmt(total - (heaviest.duration ?? 0))}.`}
      </div>
    </div>
  );
}

export function StagePipeline({
  status,
  phase,
  timeline,
  variant = "rail",
}: {
  status: string;
  phase?: string;
  timeline: TimelineEvent[];
  variant?: PipelineVariant;
}) {
  const stages = useMemo(() => readStages(status, phase, timeline), [status, phase, timeline]);
  if (variant === "bar") return <StageBar stages={stages} />;
  if (variant === "ledger") {
    const terminal = STATE_TO_STAGE[status] === "settled",
      bad = status === "failed" || status === "lost_agent",
      activeIdx = stages.findIndex((s) => s.current),
      now = terminal ? stages.at(-1)! : stages[Math.max(activeIdx, 0)],
      notable = stages.filter((s) => (s.done || s.current) && (s.duration ?? 0) >= 60);
    return (
      <div className="stage-ledger">
        <div className="stage-ticks" aria-hidden>
          {stages.map((s) => (
            <span
              key={s.key}
              title={s.label}
              className={
                s.failed ? "stage-tick-failed" : s.done ? "stage-tick-done" : s.current ? "stage-tick-active" : ""
              }
            />
          ))}
        </div>
        <div className={U.cx("stage-now", bad ? "stage-now-failed" : terminal && "stage-now-done")}>
          <strong>{now.label}</strong>
          <span>
            stage {terminal ? stages.length : activeIdx + 1} of {stages.length}
            {now.duration !== undefined ? ` · for ${fmt(now.duration)}` : ""}
          </span>
        </div>
        <div className="stage-notables">
          {notable.length === 0 ? (
            <div className="stage-notable">
              <span aria-hidden />
              <span>No stage held this run longer than a minute</span>
              <span>—</span>
            </div>
          ) : (
            notable.map((s) => (
              <div
                key={s.key}
                className={U.cx("stage-notable", (s.duration ?? 0) > HEAVY_STAGE_SECONDS && "stage-notable-heavy")}
              >
                <span aria-hidden />
                <span>Held at {s.label}</span>
                <span>{fmt(s.duration ?? 0)}</span>
              </div>
            ))
          )}
        </div>
      </div>
    );
  }
  return (
    <ol className="stage-pipeline" aria-label="Dispatch pipeline">
      {stages.map((s) => (
        <li
          key={s.key}
          className={U.cx(
            "stage-node",
            s.done && "stage-done",
            s.current && "stage-active",
            s.failed && "stage-failed",
          )}
          aria-current={s.current ? "step" : undefined}
        >
          <span className="stage-icon">
            {U.ico(
              s.failed ? Ic.CircleX : s.done ? Ic.CircleCheck : s.current ? Ic.Loader2 : Ic.CircleDashed,
              15,
              s.current && !s.failed && !s.done ? "spin" : undefined,
            )}
            <span className="stage-link" aria-hidden />
          </span>
          <span className="stage-label" title={s.label}>
            {s.label}
          </span>
          <span className={U.cx("stage-duration", (s.duration ?? 0) > HEAVY_STAGE_SECONDS && "stage-duration-heavy")}>
            {s.duration !== undefined && s.duration > 0 && <span>+{fmt(s.duration)}</span>}
          </span>
        </li>
      ))}
    </ol>
  );
}

export function pipelineCaption(status: string, phase?: string): string {
  if (STATE_TO_STAGE[status] === "settled") return `Terminal · ${PIPELINE_STAGES.length} stages recorded`;
  const { active, activeLabel } = pipelinePosition(status, phase);
  return `Stage ${active + 1} of ${PIPELINE_STAGES.length} · ${activeLabel}`;
}
