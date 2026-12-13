// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { CircleCheck, CircleDashed, CircleX, Loader2 } from "lucide-react";
import { useMemo } from "react";
import type { TimelineEvent, WorkloadStatus } from "../types";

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
  provisioning: "provision",
  capacity_allocated: "dispatch",
  native_workers_connecting: "workers",
  waiting_for_scheduler: "dispatch",
  waiting_for_dispatch: "dispatch",
  ready_for_dispatch: "dispatch",
  provider_failure: "capacity",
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
    .map((event) => ({ action: event.title, at: new Date(event.timestamp).getTime() }))
    .filter((entry) => Number.isFinite(entry.at))
    .sort((a, b) => a.at - b.at);
  const gaps = new Map<string, number>();
  for (let i = 1; i < stamps.length; i += 1) {
    const action = stamps[i - 1].action;
    if (![...gaps.keys()].some((seen) => seen.includes(action) || action.includes(seen))) {
      gaps.set(action, Math.round((stamps[i].at - stamps[i - 1].at) / 1000));
    }
  }
  return gaps;
}

function firstGap(durations: Map<string, number>, needle: string): number | undefined {
  const lower = needle.toLowerCase();
  let best: number | undefined;
  for (const [action, seconds] of durations) {
    if (action.toLowerCase().includes(lower) && (best === undefined || seconds < best)) best = seconds;
  }
  return best;
}

function fmt(seconds: number): string {
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  return minutes < 60 ? `${minutes}m ${seconds % 60}s` : `${Math.floor(minutes / 60)}h ${minutes % 60}m`;
}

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
  let latestEventAt: number | null = null;
  for (const event of timeline) {
    const ms = new Date(event.timestamp).getTime();
    if (Number.isFinite(ms) && (latestEventAt === null || ms > latestEventAt)) latestEventAt = ms;
  }
  const activeElapsed =
    !terminal && latestEventAt !== null ? Math.max(0, Math.round((Date.now() - latestEventAt) / 1000)) : undefined;

  return PIPELINE_STAGES.map((stage, index) => {
    const done = terminal ? index <= active : index < active;
    const current = !terminal && index === active;
    const hits = (STAGE_TRANSITIONS[stage.key] ?? [])
      .map((needle) => {
        if (stage.key === "settled") {
          for (const [action, seconds] of durations) {
            if (/^(workload )?(failed|succeeded|cancelled|settled)/i.test(action)) return seconds;
          }
        }
        return firstGap(durations, needle);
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

function stageToneStyle(stage: StageReading, isMeasured: boolean, heavy: boolean) {
  return {
    opacity: isMeasured ? (heavy ? 1 : 0.55) : 0.12,
    background: stage.failed ? "var(--red)" : heavy ? "var(--amber)" : "var(--accent)",
  };
}

function StageRail({ stages }: { stages: StageReading[] }) {
  return (
    <ol className="stage-pipeline" aria-label="Dispatch pipeline">
      {stages.map((stage) => {
        const heavy = (stage.duration ?? 0) > HEAVY_STAGE_SECONDS;
        return (
          <li
            key={stage.key}
            className={`stage-node${stage.done ? " stage-done" : ""}${stage.current ? " stage-active" : ""}${stage.failed ? " stage-failed" : ""}`}
            aria-current={stage.current ? "step" : undefined}
          >
            <span className="stage-icon">
              {stage.failed ? (
                <CircleX size={15} aria-hidden />
              ) : stage.done ? (
                <CircleCheck size={15} aria-hidden />
              ) : stage.current ? (
                <Loader2 size={15} className="spin" aria-hidden />
              ) : (
                <CircleDashed size={15} aria-hidden />
              )}
              <span className="stage-link" aria-hidden />
            </span>
            <span className="stage-label" title={stage.label}>
              {stage.label}
            </span>
            <span className={`stage-duration${heavy ? " stage-duration-heavy" : ""}`}>
              {stage.duration !== undefined && stage.duration > 0 && <span>+{fmt(stage.duration)}</span>}
            </span>
          </li>
        );
      })}
    </ol>
  );
}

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
  const heaviest = measured.reduce((worst, s) => ((s.duration ?? 0) > (worst.duration ?? 0) ? s : worst));
  return (
    <div className="stage-bar-wrap">
      <div className="stage-bar" aria-label="Stage durations to scale">
        {stages.map((stage) => {
          const isMeasured = (stage.done || stage.current) && stage.duration !== undefined;
          const heavy = (stage.duration ?? 0) > HEAVY_STAGE_SECONDS;
          const share = isMeasured ? Math.max(stage.duration ?? 0, total * 0.006) : 0;
          return (
            <span
              key={stage.key}
              title={`${stage.label} — ${isMeasured ? `${fmt(stage.duration ?? 0)} (${Math.round(((stage.duration ?? 0) / total) * 1000) / 10}%)` : stage.done ? "unmeasured" : "not reached"}`}
              style={{ flexGrow: share, ...stageToneStyle(stage, isMeasured, heavy) }}
            />
          );
        })}
      </div>
      <div className="stage-bar-legend">
        {stages.map((stage) => {
          const isReached = stage.done || stage.current;
          const heavy = (stage.duration ?? 0) > HEAVY_STAGE_SECONDS;
          return (
            <span key={stage.key}>
              <span
                className="stage-bar-swatch"
                aria-hidden
                style={stageToneStyle(stage, isReached && stage.duration !== undefined, heavy)}
              />
              <span
                className={`${isReached ? "stage-seg-reached" : "stage-seg-pending"}${heavy ? " stage-seg-heavy" : ""}`}
              >
                {stage.label}
              </span>
              <span className="stage-bar-duration">
                {!isReached
                  ? "pending"
                  : stage.duration === undefined
                    ? "—"
                    : stage.duration > 0
                      ? fmt(stage.duration)
                      : "<1s"}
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

function StageLedger({ stages, terminal, bad }: { stages: StageReading[]; terminal: boolean; bad: boolean }) {
  const activeIndex = stages.findIndex((s) => s.current);
  const now = terminal ? stages[stages.length - 1] : stages[Math.max(activeIndex, 0)];
  const notable = stages.filter((s) => (s.done || s.current) && (s.duration ?? 0) >= 60);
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
      <div className={`stage-now${bad ? " stage-now-failed" : terminal ? " stage-now-done" : ""}`}>
        <strong>{now.label}</strong>
        <span>
          stage {terminal ? stages.length : activeIndex + 1} of {stages.length}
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
          notable.map((stage) => (
            <div
              key={stage.key}
              className={`stage-notable${(stage.duration ?? 0) > HEAVY_STAGE_SECONDS ? " stage-notable-heavy" : ""}`}
            >
              <span aria-hidden />
              <span>Held at {stage.label}</span>
              <span>{fmt(stage.duration ?? 0)}</span>
            </div>
          ))
        )}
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
    return (
      <StageLedger
        stages={stages}
        terminal={STATE_TO_STAGE[status] === "settled"}
        bad={status === "failed" || status === "lost_agent"}
      />
    );
  }
  return <StageRail stages={stages} />;
}

export function pipelineCaption(status: string, phase?: string): string {
  if (STATE_TO_STAGE[status] === "settled") return `Terminal · ${PIPELINE_STAGES.length} stages recorded`;
  const { active, activeLabel } = pipelinePosition(status, phase);
  return `Stage ${active + 1} of ${PIPELINE_STAGES.length} · ${activeLabel}`;
}
