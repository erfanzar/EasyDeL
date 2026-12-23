// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useMemo } from "react";

import type { TimelineEvent } from "../types";
import * as U from "./ui";

/** In the order the plane records them: a job is admitted only once it has capacity to run on. */
export const PIPELINE_STAGES = [
  { key: "submit", label: "Submitted" },
  { key: "capacity", label: "Capacity" },
  { key: "provision", label: "Provisioning" },
  { key: "admitted", label: "Admitted" },
  { key: "dispatch", label: "Dispatched" },
  { key: "workers", label: "Workers ready" },
  { key: "running", label: "Running" },
  { key: "finished", label: "Finished" },
] as const;
type StageKey = (typeof PIPELINE_STAGES)[number]["key"];
export type PipelineVariant = "rail" | "bar";

const HEAVY_STAGE_SECONDS = 600;
const LAST = PIPELINE_STAGES.length - 1;
const stageIndex = (key: StageKey) => PIPELINE_STAGES.findIndex((s) => s.key === key);

const PHASE_TO_STAGE: Partial<Record<string, StageKey>> = {
  waiting_for_autoscaler: "capacity",
  requesting_capacity: "capacity",
  waiting_for_capacity: "capacity",
  provider_failure: "capacity",
  quota_blocked: "capacity",
  queue_admission_denied: "capacity",
  preempted: "capacity",
  provisioning: "provision",
  capacity_allocated: "provision",
  native_workers_connecting: "provision",
  ready_for_dispatch: "admitted",
  waiting_for_scheduler: "admitted",
  waiting_for_dispatch: "dispatch",
  dispatching: "dispatch",
};
const STATUS_TO_STAGE: Partial<Record<string, StageKey>> = {
  queued: "capacity",
  planning: "admitted",
  provisioning: "provision",
  running: "running",
  checkpointing: "running",
  preempting: "running",
  completed: "finished",
  succeeded: "finished",
  failed: "finished",
  cancelled: "finished",
};
/** The stage a job is in once the plane has recorded it entering this state. */
const RECORDED_STATE_TO_STAGE: Partial<Record<string, StageKey>> = {
  pending: "capacity",
  admitted: "admitted",
  leased: "dispatch",
  dispatching: "workers",
  running: "running",
  checkpointing: "running",
};
const ENDED_STATES = new Set(["succeeded", "failed", "cancelled"]);
const STOPPED_WHILE: Partial<Record<StageKey, string>> = {
  capacity: "while waiting for capacity",
  admitted: "while being admitted",
  dispatch: "before it was sent to its machines",
  workers: "while its workers were starting",
  running: "while running",
};

export interface PipelineSource {
  status: string;
  phase?: string;
  timeline: TimelineEvent[];
  startedAt?: string;
}

type StageState = "done" | "current" | "ahead" | "stopped" | "ended" | "skipped" | "unknown";
interface StageReading {
  key: StageKey;
  label: string;
  state: StageState;
  duration?: number;
}
const STATE_NOTES: Partial<Record<StageState, string>> = {
  stopped: "Stopped here",
  skipped: "Not reached",
  unknown: "Unknown",
};
const STATE_CLASS: Partial<Record<StageState, string>> = { done: "stage-done", current: "stage-active" };

const isHeavy = (s: StageReading) => (s.duration ?? 0) > HEAVY_STAGE_SECONDS;
const reached = (s: StageReading) => s.state === "done" || s.state === "current" || s.state === "stopped";
const stoppedEarly = (status: string) => status === "failed" || status === "cancelled";
const outcomeLabel = (status: string) => (status === "failed" ? "Failed" : "Cancelled");

/** Oldest first. The API lists newest first, so reversing keeps events that share a timestamp in order. */
export const chronological = (events: readonly TimelineEvent[]): TimelineEvent[] =>
  [...events].reverse().sort((a, b) => {
    const delta = Date.parse(a.timestamp) - Date.parse(b.timestamp);
    return Number.isFinite(delta) ? delta : 0;
  });

/** Replay the recorded state changes of the latest attempt. */
function readHistory(timeline: TimelineEvent[]) {
  const durations = new Map<StageKey, number>();
  let last: StageKey | undefined;
  let open: { stage: StageKey; since: number } | undefined;
  for (const event of chronological(timeline)) {
    const change = /^(\w+) -> (\w+)/.exec(event.detail);
    if (!change) continue;
    const [, from, to] = change;
    const at = Date.parse(event.timestamp);
    if (open && Number.isFinite(at)) {
      durations.set(open.stage, (durations.get(open.stage) ?? 0) + (at - open.since) / 1000);
      open.since = at;
    }
    const stage = RECORDED_STATE_TO_STAGE[to];
    if (stage) {
      if (to === "pending" && from !== "pending") durations.clear();
      last = stage;
      open = Number.isFinite(at) ? { stage, since: at } : undefined;
    } else if (ENDED_STATES.has(to)) {
      last = RECORDED_STATE_TO_STAGE[from] ?? last;
      open = undefined;
    }
  }
  return { last, durations, open };
}

const stoppedStage = (source: PipelineSource, last: StageKey | undefined): StageKey | undefined =>
  last ?? (source.startedAt ? "running" : undefined);

const fmt = (seconds: number) => {
  const s = Math.round(seconds);
  if (s < 1) return "<1s";
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  return m < 60 ? `${m}m ${s % 60}s` : `${Math.floor(m / 60)}h ${m % 60}m`;
};

export function pipelinePosition(status: string, phase?: string): { active: number; activeLabel: string } {
  const byStatus = STATUS_TO_STAGE[status];
  const byPhase = phase ? PHASE_TO_STAGE[phase] : undefined;
  const active = stageIndex(byStatus === "finished" ? byStatus : (byPhase ?? byStatus ?? "submit"));
  return { active, activeLabel: PIPELINE_STAGES[active].label };
}

/** A job being cancelled or preempted can be at any step, so its recorded one is better than the default. */
const activeIndex = ({ status, phase }: PipelineSource, last: StageKey | undefined) =>
  status === "preempting" && last ? stageIndex(last) : pipelinePosition(status, phase).active;

function readStages(source: PipelineSource): StageReading[] {
  const { status, startedAt, timeline } = source;
  const { last, durations, open } = readHistory(timeline);
  const active = activeIndex(source, last);

  if (stoppedEarly(status)) {
    const stop = stoppedStage(source, last);
    const stopIndex = stop ? stageIndex(stop) : undefined;
    return PIPELINE_STAGES.map(({ key, label }, index): StageReading => {
      if (index === LAST) return { key, label: outcomeLabel(status), state: "ended" };
      if (stopIndex === undefined) return { key, label, state: index === 0 ? "done" : "unknown" };
      if (index > stopIndex) return { key, label, state: "skipped" };
      return { key, label, state: index === stopIndex ? "stopped" : "done", duration: durations.get(key) };
    });
  }

  const finished = active === LAST;
  const elapsed = (key: StageKey) => {
    const since = open?.stage === key ? open.since : key === "running" && startedAt ? Date.parse(startedAt) : NaN;
    return Number.isFinite(since) ? (durations.get(key) ?? 0) + Math.max(0, (Date.now() - since) / 1000) : undefined;
  };
  return PIPELINE_STAGES.map(({ key, label }, index): StageReading => {
    if (finished || index < active) return { key, label, state: "done", duration: durations.get(key) };
    return index === active ? { key, label, state: "current", duration: elapsed(key) } : { key, label, state: "ahead" };
  });
}

const toneStyle = (s: StageReading, measured: boolean) => ({
  opacity: measured ? (isHeavy(s) ? 1 : 0.55) : 0.12,
  background: isHeavy(s) ? "var(--amber)" : "var(--accent)",
});

function legendText(s: StageReading): string {
  if (reached(s)) return s.duration === undefined ? "Not measured" : fmt(s.duration);
  return STATE_NOTES[s.state] ?? (s.state === "ended" ? "" : "Not started");
}

function StageBar({ stages }: { stages: StageReading[] }) {
  const measured = stages.filter((s) => reached(s) && s.duration !== undefined);
  const total = measured.reduce((sum, s) => sum + (s.duration ?? 0), 0);
  if (!total) {
    return (
      <div className="stage-bar-wrap">
        <p className="stage-bar-note stage-bar-note-only">No step times were recorded for this workload.</p>
      </div>
    );
  }
  const heaviest = measured.reduce((w, s) => ((s.duration ?? 0) > (w.duration ?? 0) ? s : w));
  const rest = total - (heaviest.duration ?? 0);
  return (
    <div className="stage-bar-wrap">
      <div className="stage-bar" role="img" aria-label="Time spent in each step">
        {stages.map((s) => {
          const known = reached(s) && s.duration !== undefined;
          return (
            <span
              key={s.key}
              title={`${s.label}: ${legendText(s)}`}
              style={{ flexGrow: known ? Math.max(s.duration ?? 0, total * 0.006) : 0, ...toneStyle(s, known) }}
            />
          );
        })}
      </div>
      <div className="stage-bar-legend">
        {stages.map((s) => (
          <span key={s.key}>
            <span
              className="stage-bar-swatch"
              aria-hidden
              style={toneStyle(s, reached(s) && s.duration !== undefined)}
            />
            <span
              className={U.cx(reached(s) ? "stage-seg-reached" : "stage-seg-pending", isHeavy(s) && "stage-seg-heavy")}
            >
              {s.label}
            </span>
            <span className="stage-bar-duration">{legendText(s)}</span>
          </span>
        ))}
      </div>
      <div className="stage-bar-note">
        {`${heaviest.label} took ${Math.round(((heaviest.duration ?? 0) / total) * 100)}% of the measured time.`}
        {measured.length > 1 && ` The other measured steps together took ${fmt(rest)}.`}
      </div>
    </div>
  );
}

function stageIcon(s: StageReading) {
  if (s.state === "current") return U.ico(Ic.Loader2, 15, "spin");
  if (s.state === "done") return U.ico(Ic.CircleCheck, 15);
  if (s.state === "ended") return U.ico(Ic.CircleX, 15);
  return U.ico(s.state === "stopped" ? Ic.CircleStop : Ic.CircleDashed, 15);
}

export function StagePipeline({
  status,
  phase,
  timeline,
  startedAt,
  variant = "rail",
}: PipelineSource & { variant?: PipelineVariant }) {
  const stages = useMemo(
    () => readStages({ status, phase, timeline, startedAt }),
    [status, phase, timeline, startedAt],
  );
  if (variant === "bar") return <StageBar stages={stages} />;
  return (
    <ol className="stage-pipeline" aria-label="Dispatch pipeline">
      {stages.map((s) => {
        const failed = status === "failed" && (s.state === "ended" || s.state === "stopped");
        const note = STATE_NOTES[s.state];
        return (
          <li
            key={s.key}
            className={U.cx("stage-node", STATE_CLASS[s.state], failed && "stage-failed")}
            aria-current={s.state === "current" ? "step" : undefined}
          >
            <span className="stage-icon">
              {stageIcon(s)}
              <span className="stage-link" aria-hidden />
            </span>
            <span className="stage-label" title={s.label}>
              {s.label}
            </span>
            {note && <span className="stage-note">{note}</span>}
            <span className={U.cx("stage-duration", isHeavy(s) && "stage-duration-heavy")}>
              {s.duration !== undefined && s.duration >= 1 && <span>+{fmt(s.duration)}</span>}
            </span>
          </li>
        );
      })}
    </ol>
  );
}

/** `timelineFailed` keeps a failed events request from reading as "nothing was recorded". */
export function pipelineCaption(source: PipelineSource, timelineFailed = false): string {
  const { status, timeline } = source;
  const { last } = readHistory(timeline);
  if (stoppedEarly(status)) {
    const stop = stoppedStage(source, last);
    const how = stop && STOPPED_WHILE[stop];
    if (how) return `${outcomeLabel(status)} ${how}`;
    return `${outcomeLabel(status)}. ${timelineFailed ? "Its events could not be loaded, so how far it got is unknown." : "How far it got was not recorded."}`;
  }
  const active = activeIndex(source, last);
  return active === LAST
    ? "Finished"
    : `Step ${active + 1} of ${PIPELINE_STAGES.length}: ${PIPELINE_STAGES[active].label}`;
}
