// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { eventLabel } from "../lib/status";
import type * as T from "../types";

/** One row of "Recent activity": a single event, one attempt's log uploads, or an entity flipping between two states. */
export interface ActivityGroup {
  kind: "event" | "uploads" | "flips";
  /** In the order given, so newest first. */
  events: T.AuditEvent[];
}

/** Fewer changes than this is an ordinary there-and-back, not flapping. */
const MIN_FLIPS = 3;
const WORKLOAD_WORDS: Record<string, string> = { pending: "queued", succeeded: "completed" };
const SEVERITY_ORDER: T.Severity[] = ["critical", "warning", "info", "success"];

function stateChange(event: T.AuditEvent): { from: string; to: string } | null {
  const match = /^(\S+) -> (\S+)$/.exec(event.detail);
  if (!match) return null;
  const word = (state: string) =>
    (event.category === "workload" ? WORKLOAD_WORDS[state] : undefined) ?? state.replaceAll("_", " ");
  return { from: word(match[1]), to: word(match[2]) };
}

/** The state change in the words the rest of the dashboard uses, or the event's own text. */
export function activityDetail(event: T.AuditEvent): string {
  const change = stateChange(event);
  return change ? `${change.from} → ${change.to}` : event.detail;
}

/** The same for both directions between two states of one entity. */
function flipKey(event: T.AuditEvent): string | null {
  const change = stateChange(event);
  if (!change || change.from === change.to) return null;
  return JSON.stringify([event.category, event.target, ...[change.from, change.to].sort()]);
}

/** The attempt a log file belongs to, without its rank or chunk suffix. */
export const logAttempt = (target: string) => /^(eyvan:\/\/logs\/.*-a\d+)(?:-[rc]\d+)+$/.exec(target)?.[1];

function sameUploadBurst(a: T.AuditEvent, b: T.AuditEvent): boolean {
  const attempt = logAttempt(a.target);
  return (
    attempt !== undefined &&
    attempt === logAttempt(b.target) &&
    a.action.startsWith("artifact.upload") &&
    b.action.startsWith("artifact.upload") &&
    // A failed upload keeps its own row.
    a.severity === b.severity &&
    a.actor === b.actor
  );
}

/**
 * Collapse repeats so one noisy entity cannot fill the list. An entity flipping between two states becomes one
 * group at its newest change, even with other events in between; log uploads collapse only when adjacent.
 */
export function groupActivity(events: T.AuditEvent[]): ActivityGroup[] {
  const byPair = new Map<string, T.AuditEvent[]>();
  for (const event of events) {
    const key = flipKey(event);
    if (!key) continue;
    const pair = byPair.get(key);
    if (pair) pair.push(event);
    else byPair.set(key, [event]);
  }
  const groups: ActivityGroup[] = [];
  for (const event of events) {
    const flips = byPair.get(flipKey(event) ?? "");
    if (flips && flips.length >= MIN_FLIPS && new Set(flips.map((e) => stateChange(e)?.to)).size === 2) {
      if (flips[0] === event) groups.push({ kind: "flips", events: flips });
      continue;
    }
    const previous = groups.at(-1);
    if (previous && previous.kind !== "flips" && sameUploadBurst(previous.events[0], event)) {
      previous.kind = "uploads";
      previous.events.push(event);
    } else groups.push({ kind: "event", events: [event] });
  }
  return groups;
}

/** The newest event for each file: reserving and finishing one upload is not two uploads. */
export const latestPerTarget = (events: T.AuditEvent[]): T.AuditEvent[] => {
  const seen = new Set<string>();
  return events.filter((e) => !seen.has(e.target) && seen.add(e.target));
};

export const groupSeverity = (events: T.AuditEvent[]): T.Severity =>
  SEVERITY_ORDER.find((severity) => events.some((e) => e.severity === severity)) ?? "info";

/** For example "Lease on cell west-1 went in and out of quarantine 4 times". */
export function flipTitle(events: T.AuditEvent[], cell?: string): string {
  const change = stateChange(events[0]);
  const subject = `${eventLabel(events[0].action.split(".")[0])}${cell ? ` on cell ${cell}` : ""}`;
  if (!change) return subject;
  const times = (n: number) => (n === 1 ? "once" : `${n.toLocaleString()} times`);
  if (change.from === "quarantined" || change.to === "quarantined") {
    const entered = events.filter((e) => stateChange(e)?.to === "quarantined").length;
    return `${subject} went in and out of quarantine ${times(entered)}`;
  }
  const [a, b] = [change.from, change.to].sort();
  return `${subject} switched between ${a} and ${b} ${times(events.length)}`;
}
