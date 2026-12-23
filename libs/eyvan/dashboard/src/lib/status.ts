// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type * as T from "../types";
import { titleCase } from "./format";

/** The words and tones every page uses for cells and audit events, so one state never reads two ways. */

type CellState = Pick<T.Cell, "status" | "state" | "unavailableReason" | "unavailableDetail">;

const CELL_LABELS: Record<T.Cell["status"], string> = {
  healthy: "Ready",
  starting: "Starting",
  unavailable: "Unavailable",
  draining: "Draining",
  deleting: "Deleting",
  unknown: "Unknown state",
};

/** Reasons that only repeat a routine teardown: the plane copies the provider's phase into the reason field. */
const ROUTINE_REASONS = new Set(["draining", "deleting"]);

/** `CapacityProviderFailureCode` and the definitive-loss phases, in words. */
const FAILURE_TEXT: Record<string, string> = {
  provider_error: "The provider reported an error.",
  provider_unavailable: "The provider is not answering.",
  queue_admission_denied: "The provider refused this request.",
  configuration: "The provider rejected this pool's configuration.",
  stockout: "The provider has no capacity for this request.",
  quota_exceeded: "This request is over the provider quota.",
  halted_quota: "This request is over the provider quota.",
  halted_budget: "Stopped because the budget was reached.",
  preempted: "The provider took this machine back.",
  absent: "The machine no longer exists at the provider.",
  released: "The provider released this machine.",
  needs_recreate: "Google Cloud stopped this request. The cell must be recreated.",
};

/** A cell being torn down is only "failed" when the plane recorded why it broke; an idle drain is routine. */
export const cellFailed = (c: CellState): boolean =>
  c.status === "unavailable" ||
  ((c.status === "draining" || c.status === "deleting") &&
    Boolean(c.unavailableReason) &&
    !ROUTINE_REASONS.has(c.unavailableReason!.toLowerCase()));

export function cellStateLabel(c: CellState): string {
  if (c.status === "unknown") return c.state ? `Unknown state (${c.state})` : CELL_LABELS.unknown;
  if (c.status !== "unavailable" && cellFailed(c)) return `Failed, ${CELL_LABELS[c.status].toLowerCase()}`;
  return CELL_LABELS[c.status];
}

export const cellTone = (c: CellState): T.Cell["status"] => (cellFailed(c) ? "unavailable" : c.status);

/** One plain sentence for a failed cell. The provider's own text stays available as the raw detail. */
export function cellFailureSummary(c: CellState): string | undefined {
  if (!cellFailed(c)) return undefined;
  const raw = [c.unavailableReason, c.unavailableDetail].filter(Boolean).join(": ");
  if (/does not have permission|PERMISSION_DENIED/i.test(raw)) {
    const account = /\[([^\]\s]+@[^\]\s]+)\]/.exec(raw)?.[1] ?? "The provider account";
    const project = /projects? (?:instance )?\[([^\]\s]+)\]/i.exec(raw)?.[1] ?? "this project";
    return `${account} cannot access ${project}. Grant access or use another account.`;
  }
  if (!c.unavailableReason) return "No reason was reported.";
  return FAILURE_TEXT[c.unavailableReason.toLowerCase()] ?? `${titleCase(c.unavailableReason)}.`;
}

const has = (words: string) => new RegExp(`(^|[._])(${words})([._]|$)`);
const CRITICAL = has("failed|failure|lost|orphaned|banned");
const WARNING = has("quarantined|preempted|preemption|reclaimed|denied|refused|unavailable|degraded|crossed|backoff");
const SUCCESS = has("succeeded|recovered|completed|cleared");

export const eventSeverity = (action: string): T.Severity =>
  CRITICAL.test(action) ? "critical" : WARNING.test(action) ? "warning" : SUCCESS.test(action) ? "success" : "info";

/** `lease.quarantined` reads as "Lease quarantined"; keep the raw name in a detail or tooltip. */
export function eventLabel(action: string): string {
  const words = action.replace(/[._]/g, " ").trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** Labels Eyvan adds to a workload, as opposed to the ones its owner set. */
export const isSystemLabel = (key: string): boolean => /^eyvan[._/]/.test(key);

/** Events the plane wrote about itself, as opposed to something a person did. */
export const isSystemActor = (actor: string): boolean =>
  /\b(controller|scheduler)\b/i.test(actor) || /^(system|reclaim):/.test(actor);
