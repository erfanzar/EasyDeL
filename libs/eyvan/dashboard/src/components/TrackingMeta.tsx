// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Lock, Share2 } from "lucide-react";
import type { ReactNode } from "react";

import type * as T from "../types";

/** One label/value pair in a tracking page's meta row: quiet label beside its value. */
export function MetaItem({ label, children, mono }: { label: string; children: ReactNode; mono?: boolean }) {
  return (
    <span className="tracking-meta-item">
      <span className="tracking-meta-label">{label}</span>
      <span className={mono ? "tracking-meta-value monospace" : "tracking-meta-value"}>{children}</span>
    </span>
  );
}

const NOT_REPORTING_TIP = "No final status and nothing logged for over 5 minutes. The process may have died.";

/** Display word for a run status. The wire value `unknown` reads as "Not reporting". */
export const runStatusLabel = (status: string) =>
  !status || status === "unknown" ? "Not reporting" : status[0].toUpperCase() + status.slice(1).replace(/_/g, " ");

/** Filter groups for run statuses: [id, label, statuses covered]. Rows still show the exact status. */
export const RUN_STATUS_GROUPS: ReadonlyArray<readonly [string, string, readonly string[]]> = [
  ["running", "Running", ["running"]],
  ["finished", "Finished", ["finished"]],
  ["failed", "Failed", ["failed", "crashed"]],
  ["stopped", "Stopped", ["cancelled", "killed", "aborted"]],
  ["unknown", "Not reporting", ["unknown"]],
];
/** Filter group for a status. A status this dashboard does not know keeps its own group. */
export const runStatusGroup = (status: string) =>
  RUN_STATUS_GROUPS.find(([, , statuses]) => statuses.includes(status || "unknown"))?.[0] ?? status;

type DotTone = "live" | "bad" | "warn" | "idle";
const dotTone = (status: string): DotTone =>
  status === "running"
    ? "live"
    : status === "failed" || status === "crashed"
      ? "bad"
      : !status || status === "unknown"
        ? "warn"
        : "idle";

/** Run status as a coloured dot plus a plain word. Colour only marks running and problem states. */
export function RunStatus({ status }: { status: string }) {
  return (
    <span className="run-status" title={dotTone(status) === "warn" ? NOT_REPORTING_TIP : undefined}>
      <span className={`run-status-dot run-dot-${dotTone(status)}`} aria-hidden="true" />
      {runStatusLabel(status)}
    </span>
  );
}

/** Dot alone, shown only for running (pulsing) and failed runs; renders nothing otherwise. */
export function RunAlertDot({ status }: { status: string }) {
  const tone = dotTone(status);
  if (tone !== "live" && tone !== "bad") return null;
  const label = runStatusLabel(status);
  return <span className={`run-status-dot run-dot-${tone}`} role="img" aria-label={label} title={label} />;
}

/** Visibility marker after a name: lock for private, share icon for shared, nothing for team. */
export function VisIcon({ visibility, sharedWith }: { visibility?: T.RunVisibility; sharedWith?: string[] }) {
  if (visibility === "private")
    return (
      <span className="run-vis-icon" role="img" aria-label="Private" title="Private: only the owner and project admins">
        <Lock size={12} aria-hidden="true" />
      </span>
    );
  if (visibility === "shared") {
    const who = sharedWith?.length ? `Shared with ${sharedWith.join(", ")}` : "Shared with selected people";
    return (
      <span className="run-vis-icon" role="img" aria-label={who} title={who}>
        <Share2 size={12} aria-hidden="true" />
      </span>
    );
  }
  return null;
}
