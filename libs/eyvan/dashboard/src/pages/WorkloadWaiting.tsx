// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useState } from "react";

import * as S from "../components/ui";
import { formatDurationSeconds } from "../lib/format";
import type { CandidateZone, CellRejection, WorkloadDetail, WorkloadExplanation } from "../types";

const REJECTIONS_SHOWN = 5;
const ADVICE_BY_CODE: Record<string, string> = {
  quota_exceeded: "Ask a project admin to raise the quota, or wait for other jobs in this project to finish.",
  budget_exceeded: "Ask a project admin to raise the budget.",
  unpriced_cell: "Ask a fleet admin to set a price on the pool, so the budget can be checked.",
};

/** Scheduler reasons can end with their own advice: "every zone refused; choose another zone or shape". */
function splitAdvice(reason: string | null): { cause: string | null; advice: string | null } {
  const match = reason && /^(.*?);\s*((?:choose|wait for|try|ask|raise|use)\b.*)$/i.exec(reason);
  return match ? { cause: match[1], advice: match[2] } : { cause: reason, advice: null };
}

function whatToDo(exp: WorkloadExplanation, advice: string | null): string {
  if (exp.placeable) return "Nothing. The scheduler can place this job on its next pass.";
  if (exp.provisioning_cell_ids.length) return "Nothing yet. The job starts when the new capacity is ready.";
  if (exp.code && ADVICE_BY_CODE[exp.code]) return ADVICE_BY_CODE[exp.code];
  return advice ?? "Choose another zone or shape, or wait for a cell to become free.";
}

function rejectionText({ message }: CellRejection): string {
  const workers = /^atomic worker count (\d+) does not match workload worker count (\d+)$/.exec(message);
  if (workers) return `Has ${S.plural(Number(workers[1]), "worker")}, and this job needs ${workers[2]}`;
  return message === "cell is disabled" ? "Not accepting new jobs" : message;
}

function zoneText(z: CandidateZone): string {
  const free = z.free_owned_cells + z.free_shared_cells;
  const parts = [
    free > 0 && S.plural(free, "free cell"),
    z.consecutive_failures > 0 && `refused ${S.plural(z.consecutive_failures, "time")} in a row`,
    z.cooling_cells > 0 && `${S.plural(z.cooling_cells, "cell")} paused after failures`,
  ].filter(Boolean);
  return parts.join(", ") || "Nothing free, no recent refusals";
}

/** The plane reports a command it keeps failing to deliver, such as a cancel the machine never answers. */
export function deliveryProblem(exp: WorkloadExplanation | null): string | null {
  const match = /its (?:workload\.)?(\w+) command has failed (\d+) time/.exec(exp?.message ?? "");
  return match && `The ${match[1]} command failed ${S.plural(Number(match[2]), "time")} and is being retried.`;
}

/** Only pending workloads are scheduled; for any other state the plane answers with a refusal to explain. */
const hasCapacity = ({ code, message }: WorkloadExplanation) =>
  code === "not_pending" || /^workload is (?!pending\b)/.test(message ?? "");

function explanationRows(exp: WorkloadExplanation, reason: string | null, advice: string | null): S.KvRow[] {
  if (hasCapacity(exp)) return [["Status", "It has capacity and is being sent to its machines"]];
  const repeated = exp.message === reason || exp.message?.startsWith("capacity is being provisioned");
  return [
    ["Can start now", exp.placeable ? "Yes" : "No"],
    Boolean(exp.message) && !repeated && ["Existing cells", exp.message, "sentence"],
    exp.provisioning_cell_ids.length > 0 && ["Cells being created", exp.provisioning_cell_ids.join(", "), true],
    ["What you can do", whatToDo(exp, advice), "sentence"],
  ];
}

const rejectionColumns = [
  S.col<CellRejection>("cell", "Cell", (c) => <span className="monospace">{c.cell_id}</span>),
  S.col<CellRejection>("why", "Why it can't run here", (c) => (
    <span className="sentence" title={c.message}>
      {rejectionText(c)}
    </span>
  )),
];
const zoneColumns = [
  S.col<CandidateZone>("zone", "Zone", (z) => z.zone ?? z.pool_id),
  S.col<CandidateZone>("capacity", "New capacity", (z) => <span className="sentence">{zoneText(z)}</span>),
  S.col<CandidateZone>("next", "Tried next", (z) => (z.preferred ? "Yes" : "No")),
];

export function WorkloadWaiting({
  workload: w,
  explanation: exp,
  error,
  onRetry,
  reasonShownAbove,
}: {
  workload: WorkloadDetail;
  explanation: WorkloadExplanation | null;
  error: string | null;
  onRetry: () => void;
  /** A policy or reclaim banner already states the scheduler's reason. */
  reasonShownAbove: boolean;
}) {
  const [showAll, setShowAll] = useState(false);
  const reason = exp?.scheduling_reason ?? w.queueReason ?? null;
  const { cause, advice } = splitAdvice(reason);
  const waited = (Date.now() - Date.parse(w.submittedAt)) / 1000;
  const zones = exp?.candidate_zones ?? [];
  const rejected = exp ? (showAll ? exp.cells : exp.cells.slice(0, REJECTIONS_SHOWN)) : [];
  return (
    <S.Panel
      className="workload-waiting"
      title="Why it's waiting"
      ariaLabel="Why it's waiting"
      subtitle={Number.isFinite(waited) ? `Waiting for ${formatDurationSeconds(Math.max(0, waited))}` : undefined}
    >
      <div className="workload-waiting-body">
        {cause && !reasonShownAbove && <p className="workload-waiting-cause sentence">{cause}</p>}
        {error
          ? S.errCard(error, "Couldn't check why it's waiting", { compact: true, retry: onRetry })
          : !exp && S.note("Asking the scheduler…")}
        {exp && (
          <>
            {S.kvList(explanationRows(exp, reason, advice), "runtime-list")}
            {rejected.length > 0 && S.table(rejected, rejectionColumns, (c) => c.cell_id)}
            {exp.cells.length > REJECTIONS_SHOWN &&
              S.btn(showAll ? "Show fewer cells" : `Show all ${exp.cells.length} cells`, () => setShowAll(!showAll), {
                expanded: showAll,
              })}
            {exp.considered_cell_count > exp.cells.length && exp.cells.length > 0 && (
              <p className="panel-note">
                The scheduler checked {S.plural(exp.considered_cell_count, "cell")} and reported{" "}
                {exp.cells.length.toLocaleString()} here.
              </p>
            )}
            {zones.length > 0 && S.table(zones, zoneColumns, (z) => z.pool_id)}
          </>
        )}
      </div>
    </S.Panel>
  );
}
