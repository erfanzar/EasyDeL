// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import "../styles/workloads-list.css";
import * as Ic from "lucide-react";
import { Fragment, useMemo } from "react";

import { ReclaimBadge } from "../components/ReclaimBanner";
import * as S from "../components/ui";
import { getCrossRegionTransferBanReason } from "../lib/crossRegionPolicy";
import { formatDateTime, formatDurationSeconds, formatHardware, formatRelativeTime, titleCase } from "../lib/format";
import { routeHash } from "../routing";
import type { WorkloadStatus, WorkloadSummary } from "../types";

const STATUS_ORDER: WorkloadStatus[] = [
  "running",
  "queued",
  "planning",
  "provisioning",
  "checkpointing",
  "preempting",
  "failed",
  "completed",
  "cancelled",
];
const STATUS_RANK = new Map(STATUS_ORDER.map((s, i) => [s, i]));
const TERMINAL = new Set<WorkloadStatus>(["completed", "failed", "cancelled"]);
const PRIORITY_OPTS: Array<[string, string]> = [
  ["all", "All priorities"],
  ["production", "Production"],
  ["interactive", "Interactive"],
  ["batch", "Batch"],
];
const parseTs = (s: string) => (Number.isFinite(Date.parse(s)) ? Date.parse(s) : 0);
/** The default order: active workloads first in either direction, then by submission time. */
const ACTIVE_FIRST = "active";
const COMPARATORS: Record<string, (a: WorkloadSummary, b: WorkloadSummary) => number> = {
  name: (a, b) => a.name.localeCompare(b.name),
  status: (a, b) => (STATUS_RANK.get(a.status) ?? 99) - (STATUS_RANK.get(b.status) ?? 99),
  submitted: (a, b) => parseTs(a.submittedAt) - parseTs(b.submittedAt),
};

/** Reasons longer than this are cut to one line until opened. */
const SHORT_REASON = 60;

function renderReason(text: string) {
  if (text.length <= SHORT_REASON) return <small className="workload-reason">{text}</small>;
  return (
    <details className="workload-reason" onClick={(event) => event.stopPropagation()}>
      <summary>{text}</summary>
    </details>
  );
}

/**
 * Say only what the plane's timestamps support. A retry keeps the first submission time, so it has not been waiting
 * since then; a running workload's time restarts on some updates, so it is a minimum; a finished one has no start.
 */
function renderDuration(w: WorkloadSummary) {
  const between = (from: string, to: number) => formatDurationSeconds((to - Date.parse(from)) / 1000);
  if (w.status === "queued" || w.status === "planning" || w.status === "provisioning")
    return (w.attempt ?? 1) > 1
      ? `Attempt ${w.attempt}, ${between(w.submittedAt, Date.now())} since submission`
      : `Waiting ${between(w.submittedAt, Date.now())}`;
  if (TERMINAL.has(w.status))
    return w.updatedAt ? (
      <span title="From submission to finish, including any wait">
        {between(w.submittedAt, Date.parse(w.updatedAt))} in total
      </span>
    ) : (
      S.DASH
    );
  return w.startedAt ? `Running at least ${between(w.startedAt, Date.now())}` : S.DASH;
}

function renderState(w: WorkloadSummary) {
  const ban = getCrossRegionTransferBanReason(w);
  const terminal = TERMINAL.has(w.status);
  const note = !ban && ((w.status === "failed" && w.failureReason) || (!terminal && w.queueReason) || null);
  return (
    <>
      {S.badge(w.status, w.status)}
      {ban && (
        <div className="cell-policy-ban">
          <span className="policy-ban-badge" title={ban} data-testid="cross-region-ban-badge">
            {S.ico(Ic.ShieldAlert, 11)}
            <span>Cross-region banned</span>
          </span>
        </div>
      )}
      {w.reclaimDeadlineAt && !terminal && (
        <div className="cell-reclaim">
          <ReclaimBadge
            deadlineAt={w.reclaimDeadlineAt}
            requestedBy={w.reclaimRequestedBy}
            policy={w.reclaimPolicy}
            role={w.status === "queued" || w.status === "planning" ? "waiting" : "victim"}
          />
        </div>
      )}
      {note && renderReason(note)}
    </>
  );
}

export function WorkloadsPage({
  workloads,
  onOpenWorkload,
  onSubmit,
  canSubmit,
}: {
  workloads: WorkloadSummary[];
  onOpenWorkload: (id: string) => void;
  onSubmit: () => void;
  canSubmit: boolean;
}) {
  const [f, patch] = S.useForm({ search: "", status: "all", priority: "all" });
  const sort = S.useTableSort<string>(ACTIVE_FIRST, "desc");

  const { counts, hasCell, chips } = useMemo(() => {
    const counts: Partial<Record<WorkloadStatus, number>> = {};
    let hasCell = false;
    for (const w of workloads) {
      counts[w.status] = (counts[w.status] ?? 0) + 1;
      if (w.cell) hasCell = true;
    }
    return {
      counts,
      hasCell,
      chips: STATUS_ORDER.filter((v) => (counts[v] ?? 0) > 0 || f.status === v),
    };
  }, [f.status, workloads]);

  const filtered = useMemo(() => {
    const q = f.search.trim().toLowerCase();
    const dir = sort.dir === "asc" ? 1 : -1;
    const cmp = COMPARATORS[sort.key] ?? COMPARATORS.submitted;
    return workloads
      .filter(
        (w) =>
          (f.status === "all" || w.status === f.status) &&
          (f.priority === "all" || w.priority === f.priority) &&
          (!q ||
            [w.name, w.id, w.user, w.project, w.cell, w.resources.accelerator, w.queueReason, w.failureReason].some(
              (x) => (x ?? "").toLowerCase().includes(q),
            )),
      )
      .sort(
        (a, b) =>
          (sort.key === ACTIVE_FIRST ? Number(TERMINAL.has(a.status)) - Number(TERMINAL.has(b.status)) : 0) ||
          cmp(a, b) * dir,
      );
  }, [f.priority, f.search, f.status, sort.dir, sort.key, workloads]);

  const columns = useMemo<S.DataColumn<WorkloadSummary>[]>(
    () => [
      S.col(
        "name",
        "Workload",
        (w) => (
          <>
            <a
              className="workload-name-link"
              href={routeHash({ section: "workloads", workloadId: w.id })}
              aria-label={`Open ${w.name} (${w.id})`}
              onClick={(event) => {
                // The row opens the workload too; keep one gesture one navigation.
                event.stopPropagation();
                // Modified clicks (new tab/window) keep the browser's default.
                if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
                event.preventDefault();
                if (!globalThis.getSelection()?.toString()) onOpenWorkload(w.id);
              }}
            >
              {w.name.split(/(?<=[_./-])/).map((part, i) => (
                <Fragment key={i}>
                  {i > 0 && <wbr />}
                  {part}
                </Fragment>
              ))}
            </a>
            <div className="workload-meta">
              <S.CopyBtn
                cls="workload-id"
                aria={`Copy workload ID ${w.id}`}
                title={`Copy ${w.id}`}
                label={w.id.length > 18 ? `${w.id.slice(0, 9)}…${w.id.slice(-5)}` : w.id}
                text={w.id}
              />
            </div>
          </>
        ),
        "A:wl-name",
        true,
      ),
      { ...S.col("status", "Status", renderState, "A:wl-status", true), headerClassName: "wl-status" },
      S.col("duration", "Waited or ran", renderDuration, "H:wl-duration"),
      S.col(
        "hardware",
        "Hardware",
        ({ resources: r }) => {
          const { label, chips } = formatHardware(r);
          return S.resCell(label, r.accelerator && chips ? S.plural(chips, "chip") : undefined);
        },
        "H:wl-hardware",
      ),
      ...(hasCell
        ? [
            S.col<WorkloadSummary>(
              "cell",
              "Cell",
              (w) =>
                w.cell ? (
                  <span title={w.cell}>{w.cell}</span>
                ) : TERMINAL.has(w.status) ? (
                  S.DASH
                ) : (
                  <span className="muted">Unassigned</span>
                ),
              "workload-cell",
            ),
          ]
        : []),
      S.col("owner", "Owner", (w) => S.resCell(w.user, w.project), "H:workload-owner"),
      S.col(
        "submitted",
        "Submitted",
        (w) => (
          <time dateTime={w.submittedAt} title={formatDateTime(w.submittedAt)}>
            {formatRelativeTime(w.submittedAt)}
          </time>
        ),
        "wl-submitted",
        true,
      ),
    ],
    [hasCell, onOpenWorkload],
  );

  const reordered = sort.key !== ACTIVE_FIRST || sort.dir !== "desc";
  const clear = () => {
    patch({ search: "", status: "all", priority: "all" });
    if (reordered) sort.toggle(ACTIVE_FIRST);
  };

  const chipItems: Array<[string, string, number]> = [
    ["all", "All", workloads.length],
    ...chips.map((v): [string, string, number] => [v, titleCase(v), counts[v] ?? 0]),
  ];

  return (
    <div className="page-stack workloads-page">
      <div className="index-heading">
        <h1>Workloads</h1>
        {canSubmit && S.uiBtn(Ic.Plus, "Submit workload", onSubmit, "primary")}
      </div>
      {workloads.length > 0 && (
        <section className="status-chips" aria-label="Filter by state">
          {chipItems.map(([v, label, n]) => (
            <button
              key={v}
              className={S.cx("status-chip", f.status === v && "status-chip-active")}
              type="button"
              aria-pressed={f.status === v}
              onClick={() => patch({ status: v })}
            >
              {v !== "all" && <span className={`status-chip-dot status-${v}`} aria-hidden="true" />}
              {label} <span className="status-chip-count">{n}</span>
            </button>
          ))}
        </section>
      )}

      <S.Panel className="data-panel workload-results">
        {workloads.length > 0 && (
          <S.FilterBar>
            <div className="filter-group">
              {S.searchBox(f.search, (search) => patch({ search }), "Search workloads", "Search workloads…")}
              {S.srSel("Filter by priority", f.priority, (priority) => patch({ priority }), PRIORITY_OPTS)}
              <S.CompactSort
                label="Sort workloads by"
                columns={[{ label: "Active first", sortKey: ACTIVE_FIRST }, ...columns]}
                sort={sort}
              />
              {(f.search || f.status !== "all" || f.priority !== "all" || reordered) &&
                S.uiBtn(Ic.FilterX, "Clear", clear, "ghost-sm", { title: "Clear filters and sorting" })}
            </div>
            <span className="table-count" role="status">
              {filtered.length === workloads.length
                ? S.plural(workloads.length, "workload")
                : `${filtered.length} of ${workloads.length} workloads`}
            </span>
          </S.FilterBar>
        )}

        {S.tbl(filtered, columns, (w) => w.id, {
          sort,
          cls: "workloads-table",
          rowCls: () => "row-clickable",
          onClick: (w) => {
            if (!globalThis.getSelection()?.toString()) onOpenWorkload(w.id);
          },
          empty: workloads.length
            ? ["No workloads match these filters", "Change the search or clear the current filters."]
            : [
                "No workloads yet",
                canSubmit
                  ? "Choose Submit workload to submit a job to this project."
                  : "Workloads will appear here when someone submits a job to this project.",
                Ic.ClipboardList,
              ],
        })}
      </S.Panel>
    </div>
  );
}
