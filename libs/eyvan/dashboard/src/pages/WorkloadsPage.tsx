// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { Fragment, useMemo } from "react";

import { ReclaimBadge } from "../components/ReclaimBanner";
import * as S from "../components/ui";
import { getCrossRegionTransferBanReason } from "../lib/crossRegionPolicy";
import { formatDateTime, formatMoney, formatRelativeTime, percent, titleCase } from "../lib/format";
import { routeHash } from "../routing";
import type { WorkloadStatus, WorkloadSummary } from "../types";

const PRIORITY_RANK: Record<string, number> = { production: 0, interactive: 1, batch: 2 };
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
const COMPARATORS: Record<string, (a: WorkloadSummary, b: WorkloadSummary) => number> = {
  name: (a, b) => a.name.localeCompare(b.name),
  status: (a, b) => (STATUS_RANK.get(a.status) ?? 99) - (STATUS_RANK.get(b.status) ?? 99),
  priority: (a, b) => (PRIORITY_RANK[a.priority] ?? 9) - (PRIORITY_RANK[b.priority] ?? 9),
  progress: (a, b) => (a.progress ?? -1) - (b.progress ?? -1),
  submitted: (a, b) => parseTs(a.submittedAt) - parseTs(b.submittedAt),
};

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
      {note &&
        (note.length > 100 ? (
          <details className="workload-reason" onClick={(event) => event.stopPropagation()}>
            <summary>{w.status === "failed" ? "Failure details" : "Queue details"}</summary>
            {note}
          </details>
        ) : (
          <small className="workload-reason">{note}</small>
        ))}
    </>
  );
}

function renderBudget(w: WorkloadSummary) {
  if (w.budgetSpent === undefined || w.budgetLimit === undefined) return <span className="muted">Not tracked</span>;
  const pct = percent(w.budgetSpent, w.budgetLimit);
  return (
    <span className="budget-cell">
      <span className="budget-figure">
        <strong>{formatMoney(w.budgetSpent)}</strong>
        <small>of {formatMoney(w.budgetLimit)}</small>
      </span>
      {S.progress(pct, `${w.name} budget utilization`, pct > 90 ? "red" : "accent")}
    </span>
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
  const sort = S.useTableSort<string>("submitted", "desc");

  const { counts, hasAnyBudget, hasProgress, hasCell, chips } = useMemo(() => {
    const counts: Partial<Record<WorkloadStatus, number>> = {};
    let hasAnyBudget = false,
      hasProgress = false,
      hasCell = false;
    for (const w of workloads) {
      counts[w.status] = (counts[w.status] ?? 0) + 1;
      if (w.progress !== undefined) hasProgress = true;
      if (w.cell) hasCell = true;
      if (w.budgetSpent !== undefined && w.budgetLimit !== undefined) hasAnyBudget = true;
    }
    return {
      counts,
      hasAnyBudget,
      hasProgress,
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
      .sort((a, b) => cmp(a, b) * dir);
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
        "A:",
        true,
      ),
      S.col("status", "Status", renderState, "A:", true),
      S.col("owner", "Owner", (w) => S.resCell(w.user, w.project), "workload-owner"),
      S.col("shape", "Accelerator", ({ resources: r }) =>
        r.accelerator
          ? S.resCell(
              r.replicas > 1 ? `${r.replicas} x ${r.accelerator}` : r.accelerator,
              r.acceleratorCount ? S.plural(r.acceleratorCount, "chip") : undefined,
            )
          : S.resCell(`${r.cpu} CPU`, r.memoryGb > 0 ? `${r.memoryGb} GB memory` : undefined),
      ),
      ...(hasCell
        ? [
            S.col<WorkloadSummary>(
              "cell",
              "Cell",
              (w) => (w.cell ? <span title={w.cell}>{w.cell}</span> : <span className="muted">Unassigned</span>),
              "workload-cell",
            ),
          ]
        : []),
      ...(hasProgress
        ? [
            S.col<WorkloadSummary>(
              "progress",
              "Progress",
              (w) =>
                w.progress === undefined ? (
                  S.DASH
                ) : (
                  <span className="table-progress">
                    {S.progress(w.progress, `${w.name} progress`, w.status === "completed" ? "green" : "accent")}
                    <small>{w.progress}%</small>
                  </span>
                ),
              undefined,
              true,
            ),
          ]
        : []),
      S.col("priority", "Priority", (w) => titleCase(w.priority), "A:workload-priority", true),
      S.col(
        "submitted",
        "Submitted",
        (w) => (
          <time dateTime={w.submittedAt} title={formatDateTime(w.submittedAt)}>
            {formatRelativeTime(w.submittedAt)}
          </time>
        ),
        undefined,
        true,
      ),
      ...(hasAnyBudget ? [S.col("budget", "Spend", renderBudget)] : []),
    ],
    [hasAnyBudget, hasCell, hasProgress, onOpenWorkload],
  );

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
              <S.CompactSort label="Sort workloads by" columns={columns} sort={sort} />
              {(f.search || f.status !== "all" || f.priority !== "all") &&
                S.uiBtn(Ic.FilterX, "Clear", () => patch({ search: "", status: "all", priority: "all" }), "ghost-sm")}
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
