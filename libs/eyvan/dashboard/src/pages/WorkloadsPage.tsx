// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useMemo } from "react";

import { ReclaimBadge } from "../components/ReclaimBanner";
import { DataTable, FilterBar, Panel, useTableSort, type DataColumn } from "../components/ui";
import { getCrossRegionTransferBanReason } from "../lib/crossRegionPolicy";
import {
  formatAcceleratorRequest,
  formatDateTime,
  formatMoney,
  formatRelativeTime,
  percent,
  titleCase,
} from "../lib/format";
import type { WorkloadStatus, WorkloadSummary } from "../types";
import * as S from "./ConnectAgentPanel";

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
      {note && (
        <small className="cell-note" title={note}>
          {note}
        </small>
      )}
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
  const [f, patch] = S.usePatch({ search: "", status: "all", priority: "all" });
  const sort = useTableSort<string>("submitted", "desc");

  const { counts, hasAnyBudget, chips } = useMemo(() => {
    const counts: Partial<Record<WorkloadStatus, number>> = {};
    let hasAnyBudget = false;
    for (const w of workloads) {
      counts[w.status] = (counts[w.status] ?? 0) + 1;
      if (w.budgetSpent !== undefined && w.budgetLimit !== undefined) hasAnyBudget = true;
    }
    return { counts, hasAnyBudget, chips: STATUS_ORDER.filter((v) => (counts[v] ?? 0) > 0 || f.status === v) };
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

  const columns = useMemo<DataColumn<WorkloadSummary>[]>(
    () => [
      {
        key: "name",
        label: "Workload",
        sortKey: "name",
        defaultSortDir: "asc",
        render: (w) => (
          <button
            className="table-primary-link"
            type="button"
            title={w.name}
            onClick={(e) => {
              e.stopPropagation();
              onOpenWorkload(w.id);
            }}
          >
            <strong title={w.name}>{w.name}</strong>
            <span title={`${w.id} · ${w.project} · ${w.user}`}>
              {w.id} · {w.project} · {w.user}
            </span>
          </button>
        ),
      },
      { key: "status", label: "State", sortKey: "status", defaultSortDir: "asc", render: renderState },
      {
        key: "priority",
        label: "Priority",
        sortKey: "priority",
        defaultSortDir: "asc",
        render: (w) => S.badge(w.priority, w.priority, false, false),
      },
      {
        key: "shape",
        label: "Shape",
        render: ({ resources: r }) =>
          S.resCell(
            r.accelerator ? formatAcceleratorRequest(r.accelerator, r.acceleratorCount, r.replicas) : `${r.cpu} CPU`,
            `${r.replicas} ${r.replicas === 1 ? "replica" : "replicas"}${r.memoryGb > 0 ? ` · ${r.memoryGb} GB` : ""}`,
            true,
          ),
      },
      {
        key: "cell",
        label: "Cell",
        className: "monospace cell-ellipsis",
        render: (w) => (w.cell ? <span title={w.cell}>{w.cell}</span> : <span className="muted">Unassigned</span>),
      },
      {
        key: "progress",
        label: "Progress",
        sortKey: "progress",
        defaultSortDir: "desc",
        render: (w) =>
          w.progress === undefined ? (
            S.DASH
          ) : (
            <span className="table-progress">
              {S.progress(w.progress, `${w.name} progress`, w.status === "completed" ? "green" : "accent")}
              <small>{w.progress}%</small>
            </span>
          ),
      },
      ...(hasAnyBudget ? [{ key: "budget", label: "Budget", render: renderBudget }] : []),
      {
        key: "submitted",
        label: "Submitted",
        sortKey: "submitted",
        defaultSortDir: "desc",
        render: (w) => (
          <span className="nowrap" title={formatDateTime(w.submittedAt)}>
            {formatRelativeTime(w.submittedAt)}
          </span>
        ),
      },
    ],
    [hasAnyBudget, onOpenWorkload],
  );

  const chipItems: Array<[string, string, number]> = [
    ["all", "All", workloads.length],
    ...chips.map((v): [string, string, number] => [v, titleCase(v), counts[v] ?? 0]),
  ];

  return (
    <div className="page-stack">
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

      <Panel className="data-panel">
        <FilterBar>
          <div className="filter-group">
            {S.searchBox(
              f.search,
              (search) => patch({ search }),
              "Search name, ID, cell, accelerator, user, or reason",
              "Search workloads",
            )}
            {S.srSel("Filter by priority", f.priority, (priority) => patch({ priority }), PRIORITY_OPTS)}
            {(f.search || f.status !== "all" || f.priority !== "all") &&
              S.uiBtn(Ic.FilterX, "Clear", () => patch({ search: "", status: "all", priority: "all" }), "ghost-sm")}
          </div>
          {canSubmit && S.uiBtn(Ic.Plus, "New workload", onSubmit)}
        </FilterBar>

        <DataTable
          rows={filtered}
          columns={columns}
          rowKey={(w) => w.id}
          sort={sort}
          className="data-table workloads-table"
          wrapClassName="table-scroll"
          rowClassName={() => "row-clickable"}
          onRowClick={(w) => {
            if (!globalThis.getSelection()?.toString()) onOpenWorkload(w.id);
          }}
          emptyTitle={workloads.length ? "No workloads match these filters" : "No workloads yet"}
          emptyDetail={
            workloads.length
              ? "Change the search or clear the current filters."
              : "Submit your first workload from the button above or with `eyvan run`."
          }
        />
        <div className="table-footer">
          <span>
            Showing {filtered.length} of {workloads.length} workloads
          </span>
        </div>
      </Panel>
    </div>
  );
}
