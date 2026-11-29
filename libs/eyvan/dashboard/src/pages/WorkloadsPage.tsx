// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { ArrowDown, ArrowUp, FilterX, Plus, Search, ShieldAlert, X } from "lucide-react";
import { useMemo, useState } from "react";

import { EmptyState } from "../components/EmptyState";
import { ProgressBar } from "../components/ProgressBar";
import { ReclaimBadge } from "../components/ReclaimBanner";
import { StatusBadge } from "../components/StatusBadge";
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

type WorkloadSortKey = "submitted" | "name" | "status" | "priority" | "progress";

const PRIORITY_RANK: Record<string, number> = { production: 0, interactive: 1, batch: 2 };

interface WorkloadsPageProps {
  workloads: WorkloadSummary[];
  onOpenWorkload: (id: string) => void;
  onSubmit: () => void;
  canSubmit: boolean;
}

/** The filter row's order: what is moving, then what went wrong, then what is done. */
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

const TERMINAL_STATUSES = new Set<WorkloadStatus>(["completed", "failed", "cancelled"]);

export function WorkloadsPage({ workloads, onOpenWorkload, onSubmit, canSubmit }: WorkloadsPageProps) {
  const [search, setSearch] = useState("");
  const [status, setStatus] = useState("all");
  const [priority, setPriority] = useState("all");
  const [sortBy, setSortBy] = useState<WorkloadSortKey>("submitted");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");

  const hasAnyBudget = useMemo(
    () => workloads.some((w) => w.budgetSpent !== undefined && w.budgetLimit !== undefined),
    [workloads],
  );

  const toggleSort = (key: WorkloadSortKey) => {
    if (sortBy === key) {
      setSortDir((dir) => (dir === "asc" ? "desc" : "asc"));
    } else {
      setSortBy(key);
      setSortDir(key === "submitted" || key === "progress" ? "desc" : "asc");
    }
  };

  const counts = useMemo(() => {
    const tally: Partial<Record<WorkloadStatus, number>> = {};
    for (const workload of workloads) tally[workload.status] = (tally[workload.status] ?? 0) + 1;
    return tally;
  }, [workloads]);

  // Only states this scope actually holds get a chip -- a row of nine filters
  // that mostly read zero is a row of nine things not to press. The selected
  // one stays whatever its count falls to, so the filter never vanishes from
  // under the person using it.
  const chips = STATUS_ORDER.filter((value) => (counts[value] ?? 0) > 0 || status === value);

  const filtered = useMemo(() => {
    const query = search.trim().toLowerCase();
    const matched = workloads.filter(
      (workload) =>
        (!query ||
          workload.name.toLowerCase().includes(query) ||
          workload.id.toLowerCase().includes(query) ||
          workload.user.toLowerCase().includes(query) ||
          workload.project.toLowerCase().includes(query) ||
          (workload.cell ?? "").toLowerCase().includes(query) ||
          (workload.resources.accelerator ?? "").toLowerCase().includes(query) ||
          (workload.queueReason ?? "").toLowerCase().includes(query) ||
          (workload.failureReason ?? "").toLowerCase().includes(query)) &&
        (status === "all" || workload.status === status) &&
        (priority === "all" || workload.priority === priority),
    );
    const dir = sortDir === "asc" ? 1 : -1;
    return [...matched].sort((a, b) => {
      switch (sortBy) {
        case "name":
          return a.name.localeCompare(b.name) * dir;
        case "status":
          return (STATUS_ORDER.indexOf(a.status) - STATUS_ORDER.indexOf(b.status)) * dir;
        case "priority":
          return ((PRIORITY_RANK[a.priority] ?? 9) - (PRIORITY_RANK[b.priority] ?? 9)) * dir;
        case "progress":
          return ((a.progress ?? -1) - (b.progress ?? -1)) * dir;
        case "submitted":
        default: {
          const ta = Date.parse(a.submittedAt);
          const tb = Date.parse(b.submittedAt);
          return ((Number.isFinite(ta) ? ta : 0) - (Number.isFinite(tb) ? tb : 0)) * dir;
        }
      }
    });
  }, [priority, search, sortBy, sortDir, status, workloads]);

  const sortIcon = (key: WorkloadSortKey) =>
    sortBy !== key ? null : sortDir === "asc" ? (
      <ArrowUp size={11} aria-hidden="true" />
    ) : (
      <ArrowDown size={11} aria-hidden="true" />
    );

  const ariaSort = (key: WorkloadSortKey): "ascending" | "descending" | "none" =>
    sortBy === key ? (sortDir === "asc" ? "ascending" : "descending") : "none";

  const clearFilters = () => {
    setSearch("");
    setStatus("all");
    setPriority("all");
  };

  return (
    <div className="page-stack">
      <section className="status-chips" aria-label="Filter by state">
        <button
          className={`status-chip ${status === "all" ? "status-chip-active" : ""}`}
          type="button"
          aria-pressed={status === "all"}
          onClick={() => setStatus("all")}
        >
          All
          <span className="status-chip-count">{workloads.length}</span>
        </button>
        {chips.map((value) => (
          <button
            key={value}
            className={`status-chip ${status === value ? "status-chip-active" : ""}`}
            type="button"
            aria-pressed={status === value}
            onClick={() => setStatus(value)}
          >
            <span className={`status-chip-dot status-${value}`} aria-hidden="true" />
            {titleCase(value)}
            <span className="status-chip-count">{counts[value] ?? 0}</span>
          </button>
        ))}
      </section>

      <section className="panel data-panel">
        <div className="table-toolbar">
          <div className="filter-group">
            <label className="search-field">
              <Search size={14} aria-hidden="true" />
              <span className="sr-only">Search workloads</span>
              <input
                type="search"
                placeholder="Search name, ID, cell, accelerator, user, or reason"
                value={search}
                onChange={(event) => setSearch(event.target.value)}
              />
              {search && (
                <button
                  type="button"
                  className="search-clear"
                  aria-label="Clear workload search"
                  onClick={() => setSearch("")}
                >
                  <X size={12} aria-hidden="true" />
                </button>
              )}
            </label>
            <label className="select-field">
              <span className="sr-only">Filter by priority</span>
              <select value={priority} onChange={(event) => setPriority(event.target.value)}>
                <option value="all">All priorities</option>
                <option value="production">Production</option>
                <option value="interactive">Interactive</option>
                <option value="batch">Batch</option>
              </select>
            </label>
            {(search || status !== "all" || priority !== "all") && (
              <button className="button button-ghost" type="button" onClick={clearFilters}>
                <FilterX size={14} aria-hidden="true" />
                Clear
              </button>
            )}
          </div>
          {canSubmit && (
            <button className="button button-secondary" type="button" onClick={onSubmit}>
              <Plus size={14} aria-hidden="true" />
              New workload
            </button>
          )}
        </div>

        {filtered.length === 0 ? (
          <EmptyState
            title={workloads.length === 0 ? "No workloads yet" : "No workloads match these filters"}
            detail={
              workloads.length === 0
                ? "Submit your first workload from the button above or with `eyvan run`."
                : "Change the search or clear the current filters."
            }
          />
        ) : (
          <div className="table-scroll">
            <table className="data-table workloads-table">
              <thead>
                <tr>
                  <th aria-sort={ariaSort("name")}>
                    <button
                      type="button"
                      className={`sortable-th-btn${sortBy === "name" ? " sortable-th-active" : ""}`}
                      onClick={() => toggleSort("name")}
                    >
                      Workload {sortIcon("name")}
                    </button>
                  </th>
                  <th aria-sort={ariaSort("status")}>
                    <button
                      type="button"
                      className={`sortable-th-btn${sortBy === "status" ? " sortable-th-active" : ""}`}
                      onClick={() => toggleSort("status")}
                    >
                      State {sortIcon("status")}
                    </button>
                  </th>
                  <th aria-sort={ariaSort("priority")}>
                    <button
                      type="button"
                      className={`sortable-th-btn${sortBy === "priority" ? " sortable-th-active" : ""}`}
                      onClick={() => toggleSort("priority")}
                    >
                      Priority {sortIcon("priority")}
                    </button>
                  </th>
                  <th>Shape</th>
                  <th>Cell</th>
                  <th aria-sort={ariaSort("progress")}>
                    <button
                      type="button"
                      className={`sortable-th-btn${sortBy === "progress" ? " sortable-th-active" : ""}`}
                      onClick={() => toggleSort("progress")}
                    >
                      Progress {sortIcon("progress")}
                    </button>
                  </th>
                  {hasAnyBudget && <th>Budget</th>}
                  <th aria-sort={ariaSort("submitted")}>
                    <button
                      type="button"
                      className={`sortable-th-btn${sortBy === "submitted" ? " sortable-th-active" : ""}`}
                      onClick={() => toggleSort("submitted")}
                    >
                      Submitted {sortIcon("submitted")}
                    </button>
                  </th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((workload) => {
                  const budgetTracked = workload.budgetSpent !== undefined && workload.budgetLimit !== undefined;
                  const budgetPercent = budgetTracked ? percent(workload.budgetSpent!, workload.budgetLimit!) : 0;
                  const crossRegionBanReason = getCrossRegionTransferBanReason(workload);
                  const isTerminal = TERMINAL_STATUSES.has(workload.status);
                  const stateNote =
                    !crossRegionBanReason && workload.status === "failed" && workload.failureReason
                      ? workload.failureReason
                      : !crossRegionBanReason && !isTerminal && workload.queueReason
                        ? workload.queueReason
                        : null;
                  return (
                    <tr
                      key={workload.id}
                      className="row-clickable"
                      onClick={() => {
                        if (globalThis.getSelection()?.toString()) return;
                        onOpenWorkload(workload.id);
                      }}
                    >
                      <td>
                        <button
                          className="table-primary-link"
                          type="button"
                          title={workload.name}
                          onClick={(event) => {
                            event.stopPropagation();
                            onOpenWorkload(workload.id);
                          }}
                        >
                          <strong title={workload.name}>{workload.name}</strong>
                          <span title={`${workload.id} · ${workload.project} · ${workload.user}`}>
                            {workload.id} · {workload.project} · {workload.user}
                          </span>
                        </button>
                      </td>
                      <td>
                        <StatusBadge value={workload.status} tone={workload.status} />
                        {crossRegionBanReason && (
                          <div className="cell-policy-ban">
                            <span
                              className="policy-ban-badge"
                              title={crossRegionBanReason}
                              data-testid="cross-region-ban-badge"
                            >
                              <ShieldAlert size={11} aria-hidden="true" />
                              <span>Cross-region banned</span>
                            </span>
                          </div>
                        )}
                        {workload.reclaimDeadlineAt && !isTerminal && (
                          <div className="cell-reclaim">
                            <ReclaimBadge
                              deadlineAt={workload.reclaimDeadlineAt}
                              requestedBy={workload.reclaimRequestedBy}
                              policy={workload.reclaimPolicy}
                              role={
                                workload.status === "queued" || workload.status === "planning" ? "waiting" : "victim"
                              }
                            />
                          </div>
                        )}
                        {stateNote && (
                          <small className="cell-note" title={stateNote}>
                            {stateNote}
                          </small>
                        )}
                      </td>
                      <td>
                        <StatusBadge value={workload.priority} tone={workload.priority} dot={false} />
                      </td>
                      <td>
                        <span className="resource-cell">
                          <strong className="monospace">
                            {workload.resources.accelerator
                              ? formatAcceleratorRequest(
                                  workload.resources.accelerator,
                                  workload.resources.acceleratorCount,
                                  workload.resources.replicas,
                                )
                              : `${workload.resources.cpu} CPU`}
                          </strong>
                          <small>
                            {workload.resources.replicas} {workload.resources.replicas === 1 ? "replica" : "replicas"}
                            {workload.resources.memoryGb > 0 ? ` · ${workload.resources.memoryGb} GB` : ""}
                          </small>
                        </span>
                      </td>
                      <td className="monospace cell-ellipsis" title={workload.cell ?? undefined}>
                        {workload.cell ?? <span className="muted">Unassigned</span>}
                      </td>
                      <td>
                        {workload.progress === undefined ? (
                          <span className="muted">—</span>
                        ) : (
                          <span className="table-progress">
                            <ProgressBar
                              value={workload.progress}
                              label={`${workload.name} progress`}
                              tone={workload.status === "completed" ? "green" : "accent"}
                            />
                            <small>{workload.progress}%</small>
                          </span>
                        )}
                      </td>
                      {hasAnyBudget && (
                        <td>
                          {budgetTracked ? (
                            <span className="budget-cell">
                              <span className="budget-figure">
                                <strong>{formatMoney(workload.budgetSpent!)}</strong>
                                <small>of {formatMoney(workload.budgetLimit!)}</small>
                              </span>
                              <ProgressBar
                                value={budgetPercent}
                                label={`${workload.name} budget utilization`}
                                tone={budgetPercent > 90 ? "red" : "accent"}
                              />
                            </span>
                          ) : (
                            <span className="muted">Not tracked</span>
                          )}
                        </td>
                      )}
                      <td>
                        <span className="nowrap" title={formatDateTime(workload.submittedAt)}>
                          {formatRelativeTime(workload.submittedAt)}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        <div className="table-footer">
          <span>
            Showing {filtered.length} of {workloads.length} workloads
          </span>
        </div>
      </section>
    </div>
  );
}
