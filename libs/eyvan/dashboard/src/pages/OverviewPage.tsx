// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useMemo } from "react";

import { ReclaimBadge } from "../components/ReclaimBanner";
import { Panel } from "../components/ui";
import { formatMoney, formatRelativeTime, percent } from "../lib/format";
import { usePolledResource } from "../lib/usePolledResource";
import type * as T from "../types";
import * as S from "./ConnectAgentPanel";

interface OverviewPageProps {
  overview: T.OverviewData;
  workloads: T.WorkloadSummary[];
  auditEvents?: T.AuditEvent[];
  activeReclaims?: T.ActiveReclaim[];
  loadGovernanceSummary?: (signal: AbortSignal) => Promise<T.GovernanceSummary | null>;
  refreshRevision?: number;
  onOpenWorkload: (id: string) => void;
  onShowWorkloads: () => void;
  onShowAudit?: () => void;
  fleetAvailable: boolean;
}

const TERMINAL = new Set(["completed", "failed", "cancelled"]);
const ACTIVE = new Set(["running", "provisioning", "checkpointing", "preempting"]);
const waited = (m: number) => (m < 60 ? `${m}m` : `${Math.floor(m / 60)}h ${m % 60}m`);

interface ReclaimRow {
  workloadId: string;
  label: string;
  owner: string;
  requestedBy?: string | null;
  deadlineAt: string;
  policy?: T.ReclaimPolicy | null;
  role: "victim" | "waiting";
}

function mergeReclaims(workloads: T.WorkloadSummary[], extra: T.ActiveReclaim[]): ReclaimRow[] {
  const byId = new Map<string, ReclaimRow>();
  for (const w of workloads) {
    if (!w.reclaimDeadlineAt || TERMINAL.has(w.status)) continue;
    byId.set(w.id, {
      workloadId: w.id,
      label: w.name,
      owner: w.user,
      requestedBy: w.reclaimRequestedBy ?? null,
      deadlineAt: w.reclaimDeadlineAt,
      policy: w.reclaimPolicy ?? null,
      role: w.status === "queued" || w.status === "planning" ? "waiting" : "victim",
    });
  }
  for (const r of extra) {
    if (!r.deadline_at) continue;
    const prev = byId.get(r.workload_id);
    byId.set(
      r.workload_id,
      prev
        ? { ...prev, requestedBy: prev.requestedBy ?? r.requested_by ?? null, policy: prev.policy ?? r.policy ?? null }
        : {
            workloadId: r.workload_id,
            label: r.workload_id,
            owner: r.owner,
            requestedBy: r.requested_by ?? null,
            deadlineAt: r.deadline_at,
            policy: r.policy ?? null,
            role: r.state === "pending" || r.state === "admitted" ? "waiting" : "victim",
          },
    );
  }
  return [...byId.values()].sort((a, b) => Date.parse(a.deadlineAt) - Date.parse(b.deadlineAt));
}

export function OverviewPage({
  overview,
  workloads,
  auditEvents = [],
  activeReclaims,
  loadGovernanceSummary,
  refreshRevision = 0,
  onOpenWorkload,
  onShowWorkloads,
  onShowAudit,
  fleetAvailable,
}: OverviewPageProps) {
  const govLoader = useMemo(
    () =>
      loadGovernanceSummary
        ? (s: AbortSignal) =>
            loadGovernanceSummary(s)
              .then((g) => g?.active_reclaims ?? [])
              .catch(() => [] as T.ActiveReclaim[])
        : undefined,
    [loadGovernanceSummary],
  );
  const govRes = usePolledResource<T.ActiveReclaim[]>(govLoader, {
    enabled: Boolean(govLoader),
    refreshRevision,
    initialData: [],
  });
  const govReclaims = loadGovernanceSummary ? (govRes.data ?? []) : [];

  const mergedReclaims = useMemo(
    () => mergeReclaims(workloads, [...(activeReclaims ?? []), ...govReclaims]),
    [activeReclaims, govReclaims, workloads],
  );

  const view = useMemo(() => {
    const allActive = workloads.filter((w) => ACTIVE.has(w.status));
    const queuedBands = overview.priorityQueue.filter((b) => b.count > 0);
    const maxWait = queuedBands.length ? Math.max(...queuedBands.map((b) => b.oldestMinutes)) : 0;
    let [maxQueue, hasQueue] = [1, false];
    for (const p of overview.queueTrend) {
      if (p.submitted > 0 || p.admitted > 0) hasQueue = true;
      maxQueue = Math.max(maxQueue, p.submitted, p.admitted);
    }
    const rawBudgetPct =
      overview.monthlyBudget > 0 ? Math.round((overview.monthlySpend / overview.monthlyBudget) * 100) : 0;
    const metricRows: S.StatRow[] = [
      [
        "Queued",
        String(overview.queued),
        "production, interactive, and batch",
        overview.queued > 0 ? "warning" : "neutral",
        queuedBands.length ? `oldest ${waited(maxWait)}` : undefined,
      ],
      ["Running", String(overview.running), "currently reported by the control plane", "positive"],
      [
        "Fleet utilization",
        fleetAvailable ? `${overview.fleetUtilization}%` : "Restricted",
        fleetAvailable ? "committed capacity across fleet cells" : "fleet inventory requires fleet administration",
        "accent",
      ],
      [
        "Budgeted spend",
        overview.monthlyBudget > 0 ? formatMoney(overview.monthlySpend, true) : "No budget",
        overview.monthlyBudget > 0
          ? `${rawBudgetPct}% of ${formatMoney(overview.monthlyBudget, true)}`
          : "cell cost still accrues; see Fleet for what the fleet is spending",
        rawBudgetPct > 90 ? "critical" : overview.monthlyBudget > 0 ? "warning" : "neutral",
      ],
      [
        "Completion rate",
        overview.successRate === undefined ? "Unavailable" : `${Math.round(overview.successRate)}%`,
        "terminal workloads in the current scope",
        "positive",
      ],
    ];
    return {
      allActive,
      activeTop: allActive.slice(0, 5),
      queuedBands,
      longestWait: Math.max(maxWait, 1),
      hasQueue,
      maxQueue,
      rawBudgetPct,
      budgetUsed: percent(overview.monthlySpend, overview.monthlyBudget),
      criticalAlerts: overview.alerts.filter((a) => a.severity === "critical").length,
      recent: auditEvents.slice(0, 8),
      metricRows,
    };
  }, [auditEvents, fleetAvailable, overview, workloads]);

  return (
    <div className="page-stack">
      {S.statGrid(view.metricRows, "metric-grid", "Operations metrics")}

      {mergedReclaims.length > 0 && (
        <S.RegionPanel
          ariaLabel="Active reclaims"
          title="Active reclaims"
          subtitle="Graceful checkpoint countdowns returning borrowed capacity to guaranteed owners"
          actions={<span className="alert-count">{mergedReclaims.length}</span>}
        >
          <div className="reclaim-strip-list">
            {mergedReclaims.map((r) => (
              <button
                type="button"
                className="reclaim-overview-row"
                key={r.workloadId}
                onClick={() => onOpenWorkload(r.workloadId)}
              >
                <span className="reclaim-strip-identity">
                  <strong>{r.label}</strong>
                  <small>
                    <span className="monospace">{r.workloadId}</span> · owner{" "}
                    <span className="monospace">{r.owner}</span>
                    {r.requestedBy && (
                      <>
                        {" "}
                        · requested by <span className="monospace">{r.requestedBy}</span>
                      </>
                    )}
                  </small>
                </span>
                <ReclaimBadge
                  deadlineAt={r.deadlineAt}
                  requestedBy={r.requestedBy}
                  policy={r.policy}
                  role={r.role}
                  showPolicy
                />
                {S.ico(Ic.ArrowRight, 15)}
              </button>
            ))}
          </div>
        </S.RegionPanel>
      )}

      <section className="overview-primary-grid">
        <Panel
          className="activity-panel"
          title="Recent activity"
          subtitle="Control-plane decisions, newest first"
          actions={onShowAudit && S.uiBtn(null, "All events", onShowAudit, "text")}
        >
          {S.emptyOr(
            view.recent,
            "No control-plane decisions in this scope",
            "Admission, placement, and lease events appear here as the plane commits them.",
            (items) => (
              <div>
                {items.map((e) => (
                  <div className="activity-row" key={e.id}>
                    <span className={`activity-dot activity-${e.severity}`} aria-hidden="true" />
                    <div>
                      <div title={`${e.action} · ${e.detail}`}>
                        <strong>{e.action}</strong>
                        <span className="activity-detail"> · {e.detail}</span>
                      </div>
                      {e.category === "workload" && e.target ? (
                        S.uiBtn(null, e.target, () => onOpenWorkload(e.target), "text", {
                          cls: "activity-target",
                          title: e.target,
                        })
                      ) : (
                        <span className="activity-target" title={e.target}>
                          {e.target}
                        </span>
                      )}
                    </div>
                    <span className="activity-age" title={e.timestamp}>
                      {formatRelativeTime(e.timestamp)}
                    </span>
                  </div>
                ))}
              </div>
            ),
          )}
        </Panel>

        <div className="overview-side-column">
          <Panel title="Queue by priority">
            {S.emptyOr(
              view.queuedBands,
              "Nothing is queued",
              "Every submitted workload in this scope has been admitted.",
              (bands) => (
                <div className="priority-queue">
                  {bands.map((b) => (
                    <div className="priority-queue-row" key={b.priority}>
                      <div>
                        {S.badge(b.priority, b.priority, false, false)}
                        <strong>{b.count}</strong>
                        <small>oldest {waited(b.oldestMinutes)}</small>
                      </div>
                      {S.progress(
                        (b.oldestMinutes / view.longestWait) * 100,
                        `${b.priority} oldest wait`,
                        b.priority === "production" ? "red" : b.priority === "interactive" ? "blue" : "accent",
                      )}
                    </div>
                  ))}
                </div>
              ),
            )}
          </Panel>

          <Panel
            className="alert-panel"
            title="Needs attention"
            actions={
              overview.alerts.length > 0 && (
                <span
                  className="alert-count"
                  title={view.criticalAlerts > 0 ? `${view.criticalAlerts} critical` : undefined}
                >
                  {overview.alerts.length}
                </span>
              )
            }
          >
            {S.emptyOr(
              overview.alerts,
              "Nothing needs attention",
              "No capacity or policy condition is currently raised.",
              (alerts) => (
                <div className="alert-list">
                  {alerts.map((a) => (
                    <div className={`alert-item alert-${a.severity}`} key={a.id}>
                      <span className="alert-icon" aria-hidden="true">
                        {S.ico(a.severity === "critical" ? Ic.CircleX : Ic.AlertTriangle, 15)}
                      </span>
                      <span>
                        <strong>{a.title}</strong>
                        <p>{a.detail}</p>
                        <small>{formatRelativeTime(a.timestamp)}</small>
                      </span>
                    </div>
                  ))}
                </div>
              ),
            )}
          </Panel>
        </div>
      </section>

      <section className="overview-secondary-grid">
        <Panel
          className="queue-panel"
          title="Submission and admission activity"
          subtitle="Workload events in seven buckets over the last 24 hours"
          actions={S.uiBtn(null, "View queue", onShowWorkloads, "text", { after: Ic.ArrowRight })}
        >
          {view.hasQueue ? (
            <div className="queue-chart" aria-label="Submission and admission activity chart">
              <div className="chart-legend">
                <span>
                  <i className="legend-box legend-queued" /> Submitted
                </span>
                <span>
                  <i className="legend-box legend-admitted" /> Admitted
                </span>
              </div>
              <div className="bar-chart">
                {overview.queueTrend.map((p) => (
                  <div className="bar-group" key={p.label}>
                    <div className="bar-values">
                      {(
                        [
                          ["queued", p.submitted, "submitted"],
                          ["admitted", p.admitted, "admitted"],
                        ] as const
                      ).map(([k, v, verb]) => (
                        <span
                          key={k}
                          className={S.cx(`bar bar-${k}`, v === 0 && "bar-empty")}
                          style={{ height: `${v > 0 ? Math.max(8, (v / view.maxQueue) * 100) : 0}%` }}
                          title={`${v} ${verb} at ${p.label}`}
                        />
                      ))}
                    </div>
                    <span>{p.label}</span>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            S.empty(
              "No submission or admission activity",
              "No workload submission or admission event occurred in this scope during the selected window.",
            )
          )}
        </Panel>

        <Panel
          className="fleet-panel"
          title="Fleet capacity"
          subtitle="Committed resources and pending demand"
          actions={S.ico(Ic.Layers3, 15)}
        >
          {!fleetAvailable
            ? S.empty("Fleet inventory is restricted", "Workload queue and budget data remain scoped to your project.")
            : S.emptyOr(
                overview.fleetBreakdown,
                "No fleet capacity registered",
                "Attach a TPU or GPU cell in Fleet to start scheduling workloads.",
                (items) => (
                  <div className="resource-list">
                    {items.map((r) => {
                      const u = percent(r.used, r.total);
                      return (
                        <div className="resource-row" key={r.resource}>
                          <div className="resource-row-heading">
                            <span>{r.resource}</span>
                            <strong>
                              {r.used.toLocaleString()} / {r.total.toLocaleString()}
                            </strong>
                          </div>
                          {S.progress(u, `${r.resource} utilization`, u > 85 ? "amber" : "accent")}
                          <div className="resource-row-detail">
                            <span>{u}% allocated</span>
                            <span>{r.pending.toLocaleString()} pending</span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                ),
              )}
          {overview.monthlyBudget > 0 && (
            <div className="budget-inline">
              <div>
                <span>Monthly budget</span>
                <strong>
                  {formatMoney(overview.monthlySpend)} / {formatMoney(overview.monthlyBudget)}
                </strong>
              </div>
              {S.progress(view.budgetUsed, "Monthly budget utilization", view.rawBudgetPct > 85 ? "red" : "accent")}
            </div>
          )}
        </Panel>
      </section>

      <S.RegionPanel
        cls="active-workloads-panel"
        ariaLabel="Active workloads"
        title={`Active workloads${view.allActive.length > 0 ? ` (${view.allActive.length})` : ""}`}
        subtitle="Recently scheduled and currently progressing"
        actions={
          view.allActive.length > 5 &&
          S.uiBtn(null, `View all (${view.allActive.length})`, onShowWorkloads, "text", { after: Ic.ArrowRight })
        }
      >
        {S.emptyOr(
          view.activeTop,
          "Nothing is running",
          "No workload in this scope is currently progressing.",
          (items) => (
            <div className="compact-workload-list">
              {items.map((w) => (
                <button className="compact-workload" type="button" key={w.id} onClick={() => onOpenWorkload(w.id)}>
                  <span className="workload-primary">
                    <strong>{w.name}</strong>
                    <small>
                      {w.project} · {w.cell ?? "placement pending"}
                    </small>
                  </span>
                  {S.badge(w.status, w.status)}
                  <span className="mini-progress">
                    {w.progress === undefined ? (
                      <small className="muted">—</small>
                    ) : (
                      <>
                        {S.progress(w.progress, `${w.name} progress`, "accent")}
                        <small>{w.progress}%</small>
                      </>
                    )}
                  </span>
                  {S.ico(Ic.ArrowRight, 15)}
                </button>
              ))}
            </div>
          ),
        )}
      </S.RegionPanel>
    </div>
  );
}
