// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import "../styles/overview.css";
import * as Ic from "lucide-react";
import { useMemo } from "react";

import { ReclaimBadge } from "../components/ReclaimBanner";
import * as S from "../components/ui";
import { formatAcceleratorRequest, formatMoney, formatRelativeTime, percent } from "../lib/format";
import type * as T from "../types";

interface OverviewPageProps {
  overview: T.OverviewData;
  workloads: T.WorkloadSummary[];
  auditEvents?: T.AuditEvent[];
  activeReclaims?: T.ActiveReclaim[];
  loadGovernanceSummary?: (signal: AbortSignal) => Promise<T.GovernanceSummary | null>;
  refreshRevision?: number;
  onOpenWorkload: (id: string) => void;
  onShowWorkloads: () => void;
  onShowFleet?: () => void;
  onShowAudit?: () => void;
  fleetAvailable: boolean;
}

const TERMINAL = new Set(["completed", "failed", "cancelled"]);

const waited = (m: number) =>
  !Number.isFinite(m)
    ? "—"
    : m >= 1440
      ? `${Math.floor(m / 1440)}d ${Math.floor((m % 1440) / 60)}h`
      : m < 60
        ? `${m}m`
        : `${Math.floor(m / 60)}h ${m % 60}m`;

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
    byId.set(r.workload_id, {
      workloadId: r.workload_id,
      label: prev?.label ?? r.workload_id,
      owner: prev?.owner ?? r.owner,
      requestedBy: prev?.requestedBy ?? r.requested_by ?? null,
      deadlineAt: prev?.deadlineAt ?? r.deadline_at,
      policy: prev?.policy ?? r.policy ?? null,
      role: prev?.role ?? (r.state === "pending" || r.state === "admitted" ? "waiting" : "victim"),
    });
  }
  return [...byId.values()].sort((a, b) => Date.parse(a.deadlineAt) - Date.parse(b.deadlineAt));
}

// Collapse consecutive per-rank logs only within the same workload attempt.
function groupActivity(events: T.AuditEvent[]) {
  const groups: T.AuditEvent[][] = [];
  const logAttempt = (target: string) => /^(eyvan:\/\/logs\/.*-a\d+)-r\d+$/.exec(target)?.[1];
  for (const event of events) {
    const previous = groups.at(-1);
    const first = previous?.[0];
    const attempt = logAttempt(event.target);
    if (
      previous &&
      first &&
      attempt &&
      event.action.startsWith("artifact.upload") &&
      first.action === event.action &&
      first.category === event.category &&
      first.severity === event.severity &&
      first.detail === event.detail &&
      first.actor === event.actor &&
      logAttempt(first.target) === attempt
    ) {
      previous.push(event);
    } else groups.push([event]);
  }
  return groups;
}

function ActivityRow({ events, onOpenWorkload }: { events: T.AuditEvent[]; onOpenWorkload: (id: string) => void }) {
  const e = events[0];
  const grouped = events.length > 1;
  const name = e.action.replace(/[._]/g, " ");
  const age = (event: T.AuditEvent) => (
    <time className="activity-age" dateTime={event.timestamp} title={event.timestamp}>
      {formatRelativeTime(event.timestamp)}
    </time>
  );
  const target = grouped ? e.target.replace(/-r\d+$/, "") : e.target;
  const row = (
    <>
      <span className={`activity-dot activity-${e.severity}`} aria-hidden="true" />
      <div>
        <strong title={e.action}>{name.charAt(0).toUpperCase() + name.slice(1)}</strong>
        {grouped && (
          <span className="ops-repeat">
            {events.length} uploads <Ic.ChevronDown size={13} />
          </span>
        )}
        {e.detail && <span className="activity-detail">{e.detail.replaceAll("->", "→")}</span>}
      </div>
      {!grouped && e.category === "workload" && target && !target.includes("://") ? (
        S.tb(target, () => onOpenWorkload(target), "activity-target")
      ) : (
        <span className="activity-target" title={target}>
          {target}
        </span>
      )}
      {age(e)}
    </>
  );
  return grouped ? (
    <details className="ops-group">
      <summary className="activity-row">{row}</summary>
      {events.map((item) => (
        <div key={item.id} className="ops-upload">
          <code>{item.target}</code>
          {age(item)}
        </div>
      ))}
    </details>
  ) : (
    <div className="activity-row">{row}</div>
  );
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
  onShowFleet,
  onShowAudit,
  fleetAvailable,
}: OverviewPageProps) {
  const govRes = S.useQuery(
    (s) =>
      loadGovernanceSummary!(s)
        .then((g) => g?.active_reclaims ?? [])
        .catch(() => [] as T.ActiveReclaim[]),
    [loadGovernanceSummary],
    { enabled: Boolean(loadGovernanceSummary), rev: refreshRevision },
  );
  const govReclaims = loadGovernanceSummary ? (govRes.data ?? []) : [];

  const mergedReclaims = useMemo(
    () => mergeReclaims(workloads, [...(activeReclaims ?? []), ...govReclaims]),
    [activeReclaims, govReclaims, workloads],
  );

  const view = useMemo(() => {
    const active = workloads
      .filter((w) => !TERMINAL.has(w.status))
      .sort((a, b) => Number(a.status === "queued") - Number(b.status === "queued"));
    const completed = workloads.filter((w) => w.status === "completed").length;
    const terminal = workloads.length - active.length;
    const maxWait = Math.max(0, ...overview.priorityQueue.filter((b) => b.count).map((b) => b.oldestMinutes));
    const rawBudgetPct =
      overview.monthlyBudget > 0 ? Math.round((overview.monthlySpend / overview.monthlyBudget) * 100) : 0;
    const metricRows: S.StatRow[] = [
      ["Running", String(overview.running), S.plural(workloads.length, "workload") + " total", "positive"],
      [
        "Queued",
        String(overview.queued),
        overview.queued ? `Oldest wait ${waited(maxWait)}` : "Queue clear",
        overview.queued ? "warning" : "neutral",
      ],
      [
        "Completion rate",
        overview.successRate === undefined ? "—" : `${Math.round(overview.successRate)}%`,
        terminal ? `${completed} of ${terminal} finished jobs` : "No finished workloads",
        "neutral",
      ],
      [
        "Fleet utilization",
        fleetAvailable ? `${overview.fleetUtilization}%` : "Restricted",
        fleetAvailable ? "Average across cells" : "Fleet inventory is restricted",
        "accent",
      ],
      [
        "Budgeted spend",
        overview.monthlyBudget > 0 ? formatMoney(overview.monthlySpend) : "No budget",
        overview.monthlyBudget > 0
          ? `${rawBudgetPct}% of ${formatMoney(overview.monthlyBudget)}`
          : fleetAvailable
            ? "See Fleet · cell cost still accrues"
            : "No budget set · cell cost still accrues",
        rawBudgetPct > 90 ? "critical" : "neutral",
      ],
    ];
    return {
      active,
      maxQueue: Math.max(0, ...overview.queueTrend.flatMap((p) => [p.submitted, p.admitted])),
      recent: groupActivity(auditEvents.slice(0, 8)),
      metricRows,
    };
  }, [auditEvents, fleetAvailable, overview, workloads]);

  const hasResources = fleetAvailable && overview.fleetBreakdown.length > 0;
  return (
    <div className="page-stack operations">
      <S.PageHeading
        title="Operations overview"
        actions={
          overview.alerts.length === 0 && (
            <span className="ops-clear">
              <Ic.CircleCheck size={16} />
              No active alerts
            </span>
          )
        }
      />
      {S.statGrid(view.metricRows, "ops-summary", "Operations metrics")}
      {overview.alerts.length > 0 && (
        <section aria-label="Needs attention" className="ops-alerts">
          {overview.alerts.map((a) => (
            <div className={`alert-item alert-${a.severity}`} key={a.id}>
              <span className="alert-icon" aria-hidden="true">
                {S.ico(a.severity === "critical" ? Ic.CircleX : Ic.AlertTriangle, 16)}
              </span>
              <span>
                <strong>{a.title}</strong> {a.detail}
              </span>
            </div>
          ))}
        </section>
      )}
      {mergedReclaims.length > 0 && (
        <S.RegionPanel
          ariaLabel="Active reclaims"
          title="Active reclaims"
          subtitle="Graceful checkpoint countdowns returning borrowed capacity to guaranteed owners"
          actions={<span className="alert-count">{mergedReclaims.length}</span>}
        >
          <div className="reclaim-strip-list">
            {mergedReclaims.map((r) =>
              S.rb(
                <>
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
                </>,
                () => onOpenWorkload(r.workloadId),
                "reclaim-overview-row",
                { key: r.workloadId },
              ),
            )}
          </div>
        </S.RegionPanel>
      )}

      <div className={S.cx("ops-resources", hasResources && "ops-split")}>
        {hasResources && (
          <S.Panel
            title="Fleet capacity"
            subtitle="Allocated resources and pending demand"
            actions={onShowFleet && S.uiBtn(null, "View fleet", onShowFleet, "text", { after: Ic.ArrowRight })}
          >
            <table className="ops-table ops-capacity">
              <thead>
                <tr>
                  <th>Resource</th>
                  <th>Allocated</th>
                  <th>Used / total</th>
                  <th>Pending</th>
                </tr>
              </thead>
              <tbody>
                {overview.fleetBreakdown.map((r) => {
                  const used = percent(r.used, r.total);
                  return (
                    <tr key={r.resource}>
                      <th scope="row">{r.resource}</th>
                      <td>
                        <div className="ops-allocation">
                          {r.total > 0 && S.progress(used, `${r.resource} utilization`, used > 85 ? "amber" : "accent")}
                          <span>{r.total > 0 ? used + "%" : S.DASH}</span>
                        </div>
                      </td>
                      <td>
                        {r.used.toLocaleString()} / {r.total.toLocaleString()}
                      </td>
                      <td>{r.pending.toLocaleString()}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </S.Panel>
        )}
        <S.Panel
          className="ops-queue"
          title="Queue by priority"
          subtitle={
            view.maxQueue ? (
              "Submissions and admissions over the last 24 hours"
            ) : overview.queueTrend.length ? (
              <>
                <span>No submission or admission activity</span> in the last 24 hours
              </>
            ) : (
              "Activity history unavailable"
            )
          }
          actions={
            !view.active.length && S.uiBtn(null, "View workloads", onShowWorkloads, "text", { after: Ic.ArrowRight })
          }
        >
          {overview.priorityQueue.length ? (
            <table className="ops-table ops-priorities">
              <thead>
                <tr>
                  <th>Priority</th>
                  <th>Queued</th>
                  <th>Oldest wait</th>
                </tr>
              </thead>
              <tbody>
                {overview.priorityQueue.map((b) => (
                  <tr key={b.priority}>
                    <th scope="row">{S.badge(b.priority, b.priority, false, false)}</th>
                    <td>{b.count}</td>
                    <td>{b.count ? waited(b.oldestMinutes) : S.DASH}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="ops-note">Nothing is queued</p>
          )}
          {view.maxQueue > 0 && (
            <div className="queue-chart" aria-label="Submission and admission activity chart">
              <div className="chart-legend">
                <span>
                  <i className="legend-box legend-queued" /> Submitted
                </span>
                <span>
                  <i className="legend-box legend-admitted" /> Admitted
                </span>
              </div>
              <div
                className="bar-chart"
                style={{ gridTemplateColumns: `repeat(${overview.queueTrend.length},minmax(0,1fr))` }}
              >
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
          )}
        </S.Panel>
        {fleetAvailable && !hasResources && <p className="ops-note">No fleet capacity registered</p>}
      </div>

      {view.active.length > 0 && (
        <S.RegionPanel
          cls="active-workloads-panel"
          ariaLabel="Active workloads"
          title={`Active workloads (${view.active.length})`}
          subtitle={view.active.length > 5 ? "Showing five, with queued workloads last" : undefined}
          actions={S.uiBtn(null, "All workloads", onShowWorkloads, "text", { after: Ic.ArrowRight })}
        >
          <div className="compact-workload-list">
            <div className="ops-workload-labels" aria-hidden="true">
              <span>Workload</span>
              <span>Owner</span>
              <span>State</span>
              <span>Cell or request</span>
              <span>Submitted</span>
            </div>
            {view.active.slice(0, 5).map((w) =>
              S.rb(
                <>
                  <span className="workload-primary">
                    <strong>{w.name}</strong>
                    <small title={w.id}>{w.id.length > 18 ? `${w.id.slice(0, 8)}…${w.id.slice(-6)}` : w.id}</small>
                  </span>
                  <span className="ops-owner">{w.user}</span>
                  <span className="mini-progress">
                    {S.badge(w.status, w.status)}
                    {w.progress !== undefined && <small>{w.progress}%</small>}
                  </span>
                  <span className="ops-placement" title={w.queueReason}>
                    {w.cell ||
                      (w.resources.accelerator
                        ? formatAcceleratorRequest(
                            w.resources.accelerator,
                            w.resources.acceleratorCount,
                            w.resources.replicas,
                          )
                        : `${w.resources.cpu} CPU`)}
                  </span>
                  <time dateTime={w.submittedAt} title={w.submittedAt}>
                    {formatRelativeTime(w.submittedAt)}
                  </time>
                  {S.ico(Ic.ChevronRight, 16)}
                </>,
                () => onOpenWorkload(w.id),
                "compact-workload",
                { key: w.id },
              ),
            )}
          </div>
        </S.RegionPanel>
      )}

      <S.Panel
        className="activity-panel"
        title="Recent activity"
        actions={onShowAudit && S.uiBtn(null, "All events", onShowAudit, "text", { after: Ic.ArrowRight })}
      >
        {view.recent.length ? (
          view.recent.map((events) => (
            <ActivityRow key={events[0].id} events={events} onOpenWorkload={onOpenWorkload} />
          ))
        ) : (
          <p className="ops-note">No recent events in this project.</p>
        )}
      </S.Panel>
    </div>
  );
}
