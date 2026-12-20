// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import "../styles/overview.css";
import * as Ic from "lucide-react";
import { useMemo, useState, type CSSProperties } from "react";

import { ReclaimBadge } from "../components/ReclaimBanner";
import * as S from "../components/ui";
import { formatMoney, formatRelativeTime, percent } from "../lib/format";
import type * as T from "../types";

interface OverviewPageProps {
  overview: T.OverviewData;
  workloads: T.WorkloadSummary[];
  /** Per-cell inventory. When absent the chip map groups chips by accelerator type from `overview.fleetBreakdown`. */
  cells?: T.Cell[];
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
    ? "-"
    : m >= 1440
      ? `${Math.floor(m / 1440)}d ${Math.floor((m % 1440) / 60)}h`
      : m < 60
        ? `${m}m`
        : `${Math.floor(m / 60)}h ${m % 60}m`;

// ---- Fleet chip map ----

type ChipState = "running" | "waiting" | "preempted" | "failed" | "idle";
const CHIP_STATES: ReadonlyArray<readonly [ChipState, string]> = [
  ["running", "Running"],
  ["waiting", "Waiting or reserved"],
  ["preempted", "Preempting"],
  ["failed", "Unavailable"],
  ["idle", "Idle"],
];
const HOLDER_STATE: Partial<Record<T.WorkloadStatus, ChipState>> = {
  running: "running",
  checkpointing: "running",
  planning: "waiting",
  provisioning: "waiting",
  preempting: "preempted",
};
const ACCELERATOR = /\b(tpu|gpu|v\d+[a-z]*|[ahl]\d{2,3})\b/i;
// Above this many chips one square stands for several chips, so a large pool still fits.
const MAX_SQUARES = 256;

interface ChipRun {
  state: ChipState;
  count: number;
  who: string | null;
  label: string;
}
interface MapCell {
  key: string;
  name: string;
  shape: string;
  mono: boolean;
  total: number;
  used: number;
  runs: ChipRun[];
  bar: boolean;
}
interface Holder {
  name: string;
  state: ChipState;
  count: number;
}

const clampBusy = (used: number, total: number) => Math.min(Math.max(used, 0), total);

// The API reports how many chips a cell has in use, not which chip each workload holds.
// So busy chips are allocated proportionally: workloads placed on the cell claim chips in
// list order by their requested chip count, and busy chips left over belong to work
// outside this view (another project, a warm pool). Idle chips on an unhealthy cell are
// drawn as unavailable.
function chipRuns(total: number, used: number, holders: Holder[], unhealthy: boolean): ChipRun[] {
  const busy = clampBusy(used, total);
  const runs: ChipRun[] = [];
  let left = busy;
  for (const h of holders) {
    const n = Math.min(h.count, left);
    if (n <= 0) continue;
    const verb = CHIP_STATES.find(([s]) => s === h.state)![1].toLowerCase();
    runs.push({ state: h.state, count: n, who: h.name, label: `${h.name}: ${S.plural(n, "chip")} ${verb}` });
    left -= n;
  }
  if (left > 0) runs.push({ state: "running", count: left, who: null, label: `${S.plural(left, "chip")} busy` });
  const free = total - busy;
  if (free > 0)
    runs.push(
      unhealthy
        ? { state: "failed", count: free, who: null, label: `${S.plural(free, "chip")} unavailable` }
        : { state: "idle", count: free, who: null, label: `${S.plural(free, "chip")} idle` },
    );
  return runs;
}

const sameName = (a?: string, b?: string) => (a ?? "").trim().toLowerCase() === (b ?? "").trim().toLowerCase();

function buildChipMap(
  cells: T.Cell[] | undefined,
  breakdown: T.OverviewData["fleetBreakdown"],
  workloads: T.WorkloadSummary[],
): MapCell[] {
  const holders = (match: (w: T.WorkloadSummary) => boolean): Holder[] =>
    workloads.flatMap((w) => {
      const state = HOLDER_STATE[w.status];
      return state && w.cell && match(w) ? [{ name: w.name, state, count: w.resources.acceleratorCount ?? 0 }] : [];
    });
  if (cells?.length)
    return cells.flatMap((c): MapCell[] => {
      const accel = c.resources.filter((r) => ACCELERATOR.test(r.name) && r.total > 0);
      const unhealthy = c.status === "degraded" || c.status === "maintenance";
      if (!accel.length) {
        // No chip count on this cell: a plain utilization bar stands in for the grid.
        const r = c.resources.find((x) => x.total > 0);
        return r
          ? [{ key: c.id, name: c.name, shape: r.name, mono: true, total: r.total, used: r.used, runs: [], bar: true }]
          : [];
      }
      return accel.map((r) => ({
        key: `${c.id}:${r.name}`,
        name: c.name,
        shape: accel.length === 1 && c.acceleratorType ? c.acceleratorType : r.name,
        mono: true,
        total: r.total,
        used: r.used,
        bar: false,
        runs: chipRuns(
          r.total,
          r.used,
          holders((w) => w.cell === c.name && (accel.length === 1 || sameName(w.resources.accelerator, r.name))),
          unhealthy,
        ),
      }));
    });
  return breakdown
    .filter((r) => r.total > 0)
    .map((r) => {
      const bar = !ACCELERATOR.test(r.resource);
      return {
        key: r.resource,
        name: r.resource,
        shape: bar ? "" : S.plural(r.total, "chip"),
        mono: false,
        total: r.total,
        used: r.used,
        bar,
        runs: bar
          ? []
          : chipRuns(
              r.total,
              r.used,
              holders((w) => sameName(w.resources.accelerator, r.resource)),
              false,
            ),
      };
    });
}

function ChipCell({ cell }: { cell: MapCell }) {
  const [hover, setHover] = useState<string | null>(null);
  const busy = clampBusy(cell.used, cell.total);
  const unit = Math.max(1, Math.ceil(cell.total / MAX_SQUARES));
  const squares = useMemo(() => {
    // Cumulative rounding keeps the square count equal to total / unit.
    const out: number[] = [];
    let acc = 0;
    let prev = 0;
    cell.runs.forEach((r, i) => {
      acc += r.count;
      const end = Math.round(acc / unit);
      for (let k = prev; k < end; k++) out.push(i);
      prev = Math.max(prev, end);
    });
    return out;
  }, [cell.runs, unit]);
  const title = cell.shape ? `${cell.name} ${cell.shape}` : cell.name;
  const label = (
    <div className="chip-cell-label">
      <span className={S.cx("chip-cell-name", cell.mono && "monospace")}>{cell.name}</span>
      {cell.shape && <span className={S.cx("chip-cell-shape", cell.mono && "monospace")}>{cell.shape}</span>}
      <span className="chip-cell-count">
        {busy.toLocaleString()} of {cell.total.toLocaleString()} busy
      </span>
    </div>
  );
  if (cell.bar)
    return (
      <li className="chip-cell chip-cell-bar">
        {label}
        {S.progress(percent(busy, cell.total), `${title} utilization`, "accent")}
      </li>
    );
  const named = [...new Set(cell.runs.flatMap((r) => (r.who ? [r.who] : [])))];
  const caption =
    hover ?? (named.length ? named.join(", ") : busy ? "No workload in this view" : "Nothing placed here");
  const len = squares.length;
  const cols = len <= 8 ? Math.max(len, 1) : len <= 64 ? 8 : len <= 128 ? 16 : 32;
  return (
    <li className="chip-cell" style={{ "--chip-cols": cols } as CSSProperties}>
      {label}
      <div
        className="chip-grid"
        role="img"
        tabIndex={0}
        aria-label={`${title}: ${busy} of ${cell.total} chips busy. ${cell.runs.map((r) => r.label).join(". ")}.`}
        onMouseOver={(e) => {
          const run = (e.target as HTMLElement).dataset.run;
          setHover(run === undefined ? null : cell.runs[Number(run)].label);
        }}
        onMouseLeave={() => setHover(null)}
      >
        {squares.map((run, k) => (
          <span key={k} className={`chip chip-${cell.runs[run].state}`} data-run={run} title={cell.runs[run].label} />
        ))}
      </div>
      <p className="chip-cell-caption" aria-hidden="true">
        {caption}
        {unit > 1 && <span> (one square is {unit} chips)</span>}
      </p>
    </li>
  );
}

function FleetChipMap({ map }: { map: MapCell[] }) {
  const present = new Set(map.flatMap((c) => c.runs.map((r) => r.state)));
  return (
    <div className="chip-map-wrap">
      <ul className="chip-map" aria-label="Fleet chip map">
        {map.map((c) => (
          <ChipCell key={c.key} cell={c} />
        ))}
      </ul>
      {present.size > 0 && (
        <ul className="chip-legend" aria-label="Chip states">
          {CHIP_STATES.filter(([s]) => present.has(s)).map(([s, l]) => (
            <li key={s}>
              <span className={`chip chip-${s}`} aria-hidden="true" />
              {l}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

// ---- Reclaims and activity ----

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
            {events.length} uploads <Ic.ChevronDown size={13} aria-hidden="true" />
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

const total = (label: string, value: string, note?: string) => (
  <span className="ops-total" key={label}>
    <span className="ops-total-label">{label}</span>
    <span className="ops-total-value">{value}</span>
    {note && <span className="ops-total-note">{note}</span>}
  </span>
);

const placement = (w: T.WorkloadSummary) => {
  const r = w.resources;
  if (w.cell) return w.cell;
  if (!r.accelerator) return r.acceleratorCount ? S.plural(r.acceleratorCount, "chip") : `${r.cpu} CPU`;
  return r.replicas > 1 ? `${r.replicas} x ${r.accelerator}` : r.accelerator;
};

export function OverviewPage({
  overview,
  workloads,
  cells,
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

  const map = useMemo(
    () => (fleetAvailable ? buildChipMap(cells, overview.fleetBreakdown, workloads) : []),
    [cells, fleetAvailable, overview.fleetBreakdown, workloads],
  );

  const view = useMemo(() => {
    const active = workloads
      .filter((w) => !TERMINAL.has(w.status))
      .sort((a, b) => Number(a.status === "queued") - Number(b.status === "queued"));
    const maxWait = Math.max(0, ...overview.priorityQueue.filter((b) => b.count).map((b) => b.oldestMinutes));
    const budgetPct =
      overview.monthlyBudget > 0 ? Math.round((overview.monthlySpend / overview.monthlyBudget) * 100) : 0;
    const chipCells = map.filter((c) => !c.bar);
    const chipTotal = chipCells.reduce((n, c) => n + c.total, 0);
    const chipBusy = chipCells.reduce((n, c) => n + clampBusy(c.used, c.total), 0);
    const preempting = workloads.filter((w) => w.status === "preempting").length;
    const totals = [
      !fleetAvailable
        ? total("Fleet utilization", "Restricted", "Fleet inventory is restricted")
        : chipTotal > 0
          ? total("Chips busy", `${chipBusy.toLocaleString()} of ${chipTotal.toLocaleString()}`)
          : total("Fleet utilization", `${overview.fleetUtilization}%`),
      total("Running", String(overview.running)),
      total("Waiting", String(overview.queued), overview.queued ? `oldest ${waited(maxWait)}` : undefined),
      preempting > 0 && total("Preempting", String(preempting)),
      overview.successRate !== undefined && total("Completion rate", `${Math.round(overview.successRate)}%`),
      overview.monthlyBudget > 0
        ? total(
            "Budgeted spend",
            formatMoney(overview.monthlySpend),
            `${budgetPct}% of ${formatMoney(overview.monthlyBudget)}`,
          )
        : total("Budgeted spend", "No budget", "cell cost still accrues"),
    ];
    return {
      active,
      overBudget: budgetPct > 90,
      maxQueue: Math.max(0, ...overview.queueTrend.flatMap((p) => [p.submitted, p.admitted])),
      recent: groupActivity(auditEvents.slice(0, 8)),
      totals,
    };
  }, [auditEvents, fleetAvailable, map, overview, workloads]);

  const totals = (
    <section className={S.cx("ops-totals", view.overBudget && "ops-totals-over")} aria-label="Operations metrics">
      {view.totals}
    </section>
  );

  const queue = (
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
  );

  return (
    <div className="page-stack operations">
      <S.PageHeading
        title="Operations overview"
        actions={
          overview.alerts.length === 0 && (
            <span className="ops-clear">
              <Ic.CircleCheck size={16} aria-hidden="true" />
              No active alerts
            </span>
          )
        }
      />

      {map.length > 0 ? (
        <div className="ops-resources ops-split">
          <S.Panel
            className="ops-capacity-map"
            title="Fleet capacity"
            actions={onShowFleet && S.uiBtn(null, "View fleet", onShowFleet, "text", { after: Ic.ArrowRight })}
          >
            <FleetChipMap map={map} />
            {totals}
          </S.Panel>
          {queue}
        </div>
      ) : (
        <>
          {totals}
          {fleetAvailable && (
            <p className="ops-note ops-note-standalone">
              No fleet capacity is registered yet. Attach a TPU or GPU cell from Fleet to see it here.
            </p>
          )}
          {queue}
        </>
      )}

      {overview.alerts.length > 0 && (
        <section aria-label="Needs attention" className="ops-attention">
          <h2>Needs attention</h2>
          <ul>
            {overview.alerts.map((a) => (
              <li className={`ops-attention-item ops-attention-${a.severity}`} key={a.id}>
                {S.ico(a.severity === "critical" ? Ic.CircleX : Ic.AlertTriangle, 16, "ops-attention-icon")}
                <span className="ops-attention-text">
                  <strong>{a.title}</strong>
                  <span>{a.detail}</span>
                </span>
                <time dateTime={a.timestamp} title={a.timestamp}>
                  {formatRelativeTime(a.timestamp)}
                </time>
              </li>
            ))}
          </ul>
        </section>
      )}

      {mergedReclaims.length > 0 && (
        <S.RegionPanel
          ariaLabel="Active reclaims"
          title={`Active reclaims (${mergedReclaims.length})`}
          subtitle="Borrowed capacity returning to its guaranteed owner after a checkpoint"
        >
          <div className="reclaim-strip-list">
            {mergedReclaims.map((r) =>
              S.rb(
                <>
                  <span className="reclaim-strip-identity">
                    <strong>{r.label}</strong>
                    <small className="ops-reclaim-meta">
                      <span className="monospace">{r.workloadId}</span>
                      <span>
                        Owner <span className="monospace">{r.owner}</span>
                      </span>
                      {r.requestedBy && (
                        <span>
                          Requested by <span className="monospace">{r.requestedBy}</span>
                        </span>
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

      {view.active.length > 0 && (
        <S.RegionPanel
          cls="active-workloads-panel"
          ariaLabel="Active workloads"
          title={`Running now (${view.active.length})`}
          subtitle={view.active.length > 5 ? "Showing five; queued workloads are listed last" : undefined}
          actions={S.uiBtn(null, "All workloads", onShowWorkloads, "text", { after: Ic.ArrowRight })}
        >
          <div className="compact-workload-list">
            <div className="ops-workload-labels" aria-hidden="true">
              <span>Workload</span>
              <span>Owner</span>
              <span>Status</span>
              <span>Cell or request</span>
              <span>Submitted</span>
            </div>
            {view.active.slice(0, 5).map((w) =>
              S.rb(
                <>
                  <span className="workload-primary">
                    <strong>{w.name}</strong>
                    <small className="monospace" title={w.id}>
                      {w.id.length > 18 ? `${w.id.slice(0, 8)}…${w.id.slice(-6)}` : w.id}
                    </small>
                  </span>
                  <span className="ops-owner">{w.user}</span>
                  <span className="mini-progress">
                    {S.badge(w.status, w.status)}
                    {w.progress !== undefined && <small>{w.progress}%</small>}
                  </span>
                  <span className="ops-placement" title={w.queueReason}>
                    {placement(w)}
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
