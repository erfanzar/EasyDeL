// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import "../styles/overview.css";
import * as Ic from "lucide-react";
import { useMemo, useState, type CSSProperties } from "react";

import { OUTCOME_WINDOW_DAYS } from "../api/client";
import { ReclaimBadge } from "../components/ReclaimBanner";
import * as S from "../components/ui";
import {
  formatDurationSeconds,
  formatHardware,
  formatMoney,
  formatRelativeTime,
  formatShape,
  percent,
} from "../lib/format";
import { cellFailureSummary, cellStateLabel, eventLabel } from "../lib/status";
import type * as T from "../types";
import {
  activityDetail,
  flipTitle,
  groupActivity,
  groupSeverity,
  latestPerTarget,
  logAttempt,
  type ActivityGroup,
} from "./overviewActivity";

interface OverviewPageProps {
  overview: T.OverviewData;
  workloads: T.WorkloadSummary[];
  /** Per-cell inventory. When absent the chip map groups chips by accelerator type from `overview.fleetBreakdown`. */
  cells?: T.Cell[];
  /** Names the cell behind a lease in recent activity. */
  leases?: T.CapacityLease[];
  auditEvents?: T.AuditEvent[];
  activeReclaims?: T.ActiveReclaim[];
  loadGovernanceSummary?: (signal: AbortSignal) => Promise<T.GovernanceSummary | null>;
  refreshRevision?: number;
  onOpenWorkload: (id: string) => void;
  onShowWorkloads: () => void;
  onShowFleet?: () => void;
  onShowAudit?: () => void;
  onShowBudgets?: () => void;
  fleetAvailable: boolean;
}

const TERMINAL = new Set(["completed", "failed", "cancelled"]);

const waited = (minutes: number) => formatDurationSeconds(minutes * 60);
/** Capitalise prose; a single word is a project or workload name and keeps its spelling. */
const sentence = (text: string) => (text.includes(" ") ? text.charAt(0).toUpperCase() + text.slice(1) : text);

// ---- Fleet chip map ----

type ChipState = "running" | "waiting" | "preempted" | "starting" | "failed" | "idle";
const CHIP_STATES: ReadonlyArray<readonly [ChipState, string]> = [
  ["running", "Running"],
  ["waiting", "Waiting or reserved"],
  ["preempted", "Preempting"],
  ["starting", "Cell starting"],
  ["failed", "Unavailable"],
  ["idle", "Free"],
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
  /** Only a ready cell can take work, so chips not in use elsewhere are unavailable rather than free. */
  ready: boolean;
  runs: ChipRun[];
  bar: boolean;
}
interface Holder {
  name: string;
  state: ChipState;
  count: number;
}

/** An empty cell being deleted is a request that ended, not chips anyone can wait for. */
const isLeaving = (c: T.Cell) => c.status === "deleting" && c.resources.every((r) => r.used === 0);

const clampBusy = (used: number, total: number) => Math.min(Math.max(used, 0), total);

function chipCounts(cells: MapCell[]) {
  const counts = { busy: 0, free: 0, unavailable: 0 };
  for (const c of cells) {
    const busy = clampBusy(c.used, c.total);
    counts.busy += busy;
    counts[c.ready ? "free" : "unavailable"] += c.total - busy;
  }
  return counts;
}

// The API reports how many chips a cell has in use, not which chip each workload holds.
// So busy chips are allocated proportionally: workloads placed on the cell claim chips in
// list order by their requested chip count, and busy chips left over belong to work
// outside this view (another project, a warm pool). `rest` is what the other chips are.
function chipRuns(
  total: number,
  used: number,
  holders: Holder[],
  rest: "idle" | "starting" | "failed" = "idle",
): ChipRun[] {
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
  const others = total - busy;
  const word = { idle: "free", starting: "unavailable while the cell starts", failed: "unavailable" }[rest];
  if (others > 0) runs.push({ state: rest, count: others, who: null, label: `${S.plural(others, "chip")} ${word}` });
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
      return state && w.cell && match(w)
        ? [{ name: w.name, state, count: formatHardware(w.resources).chips ?? 0 }]
        : [];
    });
  if (cells?.length)
    return cells.flatMap((c): MapCell[] => {
      if (isLeaving(c)) return [];
      const accel = c.resources.filter((r) => ACCELERATOR.test(r.name) && r.total > 0);
      const ready = c.status === "healthy";
      if (!accel.length) {
        // No chip count on this cell: a plain utilization bar stands in for the grid.
        const r = c.resources.find((x) => x.total > 0);
        return r
          ? [
              {
                key: c.id,
                name: c.name,
                shape: r.name,
                mono: true,
                total: r.total,
                used: r.used,
                ready,
                runs: [],
                bar: true,
              },
            ]
          : [];
      }
      return accel.map((r) => ({
        key: `${c.id}:${r.name}`,
        name: c.name,
        shape: accel.length === 1 && c.acceleratorType ? formatShape(c.acceleratorType, c.workers) : r.name,
        mono: true,
        total: r.total,
        used: r.used,
        ready,
        bar: false,
        runs: chipRuns(
          r.total,
          r.used,
          holders((w) => w.cell === c.name && (accel.length === 1 || sameName(w.resources.accelerator, r.name))),
          ready ? "idle" : c.status === "starting" ? "starting" : "failed",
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
        ready: true,
        bar,
        runs: bar
          ? []
          : chipRuns(
              r.total,
              r.used,
              holders((w) => sameName(w.resources.accelerator, r.resource)),
            ),
      };
    });
}

function ChipCell({ cell }: { cell: MapCell }) {
  const [hover, setHover] = useState<string | null>(null);
  const counts = chipCounts([cell]);
  const { busy } = counts;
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
        {(cell.ready ? (["busy", "free"] as const) : (["busy", "unavailable"] as const))
          .map((k) => `${counts[k].toLocaleString()} ${k}`)
          .join(", ")}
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
        aria-label={`${title}, ${S.plural(cell.total, "chip")}. ${cell.runs.map((r) => r.label).join(". ")}.`}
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

function FleetChipMap({ map, leaving }: { map: MapCell[]; leaving: T.Cell[] }) {
  const present = new Set(map.flatMap((c) => c.runs.map((r) => r.state)));
  return (
    <div className="chip-map-wrap">
      {map.length > 0 && (
        <ul className="chip-map" aria-label="Fleet chip map">
          {map.map((c) => (
            <ChipCell key={c.key} cell={c} />
          ))}
        </ul>
      )}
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
      {leaving.length > 0 && (
        <section className="chip-leaving" aria-label="Cells being deleted">
          <h3>Being deleted, not counted as chips</h3>
          <ul>
            {leaving.map((c) => (
              <li key={c.id}>
                <div className="chip-cell-label">
                  <span className="chip-cell-name monospace">{c.name}</span>
                  {c.acceleratorType && (
                    <span className="chip-cell-shape monospace">{formatShape(c.acceleratorType, c.workers)}</span>
                  )}
                </div>
                <p>{[`${cellStateLabel(c)}.`, cellFailureSummary(c)].filter(Boolean).join(" ")}</p>
              </li>
            ))}
          </ul>
        </section>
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

const RECENT_ROWS = 8;
// A lease can flip hundreds of times; the audit page has the rest.
const MAX_GROUP_ITEMS = 20;

function ActivityRow({
  group: { kind, events },
  cell,
  onOpenWorkload,
}: {
  group: ActivityGroup;
  cell?: string;
  onOpenWorkload: (id: string) => void;
}) {
  const e = events[0];
  const grouped = kind !== "event";
  const flips = kind === "flips";
  const items = kind === "uploads" ? latestPerTarget(events) : events;
  const title = flips ? flipTitle(events, cell) : grouped ? "Log uploads" : eventLabel(e.action);
  const age = (event: T.AuditEvent) => (
    <time className="activity-age" dateTime={event.timestamp} title={event.timestamp}>
      {formatRelativeTime(event.timestamp)}
    </time>
  );
  const target = (grouped && logAttempt(e.target)) || e.target;
  const detail = activityDetail(e);
  const row = (
    <>
      <span className={`activity-dot activity-${groupSeverity(events)}`} aria-hidden="true" />
      <div>
        <strong title={grouped ? undefined : e.action}>{title}</strong>
        {grouped && (
          <span className="ops-repeat">
            {S.plural(items.length, flips ? "change" : "upload")} <Ic.ChevronDown size={13} aria-hidden="true" />
          </span>
        )}
        {detail && (
          <span className="activity-detail">
            {grouped ? `Latest: ${detail}. First: ${formatRelativeTime(events.at(-1)!.timestamp)}.` : detail}
          </span>
        )}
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
      {items.slice(0, MAX_GROUP_ITEMS).map((item) => (
        <div key={item.id} className="ops-upload">
          {flips ? <span>{activityDetail(item)}</span> : <code>{item.target}</code>}
          {age(item)}
        </div>
      ))}
      {items.length > MAX_GROUP_ITEMS && (
        <div className="ops-upload">{(items.length - MAX_GROUP_ITEMS).toLocaleString()} more in audit events</div>
      )}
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

const hardware = (w: T.WorkloadSummary) => {
  const { label, chips } = formatHardware(w.resources);
  return w.resources.accelerator && chips ? `${label}, ${S.plural(chips, "chip")}` : label;
};

/** "0 running, 1 waiting", then any other active state that has workloads. */
function activeSummary(active: T.WorkloadSummary[]): string {
  const count = (...states: T.WorkloadStatus[]) => active.filter((w) => states.includes(w.status)).length;
  const others: Array<[number, string]> = [
    [count("planning", "provisioning"), "starting"],
    [count("checkpointing"), "checkpointing"],
    [count("preempting"), "preempting"],
  ];
  return [[count("running"), "running"], [count("queued"), "waiting"], ...others.filter(([n]) => n > 0)]
    .map(([n, word]) => `${n} ${word}`)
    .join(", ");
}

export function OverviewPage({
  overview,
  workloads,
  cells,
  leases,
  auditEvents = [],
  activeReclaims,
  loadGovernanceSummary,
  refreshRevision = 0,
  onOpenWorkload,
  onShowWorkloads,
  onShowFleet,
  onShowAudit,
  onShowBudgets,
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
  const leaving = fleetAvailable ? (cells ?? []).filter(isLeaving) : [];

  const view = useMemo(() => {
    const active = workloads
      .filter((w) => !TERMINAL.has(w.status))
      .sort((a, b) => Number(a.status === "queued") - Number(b.status === "queued"));
    const maxWait = Math.max(0, ...overview.priorityQueue.filter((b) => b.count).map((b) => b.oldestMinutes));
    const budgetPct =
      overview.monthlyBudget > 0 ? Math.round((overview.monthlySpend / overview.monthlyBudget) * 100) : 0;
    const chipCells = map.filter((c) => !c.bar);
    const chips = chipCounts(chipCells);
    const { outcomes, successRate } = overview;
    const finished = outcomes ? outcomes.completed + outcomes.failed : 0;
    // Rounding must not turn a failure into 100%.
    const rate =
      successRate === undefined
        ? 0
        : successRate < 100
          ? Math.min(99, Math.round(successRate))
          : Math.round(successRate);
    const preempting = workloads.filter((w) => w.status === "preempting").length;
    const totals = [
      !fleetAvailable
        ? total("Fleet utilization", "Restricted", "Fleet inventory is restricted")
        : chipCells.length > 0
          ? total(
              "Chips",
              (["busy", "free", "unavailable"] as const).map((k) => `${chips[k].toLocaleString()} ${k}`).join(", "),
            )
          : total("Fleet utilization", `${overview.fleetUtilization}%`),
      total("Running", String(overview.running)),
      total("Waiting", String(overview.queued), overview.queued ? `oldest ${waited(maxWait)}` : undefined),
      preempting > 0 && total("Preempting", String(preempting)),
      successRate !== undefined &&
        total(
          "Success rate",
          finished ? `${rate}% (${outcomes!.completed} of ${finished})` : `${rate}%`,
          `completed or failed in the last ${OUTCOME_WINDOW_DAYS} days`,
        ),
      outcomes &&
        outcomes.cancelled > 0 &&
        total("Cancelled", String(outcomes.cancelled), `in the last ${OUTCOME_WINDOW_DAYS} days`),
      overview.monthlyBudget > 0
        ? total(
            "Budget used",
            formatMoney(overview.monthlySpend),
            `${budgetPct}% of ${formatMoney(overview.monthlyBudget)}`,
          )
        : total("Budget used", "No budget", "cell cost still accrues"),
    ];
    return {
      active,
      overBudget: budgetPct > 90,
      maxQueue: Math.max(0, ...overview.queueTrend.flatMap((p) => [p.submitted, p.admitted])),
      recent: groupActivity(auditEvents).slice(0, RECENT_ROWS),
      totals,
    };
  }, [auditEvents, fleetAvailable, map, overview, workloads]);

  const leaseCells = useMemo(() => {
    const names = new Map((cells ?? []).map((c) => [c.id, c.name]));
    return new Map((leases ?? []).map((l) => [l.id, names.get(l.cell) ?? l.cell]));
  }, [cells, leases]);

  const alertAction = ({ link }: T.OverviewAlert): [string, (() => void) | undefined] => {
    if (link?.section === "fleet") return ["Review cells", onShowFleet];
    if (link?.section === "budgets") return ["Review budgets", onShowBudgets];
    const id = link?.workloadId;
    if (id) return ["Open workload", () => onOpenWorkload(id)];
    return ["Review workloads", link ? onShowWorkloads : undefined];
  };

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
        title="Overview"
        actions={
          overview.alerts.length === 0 && (
            <span className="ops-clear">
              <Ic.CircleCheck size={16} aria-hidden="true" />
              {fleetAvailable ? "No active alerts" : "No active alerts in this project"}
            </span>
          )
        }
      />

      {overview.alerts.length > 0 && (
        <section aria-label="Needs attention" className="ops-attention">
          <h2>Needs attention</h2>
          <ul>
            {overview.alerts.map((a) => {
              const [label, open] = alertAction(a);
              return (
                <li className={`ops-attention-item ops-attention-${a.severity}`} key={a.id}>
                  {S.ico(a.severity === "critical" ? Ic.CircleX : Ic.AlertTriangle, 16, "ops-attention-icon")}
                  <span className="ops-attention-text">
                    <strong>{a.title}</strong>
                    <span>{sentence(a.detail)}</span>
                  </span>
                  {/* The waiting alert already says how long in its title. */}
                  {a.timestamp && a.id !== "workloads-waiting" && (
                    <time dateTime={a.timestamp} title={a.timestamp}>
                      {formatRelativeTime(a.timestamp)}
                    </time>
                  )}
                  {open && S.tb(label, open, "ops-attention-action")}
                </li>
              );
            })}
          </ul>
        </section>
      )}

      {map.length > 0 || leaving.length > 0 ? (
        <div className="ops-resources ops-split">
          <S.Panel
            className="ops-capacity-map"
            title="Fleet capacity"
            actions={onShowFleet && S.uiBtn(null, "View fleet", onShowFleet, "text", { after: Ic.ArrowRight })}
          >
            <FleetChipMap map={map} leaving={leaving} />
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
          title={`Active workloads: ${activeSummary(view.active)}`}
          subtitle={
            view.active.length > 5 ? `Showing 5 of ${view.active.length}; queued workloads are listed last` : undefined
          }
          actions={S.uiBtn(null, "All workloads", onShowWorkloads, "text", { after: Ic.ArrowRight })}
        >
          <div className="compact-workload-list">
            <div className="ops-workload-labels" aria-hidden="true">
              <span>Workload</span>
              <span>Owner</span>
              <span>Status</span>
              <span>Hardware</span>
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
                  <span className="ops-status">{S.badge(w.status, w.status)}</span>
                  <span className="ops-placement">
                    {hardware(w)}
                    {w.cell && <small title={w.cell}>{w.cell}</small>}
                  </span>
                  <time dateTime={w.submittedAt} title={w.submittedAt}>
                    {formatRelativeTime(w.submittedAt)}
                  </time>
                  {S.ico(Ic.ChevronRight, 16)}
                  {w.queueReason && <span className="ops-reason">{sentence(w.queueReason)}</span>}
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
          view.recent.map((group) => (
            <ActivityRow
              key={group.events[0].id}
              group={group}
              cell={leaseCells.get(group.events[0].target)}
              onOpenWorkload={onOpenWorkload}
            />
          ))
        ) : (
          <p className="ops-note">No recent events in this project.</p>
        )}
      </S.Panel>
    </div>
  );
}
