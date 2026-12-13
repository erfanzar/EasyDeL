// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  GitCompareArrows,
  Globe,
  Lock,
  RefreshCw,
  Search,
  Star,
  Users,
  X,
  type LucideIcon,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type MouseEvent,
  type ReactNode,
} from "react";
import { ApiError } from "../api/client";
import { EmptyState } from "../components/EmptyState";
import { ErrorCard } from "../components/ErrorCard";
import { LoadingState } from "../components/PageState";
import { TrackingState } from "../components/TrackingState";
import {
  DataTable,
  FilterBar,
  Panel,
  SearchInput,
  useTableSort,
  type DataColumn,
  type TableSortState,
} from "../components/ui";
import { copyTextToClipboard } from "../lib/clipboard";
import { formatDateTime, formatDurationSeconds } from "../lib/format";
import { formatChartValue } from "../lib/metricGrouping";
import { usePolledResource } from "../lib/usePolledResource";
import { navigate } from "../routing";
import type * as T from "../types";

// Shared render helpers & utilities for tracking, experiment, research, and workflow pages.
export type SelectOpt = string | readonly [string, string];
export type RunSubProps = { run: T.RunDetail; revision: number; onRetry: () => void };
export type NotesProps = {
  loadNotes?: (
    targetType: "run" | "experiment",
    targetId: string,
    signal: AbortSignal,
  ) => Promise<T.CollaborationNote[]>;
  onCreateNote?: (input: T.CollaborationNoteInput) => Promise<T.CollaborationNote>;
  onDeleteNote?: (noteId: string) => Promise<void>;
  currentSubject?: string | null;
  canAdminister?: boolean;
};
export const VIS_OPTS: readonly SelectOpt[] = [
  ["team", "Team"],
  ["shared", "Shared"],
  ["private", "Private"],
];
export const UNK = <span className="unknown-value">unknown</span>;
export const DASH = <span className="muted">—</span>;

export function useQuery<R>(
  fn: (s: AbortSignal) => Promise<R>,
  deps: readonly unknown[],
  o?: { enabled?: boolean; rev?: number; pollMs?: number; keep?: boolean },
) {
  const ref = useRef(fn);
  ref.current = fn;
  const stable = useCallback((s: AbortSignal) => ref.current(s), []);
  return usePolledResource(stable, {
    enabled: o?.enabled,
    deps,
    refreshRevision: o?.rev,
    pollMs: o?.pollMs,
    keepPreviousData: o?.keep,
  });
}

export function usePatch<S extends object>(init: S | (() => S)) {
  const [st, set] = useState(init);
  const patch = useCallback(
    (n: Partial<S> | ((p: S) => Partial<S>)) => set((p) => ({ ...p, ...(typeof n === "function" ? n(p) : n) })),
    [],
  );
  return [st, patch, set] as const;
}

// Column builder: "H:c" = header+cell, "R:c" = right+cell, "A:c" = defaultSortDir asc+cell.
export function col<R>(
  key: string,
  label: ReactNode,
  render: (row: R, i: number) => ReactNode,
  spec?: string,
  sort?: true | string,
): DataColumn<R> {
  const c: DataColumn<R> = { key, label, render };
  if (spec) {
    const p = spec.slice(0, 2),
      rest = spec.slice(2);
    if (p === "H:") c.headerClassName = c.className = rest;
    else if (p === "R:") {
      c.align = "right";
      c.className = rest;
    } else if (p === "A:") {
      c.defaultSortDir = "asc";
      if (rest) c.className = rest;
    } else c.className = spec;
  }
  if (sort) c.sortKey = sort === true ? key : sort;
  return c;
}

export const fmtNum = (v: unknown, d = 3, fb = "—") =>
  typeof v === "number" && Number.isFinite(v)
    ? v.toLocaleString(undefined, { maximumFractionDigits: d })
    : v == null
      ? fb
      : String(v);
export const fmtPct = (v: number | null, d = 1, fb = "—") => (v === null ? fb : `${fmtNum(v * 100, d, fb)}%`);
export const fmtDur = (s: number | null | undefined) =>
  typeof s === "number" && Number.isFinite(s) && s >= 0 ? formatDurationSeconds(s) : "—";
export const fmtJson = (v: unknown, fb = "null"): string => {
  if (typeof v === "string") return v;
  if (v == null) return fb;
  try {
    return JSON.stringify(v);
  } catch {
    return String(v);
  }
};
export const splitCsv = (s: string) =>
  s
    .split(",")
    .map((x) => x.trim())
    .filter(Boolean);
export const plural = (n: number, s: string, p = `${s}s`) => `${n.toLocaleString()} ${n === 1 ? s : p}`;
export const toggleList = <V,>(p: V[], x: V) => (p.includes(x) ? p.filter((v) => v !== x) : [...p, x]);
export const toggleSet = <V,>(p: Set<V>, x: V) => {
  const n = new Set(p);
  if (n.has(x)) n.delete(x);
  else n.add(x);
  return n;
};
export const mkSeries = (
  key: string,
  points: T.RunSeries["points"],
  o?: { total?: number; nonfinite?: number; downsampled?: boolean },
): T.RunSeries => ({
  key,
  rank: 0,
  total: o?.total ?? points.length,
  nonfinite: o?.nonfinite ?? 0,
  downsampled: o?.downsampled ?? false,
  attempts: [],
  replayed: [],
  points,
});
export const deltaBadge = (d: number, lowerBetter: boolean, Tag: "small" | "span" = "span") => (
  <Tag
    className={`compare-delta${d === 0 ? "" : (lowerBetter ? d < 0 : d > 0) ? " compare-delta-good" : " compare-delta-bad"}`}
  >
    {d >= 0 ? "+" : ""}
    {formatChartValue(d, true)}
  </Tag>
);

type BtnO = {
  v?: "p" | "s" | "g" | "t" | "i" | "r";
  cls?: string;
  icon?: LucideIcon;
  iconR?: LucideIcon;
  size?: number;
  aria?: string;
  title?: string;
  tip?: string;
  pressed?: boolean;
  expanded?: boolean;
  dis?: boolean;
  type?: "button" | "submit";
  key?: string | number;
};
const BTN_V = {
  p: "button button-primary",
  s: "button button-secondary",
  g: "button button-ghost",
  t: "text-button",
  i: "icon-button",
  r: "",
};
export function btn(ch: ReactNode, on?: (e: MouseEvent<HTMLButtonElement>) => void, o: BtnO = {}) {
  const Icon = o.icon,
    IconR = o.iconR,
    sz = o.size ?? 12;
  return (
    <button
      key={o.key}
      type={o.type ?? "button"}
      className={[BTN_V[o.v ?? "s"], o.cls].filter(Boolean).join(" ") || undefined}
      aria-label={o.aria ?? o.tip}
      aria-pressed={o.pressed}
      aria-expanded={o.expanded}
      title={o.title ?? o.tip}
      disabled={o.dis}
      onClick={on}
    >
      {Icon && <Icon size={sz} aria-hidden="true" />}
      {ch}
      {IconR && <IconR size={sz} aria-hidden="true" />}
    </button>
  );
}
export const pb = (ch: ReactNode, on: () => void, o?: BtnO) => btn(ch, on, { v: "p", size: 14, ...o });
export const tb = (ch: ReactNode, on: () => void, cls?: string, o?: BtnO) => btn(ch, on, { v: "t", cls, ...o });
export const rb = (ch: ReactNode, on: (e: MouseEvent<HTMLButtonElement>) => void, cls?: string, o?: BtnO) =>
  btn(ch, on, { v: "r", cls, ...o });

export function sel(
  label: string,
  val: string,
  on: (v: string) => void,
  opts?: readonly SelectOpt[],
  o: { aria?: string; cls?: string; sr?: boolean; dis?: boolean; ch?: ReactNode } = {},
) {
  return (
    <label className={o.cls}>
      {o.sr ? <span className="sr-only">{label}</span> : `${label} `}
      <select aria-label={o.aria ?? label} value={val} disabled={o.dis} onChange={(e) => on(e.target.value)}>
        {opts?.map((it) => {
          const [v, tx] = typeof it === "string" ? [it, it] : it;
          return (
            <option key={v || "__all__"} value={v}>
              {tx}
            </option>
          );
        })}
        {o.ch}
      </select>
    </label>
  );
}
export const fsel = (label: string, val: string, on: (v: string) => void, opts: readonly SelectOpt[], dis?: boolean) =>
  sel(label, val, on, opts, { cls: "select-field", sr: true, dis });
export const csel = (label: string, val: string, on: (v: string) => void, opts: readonly SelectOpt[], dis?: boolean) =>
  sel(label, val, on, opts, { cls: "select-field collab-compact-select", sr: true, dis });

export const searchBox = (val: string, on: (v: string) => void, aria: string, ph: string, cls?: string) => (
  <SearchInput value={val} onChange={on} ariaLabel={aria} placeholder={ph} className={cls} />
);
export const clearSearch = (
  val: string,
  on: (v: string) => void,
  aria: string,
  clear: string,
  ph: string,
  cls = "search-field",
) => (
  <label className={cls}>
    <Search size={13} aria-hidden="true" />
    <span className="sr-only">{aria}</span>
    <input type="search" aria-label={aria} placeholder={ph} value={val} onChange={(e) => on(e.target.value)} />
    {val && rb(null, () => on(""), "search-clear", { aria: clear, icon: X })}
  </label>
);
export const emaRange = (val: number, on: (n: number) => void, aria = "EMA smoothing") => (
  <label>
    EMA smoothing{" "}
    <input
      aria-label={aria}
      type="range"
      min="0"
      max="0.99"
      step="0.01"
      value={val}
      onChange={(e) => on(Number(e.target.value))}
    />
    <output>{val.toFixed(2)}</output>
  </label>
);
export const checkBox = (aria: string, checked: boolean, on: () => void) => (
  <input type="checkbox" aria-label={aria} checked={checked} onChange={on} />
);
export const ownerPill = (owner?: string | null) => (owner ? <span className="collab-owner-pill">{owner}</span> : DASH);
export const statusPill = (tone: string, label = tone) => (
  <span className={`status-badge status-${tone}`}>
    <span className="status-dot" aria-hidden="true" />
    {label}
  </span>
);
export const refreshBtn = (aria: string, on: () => void, title?: string) =>
  rb("Refresh", on, "tracking-meta-action", { icon: RefreshCw, size: 11, aria, title });
export const empty = (title: string, detail: string) => <EmptyState title={title} detail={detail} />;

export const segmented = <V extends string>(
  aria: string,
  val: V,
  on: (v: V) => void,
  opts: ReadonlyArray<readonly [V, ReactNode]>,
  o: { cls?: string; itemCls?: string; act?: string } = {},
) => (
  <div className={o.cls ?? "segmented"} role="group" aria-label={aria}>
    {opts.map(([opt, lbl]) =>
      rb(lbl, () => on(opt), [o.itemCls, val === opt ? (o.act ?? "segment-active") : ""].filter(Boolean).join(" "), {
        key: opt,
        pressed: val === opt,
      }),
    )}
  </div>
);

export const region = (
  o: { aria?: string; cls?: string; title?: ReactNode; sub?: ReactNode; actions?: ReactNode; testId?: string },
  children: ReactNode,
) => (
  <section className={o.cls ? `panel ${o.cls}` : "panel"} aria-label={o.aria} data-testid={o.testId}>
    {(o.title || o.sub || o.actions) && (
      <div className="panel-header">
        <div>
          {o.title && (typeof o.title === "string" ? <h2>{o.title}</h2> : o.title)}
          {o.sub && (typeof o.sub === "string" ? <p>{o.sub}</p> : o.sub)}
        </div>
        {o.actions}
      </div>
    )}
    {children}
  </section>
);

export function chartCell(
  idx: string,
  title: ReactNode,
  meta: ReactNode,
  children: ReactNode,
  o: {
    cls?: string;
    aria?: string;
    as?: "article" | "section";
    key?: string;
    titleAttr?: string;
    metaCls?: string;
  } = {},
) {
  const Tag = o.as ?? "article";
  return (
    <Tag key={o.key} className={o.cls ? `run-chart-cell ${o.cls}` : "run-chart-cell"} aria-label={o.aria}>
      <div className="chart-cell-heading">
        {idx && <span className="cell-index">{idx}</span>}
        <h4 title={o.titleAttr}>{title}</h4>
        {meta !== undefined && <span className={o.metaCls}>{meta}</span>}
      </div>
      {children}
    </Tag>
  );
}

export const kvGrid = (
  cls: string,
  items: ReadonlyArray<readonly [string, ReactNode, string?]>,
  o?: { aria?: string; itemCls?: string },
) => (
  <dl className={cls} aria-label={o?.aria}>
    {items.map(([k, v, dd]) => (
      <div key={k} className={o?.itemCls}>
        <dt title={k}>{k}</dt>
        <dd className={dd}>{v}</dd>
      </div>
    ))}
  </dl>
);

export function accordionBtn(
  open: boolean,
  on: () => void,
  title: ReactNode,
  o: { count?: ReactNode; cls?: string; size?: number } = {},
) {
  const cls = o.cls ?? "metric-group-toggle",
    Icon = open ? ChevronDown : ChevronRight;
  return (
    <button type="button" className={cls} aria-expanded={open} onClick={on}>
      <Icon
        size={o.size ?? 14}
        aria-hidden="true"
        className={cls === "metric-group-toggle" ? "metric-group-chevron" : undefined}
      />
      {typeof title === "string" ? <span className="metric-group-title">{title}</span> : title}
      {o.count !== undefined && <span className="metric-group-count">{o.count}</span>}
    </button>
  );
}

export function CopyBtn(p: {
  text: string;
  label?: string;
  copied?: string;
  aria?: string;
  title?: string;
  cls?: string;
  btn?: boolean;
  size?: number;
}) {
  const [done, setDone] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(
    () => () => {
      if (timer.current !== null) clearTimeout(timer.current);
    },
    [],
  );
  const lbl = p.label ?? "Copy",
    cpy = p.copied ?? "Copied",
    a = done ? cpy : (p.aria ?? lbl);
  const copy = (e: MouseEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    void copyTextToClipboard(p.text).then((ok) => {
      if (!ok) return;
      setDone(true);
      if (timer.current !== null) clearTimeout(timer.current);
      timer.current = setTimeout(() => setDone(false), 1600);
    });
  };
  return rb(<span>{done ? cpy : lbl}</span>, copy, p.cls ?? (p.btn ? "button button-secondary" : "parsed-copy-btn"), {
    icon: done ? Check : Copy,
    size: p.size ?? 11,
    aria: a,
    title: p.title ?? a,
  });
}

export const pager = (
  offset: number,
  page: number,
  total: number,
  set: (n: number) => void,
  o: { item?: string; cls?: string; raw?: boolean } = {},
) => {
  const v = o.raw ? "r" : "s",
    s = o.item ? ` ${o.item}` : "";
  return (
    <div className={o.cls ?? "tracking-toolbar"}>
      {btn(`Previous${s}`, () => set(Math.max(0, offset - page)), { v, dis: offset <= 0 })}
      {btn(`Next${s}`, () => set(offset + page), { v, dis: offset + page >= total })}
    </div>
  );
};

export const tagList = (tags: string[], max?: number) => {
  if (!tags.length) return null;
  const shown = max ? tags.slice(0, max) : tags,
    rest = max ? tags.slice(max) : [];
  return (
    <div className="run-tags" title={tags.join(", ")}>
      {shown.map((t) => (
        <span key={t} className="run-tag" title={t}>
          {t}
        </span>
      ))}
      {rest.length > 0 && (
        <span className="run-tag run-tag-overflow" title={rest.join(", ")}>
          +{rest.length}
        </span>
      )}
    </div>
  );
};

export const sharedWithForm = (
  aria: string,
  val: string,
  onChange: (v: string) => void,
  onSave: () => void,
  busy: boolean,
) => (
  <form
    className="collab-sharing-item collab-shared-with-form"
    onSubmit={(e: FormEvent) => {
      e.preventDefault();
      onSave();
    }}
  >
    <label className="collab-inline-field">
      <span>Shared with</span>
      <input
        type="text"
        aria-label={aria}
        placeholder="alice, bob"
        value={val}
        disabled={busy}
        onChange={(e) => onChange(e.target.value)}
      />
    </label>
    {btn("Save", undefined, { type: "submit", dis: busy })}
  </form>
);

export const filterBar = (
  val: string,
  on: (v: string) => void,
  aria: string,
  ph: string,
  shown: number,
  total: number,
  controls?: ReactNode,
  before?: ReactNode,
) => (
  <FilterBar>
    <div className="filter-group">
      {before}
      {searchBox(val, on, aria, ph)}
      {controls}
    </div>
    <span className="table-count">
      {shown} of {total}
    </span>
  </FilterBar>
);

export const tbl = <R,>(
  rows: R[],
  cols: DataColumn<R>[],
  rowKey: (r: R, i: number) => string,
  o: {
    rowCls?: (r: R) => string | undefined;
    sort?: TableSortState<string>;
    onClick?: (r: R) => void;
    cls?: string;
    wrapCls?: string;
    empty?: readonly [string, string];
  } = {},
) => (
  <DataTable
    rows={rows}
    columns={cols}
    rowKey={rowKey}
    rowClassName={o.rowCls}
    sort={o.sort}
    onRowClick={o.onClick}
    className={o.cls ? `data-table ${o.cls}` : "data-table"}
    wrapClassName={o.wrapCls ?? "table-scroll"}
    emptyTitle={o.empty?.[0]}
    emptyDetail={o.empty?.[1]}
  />
);

export const refreshWarn = (
  summary: string,
  error: Error | string,
  onRetry: () => void,
  o?: { title?: string; role?: "status" | "alert" },
) => (
  <ErrorCard
    compact
    tone="warning"
    role={o?.role ?? "status"}
    title={o?.title ?? "Refresh failed"}
    summary={summary}
    error={error}
    actions={[{ label: "Retry", onClick: onRetry }]}
  />
);
export const errorPanel = (error: Error, title: string, actions: Array<{ label: string; onClick: () => void }>) => (
  <div className="page-stack">
    <Panel>
      <div className="panel-alert-wrap">
        <ErrorCard error={error} context={{ fallbackTitle: title }} actions={actions} />
      </div>
    </Panel>
  </div>
);
export const trackingGate = (
  res: { data: unknown; loading: boolean; error: Error | null },
  label: string,
  onRetry: () => void,
) =>
  res.error && !res.data ? (
    <TrackingState error={res.error} onRetry={onRetry} />
  ) : !res.data ? (
    <LoadingState label={label} />
  ) : null;

// ---------------------------------------------------------------------------
// RunsPage
// ---------------------------------------------------------------------------
interface RunsPageProps {
  loadRuns: (signal: AbortSignal) => Promise<T.RunSummary[]>;
  onOpenRun: (runId: string) => void;
  onCompareRuns?: (runIds: string[]) => void;
  loadFeed?: (signal: AbortSignal) => Promise<T.CollaborationFeedResponse>;
  onOpenExperiment?: (experimentId: string) => void;
  currentSubject?: string | null;
  refreshRevision?: number;
}

const STD_STATUS = "running finished failed crashed cancelled killed aborted unknown".split(" ");
const PRIO_TOKENS =
  "val/loss eval/loss train/loss loss/policy loss reward/mean mean_reward reward pass_rate accuracy eval return tokens_per_sec sps".split(
    " ",
  );
const NOISY_PFX = ["grad_norm/parameters/", "parameters/", "weights/", "activations/"];

export const RunStatusBadge = ({ status }: { status: string }) => statusPill(status);
export function RunVisibilityBadge({
  visibility = "team",
  sharedWith,
}: {
  visibility?: T.RunVisibility;
  sharedWith?: string[];
}) {
  const n = sharedWith?.length ?? 0;
  const [Icon, lbl, title] =
    visibility === "private"
      ? [Lock, "Private", "Private to owner and project admins"]
      : visibility === "shared"
        ? [Users, `Shared (${n})`, n ? `Shared with: ${sharedWith!.join(", ")}` : "Shared selectively"]
        : [Globe, "Team", "Visible to project team"];
  return (
    <span className={`collab-vis-badge collab-vis-${visibility}`} title={title}>
      <Icon size={10} aria-hidden="true" />
      {lbl}
    </span>
  );
}

const fin = (v: number | null | undefined, fb: number) => (typeof v === "number" && Number.isFinite(v) ? v : fb);
const fmtUpdated = (t: number) => {
  if (!Number.isFinite(t) || t <= 0) return null;
  const d = new Date(t * 1000);
  return Number.isNaN(d.getTime()) ? null : formatDateTime(d.toISOString());
};
function numericMetrics(run: T.RunSummary): Record<string, number> {
  const out: Record<string, number> = {};
  for (const src of [run.latest_metrics, run.summary])
    if (src)
      for (const [k, v] of Object.entries(src))
        if (!(k in out) && typeof v === "number" && Number.isFinite(v)) out[k] = v;
  return out;
}
const noiseTier = (k: string) => {
  const lo = k.toLowerCase();
  return NOISY_PFX.some((p) => lo.startsWith(p)) ? 2 : lo.startsWith("grad_norm/") ? 1 : 0;
};
const keyPrio = (k: string) => {
  const n = noiseTier(k);
  if (n) return PRIO_TOKENS.length + n * 100;
  const i = PRIO_TOKENS.findIndex((t) => k.toLowerCase().includes(t));
  return i >= 0 ? i : PRIO_TOKENS.length + 1;
};
const compactKey = (k: string) => {
  if (k.length <= 24) return k;
  const t = k.split("/").pop() ?? k;
  return k.includes("/") ? `…/${t.length <= 22 ? t : t.slice(-20)}` : `${k.slice(0, 22)}…`;
};
function pickTopMetrics(runs: T.RunSummary[], byRun: Map<string, Record<string, number>>): string[] {
  const counts = new Map<string, number>();
  for (const r of runs) for (const k of Object.keys(byRun.get(r.run_id) ?? {})) counts.set(k, (counts.get(k) ?? 0) + 1);
  return [...counts.entries()]
    .sort(([a, ca], [b, cb]) => {
      const dn = noiseTier(a) - noiseTier(b);
      if (dn) return dn;
      const pa = keyPrio(a),
        pb = keyPrio(b),
        ha = pa < PRIO_TOKENS.length,
        hb = pb < PRIO_TOKENS.length;
      return ha !== hb ? (ha ? -1 : 1) : cb - ca || pa - pb || a.localeCompare(b);
    })
    .slice(0, 3)
    .map(([k]) => k);
}
const topMetric = (run: T.RunSummary): [string, number] | null => {
  const e = Object.entries(numericMetrics(run));
  return e.length ? e.sort(([a], [b]) => keyPrio(a) - keyPrio(b) || a.localeCompare(b))[0] : null;
};

export function RunsPage(p: RunsPageProps) {
  const { loadRuns, onOpenRun, onCompareRuns, loadFeed, onOpenExperiment, currentSubject, refreshRevision = 0 } = p;
  const [f, patchF] = usePatch({ q: "", status: "all", researcher: "all", visibility: "all", group: "all" });
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const sort = useTableSort<string>("updated", "desc");

  const runsRes = usePolledResource(loadRuns, { refreshRevision, pollMs: 10_000 });
  const feedRes = usePolledResource(loadFeed, { enabled: Boolean(loadFeed), refreshRevision, pollMs: 10_000 });
  const runs = runsRes.data,
    feed = feedRes.error ? null : (feedRes.data ?? null);

  const meta = useMemo(() => {
    const sorted = runs ? [...runs].sort((a, b) => fin(b.updated_at, 0) - fin(a.updated_at, 0)) : [];
    const byRun = new Map<string, Record<string, number>>(),
      statuses = new Set(STD_STATUS),
      owners = new Set<string>(),
      groups = new Set<string>();
    let unassigned = false,
      hasOwner = false,
      hasGroup = false,
      running = 0;
    for (const r of sorted) {
      byRun.set(r.run_id, numericMetrics(r));
      statuses.add(r.status);
      if (r.owner) {
        owners.add(r.owner);
        hasOwner = true;
      } else unassigned = true;
      if (r.experiment) groups.add(r.experiment);
      if (r.group) {
        groups.add(r.group);
        hasGroup = true;
      }
      if (r.status === "running") running += 1;
    }
    const ownerOpts = [...owners].sort((a, b) => a.localeCompare(b));
    if (unassigned && !owners.has("unassigned")) ownerOpts.push("unassigned");
    return {
      sorted,
      byRun,
      statusOpts: [...statuses],
      ownerOpts,
      groupOpts: [...groups].sort((a, b) => a.localeCompare(b)),
      hasOwner,
      hasGroup,
      running,
    };
  }, [runs]);

  const query = f.q.trim().toLowerCase();
  const visible = useMemo(() => {
    const list = meta.sorted.filter(
      (r) =>
        (f.status === "all" || r.status === f.status) &&
        (f.researcher === "all" || (r.owner || "unassigned") === f.researcher) &&
        (f.visibility === "mine"
          ? Boolean(currentSubject && r.owner === currentSubject)
          : f.visibility === "all" || (r.visibility ?? "team") === f.visibility) &&
        (f.group === "all" || r.experiment === f.group || r.group === f.group) &&
        (!query ||
          [r.name, r.run_id, r.group ?? "", r.experiment ?? "", r.owner ?? "", ...r.tags].some((t) =>
            t.toLowerCase().includes(query),
          )),
    );
    const dir = sort.dir === "asc" ? 1 : -1;
    return list.sort((a, b) => {
      if (sort.key === "status") return a.status.localeCompare(b.status) * dir;
      if (sort.key === "name") return a.name.localeCompare(b.name) * dir;
      if (sort.key === "last_step") return ((a.last_step ?? -Infinity) - (b.last_step ?? -Infinity)) * dir;
      if (sort.key === "duration") return (fin(a.duration_s, -Infinity) - fin(b.duration_s, -Infinity)) * dir;
      if (sort.key.startsWith("metric:")) {
        const k = sort.key.slice(7),
          av = meta.byRun.get(a.run_id)?.[k],
          bv = meta.byRun.get(b.run_id)?.[k];
        return av === undefined && bv === undefined
          ? 0
          : av === undefined
            ? 1
            : bv === undefined
              ? -1
              : (av - bv) * dir;
      }
      return (fin(a.updated_at, 0) - fin(b.updated_at, 0)) * dir;
    });
  }, [meta, f.status, f.researcher, f.visibility, f.group, currentSubject, query, sort.key, sort.dir]);

  const topMetrics = useMemo(() => pickTopMetrics(visible, meta.byRun), [visible, meta.byRun]);
  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);
  const allSelected = visible.length > 0 && visible.every((r) => selectedSet.has(r.run_id));

  const columns = useMemo<DataColumn<T.RunSummary>[]>(() => {
    const toggleAll = () => {
      const ids = new Set(visible.map((r) => r.run_id));
      setSelectedIds((prev) => (allSelected ? prev.filter((id) => !ids.has(id)) : [...new Set([...prev, ...ids])]));
    };
    return [
      col(
        "sel",
        checkBox("Select all visible runs", allSelected, toggleAll),
        (r) =>
          checkBox(`Select ${r.name} for comparison`, selectedSet.has(r.run_id), () =>
            setSelectedIds((s) => toggleList(s, r.run_id)),
          ),
        "H:runs-select-col",
      ),
      col("status", "Status", (r) => <RunStatusBadge status={r.status} />, "A:", true),
      col(
        "name",
        "Name",
        (r) => (
          <>
            <div className="run-name-row">
              {r.pinned && (
                <span className="run-pinned-star" title="Pinned baseline">
                  <Star size={12} fill="currentColor" aria-hidden="true" />
                </span>
              )}
              {tb(r.name, () => onOpenRun(r.run_id), "run-name", { title: r.name })}
            </div>
            <div className="run-sub-meta">
              <small className="run-id" title={r.run_id}>
                {r.run_id}
              </small>
              {r.experiment &&
                (r.experiment_id && onOpenExperiment ? (
                  rb(r.experiment, () => onOpenExperiment(r.experiment_id!), "collab-exp-chip")
                ) : (
                  <span className="collab-exp-chip">{r.experiment}</span>
                ))}
            </div>
          </>
        ),
        "A:run-name-cell",
        true,
      ),
      ...(meta.hasOwner ? [col<T.RunSummary>("owner", "Researcher", (r) => ownerPill(r.owner))] : []),
      col("vis", "Visibility", (r) => <RunVisibilityBadge visibility={r.visibility} sharedWith={r.shared_with} />),
      col("last_step", "Last step", (r) => r.last_step?.toLocaleString() ?? UNK, "R:numeric", true),
      col("duration", "Duration", (r) => fmtDur(r.duration_s), "R:numeric nowrap", true),
      ...topMetrics.map((k) =>
        col<T.RunSummary>(
          `metric:${k}`,
          compactKey(k),
          (r) => {
            const v = meta.byRun.get(r.run_id)?.[k];
            return v !== undefined ? <span title={`${k}: ${v}`}>{formatChartValue(v, true)}</span> : DASH;
          },
          "R:numeric monospace",
          true,
        ),
      ),
      ...(meta.hasGroup ? [col<T.RunSummary>("grp", "Group", (r) => r.group ?? "—", "run-group-cell")] : []),
      col("att", "Attempts", (r) => r.attempts, "H:numeric"),
      col("keys", "Keys", (r) => r.keys_count.toLocaleString(), "H:numeric"),
      col("updated", "Updated", (r) => fmtUpdated(r.updated_at) ?? UNK, "nowrap", true),
      col("tags", "Tags", (r) => tagList(r.tags, 2), "run-tags-cell"),
    ];
  }, [allSelected, selectedSet, meta, topMetrics, onOpenRun, onOpenExperiment, visible]);

  const err = runsRes.error;
  if (err && (!runs || (err instanceof ApiError && err.status !== undefined && [401, 403, 503].includes(err.status))))
    return <TrackingState error={err} onRetry={runsRes.reload} />;
  if (!runs) return <LoadingState label="Loading runs" />;

  const visOpts: SelectOpt[] = [
    ["all", "All visibility"],
    ...(currentSubject ? [["mine", "Mine"] as const] : []),
    ...VIS_OPTS,
  ];
  const openCompare = () =>
    onCompareRuns ? onCompareRuns(selectedIds) : navigate({ section: "runs", compareIds: selectedIds });

  return (
    <div className="page-stack">
      <div className="tracking-meta">
        <span>Run tracking</span>
        <span>{plural(runs.length, "run")}</span>
        {meta.running > 0 && <span className="tracking-live-state tracking-live-active">{meta.running} running</span>}
        <span>Refresh · 10s</span>
        <span>Scope · project</span>
      </div>

      {feed &&
        (feed.active_runs.length > 0 || feed.researchers.length > 0) &&
        region(
          { aria: "Live team activity", cls: "collab-activity-strip" },
          <>
            <div className="collab-activity-head">
              <span className="collab-activity-label">Live team activity</span>
              {feed.researchers.length > 0 && (
                <div className="collab-researcher-chips" role="group" aria-label="Filter by researcher">
                  {feed.researchers.map((e) => {
                    const act = f.researcher === e.owner;
                    return rb(
                      <>
                        <span className="collab-researcher-name">{e.owner}</span>
                        <span className="collab-researcher-stat">{e.total_runs}</span>
                        {e.running_runs > 0 && <span className="collab-researcher-live">{e.running_runs} live</span>}
                      </>,
                      () => patchF({ researcher: act ? "all" : e.owner }),
                      `collab-researcher-chip${act ? " collab-researcher-chip-active" : ""}`,
                      { key: e.owner, pressed: act },
                    );
                  })}
                </div>
              )}
            </div>
            {feed.active_runs.length > 0 && (
              <div className="collab-live-runs-row">
                {feed.active_runs.slice(0, 6).map((live) => {
                  const top = topMetric(live);
                  return rb(
                    <>
                      <span className="collab-live-run-top">
                        <span className="status-dot collab-live-dot" aria-hidden="true" />
                        <strong>{live.name}</strong>
                      </span>
                      <span className="collab-live-run-meta">
                        {live.owner && <span className="collab-owner-pill">{live.owner}</span>}
                        {live.last_step !== null && <span>step {live.last_step.toLocaleString()}</span>}
                        {top && (
                          <span className="monospace collab-live-metric" title={`${top[0]}=${top[1]}`}>
                            {compactKey(top[0])}={formatChartValue(top[1], true)}
                          </span>
                        )}
                      </span>
                    </>,
                    () => onOpenRun(live.run_id),
                    "collab-live-run-card",
                    { key: live.run_id, aria: `Inspect live run ${live.name}` },
                  );
                })}
              </div>
            )}
          </>,
        )}

      {err && refreshWarn(`Refresh failed; showing last loaded runs. ${err.message}`, err, runsRes.reload)}

      {selectedIds.length >= 2 && (
        <div className="collab-compare-bar" role="region" aria-label="Compare selection">
          <span>
            <strong>{selectedIds.length}</strong> runs selected for side-by-side comparison
          </span>
          <div className="collab-compare-bar-actions">
            {btn("Clear", () => setSelectedIds([]), { v: "g" })}
            {pb(`Compare ${selectedIds.length} runs`, openCompare, { icon: GitCompareArrows })}
          </div>
        </div>
      )}

      <Panel
        title="Runs"
        subtitle="Training and evaluation, across researchers and attempts. Select 2+ runs to compare."
        className="data-panel"
      >
        {filterBar(
          f.q,
          (q) => patchF({ q }),
          "Filter runs",
          "Filter name, ID, researcher, group, or tag…",
          visible.length,
          runs.length,
          <>
            {fsel("Run status", f.status, (status) => patchF({ status }), [
              ["all", "All statuses"],
              ...meta.statusOpts,
            ])}
            {meta.ownerOpts.length > 0 &&
              fsel("Filter by researcher", f.researcher, (researcher) => patchF({ researcher }), [
                ["all", "All researchers"],
                ...meta.ownerOpts,
              ])}
            {fsel("Filter by visibility", f.visibility, (visibility) => patchF({ visibility }), visOpts)}
            {meta.groupOpts.length > 0 &&
              fsel("Filter by experiment or group", f.group, (group) => patchF({ group }), [
                ["all", "All experiments / groups"],
                ...meta.groupOpts,
              ])}
          </>,
        )}
        {tbl(visible, columns, (r) => r.run_id, {
          rowCls: (r) => (selectedSet.has(r.run_id) ? "run-row-selected" : undefined),
          sort,
          cls: "runs-table",
          empty: runs.length
            ? ["No runs match", "Change the filters to find another run."]
            : ["No runs yet", "Log your first run with eyvan.track.start() from a training or evaluation process."],
        })}
      </Panel>
    </div>
  );
}
