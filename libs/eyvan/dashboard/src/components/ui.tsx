// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import {
  useCallback,
  useId,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type FormEvent,
  type MouseEvent,
  type ReactNode,
} from "react";

import { useCopyFeedback } from "../lib/clipboard";
import { formatDateTime, formatDurationSeconds, parseCsv } from "../lib/format";
import { formatChartValue } from "../lib/metricGrouping";
import { useModalAccessibility } from "../lib/useModalAccessibility";
import { usePolledResource } from "../lib/usePolledResource";
import type * as T from "../types";
import { EmptyState } from "./EmptyState";
import { ErrorCard } from "./ErrorCard";
import { MetricCard } from "./MetricCard";
import { LoadingState } from "./PageState";
import { ProgressBar } from "./ProgressBar";
import { StatusBadge } from "./StatusBadge";
import { TrackingState } from "./TrackingState";

export const cx = (...p: Array<string | false | null | undefined>) => p.filter(Boolean).join(" ");
export const ico = (I: Ic.LucideIcon, sz = 12, cls?: string) => <I size={sz} className={cls} aria-hidden="true" />;
export const sr = (text: string) => (
  <span className="sr-only" style={{ left: 0 }}>
    {text}
  </span>
);
export const asMap = (v: unknown) =>
  v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {};
export const UNK = <span className="unknown-value">unknown</span>;
export const DASH = <span className="muted">—</span>;
export const splitCsv = parseCsv;
export const csv = (v: unknown) => parseCsv(String(v ?? ""));

export function Panel({
  title,
  subtitle,
  icon,
  actions,
  className,
  id,
  ariaLabel,
  testId,
  children,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  icon?: ReactNode;
  actions?: ReactNode;
  className?: string;
  id?: string;
  ariaLabel?: string;
  testId?: string;
  children: ReactNode;
}) {
  return (
    <section id={id} className={cx("panel", className)} aria-label={ariaLabel} data-testid={testId}>
      {(icon || title || subtitle || actions) && (
        <div className="panel-header">
          {icon}
          {(title || subtitle) && (
            <div>
              {title && (typeof title === "string" ? <h2>{title}</h2> : title)}
              {subtitle && (typeof subtitle === "string" ? <p>{subtitle}</p> : subtitle)}
            </div>
          )}
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}

export function RegionPanel(p: {
  title?: ReactNode;
  subtitle?: ReactNode;
  icon?: ReactNode;
  actions?: ReactNode;
  ariaLabel?: string;
  testId?: string;
  cls?: string;
  children: ReactNode;
}) {
  return (
    <Panel
      title={p.title}
      subtitle={p.subtitle}
      icon={p.icon}
      actions={p.actions}
      className={p.cls ?? "data-panel"}
      ariaLabel={p.ariaLabel}
      testId={p.testId}
    >
      {p.children}
    </Panel>
  );
}

export const region = (
  o: { aria?: string; cls?: string; title?: ReactNode; sub?: ReactNode; actions?: ReactNode; testId?: string },
  children: ReactNode,
) => (
  <Panel title={o.title} subtitle={o.sub} actions={o.actions} className={o.cls} ariaLabel={o.aria} testId={o.testId}>
    {children}
  </Panel>
);

export interface StatItem {
  label: string;
  value: string;
  detail: string;
  delta?: string;
  deltaTone?: "neutral" | "positive" | "warning" | "critical" | "accent";
  tone?: "neutral" | "positive" | "warning" | "critical" | "accent";
}
export type StatRow = [string, string, string, StatItem["tone"]?, string?, StatItem["deltaTone"]?];
export const stats = (rows: StatRow[]): StatItem[] =>
  rows.map(([label, value, detail, tone = "neutral", delta, deltaTone]) => ({
    label,
    value,
    detail,
    tone,
    delta,
    deltaTone,
  }));
export const statGrid = (rows: StatRow[], cls = "metric-grid", ariaLabel?: string) => (
  <section className={cls} aria-label={ariaLabel}>
    {stats(rows).map((m) => (
      <MetricCard key={m.label} {...m} />
    ))}
  </section>
);

export function SearchInput({
  value,
  onChange,
  placeholder = "Filter...",
  ariaLabel,
  className = "search-field",
  clearLabel,
  srLabel,
  iconSize = 15,
}: {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  ariaLabel?: string;
  className?: string;
  clearLabel?: string;
  srLabel?: boolean;
  iconSize?: number;
}) {
  const label = ariaLabel ?? placeholder;
  return (
    <label className={className}>
      {ico(Ic.Search, iconSize)}
      {srLabel && <span className="sr-only">{label}</span>}
      <input
        type="search"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        aria-label={label}
      />
      {clearLabel && value && (
        <button type="button" className="search-clear" aria-label={clearLabel} onClick={() => onChange("")}>
          {ico(Ic.X, 12)}
        </button>
      )}
    </label>
  );
}

export function FilterBar({ className = "table-toolbar", children }: { className?: string; children: ReactNode }) {
  return <div className={className}>{children}</div>;
}

export type SortDirection = "asc" | "desc";
export interface TableSortState<K extends string = string> {
  key: K;
  dir: SortDirection;
  toggle: (key: K, defaultDir?: SortDirection) => void;
}
export function useTableSort<K extends string>(initialKey: K, initialDir: SortDirection = "desc"): TableSortState<K> {
  const [key, setKey] = useState<K>(initialKey);
  const [dir, setDir] = useState<SortDirection>(initialDir);
  const toggle = useCallback(
    (nextKey: K, defaultDir: SortDirection = "desc") => {
      if (nextKey === key) setDir((d) => (d === "asc" ? "desc" : "asc"));
      else {
        setKey(nextKey);
        setDir(defaultDir);
      }
    },
    [key],
  );
  return useMemo(() => ({ key, dir, toggle }), [key, dir, toggle]);
}

export interface DataColumn<R> {
  key: string;
  label: ReactNode;
  align?: "left" | "right";
  className?: string;
  headerClassName?: string;
  sortKey?: string;
  defaultSortDir?: SortDirection;
  render: (row: R, index: number) => ReactNode;
}
const cellCls = (align?: "left" | "right", extra?: string) =>
  cx(align === "right" && "align-right", extra) || undefined;

export function DataTable<R>({
  rows,
  columns,
  rowKey,
  onRowClick,
  rowClassName,
  sort,
  emptyTitle,
  emptyDetail,
  className = "data-table",
  wrapClassName = "table-wrap",
  caption,
}: {
  rows: readonly R[];
  columns: readonly DataColumn<R>[];
  rowKey: (row: R, index: number) => string;
  onRowClick?: (row: R) => void;
  rowClassName?: (row: R) => string | undefined;
  sort?: TableSortState<string>;
  emptyTitle?: string;
  emptyDetail?: string;
  className?: string;
  wrapClassName?: string;
  caption?: string;
}) {
  if (rows.length === 0 && emptyTitle) return <EmptyState title={emptyTitle} detail={emptyDetail ?? ""} />;
  return (
    <div className={wrapClassName}>
      <table className={className}>
        {caption && <caption className="sr-only">{caption}</caption>}
        <thead>
          <tr>
            {columns.map((c) => {
              if (c.sortKey && sort && typeof c.label === "string") {
                const active = sort.key === c.sortKey;
                const Icon = active ? (sort.dir === "asc" ? Ic.ArrowUp : Ic.ArrowDown) : Ic.ArrowUpDown;
                return (
                  <th
                    key={c.key}
                    aria-sort={active ? (sort.dir === "asc" ? "ascending" : "descending") : "none"}
                    className={c.align === "right" ? "align-right" : undefined}
                  >
                    <button
                      type="button"
                      className={cx("sort-button", active && "sort-button-active")}
                      onClick={() => sort.toggle(c.sortKey!, c.defaultSortDir)}
                    >
                      <span>{c.label}</span>
                      {ico(Icon, 12)}
                    </button>
                  </th>
                );
              }
              return (
                <th key={c.key} className={cellCls(c.align, c.headerClassName)}>
                  {c.label}
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr
              key={rowKey(row, index)}
              className={cx(onRowClick && "clickable-row", rowClassName?.(row)) || undefined}
              onClick={onRowClick ? () => onRowClick(row) : undefined}
            >
              {columns.map((c) => (
                <td key={c.key} className={cellCls(c.align, c.className)}>
                  {c.render(row, index)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export interface TabItem<K extends string> {
  id: K;
  label: ReactNode;
  badge?: ReactNode;
  disabled?: boolean;
}
export function TabBar<K extends string>({
  tabs,
  active,
  onChange,
  ariaLabel,
  className = "detail-tabs",
  tabClassName = "tab-button",
  activeClassName = "tab-active",
}: {
  tabs: readonly TabItem<K>[];
  active: K;
  onChange: (id: K) => void;
  ariaLabel: string;
  className?: string;
  tabClassName?: string;
  activeClassName?: string;
}) {
  return (
    <div className={className} role="tablist" aria-label={ariaLabel}>
      {tabs.map((tab) => (
        <button
          key={tab.id}
          type="button"
          role="tab"
          aria-selected={active === tab.id}
          disabled={tab.disabled}
          className={cx(tabClassName, active === tab.id && activeClassName) || undefined}
          onClick={() => onChange(tab.id)}
        >
          {tab.label}
          {tab.badge}
        </button>
      ))}
    </div>
  );
}

export function Field({
  label,
  hint,
  className = "field",
  children,
}: {
  label: ReactNode;
  hint?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  if (hint) {
    return (
      <div className={className}>
        <label>
          <span>{label}</span>
          {children}
        </label>
        <small className="field-hint">{hint}</small>
      </div>
    );
  }
  return (
    <label className={className}>
      <span>{label}</span>
      {children}
    </label>
  );
}

export function FormError({ error }: { error: string | null | undefined }) {
  return error ? (
    <div className="form-error" role="alert">
      {ico(Ic.AlertCircle, 16)}
      <span>{error}</span>
    </div>
  ) : null;
}

export function ModalShell({
  open,
  title,
  subtitle,
  onClose,
  busy = false,
  className = "modal",
  bodyClassName = "modal-body",
  footerClassName = "modal-footer",
  headerExtra,
  headerAfter,
  footer,
  closeLabel,
  scrimLabel,
  ariaLabel,
  testId,
  onSubmit,
  rawBody = false,
  hideCloseButton = false,
  children,
}: {
  open: boolean;
  title: ReactNode;
  subtitle?: ReactNode;
  onClose: () => void;
  busy?: boolean;
  className?: string;
  bodyClassName?: string;
  footerClassName?: string;
  headerExtra?: ReactNode;
  headerAfter?: ReactNode;
  footer?: ReactNode;
  closeLabel?: string;
  scrimLabel?: string;
  ariaLabel?: string;
  testId?: string;
  onSubmit?: (event: FormEvent) => void;
  rawBody?: boolean;
  hideCloseButton?: boolean;
  children: ReactNode;
}) {
  const dialogRef = useModalAccessibility(open, onClose, busy);
  const titleId = useId();
  if (!open) return null;
  const fallbackLabel = typeof title === "string" ? `Close ${title}` : "Close dialog";
  const content = (
    <>
      {rawBody ? children : <div className={bodyClassName}>{children}</div>}
      {footer && <div className={footerClassName}>{footer}</div>}
    </>
  );
  return (
    <div className="modal-layer" role="presentation">
      <button
        className="modal-scrim"
        type="button"
        tabIndex={-1}
        onClick={onClose}
        disabled={busy}
        aria-label={scrimLabel ?? closeLabel ?? fallbackLabel}
      />
      <div
        className={className}
        role="dialog"
        aria-modal="true"
        aria-label={ariaLabel}
        aria-labelledby={ariaLabel ? undefined : titleId}
        data-testid={testId}
        ref={dialogRef}
      >
        <div className="modal-header">
          <div>
            <h2 id={titleId}>{title}</h2>
            {subtitle && (typeof subtitle === "string" ? <p>{subtitle}</p> : subtitle)}
          </div>
          {headerExtra}
          {!hideCloseButton && (
            <button
              className="icon-button"
              type="button"
              onClick={onClose}
              disabled={busy}
              aria-label={closeLabel ?? fallbackLabel}
            >
              <Ic.X size={18} />
            </button>
          )}
        </div>
        {headerAfter}
        {onSubmit ? <form onSubmit={onSubmit}>{content}</form> : content}
      </div>
    </div>
  );
}

// ---- Declarative primitives & hooks shared across pages and components ----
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

export function useForm<O extends Record<string, unknown>>(init: O) {
  const [val, patch, setVal] = usePatch(init);
  const setKey = useCallback(
    <K extends keyof O>(k: K) =>
      (v: O[K]) =>
        setVal((c) => ({ ...c, [k]: v })),
    [setVal],
  );
  return [val, patch, setKey, setVal] as const;
}

export function useCopied(onNotify?: (msg: string) => void, ms = 1600) {
  const { copiedKey, copy: rawCopy } = useCopyFeedback(ms);
  const copy = useCallback(
    (id: string, value: string, msg?: string) => {
      void rawCopy(value, id).then((ok) => ok && msg && onNotify?.(msg));
    },
    [onNotify, rawCopy],
  );
  return [copiedKey, copy] as const;
}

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
type ColDef<R> = [string, ReactNode, (row: R) => ReactNode, string?] | false | null | undefined;
export const cols = <R,>(defs: ColDef<R>[]): DataColumn<R>[] =>
  defs
    .filter((d): d is Exclude<ColDef<R>, false | null | undefined> => Boolean(d))
    .map(([key, label, render, className]) => ({
      key,
      label,
      render,
      className,
      headerClassName: className === "numeric" ? "numeric" : undefined,
    }));

export const fmtNum = (v: unknown, d = 3, fb = "—") =>
  typeof v === "number" && Number.isFinite(v)
    ? v.toLocaleString(undefined, { maximumFractionDigits: d })
    : v == null
      ? fb
      : String(v);
export const fmtPct = (v: number | null, d = 1, fb = "—") => (v === null ? fb : `${fmtNum(v * 100, d, fb)}%`);
export const pct = (v?: number | null, suf = "%") =>
  v != null && Number.isFinite(v) ? `${Math.round(v * 100)}${suf}` : "—";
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
    className={cx(
      "compare-delta",
      d !== 0 && ((lowerBetter ? d < 0 : d > 0) ? "compare-delta-good" : "compare-delta-bad"),
    )}
  >
    {d >= 0 ? "+" : ""}
    {formatChartValue(d, true)}
  </Tag>
);

type BtnO = {
  v?: "p" | "s" | "g" | "d" | "t" | "i" | "r";
  cls?: string;
  icon?: Ic.LucideIcon;
  iconR?: Ic.LucideIcon;
  iconCls?: string;
  size?: number;
  aria?: string;
  title?: string;
  tip?: string;
  pressed?: boolean;
  expanded?: boolean;
  dis?: boolean;
  type?: "button" | "submit";
  form?: string;
  key?: string | number;
};
const BTN_V = {
  p: "button button-primary",
  s: "button button-secondary",
  g: "button button-ghost",
  d: "button button-danger",
  t: "text-button",
  i: "icon-button",
  r: "",
};
export function btn(ch: ReactNode, on?: (e: MouseEvent<HTMLButtonElement>) => void, o: BtnO = {}) {
  const sz = o.size ?? 12;
  return (
    <button
      key={o.key}
      type={o.type ?? "button"}
      form={o.form}
      className={cx(BTN_V[o.v ?? "s"], o.cls) || undefined}
      aria-label={o.aria ?? o.tip}
      aria-pressed={o.pressed}
      aria-expanded={o.expanded}
      title={o.title ?? o.tip}
      disabled={o.dis}
      onClick={on}
    >
      {o.icon && ico(o.icon, sz, o.iconCls)}
      {ch}
      {o.iconR && ico(o.iconR, sz)}
    </button>
  );
}
export const pb = (ch: ReactNode, on?: () => void, o?: BtnO) => btn(ch, on, { v: "p", size: 14, ...o });
export const tb = (ch: ReactNode, on: () => void, cls?: string, o?: BtnO) => btn(ch, on, { v: "t", cls, ...o });
export const rb = (ch: ReactNode, on: (e: MouseEvent<HTMLButtonElement>) => void, cls?: string, o?: BtnO) =>
  btn(ch, on, { v: "r", cls, ...o });

const BTN_META = {
  primary: ["button button-primary", 13],
  "primary-sm": ["button button-primary button-small", 12],
  secondary: ["button button-secondary", 13],
  sm: ["button button-secondary button-small", 12],
  ghost: ["button button-ghost", 16],
  "ghost-sm": ["button button-ghost", 13],
  "icon-sm": ["icon-button icon-button-small", 12],
  text: ["text-button", 11],
  title: ["wf-card-title-btn", 12],
  danger: ["button inf-button-danger-quiet", 13],
  attach: ["button button-secondary button-small inf-attach-eval-btn", 12, Ic.ArrowRight],
  "attach-primary": ["button button-primary button-small", 12, Ic.ArrowRight],
  "pill-model": ["wf-pill wf-pill-model wf-pill-clickable", 10],
  "pill-flow": ["wf-pill wf-pill-flow wf-pill-clickable", 10],
} as const satisfies Record<string, readonly [string, number, Ic.LucideIcon?]>;
type UiBtnOpts = {
  key?: string;
  disabled?: boolean;
  after?: Ic.LucideIcon;
  aria?: string;
  title?: string;
  pressed?: boolean;
  cls?: string;
};
export function uiBtn(
  Icon: Ic.LucideIcon | null,
  label: ReactNode,
  onClick: () => void,
  style: keyof typeof BTN_META = "secondary",
  opts?: boolean | UiBtnOpts,
) {
  const o: UiBtnOpts = typeof opts === "boolean" ? { disabled: opts } : (opts ?? {});
  const [cls, size, defAfter] = BTN_META[style] as readonly [string, number, Ic.LucideIcon?];
  return btn(label, onClick, {
    v: "r",
    cls: cx(cls, o.cls),
    size,
    icon: Icon ?? undefined,
    iconR: o.after ?? defAfter,
    dis: o.disabled,
    aria: o.aria,
    title: o.title,
    pressed: o.pressed,
    key: o.key,
  });
}
export function spinBtn(
  label: string,
  busy: boolean,
  busyLabel: string,
  onClick: () => void,
  o?: { icon?: Ic.LucideIcon; busyIcon?: Ic.LucideIcon; cls?: string; sz?: number; disabled?: boolean },
) {
  return btn(busy ? busyLabel : label, onClick, {
    v: "r",
    cls: o?.cls ?? "button button-ghost",
    icon: busy ? (o?.busyIcon ?? o?.icon ?? Ic.RefreshCw) : (o?.icon ?? Ic.RefreshCw),
    iconCls: busy ? "spin" : undefined,
    size: o?.sz ?? 14,
    dis: o?.disabled ?? busy,
  });
}
export function submitBtn(
  label: string,
  busy: boolean,
  busyLabel?: string,
  o?:
    | "primary"
    | "secondary"
    | { kind?: "primary" | "secondary"; icon?: Ic.LucideIcon; sz?: number; disabled?: boolean; form?: string },
) {
  const cfg = typeof o === "string" ? { kind: o } : (o ?? {});
  return btn(busy && busyLabel ? busyLabel : label, undefined, {
    v: cfg.kind === "secondary" ? "s" : "p",
    type: "submit",
    form: cfg.form,
    icon: cfg.icon,
    size: cfg.sz ?? 16,
    dis: cfg.disabled ?? busy,
  });
}

const renderOpts = (opts?: readonly SelectOpt[], emptyOpt?: string) => (
  <>
    {emptyOpt !== undefined && <option value="">{emptyOpt}</option>}
    {opts?.map((it) => {
      const [v, tx] = typeof it === "string" ? [it, it] : it;
      return (
        <option key={v || "__all__"} value={v}>
          {tx}
        </option>
      );
    })}
  </>
);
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
        {renderOpts(opts)}
        {o.ch}
      </select>
    </label>
  );
}
export const fsel = (label: string, val: string, on: (v: string) => void, opts: readonly SelectOpt[], dis?: boolean) =>
  sel(label, val, on, opts, { cls: "select-field", sr: true, dis });
export const csel = (label: string, val: string, on: (v: string) => void, opts: readonly SelectOpt[], dis?: boolean) =>
  sel(label, val, on, opts, { cls: "select-field collab-compact-select", sr: true, dis });
export const srSel = (
  label: string,
  val: string,
  on: (v: string) => void,
  opts: readonly SelectOpt[],
  o: { aria?: string; disabled?: boolean; cls?: string } = {},
) => sel(label, val, on, opts, { cls: cx("select-field", o.cls), sr: true, dis: o.disabled, aria: o.aria });
export const fieldSel = (
  label: string,
  val: string,
  on: (v: string) => void,
  opts: readonly SelectOpt[],
  o: { aria?: string; empty?: string; disabled?: boolean; hint?: ReactNode } = {},
) => (
  <Field label={label} hint={o.hint}>
    <select aria-label={o.aria} value={val} disabled={o.disabled} onChange={(e) => on(e.target.value)}>
      {renderOpts(opts, o.empty)}
    </select>
  </Field>
);
export const inp = (
  label: string,
  value: string | number,
  onChange: (v: string) => void,
  o: {
    id?: string;
    aria?: string;
    ph?: string;
    hint?: ReactNode;
    type?: string;
    min?: number;
    max?: number;
    step?: string | number;
    disabled?: boolean;
    required?: boolean;
    readOnly?: boolean;
    cls?: string;
    inputMode?: "numeric" | "decimal";
    maxLength?: number;
    autoComplete?: string;
    spellCheck?: boolean;
  } = {},
) => {
  const input = (
    <input
      id={o.id}
      type={o.type}
      aria-label={o.aria}
      placeholder={o.ph}
      min={o.min}
      max={o.max}
      step={o.step}
      disabled={o.disabled}
      required={o.required}
      readOnly={o.readOnly}
      inputMode={o.inputMode}
      maxLength={o.maxLength}
      autoComplete={o.autoComplete}
      spellCheck={o.spellCheck}
      value={value}
      onChange={(e) => onChange(e.target.value)}
    />
  );
  return o.id ? (
    <div key={label} className={o.cls ?? "field"}>
      <label htmlFor={o.id}>{label}</label>
      {input}
      {o.hint && <span className="field-hint">{o.hint}</span>}
    </div>
  ) : (
    <Field key={label} label={label} hint={o.hint} className={o.cls}>
      {input}
    </Field>
  );
};
export const check = (
  label: ReactNode,
  checked: boolean,
  onChange: (v: boolean) => void,
  o: { cls?: string; disabled?: boolean; aria?: string; style?: CSSProperties } = {},
) => (
  <label className={o.cls ?? "collab-checkbox-field"} style={o.style}>
    <input
      type="checkbox"
      aria-label={o.aria}
      checked={checked}
      disabled={o.disabled}
      onChange={(e) => onChange(e.target.checked)}
    />
    <span>{label}</span>
  </label>
);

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
  <SearchInput
    value={val}
    onChange={on}
    ariaLabel={aria}
    placeholder={ph}
    className={cls}
    clearLabel={clear}
    srLabel
    iconSize={13}
  />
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
export const badge = (
  value: string,
  tone?: Parameters<typeof StatusBadge>[0]["tone"],
  chip?: boolean,
  dot?: boolean,
) => <StatusBadge value={value} tone={tone} chip={chip} dot={dot} />;
export const progress = (value: number, label: string, tone?: Parameters<typeof ProgressBar>[0]["tone"]) => (
  <ProgressBar value={value} label={label} tone={tone} />
);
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
      ? [Ic.Lock, "Private", "Private to owner and project admins"]
      : visibility === "shared"
        ? [Ic.Users, `Shared (${n})`, n ? `Shared with: ${sharedWith!.join(", ")}` : "Shared selectively"]
        : [Ic.Globe, "Team", "Visible to project team"];
  return (
    <span className={`collab-vis-badge collab-vis-${visibility}`} title={title}>
      {ico(Icon, 10)}
      {lbl}
    </span>
  );
}
export const refreshBtn = (aria: string, on: () => void, title?: string) =>
  rb("Refresh", on, "tracking-meta-action", { icon: Ic.RefreshCw, size: 11, aria, title });
export const empty = (title: string, detail: string) => <EmptyState title={title} detail={detail} />;
export const emptyOr = <X,>(
  items: readonly X[],
  title: string,
  detail: string,
  render: (items: readonly X[]) => ReactNode,
) => (items.length ? render(items) : empty(title, detail));
export const note = (text: ReactNode, cls = "resource-row-detail") => (
  <div className={cls}>
    <span>{text}</span>
  </div>
);
export const resCell = (main: ReactNode, sub?: ReactNode, mono?: boolean) => (
  <span className="resource-cell">
    <strong className={mono ? "monospace" : undefined}>{main}</strong>
    {sub && (typeof sub === "string" ? <small>{sub}</small> : sub)}
  </span>
);
export const subhead = (Icon: Ic.LucideIcon, label: ReactNode, sz = 13) => (
  <div className="storage-subhead">
    {ico(Icon, sz)}
    <span>{label}</span>
  </div>
);
export const timelineItem = (key: string, severity: string, timestamp: string, body: ReactNode) => (
  <li key={key} className={`timeline-${severity}`}>
    <time>{formatDateTime(timestamp)}</time>
    <span className="timeline-rail" aria-hidden="true">
      <span className="timeline-marker" />
    </span>
    <div className="timeline-body">{body}</div>
  </li>
);
export const segTabs = <V extends string>(
  ariaLabel: string,
  active: V,
  onChange: (v: V) => void,
  tabs: readonly TabItem<V>[],
  cls = "segmented",
  activeCls = "segment-active",
) => (
  <TabBar
    className={cls}
    tabClassName=""
    activeClassName={activeCls}
    ariaLabel={ariaLabel}
    active={active}
    onChange={onChange}
    tabs={tabs}
  />
);
export const segmented = <V extends string>(
  aria: string,
  val: V,
  on: (v: V) => void,
  opts: ReadonlyArray<readonly [V, ReactNode, string?]>,
  o: { cls?: string; itemCls?: string; act?: string } = {},
) => (
  <div className={o.cls ?? "segmented"} role="group" aria-label={aria}>
    {opts.map(([opt, lbl, title]) =>
      rb(lbl, () => on(opt), cx(o.itemCls, val === opt && (o.act ?? "segment-active")), {
        key: opt,
        pressed: val === opt,
        title,
      }),
    )}
  </div>
);
export const pressTabs = <V extends string>(
  ariaLabel: string,
  active: V,
  onChange: (v: V) => void,
  items: ReadonlyArray<readonly [V, string, string?]>,
  cls = "segmented",
  activeCls = "segment-active",
) => segmented(ariaLabel, active, onChange, items, { cls, act: activeCls });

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
    <Tag key={o.key} className={cx("run-chart-cell", o.cls)} aria-label={o.aria}>
      <div className="chart-cell-heading">
        {idx && <span className="cell-index">{idx}</span>}
        <h4 title={o.titleAttr}>{title}</h4>
        {meta !== undefined && <span className={o.metaCls}>{meta}</span>}
      </div>
      {children}
    </Tag>
  );
}

export type KvRow = readonly [string, ReactNode, (boolean | string)?, string?] | false | null | undefined;
export const kvList = (rows: KvRow[], cls = "storage-kv") => (
  <dl className={cls}>
    {rows.map((r) =>
      r ? (
        <div key={r[0]}>
          <dt className={r[3]}>{r[0]}</dt>
          <dd className={typeof r[2] === "string" ? r[2] : r[2] ? "monospace" : undefined}>{r[1]}</dd>
        </div>
      ) : null,
    )}
  </dl>
);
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
  o: { count?: ReactNode; cls?: string; size?: number; controls?: string } = {},
) {
  const cls = o.cls ?? "metric-group-toggle";
  return (
    <button type="button" className={cls} aria-expanded={open} aria-controls={o.controls} onClick={on}>
      {ico(
        open ? Ic.ChevronDown : Ic.ChevronRight,
        o.size ?? 14,
        cls === "metric-group-toggle" ? "metric-group-chevron" : undefined,
      )}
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
  const { copiedKey, copy } = useCopyFeedback(1600);
  const done = copiedKey === "default",
    lbl = p.label ?? "Copy",
    cpy = p.copied ?? "Copied",
    a = done ? cpy : (p.aria ?? lbl);
  return rb(
    <span>{done ? cpy : lbl}</span>,
    (e) => {
      e.stopPropagation();
      void copy(p.text);
    },
    p.cls ?? (p.btn ? "button button-secondary" : "parsed-copy-btn"),
    { icon: done ? Ic.Check : Ic.Copy, size: p.size ?? 11, aria: a, title: p.title ?? a },
  );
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
  rows: readonly R[],
  columns: readonly DataColumn<R>[],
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
    columns={columns}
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
export const table = <R,>(
  rows: readonly R[],
  columns: readonly DataColumn<R>[],
  rowKey: (r: R) => string,
  emptyTitle?: string,
  emptyDetail?: string,
  className?: string,
) => (
  <DataTable
    rows={rows}
    columns={columns}
    rowKey={rowKey}
    className={className}
    wrapClassName="table-scroll"
    emptyTitle={emptyTitle}
    emptyDetail={emptyDetail}
  />
);

export const formErr = (error?: string | null, pad?: boolean) =>
  error ? (
    pad ? (
      <div className="storage-panel-pad">
        <FormError error={error} />
      </div>
    ) : (
      <FormError error={error} />
    )
  ) : null;
export const errCard = (
  error: string | null | undefined,
  fallbackTitle: string,
  o?: { compact?: boolean; wrap?: boolean; retry?: () => void; retryLabel?: string; onDismiss?: () => void },
) => {
  if (!error) return null;
  const card = (
    <ErrorCard
      compact={o?.compact ?? o?.wrap}
      error={error}
      context={{ fallbackTitle }}
      actions={o?.retry ? [{ label: o.retryLabel ?? "Retry", onClick: o.retry }] : undefined}
      onDismiss={o?.onDismiss}
    />
  );
  return o?.wrap ? <div className="panel-alert-wrap">{card}</div> : card;
};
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
