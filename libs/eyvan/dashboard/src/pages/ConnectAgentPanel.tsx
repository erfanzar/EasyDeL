// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useCallback, useEffect, useRef, useState, type CSSProperties, type FormEvent, type ReactNode } from "react";

import { CopyOnce } from "../components/CopyOnce";
import { EmptyState } from "../components/EmptyState";
import { ErrorCard } from "../components/ErrorCard";
import { MetricCard } from "../components/MetricCard";
import { ProgressBar } from "../components/ProgressBar";
import { StatusBadge } from "../components/StatusBadge";
import {
  DataTable,
  Field,
  FormError,
  SearchInput,
  TabBar,
  type DataColumn,
  type StatItem,
  type TabItem,
} from "../components/ui";
import { copyTextToClipboard } from "../lib/clipboard";
import { formatDateTime } from "../lib/format";
import { useAsyncAction } from "../lib/usePolledResource";
import type { TeamTokenCreated } from "../types";
import { AGENT_CLIENTS, EXPIRY_CHOICES, agentConfig, agentTokenName, type AgentClient } from "./agentConfigs";

export interface ConnectAgentClient {
  createTeamToken?: (name: string, expiresInDays: number | null) => Promise<TeamTokenCreated>;
}

export const DASH = <span className="muted">—</span>;
export const sr = (text: string) => (
  <span className="sr-only" style={{ left: 0 }}>
    {text}
  </span>
);
export const cx = (...p: Array<string | false | null | undefined>) => p.filter(Boolean).join(" ");
export const ico = (I: Ic.LucideIcon, sz = 12, cls?: string) => <I size={sz} className={cls} aria-hidden="true" />;
export const asMap = (v: unknown) =>
  v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {};
export const csv = (v: unknown) =>
  String(v ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
export const fmtPct = (v?: number | null, suf = "%") =>
  v != null && Number.isFinite(v) ? `${Math.round(v * 100)}${suf}` : "—";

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

type BtnOpts = {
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
  opts?: boolean | BtnOpts,
) {
  const o: BtnOpts = typeof opts === "boolean" ? { disabled: opts } : (opts ?? {});
  const [cls, sz, defAfter] = BTN_META[style] as readonly [string, number, Ic.LucideIcon?];
  const After = o.after ?? defAfter;
  return (
    <button
      key={o.key}
      type="button"
      className={cx(cls, o.cls)}
      disabled={o.disabled}
      aria-label={o.aria}
      aria-pressed={o.pressed}
      title={o.title}
      onClick={onClick}
    >
      {Icon && ico(Icon, sz)}
      {label}
      {After && ico(After, sz)}
    </button>
  );
}

export function spinBtn(
  label: string,
  busy: boolean,
  busyLabel: string,
  onClick: () => void,
  o?: { icon?: Ic.LucideIcon; busyIcon?: Ic.LucideIcon; cls?: string; sz?: number; disabled?: boolean },
) {
  const I = busy ? (o?.busyIcon ?? o?.icon ?? Ic.RefreshCw) : (o?.icon ?? Ic.RefreshCw);
  return (
    <button className={o?.cls ?? "button button-ghost"} type="button" disabled={o?.disabled ?? busy} onClick={onClick}>
      {ico(I, o?.sz ?? 14, busy ? "spin" : undefined)}
      {busy ? busyLabel : label}
    </button>
  );
}

export function usePatch<O extends Record<string, unknown>>(init: O) {
  const [val, setVal] = useState(init);
  const patch = useCallback((p: Partial<O>) => setVal((c) => ({ ...c, ...p })), []);
  const setKey = useCallback(
    <K extends keyof O>(k: K) =>
      (v: O[K]) =>
        setVal((c) => ({ ...c, [k]: v })),
    [],
  );
  return [val, patch, setKey, setVal] as const;
}

export function useCopied(onNotify?: (msg: string) => void, ms = 1600) {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof globalThis.setTimeout> | null>(null);
  useEffect(() => () => void (timer.current !== null && globalThis.clearTimeout(timer.current)), []);
  const copy = useCallback(
    (id: string, value: string, msg?: string) =>
      void copyTextToClipboard(value).then((ok) => {
        if (!ok) return;
        setCopiedId(id);
        if (msg) onNotify?.(msg);
        if (timer.current !== null) globalThis.clearTimeout(timer.current);
        timer.current = globalThis.setTimeout(() => setCopiedId((c) => (c === id ? null : c)), ms);
      }),
    [ms, onNotify],
  );
  return [copiedId, copy] as const;
}

export const badge = (
  value: string,
  tone?: Parameters<typeof StatusBadge>[0]["tone"],
  chip?: boolean,
  dot?: boolean,
) => <StatusBadge value={value} tone={tone} chip={chip} dot={dot} />;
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
export const searchBox = (value: string, onChange: (v: string) => void, placeholder: string, ariaLabel: string) => (
  <SearchInput value={value} onChange={onChange} placeholder={placeholder} ariaLabel={ariaLabel} />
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
export const pressTabs = <V extends string>(
  ariaLabel: string,
  active: V,
  onChange: (v: V) => void,
  items: ReadonlyArray<readonly [V, string, string?]>,
  cls = "segmented",
  activeCls = "segment-active",
) => (
  <div className={cls} role="group" aria-label={ariaLabel}>
    {items.map(([id, label, title]) => (
      <button
        key={id}
        type="button"
        aria-pressed={active === id}
        className={active === id ? activeCls : undefined}
        title={title}
        onClick={() => onChange(id)}
      >
        {label}
      </button>
    ))}
  </div>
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
type InpOpts = {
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
};
export const inp = (label: string, value: string | number, onChange: (v: string) => void, o: InpOpts = {}) => {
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
const renderOpts = (items: ReadonlyArray<string | readonly [string, string]>, emptyOpt?: string) => (
  <>
    {emptyOpt !== undefined && <option value="">{emptyOpt}</option>}
    {items.map((it) => {
      const [v, t] = typeof it === "string" ? [it, it] : it;
      return (
        <option key={v} value={v}>
          {t}
        </option>
      );
    })}
  </>
);
export const sel = (
  label: string,
  value: string,
  onChange: (v: string) => void,
  items: ReadonlyArray<string | readonly [string, string]>,
  o: { aria?: string; empty?: string; disabled?: boolean; hint?: ReactNode } = {},
) => (
  <Field label={label} hint={o.hint}>
    <select aria-label={o.aria} value={value} disabled={o.disabled} onChange={(e) => onChange(e.target.value)}>
      {renderOpts(items, o.empty)}
    </select>
  </Field>
);
export const srSel = (
  label: string,
  value: string,
  onChange: (v: string) => void,
  items: ReadonlyArray<string | readonly [string, string]>,
  o: { aria?: string; disabled?: boolean; cls?: string } = {},
) => (
  <label className={cx("select-field", o.cls)}>
    <span className="sr-only">{label}</span>
    <select aria-label={o.aria} value={value} disabled={o.disabled} onChange={(e) => onChange(e.target.value)}>
      {renderOpts(items)}
    </select>
  </label>
);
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
    <section className={`panel ${p.cls ?? "data-panel"}`} aria-label={p.ariaLabel} data-testid={p.testId}>
      {(p.icon || p.title || p.subtitle || p.actions) && (
        <div className="panel-header">
          {p.icon}
          {(p.title || p.subtitle) && (
            <div>
              {p.title && <h2>{p.title}</h2>}
              {p.subtitle && <p>{p.subtitle}</p>}
            </div>
          )}
          {p.actions}
        </div>
      )}
      {p.children}
    </section>
  );
}
export const statGrid = (rows: StatRow[], cls = "metric-grid", ariaLabel?: string) => (
  <section className={cls} aria-label={ariaLabel}>
    {stats(rows).map((m) => (
      <MetricCard key={m.label} {...m} />
    ))}
  </section>
);
export const progress = (value: number, label: string, tone?: Parameters<typeof ProgressBar>[0]["tone"]) => (
  <ProgressBar value={value} label={label} tone={tone} />
);
export const subhead = (Icon: Ic.LucideIcon, label: ReactNode, sz = 13) => (
  <div className="storage-subhead">
    {ico(Icon, sz)}
    <span>{label}</span>
  </div>
);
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
export const timelineItem = (key: string, severity: string, timestamp: string, body: ReactNode) => (
  <li key={key} className={`timeline-${severity}`}>
    <time>{formatDateTime(timestamp)}</time>
    <span className="timeline-rail" aria-hidden="true">
      <span className="timeline-marker" />
    </span>
    <div className="timeline-body">{body}</div>
  </li>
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
export const submitBtn = (
  label: string,
  busy: boolean,
  busyLabel?: string,
  o?:
    | "primary"
    | "secondary"
    | { kind?: "primary" | "secondary"; icon?: Ic.LucideIcon; sz?: number; disabled?: boolean; form?: string },
) => {
  const cfg = typeof o === "string" ? { kind: o } : (o ?? {});
  return (
    <button
      className={`button button-${cfg.kind ?? "primary"}`}
      type="submit"
      form={cfg.form}
      disabled={cfg.disabled ?? busy}
    >
      {cfg.icon && ico(cfg.icon, cfg.sz ?? 16)}
      {busy && busyLabel ? busyLabel : label}
    </button>
  );
};

const expiryVal = (d: number | null) => (d === null ? "never" : String(d));

export function ConnectAgentPanel({
  client,
  onMinted,
  origin,
}: {
  client: ConnectAgentClient;
  onMinted?: () => void;
  origin?: string;
}) {
  const [choice, setChoice] = useState<AgentClient>("xerxes");
  const [days, setDays] = useState<number | null>(90);
  const [shown, setShown] = useState<{ client: AgentClient; token: string; days: number | null } | null>(null);
  const action = useAsyncAction();

  const connect = async (e: FormEvent) => {
    e.preventDefault();
    setShown(null);
    await action.run(async () => {
      const created = await client.createTeamToken?.(agentTokenName(choice), days);
      if (!created) throw new Error("This plane cannot mint tokens");
      setShown({ client: choice, token: created.token, days });
      onMinted?.();
    }, "Could not create the token");
  };

  const config = shown ? agentConfig(shown.client, origin ?? window.location.origin, shown.token) : null;

  return (
    <RegionPanel
      ariaLabel="Connect an agent"
      title="Connect an agent"
      subtitle={
        <>
          Let Xerxes, Claude Code, Codex or Cursor use this plane as you, with your permissions. This creates a personal
          token named <span className="monospace">agent-&lt;client&gt;-&lt;date-time&gt;</span>; revoke it above at any
          time. <span className="monospace">eyvan mcp install</span> mints its own separate token, so you do not need
          both.
        </>
      }
    >
      {errCard(action.error, "Could not create token", { wrap: true, onDismiss: action.clearError })}
      <form className="form-grid form-grid-two panel-form" onSubmit={(e) => void connect(e)}>
        {sel(
          "Agent",
          choice,
          (v) => setChoice(v as AgentClient),
          AGENT_CLIENTS.map((c) => [c.id, c.label]),
        )}
        {sel(
          "Expires",
          expiryVal(days),
          (v) => setDays(v === "never" ? null : Number(v)),
          EXPIRY_CHOICES.map((c) => [expiryVal(c.days), c.label]),
        )}
        <div className="field field-action">
          <span>&nbsp;</span>
          {submitBtn(" Create token and show config", action.busy, undefined, { icon: Ic.Plug })}
        </div>
      </form>
      {config && (
        <>
          <p className="panel-note">
            {config.target}. Token expires: {shown?.days == null ? "never" : `in ${shown.days} days`}.
          </p>
          <CopyOnce label="Config" value={config.text} block />
          <p className="panel-note">
            Or on a machine where you are signed in: <code className="monospace">{config.cli}</code>
          </p>
        </>
      )}
    </RegionPanel>
  );
}
