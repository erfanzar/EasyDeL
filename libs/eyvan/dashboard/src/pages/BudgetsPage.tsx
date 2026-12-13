// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useId, useMemo, useState, type FormEvent } from "react";

import { ModalShell, Panel } from "../components/ui";
import { crossRegionPolicyLabel, normalizeCrossRegionTransferPolicy } from "../lib/crossRegionPolicy";
import { formatDateTime, formatMoney, percent } from "../lib/format";
import { useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";
import * as S from "../components/ui";

interface BudgetsPageProps {
  budgets: T.Budget[];
  policies: T.SchedulingPolicy[];
  onPolicyToggle: (policy: T.SchedulingPolicy, preemptionEnabled: boolean) => Promise<T.SchedulingPolicy>;
  onCrossRegionPolicyChange?: (
    policy: T.SchedulingPolicy,
    mode: T.CrossRegionTransferPolicy,
  ) => Promise<T.SchedulingPolicy>;
  onPolicyUpdate?: (policy: T.SchedulingPolicy, patch: T.PolicyUpdatePatch) => Promise<T.SchedulingPolicy>;
  onSaveBudget?: (input: T.BudgetPutInput) => Promise<T.Budget>;
  orgId?: string;
  projectId?: string;
  canManageProject: boolean;
}

type FormDict = Record<string, string | boolean>;
type OptList = ReadonlyArray<readonly [string, string]>;
type NumOpts = { min?: number; max?: number; step?: string; required?: boolean };
type FieldRow = readonly [
  string,
  string,
  "text" | "number" | "select" | "check",
  string | boolean,
  (string | NumOpts | OptList)?,
  number?,
];
type ModalState = { kind: "budget"; target: T.Budget | null } | { kind: "policy"; target: T.SchedulingPolicy | null };

const BANDS = [
  ["1", "production", "critical", "Production workloads and urgent operational jobs", "Highest priority"],
  ["2", "interactive", "interactive", "User-facing evals and short experiments", "Middle priority"],
  ["3", "batch", "batch", "Training, backfill, and scheduled pipelines", "Base priority"],
] as const;
const CR_TONE = { ban: "critical", warn: "warning", allow: "standard" } as const;
const CR_OPTS: OptList = [
  ["allow", "Allow"],
  ["warn", "Warn"],
  ["ban", "Ban & kill"],
];
const PERIOD_OPTS: OptList = [
  ["monthly", "Monthly"],
  ["weekly", "Weekly"],
  ["daily", "Daily"],
];
const CR_LABEL = { ban: "Ban", warn: "Warn", allow: "Allow" } as const;
const CR_DESC: Record<T.CrossRegionTransferPolicy, string> = {
  ban: "Refuses cross-region GCS URIs at dispatch and immediately kills running workloads (exit 95, non-retryable) if they read or write a bucket outside their TPU's region.",
  warn: "Logs a warning when a workload reads or writes a GCS bucket outside its TPU's region without blocking execution.",
  allow: "Cross-region GCS reads and writes are currently permitted for this scope. Set a policy below to Warn or Ban.",
};

const join = (a?: string[]) => (a ?? []).join(", ");
const fmtHours = (m?: Record<string, number>) =>
  Object.entries(m ?? {})
    .map(([k, v]) => `${k}=${v}`)
    .join(", ");
const hint = (cls: string, text: string, extra?: Record<string, string>) => (
  <small className={cls} {...extra}>
    {text}
  </small>
);

function parseBudget(orgId: string, projectId: string, f: FormDict): T.BudgetPutInput | string {
  const [limit, alertThresholds] = [Number(f.limit), S.csv(f.thresholds).map(Number)];
  if (!Number.isFinite(limit) || limit < 0) return "Budget limit must be a non-negative number.";
  if (alertThresholds.some((v) => !Number.isFinite(v) || v <= 0 || v > 1))
    return "Alert thresholds must be fractions in (0, 1], e.g. 0.5, 0.8, 0.95.";
  const acceleratorHourLimits: Record<string, number> = {};
  for (const part of S.csv(f.hourLimits)) {
    const eq = part.indexOf("=");
    const [k, n] = eq > 0 ? [part.slice(0, eq).trim(), Number(part.slice(eq + 1).trim())] : ["", Number.NaN];
    if (!k || !Number.isFinite(n) || n < 0)
      return "Accelerator hour limits must use key=hours pairs, e.g. tpu=500, gpu=100.";
    acceleratorHourLimits[k] = n;
  }
  return {
    orgId,
    projectId,
    limit,
    period: String(f.period),
    hardLimit: Boolean(f.hardLimit),
    alertThresholds,
    acceleratorHourLimits,
  };
}

function parsePolicy(orgId: string, projectId: string, target: T.SchedulingPolicy | null, f: FormDict) {
  const raw = String(f.maxPriority).trim();
  const maxPriority = Number(raw);
  if (!raw || !Number.isInteger(maxPriority) || maxPriority < 0 || maxPriority > 1000)
    return "Max priority must be an integer between 0 and 1000.";
  const cfg = {
    allowedRegions: S.csv(f.regions),
    allowedProviders: S.csv(f.providers),
    allowedCapacityClasses: S.csv(f.classes),
    deniedAcceleratorTypes: S.csv(f.denied),
    maxPriority,
  };
  const cr = {
    preemptionEnabled: Boolean(f.preemption),
    crossRegionTransferPolicy: f.crPolicy as T.CrossRegionTransferPolicy,
    crossRegionAllowedBuckets: S.csv(f.buckets),
    crossRegionAllowMultiregion: Boolean(f.multiregion),
  };
  const resolved: T.SchedulingPolicy = target ?? {
    id: `${orgId}/${projectId}`,
    name: `Placement policy (${projectId})`,
    scope: projectId,
    type: "placement",
    summary: "",
    ...cr,
    updatedAt: new Date().toISOString(),
    configuration: { ...cfg, allowedSecretReferences: [] },
  };
  return [resolved, { ...cfg, ...cr }] as [T.SchedulingPolicy, T.PolicyUpdatePatch];
}

function modalFields(modal: ModalState): readonly FieldRow[] {
  if (modal.kind === "budget") {
    const t = modal.target;
    const period = t && PERIOD_OPTS.some(([k]) => k === t.period) ? t.period : "monthly";
    return [
      ["limit", "Limit (USD)", "number", t ? String(t.limit) : "10000", { min: 0, step: "any", required: true }, 1],
      ["period", "Period", "select", period, PERIOD_OPTS, 1],
      [
        "hardLimit",
        "Hard limit (reject new workload admission when budget is exhausted)",
        "check",
        t ? t.enforcement === "hard" : true,
      ],
      [
        "thresholds",
        "Alert thresholds (0–1, comma-separated)",
        "text",
        t?.alertThresholds?.length ? t.alertThresholds.join(", ") : "0.5, 0.8, 0.95",
        "0.5, 0.8, 0.95",
      ],
      [
        "hourLimits",
        "Accelerator hour limits (optional key=hours)",
        "text",
        fmtHours(t?.acceleratorHourLimits),
        "tpu=500, gpu=120",
      ],
    ];
  }
  const t = modal.target;
  const c = t?.configuration;
  return [
    [
      "regions",
      "Allowed regions (comma-separated)",
      "text",
      join(c?.allowedRegions),
      "e.g. europe-west4, us-central2",
      1,
    ],
    ["providers", "Allowed providers (comma-separated)", "text", join(c?.allowedProviders), "e.g. gcp", 1],
    ["classes", "Allowed capacity classes", "text", join(c?.allowedCapacityClasses), "spot, on_demand, reserved", 2],
    ["denied", "Denied accelerator types", "text", join(c?.deniedAcceleratorTypes), "e.g. v4", 2],
    ["maxPriority", "Max priority", "number", String(c?.maxPriority ?? 1000), { min: 0, max: 1000, required: true }, 3],
    [
      "crPolicy",
      "Cross-region transfer policy",
      "select",
      normalizeCrossRegionTransferPolicy(t?.crossRegionTransferPolicy),
      CR_OPTS,
      3,
    ],
    [
      "buckets",
      "Cross-region allowlisted buckets (comma-separated)",
      "text",
      join(t?.crossRegionAllowedBuckets),
      "example-monitoring-bucket, example-shared-bucket",
    ],
    ["preemption", "Preemption enabled for workloads in this project", "check", t?.preemptionEnabled ?? true],
    [
      "multiregion",
      "Allow continental multi-region buckets (uncheck for strict same-region)",
      "check",
      t?.crossRegionAllowMultiregion ?? true,
    ],
  ];
}

function ConfigModal(p: { modal: ModalState; page: BudgetsPageProps; onClose: () => void }) {
  const { orgId = "default", projectId = "default", onSaveBudget, onPolicyUpdate } = p.page;
  const formId = useId();
  const op = useAsyncAction();
  const fields = useMemo(() => modalFields(p.modal), [p.modal]);
  const [f, setF] = useState<FormDict>(() => Object.fromEntries(fields.map((s) => [s[0], s[3]])));
  const set = (k: string, v: string | boolean) => setF((s) => ({ ...s, [k]: v }));
  const isB = p.modal.kind === "budget";
  const busy = op.busy;

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const res =
      p.modal.kind === "budget" ? parseBudget(orgId, projectId, f) : parsePolicy(orgId, projectId, p.modal.target, f);
    if (typeof res === "string") return op.setError(res);
    const save = () =>
      (isB
        ? onSaveBudget!(res as T.BudgetPutInput)
        : onPolicyUpdate!(...(res as [T.SchedulingPolicy, T.PolicyUpdatePatch]))
      ).then(() => true);
    if (await op.run(save, isB ? "Unable to save budget" : "Unable to save scheduling policy")) p.onClose();
  };

  const renderField = ([k, label, kind, , extra]: FieldRow) =>
    kind === "check" ? (
      <span key={k}>{S.check(label, Boolean(f[k]), (v) => set(k, v), { disabled: busy })}</span>
    ) : kind === "select" ? (
      <span key={k}>{S.fieldSel(label, String(f[k]), (v) => set(k, v), extra as OptList, { disabled: busy })}</span>
    ) : (
      S.inp(label, String(f[k]), (v) => set(k, v), {
        type: kind,
        disabled: busy,
        ...(typeof extra === "string" ? { ph: extra } : (extra as NumOpts | undefined)),
      })
    );

  const rows: FieldRow[][] = [];
  for (const s of fields) {
    const last = rows[rows.length - 1];
    if (s[5] && last?.[0]?.[5] === s[5]) last.push(s);
    else rows.push([s]);
  }
  const title =
    p.modal.kind === "budget"
      ? p.modal.target
        ? `Edit budget (${p.modal.target.owner})`
        : "Configure project budget"
      : p.modal.target
        ? `Edit ${p.modal.target.name}`
        : "Configure project scheduling policy";

  return (
    <ModalShell
      open
      className={isB ? "modal modal-narrow" : "modal"}
      title={title}
      subtitle={
        <p>
          Scope: <span className="monospace">{`${orgId}/${projectId}`}</span>
        </p>
      }
      closeLabel={isB ? "Close budget dialog" : "Close scheduling policy dialog"}
      busy={busy}
      onClose={p.onClose}
      footer={
        <>
          {S.uiBtn(null, "Cancel", p.onClose, "secondary", busy)}
          {S.submitBtn(isB ? "Save budget" : "Save policy", busy, "Saving…", { form: formId })}
        </>
      }
    >
      <form id={formId} className="collab-form-grid" onSubmit={(e) => void handleSubmit(e)}>
        {S.formErr(op.error)}
        {rows.map((g, i) =>
          g.length > 1 ? (
            <div className="collab-form-row" key={i}>
              {g.map(renderField)}
            </div>
          ) : (
            renderField(g[0])
          ),
        )}
      </form>
    </ModalShell>
  );
}

function renderBudgetCard(b: T.Budget, canEdit: boolean, onEdit: () => void) {
  const rawPct = b.limit > 0 ? Math.round((b.spent / b.limit) * 100) : 0;
  const fPct = b.forecast === undefined ? undefined : percent(b.forecast, b.limit);
  const hours = fmtHours(b.acceleratorHourLimits);
  const label = canEdit ? `Edit ${b.owner} budget` : `Editing ${b.owner} budget is unavailable`;
  const alerts = b.alertThresholds?.length ? b.alertThresholds.map((t) => `${Math.round(t * 100)}%`).join(", ") : "";
  return (
    <article className="budget-card" key={b.id}>
      <div className="budget-card-heading">
        <span className="budget-scope">{b.period ? `${b.scope} · ${b.period}` : b.scope}</span>
        {S.badge(b.enforcement, b.enforcement, true, false)}
        <span title={canEdit ? undefined : "Project admin role required to edit budgets"}>
          {S.uiBtn(
            Ic.Edit3,
            null,
            () => {
              if (canEdit) onEdit();
            },
            "icon-sm",
            {
              disabled: !canEdit,
              aria: label,
              title: canEdit ? label : undefined,
            },
          )}
        </span>
      </div>
      <div className="budget-owner">{b.owner}</div>
      <div className="budget-amount-row">
        <strong>{formatMoney(b.spent)}</strong>
        <span>of {formatMoney(b.limit)}</span>
      </div>
      <div className="dual-progress">
        {S.progress(
          percent(b.spent, b.limit),
          `${b.owner} current budget usage`,
          rawPct > 90 ? "red" : rawPct > 75 ? "amber" : "accent",
        )}
        {fPct !== undefined && (
          <span className="forecast-marker" style={{ left: `${Math.min(fPct, 100)}%` }} title={`Forecast ${fPct}%`} />
        )}
      </div>
      <div className="budget-card-footer">
        <span className={rawPct > 100 ? "text-critical" : ""}>{rawPct}% spent</span>
        <span className={b.forecast !== undefined && b.forecast > b.limit ? "text-critical" : ""}>
          {b.forecast === undefined ? "forecast unavailable" : `forecast ${formatMoney(b.forecast)}`}
        </span>
      </div>
      {(alerts || hours) && (
        <div className="budget-card-meta">
          {alerts && <span>Alerts at {alerts}</span>}
          {hours && <span className="monospace">Hours: {hours}</span>}
        </div>
      )}
    </article>
  );
}

export function BudgetsPage(props: BudgetsPageProps) {
  const { budgets, policies, onPolicyToggle, onCrossRegionPolicyChange: onCr, onPolicyUpdate, onSaveBudget } = props;
  const [pendingId, setPendingId] = useState<string | null>(null);
  const policyOp = useAsyncAction();
  const [modal, setModal] = useState<ModalState | null>(null);

  const [canEditBudget, canEditFull, canEditCr] = [
    props.canManageProject && Boolean(onSaveBudget),
    props.canManageProject && Boolean(onPolicyUpdate),
    props.canManageProject && Boolean(onCr || onPolicyUpdate),
  ];

  const mutatePolicy = async (p: T.SchedulingPolicy, fn: () => Promise<unknown>) => {
    setPendingId(p.id);
    try {
      await policyOp.run(fn, `Unable to update ${p.name}`);
    } finally {
      setPendingId(null);
    }
  };

  const statRows = useMemo<S.StatRow[]>(() => {
    const org = budgets.find((b) => b.scope === "organization") ?? budgets[0];
    const hard = budgets.filter((b) => b.enforcement === "hard").length;
    const over = budgets.filter((b) => b.forecast !== undefined && b.forecast > b.limit).length;
    const pct = (v?: number) =>
      org && v !== undefined && org.limit > 0 ? Math.round((v / org.limit) * 100) : undefined;
    const [sPct, fPct, hasFc] = [pct(org?.spent) ?? 0, pct(org?.forecast), org?.forecast !== undefined];
    return [
      [
        "Scoped spend",
        org ? formatMoney(org.spent, true) : "Not set",
        org ? `of ${formatMoney(org.limit, true)} for ${org.owner}` : "No budget returned for this scope",
        !org ? "neutral" : sPct >= 95 ? "critical" : sPct >= 80 ? "warning" : "accent",
      ],
      [
        "Current forecast",
        hasFc ? formatMoney(org.forecast!, true) : "Unavailable",
        hasFc ? `${fPct ?? 0}% of ${org.owner} limit` : "Not reported by the control plane",
        fPct === undefined ? "neutral" : fPct > 100 ? "critical" : fPct >= 85 ? "warning" : "positive",
      ],
      ["Hard budgets", String(hard), "reject admission at limit"],
      ["Forecast alerts", String(over), "scopes projected above limit", over ? "critical" : "positive"],
    ];
  }, [budgets]);

  const effectiveCr = useMemo<T.CrossRegionTransferPolicy>(() => {
    const modes = policies.map((p) => normalizeCrossRegionTransferPolicy(p.crossRegionTransferPolicy));
    return modes.includes("ban") ? "ban" : modes.includes("warn") ? "warn" : "allow";
  }, [policies]);

  const policyCols = S.cols<T.SchedulingPolicy>([
    ["policy", "Policy", (p) => S.resCell(p.name, <small className="monospace">{p.id}</small>)],
    ["type", "Type", (p) => S.badge(p.type, undefined, false, false)],
    ["scope", "Scope", (p) => p.scope],
    ["behavior", "Behavior", (p) => p.summary],
    [
      "crossRegion",
      "Cross-region transfer",
      (p) => {
        const mode = normalizeCrossRegionTransferPolicy(p.crossRegionTransferPolicy);
        const buckets = p.crossRegionAllowedBuckets ?? [];
        const busy = pendingId === p.id;
        const aria = `Cross-region transfer policy for ${p.name}`;
        return (
          <div className="cross-region-policy-cell">
            <div className="cross-region-policy-row">
              {S.badge(crossRegionPolicyLabel(mode), CR_TONE[mode])}
              {canEditCr &&
                S.srSel(
                  aria,
                  mode,
                  (v) => {
                    const next = v as T.CrossRegionTransferPolicy;
                    if (next !== mode)
                      void mutatePolicy(p, () =>
                        onCr ? onCr(p, next) : onPolicyUpdate!(p, { crossRegionTransferPolicy: next }),
                      );
                  },
                  CR_OPTS,
                  { aria, disabled: busy, cls: `policy-select-field policy-select-${mode}` },
                )}
            </div>
            {busy && hint("policy-pending-hint", "Saving…", { role: "status" })}
            {buckets.length > 0 &&
              hint("policy-bucket-hint", `${buckets.length} allowlisted bucket${buckets.length === 1 ? "" : "s"}`, {
                title: `Allowlisted buckets: ${join(buckets)}`,
              })}
            {mode !== "allow" &&
              p.crossRegionAllowMultiregion === false &&
              hint("policy-bucket-hint", "Multi-region blocked")}
          </div>
        );
      },
    ],
    ["updated", "Updated", (p) => formatDateTime(p.updatedAt)],
    [
      "preemptible",
      "Preemptible",
      (p) =>
        !props.canManageProject ? (
          <span className="muted">Read only</span>
        ) : (
          <label className="switch-control">
            <input
              type="checkbox"
              checked={p.preemptionEnabled}
              disabled={pendingId === p.id}
              onChange={() => void mutatePolicy(p, () => onPolicyToggle(p, !p.preemptionEnabled))}
            />
            <span aria-hidden="true" />
            <span className="sr-only">Toggle {p.name}</span>
          </label>
        ),
    ],
    canEditFull && [
      "edit",
      S.sr("Edit policy"),
      (p) =>
        S.uiBtn(Ic.Edit3, "Edit", () => setModal({ kind: "policy", target: p }), "ghost-sm", {
          disabled: pendingId === p.id,
          aria: `Edit ${p.name}`,
        }),
      "numeric",
    ],
  ]);

  const cfgBtn = (has: boolean, noun: string, style: "primary" | "secondary", onClick: () => void) =>
    S.uiBtn(has ? Ic.Edit3 : Ic.Plus, has ? `Edit ${noun}` : `Configure ${noun}`, onClick, style);
  const modalOpen = modal && (modal.kind === "budget" ? canEditBudget : canEditFull) ? modal : null;
  const callouts = [
    ["Whole-gang preemption", "When enabled, victims checkpoint together before capacity is reassigned.", false],
    [`Cross-region transfer: ${CR_LABEL[effectiveCr]}`, CR_DESC[effectiveCr], effectiveCr === "ban"],
  ] as const;

  return (
    <div className="page-stack">
      {S.statGrid(statRows, "metric-grid metric-grid-four", "Budget metrics")}

      <section className="budget-layout">
        <div className="budget-list-section">
          <div className="section-toolbar">
            <div>
              <h2>Budget scopes</h2>
              <p>Current spend, forecast, and admission enforcement</p>
            </div>
            {canEditBudget &&
              cfgBtn(budgets.length > 0, "budget", "primary", () =>
                setModal({ kind: "budget", target: budgets[0] ?? null }),
              )}
          </div>
          {budgets.length === 0 ? (
            <Panel>
              {S.empty(
                "No budgets configured for this scope",
                "Define project or organization budgets to enforce spend limits and alert thresholds.",
              )}
            </Panel>
          ) : (
            <div className="budget-card-list">
              {budgets.map((b) => renderBudgetCard(b, canEditBudget, () => setModal({ kind: "budget", target: b })))}
            </div>
          )}
        </div>

        <Panel className="priority-policy-panel" title="Priority bands" subtitle="Admission and preemption order">
          <ol className="priority-band-list">
            {BANDS.map(([rank, val, tone, desc, label]) => (
              <li key={val}>
                <span className="band-rank">{rank}</span>
                <span>
                  {S.badge(val, tone, false, false)}
                  <small>{desc}</small>
                </span>
                <strong>{label}</strong>
              </li>
            ))}
          </ol>
          {callouts.map(([title, desc, critical]) => (
            <div key={title} className={S.cx("policy-callout", critical && "policy-callout-critical")}>
              {S.ico(critical ? Ic.ShieldAlert : Ic.Shield, 17)}
              <span>
                <strong>{title}</strong>
                <small>{desc}</small>
              </span>
            </div>
          ))}
        </Panel>
      </section>

      <Panel
        className="data-panel"
        title="Scheduling policies"
        subtitle="Versioned rules applied by admission and placement"
        actions={
          canEditFull &&
          cfgBtn(policies.length > 0, "policy", "secondary", () =>
            setModal({ kind: "policy", target: policies[0] ?? null }),
          )
        }
      >
        {S.errCard(policyOp.error, "Policy update failed", { wrap: true, onDismiss: policyOp.clearError })}
        {S.table(
          policies,
          policyCols,
          (p) => p.id,
          "No scheduling policies configured",
          "Default admission and placement rules apply until a project policy is created.",
          "data-table policies-table",
        )}
      </Panel>

      {modalOpen && (
        <ConfigModal
          key={`${modalOpen.kind}-${modalOpen.target?.id ?? "new"}`}
          modal={modalOpen}
          page={props}
          onClose={() => setModal(null)}
        />
      )}
    </div>
  );
}
