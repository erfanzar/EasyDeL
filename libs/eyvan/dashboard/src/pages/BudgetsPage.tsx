// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { Fragment, useId, useMemo, useState, type FormEvent } from "react";

import * as S from "../components/ui";
import { normalizeCrossRegionTransferPolicy } from "../lib/crossRegionPolicy";
import { formatDateTime, formatMoney, percent, titleCase } from "../lib/format";
import { useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";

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
/** Widths come from the control type via .form-stack (D19): number 160px, select 240px, text up to 640px. */
type FieldSpec = {
  k: string;
  label: string;
  kind: "text" | "number" | "select" | "check";
  init: string | boolean;
  extra?: string | NumOpts | OptList;
};
/** A form group is a list of fields; a nested array is a row of related short fields side by side. */
type FieldGroup = ReadonlyArray<FieldSpec | readonly FieldSpec[]>;
type ModalState = { kind: "budget"; target: T.Budget | null } | { kind: "policy"; target: T.SchedulingPolicy | null };

const BANDS = [
  ["1", "Production", "Production workloads and urgent operational jobs", "Highest priority"],
  ["2", "Interactive", "User-facing evals and short experiments", "Middle priority"],
  ["3", "Batch", "Training, backfill, and scheduled pipelines", "Base priority"],
] as const;
/** One vocabulary for the mode everywhere: select options, read-only text and the callout title. */
const CR_LABEL: Record<T.CrossRegionTransferPolicy, string> = { allow: "Allow", warn: "Warn", ban: "Block and kill" };
const CR_MODES: readonly T.CrossRegionTransferPolicy[] = ["allow", "warn", "ban"];
const CR_OPTS: OptList = CR_MODES.map((m) => [m, CR_LABEL[m]] as const);
const PERIOD_OPTS: OptList = [
  ["monthly", "Monthly"],
  ["weekly", "Weekly"],
  ["daily", "Daily"],
];
const CR_DESC: Record<T.CrossRegionTransferPolicy, string> = {
  ban: "Refuses cross-region GCS URIs at dispatch and immediately kills running workloads (exit 95, non-retryable) if they read or write a bucket outside their TPU's region.",
  warn: "Logs a warning when a workload reads or writes a GCS bucket outside its TPU's region without blocking execution.",
  allow: "Workloads may read and write GCS buckets in any region.",
};
const CR_ALLOW_NEXT = "Set a policy above to Warn or Block and kill to keep data next to its TPUs.";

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

/** "Except a", "Except a and b", or "Except 3 buckets" (the list sits behind a Show disclosure). */
function exceptBuckets(buckets: string[]) {
  if (buckets.length <= 2) return <div className="cr-note">{`Except ${buckets.join(" and ")}`}</div>;
  return (
    <div className="cr-note cr-note-buckets">
      <span>{`Except ${buckets.length} buckets`}</span>
      <details className="cr-buckets">
        <summary>Show</summary>
        <ul>
          {buckets.map((b) => (
            <li key={b}>{b}</li>
          ))}
        </ul>
      </details>
    </div>
  );
}

function parseBudget(orgId: string, projectId: string, f: FormDict): T.BudgetPutInput | string {
  const limit = Number(f.limit);
  const alertThresholds = S.csv(f.thresholds).map(Number);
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

function modalFields(modal: ModalState): readonly FieldGroup[] {
  if (modal.kind === "budget") {
    const t = modal.target;
    const period = t && PERIOD_OPTS.some(([k]) => k === t.period) ? t.period : "monthly";
    return [
      [
        [
          {
            k: "limit",
            label: "Limit (USD)",
            kind: "number",
            init: t ? String(t.limit) : "10000",
            extra: { min: 0, step: "any", required: true },
          },
          { k: "period", label: "Period", kind: "select", init: period, extra: PERIOD_OPTS },
        ],
        {
          k: "hardLimit",
          label: "Hard limit (reject new workload admission when budget is exhausted)",
          kind: "check",
          init: t ? t.enforcement === "hard" : true,
        },
      ],
      [
        {
          k: "thresholds",
          label: "Alert thresholds (0–1, comma-separated)",
          kind: "text",
          init: t?.alertThresholds?.length ? t.alertThresholds.join(", ") : "0.5, 0.8, 0.95",
          extra: "0.5, 0.8, 0.95",
        },
        {
          k: "hourLimits",
          label: "Accelerator hour limits (optional key=hours)",
          kind: "text",
          init: fmtHours(t?.acceleratorHourLimits),
          extra: "tpu=500, gpu=120",
        },
      ],
    ];
  }
  const t = modal.target;
  const c = t?.configuration;
  return [
    [
      {
        k: "regions",
        label: "Allowed regions (comma-separated)",
        kind: "text",
        init: join(c?.allowedRegions),
        extra: "e.g. europe-west4, us-central2",
      },
      {
        k: "providers",
        label: "Allowed providers (comma-separated)",
        kind: "text",
        init: join(c?.allowedProviders),
        extra: "e.g. gcp",
      },
      {
        k: "classes",
        label: "Allowed capacity classes",
        kind: "text",
        init: join(c?.allowedCapacityClasses),
        extra: "spot, on_demand, reserved",
      },
      {
        k: "denied",
        label: "Denied accelerator types",
        kind: "text",
        init: join(c?.deniedAcceleratorTypes),
        extra: "e.g. v4",
      },
      {
        k: "maxPriority",
        label: "Max priority",
        kind: "number",
        init: String(c?.maxPriority ?? 1000),
        extra: { min: 0, max: 1000, required: true },
      },
      {
        k: "preemption",
        label: "Preemption enabled for workloads in this project",
        kind: "check",
        init: t?.preemptionEnabled ?? true,
      },
    ],
    [
      {
        k: "crPolicy",
        label: "Cross-region transfer policy",
        kind: "select",
        init: normalizeCrossRegionTransferPolicy(t?.crossRegionTransferPolicy),
        extra: CR_OPTS,
      },
      {
        k: "buckets",
        label: "Cross-region allowlisted buckets (comma-separated)",
        kind: "text",
        init: join(t?.crossRegionAllowedBuckets),
        extra: "example-monitoring-bucket, example-shared-bucket",
      },
      {
        k: "multiregion",
        label: "Allow continental multi-region buckets (uncheck for strict same-region)",
        kind: "check",
        init: t?.crossRegionAllowMultiregion ?? true,
      },
    ],
  ];
}

function ConfigModal(p: { modal: ModalState; page: BudgetsPageProps; onClose: () => void }) {
  const { orgId = "default", projectId = "default", onSaveBudget, onPolicyUpdate } = p.page;
  const formId = useId();
  const op = useAsyncAction();
  const groups = useMemo(() => modalFields(p.modal), [p.modal]);
  const [f, setF] = useState<FormDict>(() => Object.fromEntries(groups.flat(2).map((s) => [s.k, s.init] as const)));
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

  const renderField = ({ k, label, kind, extra }: FieldSpec) =>
    kind === "check" ? (
      <Fragment key={k}>{S.check(label, Boolean(f[k]), (v) => set(k, v), { disabled: busy })}</Fragment>
    ) : kind === "select" ? (
      <Fragment key={k}>
        {S.fieldSel(label, String(f[k]), (v) => set(k, v), extra as OptList, { disabled: busy })}
      </Fragment>
    ) : (
      S.inp(label, String(f[k]), (v) => set(k, v), {
        type: kind,
        disabled: busy,
        ...(typeof extra === "string" ? { ph: extra } : (extra as NumOpts | undefined)),
      })
    );

  const title =
    p.modal.kind === "budget"
      ? p.modal.target
        ? `Edit budget (${p.modal.target.owner})`
        : "Configure project budget"
      : p.modal.target
        ? `Edit ${p.modal.target.name}`
        : "Configure project scheduling policy";

  return (
    <S.ModalShell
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
      <form id={formId} className="form-groups" onSubmit={(e) => void handleSubmit(e)}>
        <S.FormError error={op.error} />
        {groups.map((g, gi) => (
          <div className="form-stack" key={gi}>
            {g.map((item, i) =>
              Array.isArray(item) ? (
                <div className="form-row" key={i}>
                  {(item as readonly FieldSpec[]).map(renderField)}
                </div>
              ) : (
                renderField(item as FieldSpec)
              ),
            )}
          </div>
        ))}
      </form>
    </S.ModalShell>
  );
}

type BudgetState = readonly [string, "ok" | "warning" | "critical"];
function budgetState(b: T.Budget, rawPct: number): BudgetState {
  if (rawPct >= 100) return ["Over limit", "critical"];
  if (b.forecast !== undefined && b.forecast > b.limit) return ["Forecast over limit", "warning"];
  if (rawPct >= 80) return ["Near limit", "warning"];
  return ["On track", "ok"];
}

/** "Project, monthly, hard limit": recurring periods read lower-case, named periods ("July 2026") stay as given. */
function budgetSummary(b: T.Budget) {
  const period = b.period && /^(monthly|weekly|daily)$/i.test(b.period) ? b.period.toLowerCase() : b.period;
  return [titleCase(b.scope), period, b.enforcement === "hard" ? "hard limit" : "soft limit"]
    .filter(Boolean)
    .join(", ");
}

/** "TPU 500 h, GPU 100 h": live admission caps, shown on the row only when set. */
function hourLimitsText(m?: Record<string, number>) {
  return Object.entries(m ?? {})
    .map(([k, v]) => `${/^(tpu|gpu|cpu)$/i.test(k) ? k.toUpperCase() : k} ${v.toLocaleString()} h`)
    .join(", ");
}

function renderBudgetRow(b: T.Budget, canEdit: boolean, onEdit: () => void) {
  const rawPct = b.limit > 0 ? Math.round((b.spent / b.limit) * 100) : 0;
  const fPct = b.forecast === undefined ? undefined : percent(b.forecast, b.limit);
  const hours = hourLimitsText(b.acceleratorHourLimits);
  const label = canEdit ? `Edit ${b.owner} budget` : `Editing ${b.owner} budget is unavailable`;
  const overForecast = b.forecast !== undefined && b.forecast > b.limit;
  const [stateText, stateTone] = budgetState(b, rawPct);
  return (
    <tr className="budget-row" key={b.id}>
      <td className="budget-cell-who" data-label="Budget">
        <strong>{b.owner}</strong>
        <span className="budget-row-meta">{budgetSummary(b)}</span>
        {hours && <span className="budget-row-meta">{`Hour limits: ${hours}`}</span>}
      </td>
      <td className="budget-cell-spend" data-label="Spent">
        <span className="budget-row-figures">
          <strong>{formatMoney(b.spent)}</strong>
          <span>of {formatMoney(b.limit)}</span>
        </span>
        <div className="dual-progress" title={`${rawPct}% of the limit used`}>
          {S.progress(
            percent(b.spent, b.limit),
            `${b.owner} current budget usage`,
            rawPct > 90 ? "red" : rawPct > 75 ? "amber" : "accent",
          )}
          {fPct !== undefined && (
            <span className="forecast-marker" style={{ left: `${Math.min(fPct, 100)}%` }} title={`Forecast ${fPct}%`} />
          )}
        </div>
      </td>
      <td className={S.cx("budget-cell-forecast", overForecast && "text-critical")} data-label="Forecast">
        {b.forecast === undefined ? <span className="muted">Unavailable</span> : formatMoney(b.forecast)}
      </td>
      <td className="budget-cell-state" data-label="State">
        <span className={`budget-state budget-state-${stateTone}`}>
          <span className="budget-state-dot" aria-hidden="true" />
          {stateText}
        </span>
      </td>
      <td className="budget-row-action" title={canEdit ? undefined : "Project admin role required to edit budgets"}>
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
      </td>
    </tr>
  );
}

export function BudgetsPage(props: BudgetsPageProps) {
  const { budgets, policies, onPolicyToggle, onCrossRegionPolicyChange: onCr, onPolicyUpdate, onSaveBudget } = props;
  const [pendingId, setPendingId] = useState<string | null>(null);
  const policyOp = useAsyncAction();
  const [modal, setModal] = useState<ModalState | null>(null);

  const canEditBudget = props.canManageProject && Boolean(onSaveBudget);
  const canEditFull = props.canManageProject && Boolean(onPolicyUpdate);
  const canEditCr = props.canManageProject && Boolean(onCr || onPolicyUpdate);

  const mutatePolicy = async (p: T.SchedulingPolicy, fn: () => Promise<unknown>) => {
    setPendingId(p.id);
    try {
      await policyOp.run(fn, `Unable to update ${p.name}`);
    } finally {
      setPendingId(null);
    }
  };

  const effectiveCr = useMemo<T.CrossRegionTransferPolicy>(() => {
    const modes = policies.map((p) => normalizeCrossRegionTransferPolicy(p.crossRegionTransferPolicy));
    return modes.includes("ban") ? "ban" : modes.includes("warn") ? "warn" : "allow";
  }, [policies]);

  const policyCols = S.cols<T.SchedulingPolicy>([
    ["policy", "Policy", (p) => S.resCell(p.name, <small className="monospace">{p.id}</small>)],
    ["type", "Type", (p) => titleCase(p.type)],
    ["scope", "Scope", (p) => p.scope],
    ["behavior", "Behavior", (p) => p.summary],
    [
      "crossRegion",
      <span className="cr-head" key="cr-head">
        Cross-region transfer
        <details className="cr-head-info">
          <summary aria-label="What each cross-region transfer mode does">
            <Ic.Info size={14} aria-hidden="true" />
          </summary>
          <dl className="cr-head-modes">
            {CR_MODES.map((m) => (
              <div key={m}>
                <dt>{CR_LABEL[m]}</dt>
                <dd>{CR_DESC[m]}</dd>
              </div>
            ))}
          </dl>
        </details>
      </span>,
      (p) => {
        const mode = normalizeCrossRegionTransferPolicy(p.crossRegionTransferPolicy);
        const buckets = p.crossRegionAllowedBuckets ?? [];
        const busy = pendingId === p.id;
        const aria = `Cross-region transfer policy for ${p.name}`;
        return (
          <div className="cross-region-policy-cell">
            <div className={`cr-mode cr-mode-${mode}`}>
              <span className="cr-mode-dot" aria-hidden="true" />
              {canEditCr ? (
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
                  { aria, disabled: busy, cls: "cr-select" },
                )
              ) : (
                <span>{CR_LABEL[mode]}</span>
              )}
            </div>
            {busy && hint("policy-pending-hint", "Saving…", { role: "status" })}
            {mode !== "allow" && buckets.length > 0 && exceptBuckets(buckets)}
            {mode !== "allow" && p.crossRegionAllowMultiregion === false && (
              <div className="cr-note">Multi-region buckets blocked</div>
            )}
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

  return (
    <div className="page-stack">
      <S.Panel
        className="budget-list-section"
        title="Budgets"
        subtitle="Spend against each limit this period. A hard limit stops new work from being admitted once it is reached."
        actions={
          canEditBudget &&
          cfgBtn(budgets.length > 0, "budget", "primary", () =>
            setModal({ kind: "budget", target: budgets[0] ?? null }),
          )
        }
      >
        {budgets.length === 0 ? (
          S.empty(
            "No budgets configured for this scope",
            canEditBudget
              ? "Configure a budget to cap spend and get alerts before the limit."
              : "Ask a project admin to configure a budget for this project.",
          )
        ) : (
          <div className="budgets-table-wrap">
            <table className="data-table budgets-table" aria-label="Budgets">
              <thead>
                <tr>
                  <th scope="col">Budget</th>
                  <th scope="col">Spent</th>
                  <th scope="col">Forecast</th>
                  <th scope="col">State</th>
                  <th scope="col">{S.sr("Edit")}</th>
                </tr>
              </thead>
              <tbody>
                {budgets.map((b) => renderBudgetRow(b, canEditBudget, () => setModal({ kind: "budget", target: b })))}
              </tbody>
            </table>
          </div>
        )}
      </S.Panel>
      <S.Panel
        className="data-panel"
        title="Scheduling policies"
        ariaLabel="Scheduling policies"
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
      </S.Panel>

      <section className="policy-rules" aria-label="How admission works">
        <div className="policy-rule">
          <h2>Priority bands</h2>
          <p>Admission and preemption follow these bands, highest first.</p>
          <ol className="band-list">
            {BANDS.map(([rank, name, desc, label]) => (
              <li key={name}>
                <span className="band-list-rank">{rank}</span>
                <span className="band-list-name">{name}</span>
                <span className="band-list-desc">{desc}</span>
                <span className="band-list-label">{label}</span>
              </li>
            ))}
          </ol>
        </div>
        <div className="policy-rule">
          <h2>Whole-gang preemption</h2>
          <p>When enabled, victims checkpoint together before capacity is reassigned.</p>
        </div>
        <div className={S.cx("policy-rule", effectiveCr === "ban" && "policy-rule-critical")}>
          <h2>{`Cross-region transfer: ${CR_LABEL[effectiveCr]}`}</h2>
          <p>{effectiveCr === "allow" ? `${CR_DESC.allow} ${CR_ALLOW_NEXT}` : CR_DESC[effectiveCr]}</p>
        </div>
      </section>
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
