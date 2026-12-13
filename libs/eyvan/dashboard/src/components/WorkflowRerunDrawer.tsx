// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Code2, LoaderCircle, Rocket } from "lucide-react";
import { useEffect, useMemo, useState, type FormEvent } from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import { groupShapeOffers } from "../lib/format";
import type {
  AvailableShape,
  HookInputField,
  HookInputValueType,
  PriorityBand,
  WorkflowCallableHook,
  WorkflowLaunchRequest,
  WorkflowLaunchResponse,
  WorkflowRecord,
  WorkflowRevisionRecord,
  WorkflowRevisionResponse,
  WorkflowRevisionSummary,
} from "../types";
import * as U from "./ui";

export interface WorkflowRerunDrawerProps {
  open: boolean;
  workflow: WorkflowRecord;
  revision: WorkflowRevisionRecord;
  revisions?: WorkflowRevisionSummary[];
  loadRevision?: (version: number, signal?: AbortSignal) => Promise<WorkflowRevisionResponse>;
  shapes: AvailableShape[];
  onClose: () => void;
  onLaunch: (input: WorkflowLaunchRequest) => Promise<WorkflowLaunchResponse>;
}

function parseOverrideValue(raw: string, type: HookInputValueType): unknown {
  if (type === "bool") return raw === "true" || raw === "1";
  if (type === "int") return Number.isFinite(Number.parseInt(raw, 10)) ? Number.parseInt(raw, 10) : 0;
  if (type === "float") return Number.isFinite(Number.parseFloat(raw)) ? Number.parseFloat(raw) : 0;
  if (type === "json") {
    try {
      return JSON.parse(raw);
    } catch {
      return raw;
    }
  }
  return raw;
}

const hookBaseRaw = (h: WorkflowCallableHook, f: HookInputField) =>
  h.inputs[f.name] !== undefined ? h.inputs[f.name] : (f.default ?? "");
const fmtHookVal = (v: unknown, vt: HookInputValueType) =>
  v == null ? "" : vt === "json" && typeof v !== "string" ? JSON.stringify(v) : String(v);

const buildInitialHookInputs = (rev: WorkflowRevisionRecord): Record<string, Record<string, string>> =>
  Object.fromEntries(
    rev.runtime.python_hooks
      .filter((h) => h.enabled && h.input_schema.length > 0)
      .map((h) => [
        h.id,
        Object.fromEntries(h.input_schema.map((f) => [f.name, fmtHookVal(hookBaseRaw(h, f), f.value_type)])),
      ]),
  );

const valuesEqual = (a: unknown, b: unknown) => {
  if (Object.is(a, b)) return true;
  if (typeof a === "object" && a && typeof b === "object" && b) {
    try {
      return JSON.stringify(a) === JSON.stringify(b);
    } catch {
      return false;
    }
  }
  return false;
};

const initialRerunForm = (rev: WorkflowRevisionRecord, defaultOffer = "") => ({
  offer: rev.hardware.fleet && rev.hardware.shape ? `${rev.hardware.fleet}/${rev.hardware.shape}` : defaultOffer,
  pods: rev.hardware.pods,
  zone: rev.hardware.zone ?? "",
  priority: rev.hardware.priority_band as PriorityBand,
  hours: Math.max(0.25, Math.round((rev.hardware.estimated_duration_seconds / 3600) * 100) / 100),
  launchName: "",
  refOverride: "",
  lrOverride: "",
  batchOverride: "",
  stepsOverride: "",
});

export function WorkflowRerunDrawer({
  open,
  workflow,
  revision,
  revisions = [],
  loadRevision,
  shapes,
  onClose,
  onLaunch,
}: WorkflowRerunDrawerProps) {
  const [st, patch] = U.usePatch({
    version: revision.version,
    activeRevision: revision,
    loadingRevision: false,
    busy: false,
    error: null as string | null,
  });
  const [f, patchF, setF] = U.usePatch(() => initialRerunForm(revision));
  const [hookInputs, setHookInputs] = useState<Record<string, Record<string, string>>>({});

  const offers = useMemo(() => groupShapeOffers(shapes), [shapes]);
  const zones = [
    ...new Set(
      (offers.find(([k]) => k === f.offer)?.[1] ?? []).map((p) => p.zone).filter((z): z is string => Boolean(z)),
    ),
  ].sort();
  const revisionReady = !st.loadingRevision && st.activeRevision.version === st.version;
  const hooksWithSchema = useMemo(
    () =>
      revisionReady ? st.activeRevision.runtime.python_hooks.filter((h) => h.enabled && h.input_schema.length > 0) : [],
    [st.activeRevision.runtime.python_hooks, revisionReady],
  );

  useEffect(() => {
    if (!open) return;
    patch({ version: revision.version, activeRevision: revision, loadingRevision: false, error: null });
    setF(initialRerunForm(revision, offers.length === 1 ? offers[0][0] : ""));
    setHookInputs(buildInitialHookInputs(revision));
  }, [open, offers, patch, revision, setF]);

  useEffect(() => {
    if (!open) return;
    if (st.version === revision.version || !loadRevision) {
      patch({ activeRevision: revision, loadingRevision: false });
      setHookInputs(st.version === revision.version ? buildInitialHookInputs(revision) : {});
      return;
    }
    const ctrl = new AbortController();
    patch({ loadingRevision: true, error: null });
    loadRevision(st.version, ctrl.signal)
      .then((res) => {
        if (ctrl.signal.aborted) return;
        patch({ activeRevision: res.revision });
        setHookInputs(buildInitialHookInputs(res.revision));
      })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted) return;
        setHookInputs({});
        patch({ error: errorMessage(err, `Unable to load revision v${st.version}.`) });
      })
      .finally(() => !ctrl.signal.aborted && patch({ loadingRevision: false }));
    return () => ctrl.abort();
  }, [loadRevision, open, patch, revision, st.version]);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    patch({ error: null });
    const [fleet, shape] = f.offer.split("/", 2);
    if (!fleet || !shape) return patch({ error: "Choose a fleet and hardware shape to launch on." });

    const configOverrides: Record<string, unknown> = {};
    for (const [raw, key, posInt, msg] of [
      [f.lrOverride, "trainer.learning_rate", false, "Learning rate override must be a valid number."],
      [f.batchOverride, "trainer.total_batch_size", true, "Batch size override must be a positive integer."],
      [f.stepsOverride, "trainer.max_training_steps", true, "Max training steps override must be a positive integer."],
    ] as const) {
      if (!raw.trim()) continue;
      const n = posInt ? Number.parseInt(raw.trim(), 10) : Number(raw.trim());
      if (!Number.isFinite(n) || (posInt && n <= 0)) return patch({ error: msg });
      configOverrides[key] = n;
    }
    const hookOverrides: Record<string, Record<string, unknown>> = {};
    for (const hook of hooksWithSchema) {
      const vals = hookInputs[hook.id];
      if (!vals) continue;
      const typed: Record<string, unknown> = {};
      for (const field of hook.input_schema) {
        if (vals[field.name] === undefined) continue;
        const parsed = parseOverrideValue(vals[field.name], field.value_type);
        const baseRaw = hookBaseRaw(hook, field);
        const base =
          typeof baseRaw === "string" && field.value_type !== "str"
            ? parseOverrideValue(baseRaw, field.value_type)
            : baseRaw;
        if (!valuesEqual(parsed, base)) typed[field.name] = parsed;
      }
      if (Object.keys(typed).length) hookOverrides[hook.id] = typed;
    }
    patch({ busy: true });
    try {
      await onLaunch({
        version: st.version,
        fleet,
        shape,
        pods: f.pods,
        zone: f.zone || undefined,
        name: f.launchName.trim() || undefined,
        priority_band: f.priority,
        estimated_duration_seconds: Math.max(60, Math.round(f.hours * 3600)),
        ...(Object.keys(configOverrides).length ? { config_overrides: configOverrides } : {}),
        ...(Object.keys(hookOverrides).length ? { hook_inputs_overrides: hookOverrides } : {}),
        ...(f.refOverride.trim() ? { ref_override: f.refOverride.trim() } : {}),
      });
      onClose();
    } catch (err) {
      patch({ error: errorMessage(err, "Unable to launch workflow.") });
    } finally {
      patch({ busy: false });
    }
  };

  return (
    <U.ModalShell
      open={open}
      onClose={onClose}
      busy={st.busy}
      testId="workflow-rerun-drawer"
      scrimLabel="Close rerun drawer"
      closeLabel="Close rerun dialog"
      title={`Launch / Rerun · ${workflow.name}`}
      subtitle="Launches under your project quota and policy with an automatic Idempotency-Key. Tweak hardware or custom Python hook inputs without creating a new revision."
      onSubmit={(e) => void handleSubmit(e)}
      footer={
        <>
          {U.btn("Cancel", onClose, { dis: st.busy })}
          <button type="submit" className="button button-primary" disabled={st.busy || st.loadingRevision || !f.offer}>
            {st.busy ? <LoaderCircle size={15} className="spin" /> : <Rocket size={15} aria-hidden="true" />}
            {st.busy ? "Launching…" : `Launch v${st.version}`}
          </button>
        </>
      }
    >
      <U.FormError error={st.error} />
      <fieldset>
        <legend>Target &amp; Revision</legend>
        <div className="form-grid form-grid-two">
          <U.Field label="Workflow revision">
            <select
              aria-label="Launch revision"
              value={st.version}
              onChange={(e) => patch({ version: Number(e.target.value) })}
            >
              {revisions.length ? (
                revisions.map((r) => (
                  <option key={r.version} value={r.version}>
                    v{r.version}
                    {r.version === workflow.latest_version ? " (latest)" : ""} — {r.change_note || r.author}
                  </option>
                ))
              ) : (
                <option value={revision.version}>v{revision.version} (latest)</option>
              )}
            </select>
          </U.Field>
          <U.Field label="Run name (optional)">
            <input
              aria-label="Launch run name"
              value={f.launchName}
              onChange={(e) => patchF({ launchName: e.target.value })}
              placeholder={`${workflow.name}-v${st.version}`}
            />
          </U.Field>
          <U.Field label="Hardware shape" className="field field-wide">
            <select
              aria-label="Rerun hardware shape"
              value={f.offer}
              onChange={(e) => patchF({ offer: e.target.value, zone: "" })}
              required
            >
              <option value="">Choose hardware</option>
              {offers.map(([key, pools]) => (
                <option key={key} value={key}>
                  {key} · {pools.length} pool{pools.length === 1 ? "" : "s"}
                </option>
              ))}
              {f.offer && !offers.some(([k]) => k === f.offer) && <option value={f.offer}>{f.offer}</option>}
            </select>
          </U.Field>
          <U.Field label="Pods">
            <input
              aria-label="Rerun pods"
              type="number"
              min={1}
              max={256}
              value={f.pods}
              onChange={(e) => patchF({ pods: Math.max(1, Number(e.target.value) || 1) })}
            />
          </U.Field>
          <U.Field label="Zone">
            <select aria-label="Rerun zone" value={f.zone} onChange={(e) => patchF({ zone: e.target.value })}>
              <option value="">Wherever there is capacity</option>
              {zones.map((z) => (
                <option key={z} value={z}>
                  Pin to {z}
                </option>
              ))}
            </select>
          </U.Field>
          <U.Field label="Priority band">
            <select
              aria-label="Rerun priority"
              value={f.priority}
              onChange={(e) => patchF({ priority: e.target.value as PriorityBand })}
            >
              <option value="production">Production</option>
              <option value="interactive">Interactive</option>
              <option value="batch">Batch</option>
            </select>
          </U.Field>
          <U.Field label="Estimated duration (hours)">
            <input
              aria-label="Rerun estimated hours"
              type="number"
              min={0.25}
              step={0.25}
              value={f.hours}
              onChange={(e) => patchF({ hours: Number(e.target.value) || 1 })}
            />
          </U.Field>
        </div>
      </fieldset>

      {st.loadingRevision && (
        <div className="wf-muted-row">
          <LoaderCircle size={13} className="spin" aria-hidden="true" /> Loading revision v{st.version} hooks…
        </div>
      )}

      {hooksWithSchema.length > 0 && (
        <fieldset>
          <legend>
            <Code2 size={13} aria-hidden="true" /> Python Hook Inputs (One-Off Overrides)
          </legend>
          {hooksWithSchema.map((hook) => (
            <div key={hook.id} className="wf-rerun-hook-box">
              <div className="wf-item-card-title">
                <span className="wf-pill wf-pill-hook">{hook.target}</span>
                <strong>{hook.label}</strong>
                <code className="wf-item-card-sub">{hook.entrypoint}</code>
              </div>
              <div className="form-grid form-grid-two">
                {hook.input_schema.map((field) => {
                  const rawVal = hookInputs[hook.id]?.[field.name] ?? "";
                  const onVal = (v: string) =>
                    setHookInputs((p) => ({ ...p, [hook.id]: { ...(p[hook.id] ?? {}), [field.name]: v } }));
                  return (
                    <U.Field
                      key={field.name}
                      label={
                        <>
                          {field.name} <small>({field.value_type})</small>
                        </>
                      }
                      hint={field.description || undefined}
                    >
                      {field.value_type === "bool" ? (
                        <select
                          aria-label={`${hook.label} ${field.name}`}
                          value={rawVal === "true" ? "true" : "false"}
                          onChange={(e) => onVal(e.target.value)}
                        >
                          <option value="true">true</option>
                          <option value="false">false</option>
                        </select>
                      ) : (
                        <input
                          aria-label={`${hook.label} ${field.name}`}
                          type={field.value_type === "int" || field.value_type === "float" ? "number" : "text"}
                          step={field.value_type === "float" ? "any" : undefined}
                          value={rawVal}
                          onChange={(e) => onVal(e.target.value)}
                        />
                      )}
                    </U.Field>
                  );
                })}
              </div>
            </div>
          ))}
        </fieldset>
      )}

      <fieldset>
        <legend>Quick Parameter Overrides (Optional)</legend>
        <div className="form-grid form-grid-two">
          {(
            [
              ["trainer.learning_rate", "Override learning rate", "lrOverride", "Keep revision value"],
              ["trainer.total_batch_size", "Override batch size", "batchOverride", "Keep revision value"],
              ["trainer.max_training_steps", "Override max training steps", "stepsOverride", "Keep revision value"],
              [
                "EasyDeL Git ref override",
                "Override EasyDeL ref",
                "refOverride",
                st.activeRevision.runtime.resolved_commit?.slice(0, 10) || st.activeRevision.runtime.ref,
              ],
            ] as const
          ).map(([label, aria, key, placeholder]) => (
            <U.Field key={key} label={label}>
              <input
                aria-label={aria}
                value={f[key]}
                onChange={(e) => patchF({ [key]: e.target.value })}
                placeholder={placeholder}
              />
            </U.Field>
          ))}
        </div>
      </fieldset>
    </U.ModalShell>
  );
}
