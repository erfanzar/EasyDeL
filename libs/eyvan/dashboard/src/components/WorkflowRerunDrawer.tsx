// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Code2, LoaderCircle, Rocket, X } from "lucide-react";
import { useEffect, useMemo, useState, type FormEvent } from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import { useModalAccessibility } from "../lib/useModalAccessibility";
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
import { Field, FormError } from "./ui";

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

const getHookBaselineRaw = (hook: WorkflowCallableHook, field: HookInputField) =>
  hook.inputs[field.name] !== undefined ? hook.inputs[field.name] : (field.default ?? "");

const formatHookVal = (val: unknown, vt: HookInputValueType) =>
  val == null ? "" : vt === "json" && typeof val !== "string" ? JSON.stringify(val) : String(val);

function buildInitialHookInputs(rev: WorkflowRevisionRecord): Record<string, Record<string, string>> {
  const out: Record<string, Record<string, string>> = {};
  for (const h of rev.runtime.python_hooks) {
    if (!h.enabled || !h.input_schema.length) continue;
    out[h.id] = Object.fromEntries(
      h.input_schema.map((f) => [f.name, formatHookVal(getHookBaselineRaw(h, f), f.value_type)]),
    );
  }
  return out;
}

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
  const [version, setVersion] = useState(revision.version);
  const [activeRevision, setActiveRevision] = useState<WorkflowRevisionRecord>(revision);
  const [loadingRevision, setLoadingRevision] = useState(false);
  const [f, setF] = useState({
    offer:
      revision.hardware.fleet && revision.hardware.shape ? `${revision.hardware.fleet}/${revision.hardware.shape}` : "",
    pods: revision.hardware.pods,
    zone: revision.hardware.zone ?? "",
    priority: revision.hardware.priority_band as PriorityBand,
    hours: Math.max(0.25, Math.round((revision.hardware.estimated_duration_seconds / 3600) * 100) / 100),
    launchName: "",
    refOverride: "",
    lrOverride: "",
    batchOverride: "",
    stepsOverride: "",
  });
  const [hookInputs, setHookInputs] = useState<Record<string, Record<string, string>>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const dialogRef = useModalAccessibility(open, onClose, busy);

  const offers = useMemo(() => {
    const grouped = new Map<string, AvailableShape[]>();
    for (const pool of shapes) {
      const k = `${pool.fleet}/${pool.shape}`;
      grouped.set(k, [...(grouped.get(k) ?? []), pool]);
    }
    return [...grouped.entries()].sort(([a], [b]) => a.localeCompare(b));
  }, [shapes]);

  const zones = [
    ...new Set(
      (offers.find(([k]) => k === f.offer)?.[1] ?? []).map((p) => p.zone).filter((z): z is string => Boolean(z)),
    ),
  ].sort();
  const revisionReady = !loadingRevision && activeRevision.version === version;
  const hooksWithSchema = useMemo(
    () =>
      revisionReady ? activeRevision.runtime.python_hooks.filter((h) => h.enabled && h.input_schema.length > 0) : [],
    [activeRevision.runtime.python_hooks, revisionReady],
  );

  useEffect(() => {
    if (!open) return;
    setVersion(revision.version);
    setActiveRevision(revision);
    setLoadingRevision(false);
    const hw = revision.hardware;
    setF({
      offer: hw.fleet && hw.shape ? `${hw.fleet}/${hw.shape}` : offers.length === 1 ? offers[0][0] : "",
      pods: hw.pods,
      zone: hw.zone ?? "",
      priority: hw.priority_band,
      hours: Math.max(0.25, Math.round((hw.estimated_duration_seconds / 3600) * 100) / 100),
      launchName: "",
      refOverride: "",
      lrOverride: "",
      batchOverride: "",
      stepsOverride: "",
    });
    setHookInputs(buildInitialHookInputs(revision));
    setError(null);
  }, [open, offers, revision]);

  useEffect(() => {
    if (!open) return;
    if (version === revision.version) {
      setActiveRevision(revision);
      setHookInputs(buildInitialHookInputs(revision));
      setLoadingRevision(false);
      return;
    }
    if (!loadRevision) {
      setHookInputs({});
      setLoadingRevision(false);
      return;
    }
    const controller = new AbortController();
    setLoadingRevision(true);
    setError(null);
    loadRevision(version, controller.signal)
      .then((res) => {
        if (controller.signal.aborted) return;
        setActiveRevision(res.revision);
        setHookInputs(buildInitialHookInputs(res.revision));
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setHookInputs({});
        setError(errorMessage(err, `Unable to load revision v${version}.`));
      })
      .finally(() => !controller.signal.aborted && setLoadingRevision(false));
    return () => controller.abort();
  }, [loadRevision, open, revision, version]);

  if (!open) return null;

  const set = <K extends keyof typeof f>(k: K, v: (typeof f)[K]) => setF((cur) => ({ ...cur, [k]: v }));

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setError(null);
    const [fleet, shape] = f.offer.split("/", 2);
    if (!fleet || !shape) return setError("Choose a fleet and hardware shape to launch on.");

    const configOverrides: Record<string, unknown> = {};
    const parseOverrides: Array<[string, string, boolean, string]> = [
      [f.lrOverride, "trainer.learning_rate", false, "Learning rate override must be a valid number."],
      [f.batchOverride, "trainer.total_batch_size", true, "Batch size override must be a positive integer."],
      [f.stepsOverride, "trainer.max_training_steps", true, "Max training steps override must be a positive integer."],
    ];
    for (const [raw, key, posInt, msg] of parseOverrides) {
      if (!raw.trim()) continue;
      const n = posInt ? Number.parseInt(raw.trim(), 10) : Number(raw.trim());
      if (!Number.isFinite(n) || (posInt && n <= 0)) return setError(msg);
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
        const baseRaw = getHookBaselineRaw(hook, field);
        const base =
          typeof baseRaw === "string" && field.value_type !== "str"
            ? parseOverrideValue(baseRaw, field.value_type)
            : baseRaw;
        if (!valuesEqual(parsed, base)) typed[field.name] = parsed;
      }
      if (Object.keys(typed).length) hookOverrides[hook.id] = typed;
    }

    setBusy(true);
    try {
      await onLaunch({
        version,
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
      setError(errorMessage(err, "Unable to launch workflow."));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-layer" role="presentation">
      <button type="button" className="modal-scrim" aria-label="Close rerun drawer" disabled={busy} onClick={onClose} />
      <div
        className="modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="wf-rerun-title"
        ref={dialogRef}
        data-testid="workflow-rerun-drawer"
      >
        <div className="modal-header">
          <div>
            <h2 id="wf-rerun-title">Launch / Rerun · {workflow.name}</h2>
            <p>
              Launches under your project quota and policy with an automatic Idempotency-Key. Tweak hardware or custom
              Python hook inputs without creating a new revision.
            </p>
          </div>
          <button
            type="button"
            className="icon-button"
            aria-label="Close rerun dialog"
            disabled={busy}
            onClick={onClose}
          >
            <X size={18} />
          </button>
        </div>

        <form onSubmit={(e) => void handleSubmit(e)}>
          <div className="modal-body">
            <FormError error={error} />
            <fieldset>
              <legend>Target &amp; Revision</legend>
              <div className="form-grid form-grid-two">
                <Field label="Workflow revision">
                  <select
                    aria-label="Launch revision"
                    value={version}
                    onChange={(e) => setVersion(Number(e.target.value))}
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
                </Field>
                <Field label="Run name (optional)">
                  <input
                    aria-label="Launch run name"
                    value={f.launchName}
                    onChange={(e) => set("launchName", e.target.value)}
                    placeholder={`${workflow.name}-v${version}`}
                  />
                </Field>
                <Field label="Hardware shape" className="field field-wide">
                  <select
                    aria-label="Rerun hardware shape"
                    value={f.offer}
                    onChange={(e) => setF((cur) => ({ ...cur, offer: e.target.value, zone: "" }))}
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
                </Field>
                <Field label="Pods">
                  <input
                    aria-label="Rerun pods"
                    type="number"
                    min={1}
                    max={256}
                    value={f.pods}
                    onChange={(e) => set("pods", Math.max(1, Number(e.target.value) || 1))}
                  />
                </Field>
                <Field label="Zone">
                  <select aria-label="Rerun zone" value={f.zone} onChange={(e) => set("zone", e.target.value)}>
                    <option value="">Wherever there is capacity</option>
                    {zones.map((z) => (
                      <option key={z} value={z}>
                        Pin to {z}
                      </option>
                    ))}
                  </select>
                </Field>
                <Field label="Priority band">
                  <select
                    aria-label="Rerun priority"
                    value={f.priority}
                    onChange={(e) => set("priority", e.target.value as PriorityBand)}
                  >
                    <option value="production">Production</option>
                    <option value="interactive">Interactive</option>
                    <option value="batch">Batch</option>
                  </select>
                </Field>
                <Field label="Estimated duration (hours)">
                  <input
                    aria-label="Rerun estimated hours"
                    type="number"
                    min={0.25}
                    step={0.25}
                    value={f.hours}
                    onChange={(e) => set("hours", Number(e.target.value) || 1)}
                  />
                </Field>
              </div>
            </fieldset>

            {loadingRevision && (
              <div className="wf-muted-row">
                <LoaderCircle size={13} className="spin" aria-hidden="true" /> Loading revision v{version} hooks…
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
                          <label key={field.name} className="field">
                            <span>
                              {field.name} <small>({field.value_type})</small>
                            </span>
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
                            {field.description && <small className="field-hint">{field.description}</small>}
                          </label>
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
                    [
                      "trainer.max_training_steps",
                      "Override max training steps",
                      "stepsOverride",
                      "Keep revision value",
                    ],
                    [
                      "EasyDeL Git ref override",
                      "Override EasyDeL ref",
                      "refOverride",
                      activeRevision.runtime.resolved_commit?.slice(0, 10) || activeRevision.runtime.ref,
                    ],
                  ] as const
                ).map(([label, aria, key, placeholder]) => (
                  <Field key={key} label={label}>
                    <input
                      aria-label={aria}
                      value={f[key]}
                      onChange={(e) => set(key, e.target.value)}
                      placeholder={placeholder}
                    />
                  </Field>
                ))}
              </div>
            </fieldset>
          </div>
          <div className="modal-footer">
            <button type="button" className="button button-secondary" disabled={busy} onClick={onClose}>
              Cancel
            </button>
            <button type="submit" className="button button-primary" disabled={busy || loadingRevision || !f.offer}>
              {busy ? <LoaderCircle size={15} className="spin" /> : <Rocket size={15} aria-hidden="true" />}
              {busy ? "Launching…" : `Launch v${version}`}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
