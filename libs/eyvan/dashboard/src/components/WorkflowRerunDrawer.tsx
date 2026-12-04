// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertCircle, Code2, LoaderCircle, Rocket, X } from "lucide-react";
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
  if (type === "int") {
    const n = Number.parseInt(raw, 10);
    return Number.isFinite(n) ? n : 0;
  }
  if (type === "float") {
    const n = Number.parseFloat(raw);
    return Number.isFinite(n) ? n : 0;
  }
  if (type === "json") {
    try {
      return JSON.parse(raw);
    } catch {
      return raw;
    }
  }
  return raw;
}

function getHookBaselineRaw(hook: WorkflowCallableHook, field: HookInputField): unknown {
  return hook.inputs[field.name] !== undefined ? hook.inputs[field.name] : (field.default ?? "");
}

function formatHookInputValue(val: unknown, valueType: HookInputValueType): string {
  if (val === null || val === undefined) return "";
  return valueType === "json" && typeof val !== "string" ? JSON.stringify(val) : String(val);
}

function buildInitialHookInputs(rev: WorkflowRevisionRecord): Record<string, Record<string, string>> {
  const initialHooks: Record<string, Record<string, string>> = {};
  for (const hook of rev.runtime.python_hooks) {
    if (!hook.enabled || hook.input_schema.length === 0) continue;
    initialHooks[hook.id] = {};
    for (const field of hook.input_schema) {
      initialHooks[hook.id][field.name] = formatHookInputValue(getHookBaselineRaw(hook, field), field.value_type);
    }
  }
  return initialHooks;
}

function valuesEqual(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (typeof a === "object" && a !== null && typeof b === "object" && b !== null) {
    try {
      return JSON.stringify(a) === JSON.stringify(b);
    } catch {
      return false;
    }
  }
  return false;
}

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
  const [selectedOffer, setSelectedOffer] = useState(
    revision.hardware.fleet && revision.hardware.shape ? `${revision.hardware.fleet}/${revision.hardware.shape}` : "",
  );
  const [pods, setPods] = useState(revision.hardware.pods);
  const [zone, setZone] = useState(revision.hardware.zone ?? "");
  const [priority, setPriority] = useState<PriorityBand>(revision.hardware.priority_band);
  const [hours, setHours] = useState(
    Math.max(0.25, Math.round((revision.hardware.estimated_duration_seconds / 3600) * 100) / 100),
  );
  const [launchName, setLaunchName] = useState("");
  const [refOverride, setRefOverride] = useState("");
  const [lrOverride, setLrOverride] = useState("");
  const [batchOverride, setBatchOverride] = useState("");
  const [stepsOverride, setStepsOverride] = useState("");
  const [hookInputs, setHookInputs] = useState<Record<string, Record<string, string>>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const dialogRef = useModalAccessibility(open, onClose, busy);

  const offers = useMemo(() => {
    const grouped = new Map<string, AvailableShape[]>();
    for (const pool of shapes) {
      const key = `${pool.fleet}/${pool.shape}`;
      grouped.set(key, [...(grouped.get(key) ?? []), pool]);
    }
    return [...grouped.entries()].sort(([a], [b]) => a.localeCompare(b));
  }, [shapes]);

  const chosenPools = offers.find(([k]) => k === selectedOffer)?.[1] ?? [];
  const zones = [...new Set(chosenPools.map((p) => p.zone).filter((z): z is string => Boolean(z)))].sort();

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
    const defaultOffer =
      revision.hardware.fleet && revision.hardware.shape
        ? `${revision.hardware.fleet}/${revision.hardware.shape}`
        : offers.length === 1
          ? offers[0][0]
          : "";
    setSelectedOffer(defaultOffer);
    setPods(revision.hardware.pods);
    setZone(revision.hardware.zone ?? "");
    setPriority(revision.hardware.priority_band);
    setHours(Math.max(0.25, Math.round((revision.hardware.estimated_duration_seconds / 3600) * 100) / 100));
    setLaunchName("");
    setRefOverride("");
    setLrOverride("");
    setBatchOverride("");
    setStepsOverride("");
    setHookInputs(buildInitialHookInputs(revision));
    setError(null);
  }, [open, offers, revision]);

  // When the user selects an older revision, load that revision's hooks and defaults so overrides never mismatch.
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
      .catch((loadErr: unknown) => {
        if (controller.signal.aborted) return;
        setHookInputs({});
        setError(errorMessage(loadErr, `Unable to load revision v${version}.`));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingRevision(false);
      });
    return () => controller.abort();
  }, [loadRevision, open, revision, version]);

  if (!open) return null;

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setError(null);
    const [fleet, shape] = selectedOffer.split("/", 2);
    if (!fleet || !shape) {
      setError("Choose a fleet and hardware shape to launch on.");
      return;
    }

    const configOverrides: Record<string, unknown> = {};
    if (lrOverride.trim()) {
      const n = Number(lrOverride.trim());
      if (!Number.isFinite(n)) {
        setError("Learning rate override must be a valid number.");
        return;
      }
      configOverrides["trainer.learning_rate"] = n;
    }
    if (batchOverride.trim()) {
      const n = Number.parseInt(batchOverride.trim(), 10);
      if (!Number.isFinite(n) || n <= 0) {
        setError("Batch size override must be a positive integer.");
        return;
      }
      configOverrides["trainer.total_batch_size"] = n;
    }
    if (stepsOverride.trim()) {
      const n = Number.parseInt(stepsOverride.trim(), 10);
      if (!Number.isFinite(n) || n <= 0) {
        setError("Max training steps override must be a positive integer.");
        return;
      }
      configOverrides["trainer.max_training_steps"] = n;
    }

    const hookOverrides: Record<string, Record<string, unknown>> = {};
    for (const hook of hooksWithSchema) {
      const vals = hookInputs[hook.id];
      if (!vals) continue;
      const typed: Record<string, unknown> = {};
      for (const field of hook.input_schema) {
        const raw = vals[field.name];
        if (raw === undefined) continue;
        const parsed = parseOverrideValue(raw, field.value_type);
        const baselineRaw = getHookBaselineRaw(hook, field);
        const baseline =
          typeof baselineRaw === "string" && field.value_type !== "str"
            ? parseOverrideValue(baselineRaw, field.value_type)
            : baselineRaw;
        if (!valuesEqual(parsed, baseline)) {
          typed[field.name] = parsed;
        }
      }
      if (Object.keys(typed).length > 0) hookOverrides[hook.id] = typed;
    }

    setBusy(true);
    try {
      await onLaunch({
        version,
        fleet,
        shape,
        pods,
        zone: zone || undefined,
        name: launchName.trim() || undefined,
        priority_band: priority,
        estimated_duration_seconds: Math.max(60, Math.round(hours * 3600)),
        ...(Object.keys(configOverrides).length > 0 ? { config_overrides: configOverrides } : {}),
        ...(Object.keys(hookOverrides).length > 0 ? { hook_inputs_overrides: hookOverrides } : {}),
        ...(refOverride.trim() ? { ref_override: refOverride.trim() } : {}),
      });
      onClose();
    } catch (launchErr) {
      setError(errorMessage(launchErr, "Unable to launch workflow."));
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
            {error && (
              <div className="form-error" role="alert">
                <AlertCircle size={15} />
                {error}
              </div>
            )}

            <fieldset>
              <legend>Target &amp; Revision</legend>
              <div className="form-grid form-grid-two">
                <label className="field">
                  <span>Workflow revision</span>
                  <select
                    aria-label="Launch revision"
                    value={version}
                    onChange={(e) => setVersion(Number(e.target.value))}
                  >
                    {revisions.length > 0 ? (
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
                </label>
                <label className="field">
                  <span>Run name (optional)</span>
                  <input
                    aria-label="Launch run name"
                    value={launchName}
                    onChange={(e) => setLaunchName(e.target.value)}
                    placeholder={`${workflow.name}-v${version}`}
                  />
                </label>
                <label className="field field-wide">
                  <span>Hardware shape</span>
                  <select
                    aria-label="Rerun hardware shape"
                    value={selectedOffer}
                    onChange={(e) => {
                      setSelectedOffer(e.target.value);
                      setZone("");
                    }}
                    required
                  >
                    <option value="">Choose hardware</option>
                    {offers.map(([key, pools]) => (
                      <option key={key} value={key}>
                        {key} · {pools.length} pool{pools.length === 1 ? "" : "s"}
                      </option>
                    ))}
                    {selectedOffer && !offers.some(([k]) => k === selectedOffer) && (
                      <option value={selectedOffer}>{selectedOffer}</option>
                    )}
                  </select>
                </label>
                <label className="field">
                  <span>Pods</span>
                  <input
                    aria-label="Rerun pods"
                    type="number"
                    min={1}
                    max={256}
                    value={pods}
                    onChange={(e) => setPods(Math.max(1, Number(e.target.value) || 1))}
                  />
                </label>
                <label className="field">
                  <span>Zone</span>
                  <select aria-label="Rerun zone" value={zone} onChange={(e) => setZone(e.target.value)}>
                    <option value="">Wherever there is capacity</option>
                    {zones.map((z) => (
                      <option key={z} value={z}>
                        Pin to {z}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="field">
                  <span>Priority band</span>
                  <select
                    aria-label="Rerun priority"
                    value={priority}
                    onChange={(e) => setPriority(e.target.value as PriorityBand)}
                  >
                    <option value="production">Production</option>
                    <option value="interactive">Interactive</option>
                    <option value="batch">Batch</option>
                  </select>
                </label>
                <label className="field">
                  <span>Estimated duration (hours)</span>
                  <input
                    aria-label="Rerun estimated hours"
                    type="number"
                    min={0.25}
                    step={0.25}
                    value={hours}
                    onChange={(e) => setHours(Number(e.target.value) || 1)}
                  />
                </label>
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
                        return (
                          <label key={field.name} className="field">
                            <span>
                              {field.name} <small>({field.value_type})</small>
                            </span>
                            {field.value_type === "bool" ? (
                              <select
                                aria-label={`${hook.label} ${field.name}`}
                                value={rawVal === "true" ? "true" : "false"}
                                onChange={(e) =>
                                  setHookInputs((prev) => ({
                                    ...prev,
                                    [hook.id]: { ...(prev[hook.id] ?? {}), [field.name]: e.target.value },
                                  }))
                                }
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
                                onChange={(e) =>
                                  setHookInputs((prev) => ({
                                    ...prev,
                                    [hook.id]: { ...(prev[hook.id] ?? {}), [field.name]: e.target.value },
                                  }))
                                }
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
                <label className="field">
                  <span>trainer.learning_rate</span>
                  <input
                    aria-label="Override learning rate"
                    value={lrOverride}
                    onChange={(e) => setLrOverride(e.target.value)}
                    placeholder="Keep revision value"
                  />
                </label>
                <label className="field">
                  <span>trainer.total_batch_size</span>
                  <input
                    aria-label="Override batch size"
                    value={batchOverride}
                    onChange={(e) => setBatchOverride(e.target.value)}
                    placeholder="Keep revision value"
                  />
                </label>
                <label className="field">
                  <span>trainer.max_training_steps</span>
                  <input
                    aria-label="Override max training steps"
                    value={stepsOverride}
                    onChange={(e) => setStepsOverride(e.target.value)}
                    placeholder="Keep revision value"
                  />
                </label>
                <label className="field">
                  <span>EasyDeL Git ref override</span>
                  <input
                    aria-label="Override EasyDeL ref"
                    value={refOverride}
                    onChange={(e) => setRefOverride(e.target.value)}
                    placeholder={activeRevision.runtime.resolved_commit?.slice(0, 10) || activeRevision.runtime.ref}
                  />
                </label>
              </div>
            </fieldset>
          </div>

          <div className="modal-footer">
            <button type="button" className="button button-secondary" disabled={busy} onClick={onClose}>
              Cancel
            </button>
            <button
              type="submit"
              className="button button-primary"
              disabled={busy || loadingRevision || !selectedOffer}
            >
              {busy ? <LoaderCircle size={15} className="spin" /> : <Rocket size={15} aria-hidden="true" />}
              {busy ? "Launching…" : `Launch v${version}`}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
