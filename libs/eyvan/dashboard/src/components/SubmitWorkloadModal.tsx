// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertCircle, LoaderCircle, Plus, Terminal, Workflow, X } from "lucide-react";
import { Suspense, lazy, useEffect, useMemo, useState, type FormEvent } from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import { useModalAccessibility } from "../lib/useModalAccessibility";
import type {
  AvailableShape,
  EasyDeLCatalogResponse,
  EasyDeLRenderRequest,
  EasyDeLRenderResponse,
  EasyDeLTrainerSchemaResponse,
  EasyDeLValidateRequest,
  EasyDeLValidateResponse,
  EasyDeLWorkflowMode,
  PriorityBand,
  SubmitWorkloadInput,
  WorkflowCreateRequest,
  WorkflowCreateResponse,
  WorkflowDetailResponse,
  WorkflowLaunchRequest,
  WorkflowLaunchResponse,
  WorkflowListResponse,
  WorkflowPatchRequest,
  WorkflowPatchResponse,
  WorkflowRecord,
  WorkflowRevisionRecord,
  WorkloadDetail,
} from "../types";
import { LoadingState } from "./PageState";
import { Field, FormError } from "./ui";

const EasyDeLSubmitStudio = lazy(() =>
  import("./EasyDeLSubmitStudio").then((m) => ({ default: m.EasyDeLSubmitStudio })),
);

export interface EasyDeLSubmitBridge {
  getCatalog: (signal?: AbortSignal) => Promise<EasyDeLCatalogResponse>;
  getTrainerSchema: (trainerId: string, signal?: AbortSignal) => Promise<EasyDeLTrainerSchemaResponse>;
  validate: (input: EasyDeLValidateRequest, signal?: AbortSignal) => Promise<EasyDeLValidateResponse>;
  render: (input: EasyDeLRenderRequest, signal?: AbortSignal) => Promise<EasyDeLRenderResponse>;
  listWorkflows: (signal?: AbortSignal) => Promise<WorkflowListResponse>;
  getWorkflow: (workflowId: string, signal?: AbortSignal) => Promise<WorkflowDetailResponse>;
  createWorkflow: (input: WorkflowCreateRequest) => Promise<WorkflowCreateResponse>;
  updateWorkflow: (workflowId: string, patch: WorkflowPatchRequest) => Promise<WorkflowPatchResponse>;
  launchWorkflow: (workflowId: string, input: WorkflowLaunchRequest) => Promise<WorkflowLaunchResponse>;
}

export interface EditingWorkflowContext {
  workflow: WorkflowRecord;
  revision: WorkflowRevisionRecord;
}

interface SubmitWorkloadModalProps {
  open: boolean;
  project: string;
  shapes: AvailableShape[];
  loadingShapes?: boolean;
  shapesError?: string | null;
  onClose: () => void;
  onSubmit: (input: SubmitWorkloadInput) => Promise<WorkloadDetail>;
  easydelBridge?: EasyDeLSubmitBridge;
  initialTab?: "command" | "easydel";
  initialMode?: EasyDeLWorkflowMode;
  editingWorkflow?: EditingWorkflowContext | null;
  onWorkflowSaved?: (workflow: WorkflowRecord, launchedWorkload?: WorkloadDetail) => void;
}

const ANY_ZONE = "";
const INITIAL_FORM = {
  name: "",
  priority: "interactive" as PriorityBand,
  command: "",
  pods: 1,
  zone: ANY_ZONE,
  estimatedDurationHours: 8,
  checkpointable: false,
  checkpointHook: "",
  checkpointUri: "",
  environment: "",
  labels: "",
};

function parsePairs(value: string, field: string): Record<string, string> {
  if (!value.trim()) return {};
  return Object.fromEntries(
    value.split(",").map((entry) => {
      const pair = entry.trim();
      const sep = pair.indexOf("=");
      const key = pair.slice(0, sep);
      const val = pair.slice(sep + 1);
      if (sep < 1 || !key.trim() || !val.trim()) {
        throw new Error(`${field} must contain comma-separated key=value pairs with nonempty keys and values.`);
      }
      return [key, val];
    }),
  );
}

export function SubmitWorkloadModal({
  open,
  project,
  shapes,
  loadingShapes = false,
  shapesError = null,
  onClose,
  onSubmit,
  easydelBridge,
  initialTab = "command",
  initialMode = "sft",
  editingWorkflow = null,
  onWorkflowSaved,
}: SubmitWorkloadModalProps) {
  const [activeTab, setActiveTab] = useState<"command" | "easydel">(initialTab);
  const [form, setForm] = useState(INITIAL_FORM);
  const [selected, setSelected] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const dialogRef = useModalAccessibility(open, onClose, submitting);

  const offers = useMemo(() => {
    const grouped = new Map<string, AvailableShape[]>();
    for (const pool of shapes) {
      const key = `${pool.fleet}/${pool.shape}`;
      grouped.set(key, [...(grouped.get(key) ?? []), pool]);
    }
    return [...grouped.entries()].sort(([a], [b]) => a.localeCompare(b));
  }, [shapes]);

  const chosen = offers.find(([key]) => key === selected)?.[1] ?? [];
  const zones = [...new Set(chosen.map((p) => p.zone).filter((z): z is string => Boolean(z)))].sort();
  const classes = [...new Set(chosen.map((p) => p.capacityClass))].sort();

  useEffect(() => {
    if (!open) return;
    setActiveTab(initialTab);
    setForm(INITIAL_FORM);
    setError(null);
    setSelected("");
  }, [open, initialTab, initialMode, editingWorkflow]);

  useEffect(() => {
    if (open && offers.length === 1) {
      setSelected((cur) => (cur === "" ? offers[0][0] : cur));
    }
  }, [offers, open]);

  if (!open) return null;

  const set = <K extends keyof typeof form>(key: K, value: (typeof form)[K]) =>
    setForm((cur) => ({ ...cur, [key]: value }));

  const submitCommand = async (event: FormEvent) => {
    event.preventDefault();
    setError(null);
    const [fleet, shape] = selected.split("/", 2);
    if (!fleet || !shape) return setError("Choose the hardware to run on.");
    if (!form.command.trim()) return setError("A command is required.");
    if (form.pods < 1 || form.estimatedDurationHours <= 0) {
      return setError("Pod count and estimated duration must be greater than zero.");
    }
    if (form.checkpointable && (!form.checkpointHook.trim() || !form.checkpointUri.trim())) {
      return setError("A checkpointable job needs a hook and somewhere durable to write.");
    }
    setSubmitting(true);
    try {
      await onSubmit({
        fleet,
        shape,
        pods: form.pods,
        zone: form.zone || undefined,
        name: form.name.trim() || undefined,
        priority: form.priority,
        command: form.command.trim(),
        estimatedDurationSeconds: Math.round(form.estimatedDurationHours * 3600),
        checkpointable: form.checkpointable,
        checkpointHook: form.checkpointable ? form.checkpointHook.trim() : undefined,
        checkpointUri: form.checkpointable ? form.checkpointUri.trim() : undefined,
        environment: parsePairs(form.environment, "Environment"),
        labels: parsePairs(form.labels, "Labels"),
      });
      setForm(INITIAL_FORM);
      onClose();
    } catch (err) {
      setError(errorMessage(err, "Workload submission failed."));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="modal-layer" role="presentation">
      <button
        className="modal-scrim"
        type="button"
        onClick={onClose}
        disabled={submitting}
        aria-label="Close submit workload dialog"
      />
      <div
        className={`modal${activeTab === "easydel" ? " modal-wide" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-labelledby="submit-workload-title"
        ref={dialogRef}
      >
        <div className="modal-header">
          <div>
            <h2 id="submit-workload-title">
              {activeTab === "easydel"
                ? editingWorkflow
                  ? `Edit EasyDeL workflow · ${editingWorkflow.workflow.name}`
                  : "EasyDeL workflow studio"
                : "Run a job"}
            </h2>
            <p>
              {activeTab === "easydel"
                ? "Visual EasyDeL pipeline graph synced losslessly with eLarge YAML, custom repos@hash, and Python hooks."
                : "The pool supplies CPU, memory, accelerators and topology. Name the hardware and the command."}
            </p>
          </div>
          <button
            className="icon-button"
            type="button"
            onClick={onClose}
            disabled={submitting}
            aria-label="Close dialog"
            title="Close dialog"
          >
            <X size={19} />
          </button>
        </div>

        <div className="wf-modal-tabbar" role="tablist" aria-label="Submission mode">
          {(
            [
              ["command", "Command", Terminal],
              ["easydel", "EasyDeL", Workflow],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={activeTab === id}
              className={`wf-modal-tab${activeTab === id ? " wf-modal-tab-active" : ""}`}
              onClick={() => {
                setActiveTab(id);
                setError(null);
              }}
            >
              <Icon size={13} aria-hidden="true" />
              {label}
            </button>
          ))}
        </div>

        {activeTab === "command" ? (
          <form onSubmit={submitCommand}>
            <div className="modal-body">
              <FormError error={error} />
              <FormError error={shapesError} />
              {!shapesError && !loadingShapes && offers.length === 0 && (
                <div className="form-error" role="alert">
                  <AlertCircle size={16} />
                  No fleet is applied, so there is nothing to run on yet. Run <code>eyvan up</code> first.
                </div>
              )}

              <fieldset>
                <legend>Hardware</legend>
                <div className="form-grid form-grid-two">
                  <Field label="Shape" className="field field-wide">
                    <select
                      value={selected}
                      onChange={(e) => {
                        setSelected(e.target.value);
                        set("zone", ANY_ZONE);
                      }}
                      disabled={loadingShapes}
                      required
                    >
                      <option value="">{loadingShapes ? "Reading the fleet…" : "Choose hardware"}</option>
                      {offers.map(([key, pools]) => (
                        <option key={key} value={key}>
                          {key} · {pools.length} pool{pools.length === 1 ? "" : "s"}
                        </option>
                      ))}
                    </select>
                  </Field>
                  <div className="field">
                    <label>
                      <span>Pods</span>
                      <input
                        type="number"
                        min="1"
                        value={form.pods}
                        onChange={(e) => set("pods", Number(e.target.value))}
                      />
                    </label>
                    <small className="field-hint">Whole cells allocated together, atomically.</small>
                  </div>
                  <Field label="Zone">
                    <select value={form.zone} onChange={(e) => set("zone", e.target.value)}>
                      <option value={ANY_ZONE}>Wherever there is capacity</option>
                      {zones.map((z) => (
                        <option key={z} value={z}>
                          Pin to {z}
                        </option>
                      ))}
                    </select>
                  </Field>
                </div>
                {chosen.length > 0 && (
                  <p className="form-note">
                    {chosen.length === 1
                      ? `One pool, in ${chosen[0].zone ?? chosen[0].region}.`
                      : `${chosen.length} pools across ${zones.join(", ")}; the fleet places this where capacity is and carries the rest as alternates.`}{" "}
                    Capacity class: {classes.join(", ")}.
                  </p>
                )}
              </fieldset>

              <fieldset>
                <legend>Job</legend>
                <div className="form-grid form-grid-two">
                  <Field label="Command" className="field field-wide">
                    <textarea
                      rows={3}
                      value={form.command}
                      onChange={(e) => set("command", e.target.value)}
                      placeholder="python train.py --config configs/run.yaml"
                      required
                    />
                  </Field>
                  <div className="field">
                    <label>
                      <span>Name</span>
                      <input
                        value={form.name}
                        onChange={(e) => set("name", e.target.value)}
                        placeholder={selected || "fleet/shape"}
                      />
                    </label>
                    <small className="field-hint">Optional. Defaults to the fleet and shape.</small>
                  </div>
                  <Field label="Project">
                    <input value={project} readOnly aria-readonly="true" />
                  </Field>
                  <Field label="Priority band">
                    <select value={form.priority} onChange={(e) => set("priority", e.target.value as PriorityBand)}>
                      <option value="production">Production</option>
                      <option value="interactive">Interactive</option>
                      <option value="batch">Batch</option>
                    </select>
                  </Field>
                  <div className="field">
                    <label>
                      <span>Estimated duration (hours)</span>
                      <input
                        type="number"
                        min="0.25"
                        step="0.25"
                        value={form.estimatedDurationHours}
                        onChange={(e) => set("estimatedDurationHours", Number(e.target.value))}
                      />
                    </label>
                    <small className="field-hint">Every cost estimate is taken over this.</small>
                  </div>
                  <Field label="Environment">
                    <input
                      value={form.environment}
                      onChange={(e) => set("environment", e.target.value)}
                      placeholder="WANDB_PROJECT=runs,JAX_PLATFORMS=tpu"
                    />
                  </Field>
                  <Field label="Labels">
                    <input
                      value={form.labels}
                      onChange={(e) => set("labels", e.target.value)}
                      placeholder="team=research,env=prod"
                    />
                  </Field>
                </div>
              </fieldset>

              <fieldset>
                <legend>Surviving a reclamation</legend>
                <div className="form-grid form-grid-two">
                  <label className="checkbox-field field-wide">
                    <input
                      type="checkbox"
                      checked={form.checkpointable}
                      onChange={(e) => set("checkpointable", e.target.checked)}
                    />
                    <span>
                      <strong>Checkpointable</strong>
                      <small>
                        On spot this is the difference between resuming and starting over. The hook runs on the cell
                        before the job is stopped.
                      </small>
                    </span>
                  </label>
                  {form.checkpointable && (
                    <>
                      <Field label="Checkpoint hook" className="field field-wide">
                        <input
                          value={form.checkpointHook}
                          onChange={(e) => set("checkpointHook", e.target.value)}
                          placeholder="python scripts/checkpoint.py"
                          required
                        />
                      </Field>
                      <Field label="Checkpoint output" className="field field-wide">
                        <input
                          value={form.checkpointUri}
                          onChange={(e) => set("checkpointUri", e.target.value)}
                          placeholder="a durable URI the hook writes to"
                          required
                        />
                      </Field>
                    </>
                  )}
                </div>
              </fieldset>
            </div>
            <div className="modal-footer">
              <button className="button button-secondary" type="button" onClick={onClose} disabled={submitting}>
                Cancel
              </button>
              <button className="button button-primary" type="submit" disabled={submitting || offers.length === 0}>
                {submitting ? <LoaderCircle className="spin" size={16} /> : <Plus size={16} />}
                {submitting ? "Submitting" : "Run"}
              </button>
            </div>
          </form>
        ) : (
          <Suspense
            fallback={
              <div className="modal-body">
                <LoadingState label="Loading EasyDeL Studio" />
              </div>
            }
          >
            <EasyDeLSubmitStudio
              key={`${editingWorkflow?.workflow.id ?? "new"}:${initialMode}`}
              shapes={shapes}
              singleOffer={offers.length === 1 ? offers[0][0] : undefined}
              hasOffers={offers.length > 0}
              easydelBridge={easydelBridge}
              initialMode={initialMode}
              editingWorkflow={editingWorkflow}
              submitting={submitting}
              setSubmitting={setSubmitting}
              error={error}
              setError={setError}
              onClose={onClose}
              onSubmit={onSubmit}
              onWorkflowSaved={onWorkflowSaved}
            />
          </Suspense>
        )}
      </div>
    </div>
  );
}
