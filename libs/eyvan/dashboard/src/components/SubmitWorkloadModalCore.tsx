// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { Suspense, useEffect, useMemo, type ComponentType, type FormEvent } from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import { groupShapeOffers } from "../lib/format";
import type * as T from "../types";
import type { EasyDeLSubmitStudioProps } from "./EasyDeLSubmitStudio";
import { LoadingState } from "./ui";
import * as U from "./ui";

export interface EasyDeLSubmitBridge {
  getCatalog: (signal?: AbortSignal) => Promise<T.EasyDeLCatalogResponse>;
  getTrainerSchema: (trainerId: string, signal?: AbortSignal) => Promise<T.EasyDeLTrainerSchemaResponse>;
  validate: (input: T.EasyDeLValidateRequest, signal?: AbortSignal) => Promise<T.EasyDeLValidateResponse>;
  render: (input: T.EasyDeLRenderRequest, signal?: AbortSignal) => Promise<T.EasyDeLRenderResponse>;
  listWorkflows: (signal?: AbortSignal) => Promise<T.WorkflowListResponse>;
  getWorkflow: (workflowId: string, signal?: AbortSignal) => Promise<T.WorkflowDetailResponse>;
  createWorkflow: (input: T.WorkflowCreateRequest) => Promise<T.WorkflowCreateResponse>;
  updateWorkflow: (workflowId: string, patch: T.WorkflowPatchRequest) => Promise<T.WorkflowPatchResponse>;
  launchWorkflow: (workflowId: string, input: T.WorkflowLaunchRequest) => Promise<T.WorkflowLaunchResponse>;
}

export interface EditingWorkflowContext {
  workflow: T.WorkflowRecord;
  revision: T.WorkflowRevisionRecord;
}

export interface SubmitWorkloadModalProps {
  open: boolean;
  project: string;
  shapes: T.AvailableShape[];
  loadingShapes?: boolean;
  shapesError?: string | null;
  onClose: () => void;
  onSubmit: (input: T.SubmitWorkloadInput) => Promise<T.WorkloadDetail>;
  easydelBridge?: EasyDeLSubmitBridge;
  initialTab?: "command" | "easydel";
  initialMode?: T.EasyDeLWorkflowMode;
  editingWorkflow?: EditingWorkflowContext | null;
  onWorkflowSaved?: (workflow: T.WorkflowRecord, launchedWorkload?: T.WorkloadDetail) => void;
}

const INITIAL_FORM = {
  name: "",
  priority: "interactive" as T.PriorityBand,
  command: "",
  pods: 1,
  zone: "",
  estimatedDurationHours: 8,
  checkpointable: false,
  checkpointHook: "",
  checkpointUri: "",
  environment: "",
  labels: "",
};
const PRIORITIES: readonly U.SelectOpt[] = [
  ["production", "Production"],
  ["interactive", "Interactive"],
  ["batch", "Batch"],
];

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

export function SubmitWorkloadModalCore({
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
  StudioComponent,
}: SubmitWorkloadModalProps & { StudioComponent: ComponentType<EasyDeLSubmitStudioProps> }) {
  const [st, patch] = U.usePatch({
    activeTab: initialTab as "command" | "easydel",
    selected: "",
    error: null as string | null,
    submitting: false,
  });
  const [form, patchF, setF, resetForm] = U.useForm(INITIAL_FORM);

  const offers = useMemo(() => groupShapeOffers(shapes), [shapes]);
  const chosen = offers.find(([k]) => k === st.selected)?.[1] ?? [];
  const zones = [...new Set(chosen.map((p) => p.zone).filter((z): z is string => Boolean(z)))].sort();
  const classes = [...new Set(chosen.map((p) => p.capacityClass))].sort();

  useEffect(() => {
    if (!open) return;
    patch({ activeTab: initialTab, error: null, selected: "" });
    resetForm(INITIAL_FORM);
  }, [open, initialTab, initialMode, editingWorkflow, patch, resetForm]);

  useEffect(() => {
    if (open && offers.length === 1) patch((p) => (p.selected === "" ? { selected: offers[0][0] } : {}));
  }, [offers, open, patch]);

  const submitCommand = async (event: FormEvent) => {
    event.preventDefault();
    patch({ error: null });
    const [fleet, shape] = st.selected.split("/", 2);
    if (!fleet || !shape) return patch({ error: "Choose the hardware to run on." });
    if (!form.command.trim()) return patch({ error: "A command is required." });
    if (form.pods < 1 || form.estimatedDurationHours <= 0)
      return patch({ error: "Pod count and estimated duration must be greater than zero." });
    if (form.checkpointable && (!form.checkpointHook.trim() || !form.checkpointUri.trim()))
      return patch({ error: "A checkpointable job needs a hook and somewhere durable to write." });
    patch({ submitting: true });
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
      resetForm(INITIAL_FORM);
      onClose();
    } catch (err) {
      patch({ error: errorMessage(err, "Workload submission failed.") });
    } finally {
      patch({ submitting: false });
    }
  };

  return (
    <U.ModalShell
      open={open}
      onClose={onClose}
      busy={st.submitting}
      className={U.cx("modal", st.activeTab === "easydel" && "modal-wide")}
      scrimLabel="Close submit workload dialog"
      closeLabel="Close dialog"
      title={
        st.activeTab === "easydel"
          ? editingWorkflow
            ? `Edit EasyDeL workflow · ${editingWorkflow.workflow.name}`
            : "EasyDeL workflow studio"
          : "Run a job"
      }
      subtitle={
        st.activeTab === "easydel"
          ? "Visual EasyDeL pipeline graph synced losslessly with eLarge YAML, custom repos@hash, and Python hooks."
          : "The pool supplies CPU, memory, accelerators and topology. Name the hardware and the command."
      }
      headerAfter={
        <div className="wf-modal-tabbar" role="tablist" aria-label="Submission mode">
          {(
            [
              ["command", "Command", Ic.Terminal],
              ["easydel", "EasyDeL", Ic.Workflow],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={st.activeTab === id}
              className={U.cx("wf-modal-tab", st.activeTab === id && "wf-modal-tab-active")}
              onClick={() => patch({ activeTab: id, error: null })}
            >
              {U.ico(Icon, 13)}
              {label}
            </button>
          ))}
        </div>
      }
      rawBody
    >
      {st.activeTab === "command" ? (
        <form onSubmit={(e) => void submitCommand(e)}>
          <div className="modal-body">
            <U.FormError error={st.error} />
            <U.FormError error={shapesError} />
            {!shapesError && !loadingShapes && offers.length === 0 && (
              <div className="form-error" role="alert">
                <Ic.AlertCircle size={16} />
                No fleet is applied, so there is nothing to run on yet. Run <code>eyvan up</code> first.
              </div>
            )}
            <fieldset>
              <legend>Hardware</legend>
              <div className="form-grid form-grid-two">
                <U.Field label="Shape" className="field field-wide">
                  <select
                    value={st.selected}
                    onChange={(e) => {
                      patch({ selected: e.target.value });
                      patchF({ zone: "" });
                    }}
                    disabled={loadingShapes}
                    required
                  >
                    <option value="">{loadingShapes ? "Reading the fleet…" : "Choose hardware"}</option>
                    {offers.map(([key, pools]) => (
                      <option key={key} value={key}>
                        {key} · {U.plural(pools.length, "pool")}
                      </option>
                    ))}
                  </select>
                </U.Field>
                {U.inp("Pods", form.pods, (v) => patchF({ pods: Number(v) }), {
                  type: "number",
                  min: 1,
                  hint: "Whole cells allocated together, atomically.",
                })}
                {U.fieldSel(
                  "Zone",
                  form.zone,
                  setF("zone"),
                  zones.map((z) => [z, `Pin to ${z}`]),
                  {
                    empty: "Wherever there is capacity",
                  },
                )}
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
                <U.Field label="Command" className="field field-wide">
                  <textarea
                    rows={3}
                    value={form.command}
                    onChange={(e) => patchF({ command: e.target.value })}
                    placeholder="python train.py --config configs/run.yaml"
                    required
                  />
                </U.Field>
                {U.inp("Name", form.name, setF("name"), {
                  ph: st.selected || "fleet/shape",
                  hint: "Optional. Defaults to the fleet and shape.",
                })}
                {U.inp("Project", project, () => undefined, { readOnly: true })}
                {U.fieldSel(
                  "Priority band",
                  form.priority,
                  (v) => patchF({ priority: v as T.PriorityBand }),
                  PRIORITIES,
                )}
                {U.inp(
                  "Estimated duration (hours)",
                  form.estimatedDurationHours,
                  (v) => patchF({ estimatedDurationHours: Number(v) }),
                  {
                    type: "number",
                    min: 0.25,
                    step: 0.25,
                    hint: "Every cost estimate is taken over this.",
                  },
                )}
                {U.inp("Environment", form.environment, setF("environment"), {
                  ph: "WANDB_PROJECT=runs,JAX_PLATFORMS=tpu",
                })}
                {U.inp("Labels", form.labels, setF("labels"), { ph: "team=research,env=prod" })}
              </div>
            </fieldset>

            <fieldset>
              <legend>Surviving a reclamation</legend>
              <div className="form-grid form-grid-two">
                <label className="checkbox-field field-wide">
                  <input
                    type="checkbox"
                    checked={form.checkpointable}
                    onChange={(e) => patchF({ checkpointable: e.target.checked })}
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
                    {U.inp("Checkpoint hook", form.checkpointHook, setF("checkpointHook"), {
                      cls: "field field-wide",
                      ph: "python scripts/checkpoint.py",
                      required: true,
                    })}
                    {U.inp("Checkpoint output", form.checkpointUri, setF("checkpointUri"), {
                      cls: "field field-wide",
                      ph: "a durable URI the hook writes to",
                      required: true,
                    })}
                  </>
                )}
              </div>
            </fieldset>
          </div>
          <div className="modal-footer">
            {U.btn("Cancel", onClose, { dis: st.submitting })}
            <button className="button button-primary" type="submit" disabled={st.submitting || offers.length === 0}>
              {st.submitting ? <Ic.LoaderCircle className="spin" size={16} /> : <Ic.Plus size={16} />}
              {st.submitting ? "Submitting" : "Run"}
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
          <StudioComponent
            key={`${editingWorkflow?.workflow.id ?? "new"}:${initialMode}`}
            shapes={shapes}
            singleOffer={offers.length === 1 ? offers[0][0] : undefined}
            hasOffers={offers.length > 0}
            easydelBridge={easydelBridge}
            initialMode={initialMode}
            editingWorkflow={editingWorkflow}
            submitting={st.submitting}
            setSubmitting={(submitting) => patch({ submitting })}
            error={st.error}
            setError={(error) => patch({ error })}
            onClose={onClose}
            onSubmit={onSubmit}
            onWorkflowSaved={onWorkflowSaved}
          />
        </Suspense>
      )}
    </U.ModalShell>
  );
}
