// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { Suspense, useEffect, useMemo, useRef, type ComponentType, type FormEvent } from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import { groupShapeOffers, podsHint, zonesForOffer } from "../lib/format";
import { pinnedZone, startingValues } from "../lib/resubmit";
import type * as T from "../types";
import type { EasyDeLSubmitStudioProps } from "./EasyDeLSubmitStudio";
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
  /** Free cells and waiting jobs. The form works without them, so a failed read shows nothing. */
  loadAvailability?: (signal: AbortSignal) => Promise<T.CapacityAvailability>;
  onClose: () => void;
  onSubmit: (input: T.SubmitWorkloadInput) => Promise<T.WorkloadDetail>;
  easydelBridge?: EasyDeLSubmitBridge;
  initialTab?: "command" | "easydel";
  initialMode?: T.EasyDeLWorkflowMode;
  editingWorkflow?: EditingWorkflowContext | null;
  /** Fill the command form from an existing workload. */
  startFrom?: T.ResubmitSource | null;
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
  loadAvailability,
  onClose,
  onSubmit,
  easydelBridge,
  initialTab = "command",
  initialMode = "sft",
  editingWorkflow = null,
  startFrom = null,
  onWorkflowSaved,
  StudioComponent,
}: SubmitWorkloadModalProps & { StudioComponent: ComponentType<EasyDeLSubmitStudioProps> }) {
  const [st, patch] = U.usePatch({
    activeTab: initialTab as "command" | "easydel",
    selected: "",
    error: null as string | null,
    submitting: false,
    keepOther: true,
  });
  const commandOnly = Boolean(startFrom && !easydelBridge);
  const activeTab = commandOnly ? "command" : st.activeTab;
  const [form, patchF, setF, resetForm] = U.useForm(INITIAL_FORM);
  const moreOptions = useRef<HTMLDetailsElement>(null);
  const showMoreOptions = () => {
    if (moreOptions.current) moreOptions.current.open = true;
  };

  const offers = useMemo(() => groupShapeOffers(shapes), [shapes]);
  const chosen = offers.find(([k]) => k === st.selected)?.[1] ?? [];
  const zones = zonesForOffer(chosen);
  const classes = [...new Set(chosen.map((p) => p.capacityClass))].sort();
  const availability = U.useQuery((s) => loadAvailability!(s), [project], {
    enabled: open && Boolean(loadAvailability),
    pollMs: 30_000,
  }).data;
  /** Ready cells of the requested width, or null when any of these pools was not reported. */
  const freeCells = (pools: readonly T.AvailableShape[]): number | null => {
    let free = 0;
    for (const { pool } of pools) {
      const reported = availability?.pools.find((p) => p.pool === pool);
      if (!reported) return null;
      free += reported.free_cells[form.pods] ?? 0;
    }
    return free;
  };
  const chosenFree = freeCells(form.zone ? chosen.filter((p) => p.zone === form.zone) : chosen);
  const chosenWaiting = availability?.waiting?.find(
    (w) => w.fleet === chosen[0]?.fleet && w.accelerator_type === chosen[0]?.shape,
  )?.workloads;
  const start = useMemo(() => (startFrom ? startingValues(startFrom) : null), [startFrom]);
  const original = startFrom
    ? offers.find(([, pools]) => pools.some((p) => startFrom.poolIds.includes(p.pool)))
    : undefined;

  useEffect(() => {
    if (!open) return;
    patch({ activeTab: initialTab, error: null, selected: "", keepOther: true });
    resetForm({ ...INITIAL_FORM, ...start?.form });
  }, [open, initialTab, initialMode, editingWorkflow, start, patch, resetForm]);

  useEffect(() => {
    if (!open) return;
    if (startFrom) {
      if (!original) return;
      patch({ selected: original[0] });
      patchF({ zone: pinnedZone(startFrom.poolIds, original[1]) });
    } else if (offers.length === 1) patch((p) => (p.selected === "" ? { selected: offers[0][0] } : {}));
  }, [offers, open, original, patch, patchF, startFrom]);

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
    let environment: Record<string, string>, labels: Record<string, string>;
    try {
      environment = parsePairs(form.environment, "Environment");
      labels = parsePairs(form.labels, "Labels");
    } catch (err) {
      showMoreOptions();
      return patch({ error: errorMessage(err, "Check the environment and labels.") });
    }
    const kept = st.keepOther ? start?.kept : undefined;
    patch({ submitting: true });
    try {
      await onSubmit({
        ...kept?.hidden,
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
        environment: { ...kept?.environment, ...environment },
        labels: { ...kept?.labels, ...labels },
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
      className={U.cx("modal", activeTab === "easydel" && "modal-wide")}
      scrimLabel="Close submit workload dialog"
      closeLabel="Close dialog"
      title={
        activeTab === "easydel"
          ? editingWorkflow
            ? `Edit ${editingWorkflow.workflow.name}`
            : "New workflow"
          : "Submit workload"
      }
      subtitle={
        activeTab === "easydel"
          ? "Build the EasyDeL pipeline as a graph or edit its YAML. Both stay in sync."
          : `Runs in the ${project} project. The pool you choose supplies CPU, memory and accelerators.`
      }
      headerAfter={
        !commandOnly &&
        U.segTabs(
          "Submission mode",
          activeTab,
          (activeTab) => patch({ activeTab, error: null }),
          [
            {
              id: "command",
              label: (
                <>
                  {U.ico(Ic.Terminal, 13)}
                  Command
                </>
              ),
            },
            {
              id: "easydel",
              label: (
                <>
                  {U.ico(Ic.Workflow, 13)}
                  EasyDeL
                </>
              ),
            },
          ],
          "wf-modal-tabbar",
          "wf-modal-tab-active",
          "wf-modal-tab",
        )
      }
      rawBody
    >
      {activeTab === "command" ? (
        <form
          onSubmit={(e) => void submitCommand(e)}
          onInvalidCapture={(e) => {
            // The browser cannot point at a missing field while the section around it is closed.
            if (e.target instanceof Node && moreOptions.current?.contains(e.target)) showMoreOptions();
          }}
        >
          <div className="modal-body">
            <U.FormError error={st.error} />
            <U.FormError error={shapesError} />
            {!shapesError && !loadingShapes && offers.length === 0 && (
              <div className="form-error" role="alert">
                <Ic.AlertCircle size={16} />
                No fleet is applied, so there is nothing to run on yet. Run <code>eyvan up</code> first.
              </div>
            )}
            {startFrom && (
              <p className="form-note">
                This submits a new workload. <strong>{startFrom.form.name}</strong> keeps waiting until you cancel it.
              </p>
            )}
            <div className="form-col">
              <U.Field label="Command">
                <textarea
                  rows={3}
                  value={form.command}
                  onChange={(e) => patchF({ command: e.target.value })}
                  placeholder="python train.py --config configs/run.yaml"
                  required
                />
              </U.Field>
              {U.fieldSel(
                "Hardware",
                st.selected,
                (selected) => {
                  patch({ selected });
                  patchF({ zone: "" });
                },
                offers.map(([key, pools]) => {
                  const free = freeCells(pools);
                  return [key, `${key} (${U.plural(pools.length, "pool")}${free === null ? "" : `, ${free} free`})`];
                }),
                {
                  cls: "field",
                  disabled: loadingShapes,
                  required: true,
                  empty: loadingShapes ? "Reading the fleet…" : "Choose hardware",
                },
              )}
              {startFrom && !loadingShapes && offers.length > 0 && !original && (
                <p className="form-note">The original hardware is no longer offered. Choose what to run on instead.</p>
              )}
              {chosen.length > 0 && (
                <p className="form-note">
                  {chosen.length === 1
                    ? `One pool, in ${chosen[0].zone ?? chosen[0].region}.`
                    : `${chosen.length} pools across ${zones.join(", ")}. The job runs in whichever has capacity first.`}{" "}
                  Capacity class: {classes.map((c) => c.replaceAll("_", " ")).join(", ")}.
                </p>
              )}
              {chosen.length > 0 && chosenFree !== null && (
                <p className="form-note" data-testid="submit-availability">
                  {chosenFree > 0
                    ? `${U.plural(chosenFree, "matching cell")} free now.`
                    : "No matching cell is free now, so this job may wait."}
                  {chosenWaiting !== undefined &&
                    ` ${U.plural(chosenWaiting, "workload")} in this project already waiting for this hardware.`}
                </p>
              )}
              {U.inp("Pods", form.pods, (v) => patchF({ pods: Number(v) }), {
                cls: "field field-short",
                type: "number",
                min: 1,
                hint: podsHint(chosen[0]?.shape, form.pods),
              })}
              {U.fieldSel(
                "Zone",
                form.zone,
                setF("zone"),
                zones.map((z) => [z, `Pin to ${z}`]),
                {
                  cls: "field field-short",
                  empty: "Wherever there is capacity",
                },
              )}
              {U.inp("Name", form.name, setF("name"), {
                ph: st.selected || "fleet/shape",
                hint: "Optional. Defaults to the fleet and shape.",
              })}
              {U.fieldSel("Priority", form.priority, (v) => patchF({ priority: v as T.PriorityBand }), PRIORITIES, {
                cls: "field field-short",
              })}
              {U.inp(
                "Estimated duration (hours)",
                form.estimatedDurationHours,
                (v) => patchF({ estimatedDurationHours: Number(v) }),
                {
                  cls: "field field-short",
                  type: "number",
                  min: 0.25,
                  step: 0.25,
                  hint: "Cost estimates use this.",
                },
              )}
            </div>

            {start && (
              <label className="checkbox-field">
                <input
                  type="checkbox"
                  checked={st.keepOther}
                  onChange={(e) => patch({ keepOther: e.target.checked })}
                />
                <span>
                  <strong>Keep other settings</strong>
                  <small>This form cannot show these: {start.keptNames.join("; ")}.</small>
                </span>
              </label>
            )}

            <details
              ref={moreOptions}
              className="submit-more"
              open={Boolean(start && (start.form.environment || start.form.labels || start.form.checkpointable))}
            >
              <summary>More options</summary>
              <div className="form-col">
                {U.inp("Project", project, () => undefined, { readOnly: true })}
                {U.inp("Environment", form.environment, setF("environment"), {
                  ph: "WANDB_PROJECT=runs,JAX_PLATFORMS=tpu",
                })}
                {U.inp("Labels", form.labels, setF("labels"), { ph: "team=research,env=prod" })}
              </div>
              <fieldset>
                <legend>If the job is interrupted</legend>
                <div className="form-col">
                  <label className="checkbox-field">
                    <input
                      type="checkbox"
                      checked={form.checkpointable}
                      onChange={(e) => patchF({ checkpointable: e.target.checked })}
                    />
                    <span>
                      <strong>Checkpointable</strong>
                      <small>
                        Lets the job resume instead of starting over. The hook runs on the cell before the job is
                        stopped.
                      </small>
                    </span>
                  </label>
                  {form.checkpointable && (
                    <>
                      {U.inp("Checkpoint hook", form.checkpointHook, setF("checkpointHook"), {
                        ph: "python scripts/checkpoint.py",
                        required: true,
                      })}
                      {U.inp("Checkpoint output", form.checkpointUri, setF("checkpointUri"), {
                        ph: "a durable URI the hook writes to",
                        required: true,
                      })}
                    </>
                  )}
                </div>
              </fieldset>
            </details>
          </div>
          <div className="modal-footer">
            {U.btn("Cancel", onClose, { dis: st.submitting })}
            {U.submitBtn("Submit workload", st.submitting, "Submitting", {
              icon: Ic.Plus,
              busyIcon: Ic.LoaderCircle,
              disabled: st.submitting || offers.length === 0,
            })}
          </div>
        </form>
      ) : (
        <Suspense
          fallback={
            <div className="modal-body">
              <U.LoadingState label="Loading EasyDeL Studio" />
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
