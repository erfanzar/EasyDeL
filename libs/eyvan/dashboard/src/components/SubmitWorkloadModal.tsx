// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertCircle, Code2, Eye, LoaderCircle, Play, Plus, Rocket, Save, Terminal, Workflow, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react";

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
  WorkflowVisibility,
  WorkloadDetail,
} from "../types";
import {
  BUILTIN_EASYDEL_CATALOG,
  EasyDeLWorkflowEditor,
  createDefaultHardware,
  createDefaultRuntime,
  createDefaultTracking,
  serializeYaml,
  templateForMode,
  type EasyDeLWorkflowDraft,
} from "./easydel";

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
  /** Every shape this scope may run on. Empty means no fleet is applied. */
  shapes: AvailableShape[];
  /** Set while the shapes are still being read, which is not the same as none. */
  loadingShapes?: boolean;
  /** Why the shape list could not be read, if it could not. */
  shapesError?: string | null;
  onClose: () => void;
  onSubmit: (input: SubmitWorkloadInput) => Promise<WorkloadDetail>;
  /** Optional bridge enabling the EasyDeL visual studio, catalog, save & launch. */
  easydelBridge?: EasyDeLSubmitBridge;
  /** Initial active tab (defaults to "command" to preserve raw command flow). */
  initialTab?: "command" | "easydel";
  /** Initial EasyDeL workflow mode when opening a new EasyDeL Studio draft. */
  initialMode?: EasyDeLWorkflowMode;
  /** Optional saved workflow loaded into the EasyDeL studio for editing a new revision. */
  editingWorkflow?: EditingWorkflowContext | null;
  /** Called after saving a workflow (so App can navigate or show toast). */
  onWorkflowSaved?: (workflow: WorkflowRecord, launchedWorkload?: WorkloadDetail) => void;
}

const ANY_ZONE = "";

const initialForm = {
  name: "",
  priority: "interactive" as PriorityBand,
  command: "",
  pods: 1,
  zone: ANY_ZONE,
  estimatedDurationHours: 8,
  // Off, as `eyvan run` has it. On is the better answer for a spot job and the
  // wrong default for a form: it makes two more fields required before anything
  // can be submitted at all, which is a long first run in exchange for a
  // property most first runs do not need.
  checkpointable: false,
  checkpointHook: "",
  checkpointUri: "",
  environment: "",
  labels: "",
};

/** Split `A=1,B=2` at each first equals sign; refuse malformed pairs. */
function parsePairs(value: string, field: string): Record<string, string> {
  if (!value.trim()) return {};
  return Object.fromEntries(
    value.split(",").map((entry) => {
      const pair = entry.trim();
      const separator = pair.indexOf("=");
      const key = pair.slice(0, separator);
      const pairValue = pair.slice(separator + 1);
      if (separator < 1 || !key.trim() || !pairValue.trim()) {
        throw new Error(`${field} must contain comma-separated key=value pairs with nonempty keys and values.`);
      }
      return [key, pairValue];
    }),
  );
}

function createInitialDraft(
  editing: EditingWorkflowContext | null | undefined,
  defaultFleet?: string,
  defaultShape?: string,
  initialMode: EasyDeLWorkflowMode = "sft",
): EasyDeLWorkflowDraft {
  if (editing) {
    const rev = editing.revision;
    const yaml = rev.elarge_yaml_raw?.trim() ? rev.elarge_yaml_raw : `${serializeYaml(rev.elarge_config)}\n`;
    return {
      mode: editing.workflow.mode,
      elargeConfig: structuredClone(rev.elarge_config),
      elargeYaml: yaml,
      runtime: structuredClone(rev.runtime),
      hardware: structuredClone(rev.hardware),
      tracking: structuredClone(rev.tracking),
      environment: { ...rev.environment },
      secretMounts: { ...rev.secret_mounts },
      labels: { ...rev.labels },
    };
  }
  const tpl = templateForMode(initialMode, BUILTIN_EASYDEL_CATALOG);
  const hw = createDefaultHardware();
  if (defaultFleet && defaultShape) {
    hw.fleet = defaultFleet;
    hw.shape = defaultShape;
  }
  return {
    mode: initialMode,
    elargeConfig: tpl,
    elargeYaml: `${serializeYaml(tpl)}\n`,
    runtime: createDefaultRuntime(),
    hardware: hw,
    tracking: createDefaultTracking(),
    environment: {},
    secretMounts: {},
    labels: {},
  };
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
  const [form, setForm] = useState(initialForm);
  const [selected, setSelected] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  // EasyDeL studio state
  const [catalog, setCatalog] = useState<EasyDeLCatalogResponse | null>(null);
  const [savedWorkflows, setSavedWorkflows] = useState<WorkflowRecord[]>([]);
  const [draft, setDraft] = useState<EasyDeLWorkflowDraft>(() =>
    createInitialDraft(editingWorkflow, undefined, undefined, initialMode),
  );
  const [validationValid, setValidationValid] = useState(true);
  const [previewOpen, setPreviewOpen] = useState(false);
  const [previewData, setPreviewData] = useState<EasyDeLRenderResponse | null>(null);
  const [previewTab, setPreviewTab] = useState<"yaml" | "python" | "command">("yaml");
  const [previewLoading, setPreviewLoading] = useState(false);

  // Save workflow popover state
  const [savePanelOpen, setSavePanelOpen] = useState(false);
  const [saveAndLaunchMode, setSaveAndLaunchMode] = useState(false);
  const [wfName, setWfName] = useState(editingWorkflow?.workflow.name ?? "");
  const [wfDescription, setWfDescription] = useState(editingWorkflow?.workflow.description ?? "");
  const [wfTags, setWfTags] = useState((editingWorkflow?.workflow.tags ?? []).join(", "));
  const [wfVisibility, setWfVisibility] = useState<WorkflowVisibility>(editingWorkflow?.workflow.visibility ?? "team");
  const [wfSharedWith, setWfSharedWith] = useState((editingWorkflow?.workflow.shared_with ?? []).join(", "));
  const [wfChangeNote, setWfChangeNote] = useState("");

  const dialogRef = useModalAccessibility(open, onClose, submitting);

  // Keyed `fleet/shape`, because two fleets may both offer v6e-8 and they are
  // different capacity. The pools behind one key are its zones.
  const offers = useMemo(() => {
    const grouped = new Map<string, AvailableShape[]>();
    for (const pool of shapes) {
      const key = `${pool.fleet}/${pool.shape}`;
      grouped.set(key, [...(grouped.get(key) ?? []), pool]);
    }
    return [...grouped.entries()].sort(([left], [right]) => left.localeCompare(right));
  }, [shapes]);

  const chosen = offers.find(([key]) => key === selected)?.[1] ?? [];
  const zones = [...new Set(chosen.map((pool) => pool.zone).filter((zone): zone is string => Boolean(zone)))].sort();
  const classes = [...new Set(chosen.map((pool) => pool.capacityClass))].sort();

  // Reset only on the transition into `open` so parent callback refreshes
  // never wipe an in-progress draft or drag focus back to the first field.
  useEffect(() => {
    if (!open) return;
    setActiveTab(initialTab);
    setForm(initialForm);
    setError(null);
    setSelected("");
    setPreviewOpen(false);
    setPreviewData(null);
    setSavePanelOpen(false);
    setSaveAndLaunchMode(false);
    setDraft(createInitialDraft(editingWorkflow, undefined, undefined, initialMode));
    setWfName(editingWorkflow?.workflow.name ?? "");
    setWfDescription(editingWorkflow?.workflow.description ?? "");
    setWfTags((editingWorkflow?.workflow.tags ?? []).join(", "));
    setWfVisibility(editingWorkflow?.workflow.visibility ?? "team");
    setWfSharedWith((editingWorkflow?.workflow.shared_with ?? []).join(", "));
    setWfChangeNote("");
  }, [open, initialTab, initialMode, editingWorkflow]);

  useEffect(() => {
    if (!open) return;
    // Preselect the only thing on offer -- one fewer decision on a first
    // submission, and the common case for a single-fleet plane. Written as
    // "fill an empty selection" rather than "set the selection" because the
    // shapes arrive after the form opens: a plain assignment here would also
    // fire on every later refresh and move the choice out from under someone
    // who had already made one.
    setSelected((current) => (current === "" && offers.length === 1 ? offers[0][0] : current));
    if (offers.length === 1) {
      const [fleet, shape] = offers[0][0].split("/", 2);
      setDraft((current) =>
        !current.hardware.fleet && !current.hardware.shape
          ? { ...current, hardware: { ...current.hardware, fleet, shape } }
          : current,
      );
    }
  }, [offers, open]);

  // Lazily fetch EasyDeL catalog & visible saved workflows only when EasyDeL tab is opened.
  useEffect(() => {
    if (!open || activeTab !== "easydel" || !easydelBridge) return;
    const controller = new AbortController();
    easydelBridge
      .getCatalog(controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) setCatalog(res);
      })
      .catch(() => {
        // Fallback builtin catalog keeps studio usable.
      });
    easydelBridge
      .listWorkflows(controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) setSavedWorkflows(res.items);
      })
      .catch(() => {
        // Non-fatal if caller cannot list workflows.
      });
    return () => controller.abort();
  }, [activeTab, easydelBridge, open]);

  const handleValidationChange = useCallback((state: { valid: boolean }) => {
    setValidationValid(state.valid);
  }, []);

  if (!open) return null;

  const set = <K extends keyof typeof form>(key: K, value: (typeof form)[K]) => {
    setForm((current) => ({ ...current, [key]: value }));
  };

  const submitCommand = async (event: FormEvent) => {
    event.preventDefault();
    setError(null);
    const [fleet, shape] = selected.split("/", 2);
    if (!fleet || !shape) {
      setError("Choose the hardware to run on.");
      return;
    }
    if (!form.command.trim()) {
      setError("A command is required.");
      return;
    }
    if (form.pods < 1 || form.estimatedDurationHours <= 0) {
      setError("Pod count and estimated duration must be greater than zero.");
      return;
    }
    if (form.checkpointable && (!form.checkpointHook.trim() || !form.checkpointUri.trim())) {
      setError("A checkpointable job needs a hook and somewhere durable to write.");
      return;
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
      setForm(initialForm);
      onClose();
    } catch (submitError) {
      setError(errorMessage(submitError, "Workload submission failed."));
    } finally {
      setSubmitting(false);
    }
  };

  const handleLoadTemplateOrWorkflow = async (value: string) => {
    if (!value) return;
    setError(null);
    if (value.startsWith("mode:")) {
      const mode = value.slice(5) as EasyDeLWorkflowMode;
      const tpl = templateForMode(mode, catalog);
      setDraft((prev) => ({
        ...prev,
        mode,
        elargeConfig: tpl,
        elargeYaml: `${serializeYaml(tpl)}\n`,
      }));
      return;
    }
    if (value.startsWith("wf:") && easydelBridge) {
      const wfId = value.slice(3);
      try {
        const detail = await easydelBridge.getWorkflow(wfId);
        const rev = detail.latest_revision;
        setDraft({
          mode: detail.workflow.mode,
          elargeConfig: structuredClone(rev.elarge_config),
          elargeYaml: rev.elarge_yaml_raw?.trim() ? rev.elarge_yaml_raw : `${serializeYaml(rev.elarge_config)}\n`,
          runtime: structuredClone(rev.runtime),
          hardware: structuredClone(rev.hardware),
          tracking: structuredClone(rev.tracking),
          environment: { ...rev.environment },
          secretMounts: { ...rev.secret_mounts },
          labels: { ...rev.labels },
        });
      } catch (loadErr) {
        setError(errorMessage(loadErr, "Unable to load selected workflow."));
      }
    }
  };

  const handlePreviewFiles = async () => {
    setError(null);
    setPreviewOpen(true);
    setPreviewLoading(true);
    try {
      if (easydelBridge) {
        const rendered = await easydelBridge.render({
          elarge_yaml: draft.elargeYaml,
          elarge_config: draft.elargeConfig,
          runtime: draft.runtime,
          hardware: draft.hardware,
          tracking: draft.tracking,
          environment: draft.environment,
          secret_mounts: draft.secretMounts,
          resolve_refs: false,
        });
        setPreviewData(rendered);
        setPreviewTab(rendered.launcher_python ? "python" : "yaml");
      } else {
        setPreviewData({
          yaml: draft.elargeYaml,
          launcher_python: null,
          command: "python -m easydel.scripts.elarge --config easydel-workflow.yaml",
          setup_summary: { install_mode: draft.runtime.install_mode, ref: draft.runtime.ref },
          dependencies: draft.runtime.extra_dependencies,
          tracking_env: {},
          warnings: [],
        });
      }
    } catch (renderErr) {
      setError(errorMessage(renderErr, "Unable to render workflow files."));
    } finally {
      setPreviewLoading(false);
    }
  };

  const handleLaunchOnce = async () => {
    setError(null);
    const fleet = draft.hardware.fleet;
    const shape = draft.hardware.shape;
    if (!fleet || !shape) {
      setError("Select hardware (Fleet / Shape) in the Hardware & Telemetry node before launching.");
      return;
    }
    if (
      draft.hardware.checkpointable &&
      (!draft.hardware.checkpoint_hook?.trim() || !draft.hardware.checkpoint_output_uri?.trim())
    ) {
      setError("Spot checkpointing requires both a checkpoint hook and a durable checkpoint output URI.");
      return;
    }
    if (!validationValid) {
      setError("Fix the highlighted EasyDeL validation errors before launching.");
      return;
    }
    setSubmitting(true);
    try {
      const rendered = easydelBridge
        ? await easydelBridge.render({
            elarge_yaml: draft.elargeYaml,
            elarge_config: draft.elargeConfig,
            runtime: draft.runtime,
            hardware: draft.hardware,
            tracking: draft.tracking,
            environment: draft.environment,
            secret_mounts: draft.secretMounts,
            resolve_refs: true,
          })
        : {
            yaml: draft.elargeYaml,
            launcher_python: null,
            command: "python -m easydel.scripts.elarge --config easydel-workflow.yaml",
            setup: undefined,
            setup_summary: {},
            dependencies: draft.runtime.extra_dependencies,
            tracking_env: {},
            warnings: [],
          };
      const modelName =
        typeof (draft.elargeConfig.model as { name_or_path?: unknown } | undefined)?.name_or_path === "string"
          ? ((draft.elargeConfig.model as { name_or_path: string }).name_or_path.split("/").pop() ?? "easydel")
          : "easydel";
      await onSubmit({
        fleet,
        shape,
        pods: draft.hardware.pods,
        zone: draft.hardware.zone ?? undefined,
        name: wfName.trim() || `easydel-${draft.mode}-${modelName}`,
        priority: draft.hardware.priority_band,
        command: rendered.command,
        estimatedDurationSeconds: draft.hardware.estimated_duration_seconds,
        checkpointable: draft.hardware.checkpointable,
        checkpointHook: draft.hardware.checkpointable ? draft.hardware.checkpoint_hook?.trim() || undefined : undefined,
        checkpointUri: draft.hardware.checkpointable
          ? draft.hardware.checkpoint_output_uri?.trim() || undefined
          : undefined,
        checkpointGraceSeconds: draft.hardware.checkpoint_grace_seconds,
        maxRetries: draft.hardware.max_retries,
        maxFailureRetries: draft.hardware.max_failure_retries,
        maxPreemptionRetries: draft.hardware.max_preemption_retries,
        reclaimPolicy: draft.hardware.reclaim_policy,
        ...(draft.hardware.named_assets.length > 0 ? { namedAssets: draft.hardware.named_assets } : {}),
        ...(draft.hardware.tpu_chips ? { tpuChips: draft.hardware.tpu_chips } : {}),
        ...(draft.hardware.cross_region_transfer_policy
          ? { crossRegionTransferPolicy: draft.hardware.cross_region_transfer_policy }
          : {}),
        ...(draft.runtime.workspace ? { workspace: draft.runtime.workspace } : {}),
        environment: { ...rendered.tracking_env, ...draft.environment },
        labels: { ...draft.labels, "eyvan.workflow_mode": draft.mode },
        ...(Object.keys(draft.secretMounts).length > 0 ? { secretMounts: draft.secretMounts } : {}),
        ...(rendered.setup ? { setup: rendered.setup } : {}),
        ...(rendered.dependencies.length > 0 ? { dependencies: rendered.dependencies } : {}),
      });
      onClose();
    } catch (launchErr) {
      setError(errorMessage(launchErr, "EasyDeL workload launch failed."));
    } finally {
      setSubmitting(false);
    }
  };

  const handleSaveWorkflowCommit = async (launchAfter: boolean) => {
    setError(null);
    if (!easydelBridge) {
      setError("Workflows API is not connected in this view.");
      return;
    }
    const trimmedName = wfName.trim();
    if (!trimmedName) {
      setError("Give this workflow a name before saving.");
      return;
    }
    if (!validationValid) {
      setError("Fix the highlighted EasyDeL validation errors before saving.");
      return;
    }
    if (launchAfter && (!draft.hardware.fleet || !draft.hardware.shape)) {
      setError("Select hardware (Fleet / Shape) in the Hardware & Telemetry node before launching.");
      return;
    }

    const tags = wfTags
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const sharedWith = wfSharedWith
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);

    setSubmitting(true);
    try {
      let savedRecord: WorkflowRecord;
      if (editingWorkflow) {
        const patched = await easydelBridge.updateWorkflow(editingWorkflow.workflow.id, {
          expected_version: editingWorkflow.workflow.latest_version,
          name: trimmedName,
          description: wfDescription.trim(),
          mode: draft.mode,
          tags,
          visibility: wfVisibility,
          shared_with: sharedWith,
          elarge_config: draft.elargeConfig,
          elarge_yaml: draft.elargeYaml,
          runtime: draft.runtime,
          hardware: draft.hardware,
          tracking: draft.tracking,
          environment: draft.environment,
          secret_mounts: draft.secretMounts,
          labels: draft.labels,
          change_note: wfChangeNote.trim() || "Updated via EasyDeL Visual Studio",
        });
        savedRecord = patched.workflow;
      } else {
        const created = await easydelBridge.createWorkflow({
          name: trimmedName,
          description: wfDescription.trim(),
          mode: draft.mode,
          tags,
          visibility: wfVisibility,
          shared_with: sharedWith,
          elarge_config: draft.elargeConfig,
          elarge_yaml: draft.elargeYaml,
          runtime: draft.runtime,
          hardware: draft.hardware,
          tracking: draft.tracking,
          environment: draft.environment,
          secret_mounts: draft.secretMounts,
          labels: draft.labels,
          change_note: wfChangeNote.trim() || "Initial workflow revision",
        });
        savedRecord = created.workflow;
      }

      let launchedWorkload: WorkloadDetail | undefined;
      if (launchAfter) {
        const launched = await easydelBridge.launchWorkflow(savedRecord.id, {
          version: savedRecord.latest_version,
          fleet: draft.hardware.fleet ?? undefined,
          shape: draft.hardware.shape ?? undefined,
          pods: draft.hardware.pods,
          zone: draft.hardware.zone ?? undefined,
          priority_band: draft.hardware.priority_band,
          estimated_duration_seconds: draft.hardware.estimated_duration_seconds,
          experiment_id: draft.tracking.experiment_id ?? undefined,
        });
        if (launched.workload && typeof (launched.workload as WorkloadDetail).id === "string") {
          launchedWorkload = launched.workload as WorkloadDetail;
        }
      }
      onWorkflowSaved?.(savedRecord, launchedWorkload);
      onClose();
    } catch (saveErr) {
      setError(errorMessage(saveErr, launchAfter ? "Save & Launch failed." : "Unable to save workflow."));
    } finally {
      setSubmitting(false);
    }
  };

  const isWide = activeTab === "easydel";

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
        className={`modal${isWide ? " modal-wide" : ""}`}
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
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "command"}
            className={`wf-modal-tab${activeTab === "command" ? " wf-modal-tab-active" : ""}`}
            onClick={() => {
              setActiveTab("command");
              setError(null);
            }}
          >
            <Terminal size={13} aria-hidden="true" />
            Command
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "easydel"}
            className={`wf-modal-tab${activeTab === "easydel" ? " wf-modal-tab-active" : ""}`}
            onClick={() => {
              setActiveTab("easydel");
              setError(null);
            }}
          >
            <Workflow size={13} aria-hidden="true" />
            EasyDeL
          </button>

          {activeTab === "easydel" && (
            <div className="wf-modal-template-picker">
              <select
                aria-label="Load workflow or template"
                defaultValue=""
                onChange={(e) => {
                  const val = e.target.value;
                  e.target.value = "";
                  void handleLoadTemplateOrWorkflow(val);
                }}
              >
                <option value="">Load workflow / template…</option>
                <optgroup label="Curated EasyDeL Templates">
                  {Object.values(catalog?.modes ?? BUILTIN_EASYDEL_CATALOG.modes).map((m) => (
                    <option key={m.id} value={`mode:${m.id}`}>
                      Template: {m.label}
                    </option>
                  ))}
                </optgroup>
                {savedWorkflows.length > 0 && (
                  <optgroup label="Saved Project Workflows">
                    {savedWorkflows.map((wf) => (
                      <option key={wf.id} value={`wf:${wf.id}`}>
                        {wf.name} (v{wf.latest_version} · {wf.mode})
                      </option>
                    ))}
                  </optgroup>
                )}
              </select>
            </div>
          )}
        </div>

        {activeTab === "command" ? (
          <form onSubmit={submitCommand}>
            <div className="modal-body">
              {error && (
                <div className="form-error" role="alert">
                  <AlertCircle size={16} />
                  {error}
                </div>
              )}
              {shapesError && (
                <div className="form-error" role="alert">
                  <AlertCircle size={16} />
                  {shapesError}
                </div>
              )}
              {/* Three different facts. "No fleet is applied" sends somebody to
                  `eyvan up`; "still reading" sends them nowhere; and a failed
                  read must never render as an empty fleet. */}
              {!shapesError && !loadingShapes && offers.length === 0 && (
                <div className="form-error" role="alert">
                  <AlertCircle size={16} />
                  No fleet is applied, so there is nothing to run on yet. Run <code>eyvan up</code> first.
                </div>
              )}

              <fieldset>
                <legend>Hardware</legend>
                <div className="form-grid form-grid-two">
                  <label className="field field-wide">
                    <span>Shape</span>
                    <select
                      value={selected}
                      onChange={(event) => {
                        setSelected(event.target.value);
                        // A zone from the previous shape is a constraint nothing
                        // can satisfy, and the refusal would name a zone the
                        // submitter did not knowingly choose.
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
                  </label>
                  <div className="field">
                    <label>
                      <span>Pods</span>
                      <input
                        type="number"
                        min="1"
                        value={form.pods}
                        onChange={(event) => set("pods", Number(event.target.value))}
                      />
                    </label>
                    {/* Outside the label on purpose: a field's accessible name is
                        its label's whole text, so a hint inside renames it. */}
                    <small className="field-hint">Whole cells allocated together, atomically.</small>
                  </div>
                  <label className="field">
                    <span>Zone</span>
                    <select value={form.zone} onChange={(event) => set("zone", event.target.value)}>
                      {/* Default is unpinned on purpose: pinning withholds the
                          cross-zone alternates, which is the whole reason a shape
                          exists in several zones. */}
                      <option value={ANY_ZONE}>Wherever there is capacity</option>
                      {zones.map((zone) => (
                        <option key={zone} value={zone}>
                          Pin to {zone}
                        </option>
                      ))}
                    </select>
                  </label>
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
                  <label className="field field-wide">
                    <span>Command</span>
                    <textarea
                      rows={3}
                      value={form.command}
                      onChange={(event) => set("command", event.target.value)}
                      placeholder="python train.py --config configs/run.yaml"
                      required
                    />
                  </label>
                  <div className="field">
                    <label>
                      <span>Name</span>
                      <input
                        value={form.name}
                        onChange={(event) => set("name", event.target.value)}
                        placeholder={selected || "fleet/shape"}
                      />
                    </label>
                    <small className="field-hint">Optional. Defaults to the fleet and shape.</small>
                  </div>
                  <label className="field">
                    <span>Project</span>
                    <input value={project} readOnly aria-readonly="true" />
                  </label>
                  <label className="field">
                    <span>Priority band</span>
                    <select
                      value={form.priority}
                      onChange={(event) => set("priority", event.target.value as PriorityBand)}
                    >
                      <option value="production">Production</option>
                      <option value="interactive">Interactive</option>
                      <option value="batch">Batch</option>
                    </select>
                  </label>
                  <div className="field">
                    <label>
                      <span>Estimated duration (hours)</span>
                      <input
                        type="number"
                        min="0.25"
                        step="0.25"
                        value={form.estimatedDurationHours}
                        onChange={(event) => set("estimatedDurationHours", Number(event.target.value))}
                      />
                    </label>
                    <small className="field-hint">Every cost estimate is taken over this.</small>
                  </div>
                  <label className="field">
                    <span>Environment</span>
                    <input
                      value={form.environment}
                      onChange={(event) => set("environment", event.target.value)}
                      placeholder="WANDB_PROJECT=runs,JAX_PLATFORMS=tpu"
                    />
                  </label>
                  <label className="field">
                    <span>Labels</span>
                    <input
                      value={form.labels}
                      onChange={(event) => set("labels", event.target.value)}
                      placeholder="team=research,env=prod"
                    />
                  </label>
                </div>
              </fieldset>

              <fieldset>
                <legend>Surviving a reclamation</legend>
                <div className="form-grid form-grid-two">
                  <label className="checkbox-field field-wide">
                    <input
                      type="checkbox"
                      checked={form.checkpointable}
                      onChange={(event) => set("checkpointable", event.target.checked)}
                    />
                    <span>
                      <strong>Checkpointable</strong>
                      {/* Both, or neither has any effect: the scheduler only
                          checkpoints on preemption when the job says it can and
                          says how. Without them a spot job restarts from zero on
                          every reclamation, however many retries it is allowed. */}
                      <small>
                        On spot this is the difference between resuming and starting over. The hook runs on the cell
                        before the job is stopped.
                      </small>
                    </span>
                  </label>
                  {form.checkpointable && (
                    <>
                      <label className="field field-wide">
                        <span>Checkpoint hook</span>
                        <input
                          value={form.checkpointHook}
                          onChange={(event) => set("checkpointHook", event.target.value)}
                          placeholder="python scripts/checkpoint.py"
                          required
                        />
                      </label>
                      <label className="field field-wide">
                        <span>Checkpoint output</span>
                        <input
                          value={form.checkpointUri}
                          onChange={(event) => set("checkpointUri", event.target.value)}
                          placeholder="a durable URI the hook writes to"
                          required
                        />
                      </label>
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
          <div className="wf-modal-studio-wrap">
            <div className="modal-body wf-modal-body">
              {error && (
                <div className="form-error" role="alert">
                  <AlertCircle size={16} />
                  {error}
                </div>
              )}

              <EasyDeLWorkflowEditor
                draft={draft}
                onChangeDraft={setDraft}
                catalog={catalog}
                shapes={shapes}
                loadTrainerSchema={easydelBridge?.getTrainerSchema}
                validateWorkflow={easydelBridge?.validate}
                previewLauncherPython={previewData?.launcher_python}
                onValidationChange={handleValidationChange}
              />

              {previewOpen && (
                <div className="wf-preview-panel" data-testid="wf-generated-preview">
                  <div className="wf-section-head-row">
                    <div className="segmented" role="group" aria-label="Generated artifact preview">
                      <button
                        type="button"
                        className={previewTab === "yaml" ? "segment-active" : ""}
                        onClick={() => setPreviewTab("yaml")}
                      >
                        easydel-workflow.yaml
                      </button>
                      {previewData?.launcher_python && (
                        <button
                          type="button"
                          className={previewTab === "python" ? "segment-active" : ""}
                          onClick={() => setPreviewTab("python")}
                        >
                          <Code2 size={12} aria-hidden="true" />
                          run_easydel_workflow.py
                        </button>
                      )}
                      <button
                        type="button"
                        className={previewTab === "command" ? "segment-active" : ""}
                        onClick={() => setPreviewTab("command")}
                      >
                        Launch Command &amp; Setup
                      </button>
                    </div>
                    <button
                      type="button"
                      className="icon-button icon-button-small"
                      aria-label="Close preview"
                      onClick={() => setPreviewOpen(false)}
                    >
                      <X size={14} />
                    </button>
                  </div>
                  {previewLoading ? (
                    <div className="wf-muted-row">
                      <LoaderCircle size={14} className="spin" /> Rendering workflow files…
                    </div>
                  ) : (
                    <pre className="wf-code-preview">
                      {previewTab === "yaml"
                        ? (previewData?.yaml ?? draft.elargeYaml)
                        : previewTab === "python"
                          ? (previewData?.launcher_python ?? "")
                          : `${previewData?.command ?? ""}\n\n# Setup summary:\n${JSON.stringify(previewData?.setup_summary ?? {}, null, 2)}`}
                    </pre>
                  )}
                </div>
              )}

              {savePanelOpen && (
                <div className="wf-save-panel" data-testid="wf-save-popover">
                  <div className="wf-section-head-row">
                    <strong>
                      {editingWorkflow
                        ? `Save revision v${editingWorkflow.workflow.latest_version + 1}`
                        : saveAndLaunchMode
                          ? "Save workflow & launch"
                          : "Save workflow to library"}
                    </strong>
                    <button
                      type="button"
                      className="icon-button icon-button-small"
                      aria-label="Close save form"
                      onClick={() => setSavePanelOpen(false)}
                    >
                      <X size={14} />
                    </button>
                  </div>
                  <div className="form-grid form-grid-two">
                    <label className="field">
                      <span>Workflow name</span>
                      <input
                        aria-label="Workflow name"
                        value={wfName}
                        onChange={(e) => setWfName(e.target.value)}
                        placeholder="qwen3-8b-muon-gspo"
                      />
                    </label>
                    <label className="field">
                      <span>Visibility</span>
                      <select
                        aria-label="Workflow visibility"
                        value={wfVisibility}
                        onChange={(e) => setWfVisibility(e.target.value as WorkflowVisibility)}
                      >
                        <option value="private">Private (only me &amp; admins)</option>
                        <option value="shared">Shared (specific teammates)</option>
                        <option value="team">Team (project members)</option>
                      </select>
                    </label>
                    <label className="field field-wide">
                      <span>Description</span>
                      <input
                        aria-label="Workflow description"
                        value={wfDescription}
                        onChange={(e) => setWfDescription(e.target.value)}
                        placeholder="Custom Muon optimizer experiment on Qwen3-8B"
                      />
                    </label>
                    <label className="field">
                      <span>Tags (comma-separated)</span>
                      <input
                        aria-label="Workflow tags"
                        value={wfTags}
                        onChange={(e) => setWfTags(e.target.value)}
                        placeholder="muon, gspo, qwen3"
                      />
                    </label>
                    <label className="field">
                      <span>Change note</span>
                      <input
                        aria-label="Revision change note"
                        value={wfChangeNote}
                        onChange={(e) => setWfChangeNote(e.target.value)}
                        placeholder="Initial config or what changed"
                      />
                    </label>
                    {wfVisibility === "shared" && (
                      <label className="field field-wide">
                        <span>Shared with (comma-separated usernames / subjects)</span>
                        <input
                          aria-label="Workflow shared with"
                          value={wfSharedWith}
                          onChange={(e) => setWfSharedWith(e.target.value)}
                          placeholder="alice, bob"
                        />
                      </label>
                    )}
                  </div>
                  <div className="wf-inline-actions">
                    <button
                      type="button"
                      className="button button-secondary"
                      disabled={submitting}
                      onClick={() => setSavePanelOpen(false)}
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      className="button button-primary"
                      disabled={submitting || !wfName.trim()}
                      onClick={() => void handleSaveWorkflowCommit(saveAndLaunchMode)}
                    >
                      {submitting ? (
                        <LoaderCircle size={14} className="spin" />
                      ) : saveAndLaunchMode ? (
                        <Rocket size={14} />
                      ) : (
                        <Save size={14} />
                      )}
                      {saveAndLaunchMode ? "Confirm Save & Launch" : "Confirm Save"}
                    </button>
                  </div>
                </div>
              )}
            </div>

            <div className="modal-footer wf-modal-footer">
              <div className="wf-modal-footer-left">
                <button
                  type="button"
                  className="button button-secondary"
                  disabled={submitting}
                  onClick={() => void handlePreviewFiles()}
                >
                  <Eye size={14} aria-hidden="true" />
                  Preview Generated Files
                </button>
              </div>
              <div className="wf-modal-footer-right">
                <button className="button button-secondary" type="button" onClick={onClose} disabled={submitting}>
                  Cancel
                </button>
                {easydelBridge && (
                  <button
                    className="button button-secondary"
                    type="button"
                    disabled={submitting || !validationValid}
                    onClick={() => {
                      setSaveAndLaunchMode(false);
                      setSavePanelOpen(true);
                    }}
                  >
                    <Save size={14} aria-hidden="true" />
                    Save Workflow
                  </button>
                )}
                <button
                  className="button button-secondary"
                  type="button"
                  disabled={submitting || !validationValid || offers.length === 0}
                  onClick={() => void handleLaunchOnce()}
                >
                  <Play size={14} aria-hidden="true" />
                  Launch Once
                </button>
                {easydelBridge && (
                  <button
                    className="button button-primary"
                    type="button"
                    disabled={submitting || !validationValid}
                    onClick={() => {
                      setSaveAndLaunchMode(true);
                      setSavePanelOpen(true);
                    }}
                  >
                    {submitting ? <LoaderCircle className="spin" size={14} /> : <Rocket size={14} aria-hidden="true" />}
                    Save &amp; Launch
                  </button>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
