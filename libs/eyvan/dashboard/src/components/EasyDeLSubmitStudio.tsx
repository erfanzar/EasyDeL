// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Code2, Eye, LoaderCircle, Play, Rocket, Save, X } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import type {
  AvailableShape,
  EasyDeLCatalogResponse,
  EasyDeLRenderResponse,
  EasyDeLWorkflowMode,
  SubmitWorkloadInput,
  WorkflowRecord,
  WorkflowVisibility,
  WorkloadDetail,
} from "../types";
import type { EasyDeLSubmitBridge, EditingWorkflowContext } from "./SubmitWorkloadModal";
import { Field, FormError } from "./ui";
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

function draftFromRevision(mode: EasyDeLWorkflowMode, rev: EditingWorkflowContext["revision"]): EasyDeLWorkflowDraft {
  return {
    mode,
    elargeConfig: structuredClone(rev.elarge_config),
    elargeYaml: rev.elarge_yaml_raw?.trim() ? rev.elarge_yaml_raw : `${serializeYaml(rev.elarge_config)}\n`,
    runtime: structuredClone(rev.runtime),
    hardware: structuredClone(rev.hardware),
    tracking: structuredClone(rev.tracking),
    environment: { ...rev.environment },
    secretMounts: { ...rev.secret_mounts },
    labels: { ...rev.labels },
  };
}

function createInitialDraft(
  editing: EditingWorkflowContext | null | undefined,
  defaultOffer?: string,
  initialMode: EasyDeLWorkflowMode = "sft",
): EasyDeLWorkflowDraft {
  if (editing) return draftFromRevision(editing.workflow.mode, editing.revision);
  const tpl = templateForMode(initialMode, BUILTIN_EASYDEL_CATALOG);
  const hardware = createDefaultHardware();
  if (defaultOffer) {
    const [fleet, shape] = defaultOffer.split("/", 2);
    hardware.fleet = fleet;
    hardware.shape = shape;
  }
  return {
    mode: initialMode,
    elargeConfig: tpl,
    elargeYaml: `${serializeYaml(tpl)}\n`,
    runtime: createDefaultRuntime(),
    hardware,
    tracking: createDefaultTracking(),
    environment: {},
    secretMounts: {},
    labels: {},
  };
}

export interface EasyDeLSubmitStudioProps {
  shapes: AvailableShape[];
  singleOffer?: string;
  hasOffers: boolean;
  easydelBridge?: EasyDeLSubmitBridge;
  initialMode: EasyDeLWorkflowMode;
  editingWorkflow?: EditingWorkflowContext | null;
  submitting: boolean;
  setSubmitting: (busy: boolean) => void;
  error: string | null;
  setError: (err: string | null) => void;
  onClose: () => void;
  onSubmit: (input: SubmitWorkloadInput) => Promise<WorkloadDetail>;
  onWorkflowSaved?: (workflow: WorkflowRecord, launchedWorkload?: WorkloadDetail) => void;
}

export function EasyDeLSubmitStudio({
  shapes,
  singleOffer,
  hasOffers,
  easydelBridge,
  initialMode,
  editingWorkflow = null,
  submitting,
  setSubmitting,
  error,
  setError,
  onClose,
  onSubmit,
  onWorkflowSaved,
}: EasyDeLSubmitStudioProps) {
  const [catalog, setCatalog] = useState<EasyDeLCatalogResponse | null>(null);
  const [savedWorkflows, setSavedWorkflows] = useState<WorkflowRecord[]>([]);
  const [draft, setDraft] = useState<EasyDeLWorkflowDraft>(() =>
    createInitialDraft(editingWorkflow, singleOffer, initialMode),
  );
  const [validationValid, setValidationValid] = useState(true);
  const [previewOpen, setPreviewOpen] = useState(false);
  const [previewData, setPreviewData] = useState<EasyDeLRenderResponse | null>(null);
  const [previewTab, setPreviewTab] = useState<"yaml" | "python" | "command">("yaml");
  const [previewLoading, setPreviewLoading] = useState(false);

  const [savePanelOpen, setSavePanelOpen] = useState(false);
  const [saveAndLaunchMode, setSaveAndLaunchMode] = useState(false);
  const [meta, setMeta] = useState(() => ({
    name: editingWorkflow?.workflow.name ?? "",
    description: editingWorkflow?.workflow.description ?? "",
    tags: (editingWorkflow?.workflow.tags ?? []).join(", "),
    visibility: (editingWorkflow?.workflow.visibility ?? "team") as WorkflowVisibility,
    sharedWith: (editingWorkflow?.workflow.shared_with ?? []).join(", "),
    changeNote: "",
  }));

  useEffect(() => {
    if (!singleOffer) return;
    const [fleet, shape] = singleOffer.split("/", 2);
    setDraft((cur) =>
      !cur.hardware.fleet && !cur.hardware.shape ? { ...cur, hardware: { ...cur.hardware, fleet, shape } } : cur,
    );
  }, [singleOffer]);

  useEffect(() => {
    if (!easydelBridge) return;
    const controller = new AbortController();
    easydelBridge
      .getCatalog(controller.signal)
      .then((res) => !controller.signal.aborted && setCatalog(res))
      .catch(() => {});
    easydelBridge
      .listWorkflows(controller.signal)
      .then((res) => !controller.signal.aborted && setSavedWorkflows(res.items))
      .catch(() => {});
    return () => controller.abort();
  }, [easydelBridge]);

  const handleValidationChange = useCallback((state: { valid: boolean }) => setValidationValid(state.valid), []);

  const renderPayload = (resolveRefs: boolean) => ({
    elarge_yaml: draft.elargeYaml,
    elarge_config: draft.elargeConfig,
    runtime: draft.runtime,
    hardware: draft.hardware,
    tracking: draft.tracking,
    environment: draft.environment,
    secret_mounts: draft.secretMounts,
    resolve_refs: resolveRefs,
  });

  const handleLoadTemplateOrWorkflow = async (value: string) => {
    if (!value) return;
    setError(null);
    if (value.startsWith("mode:")) {
      const mode = value.slice(5) as EasyDeLWorkflowMode;
      const tpl = templateForMode(mode, catalog);
      setDraft((prev) => ({ ...prev, mode, elargeConfig: tpl, elargeYaml: `${serializeYaml(tpl)}\n` }));
      return;
    }
    if (value.startsWith("wf:") && easydelBridge) {
      try {
        const detail = await easydelBridge.getWorkflow(value.slice(3));
        setDraft(draftFromRevision(detail.workflow.mode, detail.latest_revision));
      } catch (err) {
        setError(errorMessage(err, "Unable to load selected workflow."));
      }
    }
  };

  const handlePreviewFiles = async () => {
    setError(null);
    setPreviewOpen(true);
    setPreviewLoading(true);
    try {
      const rendered: EasyDeLRenderResponse = easydelBridge
        ? await easydelBridge.render(renderPayload(false))
        : {
            yaml: draft.elargeYaml,
            launcher_python: null,
            command: "python -m easydel.scripts.elarge --config easydel-workflow.yaml",
            setup_summary: { install_mode: draft.runtime.install_mode, ref: draft.runtime.ref },
            dependencies: draft.runtime.extra_dependencies,
            tracking_env: {},
            warnings: [],
          };
      setPreviewData(rendered);
      setPreviewTab(rendered.launcher_python ? "python" : "yaml");
    } catch (err) {
      setError(errorMessage(err, "Unable to render workflow files."));
    } finally {
      setPreviewLoading(false);
    }
  };

  const handleLaunchOnce = async () => {
    setError(null);
    const { fleet, shape } = draft.hardware;
    if (!fleet || !shape)
      return setError("Select hardware (Fleet / Shape) in the Hardware & Telemetry node before launching.");
    if (
      draft.hardware.checkpointable &&
      (!draft.hardware.checkpoint_hook?.trim() || !draft.hardware.checkpoint_output_uri?.trim())
    ) {
      return setError("Spot checkpointing requires both a checkpoint hook and a durable checkpoint output URI.");
    }
    if (!validationValid) return setError("Fix the highlighted EasyDeL validation errors before launching.");

    setSubmitting(true);
    try {
      const rendered = easydelBridge
        ? await easydelBridge.render(renderPayload(true))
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
      const rawModel = (draft.elargeConfig.model as { name_or_path?: unknown } | undefined)?.name_or_path;
      const modelName = typeof rawModel === "string" ? (rawModel.split("/").pop() ?? "easydel") : "easydel";
      const hw = draft.hardware;
      await onSubmit({
        fleet,
        shape,
        pods: hw.pods,
        zone: hw.zone ?? undefined,
        name: meta.name.trim() || `easydel-${draft.mode}-${modelName}`,
        priority: hw.priority_band,
        command: rendered.command,
        estimatedDurationSeconds: hw.estimated_duration_seconds,
        checkpointable: hw.checkpointable,
        checkpointHook: hw.checkpointable ? hw.checkpoint_hook?.trim() || undefined : undefined,
        checkpointUri: hw.checkpointable ? hw.checkpoint_output_uri?.trim() || undefined : undefined,
        checkpointGraceSeconds: hw.checkpoint_grace_seconds,
        maxRetries: hw.max_retries,
        maxFailureRetries: hw.max_failure_retries,
        maxPreemptionRetries: hw.max_preemption_retries,
        reclaimPolicy: hw.reclaim_policy,
        ...(hw.named_assets.length > 0 ? { namedAssets: hw.named_assets } : {}),
        ...(hw.tpu_chips ? { tpuChips: hw.tpu_chips } : {}),
        ...(hw.cross_region_transfer_policy ? { crossRegionTransferPolicy: hw.cross_region_transfer_policy } : {}),
        ...(draft.runtime.workspace ? { workspace: draft.runtime.workspace } : {}),
        environment: { ...rendered.tracking_env, ...draft.environment },
        labels: { ...draft.labels, "eyvan.workflow_mode": draft.mode },
        ...(Object.keys(draft.secretMounts).length > 0 ? { secretMounts: draft.secretMounts } : {}),
        ...(rendered.setup ? { setup: rendered.setup } : {}),
        ...(rendered.dependencies.length > 0 ? { dependencies: rendered.dependencies } : {}),
      });
      onClose();
    } catch (err) {
      setError(errorMessage(err, "EasyDeL workload launch failed."));
    } finally {
      setSubmitting(false);
    }
  };

  const handleSaveCommit = async (launchAfter: boolean) => {
    setError(null);
    if (!easydelBridge) return setError("Workflows API is not connected in this view.");
    const trimmedName = meta.name.trim();
    if (!trimmedName) return setError("Give this workflow a name before saving.");
    if (!validationValid) return setError("Fix the highlighted EasyDeL validation errors before saving.");
    if (launchAfter && (!draft.hardware.fleet || !draft.hardware.shape)) {
      return setError("Select hardware (Fleet / Shape) in the Hardware & Telemetry node before launching.");
    }
    const splitCsv = (s: string) =>
      s
        .split(",")
        .map((x) => x.trim())
        .filter(Boolean);
    const common = {
      name: trimmedName,
      description: meta.description.trim(),
      mode: draft.mode,
      tags: splitCsv(meta.tags),
      visibility: meta.visibility,
      shared_with: splitCsv(meta.sharedWith),
      elarge_config: draft.elargeConfig,
      elarge_yaml: draft.elargeYaml,
      runtime: draft.runtime,
      hardware: draft.hardware,
      tracking: draft.tracking,
      environment: draft.environment,
      secret_mounts: draft.secretMounts,
      labels: draft.labels,
    };

    setSubmitting(true);
    try {
      const savedRecord = editingWorkflow
        ? (
            await easydelBridge.updateWorkflow(editingWorkflow.workflow.id, {
              expected_version: editingWorkflow.workflow.latest_version,
              ...common,
              change_note: meta.changeNote.trim() || "Updated via EasyDeL Visual Studio",
            })
          ).workflow
        : (
            await easydelBridge.createWorkflow({
              ...common,
              change_note: meta.changeNote.trim() || "Initial workflow revision",
            })
          ).workflow;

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
    } catch (err) {
      setError(errorMessage(err, launchAfter ? "Save & Launch failed." : "Unable to save workflow."));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="wf-modal-studio-wrap">
      <div className="wf-modal-template-picker" style={{ padding: "6px 18px 0" }}>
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
      <div className="modal-body wf-modal-body">
        <FormError error={error} />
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
              <Field label="Workflow name">
                <input
                  aria-label="Workflow name"
                  value={meta.name}
                  onChange={(e) => setMeta((m) => ({ ...m, name: e.target.value }))}
                  placeholder="qwen3-8b-muon-gspo"
                />
              </Field>
              <Field label="Visibility">
                <select
                  aria-label="Workflow visibility"
                  value={meta.visibility}
                  onChange={(e) => setMeta((m) => ({ ...m, visibility: e.target.value as WorkflowVisibility }))}
                >
                  <option value="private">Private (only me &amp; admins)</option>
                  <option value="shared">Shared (specific teammates)</option>
                  <option value="team">Team (project members)</option>
                </select>
              </Field>
              <Field label="Description" className="field field-wide">
                <input
                  aria-label="Workflow description"
                  value={meta.description}
                  onChange={(e) => setMeta((m) => ({ ...m, description: e.target.value }))}
                  placeholder="Custom Muon optimizer experiment on Qwen3-8B"
                />
              </Field>
              <Field label="Tags (comma-separated)">
                <input
                  aria-label="Workflow tags"
                  value={meta.tags}
                  onChange={(e) => setMeta((m) => ({ ...m, tags: e.target.value }))}
                  placeholder="muon, gspo, qwen3"
                />
              </Field>
              <Field label="Change note">
                <input
                  aria-label="Revision change note"
                  value={meta.changeNote}
                  onChange={(e) => setMeta((m) => ({ ...m, changeNote: e.target.value }))}
                  placeholder="Initial config or what changed"
                />
              </Field>
              {meta.visibility === "shared" && (
                <Field label="Shared with (comma-separated usernames / subjects)" className="field field-wide">
                  <input
                    aria-label="Workflow shared with"
                    value={meta.sharedWith}
                    onChange={(e) => setMeta((m) => ({ ...m, sharedWith: e.target.value }))}
                    placeholder="alice, bob"
                  />
                </Field>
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
                disabled={submitting || !meta.name.trim()}
                onClick={() => void handleSaveCommit(saveAndLaunchMode)}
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
            disabled={submitting || !validationValid || !hasOffers}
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
  );
}
