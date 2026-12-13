// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Code2, Eye, LoaderCircle, Play, Rocket, Save, X } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import { parseCsv } from "../lib/format";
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
import type { EasyDeLSubmitBridge, EditingWorkflowContext } from "./SubmitWorkloadModalCore";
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
import * as U from "./ui";

const draftFromRevision = (
  mode: EasyDeLWorkflowMode,
  rev: EditingWorkflowContext["revision"],
): EasyDeLWorkflowDraft => ({
  mode,
  elargeConfig: structuredClone(rev.elarge_config),
  elargeYaml: rev.elarge_yaml_raw?.trim() ? rev.elarge_yaml_raw : `${serializeYaml(rev.elarge_config)}\n`,
  runtime: structuredClone(rev.runtime),
  hardware: structuredClone(rev.hardware),
  tracking: structuredClone(rev.tracking),
  environment: { ...rev.environment },
  secretMounts: { ...rev.secret_mounts },
  labels: { ...rev.labels },
});

function createInitialDraft(
  editing: EditingWorkflowContext | null | undefined,
  defaultOffer?: string,
  initialMode: EasyDeLWorkflowMode = "sft",
): EasyDeLWorkflowDraft {
  if (editing) return draftFromRevision(editing.workflow.mode, editing.revision);
  const tpl = templateForMode(initialMode, BUILTIN_EASYDEL_CATALOG);
  const hardware = createDefaultHardware();
  if (defaultOffer) [hardware.fleet, hardware.shape] = defaultOffer.split("/", 2);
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
  const [draft, setDraft] = useState<EasyDeLWorkflowDraft>(() =>
    createInitialDraft(editingWorkflow, singleOffer, initialMode),
  );
  const [st, patch] = U.usePatch({
    catalog: null as EasyDeLCatalogResponse | null,
    savedWorkflows: [] as WorkflowRecord[],
    valid: true,
    previewOpen: false,
    previewData: null as EasyDeLRenderResponse | null,
    previewTab: "yaml" as "yaml" | "python" | "command",
    previewLoading: false,
    savePanelOpen: false,
    saveAndLaunch: false,
  });
  const [meta, patchMeta] = U.usePatch(() => ({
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
    const ctrl = new AbortController();
    easydelBridge
      .getCatalog(ctrl.signal)
      .then((catalog) => !ctrl.signal.aborted && patch({ catalog }))
      .catch(() => {});
    easydelBridge
      .listWorkflows(ctrl.signal)
      .then((r) => !ctrl.signal.aborted && patch({ savedWorkflows: r.items }))
      .catch(() => {});
    return () => ctrl.abort();
  }, [easydelBridge, patch]);

  const handleValidationChange = useCallback((s: { valid: boolean }) => patch({ valid: s.valid }), [patch]);

  const renderDraft = async (resolveRefs: boolean): Promise<EasyDeLRenderResponse> =>
    easydelBridge
      ? easydelBridge.render({
          elarge_yaml: draft.elargeYaml,
          elarge_config: draft.elargeConfig,
          runtime: draft.runtime,
          hardware: draft.hardware,
          tracking: draft.tracking,
          environment: draft.environment,
          secret_mounts: draft.secretMounts,
          resolve_refs: resolveRefs,
        })
      : {
          yaml: draft.elargeYaml,
          launcher_python: null,
          command: "python -m easydel.scripts.elarge --config easydel-workflow.yaml",
          setup: undefined,
          setup_summary: resolveRefs ? {} : { install_mode: draft.runtime.install_mode, ref: draft.runtime.ref },
          dependencies: draft.runtime.extra_dependencies,
          tracking_env: {},
          warnings: [],
        };

  const loadTemplateOrWorkflow = async (value: string) => {
    if (!value) return;
    setError(null);
    if (value.startsWith("mode:")) {
      const mode = value.slice(5) as EasyDeLWorkflowMode;
      const tpl = templateForMode(mode, st.catalog);
      return setDraft((prev) => ({ ...prev, mode, elargeConfig: tpl, elargeYaml: `${serializeYaml(tpl)}\n` }));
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

  const previewFiles = async () => {
    setError(null);
    patch({ previewOpen: true, previewLoading: true });
    try {
      const previewData = await renderDraft(false);
      patch({ previewData, previewTab: previewData.launcher_python ? "python" : "yaml" });
    } catch (err) {
      setError(errorMessage(err, "Unable to render workflow files."));
    } finally {
      patch({ previewLoading: false });
    }
  };

  const launchOnce = async () => {
    setError(null);
    const hw = draft.hardware;
    if (!hw.fleet || !hw.shape)
      return setError("Select hardware (Fleet / Shape) in the Hardware & Telemetry node before launching.");
    if (hw.checkpointable && (!hw.checkpoint_hook?.trim() || !hw.checkpoint_output_uri?.trim())) {
      return setError("Spot checkpointing requires both a checkpoint hook and a durable checkpoint output URI.");
    }
    if (!st.valid) return setError("Fix the highlighted EasyDeL validation errors before launching.");
    setSubmitting(true);
    try {
      const rendered = await renderDraft(true);
      const rawModel = (draft.elargeConfig.model as { name_or_path?: unknown } | undefined)?.name_or_path;
      const modelName = typeof rawModel === "string" ? (rawModel.split("/").pop() ?? "easydel") : "easydel";
      await onSubmit({
        fleet: hw.fleet,
        shape: hw.shape,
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
        ...(hw.named_assets.length ? { namedAssets: hw.named_assets } : {}),
        ...(hw.tpu_chips ? { tpuChips: hw.tpu_chips } : {}),
        ...(hw.cross_region_transfer_policy ? { crossRegionTransferPolicy: hw.cross_region_transfer_policy } : {}),
        ...(draft.runtime.workspace ? { workspace: draft.runtime.workspace } : {}),
        environment: { ...rendered.tracking_env, ...draft.environment },
        labels: { ...draft.labels, "eyvan.workflow_mode": draft.mode },
        ...(Object.keys(draft.secretMounts).length ? { secretMounts: draft.secretMounts } : {}),
        ...(rendered.setup ? { setup: rendered.setup } : {}),
        ...(rendered.dependencies.length ? { dependencies: rendered.dependencies } : {}),
      });
      onClose();
    } catch (err) {
      setError(errorMessage(err, "EasyDeL workload launch failed."));
    } finally {
      setSubmitting(false);
    }
  };

  const saveCommit = async (launchAfter: boolean) => {
    setError(null);
    if (!easydelBridge) return setError("Workflows API is not connected in this view.");
    const trimmedName = meta.name.trim();
    if (!trimmedName) return setError("Give this workflow a name before saving.");
    if (!st.valid) return setError("Fix the highlighted EasyDeL validation errors before saving.");
    if (launchAfter && (!draft.hardware.fleet || !draft.hardware.shape)) {
      return setError("Select hardware (Fleet / Shape) in the Hardware & Telemetry node before launching.");
    }
    const common = {
      name: trimmedName,
      description: meta.description.trim(),
      mode: draft.mode,
      tags: parseCsv(meta.tags),
      visibility: meta.visibility,
      shared_with: parseCsv(meta.sharedWith),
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
        const hw = draft.hardware;
        const launched = await easydelBridge.launchWorkflow(savedRecord.id, {
          version: savedRecord.latest_version,
          fleet: hw.fleet ?? undefined,
          shape: hw.shape ?? undefined,
          pods: hw.pods,
          zone: hw.zone ?? undefined,
          priority_band: hw.priority_band,
          estimated_duration_seconds: hw.estimated_duration_seconds,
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

  const previewTabs: Array<readonly ["yaml" | "python" | "command", React.ReactNode]> = [
    ["yaml", "easydel-workflow.yaml"],
    ...(st.previewData?.launcher_python
      ? [
          [
            "python",
            <>
              <Code2 size={12} aria-hidden="true" />
              run_easydel_workflow.py
            </>,
          ] as const,
        ]
      : []),
    ["command", "Launch Command & Setup"],
  ];

  const metaInput = (
    key: Exclude<keyof typeof meta, "visibility">,
    label: string,
    aria: string,
    placeholder: string,
    cls?: string,
  ) => (
    <U.Field label={label} className={cls}>
      <input
        aria-label={aria}
        value={meta[key]}
        onChange={(e) => patchMeta({ [key]: e.target.value })}
        placeholder={placeholder}
      />
    </U.Field>
  );

  return (
    <div className="wf-modal-studio-wrap">
      <div className="wf-modal-template-picker" style={{ padding: "6px 18px 0" }}>
        <select
          aria-label="Load workflow or template"
          defaultValue=""
          onChange={(e) => {
            const val = e.target.value;
            e.target.value = "";
            void loadTemplateOrWorkflow(val);
          }}
        >
          <option value="">Load workflow / template…</option>
          <optgroup label="Curated EasyDeL Templates">
            {Object.values(st.catalog?.modes ?? BUILTIN_EASYDEL_CATALOG.modes).map((m) => (
              <option key={m.id} value={`mode:${m.id}`}>
                Template: {m.label}
              </option>
            ))}
          </optgroup>
          {st.savedWorkflows.length > 0 && (
            <optgroup label="Saved Project Workflows">
              {st.savedWorkflows.map((wf) => (
                <option key={wf.id} value={`wf:${wf.id}`}>
                  {wf.name} (v{wf.latest_version} · {wf.mode})
                </option>
              ))}
            </optgroup>
          )}
        </select>
      </div>
      <div className="modal-body wf-modal-body">
        <U.FormError error={error} />
        <EasyDeLWorkflowEditor
          draft={draft}
          onChangeDraft={setDraft}
          catalog={st.catalog}
          shapes={shapes}
          loadTrainerSchema={easydelBridge?.getTrainerSchema}
          validateWorkflow={easydelBridge?.validate}
          previewLauncherPython={st.previewData?.launcher_python}
          onValidationChange={handleValidationChange}
        />

        {st.previewOpen && (
          <div className="wf-preview-panel" data-testid="wf-generated-preview">
            <div className="wf-section-head-row">
              {U.segmented(
                "Generated artifact preview",
                st.previewTab,
                (previewTab) => patch({ previewTab }),
                previewTabs,
              )}
              {U.btn(null, () => patch({ previewOpen: false }), {
                v: "i",
                cls: "icon-button-small",
                icon: X,
                size: 14,
                aria: "Close preview",
              })}
            </div>
            {st.previewLoading ? (
              <div className="wf-muted-row">
                <LoaderCircle size={14} className="spin" /> Rendering workflow files…
              </div>
            ) : (
              <pre className="wf-code-preview">
                {st.previewTab === "yaml"
                  ? (st.previewData?.yaml ?? draft.elargeYaml)
                  : st.previewTab === "python"
                    ? (st.previewData?.launcher_python ?? "")
                    : `${st.previewData?.command ?? ""}\n\n# Setup summary:\n${JSON.stringify(st.previewData?.setup_summary ?? {}, null, 2)}`}
              </pre>
            )}
          </div>
        )}

        {st.savePanelOpen && (
          <div className="wf-save-panel" data-testid="wf-save-popover">
            <div className="wf-section-head-row">
              <strong>
                {editingWorkflow
                  ? `Save revision v${editingWorkflow.workflow.latest_version + 1}`
                  : st.saveAndLaunch
                    ? "Save workflow & launch"
                    : "Save workflow to library"}
              </strong>
              {U.btn(null, () => patch({ savePanelOpen: false }), {
                v: "i",
                cls: "icon-button-small",
                icon: X,
                size: 14,
                aria: "Close save form",
              })}
            </div>
            <div className="form-grid form-grid-two">
              {metaInput("name", "Workflow name", "Workflow name", "qwen3-8b-muon-gspo")}
              <U.Field label="Visibility">
                <select
                  aria-label="Workflow visibility"
                  value={meta.visibility}
                  onChange={(e) => patchMeta({ visibility: e.target.value as WorkflowVisibility })}
                >
                  <option value="private">Private (only me &amp; admins)</option>
                  <option value="shared">Shared (specific teammates)</option>
                  <option value="team">Team (project members)</option>
                </select>
              </U.Field>
              {metaInput(
                "description",
                "Description",
                "Workflow description",
                "Custom Muon optimizer experiment on Qwen3-8B",
                "field field-wide",
              )}
              {metaInput("tags", "Tags (comma-separated)", "Workflow tags", "muon, gspo, qwen3")}
              {metaInput("changeNote", "Change note", "Revision change note", "Initial config or what changed")}
              {meta.visibility === "shared" &&
                metaInput(
                  "sharedWith",
                  "Shared with (comma-separated usernames / subjects)",
                  "Workflow shared with",
                  "alice, bob",
                  "field field-wide",
                )}
            </div>
            <div className="wf-inline-actions">
              {U.btn("Cancel", () => patch({ savePanelOpen: false }), { dis: submitting })}
              <button
                type="button"
                className="button button-primary"
                disabled={submitting || !meta.name.trim()}
                onClick={() => void saveCommit(st.saveAndLaunch)}
              >
                {submitting ? (
                  <LoaderCircle size={14} className="spin" />
                ) : st.saveAndLaunch ? (
                  <Rocket size={14} />
                ) : (
                  <Save size={14} />
                )}
                {st.saveAndLaunch ? "Confirm Save & Launch" : "Confirm Save"}
              </button>
            </div>
          </div>
        )}
      </div>

      <div className="modal-footer wf-modal-footer">
        <div className="wf-modal-footer-left">
          {U.btn("Preview Generated Files", () => void previewFiles(), { icon: Eye, size: 14, dis: submitting })}
        </div>
        <div className="wf-modal-footer-right">
          {U.btn("Cancel", onClose, { dis: submitting })}
          {easydelBridge &&
            U.btn("Save Workflow", () => patch({ saveAndLaunch: false, savePanelOpen: true }), {
              icon: Save,
              size: 14,
              dis: submitting || !st.valid,
            })}
          {U.btn("Launch Once", () => void launchOnce(), {
            icon: Play,
            size: 14,
            dis: submitting || !st.valid || !hasOffers,
          })}
          {easydelBridge && (
            <button
              className="button button-primary"
              type="button"
              disabled={submitting || !st.valid}
              onClick={() => patch({ saveAndLaunch: true, savePanelOpen: true })}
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
