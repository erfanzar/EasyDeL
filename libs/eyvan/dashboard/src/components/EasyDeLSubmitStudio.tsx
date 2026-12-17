// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import { parseCsv } from "../lib/format";
import type * as T from "../types";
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
  mode: T.EasyDeLWorkflowMode,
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
  initialMode: T.EasyDeLWorkflowMode = "sft",
): EasyDeLWorkflowDraft {
  if (editing) return draftFromRevision(editing.workflow.mode, editing.revision);
  const tpl = templateForMode(initialMode, BUILTIN_EASYDEL_CATALOG),
    hardware = createDefaultHardware();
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

const VIS_CHOICES: readonly U.SelectOpt[] = [
  ["private", "Private (only me & admins)"],
  ["shared", "Shared (specific teammates)"],
  ["team", "Team (project members)"],
];

export interface EasyDeLSubmitStudioProps {
  shapes: T.AvailableShape[];
  singleOffer?: string;
  hasOffers: boolean;
  easydelBridge?: EasyDeLSubmitBridge;
  initialMode: T.EasyDeLWorkflowMode;
  editingWorkflow?: EditingWorkflowContext | null;
  submitting: boolean;
  setSubmitting: (busy: boolean) => void;
  error: string | null;
  setError: (err: string | null) => void;
  onClose: () => void;
  onSubmit: (input: T.SubmitWorkloadInput) => Promise<T.WorkloadDetail>;
  onWorkflowSaved?: (workflow: T.WorkflowRecord, launchedWorkload?: T.WorkloadDetail) => void;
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
    valid: true,
    previewOpen: false,
    previewData: null as T.EasyDeLRenderResponse | null,
    previewTab: "yaml" as "yaml" | "python" | "command",
    previewLoading: false,
    savePanelOpen: false,
    saveAndLaunch: false,
  });
  const panelRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!st.previewOpen && !st.savePanelOpen) return;
    const panel = panelRef.current;
    panel?.scrollIntoView?.({ block: "start" });
    (panel?.querySelector<HTMLInputElement>("input") ?? panel)?.focus({ preventScroll: true });
  }, [st.previewOpen, st.savePanelOpen, st.saveAndLaunch]);
  const [meta, patchMeta] = U.usePatch(() => ({
    name: editingWorkflow?.workflow.name ?? "",
    description: editingWorkflow?.workflow.description ?? "",
    tags: (editingWorkflow?.workflow.tags ?? []).join(", "),
    visibility: (editingWorkflow?.workflow.visibility ?? "team") as T.WorkflowVisibility,
    sharedWith: (editingWorkflow?.workflow.shared_with ?? []).join(", "),
    changeNote: "",
  }));

  useEffect(() => {
    if (!singleOffer) return;
    const [fleet, shape] = singleOffer.split("/", 2);
    setDraft((c) => (!c.hardware.fleet && !c.hardware.shape ? { ...c, hardware: { ...c.hardware, fleet, shape } } : c));
  }, [singleOffer]);

  const bridgeRes = U.useQuery(
    async (s) => {
      const [catalog, wfs] = await Promise.all([
        easydelBridge!.getCatalog(s).catch(() => null),
        easydelBridge!.listWorkflows(s).catch(() => ({ items: [] as T.WorkflowRecord[] })),
      ]);
      return { catalog, savedWorkflows: wfs.items };
    },
    [easydelBridge],
    { enabled: Boolean(easydelBridge) },
  );
  const catalog = bridgeRes.data?.catalog ?? null;
  const savedWorkflows = bridgeRes.data?.savedWorkflows ?? [];

  const handleValidationChange = useCallback((s: { valid: boolean }) => patch({ valid: s.valid }), [patch]);

  const renderDraft = async (resolveRefs: boolean): Promise<T.EasyDeLRenderResponse> =>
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
      const mode = value.slice(5) as T.EasyDeLWorkflowMode;
      const tpl = templateForMode(mode, catalog);
      return setDraft((prev) => ({ ...prev, mode, elargeConfig: tpl, elargeYaml: `${serializeYaml(tpl)}\n` }));
    }
    if (value.startsWith("wf:") && easydelBridge) {
      try {
        const d = await easydelBridge.getWorkflow(value.slice(3));
        setDraft(draftFromRevision(d.workflow.mode, d.latest_revision));
      } catch (err) {
        setError(errorMessage(err, "Unable to load selected workflow."));
      }
    }
  };

  const previewFiles = async () => {
    setError(null);
    patch({ previewOpen: true, previewLoading: true, savePanelOpen: false });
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
    if (hw.checkpointable && (!hw.checkpoint_hook?.trim() || !hw.checkpoint_output_uri?.trim()))
      return setError("Spot checkpointing requires both a checkpoint hook and a durable checkpoint output URI.");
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
    if (launchAfter && (!draft.hardware.fleet || !draft.hardware.shape))
      return setError("Select hardware (Fleet / Shape) in the Hardware & Telemetry node before launching.");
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
      const saved = (
        editingWorkflow
          ? await easydelBridge.updateWorkflow(editingWorkflow.workflow.id, {
              expected_version: editingWorkflow.workflow.latest_version,
              ...common,
              change_note: meta.changeNote.trim() || "Updated via EasyDeL Visual Studio",
            })
          : await easydelBridge.createWorkflow({
              ...common,
              change_note: meta.changeNote.trim() || "Initial workflow revision",
            })
      ).workflow;
      let launchedWorkload: T.WorkloadDetail | undefined;
      if (launchAfter) {
        const hw = draft.hardware;
        const launched = await easydelBridge.launchWorkflow(saved.id, {
          version: saved.latest_version,
          fleet: hw.fleet ?? undefined,
          shape: hw.shape ?? undefined,
          pods: hw.pods,
          zone: hw.zone ?? undefined,
          priority_band: hw.priority_band,
          estimated_duration_seconds: hw.estimated_duration_seconds,
          experiment_id: draft.tracking.experiment_id ?? undefined,
        });
        if (launched.workload && typeof (launched.workload as T.WorkloadDetail).id === "string")
          launchedWorkload = launched.workload as T.WorkloadDetail;
      }
      onWorkflowSaved?.(saved, launchedWorkload);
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
      ? [["python", <>{U.ico(Ic.Code2, 12)}run_easydel_workflow.py</>] as const]
      : []),
    ["command", "Launch Command & Setup"],
  ];
  const mInp = (key: Exclude<keyof typeof meta, "visibility">, label: string, aria: string, ph: string, cls?: string) =>
    U.inp(label, meta[key], (v) => patchMeta({ [key]: v }), { aria, ph, cls });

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
        <U.FormError error={error} />
        <EasyDeLWorkflowEditor
          draft={draft}
          onChangeDraft={setDraft}
          catalog={catalog}
          shapes={shapes}
          loadTrainerSchema={easydelBridge?.getTrainerSchema}
          validateWorkflow={easydelBridge?.validate}
          previewLauncherPython={st.previewData?.launcher_python}
          onValidationChange={handleValidationChange}
        />
        {st.previewOpen && (
          <div ref={panelRef} tabIndex={-1} className="wf-preview-panel" data-testid="wf-generated-preview">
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
                icon: Ic.X,
                size: 14,
                aria: "Close preview",
              })}
            </div>
            {st.previewLoading ? (
              <div className="wf-muted-row">
                <Ic.LoaderCircle size={14} className="spin" /> Rendering workflow files…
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
          <div ref={panelRef} tabIndex={-1} className="wf-save-panel" data-testid="wf-save-popover">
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
                icon: Ic.X,
                size: 14,
                aria: "Close save form",
              })}
            </div>
            <div className="form-grid form-grid-two">
              {mInp("name", "Workflow name", "Workflow name", "qwen3-8b-muon-gspo")}
              {U.fieldSel(
                "Visibility",
                meta.visibility,
                (v) => patchMeta({ visibility: v as T.WorkflowVisibility }),
                VIS_CHOICES,
                { aria: "Workflow visibility" },
              )}
              {mInp(
                "description",
                "Description",
                "Workflow description",
                "Custom Muon optimizer experiment on Qwen3-8B",
                "field field-wide",
              )}
              {mInp("tags", "Tags (comma-separated)", "Workflow tags", "muon, gspo, qwen3")}
              {mInp("changeNote", "Change note", "Revision change note", "Initial config or what changed")}
              {meta.visibility === "shared" &&
                mInp(
                  "sharedWith",
                  "Shared with (comma-separated usernames / subjects)",
                  "Workflow shared with",
                  "alice, bob",
                  "field field-wide",
                )}
            </div>
            <div className="wf-inline-actions">
              {U.btn("Cancel", () => patch({ savePanelOpen: false }), { dis: submitting })}
              {U.pb(
                st.saveAndLaunch ? "Confirm Save & Launch" : "Confirm Save",
                () => void saveCommit(st.saveAndLaunch),
                {
                  icon: submitting ? Ic.LoaderCircle : st.saveAndLaunch ? Ic.Rocket : Ic.Save,
                  iconCls: submitting ? "spin" : undefined,
                  dis: submitting || !meta.name.trim(),
                },
              )}
            </div>
          </div>
        )}
      </div>
      <div className="modal-footer wf-modal-footer">
        <div className="wf-modal-footer-left">
          {U.btn("Preview Generated Files", () => void previewFiles(), { icon: Ic.Eye, size: 14, dis: submitting })}
        </div>
        <div className="wf-modal-footer-right">
          {U.btn("Cancel", onClose, { dis: submitting })}
          {easydelBridge &&
            U.btn("Save Workflow", () => patch({ saveAndLaunch: false, savePanelOpen: true, previewOpen: false }), {
              icon: Ic.Save,
              size: 14,
              dis: submitting || !st.valid,
            })}
          {U.btn("Launch Once", () => void launchOnce(), {
            icon: Ic.Play,
            size: 14,
            dis: submitting || !st.valid || !hasOffers,
          })}
          {easydelBridge &&
            U.pb("Save & Launch", () => patch({ saveAndLaunch: true, savePanelOpen: true, previewOpen: false }), {
              icon: submitting ? Ic.LoaderCircle : Ic.Rocket,
              iconCls: submitting ? "spin" : undefined,
              dis: submitting || !st.valid,
            })}
        </div>
      </div>
    </div>
  );
}
