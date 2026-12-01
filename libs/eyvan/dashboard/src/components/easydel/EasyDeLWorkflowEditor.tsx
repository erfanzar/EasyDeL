// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertCircle, AlertTriangle, CheckCircle2, Code2, Columns2, GitFork, LoaderCircle } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type {
  AvailableShape,
  EasyDeLCatalogResponse,
  EasyDeLRuntimeSpec,
  EasyDeLTrainerSchemaResponse,
  EasyDeLValidateRequest,
  EasyDeLValidateResponse,
  EasyDeLValidationIssue,
  EasyDeLWorkflowMode,
  WorkflowHardwareTemplate,
  WorkflowTrackingTemplate,
} from "../../types";
import { EasyDeLExtensionsInspector } from "./EasyDeLExtensionsInspector";
import { EasyDeLInfraAndRuntimeInspector } from "./EasyDeLInfraAndRuntimeInspector";
import { EasyDeLModelAndDataInspector } from "./EasyDeLModelAndDataInspector";
import { EasyDeLPipelineGraph, nodeIdForIssuePath, type WorkflowNodeId } from "./EasyDeLPipelineGraph";
import { EasyDeLTrainerInspector } from "./EasyDeLTrainerInspector";
import {
  BUILTIN_EASYDEL_CATALOG,
  deleteAtPath,
  deleteYamlPath,
  inferShapeChips,
  parseYamlDocument,
  scanClientSecrets,
  serializeYaml,
  setAtPath,
  setYamlPath,
  templateForMode,
} from "./yamlSync";

export type StudioViewMode = "graph" | "split" | "raw";
export type RawCodeTab = "yaml" | "json" | "python";

export interface EasyDeLWorkflowDraft {
  mode: EasyDeLWorkflowMode;
  elargeConfig: Record<string, unknown>;
  elargeYaml: string;
  runtime: EasyDeLRuntimeSpec;
  hardware: WorkflowHardwareTemplate;
  tracking: WorkflowTrackingTemplate;
  environment: Record<string, string>;
  secretMounts: Record<string, string>;
  labels: Record<string, string>;
}

export interface EasyDeLWorkflowEditorProps {
  draft: EasyDeLWorkflowDraft;
  onChangeDraft: (next: EasyDeLWorkflowDraft) => void;
  catalog?: EasyDeLCatalogResponse | null;
  shapes?: AvailableShape[];
  loadTrainerSchema?: (trainerId: string, signal?: AbortSignal) => Promise<EasyDeLTrainerSchemaResponse>;
  validateWorkflow?: (input: EasyDeLValidateRequest, signal?: AbortSignal) => Promise<EasyDeLValidateResponse>;
  previewLauncherPython?: string | null;
  readOnly?: boolean;
  onValidationChange?: (state: { valid: boolean; errorCount: number; warningCount: number }) => void;
}

const MODE_ORDER: Array<{ id: EasyDeLWorkflowMode; label: string }> = [
  { id: "sft", label: "SFT" },
  { id: "preference", label: "Preference" },
  { id: "online_rl", label: "Online RL" },
  { id: "agent_flow", label: "AgentFlow" },
  { id: "distillation", label: "Distillation" },
  { id: "reward", label: "Reward" },
  { id: "eval", label: "Eval" },
  { id: "serve", label: "eSurge Serve" },
  { id: "custom", label: "Custom" },
];

function buildLocalLauncherPreview(runtime: EasyDeLRuntimeSpec): string | null {
  const enabledHooks = runtime.python_hooks.filter((h) => h.enabled);
  if (runtime.python_imports.length === 0 && enabledHooks.length === 0) return null;
  const lines: string[] = [
    "# Preview of generated run_easydel_workflow.py (exact launcher rendered by Eyvan on launch)",
    "import functools, importlib",
    "from easydel.infra.elarge import eLargeModel",
    "",
  ];
  if (runtime.python_imports.length > 0) {
    lines.push("# 1. Side-effect imports (auto-register custom optimizers / models / parsers)");
    for (const mod of runtime.python_imports) {
      lines.push(`importlib.import_module(${JSON.stringify(mod)})`);
    }
    lines.push("");
  }
  if (enabledHooks.length > 0) {
    lines.push("# 2. GUI-wired Python hooks");
    for (const hook of enabledHooks) {
      const [mod, attr] = hook.entrypoint.split(":", 2);
      lines.push(
        `# [${hook.target}] ${hook.label} (${hook.invoke_mode}) -> ${mod}:${attr} with inputs=${JSON.stringify(hook.inputs)}`,
      );
    }
    lines.push("");
  }
  lines.push(`elm = eLargeModel.from_yaml(${JSON.stringify(runtime.config_filename || "easydel-workflow.yaml")})`);
  lines.push("elm.run()");
  return lines.join("\n");
}

export function EasyDeLWorkflowEditor({
  draft,
  onChangeDraft,
  catalog,
  shapes = [],
  loadTrainerSchema,
  validateWorkflow,
  previewLauncherPython,
  readOnly = false,
  onValidationChange,
}: EasyDeLWorkflowEditorProps) {
  const effectiveCatalog = catalog ?? BUILTIN_EASYDEL_CATALOG;
  const [viewMode, setViewMode] = useState<StudioViewMode>("graph");
  const [rawTab, setRawTab] = useState<RawCodeTab>("yaml");
  const [selectedNode, setSelectedNode] = useState<WorkflowNodeId>("code");
  const [quickAddNonce, setQuickAddNonce] = useState<{ kind: "package" | "hook"; n: number } | null>(null);
  const [rawText, setRawText] = useState(draft.elargeYaml);
  const [parseError, setParseError] = useState<{ message: string; line: number; column: number } | null>(null);
  const [serverValidation, setServerValidation] = useState<EasyDeLValidateResponse | null>(null);
  const [validating, setValidating] = useState(false);
  const [showIssuesPopover, setShowIssuesPopover] = useState(false);

  const lastExternalYamlRef = useRef(draft.elargeYaml);
  useEffect(() => {
    if (draft.elargeYaml !== lastExternalYamlRef.current) {
      lastExternalYamlRef.current = draft.elargeYaml;
      setRawText(draft.elargeYaml);
      setParseError(null);
    }
  }, [draft.elargeYaml]);

  // Client-side instant secret & syntax diagnostics
  const clientSecrets = useMemo(
    () => scanClientSecrets(draft.elargeConfig, draft.environment, draft.runtime),
    [draft.elargeConfig, draft.environment, draft.runtime],
  );

  // Debounced server validation
  useEffect(() => {
    if (!validateWorkflow || parseError) return;
    const controller = new AbortController();
    const timer = globalThis.setTimeout(() => {
      setValidating(true);
      validateWorkflow(
        {
          elarge_yaml: draft.elargeYaml,
          runtime: draft.runtime,
          hardware: draft.hardware,
          environment: draft.environment,
          secret_mounts: draft.secretMounts,
        },
        controller.signal,
      )
        .then((res) => {
          if (!controller.signal.aborted) setServerValidation(res);
        })
        .catch(() => {
          // Keep client diagnostics visible if validate endpoint is transiently unreachable.
        })
        .finally(() => {
          if (!controller.signal.aborted) setValidating(false);
        });
    }, 400);
    return () => {
      globalThis.clearTimeout(timer);
      controller.abort();
    };
  }, [
    draft.elargeYaml,
    draft.environment,
    draft.hardware,
    draft.runtime,
    draft.secretMounts,
    parseError,
    validateWorkflow,
  ]);

  const combinedErrors = useMemo<EasyDeLValidationIssue[]>(() => {
    const list: EasyDeLValidationIssue[] = [];
    if (parseError) {
      list.push({
        code: "yaml_syntax",
        path: `line ${parseError.line}`,
        message: `YAML syntax error (line ${parseError.line}): ${parseError.message}`,
      });
    }
    const seen = new Set<string>();
    for (const f of clientSecrets) {
      const k = `${f.code}:${f.path}`;
      seen.add(k);
      list.push(f);
    }
    if (draft.hardware.checkpointable) {
      if (!draft.hardware.checkpoint_hook?.trim()) {
        const k = "checkpoint_hook_required:hardware.checkpoint_hook";
        seen.add(k);
        list.push({
          code: "checkpoint_hook_required",
          path: "hardware.checkpoint_hook",
          message: "Spot checkpointing requires a checkpoint hook command.",
        });
      }
      if (!draft.hardware.checkpoint_output_uri?.trim()) {
        const k = "checkpoint_output_uri_required:hardware.checkpoint_output_uri";
        seen.add(k);
        list.push({
          code: "checkpoint_output_uri_required",
          path: "hardware.checkpoint_output_uri",
          message: "Spot checkpointing requires a durable checkpoint output URI.",
        });
      }
    }
    for (const err of serverValidation?.errors ?? []) {
      const k = `${err.code}:${err.path}`;
      if (!seen.has(k)) list.push(err);
    }
    return list;
  }, [
    clientSecrets,
    draft.hardware.checkpoint_hook,
    draft.hardware.checkpoint_output_uri,
    draft.hardware.checkpointable,
    parseError,
    serverValidation?.errors,
  ]);

  const combinedWarnings = useMemo<EasyDeLValidationIssue[]>(
    () => serverValidation?.warnings ?? [],
    [serverValidation?.warnings],
  );

  useEffect(() => {
    onValidationChange?.({
      valid: combinedErrors.length === 0,
      errorCount: combinedErrors.length,
      warningCount: combinedWarnings.length,
    });
  }, [combinedErrors.length, combinedWarnings.length, onValidationChange]);

  const handleSetPath = useCallback(
    (path: Array<string | number>, value: unknown) => {
      const nextConfig = setAtPath(draft.elargeConfig, path, value);
      const nextYaml = setYamlPath(draft.elargeYaml, path, value);
      lastExternalYamlRef.current = nextYaml;
      setRawText(nextYaml);
      setParseError(null);
      onChangeDraft({ ...draft, elargeConfig: nextConfig, elargeYaml: nextYaml });
    },
    [draft, onChangeDraft],
  );

  const handleDeletePath = useCallback(
    (path: Array<string | number>) => {
      const nextConfig = deleteAtPath(draft.elargeConfig, path);
      const nextYaml = deleteYamlPath(draft.elargeYaml, path);
      lastExternalYamlRef.current = nextYaml;
      setRawText(nextYaml);
      setParseError(null);
      onChangeDraft({ ...draft, elargeConfig: nextConfig, elargeYaml: nextYaml });
    },
    [draft, onChangeDraft],
  );

  const handleModePreset = (mode: EasyDeLWorkflowMode) => {
    if (readOnly) return;
    const template = templateForMode(mode, effectiveCatalog);
    const yaml = `${serializeYaml(template)}\n`;
    lastExternalYamlRef.current = yaml;
    setRawText(yaml);
    setParseError(null);
    onChangeDraft({
      ...draft,
      mode,
      elargeConfig: template,
      elargeYaml: yaml,
    });
  };

  // Debounced parse when user edits Raw YAML / JSON directly
  const rawTimerRef = useRef<ReturnType<typeof globalThis.setTimeout> | null>(null);
  const handleRawCodeChange = (nextText: string) => {
    setRawText(nextText);
    if (rawTimerRef.current) globalThis.clearTimeout(rawTimerRef.current);
    rawTimerRef.current = globalThis.setTimeout(() => {
      const parsed = parseYamlDocument(nextText);
      if (parsed.error || !parsed.value) {
        setParseError(parsed.error ?? { message: "Invalid YAML/JSON mapping", line: 1, column: 1 });
        return;
      }
      setParseError(null);
      const canonicalYaml = rawTab === "json" ? `${serializeYaml(parsed.value)}\n` : nextText;
      lastExternalYamlRef.current = canonicalYaml;
      onChangeDraft({
        ...draft,
        elargeConfig: parsed.value,
        elargeYaml: canonicalYaml,
      });
    }, 200);
  };

  const switchRawTab = (nextTab: RawCodeTab) => {
    setRawTab(nextTab);
    if (nextTab === "json") {
      setRawText(`${JSON.stringify(draft.elargeConfig, null, 2)}\n`);
    } else if (nextTab === "yaml") {
      setRawText(draft.elargeYaml);
    }
  };

  const handleQuickAddStage = (kind: "eval" | "serve" | "custom_step") => {
    if (kind === "custom_step") {
      setSelectedNode("hooks");
      setQuickAddNonce((prev) => ({ kind: "hook", n: (prev?.n ?? 0) + 1 }));
      return;
    }
    const existingActions = Array.isArray(draft.elargeConfig.actions) ? [...draft.elargeConfig.actions] : ["validate"];
    if (kind === "eval") {
      existingActions.push({ eval: { tasks: ["gsm8k"], num_fewshot: 5, output_path: "eval_results.json" } });
    } else {
      existingActions.push({ serve: { host: "0.0.0.0", port: 11556, enable_function_calling: true } });
    }
    handleSetPath(["actions"], existingActions);
    setSelectedNode("stage2");
  };

  const launcherPreview = previewLauncherPython ?? buildLocalLauncherPreview(draft.runtime);
  const sizing = serverValidation?.sizing;
  const selectedHw = sizing?.selected_hardware;
  const chips = selectedHw?.chips ?? sizing?.total_chips ?? inferShapeChips(draft.hardware.shape, draft.hardware.pods);
  const estimatedHbmGib = sizing?.estimate?.total_gib ?? sizing?.estimated_hbm_gib;
  const availableHbmGib = selectedHw?.total_hbm_gib ?? sizing?.available_hbm_gib;
  const sizingFits = selectedHw ? selectedHw.fits : typeof sizing?.fits === "boolean" ? sizing.fits : undefined;
  const hbmNote =
    typeof estimatedHbmGib === "number" && typeof availableHbmGib === "number"
      ? ` · est. ${Math.round(estimatedHbmGib)} / ${Math.round(availableHbmGib)} GiB HBM${sizingFits === false ? " (exceeds HBM)" : ""}`
      : typeof estimatedHbmGib === "number"
        ? ` · est. ${Math.round(estimatedHbmGib)} GiB HBM`
        : "";

  return (
    <div className="wf-studio" data-testid="easydel-workflow-editor">
      <div className="wf-studio-topbar">
        {!readOnly && (
          <div className="wf-mode-strip" role="group" aria-label="EasyDeL workflow mode preset">
            {MODE_ORDER.map((m) => (
              <button
                key={m.id}
                type="button"
                className={`wf-mode-pill${draft.mode === m.id ? " wf-mode-pill-active" : ""}`}
                aria-pressed={draft.mode === m.id}
                onClick={() => handleModePreset(m.id)}
              >
                {m.label}
              </button>
            ))}
          </div>
        )}

        <div className="wf-studio-controls">
          <div className="segmented" role="group" aria-label="Editor view mode">
            <button
              type="button"
              className={viewMode === "graph" ? "segment-active" : ""}
              aria-pressed={viewMode === "graph"}
              onClick={() => setViewMode("graph")}
            >
              <GitFork size={12} aria-hidden="true" />
              Graph
            </button>
            <button
              type="button"
              className={viewMode === "split" ? "segment-active" : ""}
              aria-pressed={viewMode === "split"}
              onClick={() => setViewMode("split")}
            >
              <Columns2 size={12} aria-hidden="true" />
              Split
            </button>
            <button
              type="button"
              className={viewMode === "raw" ? "segment-active" : ""}
              aria-pressed={viewMode === "raw"}
              onClick={() => setViewMode("raw")}
            >
              <Code2 size={12} aria-hidden="true" />
              Raw YAML &amp; Python
            </button>
          </div>

          <button
            type="button"
            data-testid="wf-health-pill"
            className={`wf-health-pill ${
              combinedErrors.length > 0
                ? "wf-health-pill-error"
                : combinedWarnings.length > 0 || sizingFits === false
                  ? "wf-health-pill-warn"
                  : "wf-health-pill-ok"
            }`}
            onClick={() => setShowIssuesPopover((v) => !v)}
          >
            {validating ? (
              <LoaderCircle size={12} className="spin" aria-hidden="true" />
            ) : combinedErrors.length > 0 ? (
              <AlertCircle size={12} aria-hidden="true" />
            ) : combinedWarnings.length > 0 || sizingFits === false ? (
              <AlertTriangle size={12} aria-hidden="true" />
            ) : (
              <CheckCircle2 size={12} aria-hidden="true" />
            )}
            {combinedErrors.length > 0
              ? `${combinedErrors.length} error${combinedErrors.length === 1 ? "" : "s"}`
              : combinedWarnings.length > 0
                ? `${combinedWarnings.length} warning${combinedWarnings.length === 1 ? "" : "s"}${chips ? ` · ${chips} chips` : ""}${hbmNote}`
                : `Ready${chips ? ` · ${chips} chips` : ""}${hbmNote}`}
          </button>
        </div>
      </div>

      {(showIssuesPopover || combinedErrors.length > 0) &&
        (combinedErrors.length > 0 || combinedWarnings.length > 0) && (
          <div className="wf-issues-banner" role="region" aria-label="Validation findings">
            {combinedErrors.map((err, idx) => (
              <button
                key={`err-${idx}`}
                type="button"
                className="wf-issue-row wf-issue-error"
                onClick={() => setSelectedNode(nodeIdForIssuePath(err.path))}
              >
                <AlertCircle size={13} aria-hidden="true" />
                <code className="wf-issue-path">{err.path}</code>
                <span>{err.message}</span>
              </button>
            ))}
            {showIssuesPopover &&
              combinedWarnings.map((warn, idx) => (
                <button
                  key={`warn-${idx}`}
                  type="button"
                  className="wf-issue-row wf-issue-warn"
                  onClick={() => setSelectedNode(nodeIdForIssuePath(warn.path))}
                >
                  <AlertTriangle size={13} aria-hidden="true" />
                  <code className="wf-issue-path">{warn.path}</code>
                  <span>{warn.message}</span>
                </button>
              ))}
          </div>
        )}

      <div className={`wf-studio-body wf-studio-${viewMode}`}>
        <div className="wf-studio-main">
          {(viewMode === "graph" || viewMode === "split") && (
            <EasyDeLPipelineGraph
              config={draft.elargeConfig}
              runtime={draft.runtime}
              hardware={draft.hardware}
              tracking={draft.tracking}
              secretMounts={draft.secretMounts}
              selectedNode={selectedNode}
              onSelectNode={setSelectedNode}
              errors={combinedErrors}
              warnings={combinedWarnings}
              readOnly={readOnly}
              onQuickAddPackage={() => {
                setSelectedNode("code");
                setQuickAddNonce((prev) => ({ kind: "package", n: (prev?.n ?? 0) + 1 }));
              }}
              onQuickAddHook={() => {
                setSelectedNode("hooks");
                setQuickAddNonce((prev) => ({ kind: "hook", n: (prev?.n ?? 0) + 1 }));
              }}
              onQuickAddStage={handleQuickAddStage}
            />
          )}

          {(viewMode === "split" || viewMode === "raw") && (
            <div className="wf-raw-pane" data-testid="wf-raw-pane">
              <div className="wf-raw-pane-header">
                <div className="segmented" role="group" aria-label="Raw code format">
                  <button
                    type="button"
                    className={rawTab === "yaml" ? "segment-active" : ""}
                    onClick={() => switchRawTab("yaml")}
                  >
                    eLarge YAML
                  </button>
                  <button
                    type="button"
                    className={rawTab === "json" ? "segment-active" : ""}
                    onClick={() => switchRawTab("json")}
                  >
                    JSON
                  </button>
                  {launcherPreview && (
                    <button
                      type="button"
                      className={rawTab === "python" ? "segment-active" : ""}
                      onClick={() => setRawTab("python")}
                    >
                      run_easydel_workflow.py
                    </button>
                  )}
                </div>
                <span className="wf-raw-hint">
                  {rawTab === "python"
                    ? "Auto-generated Python launcher (read-only)"
                    : "Lossless two-way sync · preserves YAML comments & unknown keys"}
                </span>
              </div>

              {parseError && rawTab !== "python" && (
                <div className="form-error" role="alert">
                  <AlertCircle size={14} aria-hidden="true" />
                  Line {parseError.line}, col {parseError.column}: {parseError.message}
                </div>
              )}

              {rawTab === "python" ? (
                <pre className="wf-code-preview">{launcherPreview ?? ""}</pre>
              ) : (
                <textarea
                  aria-label={rawTab === "yaml" ? "eLarge YAML editor" : "eLarge JSON editor"}
                  className="wf-code-editor monospace"
                  spellCheck={false}
                  readOnly={readOnly}
                  value={rawText}
                  onChange={(e) => handleRawCodeChange(e.target.value)}
                />
              )}
            </div>
          )}
        </div>

        {viewMode !== "raw" && (
          <aside className="wf-studio-inspector" aria-label="Selected node inspector">
            {(selectedNode === "code" || selectedNode === "hooks") && (
              <EasyDeLExtensionsInspector
                key={`${selectedNode}-${quickAddNonce?.kind ?? "none"}-${quickAddNonce?.n ?? 0}`}
                focusSection={selectedNode}
                runtime={draft.runtime}
                secretMounts={draft.secretMounts}
                onChangeRuntime={(runtime) => onChangeDraft({ ...draft, runtime })}
                onSelectCustomOptimizerName={(name) => handleSetPath(["trainer", "optimizer"], name)}
                readOnly={readOnly}
                startAddPackage={selectedNode === "code" && quickAddNonce?.kind === "package"}
                startAddHook={selectedNode === "hooks" && quickAddNonce?.kind === "hook"}
              />
            )}
            {(selectedNode === "model" || selectedNode === "data") && (
              <EasyDeLModelAndDataInspector
                focusSection={selectedNode}
                config={draft.elargeConfig}
                runtime={draft.runtime}
                catalog={effectiveCatalog}
                onSetPath={handleSetPath}
                onDeletePath={handleDeletePath}
                readOnly={readOnly}
              />
            )}
            {selectedNode === "train" && (
              <EasyDeLTrainerInspector
                config={draft.elargeConfig}
                runtime={draft.runtime}
                catalog={effectiveCatalog}
                loadTrainerSchema={loadTrainerSchema}
                onSetPath={handleSetPath}
                onDeletePath={handleDeletePath}
                readOnly={readOnly}
              />
            )}
            {(selectedNode === "stage2" || selectedNode === "infra") && (
              <EasyDeLInfraAndRuntimeInspector
                focusSection={selectedNode}
                config={draft.elargeConfig}
                catalog={effectiveCatalog}
                shapes={shapes}
                hardware={draft.hardware}
                tracking={draft.tracking}
                environment={draft.environment}
                secretMounts={draft.secretMounts}
                onSetPath={handleSetPath}
                onDeletePath={handleDeletePath}
                onChangeHardware={(hardware) => onChangeDraft({ ...draft, hardware })}
                onChangeTracking={(tracking) => onChangeDraft({ ...draft, tracking })}
                onChangeEnvironment={(environment) => onChangeDraft({ ...draft, environment })}
                onChangeSecretMounts={(secretMounts) => onChangeDraft({ ...draft, secretMounts })}
                readOnly={readOnly}
              />
            )}
          </aside>
        )}
      </div>
    </div>
  );
}
