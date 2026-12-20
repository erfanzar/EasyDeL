// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertCircle, AlertTriangle, CheckCircle2, Code2, Columns2, GitFork, LoaderCircle } from "lucide-react";
import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";

import type * as T from "../../types";
import * as U from "../ui";
import { EasyDeLExtensionsInspector } from "./EasyDeLExtensionsInspector";
import { EasyDeLInfraAndRuntimeInspector } from "./EasyDeLInfraAndRuntimeInspector";
import { EasyDeLModelAndDataInspector } from "./EasyDeLModelAndDataInspector";
import { EasyDeLPipelineGraph, nodeIdForIssuePath, type WorkflowNodeId } from "./EasyDeLPipelineGraph";
import { EasyDeLTrainerInspector } from "./EasyDeLTrainerInspector";
import { Alert, pairs, type Path, plural } from "./inspectorFields";
import { quantizationControls } from "./quantization";
import * as Y from "./yamlSync";

export type StudioViewMode = "graph" | "split" | "raw";
export type RawCodeTab = "yaml" | "json" | "python";

export interface EasyDeLWorkflowDraft {
  mode: T.EasyDeLWorkflowMode;
  elargeConfig: Record<string, unknown>;
  elargeYaml: string;
  runtime: T.EasyDeLRuntimeSpec;
  hardware: T.WorkflowHardwareTemplate;
  tracking: T.WorkflowTrackingTemplate;
  environment: Record<string, string>;
  secretMounts: Record<string, string>;
  labels: Record<string, string>;
}

export interface EasyDeLWorkflowEditorProps {
  draft: EasyDeLWorkflowDraft;
  onChangeDraft: (next: EasyDeLWorkflowDraft) => void;
  catalog?: T.EasyDeLCatalogResponse | null;
  shapes?: T.AvailableShape[];
  loadTrainerSchema?: (trainerId: string, signal?: AbortSignal) => Promise<T.EasyDeLTrainerSchemaResponse>;
  validateWorkflow?: (input: T.EasyDeLValidateRequest, signal?: AbortSignal) => Promise<T.EasyDeLValidateResponse>;
  previewLauncherPython?: string | null;
  readOnly?: boolean;
  onValidationChange?: (state: { valid: boolean; errorCount: number; warningCount: number }) => void;
  /** Extra header controls (for example the studio's preview and load actions). */
  actions?: ReactNode;
}

const MODES = pairs(
  "sft=SFT|preference=Preference|online_rl=Online RL|agent_flow=AgentFlow|distillation=Distillation|reward=Reward|eval=Eval|serve=eSurge Serve|custom=Custom",
) as Array<[T.EasyDeLWorkflowMode, string]>;
const VIEWS = [
  ["graph", "Graph", undefined, GitFork],
  ["split", "Split", undefined, Columns2],
  ["raw", "YAML", "Raw YAML and generated Python", Code2],
] as const;
const STAGE_TEMPLATES = {
  eval: { eval: { tasks: ["gsm8k"], num_fewshot: 5, output_path: "eval_results.json" } },
  serve: { serve: { host: "0.0.0.0", port: 11556, enable_function_calling: true } },
};
const CKPT_REQS = pairs(
  "checkpoint_hook=a checkpoint hook command|checkpoint_output_uri=a durable checkpoint output URI",
) as Array<["checkpoint_hook" | "checkpoint_output_uri", string]>;

function buildLocalLauncherPreview(rt: T.EasyDeLRuntimeSpec): string | null {
  const hooks = rt.python_hooks.filter((h) => h.enabled);
  if (!rt.python_imports.length && !hooks.length) return null;
  const impLines = rt.python_imports.length
    ? [
        "# 1. Side-effect imports (auto-register custom optimizers / models / parsers)",
        ...rt.python_imports.map((m) => `importlib.import_module(${JSON.stringify(m)})`),
        "",
      ]
    : [];
  const fmtHook = (h: T.WorkflowCallableHook) => {
    const [m, a] = h.entrypoint.split(":", 2);
    return `# [${h.target}] ${h.label} (${h.invoke_mode}) -> ${m}:${a} with inputs=${JSON.stringify(h.inputs)}`;
  };
  const hookLines = hooks.length ? ["# 2. GUI-wired Python hooks", ...hooks.map(fmtHook), ""] : [];
  return [
    "# Preview of generated run_easydel_workflow.py (exact launcher rendered by Eyvan on launch)",
    "import functools, importlib",
    "from easydel.infra.elarge import eLargeModel",
    "",
    ...impLines,
    ...hookLines,
    `elm = eLargeModel.from_yaml(${JSON.stringify(rt.config_filename || "easydel-workflow.yaml")})`,
    "elm.run()",
  ].join("\n");
}

function collectErrors(
  parseErr: Y.YamlParseError | null,
  secrets: Y.ClientSecretFinding[],
  hw: T.WorkflowHardwareTemplate,
  serverErrs?: T.EasyDeLValidationIssue[],
) {
  const list: T.EasyDeLValidationIssue[] = [...secrets];
  if (parseErr) {
    const message = `YAML syntax error (line ${parseErr.line}): ${parseErr.message}`;
    list.unshift({ code: "yaml_syntax", path: `line ${parseErr.line}`, message });
  }
  const seen = new Set(list.map((i) => `${i.code}:${i.path}`));
  const add = (i: T.EasyDeLValidationIssue) => {
    const k = `${i.code}:${i.path}`;
    if (seen.has(k)) return;
    seen.add(k);
    list.push(i);
  };
  for (const [k, desc] of hw.checkpointable ? CKPT_REQS : []) {
    if (!hw[k]?.trim())
      add({ code: `${k}_required`, path: `hardware.${k}`, message: `Spot checkpointing requires ${desc}.` });
  }
  for (const e of serverErrs ?? []) add(e);
  return list;
}

function computeHealth(
  sizing: T.EasyDeLValidateResponse["sizing"] | undefined,
  hardware: T.WorkflowHardwareTemplate,
  errN: number,
  warnN: number,
) {
  const hw = sizing?.selected_hardware;
  const chips = hw?.chips ?? sizing?.total_chips ?? Y.inferShapeChips(hardware.shape, hardware.pods);
  const est = sizing?.estimate?.total_gib ?? sizing?.estimated_hbm_gib;
  const avail = hw?.total_hbm_gib ?? sizing?.available_hbm_gib;
  const fits = hw ? hw.fits : typeof sizing?.fits === "boolean" ? sizing.fits : undefined;
  const hbm =
    typeof est !== "number"
      ? ""
      : `, est. ${Math.round(est)}${typeof avail === "number" ? ` / ${Math.round(avail)}` : ""} GiB HBM${typeof avail === "number" && fits === false ? " (exceeds HBM)" : ""}`;
  const [cls, Icon] = errN
    ? ["wf-health-pill-error", AlertCircle]
    : warnN || fits === false
      ? ["wf-health-pill-warn", AlertTriangle]
      : ["wf-health-pill-ok", CheckCircle2];
  const tail = `${chips ? `, ${chips} chips` : ""}${hbm}`;
  const text = errN ? plural(errN, "error") : warnN ? `${plural(warnN, "warning")}${tail}` : `Ready${tail}`;
  return { cls, Icon, text };
}

export function EasyDeLWorkflowEditor(props: EasyDeLWorkflowEditorProps) {
  const { draft, onChangeDraft, validateWorkflow, onValidationChange, readOnly = false } = props;
  const { mode, elargeConfig: cfg, elargeYaml: yaml, runtime: rt, hardware: hw, environment: env } = draft;
  const catalog = props.catalog ?? Y.BUILTIN_EASYDEL_CATALOG;
  const [viewMode, setViewMode] = useState<StudioViewMode>("graph");
  const [rawTab, setRawTab] = useState<RawCodeTab>("yaml");
  const [selectedNode, setSelectedNode] = useState<WorkflowNodeId>("code");
  const [quickAdd, setQuickAdd] = useState<{ kind: "package" | "hook"; n: number } | null>(null);
  const [rawText, setRawText] = useState(yaml);
  const [parseErr, setParseErr] = useState<Y.YamlParseError | null>(null);
  const [serverVal, setServerVal] = useState<T.EasyDeLValidateResponse | null>(null);
  const [validating, setValidating] = useState(false);
  const [showIssues, setShowIssues] = useState(false);
  const [jsonInvalid, setJsonInvalid] = useState(false);

  const lastYamlRef = useRef(yaml);
  useEffect(() => {
    if (yaml === lastYamlRef.current) return;
    lastYamlRef.current = yaml;
    setRawText(yaml);
    setParseErr(null);
  }, [yaml]);

  const secrets = useMemo(() => Y.scanClientSecrets(cfg, env, rt), [cfg, env, rt]);
  useEffect(() => {
    if (!validateWorkflow || parseErr) return;
    const ctrl = new AbortController();
    const timer = globalThis.setTimeout(() => {
      setValidating(true);
      const req = { elarge_yaml: yaml, runtime: rt, hardware: hw, environment: env, secret_mounts: draft.secretMounts };
      validateWorkflow(req, ctrl.signal)
        .then((r) => !ctrl.signal.aborted && setServerVal(r))
        .catch(() => {})
        .finally(() => !ctrl.signal.aborted && setValidating(false));
    }, 400);
    return () => {
      globalThis.clearTimeout(timer);
      ctrl.abort();
    };
  }, [draft.secretMounts, env, hw, parseErr, rt, validateWorkflow, yaml]);

  const errs = useMemo(() => {
    const { issues } = quantizationControls(cfg, catalog);
    return collectErrors(parseErr, secrets, hw, [...issues, ...(serverVal?.errors ?? [])]);
  }, [cfg, catalog, hw, parseErr, secrets, serverVal?.errors]);
  const warns = useMemo(() => serverVal?.warnings ?? [], [serverVal?.warnings]);
  useEffect(() => {
    const errorCount = errs.length + (jsonInvalid ? 1 : 0);
    onValidationChange?.({ valid: !errorCount, errorCount, warningCount: warns.length });
  }, [errs.length, jsonInvalid, onValidationChange, warns.length]);

  const patch = (u: Partial<EasyDeLWorkflowDraft>) => onChangeDraft({ ...draft, ...u });
  const commit = (elargeConfig: Record<string, unknown>, elargeYaml: string, extra?: Partial<EasyDeLWorkflowDraft>) => {
    lastYamlRef.current = elargeYaml;
    setRawText(rawTab === "json" ? `${JSON.stringify(elargeConfig, null, 2)}\n` : elargeYaml);
    setParseErr(null);
    patch({ ...extra, elargeConfig, elargeYaml });
  };
  const setPath = (p: Path, v: unknown) => {
    // Commit linked quantization keys together, but patch only changed YAML
    // leaves so unrelated settings (including legacy text and comments) survive.
    if (p.at(-1) === "quantization") {
      const before = U.asMap(Y.getAtPath(cfg, p));
      const after = U.asMap(v);
      let text = yaml;
      for (const key of new Set([...Object.keys(before), ...Object.keys(after)])) {
        if (before[key] === after[key]) continue;
        const path = [...p, key];
        if (!(key in after)) text = Y.deleteYamlPath(text, path);
        else if (before[key] && (key === "model" || key === "kv_cache"))
          text = Y.setYamlPath(text, [...path, "dtype"], U.asMap(after[key]).dtype);
        else text = Y.setYamlPath(text, path, after[key]);
      }
      return commit(Y.setAtPath(cfg, p, v), text);
    }
    commit(Y.setAtPath(cfg, p, v), Y.setYamlPath(yaml, p, v));
  };
  const delPath = (p: Path) => commit(Y.deleteAtPath(cfg, p), Y.deleteYamlPath(yaml, p));
  const applyMode = (nextMode: T.EasyDeLWorkflowMode) => {
    if (readOnly) return;
    const tpl = Y.templateForMode(nextMode, catalog);
    commit(tpl, `${Y.serializeYaml(tpl)}\n`, { mode: nextMode });
  };
  const onRawChange = (nextText: string) => {
    setRawText(nextText);
    // Debounce server validation, not the source of truth for split-view edits.
    const parsed = Y.parseYamlDocument(nextText);
    if (parsed.error || !parsed.value)
      return setParseErr(parsed.error ?? { message: "Invalid YAML/JSON mapping", line: 1, column: 1 });
    setParseErr(null);
    const canonical = rawTab === "json" ? `${Y.serializeYaml(parsed.value)}\n` : nextText;
    lastYamlRef.current = canonical;
    patch({ elargeConfig: parsed.value, elargeYaml: canonical });
  };
  const switchTab = (tab: RawCodeTab) => {
    setRawTab(tab);
    if (tab !== "python") setRawText(tab === "json" ? `${JSON.stringify(cfg, null, 2)}\n` : yaml);
  };
  const inspector = useRef<HTMLElement>(null);
  const selectNode = (node: WorkflowNodeId) => {
    setSelectedNode(node);
    globalThis.requestAnimationFrame?.(() => {
      const panel = inspector.current;
      if (!panel) return;
      panel.scrollTop = 0;
      if (globalThis.matchMedia?.("(max-width: 1120px)").matches) {
        panel.focus({ preventScroll: true });
        panel.scrollIntoView?.({ block: "start" });
      }
    });
  };
  const openQuick = (node: WorkflowNodeId, kind: "package" | "hook") => {
    selectNode(node);
    setQuickAdd((p) => ({ kind, n: (p?.n ?? 0) + 1 }));
  };
  const onAddStage = (kind: "eval" | "serve" | "custom_step") => {
    if (kind === "custom_step") return openQuick("hooks", "hook");
    setPath(["actions"], [...(Array.isArray(cfg.actions) ? cfg.actions : ["validate"]), STAGE_TEMPLATES[kind]]);
    selectNode("stage2");
  };

  const launcher = props.previewLauncherPython ?? buildLocalLauncherPreview(rt);
  const health = computeHealth(serverVal?.sizing, hw, errs.length, warns.length);
  const shared = { config: cfg, catalog, onSetPath: setPath, onDeletePath: delPath, readOnly: readOnly || !!parseErr };
  const infra = { hardware: hw, tracking: draft.tracking, secretMounts: draft.secretMounts };
  const rawTabs: Array<[RawCodeTab, string]> = [
    ["yaml", "eLarge YAML"],
    ["json", "JSON"],
    ...(launcher ? ([["python", "run_easydel_workflow.py"]] as Array<[RawCodeTab, string]>) : []),
  ];
  const healthContent = (
    <>
      {U.ico(validating ? LoaderCircle : health.Icon, 12, validating ? "spin" : undefined)}
      {health.text}
    </>
  );
  const issueRows = [
    ...errs.map((i) => ["error", i] as const),
    ...(showIssues ? warns.map((i) => ["warn", i] as const) : []),
  ];

  return (
    <div className="wf-studio" data-testid="easydel-workflow-editor">
      <div className="wf-studio-topbar">
        {!readOnly &&
          U.sel("Template", mode, (value) => applyMode(value as T.EasyDeLWorkflowMode), MODES, {
            aria: "Workflow preset",
            cls: "wf-template-select",
          })}
        <div className="wf-studio-controls">
          {U.segmented("Editor view mode", viewMode, setViewMode, VIEWS)}
          {warns.length > 0 ? (
            <button
              type="button"
              data-testid="wf-health-pill"
              className={`wf-health-pill ${health.cls}`}
              aria-expanded={showIssues}
              onClick={() => setShowIssues((v) => !v)}
            >
              {healthContent}
            </button>
          ) : (
            <span role="status" data-testid="wf-health-pill" className={`wf-health-pill ${health.cls}`}>
              {healthContent}
            </span>
          )}
          {props.actions}
        </div>
      </div>

      {(showIssues || errs.length > 0) && (errs.length > 0 || warns.length > 0) && (
        <div className="wf-issues-banner" role="region" aria-label="Validation findings">
          {issueRows.map(([kind, i], idx) =>
            U.rb(
              <>
                <code className="wf-issue-path">{i.path}</code>
                <span>{i.message}</span>
              </>,
              () => {
                if (viewMode === "raw") setViewMode("graph");
                selectNode(nodeIdForIssuePath(i.path));
              },
              `wf-issue-row wf-issue-${kind}`,
              { key: `${kind}-${idx}`, icon: kind === "error" ? AlertCircle : AlertTriangle, size: 13 },
            ),
          )}
        </div>
      )}

      <div className={`wf-studio-body wf-studio-${viewMode}`}>
        <div className="wf-studio-main">
          {viewMode !== "raw" && (
            <EasyDeLPipelineGraph
              config={cfg}
              runtime={rt}
              {...infra}
              selectedNode={selectedNode}
              onSelectNode={selectNode}
              errors={errs}
              warnings={warns}
              readOnly={readOnly}
              onQuickAddStage={onAddStage}
              onQuickAddPackage={() => openQuick("code", "package")}
              onQuickAddHook={() => openQuick("hooks", "hook")}
            />
          )}
          {viewMode !== "graph" && (
            <div className="wf-raw-pane" data-testid="wf-raw-pane">
              <div className="wf-raw-pane-header">
                {U.segmented("Raw code format", rawTab, switchTab, rawTabs, { pressed: false })}
                <span className="wf-raw-hint">
                  {rawTab === "python"
                    ? "Auto-generated Python launcher (read-only)"
                    : "Lossless two-way sync · preserves YAML comments & unknown keys"}
                </span>
              </div>
              {parseErr && rawTab !== "python" && (
                <Alert icon={AlertCircle}>
                  Line {parseErr.line}, col {parseErr.column}: {parseErr.message}
                </Alert>
              )}
              {rawTab === "python" ? (
                <pre className="wf-code-preview">{launcher ?? ""}</pre>
              ) : (
                <textarea
                  aria-label={rawTab === "yaml" ? "eLarge YAML editor" : "eLarge JSON editor"}
                  className="wf-code-editor monospace"
                  spellCheck={false}
                  readOnly={readOnly}
                  value={rawText}
                  onChange={(e) => onRawChange(e.target.value)}
                />
              )}
            </div>
          )}
        </div>

        {viewMode !== "raw" && (
          <aside ref={inspector} tabIndex={-1} className="wf-studio-inspector" aria-label="Selected node inspector">
            {(selectedNode === "code" || selectedNode === "hooks") && (
              <EasyDeLExtensionsInspector
                key={`${selectedNode}-${quickAdd?.kind ?? "none"}-${quickAdd?.n ?? 0}`}
                focusSection={selectedNode}
                runtime={rt}
                secretMounts={draft.secretMounts}
                onChangeRuntime={(runtime) => patch({ runtime })}
                onSelectCustomOptimizerName={(name) => setPath(["trainer", "optimizer"], name)}
                readOnly={readOnly}
                startAddPackage={selectedNode === "code" && quickAdd?.kind === "package"}
                startAddHook={selectedNode === "hooks" && quickAdd?.kind === "hook"}
                onJsonInvalidChange={setJsonInvalid}
              />
            )}
            {(selectedNode === "model" || selectedNode === "data") && (
              <EasyDeLModelAndDataInspector focusSection={selectedNode} runtime={rt} {...shared} />
            )}
            {selectedNode === "train" && (
              <EasyDeLTrainerInspector runtime={rt} loadTrainerSchema={props.loadTrainerSchema} {...shared} />
            )}
            {(selectedNode === "stage2" || selectedNode === "infra") && (
              <EasyDeLInfraAndRuntimeInspector
                focusSection={selectedNode}
                shapes={props.shapes ?? []}
                environment={env}
                {...infra}
                {...shared}
                onChangeHardware={(hardware) => patch({ hardware })}
                onChangeTracking={(tracking) => patch({ tracking })}
                onChangeEnvironment={(environment) => patch({ environment })}
                onChangeSecretMounts={(secretMounts) => patch({ secretMounts })}
              />
            )}
          </aside>
        )}
      </div>
    </div>
  );
}
