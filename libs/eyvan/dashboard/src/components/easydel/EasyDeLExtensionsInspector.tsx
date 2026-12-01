// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Code2, GitBranch, PackagePlus, Plus, Sparkles, Trash2 } from "lucide-react";
import { useState } from "react";

import type {
  EasyDeLRuntimeSpec,
  HookInputField,
  HookInputValueType,
  HookInvokeMode,
  WorkflowCallableHook,
  WorkflowHookTarget,
  WorkflowPackageSpec,
} from "../../types";

export interface EasyDeLExtensionsInspectorProps {
  focusSection: "code" | "hooks";
  runtime: EasyDeLRuntimeSpec;
  secretMounts: Record<string, string>;
  onChangeRuntime: (next: EasyDeLRuntimeSpec) => void;
  /** Optional convenience callback to set `trainer.optimizer` right from an optimizer hook! */
  onSelectCustomOptimizerName?: (optimizerName: string) => void;
  readOnly?: boolean;
  startAddPackage?: boolean;
  startAddHook?: boolean;
}

const HOOK_TARGET_OPTIONS: Array<{ value: WorkflowHookTarget; label: string; hint: string }> = [
  {
    value: "register_optimizer",
    label: "Register Optimizer",
    hint: "Registers or returns a custom Optax/eFormer optimizer",
  },
  { value: "reward_func", label: "Reward Function", hint: "Binds custom reward callable(s) into GRPO/GSPO/PPO/ORL" },
  { value: "env_factory", label: "Env Factory", hint: "Returns a custom AgentFlow / RL environment instance" },
  { value: "data_transform", label: "Data Transform", hint: "Binds a custom format_callback / dataset transform" },
  { value: "pre_init", label: "Pre-Init Hook", hint: "Runs fn(**inputs) before eLargeModel loads" },
  { value: "pre_action", label: "Pre-Action Hook", hint: "Runs fn(elm, **inputs) after model build, before actions" },
  { value: "post_action", label: "Post-Action Hook", hint: "Runs fn(elm, results, **inputs) after actions finish" },
  {
    value: "custom_step",
    label: "Custom Pipeline Step",
    hint: "Standalone Python stage executed in the workflow pipeline",
  },
];

const ENTRYPOINT_RE =
  /^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$/;
const MODULE_RE = /^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$/;

function makeId(prefix: string, existing: string[]): string {
  let n = existing.length + 1;
  while (existing.includes(`${prefix}_${n}`)) n += 1;
  return `${prefix}_${n}`;
}

function coerceFieldValue(raw: string, type: HookInputValueType): unknown {
  if (type === "bool") return raw === "true" || raw === "1";
  if (type === "int") {
    const parsed = Number.parseInt(raw, 10);
    return Number.isFinite(parsed) ? parsed : 0;
  }
  if (type === "float") {
    const parsed = Number.parseFloat(raw);
    return Number.isFinite(parsed) ? parsed : 0;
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

export function EasyDeLExtensionsInspector({
  focusSection,
  runtime,
  secretMounts,
  onChangeRuntime,
  onSelectCustomOptimizerName,
  readOnly = false,
  startAddPackage = false,
  startAddHook = false,
}: EasyDeLExtensionsInspectorProps) {
  // Quick-add package state
  const [addingPkg, setAddingPkg] = useState(startAddPackage);
  const [pkgKind, setPkgKind] = useState<"git" | "pypi">("git");
  const [pkgLabel, setPkgLabel] = useState("");
  const [pkgRepo, setPkgRepo] = useState("");
  const [pkgRef, setPkgRef] = useState("main");
  const [pkgSubdir, setPkgSubdir] = useState("");
  const [pkgExtras, setPkgExtras] = useState("");
  const [pkgSpec, setPkgSpec] = useState("");
  const [pkgNoDeps, setPkgNoDeps] = useState(true);
  const [pkgEditable, setPkgEditable] = useState(false);
  const [pkgAuthMount, setPkgAuthMount] = useState("");
  const [pkgError, setPkgError] = useState<string | null>(null);

  // Quick-add import state
  const [importDraft, setImportDraft] = useState("");
  const [importError, setImportError] = useState<string | null>(null);

  // Quick-add hook state
  const [addingHook, setAddingHook] = useState(startAddHook);
  const [hookLabel, setHookLabel] = useState("");
  const [hookTarget, setHookTarget] = useState<WorkflowHookTarget>("register_optimizer");
  const [hookEntrypoint, setHookEntrypoint] = useState("");
  const [hookInvokeMode, setHookInvokeMode] = useState<HookInvokeMode>("call");
  const [hookSourcePkgId, setHookSourcePkgId] = useState("");
  const [hookFields, setHookFields] = useState<Array<HookInputField & { rawValue: string }>>([]);
  const [hookError, setHookError] = useState<string | null>(null);

  const secretMountNames = Object.keys(secretMounts);

  const addPackage = () => {
    setPkgError(null);
    if (pkgKind === "git" && !pkgRepo.trim()) {
      setPkgError("Enter a Git repository (e.g. alice/my-muon-opt or https://github.com/alice/my-muon-opt).");
      return;
    }
    if (pkgKind === "git" && /(?:git\+)?https?:\/\/[^/\s@]+@/i.test(pkgRepo.trim())) {
      setPkgError("Do not embed tokens in Git URLs. Use an Auth Secret Mount (e.g. GH_TOKEN) instead.");
      return;
    }
    if (pkgKind === "pypi" && (!pkgSpec.trim() || pkgSpec.trim().startsWith("-"))) {
      setPkgError("Enter a valid PyPI package requirement (e.g. optax>=0.2.4).");
      return;
    }
    const id = makeId(
      "pkg",
      runtime.extra_packages.map((p) => p.id),
    );
    const derivedLabel =
      pkgLabel.trim() ||
      (pkgKind === "git"
        ? pkgRepo
            .trim()
            .split("/")
            .pop()
            ?.replace(/\.git$/, "") || id
        : pkgSpec.trim().split(/[<>=~[]/)[0] || id);
    const nextPkg: WorkflowPackageSpec = {
      id,
      kind: pkgKind,
      label: derivedLabel,
      repo: pkgKind === "git" ? pkgRepo.trim() : null,
      ref: pkgKind === "git" ? pkgRef.trim() || "main" : null,
      resolved_commit: null,
      subdirectory: pkgKind === "git" && pkgSubdir.trim() ? pkgSubdir.trim() : null,
      extras: pkgExtras
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean),
      package_spec: pkgKind === "pypi" ? pkgSpec.trim() : null,
      no_deps: pkgNoDeps,
      editable: pkgKind === "git" ? pkgEditable : false,
      auth_secret_mount: pkgKind === "git" && pkgAuthMount.trim() ? pkgAuthMount.trim() : null,
    };
    onChangeRuntime({
      ...runtime,
      extra_packages: [...runtime.extra_packages, nextPkg],
    });
    setPkgLabel("");
    setPkgRepo("");
    setPkgRef("main");
    setPkgSubdir("");
    setPkgExtras("");
    setPkgSpec("");
    setPkgAuthMount("");
    setAddingPkg(false);
  };

  const updatePackage = (id: string, patch: Partial<WorkflowPackageSpec>) => {
    const clearsResolvedCommit = "repo" in patch || "ref" in patch;
    onChangeRuntime({
      ...runtime,
      extra_packages: runtime.extra_packages.map((p) =>
        p.id === id ? { ...p, ...patch, ...(clearsResolvedCommit ? { resolved_commit: null } : {}) } : p,
      ),
    });
  };

  const removePackage = (id: string) => {
    onChangeRuntime({
      ...runtime,
      extra_packages: runtime.extra_packages.filter((p) => p.id !== id),
      python_hooks: runtime.python_hooks.map((h) =>
        h.source_package_id === id ? { ...h, source_package_id: null } : h,
      ),
    });
  };

  const addImport = () => {
    setImportError(null);
    const mod = importDraft.trim();
    if (!MODULE_RE.test(mod)) {
      setImportError("Use a dotted Python module path like `my_opt.register`.");
      return;
    }
    if (runtime.python_imports.includes(mod)) {
      setImportDraft("");
      return;
    }
    onChangeRuntime({ ...runtime, python_imports: [...runtime.python_imports, mod] });
    setImportDraft("");
  };

  const removeImport = (mod: string) => {
    onChangeRuntime({ ...runtime, python_imports: runtime.python_imports.filter((item) => item !== mod) });
  };

  const addHook = () => {
    setHookError(null);
    if (!hookLabel.trim()) {
      setHookError("Give this Python hook a clear display label (e.g. Muon Optimizer).");
      return;
    }
    if (!ENTRYPOINT_RE.test(hookEntrypoint.trim())) {
      setHookError("Entrypoint must use `module.path:function_name` format (e.g. `muon_opt.register:register_muon`).");
      return;
    }
    const inputs: Record<string, unknown> = {};
    const schema: HookInputField[] = [];
    for (const f of hookFields) {
      const fname = f.name.trim();
      if (!fname) continue;
      if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(fname)) {
        setHookError(`Input name '${fname}' must be a valid Python identifier.`);
        return;
      }
      const typedVal = coerceFieldValue(f.rawValue, f.value_type);
      inputs[fname] = typedVal;
      schema.push({
        name: fname,
        value_type: f.value_type,
        default: typedVal,
        required: f.required,
        description: f.description.trim(),
      });
    }
    const id = makeId(
      "hook",
      runtime.python_hooks.map((h) => h.id),
    );
    const newHook: WorkflowCallableHook = {
      id,
      label: hookLabel.trim(),
      target: hookTarget,
      entrypoint: hookEntrypoint.trim(),
      invoke_mode: hookInvokeMode,
      inputs,
      input_schema: schema,
      source_package_id: hookSourcePkgId || null,
      enabled: true,
    };
    onChangeRuntime({
      ...runtime,
      python_hooks: [...runtime.python_hooks, newHook],
    });
    setHookLabel("");
    setHookEntrypoint("");
    setHookFields([]);
    setHookSourcePkgId("");
    setAddingHook(false);
  };

  const updateHookInputValue = (hookId: string, field: HookInputField, rawVal: string) => {
    const coerced = coerceFieldValue(rawVal, field.value_type);
    onChangeRuntime({
      ...runtime,
      python_hooks: runtime.python_hooks.map((h) =>
        h.id === hookId ? { ...h, inputs: { ...h.inputs, [field.name]: coerced } } : h,
      ),
    });
  };

  const toggleHookEnabled = (hookId: string) => {
    onChangeRuntime({
      ...runtime,
      python_hooks: runtime.python_hooks.map((h) => (h.id === hookId ? { ...h, enabled: !h.enabled } : h)),
    });
  };

  const removeHook = (hookId: string) => {
    onChangeRuntime({
      ...runtime,
      python_hooks: runtime.python_hooks.filter((h) => h.id !== hookId),
    });
  };

  if (focusSection === "code") {
    return (
      <div className="wf-inspector-stack">
        <div className="wf-inspector-header">
          <span className="wf-inspector-icon wf-icon-code">
            <GitBranch size={15} aria-hidden="true" />
          </span>
          <div>
            <h3>Code &amp; Libraries</h3>
            <p>EasyDeL base version plus custom Git repos at any commit hash or PyPI packages.</p>
          </div>
        </div>

        <div className="wf-section-card">
          <div className="wf-section-title">EasyDeL Base Runtime</div>
          <div className="form-grid form-grid-two">
            <label className="field">
              <span>Install mode</span>
              <select
                aria-label="Install mode"
                disabled={readOnly}
                value={runtime.install_mode}
                onChange={(e) =>
                  onChangeRuntime({
                    ...runtime,
                    install_mode: e.target.value as EasyDeLRuntimeSpec["install_mode"],
                  })
                }
              >
                <option value="easydel_setup">easydel_setup.sh (cached venv)</option>
                <option value="preinstalled">Preinstalled Python env</option>
                <option value="custom_setup">Custom bash setup script</option>
              </select>
            </label>
            <label className="field">
              <span>Accelerator</span>
              <select
                aria-label="Runtime accelerator"
                disabled={readOnly}
                value={runtime.accelerator}
                onChange={(e) =>
                  onChangeRuntime({
                    ...runtime,
                    accelerator: e.target.value as EasyDeLRuntimeSpec["accelerator"],
                  })
                }
              >
                <option value="auto">Auto-detect from shape</option>
                <option value="tpu">TPU (JAX TPU + torch CPU)</option>
                <option value="cuda">NVIDIA CUDA GPU</option>
                <option value="cpu">CPU</option>
              </select>
            </label>
            {runtime.install_mode === "easydel_setup" && (
              <>
                <label className="field">
                  <span>EasyDeL repo</span>
                  <input
                    aria-label="EasyDeL repo"
                    disabled={readOnly}
                    value={runtime.repo}
                    onChange={(e) => onChangeRuntime({ ...runtime, repo: e.target.value, resolved_commit: null })}
                    placeholder="erfanzar/EasyDeL"
                  />
                </label>
                <label className="field">
                  <span>Branch / Tag / Commit hash</span>
                  <input
                    aria-label="EasyDeL ref"
                    disabled={readOnly}
                    value={runtime.ref}
                    onChange={(e) => onChangeRuntime({ ...runtime, ref: e.target.value, resolved_commit: null })}
                    placeholder="main or 40-char SHA"
                  />
                  {runtime.resolved_commit && (
                    <small className="field-hint monospace">Pinned: {runtime.resolved_commit.slice(0, 10)}</small>
                  )}
                </label>
                <label className="checkbox-field field-wide">
                  <input
                    type="checkbox"
                    disabled={readOnly}
                    checked={runtime.pin_ref}
                    onChange={(e) => onChangeRuntime({ ...runtime, pin_ref: e.target.checked })}
                  />
                  <span>
                    <strong>Pin commit SHA on save</strong>
                    <small>Resolves branch refs to exact commit hashes so reruns stay bitwise reproducible.</small>
                  </span>
                </label>
              </>
            )}
            {runtime.install_mode === "custom_setup" && (
              <label className="field field-wide">
                <span>Custom setup script</span>
                <textarea
                  rows={4}
                  disabled={readOnly}
                  value={runtime.custom_setup_script ?? ""}
                  onChange={(e) => onChangeRuntime({ ...runtime, custom_setup_script: e.target.value || null })}
                  placeholder="uv pip install ..."
                />
              </label>
            )}
          </div>
        </div>

        <div className="wf-section-card">
          <div className="wf-section-head-row">
            <div>
              <div className="wf-section-title">Custom Repos &amp; Libraries ({runtime.extra_packages.length})</div>
              <small className="field-hint">
                Installed cleanly after EasyDeL so custom optimizers, rewards, or envs never break JAX/TPU pins.
              </small>
            </div>
            {!readOnly && !addingPkg && (
              <button type="button" className="button button-secondary" onClick={() => setAddingPkg(true)}>
                <PackagePlus size={13} aria-hidden="true" />
                Add library
              </button>
            )}
          </div>

          {runtime.extra_packages.length > 0 && (
            <div className="wf-item-list">
              {runtime.extra_packages.map((pkg) => (
                <div key={pkg.id} className="wf-item-card">
                  <div className="wf-item-card-main">
                    <div className="wf-item-card-title">
                      <span className="wf-pill wf-pill-code">{pkg.kind === "git" ? "GIT" : "PyPI"}</span>
                      <strong>{pkg.label || pkg.id}</strong>
                      {pkg.no_deps && <span className="wf-pill">--no-deps</span>}
                      {pkg.editable && <span className="wf-pill">-e</span>}
                    </div>
                    <div className="wf-item-card-sub monospace">
                      {pkg.kind === "git"
                        ? `${pkg.repo} @ ${pkg.resolved_commit ? pkg.resolved_commit.slice(0, 10) : pkg.ref || "main"}${pkg.subdirectory ? ` (${pkg.subdirectory})` : ""}`
                        : pkg.package_spec}
                    </div>
                    {!readOnly && pkg.kind === "git" && (
                      <div className="wf-hook-inputs-grid">
                        <label className="wf-hook-input-row">
                          <span>
                            <code>repo</code>
                          </span>
                          <input
                            aria-label={`Package ${pkg.label || pkg.id} repo`}
                            value={pkg.repo ?? ""}
                            onChange={(e) => updatePackage(pkg.id, { repo: e.target.value })}
                            placeholder="owner/repo"
                          />
                        </label>
                        <label className="wf-hook-input-row">
                          <span>
                            <code>ref</code>
                          </span>
                          <input
                            aria-label={`Package ${pkg.label || pkg.id} ref`}
                            value={pkg.ref ?? ""}
                            onChange={(e) => updatePackage(pkg.id, { ref: e.target.value })}
                            placeholder="main or 40-char SHA"
                          />
                        </label>
                      </div>
                    )}
                    {pkg.auth_secret_mount && (
                      <div className="wf-item-card-meta">Private auth via secret mount: {pkg.auth_secret_mount}</div>
                    )}
                  </div>
                  {!readOnly && (
                    <button
                      type="button"
                      className="icon-button icon-button-small"
                      aria-label={`Remove package ${pkg.label || pkg.id}`}
                      onClick={() => removePackage(pkg.id)}
                    >
                      <Trash2 size={13} />
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}

          {!readOnly && addingPkg && (
            <div className="wf-inline-composer" data-testid="add-package-form">
              <div className="segmented" role="group" aria-label="Package source kind">
                <button
                  type="button"
                  className={pkgKind === "git" ? "segment-active" : ""}
                  onClick={() => setPkgKind("git")}
                >
                  Git Repo @ Hash
                </button>
                <button
                  type="button"
                  className={pkgKind === "pypi" ? "segment-active" : ""}
                  onClick={() => setPkgKind("pypi")}
                >
                  PyPI Package
                </button>
              </div>

              {pkgError && (
                <div className="form-error" role="alert">
                  {pkgError}
                </div>
              )}

              <div className="form-grid form-grid-two">
                {pkgKind === "git" ? (
                  <>
                    <label className="field field-wide">
                      <span>Git repository URL or owner/repo</span>
                      <input
                        aria-label="Package Git repo"
                        value={pkgRepo}
                        onChange={(e) => setPkgRepo(e.target.value)}
                        placeholder="alice/muon-opt or https://github.com/alice/muon-opt"
                      />
                    </label>
                    <label className="field">
                      <span>Commit hash / branch / tag</span>
                      <input
                        aria-label="Package Git ref"
                        value={pkgRef}
                        onChange={(e) => setPkgRef(e.target.value)}
                        placeholder="9f2a1b4c... or main"
                      />
                    </label>
                    <label className="field">
                      <span>Display label</span>
                      <input
                        aria-label="Package label"
                        value={pkgLabel}
                        onChange={(e) => setPkgLabel(e.target.value)}
                        placeholder="my-muon-opt"
                      />
                    </label>
                    <label className="field">
                      <span>Subdirectory (optional)</span>
                      <input
                        aria-label="Package subdirectory"
                        value={pkgSubdir}
                        onChange={(e) => setPkgSubdir(e.target.value)}
                        placeholder="packages/muon"
                      />
                    </label>
                    <label className="field">
                      <span>Private repo auth secret (optional)</span>
                      <input
                        aria-label="Auth secret mount"
                        list="wf-secret-mount-options"
                        value={pkgAuthMount}
                        onChange={(e) => setPkgAuthMount(e.target.value)}
                        placeholder="GH_TOKEN"
                      />
                      <datalist id="wf-secret-mount-options">
                        {secretMountNames.map((name) => (
                          <option key={name} value={name} />
                        ))}
                      </datalist>
                    </label>
                  </>
                ) : (
                  <>
                    <label className="field field-wide">
                      <span>PyPI package spec</span>
                      <input
                        aria-label="PyPI package spec"
                        value={pkgSpec}
                        onChange={(e) => setPkgSpec(e.target.value)}
                        placeholder="optax>=0.2.4"
                      />
                    </label>
                    <label className="field field-wide">
                      <span>Display label</span>
                      <input
                        aria-label="Package label"
                        value={pkgLabel}
                        onChange={(e) => setPkgLabel(e.target.value)}
                        placeholder="optax"
                      />
                    </label>
                  </>
                )}
                <label className="field field-wide">
                  <span>Optional extras (comma-separated)</span>
                  <input
                    aria-label="Package extras"
                    value={pkgExtras}
                    onChange={(e) => setPkgExtras(e.target.value)}
                    placeholder="tpu, dev"
                  />
                </label>
                <label className="checkbox-field">
                  <input type="checkbox" checked={pkgNoDeps} onChange={(e) => setPkgNoDeps(e.target.checked)} />
                  <span>
                    <strong>Install with --no-deps</strong>
                    <small>Recommended so JAX/libtpu versions stay intact.</small>
                  </span>
                </label>
                {pkgKind === "git" && (
                  <label className="checkbox-field">
                    <input type="checkbox" checked={pkgEditable} onChange={(e) => setPkgEditable(e.target.checked)} />
                    <span>
                      <strong>Editable (-e)</strong>
                      <small>Clone into workdir before installing.</small>
                    </span>
                  </label>
                )}
              </div>

              <div className="wf-inline-actions">
                <button type="button" className="button button-secondary" onClick={() => setAddingPkg(false)}>
                  Cancel
                </button>
                <button type="button" className="button button-primary" onClick={addPackage}>
                  Add to workflow
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    );
  }

  // focusSection === "hooks"
  return (
    <div className="wf-inspector-stack">
      <div className="wf-inspector-header">
        <span className="wf-inspector-icon wf-icon-hook">
          <Code2 size={15} aria-hidden="true" />
        </span>
        <div>
          <h3>Python Imports &amp; Callable Hooks</h3>
          <p>Import custom modules to register optimizers/models, or call Python functions with typed GUI inputs.</p>
        </div>
      </div>

      <div className="wf-section-card">
        <div className="wf-section-title">Side-Effect Python Imports ({runtime.python_imports.length})</div>
        <small className="field-hint">
          Imported before EasyDeL runs — ideal for <code>@register_optimizer</code>, <code>@register_module</code>, or
          custom parsers.
        </small>
        {runtime.python_imports.length > 0 && (
          <div className="wf-chip-row">
            {runtime.python_imports.map((mod) => (
              <span key={mod} className="wf-pill wf-pill-hook monospace">
                import {mod}
                {!readOnly && (
                  <button
                    type="button"
                    className="wf-chip-x"
                    aria-label={`Remove import ${mod}`}
                    onClick={() => removeImport(mod)}
                  >
                    ×
                  </button>
                )}
              </span>
            ))}
          </div>
        )}
        {!readOnly && (
          <div className="wf-inline-add-row">
            <input
              aria-label="Python import module"
              value={importDraft}
              onChange={(e) => setImportDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  addImport();
                }
              }}
              placeholder="my_muon_opt.register"
            />
            <button type="button" className="button button-secondary" onClick={addImport}>
              <Plus size={13} aria-hidden="true" />
              Add import
            </button>
          </div>
        )}
        {importError && (
          <div className="form-error" role="alert">
            {importError}
          </div>
        )}
      </div>

      <div className="wf-section-card">
        <div className="wf-section-head-row">
          <div>
            <div className="wf-section-title">Python Function Hooks ({runtime.python_hooks.length})</div>
            <small className="field-hint">
              Typed inputs travel with the workflow so anyone forking or rerunning gets clean GUI fields.
            </small>
          </div>
          {!readOnly && !addingHook && (
            <button type="button" className="button button-secondary" onClick={() => setAddingHook(true)}>
              <Sparkles size={13} aria-hidden="true" />
              Add function hook
            </button>
          )}
        </div>

        {runtime.python_hooks.length > 0 && (
          <div className="wf-item-list">
            {runtime.python_hooks.map((hook) => (
              <div key={hook.id} className={`wf-item-card${hook.enabled ? "" : " wf-item-disabled"}`}>
                <div className="wf-item-card-main">
                  <div className="wf-item-card-title">
                    <span className="wf-pill wf-pill-hook">{hook.target}</span>
                    <strong>{hook.label}</strong>
                    <span className="wf-pill">{hook.invoke_mode}</span>
                    {!hook.enabled && <span className="wf-pill">disabled</span>}
                  </div>
                  <div className="wf-item-card-sub monospace">{hook.entrypoint}</div>
                  {hook.source_package_id && (
                    <div className="wf-item-card-meta">
                      From library:{" "}
                      {runtime.extra_packages.find((p) => p.id === hook.source_package_id)?.label ??
                        hook.source_package_id}
                    </div>
                  )}
                  {hook.input_schema.length > 0 && (
                    <div className="wf-hook-inputs-grid">
                      {hook.input_schema.map((field) => {
                        const val = hook.inputs[field.name] ?? field.default ?? "";
                        return (
                          <label key={field.name} className="wf-hook-input-row">
                            <span>
                              <code>{field.name}</code>
                              <small>{field.value_type}</small>
                            </span>
                            {field.value_type === "bool" ? (
                              <input
                                type="checkbox"
                                disabled={readOnly}
                                checked={Boolean(val)}
                                onChange={(e) => updateHookInputValue(hook.id, field, String(e.target.checked))}
                              />
                            ) : (
                              <input
                                type={field.value_type === "int" || field.value_type === "float" ? "number" : "text"}
                                step={field.value_type === "float" ? "any" : undefined}
                                disabled={readOnly}
                                value={
                                  field.value_type === "json" && typeof val !== "string"
                                    ? JSON.stringify(val)
                                    : String(val ?? "")
                                }
                                onChange={(e) => updateHookInputValue(hook.id, field, e.target.value)}
                              />
                            )}
                          </label>
                        );
                      })}
                    </div>
                  )}
                  {hook.target === "register_optimizer" && onSelectCustomOptimizerName && !readOnly && (
                    <button
                      type="button"
                      className="text-button wf-use-opt-btn"
                      onClick={() => onSelectCustomOptimizerName(hook.label.toLowerCase().replace(/[^a-z0-9_]+/g, "_"))}
                    >
                      Use as trainer optimizer →
                    </button>
                  )}
                </div>
                {!readOnly && (
                  <div className="wf-item-card-actions">
                    <button
                      type="button"
                      className="button button-secondary wf-mini-btn"
                      onClick={() => toggleHookEnabled(hook.id)}
                    >
                      {hook.enabled ? "Disable" : "Enable"}
                    </button>
                    <button
                      type="button"
                      className="icon-button icon-button-small"
                      aria-label={`Remove hook ${hook.label}`}
                      onClick={() => removeHook(hook.id)}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}

        {!readOnly && addingHook && (
          <div className="wf-inline-composer" data-testid="add-hook-form">
            {hookError && (
              <div className="form-error" role="alert">
                {hookError}
              </div>
            )}
            <div className="form-grid form-grid-two">
              <label className="field">
                <span>Display label</span>
                <input
                  aria-label="Hook label"
                  value={hookLabel}
                  onChange={(e) => setHookLabel(e.target.value)}
                  placeholder="Muon Optimizer"
                />
              </label>
              <label className="field">
                <span>Workflow slot</span>
                <select
                  aria-label="Hook slot"
                  value={hookTarget}
                  onChange={(e) => setHookTarget(e.target.value as WorkflowHookTarget)}
                >
                  {HOOK_TARGET_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field field-wide">
                <span>Python entrypoint (module.path:function_name)</span>
                <input
                  aria-label="Hook entrypoint"
                  value={hookEntrypoint}
                  onChange={(e) => setHookEntrypoint(e.target.value)}
                  placeholder="my_muon_opt.register:register_muon"
                />
                <small className="field-hint">
                  {HOOK_TARGET_OPTIONS.find((opt) => opt.value === hookTarget)?.hint}
                </small>
              </label>
              <label className="field">
                <span>Invoke mode</span>
                <select
                  aria-label="Hook invoke mode"
                  value={hookInvokeMode}
                  onChange={(e) => setHookInvokeMode(e.target.value as HookInvokeMode)}
                >
                  <option value="call">Call fn(**inputs)</option>
                  <option value="factory">Factory (returns callable / object)</option>
                  <option value="pass_ref">Pass reference (partial)</option>
                </select>
              </label>
              <label className="field">
                <span>Source library (optional)</span>
                <select
                  aria-label="Hook source package"
                  value={hookSourcePkgId}
                  onChange={(e) => setHookSourcePkgId(e.target.value)}
                >
                  <option value="">Workspace / base environment</option>
                  {runtime.extra_packages.map((pkg) => (
                    <option key={pkg.id} value={pkg.id}>
                      {pkg.label || pkg.id}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className="wf-schema-builder">
              <div className="wf-section-head-row">
                <span className="wf-section-title">Function Inputs (Typed GUI Schema)</span>
                <button
                  type="button"
                  className="button button-secondary wf-mini-btn"
                  onClick={() =>
                    setHookFields((prev) => [
                      ...prev,
                      { name: "", value_type: "float", default: null, required: false, description: "", rawValue: "" },
                    ])
                  }
                >
                  <Plus size={12} aria-hidden="true" />
                  Add input
                </button>
              </div>
              {hookFields.map((field, idx) => (
                <div key={idx} className="wf-schema-row">
                  <input
                    aria-label={`Input ${idx + 1} name`}
                    placeholder="ns_steps"
                    value={field.name}
                    onChange={(e) =>
                      setHookFields((prev) => prev.map((f, i) => (i === idx ? { ...f, name: e.target.value } : f)))
                    }
                  />
                  <select
                    aria-label={`Input ${idx + 1} type`}
                    value={field.value_type}
                    onChange={(e) =>
                      setHookFields((prev) =>
                        prev.map((f, i) =>
                          i === idx ? { ...f, value_type: e.target.value as HookInputValueType } : f,
                        ),
                      )
                    }
                  >
                    <option value="str">str</option>
                    <option value="int">int</option>
                    <option value="float">float</option>
                    <option value="bool">bool</option>
                    <option value="json">json</option>
                  </select>
                  <input
                    aria-label={`Input ${idx + 1} value`}
                    placeholder={field.value_type === "bool" ? "true" : "5"}
                    value={field.rawValue}
                    onChange={(e) =>
                      setHookFields((prev) => prev.map((f, i) => (i === idx ? { ...f, rawValue: e.target.value } : f)))
                    }
                  />
                  <input
                    aria-label={`Input ${idx + 1} description`}
                    placeholder="Help text (optional)"
                    value={field.description}
                    onChange={(e) =>
                      setHookFields((prev) =>
                        prev.map((f, i) => (i === idx ? { ...f, description: e.target.value } : f)),
                      )
                    }
                  />
                  <button
                    type="button"
                    className="icon-button icon-button-small"
                    aria-label={`Remove input ${idx + 1}`}
                    onClick={() => setHookFields((prev) => prev.filter((_, i) => i !== idx))}
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
              ))}
            </div>

            <div className="wf-inline-actions">
              <button type="button" className="button button-secondary" onClick={() => setAddingHook(false)}>
                Cancel
              </button>
              <button type="button" className="button button-primary" onClick={addHook}>
                Add Python hook
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
