// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { type LucideIcon, PackagePlus, Plus, Sparkles } from "lucide-react";
import { type ChangeEvent, type ReactNode, useEffect, useState } from "react";

import type * as T from "../../types";
import * as U from "../ui";
import { formatHookJson, JsonTextarea, parseHookJson } from "./hookJson";
import * as F from "./inspectorFields";

export interface EasyDeLExtensionsInspectorProps {
  focusSection: "code" | "hooks";
  runtime: T.EasyDeLRuntimeSpec;
  secretMounts: Record<string, string>;
  onChangeRuntime: (next: T.EasyDeLRuntimeSpec) => void;
  /** Optional convenience callback to set `trainer.optimizer` right from an optimizer hook! */
  onSelectCustomOptimizerName?: (optimizerName: string) => void;
  readOnly?: boolean;
  startAddPackage?: boolean;
  startAddHook?: boolean;
  /** Reports whether any `json` hook input currently holds text that does not parse. */
  onJsonInvalidChange?: (invalid: boolean) => void;
}

const HOOK_TARGETS = F.rows(`register_optimizer|Register optimizer|Registers or returns a custom Optax/eFormer optimizer
reward_func|Reward function|Binds custom reward callable(s) into GRPO/GSPO/PPO/ORL
env_factory|Environment factory|Returns a custom AgentFlow / RL environment instance
data_transform|Data transform|Binds a custom format_callback / dataset transform
pre_init|Before init|Runs fn(**inputs) before eLargeModel loads
pre_action|Before actions|Runs fn(elm, **inputs) after model build, before actions
post_action|After actions|Runs fn(elm, results, **inputs) after actions finish
custom_step|Custom pipeline step|Standalone Python stage executed in the workflow pipeline`) as Array<
  [T.WorkflowHookTarget, string, string]
>;
const HOOK_VAL_TYPES: T.HookInputValueType[] = ["str", "int", "float", "bool", "json"];
const PKG_KINDS = F.pairs("git=Git repo|pypi=PyPI package") as ReadonlyArray<readonly ["git" | "pypi", string]>;
const ENTRYPOINT_RE =
  /^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$/;
const MODULE_RE = /^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$/;

const RT_TABLE = `
  s | install_mode        | Install mode                        | | wide | easydel_setup=easydel_setup.sh (cached venv);preinstalled=Preinstalled Python env;custom_setup=Custom bash setup script
  s | accelerator         | Accelerator ~ Runtime accelerator   | | | auto=Auto-detect from shape;tpu=TPU (JAX TPU + torch CPU);cuda=NVIDIA CUDA GPU;cpu=CPU
  t | repo                | EasyDeL repo                        | erfanzar/EasyDeL | when:setup
  t | ref                 | Branch / Tag / Commit hash ~ EasyDeL ref | main or 40-char SHA | when:setup
  b | pin_ref             | Pin commit SHA on save              | | wide when:setup | Saves the exact commit a branch points to, so every launch uses the same code.
  t | custom_setup_script | Custom setup script                 | uv pip install ... | wide null rows:4 when:custom
`;
const PKG_TABLE = `
  t | repo      | Git repository URL or owner/repo ~ Package Git repo     | alice/muon-opt or https://github.com/alice/muon-opt | wide when:git
  t | ref       | Commit hash / branch / tag ~ Package Git ref            | 9f2a1b4c... or main | when:git
  t | spec      | PyPI package spec                                       | optax>=0.2.4 | wide when:pypi
  t | label     | Display label ~ Package label                           | my-muon-opt
  t | subdir    | Subdirectory (optional) ~ Package subdirectory          | packages/muon | when:git
  t | authMount | Private repo auth secret (optional) ~ Auth secret mount | GH_TOKEN | when:git
  t | extras    | Optional extras (comma-separated) ~ Package extras      | tpu, dev | wide
  b | noDeps    | Install with --no-deps                                  | | | Recommended so JAX/libtpu versions stay intact.
  b | editable  | Editable (-e)                                           | | when:git | Clone into workdir before installing.
`;
const HOOK_TABLE = `
  t | label       | Display label ~ Hook label                                 | Muon Optimizer
  s | target      | Workflow slot ~ Hook slot                                  | | | ${HOOK_TARGETS.map(([v, l]) => `${v}=${l}`).join(";")}
  t | entrypoint  | Python entrypoint (module.path:function_name) ~ Hook entrypoint | my_muon_opt.register:register_muon | wide
  s | invokeMode  | Invoke mode ~ Hook invoke mode                             | | wide | call=Call fn(**inputs);factory=Factory (returns callable / object);pass_ref=Pass reference (partial)
  s | sourcePkgId | Source library (optional) ~ Hook source package
`;

type HookDraftField = T.HookInputField & { rawValue: string };
type PkgDraft = { kind: "git" | "pypi"; noDeps: boolean; editable: boolean } & Partial<
  Record<"ref" | "label" | "repo" | "subdir" | "extras" | "spec" | "authMount", string>
>;
type HookDraft = { target: T.WorkflowHookTarget; invokeMode: T.HookInvokeMode; fields: HookDraftField[] } & Partial<
  Record<"label" | "entrypoint" | "sourcePkgId", string>
>;
const INIT_PKG: PkgDraft = { kind: "git", ref: "main", noDeps: true, editable: false };
const INIT_HOOK: HookDraft = { target: "register_optimizer", invokeMode: "call", fields: [] };
const EMPTY_FIELD: HookDraftField = {
  name: "",
  value_type: "float",
  default: null,
  required: false,
  description: "",
  rawValue: "",
};
const tr = (s?: string) => (s ?? "").trim();

const makeId = (prefix: string, items: ReadonlyArray<{ id: string }>) => {
  const ids = items.map((x) => x.id);
  let n = ids.length + 1;
  while (ids.includes(`${prefix}_${n}`)) n += 1;
  return `${prefix}_${n}`;
};

function coerceVal(raw: string, type: T.HookInputValueType): unknown {
  if (type === "bool") return raw === "true" || raw === "1";
  if (type === "int" || type === "float") {
    const n = type === "int" ? Number.parseInt(raw, 10) : Number.parseFloat(raw);
    return Number.isFinite(n) ? n : 0;
  }
  if (type === "json") return parseHookJson(raw).value;
  return raw;
}

function ItemCard(
  p: {
    head: readonly [string, string, string, string | null | undefined];
    dim?: boolean;
    pills?: Array<string | false>;
    meta?: string | null;
  } & Partial<Record<"children" | "right", ReactNode>>,
) {
  const [badge, cls, title, sub] = p.head;
  return (
    <div className={`wf-item-card${p.dim ? " wf-item-disabled" : ""}`}>
      <div className="wf-item-card-main">
        <div className="wf-item-card-title">
          <span className={`wf-pill ${cls}`}>{badge}</span>
          <strong>{title}</strong>
          {(p.pills ?? []).filter(Boolean).map((t) => (
            <span key={String(t)} className="wf-pill">
              {t}
            </span>
          ))}
        </div>
        <div className="wf-item-card-sub monospace">{sub}</div>
        {p.meta && <div className="wf-item-card-meta">{p.meta}</div>}
        {p.children}
      </div>
      {p.right}
    </div>
  );
}

function ListCard(
  p: Record<"title" | "hint", string> & {
    readOnly: boolean;
    startAdd?: boolean;
    add: readonly [LucideIcon, string, string, string];
    onSubmit: () => string | null;
    list: ReactNode[];
    form: ReactNode;
  },
) {
  const [adding, setAdding] = useState(p.startAdd ?? false);
  const [err, setErr] = useState<string | null>(null);
  const [Icon, addBtn, testId, submit] = p.add;
  const action =
    !p.readOnly && !adding ? <F.Btn icon={Icon} onClick={() => setAdding(true)} label={addBtn} /> : undefined;
  const go = () => {
    const e = p.onSubmit();
    setErr(e);
    if (!e) setAdding(false);
  };
  return (
    <F.Card title={p.title} hint={p.hint} action={action}>
      {p.list.length > 0 && <div className="wf-item-list">{p.list}</div>}
      {!p.readOnly && adding && (
        <div className="wf-inline-composer" data-testid={testId}>
          {err && <F.Alert icon={false}>{err}</F.Alert>}
          {p.form}
          <div className="wf-inline-actions">
            <F.Btn onClick={() => setAdding(false)} label="Cancel" />
            <F.Btn v="primary" onClick={go} label={submit} />
          </div>
        </div>
      )}
    </F.Card>
  );
}

function renderSchemaRow(
  f: HookDraftField,
  idx: number,
  patch: (i: number, u: Partial<HookDraftField>) => void,
  rm: (i: number) => void,
) {
  const n = idx + 1;
  const inp = (k: "name" | "rawValue" | "description", lbl: string, ph: string) => {
    const onCh = (e: F.Ch) => patch(idx, { [k]: e.target.value });
    return <input aria-label={`Input ${n} ${lbl}`} placeholder={ph} value={f[k]} onChange={onCh} />;
  };
  const onT = (e: F.Ch) => patch(idx, { value_type: e.target.value as T.HookInputValueType });
  return (
    <div key={idx} className="wf-schema-row">
      {inp("name", "name", "ns_steps")}
      <select aria-label={`Input ${n} type`} value={f.value_type} onChange={onT}>
        {HOOK_VAL_TYPES.map((t) => F.opt(t))}
      </select>
      {inp("rawValue", "value", f.value_type === "bool" ? "true" : "5")}
      {inp("description", "description", "Help text (optional)")}
      <F.RemoveBtn size={12} label={`Remove input ${n}`} onClick={() => rm(idx)} />
    </div>
  );
}

function hookInputRow(key: string, input: ReactNode, sub?: string, cls?: string) {
  return (
    <label key={key} className={U.cx("wf-hook-input-row", cls)}>
      <span>
        <code>{key}</code>
        {sub && <small>{sub}</small>}
      </span>
      {input}
    </label>
  );
}

function renderHookInput(f: T.HookInputField, val: unknown, onVal: (raw: string) => void) {
  const vt = f.value_type;
  const isBool = vt === "bool";
  const txtVal = String(val ?? "");
  const attrs = isBool ? { checked: Boolean(val) } : { value: txtVal, step: vt === "float" ? "any" : undefined };
  const onCh = (e: ChangeEvent<HTMLInputElement>) => onVal(isBool ? String(e.target.checked) : e.target.value);
  const type = isBool ? "checkbox" : vt === "int" || vt === "float" ? "number" : "text";
  return hookInputRow(f.name, <input type={type} {...attrs} onChange={onCh} />, vt);
}

function CodeSection(p: EasyDeLExtensionsInspectorProps) {
  const { runtime: rt, secretMounts, onChangeRuntime: setRt, readOnly = false } = p;
  const [pkg, setPkg] = useState<PkgDraft>(INIT_PKG);
  const patchPkg = (u: Partial<PkgDraft>) => setPkg((c) => ({ ...c, ...u }));
  const isSetup = rt.install_mode === "easydel_setup";
  const isGit = pkg.kind === "git";

  const addPackage = (): string | null => {
    const repo = tr(pkg.repo);
    const spec = tr(pkg.spec);
    if (isGit && !repo)
      return "Enter a Git repository (e.g. alice/my-muon-opt or https://github.com/alice/my-muon-opt).";
    if (isGit && /(?:git\+)?https?:\/\/[^/\s@]+@/i.test(repo))
      return "Do not embed tokens in Git URLs. Use an Auth Secret Mount (e.g. GH_TOKEN) instead.";
    if (!isGit && (!spec || spec.startsWith("-"))) return "Enter a valid PyPI package requirement (e.g. optax>=0.2.4).";
    const id = makeId("pkg", rt.extra_packages);
    const cleanRepo = repo.replace(/\.git$/, "");
    const derived = isGit ? cleanRepo.split("/").pop() : spec.split(/[<>=~[]/)[0];
    const g = <V,>(v: V) => (isGit ? v : null);
    const nextPkg: T.WorkflowPackageSpec = {
      id,
      kind: pkg.kind,
      label: tr(pkg.label) || derived || id,
      repo: g(repo),
      ref: g(tr(pkg.ref) || "main"),
      resolved_commit: null,
      subdirectory: g(tr(pkg.subdir) || null),
      extras: U.csv(pkg.extras),
      package_spec: isGit ? null : spec,
      no_deps: pkg.noDeps,
      editable: isGit ? pkg.editable : false,
      auth_secret_mount: g(tr(pkg.authMount) || null),
    };
    setRt({ ...rt, extra_packages: [...rt.extra_packages, nextPkg] });
    setPkg((c) => ({ ...INIT_PKG, kind: c.kind, noDeps: c.noDeps, editable: c.editable }));
    return null;
  };

  const rtBind = F.objBinding(rt, (u) =>
    setRt({ ...rt, ...u, ...("repo" in u || "ref" in u ? { resolved_commit: null } : {}) }),
  );
  const pinHint = rt.resolved_commit ? (
    <span className="monospace">Pinned: {rt.resolved_commit.slice(0, 10)}</span>
  ) : undefined;
  const rtWhen = { setup: isSetup, custom: rt.install_mode === "custom_setup" };
  const pinnedRef = (v: unknown) =>
    rt.resolved_commit ? `${F.strVal(v)} (pinned at ${rt.resolved_commit.slice(0, 10)})` : F.strVal(v);
  const rtSpecs = F.fields(RT_TABLE, { ref: readOnly ? { format: pinnedRef } : { hint: pinHint } }, rtWhen);
  const pkgOvs = {
    label: { ph: isGit ? "my-muon-opt" : "optax", flags: isGit ? undefined : "wide" },
    authMount: { list: ["wf-secret-mount-options", Object.keys(secretMounts)] as [string, string[]] },
  };
  const pkgSpecs = F.fields(PKG_TABLE, pkgOvs, { git: isGit, pypi: !isGit });
  const updPkg = (id: string, k: "repo" | "ref", v: string) =>
    setRt({
      ...rt,
      extra_packages: rt.extra_packages.map((x) => (x.id === id ? { ...x, [k]: v, resolved_commit: null } : x)),
    });
  const rmPkg = (id: string) =>
    setRt({
      ...rt,
      extra_packages: rt.extra_packages.filter((x) => x.id !== id),
      python_hooks: rt.python_hooks.map((h) => (h.source_package_id === id ? { ...h, source_package_id: null } : h)),
    });

  const pkgCards = rt.extra_packages.map((it) => {
    const name = it.label || it.id;
    const refStr = it.resolved_commit ? it.resolved_commit.slice(0, 10) : it.ref || "main";
    const sub =
      it.kind === "git" ? `${it.repo} @ ${refStr}${it.subdirectory ? ` (${it.subdirectory})` : ""}` : it.package_spec;
    const gitRows = [
      ["repo", it.repo ?? "", "owner/repo"],
      ["ref", it.ref ?? "", "main or 40-char SHA"],
    ] as const;
    const meta = it.auth_secret_mount ? `Private auth via secret mount: ${it.auth_secret_mount}` : null;
    const rm = !readOnly && <F.RemoveBtn label={`Remove package ${name}`} onClick={() => rmPkg(it.id)} />;
    const head = [it.kind === "git" ? "Git" : "PyPI", "wf-pill-code", name, sub] as const;
    const gitRow = ([k, val, ph]: (typeof gitRows)[number]) => {
      const onCh = (e: F.Ch) => updPkg(it.id, k, e.target.value);
      return hookInputRow(
        k,
        <input aria-label={`Package ${name} ${k}`} value={val} placeholder={ph} onChange={onCh} />,
      );
    };
    return (
      <ItemCard key={it.id} head={head} pills={[it.no_deps && "--no-deps", it.editable && "-e"]} meta={meta} right={rm}>
        {!readOnly && it.kind === "git" && <div className="wf-hook-inputs-grid">{gitRows.map(gitRow)}</div>}
      </ItemCard>
    );
  });

  const pkgForm = (
    <>
      {U.segmented("Package source kind", pkg.kind, (kind) => patchPkg({ kind }), PKG_KINDS, { pressed: false })}
      <F.FieldGrid specs={pkgSpecs} bind={F.objBinding(pkg, patchPkg)} />
    </>
  );
  const pkgHint = "Installed cleanly after EasyDeL so custom optimizers, rewards, or envs never break JAX/TPU pins.";

  return (
    <>
      <F.Card title="EasyDeL runtime" bind={rtBind} readOnly={readOnly} specs={rtSpecs} />
      <ListCard
        title={`Extra repos and libraries (${rt.extra_packages.length})`}
        hint={pkgHint}
        readOnly={readOnly}
        startAdd={p.startAddPackage}
        onSubmit={addPackage}
        list={pkgCards}
        add={[PackagePlus, "Add library", "add-package-form", "Add to workflow"]}
        form={pkgForm}
      />
    </>
  );
}

function HooksSection(p: EasyDeLExtensionsInspectorProps) {
  const { runtime: rt, onChangeRuntime: setRt, onSelectCustomOptimizerName: pickOpt, readOnly = false } = p;
  const [importErr, setImportErr] = useState<string | null>(null);
  const [hook, setHook] = useState<HookDraft>(INIT_HOOK);
  // Raw text of json hook inputs, keyed `${hookId}.${name}`; only parsed values reach the runtime.
  const [jsonRaw, setJsonRaw] = useState<Record<string, string>>({});
  const jsonBad = rt.python_hooks.some((h) =>
    h.input_schema.some(
      (f) => f.value_type === "json" && Boolean(parseHookJson(jsonRaw[`${h.id}.${f.name}`] ?? "").error),
    ),
  );
  const onJsonBad = p.onJsonInvalidChange;
  useEffect(() => {
    onJsonBad?.(jsonBad);
    return () => onJsonBad?.(false);
  }, [jsonBad, onJsonBad]);
  const patchHook = (u: Partial<HookDraft>) => setHook((c) => ({ ...c, ...u }));
  const patchField = (idx: number, u: Partial<HookDraftField>) =>
    setHook((c) => ({ ...c, fields: c.fields.map((f, i) => (i === idx ? { ...f, ...u } : f)) }));
  const setHooks = (fn: (hs: T.WorkflowCallableHook[]) => T.WorkflowCallableHook[]) =>
    setRt({ ...rt, python_hooks: fn(rt.python_hooks) });

  const addImport = (raw: string) => {
    setImportErr(null);
    const mod = raw.trim();
    if (!MODULE_RE.test(mod)) {
      setImportErr("Use a dotted Python module path like `my_opt.register`.");
      return false;
    }
    if (!rt.python_imports.includes(mod)) setRt({ ...rt, python_imports: [...rt.python_imports, mod] });
    return true;
  };

  const addHook = (): string | null => {
    const label = tr(hook.label);
    const entry = tr(hook.entrypoint);
    if (!label) return "Give this Python hook a clear display label (e.g. Muon Optimizer).";
    if (!ENTRYPOINT_RE.test(entry))
      return "Entrypoint must use `module.path:function_name` format (e.g. `muon_opt.register:register_muon`).";
    const inputs: Record<string, unknown> = {};
    const schema: T.HookInputField[] = [];
    for (const f of hook.fields) {
      const name = f.name.trim();
      if (!name) continue;
      if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) return `Input name '${name}' must be a valid Python identifier.`;
      const jsonErr = f.value_type === "json" ? parseHookJson(f.rawValue).error : undefined;
      if (jsonErr) return `Input '${name}': ${jsonErr}`;
      const val = coerceVal(f.rawValue, f.value_type);
      if (val !== undefined) inputs[name] = val;
      schema.push({
        name,
        value_type: f.value_type,
        default: val ?? null,
        required: f.required,
        description: f.description.trim(),
      });
    }
    const next: T.WorkflowCallableHook = {
      id: makeId("hook", rt.python_hooks),
      label,
      target: hook.target,
      entrypoint: entry,
      invoke_mode: hook.invokeMode,
      inputs,
      input_schema: schema,
      source_package_id: hook.sourcePkgId || null,
      enabled: true,
    };
    setHooks((hs) => [...hs, next]);
    setHook((c) => ({ ...INIT_HOOK, target: c.target, invokeMode: c.invokeMode }));
    return null;
  };

  const pkgOpts: F.Opt[] = [
    ["", "Workspace / base environment"],
    ...rt.extra_packages.map((x): F.Opt => [x.id, x.label || x.id]),
  ];
  const hookSpecs = F.fields(HOOK_TABLE, {
    entrypoint: { hint: HOOK_TARGETS.find(([v]) => v === hook.target)?.[2] },
    sourcePkgId: { options: pkgOpts },
  });
  const updInput = (hId: string, f: T.HookInputField, raw: string) =>
    setHooks((hs) =>
      hs.map((h) => (h.id === hId ? { ...h, inputs: { ...h.inputs, [f.name]: coerceVal(raw, f.value_type) } } : h)),
    );
  const updJson = (hId: string, f: T.HookInputField, raw: string) => {
    setJsonRaw((c) => ({ ...c, [`${hId}.${f.name}`]: raw }));
    const parsed = parseHookJson(raw);
    if (parsed.error) return;
    setHooks((hs) =>
      hs.map((h) => {
        if (h.id !== hId) return h;
        const inputs = { ...h.inputs };
        if ("value" in parsed) inputs[f.name] = parsed.value;
        else delete inputs[f.name]; // empty = use the default
        return { ...h, inputs };
      }),
    );
  };
  const hookInput = (it: T.WorkflowCallableHook, f: T.HookInputField) => {
    if (f.value_type !== "json")
      return renderHookInput(f, it.inputs[f.name] ?? f.default ?? "", (raw) => updInput(it.id, f, raw));
    const raw = jsonRaw[`${it.id}.${f.name}`] ?? formatHookJson(it.inputs[f.name] ?? f.default);
    const input = (
      <JsonTextarea
        label={`${it.label} ${f.name}`}
        value={raw}
        error={parseHookJson(raw).error}
        onChange={(r) => updJson(it.id, f, r)}
      />
    );
    return hookInputRow(f.name, input, "json", "wf-hook-input-json");
  };
  const addField = () => patchHook({ fields: [...hook.fields, { ...EMPTY_FIELD }] });
  const rmField = (idx: number) => patchHook({ fields: hook.fields.filter((_, i) => i !== idx) });
  const rmImp = (m: string) => () => setRt({ ...rt, python_imports: rt.python_imports.filter((x) => x !== m) });
  const importItems = rt.python_imports.map((m) => [m, `import ${m}`, `Remove import ${m}`, rmImp(m)] as const);

  const hookCards = rt.python_hooks.map((it) => {
    const lib = it.source_package_id
      ? (rt.extra_packages.find((x) => x.id === it.source_package_id)?.label ?? it.source_package_id)
      : null;
    const toggle = () => setHooks((hs) => hs.map((h) => (h.id === it.id ? { ...h, enabled: !h.enabled } : h)));
    const remove = () => setHooks((hs) => hs.filter((h) => h.id !== it.id));
    const right = !readOnly && (
      <div className="wf-item-card-actions">
        <F.Btn v="mini" onClick={toggle} label={it.enabled ? "Disable" : "Enable"} />
        <F.RemoveBtn label={`Remove hook ${it.label}`} onClick={remove} />
      </div>
    );
    const head = [it.target, "wf-pill-hook", it.label, it.entrypoint] as const;
    const pills = [it.invoke_mode, !it.enabled && "disabled"];
    const meta = lib ? `From library: ${lib}` : null;
    return (
      <ItemCard key={it.id} dim={!it.enabled} head={head} pills={pills} meta={meta} right={right}>
        {it.input_schema.length > 0 &&
          (readOnly ? (
            <F.ReadOnlyFields
              rows={it.input_schema.map((f) => [f.name, formatHookJson(it.inputs[f.name] ?? f.default)] as const)}
            />
          ) : (
            <div className="wf-hook-inputs-grid">{it.input_schema.map((f) => hookInput(it, f))}</div>
          ))}
        {it.target === "register_optimizer" &&
          pickOpt &&
          !readOnly &&
          U.tb("Use as trainer optimizer →", () => pickOpt(F.slugify(it.label)), "wf-use-opt-btn")}
      </ItemCard>
    );
  });

  const hookForm = (
    <>
      <F.FieldGrid specs={hookSpecs} bind={F.objBinding(hook, patchHook)} />
      <div className="wf-schema-builder">
        <div className="wf-section-head-row">
          <span className="wf-section-title">Function inputs</span>
          <F.Btn icon={Plus} size={12} v="mini" onClick={addField} label="Add input" />
        </div>
        {hook.fields.map((f, i) => renderSchemaRow(f, i, patchField, rmField))}
      </div>
    </>
  );
  const impHint = (
    <>
      Imported before EasyDeL runs - ideal for <code>@register_optimizer</code>, <code>@register_module</code>, or
      custom parsers.
    </>
  );
  const hookHint = "Typed inputs travel with the workflow so anyone who forks or launches it gets the same fields.";

  return (
    <>
      <F.Card title={`Python imports (${rt.python_imports.length})`} hint={impHint}>
        {importItems.length > 0 && (
          <F.ChipList pillClass="wf-pill-hook monospace" readOnly={readOnly} items={importItems} />
        )}
        {!readOnly && (
          <F.InlineAdd aria="Python import module" ph="my_muon_opt.register" btn="Add import" onAdd={addImport} />
        )}
        {importErr && <F.Alert icon={false}>{importErr}</F.Alert>}
      </F.Card>
      <ListCard
        title={`Python function hooks (${rt.python_hooks.length})`}
        hint={hookHint}
        readOnly={readOnly}
        startAdd={p.startAddHook}
        onSubmit={addHook}
        list={hookCards}
        add={[Sparkles, "Add function hook", "add-hook-form", "Add Python hook"]}
        form={hookForm}
      />
    </>
  );
}

export function EasyDeLExtensionsInspector(p: EasyDeLExtensionsInspectorProps) {
  return (
    <div className="wf-inspector-stack">
      <F.Header kind={p.focusSection} />
      {p.focusSection === "code" ? <CodeSection {...p} /> : <HooksSection {...p} />}
    </div>
  );
}
