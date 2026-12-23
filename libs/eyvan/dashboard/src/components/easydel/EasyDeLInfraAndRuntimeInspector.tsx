// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { KeyRound } from "lucide-react";
import { useMemo, useState } from "react";

import { inferShapeChips, podsHint } from "../../lib/format";
import type * as T from "../../types";
import * as F from "./inspectorFields";
import * as Y from "./yamlSync";

export interface EasyDeLInfraAndRuntimeInspectorProps {
  focusSection: "stage2" | "infra";
  config: Record<string, unknown>;
  catalog: T.EasyDeLCatalogResponse;
  shapes: T.AvailableShape[];
  hardware: T.WorkflowHardwareTemplate;
  tracking: T.WorkflowTrackingTemplate;
  environment: Record<string, string>;
  secretMounts: Record<string, string>;
  onSetPath: (path: F.Path, value: unknown) => void;
  onDeletePath: (path: F.Path) => void;
  onChangeHardware: (next: T.WorkflowHardwareTemplate) => void;
  onChangeTracking: (next: T.WorkflowTrackingTemplate) => void;
  onChangeEnvironment: (next: Record<string, string>) => void;
  onChangeSecretMounts: (next: Record<string, string>) => void;
  readOnly?: boolean;
}

const COMMON_SECRETS = ["HF_TOKEN", "WANDB_API_KEY", "GH_TOKEN", "PRIME_API_KEY"];
const EVAL_CATS = F.pairs("all=All|math=Math|science=Science|coding=Coding|agentic=Agentic|lm_eval=lm-eval");
const SECRET_LABELS =
  "Secret mount {} URI|Remove secret mount {}|New secret mount name|New secret mount URI|HF_TOKEN|secret://hf_token|Mount";
const ENV_LABELS = "Env {}|Remove env {}|New env name|New env value|JAX_TRACEBACK_FILTERING|off|Add";

const ESURGE_TABLE = `
  n | runtime.max_model_len        | max_model_len ~ eSurge max_model_len         | 8192
  n | runtime.max_num_seqs         | max_num_seqs ~ eSurge max_num_seqs           | 128
  n | cache.hbm_utilization        | HBM utilization ~ eSurge hbm_utilization     | 0.85 | 0.1..0.98/0.05
  n | cache.page_size              | Page size ~ eSurge page_size                 | 128
  s | parsing.tool_parser          | Tool parser ~ eSurge tool_parser             | | del
  s | parsing.reasoning_parser     | Reasoning parser ~ eSurge reasoning_parser   | | del
  b | cache.enable_prefix_caching  | Prefix caching | | wide on | Reuses KV blocks across shared system prompts and multi-turn rollouts.
`;
const EVAL_FIELDS = F.fields(`
  n | max_tokens          | max_tokens ~ Eval max_tokens           | 32768
  n | max_new_tokens      | max_new_tokens ~ Eval max_new_tokens   | 2048
  s | reasoning_effort    | Reasoning effort ~ Eval reasoning_effort | | del | =Default;low;medium;high;xhigh
  n | k                   | Samples (k) ~ Eval k                   | auto  | 1..
  n | temperature         | Temperature ~ Eval temperature         | 0.6   | /0.05
  n | concurrency         | Concurrency ~ Eval concurrency         | 32    | 1..
  b | use_eyvan_track     | Stream live metrics to Eyvan Tracker   | | wide on | Publish per-benchmark progress, pass@k, avg@k, and tok/s live to Eyvan Evaluations.
  b | apply_chat_template | Apply chat template                    | | wide    | Format evaluation prompts with the tokenizer's chat template.
`);
const TRACKING_FIELDS = F.fields(`
  b | auto_link_eyvan_track | Auto-link eyvan-tracker runs           | | wide | Injects workflow ID, version tags, and progress reporting automatically.
  t | run_group             | Run group ~ Tracking run group         | Defaults to workflow ID | trim null
  s | run_visibility        | Run visibility ~ Tracking run visibility | | null | =Same as workflow;private=Private;shared=Shared;team=Team
`);
const CKPT_FIELDS = F.fields(
  `t | checkpoint_hook | Checkpoint hook (required) ~ Workflow checkpoint hook | python scripts/checkpoint.py | wide req null | Runs on the cell before the job is stopped.
t | checkpoint_output_uri | Checkpoint output URI (required) ~ Workflow checkpoint output URI | gs://my-bucket/checkpoints/run | req null | Durable storage path the hook writes checkpoints to.
n | checkpoint_grace_seconds | Checkpoint grace window (seconds, optional) ~ Workflow checkpoint grace seconds | 0 | 0.. | Seconds allowed for the hook before termination (0 = pool default).`,
  { checkpoint_grace_seconds: { parse: (v) => Math.max(0, Number.parseInt(v, 10) || 0) } },
);
const HW_TABLE = `
  s | fleet                      | Fleet / Hardware shape ~ Workflow hardware shape | | wide
  n | pods                       | Pods (slices) ~ Workflow pods                    | | 1..256
  s | zone                       | Zone ~ Workflow zone                             | | null
  s | priority_band              | Priority ~ Workflow priority band           | | | production=Production;interactive=Interactive;batch=Batch
  n | estimated_duration_seconds | Estimated duration (hours) ~ Workflow estimated hours | | 0.25../0.25
  b | checkpointable             | Spot checkpointing enabled | | wide | Lets the job resume instead of starting over when it is interrupted.
`;

const parserOpts = (entries?: Array<string | { id?: string; name?: string; summary?: string }>): F.Opt[] => [
  ["", "None"],
  ...(entries ?? []).flatMap((p): F.Opt[] => {
    const id = Y.catalogEntryId(p);
    const s = Y.catalogEntrySummary(p);
    return id ? [[id, s ? `${id} - ${s.slice(0, 48)}` : id, s]] : [];
  }),
];

function Stage2Section(p: EasyDeLInfraAndRuntimeInspectorProps) {
  const { config, catalog, onSetPath, onDeletePath, readOnly = false } = p;
  const [evalCat, setEvalCat] = useState("all");
  const actions = Array.isArray(config.actions) ? (config.actions as unknown[]) : [];
  const serveObj = F.asObj(actions.find((a) => "serve" in F.asObj(a) || "serve_replica" in F.asObj(a)));
  const hasDeprecated = Boolean(F.asObj(serveObj.serve ?? serveObj.serve_replica).tool_parser_name);
  const benchmarks = catalog.benchmarks?.length ? catalog.benchmarks : Y.BUILTIN_EASYDEL_BENCHMARKS;
  const evalIdx = actions.findIndex((a) => "eval" in F.asObj(a));
  const rawTasks = evalIdx >= 0 ? F.asObj(F.asObj(actions[evalIdx]).eval).tasks : undefined;
  const tasks = (Array.isArray(rawTasks) ? rawTasks : rawTasks ? [rawTasks] : [])
    .map((t) => String(t).trim())
    .filter(Boolean);
  const taskSet = new Set(tasks);
  const setTasks = (next: string[]) =>
    evalIdx >= 0
      ? onSetPath(["actions", evalIdx, "eval", "tasks"], next)
      : onSetPath(["actions"], [...actions, { eval: { tasks: next, use_eyvan_track: true } }]);
  const addCustom = (raw: string) => {
    const c = raw.trim();
    if (!c) return false;
    if (!taskSet.has(c)) setTasks([...tasks, c]);
    return true;
  };
  const visible = evalCat === "all" ? benchmarks : benchmarks.filter((b) => b.category === evalCat);
  const esurgeSpecs = F.fields(ESURGE_TABLE, {
    "parsing.tool_parser": { options: parserOpts(catalog.tool_parsers) },
    "parsing.reasoning_parser": { options: parserOpts(catalog.reasoning_parsers) },
  });
  const rmAct = (idx: number) => () =>
    onSetPath(
      ["actions"],
      actions.filter((_, i) => i !== idx),
    );
  const actionItems = actions.map((act, idx) => {
    const lbl = typeof act === "string" ? act : (Object.keys(F.asObj(act))[0] ?? "action");
    return [`${lbl}-${idx}`, `${idx + 1}. ${lbl}`, `Remove action ${lbl}`, rmAct(idx)] as const;
  });
  const catBtn = ([cat, label]: [string, string]) => (
    <button
      key={cat}
      type="button"
      className={`wf-pill wf-pill-clickable${evalCat === cat ? " wf-pill-model" : ""}`}
      onClick={() => setEvalCat(cat)}
    >
      {label}
    </button>
  );
  const benchBtn = (b: T.EasyDeLBenchmarkSpec) => {
    const on = taskSet.has(b.id);
    const cls = `wf-pill wf-pill-clickable${on ? " wf-pill-hook" : ""}`;
    const toggle = () => setTasks(on ? tasks.filter((t) => t !== b.id) : [...tasks, b.id]);
    const title = `${b.display_name}: ${b.description}`;
    return (
      <button key={b.id} type="button" className={cls} title={title} onClick={toggle}>
        {`${on ? "✓ " : "+ "}${b.display_name}`}
      </button>
    );
  };
  const esBind = F.pathBinding(config, onSetPath, onDeletePath, "esurge");
  const evBind = F.pathBinding(config, onSetPath, onDeletePath, "eval");
  const taskAdd = { aria: "Custom lm-eval task", ph: "Add custom lm-eval task (e.g. minerva_math)…", btn: "Add task" };

  return (
    <div className="wf-inspector-stack">
      <F.Header kind="stage2" />
      {hasDeprecated && (
        <F.Alert>
          <code>serve.tool_parser_name</code> is deprecated. Set <code>esurge.parsing.tool_parser</code> below instead.
        </F.Alert>
      )}
      <F.Card title="eSurge engine and parsers" readOnly={readOnly} bind={esBind} specs={esurgeSpecs} />
      <F.Card title={`Evaluation benchmarks (${tasks.length} selected)`}>
        {readOnly ? (
          <F.ReadOnlyFields rows={[["Benchmarks", tasks.join(", ")]]} />
        ) : (
          <>
            <div className="wf-chip-row">{EVAL_CATS.map(catBtn)}</div>
            <div className="wf-chip-row" aria-label="Official EasyDeL benchmarks">
              {visible.map(benchBtn)}
            </div>
            <F.InlineAdd {...taskAdd} onAdd={addCustom} small />
          </>
        )}
        <F.FieldGrid specs={EVAL_FIELDS} bind={evBind} readOnly={readOnly} />
      </F.Card>
      <F.Card title={`Pipeline actions, in order (${actions.length})`}>
        <F.ChipList pillClass="wf-pill-flow" readOnly={readOnly} items={actionItems} />
      </F.Card>
    </div>
  );
}

function InfraSection(p: EasyDeLInfraAndRuntimeInspectorProps) {
  const { config, shapes, hardware: hw, tracking, environment: env, secretMounts, readOnly = false } = p;
  const offers = useMemo(
    () => F.groupBy(shapes, (s) => `${s.fleet}/${s.shape}`).sort(([a], [b]) => a.localeCompare(b)),
    [shapes],
  );
  const selKey = hw.fleet && hw.shape ? `${hw.fleet}/${hw.shape}` : "";
  const selPools = offers.find(([k]) => k === selKey)?.[1] ?? [];
  const zones = [...new Set(selPools.flatMap((s) => (s.zone ? [s.zone] : [])))].sort();
  const chips = inferShapeChips(hw.shape, hw.pods);
  const rawDims = Y.getAtPath(config, ["sharding", "axis_dims"]);
  const dims = Array.isArray(rawDims) ? (rawDims as number[]) : null;
  const mismatch = useMemo(() => {
    if (!chips || !dims?.length) return null;
    const prod = dims.reduce((a, d) => (typeof d === "number" && d > 0 ? a * d : a), 1);
    if (dims.includes(-1))
      return chips % prod !== 0
        ? `Fixed sharding axes multiply to ${prod}, which does not evenly divide ${chips} chips.`
        : null;
    return prod !== chips
      ? `Sharding axes multiply to ${prod}, but ${hw.shape} × ${hw.pods} provides ${chips} chips.`
      : null;
  }, [chips, dims, hw.pods, hw.shape]);

  const patchHw = (u: Partial<T.WorkflowHardwareTemplate>) => p.onChangeHardware({ ...hw, ...u });
  const hwBind = F.objBinding(hw, patchHw);
  const offerOpts: F.Opt[] = [
    ["", readOnly ? "Not chosen" : "Choose hardware (or set at launch time)"],
    ...offers.map(([k, pools]): F.Opt => [k, `${k} (${F.plural(pools.length, "pool")})`]),
    ...(selKey && !offers.some(([k]) => k === selKey) ? [[selKey, selKey] as const] : []),
  ];
  const hwSpecs = F.fields(HW_TABLE, {
    fleet: {
      options: offerOpts,
      format: () => selKey,
      onRaw: (v) => {
        const [fleet, shape] = v.split("/", 2);
        patchHw({ fleet: fleet || null, shape: shape || null, zone: null });
      },
    },
    pods: { parse: (v) => Math.max(1, Number(v) || 1), hint: podsHint(hw.shape ?? undefined, hw.pods) },
    zone: { options: [["", "Wherever there is capacity"], ...zones.map((z): F.Opt => [z, `Pin to ${z}`])] },
    estimated_duration_seconds: {
      format: (v) => String(Math.round((Number(v) / 3600) * 100) / 100),
      parse: (v) => Math.max(60, Math.round((Number(v) || 1) * 3600)),
    },
  });
  const ckptMissing = !hw.checkpoint_hook?.trim() || !hw.checkpoint_output_uri?.trim();
  const ckptAfter = hw.checkpointable && (
    <>
      {ckptMissing && (
        <F.Alert wide>
          Spot checkpointing requires both a checkpoint hook command and a durable checkpoint output URI.
        </F.Alert>
      )}
      <F.FieldGrid bare specs={CKPT_FIELDS} bind={hwBind} readOnly={readOnly} />
    </>
  );
  const trBind = F.objBinding(tracking, (u) => p.onChangeTracking({ ...tracking, ...u }));
  const secretTitle = (
    <>
      <KeyRound size={13} aria-hidden="true" /> Secret mounts ({Object.keys(secretMounts).length})
    </>
  );
  const secretHint = (
    <>
      Bind credentials as <code>secret://...</code> references - never paste raw API tokens into YAML or Environment.
    </>
  );
  const defSec = (k: string) => `secret://${k.toLowerCase()}`;

  return (
    <div className="wf-inspector-stack">
      <F.Header kind="infra" />
      {mismatch && <F.Alert>{mismatch}</F.Alert>}
      <F.Card title="Hardware and scheduling" bind={hwBind} readOnly={readOnly} specs={hwSpecs} after={ckptAfter} />
      <F.Card title="Run tracking" specs={TRACKING_FIELDS} bind={trBind} readOnly={readOnly} />
      <F.Card title={secretTitle} hint={readOnly ? undefined : secretHint}>
        <F.KvMapEditor
          values={secretMounts}
          onChange={p.onChangeSecretMounts}
          readOnly={readOnly}
          presets={COMMON_SECRETS}
          defaultVal={defSec}
          labels={SECRET_LABELS}
        />
      </F.Card>
      <F.Card title={`Environment variables, plaintext (${Object.keys(env).length})`}>
        <F.KvMapEditor values={env} onChange={p.onChangeEnvironment} readOnly={readOnly} labels={ENV_LABELS} />
      </F.Card>
    </div>
  );
}

export function EasyDeLInfraAndRuntimeInspector(props: EasyDeLInfraAndRuntimeInspectorProps) {
  return props.focusSection === "stage2" ? <Stage2Section {...props} /> : <InfraSection {...props} />;
}
