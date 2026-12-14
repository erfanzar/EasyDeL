// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { LoaderCircle } from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import type { EasyDeLCatalogResponse, EasyDeLRuntimeSpec, EasyDeLTrainerSchemaResponse } from "../../types";
import * as F from "./inspectorFields";

export interface EasyDeLTrainerInspectorProps {
  config: Record<string, unknown>;
  runtime: EasyDeLRuntimeSpec;
  catalog: EasyDeLCatalogResponse;
  loadTrainerSchema?: (trainerId: string, signal?: AbortSignal) => Promise<EasyDeLTrainerSchemaResponse>;
  onSetPath: (path: F.Path, value: unknown) => void;
  onDeletePath: (path: F.Path) => void;
  readOnly?: boolean;
}

const BUILTIN_OPTS = ["adamw", "lion", "rmsprop", "adafactor", "muon", "kron", "mars", "soap"];
const OPT_ROW = "t | optimizer | Optimizer ~ Trainer optimizer | adamw or custom registered name | def:adamw";
const CORE_TOP = F.fields(`
  t | learning_rate               | Learning rate                                            | 2e-5 | numText
  s | scheduler                   | Scheduler ~ LR scheduler                                 | cosine | | cosine;linear;none
  n | total_batch_size            | Global batch size (total_batch_size) ~ Global batch size | 32   | 1..
  n | gradient_accumulation_steps | Gradient accumulation steps                              | 1    | 1..
  n | max_length                  | Max length                                               | 4096 | 128..
`);
const CORE_SAVE = F.fields(`
  t | save_directory | Save directory (use gs:// for Spot) ~ Save directory | gs://my-bucket/checkpoints/run
  n | save_steps     | Save steps                                           | 250 | 1..
`);
const PREF_FIELDS = F.fields(`
  n | beta              | Beta (KL temperature) ~ Preference beta | | /0.01
  t | loss_type         | Loss type ~ Preference loss_type        | | def:sigmoid
  n | max_prompt_length | Max prompt length
  b | reference_free    | Reference-free | | | Skip frozen reference model forward pass.
`);
const RL_FIELDS = F.fields(`
  n | num_generations                 | Group size (num_generations) ~ num_generations | | 1..
  n | generation_batch_size           | generation_batch_size                          | Multiple of total_batch_size | 1..
  s | esurge_importance_sampling_mode | Importance sampling mode ~ esurge_importance_sampling_mode | | del | =Default;none;token_icepop;token_kpop;sequence_icepop;sequence_kpop;token_ratio;sequence_ratio
  n | beta                            | Beta (KL penalty) ~ RL beta                    | | /0.01
  n | max_completion_length           | Max completion tokens ~ Max completion length  | | 64..
  b | dynamic_sampling                | Dynamic sampling | | | Filters zero-variance rollout groups (needs num_generations >= 2).
`);
const AGENT_FIELDS = F.fields(`
  s | base_trainer_type | Base RL trainer ~ AgentFlow base_trainer_type | gspo  | | gspo;grpo;gfpo;rloo;ppo
  n | max_turns         | Max turns ~ AgentFlow max_turns               | | 1..
  s | context_mode      | Context mode ~ AgentFlow context_mode         | chat  | | chat;append;sliding
  s | reward_mode       | Reward mode ~ AgentFlow reward_mode           | final | | final;per_turn;cumulative
`);
const DISTILL_FIELDS = F.fields(`
  n | temperature | Temperature ~ Distillation temperature | | /0.1
  n | alpha       | Alpha (teacher mix) ~ Distillation alpha | | /0.05
`);
const DUAL_STEPS = [
  ["Train epochs", "num_train_epochs", 1, "epochs"],
  ["Max training steps", "max_training_steps", 0, "max_steps"],
] as const;

export function EasyDeLTrainerInspector(props: EasyDeLTrainerInspectorProps) {
  const { config, runtime, catalog, loadTrainerSchema, onSetPath, onDeletePath, readOnly = false } = props;
  const trainer = F.asObj(config.trainer);
  const tType = F.strVal(trainer.trainer_type || "sft");
  const bind = F.pathBinding(config, onSetPath, onDeletePath, "trainer");
  const [opened, setOpened] = useState(false);
  const [schema, setSchema] = useState<EasyDeLTrainerSchemaResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [schemaErr, setSchemaErr] = useState<string | null>(null);

  useEffect(() => {
    if (!opened || !loadTrainerSchema || !tType || schema?.id === tType) return;
    const ctrl = new AbortController();
    setLoading(true);
    setSchemaErr(null);
    loadTrainerSchema(tType, ctrl.signal)
      .then((res) => !ctrl.signal.aborted && setSchema(res))
      .catch(
        (e: unknown) =>
          !ctrl.signal.aborted && setSchemaErr(e instanceof Error ? e.message : "Failed to load trainer schema"),
      )
      .finally(() => !ctrl.signal.aborted && setLoading(false));
    return () => ctrl.abort();
  }, [opened, loadTrainerSchema, schema?.id, tType]);

  const byFam = useMemo(() => F.groupBy(catalog.trainers, (t) => t.family || "other"), [catalog.trainers]);
  const optHooks = runtime.python_hooks.filter((h) => h.enabled && h.target === "register_optimizer");
  const hasCustomOpt = optHooks.length > 0 || runtime.python_imports.length > 0;
  const family = catalog.trainers.find((t) => t.id === tType || t.elarge_trainer_type === tType)?.family ?? "sft";
  const isOnlineRl = family === "online_rl" || family === "agent_flow" || tType === "agent_flow";
  const totalBatch = typeof trainer.total_batch_size === "number" ? trainer.total_batch_size : 32;
  const genBatch = typeof trainer.generation_batch_size === "number" ? trainer.generation_batch_size : null;
  const numGen = typeof trainer.num_generations === "number" ? trainer.num_generations : 8;

  const drawerItems = useMemo<F.ParamRowItem[] | null>(
    () =>
      schema?.fields.map((f) => ({
        key: f.name,
        path: [f.name],
        label: f.name,
        type: f.type,
        help: f.essential || f.help || undefined,
        defaultVal: f.default,
        choices: f.choices ?? undefined,
        choicesAllowList: f.choices_allow_list,
        typed: true,
      })) ?? null,
    [schema],
  );

  const optList = [...BUILTIN_OPTS, ...optHooks.map((h) => F.slugify(h.label))];
  const [optField] = F.fields(OPT_ROW, {
    optimizer: {
      label: `Optimizer ${hasCustomOpt ? "(custom enabled)" : ""}`,
      list: ["wf-optimizer-options", optList],
      hint: optHooks.length > 0 ? `Custom hook active: ${optHooks.map((h) => h.label).join(", ")}` : undefined,
    },
  });
  const onType = (e: F.Ch) => onSetPath(["trainer", "trainer_type"], e.target.value);
  const dualInp = ([aria, key, min, ph]: (typeof DUAL_STEPS)[number]) => {
    const onCh = (e: F.Ch) => F.setNumericPath(onSetPath, onDeletePath, ["trainer", key], e.target.value);
    const val = F.numStr(trainer[key]);
    return (
      <input
        key={key}
        aria-label={aria}
        type="number"
        min={min}
        disabled={readOnly}
        value={val}
        placeholder={ph}
        onChange={onCh}
      />
    );
  };
  const beforeList = (
    <>
      {loading && (
        <div className="wf-muted-row">
          <LoaderCircle size={13} className="spin" aria-hidden="true" /> Loading {tType} schema…
        </div>
      )}
      {schemaErr && <div className="form-error">{schemaErr}</div>}
    </>
  );
  const subCls = "form-grid form-grid-two wf-sub-grid";
  const drawerTitle = `All Trainer Arguments ${schema ? `(${schema.total_fields})` : "(searchable)"}`;
  const emptyHint = (q: string) => <p className="field-hint">No trainer arguments match &ldquo;{q}&rdquo;.</p>;

  return (
    <div className="wf-inspector-stack">
      <F.Header
        kind="train"
        desc={`Focused essentials for ${tType.toUpperCase()}, with full searchable access to all EasyDeL arguments.`}
      />
      <F.Card title="Core Training Controls">
        <div className="form-grid form-grid-two">
          <label className="field">
            <span>Trainer algorithm</span>
            <select aria-label="Trainer algorithm" disabled={readOnly} value={tType} onChange={onType}>
              {byFam.map(([fam, items]) => (
                <optgroup key={fam} label={fam.replace("_", " ").toUpperCase()}>
                  {items.map((it) => F.opt(it.id, `${it.id} — ${it.summary.slice(0, 42)}`))}
                </optgroup>
              ))}
            </select>
          </label>
          <F.FieldGrid bare specs={[optField, ...CORE_TOP]} bind={bind} readOnly={readOnly} />
          <label className="field">
            <span>Epochs / Max steps</span>
            <div className="wf-dual-input">{DUAL_STEPS.map(dualInp)}</div>
          </label>
          <F.FieldGrid bare specs={CORE_SAVE} bind={bind} readOnly={readOnly} />
        </div>
      </F.Card>

      {family === "preference" && (
        <F.Card title="Preference Alignment Controls" specs={PREF_FIELDS} bind={bind} readOnly={readOnly} />
      )}
      {isOnlineRl && (
        <F.Card title="Online RL / ORL Rollout Controls">
          {genBatch !== null && totalBatch > 0 && genBatch % totalBatch !== 0 && (
            <F.Alert>
              generation_batch_size ({genBatch}) must be evenly divisible by total_batch_size ({totalBatch}).
            </F.Alert>
          )}
          {trainer.dynamic_sampling === true && numGen < 2 && (
            <F.Alert>dynamic_sampling requires num_generations &gt;= 2 (got {numGen}).</F.Alert>
          )}
          <F.FieldGrid specs={RL_FIELDS} bind={bind} readOnly={readOnly} />
          {tType === "agent_flow" && (
            <F.FieldGrid specs={AGENT_FIELDS} bind={bind} readOnly={readOnly} className={subCls} />
          )}
        </F.Card>
      )}
      {family === "distillation" && (
        <F.Card title="Distillation Controls" specs={DISTILL_FIELDS} bind={bind} readOnly={readOnly} />
      )}

      <F.ParamDrawer
        title={drawerTitle}
        ph={`Search all ${tType} arguments…`}
        testId="all-trainer-params-drawer"
        items={drawerItems}
        limit={60}
        bind={bind}
        readOnly={readOnly}
        onOpen={() => setOpened(true)}
        emptyHint={emptyHint}
        beforeList={beforeList}
      />
    </div>
  );
}
