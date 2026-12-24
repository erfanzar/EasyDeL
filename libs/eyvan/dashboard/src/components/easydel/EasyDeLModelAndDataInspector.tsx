// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Plus } from "lucide-react";

import { formatMesh } from "../../lib/format";
import type { EasyDeLCatalogResponse, EasyDeLRuntimeSpec } from "../../types";
import * as F from "./inspectorFields";
import { quantizationControls } from "./quantization";
import { catalogEntryId, catalogEntrySummary, getAtPath } from "./yamlSync";

export interface EasyDeLModelAndDataInspectorProps {
  focusSection: "model" | "data";
  config: Record<string, unknown>;
  runtime: EasyDeLRuntimeSpec;
  catalog: EasyDeLCatalogResponse;
  onSetPath: (path: F.Path, value: unknown) => void;
  onDeletePath: (path: F.Path) => void;
  readOnly?: boolean;
}

const AUX_ROLES = F.rows(`reference_model|Reference Model|Frozen reference policy for DPO / GRPO / PPO
reward_model|Reward Model|Neural reward model for RL rollouts
teacher_model|Teacher Model|Teacher for Distillation / GKD / On-Policy Distillation
target_model|Target Model|Target model for Speculative Decoding`);
const AXIS_NAMES = ["pp", "dp", "fsdp", "ep", "tp", "sp"] as const;
const SCHEMA_SECTIONS = ["model", "loader", "sharding"] as const;

const PRIMARY_FIELDS = F.fields(`
  t | model.name_or_path | Model name_or_path (HF ID or gs:// checkpoint) ~ Model name_or_path | Qwen/Qwen3-8B or gs://bucket/checkpoint | wide
  s | model.task         | Task ~ Model task | causal-language-model | wide | causal-language-model;sequence-classification;image-text-to-text;speech-sequence-to-sequence;auto-bind
  t | model.tokenizer    | Tokenizer (optional override) ~ Tokenizer override | Defaults to model.name_or_path | trim del
  s | loader.dtype       | Compute dtype | bf16 | | bf16;fp16;fp32
  s | loader.param_dtype | Param dtype   | bf16 | | bf16;fp32;fp16
  s | base_config.values.attn_mechanism         | Attention mechanism    | auto             | | auto;flash_attn2;ring;ragged_page_attention_v3;sdpa;vanilla
  s | base_config.values.gradient_checkpointing | Gradient checkpointing | nothing_saveable | | nothing_saveable;dots_saveable;checkpoint_dots;none
`);
const DATA_FLAGS = F.fields(`
  b | mixture.pack_tokens        | Sequence packing (pack_tokens) | | | Packs short examples tightly to maximize TPU/GPU utilization.
  b | mixture.use_sharded_source | Sharded streaming source       | | | Stream large Parquet datasets with row-group shuffling.
`);
const ENV_TABLE = `
  t | trainer.environment         | Environment preset ~ RL environment | math_verify, python_tir, swe_repo… | trim del
  s | trainer.environment_backend | Environment backend | | del | =Default / auto;local;kiri;docker;auto
  c | trainer.prime_hub_envs      | PrimeHub environments (comma-separated, optional) ~ PrimeHub environments | primeintellect/math-python | wide
`;
const INFORM_TPL = `
  s | type          | Type ~ Dataset {n} type                                                  | huggingface | | huggingface;parquet;json;csv
  t | split         | Split ~ Dataset {n} split                                                | | def:train
  t | data_files    | data_files (HF repo ID or gs:// / local path) ~ Dataset {n} data_files   | trl-lib/Capybara or gs://bucket/train/*.parquet | wide
  t | content_field | content_field ~ Dataset {n} content_field                                | messages, text, or prompt | wide
`;

export function EasyDeLModelAndDataInspector(props: EasyDeLModelAndDataInspectorProps) {
  const { focusSection, config, runtime, catalog, onSetPath, onDeletePath, readOnly = false } = props;
  const bind = F.pathBinding(config, onSetPath, onDeletePath);

  if (focusSection === "model") {
    const model = F.asObj(config.model);
    const { axis_dims: rawDims, axis_names: axisNames } = F.asObj(config.sharding);
    const dims = Array.isArray(rawDims)
      ? [...(rawDims as number[]).slice(0, 6), 1, 1, 1, 1, 1, 1].slice(0, 6)
      : [1, 1, -1, 1, 1, 1];
    const secs = catalog.elarge_schema?.sections ?? {};
    const allItems: F.ParamRowItem[] = SCHEMA_SECTIONS.flatMap((sec) =>
      Object.entries(secs[sec]?.fields ?? {}).map(([k, m]) => ({
        key: `${sec}.${k}`,
        path: [sec, k],
        label: `${sec}.${k}`,
        type: m?.type,
        defaultVal: m?.default,
      })),
    );
    const setAxis = (idx: number, raw: string) => {
      const next = [...dims];
      const n = Number.parseInt(raw, 10);
      next[idx] = Number.isFinite(n) ? n : 1;
      onSetPath(["sharding", "axis_dims"], next);
    };
    const auxRow = ([key, label, hint]: string[]) => {
      const on = Boolean(F.asObj(config[key]).name_or_path);
      const task = key === "reward_model" ? "sequence-classification" : "causal-language-model";
      const toggle = () =>
        on
          ? onDeletePath([key])
          : onSetPath([key], { name_or_path: F.strVal(model.name_or_path, "Qwen/Qwen3-8B"), task });
      const spec = F.fields(`t | ${key}.name_or_path | ${label} name_or_path | | wide`);
      return (
        <div key={key} className="wf-aux-row">
          <div className="wf-section-head-row">
            <div>
              <strong>{label}</strong>
              <small className="field-hint">{hint}</small>
            </div>
            <F.Btn v="mini" onClick={toggle} label={on ? "Remove" : "Attach"} />
          </div>
          {on && <F.FieldGrid specs={spec} bind={bind} />}
        </div>
      );
    };
    const axisCell = (axis: string, idx: number) => {
      const onCh = (e: F.Ch) => setAxis(idx, e.target.value);
      return (
        <label key={axis} className="wf-axis-cell">
          <span>{axis}</span>
          <input aria-label={`Sharding axis ${axis}`} type="number" min={-1} value={dims[idx]} onChange={onCh} />
        </label>
      );
    };
    const drawerTitle = (n: number) => `All model, loader and sharding parameters (${n})`;
    const drawerPh = "Search model, loader, sharding fields…";
    const { path, controls } = quantizationControls(config, catalog);
    const primaryFields = PRIMARY_FIELDS.map((field) => {
      if (field.path[0] !== "loader" || typeof field.options !== "string") return field;
      const current = bind.get(field.path);
      if (typeof current !== "string" || field.options.split(";").includes(current)) return field;
      return { ...field, options: [current, ...field.options.split(";")] };
    });
    const changeQuantization = (key: string, dtype: string) => {
      const next = { ...F.asObj(getAtPath(config, path)) };
      if (!dtype) {
        delete next[key];
        if (key === "model") delete next.apply_quantization;
      } else if (key === "model") {
        next.model = { dtype };
        next.apply_quantization = true;
      } else if (key === "kv_cache") next.kv_cache = { dtype, simulate: true };
      else next.training = dtype;
      if (Object.keys(next).length) onSetPath(path, next);
      else onDeletePath(path);
    };

    if (readOnly)
      return (
        <div className="wf-inspector-stack">
          <F.Header kind="model" />
          <F.Card title="Model and precision" specs={primaryFields} bind={bind} readOnly />
          <F.Card title="Sharding mesh">
            <F.ReadOnlyFields rows={[["Mesh", formatMesh(rawDims, axisNames)]]} />
          </F.Card>
          <F.Card title="Auxiliary models">
            <F.ReadOnlyFields
              rows={AUX_ROLES.map(([key, label]) => [label, F.strVal(F.asObj(config[key]).name_or_path)] as const)}
            />
          </F.Card>
          <F.Card title="Quantization">
            <F.ReadOnlyFields
              rows={controls.map(
                ({ label, custom, value }) =>
                  [label, custom ? `Custom settings${value ? ` (${value})` : ""}, see the YAML` : value] as const,
              )}
            />
          </F.Card>
        </div>
      );

    return (
      <div className="wf-inspector-stack">
        <F.Header kind="model" />
        <F.Card title="Model and precision" specs={primaryFields} bind={bind} />
        <F.Card title="Sharding mesh" hint="Use -1 on one axis to fill all remaining visible chips.">
          <div className="wf-axis-grid">{AXIS_NAMES.map(axisCell)}</div>
        </F.Card>
        <F.Card title="Auxiliary models">
          <div className="wf-aux-list">{AUX_ROLES.map(auxRow)}</div>
        </F.Card>
        <F.Card
          title="Quantization"
          hint="Weight presets apply on load. KV simulation is for compatible transformer caches only, not paged serving or storage savings. Edit custom settings in YAML."
        >
          <div className="form-col">
            {controls.map(({ key, label, options, custom, unavailable, value }) => (
              // D19: short selects stay 240px; the KV select can read "Disabled (incompatible cache)", so it is wide.
              <label key={key} className={key === "kv_cache" ? "field" : "field field-short"}>
                <span>
                  {label}
                  {key === "kv_cache" && " (simulation only)"}
                </span>
                <select
                  aria-label={label}
                  disabled={custom || (unavailable && !value)}
                  value={custom ? "manual" : value}
                  onChange={(e) => changeQuantization(key, e.target.value)}
                >
                  {custom && <option value="manual">Manual YAML{value && ` (${value})`}</option>}
                  <option value="">{unavailable ? "Disabled (incompatible cache)" : "Disabled"}</option>
                  {options.map((dtype) => (
                    <option key={dtype} disabled={unavailable} value={dtype}>
                      {dtype}
                    </option>
                  ))}
                </select>
              </label>
            ))}
          </div>
        </F.Card>
        {allItems.length > 0 && (
          <F.ParamDrawer title={drawerTitle} ph={drawerPh} items={allItems} limit={40} bind={bind} />
        )}
      </div>
    );
  }

  // focusSection === "data"
  const rawInf = F.asObj(config.mixture).informs;
  const informs = Array.isArray(rawInf) ? (rawInf as Array<Record<string, unknown>>) : [];
  const envs = (catalog.environments?.registered ?? []).flatMap((e) => {
    const id = catalogEntryId(e);
    return id ? [{ id, label: catalogEntrySummary(e) }] : [];
  });
  const boundHooks = runtime.python_hooks.filter(
    (h) => h.enabled && ["reward_func", "env_factory", "data_transform"].includes(h.target),
  );
  const setInforms = (next: Array<Record<string, unknown>>) => onSetPath(["mixture", "informs"], next);
  const envFields = F.fields(ENV_TABLE, { "trainer.environment": { list: ["wf-env-presets", envs] } });
  const addInform = () =>
    setInforms([...informs, { type: "huggingface", data_files: "", split: "train", content_field: "messages" }]);
  const informRow = (inform: Record<string, unknown>, idx: number) => {
    const n = idx + 1;
    const infBind = F.objBinding(inform, (p) => setInforms(informs.map((it, i) => (i === idx ? { ...it, ...p } : it))));
    const rm = () => setInforms(informs.filter((_, i) => i !== idx));
    return (
      <div key={idx} className="wf-inline-composer">
        <div className="wf-section-head-row">
          <strong>Source {n}</strong>
          {!readOnly && <F.RemoveBtn label={`Remove dataset source ${n}`} onClick={rm} />}
        </div>
        <F.FieldGrid readOnly={readOnly} bind={infBind} specs={F.fields(INFORM_TPL.replaceAll("{n}", String(n)))} />
      </div>
    );
  };
  const addBtn = !readOnly && <F.Btn icon={Plus} size={12} v="mini" onClick={addInform} label="Add dataset" />;
  const hookChips = boundHooks.map((h) => [h.id, `${h.target}: ${h.label}`] as const);

  return (
    <div className="wf-inspector-stack">
      <F.Header kind="data" />
      <F.Card title={`Dataset sources (${informs.length})`} action={addBtn}>
        {informs.length === 0 ? (
          <p className="field-hint">
            {readOnly
              ? "No dataset sources."
              : "No dataset sources configured yet. Add a Hugging Face, Parquet, JSON, or CSV source."}
          </p>
        ) : (
          <div className="wf-item-list">{informs.map(informRow)}</div>
        )}
        <F.FieldGrid specs={DATA_FLAGS} bind={bind} readOnly={readOnly} />
      </F.Card>
      <F.Card title="RL and AgentFlow environment" specs={envFields} bind={bind} readOnly={readOnly}>
        {hookChips.length > 0 && (
          <div className="wf-bound-hooks-note">
            <strong>Python hooks wired here:</strong>
            <F.ChipList pillClass="wf-pill-hook" readOnly items={hookChips} />
          </div>
        )}
      </F.Card>
    </div>
  );
}
