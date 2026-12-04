// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Boxes, Database, Plus, SlidersHorizontal, Trash2 } from "lucide-react";
import { useState } from "react";

import type { EasyDeLCatalogResponse, EasyDeLRuntimeSpec } from "../../types";
import { catalogEntryId, catalogEntrySummary, getAtPath } from "./yamlSync";

export interface EasyDeLModelAndDataInspectorProps {
  focusSection: "model" | "data";
  config: Record<string, unknown>;
  runtime: EasyDeLRuntimeSpec;
  catalog: EasyDeLCatalogResponse;
  onSetPath: (path: Array<string | number>, value: unknown) => void;
  onDeletePath: (path: Array<string | number>) => void;
  readOnly?: boolean;
}

const AUX_ROLES = [
  { key: "reference_model", label: "Reference Model", hint: "Frozen reference policy for DPO / GRPO / PPO" },
  { key: "reward_model", label: "Reward Model", hint: "Neural reward model for RL rollouts" },
  { key: "teacher_model", label: "Teacher Model", hint: "Teacher for Distillation / GKD / On-Policy Distillation" },
  { key: "target_model", label: "Target Model", hint: "Target model for Speculative Decoding" },
] as const;

const AXIS_NAMES = ["pp", "dp", "fsdp", "ep", "tp", "sp"] as const;

function asObj(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
}

function strVal(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : value === null || value === undefined ? fallback : String(value);
}

export function EasyDeLModelAndDataInspector({
  focusSection,
  config,
  runtime,
  catalog,
  onSetPath,
  onDeletePath,
  readOnly = false,
}: EasyDeLModelAndDataInspectorProps) {
  const [showAllModelParams, setShowAllModelParams] = useState(false);
  const [paramSearch, setParamSearch] = useState("");

  if (focusSection === "model") {
    const model = asObj(config.model);
    const loader = asObj(config.loader);
    const sharding = asObj(config.sharding);
    const baseValues = asObj(getAtPath(config, ["base_config", "values"]));
    const quant = asObj(config.quantization);
    const quantModel = asObj(quant.model);
    const quantKv = asObj(quant.kv_cache);
    const quantTrain = asObj(quant.training);
    const axisDims = Array.isArray(sharding.axis_dims)
      ? (sharding.axis_dims as number[]).slice(0, 6)
      : [1, 1, -1, 1, 1, 1];
    while (axisDims.length < 6) axisDims.push(1);

    const schemaSections = catalog.elarge_schema?.sections ?? {};
    const searchableModelFields = [
      ...Object.entries(schemaSections.model?.fields ?? {}).map(([name, meta]) => ({ section: "model", name, meta })),
      ...Object.entries(schemaSections.loader?.fields ?? {}).map(([name, meta]) => ({ section: "loader", name, meta })),
      ...Object.entries(schemaSections.sharding?.fields ?? {}).map(([name, meta]) => ({
        section: "sharding",
        name,
        meta,
      })),
      ...Object.entries(schemaSections.quantization?.fields ?? {}).map(([name, meta]) => ({
        section: "quantization",
        name,
        meta,
      })),
    ].filter(
      (item) =>
        !paramSearch.trim() ||
        item.name.toLowerCase().includes(paramSearch.toLowerCase()) ||
        item.section.includes(paramSearch.toLowerCase()),
    );

    return (
      <div className="wf-inspector-stack">
        <div className="wf-inspector-header">
          <span className="wf-inspector-icon wf-icon-model">
            <Boxes size={15} aria-hidden="true" />
          </span>
          <div>
            <h3>Model, Sharding &amp; Quantization</h3>
            <p>Primary checkpoint, precision triple, 6-axis mesh, auxiliary roles, and PTQ/QAT settings.</p>
          </div>
        </div>

        <div className="wf-section-card">
          <div className="wf-section-title">Primary Model &amp; Precision</div>
          <div className="form-grid form-grid-two">
            <label className="field field-wide">
              <span>Model name_or_path (HF ID or gs:// checkpoint)</span>
              <input
                aria-label="Model name_or_path"
                disabled={readOnly}
                value={strVal(model.name_or_path)}
                onChange={(e) => onSetPath(["model", "name_or_path"], e.target.value)}
                placeholder="Qwen/Qwen3-8B or gs://bucket/checkpoint"
              />
            </label>
            <label className="field">
              <span>Task</span>
              <select
                aria-label="Model task"
                disabled={readOnly}
                value={strVal(model.task, "causal-language-model")}
                onChange={(e) => onSetPath(["model", "task"], e.target.value)}
              >
                <option value="causal-language-model">causal-language-model</option>
                <option value="sequence-classification">sequence-classification</option>
                <option value="image-text-to-text">image-text-to-text</option>
                <option value="speech-sequence-to-sequence">speech-sequence-to-sequence</option>
                <option value="auto-bind">auto-bind</option>
              </select>
            </label>
            <label className="field">
              <span>Tokenizer (optional override)</span>
              <input
                aria-label="Tokenizer override"
                disabled={readOnly}
                value={strVal(model.tokenizer)}
                onChange={(e) =>
                  e.target.value.trim()
                    ? onSetPath(["model", "tokenizer"], e.target.value.trim())
                    : onDeletePath(["model", "tokenizer"])
                }
                placeholder="Defaults to model.name_or_path"
              />
            </label>
            <label className="field">
              <span>Compute dtype</span>
              <select
                aria-label="Compute dtype"
                disabled={readOnly}
                value={strVal(loader.dtype, "bf16")}
                onChange={(e) => onSetPath(["loader", "dtype"], e.target.value)}
              >
                <option value="bf16">bf16</option>
                <option value="fp16">fp16</option>
                <option value="fp32">fp32</option>
              </select>
            </label>
            <label className="field">
              <span>Param dtype</span>
              <select
                aria-label="Param dtype"
                disabled={readOnly}
                value={strVal(loader.param_dtype, "bf16")}
                onChange={(e) => onSetPath(["loader", "param_dtype"], e.target.value)}
              >
                <option value="bf16">bf16</option>
                <option value="fp32">fp32</option>
                <option value="fp16">fp16</option>
              </select>
            </label>
            <label className="field">
              <span>Attention mechanism</span>
              <select
                aria-label="Attention mechanism"
                disabled={readOnly}
                value={strVal(baseValues.attn_mechanism, "auto")}
                onChange={(e) => onSetPath(["base_config", "values", "attn_mechanism"], e.target.value)}
              >
                <option value="auto">auto</option>
                <option value="flash_attn2">flash_attn2</option>
                <option value="ring">ring</option>
                <option value="ragged_page_attention_v3">ragged_page_attention_v3</option>
                <option value="sdpa">sdpa</option>
                <option value="vanilla">vanilla</option>
              </select>
            </label>
            <label className="field">
              <span>Gradient checkpointing</span>
              <select
                aria-label="Gradient checkpointing"
                disabled={readOnly}
                value={strVal(baseValues.gradient_checkpointing, "nothing_saveable")}
                onChange={(e) => onSetPath(["base_config", "values", "gradient_checkpointing"], e.target.value)}
              >
                <option value="nothing_saveable">nothing_saveable</option>
                <option value="dots_saveable">dots_saveable</option>
                <option value="checkpoint_dots">checkpoint_dots</option>
                <option value="none">none</option>
              </select>
            </label>
          </div>
        </div>

        <div className="wf-section-card">
          <div className="wf-section-title">6-Axis Sharding Mesh (pp · dp · fsdp · ep · tp · sp)</div>
          <small className="field-hint">Use -1 on one axis to fill all remaining visible chips.</small>
          <div className="wf-axis-grid">
            {AXIS_NAMES.map((axis, idx) => (
              <label key={axis} className="wf-axis-cell">
                <span>{axis}</span>
                <input
                  aria-label={`Sharding axis ${axis}`}
                  type="number"
                  min={-1}
                  disabled={readOnly}
                  value={axisDims[idx]}
                  onChange={(e) => {
                    const next = [...axisDims];
                    const parsed = Number.parseInt(e.target.value, 10);
                    next[idx] = Number.isFinite(parsed) ? parsed : 1;
                    onSetPath(["sharding", "axis_dims"], next);
                  }}
                />
              </label>
            ))}
          </div>
        </div>

        <div className="wf-section-card">
          <div className="wf-section-title">Auxiliary Model Roles</div>
          <div className="wf-aux-list">
            {AUX_ROLES.map((role) => {
              const roleBlock = asObj(config[role.key]);
              const enabled = Boolean(roleBlock.name_or_path);
              return (
                <div key={role.key} className="wf-aux-row">
                  <div className="wf-section-head-row">
                    <div>
                      <strong>{role.label}</strong>
                      <small className="field-hint"> · {role.hint}</small>
                    </div>
                    {!readOnly && (
                      <button
                        type="button"
                        className="button button-secondary wf-mini-btn"
                        onClick={() => {
                          if (enabled) {
                            onDeletePath([role.key]);
                          } else {
                            onSetPath([role.key], {
                              name_or_path: strVal(model.name_or_path, "Qwen/Qwen3-8B"),
                              task: role.key === "reward_model" ? "sequence-classification" : "causal-language-model",
                            });
                          }
                        }}
                      >
                        {enabled ? "Remove" : "+ Attach"}
                      </button>
                    )}
                  </div>
                  {enabled && (
                    <div className="form-grid form-grid-two">
                      <label className="field field-wide">
                        <span>{role.label} name_or_path</span>
                        <input
                          aria-label={`${role.label} name_or_path`}
                          disabled={readOnly}
                          value={strVal(roleBlock.name_or_path)}
                          onChange={(e) => onSetPath([role.key, "name_or_path"], e.target.value)}
                        />
                      </label>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <div className="wf-section-card">
          <div className="wf-section-title">Quantization (PTQ / TurboQuant KV / QAT)</div>
          <div className="form-grid form-grid-two">
            <label className="field">
              <span>Model weight quantization</span>
              <select
                aria-label="Model weight quantization"
                disabled={readOnly}
                value={strVal(quantModel.quant_type, "")}
                onChange={(e) =>
                  e.target.value
                    ? onSetPath(["quantization", "model", "quant_type"], e.target.value)
                    : onDeletePath(["quantization", "model"])
                }
              >
                <option value="">Disabled (full precision)</option>
                <option value="nf4">NF4 (4-bit)</option>
                <option value="affine">Affine (4/8-bit)</option>
                <option value="mxfp4">MXFP4</option>
                <option value="mxfp8">MXFP8</option>
                <option value="nvfp8">NVFP8</option>
              </select>
            </label>
            <label className="field">
              <span>KV Cache quantization</span>
              <select
                aria-label="KV cache quantization"
                disabled={readOnly}
                value={strVal(quantKv.quant_type, "")}
                onChange={(e) =>
                  e.target.value
                    ? onSetPath(["quantization", "kv_cache", "quant_type"], e.target.value)
                    : onDeletePath(["quantization", "kv_cache"])
                }
              >
                <option value="">Disabled</option>
                <option value="turboquant">TurboQuant</option>
                <option value="fp8">FP8</option>
                <option value="int8">INT8</option>
              </select>
            </label>
            <label className="checkbox-field field-wide">
              <input
                type="checkbox"
                disabled={readOnly}
                checked={Boolean(quantTrain.enabled)}
                onChange={(e) =>
                  e.target.checked
                    ? onSetPath(["quantization", "training", "enabled"], true)
                    : onDeletePath(["quantization", "training"])
                }
              />
              <span>
                <strong>Enable QAT / Quantized Training rules</strong>
                <small>Applies SpectraX quantization rules before state creation.</small>
              </span>
            </label>
          </div>
        </div>

        {searchableModelFields.length > 0 && (
          <div className="wf-section-card">
            <button
              type="button"
              className="wf-drawer-toggle"
              aria-expanded={showAllModelParams}
              onClick={() => setShowAllModelParams((v) => !v)}
            >
              <SlidersHorizontal size={13} aria-hidden="true" />
              All Model / Loader / Sharding Parameters ({searchableModelFields.length})
            </button>
            {showAllModelParams && (
              <div className="wf-drawer-body">
                <input
                  type="search"
                  className="wf-drawer-search"
                  placeholder="Search model, loader, sharding, quantization fields…"
                  value={paramSearch}
                  onChange={(e) => setParamSearch(e.target.value)}
                />
                <div className="wf-param-list">
                  {searchableModelFields.slice(0, 40).map((item) => {
                    const current = getAtPath(config, [item.section, item.name]);
                    return (
                      <div key={`${item.section}.${item.name}`} className="wf-param-row">
                        <div>
                          <code>
                            {item.section}.{item.name}
                          </code>
                          {item.meta?.type && <small className="wf-param-type">{item.meta.type}</small>}
                        </div>
                        <input
                          disabled={readOnly}
                          value={
                            current === undefined ? "" : typeof current === "string" ? current : JSON.stringify(current)
                          }
                          placeholder={item.meta?.default !== undefined ? String(item.meta.default) : "unset"}
                          onChange={(e) => {
                            const raw = e.target.value.trim();
                            if (!raw) {
                              onDeletePath([item.section, item.name]);
                              return;
                            }
                            if (raw === "true") onSetPath([item.section, item.name], true);
                            else if (raw === "false") onSetPath([item.section, item.name], false);
                            else if (/^-?\d+(\.\d+)?$/.test(raw)) onSetPath([item.section, item.name], Number(raw));
                            else onSetPath([item.section, item.name], raw);
                          }}
                        />
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    );
  }

  // focusSection === "data"
  const mixture = asObj(config.mixture);
  const informs = Array.isArray(mixture.informs) ? (mixture.informs as Array<Record<string, unknown>>) : [];
  const trainer = asObj(config.trainer);
  const registeredEnvs = (catalog.environments?.registered ?? [])
    .map((e) => ({ id: catalogEntryId(e), summary: catalogEntrySummary(e) }))
    .filter((e) => Boolean(e.id));
  const boundHooks = runtime.python_hooks.filter(
    (h) => h.enabled && (h.target === "reward_func" || h.target === "env_factory" || h.target === "data_transform"),
  );

  const updateInform = (idx: number, key: string, value: string) => {
    const next = informs.map((item, i) => (i === idx ? { ...item, [key]: value } : item));
    onSetPath(["mixture", "informs"], next);
  };

  const addInform = () => {
    onSetPath(
      ["mixture", "informs"],
      [...informs, { type: "huggingface", data_files: "", split: "train", content_field: "messages" }],
    );
  };

  const removeInform = (idx: number) => {
    onSetPath(
      ["mixture", "informs"],
      informs.filter((_, i) => i !== idx),
    );
  };

  return (
    <div className="wf-inspector-stack">
      <div className="wf-inspector-header">
        <span className="wf-inspector-icon wf-icon-hook">
          <Database size={15} aria-hidden="true" />
        </span>
        <div>
          <h3>Data Mixture &amp; RL Environments</h3>
          <p>EasyData dataset sources, sequence packing, and Online RL / AgentFlow environments.</p>
        </div>
      </div>

      <div className="wf-section-card">
        <div className="wf-section-head-row">
          <div className="wf-section-title">Dataset Sources ({informs.length})</div>
          {!readOnly && (
            <button type="button" className="button button-secondary wf-mini-btn" onClick={addInform}>
              <Plus size={12} aria-hidden="true" />
              Add dataset
            </button>
          )}
        </div>

        {informs.length === 0 ? (
          <p className="field-hint">
            No dataset sources configured yet. Add a Hugging Face, Parquet, JSON, or CSV source.
          </p>
        ) : (
          <div className="wf-item-list">
            {informs.map((inform, idx) => (
              <div key={idx} className="wf-inline-composer">
                <div className="wf-section-head-row">
                  <strong>Source #{idx + 1}</strong>
                  {!readOnly && (
                    <button
                      type="button"
                      className="icon-button icon-button-small"
                      aria-label={`Remove dataset source ${idx + 1}`}
                      onClick={() => removeInform(idx)}
                    >
                      <Trash2 size={13} />
                    </button>
                  )}
                </div>
                <div className="form-grid form-grid-two">
                  <label className="field">
                    <span>Type</span>
                    <select
                      aria-label={`Dataset ${idx + 1} type`}
                      disabled={readOnly}
                      value={strVal(inform.type, "huggingface")}
                      onChange={(e) => updateInform(idx, "type", e.target.value)}
                    >
                      <option value="huggingface">huggingface</option>
                      <option value="parquet">parquet</option>
                      <option value="json">json</option>
                      <option value="csv">csv</option>
                    </select>
                  </label>
                  <label className="field">
                    <span>Split</span>
                    <input
                      aria-label={`Dataset ${idx + 1} split`}
                      disabled={readOnly}
                      value={strVal(inform.split, "train")}
                      onChange={(e) => updateInform(idx, "split", e.target.value)}
                    />
                  </label>
                  <label className="field field-wide">
                    <span>data_files (HF repo ID or gs:// / local path)</span>
                    <input
                      aria-label={`Dataset ${idx + 1} data_files`}
                      disabled={readOnly}
                      value={strVal(inform.data_files)}
                      onChange={(e) => updateInform(idx, "data_files", e.target.value)}
                      placeholder="trl-lib/Capybara or gs://bucket/train/*.parquet"
                    />
                  </label>
                  <label className="field field-wide">
                    <span>content_field</span>
                    <input
                      aria-label={`Dataset ${idx + 1} content_field`}
                      disabled={readOnly}
                      value={strVal(inform.content_field)}
                      onChange={(e) => updateInform(idx, "content_field", e.target.value)}
                      placeholder="messages, text, or prompt"
                    />
                  </label>
                </div>
              </div>
            ))}
          </div>
        )}

        <div className="form-grid form-grid-two">
          <label className="checkbox-field">
            <input
              type="checkbox"
              disabled={readOnly}
              checked={Boolean(mixture.pack_tokens)}
              onChange={(e) => onSetPath(["mixture", "pack_tokens"], e.target.checked)}
            />
            <span>
              <strong>Sequence packing (pack_tokens)</strong>
              <small>Packs short examples tightly to maximize TPU/GPU utilization.</small>
            </span>
          </label>
          <label className="checkbox-field">
            <input
              type="checkbox"
              disabled={readOnly}
              checked={Boolean(mixture.use_sharded_source)}
              onChange={(e) => onSetPath(["mixture", "use_sharded_source"], e.target.checked)}
            />
            <span>
              <strong>Sharded streaming source</strong>
              <small>Stream large Parquet datasets with row-group shuffling.</small>
            </span>
          </label>
        </div>
      </div>

      <div className="wf-section-card">
        <div className="wf-section-title">RL &amp; AgentFlow Environment</div>
        <div className="form-grid form-grid-two">
          <label className="field">
            <span>Environment preset</span>
            <input
              aria-label="RL environment"
              list="wf-env-presets"
              disabled={readOnly}
              value={strVal(trainer.environment)}
              onChange={(e) =>
                e.target.value.trim()
                  ? onSetPath(["trainer", "environment"], e.target.value.trim())
                  : onDeletePath(["trainer", "environment"])
              }
              placeholder="math_verify, python_tir, swe_repo…"
            />
            <datalist id="wf-env-presets">
              {registeredEnvs.map((env) => (
                <option key={env.id} value={env.id} label={env.summary} />
              ))}
            </datalist>
          </label>
          <label className="field">
            <span>Environment backend</span>
            <select
              aria-label="Environment backend"
              disabled={readOnly}
              value={strVal(trainer.environment_backend, "")}
              onChange={(e) =>
                e.target.value
                  ? onSetPath(["trainer", "environment_backend"], e.target.value)
                  : onDeletePath(["trainer", "environment_backend"])
              }
            >
              <option value="">Default / auto</option>
              <option value="local">local</option>
              <option value="kiri">kiri</option>
              <option value="docker">docker</option>
              <option value="auto">auto</option>
            </select>
          </label>
          <label className="field field-wide">
            <span>PrimeHub environments (comma-separated, optional)</span>
            <input
              aria-label="PrimeHub environments"
              disabled={readOnly}
              value={Array.isArray(trainer.prime_hub_envs) ? (trainer.prime_hub_envs as string[]).join(", ") : ""}
              onChange={(e) => {
                const items = e.target.value
                  .split(",")
                  .map((s) => s.trim())
                  .filter(Boolean);
                if (items.length > 0) onSetPath(["trainer", "prime_hub_envs"], items);
                else onDeletePath(["trainer", "prime_hub_envs"]);
              }}
              placeholder="primeintellect/math-python"
            />
          </label>
        </div>

        {boundHooks.length > 0 && (
          <div className="wf-bound-hooks-note">
            <strong>Python hooks wired here:</strong>
            <div className="wf-chip-row">
              {boundHooks.map((h) => (
                <span key={h.id} className="wf-pill wf-pill-hook">
                  {h.target}: {h.label}
                </span>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
