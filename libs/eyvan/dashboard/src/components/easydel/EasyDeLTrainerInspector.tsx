// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertTriangle, Flame, LoaderCircle, SlidersHorizontal } from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import type {
  EasyDeLCatalogResponse,
  EasyDeLFieldSchema,
  EasyDeLRuntimeSpec,
  EasyDeLTrainerSchemaResponse,
} from "../../types";

export interface EasyDeLTrainerInspectorProps {
  config: Record<string, unknown>;
  runtime: EasyDeLRuntimeSpec;
  catalog: EasyDeLCatalogResponse;
  loadTrainerSchema?: (trainerId: string, signal?: AbortSignal) => Promise<EasyDeLTrainerSchemaResponse>;
  onSetPath: (path: Array<string | number>, value: unknown) => void;
  onDeletePath: (path: Array<string | number>) => void;
  readOnly?: boolean;
}

const BUILTIN_OPTIMIZERS = ["adamw", "lion", "rmsprop", "adafactor", "muon", "kron", "mars", "soap"];
const SCHEDULERS = ["cosine", "linear", "none"];
const RL_IS_MODES = [
  "",
  "none",
  "token_icepop",
  "token_kpop",
  "sequence_icepop",
  "sequence_kpop",
  "token_ratio",
  "sequence_ratio",
];

function asObj(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
}

function numOrEmpty(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value) ? String(value) : "";
}

function strOrEmpty(value: unknown): string {
  return typeof value === "string" ? value : value === null || value === undefined ? "" : String(value);
}

export function EasyDeLTrainerInspector({
  config,
  runtime,
  catalog,
  loadTrainerSchema,
  onSetPath,
  onDeletePath,
  readOnly = false,
}: EasyDeLTrainerInspectorProps) {
  const trainer = asObj(config.trainer);
  const trainerType = strOrEmpty(trainer.trainer_type || "sft");

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [search, setSearch] = useState("");
  const [schema, setSchema] = useState<EasyDeLTrainerSchemaResponse | null>(null);
  const [loadingSchema, setLoadingSchema] = useState(false);
  const [schemaError, setSchemaError] = useState<string | null>(null);

  useEffect(() => {
    if (!drawerOpen || !loadTrainerSchema || !trainerType) return;
    if (schema?.id === trainerType) return;
    const controller = new AbortController();
    setLoadingSchema(true);
    setSchemaError(null);
    loadTrainerSchema(trainerType, controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) setSchema(res);
      })
      .catch((err: unknown) => {
        if (!controller.signal.aborted) {
          setSchemaError(err instanceof Error ? err.message : "Failed to load trainer schema");
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingSchema(false);
      });
    return () => controller.abort();
  }, [drawerOpen, loadTrainerSchema, schema?.id, trainerType]);

  const trainersByFamily = useMemo(() => {
    const groups = new Map<string, Array<{ id: string; summary: string }>>();
    for (const item of catalog.trainers) {
      const fam = item.family || "other";
      groups.set(fam, [...(groups.get(fam) ?? []), { id: item.id, summary: item.summary }]);
    }
    return [...groups.entries()];
  }, [catalog.trainers]);

  const customOptHooks = runtime.python_hooks.filter((h) => h.enabled && h.target === "register_optimizer");
  const hasCustomOptSupport = customOptHooks.length > 0 || runtime.python_imports.length > 0;
  const currentFamily =
    catalog.trainers.find((t) => t.id === trainerType || t.elarge_trainer_type === trainerType)?.family ?? "sft";
  const isOnlineRl = currentFamily === "online_rl" || currentFamily === "agent_flow" || trainerType === "agent_flow";
  const isAgentFlow = trainerType === "agent_flow";
  const isPreference = currentFamily === "preference";
  const isDistillation = currentFamily === "distillation";

  // Live cross-field RL constraints
  const totalBatch = typeof trainer.total_batch_size === "number" ? trainer.total_batch_size : 32;
  const genBatch = typeof trainer.generation_batch_size === "number" ? trainer.generation_batch_size : null;
  const genBatchInvalid = genBatch !== null && totalBatch > 0 && genBatch % totalBatch !== 0;
  const numGenerations = typeof trainer.num_generations === "number" ? trainer.num_generations : 8;
  const dynSamplingInvalid = trainer.dynamic_sampling === true && numGenerations < 2;

  const filteredFields = useMemo<EasyDeLFieldSchema[]>(() => {
    if (!schema) return [];
    const q = search.trim().toLowerCase();
    if (!q) return schema.fields;
    return schema.fields.filter(
      (f) =>
        f.name.toLowerCase().includes(q) ||
        (f.help ?? "").toLowerCase().includes(q) ||
        (f.essential ?? "").toLowerCase().includes(q),
    );
  }, [schema, search]);

  const setNum = (field: string, raw: string) => {
    if (!raw.trim()) {
      onDeletePath(["trainer", field]);
      return;
    }
    const parsed = Number(raw);
    if (Number.isFinite(parsed)) onSetPath(["trainer", field], parsed);
  };

  return (
    <div className="wf-inspector-stack">
      <div className="wf-inspector-header">
        <span className="wf-inspector-icon wf-icon-flow">
          <Flame size={15} aria-hidden="true" />
        </span>
        <div>
          <h3>Trainer &amp; Algorithm</h3>
          <p>
            Focused essentials for {trainerType.toUpperCase()}, with full searchable access to all EasyDeL arguments.
          </p>
        </div>
      </div>

      <div className="wf-section-card">
        <div className="wf-section-title">Core Training Controls</div>
        <div className="form-grid form-grid-two">
          <label className="field">
            <span>Trainer algorithm</span>
            <select
              aria-label="Trainer algorithm"
              disabled={readOnly}
              value={trainerType}
              onChange={(e) => onSetPath(["trainer", "trainer_type"], e.target.value)}
            >
              {trainersByFamily.map(([family, items]) => (
                <optgroup key={family} label={family.replace("_", " ").toUpperCase()}>
                  {items.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.id} — {item.summary.slice(0, 42)}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </label>

          <label className="field">
            <span>Optimizer {hasCustomOptSupport ? "(custom enabled)" : ""}</span>
            <input
              aria-label="Trainer optimizer"
              list="wf-optimizer-options"
              disabled={readOnly}
              value={strOrEmpty(trainer.optimizer || "adamw")}
              onChange={(e) => onSetPath(["trainer", "optimizer"], e.target.value)}
              placeholder="adamw or custom registered name"
            />
            <datalist id="wf-optimizer-options">
              {BUILTIN_OPTIMIZERS.map((opt) => (
                <option key={opt} value={opt} />
              ))}
              {customOptHooks.map((hook) => (
                <option key={hook.id} value={hook.label.toLowerCase().replace(/[^a-z0-9_]+/g, "_")} />
              ))}
            </datalist>
            {customOptHooks.length > 0 && (
              <small className="field-hint">Custom hook active: {customOptHooks.map((h) => h.label).join(", ")}</small>
            )}
          </label>

          <label className="field">
            <span>Learning rate</span>
            <input
              aria-label="Learning rate"
              type="text"
              disabled={readOnly}
              value={trainer.learning_rate !== undefined ? String(trainer.learning_rate) : ""}
              onChange={(e) => setNum("learning_rate", e.target.value)}
              placeholder="2e-5"
            />
          </label>

          <label className="field">
            <span>Scheduler</span>
            <select
              aria-label="LR scheduler"
              disabled={readOnly}
              value={strOrEmpty(trainer.scheduler || "cosine")}
              onChange={(e) => onSetPath(["trainer", "scheduler"], e.target.value)}
            >
              {SCHEDULERS.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </label>

          <label className="field">
            <span>Global batch size (total_batch_size)</span>
            <input
              aria-label="Global batch size"
              type="number"
              min={1}
              disabled={readOnly}
              value={numOrEmpty(trainer.total_batch_size)}
              onChange={(e) => setNum("total_batch_size", e.target.value)}
              placeholder="32"
            />
          </label>

          <label className="field">
            <span>Gradient accumulation steps</span>
            <input
              aria-label="Gradient accumulation steps"
              type="number"
              min={1}
              disabled={readOnly}
              value={numOrEmpty(trainer.gradient_accumulation_steps)}
              onChange={(e) => setNum("gradient_accumulation_steps", e.target.value)}
              placeholder="1"
            />
          </label>

          <label className="field">
            <span>Max length</span>
            <input
              aria-label="Max length"
              type="number"
              min={128}
              disabled={readOnly}
              value={numOrEmpty(trainer.max_length)}
              onChange={(e) => setNum("max_length", e.target.value)}
              placeholder="4096"
            />
          </label>

          <label className="field">
            <span>Epochs / Max steps</span>
            <div className="wf-dual-input">
              <input
                aria-label="Train epochs"
                type="number"
                min={1}
                disabled={readOnly}
                value={numOrEmpty(trainer.num_train_epochs)}
                onChange={(e) => setNum("num_train_epochs", e.target.value)}
                placeholder="epochs"
              />
              <input
                aria-label="Max training steps"
                type="number"
                min={0}
                disabled={readOnly}
                value={numOrEmpty(trainer.max_training_steps)}
                onChange={(e) => setNum("max_training_steps", e.target.value)}
                placeholder="max_steps"
              />
            </div>
          </label>

          <label className="field">
            <span>Save directory (use gs:// for Spot)</span>
            <input
              aria-label="Save directory"
              disabled={readOnly}
              value={strOrEmpty(trainer.save_directory)}
              onChange={(e) => onSetPath(["trainer", "save_directory"], e.target.value)}
              placeholder="gs://my-bucket/checkpoints/run"
            />
          </label>

          <label className="field">
            <span>Save steps</span>
            <input
              aria-label="Save steps"
              type="number"
              min={1}
              disabled={readOnly}
              value={numOrEmpty(trainer.save_steps)}
              onChange={(e) => setNum("save_steps", e.target.value)}
              placeholder="250"
            />
          </label>
        </div>
      </div>

      {isPreference && (
        <div className="wf-section-card">
          <div className="wf-section-title">Preference Alignment Controls</div>
          <div className="form-grid form-grid-two">
            <label className="field">
              <span>Beta (KL temperature)</span>
              <input
                aria-label="Preference beta"
                type="number"
                step="0.01"
                disabled={readOnly}
                value={numOrEmpty(trainer.beta)}
                onChange={(e) => setNum("beta", e.target.value)}
              />
            </label>
            <label className="field">
              <span>Loss type</span>
              <input
                aria-label="Preference loss_type"
                disabled={readOnly}
                value={strOrEmpty(trainer.loss_type || "sigmoid")}
                onChange={(e) => onSetPath(["trainer", "loss_type"], e.target.value)}
              />
            </label>
            <label className="field">
              <span>Max prompt length</span>
              <input
                aria-label="Max prompt length"
                type="number"
                disabled={readOnly}
                value={numOrEmpty(trainer.max_prompt_length)}
                onChange={(e) => setNum("max_prompt_length", e.target.value)}
              />
            </label>
            <label className="checkbox-field">
              <input
                type="checkbox"
                disabled={readOnly}
                checked={Boolean(trainer.reference_free)}
                onChange={(e) => onSetPath(["trainer", "reference_free"], e.target.checked)}
              />
              <span>
                <strong>Reference-free</strong>
                <small>Skip frozen reference model forward pass.</small>
              </span>
            </label>
          </div>
        </div>
      )}

      {isOnlineRl && (
        <div className="wf-section-card">
          <div className="wf-section-title">Online RL / ORL Rollout Controls</div>
          {genBatchInvalid && (
            <div className="form-error" role="alert">
              <AlertTriangle size={14} aria-hidden="true" />
              generation_batch_size ({genBatch}) must be evenly divisible by total_batch_size ({totalBatch}).
            </div>
          )}
          {dynSamplingInvalid && (
            <div className="form-error" role="alert">
              <AlertTriangle size={14} aria-hidden="true" />
              dynamic_sampling requires num_generations &gt;= 2 (got {numGenerations}).
            </div>
          )}
          <div className="form-grid form-grid-two">
            <label className="field">
              <span>Group size (num_generations)</span>
              <input
                aria-label="num_generations"
                type="number"
                min={1}
                disabled={readOnly}
                value={numOrEmpty(trainer.num_generations)}
                onChange={(e) => setNum("num_generations", e.target.value)}
              />
            </label>
            <label className="field">
              <span>generation_batch_size</span>
              <input
                aria-label="generation_batch_size"
                type="number"
                min={1}
                disabled={readOnly}
                value={numOrEmpty(trainer.generation_batch_size)}
                onChange={(e) => setNum("generation_batch_size", e.target.value)}
                placeholder="Multiple of total_batch_size"
              />
            </label>
            <label className="field">
              <span>Importance sampling mode</span>
              <select
                aria-label="esurge_importance_sampling_mode"
                disabled={readOnly}
                value={strOrEmpty(trainer.esurge_importance_sampling_mode)}
                onChange={(e) =>
                  e.target.value
                    ? onSetPath(["trainer", "esurge_importance_sampling_mode"], e.target.value)
                    : onDeletePath(["trainer", "esurge_importance_sampling_mode"])
                }
              >
                {RL_IS_MODES.map((m) => (
                  <option key={m || "default"} value={m}>
                    {m || "Default"}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>Beta (KL penalty)</span>
              <input
                aria-label="RL beta"
                type="number"
                step="0.01"
                disabled={readOnly}
                value={numOrEmpty(trainer.beta)}
                onChange={(e) => setNum("beta", e.target.value)}
              />
            </label>
            <label className="field">
              <span>Max completion tokens</span>
              <input
                aria-label="Max completion length"
                type="number"
                min={64}
                disabled={readOnly}
                value={numOrEmpty(trainer.max_completion_length)}
                onChange={(e) => setNum("max_completion_length", e.target.value)}
              />
            </label>
            <label className="checkbox-field">
              <input
                type="checkbox"
                disabled={readOnly}
                checked={Boolean(trainer.dynamic_sampling)}
                onChange={(e) => onSetPath(["trainer", "dynamic_sampling"], e.target.checked)}
              />
              <span>
                <strong>Dynamic sampling</strong>
                <small>Filters zero-variance rollout groups (needs num_generations &gt;= 2).</small>
              </span>
            </label>
          </div>

          {isAgentFlow && (
            <div className="form-grid form-grid-two wf-sub-grid">
              <label className="field">
                <span>Base RL trainer</span>
                <select
                  aria-label="AgentFlow base_trainer_type"
                  disabled={readOnly}
                  value={strOrEmpty(trainer.base_trainer_type || "gspo")}
                  onChange={(e) => onSetPath(["trainer", "base_trainer_type"], e.target.value)}
                >
                  <option value="gspo">gspo</option>
                  <option value="grpo">grpo</option>
                  <option value="gfpo">gfpo</option>
                  <option value="rloo">rloo</option>
                  <option value="ppo">ppo</option>
                </select>
              </label>
              <label className="field">
                <span>Max turns</span>
                <input
                  aria-label="AgentFlow max_turns"
                  type="number"
                  min={1}
                  disabled={readOnly}
                  value={numOrEmpty(trainer.max_turns)}
                  onChange={(e) => setNum("max_turns", e.target.value)}
                />
              </label>
              <label className="field">
                <span>Context mode</span>
                <select
                  aria-label="AgentFlow context_mode"
                  disabled={readOnly}
                  value={strOrEmpty(trainer.context_mode || "chat")}
                  onChange={(e) => onSetPath(["trainer", "context_mode"], e.target.value)}
                >
                  <option value="chat">chat</option>
                  <option value="append">append</option>
                  <option value="sliding">sliding</option>
                </select>
              </label>
              <label className="field">
                <span>Reward mode</span>
                <select
                  aria-label="AgentFlow reward_mode"
                  disabled={readOnly}
                  value={strOrEmpty(trainer.reward_mode || "final")}
                  onChange={(e) => onSetPath(["trainer", "reward_mode"], e.target.value)}
                >
                  <option value="final">final</option>
                  <option value="per_turn">per_turn</option>
                  <option value="cumulative">cumulative</option>
                </select>
              </label>
            </div>
          )}
        </div>
      )}

      {isDistillation && (
        <div className="wf-section-card">
          <div className="wf-section-title">Distillation Controls</div>
          <div className="form-grid form-grid-two">
            <label className="field">
              <span>Temperature</span>
              <input
                aria-label="Distillation temperature"
                type="number"
                step="0.1"
                disabled={readOnly}
                value={numOrEmpty(trainer.temperature)}
                onChange={(e) => setNum("temperature", e.target.value)}
              />
            </label>
            <label className="field">
              <span>Alpha (teacher mix)</span>
              <input
                aria-label="Distillation alpha"
                type="number"
                step="0.05"
                disabled={readOnly}
                value={numOrEmpty(trainer.alpha)}
                onChange={(e) => setNum("alpha", e.target.value)}
              />
            </label>
          </div>
        </div>
      )}

      <div className="wf-section-card">
        <button
          type="button"
          className="wf-drawer-toggle"
          aria-expanded={drawerOpen}
          onClick={() => setDrawerOpen((v) => !v)}
        >
          <SlidersHorizontal size={13} aria-hidden="true" />
          All Trainer Arguments {schema ? `(${schema.total_fields})` : "(searchable)"}
        </button>

        {drawerOpen && (
          <div className="wf-drawer-body" data-testid="all-trainer-params-drawer">
            <input
              type="search"
              className="wf-drawer-search"
              placeholder={`Search all ${trainerType} arguments…`}
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            {loadingSchema && (
              <div className="wf-muted-row">
                <LoaderCircle size={13} className="spin" aria-hidden="true" /> Loading {trainerType} schema…
              </div>
            )}
            {schemaError && <div className="form-error">{schemaError}</div>}
            {schema && (
              <div className="wf-param-list">
                {filteredFields.slice(0, 60).map((field) => {
                  const val = trainer[field.name];
                  const isBool = field.type.toLowerCase().includes("bool");
                  return (
                    <div key={field.name} className="wf-param-row">
                      <div>
                        <code>{field.name}</code>
                        <small className="wf-param-type">{field.type}</small>
                        {(field.essential || field.help) && (
                          <div className="wf-param-help">{field.essential || field.help}</div>
                        )}
                      </div>
                      {isBool ? (
                        <input
                          type="checkbox"
                          disabled={readOnly}
                          checked={val === undefined ? Boolean(field.default) : Boolean(val)}
                          onChange={(e) => onSetPath(["trainer", field.name], e.target.checked)}
                        />
                      ) : field.choices && field.choices.length > 0 && !field.choices_allow_list ? (
                        <select
                          disabled={readOnly}
                          value={val === undefined ? "" : String(val)}
                          onChange={(e) =>
                            e.target.value
                              ? onSetPath(["trainer", field.name], e.target.value)
                              : onDeletePath(["trainer", field.name])
                          }
                        >
                          <option value="">Default ({String(field.default ?? "unset")})</option>
                          {field.choices.map((c) => (
                            <option key={String(c)} value={String(c)}>
                              {String(c)}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <input
                          disabled={readOnly}
                          value={val === undefined ? "" : typeof val === "string" ? val : JSON.stringify(val)}
                          placeholder={field.default !== undefined ? String(field.default) : "unset"}
                          onChange={(e) => {
                            const raw = e.target.value.trim();
                            if (!raw) {
                              onDeletePath(["trainer", field.name]);
                              return;
                            }
                            if (field.type.includes("int") || field.type.includes("float")) {
                              const parsed = Number(raw);
                              if (Number.isFinite(parsed)) {
                                onSetPath(["trainer", field.name], parsed);
                                return;
                              }
                            }
                            onSetPath(["trainer", field.name], raw);
                          }}
                        />
                      )}
                    </div>
                  );
                })}
                {filteredFields.length === 0 && (
                  <p className="field-hint">No trainer arguments match &ldquo;{search}&rdquo;.</p>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
