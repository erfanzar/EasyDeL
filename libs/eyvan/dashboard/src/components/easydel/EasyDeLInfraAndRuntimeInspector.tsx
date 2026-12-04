// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertTriangle, Cpu, KeyRound, Plus, Rocket, Trash2 } from "lucide-react";
import { useMemo, useState } from "react";

import type {
  AvailableShape,
  EasyDeLCatalogResponse,
  PriorityBand,
  WorkflowHardwareTemplate,
  WorkflowTrackingTemplate,
  WorkflowVisibility,
} from "../../types";
import {
  BUILTIN_EASYDEL_BENCHMARKS,
  catalogEntryId,
  catalogEntrySummary,
  getAtPath,
  inferShapeChips,
} from "./yamlSync";

export interface EasyDeLInfraAndRuntimeInspectorProps {
  focusSection: "stage2" | "infra";
  config: Record<string, unknown>;
  catalog: EasyDeLCatalogResponse;
  shapes: AvailableShape[];
  hardware: WorkflowHardwareTemplate;
  tracking: WorkflowTrackingTemplate;
  environment: Record<string, string>;
  secretMounts: Record<string, string>;
  onSetPath: (path: Array<string | number>, value: unknown) => void;
  onDeletePath: (path: Array<string | number>) => void;
  onChangeHardware: (next: WorkflowHardwareTemplate) => void;
  onChangeTracking: (next: WorkflowTrackingTemplate) => void;
  onChangeEnvironment: (next: Record<string, string>) => void;
  onChangeSecretMounts: (next: Record<string, string>) => void;
  readOnly?: boolean;
}

const COMMON_SECRETS = ["HF_TOKEN", "WANDB_API_KEY", "GH_TOKEN", "PRIME_API_KEY"];

function asObj(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
}

function strVal(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : value === null || value === undefined ? fallback : String(value);
}

export function EasyDeLInfraAndRuntimeInspector({
  focusSection,
  config,
  catalog,
  shapes,
  hardware,
  tracking,
  environment,
  secretMounts,
  onSetPath,
  onDeletePath,
  onChangeHardware,
  onChangeTracking,
  onChangeEnvironment,
  onChangeSecretMounts,
  readOnly = false,
}: EasyDeLInfraAndRuntimeInspectorProps) {
  const [envKeyDraft, setEnvKeyDraft] = useState("");
  const [envValDraft, setEnvValDraft] = useState("");
  const [secretNameDraft, setSecretNameDraft] = useState("");
  const [secretUriDraft, setSecretUriDraft] = useState("");
  const [evalCategoryFilter, setEvalCategoryFilter] = useState<string>("all");
  const [customEvalTaskDraft, setCustomEvalTaskDraft] = useState("");

  const offers = useMemo(() => {
    const grouped = new Map<string, AvailableShape[]>();
    for (const pool of shapes) {
      const key = `${pool.fleet}/${pool.shape}`;
      grouped.set(key, [...(grouped.get(key) ?? []), pool]);
    }
    return [...grouped.entries()].sort(([a], [b]) => a.localeCompare(b));
  }, [shapes]);

  const selectedOfferKey = hardware.fleet && hardware.shape ? `${hardware.fleet}/${hardware.shape}` : "";
  const chosenPools = offers.find(([k]) => k === selectedOfferKey)?.[1] ?? [];
  const zones = [...new Set(chosenPools.map((p) => p.zone).filter((z): z is string => Boolean(z)))].sort();

  const totalChips = inferShapeChips(hardware.shape, hardware.pods);
  const shardingDims = Array.isArray(getAtPath(config, ["sharding", "axis_dims"]))
    ? (getAtPath(config, ["sharding", "axis_dims"]) as number[])
    : null;
  const shardingMismatch = useMemo(() => {
    if (!totalChips || !shardingDims || shardingDims.length === 0) return null;
    const positiveProduct = shardingDims.reduce((acc, d) => (typeof d === "number" && d > 0 ? acc * d : acc), 1);
    const hasAuto = shardingDims.some((d) => d === -1);
    if (hasAuto) {
      return totalChips % positiveProduct !== 0
        ? `Fixed sharding axes multiply to ${positiveProduct}, which does not evenly divide ${totalChips} chips.`
        : null;
    }
    return positiveProduct !== totalChips
      ? `Sharding axes multiply to ${positiveProduct}, but ${hardware.shape} × ${hardware.pods} provides ${totalChips} chips.`
      : null;
  }, [hardware.pods, hardware.shape, shardingDims, totalChips]);

  if (focusSection === "stage2") {
    const esurgeRuntime = asObj(getAtPath(config, ["esurge", "runtime"]));
    const esurgeCache = asObj(getAtPath(config, ["esurge", "cache"]));
    const esurgeParsing = asObj(getAtPath(config, ["esurge", "parsing"]));
    const evalCfg = asObj(config.eval);
    const actions = Array.isArray(config.actions) ? (config.actions as unknown[]) : [];
    const serveActionIdx = actions.findIndex(
      (a) =>
        typeof a === "object" &&
        a !== null &&
        ("serve" in (a as Record<string, unknown>) || "serve_replica" in (a as Record<string, unknown>)),
    );
    const serveParams =
      serveActionIdx >= 0
        ? asObj(
            (actions[serveActionIdx] as Record<string, unknown>).serve ??
              (actions[serveActionIdx] as Record<string, unknown>).serve_replica,
          )
        : {};
    const hasDeprecatedToolParser = Boolean(serveParams.tool_parser_name);
    const catalogBenchmarks =
      catalog.benchmarks && catalog.benchmarks.length > 0 ? catalog.benchmarks : BUILTIN_EASYDEL_BENCHMARKS;
    const evalActionIdx = actions.findIndex(
      (a) => typeof a === "object" && a !== null && "eval" in (a as Record<string, unknown>),
    );
    const evalActionObj = evalActionIdx >= 0 ? asObj((actions[evalActionIdx] as Record<string, unknown>).eval) : {};
    const rawEvalTasks = evalActionObj.tasks;
    const selectedEvalTasks: string[] = Array.isArray(rawEvalTasks)
      ? rawEvalTasks.map((t) => String(t).trim()).filter(Boolean)
      : typeof rawEvalTasks === "string" && rawEvalTasks.trim()
        ? [rawEvalTasks.trim()]
        : [];
    const selectedTaskSet = new Set(selectedEvalTasks);

    const setEvalTasks = (nextTasks: string[]) => {
      if (evalActionIdx >= 0) {
        onSetPath(["actions", evalActionIdx, "eval", "tasks"], nextTasks);
      } else {
        onSetPath(["actions"], [...actions, { eval: { tasks: nextTasks, use_eyvan_track: true } }]);
      }
    };

    const toggleEvalTask = (taskId: string) => {
      if (readOnly) return;
      if (selectedTaskSet.has(taskId)) {
        setEvalTasks(selectedEvalTasks.filter((t) => t !== taskId));
      } else {
        setEvalTasks([...selectedEvalTasks, taskId]);
      }
    };

    const addCustomEvalTask = () => {
      const cleaned = customEvalTaskDraft.trim();
      if (!cleaned || readOnly) return;
      if (!selectedTaskSet.has(cleaned)) setEvalTasks([...selectedEvalTasks, cleaned]);
      setCustomEvalTaskDraft("");
    };

    const visibleCatalogBenchmarks =
      evalCategoryFilter === "all"
        ? catalogBenchmarks
        : catalogBenchmarks.filter((b) => b.category === evalCategoryFilter);

    return (
      <div className="wf-inspector-stack">
        <div className="wf-inspector-header">
          <span className="wf-inspector-icon wf-icon-flow">
            <Rocket size={15} aria-hidden="true" />
          </span>
          <div>
            <h3>Eval, eSurge Serving &amp; Actions</h3>
            <p>Configure eSurge runtime/cache/parsers, benchmark evaluation tasks, and pipeline actions.</p>
          </div>
        </div>

        {hasDeprecatedToolParser && (
          <div className="form-error" role="alert">
            <AlertTriangle size={14} aria-hidden="true" />
            <code>serve.tool_parser_name</code> is deprecated. Set <code>esurge.parsing.tool_parser</code> below
            instead.
          </div>
        )}

        <div className="wf-section-card">
          <div className="wf-section-title">eSurge Engine &amp; Parsers</div>
          <div className="form-grid form-grid-two">
            <label className="field">
              <span>max_model_len</span>
              <input
                aria-label="eSurge max_model_len"
                type="number"
                disabled={readOnly}
                value={esurgeRuntime.max_model_len !== undefined ? String(esurgeRuntime.max_model_len) : ""}
                onChange={(e) =>
                  e.target.value
                    ? onSetPath(["esurge", "runtime", "max_model_len"], Number(e.target.value))
                    : onDeletePath(["esurge", "runtime", "max_model_len"])
                }
                placeholder="8192"
              />
            </label>
            <label className="field">
              <span>max_num_seqs</span>
              <input
                aria-label="eSurge max_num_seqs"
                type="number"
                disabled={readOnly}
                value={esurgeRuntime.max_num_seqs !== undefined ? String(esurgeRuntime.max_num_seqs) : ""}
                onChange={(e) =>
                  e.target.value
                    ? onSetPath(["esurge", "runtime", "max_num_seqs"], Number(e.target.value))
                    : onDeletePath(["esurge", "runtime", "max_num_seqs"])
                }
                placeholder="128"
              />
            </label>
            <label className="field">
              <span>HBM utilization</span>
              <input
                aria-label="eSurge hbm_utilization"
                type="number"
                step="0.05"
                min="0.1"
                max="0.98"
                disabled={readOnly}
                value={esurgeCache.hbm_utilization !== undefined ? String(esurgeCache.hbm_utilization) : ""}
                onChange={(e) =>
                  e.target.value
                    ? onSetPath(["esurge", "cache", "hbm_utilization"], Number(e.target.value))
                    : onDeletePath(["esurge", "cache", "hbm_utilization"])
                }
                placeholder="0.85"
              />
            </label>
            <label className="field">
              <span>Page size</span>
              <input
                aria-label="eSurge page_size"
                type="number"
                disabled={readOnly}
                value={esurgeCache.page_size !== undefined ? String(esurgeCache.page_size) : ""}
                onChange={(e) =>
                  e.target.value
                    ? onSetPath(["esurge", "cache", "page_size"], Number(e.target.value))
                    : onDeletePath(["esurge", "cache", "page_size"])
                }
                placeholder="128"
              />
            </label>
            <label className="field">
              <span>Tool parser</span>
              <select
                aria-label="eSurge tool_parser"
                disabled={readOnly}
                value={strVal(esurgeParsing.tool_parser)}
                onChange={(e) =>
                  e.target.value
                    ? onSetPath(["esurge", "parsing", "tool_parser"], e.target.value)
                    : onDeletePath(["esurge", "parsing", "tool_parser"])
                }
              >
                <option value="">None</option>
                {(catalog.tool_parsers ?? []).map((p) => {
                  const id = catalogEntryId(p);
                  if (!id) return null;
                  const summary = catalogEntrySummary(p);
                  return (
                    <option key={id} value={id} title={summary}>
                      {summary ? `${id} — ${summary.slice(0, 48)}` : id}
                    </option>
                  );
                })}
              </select>
            </label>
            <label className="field">
              <span>Reasoning parser</span>
              <select
                aria-label="eSurge reasoning_parser"
                disabled={readOnly}
                value={strVal(esurgeParsing.reasoning_parser)}
                onChange={(e) =>
                  e.target.value
                    ? onSetPath(["esurge", "parsing", "reasoning_parser"], e.target.value)
                    : onDeletePath(["esurge", "parsing", "reasoning_parser"])
                }
              >
                <option value="">None</option>
                {(catalog.reasoning_parsers ?? []).map((p) => {
                  const id = catalogEntryId(p);
                  if (!id) return null;
                  const summary = catalogEntrySummary(p);
                  return (
                    <option key={id} value={id} title={summary}>
                      {summary ? `${id} — ${summary.slice(0, 48)}` : id}
                    </option>
                  );
                })}
              </select>
            </label>
            <label className="checkbox-field field-wide">
              <input
                type="checkbox"
                disabled={readOnly}
                checked={esurgeCache.enable_prefix_caching !== false}
                onChange={(e) => onSetPath(["esurge", "cache", "enable_prefix_caching"], e.target.checked)}
              />
              <span>
                <strong>Prefix caching</strong>
                <small>Reuses KV blocks across shared system prompts and multi-turn rollouts.</small>
              </span>
            </label>
          </div>
        </div>

        <div className="wf-section-card">
          <div className="wf-section-title">
            Evaluation Benchmarks &amp; Settings ({selectedEvalTasks.length} selected)
          </div>
          <div className="wf-chip-row">
            {(
              [
                ["all", "All"],
                ["math", "Math"],
                ["science", "Science"],
                ["coding", "Coding"],
                ["agentic", "Agentic"],
                ["lm_eval", "lm-eval"],
              ] as const
            ).map(([cat, label]) => (
              <button
                key={cat}
                type="button"
                className={`wf-pill wf-pill-clickable${evalCategoryFilter === cat ? " wf-pill-model" : ""}`}
                onClick={() => setEvalCategoryFilter(cat)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="wf-chip-row" aria-label="Official EasyDeL benchmarks">
            {visibleCatalogBenchmarks.map((bench) => {
              const active = selectedTaskSet.has(bench.id);
              return (
                <button
                  key={bench.id}
                  type="button"
                  disabled={readOnly}
                  className={`wf-pill wf-pill-clickable${active ? " wf-pill-hook" : ""}`}
                  title={`${bench.display_name}: ${bench.description}`}
                  onClick={() => toggleEvalTask(bench.id)}
                >
                  {active ? "✓ " : "+ "}
                  {bench.display_name}
                </button>
              );
            })}
          </div>
          {!readOnly && (
            <div className="wf-inline-add-row">
              <input
                aria-label="Custom lm-eval task"
                value={customEvalTaskDraft}
                onChange={(e) => setCustomEvalTaskDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    addCustomEvalTask();
                  }
                }}
                placeholder="Add custom lm-eval task (e.g. minerva_math)…"
              />
              <button
                type="button"
                className="button button-secondary button-small"
                onClick={addCustomEvalTask}
                disabled={!customEvalTaskDraft.trim()}
              >
                <Plus size={12} aria-hidden="true" /> Add task
              </button>
            </div>
          )}
          <div className="form-grid form-grid-two">
            <label className="field">
              <span>max_tokens</span>
              <input
                aria-label="Eval max_tokens"
                type="number"
                disabled={readOnly}
                value={evalCfg.max_tokens !== undefined ? String(evalCfg.max_tokens) : ""}
                onChange={(e) =>
                  e.target.value
                    ? onSetPath(["eval", "max_tokens"], Number(e.target.value))
                    : onDeletePath(["eval", "max_tokens"])
                }
                placeholder="32768"
              />
            </label>
            <label className="field">
              <span>max_new_tokens</span>
              <input
                aria-label="Eval max_new_tokens"
                type="number"
                disabled={readOnly}
                value={evalCfg.max_new_tokens !== undefined ? String(evalCfg.max_new_tokens) : ""}
                onChange={(e) =>
                  e.target.value
                    ? onSetPath(["eval", "max_new_tokens"], Number(e.target.value))
                    : onDeletePath(["eval", "max_new_tokens"])
                }
                placeholder="2048"
              />
            </label>
            <label className="field">
              <span>Reasoning effort</span>
              <select
                aria-label="Eval reasoning_effort"
                disabled={readOnly}
                value={strVal(evalCfg.reasoning_effort)}
                onChange={(e) =>
                  e.target.value
                    ? onSetPath(["eval", "reasoning_effort"], e.target.value)
                    : onDeletePath(["eval", "reasoning_effort"])
                }
              >
                <option value="">Default</option>
                <option value="low">low</option>
                <option value="medium">medium</option>
                <option value="high">high</option>
                <option value="xhigh">xhigh</option>
              </select>
            </label>
            <label className="field">
              <span>Samples (k)</span>
              <input
                aria-label="Eval k"
                type="number"
                min={1}
                disabled={readOnly}
                value={evalCfg.k !== undefined ? String(evalCfg.k) : ""}
                onChange={(e) =>
                  e.target.value ? onSetPath(["eval", "k"], Number(e.target.value)) : onDeletePath(["eval", "k"])
                }
                placeholder="auto"
              />
            </label>
            <label className="field">
              <span>Temperature</span>
              <input
                aria-label="Eval temperature"
                type="number"
                step="0.05"
                disabled={readOnly}
                value={evalCfg.temperature !== undefined ? String(evalCfg.temperature) : ""}
                onChange={(e) =>
                  e.target.value !== ""
                    ? onSetPath(["eval", "temperature"], Number(e.target.value))
                    : onDeletePath(["eval", "temperature"])
                }
                placeholder="0.6"
              />
            </label>
            <label className="field">
              <span>Concurrency</span>
              <input
                aria-label="Eval concurrency"
                type="number"
                min={1}
                disabled={readOnly}
                value={evalCfg.concurrency !== undefined ? String(evalCfg.concurrency) : ""}
                onChange={(e) =>
                  e.target.value
                    ? onSetPath(["eval", "concurrency"], Number(e.target.value))
                    : onDeletePath(["eval", "concurrency"])
                }
                placeholder="32"
              />
            </label>
            <label className="checkbox-field field-wide">
              <input
                type="checkbox"
                disabled={readOnly}
                checked={evalCfg.use_eyvan_track !== false}
                onChange={(e) => onSetPath(["eval", "use_eyvan_track"], e.target.checked)}
              />
              <span>
                <strong>Stream live metrics to Eyvan Tracker</strong>
                <small>Publish per-benchmark progress, pass@k, avg@k, and tok/s live to Eyvan Evaluations.</small>
              </span>
            </label>
            <label className="checkbox-field field-wide">
              <input
                type="checkbox"
                disabled={readOnly}
                checked={Boolean(evalCfg.apply_chat_template)}
                onChange={(e) => onSetPath(["eval", "apply_chat_template"], e.target.checked)}
              />
              <span>
                <strong>Apply chat template</strong>
                <small>Format evaluation prompts with the tokenizer&apos;s chat template.</small>
              </span>
            </label>
          </div>
        </div>

        <div className="wf-section-card">
          <div className="wf-section-title">Ordered Pipeline Actions ({actions.length})</div>
          <div className="wf-chip-row">
            {actions.map((act, idx) => {
              const label =
                typeof act === "string"
                  ? act
                  : act && typeof act === "object"
                    ? (Object.keys(act as Record<string, unknown>)[0] ?? "action")
                    : "action";
              return (
                <span key={`${label}-${idx}`} className="wf-pill wf-pill-flow">
                  {idx + 1}. {label}
                  {!readOnly && (
                    <button
                      type="button"
                      className="wf-chip-x"
                      aria-label={`Remove action ${label}`}
                      onClick={() =>
                        onSetPath(
                          ["actions"],
                          actions.filter((_, i) => i !== idx),
                        )
                      }
                    >
                      ×
                    </button>
                  )}
                </span>
              );
            })}
          </div>
        </div>
      </div>
    );
  }

  // focusSection === "infra"
  const envEntries = Object.entries(environment);
  const secretEntries = Object.entries(secretMounts);

  const addEnv = () => {
    const key = envKeyDraft.trim();
    if (!key) return;
    onChangeEnvironment({ ...environment, [key]: envValDraft });
    setEnvKeyDraft("");
    setEnvValDraft("");
  };

  const addSecret = (presetKey?: string) => {
    const key = (presetKey ?? secretNameDraft).trim();
    const uri = secretUriDraft.trim() || `secret://${key.toLowerCase()}`;
    if (!key) return;
    onChangeSecretMounts({ ...secretMounts, [key]: uri });
    if (!presetKey) {
      setSecretNameDraft("");
      setSecretUriDraft("");
    }
  };

  return (
    <div className="wf-inspector-stack">
      <div className="wf-inspector-header">
        <span className="wf-inspector-icon wf-icon-infra">
          <Cpu size={15} aria-hidden="true" />
        </span>
        <div>
          <h3>Hardware, Telemetry &amp; Secrets</h3>
          <p>Fleet hardware shape, Spot checkpointing, Eyvan run tracking, and secret mounts.</p>
        </div>
      </div>

      {shardingMismatch && (
        <div className="form-error" role="alert">
          <AlertTriangle size={14} aria-hidden="true" />
          {shardingMismatch}
        </div>
      )}

      <div className="wf-section-card">
        <div className="wf-section-title">Hardware &amp; Scheduling</div>
        <div className="form-grid form-grid-two">
          <label className="field field-wide">
            <span>Fleet / Hardware shape</span>
            <select
              aria-label="Workflow hardware shape"
              disabled={readOnly}
              value={selectedOfferKey}
              onChange={(e) => {
                const [fleet, shape] = e.target.value.split("/", 2);
                onChangeHardware({
                  ...hardware,
                  fleet: fleet || null,
                  shape: shape || null,
                  zone: null,
                });
              }}
            >
              <option value="">Choose hardware (or set at launch time)</option>
              {offers.map(([key, pools]) => (
                <option key={key} value={key}>
                  {key} · {pools.length} pool{pools.length === 1 ? "" : "s"}
                </option>
              ))}
              {selectedOfferKey && !offers.some(([k]) => k === selectedOfferKey) && (
                <option value={selectedOfferKey}>{selectedOfferKey}</option>
              )}
            </select>
          </label>
          <label className="field">
            <span>Pods (slices)</span>
            <input
              aria-label="Workflow pods"
              type="number"
              min={1}
              max={256}
              disabled={readOnly}
              value={hardware.pods}
              onChange={(e) => onChangeHardware({ ...hardware, pods: Math.max(1, Number(e.target.value) || 1) })}
            />
          </label>
          <label className="field">
            <span>Zone</span>
            <select
              aria-label="Workflow zone"
              disabled={readOnly}
              value={hardware.zone ?? ""}
              onChange={(e) => onChangeHardware({ ...hardware, zone: e.target.value || null })}
            >
              <option value="">Wherever there is capacity</option>
              {zones.map((z) => (
                <option key={z} value={z}>
                  Pin to {z}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Priority band</span>
            <select
              aria-label="Workflow priority band"
              disabled={readOnly}
              value={hardware.priority_band}
              onChange={(e) => onChangeHardware({ ...hardware, priority_band: e.target.value as PriorityBand })}
            >
              <option value="production">Production</option>
              <option value="interactive">Interactive</option>
              <option value="batch">Batch</option>
            </select>
          </label>
          <label className="field">
            <span>Estimated duration (hours)</span>
            <input
              aria-label="Workflow estimated hours"
              type="number"
              min={0.25}
              step={0.25}
              disabled={readOnly}
              value={Math.round((hardware.estimated_duration_seconds / 3600) * 100) / 100}
              onChange={(e) =>
                onChangeHardware({
                  ...hardware,
                  estimated_duration_seconds: Math.max(60, Math.round((Number(e.target.value) || 1) * 3600)),
                })
              }
            />
          </label>
          <label className="checkbox-field field-wide">
            <input
              type="checkbox"
              disabled={readOnly}
              checked={hardware.checkpointable}
              onChange={(e) => onChangeHardware({ ...hardware, checkpointable: e.target.checked })}
            />
            <span>
              <strong>Spot checkpointing enabled</strong>
              <small>Preserve progress across Spot reclamations.</small>
            </span>
          </label>
          {hardware.checkpointable && (
            <>
              {(!hardware.checkpoint_hook?.trim() || !hardware.checkpoint_output_uri?.trim()) && (
                <div className="form-error field-wide" role="alert">
                  <AlertTriangle size={14} aria-hidden="true" />
                  Spot checkpointing requires both a checkpoint hook command and a durable checkpoint output URI.
                </div>
              )}
              <label className="field field-wide">
                <span>Checkpoint hook (required)</span>
                <input
                  aria-label="Workflow checkpoint hook"
                  disabled={readOnly}
                  required
                  value={hardware.checkpoint_hook ?? ""}
                  onChange={(e) => onChangeHardware({ ...hardware, checkpoint_hook: e.target.value || null })}
                  placeholder="python scripts/checkpoint.py"
                />
                <small className="field-hint">
                  Command executed on the cell before reclamation stops the workload.
                </small>
              </label>
              <label className="field">
                <span>Checkpoint output URI (required)</span>
                <input
                  aria-label="Workflow checkpoint output URI"
                  disabled={readOnly}
                  required
                  value={hardware.checkpoint_output_uri ?? ""}
                  onChange={(e) => onChangeHardware({ ...hardware, checkpoint_output_uri: e.target.value || null })}
                  placeholder="gs://my-bucket/checkpoints/run"
                />
                <small className="field-hint">Durable storage path the hook writes checkpoints to.</small>
              </label>
              <label className="field">
                <span>Checkpoint grace window (seconds, optional)</span>
                <input
                  aria-label="Workflow checkpoint grace seconds"
                  type="number"
                  min={0}
                  disabled={readOnly}
                  value={hardware.checkpoint_grace_seconds}
                  onChange={(e) =>
                    onChangeHardware({
                      ...hardware,
                      checkpoint_grace_seconds: Math.max(0, Number.parseInt(e.target.value, 10) || 0),
                    })
                  }
                  placeholder="0"
                />
                <small className="field-hint">
                  Seconds allowed for the hook before termination (0 = pool default).
                </small>
              </label>
            </>
          )}
        </div>
      </div>

      <div className="wf-section-card">
        <div className="wf-section-title">Eyvan Run Tracking</div>
        <div className="form-grid form-grid-two">
          <label className="checkbox-field field-wide">
            <input
              type="checkbox"
              disabled={readOnly}
              checked={tracking.auto_link_eyvan_track}
              onChange={(e) => onChangeTracking({ ...tracking, auto_link_eyvan_track: e.target.checked })}
            />
            <span>
              <strong>Auto-link eyvan-tracker runs</strong>
              <small>Injects workflow ID, version tags, and progress reporting automatically.</small>
            </span>
          </label>
          <label className="field">
            <span>Run group</span>
            <input
              aria-label="Tracking run group"
              disabled={readOnly}
              value={tracking.run_group ?? ""}
              onChange={(e) => onChangeTracking({ ...tracking, run_group: e.target.value.trim() || null })}
              placeholder="Defaults to workflow ID"
            />
          </label>
          <label className="field">
            <span>Run visibility</span>
            <select
              aria-label="Tracking run visibility"
              disabled={readOnly}
              value={tracking.run_visibility ?? ""}
              onChange={(e) =>
                onChangeTracking({
                  ...tracking,
                  run_visibility: (e.target.value || null) as WorkflowVisibility | null,
                })
              }
            >
              <option value="">Same as workflow</option>
              <option value="private">Private</option>
              <option value="shared">Shared</option>
              <option value="team">Team</option>
            </select>
          </label>
        </div>
      </div>

      <div className="wf-section-card">
        <div className="wf-section-title">
          <KeyRound size={13} aria-hidden="true" /> Secret Mounts ({secretEntries.length})
        </div>
        <small className="field-hint">
          Bind credentials as <code>secret://...</code> references — never paste raw API tokens into YAML or
          Environment.
        </small>
        {!readOnly && (
          <div className="wf-chip-row">
            {COMMON_SECRETS.filter((name) => !(name in secretMounts)).map((name) => (
              <button
                key={name}
                type="button"
                className="button button-secondary wf-mini-btn"
                onClick={() => addSecret(name)}
              >
                + {name}
              </button>
            ))}
          </div>
        )}
        {secretEntries.length > 0 && (
          <div className="wf-kv-list">
            {secretEntries.map(([name, uri]) => (
              <div key={name} className="wf-kv-row">
                <code className="wf-kv-key">{name}</code>
                <input
                  aria-label={`Secret mount ${name} URI`}
                  disabled={readOnly}
                  value={uri}
                  onChange={(e) => onChangeSecretMounts({ ...secretMounts, [name]: e.target.value })}
                />
                {!readOnly && (
                  <button
                    type="button"
                    className="icon-button icon-button-small"
                    aria-label={`Remove secret mount ${name}`}
                    onClick={() => {
                      const next = { ...secretMounts };
                      delete next[name];
                      onChangeSecretMounts(next);
                    }}
                  >
                    <Trash2 size={12} />
                  </button>
                )}
              </div>
            ))}
          </div>
        )}
        {!readOnly && (
          <div className="wf-inline-add-row">
            <input
              aria-label="New secret mount name"
              placeholder="HF_TOKEN"
              value={secretNameDraft}
              onChange={(e) => setSecretNameDraft(e.target.value)}
            />
            <input
              aria-label="New secret mount URI"
              placeholder="secret://hf_token"
              value={secretUriDraft}
              onChange={(e) => setSecretUriDraft(e.target.value)}
            />
            <button type="button" className="button button-secondary" onClick={() => addSecret()}>
              <Plus size={12} aria-hidden="true" />
              Mount
            </button>
          </div>
        )}
      </div>

      <div className="wf-section-card">
        <div className="wf-section-title">Plaintext Environment Variables ({envEntries.length})</div>
        {envEntries.length > 0 && (
          <div className="wf-kv-list">
            {envEntries.map(([k, v]) => (
              <div key={k} className="wf-kv-row">
                <code className="wf-kv-key">{k}</code>
                <input
                  aria-label={`Env ${k}`}
                  disabled={readOnly}
                  value={v}
                  onChange={(e) => onChangeEnvironment({ ...environment, [k]: e.target.value })}
                />
                {!readOnly && (
                  <button
                    type="button"
                    className="icon-button icon-button-small"
                    aria-label={`Remove env ${k}`}
                    onClick={() => {
                      const next = { ...environment };
                      delete next[k];
                      onChangeEnvironment(next);
                    }}
                  >
                    <Trash2 size={12} />
                  </button>
                )}
              </div>
            ))}
          </div>
        )}
        {!readOnly && (
          <div className="wf-inline-add-row">
            <input
              aria-label="New env name"
              placeholder="JAX_TRACEBACK_FILTERING"
              value={envKeyDraft}
              onChange={(e) => setEnvKeyDraft(e.target.value)}
            />
            <input
              aria-label="New env value"
              placeholder="off"
              value={envValDraft}
              onChange={(e) => setEnvValDraft(e.target.value)}
            />
            <button type="button" className="button button-secondary" onClick={addEnv}>
              <Plus size={12} aria-hidden="true" />
              Add
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
