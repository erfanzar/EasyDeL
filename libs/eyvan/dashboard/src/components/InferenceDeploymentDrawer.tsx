// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { FileCode2, LoaderCircle, Plus, Rocket, ShieldCheck, Trash2, Upload, X } from "lucide-react";
import { useEffect, useRef, useState, type ChangeEvent, type FormEvent } from "react";

import type {
  AvailableShape,
  EasyDeLRuntimeSpec,
  InferenceDeploymentCreateRequest,
  InferenceDeploymentRecord,
  InferenceDeploymentUpdateRequest,
  InferenceEngineKind,
} from "../types";
import { ErrorCard } from "./ErrorCard";
import { parseYamlDocument, serializeYaml } from "./easydel/yamlSync";
import { Field } from "./ui";

export interface InferenceDeploymentDraftPrefill {
  slug?: string;
  name?: string;
  description?: string;
  engine?: InferenceEngineKind;
  model?: string;
  servedModelName?: string;
  shape?: string;
  fleet?: string;
  maxModelLen?: number;
  maxNumSeqs?: number;
  hbmUtilization?: number;
  reasoningParser?: string;
  toolParser?: string;
  workflowId?: string;
  workflowVersion?: number | null;
  elargeConfig?: Record<string, unknown> | null;
  easydelRuntime?: EasyDeLRuntimeSpec | null;
  environment?: Record<string, string>;
  secretMounts?: Record<string, string>;
}

interface EnvFlagRow {
  id: number;
  key: string;
  value: string;
}

const ENV_KEY_PATTERN = /^[A-Za-z_][A-Za-z0-9_]*$/;

const CC_ENV_PRESETS: ReadonlyArray<{ label: string; entries: ReadonlyArray<readonly [string, string]> }> = [
  { label: "+ JAX CC Dir", entries: [["JAX_COMPILATION_CACHE_DIR", "gs://your-bucket/jax-cc"]] },
  {
    label: "+ JAX Persistent CC",
    entries: [
      ["JAX_ENABLE_COMPILATION_CACHE", "true"],
      ["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1"],
      ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0"],
      ["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all"],
    ],
  },
  {
    label: "+ eJKernel CC",
    entries: [
      ["EASYDEL_CACHE_COMPILES", "1"],
      ["EJKERNEL_COMPILE_CACHE_DIR", "/mnt/cc/ejit"],
      ["EJKERNEL_PERSISTENT_CACHE_DIR", "/mnt/cc/ejkernel"],
    ],
  },
  { label: "+ XLA_FLAGS", entries: [["XLA_FLAGS", ""]] },
  { label: "+ LIBTPU_INIT_ARGS", entries: [["LIBTPU_INIT_ARGS", ""]] },
  {
    label: "+ HF Cache",
    entries: [
      ["HF_HOME", "/mnt/hf-cache"],
      ["HF_HUB_ENABLE_HF_TRANSFER", "1"],
    ],
  },
];

const objOrNull = (v: unknown): Record<string, unknown> | null =>
  v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;

function extractModelFromElarge(doc: Record<string, unknown>): string | null {
  const root = objOrNull(doc.config) ?? objOrNull(doc.elarge_model) ?? objOrNull(doc.elm) ?? doc;
  const raw = objOrNull(root.model)?.name_or_path;
  return typeof raw === "string" && raw.trim() ? raw.trim() : null;
}

export interface InferenceDeploymentDrawerProps {
  open: boolean;
  editing?: InferenceDeploymentRecord | null;
  prefill?: InferenceDeploymentDraftPrefill | null;
  shapes: AvailableShape[];
  onClose: () => void;
  onCreate: (input: InferenceDeploymentCreateRequest) => Promise<void>;
  onUpdate?: (deploymentId: string, patch: InferenceDeploymentUpdateRequest) => Promise<void>;
}

const slugify = (raw: string) =>
  raw
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);
const parseCsv = (raw: string) =>
  raw
    .split(",")
    .map((i) => i.trim())
    .filter(Boolean);
const parseOptNum = (raw: string, int: boolean) => {
  const t = raw.trim();
  if (!t) return undefined;
  const n = int ? Number.parseInt(t, 10) : Number.parseFloat(t);
  return Number.isFinite(n) ? n : undefined;
};

interface FormState {
  name: string;
  slug: string;
  slugEdited: boolean;
  description: string;
  engine: InferenceEngineKind;
  model: string;
  servedModelName: string;
  aliasesCsv: string;
  port: string;
  maxModelLen: string;
  maxNumSeqs: string;
  hbmUtilization: string;
  compilationCacheUri: string;
  reasoningParser: string;
  toolParser: string;
  commandOverride: string;
  elargeYamlText: string;
  shape: string;
  fleet: string;
  zonesCsv: string;
  capacityClass: "spot" | "on_demand";
  spotStrict: boolean;
  raceWidth: string;
  autoscaleEnabled: boolean;
  minReplicas: string;
  targetReplicas: string;
  maxReplicas: string;
  hotStandby: string;
  softOverlapPct: string;
  maxSoftOverlapS: string;
  drainTimeoutS: string;
  queueThreshold: string;
  kvScaleUp: string;
  idleScaleZeroS: string;
  customApiKey: string;
}

function buildFormState(
  editing: InferenceDeploymentRecord | null,
  prefill: InferenceDeploymentDraftPrefill | null,
  shapes: AvailableShape[],
): FormState {
  if (editing) {
    const { engine_spec: e, capacity_policy: c, drain_policy: d, autoscale_policy: a } = editing;
    return {
      name: editing.name,
      slug: editing.slug,
      slugEdited: true,
      description: editing.description,
      engine: e.engine,
      model: e.model,
      servedModelName: e.served_model_name ?? "",
      aliasesCsv: e.model_aliases.join(", "),
      port: String(e.port),
      maxModelLen: e.max_model_len ? String(e.max_model_len) : "",
      maxNumSeqs: e.max_num_seqs ? String(e.max_num_seqs) : "",
      hbmUtilization: e.hbm_utilization ? String(e.hbm_utilization) : "",
      compilationCacheUri: e.compilation_cache_uri ?? "",
      reasoningParser: e.reasoning_parser ?? "",
      toolParser: e.tool_parser ?? "",
      commandOverride: e.command_override ?? "",
      elargeYamlText: e.elarge_config ? serializeYaml(e.elarge_config) : "",
      shape: c.shape,
      fleet: c.fleet ?? "",
      zonesCsv: c.zones.join(", "),
      capacityClass: c.capacity_class === "on_demand" ? "on_demand" : "spot",
      spotStrict: c.spot_strict,
      raceWidth: String(c.multi_zone_race_width),
      autoscaleEnabled: a.enabled,
      minReplicas: String(a.min_replicas),
      targetReplicas: String(editing.desired_replicas),
      maxReplicas: String(a.max_replicas),
      hotStandby: String(d.hot_standby_replicas),
      softOverlapPct: String(Math.round(d.soft_overlap_fraction * 100)),
      maxSoftOverlapS: String(d.max_soft_overlap_s),
      drainTimeoutS: String(d.drain_timeout_s),
      queueThreshold: String(a.scale_up_queue_threshold),
      kvScaleUp: String(a.scale_up_kv_utilization),
      idleScaleZeroS: String(a.idle_scale_to_zero_s),
      customApiKey: "",
    };
  }
  const baseName = prefill?.name ?? "";
  return {
    name: baseName,
    slug: prefill?.slug ?? slugify(baseName),
    slugEdited: Boolean(prefill?.slug),
    description: prefill?.description ?? "",
    engine: prefill?.engine ?? "esurge",
    model: prefill?.model ?? "",
    servedModelName: prefill?.servedModelName ?? "",
    aliasesCsv: "",
    port: "8001",
    maxModelLen: prefill?.maxModelLen ? String(prefill.maxModelLen) : "131072",
    maxNumSeqs: prefill?.maxNumSeqs ? String(prefill.maxNumSeqs) : "16",
    hbmUtilization: prefill?.hbmUtilization ? String(prefill.hbmUtilization) : "0.92",
    compilationCacheUri: "",
    reasoningParser: prefill?.reasoningParser ?? "",
    toolParser: prefill?.toolParser ?? "",
    commandOverride: "",
    elargeYamlText: prefill?.elargeConfig ? serializeYaml(prefill.elargeConfig) : "",
    shape: prefill?.shape ?? shapes[0]?.shape ?? "v6e-8",
    fleet: prefill?.fleet ?? "",
    zonesCsv: "us-central2-b, us-east5-b, europe-west4-a",
    capacityClass: "spot",
    spotStrict: true,
    raceWidth: "3",
    autoscaleEnabled: true,
    minReplicas: "1",
    targetReplicas: "2",
    maxReplicas: "8",
    hotStandby: "0",
    softOverlapPct: "50",
    maxSoftOverlapS: "180",
    drainTimeoutS: "120",
    queueThreshold: "4",
    kvScaleUp: "0.80",
    idleScaleZeroS: "900",
    customApiKey: "",
  };
}

export function InferenceDeploymentDrawer({
  open,
  editing = null,
  prefill = null,
  shapes,
  onClose,
  onCreate,
  onUpdate,
}: InferenceDeploymentDrawerProps) {
  const isEdit = editing !== null;
  const [f, setF] = useState<FormState>(() => buildFormState(editing, prefill, shapes));
  const [envRows, setEnvRows] = useState<EnvFlagRow[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const nextRowIdRef = useRef(1);
  const yamlFileInputRef = useRef<HTMLInputElement | null>(null);
  const allocRowId = () => nextRowIdRef.current++;

  useEffect(() => {
    if (!open) return;
    setError(null);
    setF(buildFormState(editing, prefill, shapes));
    const rec = editing ? editing.engine_spec.environment : prefill?.environment;
    setEnvRows(rec ? Object.entries(rec).map(([key, value]) => ({ id: allocRowId(), key, value })) : []);
  }, [editing, open, prefill, shapes]);

  if (!open) return null;

  const set = <K extends keyof FormState>(key: K, value: FormState[K]) => setF((cur) => ({ ...cur, [key]: value }));
  const uniqueShapes = Array.from(new Set([f.shape, "v6e-8", "v5p-8", "v5e-8", ...shapes.map((s) => s.shape)])).filter(
    Boolean,
  );
  const parsedElarge = f.engine === "esurge" && f.elargeYamlText.trim() ? parseYamlDocument(f.elargeYamlText) : null;
  const elargeYamlError = parsedElarge?.error ? `Line ${parsedElarge.error.line}: ${parsedElarge.error.message}` : null;

  const handleGenerateStarterElarge = () => {
    const starter: Record<string, unknown> = {
      config: {
        model: { name_or_path: f.model.trim() || "Qwen/Qwen3-8B" },
        loader: { dtype: "bfloat16", param_dtype: "bfloat16" },
        sharding: { axis_dims: [1, 1, 1, 1, -1, 1], axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"] },
        esurge: {
          runtime: {
            max_model_len: parseOptNum(f.maxModelLen, true) ?? 131072,
            max_num_seqs: parseOptNum(f.maxNumSeqs, true) ?? 16,
            ...(f.servedModelName.trim() ? { esurge_name: f.servedModelName.trim() } : {}),
          },
          cache: { hbm_utilization: parseOptNum(f.hbmUtilization, false) ?? 0.92, enable_prefix_caching: true },
          ...(f.reasoningParser.trim() || f.toolParser.trim()
            ? {
                parsing: {
                  ...(f.reasoningParser.trim() ? { reasoning_parser: f.reasoningParser.trim() } : {}),
                  ...(f.toolParser.trim() ? { tool_parser: f.toolParser.trim() } : {}),
                },
              }
            : {}),
        },
      },
      actions: [{ serve: { host: "0.0.0.0", port: Number.parseInt(f.port, 10) || 8001 } }],
    };
    set("elargeYamlText", serializeYaml(starter));
  };

  const handleUploadElargeYaml = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    const text = await file.text();
    set("elargeYamlText", text);
    const parsed = parseYamlDocument(text);
    const inferred = parsed.value ? extractModelFromElarge(parsed.value) : null;
    if (inferred && !f.model.trim()) set("model", inferred);
  };

  const handleApplyEnvPreset = (entries: ReadonlyArray<readonly [string, string]>) => {
    setEnvRows((prev) => {
      const existing = new Set(prev.map((r) => r.key.trim()).filter(Boolean));
      const added = entries.filter(([k]) => !existing.has(k)).map(([key, value]) => ({ id: allocRowId(), key, value }));
      return added.length ? [...prev, ...added] : prev;
    });
  };

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setError(null);
    let elargeConfig: Record<string, unknown> | undefined;
    if (f.engine === "esurge" && f.elargeYamlText.trim()) {
      const parsed = parseYamlDocument(f.elargeYamlText);
      if (parsed.error || !parsed.value) {
        return setError(
          `Invalid eLarge YAML${parsed.error ? ` (line ${parsed.error.line}): ${parsed.error.message}` : ": must be a mapping"}.`,
        );
      }
      elargeConfig = parsed.value;
    }
    const cleanModel = f.model.trim() || (elargeConfig ? extractModelFromElarge(elargeConfig) : null) || "";
    const cleanName = f.name.trim();
    const cleanSlug = f.slug.trim().toLowerCase();
    if (
      !cleanName ||
      (!cleanModel && !prefill?.workflowId && !editing?.engine_spec.workflow_id) ||
      (!isEdit && !cleanSlug)
    ) {
      return setError("Name, slug, and model ID (or an eLarge config with model.name_or_path) are required.");
    }
    const environment: Record<string, string> = {};
    for (const row of envRows) {
      const k = row.key.trim();
      if (!k && !row.value.trim()) continue;
      if (!ENV_KEY_PATTERN.test(k)) {
        return setError(`Invalid OS environment variable name "${k}". Use letters, digits, and underscores only.`);
      }
      environment[k] = row.value;
    }
    const minRep = Number.parseInt(f.minReplicas, 10) || 0;
    const targetRep = Number.parseInt(f.targetReplicas, 10) || 0;
    const maxRep = Math.max(1, Number.parseInt(f.maxReplicas, 10) || 1);
    if (minRep > maxRep || targetRep < minRep || targetRep > maxRep) {
      return setError("Ensure 0 <= min replicas <= target replicas <= max replicas.");
    }

    const preservedSecrets = prefill?.secretMounts ?? editing?.engine_spec.secret_mounts;
    const common = {
      name: cleanName,
      description: f.description.trim(),
      engine_spec: {
        engine: f.engine,
        model: cleanModel,
        served_model_name: f.servedModelName.trim() || undefined,
        model_aliases: parseCsv(f.aliasesCsv),
        port: Number.parseInt(f.port, 10) || 8001,
        max_model_len: parseOptNum(f.maxModelLen, true),
        max_num_seqs: parseOptNum(f.maxNumSeqs, true),
        hbm_utilization: parseOptNum(f.hbmUtilization, false),
        compilation_cache_uri: f.compilationCacheUri.trim() || undefined,
        reasoning_parser: f.reasoningParser.trim() || undefined,
        tool_parser: f.toolParser.trim() || undefined,
        command_override: f.commandOverride.trim() || undefined,
        workflow_id: prefill?.workflowId ?? editing?.engine_spec.workflow_id ?? undefined,
        workflow_version: prefill?.workflowVersion ?? editing?.engine_spec.workflow_version ?? undefined,
        elarge_config: elargeConfig ?? null,
        easydel_runtime:
          f.engine === "esurge" ? (prefill?.easydelRuntime ?? editing?.engine_spec.easydel_runtime ?? null) : null,
        environment,
        ...(preservedSecrets && Object.keys(preservedSecrets).length > 0 ? { secret_mounts: preservedSecrets } : {}),
      },
      capacity_policy: {
        fleet: f.fleet.trim() || undefined,
        shape: f.shape.trim() || "v6e-8",
        zones: parseCsv(f.zonesCsv),
        capacity_class: f.capacityClass,
        spot_strict: f.spotStrict,
        multi_zone_race_width: Math.max(1, Number.parseInt(f.raceWidth, 10) || 3),
      },
      drain_policy: {
        soft_overlap_fraction: Math.min(0.9, Math.max(0, (Number.parseFloat(f.softOverlapPct) || 50) / 100)),
        max_soft_overlap_s: Math.max(0, Number.parseInt(f.maxSoftOverlapS, 10) || 180),
        drain_timeout_s: Math.max(5, Number.parseInt(f.drainTimeoutS, 10) || 120),
        hot_standby_replicas: Math.max(0, Number.parseInt(f.hotStandby, 10) || 0),
      },
      autoscale_policy: {
        enabled: f.autoscaleEnabled,
        min_replicas: minRep,
        target_replicas: targetRep,
        max_replicas: maxRep,
        scale_up_queue_threshold: Math.max(1, Number.parseInt(f.queueThreshold, 10) || 4),
        scale_up_kv_utilization: Math.min(0.99, Math.max(0.1, Number.parseFloat(f.kvScaleUp) || 0.8)),
        idle_scale_to_zero_s: Math.max(30, Number.parseInt(f.idleScaleZeroS, 10) || 900),
      },
    };

    setBusy(true);
    try {
      if (isEdit && editing && onUpdate) await onUpdate(editing.id, common);
      else
        await onCreate({
          slug: cleanSlug,
          ...common,
          ...(f.customApiKey.trim() ? { api_key: f.customApiKey.trim() } : {}),
        });
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to save managed inference deployment");
    } finally {
      setBusy(false);
    }
  };

  const textField = (
    key: keyof FormState,
    label: string,
    opts?: {
      placeholder?: string;
      type?: string;
      min?: number;
      max?: number;
      step?: string;
      className?: string;
      required?: boolean;
    },
  ) => (
    <Field label={label} className={opts?.className ?? "field"}>
      <input
        type={opts?.type ?? "text"}
        min={opts?.min}
        max={opts?.max}
        step={opts?.step}
        required={opts?.required}
        placeholder={opts?.placeholder}
        value={String(f[key])}
        onChange={(e) => set(key, e.target.value as never)}
      />
    </Field>
  );

  return (
    <div className="modal-layer" role="presentation">
      <button
        type="button"
        className="modal-scrim"
        aria-label="Close deployment drawer"
        onClick={onClose}
        disabled={busy}
      />
      <div
        className="modal inf-drawer"
        role="dialog"
        aria-modal="true"
        aria-label={isEdit ? "Edit Managed Inference Fleet" : "New Managed Inference Fleet"}
      >
        <div className="modal-header">
          <div>
            <h2>{isEdit ? `Edit ${editing?.name}` : "New Managed Inference Fleet"}</h2>
            <p className="muted">
              Spot-resilient multi-replica serving with proactive preemption replacement, prefix-cache routing, and a
              shared API key.
            </p>
          </div>
          <button type="button" className="icon-button" aria-label="Close" onClick={onClose} disabled={busy}>
            <X size={16} aria-hidden="true" />
          </button>
        </div>

        <form className="modal-body inf-form" onSubmit={(e) => void handleSubmit(e)}>
          {error && <ErrorCard error={error} context={{ fallbackTitle: "Deployment configuration error" }} />}

          <fieldset className="inf-fieldset">
            <legend>Model &amp; Engine</legend>
            <div className="inf-grid-2">
              <Field label="Deployment Name">
                <input
                  type="text"
                  required
                  value={f.name}
                  placeholder="Qwen3.8 27B Spot Fleet"
                  onChange={(e) => {
                    const v = e.target.value;
                    setF((cur) => ({ ...cur, name: v, slug: !isEdit && !cur.slugEdited ? slugify(v) : cur.slug }));
                  }}
                />
              </Field>
              <label className="field">
                <span>Slug (Endpoint Path)</span>
                <input
                  type="text"
                  required
                  disabled={isEdit}
                  value={f.slug}
                  placeholder="qwen3-27b-spot"
                  onChange={(e) => setF((cur) => ({ ...cur, slug: e.target.value, slugEdited: true }))}
                />
                <small className="muted mono">/inference/{f.slug || "slug"}/v1 &amp; /inference/v1</small>
              </label>
            </div>
            <div className="inf-grid-3">
              <Field label="Engine">
                <select value={f.engine} onChange={(e) => set("engine", e.target.value as InferenceEngineKind)}>
                  <option value="esurge">EasyDeL eSurge (TPU/GPU)</option>
                  <option value="vllm">vLLM</option>
                  <option value="sglang">SGLang</option>
                  <option value="custom">Custom HTTP Server</option>
                </select>
              </Field>
              {textField("model", "Model ID / Checkpoint Path", {
                className: "field inf-span-2",
                required: !(f.engine === "esurge" && f.elargeYamlText.trim().length > 0),
                placeholder: "huihui-ai/Huihui-Qwen3.8-27B-abliterated (or set inside eLarge YAML)",
              })}
            </div>
            <div className="inf-grid-3">
              {textField("servedModelName", "Served Model Name", { placeholder: "Defaults to model ID" })}
              {textField("aliasesCsv", "Model Aliases (CSV)", { placeholder: "qwen3-27b, fast" })}
              {textField("port", "Replica Port", { type: "number", min: 1024, max: 65535 })}
            </div>
            <div className="inf-grid-3">
              {textField("maxModelLen", "Max Context Length", { type: "number" })}
              {textField("maxNumSeqs", "Max Concurrent Seqs", { type: "number" })}
              {textField("hbmUtilization", "HBM Utilization", { type: "number", step: "0.01", min: 0.1, max: 0.98 })}
            </div>
            <div className="inf-grid-3">
              {textField("compilationCacheUri", "Compilation Cache URI (GCS)", {
                placeholder: "gs://bucket/jax_cc/model",
              })}
              {textField("reasoningParser", "Reasoning Parser", { placeholder: "qwen3" })}
              {textField("toolParser", "Tool Call Parser", { placeholder: "qwen3_coder" })}
            </div>
            {f.engine === "custom" &&
              textField("commandOverride", "Custom Command Override", {
                required: true,
                placeholder: "python -m my_server --port 8001",
              })}
          </fieldset>

          {f.engine === "esurge" && (
            <fieldset className="inf-fieldset">
              <legend>EasyDeL eLarge YAML Config (optional — full sharding, quantization &amp; eSurge control)</legend>
              <div className="inf-section-toolbar">
                <small className="muted">
                  Replicas launch via <code>python -m easydel.scripts.elarge --config ...</code>. Leave blank to
                  auto-generate from the fields above; <code>serve.port</code>, <code>require_api_key</code>, and the
                  shared <code>admin_key</code> are injected at boot in memory.
                </small>
                <div className="inf-preset-row">
                  <button
                    type="button"
                    className="button button-secondary button-small"
                    onClick={handleGenerateStarterElarge}
                  >
                    <FileCode2 size={12} aria-hidden="true" /> Starter YAML
                  </button>
                  <button
                    type="button"
                    className="button button-secondary button-small"
                    onClick={() => yamlFileInputRef.current?.click()}
                  >
                    <Upload size={12} aria-hidden="true" /> Upload .yaml
                  </button>
                  <input
                    ref={yamlFileInputRef}
                    type="file"
                    accept=".yaml,.yml,.json"
                    style={{ display: "none" }}
                    onChange={(e) => void handleUploadElargeYaml(e)}
                  />
                </div>
              </div>
              <textarea
                className="inf-yaml-editor"
                aria-label="EasyDeL eLarge YAML Config"
                spellCheck={false}
                value={f.elargeYamlText}
                placeholder={`config:\n  model:\n    name_or_path: huihui-ai/Huihui-Qwen3.8-27B-abliterated\n  sharding:\n    axis_dims: [1, 1, 1, 1, -1, 1]\n  esurge:\n    runtime:\n      max_model_len: 262144\n      max_num_seqs: 8\n    cache:\n      hbm_utilization: 0.92\nactions:\n  - serve:\n      host: 0.0.0.0\n      port: 8001`}
                onChange={(e) => set("elargeYamlText", e.target.value)}
              />
              {elargeYamlError && <div className="inf-yaml-error">{elargeYamlError}</div>}
            </fieldset>
          )}

          <fieldset className="inf-fieldset">
            <legend>OS Environment Flags &amp; Compilation Cache (cc)</legend>
            <div className="inf-section-toolbar">
              <small className="muted">
                Pass OS environment variables to every replica (for reading/writing JAX &amp; eJKernel compilation
                caches, <code>XLA_FLAGS</code>, <code>LIBTPU_INIT_ARGS</code>, <code>HF_HOME</code>, etc.). Explicit
                entries override Compilation Cache URI defaults.
              </small>
              <button
                type="button"
                className="button button-secondary button-small"
                onClick={() => setEnvRows((p) => [...p, { id: allocRowId(), key: "", value: "" }])}
              >
                <Plus size={12} aria-hidden="true" /> Add OS Flag
              </button>
            </div>
            <div className="inf-preset-row">
              {CC_ENV_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  className="button button-secondary button-small"
                  onClick={() => handleApplyEnvPreset(preset.entries)}
                >
                  {preset.label}
                </button>
              ))}
            </div>
            {envRows.length > 0 && (
              <div className="inf-env-rows">
                {envRows.map((row) => (
                  <div key={row.id} className="inf-env-row">
                    <input
                      type="text"
                      className="mono"
                      aria-label="OS Flag Name"
                      placeholder="JAX_COMPILATION_CACHE_DIR"
                      value={row.key}
                      onChange={(e) =>
                        setEnvRows((p) => p.map((i) => (i.id === row.id ? { ...i, key: e.target.value } : i)))
                      }
                    />
                    <input
                      type="text"
                      className="mono"
                      aria-label="OS Flag Value"
                      placeholder="gs://bucket/jax-cc/model"
                      value={row.value}
                      onChange={(e) =>
                        setEnvRows((p) => p.map((i) => (i.id === row.id ? { ...i, value: e.target.value } : i)))
                      }
                    />
                    <button
                      type="button"
                      className="icon-button"
                      aria-label={`Remove ${row.key || "OS flag"}`}
                      onClick={() => setEnvRows((p) => p.filter((i) => i.id !== row.id))}
                    >
                      <Trash2 size={13} aria-hidden="true" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </fieldset>

          <fieldset className="inf-fieldset">
            <legend>Spot Capacity, Multi-Zone Racing &amp; Preemption Drain</legend>
            <div className="inf-grid-3">
              <Field label="Accelerator Shape">
                <input list="eyvan-inf-shapes" value={f.shape} onChange={(e) => set("shape", e.target.value)} />
                <datalist id="eyvan-inf-shapes">
                  {uniqueShapes.map((item) => (
                    <option key={item} value={item} />
                  ))}
                </datalist>
              </Field>
              <Field label="Capacity Class">
                <select
                  value={f.capacityClass}
                  onChange={(e) => set("capacityClass", e.target.value === "on_demand" ? "on_demand" : "spot")}
                >
                  <option value="spot">Spot (Preemptible)</option>
                  <option value="on_demand">On-Demand</option>
                </select>
              </Field>
              {textField("raceWidth", "Multi-Zone Race Width", { type: "number", min: 1, max: 16 })}
            </div>
            <div className="inf-grid-2">
              {textField("zonesCsv", "Candidate Zones (priority CSV)", {
                placeholder: "us-central2-b, us-east5-b, europe-west4-a",
              })}
              {textField("fleet", "Optional Fleet Name Filter", { placeholder: "Any matching fleet" })}
            </div>
            <label className="inf-checkbox">
              <input type="checkbox" checked={f.spotStrict} onChange={(e) => set("spotStrict", e.target.checked)} />
              <span>Strict Spot-only (never fall back to on-demand capacity)</span>
            </label>
            <div className="inf-grid-4">
              {textField("hotStandby", "Hot Standby Replicas", { type: "number", min: 0, max: 16 })}
              {textField("softOverlapPct", "Soft Overlap (%)", { type: "number", min: 0, max: 90 })}
              {textField("maxSoftOverlapS", "Max Overlap (s)", { type: "number", min: 0, max: 3600 })}
              {textField("drainTimeoutS", "Drain Timeout (s)", { type: "number", min: 5, max: 3600 })}
            </div>
          </fieldset>

          <fieldset className="inf-fieldset">
            <legend>Replica Bounds &amp; Autoscaling</legend>
            <label className="inf-checkbox">
              <input
                type="checkbox"
                checked={f.autoscaleEnabled}
                onChange={(e) => set("autoscaleEnabled", e.target.checked)}
              />
              <span>Enable automatic scaling on queue depth, in-flight load, KV pressure, and idle time</span>
            </label>
            <div className="inf-grid-3">
              {textField("minReplicas", "Min Replicas (0 = scale to zero)", { type: "number", min: 0, max: 256 })}
              {textField("targetReplicas", "Target Replicas", { type: "number", min: 0, max: 256 })}
              {textField("maxReplicas", "Max Replicas", { type: "number", min: 1, max: 256 })}
            </div>
            <div className="inf-grid-3">
              {textField("queueThreshold", "Scale-Up Queue Threshold", { type: "number", min: 1 })}
              {textField("kvScaleUp", "Scale-Up KV Utilization", { type: "number", step: "0.05", min: 0.1, max: 0.99 })}
              {textField("idleScaleZeroS", "Idle Scale-to-Zero (s)", { type: "number", min: 30 })}
            </div>
          </fieldset>

          {!isEdit && (
            <fieldset className="inf-fieldset">
              <legend>Shared Fleet API Key</legend>
              <label className="field">
                <span>Custom API Key (optional — leave blank to auto-generate a high-entropy key)</span>
                <input
                  type="password"
                  value={f.customApiKey}
                  placeholder="eyv_inf_... (auto-generated and sealed at rest)"
                  onChange={(e) => set("customApiKey", e.target.value)}
                />
                <small className="muted">
                  <ShieldCheck size={12} aria-hidden="true" /> Sealed with AES-256-GCM at rest and shared automatically
                  with every replica over its workload token.
                </small>
              </label>
            </fieldset>
          )}

          <div className="modal-footer">
            <button type="button" className="button button-secondary" onClick={onClose} disabled={busy}>
              Cancel
            </button>
            <button type="submit" className="button button-primary" disabled={busy}>
              {busy ? (
                <>
                  <LoaderCircle size={14} className="spin" aria-hidden="true" />
                  Saving…
                </>
              ) : (
                <>
                  <Rocket size={14} aria-hidden="true" />
                  {isEdit ? "Save Deployment" : "Deploy Inference Fleet"}
                </>
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
