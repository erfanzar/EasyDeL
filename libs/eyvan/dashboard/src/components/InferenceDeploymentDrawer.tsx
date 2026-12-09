// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { FileCode2, LoaderCircle, Plus, Rocket, ShieldCheck, Trash2, Upload, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { parseYamlDocument, serializeYaml } from "./easydel/yamlSync";
import { ErrorCard } from "./ErrorCard";
import type {
  AvailableShape,
  EasyDeLRuntimeSpec,
  InferenceDeploymentCreateRequest,
  InferenceDeploymentRecord,
  InferenceDeploymentUpdateRequest,
  InferenceEngineKind,
} from "../types";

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
  {
    label: "+ JAX CC Dir",
    entries: [["JAX_COMPILATION_CACHE_DIR", "gs://your-bucket/jax-cc"]],
  },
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
  {
    label: "+ XLA_FLAGS",
    entries: [["XLA_FLAGS", ""]],
  },
  {
    label: "+ LIBTPU_INIT_ARGS",
    entries: [["LIBTPU_INIT_ARGS", ""]],
  },
  {
    label: "+ HF Cache",
    entries: [
      ["HF_HOME", "/mnt/hf-cache"],
      ["HF_HUB_ENABLE_HF_TRANSFER", "1"],
    ],
  },
];

function extractModelFromElarge(doc: Record<string, unknown>): string | null {
  const root =
    (doc.config && typeof doc.config === "object" && !Array.isArray(doc.config)
      ? (doc.config as Record<string, unknown>)
      : null) ??
    (doc.elarge_model && typeof doc.elarge_model === "object" && !Array.isArray(doc.elarge_model)
      ? (doc.elarge_model as Record<string, unknown>)
      : null) ??
    (doc.elm && typeof doc.elm === "object" && !Array.isArray(doc.elm) ? (doc.elm as Record<string, unknown>) : null) ??
    doc;
  const modelBlock =
    root.model && typeof root.model === "object" && !Array.isArray(root.model)
      ? (root.model as Record<string, unknown>)
      : null;
  const raw = modelBlock?.name_or_path;
  return typeof raw === "string" && raw.trim() ? raw.trim() : null;
}

function envRecordToRows(record: Record<string, string> | undefined, nextId: () => number): EnvFlagRow[] {
  if (!record) return [];
  return Object.entries(record).map(([key, value]) => ({ id: nextId(), key, value }));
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

function slugify(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);
}

function parseCsv(raw: string): string[] {
  return raw
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}

function parseOptionalInt(raw: string): number | undefined {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  const parsed = Number.parseInt(trimmed, 10);
  return Number.isFinite(parsed) ? parsed : undefined;
}

function parseOptionalFloat(raw: string): number | undefined {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  const parsed = Number.parseFloat(trimmed);
  return Number.isFinite(parsed) ? parsed : undefined;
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

  const [name, setName] = useState("");
  const [slug, setSlug] = useState("");
  const [slugEdited, setSlugEdited] = useState(false);
  const [description, setDescription] = useState("");
  const [engine, setEngine] = useState<InferenceEngineKind>("esurge");
  const [model, setModel] = useState("");
  const [servedModelName, setServedModelName] = useState("");
  const [aliasesCsv, setAliasesCsv] = useState("");
  const [port, setPort] = useState("8001");
  const [maxModelLen, setMaxModelLen] = useState("131072");
  const [maxNumSeqs, setMaxNumSeqs] = useState("16");
  const [hbmUtilization, setHbmUtilization] = useState("0.92");
  const [compilationCacheUri, setCompilationCacheUri] = useState("");
  const [reasoningParser, setReasoningParser] = useState("");
  const [toolParser, setToolParser] = useState("");
  const [commandOverride, setCommandOverride] = useState("");
  const [elargeYamlText, setElargeYamlText] = useState("");
  const [envRows, setEnvRows] = useState<EnvFlagRow[]>([]);
  const nextRowIdRef = useRef(1);
  const yamlFileInputRef = useRef<HTMLInputElement | null>(null);
  const allocRowId = () => {
    const id = nextRowIdRef.current;
    nextRowIdRef.current += 1;
    return id;
  };

  const [shape, setShape] = useState("v6e-8");
  const [fleet, setFleet] = useState("");
  const [zonesCsv, setZonesCsv] = useState("us-central2-b, us-east5-b, europe-west4-a");
  const [capacityClass, setCapacityClass] = useState<"spot" | "on_demand">("spot");
  const [spotStrict, setSpotStrict] = useState(true);
  const [raceWidth, setRaceWidth] = useState("3");

  const [autoscaleEnabled, setAutoscaleEnabled] = useState(true);
  const [minReplicas, setMinReplicas] = useState("1");
  const [targetReplicas, setTargetReplicas] = useState("4");
  const [maxReplicas, setMaxReplicas] = useState("8");
  const [hotStandby, setHotStandby] = useState("0");
  const [softOverlapPct, setSoftOverlapPct] = useState("50");
  const [maxSoftOverlapS, setMaxSoftOverlapS] = useState("180");
  const [drainTimeoutS, setDrainTimeoutS] = useState("120");
  const [queueThreshold, setQueueThreshold] = useState("4");
  const [kvScaleUp, setKvScaleUp] = useState("0.80");
  const [idleScaleZeroS, setIdleScaleZeroS] = useState("900");
  const [customApiKey, setCustomApiKey] = useState("");

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setError(null);
    if (editing) {
      setName(editing.name);
      setSlug(editing.slug);
      setSlugEdited(true);
      setDescription(editing.description);
      setEngine(editing.engine_spec.engine);
      setModel(editing.engine_spec.model);
      setServedModelName(editing.engine_spec.served_model_name ?? "");
      setAliasesCsv(editing.engine_spec.model_aliases.join(", "));
      setPort(String(editing.engine_spec.port));
      setMaxModelLen(editing.engine_spec.max_model_len ? String(editing.engine_spec.max_model_len) : "");
      setMaxNumSeqs(editing.engine_spec.max_num_seqs ? String(editing.engine_spec.max_num_seqs) : "");
      setHbmUtilization(editing.engine_spec.hbm_utilization ? String(editing.engine_spec.hbm_utilization) : "");
      setCompilationCacheUri(editing.engine_spec.compilation_cache_uri ?? "");
      setReasoningParser(editing.engine_spec.reasoning_parser ?? "");
      setToolParser(editing.engine_spec.tool_parser ?? "");
      setCommandOverride(editing.engine_spec.command_override ?? "");
      setElargeYamlText(editing.engine_spec.elarge_config ? serializeYaml(editing.engine_spec.elarge_config) : "");
      setEnvRows(envRecordToRows(editing.engine_spec.environment, allocRowId));
      setShape(editing.capacity_policy.shape);
      setFleet(editing.capacity_policy.fleet ?? "");
      setZonesCsv(editing.capacity_policy.zones.join(", "));
      setCapacityClass(editing.capacity_policy.capacity_class === "on_demand" ? "on_demand" : "spot");
      setSpotStrict(editing.capacity_policy.spot_strict);
      setRaceWidth(String(editing.capacity_policy.multi_zone_race_width));
      setAutoscaleEnabled(editing.autoscale_policy.enabled);
      setMinReplicas(String(editing.autoscale_policy.min_replicas));
      setTargetReplicas(String(editing.desired_replicas));
      setMaxReplicas(String(editing.autoscale_policy.max_replicas));
      setHotStandby(String(editing.drain_policy.hot_standby_replicas));
      setSoftOverlapPct(String(Math.round(editing.drain_policy.soft_overlap_fraction * 100)));
      setMaxSoftOverlapS(String(editing.drain_policy.max_soft_overlap_s));
      setDrainTimeoutS(String(editing.drain_policy.drain_timeout_s));
      setQueueThreshold(String(editing.autoscale_policy.scale_up_queue_threshold));
      setKvScaleUp(String(editing.autoscale_policy.scale_up_kv_utilization));
      setIdleScaleZeroS(String(editing.autoscale_policy.idle_scale_to_zero_s));
      setCustomApiKey("");
      return;
    }

    const baseName = prefill?.name ?? "";
    setName(baseName);
    setSlug(prefill?.slug ?? slugify(baseName));
    setSlugEdited(Boolean(prefill?.slug));
    setDescription(prefill?.description ?? "");
    setEngine(prefill?.engine ?? "esurge");
    setModel(prefill?.model ?? "");
    setServedModelName(prefill?.servedModelName ?? "");
    setAliasesCsv("");
    setPort("8001");
    setMaxModelLen(prefill?.maxModelLen ? String(prefill.maxModelLen) : "131072");
    setMaxNumSeqs(prefill?.maxNumSeqs ? String(prefill.maxNumSeqs) : "16");
    setHbmUtilization(prefill?.hbmUtilization ? String(prefill.hbmUtilization) : "0.92");
    setCompilationCacheUri("");
    setReasoningParser(prefill?.reasoningParser ?? "");
    setToolParser(prefill?.toolParser ?? "");
    setCommandOverride("");
    setElargeYamlText(prefill?.elargeConfig ? serializeYaml(prefill.elargeConfig) : "");
    setEnvRows(envRecordToRows(prefill?.environment, allocRowId));
    setShape(prefill?.shape ?? shapes[0]?.shape ?? "v6e-8");
    setFleet(prefill?.fleet ?? "");
    setZonesCsv("us-central2-b, us-east5-b, europe-west4-a");
    setCapacityClass("spot");
    setSpotStrict(true);
    setRaceWidth("3");
    setAutoscaleEnabled(true);
    setMinReplicas("1");
    setTargetReplicas("2");
    setMaxReplicas("8");
    setHotStandby("0");
    setSoftOverlapPct("50");
    setMaxSoftOverlapS("180");
    setDrainTimeoutS("120");
    setQueueThreshold("4");
    setKvScaleUp("0.80");
    setIdleScaleZeroS("900");
    setCustomApiKey("");
  }, [editing, open, prefill, shapes]);

  if (!open) return null;

  const uniqueShapes = Array.from(new Set([shape, "v6e-8", "v5p-8", "v5e-8", ...shapes.map((s) => s.shape)])).filter(
    Boolean,
  );

  const parsedElarge = engine === "esurge" && elargeYamlText.trim() ? parseYamlDocument(elargeYamlText) : null;
  const elargeYamlError = parsedElarge?.error ? `Line ${parsedElarge.error.line}: ${parsedElarge.error.message}` : null;

  const handleGenerateStarterElarge = () => {
    const starter: Record<string, unknown> = {
      config: {
        model: {
          name_or_path: model.trim() || "Qwen/Qwen3-8B",
        },
        loader: {
          dtype: "bfloat16",
          param_dtype: "bfloat16",
        },
        sharding: {
          axis_dims: [1, 1, 1, 1, -1, 1],
          axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"],
        },
        esurge: {
          runtime: {
            max_model_len: parseOptionalInt(maxModelLen) ?? 131072,
            max_num_seqs: parseOptionalInt(maxNumSeqs) ?? 16,
            ...(servedModelName.trim() ? { esurge_name: servedModelName.trim() } : {}),
          },
          cache: {
            hbm_utilization: parseOptionalFloat(hbmUtilization) ?? 0.92,
            enable_prefix_caching: true,
          },
          ...(reasoningParser.trim() || toolParser.trim()
            ? {
                parsing: {
                  ...(reasoningParser.trim() ? { reasoning_parser: reasoningParser.trim() } : {}),
                  ...(toolParser.trim() ? { tool_parser: toolParser.trim() } : {}),
                },
              }
            : {}),
        },
      },
      actions: [
        {
          serve: {
            host: "0.0.0.0",
            port: Number.parseInt(port, 10) || 8001,
          },
        },
      ],
    };
    setElargeYamlText(serializeYaml(starter));
  };

  const handleUploadElargeYaml = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    const text = await file.text();
    setElargeYamlText(text);
    const parsed = parseYamlDocument(text);
    if (parsed.value) {
      const inferred = extractModelFromElarge(parsed.value);
      if (inferred && !model.trim()) {
        setModel(inferred);
      }
    }
  };

  const handleApplyEnvPreset = (entries: ReadonlyArray<readonly [string, string]>) => {
    setEnvRows((prev) => {
      const existingKeys = new Set(prev.map((row) => row.key.trim()).filter(Boolean));
      const additions: EnvFlagRow[] = [];
      for (const [key, value] of entries) {
        if (!existingKeys.has(key)) {
          additions.push({ id: allocRowId(), key, value });
        }
      }
      return additions.length > 0 ? [...prev, ...additions] : prev;
    });
  };

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    setError(null);
    let elargeConfig: Record<string, unknown> | undefined;
    if (engine === "esurge" && elargeYamlText.trim()) {
      const parsed = parseYamlDocument(elargeYamlText);
      if (parsed.error || !parsed.value) {
        setError(
          `Invalid eLarge YAML${parsed.error ? ` (line ${parsed.error.line}): ${parsed.error.message}` : ": must be a mapping"}.`,
        );
        return;
      }
      elargeConfig = parsed.value;
    }

    const inferredModel = elargeConfig ? extractModelFromElarge(elargeConfig) : null;
    const cleanModel = model.trim() || inferredModel || "";
    const cleanName = name.trim();
    const cleanSlug = slug.trim().toLowerCase();
    if (
      !cleanName ||
      (!cleanModel && !prefill?.workflowId && !editing?.engine_spec.workflow_id) ||
      (!isEdit && !cleanSlug)
    ) {
      setError("Name, slug, and model ID (or an eLarge config with model.name_or_path) are required.");
      return;
    }

    const environment: Record<string, string> = {};
    for (const row of envRows) {
      const cleanKey = row.key.trim();
      if (!cleanKey && !row.value.trim()) continue;
      if (!ENV_KEY_PATTERN.test(cleanKey)) {
        setError(`Invalid OS environment variable name "${cleanKey}". Use letters, digits, and underscores only.`);
        return;
      }
      environment[cleanKey] = row.value;
    }

    const minRep = Number.parseInt(minReplicas, 10) || 0;
    const targetRep = Number.parseInt(targetReplicas, 10) || 0;
    const maxRep = Math.max(1, Number.parseInt(maxReplicas, 10) || 1);
    if (minRep > maxRep || targetRep < minRep || targetRep > maxRep) {
      setError("Ensure 0 <= min replicas <= target replicas <= max replicas.");
      return;
    }

    const preservedSecrets = prefill?.secretMounts ?? editing?.engine_spec.secret_mounts;
    const preservedRuntime =
      engine === "esurge" ? (prefill?.easydelRuntime ?? editing?.engine_spec.easydel_runtime ?? undefined) : undefined;
    const engineSpec: InferenceDeploymentCreateRequest["engine_spec"] = {
      engine,
      model: cleanModel,
      served_model_name: servedModelName.trim() || undefined,
      model_aliases: parseCsv(aliasesCsv),
      port: Number.parseInt(port, 10) || 8001,
      max_model_len: parseOptionalInt(maxModelLen),
      max_num_seqs: parseOptionalInt(maxNumSeqs),
      hbm_utilization: parseOptionalFloat(hbmUtilization),
      compilation_cache_uri: compilationCacheUri.trim() || undefined,
      reasoning_parser: reasoningParser.trim() || undefined,
      tool_parser: toolParser.trim() || undefined,
      command_override: commandOverride.trim() || undefined,
      workflow_id: prefill?.workflowId ?? editing?.engine_spec.workflow_id ?? undefined,
      workflow_version: prefill?.workflowVersion ?? editing?.engine_spec.workflow_version ?? undefined,
      elarge_config: elargeConfig ?? null,
      easydel_runtime: preservedRuntime ?? null,
      environment,
      ...(preservedSecrets && Object.keys(preservedSecrets).length > 0 ? { secret_mounts: preservedSecrets } : {}),
    };
    const capacityPolicy: InferenceDeploymentCreateRequest["capacity_policy"] = {
      fleet: fleet.trim() || undefined,
      shape: shape.trim() || "v6e-8",
      zones: parseCsv(zonesCsv),
      capacity_class: capacityClass,
      spot_strict: spotStrict,
      multi_zone_race_width: Math.max(1, Number.parseInt(raceWidth, 10) || 3),
    };
    const drainPolicy = {
      soft_overlap_fraction: Math.min(0.9, Math.max(0, (Number.parseFloat(softOverlapPct) || 50) / 100)),
      max_soft_overlap_s: Math.max(0, Number.parseInt(maxSoftOverlapS, 10) || 180),
      drain_timeout_s: Math.max(5, Number.parseInt(drainTimeoutS, 10) || 120),
      hot_standby_replicas: Math.max(0, Number.parseInt(hotStandby, 10) || 0),
    };
    const autoscalePolicy = {
      enabled: autoscaleEnabled,
      min_replicas: minRep,
      target_replicas: targetRep,
      max_replicas: maxRep,
      scale_up_queue_threshold: Math.max(1, Number.parseInt(queueThreshold, 10) || 4),
      scale_up_kv_utilization: Math.min(0.99, Math.max(0.1, Number.parseFloat(kvScaleUp) || 0.8)),
      idle_scale_to_zero_s: Math.max(30, Number.parseInt(idleScaleZeroS, 10) || 900),
    };

    setBusy(true);
    try {
      if (isEdit && editing && onUpdate) {
        await onUpdate(editing.id, {
          name: cleanName,
          description: description.trim(),
          engine_spec: engineSpec,
          capacity_policy: capacityPolicy,
          drain_policy: drainPolicy,
          autoscale_policy: autoscalePolicy,
        });
      } else {
        await onCreate({
          slug: cleanSlug,
          name: cleanName,
          description: description.trim(),
          engine_spec: engineSpec,
          capacity_policy: capacityPolicy,
          drain_policy: drainPolicy,
          autoscale_policy: autoscalePolicy,
          ...(customApiKey.trim() ? { api_key: customApiKey.trim() } : {}),
        });
      }
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to save managed inference deployment");
    } finally {
      setBusy(false);
    }
  };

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
              <label className="field">
                <span>Deployment Name</span>
                <input
                  type="text"
                  required
                  value={name}
                  placeholder="Qwen3.8 27B Spot Fleet"
                  onChange={(e) => {
                    setName(e.target.value);
                    if (!isEdit && !slugEdited) setSlug(slugify(e.target.value));
                  }}
                />
              </label>
              <label className="field">
                <span>Slug (Endpoint Path)</span>
                <input
                  type="text"
                  required
                  disabled={isEdit}
                  value={slug}
                  placeholder="qwen3-27b-spot"
                  onChange={(e) => {
                    setSlug(e.target.value);
                    setSlugEdited(true);
                  }}
                />
                <small className="muted mono">/inference/{slug || "slug"}/v1 &amp; /inference/v1</small>
              </label>
            </div>

            <div className="inf-grid-3">
              <label className="field">
                <span>Engine</span>
                <select value={engine} onChange={(e) => setEngine(e.target.value as InferenceEngineKind)}>
                  <option value="esurge">EasyDeL eSurge (TPU/GPU)</option>
                  <option value="vllm">vLLM</option>
                  <option value="sglang">SGLang</option>
                  <option value="custom">Custom HTTP Server</option>
                </select>
              </label>
              <label className="field inf-span-2">
                <span>Model ID / Checkpoint Path</span>
                <input
                  type="text"
                  required={!(engine === "esurge" && elargeYamlText.trim().length > 0)}
                  value={model}
                  placeholder="huihui-ai/Huihui-Qwen3.8-27B-abliterated (or set inside eLarge YAML)"
                  onChange={(e) => setModel(e.target.value)}
                />
              </label>
            </div>

            <div className="inf-grid-3">
              <label className="field">
                <span>Served Model Name</span>
                <input
                  type="text"
                  value={servedModelName}
                  placeholder="Defaults to model ID"
                  onChange={(e) => setServedModelName(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Model Aliases (CSV)</span>
                <input
                  type="text"
                  value={aliasesCsv}
                  placeholder="qwen3-27b, fast"
                  onChange={(e) => setAliasesCsv(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Replica Port</span>
                <input type="number" min={1024} max={65535} value={port} onChange={(e) => setPort(e.target.value)} />
              </label>
            </div>

            <div className="inf-grid-3">
              <label className="field">
                <span>Max Context Length</span>
                <input type="number" value={maxModelLen} onChange={(e) => setMaxModelLen(e.target.value)} />
              </label>
              <label className="field">
                <span>Max Concurrent Seqs</span>
                <input type="number" value={maxNumSeqs} onChange={(e) => setMaxNumSeqs(e.target.value)} />
              </label>
              <label className="field">
                <span>HBM Utilization</span>
                <input
                  type="number"
                  step="0.01"
                  min={0.1}
                  max={0.98}
                  value={hbmUtilization}
                  onChange={(e) => setHbmUtilization(e.target.value)}
                />
              </label>
            </div>

            <div className="inf-grid-3">
              <label className="field">
                <span>Compilation Cache URI (GCS)</span>
                <input
                  type="text"
                  value={compilationCacheUri}
                  placeholder="gs://bucket/jax_cc/model"
                  onChange={(e) => setCompilationCacheUri(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Reasoning Parser</span>
                <input
                  type="text"
                  value={reasoningParser}
                  placeholder="qwen3"
                  onChange={(e) => setReasoningParser(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Tool Call Parser</span>
                <input
                  type="text"
                  value={toolParser}
                  placeholder="qwen3_coder"
                  onChange={(e) => setToolParser(e.target.value)}
                />
              </label>
            </div>

            {engine === "custom" && (
              <label className="field">
                <span>Custom Command Override</span>
                <input
                  type="text"
                  required
                  value={commandOverride}
                  placeholder="python -m my_server --port 8001"
                  onChange={(e) => setCommandOverride(e.target.value)}
                />
              </label>
            )}
          </fieldset>

          {engine === "esurge" && (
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
                value={elargeYamlText}
                placeholder={`config:\n  model:\n    name_or_path: huihui-ai/Huihui-Qwen3.8-27B-abliterated\n  sharding:\n    axis_dims: [1, 1, 1, 1, -1, 1]\n  esurge:\n    runtime:\n      max_model_len: 262144\n      max_num_seqs: 8\n    cache:\n      hbm_utilization: 0.92\nactions:\n  - serve:\n      host: 0.0.0.0\n      port: 8001`}
                onChange={(e) => setElargeYamlText(e.target.value)}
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
                onClick={() => setEnvRows((prev) => [...prev, { id: allocRowId(), key: "", value: "" }])}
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
                        setEnvRows((prev) =>
                          prev.map((item) => (item.id === row.id ? { ...item, key: e.target.value } : item)),
                        )
                      }
                    />
                    <input
                      type="text"
                      className="mono"
                      aria-label="OS Flag Value"
                      placeholder="gs://bucket/jax-cc/model"
                      value={row.value}
                      onChange={(e) =>
                        setEnvRows((prev) =>
                          prev.map((item) => (item.id === row.id ? { ...item, value: e.target.value } : item)),
                        )
                      }
                    />
                    <button
                      type="button"
                      className="icon-button"
                      aria-label={`Remove ${row.key || "OS flag"}`}
                      onClick={() => setEnvRows((prev) => prev.filter((item) => item.id !== row.id))}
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
              <label className="field">
                <span>Accelerator Shape</span>
                <input list="eyvan-inf-shapes" value={shape} onChange={(e) => setShape(e.target.value)} />
                <datalist id="eyvan-inf-shapes">
                  {uniqueShapes.map((item) => (
                    <option key={item} value={item} />
                  ))}
                </datalist>
              </label>
              <label className="field">
                <span>Capacity Class</span>
                <select
                  value={capacityClass}
                  onChange={(e) => setCapacityClass(e.target.value === "on_demand" ? "on_demand" : "spot")}
                >
                  <option value="spot">Spot (Preemptible)</option>
                  <option value="on_demand">On-Demand</option>
                </select>
              </label>
              <label className="field">
                <span>Multi-Zone Race Width</span>
                <input
                  type="number"
                  min={1}
                  max={16}
                  value={raceWidth}
                  onChange={(e) => setRaceWidth(e.target.value)}
                />
              </label>
            </div>

            <div className="inf-grid-2">
              <label className="field">
                <span>Candidate Zones (priority CSV)</span>
                <input
                  type="text"
                  value={zonesCsv}
                  placeholder="us-central2-b, us-east5-b, europe-west4-a"
                  onChange={(e) => setZonesCsv(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Optional Fleet Name Filter</span>
                <input
                  type="text"
                  value={fleet}
                  placeholder="Any matching fleet"
                  onChange={(e) => setFleet(e.target.value)}
                />
              </label>
            </div>

            <label className="inf-checkbox">
              <input type="checkbox" checked={spotStrict} onChange={(e) => setSpotStrict(e.target.checked)} />
              <span>Strict Spot-only (never fall back to on-demand capacity)</span>
            </label>

            <div className="inf-grid-4">
              <label className="field">
                <span>Hot Standby Replicas</span>
                <input
                  type="number"
                  min={0}
                  max={16}
                  value={hotStandby}
                  onChange={(e) => setHotStandby(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Soft Overlap (%)</span>
                <input
                  type="number"
                  min={0}
                  max={90}
                  value={softOverlapPct}
                  onChange={(e) => setSoftOverlapPct(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Max Overlap (s)</span>
                <input
                  type="number"
                  min={0}
                  max={3600}
                  value={maxSoftOverlapS}
                  onChange={(e) => setMaxSoftOverlapS(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Drain Timeout (s)</span>
                <input
                  type="number"
                  min={5}
                  max={3600}
                  value={drainTimeoutS}
                  onChange={(e) => setDrainTimeoutS(e.target.value)}
                />
              </label>
            </div>
          </fieldset>

          <fieldset className="inf-fieldset">
            <legend>Replica Bounds &amp; Autoscaling</legend>
            <label className="inf-checkbox">
              <input
                type="checkbox"
                checked={autoscaleEnabled}
                onChange={(e) => setAutoscaleEnabled(e.target.checked)}
              />
              <span>Enable automatic scaling on queue depth, in-flight load, KV pressure, and idle time</span>
            </label>

            <div className="inf-grid-3">
              <label className="field">
                <span>Min Replicas (0 = scale to zero)</span>
                <input
                  type="number"
                  min={0}
                  max={256}
                  value={minReplicas}
                  onChange={(e) => setMinReplicas(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Target Replicas</span>
                <input
                  type="number"
                  min={0}
                  max={256}
                  value={targetReplicas}
                  onChange={(e) => setTargetReplicas(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Max Replicas</span>
                <input
                  type="number"
                  min={1}
                  max={256}
                  value={maxReplicas}
                  onChange={(e) => setMaxReplicas(e.target.value)}
                />
              </label>
            </div>

            <div className="inf-grid-3">
              <label className="field">
                <span>Scale-Up Queue Threshold</span>
                <input
                  type="number"
                  min={1}
                  value={queueThreshold}
                  onChange={(e) => setQueueThreshold(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Scale-Up KV Utilization</span>
                <input
                  type="number"
                  step="0.05"
                  min={0.1}
                  max={0.99}
                  value={kvScaleUp}
                  onChange={(e) => setKvScaleUp(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Idle Scale-to-Zero (s)</span>
                <input
                  type="number"
                  min={30}
                  value={idleScaleZeroS}
                  onChange={(e) => setIdleScaleZeroS(e.target.value)}
                />
              </label>
            </div>
          </fieldset>

          {!isEdit && (
            <fieldset className="inf-fieldset">
              <legend>Shared Fleet API Key</legend>
              <label className="field">
                <span>Custom API Key (optional — leave blank to auto-generate a high-entropy key)</span>
                <input
                  type="password"
                  value={customApiKey}
                  placeholder="eyv_inf_... (auto-generated and sealed at rest)"
                  onChange={(e) => setCustomApiKey(e.target.value)}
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
