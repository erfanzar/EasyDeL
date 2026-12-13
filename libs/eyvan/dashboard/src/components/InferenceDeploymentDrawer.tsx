// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { FileCode2, LoaderCircle, Plus, Rocket, ShieldCheck, Trash2, Upload } from "lucide-react";
import { useEffect, useRef, useState, type ChangeEvent, type FormEvent } from "react";

import { parseCsv } from "../lib/format";
import type * as T from "../types";
import { ErrorCard } from "./ErrorCard";
import { parseYamlDocument, serializeYaml } from "./easydel/yamlSync";
import * as U from "./ui";

export interface InferenceDeploymentDraftPrefill {
  slug?: string;
  name?: string;
  description?: string;
  engine?: T.InferenceEngineKind;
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
  easydelRuntime?: T.EasyDeLRuntimeSpec | null;
  environment?: Record<string, string>;
  secretMounts?: Record<string, string>;
}

export interface InferenceDeploymentDrawerProps {
  open: boolean;
  editing?: T.InferenceDeploymentRecord | null;
  prefill?: InferenceDeploymentDraftPrefill | null;
  shapes: T.AvailableShape[];
  onClose: () => void;
  onCreate: (input: T.InferenceDeploymentCreateRequest) => Promise<void>;
  onUpdate?: (deploymentId: string, patch: T.InferenceDeploymentUpdateRequest) => Promise<void>;
}

const ENV_KEY_PATTERN = /^[A-Za-z_][A-Za-z0-9_]*$/;
const CC_ENV_PRESETS: ReadonlyArray<readonly [string, string]> = [
  ["+ JAX CC Dir", "JAX_COMPILATION_CACHE_DIR=gs://your-bucket/jax-cc"],
  [
    "+ JAX Persistent CC",
    "JAX_ENABLE_COMPILATION_CACHE=true|JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=-1|JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0|JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=all",
  ],
  [
    "+ eJKernel CC",
    "EASYDEL_CACHE_COMPILES=1|EJKERNEL_COMPILE_CACHE_DIR=/mnt/cc/ejit|EJKERNEL_PERSISTENT_CACHE_DIR=/mnt/cc/ejkernel",
  ],
  ["+ XLA_FLAGS", "XLA_FLAGS="],
  ["+ LIBTPU_INIT_ARGS", "LIBTPU_INIT_ARGS="],
  ["+ HF Cache", "HF_HOME=/mnt/hf-cache|HF_HUB_ENABLE_HF_TRANSFER=1"],
];
const ENGINE_OPTS: readonly U.SelectOpt[] = [
  ["esurge", "EasyDeL eSurge (TPU/GPU)"],
  ["vllm", "vLLM"],
  ["sglang", "SGLang"],
  ["custom", "Custom HTTP Server"],
];
const CAP_OPTS: readonly U.SelectOpt[] = [
  ["spot", "Spot (Preemptible)"],
  ["on_demand", "On-Demand"],
];

const objOrNull = (v: unknown) =>
  v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
const extractModelFromElarge = (doc: Record<string, unknown>): string | null => {
  const root = objOrNull(doc.config) ?? objOrNull(doc.elarge_model) ?? objOrNull(doc.elm) ?? doc;
  const raw = objOrNull(root.model)?.name_or_path;
  return typeof raw === "string" && raw.trim() ? raw.trim() : null;
};
const slugify = (raw: string) =>
  raw
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);
const optNum = (raw: string, int: boolean) => {
  const t = raw.trim();
  if (!t) return undefined;
  const n = int ? Number.parseInt(t, 10) : Number.parseFloat(t);
  return Number.isFinite(n) ? n : undefined;
};
const intOr = (raw: string, fallback: number, min = 0) => Math.max(min, Number.parseInt(raw, 10) || fallback);

const DEFAULT_FORM = {
  name: "",
  slug: "",
  slugEdited: false,
  description: "",
  engine: "esurge" as T.InferenceEngineKind,
  model: "",
  servedModelName: "",
  aliasesCsv: "",
  port: "8001",
  maxModelLen: "131072",
  maxNumSeqs: "16",
  hbmUtilization: "0.92",
  compilationCacheUri: "",
  reasoningParser: "",
  toolParser: "",
  commandOverride: "",
  elargeYamlText: "",
  shape: "v6e-8",
  fleet: "",
  zonesCsv: "us-central2-b, us-east5-b, europe-west4-a",
  capacityClass: "spot" as "spot" | "on_demand",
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
type FormState = typeof DEFAULT_FORM;

function buildFormState(
  editing: T.InferenceDeploymentRecord | null,
  prefill: InferenceDeploymentDraftPrefill | null,
  shapes: T.AvailableShape[],
): FormState {
  if (editing) {
    const { engine_spec: e, capacity_policy: c, drain_policy: d, autoscale_policy: a } = editing;
    return {
      ...DEFAULT_FORM,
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
    };
  }
  const baseName = prefill?.name ?? "";
  return {
    ...DEFAULT_FORM,
    name: baseName,
    slug: prefill?.slug ?? slugify(baseName),
    slugEdited: Boolean(prefill?.slug),
    description: prefill?.description ?? "",
    engine: prefill?.engine ?? "esurge",
    model: prefill?.model ?? "",
    servedModelName: prefill?.servedModelName ?? "",
    maxModelLen: prefill?.maxModelLen ? String(prefill.maxModelLen) : "131072",
    maxNumSeqs: prefill?.maxNumSeqs ? String(prefill.maxNumSeqs) : "16",
    hbmUtilization: prefill?.hbmUtilization ? String(prefill.hbmUtilization) : "0.92",
    reasoningParser: prefill?.reasoningParser ?? "",
    toolParser: prefill?.toolParser ?? "",
    elargeYamlText: prefill?.elargeConfig ? serializeYaml(prefill.elargeConfig) : "",
    shape: prefill?.shape ?? shapes[0]?.shape ?? "v6e-8",
    fleet: prefill?.fleet ?? "",
  };
}

const ELARGE_PLACEHOLDER = `config:\n  model:\n    name_or_path: huihui-ai/Huihui-Qwen3.8-27B-abliterated\n  sharding:\n    axis_dims: [1, 1, 1, 1, -1, 1]\n  esurge:\n    runtime:\n      max_model_len: 262144\n      max_num_seqs: 8\n    cache:\n      hbm_utilization: 0.92\nactions:\n  - serve:\n      host: 0.0.0.0\n      port: 8001`;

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
  const [f, patchF, setF] = U.usePatch<FormState>(() => buildFormState(editing, prefill, shapes));
  const [envRows, setEnvRows] = useState<Array<{ id: number; key: string; value: string }>>([]);
  const [st, patch] = U.usePatch({ busy: false, error: null as string | null });
  const nextRowIdRef = useRef(1);
  const yamlFileRef = useRef<HTMLInputElement | null>(null);
  const allocId = () => nextRowIdRef.current++;

  useEffect(() => {
    if (!open) return;
    patch({ error: null });
    setF(buildFormState(editing, prefill, shapes));
    const rec = editing ? editing.engine_spec.environment : prefill?.environment;
    setEnvRows(rec ? Object.entries(rec).map(([key, value]) => ({ id: allocId(), key, value })) : []);
  }, [editing, open, patch, prefill, setF, shapes]);

  const uniqueShapes = [...new Set([f.shape, "v6e-8", "v5p-8", "v5e-8", ...shapes.map((s) => s.shape)])].filter(
    Boolean,
  );
  const parsedElarge =
    open && f.engine === "esurge" && f.elargeYamlText.trim() ? parseYamlDocument(f.elargeYamlText) : null;
  const elargeYamlError = parsedElarge?.error ? `Line ${parsedElarge.error.line}: ${parsedElarge.error.message}` : null;

  const generateStarterElarge = () => {
    const rp = f.reasoningParser.trim(),
      tp = f.toolParser.trim();
    patchF({
      elargeYamlText: serializeYaml({
        config: {
          model: { name_or_path: f.model.trim() || "Qwen/Qwen3-8B" },
          loader: { dtype: "bfloat16", param_dtype: "bfloat16" },
          sharding: { axis_dims: [1, 1, 1, 1, -1, 1], axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"] },
          esurge: {
            runtime: {
              max_model_len: optNum(f.maxModelLen, true) ?? 131072,
              max_num_seqs: optNum(f.maxNumSeqs, true) ?? 16,
              ...(f.servedModelName.trim() ? { esurge_name: f.servedModelName.trim() } : {}),
            },
            cache: { hbm_utilization: optNum(f.hbmUtilization, false) ?? 0.92, enable_prefix_caching: true },
            ...(rp || tp
              ? { parsing: { ...(rp ? { reasoning_parser: rp } : {}), ...(tp ? { tool_parser: tp } : {}) } }
              : {}),
          },
        },
        actions: [{ serve: { host: "0.0.0.0", port: Number.parseInt(f.port, 10) || 8001 } }],
      }),
    });
  };

  const uploadYaml = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    const text = await file.text();
    const inferred = parseYamlDocument(text).value;
    const model = inferred ? extractModelFromElarge(inferred) : null;
    patchF({ elargeYamlText: text, ...(model && !f.model.trim() ? { model } : {}) });
  };

  const applyEnvPreset = (spec: string) =>
    setEnvRows((prev) => {
      const existing = new Set(prev.map((r) => r.key.trim()).filter(Boolean));
      const added = spec
        .split("|")
        .map((pair) => pair.split("=") as [string, string])
        .filter(([k]) => !existing.has(k))
        .map(([key, value]) => ({ id: allocId(), key, value }));
      return added.length ? [...prev, ...added] : prev;
    });

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    patch({ error: null });
    let elargeConfig: Record<string, unknown> | undefined;
    if (f.engine === "esurge" && f.elargeYamlText.trim()) {
      const parsed = parseYamlDocument(f.elargeYamlText);
      if (parsed.error || !parsed.value) {
        return patch({
          error: `Invalid eLarge YAML${parsed.error ? ` (line ${parsed.error.line}): ${parsed.error.message}` : ": must be a mapping"}.`,
        });
      }
      elargeConfig = parsed.value;
    }
    const cleanModel = f.model.trim() || (elargeConfig ? extractModelFromElarge(elargeConfig) : null) || "",
      cleanName = f.name.trim(),
      cleanSlug = f.slug.trim().toLowerCase();
    if (
      !cleanName ||
      (!cleanModel && !prefill?.workflowId && !editing?.engine_spec.workflow_id) ||
      (!isEdit && !cleanSlug)
    ) {
      return patch({ error: "Name, slug, and model ID (or an eLarge config with model.name_or_path) are required." });
    }
    const environment: Record<string, string> = {};
    for (const row of envRows) {
      const k = row.key.trim();
      if (!k && !row.value.trim()) continue;
      if (!ENV_KEY_PATTERN.test(k)) {
        return patch({
          error: `Invalid OS environment variable name "${k}". Use letters, digits, and underscores only.`,
        });
      }
      environment[k] = row.value;
    }
    const minRep = Number.parseInt(f.minReplicas, 10) || 0,
      targetRep = Number.parseInt(f.targetReplicas, 10) || 0,
      maxRep = intOr(f.maxReplicas, 1, 1);
    if (minRep > maxRep || targetRep < minRep || targetRep > maxRep) {
      return patch({ error: "Ensure 0 <= min replicas <= target replicas <= max replicas." });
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
        max_model_len: optNum(f.maxModelLen, true),
        max_num_seqs: optNum(f.maxNumSeqs, true),
        hbm_utilization: optNum(f.hbmUtilization, false),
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
        ...(preservedSecrets && Object.keys(preservedSecrets).length ? { secret_mounts: preservedSecrets } : {}),
      },
      capacity_policy: {
        fleet: f.fleet.trim() || undefined,
        shape: f.shape.trim() || "v6e-8",
        zones: parseCsv(f.zonesCsv),
        capacity_class: f.capacityClass,
        spot_strict: f.spotStrict,
        multi_zone_race_width: intOr(f.raceWidth, 3, 1),
      },
      drain_policy: {
        soft_overlap_fraction: Math.min(0.9, Math.max(0, (Number.parseFloat(f.softOverlapPct) || 50) / 100)),
        max_soft_overlap_s: intOr(f.maxSoftOverlapS, 180, 0),
        drain_timeout_s: intOr(f.drainTimeoutS, 120, 5),
        hot_standby_replicas: intOr(f.hotStandby, 0, 0),
      },
      autoscale_policy: {
        enabled: f.autoscaleEnabled,
        min_replicas: minRep,
        target_replicas: targetRep,
        max_replicas: maxRep,
        scale_up_queue_threshold: intOr(f.queueThreshold, 4, 1),
        scale_up_kv_utilization: Math.min(0.99, Math.max(0.1, Number.parseFloat(f.kvScaleUp) || 0.8)),
        idle_scale_to_zero_s: intOr(f.idleScaleZeroS, 900, 30),
      },
    };
    patch({ busy: true });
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
      patch({ error: err instanceof Error ? err.message : "Unable to save managed inference deployment" });
    } finally {
      patch({ busy: false });
    }
  };

  const fld = (key: keyof FormState, label: string, o?: Parameters<typeof U.inp>[3]) =>
    U.inp(label, String(f[key]), (v) => patchF({ [key]: v } as Partial<FormState>), { type: "text", ...o });
  const num = (key: keyof FormState, label: string, min?: number, max?: number, step?: string) =>
    fld(key, label, { type: "number", min, max, step });
  const setEnv = (id: number, patchRow: Partial<{ key: string; value: string }>) =>
    setEnvRows((p) => p.map((i) => (i.id === id ? { ...i, ...patchRow } : i)));

  return (
    <U.ModalShell
      open={open}
      onClose={onClose}
      busy={st.busy}
      className="modal inf-drawer"
      ariaLabel={isEdit ? "Edit Managed Inference Fleet" : "New Managed Inference Fleet"}
      scrimLabel="Close deployment drawer"
      closeLabel="Close"
      title={isEdit ? `Edit ${editing?.name}` : "New Managed Inference Fleet"}
      subtitle={
        <p className="muted">
          Spot-resilient multi-replica serving with proactive preemption replacement, prefix-cache routing, and a shared
          API key.
        </p>
      }
      rawBody
    >
      <form className="modal-body inf-form" onSubmit={(e) => void handleSubmit(e)}>
        {st.error && <ErrorCard error={st.error} context={{ fallbackTitle: "Deployment configuration error" }} />}

        <fieldset className="inf-fieldset">
          <legend>Model &amp; Engine</legend>
          <div className="inf-grid-2">
            {U.inp(
              "Deployment Name",
              f.name,
              (v) => patchF((cur) => ({ name: v, slug: !isEdit && !cur.slugEdited ? slugify(v) : cur.slug })),
              { type: "text", required: true, ph: "Qwen3.8 27B Spot Fleet" },
            )}
            {U.inp("Slug (Endpoint Path)", f.slug, (v) => patchF({ slug: v, slugEdited: true }), {
              type: "text",
              required: true,
              disabled: isEdit,
              ph: "qwen3-27b-spot",
              hint: <span className="muted mono">/inference/{f.slug || "slug"}/v1 &amp; /inference/v1</span>,
            })}
          </div>
          <div className="inf-grid-3">
            {U.fieldSel("Engine", f.engine, (v) => patchF({ engine: v as T.InferenceEngineKind }), ENGINE_OPTS)}
            {fld("model", "Model ID / Checkpoint Path", {
              cls: "field inf-span-2",
              required: !(f.engine === "esurge" && f.elargeYamlText.trim().length > 0),
              ph: "huihui-ai/Huihui-Qwen3.8-27B-abliterated (or set inside eLarge YAML)",
            })}
          </div>
          <div className="inf-grid-3">
            {fld("servedModelName", "Served Model Name", { ph: "Defaults to model ID" })}
            {fld("aliasesCsv", "Model Aliases (CSV)", { ph: "qwen3-27b, fast" })}
            {num("port", "Replica Port", 1024, 65535)}
          </div>
          <div className="inf-grid-3">
            {num("maxModelLen", "Max Context Length")}
            {num("maxNumSeqs", "Max Concurrent Seqs")}
            {num("hbmUtilization", "HBM Utilization", 0.1, 0.98, "0.01")}
          </div>
          <div className="inf-grid-3">
            {fld("compilationCacheUri", "Compilation Cache URI (GCS)", { ph: "gs://bucket/jax_cc/model" })}
            {fld("reasoningParser", "Reasoning Parser", { ph: "qwen3" })}
            {fld("toolParser", "Tool Call Parser", { ph: "qwen3_coder" })}
          </div>
          {f.engine === "custom" &&
            fld("commandOverride", "Custom Command Override", {
              required: true,
              ph: "python -m my_server --port 8001",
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
                {U.btn("Starter YAML", generateStarterElarge, { cls: "button-small", icon: FileCode2 })}
                {U.btn("Upload .yaml", () => yamlFileRef.current?.click(), { cls: "button-small", icon: Upload })}
                <input
                  ref={yamlFileRef}
                  type="file"
                  accept=".yaml,.yml,.json"
                  style={{ display: "none" }}
                  onChange={(e) => void uploadYaml(e)}
                />
              </div>
            </div>
            <textarea
              className="inf-yaml-editor"
              aria-label="EasyDeL eLarge YAML Config"
              spellCheck={false}
              value={f.elargeYamlText}
              placeholder={ELARGE_PLACEHOLDER}
              onChange={(e) => patchF({ elargeYamlText: e.target.value })}
            />
            {elargeYamlError && <div className="inf-yaml-error">{elargeYamlError}</div>}
          </fieldset>
        )}

        <fieldset className="inf-fieldset">
          <legend>OS Environment Flags &amp; Compilation Cache (cc)</legend>
          <div className="inf-section-toolbar">
            <small className="muted">
              Pass OS environment variables to every replica (for reading/writing JAX &amp; eJKernel compilation caches,{" "}
              <code>XLA_FLAGS</code>, <code>LIBTPU_INIT_ARGS</code>, <code>HF_HOME</code>, etc.). Explicit entries
              override Compilation Cache URI defaults.
            </small>
            {U.btn("Add OS Flag", () => setEnvRows((p) => [...p, { id: allocId(), key: "", value: "" }]), {
              cls: "button-small",
              icon: Plus,
            })}
          </div>
          <div className="inf-preset-row">
            {CC_ENV_PRESETS.map(([label, spec]) =>
              U.btn(label, () => applyEnvPreset(spec), { key: label, cls: "button-small" }),
            )}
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
                    onChange={(e) => setEnv(row.id, { key: e.target.value })}
                  />
                  <input
                    type="text"
                    className="mono"
                    aria-label="OS Flag Value"
                    placeholder="gs://bucket/jax-cc/model"
                    value={row.value}
                    onChange={(e) => setEnv(row.id, { value: e.target.value })}
                  />
                  {U.btn(null, () => setEnvRows((p) => p.filter((i) => i.id !== row.id)), {
                    v: "i",
                    icon: Trash2,
                    size: 13,
                    aria: `Remove ${row.key || "OS flag"}`,
                  })}
                </div>
              ))}
            </div>
          )}
        </fieldset>

        <fieldset className="inf-fieldset">
          <legend>Spot Capacity, Multi-Zone Racing &amp; Preemption Drain</legend>
          <div className="inf-grid-3">
            <U.Field label="Accelerator Shape">
              <input list="eyvan-inf-shapes" value={f.shape} onChange={(e) => patchF({ shape: e.target.value })} />
              <datalist id="eyvan-inf-shapes">
                {uniqueShapes.map((s) => (
                  <option key={s} value={s} />
                ))}
              </datalist>
            </U.Field>
            {U.fieldSel(
              "Capacity Class",
              f.capacityClass,
              (v) => patchF({ capacityClass: v === "on_demand" ? "on_demand" : "spot" }),
              CAP_OPTS,
            )}
            {num("raceWidth", "Multi-Zone Race Width", 1, 16)}
          </div>
          <div className="inf-grid-2">
            {fld("zonesCsv", "Candidate Zones (priority CSV)", { ph: "us-central2-b, us-east5-b, europe-west4-a" })}
            {fld("fleet", "Optional Fleet Name Filter", { ph: "Any matching fleet" })}
          </div>
          {U.check(
            "Strict Spot-only (never fall back to on-demand capacity)",
            f.spotStrict,
            (spotStrict) => patchF({ spotStrict }),
            { cls: "inf-checkbox" },
          )}
          <div className="inf-grid-4">
            {num("hotStandby", "Hot Standby Replicas", 0, 16)}
            {num("softOverlapPct", "Soft Overlap (%)", 0, 90)}
            {num("maxSoftOverlapS", "Max Overlap (s)", 0, 3600)}
            {num("drainTimeoutS", "Drain Timeout (s)", 5, 3600)}
          </div>
        </fieldset>

        <fieldset className="inf-fieldset">
          <legend>Replica Bounds &amp; Autoscaling</legend>
          {U.check(
            "Enable automatic scaling on queue depth, in-flight load, KV pressure, and idle time",
            f.autoscaleEnabled,
            (autoscaleEnabled) => patchF({ autoscaleEnabled }),
            { cls: "inf-checkbox" },
          )}
          <div className="inf-grid-3">
            {num("minReplicas", "Min Replicas (0 = scale to zero)", 0, 256)}
            {num("targetReplicas", "Target Replicas", 0, 256)}
            {num("maxReplicas", "Max Replicas", 1, 256)}
          </div>
          <div className="inf-grid-3">
            {num("queueThreshold", "Scale-Up Queue Threshold", 1)}
            {num("kvScaleUp", "Scale-Up KV Utilization", 0.1, 0.99, "0.05")}
            {num("idleScaleZeroS", "Idle Scale-to-Zero (s)", 30)}
          </div>
        </fieldset>

        {!isEdit && (
          <fieldset className="inf-fieldset">
            <legend>Shared Fleet API Key</legend>
            {fld("customApiKey", "Custom API Key (optional — leave blank to auto-generate a high-entropy key)", {
              type: "password",
              ph: "eyv_inf_... (auto-generated and sealed at rest)",
              hint: (
                <span className="muted">
                  <ShieldCheck size={12} aria-hidden="true" /> Sealed with AES-256-GCM at rest and shared automatically
                  with every replica over its workload token.
                </span>
              ),
            })}
          </fieldset>
        )}

        <div className="modal-footer">
          {U.btn("Cancel", onClose, { dis: st.busy })}
          <button type="submit" className="button button-primary" disabled={st.busy}>
            {st.busy ? (
              <LoaderCircle size={14} className="spin" aria-hidden="true" />
            ) : (
              <Rocket size={14} aria-hidden="true" />
            )}
            {st.busy ? "Saving…" : isEdit ? "Save Deployment" : "Deploy Inference Fleet"}
          </button>
        </div>
      </form>
    </U.ModalShell>
  );
}
