// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type * as T from "../types";
import { serializeYaml } from "./easydel/yamlSync";
import { asMap, csv } from "./ui";

export interface InferenceDeploymentDraftPrefill {
  name?: string;
  description?: string;
  model?: string;
  shape?: string;
  fleet?: string;
  pods?: number;
  zones?: string[];
  workflowId?: string;
  workflowVersion?: number | null;
  elargeConfig?: Record<string, unknown> | null;
  easydelRuntime?: T.EasyDeLRuntimeSpec | null;
  environment?: Record<string, string>;
  secretMounts?: Record<string, string>;
}

export const CLASS_LABEL: Record<T.CapacityClass, string> = {
  spot: "Spot",
  on_demand: "On-demand",
  reserved: "Reserved",
};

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
  shape: "",
  /** The shape is typed by hand instead of picked from the project's hardware. */
  shapeTyped: false,
  fleet: "",
  pods: "1",
  zones: [] as string[],
  capacityClass: "spot" as T.CapacityClass,
  spotStrict: true,
  raceWidth: "3",
  autoscaleEnabled: true,
  minReplicas: "1",
  targetReplicas: "2",
  /** Until someone sets the target it stays inside the minimum and maximum. */
  targetEdited: false,
  maxReplicas: "8",
  hotStandby: "0",
  softOverlapPct: "50",
  maxSoftOverlapS: "180",
  drainTimeoutS: "120",
  queueThreshold: "4",
  kvScaleUp: "0.8",
  idleScaleZeroS: "900",
  customApiKey: "",
};
export type DeploymentForm = typeof DEFAULT_FORM;
/** Fields edited as text or numbers. */
export type TextField = {
  [K in keyof DeploymentForm]: DeploymentForm[K] extends string ? K : never;
}[keyof DeploymentForm];

export const slugify = (raw: string) =>
  raw
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);

export function unwrapElarge(raw: unknown): Record<string, unknown> {
  const doc = asMap(raw);
  return asMap(doc.config ?? doc.elarge_model ?? doc.elm ?? doc);
}

const YAML_FIELDS = [
  ["servedModelName", "runtime", "esurge_name", "string"],
  ["maxModelLen", "runtime", "max_model_len", "number"],
  ["maxNumSeqs", "runtime", "max_num_seqs", "number"],
  ["hbmUtilization", "cache", "hbm_utilization", "number"],
  ["reasoningParser", "parsing", "reasoning_parser", "string"],
  ["toolParser", "parsing", "tool_parser", "string"],
] as const;
export type YamlFields = Partial<Record<"model" | (typeof YAML_FIELDS)[number][0], string>>;

/**
 * The form fields an eLarge config already sets. Replicas launch with the config's value and use the form's
 * only for keys the config leaves out (`prepare_esurge_elarge_document`), so these win wherever both exist.
 */
export function yamlFields(config: unknown): YamlFields {
  const root = unwrapElarge(config);
  const esurge = asMap(root.esurge);
  const out: YamlFields = {};
  const model = asMap(root.model).name_or_path;
  if (typeof model === "string" && model.trim()) out.model = model.trim();
  for (const [field, section, key, type] of YAML_FIELDS) {
    const raw = asMap(esurge[section])[key] ?? esurge[key];
    if (typeof raw === type && String(raw).trim()) out[field] = String(raw).trim();
  }
  return out;
}

const text = (v: number | string | null | undefined) => (v == null ? "" : String(v));

export function formFromRecord(record: T.InferenceDeploymentRecord): DeploymentForm {
  const { engine_spec: e, capacity_policy: c, drain_policy: d, autoscale_policy: a } = record;
  return {
    ...DEFAULT_FORM,
    name: record.name,
    slug: record.slug,
    slugEdited: true,
    description: record.description,
    engine: e.engine,
    model: e.model,
    servedModelName: text(e.served_model_name),
    aliasesCsv: e.model_aliases.join(", "),
    port: text(e.port),
    maxModelLen: text(e.max_model_len),
    maxNumSeqs: text(e.max_num_seqs),
    hbmUtilization: text(e.hbm_utilization),
    compilationCacheUri: text(e.compilation_cache_uri),
    reasoningParser: text(e.reasoning_parser),
    toolParser: text(e.tool_parser),
    commandOverride: text(e.command_override),
    elargeYamlText: e.elarge_config ? serializeYaml(e.elarge_config) : "",
    shape: c.shape,
    fleet: text(c.fleet),
    pods: text(c.pods),
    zones: c.zones,
    capacityClass: c.capacity_class === "on_demand" || c.capacity_class === "reserved" ? c.capacity_class : "spot",
    spotStrict: c.spot_strict,
    raceWidth: text(c.multi_zone_race_width),
    autoscaleEnabled: a.enabled,
    minReplicas: text(a.min_replicas),
    targetReplicas: text(a.target_replicas),
    maxReplicas: text(a.max_replicas),
    hotStandby: text(d.hot_standby_replicas),
    softOverlapPct: text(Math.round(d.soft_overlap_fraction * 100)),
    maxSoftOverlapS: text(d.max_soft_overlap_s),
    drainTimeoutS: text(d.drain_timeout_s),
    queueThreshold: text(a.scale_up_queue_threshold),
    kvScaleUp: text(a.scale_up_kv_utilization),
    idleScaleZeroS: text(a.idle_scale_to_zero_s),
  };
}

export function formFromPrefill(prefill: InferenceDeploymentDraftPrefill | null): DeploymentForm {
  const name = prefill?.name ?? "";
  return {
    ...DEFAULT_FORM,
    name,
    slug: slugify(name),
    description: prefill?.description ?? "",
    model: prefill?.model ?? "",
    elargeYamlText: prefill?.elargeConfig ? serializeYaml(prefill.elargeConfig) : "",
    shape: prefill?.shape ?? "",
    fleet: prefill?.fleet ?? "",
    pods: String(prefill?.pods ?? DEFAULT_FORM.pods),
    zones: prefill?.zones ?? [],
  };
}

/** Everything the Edit form is filled from. Replica counts and timestamps move on their own, so they are left out. */
export const recordFingerprint = (r: T.InferenceDeploymentRecord) =>
  JSON.stringify([r.name, r.description, r.engine_spec, r.capacity_policy, r.drain_policy, r.autoscale_policy]);

/** The form as it will be sent: config values win, and an untouched target follows the replica limits. */
export function effectiveForm(f: DeploymentForm, yaml: YamlFields): DeploymentForm {
  const target = Math.min(Math.max(Number(f.targetReplicas), Number(f.minReplicas)), Number(f.maxReplicas));
  return { ...f, ...yaml, ...(f.targetEdited ? {} : { targetReplicas: String(target) }) };
}

const optional = (raw: string) => raw.trim() || undefined;
const optionalNumber = (raw: string) => (raw.trim() ? Number(raw) : undefined);

/** Build the request from an effective form. An edit keeps the stored settings this form does not show. */
export function deploymentRequest(
  f: DeploymentForm,
  o: {
    editing: T.InferenceDeploymentRecord | null;
    prefill: InferenceDeploymentDraftPrefill | null;
    elargeConfig: Record<string, unknown> | null;
    environment: Record<string, string>;
  },
) {
  const { editing, prefill } = o;
  const stored = editing?.engine_spec;
  const secrets = prefill?.secretMounts ?? stored?.secret_mounts;
  return {
    name: f.name.trim(),
    description: f.description.trim(),
    engine_spec: {
      ...stored,
      engine: f.engine,
      model: f.model.trim(),
      served_model_name: optional(f.servedModelName),
      model_aliases: csv(f.aliasesCsv),
      port: Number(f.port),
      max_model_len: optionalNumber(f.maxModelLen),
      max_num_seqs: optionalNumber(f.maxNumSeqs),
      hbm_utilization: optionalNumber(f.hbmUtilization),
      compilation_cache_uri: optional(f.compilationCacheUri),
      reasoning_parser: optional(f.reasoningParser),
      tool_parser: optional(f.toolParser),
      command_override: optional(f.commandOverride),
      workflow_id: prefill?.workflowId ?? stored?.workflow_id ?? undefined,
      workflow_version: prefill?.workflowVersion ?? stored?.workflow_version ?? undefined,
      elarge_config: o.elargeConfig,
      easydel_runtime: f.engine === "esurge" ? (prefill?.easydelRuntime ?? stored?.easydel_runtime ?? null) : null,
      environment: o.environment,
      ...(secrets && Object.keys(secrets).length ? { secret_mounts: secrets } : {}),
    },
    capacity_policy: {
      ...editing?.capacity_policy,
      fleet: optional(f.fleet),
      shape: f.shape.trim(),
      pods: Number(f.pods),
      zones: f.zones,
      capacity_class: f.capacityClass,
      spot_strict: f.spotStrict,
      multi_zone_race_width: Number(f.raceWidth),
    },
    drain_policy: {
      ...editing?.drain_policy,
      soft_overlap_fraction: Number(f.softOverlapPct) / 100,
      max_soft_overlap_s: Number(f.maxSoftOverlapS),
      drain_timeout_s: Number(f.drainTimeoutS),
      hot_standby_replicas: Number(f.hotStandby),
    },
    autoscale_policy: {
      ...editing?.autoscale_policy,
      enabled: f.autoscaleEnabled,
      min_replicas: Number(f.minReplicas),
      target_replicas: Number(f.targetReplicas),
      max_replicas: Number(f.maxReplicas),
      scale_up_queue_threshold: Number(f.queueThreshold),
      scale_up_kv_utilization: Number(f.kvScaleUp),
      idle_scale_to_zero_s: Number(f.idleScaleZeroS),
    },
  };
}
