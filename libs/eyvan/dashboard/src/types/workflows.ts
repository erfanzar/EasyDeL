// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { AnyMap, OrgScope, PriorityBand, StrMap, Timestamps } from "./common";
import type { WorkloadDetail } from "./workloads";

export type WorkflowVisibility = "private" | "shared" | "team";
export type EasyDeLWorkflowMode =
  | "sft"
  | "preference"
  | "online_rl"
  | "agent_flow"
  | "distillation"
  | "reward"
  | "eval"
  | "serve"
  | "custom";
export type WorkflowHookTarget =
  | "pre_init"
  | "register_optimizer"
  | "reward_func"
  | "env_factory"
  | "data_transform"
  | "pre_action"
  | "post_action"
  | "custom_step";
export type HookInputValueType = "str" | "int" | "float" | "bool" | "json";
export type HookInvokeMode = "call" | "factory" | "pass_ref";
export type EasyDeLBenchmarkCategory = "math" | "science" | "coding" | "agentic" | "lm_eval";
type DiffKind = "added" | "removed" | "changed";

export interface WorkflowPackageSpec
  extends Partial<
    Record<"repo" | "ref" | "resolved_commit" | "subdirectory" | "package_spec" | "auth_secret_mount", string | null>
  > {
  id: string;
  kind: "git" | "pypi";
  label: string;
  extras: string[];
  no_deps: boolean;
  editable: boolean;
}
export type HookInputField = {
  name: string;
  value_type: HookInputValueType;
  default?: unknown;
  required: boolean;
  description: string;
};
export interface WorkflowCallableHook {
  id: string;
  label: string;
  target: WorkflowHookTarget;
  entrypoint: string;
  invoke_mode: HookInvokeMode;
  inputs: AnyMap;
  input_schema: HookInputField[];
  source_package_id?: string | null;
  enabled: boolean;
}
export interface EasyDeLRuntimeSpec
  extends Record<"repo" | "ref" | "python_executable" | "config_filename", string>,
    Record<"extra_dependencies" | "python_imports" | "extra_elarge_args", string[]> {
  install_mode: "easydel_setup" | "preinstalled" | "custom_setup";
  resolved_commit?: string | null;
  pin_ref: boolean;
  accelerator: "auto" | "tpu" | "cuda" | "cpu";
  torch_cpu: boolean;
  extra_packages: WorkflowPackageSpec[];
  python_hooks: WorkflowCallableHook[];
  custom_setup_script?: string | null;
  setup_timeout_seconds: number;
  workspace?: AnyMap | null;
}
export interface WorkflowHardwareTemplate
  extends Partial<Record<"fleet" | "shape" | "zone" | "cross_region_transfer_policy", string | null>>,
    Partial<Record<"checkpoint_hook" | "checkpoint_output_uri", string | null>>,
    Record<"pods" | "estimated_duration_seconds" | "checkpoint_grace_seconds", number>,
    Record<"max_retries" | "max_failure_retries" | "max_preemption_retries", number> {
  tpu_chips?: AnyMap | null;
  priority_band: PriorityBand;
  checkpointable: boolean;
  reclaim_policy: "requeue" | "stop";
  named_assets: string[];
}
export interface WorkflowTrackingTemplate {
  auto_link_eyvan_track: boolean;
  experiment_id?: string | null;
  run_group?: string | null;
  run_tags: string[];
  run_visibility?: WorkflowVisibility | null;
  report_progress: boolean;
}

export interface WorkflowRecord
  extends OrgScope,
    Timestamps,
    Record<"id" | "owner" | "name" | "description", string>,
    Record<"latest_version" | "launch_count" | "fork_count", number>,
    Partial<Record<"trainer_type" | "model_name" | "forked_from_id", string | null>>,
    Partial<
      Record<"last_launched_at" | "last_workload_id" | "latest_workload_state" | "latest_workload_id", string | null>
    >,
    Partial<Record<"packages_count" | "hooks_count", number>> {
  kind: "easydel_elarge";
  mode: EasyDeLWorkflowMode;
  actions: string[];
  tags: string[];
  visibility: WorkflowVisibility;
  shared_with: string[];
  forked_from_version?: number | null;
  archived: boolean;
  has_extensions?: boolean;
  can_manage?: boolean;
}
type WorkflowRevisionMeta = { version: number } & Record<
  "author" | "change_note" | "content_sha256" | "created_at",
  string
>;
export interface WorkflowRevisionRecord
  extends WorkflowRevisionMeta,
    Record<"environment" | "secret_mounts" | "labels", StrMap> {
  workflow_id: string;
  elarge_config: AnyMap;
  elarge_yaml_raw?: string | null;
  runtime: EasyDeLRuntimeSpec;
  hardware: WorkflowHardwareTemplate;
  tracking: WorkflowTrackingTemplate;
}
export type WorkflowRevisionSummary = WorkflowRevisionMeta & { packages_count: number; hooks_count: number };
export interface WorkflowLaunchRecord
  extends OrgScope,
    Record<"id" | "workflow_id" | "launched_by" | "workload_id" | "fleet" | "shape" | "created_at", string>,
    Partial<Record<"zone" | "resolved_commit" | "experiment_id", string | null>> {
  workflow_version: number;
  pods: number;
  overrides_summary: AnyMap;
}
export interface WorkflowLaunchItem
  extends Record<"workload_state" | "workload_cell_id" | "tracker_run_id" | "tracker_run_status", string | null> {
  launch: WorkflowLaunchRecord;
  workload_spend_usd: number | null;
  workload_duration_seconds: number | null;
  tracker_metrics: AnyMap | null;
}
export type WorkflowForkParentSummary = {
  id: string;
  name: string | null;
  owner: string | null;
  version: number | null;
  viewable: boolean;
};
export interface WorkflowForkChildSummary {
  id: string;
  name: string;
  owner: string;
  forked_from_version?: number | null;
  latest_version: number;
  updated_at?: string;
  launch_count?: number;
}

export interface EasyDeLModePreset extends Record<"id" | "label" | "description", string> {
  default_trainer?: string | null;
  trainers: string[];
  default_actions: Array<string | AnyMap>;
  template: AnyMap;
}
export interface EasyDeLTrainerSummary
  extends Record<"id" | "class" | "module" | "family" | "summary" | "elarge_trainer_type", string> {
  trainer?: string;
  aliases?: string[];
  launch_inputs?: Record<string, { required: boolean; why: string }>;
}
export interface EasyDeLFieldSchema
  extends Partial<
    Record<"default_expr" | "default_factory" | "help" | "doc" | "inherited_from" | "essential", string>
  > {
  name: string;
  type: string;
  required?: boolean;
  default?: unknown;
  elarge_default?: unknown;
  init_only?: boolean;
  accepts?: string[];
  choices?: unknown[];
  choices_allow_list?: boolean;
}
export interface EasyDeLSectionSchema {
  fields?: Record<string, { type?: string; default?: unknown; description?: string; choices?: unknown[] }>;
  [key: string]: unknown;
}
export type EasyDeLParserEntry = { id: string; aliases?: string[]; class?: string; module?: string; summary?: string };
export interface EasyDeLEnvironmentEntry extends EasyDeLParserEntry {
  name?: string;
  protocol?: string;
  requires_git?: boolean;
  init_params?: string[];
  [key: string]: unknown;
}
export interface EasyDeLBenchmarkSpec
  extends Record<"id" | "display_name" | "description" | "grader" | "primary_metric", string>,
    Partial<Record<"num_items" | "default_max_tokens" | "default_temperature" | "default_top_p", number | null>> {
  category: EasyDeLBenchmarkCategory | string;
  runner: "api" | "harbor" | "lm_eval" | string;
  dataset?: string | null;
  aliases: string[];
  default_k: number;
  requires_code_execution: boolean;
  requires_docker: boolean;
  default_agent?: string | null;
}
export interface EasyDeLCatalogResponse {
  etag: string;
  catalog_sha256: string;
  easydel_revision?: string | null;
  schema_revision?: string | null;
  modes: Record<string, EasyDeLModePreset>;
  trainers: EasyDeLTrainerSummary[];
  trainers_by_family: Record<string, EasyDeLTrainerSummary[]>;
  benchmarks?: EasyDeLBenchmarkSpec[];
  benchmarks_by_category?: Record<string, EasyDeLBenchmarkSpec[]>;
  elarge_schema: Record<"root_keys" | "auxiliary_roles" | "enums", AnyMap> & {
    sections: Record<string, EasyDeLSectionSchema>;
    elarge_only_trainer_keys: string[];
    elarge_environment_trainer_keys: string[];
  };
  environments: Record<"registered" | "harnesses", Array<string | EasyDeLEnvironmentEntry>>;
  tool_parsers: Array<string | EasyDeLParserEntry>;
  reasoning_parsers: Array<string | EasyDeLParserEntry>;
  actions: Record<string, { aliases?: string[]; params?: AnyMap; deprecated_params?: string[] }>;
}
export interface EasyDeLTrainerSchemaResponse
  extends EasyDeLTrainerSummary,
    Record<"mro" | "elarge_only_keys" | "elarge_environment_keys", string[]> {
  trainer: string;
  aliases: string[];
  essential: Array<{ field: string; why: string }>;
  essential_one_of: Array<{ fields: string[]; why: string }>;
  launch_inputs: Record<string, { required: boolean; why: string }>;
  elarge_defaults: AnyMap;
  constraints: Array<{ if: string; message?: string; fields: string[]; declared_in: string }>;
  total_fields: number;
  fields: EasyDeLFieldSchema[];
  yaml_launch_note?: string;
}

export type EasyDeLValidationIssue = { code: string; path: string; message: string; suggestion?: string };
export type EasyDeLSizingMemoryBreakdown = { total_gib: number } & Partial<
  Record<
    "parameters_gib" | "gradients_gib" | "optimizer_gib" | "reference_gib" | "activations_gib" | "generation_gib",
    number
  >
>;
export interface EasyDeLSelectedHardwareSizing
  extends Record<"chips" | "total_hbm_gib" | "per_chip_gib" | "utilization", number> {
  shape?: string;
  pods?: number;
  hbm_per_chip_gib?: number;
  fits: boolean;
}
export interface EasyDeLSizingEstimate
  extends Partial<Record<"parameters" | "active_parameters" | "inferred_parameters", number>>,
    Partial<Record<"total_chips" | "estimated_hbm_gib" | "available_hbm_gib", number>> {
  estimate?: EasyDeLSizingMemoryBreakdown;
  selected_hardware?: EasyDeLSelectedHardwareSizing;
  recommended?: string | null;
  fits?:
    | boolean
    | Array<
        { accelerator_type: string } & Record<"chips" | "hbm_per_chip_gib" | "per_chip_gib" | "utilization", number>
      >;
  notes?: string[];
  [key: string]: unknown;
}

export interface EasyDeLValidateRequest
  extends Partial<OrgScope>,
    Partial<Record<"environment" | "secret_mounts", StrMap>> {
  elarge_config?: AnyMap;
  elarge_yaml?: string;
  runtime?: Partial<EasyDeLRuntimeSpec>;
  hardware?: Partial<WorkflowHardwareTemplate>;
}
export interface EasyDeLValidateResponse {
  valid: boolean;
  normalized_config: AnyMap | null;
  canonical_yaml: string | null;
  errors: EasyDeLValidationIssue[];
  warnings: EasyDeLValidationIssue[];
  sizing: EasyDeLSizingEstimate | null;
}
export type EasyDeLRenderRequest = EasyDeLValidateRequest & {
  tracking?: Partial<WorkflowTrackingTemplate>;
  workflow_meta?: AnyMap;
  resolve_refs?: boolean;
};
export interface EasyDeLRenderResponse {
  yaml: string;
  launcher_python: string | null;
  command: string;
  setup?: AnyMap | null;
  setup_summary: AnyMap;
  dependencies: string[];
  tracking_env: StrMap;
  warnings: string[];
}

export interface WorkflowListOptions
  extends Partial<Record<"trainer_type" | "tag" | "owner" | "forked_from_id" | "q" | "cursor", string>> {
  scope?: "all" | "mine" | "shared" | "team";
  mode?: EasyDeLWorkflowMode;
  include_archived?: boolean;
  limit?: number;
}
export type WorkflowListResponse = { items: WorkflowRecord[]; total: number; next_cursor?: string | null };
export interface WorkflowCreateRequest extends EasyDeLValidateRequest {
  name: string;
  description?: string;
  mode?: EasyDeLWorkflowMode;
  tags?: string[];
  visibility?: WorkflowVisibility;
  shared_with?: string[];
  tracking?: Partial<WorkflowTrackingTemplate>;
  labels?: StrMap;
  change_note?: string;
}
export type WorkflowCreateResponse = { workflow: WorkflowRecord; revision: WorkflowRevisionRecord };
export type WorkflowForkResponse = WorkflowCreateResponse;
export type WorkflowPatchResponse = WorkflowCreateResponse & { created_new_revision: boolean };
export type WorkflowDeleteResponse = { workflow_id: string; archived: boolean; deleted: boolean };
export type WorkflowRevisionsResponse = { workflow_id: string; revisions: WorkflowRevisionSummary[] };
export type WorkflowRevisionResponse = { workflow_id: string; revision: WorkflowRevisionRecord };
export type WorkflowLaunchesResponse = { workflow_id: string; launches: WorkflowLaunchItem[] };
export interface WorkflowDetailResponse {
  workflow: WorkflowRecord;
  latest_revision: WorkflowRevisionRecord;
  can_manage: boolean;
  fork_parent: WorkflowForkParentSummary | null;
  forks: WorkflowForkChildSummary[];
  recent_launches: WorkflowLaunchItem[];
}
export interface WorkflowPatchRequest extends Omit<WorkflowCreateRequest, "name"> {
  expected_version?: number;
  name?: string;
  archived?: boolean;
  re_resolve_refs?: boolean;
}

export type WorkflowSemanticChange = {
  category?: string;
  path: string;
  kind?: DiffKind | string;
  before?: unknown;
  after?: unknown;
  summary?: string;
};
type NamedDiffBase = { id: string; label: string; kind: DiffKind; before: AnyMap | null; after: AnyMap | null };
export type WorkflowPackageDiffEntry = NamedDiffBase & { changed_fields: string[] };
export type WorkflowHookInputDiffEntry = { name: string; kind: DiffKind; before: unknown; after: unknown };
export type WorkflowHookDiffEntry = NamedDiffBase & {
  target?: string | null;
  input_changes: WorkflowHookInputDiffEntry[];
};
export interface WorkflowDiffResponse {
  left_label: string;
  right_label: string;
  semantic_changes: WorkflowSemanticChange[];
  yaml_unified_diff: string;
  packages_diff: WorkflowPackageDiffEntry[];
  hooks_diff: WorkflowHookDiffEntry[];
}
export interface WorkflowForkRequest
  extends Partial<OrgScope>,
    Partial<Record<"target_org_id" | "target_project_id" | "name" | "description", string>> {
  source_version?: number;
  visibility?: WorkflowVisibility;
  preserve_allowed_secret_mounts?: boolean;
}

interface LaunchHardwareOverrides
  extends Partial<OrgScope>,
    Partial<Record<"name" | "fleet" | "shape" | "zone", string>> {
  pods?: number;
  tpu_chips?: AnyMap | null;
  priority_band?: PriorityBand;
  estimated_duration_seconds?: number;
  experiment_id?: string | null;
  secret_mounts_override?: StrMap | null;
}
export interface WorkflowLaunchRequest extends LaunchHardwareOverrides {
  version?: number;
  config_overrides?: AnyMap;
  hook_inputs_overrides?: Record<string, AnyMap>;
  ref_override?: string | null;
}
export type WorkflowLaunchResponse = { launch: WorkflowLaunchRecord; workload: WorkloadDetail | AnyMap };

export type EvalLiveEndpointInput = {
  openai_url: string;
  anthropic_url?: string | null;
  served_model: string;
  api_key_secret_mount?: string | null;
};
export type EvalOptionsInput = Partial<Record<"max_tokens" | "k" | "temperature" | "top_p" | "concurrency", number>> &
  Partial<Record<"claude_max_output_tokens" | "max_retries" | "num_fewshot" | "limit", number>> &
  Partial<Record<"reasoning_effort" | "agent" | "output_dir", string>>;
export interface EvalKickoffRequest extends LaunchHardwareOverrides {
  inference_workflow_id?: string;
  inference_version?: number;
  live_endpoint?: EvalLiveEndpointInput;
  benchmarks: string[];
  eval_options?: EvalOptionsInput;
  runtime?: Partial<EasyDeLRuntimeSpec>;
  run_group?: string | null;
  run_tags?: string[];
  save_as_workflow?: boolean;
  visibility?: WorkflowVisibility;
}
export type EvalKickoffResponse = {
  workload: WorkloadDetail | AnyMap;
  workflow: WorkflowRecord | null;
  launch: WorkflowLaunchRecord | null;
  eval_config: AnyMap;
  benchmarks: string[];
};
export type EvaluationBenchmarkMetrics = Record<string, number | string | null>;
export interface EvaluationRunSummary
  extends Record<"workload_id" | "name" | "state" | "submitted_by" | "created_at", string>,
    Record<"fleet" | "shape" | "inference_workflow_id" | "inference_workflow_name", string | null>,
    Record<"workflow_id" | "tracker_run_id" | "tracker_run_status", string | null> {
  pods: number;
  spend_usd: number | null;
  duration_seconds: number | null;
  benchmarks: string[];
  live_metrics: Record<string, EvaluationBenchmarkMetrics>;
  raw_metrics: AnyMap;
}
export type EvaluationListResponse = { items: EvaluationRunSummary[]; total: number };
