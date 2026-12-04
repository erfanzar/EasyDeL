// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { PriorityBand } from "./common";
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

export interface WorkflowPackageSpec {
  id: string;
  kind: "git" | "pypi";
  label: string;
  repo?: string | null;
  ref?: string | null;
  resolved_commit?: string | null;
  subdirectory?: string | null;
  extras: string[];
  package_spec?: string | null;
  no_deps: boolean;
  editable: boolean;
  auth_secret_mount?: string | null;
}

export interface HookInputField {
  name: string;
  value_type: HookInputValueType;
  default?: unknown;
  required: boolean;
  description: string;
}

export interface WorkflowCallableHook {
  id: string;
  label: string;
  target: WorkflowHookTarget;
  entrypoint: string;
  invoke_mode: HookInvokeMode;
  inputs: Record<string, unknown>;
  input_schema: HookInputField[];
  source_package_id?: string | null;
  enabled: boolean;
}

export interface EasyDeLRuntimeSpec {
  install_mode: "easydel_setup" | "preinstalled" | "custom_setup";
  repo: string;
  ref: string;
  resolved_commit?: string | null;
  pin_ref: boolean;
  accelerator: "auto" | "tpu" | "cuda" | "cpu";
  torch_cpu: boolean;
  extra_dependencies: string[];
  extra_packages: WorkflowPackageSpec[];
  python_imports: string[];
  python_hooks: WorkflowCallableHook[];
  python_executable: string;
  config_filename: string;
  extra_elarge_args: string[];
  custom_setup_script?: string | null;
  setup_timeout_seconds: number;
  workspace?: Record<string, unknown> | null;
}

export interface WorkflowHardwareTemplate {
  fleet?: string | null;
  shape?: string | null;
  pods: number;
  zone?: string | null;
  tpu_chips?: Record<string, unknown> | null;
  priority_band: PriorityBand;
  estimated_duration_seconds: number;
  max_retries: number;
  max_failure_retries: number;
  max_preemption_retries: number;
  checkpointable: boolean;
  checkpoint_hook?: string | null;
  checkpoint_output_uri?: string | null;
  checkpoint_grace_seconds: number;
  reclaim_policy: "requeue" | "stop";
  named_assets: string[];
  cross_region_transfer_policy?: string | null;
}

export interface WorkflowTrackingTemplate {
  auto_link_eyvan_track: boolean;
  experiment_id?: string | null;
  run_group?: string | null;
  run_tags: string[];
  run_visibility?: WorkflowVisibility | null;
  report_progress: boolean;
}

export interface WorkflowRecord {
  id: string;
  org_id: string;
  project_id: string;
  owner: string;
  name: string;
  description: string;
  kind: "easydel_elarge";
  mode: EasyDeLWorkflowMode;
  trainer_type?: string | null;
  actions: string[];
  model_name?: string | null;
  tags: string[];
  visibility: WorkflowVisibility;
  shared_with: string[];
  forked_from_id?: string | null;
  forked_from_version?: number | null;
  latest_version: number;
  launch_count: number;
  fork_count: number;
  last_launched_at?: string | null;
  last_workload_id?: string | null;
  archived: boolean;
  created_at: string;
  updated_at: string;
  /** Live server enrichments on list summary items (`GET /api/v1/workflows`). */
  latest_workload_state?: string | null;
  latest_workload_id?: string | null;
  has_extensions?: boolean;
  packages_count?: number;
  hooks_count?: number;
  can_manage?: boolean;
}

export interface WorkflowRevisionRecord {
  workflow_id: string;
  version: number;
  author: string;
  change_note: string;
  elarge_config: Record<string, unknown>;
  elarge_yaml_raw?: string | null;
  runtime: EasyDeLRuntimeSpec;
  hardware: WorkflowHardwareTemplate;
  tracking: WorkflowTrackingTemplate;
  environment: Record<string, string>;
  secret_mounts: Record<string, string>;
  labels: Record<string, string>;
  content_sha256: string;
  created_at: string;
}

export interface WorkflowRevisionSummary {
  version: number;
  author: string;
  change_note: string;
  content_sha256: string;
  created_at: string;
  packages_count: number;
  hooks_count: number;
}

export interface WorkflowLaunchRecord {
  id: string;
  workflow_id: string;
  workflow_version: number;
  org_id: string;
  project_id: string;
  launched_by: string;
  workload_id: string;
  fleet: string;
  shape: string;
  pods: number;
  zone?: string | null;
  resolved_commit?: string | null;
  experiment_id?: string | null;
  overrides_summary: Record<string, unknown>;
  created_at: string;
}

export interface WorkflowLaunchItem {
  launch: WorkflowLaunchRecord;
  workload_state: string | null;
  workload_spend_usd: number | null;
  workload_duration_seconds: number | null;
  workload_cell_id: string | null;
  tracker_run_id: string | null;
  tracker_run_status: string | null;
  tracker_metrics: Record<string, unknown> | null;
}

export interface WorkflowForkParentSummary {
  id: string;
  name: string | null;
  owner: string | null;
  version: number | null;
  viewable: boolean;
}

export interface WorkflowForkChildSummary {
  id: string;
  name: string;
  owner: string;
  forked_from_version?: number | null;
  latest_version: number;
  updated_at?: string;
  launch_count?: number;
}

export interface EasyDeLModePreset {
  id: string;
  label: string;
  description: string;
  default_trainer?: string | null;
  trainers: string[];
  default_actions: Array<string | Record<string, unknown>>;
  template: Record<string, unknown>;
}

export interface EasyDeLTrainerSummary {
  id: string;
  trainer?: string;
  class: string;
  module: string;
  family: string;
  summary: string;
  aliases?: string[];
  elarge_trainer_type: string;
  launch_inputs?: Record<string, { required: boolean; why: string }>;
}

export interface EasyDeLFieldSchema {
  name: string;
  type: string;
  required?: boolean;
  default?: unknown;
  default_expr?: string;
  default_factory?: string;
  elarge_default?: unknown;
  init_only?: boolean;
  help?: string;
  doc?: string;
  accepts?: string[];
  choices?: unknown[];
  choices_allow_list?: boolean;
  inherited_from?: string;
  essential?: string;
}

export interface EasyDeLSectionSchema {
  fields?: Record<string, { type?: string; default?: unknown; description?: string; choices?: unknown[] }>;
  [key: string]: unknown;
}

export interface EasyDeLParserEntry {
  id: string;
  aliases?: string[];
  class?: string;
  module?: string;
  summary?: string;
}

export interface EasyDeLEnvironmentEntry {
  id: string;
  name?: string;
  aliases?: string[];
  class?: string;
  module?: string;
  summary?: string;
  protocol?: string;
  requires_git?: boolean;
  init_params?: string[];
  [key: string]: unknown;
}

export type EasyDeLBenchmarkCategory = "math" | "science" | "coding" | "agentic" | "lm_eval";

export interface EasyDeLBenchmarkSpec {
  id: string;
  display_name: string;
  category: EasyDeLBenchmarkCategory | string;
  runner: "api" | "harbor" | "lm_eval" | string;
  description: string;
  dataset?: string | null;
  aliases: string[];
  num_items?: number | null;
  default_k: number;
  default_max_tokens?: number | null;
  default_temperature?: number | null;
  default_top_p?: number | null;
  grader: string;
  primary_metric: string;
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
  elarge_schema: {
    root_keys: Record<string, unknown>;
    sections: Record<string, EasyDeLSectionSchema>;
    auxiliary_roles: Record<string, unknown>;
    enums: Record<string, unknown>;
    elarge_only_trainer_keys: string[];
    elarge_environment_trainer_keys: string[];
  };
  environments: {
    registered: Array<string | EasyDeLEnvironmentEntry>;
    harnesses: Array<string | EasyDeLEnvironmentEntry>;
  };
  tool_parsers: Array<string | EasyDeLParserEntry>;
  reasoning_parsers: Array<string | EasyDeLParserEntry>;
  actions: Record<string, { aliases?: string[]; params?: Record<string, unknown>; deprecated_params?: string[] }>;
}

export interface EasyDeLTrainerSchemaResponse {
  id: string;
  trainer: string;
  class: string;
  module: string;
  family: string;
  summary: string;
  mro: string[];
  aliases: string[];
  elarge_trainer_type: string;
  essential: Array<{ field: string; why: string }>;
  essential_one_of: Array<{ fields: string[]; why: string }>;
  launch_inputs: Record<string, { required: boolean; why: string }>;
  elarge_defaults: Record<string, unknown>;
  elarge_only_keys: string[];
  elarge_environment_keys: string[];
  constraints: Array<{ if: string; message?: string; fields: string[]; declared_in: string }>;
  total_fields: number;
  fields: EasyDeLFieldSchema[];
  yaml_launch_note?: string;
}

export interface EasyDeLValidationIssue {
  code: string;
  path: string;
  message: string;
  suggestion?: string;
}

export interface EasyDeLSizingMemoryBreakdown {
  parameters_gib?: number;
  gradients_gib?: number;
  optimizer_gib?: number;
  reference_gib?: number;
  activations_gib?: number;
  generation_gib?: number;
  total_gib: number;
}

export interface EasyDeLSelectedHardwareSizing {
  shape?: string;
  pods?: number;
  chips: number;
  hbm_per_chip_gib?: number;
  total_hbm_gib: number;
  per_chip_gib: number;
  utilization: number;
  fits: boolean;
}

export interface EasyDeLSizingEstimate {
  parameters?: number;
  active_parameters?: number;
  inferred_parameters?: number;
  estimate?: EasyDeLSizingMemoryBreakdown;
  selected_hardware?: EasyDeLSelectedHardwareSizing;
  recommended?: string | null;
  fits?:
    | boolean
    | Array<{
        accelerator_type: string;
        chips: number;
        hbm_per_chip_gib: number;
        per_chip_gib: number;
        utilization: number;
      }>;
  notes?: string[];
  total_chips?: number;
  estimated_hbm_gib?: number;
  available_hbm_gib?: number;
  [key: string]: unknown;
}

export interface EasyDeLValidateRequest {
  org_id?: string;
  project_id?: string;
  elarge_config?: Record<string, unknown>;
  elarge_yaml?: string;
  runtime?: Partial<EasyDeLRuntimeSpec>;
  hardware?: Partial<WorkflowHardwareTemplate>;
  environment?: Record<string, string>;
  secret_mounts?: Record<string, string>;
}

export interface EasyDeLValidateResponse {
  valid: boolean;
  normalized_config: Record<string, unknown> | null;
  canonical_yaml: string | null;
  errors: EasyDeLValidationIssue[];
  warnings: EasyDeLValidationIssue[];
  sizing: EasyDeLSizingEstimate | null;
}

export interface EasyDeLRenderRequest extends EasyDeLValidateRequest {
  tracking?: Partial<WorkflowTrackingTemplate>;
  workflow_meta?: Record<string, unknown>;
  resolve_refs?: boolean;
}

export interface EasyDeLRenderResponse {
  yaml: string;
  launcher_python: string | null;
  command: string;
  setup?: Record<string, unknown> | null;
  setup_summary: Record<string, unknown>;
  dependencies: string[];
  tracking_env: Record<string, string>;
  warnings: string[];
}

export interface WorkflowListOptions {
  scope?: "all" | "mine" | "shared" | "team";
  mode?: EasyDeLWorkflowMode;
  trainer_type?: string;
  tag?: string;
  owner?: string;
  forked_from_id?: string;
  include_archived?: boolean;
  q?: string;
  limit?: number;
  cursor?: string;
}

export interface WorkflowListResponse {
  items: WorkflowRecord[];
  total: number;
  next_cursor?: string | null;
}

export interface WorkflowCreateRequest {
  org_id?: string;
  project_id?: string;
  name: string;
  description?: string;
  mode?: EasyDeLWorkflowMode;
  tags?: string[];
  visibility?: WorkflowVisibility;
  shared_with?: string[];
  elarge_config?: Record<string, unknown>;
  elarge_yaml?: string;
  runtime?: Partial<EasyDeLRuntimeSpec>;
  hardware?: Partial<WorkflowHardwareTemplate>;
  tracking?: Partial<WorkflowTrackingTemplate>;
  environment?: Record<string, string>;
  secret_mounts?: Record<string, string>;
  labels?: Record<string, string>;
  change_note?: string;
}

export interface WorkflowCreateResponse {
  workflow: WorkflowRecord;
  revision: WorkflowRevisionRecord;
}

export interface WorkflowDetailResponse {
  workflow: WorkflowRecord;
  latest_revision: WorkflowRevisionRecord;
  can_manage: boolean;
  fork_parent: WorkflowForkParentSummary | null;
  forks: WorkflowForkChildSummary[];
  recent_launches: WorkflowLaunchItem[];
}

export interface WorkflowPatchRequest {
  org_id?: string;
  project_id?: string;
  expected_version?: number;
  name?: string;
  description?: string;
  mode?: EasyDeLWorkflowMode;
  tags?: string[];
  visibility?: WorkflowVisibility;
  shared_with?: string[];
  archived?: boolean;
  elarge_config?: Record<string, unknown>;
  elarge_yaml?: string;
  runtime?: Partial<EasyDeLRuntimeSpec>;
  hardware?: Partial<WorkflowHardwareTemplate>;
  tracking?: Partial<WorkflowTrackingTemplate>;
  environment?: Record<string, string>;
  secret_mounts?: Record<string, string>;
  labels?: Record<string, string>;
  change_note?: string;
  re_resolve_refs?: boolean;
}

export interface WorkflowPatchResponse {
  workflow: WorkflowRecord;
  revision: WorkflowRevisionRecord;
  created_new_revision: boolean;
}

export interface WorkflowDeleteResponse {
  workflow_id: string;
  archived: boolean;
  deleted: boolean;
}

export interface WorkflowRevisionsResponse {
  workflow_id: string;
  revisions: WorkflowRevisionSummary[];
}

export interface WorkflowRevisionResponse {
  workflow_id: string;
  revision: WorkflowRevisionRecord;
}

export interface WorkflowSemanticChange {
  category?: string;
  path: string;
  kind?: "added" | "removed" | "changed" | string;
  before?: unknown;
  after?: unknown;
  summary?: string;
}

export interface WorkflowPackageDiffEntry {
  id: string;
  label: string;
  kind: "added" | "removed" | "changed";
  before: Record<string, unknown> | null;
  after: Record<string, unknown> | null;
  changed_fields: string[];
}

export interface WorkflowHookInputDiffEntry {
  name: string;
  kind: "added" | "removed" | "changed";
  before: unknown;
  after: unknown;
}

export interface WorkflowHookDiffEntry {
  id: string;
  label: string;
  target?: string | null;
  kind: "added" | "removed" | "changed";
  before: Record<string, unknown> | null;
  after: Record<string, unknown> | null;
  input_changes: WorkflowHookInputDiffEntry[];
}

export interface WorkflowDiffResponse {
  left_label: string;
  right_label: string;
  semantic_changes: WorkflowSemanticChange[];
  yaml_unified_diff: string;
  packages_diff: WorkflowPackageDiffEntry[];
  hooks_diff: WorkflowHookDiffEntry[];
}

export interface WorkflowForkRequest {
  org_id?: string;
  project_id?: string;
  target_org_id?: string;
  target_project_id?: string;
  source_version?: number;
  name?: string;
  description?: string;
  visibility?: WorkflowVisibility;
  preserve_allowed_secret_mounts?: boolean;
}

export interface WorkflowForkResponse {
  workflow: WorkflowRecord;
  revision: WorkflowRevisionRecord;
}

export interface WorkflowLaunchRequest {
  org_id?: string;
  project_id?: string;
  version?: number;
  name?: string;
  fleet?: string;
  shape?: string;
  pods?: number;
  zone?: string;
  tpu_chips?: Record<string, unknown> | null;
  priority_band?: PriorityBand;
  estimated_duration_seconds?: number;
  experiment_id?: string | null;
  config_overrides?: Record<string, unknown>;
  hook_inputs_overrides?: Record<string, Record<string, unknown>>;
  ref_override?: string | null;
  secret_mounts_override?: Record<string, string> | null;
}

export interface WorkflowLaunchResponse {
  launch: WorkflowLaunchRecord;
  workload: WorkloadDetail | Record<string, unknown>;
}

export interface WorkflowLaunchesResponse {
  workflow_id: string;
  launches: WorkflowLaunchItem[];
}

export interface EvalLiveEndpointInput {
  openai_url: string;
  anthropic_url?: string | null;
  served_model: string;
  api_key_secret_mount?: string | null;
}

export interface EvalOptionsInput {
  max_tokens?: number;
  reasoning_effort?: string;
  k?: number;
  temperature?: number;
  top_p?: number;
  concurrency?: number;
  agent?: string;
  claude_max_output_tokens?: number;
  max_retries?: number;
  num_fewshot?: number;
  limit?: number;
  output_dir?: string;
}

export interface EvalKickoffRequest {
  org_id?: string;
  project_id?: string;
  name?: string;
  inference_workflow_id?: string;
  inference_version?: number;
  live_endpoint?: EvalLiveEndpointInput;
  benchmarks: string[];
  eval_options?: EvalOptionsInput;
  fleet?: string;
  shape?: string;
  pods?: number;
  zone?: string;
  tpu_chips?: Record<string, unknown> | null;
  priority_band?: PriorityBand;
  estimated_duration_seconds?: number;
  runtime?: Partial<EasyDeLRuntimeSpec>;
  experiment_id?: string | null;
  run_group?: string | null;
  run_tags?: string[];
  save_as_workflow?: boolean;
  visibility?: WorkflowVisibility;
  secret_mounts_override?: Record<string, string> | null;
}

export interface EvalKickoffResponse {
  workload: WorkloadDetail | Record<string, unknown>;
  workflow: WorkflowRecord | null;
  launch: WorkflowLaunchRecord | null;
  eval_config: Record<string, unknown>;
  benchmarks: string[];
}

export type EvaluationBenchmarkMetrics = Record<string, number | string | null>;

export interface EvaluationRunSummary {
  workload_id: string;
  name: string;
  state: string;
  submitted_by: string;
  fleet: string | null;
  shape: string | null;
  pods: number;
  created_at: string;
  spend_usd: number | null;
  duration_seconds: number | null;
  inference_workflow_id: string | null;
  inference_workflow_name: string | null;
  workflow_id: string | null;
  benchmarks: string[];
  tracker_run_id: string | null;
  tracker_run_status: string | null;
  live_metrics: Record<string, EvaluationBenchmarkMetrics>;
  raw_metrics: Record<string, unknown>;
}

export interface EvaluationListResponse {
  items: EvaluationRunSummary[];
  total: number;
}
