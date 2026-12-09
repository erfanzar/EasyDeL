// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { EasyDeLRuntimeSpec } from "./workflows";

export type InferenceEngineKind = "esurge" | "vllm" | "sglang" | "custom";

export type InferenceDeploymentState = "active" | "paused" | "scaled_to_zero" | "deleting" | "deleted";

export type InferenceReplicaState =
  | "provisioning"
  | "warming"
  | "ready"
  | "preemption_warn"
  | "draining"
  | "replacing"
  | "terminated";

export type InterruptionKind = "spot_preemption" | "scheduled_maintenance" | "host_unhealthy" | "operator_drain";

export type InterruptionSource = "worker_metadata" | "provider_poll" | "operator";

export type InferenceDecisionKind =
  | "scale_out"
  | "scale_in"
  | "scale_to_zero"
  | "wake_from_zero"
  | "proactive_replace"
  | "drain_start"
  | "retire_replica"
  | "health_replace";

export interface HostInterruptionNotice {
  kind: InterruptionKind;
  source: InterruptionSource;
  detected_at: string;
  deadline_at?: string | null;
  notice_window_s?: number | null;
  detail: string;
}

export interface InferenceEngineSpec {
  engine: InferenceEngineKind;
  model: string;
  served_model_name?: string | null;
  model_aliases: string[];
  port: number;
  metrics_port?: number | null;
  metrics_path: string;
  health_path: string;
  max_model_len?: number | null;
  max_num_seqs?: number | null;
  max_num_batched_tokens?: number | null;
  hbm_utilization?: number | null;
  tensor_parallel_size?: number | null;
  dtype: string;
  enable_prefix_caching: boolean;
  reasoning_parser?: string | null;
  tool_parser?: string | null;
  compilation_cache_uri?: string | null;
  workflow_id?: string | null;
  workflow_version?: number | null;
  elarge_config?: Record<string, unknown> | null;
  easydel_runtime?: EasyDeLRuntimeSpec | null;
  extra_args: string[];
  command_override?: string | null;
  environment: Record<string, string>;
  secret_mounts: Record<string, string>;
  dependencies: string[];
}

export interface InferenceCapacityPolicy {
  fleet?: string | null;
  shape: string;
  pods: number;
  zones: string[];
  capacity_class: string;
  spot_strict: boolean;
  multi_zone_race_width: number;
}

export interface InferenceDrainPolicy {
  soft_overlap_fraction: number;
  max_soft_overlap_s: number;
  min_overlap_notice_s: number;
  drain_timeout_s: number;
  safety_margin_s: number;
  max_surge_replicas: number;
  hot_standby_replicas: number;
  unhealthy_failure_threshold: number;
}

export interface InferenceAutoscalePolicy {
  enabled: boolean;
  min_replicas: number;
  target_replicas: number;
  max_replicas: number;
  target_inflight_per_replica: number;
  scale_up_queue_threshold: number;
  scale_up_kv_utilization: number;
  scale_down_kv_utilization: number;
  scale_up_cooldown_s: number;
  scale_down_cooldown_s: number;
  idle_scale_to_zero_s: number;
  max_scale_up_step: number;
  max_scale_down_step: number;
  telemetry_staleness_s: number;
  cold_start_hold_timeout_s: number;
}

export interface InferenceRouterPolicy {
  prefix_chunk_chars: number;
  prefix_ttl_s: number;
  prefix_max_entries: number;
  weight_prefix_hit: number;
  weight_load: number;
  weight_kv_pressure: number;
  weight_ttft: number;
  kv_soft_limit: number;
  preemption_warn_penalty: number;
  max_connect_retries: number;
  request_timeout_s: number;
}

export interface InferenceReplicaTelemetry {
  running_requests: number;
  waiting_requests: number;
  kv_cache_utilization?: number | null;
  active_tokens: number;
  tokens_per_second?: number | null;
  engine_cache_hit_rate?: number | null;
  ttft_ms_ewma?: number | null;
  tpot_ms_ewma?: number | null;
  max_generation_slots?: number | null;
  consecutive_health_failures: number;
  observed_at?: string | null;
}

export interface InferenceDeploymentRecord {
  id: string;
  slug: string;
  name: string;
  description: string;
  org_id: string;
  project_id: string;
  owner: string;
  coordinator_workload_id: string;
  state: InferenceDeploymentState;
  desired_replicas: number;
  revision: number;
  engine_spec: InferenceEngineSpec;
  capacity_policy: InferenceCapacityPolicy;
  drain_policy: InferenceDrainPolicy;
  autoscale_policy: InferenceAutoscalePolicy;
  router_policy: InferenceRouterPolicy;
  api_key_prefix: string;
  api_key_rotated_at: string;
  last_request_at?: string | null;
  created_at: string;
  updated_at: string;
}

export interface InferenceReplicaRecord {
  deployment_id: string;
  replica_id: string;
  deployment_revision: number;
  workload_generation: number;
  cell_id?: string | null;
  zone?: string | null;
  endpoint_url?: string | null;
  metrics_url?: string | null;
  state: InferenceReplicaState;
  is_surge: boolean;
  replacing_replica_id?: string | null;
  replaced_by_replica_id?: string | null;
  interruption_notice?: HostInterruptionNotice | null;
  soft_overlap_until?: string | null;
  drain_started_at?: string | null;
  drain_deadline_at?: string | null;
  telemetry: InferenceReplicaTelemetry;
  ready_at?: string | null;
  created_at: string;
  updated_at: string;
}

export interface InferenceDecisionRecord {
  deployment_id: string;
  sequence: number;
  kind: InferenceDecisionKind;
  from_replicas: number;
  to_replicas: number;
  replica_id?: string | null;
  replacement_replica_id?: string | null;
  reason: string;
  metrics_snapshot: Record<string, unknown>;
  decided_at: string;
}

export interface InferenceFleetAggregate {
  ready_replicas: number;
  warming_replicas: number;
  provisioning_replicas: number;
  preemption_warn_replicas: number;
  draining_replicas: number;
  total_running_requests: number;
  total_waiting_requests: number;
  mean_kv_utilization?: number | null;
  total_tokens_per_second: number;
  mean_prefix_hit_rate?: number | null;
  mean_ttft_ms?: number | null;
  mean_tpot_ms?: number | null;
}

export interface InferenceDeploymentListItem {
  deployment: InferenceDeploymentRecord;
  summary: InferenceFleetAggregate;
  unified_endpoint_path: string;
  deployment_endpoint_path: string;
  can_manage: boolean;
}

export interface InferenceDeploymentCreateRequest {
  org_id?: string;
  project_id?: string;
  slug: string;
  name: string;
  description?: string;
  engine_spec: Partial<InferenceEngineSpec> & { engine: InferenceEngineKind; model?: string };
  capacity_policy: Partial<InferenceCapacityPolicy> & { shape: string };
  drain_policy?: Partial<InferenceDrainPolicy>;
  autoscale_policy?: Partial<InferenceAutoscalePolicy>;
  router_policy?: Partial<InferenceRouterPolicy>;
  api_key?: string;
  idempotency_key?: string;
}

export interface InferenceDeploymentCreateResponse {
  deployment: InferenceDeploymentRecord;
  api_key?: string | null;
  replayed: boolean;
  unified_endpoint_path: string;
  deployment_endpoint_path: string;
}

export interface InferenceTelemetryPoint {
  observed_at: string;
  ready_replicas: number;
  desired_replicas: number;
  total_tokens_per_second: number;
  total_running_requests: number;
  total_waiting_requests: number;
  mean_kv_utilization?: number | null;
  mean_prefix_hit_rate?: number | null;
  mean_ttft_ms?: number | null;
  mean_tpot_ms?: number | null;
}

export interface InferenceDeploymentDetailResponse {
  deployment: InferenceDeploymentRecord;
  summary: InferenceFleetAggregate;
  replicas: InferenceReplicaRecord[];
  decisions: InferenceDecisionRecord[];
  telemetry_history?: InferenceTelemetryPoint[];
  unified_endpoint_path: string;
  deployment_endpoint_path: string;
  can_manage: boolean;
}

export interface InferenceDeploymentUpdateRequest {
  name?: string;
  description?: string;
  engine_spec?: Partial<InferenceEngineSpec> & { engine: InferenceEngineKind; model?: string };
  capacity_policy?: Partial<InferenceCapacityPolicy> & { shape: string };
  drain_policy?: Partial<InferenceDrainPolicy>;
  autoscale_policy?: Partial<InferenceAutoscalePolicy>;
  router_policy?: Partial<InferenceRouterPolicy>;
}

export interface InferenceDeploymentScaleRequest {
  desired_replicas: number;
  min_replicas?: number;
  max_replicas?: number;
}

export interface InferenceApiKeyResponse {
  deployment_id: string;
  api_key: string;
  api_key_prefix: string;
  rotated_at: string;
}
