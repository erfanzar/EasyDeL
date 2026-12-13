// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { OrgScope, Timestamps } from "./common";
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

export interface InferenceEngineSpec
  extends Partial<Record<"served_model_name" | "reasoning_parser" | "tool_parser", string | null>>,
    Partial<Record<"compilation_cache_uri" | "workflow_id" | "command_override", string | null>>,
    Partial<Record<"metrics_port" | "max_model_len" | "max_num_seqs" | "max_num_batched_tokens", number | null>>,
    Partial<Record<"hbm_utilization" | "tensor_parallel_size" | "workflow_version", number | null>>,
    Record<"environment" | "secret_mounts", Record<string, string>>,
    Record<"model" | "metrics_path" | "health_path" | "dtype", string>,
    Record<"model_aliases" | "extra_args" | "dependencies", string[]> {
  engine: InferenceEngineKind;
  port: number;
  enable_prefix_caching: boolean;
  elarge_config?: Record<string, unknown> | null;
  easydel_runtime?: EasyDeLRuntimeSpec | null;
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

export type InferenceDrainPolicy = Record<
  "soft_overlap_fraction" | "max_soft_overlap_s" | "min_overlap_notice_s" | "drain_timeout_s",
  number
> &
  Record<"safety_margin_s" | "max_surge_replicas" | "hot_standby_replicas" | "unhealthy_failure_threshold", number>;

export type InferenceAutoscalePolicy = { enabled: boolean } & Record<
  "min_replicas" | "target_replicas" | "max_replicas" | "target_inflight_per_replica",
  number
> &
  Record<"scale_up_queue_threshold" | "scale_up_kv_utilization" | "scale_down_kv_utilization", number> &
  Record<"scale_up_cooldown_s" | "scale_down_cooldown_s" | "idle_scale_to_zero_s", number> &
  Record<"max_scale_up_step" | "max_scale_down_step" | "telemetry_staleness_s" | "cold_start_hold_timeout_s", number>;

export type InferenceRouterPolicy = Record<"prefix_chunk_chars" | "prefix_ttl_s" | "prefix_max_entries", number> &
  Record<"weight_prefix_hit" | "weight_load" | "weight_kv_pressure" | "weight_ttft", number> &
  Record<"kv_soft_limit" | "preemption_warn_penalty" | "max_connect_retries" | "request_timeout_s", number>;

export interface InferenceReplicaTelemetry
  extends Record<"running_requests" | "waiting_requests" | "active_tokens" | "consecutive_health_failures", number>,
    Partial<Record<"kv_cache_utilization" | "tokens_per_second" | "engine_cache_hit_rate", number | null>>,
    Partial<Record<"ttft_ms_ewma" | "tpot_ms_ewma" | "max_generation_slots", number | null>> {
  observed_at?: string | null;
}

export interface InferenceDeploymentRecord
  extends OrgScope,
    Timestamps,
    Record<"id" | "slug" | "name" | "description" | "owner", string>,
    Record<"coordinator_workload_id" | "api_key_prefix" | "api_key_rotated_at", string> {
  state: InferenceDeploymentState;
  desired_replicas: number;
  revision: number;
  engine_spec: InferenceEngineSpec;
  capacity_policy: InferenceCapacityPolicy;
  drain_policy: InferenceDrainPolicy;
  autoscale_policy: InferenceAutoscalePolicy;
  router_policy: InferenceRouterPolicy;
  last_request_at?: string | null;
}

export interface InferenceReplicaRecord
  extends Timestamps,
    Partial<Record<"cell_id" | "zone" | "endpoint_url" | "metrics_url", string | null>>,
    Partial<Record<"replacing_replica_id" | "replaced_by_replica_id", string | null>>,
    Partial<Record<"soft_overlap_until" | "drain_started_at" | "drain_deadline_at" | "ready_at", string | null>> {
  deployment_id: string;
  replica_id: string;
  deployment_revision: number;
  workload_generation: number;
  state: InferenceReplicaState;
  is_surge: boolean;
  interruption_notice?: HostInterruptionNotice | null;
  telemetry: InferenceReplicaTelemetry;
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

type InferenceAggregateMetrics = Record<
  "ready_replicas" | "total_running_requests" | "total_waiting_requests" | "total_tokens_per_second",
  number
> &
  Partial<Record<"mean_kv_utilization" | "mean_prefix_hit_rate" | "mean_ttft_ms" | "mean_tpot_ms", number | null>>;

export type InferenceFleetAggregate = InferenceAggregateMetrics &
  Record<"warming_replicas" | "provisioning_replicas" | "preemption_warn_replicas" | "draining_replicas", number>;
export type InferenceTelemetryPoint = InferenceAggregateMetrics & { observed_at: string; desired_replicas: number };

type DeploymentPaths = {
  deployment: InferenceDeploymentRecord;
  unified_endpoint_path: string;
  deployment_endpoint_path: string;
};
export type InferenceDeploymentListItem = DeploymentPaths & { summary: InferenceFleetAggregate; can_manage: boolean };
export type InferenceDeploymentCreateResponse = DeploymentPaths & { api_key?: string | null; replayed: boolean };
export type InferenceDeploymentDetailResponse = InferenceDeploymentListItem & {
  replicas: InferenceReplicaRecord[];
  decisions: InferenceDecisionRecord[];
  telemetry_history?: InferenceTelemetryPoint[];
};

type EngineSpecPatch = Partial<InferenceEngineSpec> & { engine: InferenceEngineKind; model?: string };
type CapacityPolicyPatch = Partial<InferenceCapacityPolicy> & { shape: string };
export interface InferenceDeploymentUpdateRequest {
  name?: string;
  description?: string;
  engine_spec?: EngineSpecPatch;
  capacity_policy?: CapacityPolicyPatch;
  drain_policy?: Partial<InferenceDrainPolicy>;
  autoscale_policy?: Partial<InferenceAutoscalePolicy>;
  router_policy?: Partial<InferenceRouterPolicy>;
}
export interface InferenceDeploymentCreateRequest extends InferenceDeploymentUpdateRequest, Partial<OrgScope> {
  slug: string;
  name: string;
  engine_spec: EngineSpecPatch;
  capacity_policy: CapacityPolicyPatch;
  api_key?: string;
  idempotency_key?: string;
}
export type InferenceDeploymentScaleRequest = {
  desired_replicas: number;
  min_replicas?: number;
  max_replicas?: number;
};
export type InferenceApiKeyResponse = Record<"deployment_id" | "api_key" | "api_key_prefix" | "rotated_at", string>;
