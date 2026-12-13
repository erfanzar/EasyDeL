// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

export interface AttachmentInput {
  target: string;
  kind: "ssh" | "tpu";
  fleet: string | null;
  project: string | null;
  zone: string | null;
}

export interface AttachmentPlan {
  dry_run: true;
  fleet: string;
  fleet_path: string;
  fleet_yaml: string;
  endpoints: string[];
  actions: Array<{ step: string; argv: string[]; command?: string; summary: string; mutates: boolean; stdin: boolean }>;
  limitations: string[];
  summary: { shape: string | null; hosts: number; capacity_class: string | null; endpoint_mode: string | null };
}

export interface AttachmentJob {
  id: string;
  target: string;
  status: "running" | "succeeded" | "failed";
  progress: string[];
  result: { fleet: string; ready: boolean; cells: unknown[]; submit: string; limitations: string[] } | null;
  error: string | null;
  started_at: string;
  finished_at: string | null;
}

export interface DiscoveredTpu {
  fleet: string;
  project: string;
  zone: string;
  name: string;
  node_id: string;
  accelerator_type: string;
  capacity_class: string;
  state: string;
  hosts: number;
  connected: boolean;
  cell_state?: "ready" | "connecting" | "failing" | "waiting" | null;
  last_error?: string | null;
  next_attempt_at?: string | null;
}

export interface DiscoveredTpus {
  discovered_at: number | null;
  account?: string | null;
  projects: string[];
  tpus: DiscoveredTpu[];
  skipped: Record<string, string>;
}

export interface Cell {
  id: string;
  name: string;
  backend: string;
  providerAccount?: string;
  region: string;
  zone: string;
  status: "healthy" | "starting" | "degraded" | "maintenance";
  state?: string;
  capacityClass?: "reserved" | "on_demand" | "spot";
  acceleratorType?: string;
  observedHosts?: number;
  unavailableReason?: string;
  unavailableDetail?: string;
  utilization: number;
  activeWorkloads: number;
  activeProjects?: string[];
  occupancyScope?: "fleet" | "project";
  queuedWorkloads?: number;
  availability?: { cooldownUntil?: string; consecutiveFailures: number; interruptions: number };
  topology: string;
  resources: Array<{ name: string; used: number; total: number }>;
  lastHeartbeat: string;
}

export interface CapacityLease {
  id: string;
  workloadId?: string;
  owner: string;
  cell: string;
  resource: string;
  amount: string;
  class?: "reserved" | "on_demand" | "spot";
  state: "active" | "activating" | "revoking" | "expired";
  expiresAt: string;
  spendPerHour: number;
  resourceTotals?: Record<string, number>;
}

export interface AvailableShape {
  fleet: string;
  pool: string;
  shape: string;
  capacityClass: "spot" | "on_demand" | "reserved";
  region: string;
  zone?: string;
}

export interface PoolWarmth {
  pool_id: string;
  floor: number;
  window_active: boolean;
  warm_cells: number;
  warm_idle_cells: number;
  provisioning_cells?: number;
  hourly_cost: number;
}

export interface CapacityPoolSummary {
  id: string;
  fleetName: string;
  acceleratorType: string | null;
  capacityClass: string;
  zone: string | null;
  region: string | null;
  maxCells: number;
  minCells: number;
  enabled: boolean;
  provider?: string | null;
  providerProject?: string | null;
  providerAccount?: string | null;
}

export interface WarmthReport {
  observed_at: string;
  pools: PoolWarmth[];
}

export interface PoolLaunchLatency {
  pool_id: string;
  accelerator_type?: string | null;
  p95_seconds: number | null;
  median_seconds: number | null;
  slowest_seconds: number | null;
  samples: number;
  cells_in_cooldown: number;
}

export interface LaunchLatencyReport {
  observed_at: string;
  pools: PoolLaunchLatency[];
}

export type TpuQuotaState = "known" | "usage_unknown" | "unlimited";
export type TpuQuotaStatus = "ok" | "unavailable" | "unconfigured";

export interface TpuQuotaEntry {
  zone: string;
  region: string;
  generation: string;
  accelerator_type: string;
  capacity_class: "reserved" | "on_demand" | "spot";
  metric: string;
  chips_per_slice: number;
  limit_chips: number | null;
  in_use_chips: number | null;
  free_chips: number | null;
  free_slices: number | null;
  state: TpuQuotaState;
  usage_observed_at: string | null;
  usage_age_s: number | null;
}

export type TpuQuotaFailureCode =
  | "permission_denied"
  | "auth_required"
  | "api_disabled"
  | "project_not_found"
  | "timeout"
  | "gcloud_missing"
  | "quota_read_failed";

export interface TpuQuotaFailure {
  capacity_class: "reserved" | "on_demand" | "spot";
  reason: string;
  code?: TpuQuotaFailureCode | string | null;
  summary?: string | null;
  permission?: string | null;
  account?: string | null;
  remediation?: string | null;
}

export interface FleetInitScriptDocument {
  fleet: string;
  script: string;
  consistent: boolean;
  supported: boolean;
  unsupported_reasons: string[];
  other_init_commands: string[];
  pools: string[];
  max_bytes: number;
}

export interface TpuQuotaSnapshot {
  observed_at: string;
  provider: string;
  project: string | null;
  available_projects: string[];
  status: TpuQuotaStatus;
  refreshed_at: string | null;
  age_s: number | null;
  cached: boolean;
  ttl_s: number;
  entries: TpuQuotaEntry[];
  failures: TpuQuotaFailure[];
}
