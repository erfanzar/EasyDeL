// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { CapacityClass } from "./common";

export type AttachmentInput = { target: string; kind: "ssh" | "tpu" } & Record<
  "fleet" | "project" | "zone",
  string | null
>;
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
export interface DiscoveredTpu
  extends Record<
    "fleet" | "project" | "zone" | "name" | "node_id" | "accelerator_type" | "capacity_class" | "state",
    string
  > {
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

export interface Cell
  extends Record<"id" | "name" | "backend" | "region" | "zone" | "topology" | "lastHeartbeat", string>,
    Partial<
      Record<"providerAccount" | "state" | "acceleratorType" | "unavailableReason" | "unavailableDetail", string>
    > {
  status: "healthy" | "starting" | "degraded" | "maintenance";
  capacityClass?: CapacityClass;
  observedHosts?: number;
  utilization: number;
  activeWorkloads: number;
  activeProjects?: string[];
  occupancyScope?: "fleet" | "project";
  queuedWorkloads?: number;
  availability?: { cooldownUntil?: string; consecutiveFailures: number; interruptions: number };
  resources: Array<{ name: string; used: number; total: number }>;
}
export interface CapacityLease extends Record<"id" | "owner" | "cell" | "resource" | "amount" | "expiresAt", string> {
  workloadId?: string;
  class?: CapacityClass;
  state: "active" | "activating" | "revoking" | "expired";
  spendPerHour: number;
  resourceTotals?: Record<string, number>;
}
export type AvailableShape = Record<"fleet" | "pool" | "shape" | "region", string> & {
  capacityClass: CapacityClass;
  zone?: string;
};
export interface PoolWarmth extends Record<"floor" | "warm_cells" | "warm_idle_cells" | "hourly_cost", number> {
  pool_id: string;
  window_active: boolean;
  provisioning_cells?: number;
}
export interface CapacityPoolSummary
  extends Record<"acceleratorType" | "zone" | "region", string | null>,
    Partial<Record<"provider" | "providerProject" | "providerAccount", string | null>> {
  id: string;
  fleetName: string;
  capacityClass: string;
  maxCells: number;
  minCells: number;
  enabled: boolean;
}
export type WarmthReport = { observed_at: string; pools: PoolWarmth[] };
export type LaunchLatencyReport = { observed_at: string; pools: PoolLaunchLatency[] };
export interface PoolLaunchLatency extends Record<"p95_seconds" | "median_seconds" | "slowest_seconds", number | null> {
  pool_id: string;
  accelerator_type?: string | null;
  samples: number;
  cells_in_cooldown: number;
}

export type TpuQuotaState = "known" | "usage_unknown" | "unlimited";
export type TpuQuotaStatus = "ok" | "unavailable" | "unconfigured";
export type TpuQuotaFailureCode =
  | "permission_denied"
  | "auth_required"
  | "api_disabled"
  | "project_not_found"
  | "timeout"
  | "gcloud_missing"
  | "quota_read_failed";

export interface TpuQuotaEntry
  extends Record<"zone" | "region" | "generation" | "accelerator_type" | "metric", string>,
    Record<"limit_chips" | "in_use_chips" | "free_chips" | "free_slices" | "usage_age_s", number | null> {
  capacity_class: CapacityClass;
  chips_per_slice: number;
  state: TpuQuotaState;
  usage_observed_at: string | null;
}
export interface TpuQuotaFailure
  extends Partial<Record<"summary" | "permission" | "account" | "remediation", string | null>> {
  capacity_class: CapacityClass;
  reason: string;
  code?: TpuQuotaFailureCode | string | null;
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
