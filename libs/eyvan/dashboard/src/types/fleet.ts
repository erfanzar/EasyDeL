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
  /** What the connected fleet's cells are doing; null when the TPU is not connected. */
  cell_state?: "ready" | "connecting" | "failing" | "waiting" | null;
  last_error?: string | null;
  next_attempt_at?: string | null;
}

export interface DiscoveredTpus {
  discovered_at: number | null;
  /** The gcloud account the listing ran as; null or absent when it could not be named. */
  account?: string | null;
  projects: string[];
  tpus: DiscoveredTpu[];
  skipped: Record<string, string>;
}

export interface Cell {
  id: string;
  name: string;
  backend: string;
  /** Optional cloud credential account owning this cell's provider project. */
  providerAccount?: string;
  region: string;
  zone: string;
  status: "healthy" | "starting" | "degraded" | "maintenance";
  /**
   * The control plane's own word for what this cell is doing.
   *
   * Kept beside `status` rather than folded into it, because the four statuses
   * are presentation tones and two distinct states share one of them: a cell
   * being drained and a cell being released both read as `maintenance`, and an
   * operator deciding what to do about a machine needs to know which. Absent in
   * demo data, which has no plane to have said anything.
   */
  state?: string;
  /** The capacity class the cell was provisioned as; absent on older records. */
  capacityClass?: "reserved" | "on_demand" | "spot";
  /** Hardware shape reported by the cell (for example `v5p-128`). */
  acceleratorType?: string;
  /** Number of VM hosts observed in a multi-host slice. */
  observedHosts?: number;
  /**
   * Why the cell is not ready, in the plane's own words.
   *
   * `unavailableReason` is a closed code other paths compare on;
   * `unavailableDetail` is the provider's own diagnostic — the difference
   * between "provider_error" and the quota message that says which quota.
   * Present only when the plane has reported a cause; both absent on a
   * healthy or merely provisioning cell.
   */
  unavailableReason?: string;
  unavailableDetail?: string;
  utilization: number;
  activeWorkloads: number;
  /** Projects (org/project) currently holding active leases on this cell across the entire fleet. */
  activeProjects?: string[];
  /** Whether utilization and activeWorkloads reflect the whole fleet ("fleet") or only the selected project ("project"). */
  occupancyScope?: "fleet" | "project";
  /** The control plane does not report a per-cell queue depth; only demo data sets this. */
  queuedWorkloads?: number;
  /**
   * What the planner believes about this machine's zone, and why it may not be
   * asking for more there.
   *
   * A cell in cooldown is one the planner is deliberately not asking, which is
   * indistinguishable on every other view from a zone that simply has no
   * capacity. That difference is the whole content of a bad spot afternoon.
   */
  availability?: {
    cooldownUntil?: string;
    consecutiveFailures: number;
    /** Decayed count, so a reclamation an hour ago weighs less than one now. */
    interruptions: number;
  };
  topology: string;
  resources: Array<{
    name: string;
    used: number;
    total: number;
  }>;
  lastHeartbeat: string;
}

export interface CapacityLease {
  id: string;
  workloadId?: string;
  owner: string;
  cell: string;
  resource: string;
  amount: string;
  /**
   * The class of the cell this lease landed on, joined client-side.
   *
   * Narrowed to the server's real `CapacityClass`: the previous union invented
   * `borrowed` and `warm`, which no server enum has, so the value could never be
   * populated and the borrowed-capacity count was permanently zero.
   */
  class?: "reserved" | "on_demand" | "spot";
  state: "active" | "activating" | "revoking" | "expired";
  expiresAt: string;
  spendPerHour: number;
  resourceTotals?: Record<string, number>;
}

/**
 * One shape this scope may submit to, as the control plane advertises it.
 *
 * `shape` is the name a submission uses -- the accelerator type for a pool that
 * declares one, the pool's own node type otherwise -- which is exactly what
 * `eyvan run --tpu v6e-8` passes. The rest is what the pool declares, not
 * anything the submitter chooses: a pool supplies its own CPU, memory,
 * accelerator count and topology, which is why none of those are asked for.
 */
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
  /** Floor cells requested but not ready yet; absent from planes that predate it. */
  provisioning_cells?: number;
  hourly_cost: number;
}

/** One registered capacity pool, as the control plane holds it. */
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
  /** Optional cloud provider name (e.g. "gcp"). */
  provider?: string | null;
  /** Optional provider project ID (e.g. "example-project-a"). */
  providerProject?: string | null;
  /** Optional credential account email/identity associated with this pool's project. */
  providerAccount?: string | null;
}

export interface WarmthReport {
  observed_at: string;
  pools: PoolWarmth[];
}

export interface PoolLaunchLatency {
  pool_id: string;
  accelerator_type?: string | null;
  /** Null when the pool has never provisioned successfully -- not zero. */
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

/**
 * What one quota row is able to say about free capacity.
 *
 * `usage_unknown` is the reason this union exists rather than a nullable
 * number. Cloud Quotas reports a limit for a zone whether or not Cloud
 * Monitoring has a matching usage series, so a row rendered as zero usage
 * claims the whole quota is free -- the one wrong answer here that costs money
 * to act on.
 */
export type TpuQuotaState = "known" | "usage_unknown" | "unlimited";

export type TpuQuotaStatus = "ok" | "unavailable" | "unconfigured";

export interface TpuQuotaEntry {
  zone: string;
  region: string;
  generation: string;
  accelerator_type: string;
  capacity_class: "reserved" | "on_demand" | "spot";
  metric: string;
  /** Quota units one slice of this type consumes; the public accelerator suffix. */
  chips_per_slice: number;
  /** Null means the provider reports no ceiling -- never zero. */
  limit_chips: number | null;
  /** Null means nobody could measure it. Never render this as 0. */
  in_use_chips: number | null;
  free_chips: number | null;
  /** How many whole slices of this type the free balance fits. */
  free_slices: number | null;
  state: TpuQuotaState;
  usage_observed_at: string | null;
  /** How old the usage observation was when the snapshot was assembled. */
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
  /** Optional structured diagnostic fields returned by newer control planes. */
  code?: TpuQuotaFailureCode | string | null;
  summary?: string | null;
  permission?: string | null;
  account?: string | null;
  remediation?: string | null;
}

/** A fleet's dashboard-managed bash init script, as the init-script route answers. */
export interface FleetInitScriptDocument {
  fleet: string;
  /** The script; "" when the fleet has none. */
  script: string;
  /** False when the fleet's pools carry different scripts (hand-edited YAML). */
  consistent: boolean;
  /** False when a pool can never run one (attached TPUs); see `unsupported_reasons`. */
  supported: boolean;
  unsupported_reasons: string[];
  /** Init commands declared in the fleet YAML; they also run, and are read-only here. */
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
  /** When the provider was actually read; null when it never was. */
  refreshed_at: string | null;
  /** Distance between the provider read and this response. */
  age_s: number | null;
  cached: boolean;
  ttl_s: number;
  entries: TpuQuotaEntry[];
  failures: TpuQuotaFailure[];
}
