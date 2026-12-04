// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { AuditEvent, ControlPlaneHealth, PriorityBand, Severity } from "./common";
import type { CapacityLease, Cell } from "./fleet";
import type { Budget, ReclaimPolicy, SchedulingPolicy } from "./governance";

export type WorkloadStatus =
  | "queued"
  | "planning"
  | "provisioning"
  | "running"
  | "checkpointing"
  | "preempting"
  | "completed"
  | "cancelled"
  | "failed";

export interface ResourceRequest {
  cpu: number;
  memoryGb: number;
  accelerator?: string;
  /** Resource dimension, independent of the provider's accelerator model name. */
  acceleratorKind?: "gpu" | "tpu";
  acceleratorCount?: number;
  replicas: number;
  slices?: number;
  topology?: string;
}

export interface WorkloadSummary {
  id: string;
  name: string;
  org: string;
  project: string;
  user: string;
  status: WorkloadStatus;
  priority: PriorityBand;
  resources: ResourceRequest;
  cell?: string;
  submittedAt: string;
  startedAt?: string;
  progress?: number;
  /** Per-workload spend is not reported by the control plane; only demo data sets these. */
  budgetSpent?: number;
  budgetLimit?: number;
  queueReason?: string;
  /** Capacity-acquisition phase from the control plane's progress contract. */
  phase?: string;
  /**
   * Which attempt is running, and what the earlier ones were charged to.
   *
   * The timeline carries the events, but counting them by hand is not the
   * question an operator has in front of a spot job: it is whether this job is
   * about to run out of retries, and whether what keeps killing it is the cloud
   * taking the capacity back or the pool failing to give any. Those are
   * separate budgets, and only one of them is the expected ending of a spot job.
   *
   * Optional throughout, because a plane that predates the split reports
   * neither, and absent must render as unknown rather than as zero.
   */
  attempt?: number;
  preemptionCount?: number;
  capacityLossCount?: number;
  failureReason?: string;
  /** ISO timestamp when an active graceful reclaim checkpoint window ends. */
  reclaimDeadlineAt?: string | null;
  /** Principal who requested reclamation of borrowed capacity. */
  reclaimRequestedBy?: string | null;
  /** Post-checkpoint action for a reclaimed job: requeue elsewhere or stop cleanly. */
  reclaimPolicy?: ReclaimPolicy | null;
  /** Optional configured checkpoint grace window in seconds for progress scaling. */
  checkpointGraceSeconds?: number;
  /** Optional live service endpoint advertised by a running inference workload. */
  serviceEndpoint?: string | null;
  /** Durable workload metadata tags (`WorkloadDefinition.metadata`). */
  labels?: Record<string, string>;
}

export interface TimelineEvent {
  id: string;
  timestamp: string;
  title: string;
  detail: string;
  severity: Severity;
  actor?: string;
}

export interface LogEntry {
  id: string;
  /** Set when consecutive ranks printed this exact line: how many did. */
  repeat?: number;
  /** Present only when the log line carries a parseable timestamp. */
  timestamp?: string;
  /** Present only when the log line carries a recognized level token. */
  level?: "DEBUG" | "INFO" | "WARN" | "ERROR";
  /** Present only when the log line carries a bracketed source tag. */
  source?: string;
  /**
   * Which of the process's two streams produced the line.
   *
   * Populated only by the structured follow, because only it knows: the
   * one-shot text endpoint returns lines already merged, and inferring the
   * stream from the text would invent an attribution. Deliberately not folded
   * into `level` -- plenty of healthy programs write progress to stderr, and
   * rendering every one of those lines as an error is how a working job comes
   * to look like a failing one.
   */
  stream?: "stdout" | "stderr" | "unknown";
  message: string;
}

/**
 * What one run used and was charged, as the control plane totals it.
 *
 * `priced` is the field that decides whether `settled` means anything. An
 * unpriced pool settles to zero, so rendering `$0.00` would present the absence
 * of a price as the absence of a bill -- and that is the number somebody puts
 * in a budget.
 */
export interface WorkloadSpend {
  workloadId: string;
  state: string;
  /** Measured rather than priced, so known even when the money is not. */
  acceleratorHours: Record<string, number>;
  settled: number;
  priced: boolean;
  reserved: number;
  leases: number;
  shape?: string;
  capacityClass?: string;
  /** Absent unless somebody declared a price for the same shape on demand. */
  onDemandHourly?: number;
  /** Where that price came from, or why there is none. Always worth showing. */
  onDemandSource: string;
}

export interface WorkloadDetail extends WorkloadSummary {
  command: string;
  checkpointUri?: string;
  leaseId?: string;
  allocation: Array<{
    host: string;
    rack: string;
    resource: string;
    state: "ready" | "starting" | "draining";
  }>;
  timeline: TimelineEvent[];
  logs: LogEntry[];
  labels: Record<string, string>;
}

export interface OverviewData {
  queued: number;
  running: number;
  fleetUtilization: number;
  monthlySpend: number;
  monthlyBudget: number;
  successRate?: number;
  queueTrend: Array<{ label: string; submitted: number; admitted: number }>;
  priorityQueue: Array<{ priority: PriorityBand; count: number; oldestMinutes: number }>;
  fleetBreakdown: Array<{
    resource: string;
    used: number;
    total: number;
    pending: number;
  }>;
  alerts: Array<{
    id: string;
    severity: Severity;
    title: string;
    detail: string;
    timestamp: string;
  }>;
}

export interface SubmitWorkloadInput {
  /** Which applied fleet to run in. Chosen for you when there is only one. */
  fleet: string;
  /** The hardware to run on, as `eyvan run --tpu` spells it. */
  shape: string;
  /** Whole cells allocated together and atomically. The multislice knob. */
  pods: number;
  /**
   * A constraint, not a preference: with it set only a pool in that zone may
   * run this job, and cross-zone alternates are withheld.
   */
  zone?: string;
  name?: string;
  priority: PriorityBand;
  command: string;
  estimatedDurationSeconds: number;
  checkpointable: boolean;
  checkpointHook?: string;
  checkpointUri?: string;
  environment: Record<string, string>;
  labels: Record<string, string>;
  /** Optional secret reference mounts (ENV_NAME -> secret://...). Never plaintext secrets. */
  secretMounts?: Record<string, string>;
  /** Optional host-level bootstrap setup object returned by EasyDeL render. */
  setup?: Record<string, unknown>;
  /** Optional extra pip/uv dependencies installed before the command runs. */
  dependencies?: string[];
  /** Optional retry budgets and checkpoint/reclaim policies forwarded to PoolWorkloadSubmitRequest. */
  maxRetries?: number;
  maxFailureRetries?: number;
  maxPreemptionRetries?: number;
  checkpointGraceSeconds?: number;
  reclaimPolicy?: ReclaimPolicy;
  namedAssets?: string[];
  tpuChips?: Record<string, unknown> | null;
  crossRegionTransferPolicy?: string | null;
  workspace?: Record<string, unknown> | null;
}

export interface DashboardData {
  health: ControlPlaneHealth;
  overview: OverviewData;
  workloads: WorkloadSummary[];
  cells: Cell[];
  leases: CapacityLease[];
  budgets: Budget[];
  policies: SchedulingPolicy[];
  auditEvents: AuditEvent[];
  access: {
    /** True only when the fleet-wide cell inventory answered successfully. */
    fleetInventory: boolean;
    /** True only when the fleet-wide audit ledger answered successfully. */
    fleetAudit: boolean;
  };
}

/** Per-cell placement detail behind a workload's flat scheduling reason. */
export interface CellRejection {
  cell_id: string;
  reason: string;
}

export interface WorkloadExplanation {
  workload_id: string;
  state: string;
  placeable: boolean;
  placement_cell_id: string | null;
  code: string | null;
  message: string | null;
  cells: CellRejection[];
  considered_cell_count: number;
  /**
   * Cells the autoscaler is building for this workload.
   *
   * Load-bearing for the panel: without it a workload waiting on capacity looks
   * identical to one that can never be placed, because both report that no cell
   * satisfies their constraints and only one is a problem.
   */
  provisioning_cell_ids: string[];
  scheduling_reason: string | null;
}

export interface WorkloadProcessStatus {
  remote_id?: string | null;
  control_group?: string | null;
  pids?: number[];
  [key: string]: unknown;
}
