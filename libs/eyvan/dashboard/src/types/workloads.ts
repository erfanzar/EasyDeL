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
  budgetSpent?: number;
  budgetLimit?: number;
  queueReason?: string;
  phase?: string;
  attempt?: number;
  preemptionCount?: number;
  capacityLossCount?: number;
  failureReason?: string;
  reclaimDeadlineAt?: string | null;
  reclaimRequestedBy?: string | null;
  reclaimPolicy?: ReclaimPolicy | null;
  checkpointGraceSeconds?: number;
  serviceEndpoint?: string | null;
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
  repeat?: number;
  timestamp?: string;
  level?: "DEBUG" | "INFO" | "WARN" | "ERROR";
  source?: string;
  stream?: "stdout" | "stderr" | "unknown";
  message: string;
}

export interface WorkloadSpend {
  workloadId: string;
  state: string;
  acceleratorHours: Record<string, number>;
  settled: number;
  priced: boolean;
  reserved: number;
  leases: number;
  shape?: string;
  capacityClass?: string;
  onDemandHourly?: number;
  onDemandSource: string;
}

export interface WorkloadDetail extends WorkloadSummary {
  command: string;
  checkpointUri?: string;
  leaseId?: string;
  allocation: Array<{ host: string; rack: string; resource: string; state: "ready" | "starting" | "draining" }>;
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
  fleetBreakdown: Array<{ resource: string; used: number; total: number; pending: number }>;
  alerts: Array<{ id: string; severity: Severity; title: string; detail: string; timestamp: string }>;
}

export interface SubmitWorkloadInput {
  fleet: string;
  shape: string;
  pods: number;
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
  secretMounts?: Record<string, string>;
  setup?: Record<string, unknown>;
  dependencies?: string[];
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
  access: { fleetInventory: boolean; fleetAudit: boolean };
}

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
  provisioning_cell_ids: string[];
  scheduling_reason: string | null;
}

export interface WorkloadProcessStatus {
  remote_id?: string | null;
  control_group?: string | null;
  pids?: number[];
  [key: string]: unknown;
}
