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
export interface WorkloadSummary
  extends Partial<Record<"progress" | "budgetSpent" | "budgetLimit" | "attempt" | "checkpointGraceSeconds", number>>,
    Partial<Record<"preemptionCount" | "capacityLossCount", number>>,
    Partial<Record<"cell" | "startedAt" | "queueReason" | "phase" | "failureReason", string>>,
    Partial<Record<"reclaimDeadlineAt" | "reclaimRequestedBy" | "serviceEndpoint", string | null>> {
  id: string;
  name: string;
  org: string;
  project: string;
  user: string;
  status: WorkloadStatus;
  priority: PriorityBand;
  resources: ResourceRequest;
  submittedAt: string;
  reclaimPolicy?: ReclaimPolicy | null;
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
export interface WorkloadSpend extends Record<"settled" | "reserved" | "leases", number> {
  workloadId: string;
  state: string;
  acceleratorHours: Record<string, number>;
  priced: boolean;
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

export interface OverviewData
  extends Record<"queued" | "running" | "fleetUtilization" | "monthlySpend" | "monthlyBudget", number> {
  successRate?: number;
  queueTrend: Array<{ label: string; submitted: number; admitted: number }>;
  priorityQueue: Array<{ priority: PriorityBand; count: number; oldestMinutes: number }>;
  fleetBreakdown: Array<{ resource: string; used: number; total: number; pending: number }>;
  alerts: Array<Omit<TimelineEvent, "actor">>;
}
export interface SubmitWorkloadInput
  extends Partial<
      Record<"maxRetries" | "maxFailureRetries" | "maxPreemptionRetries" | "checkpointGraceSeconds", number>
    >,
    Partial<Record<"zone" | "name" | "checkpointHook" | "checkpointUri", string>> {
  fleet: string;
  shape: string;
  pods: number;
  priority: PriorityBand;
  command: string;
  estimatedDurationSeconds: number;
  checkpointable: boolean;
  environment: Record<string, string>;
  labels: Record<string, string>;
  secretMounts?: Record<string, string>;
  setup?: Record<string, unknown>;
  dependencies?: string[];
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

export type CellRejection = { cell_id: string; reason: string };
export interface WorkloadExplanation
  extends Record<"placement_cell_id" | "code" | "message" | "scheduling_reason", string | null> {
  workload_id: string;
  state: string;
  placeable: boolean;
  cells: CellRejection[];
  considered_cell_count: number;
  provisioning_cell_ids: string[];
}
export interface WorkloadProcessStatus {
  remote_id?: string | null;
  control_group?: string | null;
  pids?: number[];
  [key: string]: unknown;
}
