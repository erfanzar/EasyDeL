// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  apiAuthHeaders,
  configuredScope,
  invalidateRefusedLocalCredential,
  isDemoMode,
  rejectSession,
  type AuthScope,
} from "../auth/oidc";
import { normalizeCrossRegionTransferPolicy } from "../lib/crossRegionPolicy";
import { EventStreamHttpError, followEventStream, type StreamEvent } from "../lib/eventStream";
import type * as Types from "../types";

interface RawResources {
  cpu: number;
  memory_gib: number;
  gpu: number;
  tpu: number;
  custom: Record<string, number>;
}
interface RawWorkload {
  id: string;
  org_id: string;
  project_id: string;
  state: string;
  attempt: number;
  preemption_count?: number;
  capacity_loss_count?: number;
  failure_reason?: string | null;
  lease_id?: string;
  checkpoint_uri?: string;
  service_endpoint?: string | null;
  scheduling_reason?: string;
  reclaim_deadline_at?: string | null;
  reclaim_requested_by?: string | null;
  reclaim_policy?: Types.ReclaimPolicy | null;
  created_by: string;
  created_at: string;
  updated_at: string;
  spec: {
    name: string;
    execution: { kind: "command"; command: string } | { kind: "callable"; artifact_uri: string };
    gang: { replicas: number; per_replica: RawResources; required_topology: Record<string, string> };
    metadata: Record<string, string>;
    accelerator_type?: string;
    priority_band: Types.PriorityBand;
    cell_group_count?: number;
    worker_count?: number;
    checkpoint_grace_seconds?: number | null;
    reclaim_policy?: Types.ReclaimPolicy | null;
  };
}
interface RawCell {
  id: string;
  provider: string;
  provider_project?: string;
  provider_account?: string | null;
  region: string;
  zone?: string;
  state: string;
  capacity: RawResources;
  allocatable: RawResources;
  allocated?: RawResources | null;
  active_workloads?: number | null;
  active_projects?: string[] | null;
  accelerator_type?: string;
  observed_tpu_vms?: number | null;
  capacity_class?: string;
  unavailable_reason?: string | null;
  unavailable_detail?: string | null;
  labels: Record<string, string>;
  topology?: Record<string, string>;
  last_heartbeat_at?: string;
  availability?: { cooldown_until?: string | null; consecutive_failures?: number; interruptions?: number };
}
interface RawAvailablePool {
  fleet: string;
  pool: string;
  accelerator_type: string;
  capacity_class: string;
  region: string;
  zone?: string | null;
  enabled: boolean;
}
interface RawWorkloadSpend {
  workload_id: string;
  state: string;
  accelerator_hours: Record<string, number>;
  settled: number;
  priced: boolean;
  reserved: number;
  leases: number;
  shape?: string | null;
  capacity_class?: string | null;
  on_demand_hourly?: number | null;
  on_demand_source: string;
}
interface RawLease {
  id: string;
  workload_id: string;
  org_id?: string;
  project_id: string;
  cell_id: string;
  state: string;
  resources: { replicas: number; slices?: number; per_replica: RawResources };
  hourly_cost: number;
  expires_at: string;
}
interface RawBudget {
  org_id: string;
  project_id: string;
  spent: number;
  limit: number;
  period: string;
  hard_limit: boolean;
  alert_thresholds?: number[];
  accelerator_hour_limits: Record<string, number>;
  accelerator_hours_spent: Record<string, number>;
  currency: string;
}
interface RawQueueTrend {
  observed_at: string;
  bucket_seconds: number;
  points: Array<{ started_at: string; submitted: number; admitted: number }>;
}
interface RawSessionScope {
  org_id: string;
  project_id: string;
  display_name: string;
  registered: boolean;
  enabled: boolean;
  accepts_new_work: boolean;
  roles: string[];
  permissions: Types.SessionPermission[];
}
interface RawSessionAuthority {
  subject: string;
  display_name?: string | null;
  global_permissions: Types.SessionPermission[];
  scopes: RawSessionScope[];
}
interface RawEvent {
  id: string;
  sequence: number;
  timestamp: string;
  actor: string;
  entity_type: string;
  entity_id: string;
  action: string;
  previous_state?: string;
  new_state?: string;
  payload: Record<string, unknown>;
}
interface RawWorkloadProgress {
  workload_id: string;
  workload_state: string;
  phase: string;
  scheduling_reason?: string | null;
  failure_reason?: string | null;
  request: { cells: number; workers_per_cell: number };
  capacity: { ready_workers: number };
}
interface RawLogRecord {
  message: string;
  stream?: string;
  timestamp?: string | null;
  rank?: number;
  pid?: number | null;
}

export interface WorkloadFilters {
  search?: string;
  status?: string;
  priority?: string;
}

export function formatErrorDetail(detail: unknown): string {
  if (detail === undefined || detail === null || detail === "") return "";
  if (typeof detail === "string") return `: ${detail}`;
  if (Array.isArray(detail)) {
    const messages = detail.map((item) => {
      if (item && typeof item === "object" && "msg" in item) {
        const msg = String((item as { msg: unknown }).msg).replace(/^Value error, /, "");
        const loc = (item as { loc?: unknown }).loc;
        const field = Array.isArray(loc) ? loc.filter((p) => p !== "body").join(".") : "";
        return field ? `${field}: ${msg}` : msg;
      }
      return typeof item === "string" ? item : JSON.stringify(item);
    });
    return messages.length ? `: ${messages.join("; ")}` : "";
  }
  return `: ${JSON.stringify(detail)}`;
}

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export async function readNdjsonLines(response: Response, onLine: (line: string) => void): Promise<void> {
  const decoder = new TextDecoder();
  let buffer = "";
  const emit = (final: boolean) => {
    const lines = buffer.split("\n");
    buffer = final ? "" : (lines.pop() ?? "");
    for (const raw of lines) {
      const line = raw.trim();
      if (line) onLine(line);
    }
  };
  const reader = response.body?.getReader();
  if (!reader) {
    buffer = await response.text();
    emit(true);
    return;
  }
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      emit(false);
    }
    buffer += decoder.decode();
    emit(true);
  } catch (error) {
    void reader.cancel().catch(() => undefined);
    throw error;
  }
}

export function parseAssistantStreamEvent(line: string): Types.AssistantStreamEvent {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    throw new ApiError("The assistant sent an unreadable update");
  }
  if (!parsed || typeof parsed !== "object" || typeof (parsed as { type?: unknown }).type !== "string") {
    throw new ApiError("The assistant sent an unreadable update");
  }
  return parsed as Types.AssistantStreamEvent;
}

const WORKLOAD_STATES: Record<string, Types.WorkloadStatus> = {
  pending: "queued",
  admitted: "planning",
  leased: "provisioning",
  dispatching: "provisioning",
  running: "running",
  checkpointing: "checkpointing",
  cancelling: "preempting",
  succeeded: "completed",
  failed: "failed",
  cancelled: "cancelled",
};

export function workloadStatus(value: string): Types.WorkloadStatus {
  return WORKLOAD_STATES[value] ?? "queued";
}

export function cellStatus(state: string): "healthy" | "starting" | "maintenance" | "degraded" {
  if (state === "ready") return "healthy";
  if (state === "registering") return "starting";
  if (state === "draining" || state === "deleting") return "maintenance";
  return "degraded";
}

function mapWorkload(raw: RawWorkload): Types.WorkloadDetail {
  const res = raw.spec.gang.per_replica;
  const acceleratorKind = res.tpu ? "tpu" : res.gpu ? "gpu" : undefined;
  return {
    id: raw.id,
    name: raw.spec.name,
    org: raw.org_id,
    project: raw.project_id,
    user: raw.created_by,
    status: workloadStatus(raw.state),
    priority: raw.spec.priority_band,
    resources: {
      cpu: res.cpu,
      memoryGb: res.memory_gib,
      accelerator: acceleratorKind ? (raw.spec.accelerator_type ?? acceleratorKind.toUpperCase()) : undefined,
      acceleratorKind,
      acceleratorCount: res.tpu || res.gpu || undefined,
      replicas: raw.spec.gang.replicas,
      slices:
        (typeof raw.spec.cell_group_count === "number" ? raw.spec.cell_group_count : 1) *
        (typeof raw.spec.worker_count === "number" ? raw.spec.worker_count : 1),
      topology: Object.values(raw.spec.gang.required_topology).join(", ") || undefined,
    },
    submittedAt: raw.created_at,
    startedAt: raw.state === "running" ? raw.updated_at : undefined,
    queueReason: raw.scheduling_reason,
    command: raw.spec.execution.kind === "command" ? raw.spec.execution.command : raw.spec.execution.artifact_uri,
    attempt: raw.attempt,
    preemptionCount: raw.preemption_count,
    capacityLossCount: raw.capacity_loss_count,
    failureReason: raw.failure_reason ?? undefined,
    checkpointUri: raw.checkpoint_uri,
    serviceEndpoint: raw.service_endpoint ?? undefined,
    leaseId: raw.lease_id,
    reclaimDeadlineAt: raw.reclaim_deadline_at ?? undefined,
    reclaimRequestedBy: raw.reclaim_requested_by ?? undefined,
    reclaimPolicy: raw.reclaim_policy ?? raw.spec.reclaim_policy ?? undefined,
    checkpointGraceSeconds:
      typeof raw.spec.checkpoint_grace_seconds === "number" ? raw.spec.checkpoint_grace_seconds : undefined,
    allocation: [],
    timeline: [],
    logs: [],
    labels: raw.spec.metadata,
  };
}

function describeResources(resources: RawResources, replicas: number): string {
  const parts = [
    resources.tpu ? `${resources.tpu} TPU` : "",
    resources.gpu ? `${resources.gpu} GPU` : "",
    resources.cpu ? `${resources.cpu} CPU` : "",
  ].filter(Boolean);
  const summary = parts.join(", ") || "no reserved resources";
  return replicas > 1 ? `${replicas} x ${summary}` : summary;
}

function leaseAllocationState(state: string): "ready" | "starting" | "draining" {
  if (state === "active") return "ready";
  if (state === "revoking" || state === "released" || state === "expired") return "draining";
  return "starting";
}

function resourceRows(raw: RawResources): Array<{ name: string; total: number }> {
  return (
    [
      ["CPU", raw.cpu],
      ["Memory GiB", raw.memory_gib],
      ["TPU", raw.tpu],
      ["GPU", raw.gpu],
      ...Object.entries(raw.custom ?? {}),
    ] as Array<[string, number]>
  )
    .filter(([, total]) => total > 0)
    .map(([name, total]) => ({ name, total }));
}

function resourceAmountByName(raw: RawResources, name: string): number {
  if (name === "CPU") return raw.cpu ?? 0;
  if (name === "Memory GiB") return raw.memory_gib ?? 0;
  if (name === "TPU") return raw.tpu ?? 0;
  if (name === "GPU") return raw.gpu ?? 0;
  return raw.custom?.[name] ?? 0;
}

const describeTopology = (topology?: Record<string, string>) =>
  Object.entries(topology ?? {})
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([k, v]) => `${k}=${v}`)
    .join(", ") || "Unspecified";

function mapPolicy(policy: Types.ApiPolicyRecord): Types.SchedulingPolicy {
  const constraints = [
    policy.allowed_regions.join(", ") || "all regions",
    policy.allowed_capacity_classes.join(", ") || "all capacity classes",
    policy.allowed_providers.join(", ") || "all providers",
  ].join("; ");
  const strList = (v: unknown) => (Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : []);
  return {
    id: `${policy.org_id}/${policy.project_id}`,
    name: `Placement policy (${policy.project_id})`,
    scope: policy.project_id,
    type: "placement",
    summary: `${constraints}; preemption ${policy.preemption_enabled ? "enabled" : "disabled"}`,
    preemptionEnabled: policy.preemption_enabled,
    crossRegionTransferPolicy: normalizeCrossRegionTransferPolicy(policy.cross_region_transfer_policy),
    crossRegionAllowedBuckets: strList(policy.cross_region_allowed_buckets),
    crossRegionAllowMultiregion:
      typeof policy.cross_region_allow_multiregion === "boolean" ? policy.cross_region_allow_multiregion : true,
    updatedAt: policy.updated_at,
    configuration: {
      allowedProviders: policy.allowed_providers,
      allowedRegions: policy.allowed_regions,
      allowedCapacityClasses: policy.allowed_capacity_classes,
      deniedAcceleratorTypes: policy.denied_accelerator_types,
      allowedSecretReferences: strList(policy.allowed_secret_references),
      maxPriority: policy.max_priority,
    },
  };
}

function mapLease(
  lease: RawLease,
  cellClasses: Map<string, Types.CapacityLease["class"]>,
  withOrg: boolean,
): Types.CapacityLease {
  const pr = lease.resources.per_replica;
  return {
    id: lease.id,
    workloadId: lease.workload_id,
    owner: withOrg && lease.org_id ? `${lease.org_id}/${lease.project_id}` : lease.project_id,
    cell: lease.cell_id,
    resource: pr.tpu ? "TPU" : pr.gpu ? "GPU" : "CPU",
    amount: `${lease.resources.replicas} x ${pr.tpu || pr.gpu || pr.cpu}`,
    state:
      lease.state === "pending"
        ? "activating"
        : lease.state === "released" || lease.state === "expired"
          ? "expired"
          : lease.state === "quarantined"
            ? "revoking"
            : (lease.state as Types.CapacityLease["state"]),
    expiresAt: lease.expires_at,
    spendPerHour: lease.hourly_cost,
    resourceTotals: Object.fromEntries(resourceRows(pr).map((r) => [r.name, r.total * lease.resources.replicas])),
    class: cellClasses.get(lease.cell_id),
  };
}

function mapBudget(budget: RawBudget, forecast?: number): Types.Budget {
  return {
    id: `${budget.org_id}/${budget.project_id}`,
    owner: budget.project_id,
    scope: "project",
    spent: budget.spent,
    limit: budget.limit,
    ...(forecast !== undefined ? { forecast } : {}),
    period: budget.period,
    enforcement: budget.hard_limit ? "hard" : "soft",
    alertThresholds: Array.isArray(budget.alert_thresholds) ? [...budget.alert_thresholds] : undefined,
    acceleratorHourLimits:
      budget.accelerator_hour_limits && Object.keys(budget.accelerator_hour_limits).length
        ? { ...budget.accelerator_hour_limits }
        : undefined,
  };
}

function mapAuditEvent(event: RawEvent, fixedCategory?: Types.AuditEvent["category"]): Types.AuditEvent {
  const category: Types.AuditEvent["category"] =
    fixedCategory ??
    (event.entity_type === "workload"
      ? "workload"
      : event.entity_type === "cell" || event.entity_type === "lease"
        ? "capacity"
        : event.entity_type === "policy" || event.entity_type === "quota"
          ? "policy"
          : event.entity_type === "budget"
            ? "budget"
            : "system");
  return {
    id: event.id,
    sequence: event.sequence,
    timestamp: event.timestamp,
    action: event.action,
    actor: event.actor,
    target: event.entity_id,
    category,
    severity: event.action.includes("failed") ? "critical" : "info",
    detail: `${event.previous_state ?? "new"} -> ${event.new_state ?? "recorded"}`,
  };
}

const LOG_LEVELS: Record<string, NonNullable<Types.LogEntry["level"]>> = {
  TRACE: "DEBUG",
  DEBUG: "DEBUG",
  INFO: "INFO",
  WARN: "WARN",
  WARNING: "WARN",
  ERROR: "ERROR",
  CRITICAL: "ERROR",
  FATAL: "ERROR",
};
const ESC_CHAR = String.fromCharCode(27);
const PARSE_LOG_LEVEL_RE = new RegExp(
  `^(?:(?:${ESC_CHAR}\\[|\\[)[0-9;]*m)*(TRACE|DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)(?:(?:${ESC_CHAR}\\[|\\[)[0-9;]*m)*[\\s:]+`,
  "i",
);

function parseLogLine(line: string): Pick<Types.LogEntry, "timestamp" | "level" | "source" | "message"> {
  let rest = line;
  let timestamp: string | undefined;
  const stamp =
    /^\[(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?)(Z|[+-]\d{2}:?\d{2})?\]\s+/.exec(rest) ??
    /^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?)(Z|[+-]\d{2}:?\d{2})?\s+/.exec(rest);
  if (stamp) {
    timestamp = `${stamp[1]}T${stamp[2].replace(",", ".")}${stamp[3] ?? "Z"}`;
    rest = rest.slice(stamp[0].length);
  }
  let source: string | undefined;
  const rankFirst = /^\[(rank\s+\d+)\]\s+/i.exec(rest);
  if (rankFirst) {
    source = rankFirst[1];
    rest = rest.slice(rankFirst[0].length);
  }
  let level: Types.LogEntry["level"];
  const levelMatch = PARSE_LOG_LEVEL_RE.exec(rest);
  if (levelMatch) {
    level = LOG_LEVELS[levelMatch[1].toUpperCase()];
    rest = rest.slice(levelMatch[0].length);
  }
  const sourceMatch = /^\[([^\]]+)\]\s+/.exec(rest);
  if (sourceMatch && !/^\d{4}-\d{2}-\d{2}/.test(sourceMatch[1])) {
    source = [source, sourceMatch[1]].filter(Boolean).join(" · ");
    rest = rest.slice(sourceMatch[0].length);
  }
  return { timestamp, level, source, message: rest || line };
}

function mapLogRecord(record: RawLogRecord, id: string): Types.LogEntry {
  const parsed = parseLogLine(record.message);
  const rank = typeof record.rank === "number" ? `rank ${record.rank}` : undefined;
  return {
    id,
    timestamp: parsed.timestamp ?? record.timestamp ?? undefined,
    level: parsed.level,
    source: [rank, parsed.source].filter(Boolean).join(" · ") || undefined,
    stream: record.stream === "stdout" || record.stream === "stderr" ? record.stream : "unknown",
    message: parsed.message,
  };
}

function mapProgressPercent(progress: RawWorkloadProgress): number | undefined {
  if (progress.phase === "terminal") return progress.workload_state === "succeeded" ? 100 : undefined;
  const requested = progress.request.cells * progress.request.workers_per_cell;
  return requested > 0
    ? Math.round((Math.min(progress.capacity.ready_workers, requested) / requested) * 100)
    : undefined;
}

export function computeOverview(
  workloads: Types.WorkloadSummary[],
  cells: Types.Cell[],
  budgets: Types.Budget[],
  queueTrend: Types.OverviewData["queueTrend"] = [],
): Types.OverviewData {
  const queued = workloads.filter((w) => w.status === "queued").length;
  const running = workloads.filter((w) => w.status === "running").length;
  const terminal = workloads.filter((w) => ["completed", "failed", "cancelled"].includes(w.status));
  const resourceBreakdown = new Map<string, { used: number; total: number; pending: number }>();
  const bump = (name: string) => {
    const cur = resourceBreakdown.get(name) ?? { used: 0, total: 0, pending: 0 };
    resourceBreakdown.set(name, cur);
    return cur;
  };
  for (const cell of cells) {
    for (const r of cell.resources) {
      const cur = bump(r.name);
      cur.used += r.used;
      cur.total += r.total;
    }
  }
  for (const w of workloads) {
    if (w.status !== "queued" && w.status !== "planning") continue;
    bump("CPU").pending += w.resources.cpu * w.resources.replicas;
    bump("Memory GiB").pending += w.resources.memoryGb * w.resources.replicas;
    bump(w.resources.acceleratorKind === "gpu" ? "GPU" : "TPU").pending +=
      (w.resources.acceleratorCount ?? 0) * w.resources.replicas;
  }
  const now = Date.now();
  const priorityQueue = (["production", "interactive", "batch"] as Types.PriorityBand[]).map((priority) => {
    const inBand = workloads.filter((w) => w.status === "queued" && w.priority === priority);
    const oldest = inBand.reduce((m, w) => Math.min(m, Date.parse(w.submittedAt)), now);
    return {
      priority,
      count: inBand.length,
      oldestMinutes: inBand.length ? Math.max(0, Math.floor((now - oldest) / 60_000)) : 0,
    };
  });
  return {
    queued,
    running,
    fleetUtilization: cells.length ? Math.round(cells.reduce((s, c) => s + c.utilization, 0) / cells.length) : 0,
    monthlySpend: budgets.reduce((s, b) => s + b.spent, 0),
    monthlyBudget: budgets.reduce((s, b) => s + b.limit, 0),
    successRate: terminal.length
      ? (terminal.filter((w) => w.status === "completed").length / terminal.length) * 100
      : undefined,
    queueTrend,
    priorityQueue,
    fleetBreakdown: [...resourceBreakdown].map(([resource, values]) => ({ resource, ...values })),
    alerts: budgets
      .filter((b) => b.forecast !== undefined && b.forecast > b.limit)
      .map((b) => ({
        id: b.id,
        severity: "warning",
        title: "Budget forecast above limit",
        detail: b.owner,
        timestamp: new Date().toISOString(),
      })),
  };
}

const CONTROL_PLANE_TIMEOUT_MS = 3_500;
const MEDIA_TRANSFER_TIMEOUT_MS = 120_000;
const WORKER_FORWARDED_TIMEOUT_MS = 5_000;
const TRACKING_READ_TIMEOUT_MS = 15_000;
const PROVIDER_READ_TIMEOUT_MS = 45_000;
const STORAGE_REGION_CHECK_TIMEOUT_MS = 15_000;
const TRACKING_FANOUT_TIMEOUT_MS = 30_000;
const FULL_DEMO_PERMS: Types.SessionPermission[] = [
  "read",
  "submit",
  "operate",
  "manage_project",
  "manage_own_capacity",
  "manage_fleet",
];

const enc = encodeURIComponent;

function appendQuery(path: string, params: Record<string, string | number | boolean | undefined>): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== "") q.set(k, String(v));
  }
  const qs = q.toString();
  return qs ? `${path}${path.includes("?") ? "&" : "?"}${qs}` : path;
}

interface SendOpts {
  signal?: AbortSignal;
  timeoutMs?: number;
  idempotency?: string | boolean;
}

export class EyvanApiClient {
  private activeScope: AuthScope;

  constructor(
    private readonly baseUrl = "/api/v1",
    readonly forceDemo = isDemoMode(),
    initialScope: AuthScope = configuredScope(),
  ) {
    this.activeScope = { ...initialScope };
  }

  getScope(): AuthScope {
    return { ...this.activeScope };
  }

  setScope(scope: AuthScope): void {
    if (!scope.orgId || !scope.projectId) throw new Error("dashboard scope requires an organization and project");
    this.activeScope = { ...scope };
  }

  private mock() {
    return import("./mockData");
  }

  private yaml() {
    return import("../components/easydel/yamlSync");
  }

  private request<T>(path: string, init: RequestInit = {}, timeoutMs = CONTROL_PLANE_TIMEOUT_MS): Promise<T> {
    return this.requestBody(path, init, timeoutMs, async (r) => (await r.json()) as T);
  }

  private requestEmpty(path: string, init: RequestInit = {}, timeoutMs = CONTROL_PLANE_TIMEOUT_MS): Promise<void> {
    return this.requestBody(path, init, timeoutMs, async () => undefined);
  }

  private api<T>(path: string, init: RequestInit = {}, timeoutMs?: number): Promise<T> {
    return this.request<T>(path.replace(/^\/api\/v1/, ""), init, timeoutMs);
  }

  private apiEmpty(path: string, init: RequestInit = {}, timeoutMs?: number): Promise<void> {
    return this.requestEmpty(path.replace(/^\/api\/v1/, ""), init, timeoutMs);
  }

  private send<T>(
    method: "POST" | "PUT" | "PATCH" | "DELETE",
    path: string,
    body?: unknown,
    opts: SendOpts = {},
  ): Promise<T> {
    const clean = path.replace(/^\/api\/v1/, "");
    const headers = opts.idempotency
      ? this.idempotencyHeaders(typeof opts.idempotency === "string" ? opts.idempotency : undefined)
      : undefined;
    return this.request<T>(
      clean,
      { method, headers, ...(body !== undefined ? { body: JSON.stringify(body) } : {}), signal: opts.signal },
      opts.timeoutMs,
    );
  }

  private scopedSend<T>(
    method: "POST" | "PATCH",
    path: string,
    input: { org_id?: string; project_id?: string } & Record<string, unknown>,
    scope: AuthScope,
    opts: SendOpts = {},
  ): Promise<T> {
    const s = this.scopeSnapshot(scope);
    return this.send<T>(
      method,
      path,
      { org_id: input.org_id ?? s.orgId, project_id: input.project_id ?? s.projectId, ...input },
      opts,
    );
  }

  private idempotencyHeaders(prefix = "dashboard"): Record<string, string> {
    return { "Idempotency-Key": globalThis.crypto?.randomUUID?.() ?? `${prefix}-${Date.now()}` };
  }

  private requestHeaders(extra?: HeadersInit): HeadersInit {
    return {
      Accept: "application/json",
      "Content-Type": "application/json",
      ...apiAuthHeaders(),
      ...(extra as Record<string, string> | undefined),
    };
  }

  private async refusal(path: string, response: Response): Promise<ApiError> {
    let detail = "";
    try {
      detail = formatErrorDetail(((await response.json()) as { detail?: unknown }).detail);
    } catch {
      // Non-JSON error body; keep HTTP status actionable.
    }
    const isTrackingRead = path.split("/")[1] === "tracking";
    if (response.status === 401 && !isTrackingRead) {
      rejectSession();
      invalidateRefusedLocalCredential(detail);
    }
    return new ApiError(`Eyvan API request failed with ${response.status}${detail}`, response.status);
  }

  private async requestBody<T>(
    path: string,
    init: RequestInit,
    timeoutMs: number,
    read: (response: Response) => Promise<T>,
  ): Promise<T> {
    const controller = new AbortController();
    const externalSignal = init.signal;
    const cancel = () => controller.abort();
    if (externalSignal?.aborted) cancel();
    else externalSignal?.addEventListener("abort", cancel, { once: true });
    const timeout = globalThis.setTimeout(cancel, timeoutMs);
    try {
      const response = await fetch(`${this.baseUrl}${path}`, {
        ...init,
        headers: this.requestHeaders(init.headers),
        signal: controller.signal,
      });
      if (!response.ok) throw await this.refusal(path, response);
      return await read(response);
    } catch (error) {
      if (error instanceof ApiError) throw error;
      if (controller.signal.aborted) throw new ApiError("Eyvan API request timed out");
      throw new ApiError(
        error instanceof Error ? `Unable to reach Eyvan API: ${error.message}` : "Unable to reach Eyvan API",
      );
    } finally {
      externalSignal?.removeEventListener("abort", cancel);
      globalThis.clearTimeout(timeout);
    }
  }

  private requestBlob(path: string, signal?: AbortSignal): Promise<Blob> {
    return this.requestBody(path, { signal, headers: { Accept: "*/*" } }, MEDIA_TRANSFER_TIMEOUT_MS, (r) => r.blob());
  }

  private requestText(path: string, timeoutMs = CONTROL_PLANE_TIMEOUT_MS, signal?: AbortSignal): Promise<string> {
    return this.requestBody(path, { signal, headers: { Accept: "text/plain, */*" } }, timeoutMs, (r) => r.text());
  }

  private scopeSnapshot(scope: AuthScope = this.activeScope): AuthScope {
    return { orgId: scope.orgId, projectId: scope.projectId };
  }

  private scope(path: string, scope: AuthScope): string {
    return `${path}${path.includes("?") ? "&" : "?"}org_id=${enc(scope.orgId)}&project_id=${enc(scope.projectId)}`;
  }

  private trackingRead<T>(
    path: string,
    options: Record<string, string | number | boolean | undefined>,
    scope: AuthScope,
    signal?: AbortSignal,
  ): Promise<T> {
    return this.request<T>(
      this.scope(appendQuery(path, options), this.scopeSnapshot(scope)),
      { signal },
      TRACKING_READ_TIMEOUT_MS,
    );
  }

  private async demoRun(runId: string): Promise<Types.RunDetail> {
    const run = (await this.mock()).getMockRun(runId);
    if (!run) throw new ApiError("Run not found", 404);
    return run;
  }

  private async runEventStream(
    url: string,
    signal: AbortSignal,
    onEvent: (event: StreamEvent) => void,
    onConnectionChange?: (connected: boolean) => void,
  ): Promise<void> {
    try {
      await followEventStream({ url, headers: () => apiAuthHeaders(), signal, onEvent, onConnectionChange });
    } catch (err) {
      if (err instanceof EventStreamHttpError) {
        if (err.status === 401) {
          rejectSession();
          invalidateRefusedLocalCredential(err.detail);
        }
        throw new ApiError(err.message, err.status);
      }
      throw err;
    }
  }

  // ---- Attachments, storage, fleet init, team, governance ----

  async planAttachment(input: Types.AttachmentInput, signal?: AbortSignal): Promise<Types.AttachmentPlan> {
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockAttachmentPlan(input));
    }
    return this.send("POST", "/api/v1/attachments/plan", input, { signal, timeoutMs: 130_000 });
  }

  async startAttachment(input: Types.AttachmentInput): Promise<Types.AttachmentJob> {
    if (this.forceDemo) return (await this.mock()).createMockAttachment(input);
    return this.send("POST", "/api/v1/attachments", input);
  }

  async getAttachment(id: string, signal?: AbortSignal): Promise<Types.AttachmentJob> {
    if (this.forceDemo) {
      const m = await this.mock();
      const job = m.mockAttachmentJobs.find((c) => c.id === id);
      if (!job) throw new ApiError("Attachment not found", 404);
      return m.cloneMock(job);
    }
    return this.api(`/api/v1/attachments/${enc(id)}`, { signal });
  }

  async listAttachments(signal?: AbortSignal): Promise<Types.AttachmentJob[]> {
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockAttachmentJobs);
    }
    return (await this.api<{ jobs: Types.AttachmentJob[] }>("/api/v1/attachments", { signal })).jobs;
  }

  async listDiscoveredTpus(signal?: AbortSignal): Promise<Types.DiscoveredTpus> {
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockDiscoveredTpus);
    }
    return this.api("/api/v1/attachments/discovered", { signal });
  }

  async getStorageStatus(signal?: AbortSignal): Promise<Types.StorageStatus | null> {
    if (this.forceDemo) {
      return {
        configured: true,
        auto_create: false,
        config_path: "~/.eyvan/storage.json",
        project: "demo-project",
        monitoring: {
          bucket: "eyvan-monitoring-demo",
          uri: "gs://eyvan-monitoring-demo/tracking",
          location: "us-central1",
          prefix: "tracking",
        },
        regional: {
          "us-central2": { bucket: "eyvan_us-central2", uri: "gs://eyvan_us-central2", location: "us-central2" },
        },
        context: {
          on_gcp: false,
          project: "demo-project",
          zone: null,
          region: "us-central2",
          accelerator_type: null,
          source: "demo",
        },
      };
    }
    try {
      return await this.api<Types.StorageStatus>("/api/v1/storage/status", { signal });
    } catch (e) {
      if (e instanceof ApiError && [404, 405, 501].includes(e.status ?? 0)) return null;
      throw e;
    }
  }

  async getFleetInitScript(fleet: string, signal?: AbortSignal): Promise<Types.FleetInitScriptDocument> {
    if (this.forceDemo) throw new ApiError("Demo mode has no fleet init script", 400);
    return this.api(`/api/v1/fleets/${enc(fleet)}/init-script`, { signal });
  }

  async setFleetInitScript(
    fleet: string,
    script: string,
    signal?: AbortSignal,
  ): Promise<Types.FleetInitScriptDocument> {
    if (this.forceDemo) throw new ApiError("Demo mode has no fleet to change", 400);
    return this.send("PUT", `/api/v1/fleets/${enc(fleet)}/init-script`, { script }, { signal, idempotency: true });
  }

  async listTeamUsers(signal?: AbortSignal): Promise<Types.TeamUser[]> {
    if (this.forceDemo) return [];
    return (await this.api<{ users: Types.TeamUser[] }>("/api/v1/team/users", { signal })).users;
  }

  async getGovernanceSummary(signal?: AbortSignal): Promise<Types.GovernanceSummary | null> {
    if (this.forceDemo) return null;
    try {
      return await this.api<Types.GovernanceSummary>("/api/v1/governance/summary", { signal });
    } catch (e) {
      if (e instanceof ApiError && [403, 404, 405, 501].includes(e.status ?? 0)) return null;
      throw e;
    }
  }

  setTeamUserDisabled(subject: string, disabled: boolean): Promise<Types.TeamUser> {
    const name = enc(subject);
    return this.send("POST", disabled ? `/api/v1/team/users/${name}/disable` : `/api/v1/team/users/${name}/enable`);
  }

  setTeamUserRules(subject: string, rules: Partial<Types.TeamUserRules>): Promise<Types.TeamUser> {
    return this.send("PUT", `/api/v1/team/users/${enc(subject)}/rules`, rules);
  }

  setTeamUserTier(
    subject: string,
    tier: Types.TeamTier,
    orgId: string | null,
    projectId: string | null,
  ): Promise<Types.TeamUser> {
    return this.send("PUT", `/api/v1/team/users/${enc(subject)}/tier`, { tier, org_id: orgId, project_id: projectId });
  }

  async listTeamInvites(signal?: AbortSignal): Promise<Types.TeamInvite[]> {
    if (this.forceDemo) return [];
    return (await this.api<{ invites: Types.TeamInvite[] }>("/api/v1/team/invites", { signal })).invites;
  }

  createTeamInvite(input: Types.TeamInviteInput): Promise<Types.TeamInviteCreated> {
    return this.send("POST", "/api/v1/team/invites", {
      email: input.email,
      subject: input.subject,
      ...(input.role ? { role: input.role } : {}),
      ...(input.tier ? { tier: input.tier } : {}),
      ...(input.org_id ? { org_id: input.org_id } : {}),
      ...(input.project_id ? { project_id: input.project_id } : {}),
    });
  }

  revokeTeamInvite(inviteId: string): Promise<Types.TeamInvite> {
    return this.send("DELETE", `/api/v1/team/invites/${enc(inviteId)}`);
  }

  async listTeamTokens(signal?: AbortSignal): Promise<Types.TeamToken[]> {
    if (this.forceDemo) return [];
    return (await this.api<{ tokens: Types.TeamToken[] }>("/api/v1/team/tokens", { signal })).tokens;
  }

  createTeamToken(name: string, expiresInDays: number | null): Promise<Types.TeamTokenCreated> {
    return this.send(
      "POST",
      "/api/v1/team/tokens",
      expiresInDays ? { name, expires_in_days: expiresInDays } : { name },
    );
  }

  revokeTeamToken(tokenId: string): Promise<Types.TeamToken> {
    return this.send("DELETE", `/api/v1/team/tokens/${enc(tokenId)}`);
  }

  // ---- Assistant & Research ----

  async getAssistantStatus(signal?: AbortSignal): Promise<Types.AssistantStatus> {
    if (this.forceDemo) return { enabled: false, model: null };
    return this.api("/api/v1/assistant/status", { signal });
  }

  async listAssistantProviders(signal?: AbortSignal): Promise<Types.AssistantProviderList> {
    if (this.forceDemo) return { providers: [], can_manage: false };
    return this.api("/api/v1/assistant/providers", { signal });
  }

  createAssistantProvider(input: Types.AssistantProviderInput): Promise<Types.AssistantProvider> {
    return this.send("POST", "/api/v1/assistant/providers", input);
  }

  updateAssistantProvider(id: string, changes: Types.AssistantProviderUpdate): Promise<Types.AssistantProvider> {
    return this.send("PUT", `/api/v1/assistant/providers/${enc(id)}`, changes);
  }

  deleteAssistantProvider(id: string): Promise<{ deleted: string }> {
    return this.send("DELETE", `/api/v1/assistant/providers/${enc(id)}`);
  }

  async listAssistantPresets(signal?: AbortSignal): Promise<Types.AssistantPreset[]> {
    if (this.forceDemo) return [];
    return (await this.api<{ presets: Types.AssistantPreset[] }>("/api/v1/assistant/presets", { signal })).presets;
  }

  async discoverAssistantModels(
    body: Types.AssistantModelDiscoveryInput,
    signal?: AbortSignal,
  ): Promise<Types.AssistantModelDiscovery> {
    if (this.forceDemo) return { models: [], source: "suggested", detail: null };
    return this.send("POST", "/api/v1/assistant/models/discover", body, {
      signal,
      timeoutMs: PROVIDER_READ_TIMEOUT_MS,
    });
  }

  startOpenRouterSignIn(body: Types.OpenRouterSignInInput): Promise<Types.OpenRouterSignInStart> {
    return this.send("POST", "/api/v1/assistant/oauth/openrouter/start", body);
  }

  assistantChat(
    messages: Types.AssistantMessage[],
    selection?: { provider_id: string; model: string } | null,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.AssistantTurn> {
    return this.send(
      "POST",
      "/api/v1/assistant/chat",
      {
        messages,
        org_id: scope.orgId,
        project_id: scope.projectId,
        ...(selection ? { provider_id: selection.provider_id, model: selection.model } : {}),
      },
      { signal, timeoutMs: 150_000 },
    );
  }

  async assistantChatStream(
    body: Types.AssistantChatStreamInput,
    onEvent: (event: Types.AssistantStreamEvent) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    if (this.forceDemo) throw new ApiError("Demo mode has no assistant", 400);
    const path = "/api/v1/assistant/chat/stream".replace(/^\/api\/v1/, "");
    const payload: Types.AssistantChatStreamInput = {
      ...body,
      org_id: body.org_id ?? this.activeScope.orgId,
      project_id: body.project_id ?? this.activeScope.projectId,
    };
    let response: Response;
    try {
      response = await fetch(`${this.baseUrl}${path}`, {
        method: "POST",
        headers: this.requestHeaders({ Accept: "application/x-ndjson" }),
        body: JSON.stringify(payload),
        signal,
      });
    } catch (error) {
      if (signal?.aborted) throw error;
      throw new ApiError(
        error instanceof Error ? `Unable to reach Eyvan API: ${error.message}` : "Unable to reach Eyvan API",
      );
    }
    if (!response.ok) throw await this.refusal(path, response);
    try {
      await readNdjsonLines(response, (line) => onEvent(parseAssistantStreamEvent(line)));
    } catch (error) {
      if (signal?.aborted || error instanceof ApiError) throw error;
      throw new ApiError(
        error instanceof Error
          ? `The assistant's answer was interrupted: ${error.message}`
          : "The assistant's answer was interrupted",
      );
    }
  }

  async listAssistantConversations(signal?: AbortSignal): Promise<Types.AssistantConversationSummary[]> {
    if (this.forceDemo) return [];
    return (
      await this.api<{ conversations: Types.AssistantConversationSummary[] }>("/api/v1/assistant/conversations", {
        signal,
      })
    ).conversations;
  }

  async getAssistantConversation(id: string, signal?: AbortSignal): Promise<Types.AssistantConversation> {
    if (this.forceDemo) throw new ApiError("Conversation not found", 404);
    return this.api(`/api/v1/assistant/conversations/${enc(id)}`, { signal });
  }

  renameAssistantConversation(id: string, title: string): Promise<Types.AssistantConversationSummary> {
    return this.send("PUT", `/api/v1/assistant/conversations/${enc(id)}`, { title });
  }

  deleteAssistantConversation(id: string): Promise<{ deleted: string }> {
    return this.send("DELETE", `/api/v1/assistant/conversations/${enc(id)}`);
  }

  async getClaudeCodeStatus(signal?: AbortSignal): Promise<Types.ClaudeCodeStatus> {
    if (this.forceDemo) {
      return {
        installed: false,
        version: null,
        logged_in: false,
        auth_method: null,
        subscription_type: null,
        detail: null,
      };
    }
    return this.api("/api/v1/assistant/claude-code/status", { signal }, PROVIDER_READ_TIMEOUT_MS);
  }

  async startClaudeCodeLogin(): Promise<Types.ClaudeCodeLoginStart> {
    if (this.forceDemo) return { started: false, url: null };
    return this.send("POST", "/api/v1/assistant/claude-code/login", undefined, { timeoutMs: PROVIDER_READ_TIMEOUT_MS });
  }

  submitAssistantDraft(draft: Types.AssistantDraft): Promise<{ id: string }> {
    return this.send("POST", "/api/v1/workloads", draft, { idempotency: "assistant" });
  }

  async listResearchPlans(state?: Types.ResearchPlanState, signal?: AbortSignal): Promise<Types.ResearchPlanSummary[]> {
    if (this.forceDemo) return [];
    return (
      await this.api<{ plans: Types.ResearchPlanSummary[] }>(appendQuery("/api/v1/research/plans", { state }), {
        signal,
      })
    ).plans;
  }

  async getResearchPlan(planId: string, signal?: AbortSignal): Promise<Types.ResearchPlan> {
    if (this.forceDemo) throw new ApiError("Research plan not found", 404);
    return this.api(`/api/v1/research/plans/${enc(planId)}`, { signal });
  }

  async approveResearchPlan(planId: string): Promise<Types.ResearchPlan> {
    if (this.forceDemo) throw new ApiError("Demo mode has no research plan to approve", 400);
    return this.send("POST", `/api/v1/research/plans/${enc(planId)}/approve`);
  }

  async stopResearchPlan(planId: string, reason = ""): Promise<Types.ResearchPlan> {
    if (this.forceDemo) throw new ApiError("Demo mode has no research plan to stop", 400);
    return this.send("POST", `/api/v1/research/plans/${enc(planId)}/stop`, { reason });
  }

  async listTeamRequests(signal?: AbortSignal): Promise<Types.TeamRequest[]> {
    if (this.forceDemo) return [];
    return (await this.api<{ requests: Types.TeamRequest[] }>("/api/v1/team/requests", { signal })).requests;
  }

  fileTeamRequest(
    kind: Types.TeamRequest["kind"],
    summary: string,
    scope: AuthScope = this.activeScope,
  ): Promise<Types.TeamRequest> {
    return this.send("POST", "/api/v1/team/requests", {
      kind,
      summary,
      org_id: scope.orgId,
      project_id: scope.projectId,
    });
  }

  resolveTeamRequest(
    requestId: string,
    resolution: "approved" | "declined" | "withdrawn",
    note = "",
  ): Promise<Types.TeamRequest> {
    return this.send("POST", `/api/v1/team/requests/${enc(requestId)}/resolve`, { resolution, note });
  }

  // ---- Experiment Tracking ----

  async listRuns(
    options: { status?: Types.RunStatus; limit?: number } = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.RunSummary[]> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      const m = await this.mock();
      return m
        .cloneMock(m.mockRuns)
        .filter((run) => !options.status || run.status === options.status)
        .slice(0, options.limit ?? 200)
        .map((run) => ({ ...run, org_id: s.orgId, project_id: s.projectId }));
    }
    return (
      await this.trackingRead<{ runs: Types.RunSummary[] }>(
        "/tracking/runs",
        { status: options.status, limit: options.limit },
        s,
        signal,
      )
    ).runs;
  }

  async getRun(runId: string, scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<Types.RunDetail> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return { ...(await this.demoRun(runId)), org_id: s.orgId, project_id: s.projectId };
    return this.trackingRead(`/tracking/runs/${enc(runId)}`, {}, s, signal);
  }

  async listRunRollouts(
    runId: string,
    options: Types.RunRolloutsOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.RunRolloutsResponse> {
    if (this.forceDemo) return (await this.mock()).getMockRunRollouts(await this.demoRun(runId), options);
    return this.trackingRead(
      `/tracking/runs/${enc(runId)}/rollouts`,
      {
        kind: options.kind,
        actor: options.actor,
        limit: options.limit ?? 50,
        offset: options.offset ?? 0,
        include_replayed: options.includeReplayed ?? false,
      },
      scope,
      signal,
    );
  }

  async getRunRollout(
    runId: string,
    rolloutId: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.RunRollout> {
    if (this.forceDemo) {
      const rollout = (await this.mock()).getMockRunRollout(await this.demoRun(runId), rolloutId);
      if (!rollout) throw new ApiError("Rollout not found", 404);
      return rollout;
    }
    return this.trackingRead(`/tracking/runs/${enc(runId)}/rollouts/${enc(rolloutId)}`, {}, scope, signal);
  }

  async listRunCompletions(
    runId: string,
    options: Types.RunCompletionsOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.RunCompletionsResponse> {
    if (this.forceDemo) return (await this.mock()).getMockRunCompletions(await this.demoRun(runId), options);
    return this.trackingRead(
      `/tracking/runs/${enc(runId)}/completions`,
      {
        step: options.step,
        limit: options.limit ?? 50,
        offset: options.offset ?? 0,
        sort: options.sort ?? "recent",
        include_replayed: options.includeReplayed ?? false,
      },
      scope,
      signal,
    );
  }

  async getRunCompletion(
    runId: string,
    completionId: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.RunCompletion> {
    if (this.forceDemo) {
      const group = (await this.mock()).getMockRunCompletion(await this.demoRun(runId), completionId);
      if (!group) throw new ApiError("Completion group not found", 404);
      return group;
    }
    return this.trackingRead(`/tracking/runs/${enc(runId)}/completions/${enc(completionId)}`, {}, scope, signal);
  }

  async getCompletionStats(
    runId: string,
    options: Types.CompletionStatsOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.CompletionStatsResponse> {
    if (this.forceDemo)
      return (await this.mock()).getMockCompletionStats(await this.demoRun(runId), options.points ?? 200);
    return this.trackingRead(
      `/tracking/runs/${enc(runId)}/completions/stats`,
      { points: options.points ?? 200 },
      scope,
      signal,
    );
  }

  async getRunTable(
    runId: string,
    options: Types.RunTableOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.RunTableResponse> {
    if (this.forceDemo) {
      const table = (await this.mock()).getMockRunTable(await this.demoRun(runId), options);
      if (!table) throw new ApiError("Table not found", 404);
      return table;
    }
    return this.trackingRead(`/tracking/runs/${enc(runId)}/tables`, { ...options }, scope, signal);
  }

  async listRunMedia(
    runId: string,
    options: Types.RunMediaOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.RunMediaResponse> {
    if (this.forceDemo) return (await this.mock()).getMockRunMedia(await this.demoRun(runId), options);
    return this.trackingRead(
      `/tracking/runs/${enc(runId)}/media`,
      { key: options.key, limit: options.limit ?? 100, offset: options.offset ?? 0 },
      scope,
      signal,
    );
  }

  async fetchRunBlob(
    runId: string,
    digest: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Blob> {
    if (this.forceDemo) {
      const blob = (await this.mock()).getMockRunBlob(await this.demoRun(runId), digest);
      if (!blob) throw new ApiError("Blob not found", 404);
      return blob;
    }
    return this.requestBlob(
      this.scope(`/tracking/runs/${enc(runId)}/blobs/${enc(digest)}`, this.scopeSnapshot(scope)),
      signal,
    );
  }

  async getRunHistograms(
    runId: string,
    options: Types.RunHistogramsOptions,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.RunHistogramsResponse> {
    if (this.forceDemo) return (await this.mock()).getMockRunHistograms(await this.demoRun(runId), options);
    const query = appendQuery(`/tracking/runs/${enc(runId)}/histograms`, {
      key: options.key,
      x: options.x ?? "step",
      points: options.points ?? 200,
      bins: options.bins ?? 64,
      rank: options.rank,
    });
    return this.request(this.scope(query, this.scopeSnapshot(scope)), { signal });
  }

  async listRunEpisodes(
    runId: string,
    options: Types.RunEpisodesOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.RunEpisodesResponse> {
    if (this.forceDemo) return (await this.mock()).getMockRunEpisodes(await this.demoRun(runId), options);
    const query = appendQuery(`/tracking/runs/${enc(runId)}/episodes`, {
      limit: options.limit ?? 100,
      offset: options.offset ?? 0,
      include_replayed: options.includeReplayed ?? false,
      kind: options.kind,
      actor: options.actor,
      env: options.env,
    });
    return this.request(this.scope(query, this.scopeSnapshot(scope)), { signal });
  }

  async getEpisodeCurve(
    runId: string,
    options: Types.EpisodeCurveOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.EpisodeCurveResponse> {
    if (this.forceDemo) return (await this.mock()).getMockEpisodeCurve(await this.demoRun(runId), options);
    const query = appendQuery(`/tracking/runs/${enc(runId)}/episodes/curve`, {
      metric: options.metric ?? "return",
      kind: options.kind ?? "train",
      x: options.x ?? "step",
      points: options.points ?? 200,
      env: options.env,
      actor: options.actor,
    });
    return this.request(this.scope(query, this.scopeSnapshot(scope)), { signal });
  }

  async getEpisodeBreakdown(
    runId: string,
    options: Types.EpisodeBreakdownOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.EpisodeBreakdownResponse> {
    if (this.forceDemo) return (await this.mock()).getMockEpisodeBreakdown(await this.demoRun(runId), options);
    const query = appendQuery(`/tracking/runs/${enc(runId)}/episodes/breakdown`, {
      kind: options.kind ?? "train",
      last: options.last ?? 200,
    });
    return this.request(this.scope(query, this.scopeSnapshot(scope)), { signal });
  }

  async getRunSeries(
    runId: string,
    options: Types.RunSeriesOptions,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.RunSeriesResponse> {
    const x = options.x ?? "step";
    const points = options.points ?? 1000;
    if (options.keys.length > 32) throw new Error("Request at most 32 tracking keys at a time");
    if (this.forceDemo) return (await this.mock()).getMockRunSeries(await this.demoRun(runId), options.keys, x, points);
    const query = new URLSearchParams({ x, points: String(points) });
    for (const key of options.keys) query.append("key", key);
    if (options.rank !== undefined) query.set("rank", String(options.rank));
    if (options.includeReplayed !== undefined) query.set("include_replayed", String(options.includeReplayed));
    return this.request(this.scope(`/tracking/runs/${enc(runId)}/series?${query}`, this.scopeSnapshot(scope)), {
      signal,
    });
  }

  // ---- Session, Events, Health, Overview ----

  async getSessionAuthority(
    preferred: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.SessionAuthority> {
    const s = this.scopeSnapshot(preferred);
    if (this.forceDemo) {
      return {
        subject: "dashboard-demo",
        displayName: "Demo dataset",
        globalPermissions: [...FULL_DEMO_PERMS],
        scopes: [
          {
            ...s,
            displayName: "Demo project",
            registered: true,
            enabled: true,
            acceptsNewWork: true,
            roles: ["fleet_admin"],
            permissions: [...FULL_DEMO_PERMS],
          },
        ],
      };
    }
    const raw = await this.request<RawSessionAuthority>(this.scope("/session", s), { method: "GET", signal });
    return {
      subject: raw.subject,
      displayName: raw.display_name ?? undefined,
      globalPermissions: raw.global_permissions,
      scopes: raw.scopes.map((sc) => ({
        orgId: sc.org_id,
        projectId: sc.project_id,
        displayName: sc.display_name,
        registered: sc.registered,
        enabled: sc.enabled,
        acceptsNewWork: sc.accepts_new_work,
        roles: sc.roles,
        permissions: sc.permissions,
      })),
    };
  }

  async followEvents(
    onEvent: (event: StreamEvent) => void,
    signal: AbortSignal,
    onConnectionChange?: (connected: boolean) => void,
    scope: AuthScope = this.activeScope,
  ): Promise<void> {
    if (this.forceDemo) return;
    await this.runEventStream(
      `${this.baseUrl}${this.scope("/events/stream", this.scopeSnapshot(scope))}`,
      signal,
      onEvent,
      onConnectionChange,
    );
  }

  async followWorkloadLogs(
    id: string,
    handlers: {
      onRecord: (entry: Types.LogEntry) => void;
      onAttemptChanged: (attempt: number) => void;
      onConnectionChange?: (connected: boolean) => void;
    },
    signal: AbortSignal,
  ): Promise<void> {
    if (this.forceDemo) return;
    let delivered = 0;
    await this.runEventStream(
      `${this.baseUrl}/workloads/${enc(id)}/logs/stream`,
      signal,
      (event) => {
        if (event.event === "log.attempt_changed") {
          const attempt = (event.data as { attempt?: number } | null)?.attempt;
          if (typeof attempt === "number") handlers.onAttemptChanged(attempt);
          return;
        }
        if (event.event !== "log.record") return;
        const record = event.data as RawLogRecord | null;
        if (!record || typeof record.message !== "string") return;
        delivered += 1;
        handlers.onRecord(mapLogRecord(record, `${id}-stream-${delivered}`));
      },
      handlers.onConnectionChange,
    );
  }

  async getHealth(signal?: AbortSignal): Promise<Types.ControlPlaneHealth> {
    if (this.forceDemo) return { status: "demo", service: "eyvan" };
    return this.request("/health", { signal });
  }

  async getOverview(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<Types.OverviewData> {
    const s = this.scopeSnapshot(scope);
    const [workloads, cells, budgets, queueTrend] = await Promise.all([
      this.listWorkloads({}, s, signal),
      this.listCells(undefined, s, signal),
      this.listBudgets(s, signal),
      this.getQueueTrend(s, signal),
    ]);
    return computeOverview(workloads, cells, budgets, queueTrend);
  }

  async getQueueTrend(
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.OverviewData["queueTrend"]> {
    if (this.forceDemo) return [];
    const raw = await this.request<RawQueueTrend>(
      this.scope("/capacity/queue-trend?window_s=86400&buckets=7", this.scopeSnapshot(scope)),
      { method: "GET", signal },
    );
    return raw.points.map((p) => ({
      label: new Date(p.started_at).toISOString().slice(11, 16),
      submitted: p.submitted,
      admitted: p.admitted,
    }));
  }

  // ---- Workloads ----

  async listWorkloads(
    filters: WorkloadFilters = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkloadSummary[]> {
    const s = this.scopeSnapshot(scope);
    const workloads: Types.WorkloadSummary[] = this.forceDemo
      ? (await this.mock()).cloneMock((await this.mock()).mockWorkloads)
      : (await this.request<RawWorkload[]>(this.scope("/workloads", s), { method: "GET", signal })).map(mapWorkload);
    const search = filters.search?.toLowerCase();
    return workloads
      .filter(
        (w) =>
          (!search ||
            w.name.toLowerCase().includes(search) ||
            w.id.toLowerCase().includes(search) ||
            w.user.toLowerCase().includes(search)) &&
          (!filters.status || w.status === filters.status) &&
          (!filters.priority || w.priority === filters.priority),
      )
      .sort((a, b) => {
        const delta = Date.parse(b.submittedAt) - Date.parse(a.submittedAt);
        return delta !== 0 && Number.isFinite(delta) ? delta : b.id.localeCompare(a.id);
      });
  }

  async getWorkload(
    id: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkloadDetail> {
    this.scopeSnapshot(scope);
    if (this.forceDemo) {
      const m = await this.mock();
      const mock = m.getMockWorkload(id);
      if (!mock) throw new ApiError(`Workload ${id} was not found`, 404);
      return m.cloneMock(mock);
    }
    const raw = await this.request<RawWorkload>(`/workloads/${enc(id)}`, { method: "GET", signal });
    const detail = mapWorkload(raw);
    const workloadScope = { orgId: raw.org_id, projectId: raw.project_id };
    const soft = <T>(p: Promise<T>, fallback: (err: unknown) => T) =>
      p.catch((err: unknown) => {
        if (signal?.aborted) throw err;
        return fallback(err);
      });
    const [events, logs, progress, leases] = await Promise.all([
      soft(
        this.request<RawEvent[]>(this.scope(`/events?entity_type=workload&entity_id=${enc(id)}`, workloadScope), {
          method: "GET",
          signal,
        }),
        () => [] as RawEvent[],
      ),
      soft(
        this.requestText(`/workloads/${enc(id)}/logs`, WORKER_FORWARDED_TIMEOUT_MS, signal),
        (e) => `logs unavailable: ${e instanceof Error ? e.message : "unknown error"}`,
      ),
      soft(
        this.request<RawWorkloadProgress>(`/workloads/${enc(id)}/progress`, { method: "GET", signal }),
        () => undefined,
      ),
      soft(
        this.request<RawLease[]>(this.scope(`/leases?workload_id=${enc(id)}`, workloadScope), {
          method: "GET",
          signal,
        }),
        () => [] as RawLease[],
      ),
    ]);
    detail.allocation = leases.map((l) => ({
      host: l.cell_id,
      rack: l.state,
      resource: describeResources(l.resources.per_replica, l.resources.replicas),
      state: leaseAllocationState(l.state),
    }));
    if (!detail.cell && leases.length > 0) {
      detail.cell = (leases.find((l) => l.state === "active" || l.state === "revoking") ?? leases[0]).cell_id;
    }
    detail.timeline = events.map((ev): Types.TimelineEvent => {
      const elapsed = ((ev as { payload?: Record<string, unknown> }).payload ?? {})["dispatch_elapsed_s"];
      const stage = typeof elapsed === "number" ? `dispatch took ${elapsed < 1 ? "<1" : Math.round(elapsed)}s` : "";
      return {
        id: ev.id,
        timestamp: ev.timestamp,
        title: ev.action,
        detail: `${ev.previous_state ?? "new"} -> ${ev.new_state ?? "recorded"}${stage ? ` (${stage})` : ""}`,
        severity: ev.action.includes("failed") ? "critical" : "info",
        actor: ev.actor,
      };
    });
    detail.logs = logs
      .split("\n")
      .filter(Boolean)
      .map((line, i): Types.LogEntry => ({ id: `${id}-log-${i}`, ...parseLogLine(line) }));
    if (progress) {
      detail.progress = mapProgressPercent(progress);
      detail.queueReason ??= progress.failure_reason ?? progress.scheduling_reason ?? undefined;
      detail.phase = progress.phase;
    }
    return detail;
  }

  explainWorkload(
    id: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkloadExplanation> {
    this.scopeSnapshot(scope);
    return this.request(`/workloads/${enc(id)}/explain`, { signal });
  }

  async getWorkloadCost(
    id: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkloadSpend> {
    this.scopeSnapshot(scope);
    const raw = await this.request<RawWorkloadSpend>(`/workloads/${enc(id)}/cost`, { signal });
    return {
      workloadId: raw.workload_id,
      state: raw.state,
      acceleratorHours: raw.accelerator_hours ?? {},
      settled: raw.settled,
      priced: raw.priced,
      reserved: raw.reserved,
      leases: raw.leases,
      shape: raw.shape ?? undefined,
      capacityClass: raw.capacity_class ?? undefined,
      onDemandHourly: raw.on_demand_hourly ?? undefined,
      onDemandSource: raw.on_demand_source,
    };
  }

  workloadProcessStatus(
    id: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkloadProcessStatus> {
    this.scopeSnapshot(scope);
    return this.request(`/workloads/${enc(id)}/process-status`, { signal });
  }

  async submitWorkload(
    input: Types.SubmitWorkloadInput,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkloadDetail> {
    if (this.forceDemo) return (await this.mock()).createMockWorkload(input);
    const s = this.scopeSnapshot(scope);
    const payload = {
      org_id: s.orgId,
      project_id: s.projectId,
      command: input.command,
      pods: input.pods,
      zone: input.zone,
      name: input.name,
      environment: input.environment,
      metadata: input.labels,
      priority_band: input.priority,
      estimated_duration_seconds: input.estimatedDurationSeconds,
      checkpointable: input.checkpointable,
      checkpoint_hook: input.checkpointHook,
      checkpoint_output_uri: input.checkpointUri,
      ...(input.secretMounts && Object.keys(input.secretMounts).length > 0
        ? { secret_mounts: input.secretMounts }
        : {}),
      ...(input.setup ? { setup: input.setup } : {}),
      ...(input.dependencies?.length ? { dependencies: input.dependencies } : {}),
      ...(input.maxRetries !== undefined ? { max_retries: input.maxRetries } : {}),
      ...(input.maxFailureRetries !== undefined ? { max_failure_retries: input.maxFailureRetries } : {}),
      ...(input.maxPreemptionRetries !== undefined ? { max_preemption_retries: input.maxPreemptionRetries } : {}),
      ...(input.checkpointGraceSeconds !== undefined ? { checkpoint_grace_seconds: input.checkpointGraceSeconds } : {}),
      ...(input.reclaimPolicy !== undefined ? { reclaim_policy: input.reclaimPolicy } : {}),
      ...(input.namedAssets?.length ? { named_assets: input.namedAssets } : {}),
      ...(input.tpuChips ? { tpu_chips: input.tpuChips } : {}),
      ...(input.crossRegionTransferPolicy ? { cross_region_transfer_policy: input.crossRegionTransferPolicy } : {}),
      ...(input.workspace ? { workspace: input.workspace } : {}),
    };
    const raw = await this.send<RawWorkload>(
      "POST",
      `/fleets/${enc(input.fleet)}/node-types/${enc(input.shape)}/workloads`,
      payload,
      { signal, idempotency: true },
    );
    return mapWorkload(raw);
  }

  async workloadAction(
    id: string,
    action: "cancel" | "checkpoint" | "retry" | "kick",
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkloadDetail> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      const m = await this.mock();
      const mock = m.getMockWorkload(id);
      if (!mock) throw new ApiError(`Workload ${id} was not found`, 404);
      return {
        ...m.cloneMock(mock),
        status: action === "cancel" ? "preempting" : action === "checkpoint" ? "checkpointing" : "queued",
      };
    }
    const raw = await this.send<RawWorkload>("POST", `/workloads/${enc(id)}/${action}`, undefined, {
      signal,
      idempotency: true,
    });
    if (raw.org_id !== s.orgId || raw.project_id !== s.projectId) {
      throw new ApiError("Workload mutation returned a resource outside the immutable requested scope", 409);
    }
    return mapWorkload(raw);
  }

  // ---- Capacity, Fleet, Leases, Budgets, Policies, Audit ----

  async getLaunchLatency(
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.LaunchLatencyReport> {
    if (this.forceDemo)
      throw new ApiError("Launch latency is unavailable in demo mode; no live readings are requested.");
    this.scopeSnapshot(scope);
    return this.request("/capacity/launch-latency", { signal });
  }

  async getWarmth(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<Types.WarmthReport> {
    if (this.forceDemo)
      throw new ApiError("Warm capacity is unavailable in demo mode; no live readings are requested.");
    this.scopeSnapshot(scope);
    return this.request("/capacity/warmth", { signal });
  }

  async getBilling(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<Types.BillingReport> {
    if (this.forceDemo)
      throw new ApiError("Fleet billing is unavailable in demo mode; no live readings are requested.");
    this.scopeSnapshot(scope);
    return this.request("/capacity/billing", { signal });
  }

  async getTpuQuota(
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
    options: { project?: string; refresh?: boolean } = {},
  ): Promise<Types.TpuQuotaSnapshot> {
    if (this.forceDemo)
      throw new ApiError("Provider quota is unavailable in demo mode; no live readings are requested.");
    this.scopeSnapshot(scope);
    const suffix = appendQuery("", { project: options.project, refresh: options.refresh ? "true" : undefined });
    return this.request(`/capacity/quota${suffix}`, { signal }, PROVIDER_READ_TIMEOUT_MS);
  }

  async listCells(
    knownLeases?: Types.CapacityLease[],
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.Cell[]> {
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockCells);
    }
    const s = this.scopeSnapshot(scope);
    const [raw, leases] = knownLeases
      ? [await this.request<RawCell[]>("/cells", { method: "GET", signal }), knownLeases]
      : await Promise.all([
          this.request<RawCell[]>("/cells", { method: "GET", signal }),
          this.listLeases(s, signal, true),
        ]);
    return raw
      .filter((c) => c.state !== "deleted")
      .map((cell) => {
        const activeLeases = leases.filter(
          (l) => l.cell === cell.id && ["active", "activating", "revoking"].includes(l.state),
        );
        const allocated = cell.allocated ?? null;
        const resources = resourceRows(cell.capacity).map((item) => ({
          ...item,
          used: allocated
            ? resourceAmountByName(allocated, item.name)
            : activeLeases.reduce((sum, l) => sum + (l.resourceTotals?.[item.name] ?? 0), 0),
        }));
        const activeProjects = Array.isArray(cell.active_projects)
          ? cell.active_projects
          : [...new Set(activeLeases.map((l) => l.owner).filter(Boolean))];
        return {
          id: cell.id,
          name: cell.id,
          capacityClass: cell.capacity_class as Types.Cell["capacityClass"],
          acceleratorType: cell.accelerator_type || undefined,
          observedHosts:
            typeof cell.observed_tpu_vms === "number" && cell.observed_tpu_vms > 0 ? cell.observed_tpu_vms : undefined,
          backend: `${cell.provider}${cell.provider_project ? ` / ${cell.provider_project}` : ""}`,
          providerAccount: cell.provider_account ?? undefined,
          region: cell.region,
          zone: cell.zone ?? "-",
          status: cellStatus(cell.state),
          state: cell.state,
          unavailableReason: cell.unavailable_reason ?? undefined,
          unavailableDetail: cell.unavailable_detail ?? undefined,
          availability: cell.availability
            ? {
                cooldownUntil: cell.availability.cooldown_until ?? undefined,
                consecutiveFailures: cell.availability.consecutive_failures ?? 0,
                interruptions: cell.availability.interruptions ?? 0,
              }
            : undefined,
          utilization: Math.round(Math.max(0, ...resources.map((r) => (r.total ? (r.used / r.total) * 100 : 0)))),
          activeWorkloads:
            typeof cell.active_workloads === "number"
              ? cell.active_workloads
              : new Set(activeLeases.map((l) => l.workloadId)).size,
          activeProjects: activeProjects.length ? activeProjects : undefined,
          occupancyScope: allocated !== null || typeof cell.active_workloads === "number" ? "fleet" : "project",
          topology: describeTopology(cell.topology),
          resources,
          lastHeartbeat: cell.last_heartbeat_at ?? new Date(0).toISOString(),
        };
      });
  }

  async listFleetLeases(signal?: AbortSignal): Promise<Types.CapacityLease[]> {
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockLeases);
    }
    const [raw, cells] = await Promise.all([
      this.request<RawLease[]>("/leases", { method: "GET", signal }),
      this.request<RawCell[]>("/cells", { method: "GET", signal }),
    ]);
    const cellClasses = new Map(cells.map((c) => [c.id, c.capacity_class as Types.CapacityLease["class"]]));
    return raw.map((l) => mapLease(l, cellClasses, true));
  }

  async listLeases(
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
    includeFleetMetadata = true,
  ): Promise<Types.CapacityLease[]> {
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockLeases);
    }
    const s = this.scopeSnapshot(scope);
    const [raw, cells] = await Promise.all([
      this.request<RawLease[]>(this.scope("/leases", s), { method: "GET", signal }),
      includeFleetMetadata
        ? this.request<RawCell[]>("/cells", { method: "GET", signal })
        : Promise.resolve([] as RawCell[]),
    ]);
    const cellClasses = new Map(cells.map((c) => [c.id, c.capacity_class as Types.CapacityLease["class"]]));
    return raw.map((l) => mapLease(l, cellClasses, false));
  }

  async listCapacityEvents(limit = 200, signal?: AbortSignal): Promise<Types.AuditEvent[]> {
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockAuditEvents).filter((e) => e.category === "capacity");
    }
    const raw = await this.request<RawEvent[]>(`/fleet/events?entity_type=cell&limit=${limit}`, { signal });
    return raw.map((e) => mapAuditEvent(e, "capacity")).sort((a, b) => (b.sequence ?? 0) - (a.sequence ?? 0));
  }

  async listBudgets(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<Types.Budget[]> {
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockBudgets);
    }
    const s = this.scopeSnapshot(scope);
    let raw: RawBudget[];
    try {
      raw = [await this.request<RawBudget>(`/budgets/${enc(s.orgId)}/${enc(s.projectId)}`, { method: "GET", signal })];
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) raw = [];
      else throw e;
    }
    const forecasts = await Promise.all(
      raw.map(async (b) => {
        try {
          const st = await this.request<{ forecast: number | null }>(
            `/budgets/${enc(b.org_id)}/${enc(b.project_id)}/status`,
            {
              method: "GET",
              signal,
            },
          );
          return st.forecast ?? undefined;
        } catch (e) {
          if (signal?.aborted || (e instanceof ApiError && e.status === 403)) throw e;
          return undefined;
        }
      }),
    );
    return raw.map((b, i) => mapBudget(b, forecasts[i]));
  }

  async listPolicies(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<Types.SchedulingPolicy[]> {
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockPolicies);
    }
    const s = this.scopeSnapshot(scope);
    try {
      return [
        mapPolicy(
          await this.request<Types.ApiPolicyRecord>(`/policies/${enc(s.orgId)}/${enc(s.projectId)}`, {
            method: "GET",
            signal,
          }),
        ),
      ];
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) return [];
      throw e;
    }
  }

  async listAuditEvents(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<Types.AuditEvent[]> {
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockAuditEvents);
    }
    const raw = await this.request<RawEvent[]>(this.scope("/events?limit=1000", this.scopeSnapshot(scope)), {
      method: "GET",
      signal,
    });
    return raw
      .map((e) => mapAuditEvent(e))
      .sort((a, b) => {
        const dt = Date.parse(b.timestamp) - Date.parse(a.timestamp);
        return Number.isFinite(dt) && dt !== 0 ? dt : (b.sequence ?? 0) - (a.sequence ?? 0);
      });
  }

  async listAvailableShapes(
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.AvailableShape[]> {
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockAvailableShapes);
    }
    const payload = await this.request<{ pools: RawAvailablePool[] }>(
      this.scope("/capacity", this.scopeSnapshot(scope)),
      { signal },
    );
    return payload.pools
      .filter((p) => p.enabled)
      .map((p) => ({
        fleet: p.fleet,
        pool: p.pool,
        shape: p.accelerator_type,
        capacityClass: p.capacity_class as Types.AvailableShape["capacityClass"],
        region: p.region,
        zone: p.zone ?? undefined,
      }));
  }

  async drainCell(cellId: string, signal?: AbortSignal): Promise<{ id: string; state: string }> {
    if (this.forceDemo) throw new ApiError("Demo mode has no fleet to drain", 400);
    const raw = await this.send<RawCell>("POST", `/cells/${enc(cellId)}/drain`, undefined, {
      signal,
      idempotency: true,
    });
    return { id: raw.id, state: raw.state };
  }

  async listCapacityPools(
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.CapacityPoolSummary[]> {
    if (this.forceDemo) return [];
    const raw = await this.request<Record<string, unknown>[]>(this.scope("/capacity-pools", scope), { signal });
    const optStr = (v: unknown) => (typeof v === "string" && v ? v : null);
    return (Array.isArray(raw) ? raw : []).map((p) => ({
      id: String(p.id ?? ""),
      fleetName: String(p.fleet_name ?? ""),
      acceleratorType: (p.accelerator_type as string | null) ?? null,
      capacityClass: String(p.capacity_class ?? ""),
      zone: (p.zone as string | null) ?? null,
      region: (p.region as string | null) ?? null,
      maxCells: Number(p.max_cells ?? 0),
      minCells: Number(p.min_cells ?? 0),
      enabled: p.enabled !== false,
      provider: optStr(p.provider),
      providerProject: optStr(p.provider_project),
      providerAccount: optStr(p.provider_account),
    }));
  }

  async getProjectUsage(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<Types.ProjectUsage> {
    if (this.forceDemo) return { orgId: scope.orgId, projectId: scope.projectId, subjects: [] };
    const raw = await this.request<Record<string, unknown>>(this.scope("/usage", scope), { signal });
    const subjects = Array.isArray(raw.subjects) ? (raw.subjects as Record<string, unknown>[]) : [];
    return {
      orgId: String(raw.org_id ?? scope.orgId),
      projectId: String(raw.project_id ?? scope.projectId),
      subjects: subjects.map((e) => ({
        subject: String(e.subject ?? "unknown"),
        workloads: Number(e.workloads ?? 0),
        settledWorkloads: Number(e.settled_workloads ?? 0),
        leases: Number(e.leases ?? 0),
        acceleratorHours: Number(e.accelerator_hours ?? 0),
        runningSeconds: Number(e.running_seconds ?? 0),
        settledCost: Number(e.settled_cost ?? 0),
        unpricedLeases: Number(e.unpriced_leases ?? 0),
      })),
    };
  }

  async disableFleet(fleetName: string, signal?: AbortSignal): Promise<number> {
    if (this.forceDemo) throw new ApiError("Demo mode has no fleet to stop", 400);
    const pools = await this.send<unknown[]>("DELETE", `/fleets/${enc(fleetName)}`, undefined, {
      signal,
      idempotency: true,
    });
    return Array.isArray(pools) ? pools.length : 0;
  }

  async updatePolicy(
    policy: Types.SchedulingPolicy,
    update: boolean | Types.PolicyUpdatePatch,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.SchedulingPolicy> {
    const patch: Types.PolicyUpdatePatch = typeof update === "boolean" ? { preemptionEnabled: update } : update;
    const nextPreemption = patch.preemptionEnabled ?? policy.preemptionEnabled;
    const nextXRegion = normalizeCrossRegionTransferPolicy(
      patch.crossRegionTransferPolicy ?? policy.crossRegionTransferPolicy,
    );
    const nextBuckets = [...(patch.crossRegionAllowedBuckets ?? policy.crossRegionAllowedBuckets ?? [])];
    const nextMulti = patch.crossRegionAllowMultiregion ?? policy.crossRegionAllowMultiregion ?? true;
    const base = policy.configuration;
    const hasConfigPatch =
      patch.allowedProviders !== undefined ||
      patch.allowedRegions !== undefined ||
      patch.allowedCapacityClasses !== undefined ||
      patch.deniedAcceleratorTypes !== undefined ||
      patch.maxPriority !== undefined;
    const nextConfig =
      base || hasConfigPatch
        ? {
            allowedProviders: patch.allowedProviders ?? base?.allowedProviders ?? [],
            allowedRegions: patch.allowedRegions ?? base?.allowedRegions ?? [],
            allowedCapacityClasses: patch.allowedCapacityClasses ?? base?.allowedCapacityClasses ?? [],
            deniedAcceleratorTypes: patch.deniedAcceleratorTypes ?? base?.deniedAcceleratorTypes ?? [],
            allowedSecretReferences: patch.allowedSecretReferences ?? base?.allowedSecretReferences ?? [],
            maxPriority: patch.maxPriority ?? base?.maxPriority ?? 1000,
          }
        : undefined;
    if (this.forceDemo) {
      const m = await this.mock();
      const updated: Types.SchedulingPolicy = {
        ...m.cloneMock(policy),
        preemptionEnabled: nextPreemption,
        crossRegionTransferPolicy: nextXRegion,
        crossRegionAllowedBuckets: nextBuckets,
        crossRegionAllowMultiregion: nextMulti,
        updatedAt: new Date().toISOString(),
        ...(nextConfig ? { configuration: nextConfig } : {}),
      };
      if (nextConfig) {
        const c = [
          nextConfig.allowedRegions.join(", ") || "all regions",
          nextConfig.allowedCapacityClasses.join(", ") || "all capacity classes",
          nextConfig.allowedProviders.join(", ") || "all providers",
        ].join("; ");
        updated.summary = `${c}; preemption ${nextPreemption ? "enabled" : "disabled"}`;
      }
      return updated;
    }
    const s = this.scopeSnapshot(scope);
    if (!nextConfig) throw new ApiError(`Policy ${policy.id} is missing its editable configuration`);
    const payload: Types.PolicyPutRequest = {
      allowed_providers: nextConfig.allowedProviders,
      allowed_regions: nextConfig.allowedRegions,
      allowed_capacity_classes: nextConfig.allowedCapacityClasses,
      denied_accelerator_types: nextConfig.deniedAcceleratorTypes,
      allowed_secret_references: nextConfig.allowedSecretReferences,
      max_priority: nextConfig.maxPriority,
      preemption_enabled: nextPreemption,
      cross_region_transfer_policy: nextXRegion,
      cross_region_allowed_buckets: nextBuckets,
      cross_region_allow_multiregion: nextMulti,
    };
    const raw = await this.send<Types.ApiPolicyRecord>(
      "PUT",
      `/policies/${enc(s.orgId)}/${enc(s.projectId)}`,
      payload,
      {
        signal,
        idempotency: true,
      },
    );
    if (raw.org_id !== s.orgId || raw.project_id !== s.projectId) {
      throw new ApiError("Policy mutation returned a resource outside the immutable requested scope", 409);
    }
    return mapPolicy(raw);
  }

  putPolicy(
    policy: Types.SchedulingPolicy,
    patch: Types.PolicyUpdatePatch,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.SchedulingPolicy> {
    return this.updatePolicy(policy, patch, scope, signal);
  }

  async putBudget(input: Types.BudgetPutInput, signal?: AbortSignal): Promise<Types.Budget> {
    if (this.forceDemo) {
      const m = await this.mock();
      const id = `${input.orgId}/${input.projectId}`;
      const idx = m.mockBudgets.findIndex((b) => b.id === id || b.owner === input.projectId);
      const existing = idx >= 0 ? m.mockBudgets[idx] : undefined;
      const updated: Types.Budget = {
        id,
        owner: input.projectId,
        scope: "project",
        spent: existing?.spent ?? 0,
        limit: input.limit,
        forecast: existing?.forecast,
        period: input.period,
        enforcement: input.hardLimit ? "hard" : "soft",
        alertThresholds: input.alertThresholds ? [...input.alertThresholds] : undefined,
        acceleratorHourLimits: input.acceleratorHourLimits ? { ...input.acceleratorHourLimits } : undefined,
      };
      if (idx >= 0) m.mockBudgets[idx] = updated;
      else m.mockBudgets.push(updated);
      return m.cloneMock(updated);
    }
    const raw = await this.send<RawBudget>(
      "PUT",
      `/budgets/${enc(input.orgId)}/${enc(input.projectId)}`,
      {
        limit: input.limit,
        period: input.period,
        hard_limit: input.hardLimit,
        alert_thresholds: input.alertThresholds ?? [],
        accelerator_hour_limits: input.acceleratorHourLimits ?? {},
        currency: "USD",
      },
      { signal, idempotency: true },
    );
    return mapBudget(raw);
  }

  async deleteCell(
    cellId: string,
    signal?: AbortSignal,
    options: { force?: boolean } = {},
  ): Promise<{ id: string; state: string }> {
    if (this.forceDemo) throw new ApiError("Demo mode has no fleet cell to delete", 400);
    const suffix = options.force ? "?force=true" : "";
    const raw = await this.send<RawCell>("DELETE", `/cells/${enc(cellId)}${suffix}`, undefined, {
      signal,
      idempotency: true,
    });
    return { id: raw.id, state: raw.state };
  }

  // ---- Webhooks, Storage Region, Artifacts, Projects, Grants ----

  async listWebhooks(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<Types.WebhookSubscription[]> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockWebhooks);
    }
    return this.request(this.scope("/webhooks", s), { signal });
  }

  async createWebhook(
    input: Types.WebhookCreateInput,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WebhookSubscription> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return (await this.mock()).createMockWebhook(input, s.orgId, s.projectId);
    return this.send(
      "POST",
      "/webhooks",
      {
        org_id: s.orgId,
        project_id: s.projectId,
        url: input.url,
        secret: input.secret,
        entity_types: input.entity_types ?? [],
        actions: input.actions ?? [],
      },
      { signal },
    );
  }

  async deleteWebhook(webhookId: string, signal?: AbortSignal): Promise<Types.WebhookSubscription> {
    if (this.forceDemo) {
      const m = await this.mock();
      const idx = m.mockWebhooks.findIndex((i) => i.id === webhookId);
      if (idx === -1) throw new ApiError("Webhook not found", 404);
      return m.cloneMock(m.mockWebhooks.splice(idx, 1)[0]);
    }
    return this.send("DELETE", `/webhooks/${enc(webhookId)}`, undefined, { signal });
  }

  async checkStorageRegion(
    input: Types.StorageRegionCheckInput,
    signal?: AbortSignal,
  ): Promise<Types.StorageRegionCheckResult> {
    if (this.forceDemo) return (await this.mock()).checkMockStorageRegion(input);
    return this.send(
      "POST",
      "/api/v1/storage/check-region",
      {
        uri: input.uri,
        ...(input.region ? { region: input.region } : {}),
        strict: Boolean(input.strict),
        allowed_buckets: input.allowed_buckets ?? [],
      },
      { signal, timeoutMs: STORAGE_REGION_CHECK_TIMEOUT_MS },
    );
  }

  async listManagedArtifacts(
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.ManagedArtifact[]> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockManagedArtifacts);
    }
    return this.request(this.scope("/artifacts", s), { signal });
  }

  async listProjects(orgId: string, signal?: AbortSignal): Promise<Types.ProjectRecord[]> {
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockProjects);
    }
    return this.request(`/organizations/${enc(orgId)}/projects`, { signal });
  }

  async registerProject(input: Types.ProjectRegisterInput, signal?: AbortSignal): Promise<Types.ProjectRecord> {
    if (this.forceDemo) return (await this.mock()).registerMockProject(input);
    return this.send(
      "PUT",
      `/organizations/${enc(input.orgId)}/projects/${enc(input.projectId)}`,
      {
        display_name: input.displayName,
        owner: input.owner,
        enabled: input.enabled ?? true,
        labels: input.labels ?? {},
      },
      { signal, idempotency: true },
    );
  }

  async listRoleGrants(
    options: { subject?: string; orgId?: string } = {},
    signal?: AbortSignal,
  ): Promise<Types.DurableRoleGrant[]> {
    if (this.forceDemo) {
      const m = await this.mock();
      return m
        .cloneMock(m.mockRoleGrants)
        .filter(
          (i) =>
            (!options.subject || i.subject === options.subject) && (!options.orgId || i.grant.org_id === options.orgId),
        );
    }
    const suffix = appendQuery("", { subject: options.subject, org_id: options.orgId });
    return this.request(`/grants${suffix}`, { signal });
  }

  async issueRoleGrant(input: Types.RoleGrantIssueInput, signal?: AbortSignal): Promise<Types.DurableRoleGrant> {
    if (this.forceDemo) return (await this.mock()).issueMockRoleGrant(input);
    const orgId = input.role === "fleet_admin" ? null : (input.orgId ?? null);
    const projectId = input.role === "fleet_admin" || input.role === "org_admin" ? null : (input.projectId ?? null);
    return this.send(
      "POST",
      "/grants",
      {
        subject: input.subject,
        grant: { role: input.role, org_id: orgId, project_id: projectId },
        reason: input.reason ?? "",
      },
      { signal, idempotency: true },
    );
  }

  async revokeRoleGrant(input: Types.RoleGrantRevokeInput, signal?: AbortSignal): Promise<void> {
    if (this.forceDemo) {
      const m = await this.mock();
      const idx = m.mockRoleGrants.findIndex(
        (i) =>
          i.subject === input.subject &&
          i.grant.role === input.role &&
          (i.grant.org_id ?? "") === (input.orgId ?? "") &&
          (i.grant.project_id ?? "") === (input.projectId ?? ""),
      );
      if (idx >= 0) m.mockRoleGrants.splice(idx, 1);
      return;
    }
    const q = new URLSearchParams({
      subject: input.subject,
      role: input.role,
      org_id: input.orgId ?? "",
      project_id: input.projectId ?? "",
    });
    await this.requestEmpty(`/grants?${q}`, { method: "DELETE", signal });
  }

  // ---- Collaboration, Compare, Experiments, Notes ----

  async compareRuns(
    input: Types.RunCompareInput,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.RunCompareResponse> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return (await this.mock()).getMockCompareRuns(input, s.orgId, s.projectId);
    return this.send(
      "POST",
      "/api/v1/tracking/compare",
      {
        org_id: s.orgId,
        project_id: s.projectId,
        run_ids: input.runIds,
        keys: input.keys ?? [],
        x: input.x ?? "step",
        points: input.points ?? 300,
      },
      { signal, timeoutMs: TRACKING_FANOUT_TIMEOUT_MS },
    );
  }

  async updateRunSharing(
    runId: string,
    patch: Types.RunSharingPatch,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.RunCollaborationOverlay> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return (await this.mock()).updateMockRunSharing(runId, patch, s.orgId, s.projectId);
    return this.send("PATCH", this.scope(`/api/v1/collaboration/runs/${enc(runId)}`, s), patch, { signal });
  }

  async listExperiments(
    options: { kind?: Types.ExperimentKind; subject?: string; visibility?: string } = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.ExperimentRecord[]> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      const m = await this.mock();
      return m
        .cloneMock(m.mockExperiments)
        .filter(
          (e) =>
            (!options.kind || e.kind === options.kind) &&
            (!options.subject || e.subject === options.subject) &&
            (!options.visibility || e.visibility === options.visibility),
        );
    }
    const path = this.scope(appendQuery("/api/v1/collaboration/experiments", options), s);
    return (await this.api<{ experiments: Types.ExperimentRecord[] }>(path, { signal })).experiments;
  }

  async createExperiment(
    input: Types.ExperimentCreateInput,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.ExperimentRecord> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return (await this.mock()).createMockExperiment(input, s.orgId, s.projectId);
    return this.send(
      "POST",
      "/api/v1/collaboration/experiments",
      { org_id: s.orgId, project_id: s.projectId, ...input },
      { signal },
    );
  }

  async updateExperiment(
    expId: string,
    patch: Types.ExperimentUpdatePatch,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.ExperimentRecord> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      const updated = (await this.mock()).updateMockExperiment(expId, patch);
      if (!updated) throw new ApiError("Experiment not found", 404);
      return updated;
    }
    return this.send("PATCH", this.scope(`/api/v1/collaboration/experiments/${enc(expId)}`, s), patch, { signal });
  }

  async deleteExperiment(expId: string, scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<void> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      if (!(await this.mock()).deleteMockExperiment(expId)) throw new ApiError("Experiment not found", 404);
      return;
    }
    await this.apiEmpty(this.scope(`/api/v1/collaboration/experiments/${enc(expId)}`, s), { method: "DELETE", signal });
  }

  async getExperimentLeaderboard(
    expId: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.ExperimentLeaderboardResponse> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      const board = (await this.mock()).getMockExperimentLeaderboard(expId);
      if (!board) throw new ApiError("Experiment not found", 404);
      return board;
    }
    return this.api(
      this.scope(`/api/v1/collaboration/experiments/${enc(expId)}/leaderboard`, s),
      { signal },
      TRACKING_FANOUT_TIMEOUT_MS,
    );
  }

  async getCollaborationFeed(
    limit = 30,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.CollaborationFeedResponse> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return (await this.mock()).getMockCollaborationFeed(limit, s.orgId, s.projectId);
    return this.api(this.scope(appendQuery("/api/v1/collaboration/feed", { limit }), s), { signal });
  }

  async listNotes(
    targetType: "run" | "experiment",
    targetId: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.CollaborationNote[]> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      const m = await this.mock();
      return m.cloneMock(m.mockNotes).filter((n) => n.target_type === targetType && n.target_id === targetId);
    }
    const path = this.scope(
      appendQuery("/api/v1/collaboration/notes", { target_type: targetType, target_id: targetId }),
      s,
    );
    return (await this.api<{ notes: Types.CollaborationNote[] }>(path, { signal })).notes;
  }

  async createNote(
    input: Types.CollaborationNoteInput,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.CollaborationNote> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return (await this.mock()).createMockNote(input, s.orgId, s.projectId);
    return this.send(
      "POST",
      "/api/v1/collaboration/notes",
      { org_id: s.orgId, project_id: s.projectId, ...input },
      { signal },
    );
  }

  async deleteNote(noteId: string, scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<void> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      if (!(await this.mock()).deleteMockNote(noteId)) throw new ApiError("Note not found", 404);
      return;
    }
    await this.apiEmpty(this.scope(`/api/v1/collaboration/notes/${enc(noteId)}`, s), { method: "DELETE", signal });
  }

  // ---- EasyDeL Workflows, Evaluations & Inference Deployments ----

  async getEasyDeLCatalog(signal?: AbortSignal): Promise<Types.EasyDeLCatalogResponse> {
    if (this.forceDemo) return structuredClone((await this.yaml()).BUILTIN_EASYDEL_CATALOG);
    return this.request("/easydel/catalog", { signal }, TRACKING_READ_TIMEOUT_MS);
  }

  async getEasyDeLTrainerSchema(trainerId: string, signal?: AbortSignal): Promise<Types.EasyDeLTrainerSchemaResponse> {
    if (this.forceDemo) {
      const summary = (await this.yaml()).BUILTIN_EASYDEL_CATALOG.trainers.find((i) => i.id === trainerId);
      return {
        id: trainerId,
        trainer: trainerId,
        class: summary?.class ?? `${trainerId.toUpperCase()}Config`,
        module: summary?.module ?? "easydel.trainers",
        family: summary?.family ?? "custom",
        summary: summary?.summary ?? "EasyDeL Trainer",
        mro: [summary?.class ?? "TrainingArguments", "TrainingArguments"],
        aliases: [],
        elarge_trainer_type: summary?.elarge_trainer_type ?? trainerId,
        essential: [
          { field: "learning_rate", why: "Optimizer step size." },
          { field: "total_batch_size", why: "Global batch size across devices." },
          { field: "save_directory", why: "Durable checkpoint directory." },
        ],
        essential_one_of: [{ fields: ["num_train_epochs", "max_training_steps"], why: "Training length." }],
        launch_inputs: {},
        elarge_defaults: {},
        elarge_only_keys: [],
        elarge_environment_keys: [],
        constraints: [],
        total_fields: 5,
        fields: [
          { name: "learning_rate", type: "float", default: 2e-5, help: "Peak learning rate." },
          { name: "total_batch_size", type: "int", default: 32, help: "Global batch size." },
          { name: "gradient_accumulation_steps", type: "int", default: 1, help: "Micro-steps per update." },
          { name: "optimizer", type: "str", default: "adamw", choices: ["adamw", "lion", "rmsprop", "adafactor"] },
          { name: "max_length", type: "int", default: 4096, help: "Maximum sequence length." },
        ],
      };
    }
    return this.request(`/easydel/trainers/${enc(trainerId)}`, { signal }, TRACKING_READ_TIMEOUT_MS);
  }

  async validateEasyDeLWorkflow(
    input: Types.EasyDeLValidateRequest,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.EasyDeLValidateResponse> {
    if (this.forceDemo) {
      const y = await this.yaml();
      const parsed = input.elarge_yaml ? y.parseYamlDocument(input.elarge_yaml) : { value: input.elarge_config ?? {} };
      const errors = parsed.error
        ? [{ code: "yaml_syntax", path: `line ${parsed.error.line}`, message: parsed.error.message }]
        : y.scanClientSecrets(parsed.value, input.environment ?? {}, input.runtime ?? {});
      return {
        valid: errors.length === 0,
        normalized_config: parsed.value,
        canonical_yaml: parsed.value ? `${y.serializeYaml(parsed.value)}\n` : null,
        errors,
        warnings: [],
        sizing: null,
      };
    }
    return this.scopedSend("POST", "/easydel/validate", input as Record<string, unknown>, scope, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
    });
  }

  async renderEasyDeLWorkflow(
    input: Types.EasyDeLRenderRequest,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.EasyDeLRenderResponse> {
    if (this.forceDemo) {
      const y = await this.yaml();
      const yaml =
        input.elarge_yaml ??
        (input.elarge_config ? `${y.serializeYaml(input.elarge_config)}\n` : "actions: [validate]\n");
      const hasHooks =
        (input.runtime?.python_imports?.length ?? 0) > 0 || (input.runtime?.python_hooks?.length ?? 0) > 0;
      return {
        yaml,
        launcher_python: hasHooks
          ? `# Generated EasyDeL workflow launcher\nimport importlib\n# Imports: ${(input.runtime?.python_imports ?? []).join(", ")}\n`
          : null,
        command: hasHooks
          ? "python run_easydel_workflow.py"
          : "python -m easydel.scripts.elarge --config easydel-workflow.yaml",
        setup: null,
        setup_summary: {
          install_mode: input.runtime?.install_mode ?? "easydel_setup",
          ref: input.runtime?.ref ?? "main",
        },
        dependencies: input.runtime?.extra_dependencies ?? [],
        tracking_env: {},
        warnings: [],
      };
    }
    return this.scopedSend("POST", "/easydel/render", input as Record<string, unknown>, scope, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
    });
  }

  async listWorkflows(
    options: Types.WorkflowListOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkflowListResponse> {
    if (this.forceDemo) return { items: [], total: 0, next_cursor: null };
    return this.request(this.scope(appendQuery("/workflows", { ...options }), this.scopeSnapshot(scope)), { signal });
  }

  async createWorkflow(
    input: Types.WorkflowCreateRequest,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkflowCreateResponse> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      const y = await this.yaml();
      const now = new Date().toISOString();
      const id = `wf_demo_${Date.now().toString(16)}`;
      const config = input.elarge_config ?? y.parseYamlDocument(input.elarge_yaml ?? "").value ?? {};
      return {
        workflow: {
          id,
          org_id: s.orgId,
          project_id: s.projectId,
          owner: "demo",
          name: input.name,
          description: input.description ?? "",
          kind: "easydel_elarge",
          mode: input.mode ?? "sft",
          trainer_type: (config.trainer as { trainer_type?: string } | undefined)?.trainer_type ?? null,
          actions: ["validate", "train"],
          model_name: (config.model as { name_or_path?: string } | undefined)?.name_or_path ?? null,
          tags: input.tags ?? [],
          visibility: input.visibility ?? "private",
          shared_with: input.shared_with ?? [],
          latest_version: 1,
          launch_count: 0,
          fork_count: 0,
          archived: false,
          created_at: now,
          updated_at: now,
        },
        revision: {
          workflow_id: id,
          version: 1,
          author: "demo",
          change_note: input.change_note ?? "Initial revision",
          elarge_config: config,
          elarge_yaml_raw: input.elarge_yaml ?? null,
          runtime: { ...y.createDefaultRuntime(), ...(input.runtime ?? {}) },
          hardware: { ...y.createDefaultHardware(), ...(input.hardware ?? {}) },
          tracking: { ...y.createDefaultTracking(), ...(input.tracking ?? {}) },
          environment: input.environment ?? {},
          secret_mounts: input.secret_mounts ?? {},
          labels: input.labels ?? {},
          content_sha256: "0".repeat(64),
          created_at: now,
        },
      };
    }
    return this.scopedSend("POST", "/workflows", input as unknown as Record<string, unknown>, s, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
      idempotency: "workflow-create",
    });
  }

  async getWorkflow(
    workflowId: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkflowDetailResponse> {
    if (this.forceDemo) throw new ApiError(`Workflow ${workflowId} was not found`, 404);
    return this.request(
      this.scope(`/workflows/${enc(workflowId)}`, this.scopeSnapshot(scope)),
      { signal },
      TRACKING_READ_TIMEOUT_MS,
    );
  }

  async updateWorkflow(
    workflowId: string,
    patch: Types.WorkflowPatchRequest,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkflowPatchResponse> {
    if (this.forceDemo) throw new ApiError(`Workflow ${workflowId} was not found`, 404);
    return this.scopedSend("PATCH", `/workflows/${enc(workflowId)}`, patch as Record<string, unknown>, scope, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
    });
  }

  async deleteWorkflow(
    workflowId: string,
    hard = false,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkflowDeleteResponse> {
    if (this.forceDemo) return { workflow_id: workflowId, archived: !hard, deleted: hard };
    const target = hard ? `/workflows/${enc(workflowId)}?hard=true` : `/workflows/${enc(workflowId)}`;
    return this.request(this.scope(target, this.scopeSnapshot(scope)), { method: "DELETE", signal });
  }

  async listWorkflowRevisions(
    workflowId: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkflowRevisionsResponse> {
    if (this.forceDemo) return { workflow_id: workflowId, revisions: [] };
    return this.request(this.scope(`/workflows/${enc(workflowId)}/revisions`, this.scopeSnapshot(scope)), { signal });
  }

  async getWorkflowRevision(
    workflowId: string,
    version: number,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkflowRevisionResponse> {
    if (this.forceDemo) throw new ApiError(`Revision v${version} was not found`, 404);
    return this.request(
      this.scope(`/workflows/${enc(workflowId)}/revisions/${enc(String(version))}`, this.scopeSnapshot(scope)),
      { signal },
    );
  }

  async diffWorkflow(
    workflowId: string,
    options: { from_version?: number; to_version?: number; against?: "fork_parent" } = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkflowDiffResponse> {
    if (this.forceDemo) {
      return {
        left_label: options.from_version ? `v${options.from_version}` : "parent",
        right_label: options.to_version ? `v${options.to_version}` : "latest",
        semantic_changes: [],
        yaml_unified_diff: "",
        packages_diff: [],
        hooks_diff: [],
      };
    }
    return this.request(
      this.scope(appendQuery(`/workflows/${enc(workflowId)}/diff`, options), this.scopeSnapshot(scope)),
      {
        signal,
      },
    );
  }

  async forkWorkflow(
    workflowId: string,
    input: Types.WorkflowForkRequest = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkflowForkResponse> {
    if (this.forceDemo) throw new ApiError(`Workflow ${workflowId} was not found`, 404);
    return this.scopedSend("POST", `/workflows/${enc(workflowId)}/fork`, input as Record<string, unknown>, scope, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
      idempotency: "workflow-fork",
    });
  }

  async launchWorkflow(
    workflowId: string,
    input: Types.WorkflowLaunchRequest = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkflowLaunchResponse> {
    if (this.forceDemo) throw new ApiError("Demo mode cannot launch saved workflows", 400);
    return this.scopedSend("POST", `/workflows/${enc(workflowId)}/launch`, input as Record<string, unknown>, scope, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
      idempotency: "workflow-launch",
    });
  }

  async listWorkflowLaunches(
    workflowId: string,
    limit?: number,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.WorkflowLaunchesResponse> {
    if (this.forceDemo) return { workflow_id: workflowId, launches: [] };
    return this.request(
      this.scope(appendQuery(`/workflows/${enc(workflowId)}/launches`, { limit }), this.scopeSnapshot(scope)),
      { signal },
      TRACKING_READ_TIMEOUT_MS,
    );
  }

  async kickoffEvaluation(
    input: Types.EvalKickoffRequest,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.EvalKickoffResponse> {
    if (this.forceDemo) throw new ApiError("Demo mode cannot launch evaluation kickoffs", 400);
    return this.scopedSend("POST", "/workflows/eval-kickoff", input as unknown as Record<string, unknown>, scope, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
      idempotency: "eval-kickoff",
    });
  }

  async listEvaluations(
    options: { limit?: number } = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.EvaluationListResponse> {
    if (this.forceDemo) return { items: [], total: 0 };
    return this.request(
      this.scope(appendQuery("/evaluations", options), this.scopeSnapshot(scope)),
      { signal },
      TRACKING_READ_TIMEOUT_MS,
    );
  }

  async listInferenceDeployments(
    scope: AuthScope | null = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.InferenceDeploymentListItem[]> {
    if (this.forceDemo) return [];
    const path =
      scope === null ? "/inference/deployments" : this.scope("/inference/deployments", this.scopeSnapshot(scope));
    return this.request(path, { signal }, TRACKING_READ_TIMEOUT_MS);
  }

  async getInferenceDeployment(
    deploymentId: string,
    decisionsLimit = 50,
    signal?: AbortSignal,
  ): Promise<Types.InferenceDeploymentDetailResponse> {
    if (this.forceDemo) throw new ApiError(`Inference deployment ${deploymentId} was not found`, 404);
    return this.request(
      `/inference/deployments/${enc(deploymentId)}?decisions_limit=${enc(String(decisionsLimit))}`,
      { signal },
      TRACKING_READ_TIMEOUT_MS,
    );
  }

  async createInferenceDeployment(
    input: Types.InferenceDeploymentCreateRequest,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Types.InferenceDeploymentCreateResponse> {
    if (this.forceDemo) throw new ApiError("Demo mode cannot create inference deployments", 400);
    return this.scopedSend("POST", "/inference/deployments", input as unknown as Record<string, unknown>, scope, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
      idempotency: "inference-create",
    });
  }

  async updateInferenceDeployment(
    deploymentId: string,
    patch: Types.InferenceDeploymentUpdateRequest,
    signal?: AbortSignal,
  ): Promise<Types.InferenceDeploymentRecord> {
    if (this.forceDemo) throw new ApiError("Demo mode cannot update inference deployments", 400);
    return this.send("PATCH", `/inference/deployments/${enc(deploymentId)}`, patch, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
    });
  }

  async scaleInferenceDeployment(
    deploymentId: string,
    input: Types.InferenceDeploymentScaleRequest,
    signal?: AbortSignal,
  ): Promise<Types.InferenceDeploymentRecord> {
    if (this.forceDemo) throw new ApiError("Demo mode cannot scale inference deployments", 400);
    return this.send("POST", `/inference/deployments/${enc(deploymentId)}/scale`, input, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
    });
  }

  async pauseInferenceDeployment(deploymentId: string, signal?: AbortSignal): Promise<Types.InferenceDeploymentRecord> {
    if (this.forceDemo) throw new ApiError("Demo mode cannot pause inference deployments", 400);
    return this.send("POST", `/inference/deployments/${enc(deploymentId)}/pause`, undefined, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
    });
  }

  async resumeInferenceDeployment(
    deploymentId: string,
    signal?: AbortSignal,
  ): Promise<Types.InferenceDeploymentRecord> {
    if (this.forceDemo) throw new ApiError("Demo mode cannot resume inference deployments", 400);
    return this.send("POST", `/inference/deployments/${enc(deploymentId)}/resume`, undefined, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
    });
  }

  async deleteInferenceDeployment(deploymentId: string, signal?: AbortSignal): Promise<void> {
    if (this.forceDemo) throw new ApiError("Demo mode cannot delete inference deployments", 400);
    await this.send("DELETE", `/inference/deployments/${enc(deploymentId)}`, undefined, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
    });
  }

  async revealInferenceApiKey(deploymentId: string, signal?: AbortSignal): Promise<Types.InferenceApiKeyResponse> {
    if (this.forceDemo) throw new ApiError("Demo mode cannot reveal inference API keys", 400);
    return this.send("POST", `/inference/deployments/${enc(deploymentId)}/api-key/reveal`, undefined, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
    });
  }

  async rotateInferenceApiKey(
    deploymentId: string,
    apiKey?: string,
    signal?: AbortSignal,
  ): Promise<Types.InferenceApiKeyResponse> {
    if (this.forceDemo) throw new ApiError("Demo mode cannot rotate inference API keys", 400);
    return this.send(
      "POST",
      `/inference/deployments/${enc(deploymentId)}/api-key/rotate`,
      apiKey ? { api_key: apiKey } : {},
      {
        signal,
        timeoutMs: TRACKING_READ_TIMEOUT_MS,
      },
    );
  }

  async drainInferenceReplica(
    deploymentId: string,
    replicaId: string,
    reason = "operator requested graceful drain",
    signal?: AbortSignal,
  ): Promise<Types.InferenceReplicaRecord> {
    if (this.forceDemo) throw new ApiError("Demo mode cannot drain inference replicas", 400);
    return this.send(
      "POST",
      `/inference/deployments/${enc(deploymentId)}/replicas/${enc(replicaId)}/drain`,
      { reason },
      {
        signal,
        timeoutMs: TRACKING_READ_TIMEOUT_MS,
      },
    );
  }
}

export const apiClient = new EyvanApiClient();
