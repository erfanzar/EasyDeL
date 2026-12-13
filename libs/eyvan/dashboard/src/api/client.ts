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
import type * as T from "../types";

type MockModule = typeof import("./mockData");
type QueryMap = Record<string, string | number | boolean | undefined>;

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
  reclaim_policy?: T.ReclaimPolicy | null;
  created_by: string;
  created_at: string;
  updated_at: string;
  spec: {
    name: string;
    execution: { kind: "command"; command: string } | { kind: "callable"; artifact_uri: string };
    gang: { replicas: number; per_replica: RawResources; required_topology: Record<string, string> };
    metadata: Record<string, string>;
    accelerator_type?: string;
    priority_band: T.PriorityBand;
    cell_group_count?: number;
    worker_count?: number;
    checkpoint_grace_seconds?: number | null;
    reclaim_policy?: T.ReclaimPolicy | null;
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

export function parseAssistantStreamEvent(line: string): T.AssistantStreamEvent {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    throw new ApiError("The assistant sent an unreadable update");
  }
  if (!parsed || typeof parsed !== "object" || typeof (parsed as { type?: unknown }).type !== "string") {
    throw new ApiError("The assistant sent an unreadable update");
  }
  return parsed as T.AssistantStreamEvent;
}

const WORKLOAD_STATES: Record<string, T.WorkloadStatus> = {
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

export const workloadStatus = (value: string): T.WorkloadStatus => WORKLOAD_STATES[value] ?? "queued";

export const cellStatus = (state: string): "healthy" | "starting" | "maintenance" | "degraded" =>
  state === "ready"
    ? "healthy"
    : state === "registering"
      ? "starting"
      : state === "draining" || state === "deleting"
        ? "maintenance"
        : "degraded";

const strList = (v: unknown) => (Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : []);
const policySummary = (regions: string[], classes: string[], providers: string[], preemptionEnabled: boolean): string =>
  `${[
    regions.join(", ") || "all regions",
    classes.join(", ") || "all capacity classes",
    providers.join(", ") || "all providers",
  ].join("; ")}; preemption ${preemptionEnabled ? "enabled" : "disabled"}`;

function mapWorkload(raw: RawWorkload): T.WorkloadDetail {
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

function describeResources(r: RawResources, replicas: number): string {
  const summary = [r.tpu && `${r.tpu} TPU`, r.gpu && `${r.gpu} GPU`, r.cpu && `${r.cpu} CPU`]
    .filter(Boolean)
    .join(", ");
  const text = summary || "no reserved resources";
  return replicas > 1 ? `${replicas} x ${text}` : text;
}

const leaseAllocationState = (s: string): "ready" | "starting" | "draining" =>
  s === "active" ? "ready" : s === "revoking" || s === "released" || s === "expired" ? "draining" : "starting";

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

const resourceAmountByName = (r: RawResources, name: string): number =>
  name === "CPU"
    ? (r.cpu ?? 0)
    : name === "Memory GiB"
      ? (r.memory_gib ?? 0)
      : name === "TPU"
        ? (r.tpu ?? 0)
        : name === "GPU"
          ? (r.gpu ?? 0)
          : (r.custom?.[name] ?? 0);

const describeTopology = (t?: Record<string, string>) =>
  Object.entries(t ?? {})
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([k, v]) => `${k}=${v}`)
    .join(", ") || "Unspecified";

function mapPolicy(p: T.ApiPolicyRecord): T.SchedulingPolicy {
  return {
    id: `${p.org_id}/${p.project_id}`,
    name: `Placement policy (${p.project_id})`,
    scope: p.project_id,
    type: "placement",
    summary: policySummary(p.allowed_regions, p.allowed_capacity_classes, p.allowed_providers, p.preemption_enabled),
    preemptionEnabled: p.preemption_enabled,
    crossRegionTransferPolicy: normalizeCrossRegionTransferPolicy(p.cross_region_transfer_policy),
    crossRegionAllowedBuckets: strList(p.cross_region_allowed_buckets),
    crossRegionAllowMultiregion:
      typeof p.cross_region_allow_multiregion === "boolean" ? p.cross_region_allow_multiregion : true,
    updatedAt: p.updated_at,
    configuration: {
      allowedProviders: p.allowed_providers,
      allowedRegions: p.allowed_regions,
      allowedCapacityClasses: p.allowed_capacity_classes,
      deniedAcceleratorTypes: p.denied_accelerator_types,
      allowedSecretReferences: strList(p.allowed_secret_references),
      maxPriority: p.max_priority,
    },
  };
}

function mapLease(
  lease: RawLease,
  cellClasses: Map<string, T.CapacityLease["class"]>,
  withOrg: boolean,
): T.CapacityLease {
  const pr = lease.resources.per_replica;
  const s = lease.state;
  return {
    id: lease.id,
    workloadId: lease.workload_id,
    owner: withOrg && lease.org_id ? `${lease.org_id}/${lease.project_id}` : lease.project_id,
    cell: lease.cell_id,
    resource: pr.tpu ? "TPU" : pr.gpu ? "GPU" : "CPU",
    amount: `${lease.resources.replicas} x ${pr.tpu || pr.gpu || pr.cpu}`,
    state:
      s === "pending"
        ? "activating"
        : s === "released" || s === "expired"
          ? "expired"
          : s === "quarantined"
            ? "revoking"
            : (s as T.CapacityLease["state"]),
    expiresAt: lease.expires_at,
    spendPerHour: lease.hourly_cost,
    resourceTotals: Object.fromEntries(resourceRows(pr).map((r) => [r.name, r.total * lease.resources.replicas])),
    class: cellClasses.get(lease.cell_id),
  };
}

function mapBudget(b: RawBudget, forecast?: number): T.Budget {
  return {
    id: `${b.org_id}/${b.project_id}`,
    owner: b.project_id,
    scope: "project",
    spent: b.spent,
    limit: b.limit,
    ...(forecast !== undefined ? { forecast } : {}),
    period: b.period,
    enforcement: b.hard_limit ? "hard" : "soft",
    alertThresholds: Array.isArray(b.alert_thresholds) ? [...b.alert_thresholds] : undefined,
    acceleratorHourLimits:
      b.accelerator_hour_limits && Object.keys(b.accelerator_hour_limits).length
        ? { ...b.accelerator_hour_limits }
        : undefined,
  };
}

const EVENT_CATS: Record<string, T.AuditEvent["category"]> = {
  workload: "workload",
  cell: "capacity",
  lease: "capacity",
  policy: "policy",
  quota: "policy",
  budget: "budget",
};

function mapAuditEvent(event: RawEvent, fixedCategory?: T.AuditEvent["category"]): T.AuditEvent {
  return {
    id: event.id,
    sequence: event.sequence,
    timestamp: event.timestamp,
    action: event.action,
    actor: event.actor,
    target: event.entity_id,
    category: fixedCategory ?? EVENT_CATS[event.entity_type] ?? "system",
    severity: event.action.includes("failed") ? "critical" : "info",
    detail: `${event.previous_state ?? "new"} -> ${event.new_state ?? "recorded"}`,
  };
}

const LOG_LEVELS: Record<string, NonNullable<T.LogEntry["level"]>> = {
  TRACE: "DEBUG",
  DEBUG: "DEBUG",
  INFO: "INFO",
  WARN: "WARN",
  WARNING: "WARN",
  ERROR: "ERROR",
  CRITICAL: "ERROR",
  FATAL: "ERROR",
};
const ESC = String.fromCharCode(27);
const PARSE_LOG_LEVEL_RE = new RegExp(
  `^(?:(?:${ESC}\\[|\\[)[0-9;]*m)*(TRACE|DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)(?:(?:${ESC}\\[|\\[)[0-9;]*m)*[\\s:]+`,
  "i",
);

function parseLogLine(line: string): Pick<T.LogEntry, "timestamp" | "level" | "source" | "message"> {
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
  let level: T.LogEntry["level"];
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

function mapLogRecord(record: RawLogRecord, id: string): T.LogEntry {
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

export function computeOverview(
  workloads: T.WorkloadSummary[],
  cells: T.Cell[],
  budgets: T.Budget[],
  queueTrend: T.OverviewData["queueTrend"] = [],
): T.OverviewData {
  let queued = 0;
  let running = 0;
  let terminal = 0;
  let completed = 0;
  const breakdown = new Map<string, { used: number; total: number; pending: number }>();
  const bump = (name: string) => {
    let cur = breakdown.get(name);
    if (!cur) breakdown.set(name, (cur = { used: 0, total: 0, pending: 0 }));
    return cur;
  };
  for (const cell of cells) {
    for (const r of cell.resources) {
      const cur = bump(r.name);
      cur.used += r.used;
      cur.total += r.total;
    }
  }
  const now = Date.now();
  const qByPrio: Record<T.PriorityBand, { count: number; oldest: number }> = {
    production: { count: 0, oldest: now },
    interactive: { count: 0, oldest: now },
    batch: { count: 0, oldest: now },
  };
  for (const w of workloads) {
    if (w.status === "queued") {
      queued += 1;
      const b = qByPrio[w.priority];
      b.count += 1;
      b.oldest = Math.min(b.oldest, Date.parse(w.submittedAt));
    } else if (w.status === "running") running += 1;
    else if (w.status === "completed" || w.status === "failed" || w.status === "cancelled") {
      terminal += 1;
      if (w.status === "completed") completed += 1;
    }
    if (w.status === "queued" || w.status === "planning") {
      bump("CPU").pending += w.resources.cpu * w.resources.replicas;
      bump("Memory GiB").pending += w.resources.memoryGb * w.resources.replicas;
      bump(w.resources.acceleratorKind === "gpu" ? "GPU" : "TPU").pending +=
        (w.resources.acceleratorCount ?? 0) * w.resources.replicas;
    }
  }
  return {
    queued,
    running,
    fleetUtilization: cells.length ? Math.round(cells.reduce((s, c) => s + c.utilization, 0) / cells.length) : 0,
    monthlySpend: budgets.reduce((s, b) => s + b.spent, 0),
    monthlyBudget: budgets.reduce((s, b) => s + b.limit, 0),
    successRate: terminal ? (completed / terminal) * 100 : undefined,
    queueTrend,
    priorityQueue: (["production", "interactive", "batch"] as T.PriorityBand[]).map((priority) => {
      const { count, oldest } = qByPrio[priority];
      return { priority, count, oldestMinutes: count ? Math.max(0, Math.floor((now - oldest) / 60_000)) : 0 };
    }),
    fleetBreakdown: [...breakdown].map(([resource, values]) => ({ resource, ...values })),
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
const enc = encodeURIComponent;

function appendQuery(path: string, params: QueryMap): string {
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

  private async demo<T>(fn: (m: MockModule) => T | Promise<T>): Promise<T> {
    return fn(await this.mock());
  }

  private async demoOr<T>(notFound: string, fn: (m: MockModule) => T | null | undefined): Promise<T> {
    const val = fn(await this.mock());
    if (val === null || val === undefined) throw new ApiError(notFound, 404);
    return val;
  }

  private async demoRun(runId: string): Promise<T.RunDetail> {
    return this.demoOr("Run not found", (m) => m.getMockRun(runId));
  }

  private async demoRunOr<T>(
    runId: string,
    fn: (m: MockModule, run: T.RunDetail) => T | null | undefined,
    notFound = "Not found",
  ): Promise<T> {
    const [m, run] = await Promise.all([this.mock(), this.demoRun(runId)]);
    const val = fn(m, run);
    if (val === null || val === undefined) throw new ApiError(notFound, 404);
    return val;
  }

  private liveOnly(msg: string, status?: number): void {
    if (this.forceDemo) throw new ApiError(msg, status);
  }

  private cleanPath(path: string): string {
    return path.replace(/^\/api\/v1/, "");
  }

  private request<T>(path: string, init: RequestInit = {}, timeoutMs = CONTROL_PLANE_TIMEOUT_MS): Promise<T> {
    return this.requestBody(this.cleanPath(path), init, timeoutMs, async (r) => (await r.json()) as T);
  }

  private requestEmpty(path: string, init: RequestInit = {}, timeoutMs = CONTROL_PLANE_TIMEOUT_MS): Promise<void> {
    return this.requestBody(this.cleanPath(path), init, timeoutMs, async () => undefined);
  }

  private async liveList<K extends string, T>(path: string, key: K, signal?: AbortSignal): Promise<T[]> {
    if (this.forceDemo) return [];
    return (await this.request<Record<K, T[]>>(path, { signal }))[key];
  }

  private async optGet<T>(path: string, ignore: number[], signal?: AbortSignal): Promise<T | null> {
    try {
      return await this.request<T>(path, { signal });
    } catch (e) {
      if (e instanceof ApiError && ignore.includes(e.status ?? 0)) return null;
      throw e;
    }
  }

  private send<T>(
    method: "POST" | "PUT" | "PATCH" | "DELETE",
    path: string,
    body?: unknown,
    opts: SendOpts = {},
  ): Promise<T> {
    const headers = opts.idempotency
      ? {
          "Idempotency-Key":
            globalThis.crypto?.randomUUID?.() ??
            `${typeof opts.idempotency === "string" ? opts.idempotency : "dashboard"}-${Date.now()}`,
        }
      : undefined;
    return this.request<T>(
      path,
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

  private scopedGet<T>(
    path: string,
    params: QueryMap,
    scope: AuthScope,
    signal?: AbortSignal,
    timeoutMs?: number,
  ): Promise<T> {
    return this.request<T>(this.scope(appendQuery(path, params), this.scopeSnapshot(scope)), { signal }, timeoutMs);
  }

  private trackingRead<T>(path: string, params: QueryMap, scope: AuthScope, signal?: AbortSignal): Promise<T> {
    return this.scopedGet<T>(path, params, scope, signal, TRACKING_READ_TIMEOUT_MS);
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
    if (response.status === 401 && path.split("/")[1] !== "tracking") {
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

  private scopeSnapshot(scope: AuthScope = this.activeScope): AuthScope {
    return { orgId: scope.orgId, projectId: scope.projectId };
  }

  private scope(path: string, scope: AuthScope): string {
    return `${path}${path.includes("?") ? "&" : "?"}org_id=${enc(scope.orgId)}&project_id=${enc(scope.projectId)}`;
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

  planAttachment(input: T.AttachmentInput, signal?: AbortSignal): Promise<T.AttachmentPlan> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockAttachmentPlan(input)));
    return this.send("POST", "/api/v1/attachments/plan", input, { signal, timeoutMs: 130_000 });
  }

  startAttachment(input: T.AttachmentInput): Promise<T.AttachmentJob> {
    if (this.forceDemo) return this.demo((m) => m.createMockAttachment(input));
    return this.send("POST", "/api/v1/attachments", input);
  }

  getAttachment(id: string, signal?: AbortSignal): Promise<T.AttachmentJob> {
    if (this.forceDemo) {
      return this.demoOr("Attachment not found", (m) => {
        const job = m.mockAttachmentJobs.find((c) => c.id === id);
        return job ? m.cloneMock(job) : undefined;
      });
    }
    return this.request(`/api/v1/attachments/${enc(id)}`, { signal });
  }

  listAttachments(signal?: AbortSignal): Promise<T.AttachmentJob[]> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockAttachmentJobs));
    return this.liveList("/api/v1/attachments", "jobs", signal);
  }

  listDiscoveredTpus(signal?: AbortSignal): Promise<T.DiscoveredTpus> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockDiscoveredTpus));
    return this.request("/api/v1/attachments/discovered", { signal });
  }

  getStorageStatus(signal?: AbortSignal): Promise<T.StorageStatus | null> {
    if (this.forceDemo) return this.demo((m) => m.demoStorageStatus());
    return this.optGet("/api/v1/storage/status", [404, 405, 501], signal);
  }

  getFleetInitScript(fleet: string, signal?: AbortSignal): Promise<T.FleetInitScriptDocument> {
    this.liveOnly("Demo mode has no fleet init script", 400);
    return this.request(`/api/v1/fleets/${enc(fleet)}/init-script`, { signal });
  }

  setFleetInitScript(fleet: string, script: string, signal?: AbortSignal): Promise<T.FleetInitScriptDocument> {
    this.liveOnly("Demo mode has no fleet to change", 400);
    return this.send("PUT", `/api/v1/fleets/${enc(fleet)}/init-script`, { script }, { signal, idempotency: true });
  }

  listTeamUsers(signal?: AbortSignal): Promise<T.TeamUser[]> {
    return this.liveList("/api/v1/team/users", "users", signal);
  }

  getGovernanceSummary(signal?: AbortSignal): Promise<T.GovernanceSummary | null> {
    if (this.forceDemo) return Promise.resolve(null);
    return this.optGet("/api/v1/governance/summary", [403, 404, 405, 501], signal);
  }

  setTeamUserDisabled(subject: string, disabled: boolean): Promise<T.TeamUser> {
    const name = enc(subject);
    return this.send("POST", disabled ? `/api/v1/team/users/${name}/disable` : `/api/v1/team/users/${name}/enable`);
  }

  setTeamUserRules(subject: string, rules: Partial<T.TeamUserRules>): Promise<T.TeamUser> {
    return this.send("PUT", `/api/v1/team/users/${enc(subject)}/rules`, rules);
  }

  setTeamUserTier(
    subject: string,
    tier: T.TeamTier,
    orgId: string | null,
    projectId: string | null,
  ): Promise<T.TeamUser> {
    return this.send("PUT", `/api/v1/team/users/${enc(subject)}/tier`, { tier, org_id: orgId, project_id: projectId });
  }

  listTeamInvites(signal?: AbortSignal): Promise<T.TeamInvite[]> {
    return this.liveList("/api/v1/team/invites", "invites", signal);
  }

  createTeamInvite(input: T.TeamInviteInput): Promise<T.TeamInviteCreated> {
    return this.send("POST", "/api/v1/team/invites", {
      email: input.email,
      subject: input.subject,
      ...(input.role ? { role: input.role } : {}),
      ...(input.tier ? { tier: input.tier } : {}),
      ...(input.org_id ? { org_id: input.org_id } : {}),
      ...(input.project_id ? { project_id: input.project_id } : {}),
    });
  }

  revokeTeamInvite(inviteId: string): Promise<T.TeamInvite> {
    return this.send("DELETE", `/api/v1/team/invites/${enc(inviteId)}`);
  }

  listTeamTokens(signal?: AbortSignal): Promise<T.TeamToken[]> {
    return this.liveList("/api/v1/team/tokens", "tokens", signal);
  }

  createTeamToken(name: string, expiresInDays: number | null): Promise<T.TeamTokenCreated> {
    return this.send(
      "POST",
      "/api/v1/team/tokens",
      expiresInDays ? { name, expires_in_days: expiresInDays } : { name },
    );
  }

  revokeTeamToken(tokenId: string): Promise<T.TeamToken> {
    return this.send("DELETE", `/api/v1/team/tokens/${enc(tokenId)}`);
  }

  // ---- Assistant & Research ----

  async getAssistantStatus(signal?: AbortSignal): Promise<T.AssistantStatus> {
    return this.forceDemo ? { enabled: false, model: null } : this.request("/api/v1/assistant/status", { signal });
  }

  async listAssistantProviders(signal?: AbortSignal): Promise<T.AssistantProviderList> {
    return this.forceDemo
      ? { providers: [], can_manage: false }
      : this.request("/api/v1/assistant/providers", { signal });
  }

  createAssistantProvider(input: T.AssistantProviderInput): Promise<T.AssistantProvider> {
    return this.send("POST", "/api/v1/assistant/providers", input);
  }

  updateAssistantProvider(id: string, changes: T.AssistantProviderUpdate): Promise<T.AssistantProvider> {
    return this.send("PUT", `/api/v1/assistant/providers/${enc(id)}`, changes);
  }

  deleteAssistantProvider(id: string): Promise<{ deleted: string }> {
    return this.send("DELETE", `/api/v1/assistant/providers/${enc(id)}`);
  }

  listAssistantPresets(signal?: AbortSignal): Promise<T.AssistantPreset[]> {
    return this.liveList("/api/v1/assistant/presets", "presets", signal);
  }

  async discoverAssistantModels(
    body: T.AssistantModelDiscoveryInput,
    signal?: AbortSignal,
  ): Promise<T.AssistantModelDiscovery> {
    if (this.forceDemo) return { models: [], source: "suggested", detail: null };
    return this.send("POST", "/api/v1/assistant/models/discover", body, {
      signal,
      timeoutMs: PROVIDER_READ_TIMEOUT_MS,
    });
  }

  startOpenRouterSignIn(body: T.OpenRouterSignInInput): Promise<T.OpenRouterSignInStart> {
    return this.send("POST", "/api/v1/assistant/oauth/openrouter/start", body);
  }

  assistantChat(
    messages: T.AssistantMessage[],
    selection?: { provider_id: string; model: string } | null,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.AssistantTurn> {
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
    body: T.AssistantChatStreamInput,
    onEvent: (event: T.AssistantStreamEvent) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    this.liveOnly("Demo mode has no assistant", 400);
    const path = this.cleanPath("/api/v1/assistant/chat/stream");
    const payload: T.AssistantChatStreamInput = {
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

  listAssistantConversations(signal?: AbortSignal): Promise<T.AssistantConversationSummary[]> {
    return this.liveList("/api/v1/assistant/conversations", "conversations", signal);
  }

  getAssistantConversation(id: string, signal?: AbortSignal): Promise<T.AssistantConversation> {
    this.liveOnly("Conversation not found", 404);
    return this.request(`/api/v1/assistant/conversations/${enc(id)}`, { signal });
  }

  renameAssistantConversation(id: string, title: string): Promise<T.AssistantConversationSummary> {
    return this.send("PUT", `/api/v1/assistant/conversations/${enc(id)}`, { title });
  }

  deleteAssistantConversation(id: string): Promise<{ deleted: string }> {
    return this.send("DELETE", `/api/v1/assistant/conversations/${enc(id)}`);
  }

  getClaudeCodeStatus(signal?: AbortSignal): Promise<T.ClaudeCodeStatus> {
    if (this.forceDemo) return this.demo((m) => m.demoClaudeCodeStatus());
    return this.request("/api/v1/assistant/claude-code/status", { signal }, PROVIDER_READ_TIMEOUT_MS);
  }

  async startClaudeCodeLogin(): Promise<T.ClaudeCodeLoginStart> {
    if (this.forceDemo) return { started: false, url: null };
    return this.send("POST", "/api/v1/assistant/claude-code/login", undefined, { timeoutMs: PROVIDER_READ_TIMEOUT_MS });
  }

  submitAssistantDraft(draft: T.AssistantDraft): Promise<{ id: string }> {
    return this.send("POST", "/api/v1/workloads", draft, { idempotency: "assistant" });
  }

  listResearchPlans(state?: T.ResearchPlanState, signal?: AbortSignal): Promise<T.ResearchPlanSummary[]> {
    return this.liveList(appendQuery("/api/v1/research/plans", { state }), "plans", signal);
  }

  getResearchPlan(planId: string, signal?: AbortSignal): Promise<T.ResearchPlan> {
    this.liveOnly("Research plan not found", 404);
    return this.request(`/api/v1/research/plans/${enc(planId)}`, { signal });
  }

  approveResearchPlan(planId: string): Promise<T.ResearchPlan> {
    this.liveOnly("Demo mode has no research plan to approve", 400);
    return this.send("POST", `/api/v1/research/plans/${enc(planId)}/approve`);
  }

  stopResearchPlan(planId: string, reason = ""): Promise<T.ResearchPlan> {
    this.liveOnly("Demo mode has no research plan to stop", 400);
    return this.send("POST", `/api/v1/research/plans/${enc(planId)}/stop`, { reason });
  }

  listTeamRequests(signal?: AbortSignal): Promise<T.TeamRequest[]> {
    return this.liveList("/api/v1/team/requests", "requests", signal);
  }

  fileTeamRequest(
    kind: T.TeamRequest["kind"],
    summary: string,
    scope: AuthScope = this.activeScope,
  ): Promise<T.TeamRequest> {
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
  ): Promise<T.TeamRequest> {
    return this.send("POST", `/api/v1/team/requests/${enc(requestId)}/resolve`, { resolution, note });
  }

  // ---- Experiment Tracking ----

  async listRuns(
    options: { status?: T.RunStatus; limit?: number } = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.RunSummary[]> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      return this.demo((m) =>
        m
          .cloneMock(m.mockRuns)
          .filter((r) => !options.status || r.status === options.status)
          .slice(0, options.limit ?? 200)
          .map((r) => ({ ...r, org_id: s.orgId, project_id: s.projectId })),
      );
    }
    return (await this.trackingRead<{ runs: T.RunSummary[] }>("/tracking/runs", options, s, signal)).runs;
  }

  async getRun(runId: string, scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<T.RunDetail> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return { ...(await this.demoRun(runId)), org_id: s.orgId, project_id: s.projectId };
    return this.trackingRead(`/tracking/runs/${enc(runId)}`, {}, s, signal);
  }

  listRunRollouts(
    runId: string,
    o: T.RunRolloutsOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.RunRolloutsResponse> {
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockRunRollouts(r, o));
    return this.trackingRead(
      `/tracking/runs/${enc(runId)}/rollouts`,
      {
        kind: o.kind,
        actor: o.actor,
        limit: o.limit ?? 50,
        offset: o.offset ?? 0,
        include_replayed: o.includeReplayed ?? false,
      },
      scope,
      signal,
    );
  }

  getRunRollout(
    runId: string,
    rolloutId: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.RunRollout> {
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockRunRollout(r, rolloutId), "Rollout not found");
    return this.trackingRead(`/tracking/runs/${enc(runId)}/rollouts/${enc(rolloutId)}`, {}, scope, signal);
  }

  listRunCompletions(
    runId: string,
    o: T.RunCompletionsOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.RunCompletionsResponse> {
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockRunCompletions(r, o));
    return this.trackingRead(
      `/tracking/runs/${enc(runId)}/completions`,
      {
        step: o.step,
        limit: o.limit ?? 50,
        offset: o.offset ?? 0,
        sort: o.sort ?? "recent",
        include_replayed: o.includeReplayed ?? false,
      },
      scope,
      signal,
    );
  }

  getRunCompletion(
    runId: string,
    completionId: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.RunCompletion> {
    if (this.forceDemo) {
      return this.demoRunOr(runId, (m, r) => m.getMockRunCompletion(r, completionId), "Completion group not found");
    }
    return this.trackingRead(`/tracking/runs/${enc(runId)}/completions/${enc(completionId)}`, {}, scope, signal);
  }

  getCompletionStats(
    runId: string,
    o: T.CompletionStatsOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.CompletionStatsResponse> {
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockCompletionStats(r, o.points ?? 200));
    return this.trackingRead(
      `/tracking/runs/${enc(runId)}/completions/stats`,
      { points: o.points ?? 200 },
      scope,
      signal,
    );
  }

  getRunTable(
    runId: string,
    o: T.RunTableOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.RunTableResponse> {
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockRunTable(r, o), "Table not found");
    return this.trackingRead(`/tracking/runs/${enc(runId)}/tables`, { ...o }, scope, signal);
  }

  listRunMedia(
    runId: string,
    o: T.RunMediaOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.RunMediaResponse> {
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockRunMedia(r, o));
    return this.trackingRead(
      `/tracking/runs/${enc(runId)}/media`,
      { key: o.key, limit: o.limit ?? 100, offset: o.offset ?? 0 },
      scope,
      signal,
    );
  }

  fetchRunBlob(
    runId: string,
    digest: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<Blob> {
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockRunBlob(r, digest), "Blob not found");
    const path = this.scope(`/tracking/runs/${enc(runId)}/blobs/${enc(digest)}`, this.scopeSnapshot(scope));
    return this.requestBody(path, { signal, headers: { Accept: "*/*" } }, MEDIA_TRANSFER_TIMEOUT_MS, (r) => r.blob());
  }

  getRunHistograms(
    runId: string,
    o: T.RunHistogramsOptions,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.RunHistogramsResponse> {
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockRunHistograms(r, o));
    return this.scopedGet(
      `/tracking/runs/${enc(runId)}/histograms`,
      { key: o.key, x: o.x ?? "step", points: o.points ?? 200, bins: o.bins ?? 64, rank: o.rank },
      scope,
      signal,
    );
  }

  listRunEpisodes(
    runId: string,
    o: T.RunEpisodesOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.RunEpisodesResponse> {
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockRunEpisodes(r, o));
    return this.scopedGet(
      `/tracking/runs/${enc(runId)}/episodes`,
      {
        limit: o.limit ?? 100,
        offset: o.offset ?? 0,
        include_replayed: o.includeReplayed ?? false,
        kind: o.kind,
        actor: o.actor,
        env: o.env,
      },
      scope,
      signal,
    );
  }

  getEpisodeCurve(
    runId: string,
    o: T.EpisodeCurveOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.EpisodeCurveResponse> {
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockEpisodeCurve(r, o));
    return this.scopedGet(
      `/tracking/runs/${enc(runId)}/episodes/curve`,
      {
        metric: o.metric ?? "return",
        kind: o.kind ?? "train",
        x: o.x ?? "step",
        points: o.points ?? 200,
        env: o.env,
        actor: o.actor,
      },
      scope,
      signal,
    );
  }

  getEpisodeBreakdown(
    runId: string,
    o: T.EpisodeBreakdownOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.EpisodeBreakdownResponse> {
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockEpisodeBreakdown(r, o));
    return this.scopedGet(
      `/tracking/runs/${enc(runId)}/episodes/breakdown`,
      { kind: o.kind ?? "train", last: o.last ?? 200 },
      scope,
      signal,
    );
  }

  async getRunSeries(
    runId: string,
    o: T.RunSeriesOptions,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.RunSeriesResponse> {
    const x = o.x ?? "step";
    const points = o.points ?? 1000;
    if (o.keys.length > 32) throw new Error("Request at most 32 tracking keys at a time");
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockRunSeries(r, o.keys, x, points));
    const q = new URLSearchParams({ x, points: String(points) });
    for (const key of o.keys) q.append("key", key);
    if (o.rank !== undefined) q.set("rank", String(o.rank));
    if (o.includeReplayed !== undefined) q.set("include_replayed", String(o.includeReplayed));
    return this.request(this.scope(`/tracking/runs/${enc(runId)}/series?${q}`, this.scopeSnapshot(scope)), { signal });
  }

  // ---- Session, Events, Health, Overview ----

  async getSessionAuthority(
    preferred: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.SessionAuthority> {
    const s = this.scopeSnapshot(preferred);
    if (this.forceDemo) return this.demo((m) => m.demoSessionAuthority(s));
    interface RawSession {
      subject: string;
      display_name?: string | null;
      global_permissions: T.SessionPermission[];
      scopes: Array<{
        org_id: string;
        project_id: string;
        display_name: string;
        registered: boolean;
        enabled: boolean;
        accepts_new_work: boolean;
        roles: string[];
        permissions: T.SessionPermission[];
      }>;
    }
    const raw = await this.request<RawSession>(this.scope("/session", s), { method: "GET", signal });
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
      onRecord: (entry: T.LogEntry) => void;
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
        handlers.onRecord(mapLogRecord(record, `${id}-stream-${++delivered}`));
      },
      handlers.onConnectionChange,
    );
  }

  async getHealth(signal?: AbortSignal): Promise<T.ControlPlaneHealth> {
    return this.forceDemo ? { status: "demo", service: "eyvan" } : this.request("/health", { signal });
  }

  async getOverview(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<T.OverviewData> {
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
  ): Promise<T.OverviewData["queueTrend"]> {
    if (this.forceDemo) return [];
    const raw = await this.request<{ points: Array<{ started_at: string; submitted: number; admitted: number }> }>(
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
  ): Promise<T.WorkloadSummary[]> {
    const s = this.scopeSnapshot(scope);
    const workloads: T.WorkloadSummary[] = this.forceDemo
      ? await this.demo((m) => m.cloneMock(m.mockWorkloads))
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

  async getWorkload(id: string, scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<T.WorkloadDetail> {
    this.scopeSnapshot(scope);
    if (this.forceDemo) {
      return this.demoOr(`Workload ${id} was not found`, (m) => {
        const w = m.getMockWorkload(id);
        return w ? m.cloneMock(w) : undefined;
      });
    }
    const raw = await this.request<RawWorkload>(`/workloads/${enc(id)}`, { method: "GET", signal });
    const detail = mapWorkload(raw);
    const wScope = { orgId: raw.org_id, projectId: raw.project_id };
    const soft = <T>(p: Promise<T>, fallback: (err: unknown) => T) =>
      p.catch((err: unknown) => {
        if (signal?.aborted) throw err;
        return fallback(err);
      });
    interface RawProgress {
      workload_state: string;
      phase: string;
      scheduling_reason?: string | null;
      failure_reason?: string | null;
      request: { cells: number; workers_per_cell: number };
      capacity: { ready_workers: number };
    }
    const [events, logs, progress, leases] = await Promise.all([
      soft(
        this.request<RawEvent[]>(this.scope(`/events?entity_type=workload&entity_id=${enc(id)}`, wScope), {
          method: "GET",
          signal,
        }),
        () => [] as RawEvent[],
      ),
      soft(
        this.requestBody(
          `/workloads/${enc(id)}/logs`,
          { signal, headers: { Accept: "text/plain, */*" } },
          WORKER_FORWARDED_TIMEOUT_MS,
          (r) => r.text(),
        ),
        (e) => `logs unavailable: ${e instanceof Error ? e.message : "unknown error"}`,
      ),
      soft(this.request<RawProgress>(`/workloads/${enc(id)}/progress`, { method: "GET", signal }), () => undefined),
      soft(
        this.request<RawLease[]>(this.scope(`/leases?workload_id=${enc(id)}`, wScope), { method: "GET", signal }),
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
    detail.timeline = events.map((ev): T.TimelineEvent => {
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
      .map((line, i): T.LogEntry => ({ id: `${id}-log-${i}`, ...parseLogLine(line) }));
    if (progress) {
      const requested = progress.request.cells * progress.request.workers_per_cell;
      detail.progress =
        progress.phase === "terminal"
          ? progress.workload_state === "succeeded"
            ? 100
            : undefined
          : requested > 0
            ? Math.round((Math.min(progress.capacity.ready_workers, requested) / requested) * 100)
            : undefined;
      detail.queueReason ??= progress.failure_reason ?? progress.scheduling_reason ?? undefined;
      detail.phase = progress.phase;
    }
    return detail;
  }

  explainWorkload(
    id: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkloadExplanation> {
    this.scopeSnapshot(scope);
    return this.request(`/workloads/${enc(id)}/explain`, { signal });
  }

  async getWorkloadCost(
    id: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkloadSpend> {
    this.scopeSnapshot(scope);
    interface RawSpend {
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
    const raw = await this.request<RawSpend>(`/workloads/${enc(id)}/cost`, { signal });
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
  ): Promise<T.WorkloadProcessStatus> {
    this.scopeSnapshot(scope);
    return this.request(`/workloads/${enc(id)}/process-status`, { signal });
  }

  async submitWorkload(
    input: T.SubmitWorkloadInput,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkloadDetail> {
    if (this.forceDemo) return this.demo((m) => m.createMockWorkload(input));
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
  ): Promise<T.WorkloadDetail> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      return this.demoOr(`Workload ${id} was not found`, (m) => {
        const w = m.getMockWorkload(id);
        return w
          ? {
              ...m.cloneMock(w),
              status: action === "cancel" ? "preempting" : action === "checkpoint" ? "checkpointing" : "queued",
            }
          : undefined;
      });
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

  private capGet<T>(
    label: string,
    path: string,
    scope: AuthScope,
    signal?: AbortSignal,
    timeoutMs?: number,
  ): Promise<T> {
    this.liveOnly(`${label} is unavailable in demo mode; no live readings are requested.`);
    this.scopeSnapshot(scope);
    return this.request(path, { signal }, timeoutMs);
  }

  getLaunchLatency(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<T.LaunchLatencyReport> {
    return this.capGet("Launch latency", "/capacity/launch-latency", scope, signal);
  }

  getWarmth(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<T.WarmthReport> {
    return this.capGet("Warm capacity", "/capacity/warmth", scope, signal);
  }

  getBilling(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<T.BillingReport> {
    return this.capGet("Fleet billing", "/capacity/billing", scope, signal);
  }

  getTpuQuota(
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
    options: { project?: string; refresh?: boolean } = {},
  ): Promise<T.TpuQuotaSnapshot> {
    const suffix = appendQuery("", { project: options.project, refresh: options.refresh ? "true" : undefined });
    return this.capGet("Provider quota", `/capacity/quota${suffix}`, scope, signal, PROVIDER_READ_TIMEOUT_MS);
  }

  async listCells(
    knownLeases?: T.CapacityLease[],
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.Cell[]> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockCells));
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
          capacityClass: cell.capacity_class as T.Cell["capacityClass"],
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

  private async fetchLeases(path: string, withCells: boolean, withOrg: boolean, signal?: AbortSignal) {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockLeases));
    const [raw, cells] = await Promise.all([
      this.request<RawLease[]>(path, { method: "GET", signal }),
      withCells ? this.request<RawCell[]>("/cells", { method: "GET", signal }) : Promise.resolve([] as RawCell[]),
    ]);
    const cellClasses = new Map(cells.map((c) => [c.id, c.capacity_class as T.CapacityLease["class"]]));
    return raw.map((l) => mapLease(l, cellClasses, withOrg));
  }

  listFleetLeases(signal?: AbortSignal): Promise<T.CapacityLease[]> {
    return this.fetchLeases("/leases", true, true, signal);
  }

  listLeases(
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
    includeFleetMetadata = true,
  ): Promise<T.CapacityLease[]> {
    return this.fetchLeases(this.scope("/leases", this.scopeSnapshot(scope)), includeFleetMetadata, false, signal);
  }

  async listCapacityEvents(limit = 200, signal?: AbortSignal): Promise<T.AuditEvent[]> {
    if (this.forceDemo)
      return this.demo((m) => m.cloneMock(m.mockAuditEvents).filter((e) => e.category === "capacity"));
    const raw = await this.request<RawEvent[]>(`/fleet/events?entity_type=cell&limit=${limit}`, { signal });
    return raw.map((e) => mapAuditEvent(e, "capacity")).sort((a, b) => (b.sequence ?? 0) - (a.sequence ?? 0));
  }

  async listBudgets(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<T.Budget[]> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockBudgets));
    const s = this.scopeSnapshot(scope);
    const budget = await this.optGet<RawBudget>(`/budgets/${enc(s.orgId)}/${enc(s.projectId)}`, [404], signal);
    if (!budget) return [];
    let forecast: number | undefined;
    try {
      forecast =
        (
          await this.request<{ forecast: number | null }>(
            `/budgets/${enc(budget.org_id)}/${enc(budget.project_id)}/status`,
            {
              method: "GET",
              signal,
            },
          )
        ).forecast ?? undefined;
    } catch (e) {
      if (signal?.aborted || (e instanceof ApiError && e.status === 403)) throw e;
    }
    return [mapBudget(budget, forecast)];
  }

  async listPolicies(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<T.SchedulingPolicy[]> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockPolicies));
    const s = this.scopeSnapshot(scope);
    const raw = await this.optGet<T.ApiPolicyRecord>(`/policies/${enc(s.orgId)}/${enc(s.projectId)}`, [404], signal);
    return raw ? [mapPolicy(raw)] : [];
  }

  async listAuditEvents(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<T.AuditEvent[]> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockAuditEvents));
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

  async listAvailableShapes(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<T.AvailableShape[]> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockAvailableShapes));
    interface RawPool {
      fleet: string;
      pool: string;
      accelerator_type: string;
      capacity_class: string;
      region: string;
      zone?: string | null;
      enabled: boolean;
    }
    const { pools } = await this.scopedGet<{ pools: RawPool[] }>("/capacity", {}, scope, signal);
    return pools
      .filter((p) => p.enabled)
      .map((p) => ({
        fleet: p.fleet,
        pool: p.pool,
        shape: p.accelerator_type,
        capacityClass: p.capacity_class as T.AvailableShape["capacityClass"],
        region: p.region,
        zone: p.zone ?? undefined,
      }));
  }

  async drainCell(cellId: string, signal?: AbortSignal): Promise<{ id: string; state: string }> {
    this.liveOnly("Demo mode has no fleet to drain", 400);
    const raw = await this.send<RawCell>("POST", `/cells/${enc(cellId)}/drain`, undefined, {
      signal,
      idempotency: true,
    });
    return { id: raw.id, state: raw.state };
  }

  async listCapacityPools(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<T.CapacityPoolSummary[]> {
    if (this.forceDemo) return [];
    const raw = await this.scopedGet<Record<string, unknown>[]>("/capacity-pools", {}, scope, signal);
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

  async getProjectUsage(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<T.ProjectUsage> {
    if (this.forceDemo) return { orgId: scope.orgId, projectId: scope.projectId, subjects: [] };
    const raw = await this.scopedGet<Record<string, unknown>>("/usage", {}, scope, signal);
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
    this.liveOnly("Demo mode has no fleet to stop", 400);
    const pools = await this.send<unknown[]>("DELETE", `/fleets/${enc(fleetName)}`, undefined, {
      signal,
      idempotency: true,
    });
    return Array.isArray(pools) ? pools.length : 0;
  }

  async updatePolicy(
    policy: T.SchedulingPolicy,
    update: boolean | T.PolicyUpdatePatch,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.SchedulingPolicy> {
    const patch: T.PolicyUpdatePatch = typeof update === "boolean" ? { preemptionEnabled: update } : update;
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
      return this.demo((m) => ({
        ...m.cloneMock(policy),
        preemptionEnabled: nextPreemption,
        crossRegionTransferPolicy: nextXRegion,
        crossRegionAllowedBuckets: nextBuckets,
        crossRegionAllowMultiregion: nextMulti,
        updatedAt: new Date().toISOString(),
        ...(nextConfig
          ? {
              configuration: nextConfig,
              summary: policySummary(
                nextConfig.allowedRegions,
                nextConfig.allowedCapacityClasses,
                nextConfig.allowedProviders,
                nextPreemption,
              ),
            }
          : {}),
      }));
    }
    const s = this.scopeSnapshot(scope);
    if (!nextConfig) throw new ApiError(`Policy ${policy.id} is missing its editable configuration`);
    const raw = await this.send<T.ApiPolicyRecord>(
      "PUT",
      `/policies/${enc(s.orgId)}/${enc(s.projectId)}`,
      {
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
      } satisfies T.PolicyPutRequest,
      { signal, idempotency: true },
    );
    if (raw.org_id !== s.orgId || raw.project_id !== s.projectId) {
      throw new ApiError("Policy mutation returned a resource outside the immutable requested scope", 409);
    }
    return mapPolicy(raw);
  }

  putPolicy(
    policy: T.SchedulingPolicy,
    patch: T.PolicyUpdatePatch,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.SchedulingPolicy> {
    return this.updatePolicy(policy, patch, scope, signal);
  }

  async putBudget(input: T.BudgetPutInput, signal?: AbortSignal): Promise<T.Budget> {
    if (this.forceDemo) return this.demo((m) => m.putMockBudget(input));
    return mapBudget(
      await this.send<RawBudget>(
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
      ),
    );
  }

  async deleteCell(
    cellId: string,
    signal?: AbortSignal,
    options: { force?: boolean } = {},
  ): Promise<{ id: string; state: string }> {
    this.liveOnly("Demo mode has no fleet cell to delete", 400);
    const suffix = options.force ? "?force=true" : "";
    const raw = await this.send<RawCell>("DELETE", `/cells/${enc(cellId)}${suffix}`, undefined, {
      signal,
      idempotency: true,
    });
    return { id: raw.id, state: raw.state };
  }

  // ---- Webhooks, Storage Region, Artifacts, Projects, Grants ----

  listWebhooks(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<T.WebhookSubscription[]> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockWebhooks));
    return this.scopedGet("/webhooks", {}, scope, signal);
  }

  createWebhook(
    input: T.WebhookCreateInput,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WebhookSubscription> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return this.demo((m) => m.createMockWebhook(input, s.orgId, s.projectId));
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

  deleteWebhook(webhookId: string, signal?: AbortSignal): Promise<T.WebhookSubscription> {
    if (this.forceDemo) {
      return this.demoOr("Webhook not found", (m) => {
        const idx = m.mockWebhooks.findIndex((i) => i.id === webhookId);
        return idx === -1 ? undefined : m.cloneMock(m.mockWebhooks.splice(idx, 1)[0]);
      });
    }
    return this.send("DELETE", `/webhooks/${enc(webhookId)}`, undefined, { signal });
  }

  checkStorageRegion(input: T.StorageRegionCheckInput, signal?: AbortSignal): Promise<T.StorageRegionCheckResult> {
    if (this.forceDemo) return this.demo((m) => m.checkMockStorageRegion(input));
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

  listManagedArtifacts(scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<T.ManagedArtifact[]> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockManagedArtifacts));
    return this.scopedGet("/artifacts", {}, scope, signal);
  }

  listProjects(orgId: string, signal?: AbortSignal): Promise<T.ProjectRecord[]> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockProjects));
    return this.request(`/organizations/${enc(orgId)}/projects`, { signal });
  }

  registerProject(input: T.ProjectRegisterInput, signal?: AbortSignal): Promise<T.ProjectRecord> {
    if (this.forceDemo) return this.demo((m) => m.registerMockProject(input));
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

  listRoleGrants(
    options: { subject?: string; orgId?: string } = {},
    signal?: AbortSignal,
  ): Promise<T.DurableRoleGrant[]> {
    if (this.forceDemo) {
      return this.demo((m) =>
        m
          .cloneMock(m.mockRoleGrants)
          .filter(
            (i) =>
              (!options.subject || i.subject === options.subject) &&
              (!options.orgId || i.grant.org_id === options.orgId),
          ),
      );
    }
    const suffix = appendQuery("", { subject: options.subject, org_id: options.orgId });
    return this.request(`/grants${suffix}`, { signal });
  }

  issueRoleGrant(input: T.RoleGrantIssueInput, signal?: AbortSignal): Promise<T.DurableRoleGrant> {
    if (this.forceDemo) return this.demo((m) => m.issueMockRoleGrant(input));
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

  async revokeRoleGrant(input: T.RoleGrantRevokeInput, signal?: AbortSignal): Promise<void> {
    if (this.forceDemo) {
      await this.demo((m) => {
        const idx = m.mockRoleGrants.findIndex(
          (i) =>
            i.subject === input.subject &&
            i.grant.role === input.role &&
            (i.grant.org_id ?? "") === (input.orgId ?? "") &&
            (i.grant.project_id ?? "") === (input.projectId ?? ""),
        );
        if (idx >= 0) m.mockRoleGrants.splice(idx, 1);
      });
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

  compareRuns(
    input: T.RunCompareInput,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.RunCompareResponse> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return this.demo((m) => m.getMockCompareRuns(input, s.orgId, s.projectId));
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

  updateRunSharing(
    runId: string,
    patch: T.RunSharingPatch,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.RunCollaborationOverlay> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return this.demo((m) => m.updateMockRunSharing(runId, patch, s.orgId, s.projectId));
    return this.send("PATCH", this.scope(`/api/v1/collaboration/runs/${enc(runId)}`, s), patch, { signal });
  }

  async listExperiments(
    options: { kind?: T.ExperimentKind; subject?: string; visibility?: string } = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.ExperimentRecord[]> {
    if (this.forceDemo) {
      return this.demo((m) =>
        m
          .cloneMock(m.mockExperiments)
          .filter(
            (e) =>
              (!options.kind || e.kind === options.kind) &&
              (!options.subject || e.subject === options.subject) &&
              (!options.visibility || e.visibility === options.visibility),
          ),
      );
    }
    return (
      await this.scopedGet<{ experiments: T.ExperimentRecord[] }>(
        "/api/v1/collaboration/experiments",
        options,
        scope,
        signal,
      )
    ).experiments;
  }

  createExperiment(
    input: T.ExperimentCreateInput,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.ExperimentRecord> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return this.demo((m) => m.createMockExperiment(input, s.orgId, s.projectId));
    return this.scopedSend(
      "POST",
      "/api/v1/collaboration/experiments",
      input as unknown as Record<string, unknown>,
      s,
      {
        signal,
      },
    );
  }

  updateExperiment(
    expId: string,
    patch: T.ExperimentUpdatePatch,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.ExperimentRecord> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return this.demoOr("Experiment not found", (m) => m.updateMockExperiment(expId, patch));
    return this.send("PATCH", this.scope(`/api/v1/collaboration/experiments/${enc(expId)}`, s), patch, { signal });
  }

  async deleteExperiment(expId: string, scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<void> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      await this.demoOr("Experiment not found", (m) => (m.deleteMockExperiment(expId) ? true : undefined));
      return;
    }
    await this.requestEmpty(this.scope(`/api/v1/collaboration/experiments/${enc(expId)}`, s), {
      method: "DELETE",
      signal,
    });
  }

  getExperimentLeaderboard(
    expId: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.ExperimentLeaderboardResponse> {
    if (this.forceDemo) return this.demoOr("Experiment not found", (m) => m.getMockExperimentLeaderboard(expId));
    return this.scopedGet(
      `/api/v1/collaboration/experiments/${enc(expId)}/leaderboard`,
      {},
      scope,
      signal,
      TRACKING_FANOUT_TIMEOUT_MS,
    );
  }

  getCollaborationFeed(
    limit = 30,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.CollaborationFeedResponse> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return this.demo((m) => m.getMockCollaborationFeed(limit, s.orgId, s.projectId));
    return this.scopedGet("/api/v1/collaboration/feed", { limit }, s, signal);
  }

  async listNotes(
    targetType: "run" | "experiment",
    targetId: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.CollaborationNote[]> {
    if (this.forceDemo) {
      return this.demo((m) =>
        m.cloneMock(m.mockNotes).filter((n) => n.target_type === targetType && n.target_id === targetId),
      );
    }
    return (
      await this.scopedGet<{ notes: T.CollaborationNote[] }>(
        "/api/v1/collaboration/notes",
        { target_type: targetType, target_id: targetId },
        scope,
        signal,
      )
    ).notes;
  }

  createNote(
    input: T.CollaborationNoteInput,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.CollaborationNote> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return this.demo((m) => m.createMockNote(input, s.orgId, s.projectId));
    return this.scopedSend("POST", "/api/v1/collaboration/notes", input as unknown as Record<string, unknown>, s, {
      signal,
    });
  }

  async deleteNote(noteId: string, scope: AuthScope = this.activeScope, signal?: AbortSignal): Promise<void> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) {
      await this.demoOr("Note not found", (m) => (m.deleteMockNote(noteId) ? true : undefined));
      return;
    }
    await this.requestEmpty(this.scope(`/api/v1/collaboration/notes/${enc(noteId)}`, s), { method: "DELETE", signal });
  }

  // ---- EasyDeL Workflows, Evaluations & Inference Deployments ----

  getEasyDeLCatalog(signal?: AbortSignal): Promise<T.EasyDeLCatalogResponse> {
    if (this.forceDemo) return this.demo((m) => m.demoEasyDeLCatalog());
    return this.request("/easydel/catalog", { signal }, TRACKING_READ_TIMEOUT_MS);
  }

  getEasyDeLTrainerSchema(trainerId: string, signal?: AbortSignal): Promise<T.EasyDeLTrainerSchemaResponse> {
    if (this.forceDemo) return this.demo((m) => m.demoEasyDeLTrainerSchema(trainerId));
    return this.request(`/easydel/trainers/${enc(trainerId)}`, { signal }, TRACKING_READ_TIMEOUT_MS);
  }

  validateEasyDeLWorkflow(
    input: T.EasyDeLValidateRequest,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.EasyDeLValidateResponse> {
    if (this.forceDemo) return this.demo((m) => m.demoValidateEasyDeL(input));
    return this.scopedSend("POST", "/easydel/validate", input as Record<string, unknown>, scope, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
    });
  }

  renderEasyDeLWorkflow(
    input: T.EasyDeLRenderRequest,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.EasyDeLRenderResponse> {
    if (this.forceDemo) return this.demo((m) => m.demoRenderEasyDeL(input));
    return this.scopedSend("POST", "/easydel/render", input as Record<string, unknown>, scope, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
    });
  }

  async listWorkflows(
    options: T.WorkflowListOptions = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkflowListResponse> {
    if (this.forceDemo) return { items: [], total: 0, next_cursor: null };
    return this.scopedGet("/workflows", { ...options }, scope, signal);
  }

  createWorkflow(
    input: T.WorkflowCreateRequest,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkflowCreateResponse> {
    const s = this.scopeSnapshot(scope);
    if (this.forceDemo) return this.demo((m) => m.demoCreateWorkflow(input, s));
    return this.scopedSend("POST", "/workflows", input as unknown as Record<string, unknown>, s, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
      idempotency: "workflow-create",
    });
  }

  getWorkflow(
    workflowId: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkflowDetailResponse> {
    this.liveOnly(`Workflow ${workflowId} was not found`, 404);
    return this.trackingRead(`/workflows/${enc(workflowId)}`, {}, scope, signal);
  }

  updateWorkflow(
    workflowId: string,
    patch: T.WorkflowPatchRequest,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkflowPatchResponse> {
    this.liveOnly(`Workflow ${workflowId} was not found`, 404);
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
  ): Promise<T.WorkflowDeleteResponse> {
    if (this.forceDemo) return { workflow_id: workflowId, archived: !hard, deleted: hard };
    const target = hard ? `/workflows/${enc(workflowId)}?hard=true` : `/workflows/${enc(workflowId)}`;
    return this.request(this.scope(target, this.scopeSnapshot(scope)), { method: "DELETE", signal });
  }

  async listWorkflowRevisions(
    workflowId: string,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkflowRevisionsResponse> {
    if (this.forceDemo) return { workflow_id: workflowId, revisions: [] };
    return this.scopedGet(`/workflows/${enc(workflowId)}/revisions`, {}, scope, signal);
  }

  getWorkflowRevision(
    workflowId: string,
    version: number,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkflowRevisionResponse> {
    this.liveOnly(`Revision v${version} was not found`, 404);
    return this.scopedGet(`/workflows/${enc(workflowId)}/revisions/${enc(String(version))}`, {}, scope, signal);
  }

  diffWorkflow(
    workflowId: string,
    options: { from_version?: number; to_version?: number; against?: "fork_parent" } = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkflowDiffResponse> {
    if (this.forceDemo) return this.demo((m) => m.demoDiffWorkflow(options));
    return this.scopedGet(`/workflows/${enc(workflowId)}/diff`, options, scope, signal);
  }

  forkWorkflow(
    workflowId: string,
    input: T.WorkflowForkRequest = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkflowForkResponse> {
    this.liveOnly(`Workflow ${workflowId} was not found`, 404);
    return this.scopedSend("POST", `/workflows/${enc(workflowId)}/fork`, input as Record<string, unknown>, scope, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
      idempotency: "workflow-fork",
    });
  }

  launchWorkflow(
    workflowId: string,
    input: T.WorkflowLaunchRequest = {},
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkflowLaunchResponse> {
    this.liveOnly("Demo mode cannot launch saved workflows", 400);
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
  ): Promise<T.WorkflowLaunchesResponse> {
    if (this.forceDemo) return { workflow_id: workflowId, launches: [] };
    return this.trackingRead(`/workflows/${enc(workflowId)}/launches`, { limit }, scope, signal);
  }

  kickoffEvaluation(
    input: T.EvalKickoffRequest,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.EvalKickoffResponse> {
    this.liveOnly("Demo mode cannot launch evaluation kickoffs", 400);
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
  ): Promise<T.EvaluationListResponse> {
    if (this.forceDemo) return { items: [], total: 0 };
    return this.trackingRead("/evaluations", options, scope, signal);
  }

  async listInferenceDeployments(
    scope: AuthScope | null = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.InferenceDeploymentListItem[]> {
    if (this.forceDemo) return [];
    const path =
      scope === null ? "/inference/deployments" : this.scope("/inference/deployments", this.scopeSnapshot(scope));
    return this.request(path, { signal }, TRACKING_READ_TIMEOUT_MS);
  }

  getInferenceDeployment(
    deploymentId: string,
    decisionsLimit = 50,
    signal?: AbortSignal,
  ): Promise<T.InferenceDeploymentDetailResponse> {
    this.liveOnly(`Inference deployment ${deploymentId} was not found`, 404);
    return this.request(
      `/inference/deployments/${enc(deploymentId)}?decisions_limit=${enc(String(decisionsLimit))}`,
      { signal },
      TRACKING_READ_TIMEOUT_MS,
    );
  }

  createInferenceDeployment(
    input: T.InferenceDeploymentCreateRequest,
    scope: AuthScope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.InferenceDeploymentCreateResponse> {
    this.liveOnly("Demo mode cannot create inference deployments", 400);
    return this.scopedSend("POST", "/inference/deployments", input as unknown as Record<string, unknown>, scope, {
      signal,
      timeoutMs: TRACKING_READ_TIMEOUT_MS,
      idempotency: "inference-create",
    });
  }

  private inf<T>(
    method: "POST" | "PATCH" | "DELETE",
    path: string,
    demoVerb: string,
    body?: unknown,
    signal?: AbortSignal,
  ): Promise<T> {
    this.liveOnly(`Demo mode cannot ${demoVerb}`, 400);
    return this.send(method, path, body, { signal, timeoutMs: TRACKING_READ_TIMEOUT_MS });
  }

  updateInferenceDeployment(
    deploymentId: string,
    patch: T.InferenceDeploymentUpdateRequest,
    signal?: AbortSignal,
  ): Promise<T.InferenceDeploymentRecord> {
    return this.inf(
      "PATCH",
      `/inference/deployments/${enc(deploymentId)}`,
      "update inference deployments",
      patch,
      signal,
    );
  }

  scaleInferenceDeployment(
    deploymentId: string,
    input: T.InferenceDeploymentScaleRequest,
    signal?: AbortSignal,
  ): Promise<T.InferenceDeploymentRecord> {
    return this.inf(
      "POST",
      `/inference/deployments/${enc(deploymentId)}/scale`,
      "scale inference deployments",
      input,
      signal,
    );
  }

  pauseInferenceDeployment(deploymentId: string, signal?: AbortSignal): Promise<T.InferenceDeploymentRecord> {
    return this.inf(
      "POST",
      `/inference/deployments/${enc(deploymentId)}/pause`,
      "pause inference deployments",
      undefined,
      signal,
    );
  }

  resumeInferenceDeployment(deploymentId: string, signal?: AbortSignal): Promise<T.InferenceDeploymentRecord> {
    return this.inf(
      "POST",
      `/inference/deployments/${enc(deploymentId)}/resume`,
      "resume inference deployments",
      undefined,
      signal,
    );
  }

  async deleteInferenceDeployment(deploymentId: string, signal?: AbortSignal): Promise<void> {
    await this.inf(
      "DELETE",
      `/inference/deployments/${enc(deploymentId)}`,
      "delete inference deployments",
      undefined,
      signal,
    );
  }

  revealInferenceApiKey(deploymentId: string, signal?: AbortSignal): Promise<T.InferenceApiKeyResponse> {
    return this.inf(
      "POST",
      `/inference/deployments/${enc(deploymentId)}/api-key/reveal`,
      "reveal inference API keys",
      undefined,
      signal,
    );
  }

  rotateInferenceApiKey(
    deploymentId: string,
    apiKey?: string,
    signal?: AbortSignal,
  ): Promise<T.InferenceApiKeyResponse> {
    return this.inf(
      "POST",
      `/inference/deployments/${enc(deploymentId)}/api-key/rotate`,
      "rotate inference API keys",
      apiKey ? { api_key: apiKey } : {},
      signal,
    );
  }

  drainInferenceReplica(
    deploymentId: string,
    replicaId: string,
    reason = "operator requested graceful drain",
    signal?: AbortSignal,
  ): Promise<T.InferenceReplicaRecord> {
    return this.inf(
      "POST",
      `/inference/deployments/${enc(deploymentId)}/replicas/${enc(replicaId)}/drain`,
      "drain inference replicas",
      { reason },
      signal,
    );
  }
}

export const apiClient = new EyvanApiClient();
