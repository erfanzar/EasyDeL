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
type RawResources = { cpu: number; memory_gib: number; gpu: number; tpu: number; custom: Record<string, number> };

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
  allocated?: RawResources | null;
  active_workloads?: number | null;
  active_projects?: string[] | null;
  accelerator_type?: string;
  observed_tpu_vms?: number | null;
  capacity_class?: string;
  unavailable_reason?: string | null;
  unavailable_detail?: string | null;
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
  resources: { replicas: number; per_replica: RawResources };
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
  payload?: Record<string, unknown>;
}
interface RawLogRecord {
  message: string;
  stream?: string;
  timestamp?: string | null;
  rank?: number;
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
    const msgs = detail.map((item) => {
      if (item && typeof item === "object" && "msg" in item) {
        const msg = String((item as { msg: unknown }).msg).replace(/^Value error, /, "");
        const loc = (item as { loc?: unknown }).loc;
        const field = Array.isArray(loc) ? loc.filter((p) => p !== "body").join(".") : "";
        return field ? `${field}: ${msg}` : msg;
      }
      return typeof item === "string" ? item : JSON.stringify(item);
    });
    return msgs.length ? `: ${msgs.join("; ")}` : "";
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
const policySummary = (r: string[], c: string[], p: string[], pre: boolean) =>
  `${[r.join(", ") || "all regions", c.join(", ") || "all capacity classes", p.join(", ") || "all providers"].join("; ")}; preemption ${pre ? "enabled" : "disabled"}`;

function mapWorkload(raw: RawWorkload): T.WorkloadDetail {
  const { spec } = raw;
  const res = spec.gang.per_replica;
  const acceleratorKind = res.tpu ? "tpu" : res.gpu ? "gpu" : undefined;
  return {
    id: raw.id,
    name: spec.name,
    org: raw.org_id,
    project: raw.project_id,
    user: raw.created_by,
    status: workloadStatus(raw.state),
    priority: spec.priority_band,
    resources: {
      cpu: res.cpu,
      memoryGb: res.memory_gib,
      accelerator: acceleratorKind ? (spec.accelerator_type ?? acceleratorKind.toUpperCase()) : undefined,
      acceleratorKind,
      acceleratorCount: res.tpu || res.gpu || undefined,
      replicas: spec.gang.replicas,
      slices:
        (typeof spec.cell_group_count === "number" ? spec.cell_group_count : 1) *
        (typeof spec.worker_count === "number" ? spec.worker_count : 1),
      topology: Object.values(spec.gang.required_topology).join(", ") || undefined,
    },
    submittedAt: raw.created_at,
    startedAt: raw.state === "running" ? raw.updated_at : undefined,
    queueReason: raw.scheduling_reason,
    command: spec.execution.kind === "command" ? spec.execution.command : spec.execution.artifact_uri,
    attempt: raw.attempt,
    preemptionCount: raw.preemption_count,
    capacityLossCount: raw.capacity_loss_count,
    failureReason: raw.failure_reason ?? undefined,
    checkpointUri: raw.checkpoint_uri,
    serviceEndpoint: raw.service_endpoint ?? undefined,
    leaseId: raw.lease_id,
    reclaimDeadlineAt: raw.reclaim_deadline_at ?? undefined,
    reclaimRequestedBy: raw.reclaim_requested_by ?? undefined,
    reclaimPolicy: raw.reclaim_policy ?? spec.reclaim_policy ?? undefined,
    checkpointGraceSeconds:
      typeof spec.checkpoint_grace_seconds === "number" ? spec.checkpoint_grace_seconds : undefined,
    allocation: [],
    timeline: [],
    logs: [],
    labels: spec.metadata,
  };
}

const describeResources = (r: RawResources, replicas: number) => {
  const text =
    [r.tpu && `${r.tpu} TPU`, r.gpu && `${r.gpu} GPU`, r.cpu && `${r.cpu} CPU`].filter(Boolean).join(", ") ||
    "no reserved resources";
  return replicas > 1 ? `${replicas} x ${text}` : text;
};
const leaseAllocationState = (s: string): "ready" | "starting" | "draining" =>
  s === "active" ? "ready" : s === "revoking" || s === "released" || s === "expired" ? "draining" : "starting";

const RES_FIELDS: Array<[string, keyof Omit<RawResources, "custom">]> = [
  ["CPU", "cpu"],
  ["Memory GiB", "memory_gib"],
  ["TPU", "tpu"],
  ["GPU", "gpu"],
];
const resourceRows = (r: RawResources) =>
  [...RES_FIELDS.map(([n, k]): [string, number] => [n, r[k]]), ...Object.entries(r.custom ?? {})]
    .filter(([, total]) => total > 0)
    .map(([name, total]) => ({ name, total }));
const resourceAmountByName = (r: RawResources, name: string): number => {
  const f = RES_FIELDS.find(([n]) => n === name);
  return f ? (r[f[1]] ?? 0) : (r.custom?.[name] ?? 0);
};
const describeTopology = (t?: Record<string, string>) =>
  Object.entries(t ?? {})
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([k, v]) => `${k}=${v}`)
    .join(", ") || "Unspecified";

const mapPolicy = (p: T.ApiPolicyRecord): T.SchedulingPolicy => ({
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
});

const LEASE_STATE: Record<string, T.CapacityLease["state"]> = {
  pending: "activating",
  released: "expired",
  expired: "expired",
  quarantined: "revoking",
};
const mapLease = (
  l: RawLease,
  cellClasses: Map<string, T.CapacityLease["class"]>,
  withOrg: boolean,
): T.CapacityLease => {
  const pr = l.resources.per_replica;
  return {
    id: l.id,
    workloadId: l.workload_id,
    owner: withOrg && l.org_id ? `${l.org_id}/${l.project_id}` : l.project_id,
    cell: l.cell_id,
    resource: pr.tpu ? "TPU" : pr.gpu ? "GPU" : "CPU",
    amount: `${l.resources.replicas} x ${pr.tpu || pr.gpu || pr.cpu}`,
    state: LEASE_STATE[l.state] ?? (l.state as T.CapacityLease["state"]),
    expiresAt: l.expires_at,
    spendPerHour: l.hourly_cost,
    resourceTotals: Object.fromEntries(resourceRows(pr).map((r) => [r.name, r.total * l.resources.replicas])),
    class: cellClasses.get(l.cell_id),
  };
};

const mapBudget = (b: RawBudget, forecast?: number): T.Budget => ({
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
});

const EVENT_CATS: Record<string, T.AuditEvent["category"]> = {
  workload: "workload",
  cell: "capacity",
  lease: "capacity",
  policy: "policy",
  quota: "policy",
  budget: "budget",
};
const mapAuditEvent = (e: RawEvent, fixedCategory?: T.AuditEvent["category"]): T.AuditEvent => ({
  id: e.id,
  sequence: e.sequence,
  timestamp: e.timestamp,
  action: e.action,
  actor: e.actor,
  target: e.entity_id,
  category: fixedCategory ?? EVENT_CATS[e.entity_type] ?? "system",
  severity: e.action.includes("failed") ? "critical" : "info",
  detail: `${e.previous_state ?? "new"} -> ${e.new_state ?? "recorded"}`,
});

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
const LOG_STAMP_RE = /^\[?(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?)(Z|[+-]\d{2}:?\d{2})?\]?\s+/;
const LOG_LEVEL_RE = new RegExp(
  `^(?:(?:${ESC}\\[|\\[)[0-9;]*m)*(TRACE|DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)(?:(?:${ESC}\\[|\\[)[0-9;]*m)*[\\s:]+`,
  "i",
);

function parseLogLine(line: string): Pick<T.LogEntry, "timestamp" | "level" | "source" | "message"> {
  let rest = line;
  let timestamp: string | undefined;
  let source: string | undefined;
  let level: T.LogEntry["level"];
  const stamp = LOG_STAMP_RE.exec(rest);
  if (stamp && rest.startsWith("[") === stamp[0].includes("]")) {
    timestamp = `${stamp[1]}T${stamp[2].replace(",", ".")}${stamp[3] ?? "Z"}`;
    rest = rest.slice(stamp[0].length);
  }
  const rankFirst = /^\[(rank\s+\d+)\]\s+/i.exec(rest);
  if (rankFirst) {
    source = rankFirst[1];
    rest = rest.slice(rankFirst[0].length);
  }
  const lvl = LOG_LEVEL_RE.exec(rest);
  if (lvl) {
    level = LOG_LEVELS[lvl[1].toUpperCase()];
    rest = rest.slice(lvl[0].length);
  }
  const src = /^\[([^\]]+)\]\s+/.exec(rest);
  if (src && !/^\d{4}-\d{2}-\d{2}/.test(src[1])) {
    source = [source, src[1]].filter(Boolean).join(" · ");
    rest = rest.slice(src[0].length);
  }
  return { timestamp, level, source, message: rest || line };
}

const mapLogRecord = (rec: RawLogRecord, id: string): T.LogEntry => {
  const parsed = parseLogLine(rec.message);
  const rank = typeof rec.rank === "number" ? `rank ${rec.rank}` : undefined;
  return {
    id,
    timestamp: parsed.timestamp ?? rec.timestamp ?? undefined,
    level: parsed.level,
    source: [rank, parsed.source].filter(Boolean).join(" · ") || undefined,
    stream: rec.stream === "stdout" || rec.stream === "stderr" ? rec.stream : "unknown",
    message: parsed.message,
  };
};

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
  for (const c of cells) {
    for (const r of c.resources) {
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

const TIMEOUT = {
  ctrl: 3_500,
  worker: 5_000,
  track: 15_000,
  region: 15_000,
  fanout: 30_000,
  provider: 45_000,
  media: 120_000,
} as const;
const enc = encodeURIComponent;

function appendQuery(path: string, params: QueryMap): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== "") q.set(k, String(v));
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

  private mock = () => import("./mockData");
  private async demo<R>(fn: (m: MockModule) => R | Promise<R>): Promise<R> {
    return fn(await this.mock());
  }
  private async demoOr<R>(notFound: string, fn: (m: MockModule) => R | null | undefined): Promise<R> {
    const val = fn(await this.mock());
    if (val === null || val === undefined) throw new ApiError(notFound, 404);
    return val;
  }
  private demoRun = (runId: string) => this.demoOr("Run not found", (m) => m.getMockRun(runId));
  private async demoRunOr<R>(
    runId: string,
    fn: (m: MockModule, run: T.RunDetail) => R | null | undefined,
    nf = "Not found",
  ) {
    const [m, run] = await Promise.all([this.mock(), this.demoRun(runId)]);
    const val = fn(m, run);
    if (val === null || val === undefined) throw new ApiError(nf, 404);
    return val;
  }
  private live<R>(msg: string, status: number | undefined, fn: () => Promise<R>): Promise<R> {
    return this.forceDemo ? Promise.reject(new ApiError(msg, status)) : fn();
  }
  private cleanPath = (path: string) => path.replace(/^\/api\/v1/, "");
  private snap = (scope: AuthScope = this.activeScope): AuthScope => ({
    orgId: scope.orgId,
    projectId: scope.projectId,
  });
  private scope = (path: string, s: AuthScope) =>
    `${path}${path.includes("?") ? "&" : "?"}org_id=${enc(s.orgId)}&project_id=${enc(s.projectId)}`;

  private request<R>(path: string, init: RequestInit = {}, timeoutMs: number = TIMEOUT.ctrl): Promise<R> {
    return this.requestBody(this.cleanPath(path), init, timeoutMs, async (r) => (await r.json()) as R);
  }
  private requestEmpty(path: string, init: RequestInit = {}, timeoutMs: number = TIMEOUT.ctrl): Promise<void> {
    return this.requestBody(this.cleanPath(path), init, timeoutMs, async () => undefined);
  }
  private get<R>(path: string, signal?: AbortSignal, timeoutMs?: number) {
    return this.request<R>(path, { signal }, timeoutMs);
  }
  private async liveList<K extends string, R>(path: string, key: K, signal?: AbortSignal): Promise<R[]> {
    return this.forceDemo ? [] : (await this.get<Record<K, R[]>>(path, signal))[key];
  }
  private async optGet<R>(path: string, ignore: number[], signal?: AbortSignal): Promise<R | null> {
    try {
      return await this.get<R>(path, signal);
    } catch (e) {
      if (e instanceof ApiError && ignore.includes(e.status ?? 0)) return null;
      throw e;
    }
  }
  private send<R>(method: "POST" | "PUT" | "PATCH" | "DELETE", path: string, body?: unknown, opts: SendOpts = {}) {
    const headers = opts.idempotency
      ? {
          "Idempotency-Key":
            globalThis.crypto?.randomUUID?.() ??
            `${typeof opts.idempotency === "string" ? opts.idempotency : "dashboard"}-${Date.now()}`,
        }
      : undefined;
    return this.request<R>(
      path,
      { method, headers, ...(body !== undefined ? { body: JSON.stringify(body) } : {}), signal: opts.signal },
      opts.timeoutMs,
    );
  }
  private post = <R>(path: string, body?: unknown, opts?: SendOpts) => this.send<R>("POST", path, body, opts);
  private put = <R>(path: string, body?: unknown, opts?: SendOpts) => this.send<R>("PUT", path, body, opts);
  private del = <R>(path: string, opts?: SendOpts) => this.send<R>("DELETE", path, undefined, opts);
  private scopedSend<R>(
    method: "POST" | "PATCH",
    path: string,
    input: { org_id?: string; project_id?: string } & Record<string, unknown>,
    scope: AuthScope,
    opts?: SendOpts,
  ) {
    const s = this.snap(scope);
    return this.send<R>(
      method,
      path,
      { org_id: input.org_id ?? s.orgId, project_id: input.project_id ?? s.projectId, ...input },
      opts,
    );
  }
  private scopedGet<R>(path: string, params: QueryMap, scope: AuthScope, signal?: AbortSignal, timeoutMs?: number) {
    return this.get<R>(this.scope(appendQuery(path, params), this.snap(scope)), signal, timeoutMs);
  }
  private trackGet<R>(path: string, params: QueryMap, scope: AuthScope, signal?: AbortSignal) {
    return this.scopedGet<R>(path, params, scope, signal, TIMEOUT.track);
  }
  private runRead<R>(
    runId: string,
    path: string,
    q: QueryMap,
    demoFn: (m: MockModule, r: T.RunDetail) => R | null | undefined,
    scope: AuthScope,
    signal?: AbortSignal,
    timeoutMs: number | undefined = TIMEOUT.track,
    notFound?: string,
  ): Promise<R> {
    if (this.forceDemo) return this.demoRunOr(runId, demoFn, notFound);
    return this.scopedGet<R>(path, q, scope, signal, timeoutMs);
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

  private async requestBody<R>(
    path: string,
    init: RequestInit,
    timeoutMs: number,
    read: (response: Response) => Promise<R>,
  ): Promise<R> {
    const controller = new AbortController();
    const external = init.signal;
    const cancel = () => controller.abort();
    if (external?.aborted) cancel();
    else external?.addEventListener("abort", cancel, { once: true });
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
      external?.removeEventListener("abort", cancel);
      globalThis.clearTimeout(timeout);
    }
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

  planAttachment(input: T.AttachmentInput, signal?: AbortSignal) {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockAttachmentPlan(input)));
    return this.post<T.AttachmentPlan>("/api/v1/attachments/plan", input, { signal, timeoutMs: 130_000 });
  }
  startAttachment(input: T.AttachmentInput) {
    return this.forceDemo
      ? this.demo((m) => m.createMockAttachment(input))
      : this.post<T.AttachmentJob>("/api/v1/attachments", input);
  }
  getAttachment(id: string, signal?: AbortSignal) {
    if (this.forceDemo) {
      return this.demoOr("Attachment not found", (m) => {
        const job = m.mockAttachmentJobs.find((c) => c.id === id);
        return job ? m.cloneMock(job) : undefined;
      });
    }
    return this.get<T.AttachmentJob>(`/api/v1/attachments/${enc(id)}`, signal);
  }
  listAttachments(signal?: AbortSignal) {
    return this.forceDemo
      ? this.demo((m) => m.cloneMock(m.mockAttachmentJobs))
      : this.liveList<"jobs", T.AttachmentJob>("/api/v1/attachments", "jobs", signal);
  }
  listDiscoveredTpus(signal?: AbortSignal) {
    return this.forceDemo
      ? this.demo((m) => m.cloneMock(m.mockDiscoveredTpus))
      : this.get<T.DiscoveredTpus>("/api/v1/attachments/discovered", signal);
  }
  getStorageStatus(signal?: AbortSignal) {
    return this.forceDemo
      ? this.demo((m) => m.demoStorageStatus())
      : this.optGet<T.StorageStatus>("/api/v1/storage/status", [404, 405, 501], signal);
  }
  getFleetInitScript(fleet: string, signal?: AbortSignal) {
    return this.live("Demo mode has no fleet init script", 400, () =>
      this.get<T.FleetInitScriptDocument>(`/api/v1/fleets/${enc(fleet)}/init-script`, signal),
    );
  }
  setFleetInitScript(fleet: string, script: string, signal?: AbortSignal) {
    return this.live("Demo mode has no fleet to change", 400, () =>
      this.put<T.FleetInitScriptDocument>(
        `/api/v1/fleets/${enc(fleet)}/init-script`,
        { script },
        { signal, idempotency: true },
      ),
    );
  }
  listTeamUsers = (signal?: AbortSignal) => this.liveList<"users", T.TeamUser>("/api/v1/team/users", "users", signal);
  getGovernanceSummary(signal?: AbortSignal): Promise<T.GovernanceSummary | null> {
    return this.forceDemo
      ? Promise.resolve(null)
      : this.optGet("/api/v1/governance/summary", [403, 404, 405, 501], signal);
  }
  setTeamUserDisabled(subject: string, disabled: boolean) {
    const n = enc(subject);
    return this.post<T.TeamUser>(disabled ? `/api/v1/team/users/${n}/disable` : `/api/v1/team/users/${n}/enable`);
  }
  setTeamUserRules = (subject: string, rules: Partial<T.TeamUserRules>) =>
    this.put<T.TeamUser>(`/api/v1/team/users/${enc(subject)}/rules`, rules);
  setTeamUserTier = (subject: string, tier: T.TeamTier, orgId: string | null, projectId: string | null) =>
    this.put<T.TeamUser>(`/api/v1/team/users/${enc(subject)}/tier`, { tier, org_id: orgId, project_id: projectId });
  listTeamInvites = (signal?: AbortSignal) =>
    this.liveList<"invites", T.TeamInvite>("/api/v1/team/invites", "invites", signal);
  createTeamInvite(input: T.TeamInviteInput) {
    return this.post<T.TeamInviteCreated>("/api/v1/team/invites", {
      email: input.email,
      subject: input.subject,
      ...(input.role ? { role: input.role } : {}),
      ...(input.tier ? { tier: input.tier } : {}),
      ...(input.org_id ? { org_id: input.org_id } : {}),
      ...(input.project_id ? { project_id: input.project_id } : {}),
    });
  }
  revokeTeamInvite = (inviteId: string) => this.del<T.TeamInvite>(`/api/v1/team/invites/${enc(inviteId)}`);
  listTeamTokens = (signal?: AbortSignal) =>
    this.liveList<"tokens", T.TeamToken>("/api/v1/team/tokens", "tokens", signal);
  createTeamToken = (name: string, expiresInDays: number | null) =>
    this.post<T.TeamTokenCreated>(
      "/api/v1/team/tokens",
      expiresInDays ? { name, expires_in_days: expiresInDays } : { name },
    );
  revokeTeamToken = (tokenId: string) => this.del<T.TeamToken>(`/api/v1/team/tokens/${enc(tokenId)}`);

  // ---- Assistant & Research ----

  async getAssistantStatus(signal?: AbortSignal): Promise<T.AssistantStatus> {
    return this.forceDemo ? { enabled: false, model: null } : this.get("/api/v1/assistant/status", signal);
  }
  async listAssistantProviders(signal?: AbortSignal): Promise<T.AssistantProviderList> {
    return this.forceDemo ? { providers: [], can_manage: false } : this.get("/api/v1/assistant/providers", signal);
  }
  createAssistantProvider = (input: T.AssistantProviderInput) =>
    this.post<T.AssistantProvider>("/api/v1/assistant/providers", input);
  updateAssistantProvider = (id: string, changes: T.AssistantProviderUpdate) =>
    this.put<T.AssistantProvider>(`/api/v1/assistant/providers/${enc(id)}`, changes);
  deleteAssistantProvider = (id: string) => this.del<{ deleted: string }>(`/api/v1/assistant/providers/${enc(id)}`);
  listAssistantPresets = (signal?: AbortSignal) =>
    this.liveList<"presets", T.AssistantPreset>("/api/v1/assistant/presets", "presets", signal);
  async discoverAssistantModels(
    body: T.AssistantModelDiscoveryInput,
    signal?: AbortSignal,
  ): Promise<T.AssistantModelDiscovery> {
    return this.forceDemo
      ? { models: [], source: "suggested", detail: null }
      : this.post("/api/v1/assistant/models/discover", body, { signal, timeoutMs: TIMEOUT.provider });
  }
  startOpenRouterSignIn = (body: T.OpenRouterSignInInput) =>
    this.post<T.OpenRouterSignInStart>("/api/v1/assistant/oauth/openrouter/start", body);
  assistantChat(
    messages: T.AssistantMessage[],
    selection?: { provider_id: string; model: string } | null,
    scope = this.activeScope,
    signal?: AbortSignal,
  ) {
    return this.post<T.AssistantTurn>(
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
    if (this.forceDemo) throw new ApiError("Demo mode has no assistant", 400);
    const path = this.cleanPath("/api/v1/assistant/chat/stream");
    const payload = {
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
  listAssistantConversations = (signal?: AbortSignal) =>
    this.liveList<"conversations", T.AssistantConversationSummary>(
      "/api/v1/assistant/conversations",
      "conversations",
      signal,
    );
  getAssistantConversation = (id: string, signal?: AbortSignal) =>
    this.live("Conversation not found", 404, () =>
      this.get<T.AssistantConversation>(`/api/v1/assistant/conversations/${enc(id)}`, signal),
    );
  renameAssistantConversation = (id: string, title: string) =>
    this.put<T.AssistantConversationSummary>(`/api/v1/assistant/conversations/${enc(id)}`, { title });
  deleteAssistantConversation = (id: string) =>
    this.del<{ deleted: string }>(`/api/v1/assistant/conversations/${enc(id)}`);
  getClaudeCodeStatus = (signal?: AbortSignal) =>
    this.forceDemo
      ? this.demo((m) => m.demoClaudeCodeStatus())
      : this.get<T.ClaudeCodeStatus>("/api/v1/assistant/claude-code/status", signal, TIMEOUT.provider);
  async startClaudeCodeLogin(): Promise<T.ClaudeCodeLoginStart> {
    return this.forceDemo
      ? { started: false, url: null }
      : this.post("/api/v1/assistant/claude-code/login", undefined, { timeoutMs: TIMEOUT.provider });
  }
  submitAssistantDraft = (draft: T.AssistantDraft) =>
    this.post<{ id: string }>("/api/v1/workloads", draft, { idempotency: "assistant" });
  listResearchPlans = (state?: T.ResearchPlanState, signal?: AbortSignal) =>
    this.liveList<"plans", T.ResearchPlanSummary>(appendQuery("/api/v1/research/plans", { state }), "plans", signal);
  getResearchPlan = (planId: string, signal?: AbortSignal) =>
    this.live("Research plan not found", 404, () =>
      this.get<T.ResearchPlan>(`/api/v1/research/plans/${enc(planId)}`, signal),
    );
  approveResearchPlan = (planId: string) =>
    this.live("Demo mode has no research plan to approve", 400, () =>
      this.post<T.ResearchPlan>(`/api/v1/research/plans/${enc(planId)}/approve`),
    );
  stopResearchPlan = (planId: string, reason = "") =>
    this.live("Demo mode has no research plan to stop", 400, () =>
      this.post<T.ResearchPlan>(`/api/v1/research/plans/${enc(planId)}/stop`, { reason }),
    );
  listTeamRequests = (signal?: AbortSignal) =>
    this.liveList<"requests", T.TeamRequest>("/api/v1/team/requests", "requests", signal);
  fileTeamRequest = (kind: T.TeamRequest["kind"], summary: string, scope = this.activeScope) =>
    this.post<T.TeamRequest>("/api/v1/team/requests", {
      kind,
      summary,
      org_id: scope.orgId,
      project_id: scope.projectId,
    });
  resolveTeamRequest = (requestId: string, resolution: "approved" | "declined" | "withdrawn", note = "") =>
    this.post<T.TeamRequest>(`/api/v1/team/requests/${enc(requestId)}/resolve`, { resolution, note });

  // ---- Experiment Tracking ----

  async listRuns(
    options: { status?: T.RunStatus; limit?: number } = {},
    scope = this.activeScope,
    signal?: AbortSignal,
  ) {
    const s = this.snap(scope);
    if (this.forceDemo) {
      return this.demo((m) =>
        m
          .cloneMock(m.mockRuns)
          .filter((r) => !options.status || r.status === options.status)
          .slice(0, options.limit ?? 200)
          .map((r) => ({ ...r, org_id: s.orgId, project_id: s.projectId })),
      );
    }
    return (await this.trackGet<{ runs: T.RunSummary[] }>("/tracking/runs", options, s, signal)).runs;
  }
  async getRun(runId: string, scope = this.activeScope, signal?: AbortSignal) {
    const s = this.snap(scope);
    return this.forceDemo
      ? { ...(await this.demoRun(runId)), org_id: s.orgId, project_id: s.projectId }
      : this.trackGet<T.RunDetail>(`/tracking/runs/${enc(runId)}`, {}, s, signal);
  }
  listRunRollouts(runId: string, o: T.RunRolloutsOptions = {}, scope = this.activeScope, signal?: AbortSignal) {
    const q = {
      kind: o.kind,
      actor: o.actor,
      limit: o.limit ?? 50,
      offset: o.offset ?? 0,
      include_replayed: o.includeReplayed ?? false,
    };
    return this.runRead<T.RunRolloutsResponse>(
      runId,
      `/tracking/runs/${enc(runId)}/rollouts`,
      q,
      (m, r) => m.getMockRunRollouts(r, o),
      scope,
      signal,
    );
  }
  getRunRollout(runId: string, rolloutId: string, scope = this.activeScope, signal?: AbortSignal) {
    return this.runRead<T.RunRollout>(
      runId,
      `/tracking/runs/${enc(runId)}/rollouts/${enc(rolloutId)}`,
      {},
      (m, r) => m.getMockRunRollout(r, rolloutId),
      scope,
      signal,
      TIMEOUT.track,
      "Rollout not found",
    );
  }
  listRunCompletions(runId: string, o: T.RunCompletionsOptions = {}, scope = this.activeScope, signal?: AbortSignal) {
    const q = {
      step: o.step,
      limit: o.limit ?? 50,
      offset: o.offset ?? 0,
      sort: o.sort ?? "recent",
      include_replayed: o.includeReplayed ?? false,
    };
    return this.runRead<T.RunCompletionsResponse>(
      runId,
      `/tracking/runs/${enc(runId)}/completions`,
      q,
      (m, r) => m.getMockRunCompletions(r, o),
      scope,
      signal,
    );
  }
  getRunCompletion(runId: string, id: string, scope = this.activeScope, signal?: AbortSignal) {
    return this.runRead<T.RunCompletion>(
      runId,
      `/tracking/runs/${enc(runId)}/completions/${enc(id)}`,
      {},
      (m, r) => m.getMockRunCompletion(r, id),
      scope,
      signal,
      TIMEOUT.track,
      "Completion group not found",
    );
  }
  getCompletionStats(runId: string, o: T.CompletionStatsOptions = {}, scope = this.activeScope, signal?: AbortSignal) {
    return this.runRead<T.CompletionStatsResponse>(
      runId,
      `/tracking/runs/${enc(runId)}/completions/stats`,
      { points: o.points ?? 200 },
      (m, r) => m.getMockCompletionStats(r, o.points ?? 200),
      scope,
      signal,
    );
  }
  getRunTable(runId: string, o: T.RunTableOptions = {}, scope = this.activeScope, signal?: AbortSignal) {
    return this.runRead<T.RunTableResponse>(
      runId,
      `/tracking/runs/${enc(runId)}/tables`,
      { ...o },
      (m, r) => m.getMockRunTable(r, o),
      scope,
      signal,
      TIMEOUT.track,
      "Table not found",
    );
  }
  listRunMedia(runId: string, o: T.RunMediaOptions = {}, scope = this.activeScope, signal?: AbortSignal) {
    return this.runRead<T.RunMediaResponse>(
      runId,
      `/tracking/runs/${enc(runId)}/media`,
      { key: o.key, limit: o.limit ?? 100, offset: o.offset ?? 0 },
      (m, r) => m.getMockRunMedia(r, o),
      scope,
      signal,
    );
  }
  fetchRunBlob(runId: string, digest: string, scope = this.activeScope, signal?: AbortSignal) {
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockRunBlob(r, digest), "Blob not found");
    const path = this.scope(`/tracking/runs/${enc(runId)}/blobs/${enc(digest)}`, this.snap(scope));
    return this.requestBody(path, { signal, headers: { Accept: "*/*" } }, TIMEOUT.media, (r) => r.blob());
  }
  getRunHistograms(runId: string, o: T.RunHistogramsOptions, scope = this.activeScope, signal?: AbortSignal) {
    const q = { key: o.key, x: o.x ?? "step", points: o.points ?? 200, bins: o.bins ?? 64, rank: o.rank };
    return this.runRead<T.RunHistogramsResponse>(
      runId,
      `/tracking/runs/${enc(runId)}/histograms`,
      q,
      (m, r) => m.getMockRunHistograms(r, o),
      scope,
      signal,
      undefined,
    );
  }
  listRunEpisodes(runId: string, o: T.RunEpisodesOptions = {}, scope = this.activeScope, signal?: AbortSignal) {
    const q = {
      limit: o.limit ?? 100,
      offset: o.offset ?? 0,
      include_replayed: o.includeReplayed ?? false,
      kind: o.kind,
      actor: o.actor,
      env: o.env,
    };
    return this.runRead<T.RunEpisodesResponse>(
      runId,
      `/tracking/runs/${enc(runId)}/episodes`,
      q,
      (m, r) => m.getMockRunEpisodes(r, o),
      scope,
      signal,
      undefined,
    );
  }
  getEpisodeCurve(runId: string, o: T.EpisodeCurveOptions = {}, scope = this.activeScope, signal?: AbortSignal) {
    const q = {
      metric: o.metric ?? "return",
      kind: o.kind ?? "train",
      x: o.x ?? "step",
      points: o.points ?? 200,
      env: o.env,
      actor: o.actor,
    };
    return this.runRead<T.EpisodeCurveResponse>(
      runId,
      `/tracking/runs/${enc(runId)}/episodes/curve`,
      q,
      (m, r) => m.getMockEpisodeCurve(r, o),
      scope,
      signal,
      undefined,
    );
  }
  getEpisodeBreakdown(
    runId: string,
    o: T.EpisodeBreakdownOptions = {},
    scope = this.activeScope,
    signal?: AbortSignal,
  ) {
    return this.runRead<T.EpisodeBreakdownResponse>(
      runId,
      `/tracking/runs/${enc(runId)}/episodes/breakdown`,
      { kind: o.kind ?? "train", last: o.last ?? 200 },
      (m, r) => m.getMockEpisodeBreakdown(r, o),
      scope,
      signal,
      undefined,
    );
  }
  async getRunSeries(runId: string, o: T.RunSeriesOptions, scope = this.activeScope, signal?: AbortSignal) {
    const x = o.x ?? "step";
    const points = o.points ?? 1000;
    if (o.keys.length > 32) throw new Error("Request at most 32 tracking keys at a time");
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockRunSeries(r, o.keys, x, points));
    const q = new URLSearchParams({ x, points: String(points) });
    for (const key of o.keys) q.append("key", key);
    if (o.rank !== undefined) q.set("rank", String(o.rank));
    if (o.includeReplayed !== undefined) q.set("include_replayed", String(o.includeReplayed));
    return this.get<T.RunSeriesResponse>(
      this.scope(`/tracking/runs/${enc(runId)}/series?${q}`, this.snap(scope)),
      signal,
    );
  }

  // ---- Session, Events, Health, Overview ----

  async getSessionAuthority(preferred = this.activeScope, signal?: AbortSignal): Promise<T.SessionAuthority> {
    const s = this.snap(preferred);
    if (this.forceDemo) return this.demo((m) => m.demoSessionAuthority(s));
    type RawScope = {
      org_id: string;
      project_id: string;
      display_name: string;
      registered: boolean;
      enabled: boolean;
      accepts_new_work: boolean;
      roles: string[];
      permissions: T.SessionPermission[];
    };
    const raw = await this.request<{
      subject: string;
      display_name?: string | null;
      global_permissions: T.SessionPermission[];
      scopes: RawScope[];
    }>(this.scope("/session", s), { method: "GET", signal });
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
    scope = this.activeScope,
  ): Promise<void> {
    if (!this.forceDemo) {
      await this.runEventStream(
        `${this.baseUrl}${this.scope("/events/stream", this.snap(scope))}`,
        signal,
        onEvent,
        onConnectionChange,
      );
    }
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
      (ev) => {
        if (ev.event === "log.attempt_changed") {
          const attempt = (ev.data as { attempt?: number } | null)?.attempt;
          if (typeof attempt === "number") handlers.onAttemptChanged(attempt);
          return;
        }
        const rec = ev.event === "log.record" ? (ev.data as RawLogRecord | null) : null;
        if (rec && typeof rec.message === "string") handlers.onRecord(mapLogRecord(rec, `${id}-stream-${++delivered}`));
      },
      handlers.onConnectionChange,
    );
  }

  async getHealth(signal?: AbortSignal): Promise<T.ControlPlaneHealth> {
    return this.forceDemo ? { status: "demo", service: "eyvan" } : this.get("/health", signal);
  }

  async getOverview(scope = this.activeScope, signal?: AbortSignal): Promise<T.OverviewData> {
    const s = this.snap(scope);
    const [workloads, cells, budgets, queueTrend] = await Promise.all([
      this.listWorkloads({}, s, signal),
      this.listCells(undefined, s, signal),
      this.listBudgets(s, signal),
      this.getQueueTrend(s, signal),
    ]);
    return computeOverview(workloads, cells, budgets, queueTrend);
  }

  async getQueueTrend(scope = this.activeScope, signal?: AbortSignal): Promise<T.OverviewData["queueTrend"]> {
    if (this.forceDemo) return [];
    const raw = await this.request<{ points: Array<{ started_at: string; submitted: number; admitted: number }> }>(
      this.scope("/capacity/queue-trend?window_s=86400&buckets=7", this.snap(scope)),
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
    scope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkloadSummary[]> {
    const s = this.snap(scope);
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
        const dt = Date.parse(b.submittedAt) - Date.parse(a.submittedAt);
        return dt !== 0 && Number.isFinite(dt) ? dt : b.id.localeCompare(a.id);
      });
  }

  async getWorkload(id: string, scope = this.activeScope, signal?: AbortSignal): Promise<T.WorkloadDetail> {
    this.snap(scope);
    if (this.forceDemo) {
      return this.demoOr(`Workload ${id} was not found`, (m) => {
        const w = m.getMockWorkload(id);
        return w ? m.cloneMock(w) : undefined;
      });
    }
    const raw = await this.request<RawWorkload>(`/workloads/${enc(id)}`, { method: "GET", signal });
    const detail = mapWorkload(raw);
    const wScope = { orgId: raw.org_id, projectId: raw.project_id };
    const soft = <R>(p: Promise<R>, fb: (err: unknown) => R) =>
      p.catch((err: unknown) => {
        if (signal?.aborted) throw err;
        return fb(err);
      });
    type RawProgress = {
      workload_state: string;
      phase: string;
      scheduling_reason?: string | null;
      failure_reason?: string | null;
      request: { cells: number; workers_per_cell: number };
      capacity: { ready_workers: number };
    };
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
          TIMEOUT.worker,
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
    if (!detail.cell && leases.length) {
      detail.cell = (leases.find((l) => l.state === "active" || l.state === "revoking") ?? leases[0]).cell_id;
    }
    detail.timeline = events.map((ev): T.TimelineEvent => {
      const elapsed = ev.payload?.dispatch_elapsed_s;
      const stage = typeof elapsed === "number" ? ` (dispatch took ${elapsed < 1 ? "<1" : Math.round(elapsed)}s)` : "";
      return {
        id: ev.id,
        timestamp: ev.timestamp,
        title: ev.action,
        detail: `${ev.previous_state ?? "new"} -> ${ev.new_state ?? "recorded"}${stage}`,
        severity: ev.action.includes("failed") ? "critical" : "info",
        actor: ev.actor,
      };
    });
    detail.logs = logs
      .split("\n")
      .filter(Boolean)
      .map((line, i): T.LogEntry => ({ id: `${id}-log-${i}`, ...parseLogLine(line) }));
    if (progress) {
      const req = progress.request.cells * progress.request.workers_per_cell;
      detail.progress =
        progress.phase === "terminal"
          ? progress.workload_state === "succeeded"
            ? 100
            : undefined
          : req > 0
            ? Math.round((Math.min(progress.capacity.ready_workers, req) / req) * 100)
            : undefined;
      detail.queueReason ??= progress.failure_reason ?? progress.scheduling_reason ?? undefined;
      detail.phase = progress.phase;
    }
    return detail;
  }

  explainWorkload(id: string, scope = this.activeScope, signal?: AbortSignal) {
    this.snap(scope);
    return this.get<T.WorkloadExplanation>(`/workloads/${enc(id)}/explain`, signal);
  }

  async getWorkloadCost(id: string, scope = this.activeScope, signal?: AbortSignal): Promise<T.WorkloadSpend> {
    this.snap(scope);
    const raw = await this.get<{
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
    }>(`/workloads/${enc(id)}/cost`, signal);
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

  workloadProcessStatus(id: string, scope = this.activeScope, signal?: AbortSignal) {
    this.snap(scope);
    return this.get<T.WorkloadProcessStatus>(`/workloads/${enc(id)}/process-status`, signal);
  }

  async submitWorkload(
    input: T.SubmitWorkloadInput,
    scope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkloadDetail> {
    if (this.forceDemo) return this.demo((m) => m.createMockWorkload(input));
    const s = this.snap(scope);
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
      ...(input.secretMounts && Object.keys(input.secretMounts).length ? { secret_mounts: input.secretMounts } : {}),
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
    return mapWorkload(
      await this.post<RawWorkload>(`/fleets/${enc(input.fleet)}/node-types/${enc(input.shape)}/workloads`, payload, {
        signal,
        idempotency: true,
      }),
    );
  }

  async workloadAction(
    id: string,
    action: "cancel" | "checkpoint" | "retry" | "kick",
    scope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.WorkloadDetail> {
    const s = this.snap(scope);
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
    const raw = await this.post<RawWorkload>(`/workloads/${enc(id)}/${action}`, undefined, {
      signal,
      idempotency: true,
    });
    if (raw.org_id !== s.orgId || raw.project_id !== s.projectId) {
      throw new ApiError("Workload mutation returned a resource outside the immutable requested scope", 409);
    }
    return mapWorkload(raw);
  }

  // ---- Capacity, Fleet, Leases, Budgets, Policies, Audit ----

  private capGet<R>(label: string, path: string, scope: AuthScope, signal?: AbortSignal, timeoutMs?: number) {
    return this.live(`${label} is unavailable in demo mode; no live readings are requested.`, undefined, () => {
      this.snap(scope);
      return this.get<R>(path, signal, timeoutMs);
    });
  }
  getLaunchLatency = (scope = this.activeScope, signal?: AbortSignal) =>
    this.capGet<T.LaunchLatencyReport>("Launch latency", "/capacity/launch-latency", scope, signal);
  getWarmth = (scope = this.activeScope, signal?: AbortSignal) =>
    this.capGet<T.WarmthReport>("Warm capacity", "/capacity/warmth", scope, signal);
  getBilling = (scope = this.activeScope, signal?: AbortSignal) =>
    this.capGet<T.BillingReport>("Fleet billing", "/capacity/billing", scope, signal);
  getTpuQuota(scope = this.activeScope, signal?: AbortSignal, options: { project?: string; refresh?: boolean } = {}) {
    const suffix = appendQuery("", { project: options.project, refresh: options.refresh ? "true" : undefined });
    return this.capGet<T.TpuQuotaSnapshot>(
      "Provider quota",
      `/capacity/quota${suffix}`,
      scope,
      signal,
      TIMEOUT.provider,
    );
  }

  async listCells(knownLeases?: T.CapacityLease[], scope = this.activeScope, signal?: AbortSignal): Promise<T.Cell[]> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockCells));
    const s = this.snap(scope);
    const [raw, leases] = knownLeases
      ? [await this.request<RawCell[]>("/cells", { method: "GET", signal }), knownLeases]
      : await Promise.all([
          this.request<RawCell[]>("/cells", { method: "GET", signal }),
          this.listLeases(s, signal, true),
        ]);
    const leasesByCell = new Map<string, T.CapacityLease[]>();
    for (const l of leases) {
      if (l.state === "active" || l.state === "activating" || l.state === "revoking") {
        let list = leasesByCell.get(l.cell);
        if (!list) leasesByCell.set(l.cell, (list = []));
        list.push(l);
      }
    }
    return raw
      .filter((c) => c.state !== "deleted")
      .map((cell) => {
        const activeLeases = leasesByCell.get(cell.id) ?? [];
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
  listFleetLeases = (signal?: AbortSignal) => this.fetchLeases("/leases", true, true, signal);
  listLeases = (scope = this.activeScope, signal?: AbortSignal, includeFleetMetadata = true) =>
    this.fetchLeases(this.scope("/leases", this.snap(scope)), includeFleetMetadata, false, signal);

  async listCapacityEvents(limit = 200, signal?: AbortSignal): Promise<T.AuditEvent[]> {
    if (this.forceDemo)
      return this.demo((m) => m.cloneMock(m.mockAuditEvents).filter((e) => e.category === "capacity"));
    const raw = await this.get<RawEvent[]>(`/fleet/events?entity_type=cell&limit=${limit}`, signal);
    return raw.map((e) => mapAuditEvent(e, "capacity")).sort((a, b) => (b.sequence ?? 0) - (a.sequence ?? 0));
  }

  async listBudgets(scope = this.activeScope, signal?: AbortSignal): Promise<T.Budget[]> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockBudgets));
    const s = this.snap(scope);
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

  async listPolicies(scope = this.activeScope, signal?: AbortSignal): Promise<T.SchedulingPolicy[]> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockPolicies));
    const s = this.snap(scope);
    const raw = await this.optGet<T.ApiPolicyRecord>(`/policies/${enc(s.orgId)}/${enc(s.projectId)}`, [404], signal);
    return raw ? [mapPolicy(raw)] : [];
  }

  async listAuditEvents(scope = this.activeScope, signal?: AbortSignal): Promise<T.AuditEvent[]> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockAuditEvents));
    const raw = await this.request<RawEvent[]>(this.scope("/events?limit=1000", this.snap(scope)), {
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

  async listAvailableShapes(scope = this.activeScope, signal?: AbortSignal): Promise<T.AvailableShape[]> {
    if (this.forceDemo) return this.demo((m) => m.cloneMock(m.mockAvailableShapes));
    const { pools } = await this.scopedGet<{
      pools: Array<{
        fleet: string;
        pool: string;
        accelerator_type: string;
        capacity_class: string;
        region: string;
        zone?: string | null;
        enabled: boolean;
      }>;
    }>("/capacity", {}, scope, signal);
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
    if (this.forceDemo) throw new ApiError("Demo mode has no fleet to drain", 400);
    const { id, state } = await this.post<RawCell>(`/cells/${enc(cellId)}/drain`, undefined, {
      signal,
      idempotency: true,
    });
    return { id, state };
  }

  async listCapacityPools(scope = this.activeScope, signal?: AbortSignal): Promise<T.CapacityPoolSummary[]> {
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

  async getProjectUsage(scope = this.activeScope, signal?: AbortSignal): Promise<T.ProjectUsage> {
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
    if (this.forceDemo) throw new ApiError("Demo mode has no fleet to stop", 400);
    const pools = await this.del<unknown[]>(`/fleets/${enc(fleetName)}`, { signal, idempotency: true });
    return Array.isArray(pools) ? pools.length : 0;
  }

  async updatePolicy(
    policy: T.SchedulingPolicy,
    update: boolean | T.PolicyUpdatePatch,
    scope = this.activeScope,
    signal?: AbortSignal,
  ): Promise<T.SchedulingPolicy> {
    const patch: T.PolicyUpdatePatch = typeof update === "boolean" ? { preemptionEnabled: update } : update;
    const pre = patch.preemptionEnabled ?? policy.preemptionEnabled;
    const xRegion = normalizeCrossRegionTransferPolicy(
      patch.crossRegionTransferPolicy ?? policy.crossRegionTransferPolicy,
    );
    const buckets = [...(patch.crossRegionAllowedBuckets ?? policy.crossRegionAllowedBuckets ?? [])];
    const multi = patch.crossRegionAllowMultiregion ?? policy.crossRegionAllowMultiregion ?? true;
    const base = policy.configuration;
    const hasPatch =
      patch.allowedProviders !== undefined ||
      patch.allowedRegions !== undefined ||
      patch.allowedCapacityClasses !== undefined ||
      patch.deniedAcceleratorTypes !== undefined ||
      patch.maxPriority !== undefined;
    const cfg =
      base || hasPatch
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
        preemptionEnabled: pre,
        crossRegionTransferPolicy: xRegion,
        crossRegionAllowedBuckets: buckets,
        crossRegionAllowMultiregion: multi,
        updatedAt: new Date().toISOString(),
        ...(cfg
          ? {
              configuration: cfg,
              summary: policySummary(cfg.allowedRegions, cfg.allowedCapacityClasses, cfg.allowedProviders, pre),
            }
          : {}),
      }));
    }
    const s = this.snap(scope);
    if (!cfg) throw new ApiError(`Policy ${policy.id} is missing its editable configuration`);
    const raw = await this.put<T.ApiPolicyRecord>(
      `/policies/${enc(s.orgId)}/${enc(s.projectId)}`,
      {
        allowed_providers: cfg.allowedProviders,
        allowed_regions: cfg.allowedRegions,
        allowed_capacity_classes: cfg.allowedCapacityClasses,
        denied_accelerator_types: cfg.deniedAcceleratorTypes,
        allowed_secret_references: cfg.allowedSecretReferences,
        max_priority: cfg.maxPriority,
        preemption_enabled: pre,
        cross_region_transfer_policy: xRegion,
        cross_region_allowed_buckets: buckets,
        cross_region_allow_multiregion: multi,
      } satisfies T.PolicyPutRequest,
      { signal, idempotency: true },
    );
    if (raw.org_id !== s.orgId || raw.project_id !== s.projectId) {
      throw new ApiError("Policy mutation returned a resource outside the immutable requested scope", 409);
    }
    return mapPolicy(raw);
  }
  putPolicy = (
    policy: T.SchedulingPolicy,
    patch: T.PolicyUpdatePatch,
    scope = this.activeScope,
    signal?: AbortSignal,
  ) => this.updatePolicy(policy, patch, scope, signal);

  async putBudget(input: T.BudgetPutInput, signal?: AbortSignal): Promise<T.Budget> {
    if (this.forceDemo) return this.demo((m) => m.putMockBudget(input));
    return mapBudget(
      await this.put<RawBudget>(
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
    if (this.forceDemo) throw new ApiError("Demo mode has no fleet cell to delete", 400);
    const suffix = options.force ? "?force=true" : "";
    const { id, state } = await this.del<RawCell>(`/cells/${enc(cellId)}${suffix}`, { signal, idempotency: true });
    return { id, state };
  }

  // ---- Webhooks, Storage Region, Artifacts, Projects, Grants ----

  listWebhooks = (scope = this.activeScope, signal?: AbortSignal) =>
    this.forceDemo
      ? this.demo((m) => m.cloneMock(m.mockWebhooks))
      : this.scopedGet<T.WebhookSubscription[]>("/webhooks", {}, scope, signal);
  createWebhook(input: T.WebhookCreateInput, scope = this.activeScope, signal?: AbortSignal) {
    const s = this.snap(scope);
    if (this.forceDemo) return this.demo((m) => m.createMockWebhook(input, s.orgId, s.projectId));
    const body = {
      org_id: s.orgId,
      project_id: s.projectId,
      url: input.url,
      secret: input.secret,
      entity_types: input.entity_types ?? [],
      actions: input.actions ?? [],
    };
    return this.post<T.WebhookSubscription>("/webhooks", body, { signal });
  }
  deleteWebhook(webhookId: string, signal?: AbortSignal) {
    if (this.forceDemo) {
      return this.demoOr("Webhook not found", (m) => {
        const idx = m.mockWebhooks.findIndex((i) => i.id === webhookId);
        return idx === -1 ? undefined : m.cloneMock(m.mockWebhooks.splice(idx, 1)[0]);
      });
    }
    return this.del<T.WebhookSubscription>(`/webhooks/${enc(webhookId)}`, { signal });
  }
  checkStorageRegion(input: T.StorageRegionCheckInput, signal?: AbortSignal) {
    if (this.forceDemo) return this.demo((m) => m.checkMockStorageRegion(input));
    const body = {
      uri: input.uri,
      ...(input.region ? { region: input.region } : {}),
      strict: Boolean(input.strict),
      allowed_buckets: input.allowed_buckets ?? [],
    };
    return this.post<T.StorageRegionCheckResult>("/api/v1/storage/check-region", body, {
      signal,
      timeoutMs: TIMEOUT.region,
    });
  }
  listManagedArtifacts = (scope = this.activeScope, signal?: AbortSignal) =>
    this.forceDemo
      ? this.demo((m) => m.cloneMock(m.mockManagedArtifacts))
      : this.scopedGet<T.ManagedArtifact[]>("/artifacts", {}, scope, signal);
  listProjects = (orgId: string, signal?: AbortSignal) =>
    this.forceDemo
      ? this.demo((m) => m.cloneMock(m.mockProjects))
      : this.get<T.ProjectRecord[]>(`/organizations/${enc(orgId)}/projects`, signal);
  registerProject(input: T.ProjectRegisterInput, signal?: AbortSignal) {
    if (this.forceDemo) return this.demo((m) => m.registerMockProject(input));
    const body = {
      display_name: input.displayName,
      owner: input.owner,
      enabled: input.enabled ?? true,
      labels: input.labels ?? {},
    };
    return this.put<T.ProjectRecord>(`/organizations/${enc(input.orgId)}/projects/${enc(input.projectId)}`, body, {
      signal,
      idempotency: true,
    });
  }
  listRoleGrants(options: { subject?: string; orgId?: string } = {}, signal?: AbortSignal) {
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
    return this.get<T.DurableRoleGrant[]>(`/grants${suffix}`, signal);
  }
  issueRoleGrant(input: T.RoleGrantIssueInput, signal?: AbortSignal) {
    if (this.forceDemo) return this.demo((m) => m.issueMockRoleGrant(input));
    const orgId = input.role === "fleet_admin" ? null : (input.orgId ?? null);
    const projectId = input.role === "fleet_admin" || input.role === "org_admin" ? null : (input.projectId ?? null);
    return this.post<T.DurableRoleGrant>(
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

  compareRuns(input: T.RunCompareInput, scope = this.activeScope, signal?: AbortSignal) {
    const s = this.snap(scope);
    if (this.forceDemo) return this.demo((m) => m.getMockCompareRuns(input, s.orgId, s.projectId));
    const body = {
      org_id: s.orgId,
      project_id: s.projectId,
      run_ids: input.runIds,
      keys: input.keys ?? [],
      x: input.x ?? "step",
      points: input.points ?? 300,
    };
    return this.post<T.RunCompareResponse>("/api/v1/tracking/compare", body, { signal, timeoutMs: TIMEOUT.fanout });
  }
  updateRunSharing(runId: string, patch: T.RunSharingPatch, scope = this.activeScope, signal?: AbortSignal) {
    const s = this.snap(scope);
    if (this.forceDemo) return this.demo((m) => m.updateMockRunSharing(runId, patch, s.orgId, s.projectId));
    return this.send<T.RunCollaborationOverlay>(
      "PATCH",
      this.scope(`/api/v1/collaboration/runs/${enc(runId)}`, s),
      patch,
      { signal },
    );
  }
  async listExperiments(
    options: { kind?: T.ExperimentKind; subject?: string; visibility?: string } = {},
    scope = this.activeScope,
    signal?: AbortSignal,
  ) {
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
  createExperiment(input: T.ExperimentCreateInput, scope = this.activeScope, signal?: AbortSignal) {
    const s = this.snap(scope);
    if (this.forceDemo) return this.demo((m) => m.createMockExperiment(input, s.orgId, s.projectId));
    return this.scopedSend<T.ExperimentRecord>(
      "POST",
      "/api/v1/collaboration/experiments",
      input as unknown as Record<string, unknown>,
      s,
      { signal },
    );
  }
  updateExperiment(expId: string, patch: T.ExperimentUpdatePatch, scope = this.activeScope, signal?: AbortSignal) {
    const s = this.snap(scope);
    if (this.forceDemo) return this.demoOr("Experiment not found", (m) => m.updateMockExperiment(expId, patch));
    return this.send<T.ExperimentRecord>(
      "PATCH",
      this.scope(`/api/v1/collaboration/experiments/${enc(expId)}`, s),
      patch,
      { signal },
    );
  }
  async deleteExperiment(expId: string, scope = this.activeScope, signal?: AbortSignal): Promise<void> {
    const s = this.snap(scope);
    if (this.forceDemo) {
      await this.demoOr("Experiment not found", (m) => (m.deleteMockExperiment(expId) ? true : undefined));
      return;
    }
    await this.requestEmpty(this.scope(`/api/v1/collaboration/experiments/${enc(expId)}`, s), {
      method: "DELETE",
      signal,
    });
  }
  getExperimentLeaderboard(expId: string, scope = this.activeScope, signal?: AbortSignal) {
    if (this.forceDemo) return this.demoOr("Experiment not found", (m) => m.getMockExperimentLeaderboard(expId));
    return this.scopedGet<T.ExperimentLeaderboardResponse>(
      `/api/v1/collaboration/experiments/${enc(expId)}/leaderboard`,
      {},
      scope,
      signal,
      TIMEOUT.fanout,
    );
  }
  getCollaborationFeed(limit = 30, scope = this.activeScope, signal?: AbortSignal) {
    const s = this.snap(scope);
    if (this.forceDemo) return this.demo((m) => m.getMockCollaborationFeed(limit, s.orgId, s.projectId));
    return this.scopedGet<T.CollaborationFeedResponse>("/api/v1/collaboration/feed", { limit }, s, signal);
  }
  async listNotes(targetType: "run" | "experiment", targetId: string, scope = this.activeScope, signal?: AbortSignal) {
    if (this.forceDemo) {
      return this.demo((m) =>
        m.cloneMock(m.mockNotes).filter((n) => n.target_type === targetType && n.target_id === targetId),
      );
    }
    const q = { target_type: targetType, target_id: targetId };
    return (await this.scopedGet<{ notes: T.CollaborationNote[] }>("/api/v1/collaboration/notes", q, scope, signal))
      .notes;
  }
  createNote(input: T.CollaborationNoteInput, scope = this.activeScope, signal?: AbortSignal) {
    const s = this.snap(scope);
    if (this.forceDemo) return this.demo((m) => m.createMockNote(input, s.orgId, s.projectId));
    return this.scopedSend<T.CollaborationNote>(
      "POST",
      "/api/v1/collaboration/notes",
      input as unknown as Record<string, unknown>,
      s,
      { signal },
    );
  }
  async deleteNote(noteId: string, scope = this.activeScope, signal?: AbortSignal): Promise<void> {
    const s = this.snap(scope);
    if (this.forceDemo) {
      await this.demoOr("Note not found", (m) => (m.deleteMockNote(noteId) ? true : undefined));
      return;
    }
    await this.requestEmpty(this.scope(`/api/v1/collaboration/notes/${enc(noteId)}`, s), { method: "DELETE", signal });
  }

  // ---- EasyDeL Workflows, Evaluations & Inference Deployments ----

  private wfSend<R>(
    method: "POST" | "PATCH",
    path: string,
    body: unknown,
    scope: AuthScope,
    signal?: AbortSignal,
    idempotency?: string,
  ) {
    return this.scopedSend<R>(method, path, body as Record<string, unknown>, scope, {
      signal,
      timeoutMs: TIMEOUT.track,
      ...(idempotency ? { idempotency } : {}),
    });
  }
  private inf<R>(
    method: "POST" | "PATCH" | "DELETE",
    path: string,
    verb: string,
    body?: unknown,
    signal?: AbortSignal,
  ) {
    return this.live(`Demo mode cannot ${verb}`, 400, () =>
      this.send<R>(method, path, body, { signal, timeoutMs: TIMEOUT.track }),
    );
  }

  getEasyDeLCatalog = (signal?: AbortSignal) =>
    this.forceDemo
      ? this.demo((m) => m.demoEasyDeLCatalog())
      : this.get<T.EasyDeLCatalogResponse>("/easydel/catalog", signal, TIMEOUT.track);
  getEasyDeLTrainerSchema = (id: string, signal?: AbortSignal) =>
    this.forceDemo
      ? this.demo((m) => m.demoEasyDeLTrainerSchema(id))
      : this.get<T.EasyDeLTrainerSchemaResponse>(`/easydel/trainers/${enc(id)}`, signal, TIMEOUT.track);
  validateEasyDeLWorkflow = (input: T.EasyDeLValidateRequest, scope = this.activeScope, signal?: AbortSignal) =>
    this.forceDemo
      ? this.demo((m) => m.demoValidateEasyDeL(input))
      : this.wfSend<T.EasyDeLValidateResponse>("POST", "/easydel/validate", input, scope, signal);
  renderEasyDeLWorkflow = (input: T.EasyDeLRenderRequest, scope = this.activeScope, signal?: AbortSignal) =>
    this.forceDemo
      ? this.demo((m) => m.demoRenderEasyDeL(input))
      : this.wfSend<T.EasyDeLRenderResponse>("POST", "/easydel/render", input, scope, signal);
  async listWorkflows(options: T.WorkflowListOptions = {}, scope = this.activeScope, signal?: AbortSignal) {
    return this.forceDemo
      ? ({ items: [], total: 0, next_cursor: null } as T.WorkflowListResponse)
      : this.scopedGet<T.WorkflowListResponse>("/workflows", { ...options }, scope, signal);
  }
  createWorkflow(input: T.WorkflowCreateRequest, scope = this.activeScope, signal?: AbortSignal) {
    const s = this.snap(scope);
    return this.forceDemo
      ? this.demo((m) => m.demoCreateWorkflow(input, s))
      : this.wfSend<T.WorkflowCreateResponse>("POST", "/workflows", input, s, signal, "workflow-create");
  }
  getWorkflow = (id: string, scope = this.activeScope, signal?: AbortSignal) =>
    this.live(`Workflow ${id} was not found`, 404, () =>
      this.trackGet<T.WorkflowDetailResponse>(`/workflows/${enc(id)}`, {}, scope, signal),
    );
  updateWorkflow = (id: string, patch: T.WorkflowPatchRequest, scope = this.activeScope, signal?: AbortSignal) =>
    this.live(`Workflow ${id} was not found`, 404, () =>
      this.wfSend<T.WorkflowPatchResponse>("PATCH", `/workflows/${enc(id)}`, patch, scope, signal),
    );
  async deleteWorkflow(id: string, hard = false, scope = this.activeScope, signal?: AbortSignal) {
    if (this.forceDemo) return { workflow_id: id, archived: !hard, deleted: hard } as T.WorkflowDeleteResponse;
    const target = hard ? `/workflows/${enc(id)}?hard=true` : `/workflows/${enc(id)}`;
    return this.request<T.WorkflowDeleteResponse>(this.scope(target, this.snap(scope)), { method: "DELETE", signal });
  }
  async listWorkflowRevisions(id: string, scope = this.activeScope, signal?: AbortSignal) {
    return this.forceDemo
      ? ({ workflow_id: id, revisions: [] } as T.WorkflowRevisionsResponse)
      : this.scopedGet<T.WorkflowRevisionsResponse>(`/workflows/${enc(id)}/revisions`, {}, scope, signal);
  }
  getWorkflowRevision = (id: string, version: number, scope = this.activeScope, signal?: AbortSignal) =>
    this.live(`Revision v${version} was not found`, 404, () =>
      this.scopedGet<T.WorkflowRevisionResponse>(
        `/workflows/${enc(id)}/revisions/${enc(String(version))}`,
        {},
        scope,
        signal,
      ),
    );
  diffWorkflow = (
    id: string,
    options: { from_version?: number; to_version?: number; against?: "fork_parent" } = {},
    scope = this.activeScope,
    signal?: AbortSignal,
  ) =>
    this.forceDemo
      ? this.demo((m) => m.demoDiffWorkflow(options))
      : this.scopedGet<T.WorkflowDiffResponse>(`/workflows/${enc(id)}/diff`, options, scope, signal);
  forkWorkflow = (id: string, input: T.WorkflowForkRequest = {}, scope = this.activeScope, signal?: AbortSignal) =>
    this.live(`Workflow ${id} was not found`, 404, () =>
      this.wfSend<T.WorkflowForkResponse>("POST", `/workflows/${enc(id)}/fork`, input, scope, signal, "workflow-fork"),
    );
  launchWorkflow = (id: string, input: T.WorkflowLaunchRequest = {}, scope = this.activeScope, signal?: AbortSignal) =>
    this.live("Demo mode cannot launch saved workflows", 400, () =>
      this.wfSend<T.WorkflowLaunchResponse>(
        "POST",
        `/workflows/${enc(id)}/launch`,
        input,
        scope,
        signal,
        "workflow-launch",
      ),
    );
  async listWorkflowLaunches(id: string, limit?: number, scope = this.activeScope, signal?: AbortSignal) {
    return this.forceDemo
      ? ({ workflow_id: id, launches: [] } as T.WorkflowLaunchesResponse)
      : this.trackGet<T.WorkflowLaunchesResponse>(`/workflows/${enc(id)}/launches`, { limit }, scope, signal);
  }
  kickoffEvaluation = (input: T.EvalKickoffRequest, scope = this.activeScope, signal?: AbortSignal) =>
    this.live("Demo mode cannot launch evaluation kickoffs", 400, () =>
      this.wfSend<T.EvalKickoffResponse>("POST", "/workflows/eval-kickoff", input, scope, signal, "eval-kickoff"),
    );
  async listEvaluations(options: { limit?: number } = {}, scope = this.activeScope, signal?: AbortSignal) {
    return this.forceDemo
      ? ({ items: [], total: 0 } as T.EvaluationListResponse)
      : this.trackGet<T.EvaluationListResponse>("/evaluations", options, scope, signal);
  }
  async listInferenceDeployments(scope: AuthScope | null = this.activeScope, signal?: AbortSignal) {
    if (this.forceDemo) return [] as T.InferenceDeploymentListItem[];
    const path = scope === null ? "/inference/deployments" : this.scope("/inference/deployments", this.snap(scope));
    return this.get<T.InferenceDeploymentListItem[]>(path, signal, TIMEOUT.track);
  }
  getInferenceDeployment = (id: string, decisionsLimit = 50, signal?: AbortSignal) =>
    this.live(`Inference deployment ${id} was not found`, 404, () =>
      this.get<T.InferenceDeploymentDetailResponse>(
        `/inference/deployments/${enc(id)}?decisions_limit=${enc(String(decisionsLimit))}`,
        signal,
        TIMEOUT.track,
      ),
    );
  createInferenceDeployment = (
    input: T.InferenceDeploymentCreateRequest,
    scope = this.activeScope,
    signal?: AbortSignal,
  ) =>
    this.live("Demo mode cannot create inference deployments", 400, () =>
      this.wfSend<T.InferenceDeploymentCreateResponse>(
        "POST",
        "/inference/deployments",
        input,
        scope,
        signal,
        "inference-create",
      ),
    );
  updateInferenceDeployment = (id: string, patch: T.InferenceDeploymentUpdateRequest, signal?: AbortSignal) =>
    this.inf<T.InferenceDeploymentRecord>(
      "PATCH",
      `/inference/deployments/${enc(id)}`,
      "update inference deployments",
      patch,
      signal,
    );
  scaleInferenceDeployment = (id: string, input: T.InferenceDeploymentScaleRequest, signal?: AbortSignal) =>
    this.inf<T.InferenceDeploymentRecord>(
      "POST",
      `/inference/deployments/${enc(id)}/scale`,
      "scale inference deployments",
      input,
      signal,
    );
  pauseInferenceDeployment = (id: string, signal?: AbortSignal) =>
    this.inf<T.InferenceDeploymentRecord>(
      "POST",
      `/inference/deployments/${enc(id)}/pause`,
      "pause inference deployments",
      undefined,
      signal,
    );
  resumeInferenceDeployment = (id: string, signal?: AbortSignal) =>
    this.inf<T.InferenceDeploymentRecord>(
      "POST",
      `/inference/deployments/${enc(id)}/resume`,
      "resume inference deployments",
      undefined,
      signal,
    );
  async deleteInferenceDeployment(id: string, signal?: AbortSignal): Promise<void> {
    await this.inf("DELETE", `/inference/deployments/${enc(id)}`, "delete inference deployments", undefined, signal);
  }
  revealInferenceApiKey = (id: string, signal?: AbortSignal) =>
    this.inf<T.InferenceApiKeyResponse>(
      "POST",
      `/inference/deployments/${enc(id)}/api-key/reveal`,
      "reveal inference API keys",
      undefined,
      signal,
    );
  rotateInferenceApiKey = (id: string, apiKey?: string, signal?: AbortSignal) =>
    this.inf<T.InferenceApiKeyResponse>(
      "POST",
      `/inference/deployments/${enc(id)}/api-key/rotate`,
      "rotate inference API keys",
      apiKey ? { api_key: apiKey } : {},
      signal,
    );
  drainInferenceReplica = (
    id: string,
    replicaId: string,
    reason = "operator requested graceful drain",
    signal?: AbortSignal,
  ) =>
    this.inf<T.InferenceReplicaRecord>(
      "POST",
      `/inference/deployments/${enc(id)}/replicas/${enc(replicaId)}/drain`,
      "drain inference replicas",
      { reason },
      signal,
    );
}

export const apiClient = new EyvanApiClient();
