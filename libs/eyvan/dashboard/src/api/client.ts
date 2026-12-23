// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  apiAuthHeaders,
  configuredScope,
  invalidateRefusedLocalCredential,
  isDemoMode,
  isOidcConfigured,
  isTeamMode,
  isTeamSession,
  rejectSession,
  type AuthScope,
} from "../auth/oidc";
import { normalizeCrossRegionTransferPolicy } from "../lib/crossRegionPolicy";
import { EventStreamHttpError, followEventStream, type StreamEvent } from "../lib/eventStream";
import { formatDurationSeconds } from "../lib/format";
import { cellFailed, cellFailureSummary, eventSeverity, isSystemLabel } from "../lib/status";
import type * as T from "../types";

type MockModule = typeof import("./mockData");
type Sig = AbortSignal;
export type ReservationSpec = {
  org_id: string;
  project_id: string;
  workload_id: string;
  expected_generation: number;
  pool_id: string;
  cell_ids: string[];
  starts_at: string;
  ends_at: string;
  deadline: string;
  grace_seconds: number;
  cold_start_seconds: number;
  best_effort: boolean;
  reason: string;
};
export type ReservationRow = Omit<ReservationSpec, "expected_generation" | "reason"> & {
  generation: number;
  owner: string;
  template_fingerprint: string;
  status: string;
  revision: number;
};
export type Reservation = ReservationRow & { reservation_id: string };
type Dict = T.AnyMap;
type QueryMap = Record<string, string | number | boolean | undefined>;
type CookieAuth = { teamCookieOnly?: boolean; oidcCookieOnly?: boolean };
type SendOpts = CookieAuth & { signal?: Sig; timeoutMs?: number; idempotency?: string | boolean };
type ApiRequestInit = RequestInit & CookieAuth;
type InfRec = T.InferenceDeploymentRecord;
type InfKey = T.InferenceApiKeyResponse;
type RunOptKey = {
  [K in keyof MockModule]: MockModule[K] extends (r: T.RunDetail, o?: never) => unknown
    ? NonNullable<Parameters<MockModule[K]>[1]> extends object
      ? K
      : never
    : never;
}[keyof MockModule];
type RunItemKey = "getMockRunRollout" | "getMockRunCompletion";
type RunOpt<K extends RunOptKey> = NonNullable<Parameters<MockModule[K]>[1]>;
type RunRet<K extends RunOptKey | RunItemKey> = NonNullable<ReturnType<MockModule[K]>>;
type RawResources = Record<"cpu" | "memory_gib" | "gpu" | "tpu", number> & { custom: Record<string, number> };
type RawWorkload = T.OrgScope &
  T.Timestamps &
  Record<"id" | "state" | "created_by", string> &
  Partial<Record<"lease_id" | "checkpoint_uri" | "scheduling_reason" | "failure_reason", string | null>> &
  Partial<Record<"service_endpoint" | "reclaim_deadline_at" | "reclaim_requested_by", string | null>> &
  Partial<Record<"preemption_count" | "capacity_loss_count" | "generation", number>> & {
    attempt: number;
    reclaim_policy?: T.ReclaimPolicy | null;
    parent_workload_id?: string | null;
    depends_on?: string[];
    spec: Partial<Record<"cell_group_count" | "worker_count", number>> & {
      name: string;
      execution: { kind: "command"; command: string } | { kind: "callable"; artifact_uri: string };
      gang: { replicas: number; per_replica: RawResources; required_topology: T.StrMap };
      metadata: T.StrMap;
      priority_band: T.PriorityBand;
      accelerator_type?: string;
      checkpoint_grace_seconds?: number | null;
      reclaim_policy?: T.ReclaimPolicy | null;
      required_labels?: T.StrMap;
      environment?: T.StrMap;
      secret_mounts?: T.StrMap;
      estimated_duration_seconds?: number;
      checkpointable?: boolean;
      checkpoint_hook?: string | null;
      checkpoint_output_uri?: string | null;
      max_retries?: number;
      max_failure_retries?: number;
      max_preemption_retries?: number;
      intra_band_priority?: number;
      can_submit_children?: boolean;
      dependencies?: string[];
      named_assets?: string[];
      setup?: Dict | null;
      tpu_chips?: Dict | null;
      workspace?: Dict | null;
      cross_region_transfer_policy?: string | null;
    };
  };
type RawCell = Record<"id" | "provider" | "region" | "state", string> &
  Partial<Record<"provider_project" | "zone" | "accelerator_type" | "capacity_class" | "last_heartbeat_at", string>> &
  Partial<Record<"provider_account" | "unavailable_reason" | "unavailable_detail" | "pool_id", string | null>> &
  Partial<Record<"active_workloads" | "observed_tpu_vms" | "worker_count", number | null>> & {
    capacity: RawResources;
    allocated?: RawResources | null;
    active_projects?: string[] | null;
    topology?: T.StrMap;
    availability?: { cooldown_until?: string | null; consecutive_failures?: number; interruptions?: number };
  };
type RawLease = Record<"id" | "workload_id" | "project_id" | "cell_id" | "state" | "expires_at", string> & {
  org_id?: string;
  resources: { replicas: number; per_replica: RawResources };
  hourly_cost: number;
};
type RawBudget = T.OrgScope &
  Record<"spent" | "limit", number> & {
    period: string;
    hard_limit: boolean;
    alert_thresholds?: number[];
    accelerator_hour_limits: Record<string, number>;
  };
type RawEvent = Record<"id" | "timestamp" | "actor" | "entity_type" | "entity_id" | "action", string> & {
  sequence: number;
  previous_state?: string;
  new_state?: string;
  payload?: Dict;
};
type RawLogRecord = { message: string; stream?: string; timestamp?: string | null; rank?: number };
export type WorkloadFilters = { search?: string; status?: string; priority?: string };

// Approval requires an interactive cookie even on planes that allow local credentials.
const inferenceApprovalAuth = (): CookieAuth =>
  isOidcConfigured() && !isTeamSession() ? { oidcCookieOnly: true } : { teamCookieOnly: true };

const enc = encodeURIComponent;
const fill = (tpl: string, ...a: (string | number)[]) =>
  a.reduce<string>((s, v) => s.replace("{}", () => enc(String(v))), tpl);
const toCamel = (s: string) => s.replace(/_([a-z])/g, (_, c: string) => c.toUpperCase());
const toSnake = (s: string) => s.replace(/[A-Z]/g, (c) => `_${c.toLowerCase()}`);
const kv = <V extends string>(s: string) =>
  Object.fromEntries(s.split(" ").map((p) => p.split(":"))) as Record<string, V>;
const fromSnake = <R>(src: object, keys: string, fn?: (v: unknown) => unknown): R => {
  const rec = src as Dict;
  return Object.fromEntries(keys.split(" ").map((k) => [toCamel(k), fn ? fn(rec[k]) : rec[k]])) as R;
};
const optSnake = <R>(src: object, keys: string): R => fromSnake<R>(src, keys, (v) => v ?? undefined);
const strList = (v: unknown) => (Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : []);
const optStr = (v: unknown) => (typeof v === "string" && v ? v : null);
const nonEmpty = <V extends string[] | undefined>(v: V) => (v?.length ? v : undefined);
const sumBy = <X>(arr: X[], f: (x: X) => number) => arr.reduce((a, x) => a + f(x), 0);
const byTimeDesc = (ta: string, tb: string, tie: () => number) => {
  const d = Date.parse(tb) - Date.parse(ta);
  return Number.isFinite(d) && d !== 0 ? d : tie();
};
const withDef = (o: object, d: QueryMap = {}): QueryMap => {
  const out: QueryMap = { ...d };
  for (const [k, v] of Object.entries(o)) if (v !== undefined) out[toSnake(k)] = v as QueryMap[string];
  return out;
};
const spliceOne = <X>(arr: X[], pred: (x: X) => boolean) => {
  const i = arr.findIndex(pred);
  return i < 0 ? undefined : arr.splice(i, 1)[0];
};
const R50 = { limit: 50, offset: 0, include_replayed: false };

export function formatErrorDetail(detail: unknown): string {
  if (detail === undefined || detail === null || detail === "") return "";
  if (typeof detail === "string") return `: ${detail}`;
  if (!Array.isArray(detail)) return `: ${JSON.stringify(detail)}`;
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
  let buf = "";
  const emit = (final: boolean) => {
    const lines = buf.split("\n");
    buf = final ? "" : (lines.pop() ?? "");
    for (const raw of lines) if (raw.trim()) onLine(raw.trim());
  };
  const reader = response.body?.getReader();
  if (!reader) {
    buf = await response.text();
    emit(true);
    return;
  }
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      emit(false);
    }
    buf += decoder.decode();
    emit(true);
  } catch (err) {
    void reader.cancel().catch(() => undefined);
    throw err;
  }
}

export function parseAssistantStreamEvent(line: string): T.AssistantStreamEvent {
  try {
    const p = JSON.parse(line) as { type?: unknown } | null;
    if (p && typeof p === "object" && typeof p.type === "string") return p as T.AssistantStreamEvent;
  } catch {
    /* fall through */
  }
  throw new ApiError("The assistant sent an unreadable update");
}

const WORKLOAD_STATES = kv<T.WorkloadStatus>(
  "pending:queued admitted:planning leased:provisioning dispatching:provisioning running:running checkpointing:checkpointing cancelling:preempting succeeded:completed failed:failed cancelled:cancelled",
);
const CELL_STATES = kv<T.Cell["status"]>(
  "ready:healthy registering:starting unavailable:unavailable draining:draining deleting:deleting",
);
export const workloadStatus = (value: string): T.WorkloadStatus => WORKLOAD_STATES[value] ?? "queued";
export const cellStatus = (s: string): T.Cell["status"] => CELL_STATES[s] ?? "unknown";
const policySummary = (r: string[], c: string[], p: string[], pre: boolean) =>
  `${[r.join(", ") || "all regions", c.join(", ") || "all capacity classes", p.join(", ") || "all providers"].join("; ")}; preemption ${pre ? "enabled" : "disabled"}`;

/** A plain command on fleet pools is all the submit form can recreate; launches keep their link to what made them. */
function resubmitSource(raw: RawWorkload): T.ResubmitSource | undefined {
  const { spec } = raw;
  const { eyvan_pool: pool, eyvan_pool_alternates: alternates } = spec.required_labels ?? {};
  if (
    spec.execution.kind !== "command" ||
    !pool ||
    spec.estimated_duration_seconds === undefined ||
    raw.parent_workload_id ||
    raw.depends_on?.length ||
    spec.gang.replicas !== 1 ||
    (spec.cell_group_count ?? 1) !== 1 ||
    Object.keys(spec.metadata).some((key) => key.startsWith("eyvan."))
  )
    return undefined;
  return {
    poolIds: [pool, ...(alternates ?? "").split(",")].map((id) => id.trim()).filter(Boolean),
    form: {
      name: spec.name,
      command: spec.execution.command,
      pods: spec.worker_count ?? 1,
      priority: spec.priority_band,
      estimatedDurationSeconds: spec.estimated_duration_seconds,
      checkpointable: spec.checkpointable ?? false,
      checkpointHook: spec.checkpoint_hook ?? undefined,
      checkpointUri: spec.checkpoint_output_uri ?? undefined,
      environment: spec.environment ?? {},
      labels: Object.fromEntries(Object.entries(spec.metadata).filter(([key]) => !isSystemLabel(key))),
    },
    hidden: {
      maxRetries: spec.max_retries,
      maxFailureRetries: spec.max_failure_retries,
      maxPreemptionRetries: spec.max_preemption_retries,
      checkpointGraceSeconds: spec.checkpoint_grace_seconds ?? undefined,
      reclaimPolicy: spec.reclaim_policy ?? undefined,
      intraBandPriority: spec.intra_band_priority,
      canSubmitChildren: spec.can_submit_children,
      secretMounts: spec.secret_mounts,
      dependencies: spec.dependencies,
      namedAssets: spec.named_assets,
      setup: spec.setup ?? undefined,
      tpuChips: spec.tpu_chips,
      workspace: spec.workspace,
      crossRegionTransferPolicy: spec.cross_region_transfer_policy,
    },
  };
}

function mapWorkload(raw: RawWorkload): T.WorkloadDetail {
  const { spec } = raw;
  const res = spec.gang.per_replica;
  const acceleratorKind = res.tpu ? "tpu" : res.gpu ? "gpu" : undefined;
  const n = (v?: number) => (typeof v === "number" ? v : 1);
  return {
    ...optSnake<Partial<T.WorkloadDetail>>(
      raw,
      "preemption_count capacity_loss_count checkpoint_uri lease_id failure_reason service_endpoint reclaim_deadline_at reclaim_requested_by",
    ),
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
      slices: n(spec.cell_group_count) * n(spec.worker_count),
      topology: Object.values(spec.gang.required_topology).join(", ") || undefined,
    },
    submittedAt: raw.created_at,
    updatedAt: raw.updated_at,
    startedAt: raw.state === "running" ? raw.updated_at : undefined,
    queueReason: raw.scheduling_reason ?? undefined,
    command: spec.execution.kind === "command" ? spec.execution.command : spec.execution.artifact_uri,
    attempt: raw.attempt,
    reclaimPolicy: raw.reclaim_policy ?? spec.reclaim_policy ?? undefined,
    checkpointGraceSeconds:
      typeof spec.checkpoint_grace_seconds === "number" ? spec.checkpoint_grace_seconds : undefined,
    allocation: [],
    timeline: [],
    logs: [],
    labels: spec.metadata,
    resubmit: resubmitSource(raw),
  };
}

const describeResources = (r: RawResources, n: number) => {
  const txt =
    [r.tpu && `${r.tpu} TPU`, r.gpu && `${r.gpu} GPU`, r.cpu && `${r.cpu} CPU`].filter(Boolean).join(", ") ||
    "no reserved resources";
  return n > 1 ? `${n} x ${txt}` : txt;
};
const leaseAllocationState = (s: string): "ready" | "starting" | "draining" =>
  s === "active" ? "ready" : s === "revoking" || s === "released" || s === "expired" ? "draining" : "starting";

const RES_FIELDS = [
  ["CPU", "cpu"],
  ["Memory GiB", "memory_gib"],
  ["TPU", "tpu"],
  ["GPU", "gpu"],
] as const;
const resourceRows = (r: RawResources) =>
  [...RES_FIELDS.map(([n, k]): [string, number] => [n, r[k]]), ...Object.entries(r.custom ?? {})]
    .filter(([, t]) => t > 0)
    .map(([name, total]) => ({ name, total }));
const resourceAmountByName = (r: RawResources, name: string): number => {
  const f = RES_FIELDS.find(([n]) => n === name);
  return f ? (r[f[1]] ?? 0) : (r.custom?.[name] ?? 0);
};
const describeTopology = (t?: T.StrMap) =>
  Object.entries(t ?? {})
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([k, v]) => `${k}=${v}`)
    .join(", ") || "Unspecified";

const mapPolicy = (p: T.ApiPolicyRecord): T.SchedulingPolicy => ({
  ...fromSnake<Pick<T.SchedulingPolicy, "preemptionEnabled" | "updatedAt">>(p, "preemption_enabled updated_at"),
  id: `${p.org_id}/${p.project_id}`,
  name: `Placement policy (${p.project_id})`,
  scope: p.project_id,
  type: "placement",
  summary: policySummary(p.allowed_regions, p.allowed_capacity_classes, p.allowed_providers, p.preemption_enabled),
  crossRegionTransferPolicy: normalizeCrossRegionTransferPolicy(p.cross_region_transfer_policy),
  crossRegionAllowedBuckets: strList(p.cross_region_allowed_buckets),
  crossRegionAllowMultiregion:
    typeof p.cross_region_allow_multiregion === "boolean" ? p.cross_region_allow_multiregion : true,
  configuration: {
    ...fromSnake<NonNullable<T.SchedulingPolicy["configuration"]>>(
      p,
      "allowed_providers allowed_regions allowed_capacity_classes denied_accelerator_types max_priority",
    ),
    allowedSecretReferences: strList(p.allowed_secret_references),
  },
});

const LEASE_STATE = kv<T.CapacityLease["state"]>(
  "pending:activating released:expired expired:expired quarantined:revoking",
);
const mapLease = (l: RawLease, classes: Map<string, T.CapacityLease["class"]>, withOrg: boolean): T.CapacityLease => {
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
    class: classes.get(l.cell_id),
  };
};

const mapBudget = (b: RawBudget, forecast?: number): T.Budget => ({
  ...fromSnake<Pick<T.Budget, "spent" | "limit" | "period">>(b, "spent limit period"),
  id: `${b.org_id}/${b.project_id}`,
  owner: b.project_id,
  scope: "project",
  ...(forecast !== undefined ? { forecast } : {}),
  enforcement: b.hard_limit ? "hard" : "soft",
  alertThresholds: Array.isArray(b.alert_thresholds) ? [...b.alert_thresholds] : undefined,
  acceleratorHourLimits:
    b.accelerator_hour_limits && Object.keys(b.accelerator_hour_limits).length
      ? { ...b.accelerator_hour_limits }
      : undefined,
});

const EVENT_CATS = kv<T.AuditEvent["category"]>(
  "workload:workload cell:capacity lease:capacity policy:policy quota:policy budget:budget",
);
const mapAuditEvent = (e: RawEvent, fixedCategory?: T.AuditEvent["category"]): T.AuditEvent => ({
  ...fromSnake<Pick<T.AuditEvent, "id" | "sequence" | "timestamp" | "action" | "actor">>(
    e,
    "id sequence timestamp action actor",
  ),
  target: e.entity_id,
  category: fixedCategory ?? EVENT_CATS[e.entity_type] ?? "system",
  severity: eventSeverity(e.action),
  detail: `${e.previous_state ?? "new"} -> ${e.new_state ?? "recorded"}`,
});

const LOG_LEVELS = kv<NonNullable<T.LogEntry["level"]>>(
  "TRACE:DEBUG DEBUG:DEBUG INFO:INFO WARN:WARN WARNING:WARN ERROR:ERROR CRITICAL:ERROR FATAL:ERROR",
);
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
  const take = (re: RegExp, ok?: (m: RegExpExecArray) => boolean) => {
    const m = re.exec(rest);
    if (!m || (ok && !ok(m))) return null;
    rest = rest.slice(m[0].length);
    return m;
  };
  const stamp = take(LOG_STAMP_RE, (m) => rest.startsWith("[") === m[0].includes("]"));
  if (stamp) timestamp = `${stamp[1]}T${stamp[2].replace(",", ".")}${stamp[3] ?? "Z"}`;
  const rank = take(/^\[(rank\s+\d+)\]\s+/i);
  if (rank) source = rank[1];
  const lvl = take(LOG_LEVEL_RE);
  if (lvl) level = LOG_LEVELS[lvl[1].toUpperCase()];
  const src = take(/^\[([^\]]+)\]\s+/, (m) => !/^\d{4}-\d{2}-\d{2}/.test(m[1]));
  if (src) source = [source, src[1]].filter(Boolean).join(" · ");
  return { timestamp, level, source, message: rest || line };
}

const mapLogRecord = (rec: RawLogRecord, id: string): T.LogEntry => {
  const p = parseLogLine(rec.message);
  return {
    id,
    timestamp: p.timestamp ?? rec.timestamp ?? undefined,
    level: p.level,
    message: p.message,
    source:
      [typeof rec.rank === "number" ? `rank ${rec.rank}` : undefined, p.source].filter(Boolean).join(" · ") ||
      undefined,
    stream: rec.stream === "stdout" || rec.stream === "stderr" ? rec.stream : "unknown",
  };
};

const HOUR_MS = 3_600_000;
const countOf = (n: number, noun: string) => `${n} ${noun}${n === 1 ? "" : "s"}`;
const endedAt = (w: T.WorkloadSummary) => w.updatedAt ?? w.submittedAt;
export const OUTCOME_WINDOW_DAYS = 7;

/** Workloads that failed in the last 24 hours, newest first. */
export const recentFailures = (workloads: T.WorkloadSummary[], now = Date.now()): T.WorkloadSummary[] =>
  workloads
    .filter((w) => w.status === "failed" && now - Date.parse(endedAt(w)) < 24 * HOUR_MS)
    .sort((a, b) => Date.parse(endedAt(b)) - Date.parse(endedAt(a)));

/** Everything that needs a person: broken cells, stuck and failed workloads, then budgets. */
function overviewAlerts(
  workloads: T.WorkloadSummary[],
  cells: T.Cell[],
  budgets: T.Budget[],
  now: number,
): T.OverviewAlert[] {
  const alerts: T.OverviewAlert[] = [];
  const down = cells.filter(cellFailed);
  if (down.length)
    alerts.push({
      id: "cells-unavailable",
      severity: down.length === cells.length ? "critical" : "warning",
      title: `${down.length} of ${countOf(cells.length, "cell")} unavailable`,
      detail: [...new Set(down.map(cellFailureSummary))].join(" "),
      link: { section: "fleet" },
    });
  const waiting = workloads
    .filter((w) => w.status === "queued" && now - Date.parse(w.submittedAt) >= HOUR_MS)
    .sort((a, b) => Date.parse(a.submittedAt) - Date.parse(b.submittedAt));
  if (waiting.length) {
    const oldest = waiting[0];
    const wait = formatDurationSeconds((now - Date.parse(oldest.submittedAt)) / 1000);
    alerts.push({
      id: "workloads-waiting",
      severity: "warning",
      title: `${countOf(waiting.length, "workload")} waiting${waiting.length > 1 ? ", longest" : ""} ${wait}`,
      detail: oldest.queueReason ?? oldest.name,
      timestamp: oldest.submittedAt,
      link: { section: "workloads", workloadId: oldest.id },
    });
  }
  const failed = recentFailures(workloads, now);
  if (failed.length)
    alerts.push({
      id: "workloads-failed",
      severity: "critical",
      title: `${countOf(failed.length, "workload")} failed in the last 24 hours`,
      detail: failed.length === 1 ? (failed[0].failureReason ?? failed[0].name) : failed.map((w) => w.name).join(", "),
      timestamp: endedAt(failed[0]),
      link: { section: "workloads", ...(failed.length === 1 ? { workloadId: failed[0].id } : {}) },
    });
  for (const b of budgets)
    if (b.forecast !== undefined && b.forecast > b.limit)
      alerts.push({
        id: b.id,
        severity: "warning",
        title: "Budget forecast above limit",
        detail: b.owner,
        link: { section: "budgets" },
      });
  return alerts;
}

export function computeOverview(
  workloads: T.WorkloadSummary[],
  cells: T.Cell[],
  budgets: T.Budget[],
  queueTrend: T.OverviewData["queueTrend"] = [],
): T.OverviewData {
  let queued = 0;
  let running = 0;
  const outcomes = { completed: 0, failed: 0, cancelled: 0 };
  const breakdown = new Map<string, { used: number; total: number; pending: number }>();
  const bump = (name: string) =>
    breakdown.get(name) ?? breakdown.set(name, { used: 0, total: 0, pending: 0 }).get(name)!;
  for (const c of cells)
    for (const r of c.resources) {
      const cur = bump(r.name);
      cur.used += r.used;
      cur.total += r.total;
    }
  const now = Date.now();
  const prios: T.PriorityBand[] = ["production", "interactive", "batch"];
  const qByPrio = Object.fromEntries(prios.map((p) => [p, { count: 0, oldest: now }]));
  for (const w of workloads) {
    const { status, priority, submittedAt, resources: r } = w;
    if (status === "queued") {
      queued += 1;
      qByPrio[priority].count += 1;
      qByPrio[priority].oldest = Math.min(qByPrio[priority].oldest, Date.parse(submittedAt));
    } else if (status === "running") running += 1;
    else if (status === "completed" || status === "failed" || status === "cancelled") {
      if (now - Date.parse(endedAt(w)) < OUTCOME_WINDOW_DAYS * 24 * HOUR_MS) outcomes[status] += 1;
    }
    if (status === "queued" || status === "planning") {
      bump("CPU").pending += r.cpu * r.replicas;
      bump("Memory GiB").pending += r.memoryGb * r.replicas;
      bump(r.acceleratorKind === "gpu" ? "GPU" : "TPU").pending += (r.acceleratorCount ?? 0) * r.replicas;
    }
  }
  const finished = outcomes.completed + outcomes.failed;
  return {
    queued,
    running,
    queueTrend,
    fleetUtilization: cells.length ? Math.round(sumBy(cells, (c) => c.utilization) / cells.length) : 0,
    monthlySpend: sumBy(budgets, (b) => b.spent),
    monthlyBudget: sumBy(budgets, (b) => b.limit),
    successRate: finished ? (outcomes.completed / finished) * 100 : undefined,
    outcomes,
    priorityQueue: prios.map((priority) => {
      const { count, oldest } = qByPrio[priority];
      return { priority, count, oldestMinutes: count ? Math.max(0, Math.floor((now - oldest) / 60_000)) : 0 };
    }),
    fleetBreakdown: [...breakdown].map(([resource, values]) => ({ resource, ...values })),
    alerts: overviewAlerts(workloads, cells, budgets, now),
  };
}

const TO = { ctrl: 3_500, worker: 5_000, track: 15_000, fanout: 30_000, prov: 45_000, media: 120_000 } as const;

function appendQuery(path: string, params?: QueryMap): string {
  if (!params) return path;
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== "") q.set(k, String(v));
  const qs = q.toString();
  return qs ? `${path}${path.includes("?") ? "&" : "?"}${qs}` : path;
}

function isDevicePage(page: unknown, points: number): page is T.WorkloadDeviceMetrics {
  const record = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
  const text = (v: unknown) => typeof v === "string";
  const reading = (v: unknown) => v === null || Number.isFinite(v);
  if (!record(page) || !Array.isArray(page.devices)) return false;
  return (
    text(page.workload_id) &&
    Number.isSafeInteger(page.attempt) &&
    text(page.as_of) &&
    (page.state === "available" || page.state === "partial" || page.state === "unavailable") &&
    (page.reason === null || text(page.reason)) &&
    (page.latest_at === null || text(page.latest_at)) &&
    Number.isFinite(page.window_s) &&
    Number.isFinite(page.bucket_s) &&
    (page.next_offset === null || Number.isSafeInteger(page.next_offset)) &&
    page.devices.every((device: unknown) => {
      if (!record(device) || !record(device.latest) || !record(device.reasons) || !Array.isArray(device.series))
        return false;
      const { latest } = device;
      return (
        [device.cell_id, device.host_id, device.device_id, device.platform, device.source].every(text) &&
        (device.latest_at === null || text(device.latest_at)) &&
        typeof device.stale === "boolean" &&
        [latest.available, latest.throttled].every((v) => v === null || typeof v === "boolean") &&
        [
          latest.hbm_used_bytes,
          latest.hbm_total_bytes,
          latest.duty_cycle_percent,
          latest.power_watts,
          latest.temperature_celsius,
          latest.errors,
        ].every(reading) &&
        Object.values(device.reasons).every(text) &&
        device.series.length <= points &&
        device.series.every(
          (p: unknown) =>
            p === null ||
            (record(p) &&
              Number.isSafeInteger(p.samples) &&
              reading(p.duty_cycle_percent) &&
              reading(p.hbm_used_bytes)),
        )
      );
    })
  );
}

export class EyvanApiClient {
  private cur: AuthScope;
  constructor(
    private readonly baseUrl = "/api/v1",
    readonly forceDemo = isDemoMode(),
    initialScope: AuthScope = configuredScope(),
  ) {
    this.cur = { ...initialScope };
  }
  getScope = (): AuthScope => ({ ...this.cur });
  setScope(scope: AuthScope): void {
    if (!scope.orgId || !scope.projectId) throw new Error("dashboard scope requires an organization and project");
    this.cur = { ...scope };
  }

  private mock = () => import("./mockData");
  private demo = async <R>(fn: (m: MockModule) => R): Promise<Awaited<R>> => await fn(await this.mock());
  private demoClone = <R>(pick: (m: MockModule) => R) => this.demo((m) => m.cloneMock(pick(m)));
  private async demoOr<R>(nf: string, fn: (m: MockModule) => R | null | undefined, clone = false): Promise<R> {
    const m = await this.mock();
    const val = fn(m);
    if (val == null) throw new ApiError(nf, 404);
    return clone ? m.cloneMock(val) : val;
  }
  private async demoRunOr<R>(
    id: string,
    fn: (m: MockModule, r: T.RunDetail) => R | null | undefined,
    nf = "Not found",
  ) {
    const [m, run] = await Promise.all([this.mock(), this.demoOr("Run not found", (x) => x.getMockRun(id))]);
    const val = fn(m, run);
    if (val == null) throw new ApiError(nf, 404);
    return val;
  }
  private live = <R>(msg: string, st: number | undefined, fn: () => Promise<R>): Promise<R> =>
    this.forceDemo ? Promise.reject(new ApiError(msg, st)) : fn();
  private cleanPath = (p: string) => p.replace(/^\/api\/v1/, "");
  private snap = (s: AuthScope = this.cur): AuthScope => ({ orgId: s.orgId, projectId: s.projectId });
  private scope = (p: string, s: AuthScope) =>
    `${p}${p.includes("?") ? "&" : "?"}org_id=${enc(s.orgId)}&project_id=${enc(s.projectId)}`;
  private assertScope(raw: T.OrgScope, s: AuthScope, label: string) {
    if (raw.org_id !== s.orgId || raw.project_id !== s.projectId)
      throw new ApiError(`${label} mutation returned a resource outside the immutable requested scope`, 409);
  }
  private onUnauthorized(d: string) {
    rejectSession();
    invalidateRefusedLocalCredential(d);
  }
  private reachError = (e: unknown) =>
    new ApiError(e instanceof Error ? `Unable to reach Eyvan API: ${e.message}` : "Unable to reach Eyvan API");
  private request = <R>(p: string, init: ApiRequestInit = {}, ms: number = TO.ctrl) =>
    this.requestBody(this.cleanPath(p), init, ms, async (r) => (await r.json()) as R);
  private requestEmpty = (p: string, init: RequestInit = {}, ms: number = TO.ctrl) =>
    this.requestBody(this.cleanPath(p), init, ms, async () => undefined);
  private get = <R>(p: string, signal?: Sig, ms?: number) => this.request<R>(p, { signal }, ms);
  private liveList = async <R>(p: string, key: string, sig?: Sig): Promise<R[]> =>
    this.forceDemo ? [] : (await this.get<Record<string, R[]>>(p, sig))[key];
  private demoGet =
    <R>(p: string, fn: (m: MockModule) => R, ms?: number) =>
    (sig?: Sig): Promise<Awaited<R>> =>
      this.forceDemo ? this.demo(fn) : this.get<Awaited<R>>(p, sig, ms);
  private async optGet<R>(p: string, ignore: number[], sig?: Sig): Promise<R | null> {
    try {
      return await this.get<R>(p, sig);
    } catch (e) {
      if (e instanceof ApiError && ignore.includes(e.status ?? 0)) return null;
      throw e;
    }
  }
  private send<R>(method: "POST" | "PUT" | "PATCH" | "DELETE", p: string, body?: unknown, o: SendOpts = {}) {
    const idemp = o.idempotency;
    const key = idemp
      ? (globalThis.crypto?.randomUUID?.() ?? `${typeof idemp === "string" ? idemp : "dashboard"}-${Date.now()}`)
      : undefined;
    return this.request<R>(
      p,
      {
        method,
        headers: key ? { "Idempotency-Key": key } : undefined,
        ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
        signal: o.signal,
        teamCookieOnly: o.teamCookieOnly,
        oidcCookieOnly: o.oidcCookieOnly,
      },
      o.timeoutMs,
    );
  }
  private post = <R>(p: string, b?: unknown, o?: SendOpts) => this.send<R>("POST", p, b, o);
  private put = <R>(p: string, b?: unknown, o?: SendOpts) => this.send<R>("PUT", p, b, o);
  private patch = <R>(p: string, b?: unknown, o?: SendOpts) => this.send<R>("PATCH", p, b, o);
  private del = <R>(p: string, o?: SendOpts) => this.send<R>("DELETE", p, undefined, o);
  private scopedSend<R>(m: "POST" | "PATCH", p: string, input: unknown, scope: AuthScope, o?: SendOpts) {
    const s = this.snap(scope);
    const b = input as { org_id?: string; project_id?: string } & Dict;
    return this.send<R>(m, p, { org_id: b.org_id ?? s.orgId, project_id: b.project_id ?? s.projectId, ...b }, o);
  }
  private scopedGet = <R>(p: string, s: AuthScope, sig?: Sig, q?: QueryMap, ms?: number) =>
    this.get<R>(this.scope(appendQuery(p, q), this.snap(s)), sig, ms);
  private trackGet = <R>(p: string, s: AuthScope, sig?: Sig, q?: QueryMap) => this.scopedGet<R>(p, s, sig, q, TO.track);
  private scopedDemo =
    <R>(p: string, pick: (m: MockModule) => R) =>
    (s = this.cur, sig?: Sig) =>
      this.forceDemo ? this.demoClone(pick) : this.scopedGet<R>(p, s, sig);
  private scopedPost =
    <I, R>(
      p: string,
      demoFn: (m: MockModule, i: I, o: string, pr: string) => R,
      o?: Omit<SendOpts, "signal"> & { body?: (i: I) => unknown },
    ) =>
    (i: I, scope = this.cur, signal?: Sig): Promise<Awaited<R>> => {
      const s = this.snap(scope);
      return this.forceDemo
        ? this.demo((m) => demoFn(m, i, s.orgId, s.projectId))
        : this.scopedSend<Awaited<R>>("POST", p, o?.body ? o.body(i) : i, s, { ...o, signal });
    };
  private runOp =
    <K extends RunOptKey>(tpl: string, key: K, def: QueryMap = {}, nf?: string) =>
    (runId: string, o = {} as RunOpt<K>, s = this.cur, sig?: Sig) =>
      this.forceDemo
        ? this.demoRunOr(runId, (m, r) => (m[key] as (r: T.RunDetail, o: unknown) => RunRet<K> | undefined)(r, o), nf)
        : this.trackGet<RunRet<K>>(fill(tpl, runId), s, sig, withDef(o, def));
  private runItem =
    <K extends RunItemKey>(tpl: string, key: K, nf: string) =>
    (runId: string, id: string, s = this.cur, sig?: Sig) =>
      this.forceDemo
        ? this.demoRunOr(runId, (m, r) => m[key](r, id) as RunRet<K> | undefined, nf)
        : this.trackGet<RunRet<K>>(fill(tpl, runId, id), s, sig);
  private scopedDel =
    (tpl: string, nf: string, demoDel: (m: MockModule, id: string) => boolean) =>
    async (id: string, s = this.cur, signal?: Sig) => {
      const sn = this.snap(s);
      if (this.forceDemo) {
        await this.demoOr(nf, (m) => (demoDel(m, id) ? true : undefined));
        return;
      }
      await this.requestEmpty(this.scope(fill(tpl, id), sn), { method: "DELETE", signal });
    };
  private requestHeaders = (extra?: HeadersInit): HeadersInit => ({
    Accept: "application/json",
    "Content-Type": "application/json",
    ...apiAuthHeaders(),
    ...(extra as T.StrMap | undefined),
  });
  private async refusal(path: string, res: Response): Promise<ApiError> {
    let detail = "";
    try {
      detail = formatErrorDetail(((await res.json()) as { detail?: unknown }).detail);
    } catch {
      /* non-JSON */
    }
    if (res.status === 401 && path.split("/")[1] !== "tracking") this.onUnauthorized(detail);
    return new ApiError(`Eyvan API request failed with ${res.status}${detail}`, res.status);
  }
  private async requestBody<R>(
    path: string,
    { teamCookieOnly, oidcCookieOnly, ...init }: ApiRequestInit,
    ms: number,
    read: (r: Response) => Promise<R>,
  ): Promise<R> {
    const url = `${this.baseUrl}${path}`;
    const cookieOnly = teamCookieOnly || oidcCookieOnly;
    if (
      cookieOnly &&
      ((teamCookieOnly && !isTeamSession()) || new URL(url, location.href).origin !== location.origin)
    ) {
      throw new ApiError(`A same-origin ${teamCookieOnly ? "team" : "OIDC"} session is required`, 403);
    }
    const key = cookieOnly && new Headers(init.headers).get("Idempotency-Key");
    const ctrl = new AbortController();
    const ext = init.signal;
    const cancel = () => ctrl.abort();
    if (ext?.aborted) cancel();
    else ext?.addEventListener("abort", cancel, { once: true });
    const timer = globalThis.setTimeout(cancel, ms);
    try {
      const res = await fetch(url, {
        ...init,
        ...(cookieOnly
          ? {
              mode: "same-origin",
              credentials: "same-origin",
              redirect: "error",
              headers: {
                Accept: "application/json",
                "Content-Type": "application/json",
                ...(key ? { "Idempotency-Key": key } : {}),
              },
            }
          : { headers: this.requestHeaders(init.headers) }),
        signal: ctrl.signal,
      });
      if (!res.ok) throw await this.refusal(path, res);
      return await read(res);
    } catch (err) {
      if (err instanceof ApiError) throw err;
      throw ctrl.signal.aborted ? new ApiError("Eyvan API request timed out") : this.reachError(err);
    } finally {
      ext?.removeEventListener("abort", cancel);
      globalThis.clearTimeout(timer);
    }
  }
  private async runEventStream(
    url: string,
    signal: Sig,
    onEvent: (e: StreamEvent) => void,
    onConnectionChange?: (c: boolean) => void,
  ) {
    try {
      await followEventStream({ url, headers: () => apiAuthHeaders(), signal, onEvent, onConnectionChange });
    } catch (err) {
      if (err instanceof EventStreamHttpError) {
        if (err.status === 401) this.onUnauthorized(err.detail);
        throw new ApiError(err.message, err.status);
      }
      throw err;
    }
  }

  // ---- Attachments, storage, fleet init, team, governance ----

  planAttachment = (i: T.AttachmentInput, signal?: Sig) =>
    this.forceDemo
      ? this.demo((m) => m.cloneMock(m.mockAttachmentPlan(i)))
      : this.post<T.AttachmentPlan>("/api/v1/attachments/plan", i, { signal, timeoutMs: 130_000 });
  startAttachment = (i: T.AttachmentInput) =>
    this.forceDemo ? this.demo((m) => m.createMockAttachment(i)) : this.post<T.AttachmentJob>("/api/v1/attachments", i);
  getAttachment = (id: string, sig?: Sig) =>
    this.forceDemo
      ? this.demoOr("Attachment not found", (m) => m.mockAttachmentJobs.find((c) => c.id === id), true)
      : this.get<T.AttachmentJob>(`/api/v1/attachments/${enc(id)}`, sig);
  listAttachments = (sig?: Sig) =>
    this.forceDemo
      ? this.demoClone((m) => m.mockAttachmentJobs)
      : this.liveList<T.AttachmentJob>("/api/v1/attachments", "jobs", sig);
  listDiscoveredTpus = this.demoGet("/api/v1/attachments/discovered", (m) => m.cloneMock(m.mockDiscoveredTpus));
  setDiscoveryAccounts = async (accounts: string[]): Promise<void> => {
    await this.live("Demo mode cannot change discovery accounts", 400, () =>
      this.put<{ enabled_accounts: string[] }>("/api/v1/attachments/discovery-accounts", {
        enabled_accounts: accounts,
      }),
    );
  };
  getStorageStatus = (sig?: Sig) =>
    this.forceDemo
      ? this.demo((m) => m.demoStorageStatus())
      : this.optGet<T.StorageStatus>("/api/v1/storage/status", [404, 405, 501], sig);
  updateStorageConfig = (input: T.StorageConfigUpdateInput, signal?: Sig) =>
    this.forceDemo
      ? this.demo((m) => m.updateMockStorageConfig(input))
      : this.patch<T.StorageStatus>("/api/v1/storage/config", input, { signal });
  getFleetInitScript = (fleet: string, sig?: Sig) =>
    this.live("Demo mode has no fleet init script", 400, () =>
      this.get<T.FleetInitScriptDocument>(`/api/v1/fleets/${enc(fleet)}/init-script`, sig),
    );
  setFleetInitScript = (fleet: string, script: string, signal?: Sig) =>
    this.live("Demo mode has no fleet to change", 400, () =>
      this.put<T.FleetInitScriptDocument>(
        `/api/v1/fleets/${enc(fleet)}/init-script`,
        { script },
        { signal, idempotency: true },
      ),
    );
  // Account-wide, never include the dashboard's selected org/project.
  getTeamCapacity = (signal: Sig) =>
    this.live("Team capacity requires a live session", 400, () =>
      this.request<T.TeamCapacitySnapshot>("/team/me/capacity", { signal, cache: "no-store" }),
    );
  previewTeamReclaim = (target: T.ReclaimTarget, signal: Sig) =>
    this.live("Team capacity requires a live session", 400, () =>
      this.request<T.ReclaimPreview>(appendQuery("/team/reclaim/plan", target), { signal, cache: "no-store" }),
    );
  issueTeamReclaim = (body: T.ReclaimRequest, key: string, signal: Sig) =>
    this.live("Team capacity requires a live session", 400, () =>
      this.request<T.ReclaimReceipt>("/team/reclaim", {
        method: "POST",
        headers: { "Idempotency-Key": key },
        body: JSON.stringify(body),
        signal,
        cache: "no-store",
      }),
    );
  private grantWrite(path: string, body: unknown, key: string, signal: Sig) {
    return this.live("Local grants require a live session", 400, () =>
      this.request<T.LocalGrantResult>(`/team/local-grants${path}`, {
        method: "POST",
        headers: { "Idempotency-Key": key },
        body: JSON.stringify(body),
        signal,
        teamCookieOnly: true,
      }),
    );
  }
  readonly localGrants = {
    admin: (signal: Sig) =>
      this.live("Local grants require a live session", 400, async () => {
        const session = await this.request<{ subject: string; global_permissions: string[] }>(
          this.scope("/session", this.cur),
          { signal, cache: "no-store", teamCookieOnly: true },
        );
        return session.global_permissions?.includes("manage_fleet") ? session.subject : null;
      }),
    list: (subject: string, signal: Sig) =>
      this.live("Local grants require a live session", 400, () =>
        this.request<{ grants: T.LocalGrant[] }>(`/team/local-grants?subject=${enc(subject)}`, {
          signal,
          cache: "no-store",
          teamCookieOnly: true,
        }),
      ),
    preview: (spec: T.LocalGrantSpec, signal: Sig) =>
      this.live("Local grants require a live session", 400, () =>
        this.post<unknown>("/team/local-grants/preview", spec, { signal, teamCookieOnly: true }),
      ),
    issue: (spec: T.LocalGrantSpec, expected_subject: string, key: string, signal: Sig) =>
      this.grantWrite("", { spec, expected_subject }, key, signal),
    revoke: (grant: T.LocalGrant, expected_subject: string, key: string, signal: Sig) =>
      this.grantWrite(`/${enc(grant.id)}/revoke`, { expected_revision: grant.revision, expected_subject }, key, signal),
  };
  private reservationWrite(path: string, body: unknown, key: string, signal: Sig) {
    return this.live("Reservations require a live session", 400, () =>
      this.request<Reservation & { replayed: boolean }>(`/team/reservations${path}`, {
        method: "POST",
        headers: { "Idempotency-Key": key },
        body: JSON.stringify(body),
        signal,
        teamCookieOnly: true,
      }),
    );
  }
  readonly reservations = {
    admin: this.localGrants.admin,
    /** Only what the plane can book: pending workloads and ready cells, read fresh for their exact generation and pool. */
    choices: (s: AuthScope, signal?: Sig) =>
      this.live("Reservations require a live session", 400, async () => {
        const [workloads, cells] = await Promise.all([
          this.get<RawWorkload[]>(this.scope("/workloads", s), signal),
          this.get<RawCell[]>("/cells", signal),
        ]);
        return {
          workloads: workloads.flatMap((w) =>
            w.state === "pending" && w.generation !== undefined
              ? [{ id: w.id, name: w.spec.name, generation: w.generation }]
              : [],
          ),
          cells: cells.flatMap((c) => (c.state === "ready" && c.pool_id ? [{ id: c.id, poolId: c.pool_id }] : [])),
        };
      }),
    list: (org_id: string, project_id: string, offset: number, limit: number, signal: Sig) =>
      this.live("Reservations require a live session", 400, () =>
        this.request<{ items: Reservation[]; next_offset: number | null; enabled: boolean }>(
          appendQuery("/team/reservations", { org_id, project_id, offset, limit }),
          { signal, cache: "no-store", teamCookieOnly: true },
        ),
      ),
    preview: (spec: ReservationSpec, signal: Sig) =>
      this.live("Reservations require a live session", 400, () =>
        this.post<ReservationRow & { enabled: boolean }>("/team/reservations/preview", spec, {
          signal,
          teamCookieOnly: true,
        }),
      ),
    create: (
      spec: ReservationSpec,
      expected_subject: string,
      expected_template_fingerprint: string,
      key: string,
      signal: Sig,
    ) =>
      this.reservationWrite(
        "",
        { ...spec, expected_subject, expected_template_fingerprint, confirm: true },
        key,
        signal,
      ),
    cancel: (
      { reservation_id, org_id, project_id, revision }: Reservation,
      expected_subject: string,
      key: string,
      signal: Sig,
    ) =>
      this.reservationWrite(
        `/${enc(reservation_id)}/cancel`,
        { org_id, project_id, expected_subject, expected_revision: revision, confirm: true },
        key,
        signal,
      ),
  };
  listTeamUsers = (sig?: Sig) => this.liveList<T.TeamUser>("/api/v1/team/users", "users", sig);
  getGovernanceSummary = (sig?: Sig): Promise<T.GovernanceSummary | null> =>
    this.forceDemo ? Promise.resolve(null) : this.optGet("/api/v1/governance/summary", [403, 404, 405, 501], sig);
  setTeamUserDisabled = (s: string, off: boolean) =>
    this.post<T.TeamUser>(off ? `/api/v1/team/users/${enc(s)}/disable` : `/api/v1/team/users/${enc(s)}/enable`);
  setTeamUserRules = (s: string, rules: Partial<T.TeamUserRules>) =>
    this.put<T.TeamUser>(`/api/v1/team/users/${enc(s)}/rules`, rules);
  setTeamUserTier = (s: string, tier: T.TeamTier, org_id: string | null, project_id: string | null) =>
    this.put<T.TeamUser>(`/api/v1/team/users/${enc(s)}/tier`, { tier, org_id, project_id });
  listTeamInvites = (sig?: Sig) => this.liveList<T.TeamInvite>("/api/v1/team/invites", "invites", sig);
  createTeamInvite = (i: T.TeamInviteInput) =>
    this.post<T.TeamInviteCreated>("/api/v1/team/invites", {
      ...Object.fromEntries(Object.entries(i).map(([k, v]) => [k, v || undefined])),
      email: i.email,
      subject: i.subject,
    });
  revokeTeamInvite = (id: string) => this.del<T.TeamInvite>(`/api/v1/team/invites/${enc(id)}`);
  listTeamTokens = (sig?: Sig) => this.liveList<T.TeamToken>("/api/v1/team/tokens", "tokens", sig);
  createTeamToken = (name: string, expiresInDays: number | null) =>
    this.post<T.TeamTokenCreated>("/api/v1/team/tokens", { name, expires_in_days: expiresInDays || undefined });
  revokeTeamToken = (id: string) => this.del<T.TeamToken>(`/api/v1/team/tokens/${enc(id)}`);

  // ---- Assistant & Research ----

  getAssistantStatus = async (sig?: Sig): Promise<T.AssistantStatus> =>
    this.forceDemo ? { enabled: false, model: null } : this.get("/api/v1/assistant/status", sig);
  listAssistantProviders = async (sig?: Sig): Promise<T.AssistantProviderList> =>
    this.forceDemo ? { providers: [], can_manage: false } : this.get("/api/v1/assistant/providers", sig);
  createAssistantProvider = (i: T.AssistantProviderInput) =>
    this.post<T.AssistantProvider>("/api/v1/assistant/providers", i);
  updateAssistantProvider = (id: string, c: T.AssistantProviderUpdate) =>
    this.put<T.AssistantProvider>(`/api/v1/assistant/providers/${enc(id)}`, c);
  deleteAssistantProvider = (id: string) => this.del<{ deleted: string }>(`/api/v1/assistant/providers/${enc(id)}`);
  listAssistantPresets = (sig?: Sig) => this.liveList<T.AssistantPreset>("/api/v1/assistant/presets", "presets", sig);
  discoverAssistantModels = async (
    b: T.AssistantModelDiscoveryInput,
    signal?: Sig,
  ): Promise<T.AssistantModelDiscovery> =>
    this.forceDemo
      ? { models: [], source: "suggested", detail: null }
      : this.post("/api/v1/assistant/models/discover", b, { signal, timeoutMs: TO.prov });
  startOpenRouterSignIn = (b: T.OpenRouterSignInInput) =>
    this.post<T.OpenRouterSignInStart>("/api/v1/assistant/oauth/openrouter/start", b);
  assistantChat = (
    messages: T.AssistantMessage[],
    sel?: { provider_id: string; model: string } | null,
    s = this.cur,
    signal?: Sig,
  ) =>
    this.post<T.AssistantTurn>(
      "/api/v1/assistant/chat",
      { messages, org_id: s.orgId, project_id: s.projectId, provider_id: sel?.provider_id, model: sel?.model },
      { signal, timeoutMs: 150_000 },
    );
  async assistantChatStream(
    body: T.AssistantChatStreamInput,
    onEvent: (e: T.AssistantStreamEvent) => void,
    signal?: Sig,
  ) {
    if (this.forceDemo) throw new ApiError("Demo mode has no assistant", 400);
    const path = this.cleanPath("/api/v1/assistant/chat/stream");
    const payload = {
      ...body,
      org_id: body.org_id ?? this.cur.orgId,
      project_id: body.project_id ?? this.cur.projectId,
    };
    let res: Response;
    try {
      res = await fetch(`${this.baseUrl}${path}`, {
        method: "POST",
        headers: this.requestHeaders({ Accept: "application/x-ndjson" }),
        body: JSON.stringify(payload),
        signal,
      });
    } catch (e) {
      if (signal?.aborted) throw e;
      throw this.reachError(e);
    }
    if (!res.ok) throw await this.refusal(path, res);
    try {
      await readNdjsonLines(res, (line) => onEvent(parseAssistantStreamEvent(line)));
    } catch (e) {
      if (signal?.aborted || e instanceof ApiError) throw e;
      throw new ApiError(`The assistant's answer was interrupted${e instanceof Error ? `: ${e.message}` : ""}`);
    }
  }
  listAssistantConversations = (sig?: Sig) =>
    this.liveList<T.AssistantConversationSummary>("/api/v1/assistant/conversations", "conversations", sig);
  getAssistantConversation = (id: string, sig?: Sig) =>
    this.live("Conversation not found", 404, () =>
      this.get<T.AssistantConversation>(`/api/v1/assistant/conversations/${enc(id)}`, sig),
    );
  renameAssistantConversation = (id: string, title: string) =>
    this.put<T.AssistantConversationSummary>(`/api/v1/assistant/conversations/${enc(id)}`, { title });
  deleteAssistantConversation = (id: string) =>
    this.del<{ deleted: string }>(`/api/v1/assistant/conversations/${enc(id)}`);
  getClaudeCodeStatus = this.demoGet("/api/v1/assistant/claude-code/status", (m) => m.demoClaudeCodeStatus(), TO.prov);
  startClaudeCodeLogin = async (): Promise<T.ClaudeCodeLoginStart> =>
    this.forceDemo
      ? { started: false, url: null }
      : this.post("/api/v1/assistant/claude-code/login", undefined, { timeoutMs: TO.prov });
  submitAssistantDraft = (draft: T.AssistantDraft) =>
    this.post<{ id: string }>("/api/v1/workloads", draft, { idempotency: "assistant" });
  listResearchPlans = (state?: T.ResearchPlanState, sig?: Sig) =>
    this.liveList<T.ResearchPlanSummary>(appendQuery("/api/v1/research/plans", { state }), "plans", sig);
  getResearchPlan = (id: string, sig?: Sig) =>
    this.live("Research plan not found", 404, () => this.get<T.ResearchPlan>(`/api/v1/research/plans/${enc(id)}`, sig));
  approveResearchPlan = (id: string) =>
    this.live("Demo mode has no research plan to approve", 400, () =>
      // AuthGate also allows OIDC on team planes. The server verifies the cookie;
      // never retry with development credentials if the interactive session expired.
      this.post<T.ResearchPlan>(
        `/api/v1/research/plans/${enc(id)}/approve`,
        undefined,
        isOidcConfigured() && !isTeamSession() ? { oidcCookieOnly: true } : { teamCookieOnly: isTeamMode() },
      ),
    );
  stopResearchPlan = (id: string, reason = "") =>
    this.live("Demo mode has no research plan to stop", 400, () =>
      this.post<T.ResearchStopResult>(`/api/v1/research/plans/${enc(id)}/stop`, { reason }),
    );
  listTeamRequests = (sig?: Sig) => this.liveList<T.TeamRequest>("/api/v1/team/requests", "requests", sig);
  fileTeamRequest = (kind: T.TeamRequest["kind"], summary: string, s = this.cur) =>
    this.post<T.TeamRequest>("/api/v1/team/requests", { kind, summary, org_id: s.orgId, project_id: s.projectId });
  resolveTeamRequest = (id: string, resolution: "approved" | "declined" | "withdrawn", note = "") =>
    this.post<T.TeamRequest>(`/api/v1/team/requests/${enc(id)}/resolve`, { resolution, note });

  // ---- Experiment Tracking ----

  async listRuns(o: { status?: T.RunStatus; limit?: number } = {}, scope = this.cur, sig?: Sig) {
    const s = this.snap(scope);
    if (this.forceDemo)
      return this.demo((m) =>
        m
          .cloneMock(m.mockRuns)
          .filter((r) => !o.status || r.status === o.status)
          .slice(0, o.limit ?? 200)
          .map((r) => ({ ...r, org_id: s.orgId, project_id: s.projectId })),
      );
    return (await this.trackGet<{ runs: T.RunSummary[] }>("/tracking/runs", s, sig, o)).runs;
  }
  async getRun(runId: string, scope = this.cur, sig?: Sig) {
    const s = this.snap(scope);
    return this.forceDemo
      ? {
          ...(await this.demoOr("Run not found", (m) => m.getMockRun(runId))),
          org_id: s.orgId,
          project_id: s.projectId,
        }
      : this.trackGet<T.RunDetail>(`/tracking/runs/${enc(runId)}`, s, sig);
  }
  listRunRollouts = this.runOp("/tracking/runs/{}/rollouts", "getMockRunRollouts", R50);
  getRunRollout = this.runItem("/tracking/runs/{}/rollouts/{}", "getMockRunRollout", "Rollout not found");
  listRunCompletions = this.runOp("/tracking/runs/{}/completions", "getMockRunCompletions", { ...R50, sort: "recent" });
  getRunCompletion = this.runItem(
    "/tracking/runs/{}/completions/{}",
    "getMockRunCompletion",
    "Completion group not found",
  );
  getCompletionStats = (id: string, o: T.CompletionStatsOptions = {}, s = this.cur, sig?: Sig) =>
    this.forceDemo
      ? this.demoRunOr(id, (m, r) => m.getMockCompletionStats(r, o.points ?? 200))
      : this.trackGet<T.CompletionStatsResponse>(
          fill("/tracking/runs/{}/completions/stats", id),
          s,
          sig,
          withDef(o, { points: 200 }),
        );
  getRunTable = this.runOp("/tracking/runs/{}/tables", "getMockRunTable", {}, "Table not found");
  listRunMedia = this.runOp("/tracking/runs/{}/media", "getMockRunMedia", { limit: 100, offset: 0 });
  fetchRunBlob = (id: string, digest: string, s = this.cur, signal?: Sig) =>
    this.forceDemo
      ? this.demoRunOr(id, (m, r) => m.getMockRunBlob(r, digest), "Blob not found")
      : this.requestBody(
          this.scope(fill("/tracking/runs/{}/blobs/{}", id, digest), this.snap(s)),
          { signal, headers: { Accept: "*/*" } },
          TO.media,
          (r) => r.blob(),
        );
  getRunHistograms = (id: string, o: T.RunHistogramsOptions, s = this.cur, sig?: Sig) =>
    this.forceDemo
      ? this.demoRunOr(id, (m, r) => m.getMockRunHistograms(r, o))
      : this.trackGet<T.RunHistogramsResponse>(
          fill("/tracking/runs/{}/histograms", id),
          s,
          sig,
          withDef(o, { x: "step", points: 200, bins: 64 }),
        );
  listRunEpisodes = this.runOp("/tracking/runs/{}/episodes", "getMockRunEpisodes", { ...R50, limit: 100 });
  getEpisodeCurve = this.runOp("/tracking/runs/{}/episodes/curve", "getMockEpisodeCurve", {
    metric: "return",
    kind: "train",
    x: "step",
    points: 200,
  });
  getEpisodeBreakdown = this.runOp("/tracking/runs/{}/episodes/breakdown", "getMockEpisodeBreakdown", {
    kind: "train",
    last: 200,
  });
  async getRunSeries(runId: string, o: T.RunSeriesOptions, s = this.cur, sig?: Sig) {
    const x = o.x ?? "step";
    const points = o.points ?? 1000;
    if (o.keys.length > 32) throw new Error("Request at most 32 tracking keys at a time");
    if (this.forceDemo) return this.demoRunOr(runId, (m, r) => m.getMockRunSeries(r, o.keys, x, points));
    const q = new URLSearchParams({ x, points: String(points) });
    for (const key of o.keys) q.append("key", key);
    if (o.rank !== undefined) q.set("rank", String(o.rank));
    if (o.includeReplayed !== undefined) q.set("include_replayed", String(o.includeReplayed));
    return this.get<T.RunSeriesResponse>(this.scope(`/tracking/runs/${enc(runId)}/series?${q}`, this.snap(s)), sig);
  }

  // ---- Session, Events, Health, Overview ----

  async getSessionAuthority(preferred = this.cur, sig?: Sig): Promise<T.SessionAuthority> {
    const s = this.snap(preferred);
    if (this.forceDemo) return this.demo((m) => m.demoSessionAuthority(s));
    const r = await this.get<Dict>(this.scope("/session", s), sig);
    return {
      subject: r.subject as string,
      displayName: (r.display_name as string | null) ?? undefined,
      globalPermissions: r.global_permissions as T.SessionPermission[],
      scopes: (r.scopes as Dict[]).map((sc) =>
        fromSnake<T.EffectiveProjectScope>(
          sc,
          "org_id project_id display_name registered enabled accepts_new_work roles permissions",
        ),
      ),
    };
  }
  followEvents = async (onEvent: (e: StreamEvent) => void, sig: Sig, onConn?: (c: boolean) => void, s = this.cur) => {
    if (!this.forceDemo)
      await this.runEventStream(`${this.baseUrl}${this.scope("/events/stream", this.snap(s))}`, sig, onEvent, onConn);
  };
  async followWorkloadLogs(
    id: string,
    h: {
      onRecord: (e: T.LogEntry) => void;
      onAttemptChanged: (a: number) => void;
      onConnectionChange?: (c: boolean) => void;
    },
    sig: Sig,
  ) {
    if (this.forceDemo) return;
    let n = 0;
    await this.runEventStream(
      `${this.baseUrl}/workloads/${enc(id)}/logs/stream`,
      sig,
      (ev) => {
        if (ev.event === "log.attempt_changed") {
          const a = (ev.data as { attempt?: number } | null)?.attempt;
          if (typeof a === "number") h.onAttemptChanged(a);
        } else if (ev.event === "log.record") {
          const rec = ev.data as RawLogRecord | null;
          if (rec && typeof rec.message === "string") h.onRecord(mapLogRecord(rec, `${id}-stream-${++n}`));
        }
      },
      h.onConnectionChange,
    );
  }
  getHealth = async (sig?: Sig): Promise<T.ControlPlaneHealth> =>
    this.forceDemo ? { status: "demo", service: "eyvan" } : this.get("/health", sig);
  async getOverview(scope = this.cur, sig?: Sig) {
    const s = this.snap(scope);
    const [w, c, b, q] = await Promise.all([
      this.listWorkloads({}, s, sig),
      this.listCells(undefined, s, sig),
      this.listBudgets(s, sig),
      this.getQueueTrend(s, sig),
    ]);
    return computeOverview(w, c, b, q);
  }
  async getQueueTrend(scope = this.cur, sig?: Sig) {
    if (this.forceDemo) return [] as T.OverviewData["queueTrend"];
    const { points } = await this.get<{ points: Array<{ started_at: string; submitted: number; admitted: number }> }>(
      this.scope("/capacity/queue-trend?window_s=86400&buckets=7", this.snap(scope)),
      sig,
    );
    return points.map((p) => ({
      label: new Date(p.started_at).toISOString().slice(11, 16),
      submitted: p.submitted,
      admitted: p.admitted,
    }));
  }

  // ---- Personal workload watches ----

  private watchRequest = <R>(path: string, signal: Sig, init: RequestInit = {}) =>
    this.live("Personal watches require a live session", 400, () =>
      this.request<R>(path, { ...init, signal, cache: "no-store" }),
    );
  listWatches = (scope: AuthScope, workloadId: string | undefined, cursor: string | undefined, signal: Sig) =>
    this.watchRequest<T.WatchPage>(
      appendQuery(this.scope("/watches", scope), { workload_id: workloadId, cursor, limit: 10 }),
      signal,
    );
  createWatch = (s: AuthScope, workloadId: string, destinationId: string, key: string, signal: Sig) =>
    this.watchRequest<T.WorkloadWatch>("/watches", signal, {
      method: "POST",
      headers: { "Idempotency-Key": key },
      body: JSON.stringify({
        org_id: s.orgId,
        project_id: s.projectId,
        workload_id: workloadId,
        destination_id: destinationId,
      }),
    });
  changeWatchDelivery = (s: AuthScope, id: string, action: T.WatchDeliveryAction, signal: Sig) =>
    this.watchRequest<T.WorkloadWatch>(`/watches/${enc(id)}/delivery`, signal, {
      method: "POST",
      body: JSON.stringify({ org_id: s.orgId, project_id: s.projectId, action }),
    });
  stopWatch = (scope: AuthScope, id: string, signal: Sig) =>
    this.watchRequest<T.WorkloadWatch>(this.scope(`/watches/${enc(id)}`, scope), signal, { method: "DELETE" });
  listWatchAlerts = (scope: AuthScope, watchId: string, cursor: string | undefined, signal: Sig) =>
    this.watchRequest<T.WatchAlertPage>(
      appendQuery(this.scope("/alerts", scope), { watch_id: watchId, cursor, limit: 10 }),
      signal,
    );
  acknowledgeAlert = (scope: AuthScope, id: string, signal: Sig) =>
    this.watchRequest<{ alert_id: string; acknowledged: boolean; replayed: boolean }>(
      this.scope(`/alerts/${enc(id)}/ack`, scope),
      signal,
      { method: "POST" },
    );

  // ---- Workloads ----

  async listWorkloads(f: WorkloadFilters = {}, scope = this.cur, sig?: Sig) {
    const s = this.snap(scope);
    const list: T.WorkloadSummary[] = this.forceDemo
      ? await this.demoClone((m) => m.mockWorkloads)
      : (await this.get<RawWorkload[]>(this.scope("/workloads", s), sig)).map(mapWorkload);
    const q = f.search?.toLowerCase();
    return list
      .filter(
        (w) =>
          (!q || [w.name, w.id, w.user].some((v) => v.toLowerCase().includes(q))) &&
          (!f.status || w.status === f.status) &&
          (!f.priority || w.priority === f.priority),
      )
      .sort((a, b) => byTimeDesc(a.submittedAt, b.submittedAt, () => b.id.localeCompare(a.id)));
  }
  async getWorkload(id: string, scope = this.cur, sig?: Sig): Promise<T.WorkloadDetail> {
    this.snap(scope);
    if (this.forceDemo) return this.demoOr(`Workload ${id} was not found`, (m) => m.getMockWorkload(id), true);
    const raw = await this.get<RawWorkload>(`/workloads/${enc(id)}`, sig);
    const d = mapWorkload(raw);
    const ws = { orgId: raw.org_id, projectId: raw.project_id };
    const soft = <R>(p: Promise<R>, fb: (err: unknown) => R) =>
      p.catch((e: unknown) => {
        if (sig?.aborted) throw e;
        return fb(e);
      });
    const why = (e: unknown) => (e instanceof Error ? e.message : "Unknown error");
    const [events, logs, prog, leases] = await Promise.all([
      soft(
        this.get<RawEvent[]>(
          this.scope(`/events?entity_type=workload&entity_id=${enc(id)}&limit=1000&newest_first=true`, ws),
          sig,
        ),
        (e) => {
          d.timelineError = why(e);
          return [];
        },
      ),
      soft(
        this.requestBody(
          `/workloads/${enc(id)}/logs`,
          { signal: sig, headers: { Accept: "text/plain, */*" } },
          TO.worker,
          (r) => r.text(),
        ),
        (e) => {
          d.logsError = why(e);
          return "";
        },
      ),
      soft(
        this.get<
          Record<"workload_state" | "phase", string> &
            Partial<Record<"scheduling_reason" | "failure_reason", string | null>> & {
              request: { cells: number; workers_per_cell: number };
              capacity: { ready_workers: number };
            }
        >(`/workloads/${enc(id)}/progress`, sig),
        () => undefined,
      ),
      soft(this.get<RawLease[]>(this.scope(`/leases?workload_id=${enc(id)}`, ws), sig), () => []),
    ]);
    d.allocation = leases.map((l) => ({
      host: l.cell_id,
      rack: l.state,
      resource: describeResources(l.resources.per_replica, l.resources.replicas),
      state: leaseAllocationState(l.state),
    }));
    if (!d.cell && leases.length)
      d.cell = (leases.find((l) => l.state === "active" || l.state === "revoking") ?? leases[0]).cell_id;
    d.timeline = events.map((ev): T.TimelineEvent => {
      const { id: eid, timestamp, action: title, detail, severity, actor } = mapAuditEvent(ev);
      const el = ev.payload?.dispatch_elapsed_s;
      const stage = typeof el === "number" ? ` (dispatch took ${el < 1 ? "<1" : Math.round(el)}s)` : "";
      return { id: eid, timestamp, title, detail: `${detail}${stage}`, severity, actor };
    });
    d.logs = logs
      .split("\n")
      .filter(Boolean)
      .map((line, i): T.LogEntry => ({ id: `${id}-log-${i}`, ...parseLogLine(line) }));
    if (prog) {
      const req = prog.request.cells * prog.request.workers_per_cell;
      if (prog.phase === "terminal") d.progress = prog.workload_state === "succeeded" ? 100 : undefined;
      else if (req > 0) d.workersReady = { ready: Math.min(prog.capacity.ready_workers, req), total: req };
      d.queueReason ??= prog.failure_reason ?? prog.scheduling_reason ?? undefined;
      d.phase = prog.phase;
    }
    return d;
  }
  explainWorkload = (id: string, s = this.cur, sig?: Sig) => {
    if (this.forceDemo)
      return this.demoOr(`Workload ${id} was not found`, (m) => m.getMockWorkloadExplanation(id), true);
    this.snap(s);
    return this.get<T.WorkloadExplanation>(`/workloads/${enc(id)}/explain`, sig);
  };
  workloadProcessStatus = (id: string, s = this.cur, sig?: Sig) => {
    this.snap(s);
    return this.get<T.WorkloadProcessStatus>(`/workloads/${enc(id)}/process-status`, sig);
  };
  getWorkloadDeviceMetrics = async (id: string, options: T.DeviceMetricsQuery = {}, signal?: Sig) => {
    const { attempt, window_s = 300, points = 6, offset = 0, end_at } = options;
    if (this.forceDemo) throw new ApiError("Device metrics are unavailable in demo mode");
    if (
      (attempt !== undefined && (!Number.isSafeInteger(attempt) || attempt < 1 || attempt > 2147483647)) ||
      (end_at !== undefined && !Number.isFinite(Date.parse(end_at))) ||
      !Number.isSafeInteger(window_s) ||
      window_s < 60 ||
      window_s > 600 ||
      !Number.isSafeInteger(points) ||
      points < 1 ||
      points > 10 ||
      !Number.isSafeInteger(offset) ||
      offset < 0 ||
      offset > 64
    )
      throw new RangeError("Invalid device metrics query");
    const path = appendQuery(`/workloads/${enc(id)}/device-metrics`, { attempt, window_s, points, offset, end_at });
    const page = await this.request<unknown>(path, { signal, cache: "no-store" });
    if (
      !isDevicePage(page, points) ||
      page.workload_id !== id ||
      page.attempt < 1 ||
      (end_at !== undefined && page.as_of !== end_at) ||
      (attempt !== undefined && page.attempt !== attempt) ||
      page.window_s !== window_s ||
      (page.next_offset !== null && page.next_offset <= offset)
    )
      throw new ApiError("Device metrics do not match the requested page");
    return page;
  };
  async getWorkloadCost(id: string, s = this.cur, sig?: Sig): Promise<T.WorkloadSpend> {
    if (this.forceDemo) return this.demoOr(`Workload ${id} was not found`, (m) => m.getMockWorkloadSpend(id), true);
    this.snap(s);
    const r = await this.get<Dict>(`/workloads/${enc(id)}/cost`, sig);
    return {
      ...fromSnake<T.WorkloadSpend>(r, "workload_id state settled priced reserved leases on_demand_source"),
      ...optSnake<Dict>(r, "shape capacity_class on_demand_hourly"),
      acceleratorHours: (r.accelerator_hours as Record<string, number>) ?? {},
    };
  }
  async submitWorkload(i: T.SubmitWorkloadInput, scope = this.cur, signal?: Sig) {
    if (this.forceDemo) return this.demo((m) => m.createMockWorkload(i));
    const s = this.snap(scope);
    const pick = (keys: string, fn?: (v: unknown) => unknown) =>
      Object.fromEntries(
        keys.split(" ").map((k) => [toSnake(k), (fn ?? ((v) => v))(i[k as keyof T.SubmitWorkloadInput])]),
      );
    const payload = {
      org_id: s.orgId,
      project_id: s.projectId,
      metadata: i.labels,
      priority_band: i.priority,
      checkpoint_output_uri: i.checkpointUri,
      ...pick(
        "command pods zone name environment estimatedDurationSeconds checkpointable checkpointHook maxRetries maxFailureRetries maxPreemptionRetries checkpointGraceSeconds reclaimPolicy intraBandPriority canSubmitChildren",
      ),
      ...pick("setup tpuChips crossRegionTransferPolicy workspace", (v) => v || undefined),
      secret_mounts: i.secretMounts && Object.keys(i.secretMounts).length ? i.secretMounts : undefined,
      dependencies: nonEmpty(i.dependencies),
      named_assets: nonEmpty(i.namedAssets),
    };
    return mapWorkload(
      await this.post<RawWorkload>(`/fleets/${enc(i.fleet)}/node-types/${enc(i.shape)}/workloads`, payload, {
        signal,
        idempotency: true,
      }),
    );
  }
  async workloadAction(id: string, action: "cancel" | "checkpoint" | "retry" | "kick", scope = this.cur, signal?: Sig) {
    const s = this.snap(scope);
    if (this.forceDemo) {
      const w = await this.demoOr(`Workload ${id} was not found`, (m) => m.getMockWorkload(id), true);
      const st: Record<string, T.WorkloadStatus> = { cancel: "preempting", checkpoint: "checkpointing" };
      return { ...w, status: st[action] ?? "queued" };
    }
    const raw = await this.post<RawWorkload>(`/workloads/${enc(id)}/${action}`, undefined, {
      signal,
      idempotency: true,
    });
    this.assertScope(raw, s, "Workload");
    return mapWorkload(raw);
  }

  // ---- Capacity, Fleet, Leases, Budgets, Policies, Audit ----

  private capGet = <R>(label: string, path: string, s: AuthScope, sig?: Sig, ms?: number) =>
    this.live(`${label} is unavailable in demo mode; no live readings are requested.`, undefined, () => {
      this.snap(s);
      return this.get<R>(path, sig, ms);
    });
  private async cellOp(m: "POST" | "DELETE", p: string, msg: string, signal?: Sig) {
    const { id, state } = await this.live(msg, 400, () =>
      this.send<RawCell>(m, p, undefined, { signal, idempotency: true }),
    );
    return { id, state };
  }
  getLaunchLatency = (s = this.cur, sig?: Sig) =>
    this.capGet<T.LaunchLatencyReport>("Launch latency", "/capacity/launch-latency", s, sig);
  getWarmth = (s = this.cur, sig?: Sig) => this.capGet<T.WarmthReport>("Warm capacity", "/capacity/warmth", s, sig);
  getBilling = (s = this.cur, sig?: Sig) => this.capGet<T.BillingReport>("Fleet billing", "/capacity/billing", s, sig);
  getTpuQuota = async (s = this.cur, sig?: Sig, o: T.QuotaLoadOptions = {}) => {
    if (o.account !== undefined && (!o.account.trim() || !o.project?.trim()))
      throw new ApiError("An explicit quota read requires both an account and a project", 400);
    return this.capGet<T.TpuQuotaSnapshot>(
      "Provider quota",
      appendQuery("/capacity/quota", {
        project: o.project,
        account: o.account,
        refresh: o.refresh ? "true" : undefined,
      }),
      s,
      sig,
      TO.prov,
    );
  };

  async listCells(knownLeases?: T.CapacityLease[], scope = this.cur, sig?: Sig): Promise<T.Cell[]> {
    if (this.forceDemo) return this.demoClone((m) => m.mockCells);
    const s = this.snap(scope);
    const [raw, leases] = await Promise.all([
      this.get<RawCell[]>("/cells", sig),
      knownLeases ? Promise.resolve(knownLeases) : this.listLeases(s, sig, true),
    ]);
    const byCell = new Map<string, T.CapacityLease[]>();
    for (const l of leases)
      if (l.state === "active" || l.state === "activating" || l.state === "revoking")
        (byCell.get(l.cell) ?? byCell.set(l.cell, []).get(l.cell)!).push(l);
    return raw
      .filter((c) => c.state !== "deleted")
      .map((c) => {
        const active = byCell.get(c.id) ?? [];
        const alloc = c.allocated ?? null;
        const resources = resourceRows(c.capacity).map((item) => ({
          ...item,
          used: alloc
            ? resourceAmountByName(alloc, item.name)
            : sumBy(active, (l) => l.resourceTotals?.[item.name] ?? 0),
        }));
        const projects = Array.isArray(c.active_projects)
          ? c.active_projects
          : [...new Set(active.map((l) => l.owner).filter(Boolean))];
        const av = c.availability;
        return {
          ...optSnake<Partial<T.Cell>>(c, "capacity_class provider_account unavailable_reason unavailable_detail"),
          id: c.id,
          name: c.id,
          region: c.region,
          zone: c.zone ?? "-",
          status: cellStatus(c.state),
          state: c.state,
          acceleratorType: c.accelerator_type || undefined,
          workers: c.worker_count ?? undefined,
          observedHosts:
            typeof c.observed_tpu_vms === "number" && c.observed_tpu_vms > 0 ? c.observed_tpu_vms : undefined,
          backend: `${c.provider}${c.provider_project ? ` / ${c.provider_project}` : ""}`,
          availability: av
            ? {
                cooldownUntil: av.cooldown_until ?? undefined,
                consecutiveFailures: av.consecutive_failures ?? 0,
                interruptions: av.interruptions ?? 0,
              }
            : undefined,
          utilization: Math.round(Math.max(0, ...resources.map((r) => (r.total ? (r.used / r.total) * 100 : 0)))),
          activeWorkloads:
            typeof c.active_workloads === "number" ? c.active_workloads : new Set(active.map((l) => l.workloadId)).size,
          activeProjects: nonEmpty(projects),
          occupancyScope: alloc !== null || typeof c.active_workloads === "number" ? "fleet" : "project",
          topology: describeTopology(c.topology),
          resources,
          lastHeartbeat: c.last_heartbeat_at ?? new Date(0).toISOString(),
        };
      });
  }
  private async fetchLeases(p: string, withCells: boolean, withOrg: boolean, sig?: Sig) {
    if (this.forceDemo) return this.demoClone((m) => m.mockLeases);
    const [raw, cells] = await Promise.all([
      this.get<RawLease[]>(p, sig),
      withCells ? this.get<RawCell[]>("/cells", sig) : Promise.resolve([] as RawCell[]),
    ]);
    const classes = new Map(cells.map((c) => [c.id, c.capacity_class as T.CapacityLease["class"]]));
    return raw.map((l) => mapLease(l, classes, withOrg));
  }
  listFleetLeases = (sig?: Sig) => this.fetchLeases("/leases", true, true, sig);
  listLeases = (s = this.cur, sig?: Sig, meta = true) =>
    this.fetchLeases(this.scope("/leases", this.snap(s)), meta, false, sig);
  async listCapacityEvents(limit = 200, sig?: Sig) {
    if (this.forceDemo)
      return this.demo((m) => m.cloneMock(m.mockAuditEvents).filter((e) => e.category === "capacity"));
    return (await this.get<RawEvent[]>(`/fleet/events?entity_type=cell&limit=${limit}&newest_first=true`, sig))
      .map((e) => mapAuditEvent(e, "capacity"))
      .sort((a, b) => (b.sequence ?? 0) - (a.sequence ?? 0));
  }
  async listBudgets(scope = this.cur, sig?: Sig) {
    if (this.forceDemo) return this.demoClone((m) => m.mockBudgets);
    const s = this.snap(scope);
    const b = await this.optGet<RawBudget>(`/budgets/${enc(s.orgId)}/${enc(s.projectId)}`, [404], sig);
    if (!b) return [];
    let forecast: number | undefined;
    try {
      forecast =
        (await this.get<{ forecast: number | null }>(`/budgets/${enc(b.org_id)}/${enc(b.project_id)}/status`, sig))
          .forecast ?? undefined;
    } catch (e) {
      if (sig?.aborted || (e instanceof ApiError && e.status === 403)) throw e;
    }
    return [mapBudget(b, forecast)];
  }
  async listPolicies(scope = this.cur, sig?: Sig) {
    if (this.forceDemo) return this.demoClone((m) => m.mockPolicies);
    const s = this.snap(scope);
    const raw = await this.optGet<T.ApiPolicyRecord>(`/policies/${enc(s.orgId)}/${enc(s.projectId)}`, [404], sig);
    return raw ? [mapPolicy(raw)] : [];
  }
  async listAuditEvents(s = this.cur, sig?: Sig) {
    if (this.forceDemo) return this.demoClone((m) => m.mockAuditEvents);
    return (await this.get<RawEvent[]>(this.scope("/events?limit=1000&newest_first=true", this.snap(s)), sig))
      .map((e) => mapAuditEvent(e))
      .sort((a, b) => byTimeDesc(a.timestamp, b.timestamp, () => (b.sequence ?? 0) - (a.sequence ?? 0)));
  }
  async listAvailableShapes(s = this.cur, sig?: Sig): Promise<T.AvailableShape[]> {
    if (this.forceDemo) return this.demoClone((m) => m.mockAvailableShapes);
    const { pools } = await this.scopedGet<{ pools: Dict[] }>("/capacity", s, sig);
    return pools
      .filter((p) => Boolean(p.enabled))
      .map((p) => ({
        ...fromSnake<Pick<T.AvailableShape, "fleet" | "pool" | "region" | "capacityClass">>(
          p,
          "fleet pool region capacity_class",
        ),
        shape: p.accelerator_type as string,
        zone: (p.zone as string | null) ?? undefined,
      }));
  }
  getCapacityAvailability = this.scopedDemo<T.CapacityAvailability>(
    "/capacity/availability",
    (m) => m.mockCapacityAvailability,
  );
  drainCell = (id: string, sig?: Sig) =>
    this.cellOp("POST", `/cells/${enc(id)}/drain`, "Demo mode has no fleet to drain", sig);
  deleteCell = (id: string, sig?: Sig, o: { force?: boolean } = {}) =>
    this.cellOp(
      "DELETE",
      appendQuery(`/cells/${enc(id)}`, { force: o.force ? "true" : undefined }),
      "Demo mode has no fleet cell to delete",
      sig,
    );
  async listCapacityPools(s = this.cur, sig?: Sig): Promise<T.CapacityPoolSummary[]> {
    if (this.forceDemo) return [];
    const raw = await this.scopedGet<Dict[]>("/capacity-pools", s, sig);
    return (Array.isArray(raw) ? raw : []).map(
      (p) =>
        ({
          ...fromSnake<Dict>(p, "id fleet_name capacity_class", (v) => String(v ?? "")),
          ...fromSnake<Dict>(p, "accelerator_type zone region", (v) => (v as string | null) ?? null),
          ...fromSnake<Dict>(p, "max_cells min_cells", (v) => Number(v ?? 0)),
          ...fromSnake<Dict>(p, "provider provider_project provider_account", optStr),
          enabled: p.enabled !== false,
        }) as T.CapacityPoolSummary,
    );
  }
  async getProjectUsage(s = this.cur, sig?: Sig): Promise<T.ProjectUsage> {
    if (this.forceDemo) return { orgId: s.orgId, projectId: s.projectId, subjects: [] };
    const raw = await this.scopedGet<Dict>("/usage", s, sig);
    const list = Array.isArray(raw.subjects) ? (raw.subjects as Dict[]) : [];
    return {
      orgId: String(raw.org_id ?? s.orgId),
      projectId: String(raw.project_id ?? s.projectId),
      subjects: list.map((e) => ({
        subject: String(e.subject ?? "unknown"),
        ...fromSnake<Omit<T.SubjectUsage, "subject">>(
          e,
          "workloads settled_workloads leases accelerator_hours running_seconds settled_cost unpriced_leases",
          (v) => Number(v ?? 0),
        ),
      })),
    };
  }
  async disableFleet(name: string, signal?: Sig) {
    const pools = await this.live("Demo mode has no fleet to stop", 400, () =>
      this.del<unknown[]>(`/fleets/${enc(name)}`, { signal, idempotency: true }),
    );
    return Array.isArray(pools) ? pools.length : 0;
  }
  async updatePolicy(
    policy: T.SchedulingPolicy,
    update: boolean | T.PolicyUpdatePatch,
    scope = this.cur,
    signal?: Sig,
  ) {
    const p: T.PolicyUpdatePatch = typeof update === "boolean" ? { preemptionEnabled: update } : update;
    const transfer = {
      preemptionEnabled: p.preemptionEnabled ?? policy.preemptionEnabled,
      crossRegionTransferPolicy: normalizeCrossRegionTransferPolicy(
        p.crossRegionTransferPolicy ?? policy.crossRegionTransferPolicy,
      ),
      crossRegionAllowedBuckets: [...(p.crossRegionAllowedBuckets ?? policy.crossRegionAllowedBuckets ?? [])],
      crossRegionAllowMultiregion: p.crossRegionAllowMultiregion ?? policy.crossRegionAllowMultiregion ?? true,
    };
    const base = policy.configuration;
    type CfgArrKey = Exclude<keyof NonNullable<T.SchedulingPolicy["configuration"]>, "maxPriority">;
    const keys =
      "allowedProviders allowedRegions allowedCapacityClasses deniedAcceleratorTypes allowedSecretReferences".split(
        " ",
      ) as CfgArrKey[];
    const cfg =
      base || keys.slice(0, 4).some((k) => p[k] !== undefined) || p.maxPriority !== undefined
        ? ({
            ...Object.fromEntries(keys.map((k) => [k, p[k] ?? base?.[k] ?? []])),
            maxPriority: p.maxPriority ?? base?.maxPriority ?? 1000,
          } as NonNullable<T.SchedulingPolicy["configuration"]>)
        : undefined;
    if (this.forceDemo)
      return this.demo((m) => ({
        ...m.cloneMock(policy),
        ...transfer,
        updatedAt: new Date().toISOString(),
        ...(cfg && {
          configuration: cfg,
          summary: policySummary(
            cfg.allowedRegions,
            cfg.allowedCapacityClasses,
            cfg.allowedProviders,
            transfer.preemptionEnabled,
          ),
        }),
      }));
    const s = this.snap(scope);
    if (!cfg) throw new ApiError(`Policy ${policy.id} is missing its editable configuration`);
    const body = Object.fromEntries(
      Object.entries({ ...cfg, ...transfer }).map(([k, v]) => [toSnake(k), v]),
    ) as T.PolicyPutRequest;
    const raw = await this.put<T.ApiPolicyRecord>(`/policies/${enc(s.orgId)}/${enc(s.projectId)}`, body, {
      signal,
      idempotency: true,
    });
    this.assertScope(raw, s, "Policy");
    return mapPolicy(raw);
  }
  putPolicy = (p: T.SchedulingPolicy, patch: T.PolicyUpdatePatch, s = this.cur, sig?: Sig) =>
    this.updatePolicy(p, patch, s, sig);
  async putBudget(i: T.BudgetPutInput, signal?: Sig) {
    if (this.forceDemo) return this.demo((m) => m.putMockBudget(i));
    return mapBudget(
      await this.put<RawBudget>(
        `/budgets/${enc(i.orgId)}/${enc(i.projectId)}`,
        {
          limit: i.limit,
          period: i.period,
          hard_limit: i.hardLimit,
          alert_thresholds: i.alertThresholds ?? [],
          accelerator_hour_limits: i.acceleratorHourLimits ?? {},
          currency: "USD",
        },
        { signal, idempotency: true },
      ),
    );
  }

  // ---- Webhooks, Storage Region, Artifacts, Projects, Grants ----

  listWebhooks = this.scopedDemo<T.WebhookSubscription[]>("/webhooks", (m) => m.mockWebhooks);
  listManagedArtifacts = this.scopedDemo<T.ManagedArtifact[]>("/artifacts", (m) => m.mockManagedArtifacts);
  createWebhook = this.scopedPost("/webhooks", (m, i: T.WebhookCreateInput, o, p) => m.createMockWebhook(i, o, p), {
    body: (i) => ({ url: i.url, secret: i.secret, entity_types: i.entity_types ?? [], actions: i.actions ?? [] }),
  });
  deleteWebhook = (id: string, signal?: Sig) =>
    this.forceDemo
      ? this.demoOr("Webhook not found", (m) => spliceOne(m.mockWebhooks, (x) => x.id === id), true)
      : this.del<T.WebhookSubscription>(`/webhooks/${enc(id)}`, { signal });
  testWebhook = (id: string, signal?: Sig) =>
    this.live("Demo mode does not send webhooks", 409, () =>
      this.post<T.WebhookTestResult>(`/webhooks/${enc(id)}/test`, undefined, { signal }),
    );
  checkStorageRegion = (i: T.StorageRegionCheckInput, signal?: Sig) =>
    this.forceDemo
      ? this.demo((m) => m.checkMockStorageRegion(i))
      : this.post<T.StorageRegionCheckResult>(
          "/api/v1/storage/check-region",
          {
            uri: i.uri,
            region: i.region || undefined,
            strict: Boolean(i.strict),
            allowed_buckets: i.allowed_buckets ?? [],
          },
          { signal, timeoutMs: TO.track },
        );
  listProjects = (orgId: string, sig?: Sig) =>
    this.forceDemo
      ? this.demoClone((m) => m.mockProjects)
      : this.get<T.ProjectRecord[]>(`/organizations/${enc(orgId)}/projects`, sig);
  registerProject = (i: T.ProjectRegisterInput, signal?: Sig) =>
    this.forceDemo
      ? this.demo((m) => m.registerMockProject(i))
      : this.put<T.ProjectRecord>(
          `/organizations/${enc(i.orgId)}/projects/${enc(i.projectId)}`,
          { display_name: i.displayName, owner: i.owner, enabled: i.enabled ?? true, labels: i.labels ?? {} },
          { signal, idempotency: true },
        );
  listRoleGrants = (o: { subject?: string; orgId?: string } = {}, sig?: Sig) =>
    this.forceDemo
      ? this.demo((m) =>
          m
            .cloneMock(m.mockRoleGrants)
            .filter((i) => (!o.subject || i.subject === o.subject) && (!o.orgId || i.grant.org_id === o.orgId)),
        )
      : this.get<T.DurableRoleGrant[]>(appendQuery("/grants", { subject: o.subject, org_id: o.orgId }), sig);
  issueRoleGrant(i: T.RoleGrantIssueInput, signal?: Sig) {
    if (this.forceDemo) return this.demo((m) => m.issueMockRoleGrant(i));
    const org_id = i.role === "fleet_admin" ? null : (i.orgId ?? null);
    const project_id = i.role === "fleet_admin" || i.role === "org_admin" ? null : (i.projectId ?? null);
    return this.post<T.DurableRoleGrant>(
      "/grants",
      { subject: i.subject, grant: { role: i.role, org_id, project_id }, reason: i.reason ?? "" },
      { signal, idempotency: true },
    );
  }
  async revokeRoleGrant(i: T.RoleGrantRevokeInput, signal?: Sig) {
    if (this.forceDemo) {
      await this.demo((m) =>
        spliceOne(
          m.mockRoleGrants,
          (g) =>
            g.subject === i.subject &&
            g.grant.role === i.role &&
            (g.grant.org_id ?? "") === (i.orgId ?? "") &&
            (g.grant.project_id ?? "") === (i.projectId ?? ""),
        ),
      );
      return;
    }
    const q = new URLSearchParams({
      subject: i.subject,
      role: i.role,
      org_id: i.orgId ?? "",
      project_id: i.projectId ?? "",
    });
    await this.requestEmpty(`/grants?${q}`, { method: "DELETE", signal });
  }

  // ---- Collaboration, Compare, Experiments, Notes ----

  compareRuns = this.scopedPost(
    "/api/v1/tracking/compare",
    (m, i: T.RunCompareInput, o, p) => m.getMockCompareRuns(i, o, p),
    {
      timeoutMs: TO.fanout,
      body: (i) => ({ run_ids: i.runIds, keys: i.keys ?? [], x: i.x ?? "step", points: i.points ?? 300 }),
    },
  );
  updateRunSharing = (runId: string, patch: T.RunSharingPatch, scope = this.cur, signal?: Sig) => {
    const s = this.snap(scope);
    return this.forceDemo
      ? this.demo((m) => m.updateMockRunSharing(runId, patch, s.orgId, s.projectId))
      : this.patch<T.RunCollaborationOverlay>(this.scope(`/api/v1/collaboration/runs/${enc(runId)}`, s), patch, {
          signal,
        });
  };
  listExperiments = async (
    o: { kind?: T.ExperimentKind; subject?: string; visibility?: string } = {},
    s = this.cur,
    sig?: Sig,
  ) =>
    this.forceDemo
      ? this.demo((m) =>
          m
            .cloneMock(m.mockExperiments)
            .filter((e) => Object.entries(o).every(([k, v]) => !v || e[k as keyof typeof e] === v)),
        )
      : (await this.scopedGet<{ experiments: T.ExperimentRecord[] }>("/api/v1/collaboration/experiments", s, sig, o))
          .experiments;
  createExperiment = this.scopedPost("/api/v1/collaboration/experiments", (m, i: T.ExperimentCreateInput, o, p) =>
    m.createMockExperiment(i, o, p),
  );
  updateExperiment = (id: string, patch: T.ExperimentUpdatePatch, s = this.cur, signal?: Sig) =>
    this.forceDemo
      ? this.demoOr("Experiment not found", (m) => m.updateMockExperiment(id, patch))
      : this.patch<T.ExperimentRecord>(
          this.scope(`/api/v1/collaboration/experiments/${enc(id)}`, this.snap(s)),
          patch,
          {
            signal,
          },
        );
  deleteExperiment = this.scopedDel("/api/v1/collaboration/experiments/{}", "Experiment not found", (m, id) =>
    m.deleteMockExperiment(id),
  );
  getExperimentLeaderboard = (id: string, s = this.cur, sig?: Sig) =>
    this.forceDemo
      ? this.demoOr("Experiment not found", (m) => m.getMockExperimentLeaderboard(id))
      : this.scopedGet<T.ExperimentLeaderboardResponse>(
          `/api/v1/collaboration/experiments/${enc(id)}/leaderboard`,
          s,
          sig,
          undefined,
          TO.fanout,
        );
  getCollaborationFeed = (limit = 30, scope = this.cur, sig?: Sig) => {
    const s = this.snap(scope);
    return this.forceDemo
      ? this.demo((m) => m.getMockCollaborationFeed(limit, s.orgId, s.projectId))
      : this.scopedGet<T.CollaborationFeedResponse>("/api/v1/collaboration/feed", s, sig, { limit });
  };
  listNotes = async (targetType: "run" | "experiment", targetId: string, s = this.cur, sig?: Sig) =>
    this.forceDemo
      ? this.demo((m) =>
          m.cloneMock(m.mockNotes).filter((n) => n.target_type === targetType && n.target_id === targetId),
        )
      : (
          await this.scopedGet<{ notes: T.CollaborationNote[] }>("/api/v1/collaboration/notes", s, sig, {
            target_type: targetType,
            target_id: targetId,
          })
        ).notes;
  createNote = this.scopedPost("/api/v1/collaboration/notes", (m, i: T.CollaborationNoteInput, o, p) =>
    m.createMockNote(i, o, p),
  );
  deleteNote = this.scopedDel("/api/v1/collaboration/notes/{}", "Note not found", (m, id) => m.deleteMockNote(id));

  // ---- EasyDeL Workflows, Evaluations & Inference Deployments ----

  private wfSend = <R>(m: "POST" | "PATCH", p: string, b: unknown, s: AuthScope, signal?: Sig, idempotency?: string) =>
    this.scopedSend<R>(m, p, b, s, { signal, timeoutMs: TO.track, idempotency });
  private inf = <R>(m: "POST" | "PATCH" | "DELETE", p: string, verb: string, signal?: Sig, b?: unknown) =>
    this.live(`Demo mode cannot ${verb}`, 400, () =>
      this.send<R>(m, p, b, { signal, timeoutMs: TO.track, teamCookieOnly: isTeamMode() }),
    );

  getEasyDeLCatalog = this.demoGet("/easydel/catalog", (m) => m.demoEasyDeLCatalog(), TO.track);
  getEasyDeLTrainerSchema = (id: string, sig?: Sig) =>
    this.forceDemo
      ? this.demo((m) => m.demoEasyDeLTrainerSchema(id))
      : this.get<T.EasyDeLTrainerSchemaResponse>(`/easydel/trainers/${enc(id)}`, sig, TO.track);
  validateEasyDeLWorkflow = this.scopedPost(
    "/easydel/validate",
    (m, i: T.EasyDeLValidateRequest) => m.demoValidateEasyDeL(i),
    {
      timeoutMs: TO.track,
    },
  );
  renderEasyDeLWorkflow = this.scopedPost("/easydel/render", (m, i: T.EasyDeLRenderRequest) => m.demoRenderEasyDeL(i), {
    timeoutMs: TO.track,
  });
  listWorkflows = async (o: T.WorkflowListOptions = {}, s = this.cur, sig?: Sig) =>
    this.forceDemo
      ? ({ items: [], total: 0, next_cursor: null } as T.WorkflowListResponse)
      : this.scopedGet<T.WorkflowListResponse>("/workflows", s, sig, { ...o });
  createWorkflow = this.scopedPost(
    "/workflows",
    (m, i: T.WorkflowCreateRequest, orgId, projectId) => m.demoCreateWorkflow(i, { orgId, projectId }),
    { timeoutMs: TO.track, idempotency: "workflow-create" },
  );
  getWorkflow = (id: string, s = this.cur, sig?: Sig) =>
    this.live(`Workflow ${id} was not found`, 404, () =>
      this.trackGet<T.WorkflowDetailResponse>(`/workflows/${enc(id)}`, s, sig),
    );
  updateWorkflow = (id: string, p: T.WorkflowPatchRequest, s = this.cur, sig?: Sig) =>
    this.live(`Workflow ${id} was not found`, 404, () =>
      this.wfSend<T.WorkflowPatchResponse>("PATCH", `/workflows/${enc(id)}`, p, s, sig),
    );
  deleteWorkflow = async (id: string, hard = false, s = this.cur, signal?: Sig) =>
    this.forceDemo
      ? ({ workflow_id: id, archived: !hard, deleted: hard } as T.WorkflowDeleteResponse)
      : this.del<T.WorkflowDeleteResponse>(
          this.scope(appendQuery(`/workflows/${enc(id)}`, { hard: hard ? "true" : undefined }), this.snap(s)),
          { signal },
        );
  listWorkflowRevisions = async (id: string, s = this.cur, sig?: Sig) =>
    this.forceDemo
      ? ({ workflow_id: id, revisions: [] } as T.WorkflowRevisionsResponse)
      : this.scopedGet<T.WorkflowRevisionsResponse>(`/workflows/${enc(id)}/revisions`, s, sig);
  getWorkflowRevision = (id: string, v: number, s = this.cur, sig?: Sig) =>
    this.live(`Revision v${v} was not found`, 404, () =>
      this.scopedGet<T.WorkflowRevisionResponse>(`/workflows/${enc(id)}/revisions/${enc(String(v))}`, s, sig),
    );
  diffWorkflow = (
    id: string,
    o: { from_version?: number; to_version?: number; against?: "fork_parent" } = {},
    s = this.cur,
    sig?: Sig,
  ) =>
    this.forceDemo
      ? this.demo((m) => m.demoDiffWorkflow(o))
      : this.scopedGet<T.WorkflowDiffResponse>(`/workflows/${enc(id)}/diff`, s, sig, o);
  forkWorkflow = (id: string, i: T.WorkflowForkRequest = {}, s = this.cur, sig?: Sig) =>
    this.live(`Workflow ${id} was not found`, 404, () =>
      this.wfSend<T.WorkflowForkResponse>("POST", `/workflows/${enc(id)}/fork`, i, s, sig, "workflow-fork"),
    );
  launchWorkflow = (id: string, i: T.WorkflowLaunchRequest = {}, s = this.cur, sig?: Sig) =>
    this.live("Demo mode cannot launch saved workflows", 400, () =>
      this.wfSend<T.WorkflowLaunchResponse>("POST", `/workflows/${enc(id)}/launch`, i, s, sig, "workflow-launch"),
    );
  listWorkflowLaunches = async (id: string, limit?: number, s = this.cur, sig?: Sig) =>
    this.forceDemo
      ? ({ workflow_id: id, launches: [] } as T.WorkflowLaunchesResponse)
      : this.trackGet<T.WorkflowLaunchesResponse>(`/workflows/${enc(id)}/launches`, s, sig, { limit });
  previewEvaluation = (i: T.EvalKickoffRequest, s = this.cur, signal?: Sig) =>
    this.live("Demo mode cannot preflight evaluations", 400, async () => {
      // Correlate otherwise indistinguishable live targets without echoing their URLs or secret references.
      const reviewId = Array.from(crypto.getRandomValues(new Uint8Array(16)), (n) =>
        n.toString(16).padStart(2, "0"),
      ).join("");
      const result = await this.request<T.EvaluationPreflight>(
        "/workflows/eval-kickoff/preview",
        {
          method: "POST",
          headers: { "X-Eyvan-Review-Id": reviewId },
          body: JSON.stringify({ ...i, org_id: s.orgId, project_id: s.projectId }),
          signal,
          cache: "no-store",
        },
        TO.track,
      );
      this.assertScope(result, s, "Evaluation preview");
      if (result.review_id !== reviewId) throw new ApiError("Mismatched evaluation preview", 409);
      return result;
    });
  kickoffEvaluation = (i: T.EvalKickoffRequest, key: string, s = this.cur, signal?: Sig) =>
    this.live("Demo mode cannot launch evaluation kickoffs", 400, () =>
      this.request<T.EvalKickoffResponse>(
        "/workflows/eval-kickoff",
        {
          method: "POST",
          headers: { "Idempotency-Key": key },
          body: JSON.stringify({ ...i, org_id: s.orgId, project_id: s.projectId }),
          signal,
          cache: "no-store",
        },
        TO.track,
      ),
    );
  listEvaluations = async (o: { limit?: number } = {}, s = this.cur, sig?: Sig) =>
    this.forceDemo
      ? ({ items: [], total: 0 } as T.EvaluationListResponse)
      : this.trackGet<T.EvaluationListResponse>("/evaluations", s, sig, o);
  getEvaluation = (id: string, s = this.cur, signal?: Sig) =>
    this.live("Evaluation not found", 404, () =>
      this.request<T.EvaluationRunDetail>(
        this.scope(`/evaluations/${enc(id)}`, s),
        { signal, cache: "no-store" },
        TO.track,
      ),
    );
  listInferenceDeployments = async (s: AuthScope | null = this.cur, sig?: Sig) =>
    this.forceDemo
      ? ([] as T.InferenceDeploymentListItem[])
      : this.get<T.InferenceDeploymentListItem[]>(
          s === null ? "/inference/deployments" : this.scope("/inference/deployments", this.snap(s)),
          sig,
          TO.track,
        );
  getInferenceDeployment = (id: string, decisionsLimit = 50, sig?: Sig) =>
    this.live(`Inference deployment ${id} was not found`, 404, () =>
      this.get<T.InferenceDeploymentDetailResponse>(
        `/inference/deployments/${enc(id)}?decisions_limit=${enc(String(decisionsLimit))}`,
        sig,
        TO.track,
      ),
    );
  approveInferenceDeployment = (spec: T.InferenceApprovalRequest, s: AuthScope, sig?: Sig) =>
    this.live("Demo mode cannot approve inference deployments", 400, () =>
      this.scopedSend<T.InferenceApprovalReceipt>("POST", "/inference/deployment-approvals", spec, s, {
        signal: sig,
        timeoutMs: TO.track,
        ...inferenceApprovalAuth(),
      }),
    );
  approveInferenceLifecycle = (change: T.InferenceLifecycleRequest, s: AuthScope, sig?: Sig) =>
    this.live("Demo mode cannot approve deployment changes", 400, () =>
      this.scopedSend<T.InferenceLifecycleReceipt>("POST", "/inference/lifecycle-approvals", change, s, {
        signal: sig,
        timeoutMs: TO.track,
        ...inferenceApprovalAuth(),
      }),
    );
  createInferenceDeployment = (i: T.InferenceDeploymentCreateRequest, s = this.cur, sig?: Sig) =>
    this.live("Demo mode cannot create inference deployments", 400, () =>
      this.scopedSend<T.InferenceDeploymentCreateResponse>("POST", "/inference/deployments", i, s, {
        signal: sig,
        timeoutMs: TO.track,
        idempotency: "inference-create",
        teamCookieOnly: isTeamMode(),
      }),
    );
  updateInferenceDeployment = (id: string, b: T.InferenceDeploymentUpdateRequest, sig?: Sig) =>
    this.inf<InfRec>("PATCH", `/inference/deployments/${enc(id)}`, "update inference deployments", sig, b);
  scaleInferenceDeployment = (id: string, b: T.InferenceDeploymentScaleRequest, sig?: Sig) =>
    this.inf<InfRec>("POST", `/inference/deployments/${enc(id)}/scale`, "scale inference deployments", sig, b);
  pauseInferenceDeployment = (id: string, sig?: Sig) =>
    this.inf<InfRec>("POST", `/inference/deployments/${enc(id)}/pause`, "pause inference deployments", sig);
  resumeInferenceDeployment = (id: string, sig?: Sig) =>
    this.inf<InfRec>("POST", `/inference/deployments/${enc(id)}/resume`, "resume inference deployments", sig);
  deleteInferenceDeployment = async (id: string, sig?: Sig): Promise<void> => {
    await this.inf("DELETE", `/inference/deployments/${enc(id)}`, "delete inference deployments", sig);
  };
  revealInferenceApiKey = (id: string, sig?: Sig) =>
    this.inf<InfKey>("POST", `/inference/deployments/${enc(id)}/api-key/reveal`, "reveal inference API keys", sig);
  rotateInferenceApiKey = (id: string, apiKey?: string, sig?: Sig) =>
    this.inf<InfKey>(
      "POST",
      `/inference/deployments/${enc(id)}/api-key/rotate`,
      "rotate inference API keys",
      sig,
      apiKey ? { api_key: apiKey } : {},
    );
  drainInferenceReplica = (id: string, replicaId: string, reason = "operator requested graceful drain", sig?: Sig) =>
    this.inf<T.InferenceReplicaRecord>(
      "POST",
      `/inference/deployments/${enc(id)}/replicas/${enc(replicaId)}/drain`,
      "drain inference replicas",
      sig,
      { reason },
    );
}

export const apiClient = new EyvanApiClient();
