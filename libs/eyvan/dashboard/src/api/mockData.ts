// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { AuthScope } from "../auth/oidc";
import type * as T from "../types";

export const cloneMock = <V>(value: V): V => structuredClone(value);
const isoNow = () => new Date().toISOString();
const randHex = (n = 8) =>
  Math.random()
    .toString(16)
    .slice(2, 2 + n);

export const mockAttachmentJobs: T.AttachmentJob[] = [];

export const mockAttachmentPlan = (input: T.AttachmentInput): T.AttachmentPlan => ({
  dry_run: true,
  fleet: input.fleet || "tpu-demo",
  fleet_path: "~/.eyvan/fleets/tpu-demo.yaml",
  fleet_yaml: "",
  endpoints: ["http://127.0.0.1:18001", "http://127.0.0.1:18002"],
  actions: [
    { step: "install", argv: [], summary: "Install the Eyvan worker on 2 hosts", mutates: true, stdin: true },
    { step: "apply", argv: [], summary: "Register the existing TPU as a fleet", mutates: true, stdin: false },
  ],
  limitations: ["Demo only: no machine is contacted or changed."],
  summary: { shape: "v5p-8", hosts: 2, capacity_class: "spot", endpoint_mode: "tunnel" },
});

export const mockDiscoveredTpus: T.DiscoveredTpus = {
  discovered_at: Date.now() / 1000,
  projects: ["demo-research", "demo-lab"],
  tpus: [
    {
      fleet: "tpu-train-a-1a2b3c4d",
      project: "demo-research",
      zone: "us-central1-a",
      name: "train-a",
      node_id: "1",
      accelerator_type: "v5p-8",
      capacity_class: "on_demand",
      state: "READY",
      hosts: 1,
      connected: true,
      cell_state: "ready",
      last_error: null,
      next_attempt_at: null,
    },
    {
      fleet: "tpu-spot-b-5e6f7a8b",
      project: "demo-lab",
      zone: "us-east5-a",
      name: "spot-b",
      node_id: "2",
      accelerator_type: "v6e-16",
      capacity_class: "spot",
      state: "READY",
      hosts: 4,
      connected: false,
    },
  ],
  skipped: {},
};

export function createMockAttachment(input: T.AttachmentInput): T.AttachmentJob {
  const fleet = input.fleet || "tpu-demo";
  const now = isoNow();
  const job: T.AttachmentJob = {
    id: `demo-${Date.now()}`,
    target: input.target,
    status: "succeeded",
    progress: ["Demo: worker installation simulated", "Demo: fleet registration simulated"],
    result: { fleet, ready: true, cells: [], submit: `init(fleet="${fleet}")`, limitations: [] },
    error: null,
    started_at: now,
    finished_at: now,
  };
  mockAttachmentJobs.unshift(job);
  return cloneMock(job);
}

const wl = (
  id: string,
  name: string,
  project: string,
  user: string,
  status: T.WorkloadStatus,
  priority: T.PriorityBand,
  resources: T.WorkloadSummary["resources"],
  submittedAt: string,
  budgetSpent: number,
  budgetLimit: number,
  extra?: Partial<T.WorkloadSummary>,
): T.WorkloadSummary => ({
  id,
  name,
  org: "demo",
  project,
  user,
  status,
  priority,
  resources,
  submittedAt,
  budgetSpent,
  budgetLimit,
  ...extra,
});

export const mockWorkloads: T.WorkloadSummary[] = [
  wl(
    "wrk-9f31",
    "llama-70b-sft-v4",
    "foundation-models",
    "maya.chen",
    "running",
    "batch",
    {
      cpu: 192,
      memoryGb: 1536,
      accelerator: "TPU v5p",
      acceleratorCount: 64,
      replicas: 8,
      topology: "8x NVLink / same region",
    },
    "2026-07-10T05:42:00Z",
    4820,
    9200,
    { cell: "iad-gpu-02", startedAt: "2026-07-10T06:01:00Z", progress: 68 },
  ),
  wl(
    "wrk-a284",
    "reward-model-sweep",
    "alignment",
    "samir.patel",
    "queued",
    "batch",
    { cpu: 96, memoryGb: 768, accelerator: "TPU v6e", acceleratorCount: 32, replicas: 4, topology: "same zone" },
    "2026-07-10T07:15:00Z",
    0,
    2800,
    { queueReason: "Waiting for 4 contiguous TPU v6e hosts in us-east" },
  ),
  wl(
    "wrk-c711",
    "online-policy-eval",
    "evals",
    "nora.haddad",
    "provisioning",
    "interactive",
    { cpu: 48, memoryGb: 384, accelerator: "TPU v5e", acceleratorCount: 8, replicas: 8 },
    "2026-07-10T08:03:00Z",
    42,
    950,
    { cell: "fra-gpu-01", progress: 18 },
  ),
  wl(
    "wrk-1bd0",
    "nightly-tokenization",
    "data-platform",
    "alex.kim",
    "completed",
    "batch",
    { cpu: 512, memoryGb: 2048, replicas: 64 },
    "2026-07-09T23:00:00Z",
    184,
    500,
    { cell: "ord-cpu-03", startedAt: "2026-07-09T23:04:00Z", progress: 100 },
  ),
  wl(
    "wrk-834c",
    "vision-pretrain-2b",
    "multimodal",
    "irene.okafor",
    "checkpointing",
    "batch",
    { cpu: 128, memoryGb: 1024, accelerator: "TPU v5p", acceleratorCount: 64, replicas: 16, topology: "4x4 slice" },
    "2026-07-09T19:32:00Z",
    3390,
    7800,
    { cell: "gcp-uscentral-tpu-01", startedAt: "2026-07-09T19:46:00Z", progress: 41 },
  ),
  wl(
    "wrk-57ee",
    "serve-canary-bench",
    "inference",
    "liam.jones",
    "failed",
    "interactive",
    { cpu: 32, memoryGb: 256, accelerator: "TPU v5p", acceleratorCount: 4, replicas: 4 },
    "2026-07-10T06:56:00Z",
    38,
    400,
    { cell: "iad-gpu-01", startedAt: "2026-07-10T06:59:00Z", progress: 24 },
  ),
  wl(
    "wrk-2ae1",
    "safety-redteam-live",
    "safety",
    "zoe.martin",
    "running",
    "production",
    { cpu: 64, memoryGb: 512, accelerator: "TPU v5p", acceleratorCount: 8, replicas: 8, topology: "single slice" },
    "2026-07-10T08:21:00Z",
    622,
    1600,
    { cell: "iad-gpu-01", startedAt: "2026-07-10T08:22:00Z", progress: 52 },
  ),
  wl(
    "wrk-d409",
    "embedding-refresh",
    "retrieval",
    "ravi.singh",
    "planning",
    "batch",
    { cpu: 128, memoryGb: 512, accelerator: "TPU v4", acceleratorCount: 16, replicas: 16 },
    "2026-07-10T08:28:00Z",
    0,
    700,
    { progress: 5 },
  ),
  wl(
    "wrk-7c92",
    "code-model-distill",
    "foundation-models",
    "maya.chen",
    "preempting",
    "batch",
    { cpu: 96, memoryGb: 768, accelerator: "TPU v6e", acceleratorCount: 16, replicas: 4 },
    "2026-07-09T14:10:00Z",
    1910,
    2400,
    { cell: "iad-gpu-01", startedAt: "2026-07-09T14:26:00Z", progress: 77 },
  ),
  wl(
    "wrk-316f",
    "dataset-quality-map",
    "data-platform",
    "alex.kim",
    "running",
    "batch",
    { cpu: 256, memoryGb: 1024, replicas: 32 },
    "2026-07-10T04:10:00Z",
    92,
    250,
    { cell: "ord-cpu-03", startedAt: "2026-07-10T04:12:00Z", progress: 83 },
  ),
];

const sharedTimeline: T.TimelineEvent[] = [
  {
    id: "evt-1",
    timestamp: "2026-07-10T06:01:32Z",
    title: "Gang committed",
    detail: "All 8 workers passed the launch barrier in iad-gpu-02.",
    severity: "success",
    actor: "cell-scheduler",
  },
  {
    id: "evt-2",
    timestamp: "2026-07-10T05:59:18Z",
    title: "Capacity lease activated",
    detail: "Lease lse-8c14 activated with 64 TPU v5p accelerators.",
    severity: "info",
    actor: "capacity-controller",
  },
  {
    id: "evt-3",
    timestamp: "2026-07-10T05:44:05Z",
    title: "Placement selected",
    detail: "iad-gpu-02 won on locality, scarcity, and expected cost.",
    severity: "info",
    actor: "global-scheduler",
  },
  {
    id: "evt-4",
    timestamp: "2026-07-10T05:42:00Z",
    title: "Workload admitted",
    detail: "Standard-band admission passed budget and fair-share checks.",
    severity: "success",
    actor: "admission-controller",
  },
];

const sharedLogs: T.LogEntry[] = [
  {
    id: "log-1",
    timestamp: "2026-07-10T08:35:44.102Z",
    level: "INFO",
    source: "trainer",
    message: "step=4820 loss=1.842 grad_norm=0.918 tokens_per_second=184220",
  },
  {
    id: "log-2",
    timestamp: "2026-07-10T08:35:32.731Z",
    level: "INFO",
    source: "checkpoint",
    message: "async checkpoint 4800 committed to gs://eyvan-checkpoints/llama-70b-sft-v4",
  },
  {
    id: "log-3",
    timestamp: "2026-07-10T08:34:51.443Z",
    level: "WARN",
    source: "input-pipeline",
    message: "shard 119 read latency 842ms exceeded 750ms target",
  },
  {
    id: "log-4",
    timestamp: "2026-07-10T08:34:42.209Z",
    level: "INFO",
    source: "trainer",
    message: "step=4810 loss=1.849 grad_norm=0.925 tokens_per_second=183904",
  },
  {
    id: "log-5",
    timestamp: "2026-07-10T08:33:59.809Z",
    level: "DEBUG",
    source: "scheduler",
    message: "lease heartbeat accepted generation=12 expires_in=119s",
  },
];

function detailFor(workload: T.WorkloadSummary): T.WorkloadDetail {
  const accelerator = workload.resources.accelerator ?? "CPU";
  const count = Math.min(workload.resources.replicas, 8);
  return {
    ...workload,
    command: "python -m easydel.scripts.elarge --config configs/llama_70b_sft.yaml",
    checkpointUri: "gs://eyvan-checkpoints/llama-70b-sft-v4/step-4800",
    leaseId: workload.cell ? `lse-${workload.id.slice(4)}` : undefined,
    labels: { environment: "production", cost_center: workload.project, checkpointable: "true" },
    allocation: Array.from({ length: count }, (_, i) => ({
      host: `${workload.cell ?? "pending"}-worker-${String(i + 1).padStart(2, "0")}`,
      rack: `rack-${Math.floor(i / 4) + 3}`,
      resource: `${Math.max(1, Math.floor((workload.resources.acceleratorCount ?? 0) / count))}x ${accelerator}`,
      state: workload.status === "provisioning" && i > 4 ? "starting" : "ready",
    })),
    timeline: sharedTimeline.map((e) => ({ ...e, id: `${workload.id}-${e.id}` })),
    logs: sharedLogs.map((e) => ({ ...e, id: `${workload.id}-${e.id}` })),
  };
}

const mkCell = (
  id: string,
  name: string,
  backend: string,
  region: string,
  zone: string,
  status: T.Cell["status"],
  utilization: number,
  activeWorkloads: number,
  queuedWorkloads: number,
  topology: string,
  res: Array<[string, number, number]>,
  lastHeartbeat: string,
): T.Cell => ({
  id,
  name,
  backend,
  region,
  zone,
  status,
  utilization,
  activeWorkloads,
  queuedWorkloads,
  topology,
  resources: res.map(([r, used, total]) => ({ name: r, used, total })),
  lastHeartbeat,
});

export const mockCells: T.Cell[] = [
  mkCell(
    "cell-iad-gpu-01",
    "iad-gpu-01",
    "AWS EC2",
    "us-east",
    "iad-a",
    "healthy",
    86,
    12,
    3,
    "8 racks / EFA fabric",
    [
      ["TPU v5p", 112, 128],
      ["TPU v6e", 40, 64],
      ["CPU", 1830, 2304],
    ],
    "2026-07-10T08:36:18Z",
  ),
  mkCell(
    "cell-iad-gpu-02",
    "iad-gpu-02",
    "Kubernetes",
    "us-east",
    "iad-c",
    "healthy",
    74,
    8,
    1,
    "4 TPU islands / NVLink",
    [
      ["TPU v5p", 88, 128],
      ["TPU v5e", 28, 32],
      ["CPU", 970, 1536],
    ],
    "2026-07-10T08:36:17Z",
  ),
  mkCell(
    "cell-fra-gpu-01",
    "fra-gpu-01",
    "Kubernetes",
    "eu-central",
    "fra-b",
    "degraded",
    63,
    6,
    2,
    "6 racks / RoCE",
    [
      ["TPU v5e", 54, 96],
      ["TPU v4", 22, 32],
      ["CPU", 620, 1024],
    ],
    "2026-07-10T08:36:02Z",
  ),
  mkCell(
    "cell-gcp-tpu-01",
    "gcp-uscentral-tpu-01",
    "GKE / TPU",
    "us-central",
    "usc1-b",
    "healthy",
    81,
    5,
    1,
    "v5p slices / 4x4-8x8",
    [
      ["TPU v5p", 192, 256],
      ["CPU", 410, 512],
      ["RAM TB", 8, 12],
    ],
    "2026-07-10T08:36:13Z",
  ),
  mkCell(
    "cell-ord-cpu-03",
    "ord-cpu-03",
    "Bare metal",
    "us-central",
    "ord-2",
    "maintenance",
    46,
    11,
    0,
    "12 racks / 100GbE",
    [
      ["CPU", 2040, 4608],
      ["RAM TB", 18, 36],
      ["NVMe TB", 220, 384],
    ],
    "2026-07-10T08:35:58Z",
  ),
];

const mkLease = (
  id: string,
  workloadId: string | undefined,
  owner: string,
  cell: string,
  resource: string,
  amount: string,
  cls: T.CapacityLease["class"],
  state: T.CapacityLease["state"],
  expiresAt: string,
  spendPerHour: number,
): T.CapacityLease => ({
  id,
  ...(workloadId ? { workloadId } : {}),
  owner,
  cell,
  resource,
  amount,
  class: cls,
  state,
  expiresAt,
  spendPerHour,
});

export const mockLeases: T.CapacityLease[] = [
  mkLease(
    "lse-9f31",
    "wrk-9f31",
    "foundation-models",
    "iad-gpu-02",
    "TPU v5p",
    "64 accelerators / 8 hosts",
    "reserved",
    "active",
    "2026-07-10T10:36:00Z",
    724,
  ),
  mkLease(
    "lse-2ae1",
    "wrk-2ae1",
    "safety",
    "iad-gpu-01",
    "TPU v5p",
    "8 accelerators / 1 host",
    "on_demand",
    "active",
    "2026-07-10T09:02:00Z",
    91,
  ),
  mkLease(
    "lse-c711",
    "wrk-c711",
    "evals",
    "fra-gpu-01",
    "TPU v5e",
    "8 accelerators / 8 hosts",
    "spot",
    "activating",
    "2026-07-10T09:20:00Z",
    38,
  ),
  mkLease(
    "lse-warm-8a",
    undefined,
    "platform",
    "iad-gpu-01",
    "TPU v6e",
    "16 accelerators / 2 hosts",
    "reserved",
    "revoking",
    "2026-07-10T08:45:00Z",
    104,
  ),
];

const mkBudget = (
  id: string,
  owner: string,
  scope: T.Budget["scope"],
  spent: number,
  limit: number,
  forecast: number,
  enforcement: T.Budget["enforcement"],
): T.Budget => ({ id, owner, scope, spent, limit, forecast, period: "July 2026", enforcement });

export const mockBudgets: T.Budget[] = [
  mkBudget("bdg-org", "Eyvan Research", "organization", 124380, 180000, 168200, "soft"),
  mkBudget("bdg-foundation", "foundation-models", "project", 52740, 68000, 73400, "hard"),
  mkBudget("bdg-alignment", "alignment", "project", 21980, 42000, 36750, "soft"),
  mkBudget("bdg-multimodal", "multimodal", "project", 18640, 30000, 31500, "hard"),
  mkBudget("bdg-maya", "maya.chen", "user", 11220, 18000, 16200, "soft"),
];

const mkPolicy = (
  id: string,
  name: string,
  scope: string,
  type: T.SchedulingPolicy["type"],
  summary: string,
  preemptionEnabled: boolean,
  crossRegionTransferPolicy: T.SchedulingPolicy["crossRegionTransferPolicy"],
  crossRegionAllowedBuckets: string[],
  updatedAt: string,
): T.SchedulingPolicy => ({
  id,
  name,
  scope,
  type,
  summary,
  preemptionEnabled,
  crossRegionTransferPolicy,
  crossRegionAllowedBuckets,
  crossRegionAllowMultiregion: true,
  updatedAt,
});

export const mockPolicies: T.SchedulingPolicy[] = [
  mkPolicy(
    "pol-priority",
    "Production priority bands",
    "all cells",
    "priority",
    "production > interactive > batch; aging after 4 hours",
    true,
    "allow",
    [],
    "2026-07-08T13:40:00Z",
  ),
  mkPolicy(
    "pol-drf",
    "Hierarchical fair share",
    "organization / project / user",
    "fairness",
    "Weighted DRF with revocable borrowing and reservation accounting",
    true,
    "allow",
    [],
    "2026-07-07T09:22:00Z",
  ),
  mkPolicy(
    "pol-preempt",
    "Whole-gang preemption",
    "TPU and TPU pools",
    "preemption",
    "Checkpoint grace 180s; max 2 preemptions per workload per hour",
    true,
    "warn",
    [],
    "2026-07-09T17:12:00Z",
  ),
  mkPolicy(
    "pol-locality",
    "Dataset locality preference",
    "training workloads",
    "placement",
    "Prefer cached shards when transfer delta exceeds 90 seconds",
    true,
    "ban",
    ["example-shared-datasets"],
    "2026-07-06T11:04:00Z",
  ),
  mkPolicy(
    "pol-carbon",
    "Low-carbon batch placement",
    "batch band",
    "placement",
    "Apply regional carbon score after deadline and data constraints",
    false,
    "allow",
    [],
    "2026-07-02T08:00:00Z",
  ),
];

const mkAudit = (
  id: string,
  timestamp: string,
  action: string,
  actor: string,
  target: string,
  category: T.AuditEvent["category"],
  severity: T.AuditEvent["severity"],
  detail: string,
  requestId: string,
): T.AuditEvent => ({ id, timestamp, action, actor, target, category, severity, detail, requestId });

export const mockAuditEvents: T.AuditEvent[] = [
  mkAudit(
    "aud-7712",
    "2026-07-10T08:35:12Z",
    "lease.renewed",
    "cell-scheduler/iad-gpu-02",
    "lse-9f31",
    "capacity",
    "info",
    "Lease generation advanced from 11 to 12 for 64 TPU v5p accelerators.",
    "req-e8d12c",
  ),
  mkAudit(
    "aud-7711",
    "2026-07-10T08:31:40Z",
    "workload.preemption_started",
    "global-scheduler",
    "wrk-7c92",
    "workload",
    "warning",
    "Batch gang selected as a complete victim for production workload wrk-2ae1.",
    "req-f9a203",
  ),
  mkAudit(
    "aud-7709",
    "2026-07-10T08:28:03Z",
    "workload.submitted",
    "ravi.singh",
    "wrk-d409",
    "workload",
    "success",
    "Embedding refresh admitted to the batch priority band.",
    "req-b61dd4",
  ),
  mkAudit(
    "aud-7706",
    "2026-07-10T08:12:55Z",
    "cell.degraded",
    "health-controller",
    "fra-gpu-01",
    "system",
    "critical",
    "Provision success for TPU v5e fell below 70% over the last 15 minutes.",
    "req-6cd18b",
  ),
  mkAudit(
    "aud-7704",
    "2026-07-10T07:58:20Z",
    "budget.threshold_crossed",
    "budget-controller",
    "foundation-models",
    "budget",
    "warning",
    "Monthly forecast reached 108% of the hard project budget.",
    "req-52c137",
  ),
  mkAudit(
    "aud-7698",
    "2026-07-10T07:40:11Z",
    "policy.updated",
    "admin@eyvan",
    "pol-preempt",
    "policy",
    "info",
    "Checkpoint grace increased from 120 to 180 seconds.",
    "req-43ce80",
  ),
];

export const mockDashboardData: T.DashboardData = {
  health: { status: "demo", service: "eyvan" },
  overview: {
    queued: 18,
    running: 42,
    fleetUtilization: 74,
    monthlySpend: 124380,
    monthlyBudget: 180000,
    successRate: 97.8,
    queueTrend: [
      { label: "02:00", submitted: 7, admitted: 4 },
      { label: "03:00", submitted: 10, admitted: 6 },
      { label: "04:00", submitted: 8, admitted: 8 },
      { label: "05:00", submitted: 14, admitted: 7 },
      { label: "06:00", submitted: 12, admitted: 9 },
      { label: "07:00", submitted: 21, admitted: 11 },
      { label: "08:00", submitted: 18, admitted: 13 },
    ],
    priorityQueue: [
      { priority: "production", count: 1, oldestMinutes: 2 },
      { priority: "interactive", count: 3, oldestMinutes: 11 },
      { priority: "batch", count: 14, oldestMinutes: 286 },
    ],
    fleetBreakdown: [
      { resource: "TPU v5p", used: 208, total: 256, pending: 16 },
      { resource: "TPU v6e", used: 40, total: 64, pending: 32 },
      { resource: "TPU v4", used: 192, total: 256, pending: 64 },
      { resource: "CPU cores", used: 5870, total: 9984, pending: 384 },
    ],
    alerts: [
      {
        id: "alert-fra",
        severity: "critical",
        title: "TPU v5e capacity degraded in fra-gpu-01",
        detail: "Provision success is 64%; new interactive work is preferring us-east.",
        timestamp: "2026-07-10T08:12:55Z",
      },
      {
        id: "alert-budget",
        severity: "warning",
        title: "Foundation models forecast above budget",
        detail: "Current forecast is $73.4k against a $68k hard limit.",
        timestamp: "2026-07-10T07:58:20Z",
      },
    ],
  },
  workloads: mockWorkloads,
  cells: mockCells,
  leases: mockLeases,
  budgets: mockBudgets,
  policies: mockPolicies,
  auditEvents: mockAuditEvents,
  access: { fleetInventory: true, fleetAudit: true },
};

export const getMockWorkload = (id: string): T.WorkloadDetail | undefined => {
  const workload = mockWorkloads.find((i) => i.id === id);
  return workload ? detailFor(workload) : undefined;
};

export const mockAvailableShapes: T.AvailableShape[] = [
  {
    fleet: "research",
    pool: "research-v6e-8-us-east5-a",
    shape: "v6e-8",
    capacityClass: "spot",
    region: "us-east5",
    zone: "us-east5-a",
  },
  {
    fleet: "research",
    pool: "research-v6e-8-us-east5-b",
    shape: "v6e-8",
    capacityClass: "spot",
    region: "us-east5",
    zone: "us-east5-b",
  },
  {
    fleet: "research",
    pool: "research-cpu-16",
    shape: "cpu-16",
    capacityClass: "on_demand",
    region: "us-east5",
    zone: "us-east5-a",
  },
];

export function createMockWorkload(input: T.SubmitWorkloadInput): T.WorkloadDetail {
  const workload: T.WorkloadSummary = {
    id: `wrk-${randHex(4)}`,
    name: input.name ?? `${input.fleet}/${input.shape}`,
    org: "demo",
    project: "demo",
    user: "dashboard",
    status: "planning",
    priority: input.priority,
    resources: { cpu: 0, memoryGb: 0, replicas: input.pods, accelerator: input.shape },
    submittedAt: isoNow(),
    progress: 2,
    budgetSpent: 0,
    budgetLimit: 0,
  };
  mockWorkloads.unshift(workload);
  const detail = detailFor(workload);
  detail.command = input.command;
  detail.labels = input.labels;
  return detail;
}

const RUN_STARTED = 1792627200;
const makeMockRun = (
  run_id: string,
  name: string,
  opts: Partial<T.RunSummary> & { status: T.RunSummary["status"]; duration_s: number },
): T.RunSummary => ({
  run_id,
  org_id: "demo",
  project_id: "rl",
  name,
  group: null,
  tags: [],
  workload_id: null,
  attempts: 1,
  started_at: RUN_STARTED,
  updated_at: RUN_STARTED + opts.duration_s,
  last_step: null,
  keys_count: 4,
  summary: {},
  owner: "alice",
  visibility: "team",
  shared_with: [],
  experiment_id: null,
  experiment: null,
  pinned: false,
  notes_count: 0,
  latest_metrics: {},
  ...opts,
});

export const mockRuns: T.RunSummary[] = [
  makeMockRun("pong-seed-3", "ppo-atari/pong-s3", {
    group: "sweep-3",
    tags: ["pong", "seed=3"],
    status: "running",
    workload_id: mockWorkloads[0].id,
    attempts: 3,
    last_step: 330,
    summary: { best_return: 21, "loss/policy": 0.031 },
    experiment_id: "exp-pong-speedrun",
    experiment: "Atari Pong Speedrun",
    pinned: true,
    notes_count: 2,
    duration_s: 4200,
    latest_metrics: { "loss/policy": 0.031, "reward/mean": 20.4, "system/sps": 9120 },
  }),
  makeMockRun("grpo-math", "grpo/math-7b", {
    group: "grpo-math",
    tags: ["grpo", "math"],
    status: "running",
    last_step: 260,
    summary: { mean_reward: 0.71 },
    owner: "bob",
    experiment_id: "exp-grpo-math",
    experiment: "GRPO Math Reasoning",
    notes_count: 1,
    duration_s: 4200,
    latest_metrics: { "reward/mean": 0.71, "policy/kl": 0.018 },
  }),
  makeMockRun("pong-seed-1", "ppo-atari/pong-s1", {
    group: "sweep-3",
    tags: ["pong", "seed=1"],
    status: "finished",
    last_step: 400,
    summary: { best_return: 21 },
    owner: "bob",
    visibility: "shared",
    shared_with: ["alice"],
    experiment_id: "exp-pong-speedrun",
    experiment: "Atari Pong Speedrun",
    duration_s: 3600,
    latest_metrics: { "loss/policy": 0.038, "reward/mean": 21.0, "system/sps": 8940 },
  }),
  makeMockRun("diverged", "ppo-atari/lr-1e3", {
    group: "sweep-3",
    tags: ["lr=1e-3"],
    status: "failed",
    last_step: 118,
    summary: { reason: "KL guard crossed" },
    owner: "carol",
    experiment_id: "exp-pong-speedrun",
    experiment: "Atari Pong Speedrun",
    notes_count: 1,
    duration_s: 2400,
    latest_metrics: { "loss/policy": 0.89, "reward/mean": -14.2 },
  }),
  makeMockRun("offline-eval", "offline-eval", {
    tags: ["offline"],
    status: "unknown",
    keys_count: 0,
    visibility: "private",
    duration_s: 1200,
  }),
];

export function getMockRun(runId: string): T.RunDetail | undefined {
  const run = mockRuns.find((c) => c.run_id === runId);
  if (!run) return undefined;
  const grpo = run.run_id === "grpo-math";
  return cloneMock({
    ...run,
    config: grpo
      ? { algo: "grpo", model: "math-7b", group_size: 8, max_tokens: 1024 }
      : { algo: "ppo", env: "Pong-v5", seed: 3, learning_rate: 0.00025, num_envs: 64 },
    keys: grpo
      ? ["reward/mean", "groups/zero_variance_frac", "policy/kl", "system/tokens_per_second"]
      : run.keys_count
        ? ["loss/policy", "loss/value", "reward/mean", "system/sps"]
        : [],
    axes: ["env_steps"],
    hist_keys: run.keys_count ? ["advantages", "policy/logits"] : [],
    episodes: { train: run.keys_count && !grpo ? 10560 : 0, eval: run.keys_count && !grpo ? 80 : 0 },
    episode_axes: ["env_steps"],
    envs: run.keys_count ? ["Pong-v5"] : [],
    actors: run.keys_count ? 32 : 0,
    rollouts: run.run_id.startsWith("pong") ? 4 : 0,
    completion_groups: grpo ? 32 : 0,
    table_keys: run.keys_count ? ["eval/cases"] : [],
    media_keys: run.keys_count ? ["eval/frame"] : [],
    attempt_list: Array.from({ length: run.attempts }, (_, i) => ({
      attempt: i + 1,
      started_at: run.started_at + i * 1400,
      first_step: i * 110,
      last_step: i === run.attempts - 1 ? run.last_step : (i + 1) * 110,
      status:
        i === run.attempts - 1 ? (run.status === "running" || run.status === "unknown" ? null : run.status) : "aborted",
    })),
    stats: { records: 1320, dropped: { keys: 0, rate: 2, invalid: 0, queue: 0 }, spilled: 1 },
    errors: [],
  });
}

const trackingX = (run: T.RunDetail, step: number, x: string): number | null =>
  x === "time" ? run.started_at + step * 12 : x === "env_steps" ? step * 8192 : x === "step" ? step : null;

export function getMockRunSeries(run: T.RunDetail, keys: string[], x: string, points: number): T.RunSeriesResponse {
  const xFor = (step: number) => trackingX(run, step, x) ?? step;
  const total = (run.last_step ?? 0) + 1;
  const n = Math.min(total, Math.max(1, Math.floor(points)));
  const series = keys
    .filter((k) => run.keys.includes(k))
    .map(
      (key): T.RunSeries => ({
        key,
        rank: 0,
        total,
        downsampled: total > n,
        nonfinite: 0,
        points: Array.from({ length: n }, (_, i) => {
          const step = n === 1 ? 0 : (i * (total - 1)) / (n - 1);
          const y =
            key === "system/sps"
              ? 9000 + Math.sin(step / 13) * 300
              : key === "reward/mean"
                ? Math.min(21, -20 + step / 7) + Math.sin(step / 11)
                : Math.exp(-step / 100) * (key === "loss/value" ? 10 : 0.4) + Math.sin(step / 9) * 0.02;
          const spread = total > n ? Math.abs(y) * 0.08 : 0;
          return [xFor(step), y, y - spread, y + spread];
        }),
        attempts: run.attempt_list.map((a) => ({ attempt: a.attempt, first_x: xFor(a.first_step ?? 0) })),
        replayed: [],
      }),
    );
  return { run_id: run.run_id, x, series };
}

export function getMockRunHistograms(run: T.RunDetail, options: T.RunHistogramsOptions): T.RunHistogramsResponse {
  const x = options.x ?? "step";
  const total =
    run.hist_keys?.includes(options.key) && trackingX(run, 0, x) !== null && (options.rank ?? 0) === 0 ? 67 : 0;
  const n = Math.min(total, options.points ?? 200);
  const bins = options.bins ?? 64;
  const edges = total ? Array.from({ length: bins + 1 }, (_, i) => -4 + (i * 8) / bins) : [];
  return {
    run_id: run.run_id,
    key: options.key,
    rank: options.rank ?? 0,
    x,
    edges,
    total,
    downsampled: total > n,
    columns: Array.from({ length: n }, (_, i) => {
      const p = n === 1 ? 1 : i / (n - 1);
      const step = Math.round(p * (run.last_step ?? 0));
      const std = (options.key === "advantages" ? 1.4 : 2) * Math.exp(-p * 3) + 0.35;
      const counts = edges
        .slice(1)
        .map((r, j) => Math.round((180 * Math.exp(-(((r + edges[j]) / 2 - 0.05) ** 2) / (2 * std ** 2))) / std));
      return {
        x: trackingX(run, step, x)!,
        step,
        attempt: Math.min(run.attempts, 1 + Math.floor(p * run.attempts)),
        counts,
        n: counts.reduce((a, b) => a + b, 0),
        under: 0,
        over: 0,
        nonfinite: 0,
        min: -3 * std,
        max: 3 * std,
        mean: 0.05,
        std,
      };
    }),
  };
}

function demoEpisodes(run: T.RunDetail): T.RunEpisode[] {
  if (!run.episodes?.train) return [];
  const episodes: T.RunEpisode[] = [];
  const end = run.last_step ?? 330;
  for (let i = 0; i < 80; i++) {
    const p = i / 79;
    const step = Math.round(p * end);
    const center = -21 + (41 * (1 - Math.exp(-4 * p))) / (1 - Math.exp(-4));
    const spread = 0.6 + 8 * Math.sin(Math.PI * p) ** 2;
    for (let actor = 0; actor < 32; actor++) {
      const ret =
        actor === 23
          ? Math.min(4.1, center)
          : Math.max(-21, Math.min(21, center + Math.sin(actor * 2.1 + i * 0.8) * spread));
      episodes.push({
        t: run.started_at + step * 12 + actor / 100,
        step,
        ret,
        length: Math.round(1100 - center * 22 + Math.cos(actor + i) * 70),
        success: ret > 15,
        kind: "train",
        actor: String(actor),
        env: "Pong-v5",
        seed: 3,
        policy_version: step,
        learner_version: step + (actor === 23 ? 6 : actor % 5 === 0 ? 4 : actor % 3),
        checkpoint: null,
        x: { env_steps: step * 8192 },
        extra: {},
        attempt: Math.min(run.attempts, 1 + Math.floor(p * run.attempts)),
        rank: Math.floor(actor / 8),
        replayed: false,
      });
    }
    if (i % 10 === 9) {
      for (let sample = 0; sample < 10; sample++) {
        episodes.push({
          ...episodes[episodes.length - 1],
          kind: "eval",
          actor: null,
          checkpoint: `ckpt-${String(step).padStart(4, "0")}`,
          ret: Math.min(21, center + 0.5 + Math.sin(sample) * 0.6),
          t: run.started_at + step * 12 + 1 + sample / 100,
          rank: 0,
        });
      }
    }
  }
  if (run.attempts > 1) episodes.push(...episodes.slice(-32).map((ep) => ({ ...ep, attempt: 1, replayed: true })));
  return episodes;
}

export function getMockRunEpisodes(run: T.RunDetail, options: T.RunEpisodesOptions = {}): T.RunEpisodesResponse {
  const all = demoEpisodes(run)
    .filter(
      (ep) =>
        (!options.kind || ep.kind === options.kind) &&
        (options.actor === undefined || ep.actor === options.actor) &&
        (options.env === undefined || ep.env === options.env) &&
        (options.includeReplayed || !ep.replayed),
    )
    .sort((a, b) => b.t - a.t || b.attempt - a.attempt);
  const offset = options.offset ?? 0;
  return { episodes: all.slice(offset, offset + (options.limit ?? 100)), total: all.length };
}

const finiteMean = (values: number[]) => (values.length ? values.reduce((s, v) => s + v, 0) / values.length : null);
function percentile(values: number[], p: number): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = p * (sorted.length - 1);
  return sorted[Math.floor(idx)] + (sorted[Math.ceil(idx)] - sorted[Math.floor(idx)]) * (idx % 1);
}

export function getMockEpisodeCurve(run: T.RunDetail, options: T.EpisodeCurveOptions = {}): T.EpisodeCurveResponse {
  const metric = options.metric ?? "return";
  const kind = options.kind ?? "train";
  const x = options.x ?? "step";
  const raw = demoEpisodes(run);
  const eligible = raw.filter(
    (ep) =>
      !ep.replayed &&
      ep.kind === kind &&
      (options.env === undefined || ep.env === options.env) &&
      (options.actor === undefined || ep.actor === options.actor) &&
      trackingX(run, ep.step!, x) !== null,
  );
  const n = Math.min(options.points ?? 200, eligible.length);
  return {
    run_id: run.run_id,
    metric,
    kind,
    x,
    total: eligible.length,
    nonfinite: 0,
    replayed_excluded: raw.filter((ep) => ep.replayed).length,
    buckets: Array.from({ length: n }, (_, i) => {
      const batch = eligible.slice(Math.floor((i * eligible.length) / n), Math.floor(((i + 1) * eligible.length) / n));
      const values = batch.map((ep) => Number(metric === "return" ? ep.ret : ep.length));
      const xs = batch.map((ep) => trackingX(run, ep.step!, x)!);
      return {
        x: finiteMean(xs)!,
        x_min: Math.min(...xs),
        x_max: Math.max(...xs),
        count: batch.length,
        mean: finiteMean(values),
        min: Math.min(...values),
        max: Math.max(...values),
        p5: percentile(values, 0.05),
        p25: percentile(values, 0.25),
        p50: percentile(values, 0.5),
        p75: percentile(values, 0.75),
        p95: percentile(values, 0.95),
        success_rate: finiteMean(batch.map((ep) => Number(ep.success))),
      };
    }),
  };
}

export function getMockEpisodeBreakdown(
  run: T.RunDetail,
  options: T.EpisodeBreakdownOptions = {},
): T.EpisodeBreakdownResponse {
  const episodes = demoEpisodes(run);
  const selected = episodes.filter((ep) => !ep.replayed && ep.kind === (options.kind ?? "train"));
  const actors = [...new Set(selected.map((ep) => ep.actor))]
    .sort((a, b) => (a === null ? 1 : b === null ? -1 : Number(a) - Number(b)))
    .map((actor) => {
      const all = selected.filter((ep) => ep.actor === actor);
      const win = all.slice(-(options.last ?? 200));
      const vals = win.map((ep) => Number(ep.ret));
      const lags = win.map((ep) => ep.learner_version! - ep.policy_version!);
      return {
        actor,
        count: all.length,
        window: win.length,
        mean_return: finiteMean(vals),
        p50_return: percentile(vals, 0.5),
        last_return: vals.at(-1) ?? null,
        mean_length: finiteMean(win.map((ep) => ep.length!)),
        success_rate: finiteMean(win.map((ep) => Number(ep.success))),
        mean_lag: finiteMean(lags),
        max_lag: lags.length ? Math.max(...lags) : null,
        last_t: win.at(-1)!.t,
      };
    });
  const lags = episodes
    .filter((ep) => !ep.replayed && ep.kind === "train")
    .map((ep) => ep.learner_version! - ep.policy_version!);
  const evaluations = episodes.filter((ep) => !ep.replayed && ep.kind === "eval");
  const evals = [...new Set(evaluations.map((ep) => ep.checkpoint))].map((checkpoint) => {
    const batch = evaluations.filter((ep) => ep.checkpoint === checkpoint);
    const vals = batch.map((ep) => Number(ep.ret));
    const mean = finiteMean(vals)!;
    return {
      checkpoint,
      policy_version: batch[0].policy_version,
      step: batch[0].step,
      count: batch.length,
      mean_return: mean,
      std_return: Math.sqrt(finiteMean(vals.map((v) => (v - mean) ** 2))!),
      min_return: Math.min(...vals),
      max_return: Math.max(...vals),
      success_rate: finiteMean(batch.map((ep) => Number(ep.success))),
      mean_length: finiteMean(batch.map((ep) => ep.length!)),
      first_t: batch[0].t,
      best: false,
    };
  });
  const best = [...evals].sort((a, b) => b.mean_return - a.mean_return)[0];
  if (best) best.best = true;
  return {
    actors,
    envs: selected.length
      ? [
          {
            env: "Pong-v5",
            count: selected.length,
            mean_return: finiteMean(selected.map((e) => Number(e.ret))),
            success_rate: finiteMean(selected.map((e) => Number(e.success))),
          },
        ]
      : [],
    lag: {
      counts: Array.from({ length: 16 }, (_, i) => lags.filter((l) => l === i).length),
      over: lags.filter((l) => l >= 16).length,
      negative: lags.filter((l) => l < 0).length,
      count: lags.length,
      p50: percentile(lags, 0.5),
      p95: percentile(lags, 0.95),
      max: lags.length ? Math.max(...lags) : null,
    },
    evals,
    replayed_excluded: episodes.filter((ep) => ep.replayed).length,
  };
}

const DEMO_PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0ioAAAAASUVORK5CYII=";
const demoBlob: T.BlobRef = { sha256: "d".repeat(64), content_type: "image/png", bytes: 68, available: true };

function demoRollouts(run: T.RunDetail): T.RunRollout[] {
  return Array.from({ length: run.rollouts ?? 0 }, (_, i) => {
    const length = 180 + i * 20;
    return {
      id: `a1-r0-demo-${i}-0`,
      episode_id: `pong-${812 + i}`,
      t: run.started_at + 3000 + i * 30,
      step: 250 + i,
      actor: String(i),
      env: "Pong-v5",
      kind: i === 3 ? "eval" : "train",
      policy_version: 260,
      length,
      attempt: 1,
      rank: 0,
      seq: i,
      line: 0,
      replayed: false,
      ret: 18 - i,
      video: null,
      fps: 30,
      x: { env_steps: (250 + i) * 8192 },
      action_names: ["NOOP", "FIRE", "RIGHT", "LEFT"],
      actions: Array.from({ length }, (_, t) => Math.floor(t / 8) % 4),
      tracks: {
        reward: Array.from({ length }, (_, t) => (t % 31 === 30 ? 1 : t % 57 === 56 ? -1 : 0)),
        value: Array.from({ length }, (_, t) => 0.6 + Math.sin(t / 18 + i) * 0.3),
        entropy: Array.from({ length }, (_, t) => 0.7 + Math.cos(t / 23) * 0.2),
        done: Array.from({ length }, (_, t) => Number(t === length - 1)),
      },
    };
  });
}

export function getMockRunRollouts(run: T.RunDetail, options: T.RunRolloutsOptions = {}): T.RunRolloutsResponse {
  const all = demoRollouts(run)
    .filter(
      (i) => (!options.kind || i.kind === options.kind) && (options.actor === undefined || i.actor === options.actor),
    )
    .reverse();
  const offset = options.offset ?? 0;
  return {
    total: all.length,
    rollouts: all
      .slice(offset, offset + (options.limit ?? 50))
      .map(({ tracks, actions: _a, ...s }) => ({ ...s, track_names: Object.keys(tracks) })),
  };
}
export const getMockRunRollout = (run: T.RunDetail, id: string) => demoRollouts(run).find((i) => i.id === id);

function demoCompletions(run: T.RunDetail): T.RunCompletion[] {
  return Array.from({ length: run.completion_groups ?? 0 }, (_, i) => {
    const step = 230 + Math.floor(i / 8) * 10;
    const zero = i % 8 === 7;
    const responses = Array.from({ length: 8 }, (_, j) => {
      const correct = zero ? 0 : Number((i + j) % 3 !== 0);
      const format = zero ? 1 : Number(j !== 2);
      return {
        text:
          j === 0
            ? "<b>x</b>\nThis is literal model output, not markup."
            : `Let us reason carefully. ${j % 3 === 0 ? "The answer is 41." : "The answer is 42."}\n\\boxed{${j % 3 === 0 ? 41 : 42}}`,
        rewards: { correct, format: format * 0.2 },
        reward: correct + format * 0.2,
        advantage: 0,
        tokens: j === 6 ? 1024 : 160 + j * 32,
        kl: 0.01 + j * 0.003,
        truncated: j === 6,
      };
    });
    const mean = responses.reduce((s, r) => s + r.reward, 0) / 8;
    const std = Math.sqrt(responses.reduce((s, r) => s + (r.reward - mean) ** 2, 0) / 8);
    responses.forEach((r) => {
      r.advantage = std < 1e-8 ? 0 : (r.reward - mean) / std;
    });
    return {
      id: `a1-r0-demo-${i}-0`,
      group: `g-${808 + i}`,
      step,
      t: run.started_at + step * 12 + i,
      prompt: "What is 6 × 7? Explain your reasoning. <prompt>",
      answer: "42",
      policy_version: step,
      responses,
      k: 8,
      mean_reward: mean,
      std_reward: std,
      pass_rate: zero ? 1 : responses.filter((r) => r.reward > 0).length / 8,
      zero_variance: zero,
      mean_tokens: responses.reduce((s, r) => s + r.tokens, 0) / 8,
      truncated: 1,
      attempt: 1,
      rank: 0,
      replayed: false,
    };
  });
}

export function getMockRunCompletions(
  run: T.RunDetail,
  options: T.RunCompletionsOptions = {},
): T.RunCompletionsResponse {
  const all = demoCompletions(run);
  const selected = all
    .filter((i) => options.step === undefined || i.step === options.step)
    .sort((a, b) =>
      options.sort === "zero_variance"
        ? Number(b.zero_variance) - Number(a.zero_variance) || b.t - a.t
        : options.sort === "reward"
          ? (b.mean_reward ?? 0) - (a.mean_reward ?? 0) || b.t - a.t
          : b.t - a.t,
    );
  const offset = options.offset ?? 0;
  return {
    groups: selected
      .slice(offset, offset + (options.limit ?? 50))
      .map(({ responses: _r, answer: _a, policy_version: _p, ...s }) => s),
    total: selected.length,
    steps: [...new Set(all.map((i) => i.step!))],
  };
}
export const getMockRunCompletion = (run: T.RunDetail, id: string) => demoCompletions(run).find((i) => i.id === id);

export function getMockCompletionStats(run: T.RunDetail, points = 200): T.CompletionStatsResponse {
  const all = demoCompletions(run);
  return {
    steps: [...new Set(all.map((i) => i.step!))].slice(0, points).map((step) => {
      const batch = all.filter((i) => i.step === step);
      return {
        step,
        groups: batch.length,
        mean_reward: finiteMean(batch.map((i) => i.mean_reward!)),
        zero_variance_frac: batch.filter((i) => i.zero_variance).length / batch.length,
        mean_tokens: finiteMean(batch.map((i) => i.mean_tokens!)),
        truncated_frac: 1 / 8,
        components: { correct: 0.65, format: 0.175 },
      };
    }),
  };
}

export function getMockRunTable(run: T.RunDetail, options: T.RunTableOptions = {}): T.RunTableResponse | undefined {
  if (!options.key) return { keys: (run.table_keys ?? []).map((key) => ({ key, count: 2, last_step: 260 })) };
  if (!run.table_keys?.includes(options.key) || (options.step !== undefined && ![250, 260].includes(options.step)))
    return undefined;
  return {
    key: options.key,
    step: options.step ?? 260,
    t: run.started_at + 3100,
    steps: [250, 260],
    columns: ["case", "prediction", "passed", "frame"],
    rows: [
      ["pong-01", "<b>plain text</b>", true, demoBlob],
      ["pong-02", "42", false, null],
    ],
  };
}

export function getMockRunMedia(run: T.RunDetail, options: T.RunMediaOptions = {}): T.RunMediaResponse {
  const all = (run.media_keys ?? [])
    .filter((key) => !options.key || key === options.key)
    .map((key) => ({
      key,
      step: 260,
      t: run.started_at + 3100,
      caption: "Demo frame · tiny PNG · no video in demo",
      blob: { ...demoBlob },
    }));
  const offset = options.offset ?? 0;
  return { media: all.slice(offset, offset + (options.limit ?? 100)), total: all.length };
}

export const getMockRunBlob = (run: T.RunDetail, digest: string): Blob | undefined =>
  run.media_keys?.length && digest === demoBlob.sha256
    ? new Blob([Uint8Array.from(atob(DEMO_PNG), (c) => c.charCodeAt(0))], { type: "image/png" })
    : undefined;

export const mockExperiments: T.ExperimentRecord[] = [
  {
    id: "exp-pong-speedrun",
    org_id: "demo",
    project_id: "rl",
    name: "Atari Pong Speedrun",
    subject: "rl-speedrun",
    kind: "speedrun",
    description: "Fastest wall-clock and step count to reach mean reward >= 20.0 on Pong-v5.",
    metric_key: "reward/mean",
    goal: "max",
    target_value: 20.0,
    group_filter: "sweep-3",
    tag_filter: [],
    visibility: "team",
    shared_with: [],
    owner: "alice",
    pinned_baseline_run_id: "pong-seed-3",
    created_at: "2026-07-08T10:00:00Z",
    updated_at: "2026-07-10T08:30:00Z",
    notes_count: 2,
    run_count: 3,
    running_count: 1,
    leader_run_id: "pong-seed-1",
    leader_owner: "bob",
    leader_value: 21.0,
  },
  {
    id: "exp-grpo-math",
    org_id: "demo",
    project_id: "rl",
    name: "GRPO Math Reasoning",
    subject: "post-training",
    kind: "experiment",
    description: "Reward shaping and KL penalty sweeps for 7B math reasoning checkpoints.",
    metric_key: "reward/mean",
    goal: "max",
    target_value: null,
    group_filter: "grpo-math",
    tag_filter: ["grpo"],
    visibility: "team",
    shared_with: [],
    owner: "bob",
    pinned_baseline_run_id: null,
    created_at: "2026-07-09T14:20:00Z",
    updated_at: "2026-07-10T08:10:00Z",
    notes_count: 1,
    run_count: 1,
    running_count: 1,
    leader_run_id: "grpo-math",
    leader_owner: "bob",
    leader_value: 0.71,
  },
];

export const mockNotes: T.CollaborationNote[] = [
  {
    id: "note-1",
    org_id: "demo",
    project_id: "rl",
    target_type: "experiment",
    target_id: "exp-pong-speedrun",
    author: "alice",
    body: "Pinned pong-seed-3 as baseline. Cosine LR decay shaved 180s off time-to-20.",
    metric_ref: "reward/mean",
    step_ref: 280,
    created_at: "2026-07-10T07:55:00Z",
  },
  {
    id: "note-2",
    org_id: "demo",
    project_id: "rl",
    target_type: "run",
    target_id: "pong-seed-3",
    author: "bob",
    body: "Value loss stabilizes cleanly after attempt 2 resume.",
    metric_ref: "loss/policy",
    step_ref: 220,
    created_at: "2026-07-10T08:15:00Z",
  },
];

export const mockWebhooks: T.WebhookSubscription[] = [
  {
    id: "whk-demo-1",
    org_id: "demo",
    project_id: "rl",
    url: "https://hooks.example.org/eyvan/events",
    entity_types: ["workload", "budget"],
    actions: ["workload.failed", "budget.threshold_crossed"],
    enabled: true,
    created_at: "2026-07-08T12:00:00Z",
    updated_at: "2026-07-08T12:00:00Z",
  },
];

export const mockManagedArtifacts: T.ManagedArtifact[] = [
  {
    uri: "gs://example-bucket/workspaces/sha256-a1b2c3d4.tar.gz",
    kind: "workspace",
    org_id: "demo",
    project_id: "rl",
    state: "active",
    record_generation: 1,
    size_bytes: 18_420_112,
    sha256: "a1b2c3d4e5f60718293a4b5c6d7e8f90",
    object_version: "1720601000000",
    created_at: "2026-07-10T06:00:00Z",
    updated_at: "2026-07-10T06:00:00Z",
  },
];

export const mockProjects: T.ProjectRecord[] = [
  {
    org_id: "demo",
    id: "rl",
    display_name: "RL Research",
    owner: "alice",
    enabled: true,
    created_at: "2026-07-01T00:00:00Z",
    updated_at: "2026-07-01T00:00:00Z",
  },
  {
    org_id: "demo",
    id: "foundation-models",
    display_name: "Foundation Models",
    owner: "bob",
    enabled: true,
    created_at: "2026-07-02T00:00:00Z",
    updated_at: "2026-07-02T00:00:00Z",
  },
];

export const mockRoleGrants: T.DurableRoleGrant[] = [
  {
    subject: "alice",
    grant: { role: "project_admin", org_id: "demo", project_id: "rl" },
    reason: "Lead researcher",
    granted_by: "admin",
    granted_at: "2026-07-01T00:00:00Z",
  },
  {
    subject: "bob",
    grant: { role: "project_operator", org_id: "demo", project_id: "rl" },
    reason: "Contributor",
    granted_by: "alice",
    granted_at: "2026-07-03T00:00:00Z",
  },
];

const flattenConfig = (input: Record<string, unknown>, prefix = ""): Record<string, unknown> => {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(input)) {
    const key = prefix ? `${prefix}.${k}` : k;
    if (v && typeof v === "object" && !Array.isArray(v))
      Object.assign(out, flattenConfig(v as Record<string, unknown>, key));
    else out[key] = v;
  }
  return out;
};

export function getMockCompareRuns(input: T.RunCompareInput, orgId = "demo", projectId = "rl"): T.RunCompareResponse {
  const runs = [...new Set(input.runIds)].map(getMockRun).filter((i): i is T.RunDetail => Boolean(i));
  const x = input.x ?? "step";
  const points = input.points ?? 200;
  const allKeySet = new Set(runs.flatMap((r) => r.keys));
  const allKeys = [...allKeySet].sort();
  const commonKeys = runs.length ? allKeys.filter((k) => runs.every((r) => r.keys.includes(k))) : [];
  const selectedKeys = input.keys?.length
    ? input.keys.filter((k) => allKeySet.has(k))
    : (commonKeys.length ? commonKeys : allKeys).slice(0, 12);

  const seriesByKey: Record<string, Record<string, T.RunCompareSeriesData>> = {};
  const metricSummary: T.RunCompareMetricSummaryRow[] = [];
  for (const key of selectedKeys) {
    const perRun: Record<string, T.RunCompareSeriesData> = {};
    const summaryValues: T.RunCompareMetricSummaryRow["values"] = {};
    runs.forEach((run, idx) => {
      const item = run.keys.includes(key) ? getMockRunSeries(run, [key], x, points).series[0] : undefined;
      if (!item) return;
      const ys = item.points.map((pt) => (pt[1] === null ? null : Number((pt[1] * (1 - idx * 0.05)).toFixed(4))));
      perRun[run.run_id] = { x: item.points.map((pt) => pt[0]), y: ys };
      const finite = ys.filter((v): v is number => v !== null && Number.isFinite(v));
      summaryValues[run.run_id] = {
        latest: finite.at(-1) ?? null,
        min: finite.length ? Math.min(...finite) : null,
        max: finite.length ? Math.max(...finite) : null,
        last_step: run.last_step,
      };
    });
    seriesByKey[key] = perRun;
    metricSummary.push({ key, values: summaryValues });
  }

  const flat = new Map(runs.map((r) => [r.run_id, flattenConfig(r.config)]));
  const configDiff = [...new Set(runs.flatMap((r) => Object.keys(flat.get(r.run_id) ?? {})))]
    .sort()
    .map((key) => {
      const values: Record<string, unknown> = {};
      const seen = new Set<string>();
      for (const r of runs) {
        values[r.run_id] = flat.get(r.run_id)?.[key];
        seen.add(JSON.stringify(values[r.run_id]));
      }
      return { key, values, differs: seen.size > 1 };
    })
    .sort((a, b) => Number(b.differs) - Number(a.differs) || a.key.localeCompare(b.key));

  return {
    org_id: orgId,
    project_id: projectId,
    x,
    runs,
    common_keys: commonKeys,
    all_keys: allKeys,
    selected_keys: selectedKeys,
    series_by_key: seriesByKey,
    config_diff: configDiff,
    metric_summary: metricSummary,
  };
}

export function updateMockRunSharing(
  runId: string,
  patch: T.RunSharingPatch,
  orgId = "demo",
  projectId = "rl",
): T.RunCollaborationOverlay {
  const run = mockRuns.find((i) => i.run_id === runId);
  if (run) {
    if (patch.visibility !== undefined) run.visibility = patch.visibility;
    if (patch.shared_with !== undefined) run.shared_with = [...patch.shared_with];
    if ("experiment_id" in patch) {
      run.experiment_id = patch.experiment_id ?? null;
      run.experiment = mockExperiments.find((c) => c.id === run.experiment_id)?.name ?? null;
    }
    if (patch.pinned !== undefined) run.pinned = patch.pinned;
    if (patch.owner !== undefined) run.owner = patch.owner;
  }
  return {
    org_id: orgId,
    project_id: projectId,
    run_id: runId,
    owner: run?.owner ?? patch.owner ?? "alice",
    visibility: run?.visibility ?? patch.visibility ?? "team",
    shared_with: [...(run?.shared_with ?? patch.shared_with ?? [])],
    experiment_id: run?.experiment_id ?? patch.experiment_id ?? null,
    pinned: Boolean(run?.pinned ?? patch.pinned),
    updated_at: isoNow(),
    updated_by: "dashboard-demo",
  };
}

export function createMockExperiment(
  input: T.ExperimentCreateInput,
  orgId = "demo",
  projectId = "rl",
): T.ExperimentRecord {
  const now = isoNow();
  const created: T.ExperimentRecord = {
    id: `exp-${randHex()}`,
    org_id: orgId,
    project_id: projectId,
    name: input.name,
    subject: input.subject ?? "",
    kind: input.kind ?? "experiment",
    description: input.description ?? "",
    metric_key: input.metric_key ?? null,
    goal: input.goal ?? "min",
    target_value: input.target_value ?? null,
    group_filter: input.group_filter ?? null,
    tag_filter: [...(input.tag_filter ?? [])],
    visibility: input.visibility ?? "team",
    shared_with: [...(input.shared_with ?? [])],
    owner: "alice",
    pinned_baseline_run_id: input.pinned_baseline_run_id ?? null,
    created_at: now,
    updated_at: now,
    notes_count: 0,
    run_count: 0,
    running_count: 0,
  };
  mockExperiments.unshift(created);
  return cloneMock(created);
}

export const updateMockExperiment = (expId: string, patch: T.ExperimentUpdatePatch): T.ExperimentRecord | undefined => {
  const existing = mockExperiments.find((i) => i.id === expId);
  if (!existing) return undefined;
  Object.assign(existing, { ...patch, updated_at: isoNow() });
  return cloneMock(existing);
};

export const deleteMockExperiment = (expId: string): boolean => {
  const idx = mockExperiments.findIndex((i) => i.id === expId);
  return idx >= 0 ? (mockExperiments.splice(idx, 1), true) : false;
};

export function getMockExperimentLeaderboard(expId: string): T.ExperimentLeaderboardResponse | undefined {
  const exp = mockExperiments.find((i) => i.id === expId);
  if (!exp) return undefined;
  const matched = mockRuns.filter(
    (r) =>
      r.experiment_id === exp.id ||
      (exp.group_filter && r.group === exp.group_filter) ||
      (exp.tag_filter.length > 0 && exp.tag_filter.every((tag) => r.tags.includes(tag))) ||
      r.experiment === exp.name,
  );
  const mk = exp.metric_key;
  const rawEntries = matched
    .map((run) => {
      const val =
        mk && typeof run.latest_metrics?.[mk] === "number"
          ? run.latest_metrics[mk]
          : mk && typeof run.summary[mk] === "number"
            ? (run.summary[mk] as number)
            : null;
      const reached =
        val !== null &&
        exp.target_value !== null &&
        (exp.goal === "min" ? val <= exp.target_value : val >= exp.target_value);
      return {
        run,
        best_value: val,
        latest_value: val,
        reached_target: reached,
        steps_to_target: reached && run.last_step !== null ? Math.max(1, Math.round(run.last_step * 0.78)) : null,
        time_to_target_s: reached && run.duration_s ? Math.round(run.duration_s * 0.72) : null,
      };
    })
    .sort((a, b) => {
      if (exp.target_value !== null && a.reached_target !== b.reached_target) return a.reached_target ? -1 : 1;
      if (exp.target_value !== null && a.reached_target && b.reached_target) {
        const diff = (a.time_to_target_s ?? Infinity) - (b.time_to_target_s ?? Infinity);
        if (diff !== 0) return diff;
      }
      if (a.best_value === null && b.best_value === null) return b.run.updated_at - a.run.updated_at;
      if (a.best_value === null) return 1;
      if (b.best_value === null) return -1;
      return exp.goal === "min" ? a.best_value - b.best_value : b.best_value - a.best_value;
    });

  const baselineRunId = exp.pinned_baseline_run_id ?? matched.find((r) => r.pinned)?.run_id ?? null;
  const baselineValue =
    (baselineRunId ? rawEntries.find((i) => i.run.run_id === baselineRunId)?.best_value : null) ?? null;
  const entries: T.ExperimentLeaderboardEntry[] = rawEntries.map((item, idx) => ({
    rank: idx + 1,
    run_id: item.run.run_id,
    name: item.run.name,
    owner: item.run.owner ?? null,
    status: item.run.status,
    visibility: item.run.visibility,
    pinned: Boolean(item.run.pinned),
    is_baseline: item.run.run_id === baselineRunId,
    is_record: idx === 0 && item.best_value !== null,
    best_value: item.best_value,
    latest_value: item.latest_value,
    delta_vs_baseline:
      item.best_value !== null && baselineValue !== null ? Number((item.best_value - baselineValue).toFixed(4)) : null,
    reached_target: item.reached_target,
    steps_to_target: item.steps_to_target,
    time_to_target_s: item.time_to_target_s,
    last_step: item.run.last_step,
    duration_s: item.run.duration_s ?? null,
    updated_at: item.run.updated_at,
    tags: item.run.tags,
    group: item.run.group,
  }));

  const byOwner = new Map<string, T.ExperimentResearcherBreakdown>();
  for (const e of entries) {
    const owner = e.owner ?? "unassigned";
    const cur = byOwner.get(owner) ?? {
      owner,
      run_count: 0,
      best_value: null,
      reached_target_count: 0,
      running_count: 0,
    };
    cur.run_count += 1;
    if (e.status === "running") cur.running_count += 1;
    if (e.reached_target) cur.reached_target_count += 1;
    if (e.best_value !== null) {
      cur.best_value =
        cur.best_value === null
          ? e.best_value
          : exp.goal === "min"
            ? Math.min(cur.best_value, e.best_value)
            : Math.max(cur.best_value, e.best_value);
    }
    byOwner.set(owner, cur);
  }
  return cloneMock({
    experiment: exp,
    metric_key: exp.metric_key,
    goal: exp.goal,
    target_value: exp.target_value,
    baseline_run_id: baselineRunId,
    baseline_value: baselineValue,
    tracker_available: true,
    entries,
    researcher_breakdown: [...byOwner.values()],
    notes_count: mockNotes.filter((n) => n.target_type === "experiment" && n.target_id === exp.id).length,
  });
}

export function getMockCollaborationFeed(limit = 30, orgId = "demo", projectId = "rl"): T.CollaborationFeedResponse {
  const runs = cloneMock(mockRuns).slice(0, limit);
  const byOwner = new Map<string, T.CollaborationResearcherSummary>();
  for (const run of runs) {
    const owner = run.owner ?? "unassigned";
    const cur = byOwner.get(owner) ?? { owner, total_runs: 0, running_runs: 0, shared_runs: 0, last_active_at: null };
    cur.total_runs += 1;
    if (run.status === "running") cur.running_runs += 1;
    if (run.visibility === "team" || run.visibility === "shared") cur.shared_runs += 1;
    if (cur.last_active_at === null || run.updated_at > cur.last_active_at) cur.last_active_at = run.updated_at;
    byOwner.set(owner, cur);
  }
  return {
    org_id: orgId,
    project_id: projectId,
    tracker_available: true,
    active_runs: runs.filter((r) => r.status === "running"),
    recent_runs: runs,
    experiments: cloneMock(mockExperiments),
    recent_notes: cloneMock(mockNotes).slice(0, limit),
    researchers: [...byOwner.values()],
  };
}

export function createMockNote(input: T.CollaborationNoteInput, orgId = "demo", projectId = "rl"): T.CollaborationNote {
  const note: T.CollaborationNote = {
    id: `note-${randHex()}`,
    org_id: orgId,
    project_id: projectId,
    target_type: input.target_type,
    target_id: input.target_id,
    author: "alice",
    body: input.body,
    metric_ref: input.metric_ref ?? null,
    step_ref: input.step_ref ?? null,
    created_at: isoNow(),
  };
  mockNotes.unshift(note);
  return cloneMock(note);
}

export const deleteMockNote = (noteId: string): boolean => {
  const idx = mockNotes.findIndex((i) => i.id === noteId);
  return idx >= 0 ? (mockNotes.splice(idx, 1), true) : false;
};

export function checkMockStorageRegion(input: T.StorageRegionCheckInput): T.StorageRegionCheckResult {
  const bucket = /^gs:\/\/([^/]+)/i.exec(input.uri.trim())?.[1] ?? "";
  const hostRegion = input.region?.trim() || "us-central2";
  const allowlisted = Boolean(bucket && input.allowed_buckets?.includes(bucket));
  const bucketLocation = bucket.includes("eu") ? "europe-west4" : /multi/.test(bucket) ? "us" : "us-central2";
  const locationType = bucketLocation === "us" ? "multi-region" : "region";
  const allowed =
    allowlisted ||
    bucketLocation === hostRegion ||
    (!input.strict && locationType === "multi-region" && hostRegion.startsWith("us-"));
  return {
    uri: input.uri,
    bucket,
    host_region: hostRegion,
    bucket_location: bucketLocation,
    location_type: locationType,
    allowed,
    allowlisted,
    reason: allowlisted
      ? `Bucket ${bucket} is explicitly allowlisted`
      : allowed
        ? `Bucket ${bucket} (${bucketLocation}) is local to ${hostRegion}`
        : `Cross-region transfer: bucket ${bucket} is in ${bucketLocation}, outside ${hostRegion}`,
  };
}

export function createMockWebhook(
  input: T.WebhookCreateInput,
  orgId = "demo",
  projectId = "rl",
): T.WebhookSubscription {
  const now = isoNow();
  const record: T.WebhookSubscription = {
    id: `whk-${randHex(6)}`,
    org_id: orgId,
    project_id: projectId,
    url: input.url,
    entity_types: [...(input.entity_types ?? [])],
    actions: [...(input.actions ?? [])],
    enabled: true,
    created_at: now,
    updated_at: now,
  };
  mockWebhooks.unshift(record);
  return cloneMock(record);
}

export function registerMockProject(input: T.ProjectRegisterInput): T.ProjectRecord {
  const now = isoNow();
  const existing = mockProjects.find((p) => p.org_id === input.orgId && p.id === input.projectId);
  const record: T.ProjectRecord = {
    org_id: input.orgId,
    id: input.projectId,
    display_name: input.displayName,
    owner: input.owner,
    labels: input.labels ?? {},
    enabled: input.enabled ?? true,
    created_at: existing?.created_at ?? now,
    updated_at: now,
    created_by: "dashboard-demo",
  };
  if (existing) Object.assign(existing, record);
  else mockProjects.push(record);
  return cloneMock(record);
}

export function issueMockRoleGrant(input: T.RoleGrantIssueInput): T.DurableRoleGrant {
  const grant: T.DurableRoleGrant = {
    subject: input.subject,
    grant: {
      role: input.role,
      org_id: input.role === "fleet_admin" ? null : (input.orgId ?? null),
      project_id: input.role === "fleet_admin" || input.role === "org_admin" ? null : (input.projectId ?? null),
    },
    reason: input.reason ?? "",
    granted_by: "dashboard-demo",
    granted_at: isoNow(),
  };
  const idx = mockRoleGrants.findIndex(
    (g) =>
      g.subject === grant.subject &&
      g.grant.role === grant.grant.role &&
      g.grant.org_id === grant.grant.org_id &&
      g.grant.project_id === grant.grant.project_id,
  );
  if (idx >= 0) mockRoleGrants[idx] = grant;
  else mockRoleGrants.unshift(grant);
  return cloneMock(grant);
}

// ---- Demo-only client helpers (kept lazy out of the live initial bundle) ----

const FULL_DEMO_PERMS: T.SessionPermission[] = [
  "read",
  "submit",
  "operate",
  "manage_project",
  "manage_own_capacity",
  "manage_fleet",
];

export const demoSessionAuthority = (s: AuthScope): T.SessionAuthority => ({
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
});

export const demoStorageStatus = (): T.StorageStatus => ({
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
  regional: { "us-central2": { bucket: "eyvan_us-central2", uri: "gs://eyvan_us-central2", location: "us-central2" } },
  context: {
    on_gcp: false,
    project: "demo-project",
    zone: null,
    region: "us-central2",
    accelerator_type: null,
    source: "demo",
  },
});

export function putMockBudget(input: T.BudgetPutInput): T.Budget {
  const id = `${input.orgId}/${input.projectId}`;
  const idx = mockBudgets.findIndex((b) => b.id === id || b.owner === input.projectId);
  const existing = idx >= 0 ? mockBudgets[idx] : undefined;
  const updated: T.Budget = {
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
  if (idx >= 0) mockBudgets[idx] = updated;
  else mockBudgets.push(updated);
  return cloneMock(updated);
}

export const demoClaudeCodeStatus = (): T.ClaudeCodeStatus => ({
  installed: false,
  version: null,
  logged_in: false,
  auth_method: null,
  subscription_type: null,
  detail: null,
});

export const demoDiffWorkflow = (o: { from_version?: number; to_version?: number }): T.WorkflowDiffResponse => ({
  left_label: o.from_version ? `v${o.from_version}` : "parent",
  right_label: o.to_version ? `v${o.to_version}` : "latest",
  semantic_changes: [],
  yaml_unified_diff: "",
  packages_diff: [],
  hooks_diff: [],
});

export async function demoEasyDeLCatalog(): Promise<T.EasyDeLCatalogResponse> {
  return cloneMock((await import("../components/easydel/yamlSync")).BUILTIN_EASYDEL_CATALOG);
}

export async function demoEasyDeLTrainerSchema(trainerId: string): Promise<T.EasyDeLTrainerSchemaResponse> {
  const { BUILTIN_EASYDEL_CATALOG } = await import("../components/easydel/yamlSync");
  const summary = BUILTIN_EASYDEL_CATALOG.trainers.find((i) => i.id === trainerId);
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

export async function demoValidateEasyDeL(input: T.EasyDeLValidateRequest): Promise<T.EasyDeLValidateResponse> {
  const y = await import("../components/easydel/yamlSync");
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

export async function demoRenderEasyDeL(input: T.EasyDeLRenderRequest): Promise<T.EasyDeLRenderResponse> {
  const y = await import("../components/easydel/yamlSync");
  const yaml =
    input.elarge_yaml ?? (input.elarge_config ? `${y.serializeYaml(input.elarge_config)}\n` : "actions: [validate]\n");
  const hasHooks = (input.runtime?.python_imports?.length ?? 0) > 0 || (input.runtime?.python_hooks?.length ?? 0) > 0;
  return {
    yaml,
    launcher_python: hasHooks
      ? `# Generated EasyDeL workflow launcher\nimport importlib\n# Imports: ${(input.runtime?.python_imports ?? []).join(", ")}\n`
      : null,
    command: hasHooks
      ? "python run_easydel_workflow.py"
      : "python -m easydel.scripts.elarge --config easydel-workflow.yaml",
    setup: null,
    setup_summary: { install_mode: input.runtime?.install_mode ?? "easydel_setup", ref: input.runtime?.ref ?? "main" },
    dependencies: input.runtime?.extra_dependencies ?? [],
    tracking_env: {},
    warnings: [],
  };
}

export async function demoCreateWorkflow(
  input: T.WorkflowCreateRequest,
  s: AuthScope,
): Promise<T.WorkflowCreateResponse> {
  const y = await import("../components/easydel/yamlSync");
  const now = isoNow();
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
