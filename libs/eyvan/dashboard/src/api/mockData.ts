// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type {
  AttachmentInput,
  AttachmentJob,
  AttachmentPlan,
  AuditEvent,
  AvailableShape,
  BlobRef,
  Budget,
  CapacityLease,
  Cell,
  CollaborationFeedResponse,
  CollaborationNote,
  CollaborationNoteInput,
  CompletionStatsResponse,
  DashboardData,
  DiscoveredTpus,
  DurableRoleGrant,
  EpisodeBreakdownOptions,
  EpisodeBreakdownResponse,
  EpisodeCurveOptions,
  EpisodeCurveResponse,
  ExperimentCreateInput,
  ExperimentLeaderboardEntry,
  ExperimentLeaderboardResponse,
  ExperimentRecord,
  ExperimentUpdatePatch,
  LogEntry,
  ManagedArtifact,
  PriorityBand,
  ProjectRecord,
  ProjectRegisterInput,
  RoleGrantIssueInput,
  RunCollaborationOverlay,
  RunCompareInput,
  RunCompareMetricSummaryRow,
  RunCompareResponse,
  RunCompareSeriesData,
  RunCompletion,
  RunCompletionsOptions,
  RunCompletionsResponse,
  RunDetail,
  RunEpisode,
  RunEpisodesOptions,
  RunEpisodesResponse,
  RunHistogramsOptions,
  RunHistogramsResponse,
  RunMediaOptions,
  RunMediaResponse,
  RunRollout,
  RunRolloutsOptions,
  RunRolloutsResponse,
  RunSeries,
  RunSeriesResponse,
  RunSharingPatch,
  RunSummary,
  RunTableOptions,
  RunTableResponse,
  SchedulingPolicy,
  StorageRegionCheckInput,
  StorageRegionCheckResult,
  SubmitWorkloadInput,
  TimelineEvent,
  WebhookCreateInput,
  WebhookSubscription,
  WorkloadDetail,
  WorkloadStatus,
  WorkloadSummary,
} from "../types";

export function cloneMock<T>(value: T): T {
  return structuredClone(value);
}

const isoNow = () => new Date().toISOString();
const randHex = (n = 8) =>
  Math.random()
    .toString(16)
    .slice(2, 2 + n);

export function mockAttachmentPlan(input: AttachmentInput): AttachmentPlan {
  return {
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
  };
}

export const mockAttachmentJobs: AttachmentJob[] = [];

export const mockDiscoveredTpus: DiscoveredTpus = {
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

export function createMockAttachment(input: AttachmentInput): AttachmentJob {
  const fleet = input.fleet || "tpu-demo";
  const now = isoNow();
  const job: AttachmentJob = {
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

type WorkloadRow = [
  id: string,
  name: string,
  project: string,
  user: string,
  status: WorkloadStatus,
  priority: PriorityBand,
  resources: WorkloadSummary["resources"],
  submittedAt: string,
  budgetSpent: number,
  budgetLimit: number,
  extra?: Partial<WorkloadSummary>,
];

const WORKLOAD_ROWS: WorkloadRow[] = [
  [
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
  ],
  [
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
  ],
  [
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
  ],
  [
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
  ],
  [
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
  ],
  [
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
  ],
  [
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
  ],
  [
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
  ],
  [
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
  ],
  [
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
  ],
];

export const mockWorkloads: WorkloadSummary[] = WORKLOAD_ROWS.map(
  ([id, name, project, user, status, priority, resources, submittedAt, budgetSpent, budgetLimit, extra]) => ({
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
  }),
);

const sharedTimeline: TimelineEvent[] = (
  [
    [
      "evt-1",
      "2026-07-10T06:01:32Z",
      "Gang committed",
      "All 8 workers passed the launch barrier in iad-gpu-02.",
      "success",
      "cell-scheduler",
    ],
    [
      "evt-2",
      "2026-07-10T05:59:18Z",
      "Capacity lease activated",
      "Lease lse-8c14 activated with 64 TPU v5p accelerators.",
      "info",
      "capacity-controller",
    ],
    [
      "evt-3",
      "2026-07-10T05:44:05Z",
      "Placement selected",
      "iad-gpu-02 won on locality, scarcity, and expected cost.",
      "info",
      "global-scheduler",
    ],
    [
      "evt-4",
      "2026-07-10T05:42:00Z",
      "Workload admitted",
      "Standard-band admission passed budget and fair-share checks.",
      "success",
      "admission-controller",
    ],
  ] as const
).map(([id, timestamp, title, detail, severity, actor]) => ({ id, timestamp, title, detail, severity, actor }));

const sharedLogs: LogEntry[] = (
  [
    [
      "log-1",
      "2026-07-10T08:35:44.102Z",
      "INFO",
      "trainer",
      "step=4820 loss=1.842 grad_norm=0.918 tokens_per_second=184220",
    ],
    [
      "log-2",
      "2026-07-10T08:35:32.731Z",
      "INFO",
      "checkpoint",
      "async checkpoint 4800 committed to gs://eyvan-checkpoints/llama-70b-sft-v4",
    ],
    [
      "log-3",
      "2026-07-10T08:34:51.443Z",
      "WARN",
      "input-pipeline",
      "shard 119 read latency 842ms exceeded 750ms target",
    ],
    [
      "log-4",
      "2026-07-10T08:34:42.209Z",
      "INFO",
      "trainer",
      "step=4810 loss=1.849 grad_norm=0.925 tokens_per_second=183904",
    ],
    [
      "log-5",
      "2026-07-10T08:33:59.809Z",
      "DEBUG",
      "scheduler",
      "lease heartbeat accepted generation=12 expires_in=119s",
    ],
  ] as const
).map(([id, timestamp, level, source, message]) => ({ id, timestamp, level, source, message }));

function detailFor(workload: WorkloadSummary): WorkloadDetail {
  const accelerator = workload.resources.accelerator ?? "CPU";
  const allocationCount = Math.min(workload.resources.replicas, 8);
  return {
    ...workload,
    command: "python -m easydel.scripts.elarge --config configs/llama_70b_sft.yaml",
    checkpointUri: "gs://eyvan-checkpoints/llama-70b-sft-v4/step-4800",
    leaseId: workload.cell ? `lse-${workload.id.slice(4)}` : undefined,
    labels: { environment: "production", cost_center: workload.project, checkpointable: "true" },
    allocation: Array.from({ length: allocationCount }, (_, index) => ({
      host: `${workload.cell ?? "pending"}-worker-${String(index + 1).padStart(2, "0")}`,
      rack: `rack-${Math.floor(index / 4) + 3}`,
      resource: `${Math.max(1, Math.floor((workload.resources.acceleratorCount ?? 0) / allocationCount))}x ${accelerator}`,
      state: workload.status === "provisioning" && index > 4 ? "starting" : "ready",
    })),
    timeline: sharedTimeline.map((event) => ({ ...event, id: `${workload.id}-${event.id}` })),
    logs: sharedLogs.map((entry) => ({ ...entry, id: `${workload.id}-${entry.id}` })),
  };
}

const cellRes = (rows: Array<[string, number, number]>) => rows.map(([name, used, total]) => ({ name, used, total }));

export const mockCells: Cell[] = (
  [
    [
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
    ],
    [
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
    ],
    [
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
    ],
    [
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
    ],
    [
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
    ],
  ] as Array<
    [
      string,
      string,
      string,
      string,
      string,
      Cell["status"],
      number,
      number,
      number,
      string,
      Array<[string, number, number]>,
      string,
    ]
  >
).map(
  ([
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
    res,
    lastHeartbeat,
  ]) => ({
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
    resources: cellRes(res),
    lastHeartbeat,
  }),
);

export const mockLeases: CapacityLease[] = (
  [
    [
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
    ],
    [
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
    ],
    [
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
    ],
    [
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
    ],
  ] as Array<
    [
      string,
      string | undefined,
      string,
      string,
      string,
      string,
      CapacityLease["class"],
      CapacityLease["state"],
      string,
      number,
    ]
  >
).map(([id, workloadId, owner, cell, resource, amount, cls, state, expiresAt, spendPerHour]) => ({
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
}));

export const mockBudgets: Budget[] = (
  [
    ["bdg-org", "Eyvan Research", "organization", 124380, 180000, 168200, "soft"],
    ["bdg-foundation", "foundation-models", "project", 52740, 68000, 73400, "hard"],
    ["bdg-alignment", "alignment", "project", 21980, 42000, 36750, "soft"],
    ["bdg-multimodal", "multimodal", "project", 18640, 30000, 31500, "hard"],
    ["bdg-maya", "maya.chen", "user", 11220, 18000, 16200, "soft"],
  ] as Array<[string, string, Budget["scope"], number, number, number, Budget["enforcement"]]>
).map(([id, owner, scope, spent, limit, forecast, enforcement]) => ({
  id,
  owner,
  scope,
  spent,
  limit,
  forecast,
  period: "July 2026",
  enforcement,
}));

export const mockPolicies: SchedulingPolicy[] = (
  [
    [
      "pol-priority",
      "Production priority bands",
      "all cells",
      "priority",
      "production > interactive > batch; aging after 4 hours",
      true,
      "allow",
      [],
      "2026-07-08T13:40:00Z",
    ],
    [
      "pol-drf",
      "Hierarchical fair share",
      "organization / project / user",
      "fairness",
      "Weighted DRF with revocable borrowing and reservation accounting",
      true,
      "allow",
      [],
      "2026-07-07T09:22:00Z",
    ],
    [
      "pol-preempt",
      "Whole-gang preemption",
      "TPU and TPU pools",
      "preemption",
      "Checkpoint grace 180s; max 2 preemptions per workload per hour",
      true,
      "warn",
      [],
      "2026-07-09T17:12:00Z",
    ],
    [
      "pol-locality",
      "Dataset locality preference",
      "training workloads",
      "placement",
      "Prefer cached shards when transfer delta exceeds 90 seconds",
      true,
      "ban",
      ["example-shared-datasets"],
      "2026-07-06T11:04:00Z",
    ],
    [
      "pol-carbon",
      "Low-carbon batch placement",
      "batch band",
      "placement",
      "Apply regional carbon score after deadline and data constraints",
      false,
      "allow",
      [],
      "2026-07-02T08:00:00Z",
    ],
  ] as Array<
    [
      string,
      string,
      string,
      SchedulingPolicy["type"],
      string,
      boolean,
      SchedulingPolicy["crossRegionTransferPolicy"],
      string[],
      string,
    ]
  >
).map(
  ([
    id,
    name,
    scope,
    type,
    summary,
    preemptionEnabled,
    crossRegionTransferPolicy,
    crossRegionAllowedBuckets,
    updatedAt,
  ]) => ({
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
  }),
);

export const mockAuditEvents: AuditEvent[] = (
  [
    [
      "aud-7712",
      "2026-07-10T08:35:12Z",
      "lease.renewed",
      "cell-scheduler/iad-gpu-02",
      "lse-9f31",
      "capacity",
      "info",
      "Lease generation advanced from 11 to 12 for 64 TPU v5p accelerators.",
      "req-e8d12c",
    ],
    [
      "aud-7711",
      "2026-07-10T08:31:40Z",
      "workload.preemption_started",
      "global-scheduler",
      "wrk-7c92",
      "workload",
      "warning",
      "Batch gang selected as a complete victim for production workload wrk-2ae1.",
      "req-f9a203",
    ],
    [
      "aud-7709",
      "2026-07-10T08:28:03Z",
      "workload.submitted",
      "ravi.singh",
      "wrk-d409",
      "workload",
      "success",
      "Embedding refresh admitted to the batch priority band.",
      "req-b61dd4",
    ],
    [
      "aud-7706",
      "2026-07-10T08:12:55Z",
      "cell.degraded",
      "health-controller",
      "fra-gpu-01",
      "system",
      "critical",
      "Provision success for TPU v5e fell below 70% over the last 15 minutes.",
      "req-6cd18b",
    ],
    [
      "aud-7704",
      "2026-07-10T07:58:20Z",
      "budget.threshold_crossed",
      "budget-controller",
      "foundation-models",
      "budget",
      "warning",
      "Monthly forecast reached 108% of the hard project budget.",
      "req-52c137",
    ],
    [
      "aud-7698",
      "2026-07-10T07:40:11Z",
      "policy.updated",
      "admin@eyvan",
      "pol-preempt",
      "policy",
      "info",
      "Checkpoint grace increased from 120 to 180 seconds.",
      "req-43ce80",
    ],
  ] as Array<[string, string, string, string, string, AuditEvent["category"], AuditEvent["severity"], string, string]>
).map(([id, timestamp, action, actor, target, category, severity, detail, requestId]) => ({
  id,
  timestamp,
  action,
  actor,
  target,
  category,
  severity,
  detail,
  requestId,
}));

export const mockDashboardData: DashboardData = {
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

export function getMockWorkload(id: string): WorkloadDetail | undefined {
  const workload = mockWorkloads.find((item) => item.id === id);
  return workload ? detailFor(workload) : undefined;
}

export const mockAvailableShapes: AvailableShape[] = [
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

export function createMockWorkload(input: SubmitWorkloadInput): WorkloadDetail {
  const workload: WorkloadSummary = {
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

function makeMockRun(
  run_id: string,
  name: string,
  opts: Partial<RunSummary> & { status: RunSummary["status"]; duration_s: number },
): RunSummary {
  return {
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
  };
}

export const mockRuns: RunSummary[] = [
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

export function getMockRun(runId: string): RunDetail | undefined {
  const run = mockRuns.find((candidate) => candidate.run_id === runId);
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

function trackingX(run: RunDetail, step: number, x: string): number | null {
  return x === "time" ? run.started_at + step * 12 : x === "env_steps" ? step * 8192 : x === "step" ? step : null;
}

export function getMockRunSeries(run: RunDetail, keys: string[], x: string, points: number): RunSeriesResponse {
  const xFor = (step: number) => trackingX(run, step, x) ?? step;
  const total = (run.last_step ?? 0) + 1;
  const n = Math.min(total, Math.max(1, Math.floor(points)));
  const series = keys
    .filter((key) => run.keys.includes(key))
    .map(
      (key): RunSeries => ({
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

export function getMockRunHistograms(run: RunDetail, options: RunHistogramsOptions): RunHistogramsResponse {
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
        .map((right, j) =>
          Math.round((180 * Math.exp(-(((right + edges[j]) / 2 - 0.05) ** 2) / (2 * std ** 2))) / std),
        );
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

function demoEpisodes(run: RunDetail): RunEpisode[] {
  if (!run.episodes?.train) return [];
  const episodes: RunEpisode[] = [];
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

export function getMockRunEpisodes(run: RunDetail, options: RunEpisodesOptions = {}): RunEpisodesResponse {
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

export function getMockEpisodeCurve(run: RunDetail, options: EpisodeCurveOptions = {}): EpisodeCurveResponse {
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
  run: RunDetail,
  options: EpisodeBreakdownOptions = {},
): EpisodeBreakdownResponse {
  const episodes = demoEpisodes(run);
  const kind = options.kind ?? "train";
  const selected = episodes.filter((ep) => !ep.replayed && ep.kind === kind);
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
      counts: Array.from({ length: 16 }, (_, i) => lags.filter((lag) => lag === i).length),
      over: lags.filter((lag) => lag >= 16).length,
      negative: lags.filter((lag) => lag < 0).length,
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
const demoBlob: BlobRef = { sha256: "d".repeat(64), content_type: "image/png", bytes: 68, available: true };

function demoRollouts(run: RunDetail): RunRollout[] {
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

export function getMockRunRollouts(run: RunDetail, options: RunRolloutsOptions = {}): RunRolloutsResponse {
  const all = demoRollouts(run)
    .filter(
      (item) =>
        (!options.kind || item.kind === options.kind) && (options.actor === undefined || item.actor === options.actor),
    )
    .reverse();
  const offset = options.offset ?? 0;
  return {
    total: all.length,
    rollouts: all.slice(offset, offset + (options.limit ?? 50)).map(({ tracks, actions: _a, ...summary }) => ({
      ...summary,
      track_names: Object.keys(tracks),
    })),
  };
}
export const getMockRunRollout = (run: RunDetail, id: string) => demoRollouts(run).find((item) => item.id === id);

function demoCompletions(run: RunDetail): RunCompletion[] {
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

export function getMockRunCompletions(run: RunDetail, options: RunCompletionsOptions = {}): RunCompletionsResponse {
  const all = demoCompletions(run);
  const selected = all
    .filter((item) => options.step === undefined || item.step === options.step)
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
      .map(({ responses: _r, answer: _a, policy_version: _p, ...summary }) => summary),
    total: selected.length,
    steps: [...new Set(all.map((item) => item.step!))],
  };
}
export const getMockRunCompletion = (run: RunDetail, id: string) => demoCompletions(run).find((item) => item.id === id);

export function getMockCompletionStats(run: RunDetail, points = 200): CompletionStatsResponse {
  const all = demoCompletions(run);
  return {
    steps: [...new Set(all.map((item) => item.step!))].slice(0, points).map((step) => {
      const batch = all.filter((item) => item.step === step);
      return {
        step,
        groups: batch.length,
        mean_reward: finiteMean(batch.map((item) => item.mean_reward!)),
        zero_variance_frac: batch.filter((item) => item.zero_variance).length / batch.length,
        mean_tokens: finiteMean(batch.map((item) => item.mean_tokens!)),
        truncated_frac: 1 / 8,
        components: { correct: 0.65, format: 0.175 },
      };
    }),
  };
}

export function getMockRunTable(run: RunDetail, options: RunTableOptions = {}): RunTableResponse | undefined {
  if (!options.key) return { keys: (run.table_keys ?? []).map((key) => ({ key, count: 2, last_step: 260 })) };
  if (!run.table_keys?.includes(options.key) || (options.step !== undefined && ![250, 260].includes(options.step))) {
    return undefined;
  }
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

export function getMockRunMedia(run: RunDetail, options: RunMediaOptions = {}): RunMediaResponse {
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

export function getMockRunBlob(run: RunDetail, digest: string): Blob | undefined {
  if (!run.media_keys?.length || digest !== demoBlob.sha256) return undefined;
  return new Blob([Uint8Array.from(atob(DEMO_PNG), (char) => char.charCodeAt(0))], { type: "image/png" });
}

export const mockExperiments: ExperimentRecord[] = [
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

export const mockNotes: CollaborationNote[] = [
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

export const mockWebhooks: WebhookSubscription[] = [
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

export const mockManagedArtifacts: ManagedArtifact[] = [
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

export const mockProjects: ProjectRecord[] = [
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

export const mockRoleGrants: DurableRoleGrant[] = [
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

function flattenConfig(input: Record<string, unknown>, prefix = ""): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(input)) {
    const key = prefix ? `${prefix}.${k}` : k;
    if (v && typeof v === "object" && !Array.isArray(v))
      Object.assign(out, flattenConfig(v as Record<string, unknown>, key));
    else out[key] = v;
  }
  return out;
}

export function getMockCompareRuns(input: RunCompareInput, orgId = "demo", projectId = "rl"): RunCompareResponse {
  const runs = [...new Set(input.runIds)]
    .map((id) => getMockRun(id))
    .filter((item): item is RunDetail => Boolean(item));
  const x = input.x ?? "step";
  const points = input.points ?? 200;
  const allKeySet = new Set(runs.flatMap((r) => r.keys));
  const allKeys = [...allKeySet].sort();
  const commonKeys = runs.length ? allKeys.filter((k) => runs.every((r) => r.keys.includes(k))) : [];
  const selectedKeys = input.keys?.length
    ? input.keys.filter((k) => allKeySet.has(k))
    : (commonKeys.length ? commonKeys : allKeys).slice(0, 12);

  const seriesByKey: Record<string, Record<string, RunCompareSeriesData>> = {};
  const metricSummary: RunCompareMetricSummaryRow[] = [];
  for (const key of selectedKeys) {
    const perRun: Record<string, RunCompareSeriesData> = {};
    const summaryValues: RunCompareMetricSummaryRow["values"] = {};
    runs.forEach((run, idx) => {
      const item = run.keys.includes(key) ? getMockRunSeries(run, [key], x, points).series[0] : undefined;
      if (!item) return;
      const shift = idx * 0.05;
      const ys = item.points.map((pt) => (pt[1] === null ? null : Number((pt[1] * (1 - shift)).toFixed(4))));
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
        const val = flat.get(r.run_id)?.[key];
        values[r.run_id] = val;
        seen.add(JSON.stringify(val));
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
  patch: RunSharingPatch,
  orgId = "demo",
  projectId = "rl",
): RunCollaborationOverlay {
  const run = mockRuns.find((item) => item.run_id === runId);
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

export function createMockExperiment(input: ExperimentCreateInput, orgId = "demo", projectId = "rl"): ExperimentRecord {
  const now = isoNow();
  const created: ExperimentRecord = {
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

export function updateMockExperiment(expId: string, patch: ExperimentUpdatePatch): ExperimentRecord | undefined {
  const existing = mockExperiments.find((item) => item.id === expId);
  if (!existing) return undefined;
  Object.assign(existing, { ...patch, updated_at: isoNow() });
  return cloneMock(existing);
}

export function deleteMockExperiment(expId: string): boolean {
  const idx = mockExperiments.findIndex((item) => item.id === expId);
  if (idx === -1) return false;
  mockExperiments.splice(idx, 1);
  return true;
}

export function getMockExperimentLeaderboard(expId: string): ExperimentLeaderboardResponse | undefined {
  const exp = mockExperiments.find((item) => item.id === expId);
  if (!exp) return undefined;
  const matched = mockRuns.filter(
    (run) =>
      run.experiment_id === exp.id ||
      (exp.group_filter && run.group === exp.group_filter) ||
      (exp.tag_filter.length > 0 && exp.tag_filter.every((tag) => run.tags.includes(tag))) ||
      run.experiment === exp.name,
  );
  const metricKey = exp.metric_key;
  const rawEntries = matched
    .map((run) => {
      const val =
        metricKey && typeof run.latest_metrics?.[metricKey] === "number"
          ? run.latest_metrics[metricKey]
          : metricKey && typeof run.summary[metricKey] === "number"
            ? (run.summary[metricKey] as number)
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

  const entries: ExperimentLeaderboardEntry[] = rawEntries.map((item, idx) => ({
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

  const byOwner = new Map<
    string,
    { owner: string; run_count: number; best_value: number | null; reached_target_count: number; running_count: number }
  >();
  for (const entry of entries) {
    const owner = entry.owner ?? "unassigned";
    const cur = byOwner.get(owner) ?? {
      owner,
      run_count: 0,
      best_value: null,
      reached_target_count: 0,
      running_count: 0,
    };
    cur.run_count += 1;
    if (entry.status === "running") cur.running_count += 1;
    if (entry.reached_target) cur.reached_target_count += 1;
    if (entry.best_value !== null) {
      cur.best_value =
        cur.best_value === null
          ? entry.best_value
          : exp.goal === "min"
            ? Math.min(cur.best_value, entry.best_value)
            : Math.max(cur.best_value, entry.best_value);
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

export function getMockCollaborationFeed(limit = 30, orgId = "demo", projectId = "rl"): CollaborationFeedResponse {
  const runs = cloneMock(mockRuns).slice(0, limit);
  const researchersMap = new Map<
    string,
    { owner: string; total_runs: number; running_runs: number; shared_runs: number; last_active_at: number | null }
  >();
  for (const run of runs) {
    const owner = run.owner ?? "unassigned";
    const cur = researchersMap.get(owner) ?? {
      owner,
      total_runs: 0,
      running_runs: 0,
      shared_runs: 0,
      last_active_at: null,
    };
    cur.total_runs += 1;
    if (run.status === "running") cur.running_runs += 1;
    if (run.visibility === "team" || run.visibility === "shared") cur.shared_runs += 1;
    if (cur.last_active_at === null || run.updated_at > cur.last_active_at) cur.last_active_at = run.updated_at;
    researchersMap.set(owner, cur);
  }
  return {
    org_id: orgId,
    project_id: projectId,
    tracker_available: true,
    active_runs: runs.filter((run) => run.status === "running"),
    recent_runs: runs,
    experiments: cloneMock(mockExperiments),
    recent_notes: cloneMock(mockNotes).slice(0, limit),
    researchers: [...researchersMap.values()],
  };
}

export function createMockNote(input: CollaborationNoteInput, orgId = "demo", projectId = "rl"): CollaborationNote {
  const note: CollaborationNote = {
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

export function deleteMockNote(noteId: string): boolean {
  const idx = mockNotes.findIndex((item) => item.id === noteId);
  if (idx === -1) return false;
  mockNotes.splice(idx, 1);
  return true;
}

export function checkMockStorageRegion(input: StorageRegionCheckInput): StorageRegionCheckResult {
  const bucket = /^gs:\/\/([^/]+)/i.exec(input.uri.trim())?.[1] ?? "";
  const hostRegion = input.region?.trim() || "us-central2";
  const allowlisted = Boolean(bucket && input.allowed_buckets?.includes(bucket));
  const bucketLocation = bucket.includes("eu")
    ? "europe-west4"
    : bucket.includes("multi") || bucket.includes("us-multi")
      ? "us"
      : "us-central2";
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

export function createMockWebhook(input: WebhookCreateInput, orgId = "demo", projectId = "rl"): WebhookSubscription {
  const now = isoNow();
  const record: WebhookSubscription = {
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

export function registerMockProject(input: ProjectRegisterInput): ProjectRecord {
  const now = isoNow();
  const existing = mockProjects.find((p) => p.org_id === input.orgId && p.id === input.projectId);
  const record: ProjectRecord = {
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

export function issueMockRoleGrant(input: RoleGrantIssueInput): DurableRoleGrant {
  const grant: DurableRoleGrant = {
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
