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
const T0 = "2026-07-10T";
const T9 = "2026-07-09T";
const ts = (v: string) => (v.startsWith("0:") ? `${T0}${v.slice(2)}Z` : v.startsWith("9:") ? `${T9}${v.slice(2)}Z` : v);
const finiteMean = (v: number[]) => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : null);
const meanOf = <I>(list: I[], fn: (item: I) => number) => finiteMean(list.map(fn));
const percentile = (v: number[], p: number): number | null => {
  if (!v.length) return null;
  const s = [...v].sort((a, b) => a - b);
  const idx = p * (s.length - 1);
  return s[Math.floor(idx)] + (s[Math.ceil(idx)] - s[Math.floor(idx)]) * (idx % 1);
};
const groupBy = <Item, Key>(items: Item[], keyOf: (item: Item) => Key): Map<Key, Item[]> => {
  const m = new Map<Key, Item[]>();
  for (const item of items) {
    const k = keyOf(item);
    let b = m.get(k);
    if (!b) m.set(k, (b = []));
    b.push(item);
  }
  return m;
};
const removeBy = <Item>(list: Item[], pred: (item: Item) => boolean): boolean => {
  const idx = list.findIndex(pred);
  if (idx < 0) return false;
  list.splice(idx, 1);
  return true;
};
const pushClone = <Item>(list: Item[], item: Item): Item => {
  list.unshift(item);
  return cloneMock(item);
};
const pageSlice = <Item>(list: Item[], o: { offset?: number; limit?: number }, defLimit = 100) => {
  const offset = o.offset ?? 0;
  return list.slice(offset, offset + (o.limit ?? defLimit));
};
// Spec suffixes: # number, ? omit-when-empty, @ timestamp, ! boolean ("1"), , comma-list.
const fromTbl = <R>(
  cols: string,
  body: string,
  base: Record<string, unknown> = {},
  xf?: (row: Record<string, unknown>, raw: string[]) => Record<string, unknown> | void,
): R[] => {
  const specs = cols.split("|").map((s) => s.trim());
  return body
    .trim()
    .split("\n")
    .map((line) => {
      const cells = line.split("|").map((c) => c.trim());
      const out: Record<string, unknown> = structuredClone(base);
      specs.forEach((spec, i) => {
        if (!spec || spec === "_") return;
        const v = cells[i] ?? "";
        const opt = spec.endsWith("?");
        const raw = opt ? spec.slice(0, -1) : spec;
        if (opt && !v) return;
        const kind = raw.slice(-1);
        const key = "#@!,".includes(kind) ? raw.slice(0, -1) : raw;
        out[key] =
          kind === "#"
            ? +v
            : kind === "@"
              ? ts(v)
              : kind === "!"
                ? v === "1"
                : kind === ","
                  ? v
                    ? v.split(",")
                    : []
                  : v;
      });
      return (xf?.(out, cells) ?? out) as R;
    });
};

export const mockAttachmentJobs: T.AttachmentJob[] = [];

export const mockAttachmentPlan = (input: T.AttachmentInput): T.AttachmentPlan => ({
  dry_run: true,
  fleet: input.fleet || "tpu-demo",
  fleet_path: "~/.eyvan/fleets/tpu-demo.yaml",
  fleet_yaml: "",
  endpoints: ["http://127.0.0.1:18001", "http://127.0.0.1:18002"],
  actions: fromTbl(
    "step|summary|mutates!|stdin!",
    "install|Install the Eyvan worker on 2 hosts|1|1\napply|Register the existing TPU as a fleet|1|0",
    { argv: [] },
  ),
  limitations: ["Demo only: no machine is contacted or changed."],
  summary: { shape: "v5p-8", hosts: 2, capacity_class: "spot", endpoint_mode: "tunnel" },
});

export const mockDiscoveredTpus: T.DiscoveredTpus = {
  discovered_at: Date.now() / 1000,
  projects: ["demo-research", "demo-lab"],
  tpus: fromTbl(
    "fleet|project|zone|name|node_id|accelerator_type|capacity_class|hosts#|connected!",
    `tpu-train-a-1a2b3c4d | demo-research | us-central1-a | train-a | 1 | v5p-8  | on_demand | 1 | 1
     tpu-spot-b-5e6f7a8b  | demo-lab      | us-east5-a    | spot-b  | 2 | v6e-16 | spot      | 4 | 0`,
    { state: "READY" },
    (r) => (r.connected ? { ...r, cell_state: "ready", last_error: null, next_attempt_at: null } : r),
  ),
  skipped: {},
};

export function createMockAttachment(input: T.AttachmentInput): T.AttachmentJob {
  const fleet = input.fleet || "tpu-demo";
  const now = isoNow();
  return pushClone(mockAttachmentJobs, {
    id: `demo-${Date.now()}`,
    target: input.target,
    status: "succeeded",
    progress: ["Demo: worker installation simulated", "Demo: fleet registration simulated"],
    result: { fleet, ready: true, cells: [], submit: `init(fleet="${fleet}")`, limitations: [] },
    error: null,
    started_at: now,
    finished_at: now,
  });
}

export const mockWorkloads: T.WorkloadSummary[] = fromTbl(
  "id|name|project|user|status|priority|_|_|_|_|_|_|submittedAt@|startedAt@?|cell?|progress#?|budgetSpent#|budgetLimit#|queueReason?",
  `wrk-9f31 | llama-70b-sft-v4     | foundation-models | maya.chen   | running   | batch       | 24  | 192  | TPU v5p | 8  | 8  | 8x NVLink / same region | 0:05:42:00 | 0:06:01:00 | iad-gpu-02 | 68  | 4820 | 9200 |
   wrk-a284 | reward-model-sweep   | alignment         | samir.patel | queued    | batch       | 24  | 192  | TPU v6e | 8  | 4  | same zone               | 0:07:15:00 |            |            |     | 0    | 2800 | Waiting for 4 contiguous TPU v6e hosts in us-east
   wrk-1bd0 | nightly-tokenization | data-platform     | alex.kim    | completed | batch       | 8   | 32   |         |    | 64 |                         | 9:23:00:00 | 9:23:04:00 | ord-cpu-03 | 100 | 184  | 500  |
   wrk-57ee | serve-canary-bench   | inference         | liam.jones  | failed    | interactive | 8   | 64   | TPU v5p | 1  | 4  |                         | 0:06:56:00 | 0:06:59:00 | iad-gpu-01 | 24  | 38   | 400  |`,
  { org: "demo" },
  (r, c) => {
    r.resources = {
      cpu: +c[6],
      memoryGb: +c[7],
      ...(c[8] ? { accelerator: c[8] } : {}),
      ...(c[9] ? { acceleratorCount: +c[9] } : {}),
      replicas: +c[10],
      ...(c[11] ? { topology: c[11] } : {}),
    };
  },
);

const sharedTimeline: T.TimelineEvent[] = fromTbl(
  "id|timestamp@|title|detail|severity|actor",
  `evt-1 | 0:06:01:32 | Gang committed           | All 8 workers passed the launch barrier in iad-gpu-02.       | success | cell-scheduler
   evt-2 | 0:05:59:18 | Capacity lease activated | Lease lse-8c14 activated with 64 TPU v5p accelerators.       | info    | capacity-controller
   evt-3 | 0:05:42:00 | Workload admitted        | Standard-band admission passed budget and fair-share checks. | success | admission-controller`,
);

const sharedLogs: T.LogEntry[] = fromTbl(
  "id|timestamp@|level|source|message",
  `log-1 | 0:08:35:44.102 | INFO | trainer        | step=4820 loss=1.842 grad_norm=0.918 tokens_per_second=184220
   log-2 | 0:08:35:32.731 | INFO | checkpoint     | async checkpoint 4800 committed to gs://eyvan-checkpoints/llama-70b-sft-v4
   log-3 | 0:08:34:51.443 | WARN | input-pipeline | shard 119 read latency 842ms exceeded 750ms target`,
);

function detailFor(workload: T.WorkloadSummary): T.WorkloadDetail {
  const acc = workload.resources.accelerator ?? "CPU";
  const count = Math.min(workload.resources.replicas, 8);
  return {
    ...workload,
    command: "python -m easydel.scripts.elarge --config configs/llama_70b_sft.yaml",
    checkpointUri: "gs://eyvan-checkpoints/llama-70b-sft-v4/step-4800",
    leaseId: workload.cell ? `lse-${workload.id.slice(4)}` : undefined,
    labels: { environment: "production", cost_center: workload.project, checkpointable: "true" },
    resubmit: {
      poolIds: workload.resources.accelerator
        ? ["research-v6e-8-us-east5-a", "research-v6e-8-us-east5-b"]
        : ["research-cpu-16"],
      form: {
        name: workload.name,
        command: "python -m easydel.scripts.elarge --config configs/llama_70b_sft.yaml",
        pods: workload.resources.replicas,
        priority: workload.priority,
        estimatedDurationSeconds: 28_800,
        checkpointable: true,
        checkpointHook: "python scripts/checkpoint.py",
        checkpointUri: "gs://eyvan-checkpoints/llama-70b-sft-v4",
        environment: { WANDB_PROJECT: workload.project, JAX_PLATFORMS: "tpu,cpu" },
        labels: { environment: "production", cost_center: workload.project },
      },
      hidden: { maxRetries: 3 },
    },
    allocation: Array.from({ length: count }, (_, i) => ({
      host: `${workload.cell ?? "pending"}-worker-${String(i + 1).padStart(2, "0")}`,
      rack: `rack-${Math.floor(i / 4) + 3}`,
      resource: `${workload.resources.acceleratorCount ?? 1}x ${acc}`,
      state: workload.status === "provisioning" && i > 4 ? "starting" : "ready",
    })),
    timeline: sharedTimeline.map((e) => ({ ...e, id: `${workload.id}-${e.id}` })),
    logs: sharedLogs.map((e) => ({ ...e, id: `${workload.id}-${e.id}` })),
  };
}

export const mockCells: T.Cell[] = fromTbl(
  "id|name|backend|region|zone|status|utilization#|activeWorkloads#|queuedWorkloads#|topology|_|lastHeartbeat@",
  `cell-iad-gpu-01 | iad-gpu-01 | AWS EC2    | us-east    | iad-a | healthy     | 86 | 12 | 3 | 8 racks / EFA fabric | TPU v5p:112:128,TPU v6e:40:64,CPU:1830:2304 | 0:08:36:18
   cell-fra-gpu-01 | fra-gpu-01 | Kubernetes | eu-central | fra-b | unavailable | 63 | 6  | 2 | 6 racks / RoCE       | TPU v5e:54:96,CPU:620:1024                  | 0:08:36:02
   cell-ord-cpu-03 | ord-cpu-03 | Bare metal | us-central | ord-2 | draining    | 46 | 11 | 0 | 12 racks / 100GbE    | CPU:2040:4608,RAM TB:18:36                  | 0:08:35:58`,
  {},
  (r, c) => {
    r.resources = c[10].split(",").map((s) => {
      const [name, used, total] = s.split(":");
      return { name, used: +used, total: +total };
    });
  },
);

export const mockLeases: T.CapacityLease[] = fromTbl(
  "id|workloadId?|owner|cell|resource|amount|class|state|expiresAt@|spendPerHour#",
  `lse-9f31    | wrk-9f31 | foundation-models | iad-gpu-02 | TPU v5p | 64 accelerators / 8 hosts | reserved | active     | 0:10:36:00 | 724
   lse-c711    | wrk-c711 | evals             | fra-gpu-01 | TPU v5e | 8 accelerators / 8 hosts  | spot     | activating | 0:09:20:00 | 38
   lse-warm-8a |          | platform          | iad-gpu-01 | TPU v6e | 16 accelerators / 2 hosts | reserved | revoking   | 0:08:45:00 | 104`,
);

export const mockBudgets: T.Budget[] = fromTbl(
  "id|owner|scope|spent#|limit#|forecast#|enforcement",
  `bdg-org        | Eyvan Research    | organization | 124380 | 180000 | 168200 | soft
   bdg-foundation | foundation-models | project      | 52740  | 68000  | 73400  | hard
   bdg-alignment  | alignment         | project      | 21980  | 42000  | 36750  | soft`,
  { period: "July 2026" },
);

export const mockPolicies: T.SchedulingPolicy[] = fromTbl(
  "id|name|scope|type|summary|crossRegionTransferPolicy|crossRegionAllowedBuckets,|updatedAt@",
  `pol-priority | Production priority bands   | all cells          | priority   | production > interactive > batch; aging after 4 hours          | allow |                         | 2026-07-08T13:40:00Z
   pol-preempt  | Checkpoint all workers      | TPU pools          | preemption | Checkpoint grace 180s; max 2 preemptions per workload per hour | warn  |                         | 9:17:12:00
   pol-locality | Dataset locality preference | training workloads | placement  | Prefer cached shards when transfer delta exceeds 90 seconds    | ban   | example-shared-datasets | 2026-07-06T11:04:00Z`,
  { preemptionEnabled: true, crossRegionAllowMultiregion: true },
);

export const mockAuditEvents: T.AuditEvent[] = fromTbl(
  "id|timestamp@|action|actor|target|category|severity|detail|requestId",
  `aud-7712 | 0:08:35:12 | lease.renewed               | cell-scheduler/iad-gpu-02 | lse-9f31          | capacity | info     | Lease generation advanced from 11 to 12 for 64 TPU v5p accelerators.       | req-e8d12c
   aud-7711 | 0:08:31:40 | workload.preemption_started | global-scheduler          | wrk-7c92          | workload | warning  | Batch gang selected as a complete victim for production workload wrk-2ae1. | req-f9a203
   aud-7709 | 0:08:22:10 | policy.updated              | maya.chen                 | foundation-models | policy   | info     | Cross-region transfer changed from allow to warn.                          | req-1a94be
   aud-7706 | 0:08:12:55 | cell.degraded               | health-controller         | fra-gpu-01        | system   | critical | Provision success for TPU v5e fell below 70% over the last 15 minutes.     | req-6cd18b
   aud-7704 | 0:07:58:20 | budget.threshold_crossed    | budget-controller         | foundation-models | budget   | warning  | Monthly forecast reached 108% of the hard project budget.                  | req-52c137`,
);

export const mockDashboardData: T.DashboardData = {
  health: { status: "demo", service: "eyvan" },
  overview: {
    queued: 18,
    running: 42,
    fleetUtilization: 74,
    monthlySpend: 124380,
    monthlyBudget: 180000,
    successRate: 97.8,
    queueTrend: fromTbl("label|submitted#|admitted#", "02:00|7|4\n04:00|8|8\n06:00|12|9\n08:00|18|13"),
    priorityQueue: fromTbl("priority|count#|oldestMinutes#", "production|1|2\ninteractive|3|11\nbatch|14|286"),
    fleetBreakdown: fromTbl(
      "resource|used#|total#|pending#",
      "TPU v5p|208|256|16\nTPU v6e|40|64|32\nCPU cores|5870|9984|384",
    ),
    alerts: fromTbl(
      "id|severity|title|detail|timestamp@",
      `alert-fra    | critical | TPU v5e capacity degraded in fra-gpu-01 | Provision success is 64%; new interactive work is preferring us-east. | 0:08:12:55
       alert-budget | warning  | Foundation models forecast above budget | Current forecast is $73.4k against a $68k hard limit.                 | 0:07:58:20`,
    ),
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

/** Demo answer for `GET /workloads/{id}/explain`: placed workloads report `not_pending`, queued ones list rejections. */
export const getMockWorkloadExplanation = (id: string): T.WorkloadExplanation | undefined => {
  const w = mockWorkloads.find((i) => i.id === id);
  if (!w) return undefined;
  const pending = !w.cell;
  return {
    workload_id: w.id,
    state: w.status,
    placeable: false,
    placement_cell_id: w.cell ?? null,
    code: pending ? "no_capacity" : "not_pending",
    message: pending ? (w.queueReason ?? "No cell has free capacity for this request") : "currently active",
    scheduling_reason: pending ? (w.queueReason ?? null) : null,
    cells: pending
      ? mockCells.map((c) => ({
          cell_id: c.name,
          code: c.status === "healthy" ? "insufficient_capacity" : "hard_constraint",
          message: c.status === "healthy" ? "Not enough free accelerators" : `Cell is ${c.status}`,
        }))
      : [],
    considered_cell_count: mockCells.length,
    provisioning_cell_ids: [],
  };
};

/** Demo answer for `GET /workloads/{id}/cost`, derived from the workload's budget figures. */
export const getMockWorkloadSpend = (id: string): T.WorkloadSpend | undefined => {
  const w = mockWorkloads.find((i) => i.id === id);
  if (!w) return undefined;
  const acc = w.resources.accelerator?.replace(/^TPU /, "").toLowerCase();
  const held = Boolean(w.cell);
  const spent = w.budgetSpent ?? 0;
  const hours = held && acc ? Math.round((spent / 4.2) * 10) / 10 : 0;
  const active = w.status === "running";
  return {
    workloadId: w.id,
    state: w.status,
    leases: held ? 1 : 0,
    settled: active ? 0 : spent,
    reserved: active ? spent : 0,
    priced: true,
    acceleratorHours: acc && hours > 0 ? { [acc]: hours } : {},
    ...(acc
      ? { shape: `${acc}-${(w.resources.acceleratorCount ?? 1) * w.resources.replicas}`, capacityClass: "on-demand" }
      : {}),
    ...(acc ? { onDemandHourly: 6.1 } : {}),
    onDemandSource: "list price",
  };
};

export const mockAvailableShapes: T.AvailableShape[] = fromTbl(
  "pool|shape|capacityClass|zone",
  `research-v6e-8-us-east5-a | v6e-8  | spot      | us-east5-a
   research-v6e-8-us-east5-b | v6e-8  | spot      | us-east5-b
   research-cpu-16           | cpu-16 | on_demand | us-east5-a`,
  { fleet: "research", region: "us-east5" },
);

export const mockCapacityAvailability: T.CapacityAvailability = {
  observed_at: isoNow(),
  pools: [
    { pool: "research-v6e-8-us-east5-a", free_cells: { 1: 2 } },
    { pool: "research-v6e-8-us-east5-b", free_cells: {} },
    { pool: "research-cpu-16", free_cells: { 1: 1 } },
  ],
  waiting: [
    { fleet: "research", accelerator_type: "cpu-16", workloads: 0 },
    { fleet: "research", accelerator_type: "v6e-8", workloads: 3 },
  ],
};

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
  return { ...detailFor(workload), command: input.command, labels: input.labels };
}

const RUN_STARTED = 1792627200;
const RUN_EXTRAS: Record<string, Partial<T.RunSummary>> = {
  "pong-seed-3": {
    workload_id: mockWorkloads[0].id,
    summary: { best_return: 21, "loss/policy": 0.031 },
    latest_metrics: { "loss/policy": 0.031, "reward/mean": 20.4, "system/sps": 9120 },
  },
  "grpo-math": {
    summary: { mean_reward: 0.71 },
    latest_metrics: { "reward/mean": 0.71, "policy/kl": 0.018 },
  },
  "pong-seed-1": {
    summary: { best_return: 21 },
    latest_metrics: { "loss/policy": 0.038, "reward/mean": 21.0, "system/sps": 8940 },
  },
  diverged: {
    summary: { reason: "KL guard crossed" },
    latest_metrics: { "loss/policy": 0.89, "reward/mean": -14.2 },
  },
};

export const mockRuns: T.RunSummary[] = fromTbl(
  "run_id|name|status|owner|visibility|shared_with,|group?|tags,|attempts#|last_step#?|keys_count#|experiment_id?|experiment?|pinned!|notes_count#|duration_s#",
  `pong-seed-3  | ppo-atari/pong-s3 | running  | alice | team    |       | sweep-3   | pong,seed=3 | 3 | 330 | 4 | exp-pong-speedrun | Atari Pong Speedrun | 1 | 2 | 4200
   grpo-math    | grpo/math-7b      | running  | bob   | team    |       | grpo-math | grpo,math   | 1 | 260 | 4 | exp-grpo-math     | GRPO Math Reasoning | 0 | 1 | 4200
   pong-seed-1  | ppo-atari/pong-s1 | finished | bob   | shared  | alice | sweep-3   | pong,seed=1 | 1 | 400 | 4 | exp-pong-speedrun | Atari Pong Speedrun | 0 | 0 | 3600
   diverged     | ppo-atari/lr-1e3  | failed   | carol | team    |       | sweep-3   | lr=1e-3     | 1 | 118 | 4 | exp-pong-speedrun | Atari Pong Speedrun | 0 | 1 | 2400
   offline-eval | offline-eval      | unknown  | alice | private |       |           | offline     | 1 |     | 0 |                   |                     | 0 | 0 | 1200`,
  {
    org_id: "demo",
    project_id: "rl",
    group: null,
    workload_id: null,
    started_at: RUN_STARTED,
    last_step: null,
    summary: {},
    experiment_id: null,
    experiment: null,
    latest_metrics: {},
  },
  (r) => ({ ...r, updated_at: RUN_STARTED + (r.duration_s as number), ...RUN_EXTRAS[r.run_id as string] }),
);

export function getMockRun(runId: string): T.RunDetail | undefined {
  const run = mockRuns.find((c) => c.run_id === runId);
  if (!run) return undefined;
  const grpo = run.run_id === "grpo-math";
  const k = Boolean(run.keys_count);
  return cloneMock({
    ...run,
    config: grpo
      ? { algo: "grpo", model: "math-7b", group_size: 8, max_tokens: 1024 }
      : { algo: "ppo", env: "Pong-v5", seed: 3, learning_rate: 0.00025, num_envs: 64 },
    keys: grpo
      ? ["reward/mean", "groups/zero_variance_frac", "policy/kl", "system/tokens_per_second"]
      : k
        ? ["loss/policy", "loss/value", "reward/mean", "system/sps"]
        : [],
    axes: ["env_steps"],
    hist_keys: k ? ["advantages", "policy/logits"] : [],
    episodes: { train: k && !grpo ? 10560 : 0, eval: k && !grpo ? 80 : 0 },
    episode_axes: ["env_steps"],
    envs: k ? ["Pong-v5"] : [],
    actors: k ? 32 : 0,
    rollouts: run.run_id.startsWith("pong") ? 4 : 0,
    completion_groups: grpo ? 32 : 0,
    table_keys: k ? ["eval/cases"] : [],
    media_keys: k ? ["eval/frame"] : [],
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
  return {
    run_id: run.run_id,
    x,
    series: keys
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
      ),
  };
}

export function getMockRunHistograms(run: T.RunDetail, o: T.RunHistogramsOptions): T.RunHistogramsResponse {
  const x = o.x ?? "step";
  const total = run.hist_keys?.includes(o.key) && trackingX(run, 0, x) !== null && (o.rank ?? 0) === 0 ? 67 : 0;
  const n = Math.min(total, o.points ?? 200);
  const bins = o.bins ?? 64;
  const edges = total ? Array.from({ length: bins + 1 }, (_, i) => -4 + (i * 8) / bins) : [];
  return {
    run_id: run.run_id,
    key: o.key,
    rank: o.rank ?? 0,
    x,
    edges,
    total,
    downsampled: total > n,
    columns: Array.from({ length: n }, (_, i) => {
      const p = n === 1 ? 1 : i / (n - 1);
      const step = Math.round(p * (run.last_step ?? 0));
      const std = (o.key === "advantages" ? 1.4 : 2) * Math.exp(-p * 3) + 0.35;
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
      const last = episodes[episodes.length - 1];
      for (let s = 0; s < 10; s++) {
        episodes.push({
          ...last,
          kind: "eval",
          actor: null,
          checkpoint: `ckpt-${String(step).padStart(4, "0")}`,
          ret: Math.min(21, center + 0.5 + Math.sin(s) * 0.6),
          t: run.started_at + step * 12 + 1 + s / 100,
          rank: 0,
        });
      }
    }
  }
  if (run.attempts > 1) episodes.push(...episodes.slice(-32).map((ep) => ({ ...ep, attempt: 1, replayed: true })));
  return episodes;
}

export function getMockRunEpisodes(run: T.RunDetail, o: T.RunEpisodesOptions = {}): T.RunEpisodesResponse {
  const all = demoEpisodes(run)
    .filter(
      (ep) =>
        (!o.kind || ep.kind === o.kind) &&
        (o.actor === undefined || ep.actor === o.actor) &&
        (o.env === undefined || ep.env === o.env) &&
        (o.includeReplayed || !ep.replayed),
    )
    .sort((a, b) => b.t - a.t || b.attempt - a.attempt);
  return { episodes: pageSlice(all, o, 100), total: all.length };
}

export function getMockEpisodeCurve(run: T.RunDetail, o: T.EpisodeCurveOptions = {}): T.EpisodeCurveResponse {
  const metric = o.metric ?? "return";
  const kind = o.kind ?? "train";
  const x = o.x ?? "step";
  const raw = demoEpisodes(run);
  const eligible = raw.filter(
    (ep) =>
      !ep.replayed &&
      ep.kind === kind &&
      (o.env === undefined || ep.env === o.env) &&
      (o.actor === undefined || ep.actor === o.actor) &&
      trackingX(run, ep.step!, x) !== null,
  );
  const n = Math.min(o.points ?? 200, eligible.length);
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
      const vals = batch.map((ep) => Number(metric === "return" ? ep.ret : ep.length));
      const xs = batch.map((ep) => trackingX(run, ep.step!, x)!);
      return {
        x: finiteMean(xs)!,
        x_min: Math.min(...xs),
        x_max: Math.max(...xs),
        count: batch.length,
        mean: finiteMean(vals),
        min: Math.min(...vals),
        max: Math.max(...vals),
        p5: percentile(vals, 0.05),
        p25: percentile(vals, 0.25),
        p50: percentile(vals, 0.5),
        p75: percentile(vals, 0.75),
        p95: percentile(vals, 0.95),
        success_rate: meanOf(batch, (ep) => Number(ep.success)),
      };
    }),
  };
}

export function getMockEpisodeBreakdown(
  run: T.RunDetail,
  o: T.EpisodeBreakdownOptions = {},
): T.EpisodeBreakdownResponse {
  const episodes = demoEpisodes(run);
  const live = episodes.filter((ep) => !ep.replayed);
  const selected = live.filter((ep) => ep.kind === (o.kind ?? "train"));
  const actors = [...groupBy(selected, (ep) => ep.actor).entries()]
    .sort(([a], [b]) => (a === null ? 1 : b === null ? -1 : Number(a) - Number(b)))
    .map(([actor, all]) => {
      const win = all.slice(-(o.last ?? 200));
      const vals = win.map((ep) => Number(ep.ret));
      const lags = win.map((ep) => ep.learner_version! - ep.policy_version!);
      return {
        actor,
        count: all.length,
        window: win.length,
        mean_return: finiteMean(vals),
        p50_return: percentile(vals, 0.5),
        last_return: vals.at(-1) ?? null,
        mean_length: meanOf(win, (ep) => ep.length!),
        success_rate: meanOf(win, (ep) => Number(ep.success)),
        mean_lag: finiteMean(lags),
        max_lag: lags.length ? Math.max(...lags) : null,
        last_t: win.at(-1)!.t,
      };
    });
  const trainLags = live.filter((ep) => ep.kind === "train").map((ep) => ep.learner_version! - ep.policy_version!);
  const lagCounts = Array<number>(16).fill(0);
  let over = 0;
  let negative = 0;
  for (const l of trainLags) {
    if (l < 0) negative += 1;
    else if (l >= 16) over += 1;
    else lagCounts[l] += 1;
  }
  const evals = [
    ...groupBy(
      live.filter((ep) => ep.kind === "eval"),
      (ep) => ep.checkpoint,
    ).entries(),
  ].map(([checkpoint, batch]) => {
    const vals = batch.map((ep) => Number(ep.ret));
    const mean = finiteMean(vals)!;
    return {
      checkpoint,
      policy_version: batch[0].policy_version,
      step: batch[0].step,
      count: batch.length,
      mean_return: mean,
      std_return: Math.sqrt(meanOf(vals, (v) => (v - mean) ** 2)!),
      min_return: Math.min(...vals),
      max_return: Math.max(...vals),
      success_rate: meanOf(batch, (ep) => Number(ep.success)),
      mean_length: meanOf(batch, (ep) => ep.length!),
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
            mean_return: meanOf(selected, (e) => Number(e.ret)),
            success_rate: meanOf(selected, (e) => Number(e.success)),
          },
        ]
      : [],
    lag: {
      counts: lagCounts,
      over,
      negative,
      count: trainLags.length,
      p50: percentile(trainLags, 0.5),
      p95: percentile(trainLags, 0.95),
      max: trainLags.length ? Math.max(...trainLags) : null,
    },
    evals,
    replayed_excluded: episodes.length - live.length,
  };
}

const DEMO_PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0ioAAAAASUVORK5CYII=";
const demoBlob: T.BlobRef = { sha256: "d".repeat(64), content_type: "image/png", bytes: 68, available: true };

const demoRollouts = (run: T.RunDetail): T.RunRollout[] =>
  Array.from({ length: run.rollouts ?? 0 }, (_, i) => {
    const length = 180 + i * 20;
    const seq = <V>(fn: (t: number) => V) => Array.from({ length }, (_, t) => fn(t));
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
      actions: seq((t) => Math.floor(t / 8) % 4),
      tracks: {
        reward: seq((t) => (t % 31 === 30 ? 1 : t % 57 === 56 ? -1 : 0)),
        value: seq((t) => 0.6 + Math.sin(t / 18 + i) * 0.3),
        entropy: seq((t) => 0.7 + Math.cos(t / 23) * 0.2),
        done: seq((t) => Number(t === length - 1)),
      },
    };
  });

export function getMockRunRollouts(run: T.RunDetail, o: T.RunRolloutsOptions = {}): T.RunRolloutsResponse {
  const all = demoRollouts(run)
    .filter((i) => (!o.kind || i.kind === o.kind) && (o.actor === undefined || i.actor === o.actor))
    .reverse();
  return {
    total: all.length,
    rollouts: pageSlice(all, o, 50).map(({ tracks, actions: _a, ...s }) => ({
      ...s,
      track_names: Object.keys(tracks),
    })),
  };
}
export const getMockRunRollout = (run: T.RunDetail, id: string) => demoRollouts(run).find((i) => i.id === id);

const demoCompletions = (run: T.RunDetail): T.RunCompletion[] =>
  Array.from({ length: run.completion_groups ?? 0 }, (_, i) => {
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
    const mean = meanOf(responses, (r) => r.reward)!;
    const std = Math.sqrt(meanOf(responses, (r) => (r.reward - mean) ** 2)!);
    responses.forEach((r) => (r.advantage = std < 1e-8 ? 0 : (r.reward - mean) / std));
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
      mean_tokens: meanOf(responses, (r) => r.tokens)!,
      truncated: 1,
      attempt: 1,
      rank: 0,
      replayed: false,
    };
  });

export function getMockRunCompletions(run: T.RunDetail, o: T.RunCompletionsOptions = {}): T.RunCompletionsResponse {
  const all = demoCompletions(run);
  const selected = all
    .filter((i) => o.step === undefined || i.step === o.step)
    .sort((a, b) =>
      o.sort === "zero_variance"
        ? Number(b.zero_variance) - Number(a.zero_variance) || b.t - a.t
        : o.sort === "reward"
          ? (b.mean_reward ?? 0) - (a.mean_reward ?? 0) || b.t - a.t
          : b.t - a.t,
    );
  return {
    groups: pageSlice(selected, o, 50).map(({ responses: _r, answer: _a, policy_version: _p, ...s }) => s),
    total: selected.length,
    steps: [...new Set(all.map((i) => i.step!))],
  };
}
export const getMockRunCompletion = (run: T.RunDetail, id: string) => demoCompletions(run).find((i) => i.id === id);

export const getMockCompletionStats = (run: T.RunDetail, points = 200): T.CompletionStatsResponse => ({
  steps: [...groupBy(demoCompletions(run), (i) => i.step!).entries()].slice(0, points).map(([step, batch]) => ({
    step,
    groups: batch.length,
    mean_reward: meanOf(batch, (i) => i.mean_reward!),
    zero_variance_frac: batch.filter((i) => i.zero_variance).length / batch.length,
    mean_tokens: meanOf(batch, (i) => i.mean_tokens!),
    truncated_frac: 1 / 8,
    components: { correct: 0.65, format: 0.175 },
  })),
});

export function getMockRunTable(run: T.RunDetail, o: T.RunTableOptions = {}): T.RunTableResponse | undefined {
  if (!o.key) return { keys: (run.table_keys ?? []).map((key) => ({ key, count: 2, last_step: 260 })) };
  if (!run.table_keys?.includes(o.key) || (o.step !== undefined && ![250, 260].includes(o.step))) return undefined;
  return {
    key: o.key,
    step: o.step ?? 260,
    t: run.started_at + 3100,
    steps: [250, 260],
    columns: ["case", "prediction", "passed", "frame"],
    rows: [
      ["pong-01", "<b>plain text</b>", true, demoBlob],
      ["pong-02", "42", false, null],
    ],
  };
}

export function getMockRunMedia(run: T.RunDetail, o: T.RunMediaOptions = {}): T.RunMediaResponse {
  const all = (run.media_keys ?? [])
    .filter((key) => !o.key || key === o.key)
    .map((key) => ({
      key,
      step: 260,
      t: run.started_at + 3100,
      caption: "Demo frame · tiny PNG · no video in demo",
      blob: { ...demoBlob },
    }));
  return { media: pageSlice(all, o, 100), total: all.length };
}

export const getMockRunBlob = (run: T.RunDetail, digest: string): Blob | undefined =>
  run.media_keys?.length && digest === demoBlob.sha256
    ? new Blob([Uint8Array.from(atob(DEMO_PNG), (c) => c.charCodeAt(0))], { type: "image/png" })
    : undefined;

const EXP_BASE = {
  org_id: "demo",
  project_id: "rl",
  metric_key: "reward/mean",
  goal: "max",
  target_value: null,
  group_filter: null,
  tag_filter: [],
  visibility: "team",
  shared_with: [],
  pinned_baseline_run_id: null,
  created_at: "2026-07-08T10:00:00Z",
  updated_at: `${T0}08:30:00Z`,
  notes_count: 1,
  run_count: 1,
  running_count: 1,
};

export const mockExperiments: T.ExperimentRecord[] = fromTbl(
  "id|name|subject|kind|description|target_value#?|group_filter|tag_filter,|owner|pinned_baseline_run_id?|created_at@?|updated_at@?|notes_count#?|run_count#?|leader_run_id|leader_owner|leader_value#",
  `exp-pong-speedrun | Atari Pong Speedrun | rl-speedrun   | speedrun   | Fastest wall-clock and step count to reach mean reward >= 20.0 on Pong-v5. | 20 | sweep-3   |      | alice | pong-seed-3 |            |            | 2 | 3 | pong-seed-1 | bob | 21
   exp-grpo-math     | GRPO Math Reasoning | post-training | experiment | Reward shaping and KL penalty sweeps for 7B math reasoning checkpoints.    |    | grpo-math | grpo | bob   |             | 9:14:20:00 | 0:08:10:00 |   |   | grpo-math   | bob | 0.71`,
  EXP_BASE,
);

export const mockNotes: T.CollaborationNote[] = fromTbl(
  "id|target_type|target_id|author|body|metric_ref|step_ref#|created_at@",
  `note-1 | experiment | exp-pong-speedrun | alice | Pinned pong-seed-3 as baseline. Cosine LR decay shaved 180s off time-to-20. | reward/mean | 280 | 0:07:55:00
   note-2 | run        | pong-seed-3       | bob   | Value loss stabilizes cleanly after attempt 2 resume.                       | loss/policy | 220 | 0:08:15:00`,
  { org_id: "demo", project_id: "rl" },
);

export const mockWebhooks: T.WebhookSubscription[] = fromTbl(
  "id|url|entity_types,|actions,|created_at|updated_at",
  "whk-demo-1|https://hooks.example.org/eyvan/events|workload,budget|workload.failed,budget.threshold_crossed|2026-07-08T12:00:00Z|2026-07-08T12:00:00Z",
  { org_id: "demo", project_id: "rl", enabled: true },
);

export const mockManagedArtifacts: T.ManagedArtifact[] = fromTbl(
  "uri|kind|state|record_generation#|size_bytes#|sha256|object_version|created_at@|updated_at@",
  "gs://example-bucket/workspaces/sha256-a1b2c3d4.tar.gz|workspace|active|1|18420112|a1b2c3d4e5f60718293a4b5c6d7e8f90|1720601000000|0:06:00:00|0:06:00:00",
  { org_id: "demo", project_id: "rl" },
);

export const mockProjects: T.ProjectRecord[] = fromTbl(
  "id|display_name|owner|created_at|updated_at",
  `rl                | RL Research       | alice | 2026-07-01T00:00:00Z | 2026-07-01T00:00:00Z
   foundation-models | Foundation Models | bob   | 2026-07-02T00:00:00Z | 2026-07-02T00:00:00Z`,
  { org_id: "demo", enabled: true },
);

export const mockRoleGrants: T.DurableRoleGrant[] = fromTbl(
  "subject|_|reason|granted_by|granted_at",
  `alice | project_admin    | Lead researcher | admin | 2026-07-01T00:00:00Z
   bob   | project_operator | Contributor     | alice | 2026-07-03T00:00:00Z`,
  {},
  (r, c) => {
    r.grant = { role: c[1], org_id: "demo", project_id: "rl" };
  },
);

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
  const series_by_key: Record<string, Record<string, T.RunCompareSeriesData>> = {};
  const metric_summary: T.RunCompareMetricSummaryRow[] = [];
  for (const key of selectedKeys) {
    const perRun: Record<string, T.RunCompareSeriesData> = {};
    const values: T.RunCompareMetricSummaryRow["values"] = {};
    runs.forEach((run, idx) => {
      const item = run.keys.includes(key) ? getMockRunSeries(run, [key], x, points).series[0] : undefined;
      if (!item) return;
      const ys = item.points.map((pt) => (pt[1] === null ? null : Number((pt[1] * (1 - idx * 0.05)).toFixed(4))));
      perRun[run.run_id] = { x: item.points.map((pt) => pt[0]), y: ys };
      const finite = ys.filter((v): v is number => v !== null && Number.isFinite(v));
      values[run.run_id] = {
        latest: finite.at(-1) ?? null,
        min: finite.length ? Math.min(...finite) : null,
        max: finite.length ? Math.max(...finite) : null,
        last_step: run.last_step,
      };
    });
    series_by_key[key] = perRun;
    metric_summary.push({ key, values });
  }
  const flat = new Map(runs.map((r) => [r.run_id, flattenConfig(r.config)]));
  const config_diff = [...new Set(runs.flatMap((r) => Object.keys(flat.get(r.run_id) ?? {})))]
    .sort()
    .map((key) => {
      const values: Record<string, unknown> = {};
      const seen = new Set<string>();
      for (const r of runs) seen.add(JSON.stringify((values[r.run_id] = flat.get(r.run_id)?.[key])));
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
    series_by_key,
    config_diff,
    metric_summary,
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
  return pushClone(mockExperiments, {
    ...(EXP_BASE as unknown as T.ExperimentRecord),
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
  });
}

export const updateMockExperiment = (expId: string, patch: T.ExperimentUpdatePatch): T.ExperimentRecord | undefined => {
  const existing = mockExperiments.find((i) => i.id === expId);
  if (!existing) return undefined;
  Object.assign(existing, { ...patch, updated_at: isoNow() });
  return cloneMock(existing);
};
export const deleteMockExperiment = (expId: string): boolean => removeBy(mockExperiments, (i) => i.id === expId);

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
  const raw = matched
    .map((run) => {
      const mVal = mk ? (run.latest_metrics?.[mk] ?? run.summary[mk]) : null;
      const val = typeof mVal === "number" ? mVal : null;
      const reached =
        val !== null &&
        exp.target_value !== null &&
        (exp.goal === "min" ? val <= exp.target_value : val >= exp.target_value);
      return {
        run,
        val,
        reached,
        steps: reached && run.last_step !== null ? Math.max(1, Math.round(run.last_step * 0.78)) : null,
        time: reached && run.duration_s ? Math.round(run.duration_s * 0.72) : null,
      };
    })
    .sort((a, b) => {
      if (exp.target_value !== null && a.reached !== b.reached) return a.reached ? -1 : 1;
      if (exp.target_value !== null && a.reached && b.reached && a.time !== b.time)
        return (a.time ?? Infinity) - (b.time ?? Infinity);
      if (a.val === null && b.val === null) return b.run.updated_at - a.run.updated_at;
      if (a.val === null) return 1;
      if (b.val === null) return -1;
      return exp.goal === "min" ? a.val - b.val : b.val - a.val;
    });
  const baseId = exp.pinned_baseline_run_id ?? matched.find((r) => r.pinned)?.run_id ?? null;
  const baseVal = (baseId ? raw.find((i) => i.run.run_id === baseId)?.val : null) ?? null;
  const entries: T.ExperimentLeaderboardEntry[] = raw.map(({ run, val, reached, steps, time }, idx) => ({
    rank: idx + 1,
    run_id: run.run_id,
    name: run.name,
    owner: run.owner ?? null,
    status: run.status,
    visibility: run.visibility,
    pinned: Boolean(run.pinned),
    is_baseline: run.run_id === baseId,
    is_record: idx === 0 && val !== null,
    best_value: val,
    latest_value: val,
    delta_vs_baseline: val !== null && baseVal !== null ? Number((val - baseVal).toFixed(4)) : null,
    reached_target: reached,
    steps_to_target: steps,
    time_to_target_s: time,
    last_step: run.last_step,
    duration_s: run.duration_s ?? null,
    updated_at: run.updated_at,
    tags: run.tags,
    group: run.group,
  }));
  const researcher_breakdown = [...groupBy(entries, (e) => e.owner ?? "unassigned").entries()].map(([owner, list]) => {
    const vals = list.map((e) => e.best_value).filter((v): v is number => v !== null);
    return {
      owner,
      run_count: list.length,
      best_value: vals.length ? (exp.goal === "min" ? Math.min(...vals) : Math.max(...vals)) : null,
      reached_target_count: list.filter((e) => e.reached_target).length,
      running_count: list.filter((e) => e.status === "running").length,
    };
  });
  return cloneMock({
    experiment: exp,
    metric_key: exp.metric_key,
    goal: exp.goal,
    target_value: exp.target_value,
    baseline_run_id: baseId,
    baseline_value: baseVal,
    tracker_available: true,
    entries,
    researcher_breakdown,
    notes_count: mockNotes.filter((n) => n.target_type === "experiment" && n.target_id === exp.id).length,
  });
}

export function getMockCollaborationFeed(limit = 30, orgId = "demo", projectId = "rl"): T.CollaborationFeedResponse {
  const runs = cloneMock(mockRuns).slice(0, limit);
  const researchers = [...groupBy(runs, (r) => r.owner ?? "unassigned").entries()].map(([owner, list]) => ({
    owner,
    total_runs: list.length,
    running_runs: list.filter((r) => r.status === "running").length,
    shared_runs: list.filter((r) => r.visibility === "team" || r.visibility === "shared").length,
    last_active_at: Math.max(...list.map((r) => r.updated_at)),
  }));
  return {
    org_id: orgId,
    project_id: projectId,
    tracker_available: true,
    active_runs: runs.filter((r) => r.status === "running"),
    recent_runs: runs,
    experiments: cloneMock(mockExperiments),
    recent_notes: cloneMock(mockNotes).slice(0, limit),
    researchers,
  };
}

export const createMockNote = (
  input: T.CollaborationNoteInput,
  orgId = "demo",
  projectId = "rl",
): T.CollaborationNote =>
  pushClone(mockNotes, {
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
  });
export const deleteMockNote = (noteId: string): boolean => removeBy(mockNotes, (i) => i.id === noteId);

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
  return pushClone(mockWebhooks, {
    id: `whk-${randHex(6)}`,
    org_id: orgId,
    project_id: projectId,
    url: input.url,
    entity_types: [...(input.entity_types ?? [])],
    actions: [...(input.actions ?? [])],
    enabled: true,
    created_at: now,
    updated_at: now,
  });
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

let mockStorageState: T.StorageStatus = {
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
};

export const demoStorageStatus = (): T.StorageStatus => cloneMock(mockStorageState);

export function updateMockStorageConfig(input: T.StorageConfigUpdateInput): T.StorageStatus {
  const next = cloneMock(mockStorageState);
  if (input.clear_project || input.project === null) {
    next.project = null;
  } else if (input.project !== undefined) {
    next.project = input.project.trim().toLowerCase();
  }
  if (input.auto_create !== undefined) {
    next.auto_create = Boolean(input.auto_create);
  }
  if (input.clear_monitoring || input.monitoring === null) {
    next.monitoring = null;
  } else if (input.monitoring !== undefined) {
    const bucket = (input.monitoring.bucket ?? next.monitoring?.bucket ?? "").trim().toLowerCase();
    const location = (input.monitoring.location ?? next.monitoring?.location ?? "us-central1").trim().toLowerCase();
    const rawPrefix = (input.monitoring.prefix ?? next.monitoring?.prefix ?? "tracking").trim();
    const prefix = rawPrefix.replace(/^\/+/, "").replace(/\/+$/, "");
    next.monitoring = {
      bucket,
      location,
      prefix,
      uri: prefix ? `gs://${bucket}/${prefix}` : `gs://${bucket}`,
    };
  }
  const regional = input.replace_regional ? {} : { ...next.regional };
  for (const r of input.remove_regions ?? []) {
    delete regional[r.trim().toLowerCase()];
  }
  for (const [rawRegion, rawBucket] of Object.entries(input.regional ?? {})) {
    const region = rawRegion.trim().toLowerCase();
    const bucket = rawBucket.trim().toLowerCase();
    regional[region] = { bucket, location: region, uri: `gs://${bucket}` };
  }
  next.regional = regional;
  next.configured = true;
  next.context = {
    ...next.context,
    project: next.project ?? "demo-project",
    source: next.project ? "storage-config" : "demo",
  };
  mockStorageState = next;
  return cloneMock(next);
}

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

export const demoEasyDeLCatalog = async (): Promise<T.EasyDeLCatalogResponse> =>
  cloneMock((await import("../components/easydel/yamlSync")).BUILTIN_EASYDEL_CATALOG);

export async function demoEasyDeLTrainerSchema(trainerId: string): Promise<T.EasyDeLTrainerSchemaResponse> {
  const { BUILTIN_EASYDEL_CATALOG } = await import("../components/easydel/yamlSync");
  const s = BUILTIN_EASYDEL_CATALOG.trainers.find((i) => i.id === trainerId);
  return {
    id: trainerId,
    trainer: trainerId,
    class: s?.class ?? `${trainerId.toUpperCase()}Config`,
    module: s?.module ?? "easydel.trainers",
    family: s?.family ?? "custom",
    summary: s?.summary ?? "EasyDeL Trainer",
    mro: [s?.class ?? "TrainingArguments", "TrainingArguments"],
    aliases: [],
    elarge_trainer_type: s?.elarge_trainer_type ?? trainerId,
    essential: fromTbl(
      "field|why",
      "learning_rate|Optimizer step size.\ntotal_batch_size|Global batch size across devices.\nsave_directory|Durable checkpoint directory.",
    ),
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
