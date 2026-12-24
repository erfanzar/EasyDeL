// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { afterEach, describe, expect, it, vi } from "vitest";

import { EyvanApiClient } from "./client";

const SCOPE = { orgId: "acme", projectId: "research" };

const spec = {
  name: "train",
  execution: { kind: "command", command: "python train.py" } as Record<string, string>,
  gang: {
    replicas: 1,
    per_replica: { cpu: 8, memory_gib: 64, gpu: 0, tpu: 8, custom: {} },
    required_topology: {},
  },
  metadata: { team: "research", eyvan_pool: "pool-a", eyvan_pool_template: "abc" } as Record<string, string>,
  required_labels: { eyvan_pool: "pool-a", eyvan_pool_alternates: "pool-b,pool-c" } as Record<string, string>,
  accelerator_type: "v6e-8",
  priority_band: "batch",
  worker_count: 2,
  estimated_duration_seconds: 7200,
  checkpointable: false,
  environment: { JAX_PLATFORMS: "tpu,cpu" },
  secret_mounts: { HF_TOKEN: "hf" },
  dependencies: ["optax"],
  max_retries: 4,
  max_failure_retries: 1,
  max_preemption_retries: 7,
  intra_band_priority: 3,
  can_submit_children: true,
  reclaim_policy: "stop",
};
const workload = (specChanges: Partial<typeof spec> = {}, changes: Record<string, unknown> = {}) => ({
  id: "wl-1",
  org_id: SCOPE.orgId,
  project_id: SCOPE.projectId,
  state: "pending",
  attempt: 1,
  created_by: "alice",
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:01:00Z",
  spec: { ...spec, ...specChanges },
  ...changes,
});

function clientFor(raw: unknown) {
  const fetchMock = vi.fn(
    async (_url: string, _init?: RequestInit) =>
      new Response(JSON.stringify(raw), { status: 200, headers: { "content-type": "application/json" } }),
  );
  vi.stubGlobal("fetch", fetchMock);
  return { client: new EyvanApiClient("/api/v1", false, SCOPE), fetchMock };
}
const read = async (raw: unknown) => (await clientFor(raw).client.workloadAction("wl-1", "retry", SCOPE)).resubmit;

afterEach(() => vi.unstubAllGlobals());

describe("what a workload can be resubmitted from", () => {
  it("carries every stored setting back to the plane, without the labels the plane added", async () => {
    const source = await read(workload());
    expect(source?.poolIds).toEqual(["pool-a", "pool-b", "pool-c"]);
    expect(source?.form.labels).toEqual({ team: "research" });

    const { client, fetchMock } = clientFor(workload());
    await client.submitWorkload({ ...source!.hidden, ...source!.form, fleet: "research", shape: "v6e-8" }, SCOPE);
    const body = JSON.parse(String(fetchMock.mock.calls[0][1]?.body));
    expect(body).toMatchObject({
      command: "python train.py",
      pods: 2,
      priority_band: "batch",
      estimated_duration_seconds: 7200,
      environment: { JAX_PLATFORMS: "tpu,cpu" },
      metadata: { team: "research" },
      secret_mounts: { HF_TOKEN: "hf" },
      dependencies: ["optax"],
      max_retries: 4,
      max_failure_retries: 1,
      max_preemption_retries: 7,
      intra_band_priority: 3,
      can_submit_children: true,
      reclaim_policy: "stop",
    });
  });

  it.each([
    ["an SDK function", workload({ execution: { kind: "callable", artifact_uri: "gs://b/f.pkl" } })],
    ["a workflow launch", workload({ metadata: { "eyvan.workflow_id": "wf-1" } })],
    ["an evaluation", workload({ metadata: { "eyvan.eval_kickoff": "true" } })],
    ["a job outside any fleet pool", workload({ required_labels: {} })],
    ["a child job", workload({}, { parent_workload_id: "wl-0" })],
    ["a job with dependencies", workload({}, { depends_on: ["wl-0"] })],
  ])("does not offer %s", async (_what, raw) => {
    expect(await read(raw)).toBeUndefined();
  });
});
