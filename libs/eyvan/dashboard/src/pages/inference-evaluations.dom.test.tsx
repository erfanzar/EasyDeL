// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { EyvanApiClient } from "../api/client";
import * as Oidc from "../auth/oidc";
import {
  BUILTIN_EASYDEL_CATALOG,
  createDefaultHardware,
  createDefaultRuntime,
  createDefaultTracking,
} from "../components/easydel";
import type {
  AvailableShape,
  EvalKickoffRequest,
  EvalKickoffResponse,
  EvaluationPreflight,
  EvaluationRunSummary,
  WorkflowDetailResponse,
  WorkflowRecord,
  WorkloadSummary,
} from "../types";
import { EvaluationsPage } from "./EvaluationsPage";
import { InferencePage } from "./InferencePage";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const SERVE_WORKFLOW: WorkflowRecord = {
  id: "wf_serve_qwen3",
  org_id: "acme",
  project_id: "research",
  owner: "alice",
  name: "qwen3-32b-esurge",
  description: "Standalone Qwen3-32B eSurge server with 128K context",
  kind: "easydel_elarge",
  mode: "serve",
  trainer_type: null,
  actions: ["validate", "serve"],
  model_name: "Qwen/Qwen3-32B",
  tags: ["esurge", "qwen3"],
  visibility: "team",
  shared_with: [],
  latest_version: 2,
  launch_count: 4,
  fork_count: 0,
  archived: false,
  created_at: "2026-11-30T10:00:00Z",
  updated_at: "2026-11-30T12:00:00Z",
  latest_workload_state: "running",
  can_manage: true,
};

const SERVE_DETAIL: WorkflowDetailResponse = {
  workflow: SERVE_WORKFLOW,
  latest_revision: {
    workflow_id: SERVE_WORKFLOW.id,
    version: 2,
    author: "alice",
    change_note: "Enable qwen3_coder tool parser",
    elarge_config: {
      model: { name_or_path: "Qwen/Qwen3-32B" },
      sharding: { axis_dims: [1, 1, 1, 1, 8, 1], axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"] },
      esurge: {
        runtime: { max_model_len: 131_072, max_num_seqs: 32 },
        parsing: { tool_parser: "qwen3_coder", reasoning_parser: "qwen3" },
      },
      actions: [{ serve: { host: "0.0.0.0", port: 11556 } }],
    },
    elarge_yaml_raw: "model:\n  name_or_path: Qwen/Qwen3-32B\n",
    runtime: createDefaultRuntime(),
    hardware: { ...createDefaultHardware(), fleet: "main", shape: "v5p-16", pods: 1 },
    tracking: createDefaultTracking(),
    environment: {},
    secret_mounts: {},
    labels: {},
    content_sha256: "abc123",
    created_at: "2026-11-30T12:00:00Z",
  },
  can_manage: true,
  fork_parent: null,
  forks: [],
  recent_launches: [],
};

const SHAPES: AvailableShape[] = [
  {
    pool: "pool_main_v5p16",
    fleet: "main",
    shape: "v5p-16",
    region: "us-central1",
    zone: "us-central1-a",
    capacityClass: "on_demand",
  },
];

const ACTIVE_SERVING_WORKLOAD: WorkloadSummary = {
  id: "wl_serve_live_1",
  name: "qwen3-32b-esurge-v2",
  org: "acme",
  project: "research",
  user: "alice",
  status: "running",
  priority: "interactive",
  resources: { cpu: 112, memoryGb: 192, accelerator: "v5p-16", acceleratorKind: "tpu", replicas: 1, slices: 1 },
  submittedAt: "2026-12-01T09:00:00Z",
  serviceEndpoint: "http://10.0.0.15:11556/v1",
  labels: {
    "eyvan.workflow_id": SERVE_WORKFLOW.id,
    "eyvan.workflow_mode": "serve",
  },
};

const LIVE_EVAL_RUN: EvaluationRunSummary = {
  workload_id: "wl_eval_live_1",
  name: "qwen3-frontier-262k",
  state: "running",
  submitted_by: "alice",
  fleet: "main",
  shape: "v5p-16",
  pods: 1,
  created_at: "2026-12-01T10:00:00Z",
  spend_usd: 14.5,
  duration_seconds: 912,
  inference_workflow_id: SERVE_WORKFLOW.id,
  inference_workflow_name: SERVE_WORKFLOW.name,
  workflow_id: null,
  benchmarks: ["aime25", "deep_swe_1_1"],
  tracker_run_id: "run_eval_1",
  tracker_run_status: "running",
  live_metrics: {
    aime25: {
      completed: 24,
      total: 30,
      score: 0.833,
      avg_at_k: 0.833,
      maj_at_k: 0.867,
      pass_at_k: 0.933,
      pass_given_stop: 0.85,
      trunc_pct: 2.5,
      tok_per_s: 1420.5,
      elapsed_s: 185,
    },
    deep_swe_1_1: {
      completed: 40,
      total: 113,
      score: 0.525,
      pass_rate: 0.525,
      elapsed_s: 612,
    },
  },
  raw_metrics: {
    "eval/aime25/completed": 24,
    "eval/aime25/total": 30,
    "eval/aime25/avg_at_k": 0.833,
  },
};

describe("Inference operator authentication", () => {
  afterEach(() => {
    Oidc.setTeamState(false, false);
    vi.restoreAllMocks();
  });

  const operatorHeaders = {
    Authorization: "Bearer operator",
    "X-Eyvan-User": "dev",
    "X-Eyvan-Local-Credential": "test-local",
  };

  function setup() {
    const request = vi.fn<(url: string, init: RequestInit) => Promise<Response>>(async () => Response.json({}));
    vi.stubGlobal("fetch", request);
    const auth = vi.spyOn(Oidc, "apiAuthHeaders").mockReturnValue(operatorHeaders);
    const client = new EyvanApiClient("/api/v1", false, { orgId: "acme", projectId: "research" });
    return { client, request, auth };
  }

  it.each([true, false])(
    "uses only the appropriate credentials for all deployment mutations (team=%s)",
    async (team) => {
      const { client, request, auth } = setup();
      Oidc.setTeamState(team, team);
      await client.revealInferenceApiKey("dep");
      await client.rotateInferenceApiKey("dep");
      await client.updateInferenceDeployment("dep", { name: "renamed" });
      await client.scaleInferenceDeployment("dep", { desired_replicas: 2 });
      await client.pauseInferenceDeployment("dep");
      await client.resumeInferenceDeployment("dep");
      await client.drainInferenceReplica("dep", "replica");
      await client.deleteInferenceDeployment("dep");
      await client.createInferenceDeployment({
        slug: "new",
        name: "New",
        engine_spec: { engine: "esurge" },
        capacity_policy: { shape: "v6e-8" },
      });
      expect(request).toHaveBeenCalledTimes(9);
      expect(auth).toHaveBeenCalledTimes(team ? 0 : 9);
      for (const [url, init] of request.mock.calls) {
        const headers = new Headers(init.headers);
        if (url === "/api/v1/inference/deployments") {
          expect(headers.get("Idempotency-Key")).toBeTruthy();
          headers.delete("Idempotency-Key");
        }
        if (team) {
          expect(init).toMatchObject({ credentials: "same-origin", mode: "same-origin", redirect: "error" });
          expect(Object.fromEntries(headers)).toEqual({
            accept: "application/json",
            "content-type": "application/json",
          });
        } else {
          for (const [name, value] of Object.entries(operatorHeaders)) expect(headers.get(name)).toBe(value);
        }
      }
    },
  );

  it.each([false, true])("uses only same-origin OIDC cookies for both approvals (team plane=%s)", async (team) => {
    const { client, request, auth } = setup();
    Oidc.setTeamState(team, false);
    const configured = vi.spyOn(Oidc, "isOidcConfigured").mockReturnValue(true);
    const scope = { orgId: "lab", projectId: "training" };
    const spec = {
      expected_subject: "alice",
      slug: "serve",
      name: "Serve",
      max_hourly_cost: 20,
      engine_spec: { workflow_id: "wf", workflow_version: 2 },
      capacity_policy: { fleet: "east", shape: "v6e-8", pods: 1 },
      autoscale_policy: { min_replicas: 1, target_replicas: 1, max_replicas: 2 },
    };
    const change = {
      expected_subject: "alice",
      action: "pause" as const,
      deployment_id: "dep",
      revision: 2,
      updated_at: "2026-01-01T00:00:00Z",
    };
    await client.approveInferenceDeployment(spec, scope);
    await client.approveInferenceLifecycle(change, scope);
    expect(request.mock.calls.map(([url]) => url)).toEqual([
      "/api/v1/inference/deployment-approvals",
      "/api/v1/inference/lifecycle-approvals",
    ]);
    for (const [url, init] of request.mock.calls) {
      expect(init).toMatchObject({
        method: "POST",
        credentials: "same-origin",
        mode: "same-origin",
        redirect: "error",
      });
      expect(Object.fromEntries(new Headers(init.headers))).toEqual({
        accept: "application/json",
        "content-type": "application/json",
      });
      expect(JSON.parse(String(init.body))).toEqual({
        org_id: "lab",
        project_id: "training",
        ...(url.endsWith("/deployment-approvals") ? spec : change),
      });
    }
    const remote = new EyvanApiClient("https://elsewhere.invalid/api/v1", false);
    await expect(remote.approveInferenceDeployment(spec, scope)).rejects.toMatchObject({ status: 403 });
    await expect(remote.approveInferenceLifecycle(change, scope)).rejects.toMatchObject({ status: 403 });
    configured.mockReturnValue(false);
    await expect(client.approveInferenceDeployment(spec, scope)).rejects.toMatchObject({ status: 403 });
    await expect(client.approveInferenceLifecycle(change, scope)).rejects.toMatchObject({ status: 403 });
    expect(request).toHaveBeenCalledTimes(2);
    expect(auth).not.toHaveBeenCalled();
  });

  it("never falls back to local credentials on team session loss or a cross-origin API", async () => {
    const { client, request, auth } = setup();
    Oidc.setTeamState(true, true);
    const remote = new EyvanApiClient("https://elsewhere.invalid/api/v1", false);
    await expect(remote.revealInferenceApiKey("dep")).rejects.toMatchObject({ status: 403 });
    Oidc.setTeamState(true, false);
    await expect(client.rotateInferenceApiKey("dep")).rejects.toMatchObject({ status: 403 });
    await expect(client.pauseInferenceDeployment("dep")).rejects.toMatchObject({ status: 403 });
    expect(request).not.toHaveBeenCalled();
    expect(auth).not.toHaveBeenCalled();
  });
});

describe("InferencePage", () => {
  const receipt = { approval_id: "approval_exact", expires_at: "2099-01-02T00:00:00Z", max_pods: 6 };

  afterEach(() => {
    Oidc.setTeamState(false, false);
    vi.restoreAllMocks();
  });

  function approvalPage(baseUrl = "/api/v1") {
    Oidc.setTeamState(true, true);
    const client = new EyvanApiClient(baseUrl, false, { orgId: "wrong", projectId: "wrong" });
    const scope = { orgId: "acme", projectId: "research" };
    const props = {
      workloads: [],
      loadWorkflows: vi.fn().mockResolvedValue({ items: [SERVE_WORKFLOW], total: 1 }),
      loadWorkflowDetail: vi.fn().mockResolvedValue(SERVE_DETAIL),
      onLaunchWorkflow: vi.fn(),
      loadShapes: vi.fn(),
      onCreateServeWorkflow: vi.fn(),
      onEditWorkflow: vi.fn(),
      onOpenWorkflow: vi.fn(),
      onOpenWorkload: vi.fn(),
      onAttachEvals: vi.fn(),
      onCreateInferenceDeployment: vi.fn(),
    };
    const page = (projectId = scope.projectId, subject = "alice", canSubmit = true) => (
      <InferencePage
        {...props}
        canSubmit={canSubmit}
        approvalAccess={{
          ...scope,
          projectId,
          subject,
          approve: (spec, signal) => client.approveInferenceDeployment(spec, { ...scope, projectId }, signal),
        }}
      />
    );
    return { ...render(page()), page, props };
  }

  const change = (label: string, value: string) =>
    fireEvent.change(screen.getByLabelText(label), { target: { value } });
  async function openApproval() {
    fireEvent.click(await screen.findByRole("button", { name: "Review MCP approval" }));
    change("Deployment name", "  Qwen spot  ");
    change("Slug", "  qwen-spot  ");
    change("Fleet", "  main  ");
    change("Shape", " v6e-8 ");
    change("Pods per replica", "2");
    change("Max replicas", "3");
    change("Max hourly cost", "25.50");
    const dialog = within(screen.getByRole("dialog"));
    return {
      dialog,
      review: dialog.getByRole("checkbox", { name: /I reviewed/ }),
      submit: dialog.getByRole("button", { name: "Record approval" }),
    };
  }

  it("only approves the reviewed, pinned spot spec in the selected scope and clears it on edit", async () => {
    vi.spyOn(Oidc, "apiAuthHeaders").mockReturnValue({
      Authorization: "Bearer never-send",
      "X-Eyvan-User": "dev",
      "X-Eyvan-Local-Credential": "never-send",
    });
    const request = vi
      .fn<(url: string, init: RequestInit) => Promise<Response>>()
      .mockResolvedValue(Response.json({ ...receipt, api_key: "never-display" }));
    vi.stubGlobal("fetch", request);
    const { props } = approvalPage();
    const { dialog, review, submit } = await openApproval();
    const spec = {
      name: "Qwen spot",
      slug: "qwen-spot",
      max_hourly_cost: 25.5,
      engine_spec: { workflow_id: SERVE_WORKFLOW.id, workflow_version: 2 },
      capacity_policy: { fleet: "main", shape: "v6e-8", pods: 2 },
      autoscale_policy: { min_replicas: 1, target_replicas: 1, max_replicas: 3 },
    };
    expect(JSON.parse(dialog.getByLabelText("MCP deployment spec").textContent ?? "")).toEqual(spec);
    expect(review.closest("label")?.textContent).toMatch(/acme\/research.*v2.*spot.*main.*v6e-8.*2 pods.*3 replicas/i);
    expect(review.closest("label")?.textContent).toContain("25.5");
    expect(screen.getByRole("dialog").textContent).toMatch(/priced, strict spot pools/i);
    expect(screen.getByRole("dialog").textContent).toMatch(/not a total spend limit/i);
    expect(dialog.queryByLabelText(/override|api key|environment|secret/i)).toBeNull();
    fireEvent.click(submit);
    expect(request).not.toHaveBeenCalled();
    expect(dialog.queryByRole("spinbutton", { name: /workflow version/i })).toBeNull();
    expect(dialog.getByText(/pinned to latest workflow version 2/i)).toBeTruthy();
    for (const invalid of ["", "0", "-2", "1e999"]) {
      change("Max hourly cost", invalid);
      expect(review.matches(":disabled")).toBe(true);
      expect(dialog.queryByLabelText("MCP deployment spec")).toBeNull();
    }
    change("Max hourly cost", "25.5");
    fireEvent.click(review);
    change("Pods per replica", "1.5");
    expect(review.matches(":disabled")).toBe(true);
    change("Pods per replica", "2");
    expect(review.matches(":checked")).toBe(false);
    fireEvent.click(review);
    expect(request).not.toHaveBeenCalled();
    fireEvent.click(submit);
    await dialog.findByText(receipt.approval_id);
    expect(request).toHaveBeenCalledTimes(1);
    const [url, init] = request.mock.calls[0];
    expect(url).toBe("/api/v1/inference/deployment-approvals");
    expect(init.method).toBe("POST");
    expect(init).toMatchObject({ credentials: "same-origin", mode: "same-origin", redirect: "error" });
    expect(Object.fromEntries(new Headers(init.headers))).toEqual({
      accept: "application/json",
      "content-type": "application/json",
    });
    expect(JSON.parse(String(init.body))).toEqual({
      org_id: "acme",
      project_id: "research",
      expected_subject: "alice",
      ...spec,
    });
    expect(JSON.parse(dialog.getByLabelText("MCP deployment spec").textContent ?? "")).toEqual(spec);
    expect(document.body.textContent).toContain(receipt.expires_at);
    expect(document.body.textContent).toContain("create_deployment");
    expect(document.body.textContent).not.toContain("never-display");
    expect(props.onLaunchWorkflow).not.toHaveBeenCalled();
    expect(props.onCreateInferenceDeployment).not.toHaveBeenCalled();
    change("Max hourly cost", "26");
    expect(dialog.queryByText(receipt.approval_id)).toBeNull();
    expect(review.matches(":checked")).toBe(false);
  });

  it("drops the receipt on a new latest revision and requires reviewing that exact revision", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => Response.json(receipt)),
    );
    const { props, page, rerender } = approvalPage();
    const { review, submit } = await openApproval();
    fireEvent.click(review);
    fireEvent.click(submit);
    await screen.findByText(receipt.approval_id);
    props.loadWorkflows = vi.fn().mockResolvedValue({ items: [{ ...SERVE_WORKFLOW, latest_version: 3 }], total: 1 });
    rerender(page());
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    const next = await openApproval();
    expect(next.dialog.queryByText(receipt.approval_id)).toBeNull();
    expect(next.review.matches(":checked")).toBe(false);
    expect(JSON.parse(next.dialog.getByLabelText("MCP deployment spec").textContent ?? "").engine_spec).toEqual({
      workflow_id: SERVE_WORKFLOW.id,
      workflow_version: 3,
    });
  });

  it.each(["expired session", "cross-origin API"])("blocks approval before fetch for %s", async (reason) => {
    const request = vi.fn();
    vi.stubGlobal("fetch", request);
    approvalPage(reason === "cross-origin API" ? "https://elsewhere.invalid/api/v1" : "/api/v1");
    const { review, submit } = await openApproval();
    if (reason === "expired session") Oidc.setTeamState(true, false);
    fireEvent.click(review);
    fireEvent.click(submit);
    await screen.findByRole("alert");
    expect(request).not.toHaveBeenCalled();
  });

  it("discards approvals on identity or scope changes and hides the action without submit access", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(async () => Response.json(receipt)),
    );
    const { page, rerender } = approvalPage();
    for (const next of [page("research", "bob"), page("other")]) {
      const { review, submit } = await openApproval();
      fireEvent.click(review);
      fireEvent.click(submit);
      await screen.findByText(receipt.approval_id);
      rerender(next);
      expect(screen.queryByRole("dialog")).toBeNull();
      expect(screen.queryByText(receipt.approval_id)).toBeNull();
    }
    expect(screen.queryByRole("button", { name: "Review MCP approval" })).toBeNull();
    rerender(page("research", "alice", false));
    expect(screen.queryByRole("button", { name: "Review MCP approval" })).toBeNull();
  });

  it.each(["project", "reviewer"])("aborts an in-flight approval when switching %s", async (kind) => {
    const request = vi.fn<(url: string, init: RequestInit) => Promise<Response>>(
      (_, { signal }) => new Promise((_, reject) => signal?.addEventListener("abort", () => reject(new Error()))),
    );
    vi.stubGlobal("fetch", request);
    const { page, rerender } = approvalPage();
    const { review, submit } = await openApproval();
    fireEvent.click(review);
    fireEvent.click(submit);
    expect(request.mock.calls[0][1].signal?.aborted).toBe(false);
    rerender(kind === "project" ? page("other") : page("research", "bob"));
    expect(request.mock.calls[0][1].signal?.aborted).toBe(true);
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("never offers an already expired approval for use", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(Response.json({ ...receipt, expires_at: "2000-01-01T00:00:00Z" })),
    );
    approvalPage();
    const { review, submit } = await openApproval();
    fireEvent.click(review);
    fireEvent.click(submit);
    await screen.findByRole("alert");
    expect(screen.queryByText(receipt.approval_id)).toBeNull();
  });

  it("does not leak server diagnostics or automatically retry rejected approvals", async () => {
    const request = vi.fn().mockResolvedValue(Response.json({ detail: "secret://private/error" }, { status: 403 }));
    vi.stubGlobal("fetch", request);
    approvalPage();
    const { review, submit } = await openApproval();
    fireEvent.click(review);
    fireEvent.click(submit);
    await screen.findByRole("alert");
    expect(document.body.textContent).not.toContain("secret://private/error");
    expect(request).toHaveBeenCalledTimes(1);
    expect(review.matches(":checked")).toBe(false);
  });

  it("renders saved serve workflows, serving specs, live endpoints, and wires Evaluate", async () => {
    const onAttachEvals = vi.fn();
    const onCreateServeWorkflow = vi.fn();

    render(
      <InferencePage
        workloads={[ACTIVE_SERVING_WORKLOAD]}
        loadWorkflows={vi.fn().mockResolvedValue({ items: [SERVE_WORKFLOW], total: 1 })}
        loadWorkflowDetail={vi.fn().mockResolvedValue(SERVE_DETAIL)}
        onLaunchWorkflow={vi.fn()}
        loadShapes={vi.fn().mockResolvedValue(SHAPES)}
        onCreateServeWorkflow={onCreateServeWorkflow}
        onEditWorkflow={vi.fn()}
        onOpenWorkflow={vi.fn()}
        onOpenWorkload={vi.fn()}
        onAttachEvals={onAttachEvals}
        canSubmit
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId(`inference-card-${SERVE_WORKFLOW.id}`)).toBeTruthy();
    });

    // Shows serving config details from revision
    const card = screen.getByTestId(`inference-card-${SERVE_WORKFLOW.id}`);
    expect(card.textContent).toContain("Qwen/Qwen3-32B");
    expect([...card.children].map((td) => td.getAttribute("data-label"))).toEqual([
      "Workflow",
      "Model",
      "Context",
      "Hardware",
      "Last launch",
      null,
    ]);
    expect(card.querySelector('[data-label="Context"]')?.textContent).toBe("128K");
    expect(card.querySelector('[data-label="Hardware"]')?.textContent).toBe("main/v5p-16Tensor parallel 8");
    expect(within(card).getByRole("button", { name: "Run one server" })).toBeTruthy();

    // Shows active serving workload with live endpoint URL
    const liveCard = screen.getByTestId(`serving-workload-${ACTIVE_SERVING_WORKLOAD.id}`);
    expect(liveCard.textContent).toContain("http://10.0.0.15:11556/v1");

    // Clicking Evaluate on live serving workload passes endpointUrl + servedModel
    const attachButtons = screen.getAllByRole("button", { name: /^Evaluate$/i });
    fireEvent.click(attachButtons[0]);
    expect(onAttachEvals).toHaveBeenCalledWith({
      endpointUrl: "http://10.0.0.15:11556/v1",
      servedModel: "Qwen/Qwen3-32B",
    });

    // Evaluate in a saved serve workflow's menu passes inferenceWorkflowId
    fireEvent.click(within(card).getByRole("button", { name: `More actions for ${SERVE_WORKFLOW.name}` }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Evaluate" }));
    expect(onAttachEvals).toHaveBeenCalledWith({ inferenceWorkflowId: SERVE_WORKFLOW.id });

    // New serve workflow opens studio on serve mode
    fireEvent.click(screen.getByRole("button", { name: /New serve workflow/i }));
    expect(onCreateServeWorkflow).toHaveBeenCalledTimes(1);

    // The parsers left the row, but still find it.
    fireEvent.change(screen.getByLabelText("Search inference workflows"), { target: { value: "qwen3_coder" } });
    expect(screen.getByTestId(`inference-card-${SERVE_WORKFLOW.id}`)).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Search inference workflows"), { target: { value: "nonexistent-model" } });
    expect(screen.queryByTestId(`inference-card-${SERVE_WORKFLOW.id}`)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Clear search" }));
    expect(screen.getByTestId(`inference-card-${SERVE_WORKFLOW.id}`)).toBeTruthy();
  });

  it("promotes a zone-pinned two-pod workflow without changing the hardware per replica", async () => {
    const rev = SERVE_DETAIL.latest_revision;
    const hardware = { ...rev.hardware, pods: 2, zone: "us-central1-a" };
    const create = vi.fn().mockResolvedValue({ deployment: { slug: SERVE_WORKFLOW.name } });
    render(
      <InferencePage
        workloads={[]}
        loadWorkflows={vi.fn().mockResolvedValue({ items: [SERVE_WORKFLOW], total: 1 })}
        loadWorkflowDetail={vi.fn().mockResolvedValue({ ...SERVE_DETAIL, latest_revision: { ...rev, hardware } })}
        onLaunchWorkflow={vi.fn()}
        loadShapes={vi.fn().mockResolvedValue([{ ...SHAPES[0], capacityClass: "spot" }])}
        onCreateServeWorkflow={vi.fn()}
        onEditWorkflow={vi.fn()}
        onOpenWorkflow={vi.fn()}
        onOpenWorkload={vi.fn()}
        onAttachEvals={vi.fn()}
        onCreateInferenceDeployment={create}
        canSubmit
      />,
    );

    const card = await screen.findByTestId(`inference-card-${SERVE_WORKFLOW.id}`);
    expect(card.textContent).toContain("main/v5p-16 × 2");
    fireEvent.click(within(card).getByRole("button", { name: "Deploy with autoscaling" }));
    const drawer = within(await screen.findByRole("dialog", { name: "Deploy a model" }));
    fireEvent.click(drawer.getByRole("button", { name: "Deploy model" }));
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    expect(create.mock.calls[0][0]).toMatchObject({
      engine_spec: { workflow_id: SERVE_WORKFLOW.id, workflow_version: rev.version },
      capacity_policy: { fleet: "main", shape: "v5p-16", pods: 2, zones: ["us-central1-a"] },
    });
  });

  it("shows one first-run region when no deployments, serving workloads or serve workflows exist", async () => {
    const onCreateServeWorkflow = vi.fn();

    render(
      <InferencePage
        workloads={[]}
        loadWorkflows={vi.fn().mockResolvedValue({ items: [], total: 0 })}
        loadWorkflowDetail={vi.fn()}
        onLaunchWorkflow={vi.fn()}
        loadShapes={vi.fn().mockResolvedValue(SHAPES)}
        onCreateServeWorkflow={onCreateServeWorkflow}
        onEditWorkflow={vi.fn()}
        onOpenWorkflow={vi.fn()}
        onOpenWorkload={vi.fn()}
        onAttachEvals={vi.fn()}
        loadInferenceDeployments={vi.fn().mockResolvedValue([])}
        onCreateInferenceDeployment={vi.fn()}
        canSubmit
      />,
    );

    const region = await screen.findByTestId("inference-empty");
    expect(region.textContent).toContain("No models served yet");
    expect(screen.getAllByRole("button", { name: "Deploy model" })).toHaveLength(1);
    expect(screen.queryByRole("button", { name: /New serve workflow/i })).toBeNull();

    // No stat line, no unified router URL, no other panels
    expect(screen.queryByText("Active")).toBeNull();
    expect(screen.queryByText("Managed deployments")).toBeNull();
    expect(screen.queryByRole("region", { name: "Unified router" })).toBeNull();
    expect(screen.queryByText(/\/inference\/v1/)).toBeNull();
    expect(screen.queryByTestId("managed-inference-section")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Or save a serve workflow to launch a single eSurge server" }));
    expect(onCreateServeWorkflow).toHaveBeenCalledTimes(1);
  });
});

describe("EvaluationsPage", () => {
  const scope = { orgId: "acme", projectId: "research" };
  function report(body: EvalKickoffRequest): EvaluationPreflight {
    return {
      org_id: scope.orgId,
      project_id: scope.projectId,
      review_id: "a".repeat(32),
      submitted: false,
      target: body.live_endpoint ? "live_endpoint" : "workflow",
      inference_workflow_id: body.inference_workflow_id ?? null,
      inference_version: body.inference_version ?? null,
      benchmarks: body.benchmarks,
      hardware: {
        fleet: body.fleet ?? "main",
        shape: body.shape ?? "v5p-16",
        pods: body.pods ?? 1,
        zone: body.zone ?? null,
      },
      eligibility: { approval_required: false, placeable_now: true, requires_preemption: false },
      locality: { named_asset_count: 2, preferred_cell_count: 1, cross_region_transfer_policy: "ban" },
      estimated_duration_seconds: 3600,
      estimated_cost: 16,
      estimated_cost_with_retries: 208,
      max_retries: 12,
      budget_blocked: false,
    };
  }

  function evaluationProps() {
    const client = new EyvanApiClient("/api/v1", false, { orgId: "wrong", projectId: "wrong" });
    return {
      initialInferenceWorkflowId: SERVE_WORKFLOW.id,
      loadCatalog: vi.fn().mockResolvedValue(BUILTIN_EASYDEL_CATALOG),
      loadWorkflows: vi.fn().mockResolvedValue({ items: [SERVE_WORKFLOW], total: 1 }),
      loadWorkflowDetail: vi.fn().mockResolvedValue(SERVE_DETAIL),
      loadEvaluations: vi.fn().mockResolvedValue({ items: [LIVE_EVAL_RUN], total: 1 }),
      loadEvaluation: (id: string, signal: AbortSignal) => client.getEvaluation(id, scope, signal),
      loadShapes: vi.fn().mockResolvedValue(SHAPES),
      onPreviewEvaluation: vi.fn(async (body: EvalKickoffRequest, _signal: AbortSignal) => report(body)),
      onKickoffEvaluation: (body: EvalKickoffRequest, key: string, signal: AbortSignal) =>
        client.kickoffEvaluation(body, key, scope, signal),
      onOpenWorkflow: vi.fn(),
      onOpenWorkload: vi.fn(),
      onOpenRun: vi.fn(),
      canSubmit: true,
    };
  }

  it("preflights the scoped payload before kickoff and shows server placement, locality and retry costs", async () => {
    const client = new EyvanApiClient("/api/v1", false, { orgId: "wrong", projectId: "wrong" });
    const request = vi.fn(async (url: string, init: RequestInit) => {
      if (url.endsWith("/preview")) {
        const review_id = new Headers(init.headers).get("X-Eyvan-Review-Id");
        return Response.json({ ...report(JSON.parse(String(init.body))), review_id });
      }
      return Response.json({ workload: { id: "wl_reviewed" } });
    });
    vi.stubGlobal("fetch", request);
    render(
      <EvaluationsPage
        {...evaluationProps()}
        onPreviewEvaluation={(body, sig) => client.previewEvaluation(body, scope, sig)}
      />,
    );
    await screen.findByTestId(`eval-source-workflow-${SERVE_WORKFLOW.id}`);
    fireEvent.click(screen.getByRole("button", { name: "Review evaluation" }));
    const launch = await screen.findByRole("button", { name: /Start evaluation \(/ });
    expect(request).toHaveBeenCalledTimes(1);
    const [url, init] = request.mock.calls[0];
    expect(url).toBe("/api/v1/workflows/eval-kickoff/preview");
    expect(init).toMatchObject({ method: "POST", cache: "no-store" });
    expect(new Headers(init.headers).has("Idempotency-Key")).toBe(false);
    expect(new Headers(init.headers).get("X-Eyvan-Review-Id")).toMatch(/^[a-f0-9]{32}$/);
    expect(JSON.parse(String(init.body))).toMatchObject({
      org_id: "acme",
      project_id: "research",
      inference_version: 2,
    });
    const review = screen.getByRole("region", { name: "Evaluation review" }).textContent;
    for (const text of [
      "Can start now: Yes",
      "2 named assets",
      "1 preferred cell",
      "Cross-region transfers: Ban",
      "$16.00",
      "12 retries",
      "$208.00",
    ])
      expect(review).toContain(text);
    fireEvent.click(launch);
    await screen.findByText("wl_reviewed");
    expect(request.mock.calls[1][1].body).toBe(init.body);
  });

  it("never treats missing prices or unknown scheduling as zero, free or placeable", async () => {
    const props = evaluationProps();
    props.onPreviewEvaluation.mockImplementation(async (body) => ({
      ...report(body),
      eligibility: { placeable_now: null, approval_required: false },
      estimated_cost: null,
      estimated_cost_with_retries: null,
      budget_blocked: null,
    }));
    render(<EvaluationsPage {...props} />);
    await screen.findByTestId(`eval-source-workflow-${SERVE_WORKFLOW.id}`);
    fireEvent.click(screen.getByRole("button", { name: "Review evaluation" }));
    await screen.findByRole("button", { name: /Start evaluation \(/ });
    const review = screen.getByRole("region", { name: "Evaluation review" }).textContent;
    expect(review).toContain("Can start now: Unknown");
    expect(review).toContain("With 12 retries: Unknown");
    expect(review).toContain("Budget blocked: Unknown");
    expect(review).not.toContain("$0");
  });

  it.each([
    ["transport error", null],
    ["stale review", { review_id: "stale" }],
    ["wrong project", { project_id: "wrong" }],
    ["wrong revision", { inference_version: 4 }],
    ["missing benchmarks", { benchmarks: [] }],
    ["missing hardware", { hardware: {} }],
    ["already submitted", { submitted: true }],
    ["negative estimate", { estimated_cost_with_retries: -3 }],
    ["missing locality", { locality: null }],
  ] as const)("fails closed on evaluation preflight: %s", async (_, mismatch) => {
    const props = evaluationProps();
    const client = new EyvanApiClient("/api/v1", false, scope);
    const request = vi.fn(async (_url: string, init: RequestInit) => {
      if (!mismatch) throw new Error("secret://private/error");
      const body = JSON.parse(String(init.body));
      const review_id = new Headers(init.headers).get("X-Eyvan-Review-Id");
      return Response.json({ ...report(body), review_id, ...mismatch });
    });
    vi.stubGlobal("fetch", request);
    render(
      <EvaluationsPage {...props} onPreviewEvaluation={(body, sig) => client.previewEvaluation(body, scope, sig)} />,
    );
    await screen.findByTestId(`eval-source-workflow-${SERVE_WORKFLOW.id}`);
    fireEvent.click(screen.getByRole("button", { name: "Review evaluation" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Could not verify");
    expect(request).toHaveBeenCalledTimes(1);
    expect(document.body.innerHTML).not.toContain("secret://");
    expect(screen.queryByRole("button", { name: /Start evaluation \(/ })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Edit request" }));
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("refuses demo preflight before sending a request", async () => {
    const request = vi.fn();
    vi.stubGlobal("fetch", request);
    await expect(
      new EyvanApiClient("/api/v1", true, scope).previewEvaluation({ benchmarks: ["aime25"] }),
    ).rejects.toThrow(/Demo/);
    expect(request).not.toHaveBeenCalled();
  });

  it("aborts cancelled and out-of-scope preflights and ignores their late responses", async () => {
    const props = evaluationProps();
    const complete: Array<() => void> = [];
    props.onPreviewEvaluation.mockImplementation(
      (body) => new Promise((resolve) => complete.push(() => resolve(report(body)))),
    );
    const page = render(<EvaluationsPage key="a" {...props} />);
    await screen.findByTestId(`eval-source-workflow-${SERVE_WORKFLOW.id}`);
    const review = () => fireEvent.click(screen.getByRole("button", { name: "Review evaluation" }));
    review();
    expect(screen.queryByRole("button", { name: /Start evaluation \(/ })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Edit request" }));
    expect(props.onPreviewEvaluation.mock.calls[0][1].aborted).toBe(true);
    review();
    await act(async () => complete[0]());
    expect(screen.queryByRole("button", { name: /Start evaluation \(/ })).toBeNull();
    page.rerender(<EvaluationsPage key="b" {...props} />);
    expect(props.onPreviewEvaluation.mock.calls[1][1].aborted).toBe(true);
    await act(async () => complete[1]());
    expect(screen.queryByRole("region", { name: "Evaluation review" })).toBeNull();
  });

  it("reviews the inherited zone on a different shape and never submits a hidden stale override", async () => {
    const props = evaluationProps();
    const inherited = "us-central1-a";
    const alternate = "us-central1-b";
    const other = { ...SHAPES[0], shape: "v6e-8" };
    props.loadShapes.mockResolvedValue([...SHAPES, other, { ...other, zone: alternate }]);
    props.loadWorkflowDetail.mockResolvedValue({
      ...SERVE_DETAIL,
      latest_revision: {
        ...SERVE_DETAIL.latest_revision,
        hardware: { ...SERVE_DETAIL.latest_revision.hardware, zone: inherited },
      },
    });
    const kickoff = vi.fn().mockResolvedValue({ workload: { id: "wl_inherited" } });
    const page = (rev: number) => <EvaluationsPage {...props} refreshRevision={rev} onKickoffEvaluation={kickoff} />;
    const view = render(page(0));
    await screen.findByTestId(`eval-source-workflow-${SERVE_WORKFLOW.id}`);
    const zone = screen.getByLabelText<HTMLSelectElement>("Evaluation zone");
    const review = screen.getByRole<HTMLButtonElement>("button", { name: "Review evaluation" });
    fireEvent.change(screen.getByLabelText("Evaluation hardware shape"), { target: { value: "main/v6e-8" } });
    expect(zone.value).toBe(inherited);
    expect(zone.textContent).not.toContain("Any available zone");
    fireEvent.change(zone, { target: { value: alternate } });
    props.loadShapes.mockResolvedValue([...SHAPES, other]);
    view.rerender(page(1));
    await waitFor(() => expect(review.disabled).toBe(true));
    expect(zone.selectedOptions[0].textContent).toContain(alternate);
    fireEvent.change(zone, { target: { value: inherited } });
    fireEvent.click(review);
    expect(screen.getByRole("region", { name: "Evaluation review" }).textContent).toContain(inherited);
    fireEvent.click(await screen.findByRole("button", { name: /Start evaluation \(/ }));
    await screen.findByText("wl_inherited");
    expect(kickoff.mock.calls[0][0]).toMatchObject({ shape: "v6e-8", zone: inherited });
  });

  it("defaults hardware on source selection but submits the user's shape, pods and zone after a refetch", async () => {
    const props = evaluationProps();
    const second = { ...SERVE_WORKFLOW, id: "wf_second", name: "Second source" };
    const otherShape = { ...SHAPES[0], fleet: "batch", shape: "v6e-8", zone: "us-central1-b" };
    props.loadShapes.mockResolvedValue([...SHAPES, otherShape]);
    props.loadWorkflows.mockResolvedValue({ items: [SERVE_WORKFLOW, second], total: 2 });
    let version = 2;
    props.loadWorkflowDetail.mockImplementation(async (id: string) => {
      const first = id === SERVE_WORKFLOW.id;
      const { fleet, shape, zone } = first ? SHAPES[0] : otherShape;
      return {
        ...SERVE_DETAIL,
        workflow: first ? SERVE_WORKFLOW : second,
        latest_revision: {
          ...SERVE_DETAIL.latest_revision,
          workflow_id: id,
          version,
          hardware: { fleet, shape, zone, pods: first ? 2 : 3 },
        },
      };
    });
    const kickoff = vi.fn().mockResolvedValue({ workload: { id: "wl_custom_hw" } });
    const page = (rev: number) => <EvaluationsPage {...props} refreshRevision={rev} onKickoffEvaluation={kickoff} />;
    const view = render(page(0));
    const firstSource = await screen.findByTestId(`eval-source-workflow-${SERVE_WORKFLOW.id}`);
    const offer = screen.getByLabelText<HTMLSelectElement>("Evaluation hardware shape");
    const pods = screen.getByLabelText<HTMLInputElement>("Evaluation pods");
    const zone = screen.getByLabelText<HTMLSelectElement>("Evaluation zone");
    const hardware = () => [offer.value, pods.value, zone.value];
    await waitFor(() => expect(hardware()).toEqual(["main/v5p-16", "2", "us-central1-a"]));
    fireEvent.change(pods, { target: { value: "5" } });
    fireEvent.click(screen.getByTestId(`eval-source-workflow-${second.id}`));
    expect(hardware()).toEqual(["batch/v6e-8", "3", "us-central1-b"]);
    fireEvent.click(firstSource);
    expect(hardware()).toEqual(["main/v5p-16", "2", "us-central1-a"]);
    fireEvent.change(offer, { target: { value: "batch/v6e-8" } });
    expect(zone.textContent).not.toContain("Any available zone");
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Review evaluation" }).disabled).toBe(true);
    fireEvent.change(pods, { target: { value: "4" } });
    fireEvent.change(zone, { target: { value: "us-central1-b" } });
    expect(hardware()).toEqual(["batch/v6e-8", "4", "us-central1-b"]);
    version = 3;
    view.rerender(page(1));
    await within(firstSource).findByText("v3");
    expect(hardware()).toEqual(["batch/v6e-8", "4", "us-central1-b"]);
    fireEvent.click(screen.getByRole("button", { name: "Review evaluation" }));
    fireEvent.click(await screen.findByRole("button", { name: /Start evaluation \(/ }));
    await screen.findByText("wl_custom_hw");
    expect(kickoff.mock.calls[0][0]).toMatchObject({
      inference_workflow_id: SERVE_WORKFLOW.id,
      inference_version: 3,
      fleet: "batch",
      shape: "v6e-8",
      pods: 4,
      zone: "us-central1-b",
    });
  });

  it("invalidates an unsubmitted review when its workflow revision changes", async () => {
    const props = evaluationProps();
    const page = render(<EvaluationsPage {...props} />);
    await screen.findByTestId(`eval-source-workflow-${SERVE_WORKFLOW.id}`);
    fireEvent.click(screen.getByRole("button", { name: "Review evaluation" }));
    await screen.findByRole("button", { name: /Start evaluation \(/ });
    props.loadWorkflowDetail.mockResolvedValue({
      ...SERVE_DETAIL,
      latest_revision: { ...SERVE_DETAIL.latest_revision, version: 3 },
    });
    page.rerender(<EvaluationsPage {...props} refreshRevision={1} />);
    expect((await screen.findByRole("alert")).textContent).toContain("changed");
    expect(screen.queryByRole("button", { name: /Start evaluation \(/ })).toBeNull();
  });

  it("replays a lost kickoff response with the reviewed body and key, even after a source refresh", async () => {
    const receipt = { workload: { id: "wl_accepted" }, workflow: null, benchmarks: ["aime25"] };
    const request = vi
      .fn<(url: string, init: RequestInit) => Promise<Response>>()
      .mockRejectedValueOnce(new Error("https://private.example/lost"))
      .mockResolvedValueOnce(Response.json(receipt))
      .mockResolvedValueOnce(Response.json({ detail: "secret://private/error" }, { status: 503 }))
      .mockResolvedValueOnce(Response.json(receipt));
    vi.stubGlobal("fetch", request);
    const props = evaluationProps();
    const page = render(<EvaluationsPage {...props} />);
    await screen.findByTestId(`eval-source-workflow-${SERVE_WORKFLOW.id}`);
    const review = () => fireEvent.click(screen.getByRole("button", { name: "Review evaluation" }));
    const launch = async () => fireEvent.click(await screen.findByRole("button", { name: /Start evaluation \(/ }));
    const key = (n: number) => new Headers(request.mock.calls[n][1].headers).get("Idempotency-Key");
    review();
    expect(request).not.toHaveBeenCalled();
    await launch();
    await screen.findByRole("alert");
    expect(document.body.textContent).not.toContain("private.example");
    props.loadWorkflows.mockResolvedValue({ items: [{ ...SERVE_WORKFLOW, latest_version: 3 }], total: 1 });
    props.loadWorkflowDetail.mockResolvedValue({
      ...SERVE_DETAIL,
      latest_revision: { ...SERVE_DETAIL.latest_revision, version: 3 },
    });
    page.rerender(<EvaluationsPage {...props} refreshRevision={1} />);
    await waitFor(() => expect(props.loadWorkflowDetail).toHaveBeenCalledTimes(2));
    fireEvent.click(screen.getByRole("button", { name: "Retry same request" }));
    await screen.findByText("wl_accepted");
    expect(key(0)).toBeTruthy();
    expect(key(1)).toBe(key(0));
    expect(props.onPreviewEvaluation).toHaveBeenCalledTimes(1);
    expect(request.mock.calls[0][0]).toBe("/api/v1/workflows/eval-kickoff");
    const first = request.mock.calls[0][1];
    expect(first.method).toBe("POST");
    expect(request.mock.calls[1][1].body).toBe(first.body);
    expect(JSON.parse(String(first.body))).toMatchObject({
      org_id: "acme",
      project_id: "research",
      inference_workflow_id: SERVE_WORKFLOW.id,
      inference_version: 2,
    });
    fireEvent.click(screen.getByRole("button", { name: "New admission" }));
    fireEvent.change(screen.getByLabelText("Evaluation pods"), { target: { value: "2" } });
    review();
    await launch();
    await screen.findByRole("alert");
    expect(document.body.textContent).not.toContain("secret://private/error");
    expect(key(2)).not.toBe(key(0));
    expect(JSON.parse(String(request.mock.calls[2][1].body))).toMatchObject({ inference_version: 3, pods: 2 });
    fireEvent.click(screen.getByRole("button", { name: "New admission" }));
    review();
    await launch();
    await screen.findByText("wl_accepted");
    expect(request.mock.calls[3][1].body).toBe(request.mock.calls[2][1].body);
    expect(key(3)).not.toBe(key(2));
  });

  it("aborts a pending admission and clears the review and lookup on scope remount", async () => {
    const props = evaluationProps();
    const notify = vi.fn();
    const kickoff = vi.fn<typeof props.onKickoffEvaluation>(() => new Promise(() => {}));
    const page = (key: string) => (
      <EvaluationsPage key={key} {...props} onNotify={notify} onKickoffEvaluation={kickoff} />
    );
    const view = render(page("a"));
    await screen.findByTestId(`eval-source-workflow-${SERVE_WORKFLOW.id}`);
    fireEvent.change(screen.getByLabelText("Search evaluations"), { target: { value: "wl_previous" } });
    fireEvent.click(screen.getByRole("button", { name: "Review evaluation" }));
    fireEvent.click(await screen.findByRole("button", { name: /Start evaluation \(/ }));
    expect(kickoff.mock.calls[0][2].aborted).toBe(false);
    view.rerender(page("b"));
    await screen.findByTestId(`eval-source-workflow-${SERVE_WORKFLOW.id}`);
    expect(kickoff.mock.calls[0][2].aborted).toBe(true);
    expect(screen.getByRole("button", { name: "Review evaluation" })).toBeTruthy();
    expect(screen.getByLabelText<HTMLInputElement>("Search evaluations").value).toBe("");
    expect(notify).not.toHaveBeenCalled();
  });

  it("looks up an older evaluation by exact scoped ID, showing partial scores and safe internal links", async () => {
    const id = "wl_old";
    const detail = {
      ...LIVE_EVAL_RUN,
      workload_id: id,
      name: "checkpoint-4800",
      submitted_by: "private-user",
      inference_workflow_name: "private-source",
      inference_version: 7,
      launch_id: "launch_7",
      tracker: "unavailable",
      missing_benchmarks: ["deep_swe_1_1"],
      state: "succeeded",
      live_metrics: { aime25: LIVE_EVAL_RUN.live_metrics.aime25 },
      raw_metrics: { "eval/aime25/completed": 24, endpoint: "https://private.example", "secret://private/key": 1 },
    };
    const request = vi
      .fn<(url: string, init: RequestInit) => Promise<Response>>()
      .mockResolvedValueOnce(Response.json(detail))
      .mockResolvedValueOnce(Response.json({ detail: "secret://private/not-found" }, { status: 404 }));
    vi.stubGlobal("fetch", request);
    const props = evaluationProps();
    render(<EvaluationsPage {...props} canSubmit={false} />);
    await screen.findByTestId(`eval-run-card-${LIVE_EVAL_RUN.workload_id}`);
    const lookup = (value: string) => {
      fireEvent.change(screen.getByLabelText("Search evaluations"), { target: { value } });
      fireEvent.click(screen.getByRole("button", { name: "Look up evaluation" }));
    };
    lookup(` ${id} `);
    const card = await screen.findByTestId(`eval-run-card-${id}`);
    expect(request.mock.calls[0][0]).toBe(`/api/v1/evaluations/${id}?org_id=acme&project_id=research`);
    expect(request.mock.calls[0][1].method ?? "GET").toBe("GET");
    expect(card.textContent).toContain("83.3%");
    expect(card.textContent).toMatch(/partial results/i);
    expect(card.textContent).toMatch(/tracker unavailable/i);
    expect(card.textContent).toContain("deep_swe_1_1");
    expect(card.textContent).toContain("v7");
    fireEvent.click(within(card).getByRole("button", { name: /Tracker metrics/ }));
    expect(card.textContent).toContain("eval/aime25/completed");
    expect(card.textContent).toContain("checkpoint-4800");
    expect(card.innerHTML).not.toMatch(/private|https:|secret:/);
    expect(within(card).queryByText("100%")).toBeNull();
    fireEvent.click(within(card).getByRole("button", { name: "Workload" }));
    fireEvent.click(within(card).getByRole("button", { name: "Tracker run" }));
    expect(props.onOpenWorkload).toHaveBeenCalledWith(id);
    expect(props.onOpenRun).toHaveBeenCalledWith(LIVE_EVAL_RUN.tracker_run_id);
    lookup("wl_missing");
    await screen.findByRole("alert");
    expect(screen.queryByTestId(`eval-run-card-${id}`)).toBeNull();
    expect(document.body.textContent).not.toContain("private/not-found");
    fireEvent.click(screen.getByRole("button", { name: "Recent evaluations" }));
    await screen.findByTestId(`eval-run-card-${LIVE_EVAL_RUN.workload_id}`);
  });

  it("opens a trial evaluation by exact ID without loading the scoreboard or submitting", async () => {
    const props = evaluationProps();
    const loadEvaluation = vi.fn().mockResolvedValue({
      ...LIVE_EVAL_RUN,
      workload_id: "wl_trial",
      tracker: "available",
      missing_benchmarks: [],
    });
    const loadEvaluations = vi.fn().mockResolvedValue({ items: [LIVE_EVAL_RUN], total: 1 });
    const onKickoffEvaluation = vi.fn();
    render(
      <EvaluationsPage
        {...props}
        initialEvaluationId="wl_trial"
        loadEvaluation={loadEvaluation}
        loadEvaluations={loadEvaluations}
        onKickoffEvaluation={onKickoffEvaluation}
      />,
    );
    await screen.findByTestId("eval-run-card-wl_trial");
    expect(loadEvaluation).toHaveBeenCalledWith("wl_trial", expect.any(AbortSignal));
    expect(screen.getByDisplayValue("wl_trial")).toBeTruthy();
    expect(loadEvaluations).not.toHaveBeenCalled();
    expect(props.loadCatalog).not.toHaveBeenCalled();
    expect(props.loadWorkflows).not.toHaveBeenCalled();
    expect(props.loadShapes).not.toHaveBeenCalled();
    expect(props.onPreviewEvaluation).not.toHaveBeenCalled();
    expect(onKickoffEvaluation).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Recent evaluations" }));
    await screen.findByTestId(`eval-run-card-${LIVE_EVAL_RUN.workload_id}`);
    expect(props.loadWorkflows).toHaveBeenCalledTimes(1);
    expect(props.loadCatalog).toHaveBeenCalledTimes(1);
    expect(props.loadShapes).toHaveBeenCalledTimes(1);
  });

  it("rejects a mismatched exact lookup without displaying a different workload", async () => {
    const props = evaluationProps();
    const loadEvaluation = vi.fn().mockResolvedValue({ ...LIVE_EVAL_RUN, workload_id: "wl_wrong" });
    render(<EvaluationsPage {...props} loadEvaluation={loadEvaluation} />);
    fireEvent.change(screen.getByLabelText("Search evaluations"), { target: { value: "wl_requested" } });
    fireEvent.click(screen.getByRole("button", { name: "Look up evaluation" }));
    await screen.findByRole("alert");
    expect(screen.queryByTestId("eval-run-card-wl_wrong")).toBeNull();
    expect(screen.queryByTestId(`eval-run-card-${LIVE_EVAL_RUN.workload_id}`)).toBeNull();
  });

  it("loads catalog benchmarks, applies Agentic SWE preset, kicks off eval, and renders live metrics", async () => {
    const kickoffResp: EvalKickoffResponse = {
      workload: { id: "wl_eval_new_99" },
      workflow: null,
      launch: null,
      eval_config: {},
      benchmarks: ["deep_swe_1_1", "terminal_bench_2_1", "swe_bench_pro", "minerva_math"],
    };
    const onKickoffEvaluation = vi.fn().mockResolvedValue(kickoffResp);
    const onCompareRuns = vi.fn();

    render(
      <EvaluationsPage
        {...evaluationProps()}
        onKickoffEvaluation={onKickoffEvaluation}
        onCompareRuns={onCompareRuns}
      />,
    );

    // Wait for serve workflow + live eval scoreboard to load
    await waitFor(() => {
      expect(screen.getByTestId(`eval-source-workflow-${SERVE_WORKFLOW.id}`)).toBeTruthy();
      expect(screen.getByTestId(`eval-run-card-${LIVE_EVAL_RUN.workload_id}`)).toBeTruthy();
    });

    // Verify all 29 catalog benchmarks are available (check a math, coding, agentic, and lm-eval card)
    expect(screen.getByTestId("benchmark-card-aime25")).toBeTruthy();
    expect(screen.getByTestId("benchmark-card-lcb_v6")).toBeTruthy();
    expect(screen.getByTestId("benchmark-card-deep_swe_1_1")).toBeTruthy();
    expect(screen.getByTestId("benchmark-card-mmlu")).toBeTruthy();

    fireEvent.change(screen.getByLabelText("Search benchmarks"), { target: { value: "nonexistent-benchmark" } });
    expect(screen.queryByTestId("benchmark-card-aime25")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(screen.getByTestId("benchmark-card-aime25")).toBeTruthy();

    // Harbor settings hidden until an agentic benchmark is selected
    expect(screen.queryByTestId("harbor-agent-settings")).toBeNull();

    // Click Agentic SWE preset -> reveals Harbor agent settings automatically
    fireEvent.click(screen.getByTestId("eval-preset-agentic_swe"));
    expect(screen.getByTestId("harbor-agent-settings")).toBeTruthy();

    // Add a custom lm-eval task
    fireEvent.change(screen.getByLabelText("Custom lm-eval task name"), { target: { value: "minerva_math" } });
    fireEvent.click(screen.getByRole("button", { name: /Add task/i }));

    fireEvent.click(screen.getByRole("button", { name: "Review evaluation" }));
    fireEvent.click(await screen.findByRole("button", { name: /Start evaluation \(4 benchmarks\)/i }));

    await waitFor(() => {
      expect(onKickoffEvaluation).toHaveBeenCalledTimes(1);
    });
    expect(onKickoffEvaluation).toHaveBeenCalledWith(
      expect.objectContaining({
        inference_workflow_id: SERVE_WORKFLOW.id,
        inference_version: 2,
        benchmarks: ["deep_swe_1_1", "terminal_bench_2_1", "swe_bench_pro", "minerva_math"],
        fleet: "main",
        shape: "v5p-16",
        pods: 1,
        eval_options: expect.objectContaining({
          agent: "claude-code",
        }),
      }),
      expect.any(String),
      expect.any(AbortSignal),
    );

    // Verify live scoreboard renders progress bar, primary score, and secondary pills
    const aimeCard = screen.getByTestId(`eval-metric-${LIVE_EVAL_RUN.workload_id}-aime25`);
    expect(aimeCard.textContent).toContain("24 / 30");
    expect(aimeCard.textContent).toContain("83.3%");
    expect(aimeCard.textContent).toContain("Average over k samples");
    expect(aimeCard.textContent).toContain("Majority of k samples 86.7%");
    expect(aimeCard.textContent).toContain("Any of k samples passes 93.3%");
    expect(aimeCard.textContent).toContain("Passes among finished answers 85.0%");
    expect(aimeCard.textContent).toContain("Cut off at token limit 2.5%");
    expect(aimeCard.textContent).toContain("1420.5 tok/s");

    const deepsweCard = screen.getByTestId(`eval-metric-${LIVE_EVAL_RUN.workload_id}-deep_swe_1_1`);
    expect(deepsweCard.textContent).toContain("40 / 113");
    expect(deepsweCard.textContent).toContain("52.5%");
  });

  it("supports Attach to Running Endpoint mode and submits live_endpoint payload", async () => {
    const onKickoffEvaluation = vi.fn().mockResolvedValue({
      workload: { id: "wl_live_ep_1" },
      workflow: null,
      launch: null,
      eval_config: {},
      benchmarks: ["aime25", "lcb_v6", "gpqa_diamond"],
    });

    render(
      <EvaluationsPage
        initialEndpointUrl="http://10.0.0.15:11556/v1"
        initialServedModel="Qwen/Qwen3-32B"
        loadCatalog={vi.fn().mockResolvedValue(BUILTIN_EASYDEL_CATALOG)}
        loadWorkflows={vi.fn().mockResolvedValue({ items: [], total: 0 })}
        loadWorkflowDetail={vi.fn()}
        loadEvaluations={vi.fn().mockResolvedValue({ items: [], total: 0 })}
        loadEvaluation={vi.fn()}
        loadShapes={vi.fn().mockResolvedValue(SHAPES)}
        onPreviewEvaluation={evaluationProps().onPreviewEvaluation}
        onKickoffEvaluation={onKickoffEvaluation}
        onOpenWorkflow={vi.fn()}
        onOpenWorkload={vi.fn()}
        canSubmit
      />,
    );

    await waitFor(() => {
      expect((screen.getByLabelText("Live endpoint OpenAI URL") as HTMLInputElement).value).toBe(
        "http://10.0.0.15:11556/v1",
      );
    });

    fireEvent.change(screen.getByLabelText("API key secret mount"), {
      target: { value: "secret://acme/research/esurge" },
    });

    fireEvent.click(screen.getByRole("button", { name: "Review evaluation" }));
    expect(document.body.innerHTML).not.toMatch(/10\.0\.0\.15|secret:\/\/acme/);
    fireEvent.click(await screen.findByRole("button", { name: /Start evaluation \(3 benchmarks\)/i }));

    await waitFor(() => {
      expect(onKickoffEvaluation).toHaveBeenCalledTimes(1);
    });
    expect(onKickoffEvaluation).toHaveBeenCalledWith(
      expect.objectContaining({
        live_endpoint: {
          openai_url: "http://10.0.0.15:11556/v1",
          served_model: "Qwen/Qwen3-32B",
          api_key_secret_mount: "secret://acme/research/esurge",
        },
        benchmarks: ["aime25", "lcb_v6", "gpqa_diamond"],
        fleet: "main",
        shape: "v5p-16",
      }),
      expect.any(String),
      expect.any(AbortSignal),
    );
  });

  describe("runs first", () => {
    const form = () => screen.queryByRole("region", { name: "New evaluation" });
    const openForm = async () => {
      fireEvent.click(await screen.findByRole("button", { name: "New evaluation" }));
      await screen.findByTestId(`eval-source-workflow-${SERVE_WORKFLOW.id}`);
    };
    const plainProps = () => ({ ...evaluationProps(), initialInferenceWorkflowId: undefined });
    const card = (id = LIVE_EVAL_RUN.workload_id) => screen.findByTestId(`eval-run-card-${id}`);

    it("keeps the form closed when runs exist and keeps typed values through a background refresh", async () => {
      const props = plainProps();
      const page = render(<EvaluationsPage {...props} />);
      await card();
      expect(form()).toBeNull();
      await openForm();
      fireEvent.change(screen.getByLabelText("Max tokens"), { target: { value: "40000" } });
      fireEvent.click(screen.getByRole("button", { name: "Close form" }));
      expect(form()).toBeNull();
      await openForm();
      page.rerender(<EvaluationsPage {...props} refreshRevision={1} />);
      await waitFor(() => expect(props.loadEvaluations).toHaveBeenCalledTimes(2));
      await act(async () => {});
      expect(screen.getByLabelText<HTMLInputElement>("Max tokens").value).toBe("40000");
    });

    it("opens the form by default only once loading finds no runs, and never closes it when one arrives", async () => {
      const props = plainProps();
      let finish = (_: { items: EvaluationRunSummary[]; total: number }) => {};
      props.loadEvaluations.mockReturnValueOnce(new Promise((resolve) => (finish = resolve)));
      const page = render(<EvaluationsPage {...props} />);
      await act(async () => {});
      expect(form()).toBeNull();
      await act(async () => finish({ items: [], total: 0 }));
      expect(form()).toBeTruthy();
      page.rerender(<EvaluationsPage {...props} refreshRevision={1} />);
      await card();
      expect(form()).toBeTruthy();
    });

    it("offers no form to someone who cannot submit", async () => {
      const props = plainProps();
      props.loadEvaluations.mockResolvedValue({ items: [], total: 0 });
      render(<EvaluationsPage {...props} canSubmit={false} />);
      await screen.findByText("No evaluation runs yet");
      expect(form()).toBeNull();
      expect(screen.queryByRole("button", { name: "New evaluation" })).toBeNull();
    });

    it("titles a card by its run name, or by benchmark when the name is generated, and hides who submitted it", async () => {
      const props = plainProps();
      const id = "wl_52b88d07bd824f66846ee6c2a567299b";
      const queued = {
        ...LIVE_EVAL_RUN,
        workload_id: id,
        name: "eval-wf_103cca1fc603f73cee7a7209-2-benchmarks",
        model: "Qwen/Qwen4-35B-A3B",
        submitted_by: "private-user",
        inference_workflow_name: "private-source",
        state: "pending",
        spend_usd: null,
        duration_seconds: null,
        live_metrics: {},
        raw_metrics: {},
      };
      const named = { ...queued, workload_id: "wl_named", name: "W8A8 frontier" };
      props.loadEvaluations.mockResolvedValue({ items: [queued, named, LIVE_EVAL_RUN], total: 3 });
      render(<EvaluationsPage {...props} />);
      const el = await card(id);
      expect(within(el).getByRole("button", { name: "AIME 2025, DeepSWE 1.1" })).toBeTruthy();
      expect(within(el).getByRole("button", { name: `Copy workload ID ${id}` }).textContent).toBe("wl_52b88d07…");
      expect(el.textContent).toContain("Queued");
      expect(el.textContent).toContain("Submitted");
      expect(el.textContent).not.toContain("Started");
      expect(el.textContent).toContain("Qwen/Qwen4-35B-A3B");
      expect(el.innerHTML).not.toMatch(/private|wf_103cca/);
      const namedCard = await card("wl_named");
      expect(within(namedCard).getByRole("button", { name: "W8A8 frontier" })).toBeTruthy();
      expect(namedCard.textContent).toContain("AIME 2025, DeepSWE 1.1");
      expect((await card()).textContent).toContain("Reserved so far$14.50");
    });

    it("searches loaded runs by benchmark, state or ID and offers an exact lookup only when none match", async () => {
      const props = plainProps();
      const other = {
        ...LIVE_EVAL_RUN,
        workload_id: "wl_other",
        name: "nightly-check",
        model: "org/tiny-7b",
        state: "succeeded",
        benchmarks: ["gpqa_diamond"],
      };
      props.loadEvaluations.mockResolvedValue({ items: [LIVE_EVAL_RUN, { ...other, live_metrics: {} }], total: 2 });
      render(<EvaluationsPage {...props} />);
      await card();
      const search = (value: string) =>
        fireEvent.change(screen.getByLabelText("Search evaluations"), { target: { value } });
      const shown = () => screen.queryAllByTestId(/^eval-run-card-/).map((el) => el.dataset.testid);
      for (const text of ["gpqa", "completed", "wl_other", "nightly", "tiny-7b"]) {
        search(text);
        expect(shown()).toEqual(["eval-run-card-wl_other"]);
        expect(screen.queryByRole("button", { name: "Look up evaluation" })).toBeNull();
      }
      search("wl_not_loaded");
      expect(shown()).toEqual([]);
      expect(screen.getByRole("button", { name: "Look up evaluation" })).toBeTruthy();
    });

    it("loads older runs with a larger limit and shows no button when everything is loaded", async () => {
      const props = plainProps();
      const runs = Array.from({ length: 60 }, (_, i) => ({ ...LIVE_EVAL_RUN, workload_id: `wl_${i}` }));
      props.loadEvaluations.mockImplementation(async ({ limit }: { limit: number }) => ({
        items: runs.slice(0, limit),
        total: runs.length,
      }));
      render(<EvaluationsPage {...props} />);
      await card("wl_0");
      expect(screen.queryByTestId("eval-run-card-wl_59")).toBeNull();
      expect(screen.getByText(/Showing the 50 most recent of 60/)).toBeTruthy();
      fireEvent.click(screen.getByRole("button", { name: "Load older" }));
      expect(screen.getByTestId("eval-run-card-wl_0")).toBeTruthy();
      await card("wl_59");
      expect(props.loadEvaluations).toHaveBeenLastCalledWith({ limit: 100 }, expect.any(AbortSignal));
      expect(screen.queryByRole("button", { name: "Load older" })).toBeNull();
    });

    it("keeps loaded runs on screen and says so when a refresh fails", async () => {
      const props = plainProps();
      const page = render(<EvaluationsPage {...props} />);
      await card();
      props.loadEvaluations.mockRejectedValue(new Error("secret://private/error"));
      page.rerender(<EvaluationsPage {...props} refreshRevision={1} />);
      expect((await screen.findByRole("alert")).textContent).toContain("Couldn't refresh");
      expect(document.body.textContent).not.toContain("secret://");
      await card();
    });

    it("names a private workflow and adds a short ID only to duplicates", async () => {
      const props = evaluationProps();
      const base = { ...SERVE_WORKFLOW, visibility: "private" as const };
      const items = [
        { ...base, id: "wf_aaaaaaaaaaaaaaaaaaaa", name: "Twin" },
        { ...base, id: "wf_bbbbbbbbbbbbbbbbbbbb", name: "Twin" },
        { ...base, name: "Solo" },
      ];
      props.loadWorkflows.mockResolvedValue({ items, total: 3 });
      render(<EvaluationsPage {...props} />);
      const text = async (id: string) => (await screen.findByTestId(`eval-source-workflow-${id}`)).textContent;
      expect(await text(items[0].id)).toContain("Twinwf_aaaaaaaa…");
      expect(await text(items[1].id)).toContain("Twinwf_bbbbbbbb…");
      expect(await text(SERVE_WORKFLOW.id)).toContain("Solo");
      expect(await text(SERVE_WORKFLOW.id)).not.toContain("wf_");
    });

    it("applies a suite's reasoning effort and marks it modified once a setting differs", async () => {
      render(<EvaluationsPage {...evaluationProps()} />);
      await screen.findByTestId(`eval-source-workflow-${SERVE_WORKFLOW.id}`);
      const effort = (name: string) =>
        within(screen.getByRole("group", { name: "Reasoning effort" })).getByRole("button", { name });
      const suite = (id: string) => screen.getByTestId(`eval-preset-${id}`);
      expect(suite("frontier_262k").getAttribute("aria-pressed")).toBe("true");
      expect(effort("Extra high").getAttribute("aria-pressed")).toBe("true");
      fireEvent.click(effort("Low"));
      expect(suite("frontier_262k").getAttribute("aria-pressed")).toBe("false");
      expect(suite("frontier_262k").textContent).toContain("modified");
      fireEvent.click(suite("frontier_262k"));
      expect(effort("Extra high").getAttribute("aria-pressed")).toBe("true");
      fireEvent.click(suite("math_olympiad"));
      expect(effort("Default").getAttribute("aria-pressed")).toBe("true");
      expect(suite("math_olympiad").getAttribute("aria-pressed")).toBe("true");
    });

    it("does not treat a workflow's shape as ready when it is not available", async () => {
      const props = evaluationProps();
      props.loadShapes.mockResolvedValue([{ ...SHAPES[0], shape: "v6e-8" }]);
      render(<EvaluationsPage {...props} />);
      await screen.findByText("Not available now. Choose another shape.");
      const review = screen.getByRole<HTMLButtonElement>("button", { name: "Review evaluation" });
      expect(review.disabled).toBe(true);
      fireEvent.change(screen.getByLabelText("Evaluation hardware shape"), { target: { value: "main/v6e-8" } });
      expect(review.disabled).toBe(false);
    });

    it("says hardware could not load instead of calling the shape unavailable", async () => {
      const props = evaluationProps();
      props.loadShapes.mockRejectedValueOnce(new Error("offline"));
      render(<EvaluationsPage {...props} />);
      const retry = await screen.findByRole("button", { name: "Retry loading hardware" });
      expect(screen.queryByText("Not available now. Choose another shape.")).toBeNull();
      const review = screen.getByRole<HTMLButtonElement>("button", { name: "Review evaluation" });
      expect(review.disabled).toBe(true);
      fireEvent.click(retry);
      await waitFor(() => expect(review.disabled).toBe(false));
    });
  });

  describe("Max tokens field", () => {
    const renderEndpointEval = async () => {
      const onKickoffEvaluation = vi.fn().mockResolvedValue({
        workload: { id: "wl_tok_1" },
        workflow: null,
        launch: null,
        eval_config: {},
        benchmarks: ["aime25", "lcb_v6", "gpqa_diamond"],
      });
      render(
        <EvaluationsPage
          initialEndpointUrl="http://10.0.0.15:11556/v1"
          initialServedModel="Qwen/Qwen3-32B"
          loadCatalog={vi.fn().mockResolvedValue(BUILTIN_EASYDEL_CATALOG)}
          loadWorkflows={vi.fn().mockResolvedValue({ items: [], total: 0 })}
          loadWorkflowDetail={vi.fn()}
          loadEvaluations={vi.fn().mockResolvedValue({ items: [], total: 0 })}
          loadEvaluation={vi.fn()}
          loadShapes={vi.fn().mockResolvedValue(SHAPES)}
          onPreviewEvaluation={vi.fn(async (body: EvalKickoffRequest) => report(body))}
          onKickoffEvaluation={onKickoffEvaluation}
          onOpenWorkflow={vi.fn()}
          onOpenWorkload={vi.fn()}
          canSubmit
        />,
      );
      const launch = () => screen.getByRole("button", { name: "Review evaluation" });
      await waitFor(() => expect((launch() as HTMLButtonElement).disabled).toBe(false));
      const field = screen.getByLabelText("Max tokens") as HTMLInputElement;
      const submit = async () => {
        fireEvent.click(launch());
        fireEvent.click(await screen.findByRole("button", { name: /Start evaluation \(3 benchmarks\)/i }));
        await waitFor(() => expect(onKickoffEvaluation).toHaveBeenCalledTimes(1));
      };
      return { onKickoffEvaluation, launch, field, submit };
    };
    const sentOptions = (fn: ReturnType<typeof vi.fn>) =>
      (fn.mock.calls[0][0] as { eval_options?: Record<string, unknown> }).eval_options;

    it.each([
      ["40000", 40_000],
      ["32k", 32_768],
    ])("typing %s sends max_tokens %d", async (raw, expected) => {
      const { onKickoffEvaluation, field, submit } = await renderEndpointEval();
      fireEvent.change(field, { target: { value: raw } });
      fireEvent.blur(field);
      expect(screen.getByText(`${expected.toLocaleString("en-US")} tokens`)).toBeTruthy();
      await submit();
      expect(sentOptions(onKickoffEvaluation)?.max_tokens).toBe(expected);
    });

    it("sends no max_tokens when the field is empty (Auto)", async () => {
      const { onKickoffEvaluation, field, submit } = await renderEndpointEval();
      fireEvent.change(field, { target: { value: "" } });
      fireEvent.blur(field);
      expect(screen.getByText("Each benchmark uses its own default")).toBeTruthy();
      expect(screen.getByRole("button", { name: "Auto" }).getAttribute("aria-pressed")).toBe("true");
      await submit();
      expect(sentOptions(onKickoffEvaluation)?.max_tokens).toBeUndefined();
    });

    it("shows the parser error for 3M on blur and disables launch", async () => {
      const { onKickoffEvaluation, launch, field } = await renderEndpointEval();
      fireEvent.change(field, { target: { value: "3M" } });
      expect((launch() as HTMLButtonElement).disabled).toBe(true);
      fireEvent.blur(field);
      expect(screen.getByRole("alert").textContent).toBe("Use 2M (2,097,152) tokens or fewer.");
      expect(field.getAttribute("aria-invalid")).toBe("true");
      fireEvent.click(launch());
      expect(onKickoffEvaluation).not.toHaveBeenCalled();
    });

    it("keeps the hint while typing, swaps it live once the text parses, and keeps the summary until valid", async () => {
      const { field } = await renderEndpointEval();
      const summary = () => document.querySelector("#ei-step-3 ~ .ei-step-summary")?.textContent;
      fireEvent.change(field, { target: { value: "32x" } });
      expect(screen.getByText("Like 40000, 32k or 1M")).toBeTruthy();
      expect(screen.queryByRole("alert")).toBeNull();
      expect(summary()).toBe("Max tokens needs a whole number, extra high effort");
      fireEvent.change(field, { target: { value: "32k" } });
      expect(screen.getByText("32,768 tokens")).toBeTruthy();
      expect(summary()).toBe("Max tokens 32,768, extra high effort");
      fireEvent.change(field, { target: { value: "32kk" } });
      fireEvent.blur(field);
      expect(screen.getByRole("alert").textContent).toBe("Enter a whole number, like 32768 or 32k.");
      expect(screen.queryByText("Like 40000, 32k or 1M")).toBeNull();
      expect(summary()).toBe("Max tokens needs a whole number, extra high effort");
    });

    it("fills the exact number when the 128K preset is clicked", async () => {
      const { onKickoffEvaluation, field, submit } = await renderEndpointEval();
      fireEvent.click(screen.getByRole("button", { name: "128K" }));
      expect(field.value).toBe("131072");
      expect(screen.getByRole("button", { name: "128K" }).getAttribute("aria-pressed")).toBe("true");
      expect(screen.getByRole("button", { name: "256K" }).getAttribute("aria-pressed")).toBe("false");
      await submit();
      expect(sentOptions(onKickoffEvaluation)?.max_tokens).toBe(131_072);
    });
  });
});
