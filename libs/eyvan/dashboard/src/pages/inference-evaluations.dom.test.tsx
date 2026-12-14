// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  BUILTIN_EASYDEL_CATALOG,
  createDefaultHardware,
  createDefaultRuntime,
  createDefaultTracking,
} from "../components/easydel";
import type {
  AvailableShape,
  EvalKickoffResponse,
  EvaluationRunSummary,
  WorkflowDetailResponse,
  WorkflowRecord,
  WorkloadSummary,
} from "../types";
import { EvaluationsPage } from "./EvaluationsPage";
import { InferencePage } from "./InferencePage";

afterEach(cleanup);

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

describe("InferencePage", () => {
  it("renders saved serve workflows, serving specs, live endpoints, and wires Attach Evals", async () => {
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
    expect(card.textContent).toContain("dp=1 · tp=8");
    expect(card.textContent).toContain("128K ctx");
    expect(card.textContent).toContain("qwen3_coder");
    expect(card.textContent).toContain("think: qwen3");
    expect(card.textContent).toContain("main/v5p-16");

    // Shows active serving workload with live endpoint URL
    const liveCard = screen.getByTestId(`serving-workload-${ACTIVE_SERVING_WORKLOAD.id}`);
    expect(liveCard.textContent).toContain("http://10.0.0.15:11556/v1");

    // Clicking Attach Evals on live serving workload passes endpointUrl + servedModel
    const attachButtons = screen.getAllByRole("button", { name: /Attach Evals/i });
    fireEvent.click(attachButtons[0]);
    expect(onAttachEvals).toHaveBeenCalledWith({
      endpointUrl: "http://10.0.0.15:11556/v1",
      servedModel: "Qwen/Qwen3-32B",
    });

    // Clicking Attach Evals on saved serve workflow passes inferenceWorkflowId
    fireEvent.click(attachButtons[1]);
    expect(onAttachEvals).toHaveBeenCalledWith({ inferenceWorkflowId: SERVE_WORKFLOW.id });

    // New eSurge Endpoint opens studio on serve mode
    fireEvent.click(screen.getByRole("button", { name: /New eSurge Endpoint/i }));
    expect(onCreateServeWorkflow).toHaveBeenCalledTimes(1);

    fireEvent.change(screen.getByLabelText("Search inference workflows"), { target: { value: "nonexistent-model" } });
    expect(screen.queryByTestId(`inference-card-${SERVE_WORKFLOW.id}`)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Clear search" }));
    expect(screen.getByTestId(`inference-card-${SERVE_WORKFLOW.id}`)).toBeTruthy();
  });
});

describe("EvaluationsPage", () => {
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
        initialInferenceWorkflowId={SERVE_WORKFLOW.id}
        loadCatalog={vi.fn().mockResolvedValue(BUILTIN_EASYDEL_CATALOG)}
        loadWorkflows={vi.fn().mockResolvedValue({ items: [SERVE_WORKFLOW], total: 1 })}
        loadWorkflowDetail={vi.fn().mockResolvedValue(SERVE_DETAIL)}
        loadEvaluations={vi.fn().mockResolvedValue({ items: [LIVE_EVAL_RUN], total: 1 })}
        loadShapes={vi.fn().mockResolvedValue(SHAPES)}
        onKickoffEvaluation={onKickoffEvaluation}
        onOpenWorkflow={vi.fn()}
        onOpenWorkload={vi.fn()}
        onOpenRun={vi.fn()}
        onCompareRuns={onCompareRuns}
        canSubmit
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

    // Click Kick Off Evaluation -> submits payload inheriting fleet/shape from inference workflow
    fireEvent.click(screen.getByRole("button", { name: /Kick Off Evaluation \(4 benchmarks\)/i }));

    await waitFor(() => {
      expect(onKickoffEvaluation).toHaveBeenCalledTimes(1);
    });
    expect(onKickoffEvaluation).toHaveBeenCalledWith(
      expect.objectContaining({
        inference_workflow_id: SERVE_WORKFLOW.id,
        benchmarks: ["deep_swe_1_1", "terminal_bench_2_1", "swe_bench_pro", "minerva_math"],
        fleet: "main",
        shape: "v5p-16",
        pods: 1,
        eval_options: expect.objectContaining({
          agent: "claude-code",
        }),
      }),
    );

    // Verify live scoreboard renders progress bar, primary score, and secondary pills
    const aimeCard = screen.getByTestId(`eval-metric-${LIVE_EVAL_RUN.workload_id}-aime25`);
    expect(aimeCard.textContent).toContain("24 / 30");
    expect(aimeCard.textContent).toContain("83.3%");
    expect(aimeCard.textContent).toContain("maj@k 86.7%");
    expect(aimeCard.textContent).toContain("pass|stop 85.0%");
    expect(aimeCard.textContent).toContain("trunc 2.5%");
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
        loadShapes={vi.fn().mockResolvedValue(SHAPES)}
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

    fireEvent.click(screen.getByRole("button", { name: /Kick Off Evaluation \(3 benchmarks\)/i }));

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
    );
  });
});
