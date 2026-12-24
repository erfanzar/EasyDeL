// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import type { AvailableShape, InferenceDeploymentRecord } from "../types";
import { InferenceDeploymentDrawer, type InferenceDeploymentDrawerProps } from "./InferenceDeploymentDrawer";

afterEach(cleanup);

const SHAPES: AvailableShape[] = [
  { pool: "p1", fleet: "main", shape: "v6e-8", region: "us-east5", zone: "us-east5-a", capacityClass: "spot" },
  { pool: "p2", fleet: "main", shape: "v6e-8", region: "us-east5", zone: "us-east5-b", capacityClass: "spot" },
  {
    pool: "p3",
    fleet: "big",
    shape: "v5p-16",
    region: "us-central1",
    zone: "us-central1-a",
    capacityClass: "on_demand",
  },
];

const WORKFLOW_PREFILL = {
  name: "Qwen serve",
  model: "Qwen/Qwen4-35B-A3B",
  shape: "v6e-8",
  fleet: "main",
  workflowId: "wf_1",
  workflowVersion: 2,
  elargeConfig: {
    model: { name_or_path: "Qwen/Qwen4-35B-A3B" },
    esurge: { runtime: { max_model_len: 32768, max_num_seqs: 8 }, cache: { hbm_utilization: 0.7 } },
  },
};

async function setup(props: Partial<InferenceDeploymentDrawerProps> = {}, shapes = SHAPES) {
  const onCreate = vi.fn<InferenceDeploymentDrawerProps["onCreate"]>().mockResolvedValue(undefined);
  const onClose = vi.fn();
  const loadShapes = vi.fn().mockResolvedValue(shapes);
  render(<InferenceDeploymentDrawer open loadShapes={loadShapes} onClose={onClose} onCreate={onCreate} {...props} />);
  if (shapes.length) await screen.findByRole("option", { name: "v6e-8 (Spot)" });
  return { onCreate, onClose };
}
const field = (label: string) => screen.getByLabelText<HTMLInputElement>(label);
const change = (label: string, value: string) => fireEvent.change(field(label), { target: { value } });
const submit = () => fireEvent.click(screen.getByRole("button", { name: "Deploy model" }));
const section = (name: string) => screen.getByRole("button", { name });
const fillBasics = () => {
  change("Name", "My model");
  change("Model", "org/model");
  change("Hardware", "v6e-8");
};

it("shows only the main decisions until a section is opened", async () => {
  await setup();
  const shown = [...screen.getByRole("dialog").querySelectorAll("input, select, textarea")].filter(
    (el) => !el.closest("[hidden]"),
  );
  expect(shown).toHaveLength(6);
  for (const label of ["Name", "Model", "Hardware", "Spot or on-demand", "Minimum replicas", "Maximum replicas"])
    expect(shown).toContain(field(label));
  expect(field("Model").placeholder).toBe("org/model or gs://bucket/checkpoint");

  // Everything else is still reachable.
  const sections: Record<string, string[]> = {
    "Engine and limits": [
      "Engine",
      "Max context length",
      "Max concurrent sequences",
      "HBM utilization",
      "Reasoning parser",
      "Tool call parser",
      "Served model name",
      "Model aliases (comma-separated)",
      "Replica port",
      "Compilation cache URI (GCS)",
    ],
    "EasyDeL config": ["EasyDeL eLarge YAML Config"],
    "Environment variables": [],
    "Placement and preemption": [
      "Fleet (optional)",
      "Pods per replica",
      "Zones to try at once",
      "Spot only (never fall back to on-demand capacity)",
      "Hot standby replicas",
      "Soft overlap (%)",
      "Max overlap (s)",
      "Drain timeout (s)",
    ],
    Autoscaling: [
      "Scale automatically on queue depth, in-flight load, KV pressure and idle time",
      "Starting replicas",
      "Scale-up queue threshold",
      "Scale-up KV utilization",
      "Scale to zero after idle (s)",
    ],
    "Endpoint and API key": ["Slug (endpoint path)", "Custom API key (optional, leave blank to generate one)"],
  };
  for (const [name, labels] of Object.entries(sections)) {
    expect(section(name).getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(section(name));
    expect(section(name).getAttribute("aria-expanded")).toBe("true");
    for (const label of labels) expect(field(label).closest("[hidden]")).toBeNull();
  }
});

it("offers the project's hardware and its real zones, and submits what is shown", async () => {
  const { onCreate, onClose } = await setup();
  fillBasics();
  fireEvent.click(section("Placement and preemption"));
  const zones = within(screen.getByRole("group", { name: "Zones" }));
  expect(zones.getAllByRole("checkbox")).toHaveLength(2);
  fireEvent.click(zones.getByLabelText("us-east5-b"));
  submit();
  await waitFor(() => expect(onClose).toHaveBeenCalled());
  expect(onCreate.mock.calls[0][0]).toMatchObject({
    slug: "my-model",
    name: "My model",
    engine_spec: { engine: "esurge", model: "org/model", elarge_config: null },
    capacity_policy: { shape: "v6e-8", pods: 1, zones: ["us-east5-b"], capacity_class: "spot", spot_strict: true },
    autoscale_policy: { min_replicas: 1, target_replicas: 2, max_replicas: 8 },
  });
});

it("follows the purchase type of the chosen hardware and accepts a typed shape", async () => {
  const { onCreate } = await setup();
  fillBasics();
  change("Hardware", "v5p-16");
  expect(field("Spot or on-demand").value).toBe("on_demand");
  change("Hardware", "__type__");
  change("Hardware shape", "v7x-4");
  expect(screen.getByText("v7x-4 is not listed for this project. Replicas may not start.")).toBeTruthy();
  submit();
  await waitFor(() => expect(onCreate).toHaveBeenCalledTimes(1));
  expect(onCreate.mock.calls[0][0].capacity_policy).toMatchObject({ shape: "v7x-4", zones: [] });
});

it("asks for a typed shape, and invents no zones, when the project lists no hardware", async () => {
  await setup({}, []);
  expect(await screen.findByLabelText("Hardware shape")).toBeTruthy();
  expect(field("Hardware shape").value).toBe("");
  fireEvent.click(section("Placement and preemption"));
  expect(within(screen.getByRole("group", { name: "Zones" })).queryAllByRole("checkbox")).toHaveLength(0);
});

it("shows the promoted pods and zone before expanding placement, and submits edits", async () => {
  const { onCreate } = await setup({ prefill: { ...WORKFLOW_PREFILL, pods: 2, zones: ["us-east5-b"] } });
  expect(screen.getByText(/2 pods per replica.*us-east5-b/).closest("[hidden]")).toBeNull();
  fireEvent.click(section("Placement and preemption"));
  expect(field("Pods per replica").value).toBe("2");
  expect(field("us-east5-b").checked).toBe(true);
  change("Pods per replica", "3");
  fireEvent.click(field("us-east5-b"));
  submit();
  await waitFor(() => expect(onCreate).toHaveBeenCalledTimes(1));
  expect(onCreate.mock.calls[0][0].capacity_policy).toMatchObject({ pods: 3, zones: [] });
});

it("shows, marks and submits the values the workflow YAML sets", async () => {
  const { onCreate } = await setup({ prefill: WORKFLOW_PREFILL });
  const hbm = field("HBM utilization");
  expect(hbm.value).toBe("0.7");
  expect(hbm.readOnly).toBe(true);
  expect(hbm.closest(".field")?.parentElement?.textContent).toContain("Set by the workflow config");
  // A key the YAML leaves out stays editable.
  expect(field("Tool call parser").readOnly).toBe(false);
  change("Tool call parser", "qwen3_coder");
  submit();
  await waitFor(() => expect(onCreate).toHaveBeenCalledTimes(1));
  expect(onCreate.mock.calls[0][0].engine_spec).toMatchObject({
    workflow_id: "wf_1",
    workflow_version: 2,
    hbm_utilization: 0.7,
    max_model_len: 32768,
    max_num_seqs: 8,
    tool_parser: "qwen3_coder",
    elarge_config: WORKFLOW_PREFILL.elargeConfig,
  });
});

it("follows edits to the YAML", async () => {
  const { onCreate } = await setup({ prefill: WORKFLOW_PREFILL });
  change("EasyDeL eLarge YAML Config", "model:\n  name_or_path: org/other\nesurge:\n  hbm_utilization: 0.5\n");
  expect(field("Model").value).toBe("org/other");
  expect(field("HBM utilization").value).toBe("0.5");
  expect(field("Max context length").readOnly).toBe(false);
  submit();
  await waitFor(() => expect(onCreate).toHaveBeenCalledTimes(1));
  expect(onCreate.mock.calls[0][0].engine_spec).toMatchObject({ model: "org/other", hbm_utilization: 0.5 });
});

it("keeps the values the config sets when generating a starter YAML", async () => {
  await setup({ prefill: WORKFLOW_PREFILL });
  fireEvent.click(section("EasyDeL config"));
  fireEvent.click(screen.getByRole("button", { name: "Generate starter YAML" }));
  expect(field("EasyDeL eLarge YAML Config").value).toContain("axis_dims");
  expect(field("HBM utilization").value).toBe("0.7");
  expect(field("Max context length").value).toBe("32768");
});

it("keeps stored settings the form does not show when saving an edit", async () => {
  const updatedAt = "2026-06-01T12:00:00Z";
  const editing: InferenceDeploymentRecord = {
    id: "inf_1",
    slug: "qwen",
    name: "Qwen",
    description: "",
    org_id: "org",
    project_id: "proj",
    owner: "alice",
    coordinator_workload_id: "wl_1",
    state: "active",
    desired_replicas: 3,
    revision: 1,
    engine_spec: {
      engine: "vllm",
      model: "org/model",
      model_aliases: [],
      port: 8001,
      metrics_path: "/metrics",
      health_path: "/health",
      dtype: "float16",
      tensor_parallel_size: 4,
      enable_prefix_caching: false,
      extra_args: ["--seed", "1"],
      environment: {},
      secret_mounts: { HF_TOKEN: "secret://hf" },
      dependencies: [],
    },
    capacity_policy: {
      shape: "v6e-8",
      pods: 2,
      zones: [],
      capacity_class: "spot",
      spot_strict: true,
      multi_zone_race_width: 3,
    },
    drain_policy: {
      soft_overlap_fraction: 0.5,
      max_soft_overlap_s: 180,
      min_overlap_notice_s: 60,
      drain_timeout_s: 120,
      safety_margin_s: 10,
      max_surge_replicas: 5,
      hot_standby_replicas: 0,
      unhealthy_failure_threshold: 3,
    },
    autoscale_policy: {
      enabled: true,
      min_replicas: 1,
      target_replicas: 2,
      max_replicas: 8,
      target_inflight_per_replica: 32,
      scale_up_queue_threshold: 4,
      scale_up_kv_utilization: 0.8,
      scale_down_kv_utilization: 0.25,
      scale_up_cooldown_s: 60,
      scale_down_cooldown_s: 300,
      idle_scale_to_zero_s: 900,
      max_scale_up_step: 4,
      max_scale_down_step: 2,
      telemetry_staleness_s: 30,
      cold_start_hold_timeout_s: 300,
    },
    router_policy: {
      prefix_chunk_chars: 256,
      prefix_ttl_s: 300,
      prefix_max_entries: 50000,
      weight_prefix_hit: 0.45,
      weight_load: 0.3,
      weight_kv_pressure: 0.2,
      weight_ttft: 0.05,
      kv_soft_limit: 0.85,
      preemption_warn_penalty: 0.35,
      max_connect_retries: 2,
      request_timeout_s: 600,
    },
    api_key_prefix: "",
    api_key_rotated_at: updatedAt,
    created_at: "2026-06-01T10:00:00Z",
    updated_at: updatedAt,
  };
  const onUpdate = vi.fn().mockResolvedValue(undefined);
  await setup({ editing, onUpdate });
  change("Maximum replicas", "6");
  fireEvent.click(screen.getByRole("button", { name: "Save changes" }));
  await waitFor(() => expect(onUpdate).toHaveBeenCalledTimes(1));
  const [id, patch] = onUpdate.mock.calls[0];
  expect(id).toBe("inf_1");
  expect(patch.engine_spec).toMatchObject({
    dtype: "float16",
    tensor_parallel_size: 4,
    enable_prefix_caching: false,
    extra_args: ["--seed", "1"],
    secret_mounts: { HF_TOKEN: "secret://hf" },
  });
  expect(patch.capacity_policy).toEqual(editing.capacity_policy);
  expect(patch.drain_policy).toEqual(editing.drain_policy);
  expect(patch.autoscale_policy).toEqual({ ...editing.autoscale_policy, max_replicas: 6 });
});

it.each([
  ["Engine and limits", "Replica port", "80"],
  ["Placement and preemption", "Drain timeout (s)", ""],
  ["Placement and preemption", "Pods per replica", "257"],
  ["Autoscaling", "Starting replicas", "20"],
  ["EasyDeL config", "EasyDeL eLarge YAML Config", "model: [unclosed"],
])("opens %s and focuses %s when it is invalid", async (name, label, value) => {
  const { onCreate } = await setup();
  fillBasics();
  change(label, value);
  expect(field(label).closest("[hidden]")).toBeTruthy();
  submit();
  expect(section(name).getAttribute("aria-expanded")).toBe("true");
  expect(field(label).closest("[hidden]")).toBeNull();
  expect(document.activeElement).toBe(field(label));
  expect(onCreate).not.toHaveBeenCalled();
});

it("opens the environment section on a bad variable name", async () => {
  const { onCreate } = await setup();
  fillBasics();
  fireEvent.click(section("Environment variables"));
  fireEvent.click(screen.getByRole("button", { name: "Add variable" }));
  change("OS Flag Name", "1BAD");
  fireEvent.click(section("Environment variables"));
  submit();
  expect(section("Environment variables").getAttribute("aria-expanded")).toBe("true");
  expect(document.activeElement).toBe(field("OS Flag Name"));
  expect(onCreate).not.toHaveBeenCalled();
});
