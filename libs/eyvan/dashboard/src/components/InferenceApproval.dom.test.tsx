// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import type { WorkflowRecord } from "../types";
import { InferenceApproval, type InferenceApprovalAccess } from "./InferenceApproval";

afterEach(cleanup);

const workflow: WorkflowRecord = {
  id: "wf_serve",
  org_id: "acme",
  project_id: "research",
  owner: "alice",
  name: "Qwen",
  description: "",
  kind: "easydel_elarge",
  mode: "serve",
  actions: ["serve"],
  tags: [],
  visibility: "team",
  shared_with: [],
  latest_version: 2,
  latest_workload_id: "never-infer-this",
  launch_count: 1,
  fork_count: 0,
  archived: false,
  created_at: "2026-11-30T10:00:00Z",
  updated_at: "2026-11-30T12:00:00Z",
};
const spec = {
  name: "Qwen",
  slug: "qwen",
  max_hourly_cost: 10,
  engine_spec: { workflow_id: "wf_serve", workflow_version: 2 },
  capacity_policy: { fleet: "main", shape: "v6e-8", pods: 1 },
  autoscale_policy: { min_replicas: 1, target_replicas: 1, max_replicas: 1 },
};
const change = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
const preview = () => JSON.parse(screen.getByLabelText("MCP deployment spec").textContent ?? "");

function openApproval() {
  const approve = vi.fn<InferenceApprovalAccess["approve"]>().mockResolvedValue({
    approval_id: "approval-1",
    expires_at: new Date(Date.now() + 60_000).toISOString(),
    max_pods: 1,
  });
  const access = { orgId: "acme", projectId: "research", subject: "alice", approve };
  render(<InferenceApproval workflow={workflow} access={access} />);
  fireEvent.click(screen.getByRole("button", { name: "Review MCP approval" }));
  change("Slug", "qwen");
  change("Fleet", "main");
  change("Shape", "v6e-8");
  change("Max hourly cost", "10");
  return {
    approve,
    review: screen.getByRole("checkbox"),
    submit: screen.getByRole("button", { name: "Record approval" }),
  };
}

it("leaves blank approvals explicitly unbacked even when a latest workload exists", async () => {
  const { approve, review, submit } = openApproval();
  expect(review.closest("label")?.textContent).toMatch(/not evaluation-backed/i);
  expect(preview()).toEqual(spec);
  fireEvent.click(submit);
  expect(approve).not.toHaveBeenCalled();
  fireEvent.click(review);
  fireEvent.click(submit);
  await screen.findByText("approval-1");
  expect(approve.mock.calls[0]?.[0]).toStrictEqual({ ...spec, expected_subject: "alice" });
});

it("blocks partial pins and requires a positive safe integer generation", () => {
  const { approve, review, submit } = openApproval();
  fireEvent.click(review);
  change("Evaluation generation", "7");
  expect(review.matches(":checked")).toBe(false);
  expect(review.matches(":disabled")).toBe(true);
  fireEvent.click(submit);
  change("Evaluation workload ID", "Eval_A");
  for (const value of ["", "0", "-1", "1.5", "1e2", "9007199254740993"]) {
    change("Evaluation generation", value);
    expect(screen.queryByLabelText("MCP deployment spec")).toBeNull();
    expect(review.matches(":disabled")).toBe(true);
    expect(submit.matches(":disabled")).toBe(true);
    fireEvent.click(submit);
  }
  expect(approve).not.toHaveBeenCalled();
});

it("records only the exact reviewed pin and clears the receipt when the workload changes", async () => {
  const { approve, review, submit } = openApproval();
  change("Evaluation workload ID", " Eval_A ");
  change("Evaluation generation", "6");
  fireEvent.click(review);
  change("Evaluation generation", "7");
  expect(review.matches(":checked")).toBe(false);
  expect(review.closest("label")?.textContent).toMatch(/Eval_A.*generation 7/);
  const pinned = { ...spec, evaluation: { workload_id: "Eval_A", generation: 7 } };
  expect(preview()).toEqual(pinned);
  fireEvent.click(submit);
  expect(approve).not.toHaveBeenCalled();
  fireEvent.click(review);
  fireEvent.click(submit);
  await screen.findByText("approval-1");
  expect(approve.mock.calls[0]?.[0]).toStrictEqual({ ...pinned, expected_subject: "alice" });
  change("Evaluation workload ID", "Eval_B");
  expect(screen.queryByText("approval-1")).toBeNull();
  expect(review.matches(":disabled")).toBe(false);
  expect(submit.matches(":disabled")).toBe(true);
  fireEvent.click(submit);
  expect(approve).toHaveBeenCalledTimes(1);
});
