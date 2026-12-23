// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { getMockWorkload, mockWorkloads } from "../api/mockData";
import type { WorkloadDetail, WorkloadExplanation } from "../types";
import { readCommand } from "./WorkloadCommand";
import { WorkloadDetailPage } from "./WorkloadDetailPage";

afterEach(cleanup);

type PageProps = Parameters<typeof WorkloadDetailPage>[0];

function workload(changes: Partial<WorkloadDetail> = {}): WorkloadDetail {
  const detail = getMockWorkload(mockWorkloads[0].id);
  if (!detail) throw new Error("the mock dataset has no workloads");
  return { ...detail, ...changes };
}
const queued = (changes: Partial<WorkloadDetail> = {}) =>
  workload({ status: "queued", cell: undefined, startedAt: undefined, allocation: [], ...changes });

const explanation = (changes: Partial<WorkloadExplanation> = {}): WorkloadExplanation => ({
  workload_id: "wl-1",
  state: "pending",
  placeable: false,
  placement_cell_id: null,
  code: "hard_constraint",
  message: "no cell satisfies all hard workload constraints",
  cells: [],
  considered_cell_count: 0,
  provisioning_cell_ids: [],
  scheduling_reason: null,
  ...changes,
});

function renderPage(detail: WorkloadDetail, props: Partial<PageProps> = {}) {
  const onAction = vi.fn();
  render(
    <WorkloadDetailPage
      workload={detail}
      onBack={() => {}}
      onAction={onAction}
      canOperate
      loadExplanation={() => new Promise(() => {})}
      loadCost={() => new Promise(() => {})}
      {...props}
    />,
  );
  return { onAction };
}
const button = (name: string) => screen.queryByRole("button", { name });

describe("why it's waiting", () => {
  it("puts the cause, every rejected cell, refused zones and the next step in one block", async () => {
    const reason = "every zone this job accepts has failed to grant capacity; choose another zone or shape";
    renderPage(queued({ queueReason: reason }), {
      loadExplanation: async () =>
        explanation({
          scheduling_reason: reason,
          cells: [
            { cell_id: "cell-a", code: "hard_constraint", message: "cell is disabled" },
            {
              cell_id: "cell-b",
              code: "hard_constraint",
              message: "atomic worker count 1 does not match workload worker count 8",
            },
          ],
          considered_cell_count: 2,
          candidate_zones: [
            {
              pool_id: "p1",
              zone: "us-central2-b",
              preferred: true,
              free_owned_cells: 0,
              free_shared_cells: 0,
              cooling_cells: 0,
              consecutive_failures: 5,
            },
          ],
        }),
    });

    const block = within(screen.getByRole("region", { name: "Why it's waiting" }));
    expect(await block.findByText("Not accepting new jobs")).toBeTruthy();
    expect(block.getByText("Has 1 worker, and this job needs 8")).toBeTruthy();
    expect(block.getByText("refused 5 times in a row")).toBeTruthy();
    expect(block.getByText("What you can do").nextElementSibling?.textContent).toBe("choose another zone or shape");
    // The cause is stated once on the page, not in a banner and again in a panel.
    expect(screen.getAllByText(/every zone this job accepts/)).toHaveLength(1);
  });

  it("offers a retry when the scheduler cannot be asked", async () => {
    const loadExplanation = vi.fn(async (): Promise<WorkloadExplanation> => {
      throw new Error("explain timed out");
    });
    renderPage(queued(), { loadExplanation });

    await screen.findByText("explain timed out");
    loadExplanation.mockResolvedValue(explanation());
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("no cell satisfies all hard workload constraints")).toBeTruthy();
  });

  it("keeps a command that cannot be delivered visible on a job that is not waiting", async () => {
    renderPage(workload(), {
      loadExplanation: async () =>
        explanation({
          code: null,
          message: "workload is running; its workload.checkpoint command has failed 3 time(s) and is being retried",
        }),
    });
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toBe("The checkpoint command failed 3 times and is being retried.");
  });
});

describe("actions by state", () => {
  it("offers Change and resubmit on a waiting job only when the dialog is available", () => {
    const onChangeAndResubmit = vi.fn();
    const detail = queued();
    renderPage(detail, { onChangeAndResubmit });
    fireEvent.click(screen.getByRole("button", { name: "Change and resubmit" }));
    expect(onChangeAndResubmit).toHaveBeenCalledWith(detail);

    cleanup();
    renderPage(detail);
    expect(button("Change and resubmit")).toBeNull();
  });

  it("sends a workflow's job back to the workflow, and offers nothing it cannot recreate", () => {
    const onChangeAndResubmit = vi.fn();
    const onOpenWorkflow = vi.fn();
    renderPage(queued({ resubmit: undefined, labels: { "eyvan.workflow_id": "wf-1" } }), {
      onChangeAndResubmit,
      onOpenWorkflow,
    });
    expect(button("Change and resubmit")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Change in workflow" }));
    expect(onOpenWorkflow).toHaveBeenCalledWith("wf-1");

    cleanup();
    renderPage(queued({ resubmit: undefined }), { onChangeAndResubmit, onOpenWorkflow });
    expect(button("Change and resubmit")).toBeNull();
    expect(button("Change in workflow")).toBeNull();
  });

  it("shows Open run only once a run is known to exist", async () => {
    const onOpenRun = vi.fn();
    renderPage(workload(), { onOpenRun, findRun: async () => "run-7" });
    fireEvent.click(await screen.findByRole("button", { name: "Open run" }));
    expect(onOpenRun).toHaveBeenCalledWith("run-7");

    cleanup();
    const findRun = vi.fn(async () => null);
    renderPage(workload(), { onOpenRun, findRun });
    await waitFor(() => expect(findRun).toHaveBeenCalled());
    expect(button("Open run")).toBeNull();

    cleanup();
    renderPage(workload(), { onOpenRun });
    expect(button("Open run")).toBeNull();
  });

  it("confirms Restart elsewhere and still sends the kick action", () => {
    const { onAction } = renderPage(workload());
    fireEvent.click(screen.getByRole("button", { name: "Restart elsewhere" }));
    expect(onAction).not.toHaveBeenCalled();
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Restart elsewhere" }));
    expect(onAction).toHaveBeenCalledWith("kick");
  });

  it("reports workers as workers, never as progress", () => {
    renderPage(queued({ progress: 0, workersReady: { ready: 0, total: 8 } }));
    expect(screen.getByText("Workers ready", { selector: "dt" }).nextElementSibling?.textContent).toBe("0 of 8");
    expect(screen.queryByText("Progress")).toBeNull();
  });
});

describe("where it ran", () => {
  const allocation: WorkloadDetail["allocation"] = [
    { host: "cell-a", rack: "released", resource: "8 TPU", state: "draining" },
  ];

  it("does not call a released machine draining once the job has ended", () => {
    renderPage(workload({ status: "completed", allocation }));
    expect(screen.getByText("Where it ran")).toBeTruthy();
    expect(screen.getByText("released")).toBeTruthy();
    expect(screen.queryByText("Draining")).toBeNull();
  });
});

describe("requests that failed", () => {
  it.each([
    ["Timeline", { timelineError: "events returned 503", timeline: [] }, "Couldn't load the timeline", "No events yet"],
    ["Logs", { logsError: "logs returned 503", logs: [] }, "Couldn't load logs", "No log output captured yet."],
  ])("shows a failed %s request as an error with Retry", (tab, changes, title, quiet) => {
    const onReload = vi.fn();
    renderPage(workload(changes), { onReload });
    fireEvent.click(screen.getByRole("tab", { name: tab }));

    expect(within(screen.getByRole("alert")).getByText(title)).toBeTruthy();
    expect(screen.queryByText(quiet)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(onReload).toHaveBeenCalledTimes(1);
  });
});

describe("the command", () => {
  const yaml = "model:\n  name: Qwen\n";
  const command = [
    "set -euo pipefail",
    "base64 -d <<'EOF' > easydel-workflow.yaml",
    btoa(yaml),
    "EOF",
    "python -m easydel.scripts.elarge --config easydel-workflow.yaml",
  ].join("\n");
  const labels = { "eyvan.workflow_id": "wf_1", "eyvan.workflow_version": "2", eyvan_pool: "pool-a", team: "rl" };

  it("says what it runs, decodes the config and keeps the full command reachable", () => {
    const onOpenWorkflow = vi.fn();
    renderPage(workload({ command, labels }), { onOpenWorkflow });

    expect(screen.getByText("Runs workflow wf_1, version 2")).toBeTruthy();
    expect(screen.queryByText(/name: Qwen/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "View config" }));
    expect(screen.getByLabelText("easydel-workflow.yaml").textContent).toBe(yaml);
    fireEvent.click(screen.getByRole("button", { name: "Show full command" }));
    expect(screen.getByLabelText("Full command").textContent).toBe(command);
    expect(button("Copy full command")).not.toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Open workflow" }));
    expect(onOpenWorkflow).toHaveBeenCalledWith("wf_1");
  });

  it("names the workflow, and keeps the ID when the workflow cannot be read", async () => {
    const loadWorkflowName = vi.fn(async () => "qwen-sft");
    renderPage(workload({ command, labels }), { loadWorkflowName });
    expect(await screen.findByText("Runs workflow qwen-sft, version 2")).toBeTruthy();
    expect(loadWorkflowName).toHaveBeenCalledWith("wf_1", expect.any(AbortSignal));

    cleanup();
    loadWorkflowName.mockRejectedValue(new Error("not found"));
    renderPage(workload({ command, labels }), { loadWorkflowName });
    await waitFor(() => expect(loadWorkflowName).toHaveBeenCalledTimes(2));
    expect(screen.getByText("Runs workflow wf_1, version 2")).toBeTruthy();
  });

  it("does not invent a description for a plain command", () => {
    expect(readCommand({ command: "python train.py", labels: {} })).toEqual({
      summary: null,
      script: "python train.py",
      files: [],
    });
  });

  it("leaves an embedded file it cannot decode in the command", () => {
    const broken = "base64 -d <<'EOF' > a.yaml\nA\nEOF";
    expect(readCommand({ command: broken, labels: {} })).toMatchObject({ script: broken, files: [] });
  });

  it("keeps system labels in a closed section", () => {
    renderPage(workload({ command, labels }));
    expect(screen.getByText("team=rl")).toBeTruthy();
    const section = screen.getByText("System labels").closest("details");
    expect(section?.open).toBe(false);
    expect(within(section as HTMLElement).getByText("eyvan_pool")).toBeTruthy();
    expect(within(section as HTMLElement).queryByText(/team/)).toBeNull();
  });
});
