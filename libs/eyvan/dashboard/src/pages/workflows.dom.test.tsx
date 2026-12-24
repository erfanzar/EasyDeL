// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { WorkflowDiffView } from "../components/WorkflowDiffView";
import { WorkflowLineageGraph } from "../components/WorkflowLineageGraph";
import { WorkflowRerunDrawer } from "../components/WorkflowRerunDrawer";
import { createDefaultHardware, createDefaultRuntime, createDefaultTracking } from "../components/easydel";
import type {
  AvailableShape,
  WorkflowDetailResponse,
  WorkflowDiffResponse,
  WorkflowLaunchRequest,
  WorkflowListOptions,
  WorkflowRecord,
  WorkflowRevisionRecord,
  WorkflowRevisionSummary,
} from "../types";
import { WorkflowDetailPage, type WorkflowDetailPageProps } from "./WorkflowDetailPage";
import { WorkflowsPage, type WorkflowsPageProps } from "./WorkflowsPage";

afterEach(cleanup);

const SAMPLE_WORKFLOW: WorkflowRecord = {
  id: "wf_muon_01",
  org_id: "acme",
  project_id: "research",
  owner: "alice",
  name: "qwen3-8b-muon-gspo",
  description: "GSPO with custom Muon optimizer repo",
  kind: "easydel_elarge",
  mode: "online_rl",
  trainer_type: "gspo",
  actions: ["validate", "train", "eval"],
  model_name: "Qwen/Qwen3-8B",
  tags: ["muon", "gspo"],
  visibility: "team",
  shared_with: [],
  forked_from_id: "wf_base_00",
  forked_from_version: 2,
  latest_version: 2,
  launch_count: 3,
  fork_count: 1,
  archived: false,
  created_at: "2026-11-30T10:00:00Z",
  updated_at: "2026-11-30T12:00:00Z",
  has_extensions: true,
  packages_count: 1,
  hooks_count: 1,
  latest_workload_state: "running",
};

const SAMPLE_REVISION: WorkflowRevisionRecord = {
  workflow_id: "wf_muon_01",
  version: 2,
  author: "alice",
  change_note: "Bump ns_steps to 5",
  elarge_config: {
    model: { name_or_path: "Qwen/Qwen3-8B" },
    trainer: { trainer_type: "gspo", optimizer: "my_muon", learning_rate: 2e-6, total_batch_size: 16 },
    actions: ["validate", "train"],
  },
  elarge_yaml_raw: "model:\n  name_or_path: Qwen/Qwen3-8B\n",
  runtime: {
    ...createDefaultRuntime(),
    extra_packages: [
      {
        id: "pkg_1",
        kind: "git",
        label: "muon-opt",
        repo: "alice/muon-opt",
        ref: "main",
        resolved_commit: "9f2a1b4c00000000000000000000000000000000",
        extras: [],
        no_deps: true,
        editable: false,
      },
    ],
    python_imports: ["muon_opt.register"],
    python_hooks: [
      {
        id: "hook_1",
        label: "Muon Optimizer",
        target: "register_optimizer",
        entrypoint: "muon_opt.register:make_muon",
        invoke_mode: "call",
        inputs: { ns_steps: 5, beta: 0.95 },
        input_schema: [
          { name: "ns_steps", value_type: "int", default: 5, required: false, description: "Newton-Schulz steps" },
          { name: "beta", value_type: "float", default: 0.95, required: false, description: "Momentum beta" },
        ],
        source_package_id: "pkg_1",
        enabled: true,
      },
    ],
  },
  hardware: { ...createDefaultHardware(), fleet: "research", shape: "v6e-8", pods: 1 },
  tracking: createDefaultTracking(),
  environment: {},
  secret_mounts: { HF_TOKEN: "secret://hf_token" },
  labels: {},
  content_sha256: "a".repeat(64),
  created_at: "2026-11-30T12:00:00Z",
};

const SAMPLE_REVISIONS: WorkflowRevisionSummary[] = [
  {
    version: 1,
    author: "alice",
    change_note: "Initial fork from base",
    content_sha256: "1".repeat(64),
    created_at: "2026-11-30T10:00:00Z",
    packages_count: 1,
    hooks_count: 1,
  },
  {
    version: 2,
    author: "alice",
    change_note: "Bump ns_steps to 5",
    content_sha256: "a".repeat(64),
    created_at: "2026-11-30T12:00:00Z",
    packages_count: 1,
    hooks_count: 1,
  },
];

const SAMPLE_DIFF: WorkflowDiffResponse = {
  left_label: "v1",
  right_label: "v2",
  packages_diff: [
    {
      id: "pkg_1",
      label: "muon-opt",
      kind: "changed",
      before: { ref: "1111111" },
      after: { ref: "9f2a1b4" },
      changed_fields: ["ref"],
    },
  ],
  hooks_diff: [
    {
      id: "hook_1",
      label: "Muon Optimizer",
      target: "register_optimizer",
      kind: "changed",
      before: { inputs: { ns_steps: 3 } },
      after: { inputs: { ns_steps: 5 } },
      input_changes: [{ name: "ns_steps", kind: "changed", before: 3, after: 5 }],
    },
  ],
  semantic_changes: [
    { category: "trainer", path: "trainer.learning_rate", kind: "changed", before: 1e-6, after: 2e-6 },
  ],
  yaml_unified_diff: "--- v1\n+++ v2\n@@ -1,2 +1,2 @@\n-learning_rate: 1e-6\n+learning_rate: 2e-6\n",
};

const SAMPLE_DETAIL: WorkflowDetailResponse = {
  workflow: SAMPLE_WORKFLOW,
  latest_revision: SAMPLE_REVISION,
  can_manage: true,
  fork_parent: { id: "wf_base_00", name: "grpo-qwen3", owner: "bob", version: 2, viewable: true },
  forks: [{ id: "wf_child_02", name: "qwen3-muon-v2", owner: "carol", forked_from_version: 2, latest_version: 1 }],
  recent_launches: [
    {
      launch: {
        id: "wfl_1",
        workflow_id: "wf_muon_01",
        workflow_version: 2,
        org_id: "acme",
        project_id: "research",
        launched_by: "alice",
        workload_id: "wl_101",
        fleet: "research",
        shape: "v6e-8",
        pods: 1,
        resolved_commit: "abcdef123456",
        overrides_summary: {},
        created_at: "2026-11-30T12:15:00Z",
      },
      workload_state: "running",
      workload_spend_usd: 12.5,
      workload_duration_seconds: 900,
      workload_cell_id: "cell-1",
      tracker_run_id: "run_101",
      tracker_run_status: "running",
      tracker_metrics: { loss: 0.42 },
    },
  ],
};

const SHAPES: AvailableShape[] = [
  {
    fleet: "research",
    pool: "research-v6e-8",
    shape: "v6e-8",
    capacityClass: "spot",
    region: "us-east5",
    zone: "us-east5-a",
  },
];

const menuLabels = (trigger: HTMLElement) => {
  fireEvent.click(trigger);
  return screen.getAllByRole("menuitem").map((item) => item.textContent);
};

function renderDetail(overrides: Partial<WorkflowDetailPageProps> = {}, detail = SAMPLE_DETAIL) {
  const props: WorkflowDetailPageProps = {
    workflowId: "wf_muon_01",
    onTabChange: vi.fn(),
    loadDetail: async () => detail,
    loadRevisions: async () => ({ workflow_id: "wf_muon_01", revisions: SAMPLE_REVISIONS }),
    loadRevision: async () => ({ workflow_id: "wf_muon_01", revision: detail.latest_revision }),
    loadLaunches: async () => ({ workflow_id: "wf_muon_01", launches: detail.recent_launches }),
    loadDiff: async () => SAMPLE_DIFF,
    renderWorkflow: vi.fn(),
    onPatchWorkflow: vi.fn(),
    onDeleteWorkflow: vi.fn(),
    onForkWorkflow: vi.fn(),
    onLaunchWorkflow: vi.fn(),
    loadShapes: async () => SHAPES,
    onBack: vi.fn(),
    onOpenWorkflow: vi.fn(),
    onOpenWorkload: vi.fn(),
    onEditInGraph: vi.fn(),
    canSubmit: true,
    ...overrides,
  };
  render(<WorkflowDetailPage {...props} />);
  return props;
}

function renderIndex(
  loadWorkflows: WorkflowsPageProps["loadWorkflows"],
  canSubmit = true,
  extra: Partial<WorkflowsPageProps> = {},
) {
  const create = vi.fn();
  render(
    <WorkflowsPage
      loadWorkflows={loadWorkflows}
      loadWorkflowDetail={vi.fn()}
      loadShapes={vi.fn()}
      onForkWorkflow={vi.fn()}
      onLaunchWorkflow={vi.fn()}
      onOpenWorkflow={vi.fn()}
      onCreateWorkflow={create}
      onEditWorkflow={vi.fn()}
      canSubmit={canSubmit}
      {...extra}
    />,
  );
  return create;
}

describe("Workflow index", () => {
  it("offers creation and archive access when the project has no active workflows", async () => {
    const create = renderIndex(async ({ include_archived }) =>
      include_archived ? { items: [{ ...SAMPLE_WORKFLOW, archived: true }], total: 1 } : { items: [], total: 0 },
    );
    await screen.findByText("Create a workflow");
    expect(screen.queryByLabelText("Search workflows")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "New workflow" }));
    expect(create).toHaveBeenCalledOnce();
    fireEvent.click(screen.getByLabelText("Include archived"));
    await screen.findByText(SAMPLE_WORKFLOW.name);
    expect(screen.queryByRole("button", { name: /^Launch/ })).toBeNull();
  });

  it("lists each workflow as one row with a Launch button, even when it was never launched", async () => {
    const served: WorkflowRecord = {
      ...SAMPLE_WORKFLOW,
      mode: "serve",
      trainer_type: null,
      actions: ["validate", "serve"],
      tags: [],
      launch_count: 0,
      latest_workload_state: null,
    };
    renderIndex(async () => ({ items: [served], total: 1 }));
    const row = await screen.findByTestId("workflow-card-wf_muon_01");
    expect(
      within(row.closest("table")!)
        .getAllByRole("columnheader")
        .map((th) => th.textContent),
    ).toEqual(["Name", "Type", "Model", "Last launch", "Owner", "Updated", "Actions"]);
    const cells = within(row)
      .getAllByRole("cell")
      .map((td) => td.textContent);
    expect(cells.slice(1, 5)).toEqual(["Serve", "Qwen3-8B", "Never", "alice"]);
    expect(within(row).getByRole("button", { name: `Launch ${served.name}` }).textContent).toBe("Launch");
    // Filters with nothing to choose from are not shown.
    expect(screen.queryByLabelText("Filter by trainer")).toBeNull();
    expect(screen.queryByLabelText("Filter by tag")).toBeNull();
    // Without a way to undo it, archiving is not offered.
    expect(menuLabels(within(row).getByRole("button", { name: /^More actions/ }))).toEqual(["Fork"]);
  });

  it("archives from the row menu, offers Undo, and unarchives", async () => {
    let archived = false;
    const onDeleteWorkflow = vi.fn(async (id: string) => {
      archived = true;
      return { workflow_id: id, archived: true, deleted: false };
    });
    const onPatchWorkflow = vi.fn(async () => {
      archived = false;
      return { workflow: SAMPLE_WORKFLOW, revision: SAMPLE_REVISION, created_new_revision: false };
    });
    renderIndex(
      async ({ include_archived }) => {
        const items = archived && !include_archived ? [] : [{ ...SAMPLE_WORKFLOW, archived, can_manage: true }];
        return { items, total: items.length };
      },
      true,
      { onDeleteWorkflow, onPatchWorkflow },
    );
    const more = { name: `More actions for ${SAMPLE_WORKFLOW.name}` };
    expect(menuLabels(await screen.findByRole("button", more))).toEqual(["Edit", "Fork", "Archive"]);
    fireEvent.click(screen.getByRole("menuitem", { name: "Archive" }));
    fireEvent.click(await screen.findByRole("button", { name: "Undo" }));
    await waitFor(() => expect(onPatchWorkflow).toHaveBeenCalledWith("wf_muon_01", { archived: false }));
    await screen.findByRole("button", more);
    expect(screen.queryByRole("button", { name: "Undo" })).toBeNull();

    archived = true;
    fireEvent.click(screen.getByLabelText("Include archived"));
    await screen.findByText("Archived");
    expect(menuLabels(screen.getByRole("button", more))).toEqual(["Edit", "Fork", "Unarchive"]);
    fireEvent.click(screen.getByRole("menuitem", { name: "Unarchive" }));
    await waitFor(() => expect(onPatchWorkflow).toHaveBeenCalledTimes(2));
  });

  it("distinguishes a failed request from a read-only project and supports retry", async () => {
    let offline = true;
    renderIndex(async () => {
      if (offline) throw new Error("Network unreachable");
      return { items: [], total: 0 };
    }, false);
    const retry = await screen.findByRole("button", { name: "Retry" });
    expect(screen.queryByText("No visible workflows")).toBeNull();
    offline = false;
    fireEvent.click(retry);
    await screen.findByText("No visible workflows");
    expect(screen.queryByRole("button", { name: "New workflow" })).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("keeps a selected tag and trainer removable after zero matches and clears the query", async () => {
    renderIndex(async ({ tag, trainer_type, q }) =>
      (tag && trainer_type) || q ? { items: [], total: 0 } : { items: [SAMPLE_WORKFLOW], total: 1 },
    );
    fireEvent.change(await screen.findByLabelText("Filter by tag"), { target: { value: "muon" } });
    await screen.findByText(SAMPLE_WORKFLOW.name);
    fireEvent.change(screen.getByLabelText("Filter by trainer"), { target: { value: "gspo" } });
    await screen.findByText("No matching workflows");
    expect((screen.getByLabelText("Filter by trainer") as HTMLSelectElement).value).toBe("gspo");
    expect((screen.getByLabelText("Filter by tag") as HTMLSelectElement).value).toBe("muon");
    fireEvent.change(screen.getByLabelText("Filter by tag"), { target: { value: "" } });
    await screen.findByText(SAMPLE_WORKFLOW.name);
    fireEvent.change(screen.getByLabelText("Search workflows"), { target: { value: "absent" } });
    await screen.findByText("No matching workflows");
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    await screen.findByText(SAMPLE_WORKFLOW.name);
    expect((screen.getByLabelText("Filter by trainer") as HTMLSelectElement).value).toBe("");
    expect((screen.getByLabelText("Search workflows") as HTMLInputElement).value).toBe("");
  });

  it("uses the server total, navigates both ways and resets the cursor on scope changes", async () => {
    renderIndex(async ({ cursor, scope }: WorkflowListOptions) => ({
      items: [
        { ...SAMPLE_WORKFLOW, name: (scope === "mine" ? "Mine" : "All") + (cursor === "more" ? " second" : " first") },
      ],
      total: 101,
      next_cursor: cursor ? null : "more",
    }));
    await screen.findByText("101 workflows");
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    await screen.findByText("All second");
    fireEvent.click(screen.getByRole("button", { name: "Previous" }));
    await screen.findByText("All first");
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    await screen.findByText("All second");
    fireEvent.click(screen.getByRole("button", { name: "Mine" }));
    await screen.findByText("Mine first");
  });
});

describe("Workflow detail", () => {
  it("shows settings as text in the read-only graph, without inputs or unchecked Ready marks", async () => {
    const revision: WorkflowRevisionRecord = {
      ...SAMPLE_REVISION,
      elarge_config: {
        ...SAMPLE_REVISION.elarge_config,
        sharding: { axis_dims: [1, 1, 1, 1, -1, 1], axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"] },
      },
    };
    renderDetail({}, { ...SAMPLE_DETAIL, latest_revision: revision });
    const graph = await screen.findByTestId("easydel-pipeline-graph");
    expect(graph.textContent).not.toContain("Ready");
    expect(screen.getByTestId("wf-node-model").textContent).toContain("Tensor parallel across all chips");
    const inspector = screen.getByLabelText("Read-only node inspector");
    for (const [node, text] of [
      ["code", "alice/muon-opt"],
      ["hooks", "ns_steps"],
      ["model", "Qwen/Qwen3-8B"],
      ["data", "No dataset sources."],
      ["train", "gspo"],
      ["stage2", "Benchmarks"],
      ["infra", "research/v6e-8"],
    ]) {
      fireEvent.click(screen.getByTestId(`wf-node-${node}`));
      expect(inspector.textContent).toContain(text);
      expect(inspector.querySelectorAll("input, select, textarea, button")).toHaveLength(0);
    }
  });

  it("has Launch, Edit and a menu, and one parent comparison", async () => {
    const props = renderDetail({ tab: "lineage" });
    const launch = await screen.findByRole("button", { name: "Launch v2" });
    const header = launch.parentElement!;
    expect(
      within(header)
        .getAllByRole("button")
        .map((b) => b.textContent || b.getAttribute("aria-label")),
    ).toEqual(["Launch v2", "Edit", "More workflow actions"]);
    expect(menuLabels(screen.getByRole("button", { name: "More workflow actions" }))).toEqual([
      "Fork",
      "Download YAML",
      "Archive",
    ]);
    const compare = screen
      .getAllByRole("button", { name: /parent/i })
      .filter((b) => /compare|diff/i.test(b.textContent!));
    expect(compare).toHaveLength(1);
    fireEvent.click(compare[0]);
    expect(props.onTabChange).toHaveBeenCalledWith("diff", { against: "fork_parent" });
  });

  it("stays on the page after archiving so it can be undone, and keeps Unarchive for later visits", async () => {
    const onDeleteWorkflow = vi.fn(async (id: string) => ({ workflow_id: id, archived: true, deleted: false }));
    const onPatchWorkflow = vi.fn(async () => ({
      workflow: SAMPLE_WORKFLOW,
      revision: SAMPLE_REVISION,
      created_new_revision: false,
    }));
    const props = renderDetail({ onDeleteWorkflow, onPatchWorkflow });
    fireEvent.click(await screen.findByRole("button", { name: "More workflow actions" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Archive" }));
    const undo = await screen.findByRole("button", { name: "Undo" });
    expect(onDeleteWorkflow).toHaveBeenCalledWith("wf_muon_01", false);
    expect(props.onBack).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Launch v2" })).toBeNull();
    await waitFor(() => expect((undo as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(undo);
    await screen.findByRole("button", { name: "Launch v2" });
    expect(onPatchWorkflow).toHaveBeenCalledWith("wf_muon_01", { archived: false });

    cleanup();
    const archived = { ...SAMPLE_DETAIL, workflow: { ...SAMPLE_WORKFLOW, archived: true } };
    renderDetail({ onPatchWorkflow }, archived);
    fireEvent.click(await screen.findByRole("button", { name: "Unarchive" }));
    await screen.findByRole("button", { name: "Launch v2" });

    cleanup();
    renderDetail({}, { ...archived, can_manage: false });
    await screen.findByText(/This workflow is archived/);
    expect(screen.queryByRole("button", { name: "Unarchive" })).toBeNull();
  });
});

describe("WorkflowsPage, WorkflowDetailPage, Lineage, Diff & Launch", () => {
  it("renders a workflow row and forks it from the row menu", async () => {
    const onOpenWorkflow = vi.fn();
    const onForkWorkflow = vi.fn(async () => ({
      workflow: { ...SAMPLE_WORKFLOW, id: "wf_forked", name: "qwen3-8b-muon-gspo-fork" },
      revision: SAMPLE_REVISION,
    }));

    render(
      <WorkflowsPage
        loadWorkflows={vi.fn(async () => ({ items: [SAMPLE_WORKFLOW], total: 1 }))}
        loadWorkflowDetail={vi.fn(async () => SAMPLE_DETAIL)}
        onForkWorkflow={onForkWorkflow}
        onLaunchWorkflow={vi.fn()}
        loadShapes={vi.fn(async () => SHAPES)}
        onOpenWorkflow={onOpenWorkflow}
        onCreateWorkflow={vi.fn()}
        onEditWorkflow={vi.fn()}
        canSubmit
      />,
    );

    const card = await screen.findByTestId("workflow-card-wf_muon_01");
    expect(card.textContent).toContain("qwen3-8b-muon-gspo");
    expect(card.textContent).toContain("Online RL (gspo)");
    expect(card.textContent).toContain("Running");

    fireEvent.click(within(card).getByRole("button", { name: /^More actions/ }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Fork" }));
    await waitFor(() => expect(onForkWorkflow).toHaveBeenCalledWith("wf_muon_01"));
    expect(onOpenWorkflow).toHaveBeenCalledWith("wf_forked");
  });

  it("renders WorkflowDetailPage visual graph, launches, lineage DAG, and semantic diff", async () => {
    const loadDiff = vi.fn(async () => SAMPLE_DIFF);
    let currentTab: "graph" | "launches" | "lineage" | "diff" | "config" = "graph";
    const { rerender } = render(
      <WorkflowDetailPage
        workflowId="wf_muon_01"
        tab={currentTab}
        onTabChange={(next) => {
          currentTab = next;
        }}
        loadDetail={vi.fn(async () => SAMPLE_DETAIL)}
        loadRevisions={vi.fn(async () => ({ workflow_id: "wf_muon_01", revisions: SAMPLE_REVISIONS }))}
        loadRevision={vi.fn(async () => ({ workflow_id: "wf_muon_01", revision: SAMPLE_REVISION }))}
        loadLaunches={vi.fn(async () => ({ workflow_id: "wf_muon_01", launches: SAMPLE_DETAIL.recent_launches }))}
        loadDiff={loadDiff}
        renderWorkflow={vi.fn(async () => ({
          yaml: "model:\n  name_or_path: Qwen/Qwen3-8B\n",
          launcher_python: "# generated python launcher\n",
          command: "python run_easydel_workflow.py",
          setup_summary: {},
          dependencies: [],
          tracking_env: {},
          warnings: [],
        }))}
        onPatchWorkflow={vi.fn()}
        onDeleteWorkflow={vi.fn()}
        onForkWorkflow={vi.fn()}
        onLaunchWorkflow={vi.fn()}
        loadShapes={vi.fn(async () => SHAPES)}
        onBack={vi.fn()}
        onOpenWorkflow={vi.fn()}
        onOpenWorkload={vi.fn()}
        onOpenRun={vi.fn()}
        onCompareRuns={vi.fn()}
        onEditInGraph={vi.fn()}
        canSubmit
      />,
    );

    await screen.findByTestId("easydel-pipeline-graph");
    expect(screen.getByTestId("wf-node-code").textContent).toContain("muon-opt");

    rerender(
      <WorkflowDetailPage
        workflowId="wf_muon_01"
        tab="lineage"
        onTabChange={vi.fn()}
        loadDetail={vi.fn(async () => SAMPLE_DETAIL)}
        loadRevisions={vi.fn(async () => ({ workflow_id: "wf_muon_01", revisions: SAMPLE_REVISIONS }))}
        loadRevision={vi.fn(async () => ({ workflow_id: "wf_muon_01", revision: SAMPLE_REVISION }))}
        loadLaunches={vi.fn(async () => ({ workflow_id: "wf_muon_01", launches: SAMPLE_DETAIL.recent_launches }))}
        loadDiff={loadDiff}
        renderWorkflow={vi.fn()}
        onPatchWorkflow={vi.fn()}
        onDeleteWorkflow={vi.fn()}
        onForkWorkflow={vi.fn()}
        onLaunchWorkflow={vi.fn()}
        loadShapes={vi.fn(async () => SHAPES)}
        onBack={vi.fn()}
        onOpenWorkflow={vi.fn()}
        onOpenWorkload={vi.fn()}
        onEditInGraph={vi.fn()}
        canSubmit
      />,
    );

    await screen.findByTestId("workflow-lineage-graph");
    await waitFor(() => expect(screen.getByTestId("workflow-diff-view").textContent).toContain("ns_steps"));
    expect(screen.getByTestId("workflow-diff-view").textContent).toContain("Repos and packages");
  });

  it("compares against the parent from the diff's From list and renders typed hook overrides in WorkflowRerunDrawer", async () => {
    const onSelectComparison = vi.fn();
    render(
      <>
        <WorkflowLineageGraph
          workflow={SAMPLE_WORKFLOW}
          revisions={SAMPLE_REVISIONS}
          forkParent={SAMPLE_DETAIL.fork_parent}
          forks={SAMPLE_DETAIL.forks}
          selection={{ fromVersion: 1, toVersion: 2 }}
          onSelectComparison={onSelectComparison}
        />
        <WorkflowDiffView
          diff={SAMPLE_DIFF}
          revisions={SAMPLE_REVISIONS}
          hasForkParent
          selection={{ fromVersion: 1, toVersion: 2 }}
          onChangeSelection={onSelectComparison}
        />
      </>,
    );

    fireEvent.change(screen.getByLabelText("Diff from version"), { target: { value: "parent" } });
    expect(onSelectComparison).toHaveBeenLastCalledWith({ against: "fork_parent" });
    fireEvent.change(screen.getByLabelText("Diff from version"), { target: { value: "2" } });
    expect(onSelectComparison).toHaveBeenLastCalledWith({ fromVersion: 2, toVersion: 2 });

    const onLaunch = vi.fn(async () => ({
      launch: SAMPLE_DETAIL.recent_launches[0].launch,
      workload: { id: "wl_new" },
    }));
    render(
      <WorkflowRerunDrawer
        open
        workflow={SAMPLE_WORKFLOW}
        revision={SAMPLE_REVISION}
        revisions={SAMPLE_REVISIONS}
        shapes={SHAPES}
        onClose={vi.fn()}
        onLaunch={onLaunch}
      />,
    );

    const nsInput = screen.getByLabelText("Muon Optimizer ns_steps") as HTMLInputElement;
    expect(nsInput.value).toBe("5");
    fireEvent.change(nsInput, { target: { value: "7" } });
    fireEvent.click(screen.getByRole("button", { name: "Launch v2" }));

    await waitFor(() => expect(onLaunch).toHaveBeenCalledTimes(1));
    expect(onLaunch).toHaveBeenCalledWith(
      expect.objectContaining({
        version: 2,
        fleet: "research",
        shape: "v6e-8",
        hook_inputs_overrides: { hook_1: { ns_steps: 7 } },
      }),
    );
  });

  it("loads older revision hooks in WorkflowRerunDrawer and omits unchanged hook defaults on launch", async () => {
    const v1Revision: WorkflowRevisionRecord = {
      ...SAMPLE_REVISION,
      version: 1,
      runtime: {
        ...createDefaultRuntime(),
        python_hooks: [
          {
            id: "hook_legacy",
            label: "Legacy Optimizer",
            target: "register_optimizer",
            entrypoint: "legacy_opt:make",
            invoke_mode: "call",
            inputs: { lr_scale: 2 },
            input_schema: [
              { name: "lr_scale", value_type: "int", default: 2, required: false, description: "Scale factor" },
            ],
            enabled: true,
          },
        ],
      },
    };
    const loadRevision = vi.fn(async (version: number) => ({
      workflow_id: SAMPLE_WORKFLOW.id,
      revision: version === 1 ? v1Revision : SAMPLE_REVISION,
    }));
    const onLaunch = vi.fn(async (input: WorkflowLaunchRequest) => ({
      launch: { ...SAMPLE_DETAIL.recent_launches[0].launch, workflow_version: input.version ?? 1 },
      workload: { id: "wl_v1" },
    }));

    render(
      <WorkflowRerunDrawer
        open
        workflow={SAMPLE_WORKFLOW}
        revision={SAMPLE_REVISION}
        revisions={SAMPLE_REVISIONS}
        loadRevision={loadRevision}
        shapes={SHAPES}
        onClose={vi.fn()}
        onLaunch={onLaunch}
      />,
    );

    fireEvent.change(screen.getByLabelText("Launch revision"), { target: { value: "1" } });
    await waitFor(() => expect(loadRevision).toHaveBeenCalledWith(1, expect.any(AbortSignal)));

    const legacyInput = (await screen.findByLabelText("Legacy Optimizer lr_scale")) as HTMLInputElement;
    expect(legacyInput.value).toBe("2");
    expect(screen.queryByLabelText("Muon Optimizer ns_steps")).toBeNull();

    // Launching without modifying inputs omits hook_inputs_overrides completely
    fireEvent.click(screen.getByRole("button", { name: "Launch v1" }));
    await waitFor(() => expect(onLaunch).toHaveBeenCalledTimes(1));
    expect(onLaunch.mock.calls[0][0]).not.toHaveProperty("hook_inputs_overrides");
    expect(onLaunch.mock.calls[0][0]).toMatchObject({ version: 1 });
  });

  it("edits json hook inputs as text, blocks launch while invalid and treats empty as the default", async () => {
    const jsonRevision: WorkflowRevisionRecord = {
      ...SAMPLE_REVISION,
      runtime: {
        ...createDefaultRuntime(),
        python_hooks: [
          {
            id: "hook_json",
            label: "Sched",
            target: "pre_init",
            entrypoint: "sched:setup",
            invoke_mode: "call",
            inputs: { cfg: { lr: 0.001 } },
            input_schema: [{ name: "cfg", value_type: "json", default: null, required: false, description: "" }],
            enabled: true,
          },
        ],
      },
    };
    const onLaunch = vi.fn(async () => ({
      launch: SAMPLE_DETAIL.recent_launches[0].launch,
      workload: { id: "wl_json" },
    }));
    render(
      <WorkflowRerunDrawer
        open
        workflow={SAMPLE_WORKFLOW}
        revision={jsonRevision}
        revisions={SAMPLE_REVISIONS}
        shapes={SHAPES}
        onClose={vi.fn()}
        onLaunch={onLaunch}
      />,
    );

    const area = screen.getByLabelText("Sched cfg") as HTMLTextAreaElement;
    expect(area.tagName).toBe("TEXTAREA");
    expect(area.value).toBe(JSON.stringify({ lr: 0.001 }, null, 2));
    const launch = screen.getByRole("button", { name: "Launch v2" }) as HTMLButtonElement;

    fireEvent.change(area, { target: { value: "{lr: 1}" } });
    expect(area.getAttribute("aria-invalid")).toBe("true");
    expect(screen.getByText(/^Not valid JSON: .+Use double quotes for keys and strings/)).toBeTruthy();
    expect(launch.disabled).toBe(true);

    fireEvent.change(area, { target: { value: "" } });
    expect(area.getAttribute("aria-invalid")).toBeNull();
    expect(launch.disabled).toBe(false);
    fireEvent.click(launch);
    await waitFor(() => expect(onLaunch).toHaveBeenCalledTimes(1));
    expect(onLaunch.mock.calls[0]).toBeDefined();
    expect((onLaunch.mock.calls[0] as unknown[])[0]).not.toHaveProperty("hook_inputs_overrides");
  });

  it("does not request fork_parent diff on open for a v1 workflow whose fork parent is not viewable", async () => {
    const privateParentDetail: WorkflowDetailResponse = {
      ...SAMPLE_DETAIL,
      workflow: { ...SAMPLE_WORKFLOW, latest_version: 1 },
      latest_revision: { ...SAMPLE_REVISION, version: 1 },
      fork_parent: { id: "wf_private_parent", name: null, owner: null, version: 1, viewable: false },
    };
    const loadDiff = vi.fn(async () => SAMPLE_DIFF);

    render(
      <WorkflowDetailPage
        workflowId="wf_muon_01"
        tab="lineage"
        onTabChange={vi.fn()}
        loadDetail={vi.fn(async () => privateParentDetail)}
        loadRevisions={vi.fn(async () => ({ workflow_id: "wf_muon_01", revisions: [SAMPLE_REVISIONS[0]] }))}
        loadRevision={vi.fn(async () => ({ workflow_id: "wf_muon_01", revision: privateParentDetail.latest_revision }))}
        loadLaunches={vi.fn(async () => ({ workflow_id: "wf_muon_01", launches: [] }))}
        loadDiff={loadDiff}
        renderWorkflow={vi.fn()}
        onPatchWorkflow={vi.fn()}
        onDeleteWorkflow={vi.fn()}
        onForkWorkflow={vi.fn()}
        onLaunchWorkflow={vi.fn()}
        loadShapes={vi.fn(async () => SHAPES)}
        onBack={vi.fn()}
        onOpenWorkflow={vi.fn()}
        onOpenWorkload={vi.fn()}
        onEditInGraph={vi.fn()}
        canSubmit
      />,
    );

    await waitFor(() => expect(loadDiff).toHaveBeenCalledTimes(1));
    expect(loadDiff).toHaveBeenCalledWith("wf_muon_01", { from_version: 1, to_version: 1 }, expect.any(AbortSignal));
  });

  it("gates Edit on wf.can_manage rather than canSubmit on WorkflowsPage", async () => {
    const managedWf: WorkflowRecord = { ...SAMPLE_WORKFLOW, id: "wf_mine", name: "mine-wf", can_manage: true };
    const readonlyTeamWf: WorkflowRecord = {
      ...SAMPLE_WORKFLOW,
      id: "wf_other",
      name: "other-wf",
      owner: "bob",
      can_manage: false,
    };

    render(
      <WorkflowsPage
        loadWorkflows={vi.fn(async () => ({ items: [managedWf, readonlyTeamWf], total: 2 }))}
        loadWorkflowDetail={vi.fn(async () => SAMPLE_DETAIL)}
        onForkWorkflow={vi.fn()}
        onLaunchWorkflow={vi.fn()}
        loadShapes={vi.fn(async () => SHAPES)}
        onOpenWorkflow={vi.fn()}
        onCreateWorkflow={vi.fn()}
        onEditWorkflow={vi.fn()}
        canSubmit
      />,
    );

    const mineCard = await screen.findByTestId("workflow-card-wf_mine");
    const otherCard = await screen.findByTestId("workflow-card-wf_other");
    const mineMenu = within(mineCard).getByRole("button", { name: /^More actions/ });
    expect(menuLabels(mineMenu)).toEqual(["Edit", "Fork"]);
    fireEvent.click(mineMenu);
    expect(menuLabels(within(otherCard).getByRole("button", { name: /^More actions/ }))).toEqual(["Fork"]);
    expect(within(otherCard).getByRole("button", { name: "Launch other-wf" })).toBeTruthy();
  });
});
