// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { getMockRun, mockExperiments, mockRuns } from "../api/mockData";
import type { RunCompletion, RunDetail, RunSeriesOptions, RunSummary, TrackingValue } from "../types";
import { RunCompletions } from "./RunCompletions";
import { RunDetailPage } from "./RunDetailPage";
import { RunsPage } from "./RunsPage";

vi.mock("../components/LineChart", () => ({
  LineChart: ({ series }: { series: { key: string } }) => <div role="img" aria-label={`${series.key} chart`} />,
}));
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const manyRuns = (count: number): RunSummary[] =>
  Array.from({ length: count }, (_, i) => ({ ...mockRuns[2], run_id: `run-${i}`, name: `run ${i}` }));

const detailProps = (run: RunDetail) => ({
  runId: run.run_id,
  loadRun: async () => run,
  loadSeries: async () => ({ run_id: run.run_id, x: "step", series: [] }),
  onBack: () => {},
  onOpenWorkload: () => {},
});

describe("Runs list limit", () => {
  it("says when the list stops at the 200 most recent runs, with no dead button", async () => {
    render(<RunsPage loadRuns={async () => manyRuns(200)} onOpenRun={() => {}} />);
    await screen.findByRole("button", { name: "run 0" });
    expect(screen.getByText(/Showing the 200 most recent runs/)).toBeDefined();
    expect(screen.queryByRole("button", { name: "Load older" })).toBeNull();
  });

  it("loads older runs, retries after a failure, and drops the note once every run is loaded", async () => {
    const loadRuns = vi.fn(async () => manyRuns(200));
    const loadRunsUpTo = vi
      .fn<(limit: number, signal: AbortSignal) => Promise<RunSummary[]>>()
      .mockResolvedValueOnce(manyRuns(200))
      .mockRejectedValueOnce(new Error("timeout"))
      .mockResolvedValue(manyRuns(203));
    render(<RunsPage loadRuns={loadRuns} loadRunsUpTo={loadRunsUpTo} onOpenRun={() => {}} />);
    // Text queries: role queries over hundreds of rows take seconds in jsdom.
    fireEvent.click(await screen.findByText("Load older"));
    await screen.findByText(/Refresh failed; showing last loaded runs/);
    expect(loadRunsUpTo).toHaveBeenLastCalledWith(400, expect.any(AbortSignal));
    fireEvent.click(screen.getByText("Load older"));
    await screen.findByText("run 202");
    expect(loadRunsUpTo).toHaveBeenCalledTimes(3);
    expect(screen.queryByText(/most recent runs/)).toBeNull();
    expect(loadRuns).not.toHaveBeenCalled();
  });

  it("stops offering older runs at the server's maximum", async () => {
    const loadRunsUpTo = async (limit: number) => manyRuns(limit);
    render(<RunsPage loadRuns={async () => []} loadRunsUpTo={loadRunsUpTo} onOpenRun={() => {}} />);
    for (const loaded of [400, 600, 800, 1000]) {
      fireEvent.click(await screen.findByText("Load older"));
      await screen.findByText(new RegExp(`Showing the ${loaded.toLocaleString()} most recent runs`));
    }
    expect(screen.queryByText("Load older")).toBeNull();
  }, 30_000);
});

describe("Runs list filters and empty state", () => {
  it("replaces the filters with a copyable snippet when the project has no runs", async () => {
    render(<RunsPage loadRuns={async () => []} onOpenRun={() => {}} projectId="rl" />);
    expect(await screen.findByRole("heading", { name: "No runs yet" })).toBeDefined();
    expect(screen.getByText(/eyvan\.track\.start\("my-first-run", project="rl"\)/)).toBeDefined();
    expect(screen.getByRole("button", { name: "Copy Python snippet" })).toBeDefined();
    expect(screen.queryByRole("searchbox")).toBeNull();
    expect(screen.queryByRole("combobox")).toBeNull();
    expect(screen.queryByText("0 of 0")).toBeNull();
  });

  it("groups stopped statuses in the filter and toggles running runs in one click", async () => {
    const statuses = ["cancelled", "killed", "aborted", "running", "failed"] as const;
    const runs = statuses.map((status) => ({ ...mockRuns[2], run_id: status, name: `job ${status}`, status }));
    render(<RunsPage loadRuns={async () => runs} onOpenRun={() => {}} />);
    const filter = await screen.findByRole("combobox", { name: "Run status" });
    expect(
      within(filter)
        .getAllByRole("option")
        .map((o) => o.textContent),
    ).toEqual(["All statuses", "Running", "Finished", "Failed", "Stopped", "Not reporting"]);
    fireEvent.change(filter, { target: { value: "stopped" } });
    const table = screen.getByRole("table");
    for (const label of ["Cancelled", "Killed", "Aborted"]) expect(within(table).getByText(label)).toBeDefined();
    expect(within(table).queryByText("job failed")).toBeNull();

    const running = screen.getByRole("button", { name: "Running (1)" });
    fireEvent.click(running);
    expect(running.getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByRole("button", { name: "job running" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "job killed" })).toBeNull();
    fireEvent.click(running);
    expect(screen.getByRole("button", { name: "job killed" })).toBeDefined();
  });
});

describe("Run detail tells the truth", () => {
  it("stops saying Live when a refresh fails and says how old the data is", async () => {
    const run = getMockRun("pong-seed-3")!;
    const loadRun = vi.fn().mockResolvedValueOnce(run).mockRejectedValue(new Error("timeout"));
    const view = render(<RunDetailPage {...detailProps(run)} loadRun={loadRun} refreshRevision={0} />);
    expect(await screen.findByText(/^Live/)).toBeDefined();
    view.rerender(<RunDetailPage {...detailProps(run)} loadRun={loadRun} refreshRevision={1} />);
    await waitFor(() => expect(loadRun).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(screen.queryByText(/^Live/)).toBeNull());
    expect(screen.getByText(/Showing data from \d{2}:\d{2}/)).toBeDefined();
  });

  it("uses the run's status only for a latest attempt with no final status", async () => {
    const run = getMockRun("pong-seed-3")!;
    run.attempt_list[0].status = null;
    render(<RunDetailPage {...detailProps(run)} />);
    const rows = within(await screen.findByRole("table"))
      .getAllByRole("row")
      .slice(1);
    expect(rows.map((row) => within(row).getAllByRole("cell")[3].textContent)).toEqual([
      "Not reporting",
      "Aborted",
      "Running",
    ]);
  });

  it("shows the experiment's own metric first and guesses nothing without one", async () => {
    const run = getMockRun("grpo-math")!;
    const view = render(<RunDetailPage {...detailProps(run)} loadExperiments={async () => mockExperiments} />);
    const metric = await screen.findByTestId("run-main-metric");
    expect(metric.textContent).toBe("reward/mean0.71");
    expect(metric.parentElement?.firstElementChild).toBe(metric);
    view.unmount();
    render(
      <RunDetailPage
        {...detailProps(run)}
        loadExperiments={async () => mockExperiments.map((e) => ({ ...e, metric_key: null }))}
      />,
    );
    await screen.findByText("GRPO Math Reasoning");
    expect(screen.queryByTestId("run-main-metric")).toBeNull();
  });

  it("shows the experiment once and changes it on request", async () => {
    const run = getMockRun("grpo-math")!;
    const onUpdateRunSharing = vi.fn(async () => ({
      org_id: run.org_id,
      project_id: run.project_id,
      run_id: run.run_id,
      owner: "bob",
      visibility: "team" as const,
      shared_with: [],
      experiment_id: "exp-pong-speedrun",
      pinned: false,
      updated_at: "2026-07-10T10:00:00Z",
      updated_by: "bob",
    }));
    render(
      <RunDetailPage
        {...detailProps(run)}
        loadExperiments={async () => mockExperiments}
        onUpdateRunSharing={onUpdateRunSharing}
      />,
    );
    const change = await screen.findByRole("button", { name: "Change experiment" });
    expect(screen.getAllByText("GRPO Math Reasoning")).toHaveLength(1);
    expect(screen.queryByRole("combobox", { name: "Linked experiment" })).toBeNull();
    fireEvent.click(change);
    fireEvent.change(screen.getByRole("combobox", { name: "Linked experiment" }), {
      target: { value: "exp-pong-speedrun" },
    });
    await waitFor(() =>
      expect(onUpdateRunSharing).toHaveBeenCalledWith("grpo-math", { experiment_id: "exp-pong-speedrun" }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Done changing experiment" }));
    expect(await screen.findByText("Atari Pong Speedrun")).toBeDefined();
  });

  it("warns about dropped records above the charts, and only when there are some", async () => {
    const run = getMockRun("grpo-math")!;
    const view = render(<RunDetailPage {...detailProps(run)} />);
    const warning = await screen.findByText("2 records dropped. Charts may have gaps.");
    expect(screen.getByText("2 logged too fast")).toBeDefined();
    const filter = screen.getByRole("searchbox", { name: "Filter metrics" });
    expect(warning.compareDocumentPosition(filter) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    view.unmount();
    run.stats.dropped.rate = 0;
    render(<RunDetailPage {...detailProps(run)} />);
    await screen.findByRole("searchbox", { name: "Filter metrics" });
    expect(screen.queryByText(/dropped\. Charts/)).toBeNull();
  });

  it("puts single charts in one grid and shows rank and non-finite counts only when there is a problem", async () => {
    const run = getMockRun("grpo-math")!;
    const loadSeries = async (_id: string, options: RunSeriesOptions) => ({
      run_id: run.run_id,
      x: "step",
      series: options.keys.map((key) => ({
        key,
        rank: 0,
        points: [[1, 0.5, 0.5, 0.5]] as Array<[number, number, number, number]>,
        downsampled: false,
        total: 1,
        nonfinite: key === "policy/kl" ? 3 : 0,
        attempts: [],
        replayed: [],
      })),
    });
    const view = render(<RunDetailPage {...detailProps(run)} loadSeries={loadSeries} />);
    await screen.findByRole("img", { name: "policy/kl chart" });
    expect(view.container.querySelectorAll("[data-group-id]")).toHaveLength(1);
    expect(view.container.querySelectorAll(".run-chart-cell")).toHaveLength(4);
    expect(screen.getAllByText(/non-finite/i)).toHaveLength(1);
    expect(screen.getByText("3 non-finite values logged and not drawn.")).toBeDefined();
    expect(screen.queryByText(/^Rank/)).toBeNull();
    expect(screen.queryByText("raw")).toBeNull();
  });

  it("opens Config second in the tabs, through the route callback", async () => {
    const run = getMockRun("grpo-math")!;
    const onTabChange = vi.fn();
    const view = render(<RunDetailPage {...detailProps(run)} onTabChange={onTabChange} />);
    const config = await screen.findByRole("tab", { name: "Config" });
    expect(screen.getAllByRole("tab")[1]).toBe(config);
    fireEvent.click(config);
    expect(onTabChange).toHaveBeenCalledExactlyOnceWith("config");
    view.rerender(<RunDetailPage {...detailProps(run)} onTabChange={onTabChange} tab="config" />);
    expect(screen.getByRole("tab", { name: "Config" }).getAttribute("aria-selected")).toBe("true");
    expect(screen.getByText("math-7b")).toBeDefined();
  });
});

describe("Completion responses table", () => {
  const group = (rewards: TrackingValue[]): RunCompletion => ({
    id: "g1",
    group: "math",
    step: 5,
    t: 1000,
    prompt: "What is 6 x 7?",
    answer: null,
    policy_version: 5,
    k: rewards.length,
    mean_reward: 0.5,
    std_reward: 0.5,
    pass_rate: 0.5,
    zero_variance: false,
    mean_tokens: 10,
    truncated: 0,
    attempt: 1,
    rank: 0,
    replayed: false,
    responses: rewards.map((reward, i) => ({
      text: `${"word ".repeat(80)}END_${i + 1}`,
      rewards: {},
      reward,
      advantage: 0,
      tokens: 10,
      kl: null,
      truncated: false,
    })),
  });
  const renderGroup = (g: RunCompletion) =>
    render(
      <RunCompletions
        run={getMockRun("grpo-math")!}
        loadCompletions={async () => ({ groups: [g], total: 1, steps: [5] })}
        loadCompletion={async () => g}
        loadCompletionStats={async () => ({ steps: [] })}
        revision={0}
        onRetry={() => {}}
      />,
    );

  it("lists each response once and opens it in place from the row or its button", async () => {
    renderGroup(group([1, 0]));
    const toggle = await screen.findByRole("button", { name: "Expand response 1" });
    const table = screen.getByRole("table", { name: "Responses" });
    expect(within(table).getAllByRole("row")).toHaveLength(3);
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(toggle);
    expect(within(table).getAllByRole("row")).toHaveLength(4);
    expect(table.querySelector(".completion-response")?.textContent).toContain("END_1");
    fireEvent.click(screen.getByRole("button", { name: "Collapse response 1" }).closest("tr")!);
    expect(within(table).getAllByRole("row")).toHaveLength(3);
  });

  it("says Reward > 0 instead of Pass and gives non-finite rewards their own filter", async () => {
    renderGroup(group([1, 0, "nan"]));
    expect(await screen.findByRole("button", { name: "Reward > 0 (1)" })).toBeDefined();
    expect(screen.getByRole("button", { name: "Reward ≤ 0 (1)" })).toBeDefined();
    expect(screen.queryByText(/\bpass\b/i)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Non-finite (1)" }));
    expect(screen.getByRole("button", { name: "Expand response 3" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Expand response 1" })).toBeNull();
  });
});
