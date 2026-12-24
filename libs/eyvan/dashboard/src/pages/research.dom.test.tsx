// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { ReactElement } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { EyvanApiClient } from "../api/client";
import * as Oidc from "../auth/oidc";
import { parseRoute, routeHash } from "../routing";
import type { ResearchPlan, ResearchPlanSummary } from "../types";
import { ResearchPage, ResearchPlanPage } from "./ResearchPage";

const SUMMARY: ResearchPlanSummary = {
  id: "rp_0123456789abcdef",
  title: "lr sweep",
  subject: "alice",
  org_id: "acme",
  project_id: "r",
  state: "running",
  iterate: false,
  payer: "project_workload_budget",
  iteration_payer: null,
  provider_id: null,
  model: null,
  current_round: 0,
  jobs_planned: 2,
  budget: { max_jobs: 2, max_chip_hours: 1, max_wall_seconds: 600, max_rounds: null },
  spent: { chip_hours: 0.5, jobs_submitted: 1, rounds: 0 },
  stop_reason: null,
  approved_at: "2026-10-28T10:01:00+00:00",
  approved_by: "alice",
  started_at: "2026-10-28T10:01:05+00:00",
  finished_at: null,
  created_at: "2026-10-28T10:00:00+00:00",
  updated_at: "2026-10-28T10:02:00+00:00",
};

const DOCUMENT: ResearchPlan = {
  ...SUMMARY,
  goal: "find the best learning rate",
  jobs: [
    {
      index: 0,
      name: "lr-a",
      round: 0,
      spec: {},
      state: "running",
      workload_id: "wl_a",
      submitted_at: SUMMARY.started_at,
    },
    { index: 1, name: "lr-b", round: 0, spec: {}, state: "not_submitted" },
  ],
  workload_ids: ["wl_a"],
  remaining: { jobs: 1, chip_hours: 0.5 },
  notes: [
    { t: "2026-10-28T10:00:00+00:00", kind: "proposed", text: "alice proposed 2 job(s)" },
    { t: "2026-10-28T10:01:00+00:00", kind: "approved", text: "approved by alice" },
  ],
};

const PROPOSED: ResearchPlan = {
  ...DOCUMENT,
  state: "proposed",
  approved_at: null,
  approved_by: null,
  started_at: null,
  workload_ids: [],
  jobs: [
    { index: 0, name: "lr-a", round: 0, state: "not_submitted", spec: { command: ["python", "train one.py"] } },
    {
      index: 1,
      name: "lr-b",
      round: 0,
      state: "not_submitted",
      spec: { execution: { kind: "command", command: "python second.py" } },
    },
  ],
};

const review = () => screen.getByRole("checkbox", { name: /I reviewed/i });
const approveButton = () => screen.getByRole("button", { name: "Approve" });

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

type DetailProps = Parameters<typeof ResearchPlanPage>[0];

function renderDetail(overrides: Partial<DetailProps> = {}) {
  const props: DetailProps & { rerender?: (ui: ReactElement) => void } = {
    planId: DOCUMENT.id,
    loadPlan: vi.fn(async () => DOCUMENT),
    onBack: vi.fn(),
    onOpenWorkload: vi.fn(),
    approve: vi.fn(async () => ({ ...DOCUMENT, state: "approved" as const })),
    stop: vi.fn(async () => ({ ...DOCUMENT, state: "stopping" as const })),
    currentSubject: "alice",
    canAdminister: false,
    ...overrides,
  };
  const view = render(<ResearchPlanPage {...props} />);
  props.rerender = view.rerender;
  return props;
}

function rerenderDetail(props: ReturnType<typeof renderDetail>, overrides: Partial<DetailProps>) {
  const { rerender, ...rest } = props;
  rerender?.(<ResearchPlanPage {...rest} {...overrides} />);
}

const heading = () => document.querySelector(".research-heading [data-testid=research-state]")?.textContent;

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((done, fail) => {
    resolve = done;
    reject = fail;
  });
  return { promise, resolve, reject };
}

describe("research routes", () => {
  it("round trips the list and an encoded plan id", () => {
    expect(parseRoute("#/research")).toEqual({ section: "research" });
    const route = { section: "research", planId: "rp_0123456789abcdef" } as const;
    expect(routeHash(route)).toBe("#/research/rp_0123456789abcdef");
    expect(parseRoute(routeHash(route))).toEqual(route);
    expect(parseRoute("#/research/%E0%A4%A")).toEqual({ section: "research" });
  });
});

describe("ResearchPage", () => {
  it("opens a plan from its row, recovers from empty filters and offers planning", async () => {
    const onOpenPlan = vi.fn();
    const onPlanWithAssistant = vi.fn();
    render(
      <ResearchPage
        loadPlans={async () => [SUMMARY]}
        onOpenPlan={onOpenPlan}
        onPlanWithAssistant={onPlanWithAssistant}
      />,
    );
    const owner = await screen.findByText("alice");
    expect(screen.queryByRole("columnheader", { name: "Round" })).toBeNull();
    fireEvent.click(owner);
    expect(onOpenPlan).toHaveBeenCalledWith(SUMMARY.id);
    fireEvent.change(screen.getByLabelText("Filter research plans"), { target: { value: "nothing" } });
    expect(screen.getByText("No matching plans")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(screen.getByText(SUMMARY.title)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Plan with assistant" }));
    expect(onPlanWithAssistant).toHaveBeenCalledTimes(1);
  });

  it("lists plans with state, owner, jobs and spend, and opens one", async () => {
    const onOpenPlan = vi.fn();
    render(<ResearchPage loadPlans={async () => [SUMMARY]} onOpenPlan={onOpenPlan} />);
    const row = (await screen.findByRole("button", { name: "lr sweep" })).closest("tr") as HTMLElement;
    expect(within(row).getByTestId("research-state").textContent).toBe("running");
    expect(row.textContent).toContain("alice");
    expect(row.textContent).toContain("1 / 2");
    expect(row.textContent).toContain("0.5 / 1");
    fireEvent.click(within(row).getByRole("button", { name: "lr sweep" }));
    expect(onOpenPlan).toHaveBeenCalledWith(SUMMARY.id);
  });

  it("distinguishes measured and committed spend in the list without inventing remaining budget", async () => {
    const accounted = {
      ...SUMMARY,
      budget: { ...SUMMARY.budget, max_cost_usd: 10 },
      spent: { ...SUMMARY.spent, reserved_chip_hours: 0.25, reserved_cost_usd: 3, settled_cost_usd: 4 },
    };
    render(<ResearchPage loadPlans={async () => [accounted]} onOpenPlan={() => undefined} />);
    const row = (await screen.findByRole("button", { name: SUMMARY.title })).closest("tr");
    expect(row?.textContent).toContain("Measured 0.5 / 1");
    expect(row?.textContent).toContain("Reserved 0.25");
    expect(row?.textContent).toContain("Committed 0.75");
    expect(row?.textContent).toContain("Remaining unknown");
    expect(row?.textContent).toContain("Ceiling $10.00");
    expect(row?.textContent).toContain("Committed $7.00");
  });

  it("says when there are no plans, and shows a load failure with retry", async () => {
    render(<ResearchPage loadPlans={async () => []} onOpenPlan={() => undefined} />);
    expect(await screen.findByText("No research plans yet")).toBeTruthy();
    cleanup();

    const loadPlans = vi
      .fn<(signal: AbortSignal) => Promise<ResearchPlanSummary[]>>()
      .mockRejectedValueOnce(new Error("Eyvan API request failed with 500"))
      .mockResolvedValue([SUMMARY]);
    render(<ResearchPage loadPlans={loadPlans} onOpenPlan={() => undefined} />);
    expect((await screen.findByRole("alert")).textContent).toContain("failed with 500");
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByRole("button", { name: "lr sweep" })).toBeTruthy();
  });
});

describe("ResearchPlanPage", () => {
  const project = { org_id: "acme", project_id: "r" };
  const evidencePlan = {
    ...DOCUMENT,
    workload_ids: ["wl_b", "wl_a"],
    jobs: [{ ...DOCUMENT.jobs[1], workload_id: "wl_b", state: "succeeded", is_evaluation: true }, DOCUMENT.jobs[0]],
  };
  const run = (run_id: string, workload_id: string | null) => ({ ...project, run_id, workload_id });
  const evaluations = (tracker_run_id: string | null, workload_id = "wl_b") => ({
    items: [{ workload_id, tracker_run_id }],
    total: 1,
  });

  it("skips conflicting ordinary runs and uses the evaluation binding, not the first listed attempt", async () => {
    const loadRuns = vi.fn(async () => [
      { ...run("foreign", "wl_a"), project_id: "other" },
      { ...run("conflicting", "wl_a"), workload_conflict: true },
      run("wl_b", null),
      run("https://private", "wl_b"),
      run("stale", "wl_b"),
      run("run_b", "wl_b"),
      run("run_a", "wl_a"),
      run("older", "wl_a"),
    ]);
    const loadEvaluations = vi.fn(async () => evaluations("run_b"));
    const props = renderDetail({
      loadPlan: async () => evidencePlan,
      project,
      loadRuns,
      loadEvaluations,
      onOpenRun: vi.fn(),
      onCompareRuns: vi.fn(),
      onOpenEvaluation: vi.fn(),
    });
    fireEvent.click(await screen.findByRole("button", { name: "Compare with trial 0" }));
    expect(props.onCompareRuns).toHaveBeenCalledWith(["run_a", "run_b"]);
    fireEvent.click(screen.getByRole("button", { name: "Run run_b" }));
    fireEvent.click(screen.getByRole("button", { name: "Evaluation results" }));
    expect(props.onOpenRun).toHaveBeenCalledWith("run_b");
    expect(props.onOpenEvaluation).toHaveBeenCalledWith("wl_b");
    expect(loadRuns).toHaveBeenCalledTimes(1);
    expect(loadEvaluations).toHaveBeenCalledTimes(1);
    expect(document.body.textContent).not.toMatch(/foreign|private|older|Run wl_b|conflicting|stale/);
    rerenderDetail(props, { project: { ...project, org_id: "elsewhere" } });
    expect(screen.queryByRole("button", { name: "Run run_b" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Evaluation results" })).toBeNull();
    expect(loadRuns).toHaveBeenCalledTimes(1);
    expect(loadEvaluations).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["unconfigured", undefined],
    ["missing", async () => ({ items: [], total: 0 })],
    ["unbound", async () => evaluations(null)],
    ["another workload", async () => evaluations("stale", "wl_other")],
    ["another run", async () => evaluations("run_a")],
    ["conflicting run", async () => evaluations("conflict")],
    ["ambiguous", async () => ({ items: [...evaluations("stale").items, ...evaluations(null).items], total: 2 })],
    ["failed", async () => Promise.reject(new Error("private"))],
  ] as const)("keeps only results navigation for an evaluation with %s binding", async (_, loadEvaluations) => {
    const props = renderDetail({
      loadPlan: async () => evidencePlan,
      project,
      loadRuns: async () => [
        run("run_a", "wl_a"),
        run("stale", "wl_b"),
        { ...run("conflict", "wl_b"), workload_conflict: true },
      ],
      loadEvaluations,
      onOpenRun: vi.fn(),
      onCompareRuns: vi.fn(),
      onOpenEvaluation: vi.fn(),
    });
    await screen.findByRole("button", { name: "Run run_a" });
    expect(screen.getAllByRole("button", { name: /^Run / })).toHaveLength(1);
    expect(screen.queryByRole("button", { name: "Compare with trial 0" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Evaluation results" }));
    expect(props.onOpenEvaluation).toHaveBeenCalledWith("wl_b");
    expect(document.body.textContent).not.toContain("private");
  });

  it("clears stale bindings on refresh, including an evaluation baseline, and ignores late replies", async () => {
    const late = deferred<ReturnType<typeof evaluations>>();
    const loadEvaluations = vi
      .fn()
      .mockResolvedValueOnce(evaluations("run_b"))
      .mockReturnValueOnce(late.promise)
      .mockRejectedValue(new Error("private"));
    const props = renderDetail({
      loadPlan: async () => ({
        ...evidencePlan,
        jobs: evidencePlan.jobs.map((job) => ({ ...job, index: 1 - job.index })),
      }),
      project,
      loadRuns: async () => [run("run_b", "wl_b"), run("run_a", "wl_a")],
      loadEvaluations,
      onOpenRun: vi.fn(),
      onCompareRuns: vi.fn(),
      onOpenEvaluation: vi.fn(),
    });
    await screen.findByRole("button", { name: "Compare with trial 0" });
    rerenderDetail(props, { refreshRevision: 1 });
    expect(screen.queryByRole("button", { name: "Run run_b" })).toBeNull();
    await waitFor(() => expect(loadEvaluations).toHaveBeenCalledTimes(2));
    rerenderDetail(props, { refreshRevision: 2 });
    await waitFor(() => expect(loadEvaluations).toHaveBeenCalledTimes(3));
    await act(async () => late.resolve(evaluations("run_b")));
    expect(screen.getByRole("button", { name: "Run run_a" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Run run_b" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Compare with trial 0" })).toBeNull();
    expect(screen.getByRole("button", { name: "Evaluation results" })).toBeTruthy();
  });

  it("keeps evaluation results independent of tracker failure and never invents a baseline", async () => {
    const loadRuns = vi
      .fn()
      .mockResolvedValueOnce([run("only", "wl_b"), { ...run("conflict", "wl_a"), workload_conflict: true }])
      .mockRejectedValue(new Error("private"));
    const props = renderDetail({
      loadPlan: async () => evidencePlan,
      project,
      loadRuns,
      loadEvaluations: async () => evaluations("only"),
      onOpenRun: vi.fn(),
      onCompareRuns: vi.fn(),
      onOpenEvaluation: vi.fn(),
    });
    await screen.findByRole("button", { name: "Run only" });
    expect(screen.queryByRole("button", { name: "Compare with trial 0" })).toBeNull();
    rerenderDetail(props, { refreshRevision: 1 });
    await screen.findByText(/Tracking unavailable/);
    expect(screen.queryByRole("button", { name: "Run only" })).toBeNull();
    expect(document.body.textContent).not.toContain("private");
    expect(screen.getByRole("button", { name: "Evaluation results" })).toBeTruthy();
  });

  it.each([DOCUMENT, evidencePlan])("skips evaluation reads without a candidate ($workload_ids)", async (plan) => {
    const loadEvaluations = vi.fn();
    renderDetail({
      project,
      loadPlan: async () => plan,
      loadRuns: async () => [run("run_a", "wl_a"), { ...run("conflict", "wl_b"), workload_conflict: true }],
      loadEvaluations,
      onOpenRun: vi.fn(),
    });
    await screen.findByRole("button", { name: "Run run_a" });
    expect(loadEvaluations).not.toHaveBeenCalled();
  });

  it("skips tracking for proposed plans and plans outside the selected project", async () => {
    const loadRuns = vi.fn();
    const props = renderDetail({ project, loadRuns, onOpenRun: vi.fn(), loadPlan: async () => PROPOSED });
    await screen.findByRole("region", { name: "Execution review" });
    rerenderDetail(props, {
      project: { ...project, project_id: "other" },
      loadPlan: async () => DOCUMENT,
      refreshRevision: 1,
    });
    await screen.findByRole("button", { name: "wl_a" });
    expect(loadRuns).not.toHaveBeenCalled();
  });

  it("shows jobs with workload links, spend against budget and notes", async () => {
    const props = renderDetail();
    const jobs = await screen.findAllByTestId("research-job");
    expect(jobs).toHaveLength(2);
    expect(jobs[0].textContent).toContain("lr-a");
    expect(jobs[0].textContent).toContain("Running");
    expect(jobs[1].textContent).toContain("not submitted");
    fireEvent.click(within(jobs[0]).getByRole("button", { name: "wl_a" }));
    expect(props.onOpenWorkload).toHaveBeenCalledWith("wl_a");

    const spend = screen.getByRole("region", { name: "Spend against budget" });
    expect(within(spend).getByRole("progressbar", { name: "Jobs used" }).getAttribute("aria-valuenow")).toBe("50");
    expect(within(spend).getByRole("progressbar", { name: "Chip-hours measured" }).getAttribute("aria-valuenow")).toBe(
      "50",
    );
    expect(spend.textContent).toContain("1 of 2 submitted");
    expect(spend.textContent).toContain("of 10 min");
    // No round limit was set, so no rounds meter.
    expect(within(spend).queryByRole("progressbar", { name: "Rounds used" })).toBeNull();

    const notes = screen.getByRole("region", { name: "Notes" });
    expect(notes.textContent).toContain("alice proposed 2 job(s)");
    expect(notes.textContent).toContain("approved by alice");
    expect(screen.getByText("find the best learning rate")).toBeTruthy();
  });

  it("shows server-reported remaining budget and committed overruns even while running", async () => {
    renderDetail({
      loadPlan: async () => ({
        ...DOCUMENT,
        budget: { ...DOCUMENT.budget, max_cost_usd: 10 },
        spent: { ...DOCUMENT.spent, reserved_chip_hours: 0.75, settled_cost_usd: 9, reserved_cost_usd: 2.25 },
        remaining: { ...DOCUMENT.remaining, chip_hours: 0, cost_usd: 0 },
      }),
    });
    const chips = await screen.findByRole("group", { name: "Chip-hour accounting" });
    expect(chips.textContent).toContain("Measured0.5 of 1 chip-hour");
    expect(chips.textContent).toContain("Reserved0.75");
    expect(chips.textContent).toContain("Committed1.25");
    expect(chips.textContent).toContain("Remaining0");
    expect(chips.textContent).toContain("Commitment overrun: 0.25 chip-hours");
    expect(within(chips).getByRole("progressbar", { name: "Chip-hours committed" }).getAttribute("aria-valuenow")).toBe(
      "100",
    );
    const cost = screen.getByRole("group", { name: "Cost accounting (USD)" });
    expect(cost.textContent).toContain("Ceiling$10.00");
    expect(cost.textContent).toContain("Settled$9.00");
    expect(cost.textContent).toContain("Reserved$2.25");
    expect(cost.textContent).toContain("Committed$11.25");
    expect(cost.textContent).toContain("Remaining$0.00");
    expect(cost.textContent).toContain("Commitment overrun: $1.25");
  });

  it("uses REST commitments and distinguishes them from measured overshoot", async () => {
    renderDetail({
      loadPlan: async () => ({
        ...DOCUMENT,
        budget: { ...DOCUMENT.budget, max_cost_usd: 10 },
        spent: {
          ...DOCUMENT.spent,
          chip_hours: 1.125,
          reserved_chip_hours: 0.125,
          reserved_cost_usd: 2,
          settled_cost_usd: 0,
        },
        committed: { chip_hours: 1.25, cost_usd: 2.25 },
        remaining: { ...DOCUMENT.remaining, chip_hours: 0, cost_usd: 7.75 },
        measured_overshoot: { chip_hours: 0.125, settled_cost_usd: 0 },
      }),
    });
    const chips = await screen.findByRole("group", { name: "Chip-hour accounting" });
    expect(chips.textContent).toContain("Committed1.25");
    expect(chips.textContent).toContain("Measured overshoot0.125");
    const cost = screen.getByRole("group", { name: "Cost accounting (USD)" });
    expect(cost.textContent).toContain("Committed$2.25");
    expect(cost.textContent).toContain("Remaining$7.75");
    expect(cost.textContent).toContain("Settled cost overshoot$0.00");
  });

  it("keeps missing spend unknown, distinguishes zero from an unset ceiling, and trusts recorded remaining values", async () => {
    const accounted = {
      ...DOCUMENT,
      budget: { ...DOCUMENT.budget, max_cost_usd: 10 },
      spent: { ...DOCUMENT.spent, reserved_chip_hours: 0, settled_cost_usd: 0 },
      remaining: { ...DOCUMENT.remaining, chip_hours: 0.375 },
    };
    renderDetail({ loadPlan: async () => accounted });
    const chips = await screen.findByRole("group", { name: "Chip-hour accounting" });
    expect(chips.textContent).toContain("Reserved0");
    expect(chips.textContent).toContain("Remaining0.375");
    const cost = screen.getByRole("group", { name: "Cost accounting (USD)" });
    expect(cost.textContent).toContain("Settled$0.00");
    expect(cost.textContent).toContain("Reservedunknown");
    expect(cost.textContent).toContain("Committedunknown");
    expect(cost.textContent).toContain("Remainingunknown");

    cleanup();
    renderDetail({ loadPlan: async () => ({ ...DOCUMENT, budget: { ...DOCUMENT.budget, max_cost_usd: null } }) });
    expect((await screen.findByRole("group", { name: "Cost accounting (USD)" })).textContent).toContain(
      "CeilingNot set",
    );
    cleanup();
    renderDetail();
    expect((await screen.findByRole("group", { name: "Cost accounting (USD)" })).textContent).toContain(
      "Ceilingunknown",
    );
    expect(screen.getByRole("group", { name: "Chip-hour accounting" }).textContent).toContain("Reservedunknown");
  });

  it("reports a measured overrun as a lower bound when reservations are unknown", async () => {
    renderDetail({ loadPlan: async () => ({ ...DOCUMENT, spent: { ...DOCUMENT.spent, chip_hours: 1.25 } }) });
    const chips = await screen.findByRole("group", { name: "Chip-hour accounting" });
    expect(chips.textContent).toContain("Committedunknown");
    expect(chips.textContent).toContain("Overrun: at least 0.25 chip-hours");
  });

  it("does not present partial USD accounting as a total or headroom when prices are missing", async () => {
    renderDetail({
      loadPlan: async () => ({
        ...DOCUMENT,
        budget: { ...DOCUMENT.budget, max_cost_usd: 10 },
        spent: { ...DOCUMENT.spent, settled_cost_usd: 0, reserved_cost_usd: 2, price_coverage_complete: false },
        remaining: { ...DOCUMENT.remaining, cost_usd: 8 },
      }),
    });
    const cost = await screen.findByRole("group", { name: "Cost accounting (USD)" });
    expect(cost.textContent).toContain("Some prices are missing");
    expect(cost.textContent).toContain("Ceiling$10.00");
    expect(cost.textContent).toContain("Settledunknown");
    expect(cost.textContent).toContain("Reservedat least $2.00");
    expect(cost.textContent).toContain("Committedat least $2.00");
    expect(cost.textContent).toContain("Remainingunknown");
    expect(within(cost).getByRole("progressbar").getAttribute("aria-valuetext")).toBe("unknown");
  });

  it("shows the approved iteration scope and only recorded final losses with trial provenance", async () => {
    const iterative = {
      ...DOCUMENT,
      iterate: true,
      provider_id: "prov_team",
      model: "team/research-model",
      base_url: "https://private.example.test/v1",
      api_key: "private-token",
      jobs: [
        { ...DOCUMENT.jobs[0], round: 1, loss: { final: 0, points: [[10, 0.25]] } },
        { ...DOCUMENT.jobs[1], loss: { final: null, points: [[10, 0.123456]] } },
      ],
    };
    renderDetail({ loadPlan: async () => iterative });
    const scope = await screen.findByRole("region", { name: "Iteration authorization" });
    expect(scope.textContent).toContain("acme/r");
    expect(scope.textContent).toContain("by alice");
    expect(scope.textContent).toContain("prov_team");
    expect(scope.textContent).toContain("team/research-model");
    const jobs = screen.getByRole("region", { name: "Jobs" });
    expect(jobs.textContent).toContain("0 scored trials");
    expect(jobs.textContent).toMatch(/review and deployment are not automatic/i);
    expect(within(jobs).getByRole("columnheader", { name: "Objective score" })).toBeTruthy();
    const trials = within(jobs).getAllByTestId("research-job");
    expect(within(trials[0]).getByRole("button", { name: "wl_a" })).toBeTruthy();
    expect(trials[0].querySelector('[data-label="Round"]')?.textContent).toBe("1");
    expect(trials[0].querySelector('[data-label="Objective score"]')?.textContent).toContain("Recorded final loss: 0");
    expect(trials[1].querySelector('[data-label="Objective score"]')?.textContent).toBe("No score recorded");
    expect(jobs.textContent).not.toContain("0.123456");
    expect(document.body.innerHTML).not.toMatch(/private\.example\.test|private-token/);
  });

  it("shows the configured objective, stop reason, score provenance and safe comparisons with trial zero", async () => {
    const plan = {
      ...DOCUMENT,
      state: "finished" as const,
      stop_reason: "target_reached",
      objective: {
        metric: "eval_accuracy" as const,
        direction: "max" as const,
        target: 0,
        plateau_rounds: 2,
        min_delta: 0.001,
      },
      jobs: [
        {
          ...DOCUMENT.jobs[0],
          state: "succeeded",
          spec: {
            backend_options: {
              research_dataset: { variant: "clean", revision: "v1", split: "train" },
              hyperparameters: { learning_rate: 0.001, seed: 0 },
            },
          },
          score: { job_index: 0, value: 0, source: "progress_report" as const, step: 0, rank: 0, attempt: 2 },
        },
        {
          ...DOCUMENT.jobs[1],
          round: 1,
          spec: {
            backend_options: {
              research_dataset: { variant: "clean", revision: "v2", split: "validation" },
              hyperparameters: { learning_rate: 0.01, seed: 0, api_key: "private-token", ignored_numeric: 937241 },
              api_key: "another-private-token",
            },
            command: ["https://private.example.test/v1"],
          },
        },
        { ...DOCUMENT.jobs[1], index: 2, name: "admitted-trial", state: "admitted", workload_id: "wl_c" },
        { ...DOCUMENT.jobs[1], index: 3, name: "pending-trial", state: "pending", workload_id: "wl_d" },
      ],
    };
    renderDetail({ loadPlan: async () => plan });
    const objective = await screen.findByRole("region", { name: "Objective" });
    expect(objective.textContent).toContain("Maximize evaluation accuracy");
    expect(objective.textContent).toContain("Target0");
    expect(objective.textContent).toContain("Plateau2 rounds");
    expect(objective.textContent).toContain("Minimum improvement0.001");
    expect(screen.getByText("Target reached")).toBeTruthy();
    const jobs = screen.getByRole("region", { name: "Jobs" });
    const [baseline, proposed, admitted, pending] = within(jobs).getAllByTestId("research-job");
    expect(baseline.querySelector('[data-label="Objective score"] strong')?.textContent).toBe("0");
    expect(baseline.textContent).toContain("Progress report, attempt 2, step 0, rank 0");
    expect(baseline.textContent).toContain("Baseline (trial 0)");
    expect(proposed.textContent).toContain("Proposed, not submitted");
    expect(proposed.textContent).toContain("No score recorded");
    expect(proposed.textContent).toContain("clean, v2, validation");
    expect(proposed.textContent).toContain("Learning rate: 0.001 → 0.01");
    expect(proposed.textContent).not.toContain("Seed:");
    expect(admitted.textContent).toContain("Admitted");
    expect(pending.textContent).toContain("Queued");
    expect(within(jobs).queryByRole("button", { name: "Inspect spec" })).toBeNull();
    expect(document.body.innerHTML).not.toMatch(/private\.example\.test|private-token|937241/);
  });

  it("uses training-log score provenance without inventing steps, ranks or an explicit objective", async () => {
    renderDetail({
      loadPlan: async () => ({
        ...DOCUMENT,
        objective: null,
        jobs: [
          {
            ...DOCUMENT.jobs[0],
            state: "succeeded",
            score: { job_index: 0, value: 0.42, source: "training_log", attempt: 1, step: null, rank: null },
          },
        ],
      }),
    });
    expect((await screen.findByRole("region", { name: "Objective" })).textContent).toContain("No explicit objective");
    const score = (await screen.findByTestId("research-job")).querySelector('[data-label="Objective score"]');
    expect(score?.textContent).toContain("0.42");
    expect(score?.textContent).toContain("Training log, attempt 1");
    expect(score?.textContent).not.toMatch(/step|rank/i);
  });

  it("does not imply a proposed iteration was approved or guess a provider or model", async () => {
    renderDetail({
      loadPlan: async () => ({
        ...DOCUMENT,
        iterate: true,
        iteration_payer: "configured_provider_account",
        state: "proposed",
        approved_at: null,
        approved_by: null,
      }),
    });
    const scope = await screen.findByRole("region", { name: "Iteration authorization" });
    expect(scope.textContent).toContain("No approval recorded");
    expect(screen.getByText(/Workloads: project workload budget/).textContent).toContain(
      "Iteration calls: configured provider account",
    );
    expect(within(scope).getAllByText("Not recorded")).toHaveLength(2);
    expect(screen.getByText(/Nothing runs until you approve/)).toBeTruthy();
    expect(screen.getByRole("region", { name: "Jobs" }).textContent).toContain("0 scored trials");
  });

  it("stops a running plan after confirmation and shows the new state", async () => {
    const props = renderDetail();
    await screen.findAllByTestId("research-job");
    expect(screen.queryByRole("button", { name: "Approve" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    expect(props.stop).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Confirm stop" }));
    await waitFor(() => expect(screen.getAllByTestId("research-state")[0].textContent).toBe("stopping"));
    expect(props.stop).toHaveBeenCalledWith(DOCUMENT.id);
  });

  it("replaces a reviewed proposal with only the stop receipt even when a refresh races withdrawal", async () => {
    const response = deferred<{ id: string; state: "stopped" }>();
    const slow = deferred<ResearchPlan>();
    const loadPlan = vi.fn<DetailProps["loadPlan"]>().mockResolvedValueOnce(PROPOSED).mockReturnValue(slow.promise);
    const props = renderDetail({ loadPlan, stop: () => response.promise });
    await screen.findAllByTestId("research-job");
    fireEvent.click(review());
    fireEvent.click(screen.getByRole("button", { name: "Withdraw" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm withdraw" }));
    rerenderDetail(props, { refreshRevision: 1 });
    await act(async () => response.resolve({ id: PROPOSED.id, state: "stopped" }));
    expect(screen.getByTestId("research-state").textContent).toBe("stopped");
    expect(document.body.textContent).toContain(PROPOSED.id);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.queryByRole("checkbox")).toBeNull();
    expect(screen.queryByRole("button", { name: /confirm|approve|withdraw|stop/i })).toBeNull();
    expect(document.body.textContent).not.toMatch(/lr sweep|alice|train one|budget|acme/i);
    await act(async () => slow.resolve(PROPOSED));
    expect(screen.getByTestId("research-state").textContent).toBe("stopped");
    expect(screen.queryByTestId("research-job")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "All plans" }));
    expect(props.onBack).toHaveBeenCalledOnce();
  });

  it("only treats an id/state response as a receipt from Stop, not from a failed detail read", async () => {
    const client = new EyvanApiClient("/api/v1", false);
    const receipt = { id: DOCUMENT.id, state: "stopping" };
    const fetch = vi.spyOn(globalThis, "fetch").mockImplementation(async () => Response.json(receipt));
    renderDetail({ stop: client.stopResearchPlan });
    fireEvent.click(await screen.findByRole("button", { name: "Stop" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm stop" }));
    await screen.findByText(/Stop receipt/);
    expect(fetch).toHaveBeenCalledOnce();
    expect(document.body.textContent).not.toMatch(/lr sweep|alice|budget|acme|wl_a/i);
    cleanup();
    renderDetail({ loadPlan: client.getResearchPlan });
    expect((await screen.findByRole("alert")).textContent).toContain("unavailable");
    expect(screen.queryByText(/Stop receipt/)).toBeNull();
  });

  it("reviews structured setup sources and their constraints as literal, non-interactive text", async () => {
    const script = "#!/bin/bash\necho '<img src=x>'\u202e\n";
    const url = "https://example.org/scripts/bootstrap-v1.sh";
    const sha256 = "a".repeat(64);
    const jobs = [
      {
        ...PROPOSED.jobs[0],
        spec: { execution: { kind: "command", command: "train" }, setup: { script, args: ["--variant", "data v2"] } },
      },
      {
        ...PROPOSED.jobs[1],
        spec: { execution: { kind: "command", command: "train" }, setup: { url, sha256, args: ["--offline"] } },
      },
    ];
    renderDetail({ loadPlan: async () => ({ ...PROPOSED, jobs }) });
    const details = await screen.findByRole("region", { name: "Execution review" });
    expect(details.textContent).toContain(JSON.stringify(script).replace("\u202e", "\\u202e"));
    expect(details.textContent).toContain('"--variant"');
    expect(details.textContent).toContain('"data v2"');
    expect(details.textContent).toContain('"--offline"');
    expect(details.textContent).toContain(url);
    expect(details.textContent).toContain(sha256);
    expect(details.querySelector("img, a")).toBeNull();
    fireEvent.click(review());
    expect(approveButton().hasAttribute("disabled")).toBe(false);
  });

  it.each([
    { command: "curl -u alice:private-value https://example.org" },
    { command: "curl '-u' 'alice:private-value' https://example.org" },
    { command: ["curl", "-u", "alice:private-value"] },
    { command: ["curl", "--cookie", "session=private-value"] },
    { command: ["curl", "--user"], args: ["alice:private-value"] },
    { execution: { command: "curl", args: ["--user", "alice:private-value"] } },
    { command: "curl", argv: ["-H", "Cookie: private-value"] },
    { command: "curl https://example.org?session=private-value" },
  ])("withholds credential-bearing main commands and blocks approval %#", async (spec) => {
    const jobs = [{ ...PROPOSED.jobs[0], spec }, PROPOSED.jobs[1]];
    const props = renderDetail({ loadPlan: async () => ({ ...PROPOSED, jobs }) });
    await screen.findByRole("region", { name: "Execution review" });
    expect(document.body.innerHTML.includes("private-value")).toBe(false);
    expect(screen.queryByRole("checkbox")).toBeNull();
    expect(approveButton().hasAttribute("disabled")).toBe(true);
    expect(props.approve).not.toHaveBeenCalled();
  });

  it("blocks unsupported, redacted and credential-bearing setup without showing the payload", async () => {
    for (const setup of [
      {},
      ["private-command"],
      { script: "   " },
      { script: "run", url: "https://example.org/setup.sh" },
      { script: "run", extra: "private-option" },
      { script: "run", args: ["--api-key", "private-value"] },
      { script: "run", args: ["--token", "private-value"] },
      { script: "run", args: ["--env", "HF_TOKEN=private-value"] },
      { script: "run", args: ["--variant", { value: "private-name" }] },
      { script: "run", args: ["[REDACTED]"] },
      { script: "run", timeout_seconds: "private-timeout" },
      { script: "run", sha256: "private-digest" },
      { script: "export HF_TOKEN=private-token" },
      { script: "curl -u alice:private-pass https://example.org" },
      { script: "echo [REDACTED]" },
      { script: "echo ********" },
      { script: "echo ••••••" },
      { url: "javascript:private-code" },
      { url: "https://alice:private-pass@example.org/setup" },
      { url: "https://example.org/setup?key=private-value" },
      { url: "https://example.org/setup#private-token" },
      { url: "https://example.org/token/private-token/setup" },
      { url: "https://example.org/%5Bredacted%5D" },
    ]) {
      const jobs = [{ ...PROPOSED.jobs[0], spec: { command: "train", setup } }, PROPOSED.jobs[1]];
      const props = renderDetail({ loadPlan: async () => ({ ...PROPOSED, jobs }) });
      await screen.findByRole("region", { name: "Execution review" });
      expect(document.body.innerHTML).not.toMatch(/private-/);
      expect(screen.queryByRole("checkbox")).toBeNull();
      expect(approveButton().hasAttribute("disabled")).toBe(true);
      expect(props.approve).not.toHaveBeenCalled();
      cleanup();
    }
  });

  it("shows exact execution, access, iteration authority and all caps before enabling approval", async () => {
    const plan: ResearchPlan = {
      ...PROPOSED,
      iterate: true,
      provider_id: "prov_team",
      model: "team/research-model",
      iteration_payer: "configured_provider_account",
      budget: { max_jobs: 4, max_chip_hours: 1.0123, max_wall_seconds: 601, max_cost_usd: 2.345, max_rounds: 3 },
      jobs: [
        PROPOSED.jobs[0],
        {
          ...PROPOSED.jobs[1],
          spec: {
            execution: {
              kind: "command",
              command: "python second.py --label '<img src=x>'\u202e",
              setup: "pip install ./lib",
            },
            environment: { HF_TOKEN: "private-token", OTHER: "hidden-value" },
            secret_mounts: { DATA_TOKEN: "gcp-secret://lab/reader/7", METRICS: "file:///run/secrets/metrics" },
            required_executor: "eyvan-native",
            capacity_class: "spot",
            allowed_regions: ["us-east5"],
            mounts: [{ source: "gs://bucket/train", target: "/mnt/data", read_only: true }],
            workspace: { uri: "gs://ws/a.tar.gz", sha256: "abc", password: "private-password" },
            named_assets: ["weights-v4"],
            dependencies: ["wl_previous"],
            checkpoint_output_uri: "gs://out/ckpt",
            checkpoint_hook: "python save.py",
            cross_region_transfer_policy: "allow",
            backend_options: { research_dataset: { variant: "clean", revision: "v7" }, api_key: "private-key" },
            gang: { replicas: 8, per_replica: { tpu: 4 } },
          },
        },
      ],
    };
    const props = renderDetail({ loadPlan: async () => plan });
    const details = await screen.findByRole("region", { name: "Execution review" });
    for (const text of [
      "train one.py",
      "second.py",
      "<img src=x>",
      "\\u202e",
      "pip install ./lib",
      "HF_TOKEN",
      "OTHER",
      "DATA_TOKEN",
      "gcp-secret://lab/reader/7",
      "file:///run/secrets/metrics",
      "eyvan-native",
      "spot",
      "us-east5",
      "gs://bucket/train",
      "/mnt/data",
      "read_only",
      "gs://ws/a.tar.gz",
      "abc",
      "weights-v4",
      "wl_previous",
      "gs://out/ckpt",
      "python save.py",
      "allow",
      "clean",
      "v7",
      "replicas",
      "tpu",
      "4 jobs",
      "1.0123",
      "601",
      "$2.345",
      "3 rounds",
      "alice",
      "acme/r",
      "project workload budget",
      "configured provider account",
      "prov_team",
      "team/research-model",
      "further jobs",
    ])
      expect(details.textContent).toContain(text);
    expect(details.querySelector("img")).toBeNull();
    expect(document.body.innerHTML).not.toMatch(/private-|hidden-value|\u202e/);
    expect(approveButton().hasAttribute("disabled")).toBe(true);
    fireEvent.click(approveButton());
    expect(screen.queryByRole("button", { name: "Confirm approve" })).toBeNull();
    fireEvent.click(review());
    expect(approveButton().hasAttribute("disabled")).toBe(false);
    fireEvent.click(review());
    expect(approveButton().hasAttribute("disabled")).toBe(true);
    expect(props.approve).not.toHaveBeenCalled();
  });

  it("withholds approval when a command contains credentials or a job description is incomplete", async () => {
    for (const jobs of [
      PROPOSED.jobs.slice(0, 1),
      DOCUMENT.jobs,
      [{ ...PROPOSED.jobs[0], spec: { command: ["run", "--api-key", "private-key"] } }, PROPOSED.jobs[1]],
      [{ ...PROPOSED.jobs[0], spec: { command: "curl https://alice:private-password@example.org" } }, PROPOSED.jobs[1]],
      [{ ...PROPOSED.jobs[0], spec: { command: "run", secret_mounts: { BAD: "private-secret" } } }, PROPOSED.jobs[1]],
      ...["file:///run/../private-key", "gcp-secret://p/name?key=private-value", "secret://private-unknown"].map(
        (ref) => [{ ...PROPOSED.jobs[0], spec: { command: "run", secret_mounts: { BAD: ref } } }, PROPOSED.jobs[1]],
      ),
      [
        { ...PROPOSED.jobs[0], spec: { command: "run", mounts: [{ unseen_source: "private-source" }] } },
        PROPOSED.jobs[1],
      ],
      [
        {
          ...PROPOSED.jobs[0],
          spec: { command: "run", workspace: { uri: "gs://data?a=1&X-Goog-Signature=private-signature" } },
        },
        PROPOSED.jobs[1],
      ],
    ]) {
      const props = renderDetail({ loadPlan: async () => ({ ...PROPOSED, jobs }) });
      await screen.findByRole("region", { name: "Execution review" });
      expect(screen.queryByRole("checkbox", { name: /I reviewed/i })).toBeNull();
      expect(document.body.innerHTML).not.toMatch(/private-/);
      expect(approveButton().hasAttribute("disabled")).toBe(true);
      expect(props.approve).not.toHaveBeenCalled();
      cleanup();
    }
  });

  it("revokes confirmation while refreshing and rejects a different plan from the server", async () => {
    const pending = deferred<ResearchPlan>();
    const loadPlan = vi
      .fn<DetailProps["loadPlan"]>()
      .mockResolvedValueOnce(PROPOSED)
      .mockReturnValueOnce(pending.promise);
    const props = renderDetail({ loadPlan });
    await screen.findAllByTestId("research-job");
    fireEvent.click(review());
    fireEvent.click(approveButton());
    rerenderDetail(props, { refreshRevision: 1 });
    expect(screen.queryByRole("button", { name: "Confirm approve" })).toBeNull();
    await act(async () => pending.resolve({ ...PROPOSED, id: "another" }));
    expect((await screen.findByRole("alert")).textContent).toContain("does not match");
    expect(approveButton().hasAttribute("disabled")).toBe(true);
    expect(props.approve).not.toHaveBeenCalled();
  });

  it("keeps approval locked during submission, even if the review is toggled", async () => {
    const pending = deferred<ResearchPlan>();
    const props = renderDetail({ loadPlan: async () => PROPOSED, approve: vi.fn(() => pending.promise) });
    await screen.findAllByTestId("research-job");
    fireEvent.click(review());
    fireEvent.click(approveButton());
    fireEvent.click(screen.getByRole("button", { name: "Confirm approve" }));
    expect(review().hasAttribute("disabled")).toBe(true);
    expect(screen.queryByRole("button", { name: "Approve" })).toBeNull();
    expect(props.approve).toHaveBeenCalledOnce();
    await act(async () => pending.resolve({ ...PROPOSED, state: "approved" }));
  });

  it("discards review and pending confirmation on a changed spec, plan or owner", async () => {
    const props = renderDetail({ loadPlan: async () => PROPOSED });
    await screen.findAllByTestId("research-job");
    fireEvent.click(review());
    fireEvent.click(approveButton());
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Confirm approve" }));
    const changed = {
      ...PROPOSED,
      jobs: [{ ...PROPOSED.jobs[0], spec: { command: "new-command" } }, PROPOSED.jobs[1]],
    };
    rerenderDetail(props, { loadPlan: async () => changed });
    await waitFor(() =>
      expect(screen.getByRole("region", { name: "Execution review" }).textContent).toContain("new-command"),
    );
    expect(screen.queryByRole("button", { name: "Confirm approve" })).toBeNull();
    expect(approveButton().hasAttribute("disabled")).toBe(true);
    fireEvent.click(review());
    fireEvent.click(approveButton());
    const next = deferred<ResearchPlan>();
    const nextProps = { planId: "rp_b", loadPlan: () => next.promise };
    rerenderDetail(props, nextProps);
    expect(screen.queryByRole("button", { name: "Confirm approve" })).toBeNull();
    await act(async () => next.resolve({ ...changed, id: "rp_b" }));
    expect(approveButton().hasAttribute("disabled")).toBe(true);
    fireEvent.click(review());
    fireEvent.click(approveButton());
    rerenderDetail(props, { ...nextProps, currentSubject: undefined });
    expect(screen.queryByRole("button", { name: "Confirm approve" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Approve" })).toBeNull();
    expect(props.approve).not.toHaveBeenCalled();
  });

  it("approves a proposed plan as its owner, and shows a refusal", async () => {
    const proposed = PROPOSED;
    const approve = vi
      .fn<(id: string) => Promise<ResearchPlan>>()
      .mockRejectedValueOnce(new Error("Eyvan API request failed with 403: may not submit"))
      .mockResolvedValueOnce({ ...proposed, state: "approved" });
    renderDetail({ loadPlan: async () => proposed, approve });
    await screen.findAllByTestId("research-job");
    expect(screen.getByText(/Workloads: project workload budget/).textContent).not.toContain("Iteration calls");
    expect(screen.getByText(/Nothing runs until you approve/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Stop" })).toBeNull();
    fireEvent.click(review());
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm approve" }));
    expect((await screen.findByRole("alert")).textContent).toContain("may not submit");
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm approve" }));
    await waitFor(() => expect(screen.getAllByTestId("research-state")[0].textContent).toBe("approved"));
    expect(approve).toHaveBeenCalledTimes(2);
  });

  it("lets a fleet admin stop someone else's plan but not approve it", async () => {
    const proposed = { ...DOCUMENT, state: "proposed" as const };
    renderDetail({ loadPlan: async () => proposed, currentSubject: "root", canAdminister: true });
    await screen.findAllByTestId("research-job");
    expect(screen.queryByRole("button", { name: "Approve" })).toBeNull();
    cleanup();
    renderDetail({ currentSubject: "root", canAdminister: true });
    await screen.findAllByTestId("research-job");
    expect(screen.getByRole("button", { name: "Stop" })).toBeTruthy();
  });

  it("shows a plan that cannot be read", async () => {
    renderDetail({ loadPlan: async () => Promise.reject(new Error("Eyvan API request failed with 404")) });
    expect((await screen.findByRole("alert")).textContent).toContain("failed with 404");
  });

  it("ignores a detail read that started before Stop and resolved after it", async () => {
    const slow = deferred<ResearchPlan>();
    const loadPlan = vi
      .fn<(id: string, signal: AbortSignal) => Promise<ResearchPlan>>()
      .mockResolvedValueOnce(DOCUMENT)
      .mockImplementationOnce(() => slow.promise)
      .mockResolvedValue(DOCUMENT);
    const stop = vi.fn(async () => ({
      ...DOCUMENT,
      state: "stopping" as const,
      updated_at: "2026-10-28T10:06:00+00:00",
    }));
    const props = renderDetail({ loadPlan, stop });
    await screen.findAllByTestId("research-job");
    // A live refresh starts a second read, which is still in flight when Stop answers.
    rerenderDetail(props, { refreshRevision: 1 });
    await waitFor(() => expect(loadPlan).toHaveBeenCalledTimes(2));
    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm stop" }));
    await waitFor(() => expect(heading()).toBe("stopping"));
    await act(async () => slow.resolve(DOCUMENT));
    expect(heading()).toBe("stopping");
    // A later read older than the shown one (not aborted) is ignored as well.
    rerenderDetail(props, { refreshRevision: 2, loadPlan, stop });
    await waitFor(() => expect(loadPlan).toHaveBeenCalledTimes(3));
    await act(async () => undefined);
    expect(heading()).toBe("stopping");
  });

  it("clears a stale refresh-failure banner after a successful action", async () => {
    const loadPlan = vi
      .fn<(id: string, signal: AbortSignal) => Promise<ResearchPlan>>()
      .mockResolvedValueOnce(DOCUMENT)
      .mockRejectedValue(new Error("Eyvan API request failed with 503"));
    const props = renderDetail({ loadPlan });
    await screen.findAllByTestId("research-job");
    rerenderDetail(props, { refreshRevision: 1, loadPlan });
    expect((await screen.findByRole("alert")).textContent).toContain("Refresh failed");
    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm stop" }));
    await waitFor(() => expect(heading()).toBe("stopping"));
    expect(screen.queryByText(/Refresh failed/)).toBeNull();
  });

  it("keeps each note's row when a newer note arrives", async () => {
    const newer: ResearchPlan = {
      ...DOCUMENT,
      updated_at: "2026-10-28T10:03:00+00:00",
      notes: [...DOCUMENT.notes, { t: "2026-10-28T10:03:00+00:00", kind: "submitted", text: "submitted lr-b" }],
    };
    const loadPlan = vi
      .fn<(id: string, signal: AbortSignal) => Promise<ResearchPlan>>()
      .mockResolvedValueOnce(DOCUMENT)
      .mockResolvedValue(newer);
    const props = renderDetail({ loadPlan });
    const before = (await screen.findByText("approved by alice")).closest("li");
    rerenderDetail(props, { refreshRevision: 1, loadPlan });
    await screen.findByText("submitted lr-b");
    expect(screen.getByText("approved by alice").closest("li")).toBe(before);
  });

  it("shows spend just under the budget as under it, and an unreadable figure as unknown", async () => {
    const spend = (plan: ResearchPlan) => {
      cleanup();
      renderDetail({ loadPlan: async () => plan });
      return screen.findByRole("region", { name: "Spend against budget" });
    };
    let region = await spend({ ...DOCUMENT, spent: { ...DOCUMENT.spent, chip_hours: 0.996 } });
    const chip = within(region).getByRole("progressbar", { name: "Chip-hours measured" });
    expect(region.textContent).not.toContain("1 of 1 chip-hour");
    expect(region.textContent).toContain("0.996 of 1 chip-hour");
    expect(chip.querySelector(".progress-red")).toBeNull();

    region = await spend({ ...DOCUMENT, spent: { ...DOCUMENT.spent, chip_hours: 1 } });
    expect(
      within(region).getByRole("progressbar", { name: "Chip-hours measured" }).querySelector(".progress-red"),
    ).not.toBeNull();

    region = await spend({ ...DOCUMENT, spent: { ...DOCUMENT.spent, chip_hours: Number.NaN } });
    const unknown = within(region).getByRole("progressbar", { name: "Chip-hours measured" });
    expect(unknown.hasAttribute("aria-valuenow")).toBe(false);
    expect(unknown.getAttribute("aria-valuetext")).toBe("unknown");
    expect(region.textContent).toContain("unknown of 1 chip-hour");
    expect(region.textContent).not.toContain("NaN");
  });

  it("labels a failed plan's reason as a failure", async () => {
    renderDetail({ loadPlan: async () => ({ ...DOCUMENT, state: "failed" as const, stop_reason: "job lr-a failed" }) });
    const reason = await screen.findByText("job lr-a failed");
    expect(reason.parentElement?.textContent).toBe("Failed job lr-a failed");
  });
});

describe("ResearchPlanPage approval layout", () => {
  const isBefore = (a: Element, b: Element) => Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);

  it("puts the exact payload and approval after the goal, limits and jobs", async () => {
    renderDetail({ loadPlan: async () => PROPOSED });
    const payload = await screen.findByRole("region", { name: "Execution review" });
    const goal = screen.getByText("find the best learning rate");
    const limits = screen.getByLabelText("Limits");
    const jobs = screen.getByRole("region", { name: "Jobs" });
    expect(limits.textContent).toContain("2 jobs");
    expect(limits.textContent).toContain("up to 20 rounds (default)");
    expect(isBefore(goal, limits)).toBe(true);
    expect(isBefore(limits, jobs)).toBe(true);
    expect(isBefore(jobs, payload)).toBe(true);
    expect(isBefore(payload, approveButton())).toBe(true);
    // The payload is on the page as it is, not behind a closed disclosure.
    expect(payload.textContent).toContain("train one.py");
    expect(payload.querySelector("details")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Go to review" }));
    expect(document.activeElement?.contains(payload)).toBe(true);
  });

  it("lists every specific problem that blocks approval without leaking withheld values", async () => {
    const props = renderDetail({
      loadPlan: async () => ({
        ...PROPOSED,
        payer: undefined,
        iterate: true,
        iteration_payer: null,
        jobs_planned: 3,
        budget: { ...PROPOSED.budget, max_chip_hours: 0, max_cost_usd: -1 },
        jobs: [
          { ...PROPOSED.jobs[0], spec: { command: ["curl", "--user"], args: ["alice:private-value"] } },
          { ...PROPOSED.jobs[1], spec: {} },
        ],
      }),
    });
    const problems = await screen.findByRole("list", { name: "Approval problems" });
    expect(
      within(problems)
        .getAllByRole("listitem")
        .map((item) => item.textContent),
    ).toEqual([
      "The plan lists 2 of its 3 planned jobs.",
      "Workload payer not recorded.",
      "Iteration payer not recorded.",
      "Chip-hour limit is missing or not above zero.",
      "Dollar limit is not a valid amount.",
      "Job 0 (lr-a): command can't be shown safely.",
      "Job 0 (lr-a): args can't be shown safely.",
      "Job 1 (lr-b): no command or artifact to review.",
    ]);
    expect(document.body.innerHTML).not.toContain("private-value");
    expect(screen.queryByRole("checkbox")).toBeNull();
    expect(approveButton().hasAttribute("disabled")).toBe(true);
    expect(props.approve).not.toHaveBeenCalled();
  });

  it("shows no problem list when nothing blocks approval", async () => {
    renderDetail({ loadPlan: async () => PROPOSED });
    await screen.findByRole("region", { name: "Execution review" });
    expect(screen.queryByRole("list", { name: "Approval problems" })).toBeNull();
    expect(review()).toBeTruthy();
  });
});

describe("ResearchPage without an assistant provider", () => {
  it("offers provider setup instead of a planning button that leads nowhere", async () => {
    const onSetUpProvider = vi.fn();
    const onPlanWithAssistant = vi.fn();
    render(
      <ResearchPage
        loadPlans={async () => []}
        onOpenPlan={() => undefined}
        onPlanWithAssistant={onPlanWithAssistant}
        assistantConfigured={false}
        onSetUpProvider={onSetUpProvider}
      />,
    );
    expect(await screen.findByText("Research plans need an assistant provider")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Plan with assistant" })).toBeNull();
    expect(screen.queryByText("No research plans yet")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Set up a provider" }));
    expect(onSetUpProvider).toHaveBeenCalledTimes(1);
  });

  it("keeps existing plans visible and says who can help when setup is not available", async () => {
    render(<ResearchPage loadPlans={async () => [SUMMARY]} onOpenPlan={() => undefined} assistantConfigured={false} />);
    expect(await screen.findByRole("button", { name: "lr sweep" })).toBeTruthy();
    expect(screen.getByText(/Ask a fleet admin/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Set up a provider" })).toBeNull();
  });
});

describe("ResearchPage counts", () => {
  it('does not say "1 plans"', async () => {
    render(<ResearchPage loadPlans={async () => [SUMMARY]} onOpenPlan={() => undefined} />);
    await screen.findByRole("button", { name: "lr sweep" });
    expect(screen.getByText("1 plan")).toBeTruthy();
    expect(screen.queryByText("1 plans")).toBeNull();
  });
});

describe("research client methods", () => {
  const authHeaders = {
    Authorization: "Bearer test-token",
    "X-Eyvan-User": "dev",
    "X-Eyvan-Local-Credential": "test-local-credential",
  };

  afterEach(() => Oidc.setTeamState(false, false));

  it("approves in team mode with the same-origin session cookie only", async () => {
    Oidc.setTeamState(true, true);
    vi.spyOn(Oidc, "apiAuthHeaders").mockReturnValue(authHeaders);
    const fetch = vi.spyOn(globalThis, "fetch").mockResolvedValue(Response.json(DOCUMENT));

    await expect(new EyvanApiClient("/api/v1", false).approveResearchPlan(DOCUMENT.id)).resolves.toEqual(DOCUMENT);

    expect(fetch).toHaveBeenCalledTimes(1);
    const [url, init] = fetch.mock.calls[0];
    expect(url).toBe(`/api/v1/research/plans/${DOCUMENT.id}/approve`);
    expect(init).toMatchObject({ method: "POST", credentials: "same-origin", mode: "same-origin", redirect: "error" });
    expect(init?.body).toBeUndefined();
    expect(Object.fromEntries(new Headers(init?.headers))).toEqual({
      accept: "application/json",
      "content-type": "application/json",
    });
  });

  it.each(["lost session", "cross-origin API"])("blocks team approval before fetch for %s", async (reason) => {
    Oidc.setTeamState(true, true);
    vi.spyOn(Oidc, "apiAuthHeaders").mockReturnValue(authHeaders);
    const fetch = vi.spyOn(globalThis, "fetch").mockResolvedValue(Response.json(DOCUMENT));
    const baseUrl = reason === "cross-origin API" ? "https://elsewhere.invalid/api/v1" : "/api/v1";
    const client = new EyvanApiClient(baseUrl, false);
    if (reason === "lost session") Oidc.setTeamState(true, false);

    await expect(client.approveResearchPlan(DOCUMENT.id)).rejects.toMatchObject({ status: 403 });
    expect(fetch).not.toHaveBeenCalled();
  });

  it.each([false, true])(
    "uses only same-origin cookies for OIDC approval despite a stored local credential (team mode: %s)",
    async (team) => {
      Oidc.setTeamState(team, false);
      vi.spyOn(Oidc, "isOidcConfigured").mockReturnValue(true);
      localStorage.setItem(Oidc.LOCAL_CREDENTIAL_KEY, "stored-credential");
      const fetch = vi.spyOn(globalThis, "fetch").mockImplementation(async () => Response.json(DOCUMENT));
      try {
        const client = new EyvanApiClient("/api/v1", false);
        await client.approveResearchPlan(DOCUMENT.id);
        const [, init] = fetch.mock.calls[0];
        expect(init).toMatchObject({
          method: "POST",
          mode: "same-origin",
          credentials: "same-origin",
          redirect: "error",
        });
        expect(Object.fromEntries(new Headers(init?.headers))).toEqual({
          accept: "application/json",
          "content-type": "application/json",
        });
        await expect(
          new EyvanApiClient("https://elsewhere.invalid/api/v1", false).approveResearchPlan(DOCUMENT.id),
        ).rejects.toMatchObject({ status: 403 });
        expect(fetch).toHaveBeenCalledTimes(1);
        await client.stopResearchPlan(DOCUMENT.id);
        expect(new Headers(fetch.mock.calls[1][1]?.headers).get("X-Eyvan-Local-Credential")).toBe("stored-credential");
      } finally {
        localStorage.removeItem(Oidc.LOCAL_CREDENTIAL_KEY);
      }
    },
  );

  it("does not fall back to local or bearer headers on an expired OIDC approval", async () => {
    vi.spyOn(Oidc, "isOidcConfigured").mockReturnValue(true);
    vi.spyOn(Oidc, "apiAuthHeaders").mockReturnValue(authHeaders);
    const fetch = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(Response.json({ detail: "expired" }, { status: 401 }));
    await expect(new EyvanApiClient("/api/v1", false).approveResearchPlan(DOCUMENT.id)).rejects.toMatchObject({
      status: 401,
    });
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(Object.fromEntries(new Headers(fetch.mock.calls[0][1]?.headers))).toEqual({
      accept: "application/json",
      "content-type": "application/json",
    });
  });

  it("preserves standalone development approval credentials and leaves stop on the existing auth path in team mode", async () => {
    vi.spyOn(Oidc, "apiAuthHeaders").mockReturnValue(authHeaders);
    const fetch = vi.spyOn(globalThis, "fetch").mockImplementation(async () => Response.json(DOCUMENT));
    const client = new EyvanApiClient("/api/v1", false);

    await client.approveResearchPlan(DOCUMENT.id);
    Oidc.setTeamState(true, false);
    await client.stopResearchPlan(DOCUMENT.id, "enough");

    expect(fetch).toHaveBeenCalledTimes(2);
    for (const [, init] of fetch.mock.calls) {
      const headers = new Headers(init?.headers);
      for (const [name, value] of Object.entries(authHeaders)) expect(headers.get(name)).toBe(value);
    }
    expect(fetch).toHaveBeenLastCalledWith(
      `/api/v1/research/plans/${DOCUMENT.id}/stop`,
      expect.objectContaining({ method: "POST", body: JSON.stringify({ reason: "enough" }) }),
    );
  });

  it("call the research routes, with the stop reason in the body", async () => {
    const fetch = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const path = String(input);
      if (path === "/api/v1/research/plans?state=running") {
        return new Response(JSON.stringify({ plans: [SUMMARY] }), { headers: { "content-type": "application/json" } });
      }
      if (path.startsWith("/api/v1/research/plans/")) {
        return new Response(JSON.stringify(DOCUMENT), { headers: { "content-type": "application/json" } });
      }
      return new Response(JSON.stringify({ detail: `unexpected ${init?.method ?? "GET"} ${path}` }), { status: 500 });
    });
    const client = new EyvanApiClient("/api/v1", false);
    expect(await client.listResearchPlans("running")).toEqual([SUMMARY]);
    expect((await client.getResearchPlan(DOCUMENT.id)).jobs).toHaveLength(2);
    await client.approveResearchPlan(DOCUMENT.id);
    await client.stopResearchPlan(DOCUMENT.id, "enough");
    const calls = fetch.mock.calls.map(([path, init]) => [String(path), init?.method ?? "GET", init?.body]);
    expect(calls).toEqual([
      ["/api/v1/research/plans?state=running", "GET", undefined],
      [`/api/v1/research/plans/${DOCUMENT.id}`, "GET", undefined],
      [`/api/v1/research/plans/${DOCUMENT.id}/approve`, "POST", undefined],
      [`/api/v1/research/plans/${DOCUMENT.id}/stop`, "POST", JSON.stringify({ reason: "enough" })],
    ]);
  });

  it("never sends approve or stop in demo mode", async () => {
    const fetch = vi.spyOn(globalThis, "fetch");
    const demo = new EyvanApiClient("/api/v1", true);
    await expect(demo.approveResearchPlan("rp_x")).rejects.toMatchObject({ status: 400 });
    await expect(demo.stopResearchPlan("rp_x")).rejects.toMatchObject({ status: 400 });
    expect(fetch).not.toHaveBeenCalled();
  });

  it("surfaces the plane's refusal detail", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ detail: "research plan rp_x is already approved" }), {
        status: 409,
        headers: { "content-type": "application/json" },
      }),
    );
    await expect(new EyvanApiClient("/api/v1", false).approveResearchPlan("rp_x")).rejects.toMatchObject({
      status: 409,
      message: expect.stringContaining("already approved"),
    });
  });
});
