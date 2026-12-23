// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import type { ComponentProps } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { AuditEvent, Cell, OverviewData, WorkloadSummary } from "../types";
import { OverviewPage } from "./OverviewPage";

const OVERVIEW: OverviewData = {
  queued: 0,
  running: 0,
  fleetUtilization: 0,
  monthlySpend: 0,
  monthlyBudget: 0,
  queueTrend: [],
  priorityQueue: [],
  fleetBreakdown: [],
  alerts: [],
};

const cell = (name: string, status: Cell["status"], used: number): Cell => ({
  id: `id-${name}`,
  name,
  backend: "gcp",
  region: "us",
  zone: "us-a",
  topology: "",
  lastHeartbeat: "2026-12-20T10:00:00Z",
  status,
  utilization: 0,
  activeWorkloads: 0,
  resources: [{ name: "TPU", used, total: 64 }],
});

const QUEUED: WorkloadSummary = {
  id: "wl_1",
  name: "evals",
  org: "default",
  project: "default",
  user: "erfan",
  status: "queued",
  priority: "batch",
  submittedAt: "2026-12-18T10:00:00Z",
  queueReason: "no capacity in any accepted zone",
  resources: { cpu: 1, memoryGb: 1, accelerator: "v6e-8", acceleratorCount: 8, replicas: 1, slices: 8 },
};

afterEach(cleanup);

const renderPage = (props: Partial<ComponentProps<typeof OverviewPage>> = {}) =>
  render(
    <OverviewPage
      overview={OVERVIEW}
      workloads={[]}
      onOpenWorkload={() => {}}
      onShowWorkloads={() => {}}
      fleetAvailable
      {...props}
    />,
  );

describe("needs attention", () => {
  it("lists every alert under the title, each opening the page that fixes it", () => {
    const onShowFleet = vi.fn();
    const onOpenWorkload = vi.fn();
    const onShowBudgets = vi.fn();
    renderPage({
      onShowFleet,
      onOpenWorkload,
      onShowBudgets,
      cells: [cell("west", "unavailable", 0)],
      overview: {
        ...OVERVIEW,
        alerts: [
          { id: "c", severity: "critical", title: "2 of 2 cells unavailable", detail: "x", link: { section: "fleet" } },
          {
            id: "w",
            severity: "warning",
            title: "1 workload waiting 3 d 12 h",
            detail: "no capacity",
            link: { section: "workloads", workloadId: "wl_1" },
          },
          { id: "b", severity: "warning", title: "Budget", detail: "y", link: { section: "budgets" } },
        ],
      },
    });

    expect(screen.queryByText(/No active alerts/)).toBeNull();
    const list = screen.getByRole("region", { name: "Needs attention" });
    const capacity = screen.getByRole("heading", { name: "Fleet capacity" });
    expect(list.compareDocumentPosition(capacity) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(within(list).getByText("No capacity")).toBeDefined();
    fireEvent.click(within(list).getByRole("button", { name: "Review cells" }));
    fireEvent.click(within(list).getByRole("button", { name: "Open workload" }));
    fireEvent.click(within(list).getByRole("button", { name: "Review budgets" }));
    expect(onShowFleet).toHaveBeenCalledTimes(1);
    expect(onOpenWorkload).toHaveBeenCalledWith("wl_1");
    expect(onShowBudgets).toHaveBeenCalledTimes(1);
  });

  it("offers no action the reader cannot take, and says all clear only when it is", () => {
    const alerts: OverviewData["alerts"] = [
      { id: "c", severity: "critical", title: "Cells down", detail: "x", link: { section: "fleet" } },
    ];
    const page = renderPage({ overview: { ...OVERVIEW, alerts } });
    expect(within(screen.getByRole("region", { name: "Needs attention" })).queryByRole("button")).toBeNull();
    page.unmount();
    renderPage();
    expect(screen.getByText("No active alerts")).toBeDefined();
  });
});

describe("overview totals", () => {
  it("counts chips on cells that are not ready as unavailable, never free", () => {
    renderPage({ cells: [cell("a", "healthy", 16), cell("b", "unavailable", 0), cell("c", "starting", 0)] });
    expect(screen.getByText("16 busy, 48 free, 128 unavailable")).toBeDefined();
  });

  it("names every machine in a cell and never counts an empty cell being deleted as chips", () => {
    const wide = { acceleratorType: "v6e-8", workers: 8 };
    renderPage({
      cells: [
        { ...cell("a", "healthy", 0), ...wide },
        { ...cell("gone", "deleting", 0), ...wide, unavailableReason: "NEEDS_RECREATE" },
      ],
    });
    expect(screen.getByText("0 busy, 64 free, 0 unavailable")).toBeDefined();
    expect(screen.getByRole("img", { name: /^a 8 × v6e-8, 64 chips/ })).toBeDefined();
    expect(screen.queryByRole("img", { name: /^gone/ })).toBeNull();
    const leaving = within(screen.getByRole("region", { name: "Cells being deleted" }));
    expect(leaving.getByText("gone")).toBeDefined();
    expect(leaving.getByText("8 × v6e-8")).toBeDefined();
    expect(leaving.getByText(/^Failed, deleting\. Google Cloud stopped this request/)).toBeDefined();
  });

  it("keeps the chips of a cell being deleted while a job still holds them", () => {
    renderPage({ cells: [cell("a", "deleting", 16)] });
    expect(screen.getByText("16 busy, 0 free, 48 unavailable")).toBeDefined();
    expect(screen.queryByRole("region", { name: "Cells being deleted" })).toBeNull();
  });

  it("leaves cancelled workloads out of the success rate and never rounds a failure up to 100%", () => {
    const page = renderPage({
      overview: { ...OVERVIEW, successRate: (17 / 18) * 100, outcomes: { completed: 17, failed: 1, cancelled: 5 } },
    });
    expect(screen.getByText("94% (17 of 18)")).toBeDefined();
    expect(screen.getByText("completed or failed in the last 7 days")).toBeDefined();
    expect(screen.getByText("Cancelled").nextSibling?.textContent).toBe("5");
    page.unmount();
    renderPage({ overview: { ...OVERVIEW, successRate: 99.9, outcomes: { completed: 999, failed: 1, cancelled: 0 } } });
    expect(screen.getByText("99% (999 of 1000)")).toBeDefined();
  });
});

it("heads active workloads with what they are doing and shows the wait reason and full hardware", () => {
  renderPage({ workloads: [QUEUED] });
  const active = screen.getByRole("region", { name: "Active workloads" });
  expect(within(active).getByRole("heading").textContent).toBe("Active workloads: 0 running, 1 waiting");
  expect(within(active).getByText("No capacity in any accepted zone")).toBeDefined();
  expect(within(active).getByText("8 × v6e-8, 64 chips")).toBeDefined();
});

it("collapses a flapping lease to one row so older events stay visible", () => {
  const event = (i: number, overrides: Partial<AuditEvent>): AuditEvent => ({
    id: `e${i}`,
    timestamp: "2026-12-20T10:00:00Z",
    action: i % 2 ? "lease.quarantined" : "lease.recovered",
    actor: "controller",
    target: "lease_1",
    category: "capacity",
    severity: i % 2 ? "warning" : "success",
    detail: i % 2 ? "active -> quarantined" : "quarantined -> active",
    ...overrides,
  });
  const { container } = renderPage({
    cells: [cell("west", "healthy", 0)],
    leases: [
      {
        id: "lease_1",
        owner: "default",
        cell: "id-west",
        resource: "TPU",
        amount: "1 x 8",
        expiresAt: "",
        state: "active",
        spendPerHour: 0,
      },
    ],
    auditEvents: [
      ...Array.from({ length: 16 }, (_, i) => event(i, {})),
      event(16, { action: "workload.created", category: "workload", target: "wl_9", detail: "new -> pending" }),
    ],
  });
  expect(screen.getByText("Lease on cell west went in and out of quarantine 8 times")).toBeDefined();
  expect(container.querySelectorAll(".activity-row")).toHaveLength(2);
  expect(container.querySelector(".activity-row .activity-dot")?.className).toContain("activity-warning");
  expect(screen.getByText("new → queued")).toBeDefined();
});
