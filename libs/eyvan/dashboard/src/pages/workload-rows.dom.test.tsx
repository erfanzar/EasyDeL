// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { WorkloadsPage } from "./WorkloadsPage";
import type { WorkloadSummary } from "../types";

const WORKLOAD = {
  id: "wl_1",
  name: "trainer",
  status: "running",
  priority: "production",
  org: "default",
  project: "default",
  user: "erfan",
  submittedAt: "2026-08-18T00:00:00Z",
  resources: { cpu: 2, memoryGb: 4, replicas: 1, acceleratorCount: 0 },
} satisfies WorkloadSummary;

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function renderPage(onOpenWorkload: (id: string) => void, workloads: WorkloadSummary[] = [WORKLOAD]) {
  return render(
    <WorkloadsPage workloads={workloads} onOpenWorkload={onOpenWorkload} onSubmit={() => {}} canSubmit={false} />,
  );
}

describe("the workloads table", () => {
  it("opens the workload when the row is clicked, not only its name", () => {
    const opened = vi.fn();
    const { container } = renderPage(opened);

    const statusCell = container.querySelector("tbody tr td:nth-child(2)");
    fireEvent.click(statusCell!);

    expect(opened).toHaveBeenCalledWith("wl_1");
  });

  it("opens it exactly once when the name link itself is clicked", () => {
    // The name is a real link (so cmd/middle-click open a tab), and its click
    // would also reach the row -- one gesture must still be one navigation.
    const opened = vi.fn();
    renderPage(opened);

    const link = screen.getByRole("link", { name: "Open trainer (wl_1)" });
    expect(link.getAttribute("href")).toBe("#/workloads/wl_1");
    fireEvent.click(link);

    expect(opened).toHaveBeenCalledTimes(1);
  });

  it("leaves modified clicks on the name to the browser so they open a new tab", () => {
    const opened = vi.fn();
    renderPage(opened);

    fireEvent.click(screen.getByRole("link", { name: "Open trainer (wl_1)" }), { metaKey: true });

    expect(opened).not.toHaveBeenCalled();
  });

  it("marks the row as clickable so the cursor does not lie", () => {
    const { container } = renderPage(vi.fn());

    expect(container.querySelector("tbody tr")?.className).toContain("row-clickable");
  });

  it("keeps a full ID searchable and copyable and expands long failures without opening the workload", async () => {
    const opened = vi.fn();
    const writeText = vi.fn(async () => {});
    vi.stubGlobal("navigator", { clipboard: { writeText } });
    const id = "wl_123456789012345678901234567890";
    const failureReason = "Service exited after retries. ".repeat(5);
    renderPage(opened, [WORKLOAD, { ...WORKLOAD, id, status: "failed", failureReason }]);
    fireEvent.change(screen.getByLabelText("Search workloads"), { target: { value: id } });
    expect(screen.getByRole("status").textContent).toBe("1 of 2 workloads");
    const summary = screen.getByText(failureReason.trim());
    expect(summary.closest("details")?.open).toBe(false);
    fireEvent.click(summary);
    expect(summary.closest("details")?.open).toBe(true);
    expect(summary.closest("details")?.textContent).toContain(failureReason);
    fireEvent.click(screen.getByRole("button", { name: "Copy workload ID " + id }));
    await screen.findByRole("button", { name: "Copied" });
    expect(writeText).toHaveBeenCalledWith(id);
    expect(opened).not.toHaveBeenCalled();
  });

  it("omits an empty cell column and keeps columns stable while filtering", () => {
    const page = renderPage(vi.fn());
    expect(screen.queryByRole("columnheader", { name: "Cell" })).toBeNull();
    page.unmount();
    renderPage(vi.fn(), [WORKLOAD, { ...WORKLOAD, id: "wl_2", status: "queued", cell: "west" }]);
    expect(screen.getAllByRole("columnheader").map((th) => th.textContent)).toEqual([
      "Workload",
      "Status",
      "Waited or ran",
      "Hardware",
      "Cell",
      "Owner",
      "Submitted",
    ]);
    fireEvent.click(screen.getByRole("button", { name: /Running 1/ }));
    expect(screen.getByRole("columnheader", { name: "Cell" })).toBeTruthy();
    expect(screen.getByText("Unassigned")).toBeTruthy();
    expect(screen.queryByText("west")).toBeNull();
  });

  it("sorts repeated names by exact submission time in both directions", () => {
    const newer = "2026-08-18T00:01:00Z";
    const { container } = renderPage(vi.fn(), [WORKLOAD, { ...WORKLOAD, id: "wl_2", submittedAt: newer }]);
    const submitted = screen.getByRole("columnheader", { name: "Submitted" });
    fireEvent.click(screen.getByRole("button", { name: "Submitted" }));
    expect(submitted.getAttribute("aria-sort")).toBe("descending");
    expect(container.querySelector("time")?.dateTime).toBe(newer);
    fireEvent.click(screen.getByRole("button", { name: "Submitted" }));
    expect(submitted.getAttribute("aria-sort")).toBe("ascending");
    expect(container.querySelector("time")?.dateTime).toBe(WORKLOAD.submittedAt);
  });

  it("lists active workloads before newer finished ones until the reader sorts, and Clear restores that", () => {
    const at = (day: string) => `2026-08-${day}T00:00:00Z`;
    renderPage(vi.fn(), [
      { ...WORKLOAD, id: "done", name: "done", status: "completed", submittedAt: at("20") },
      { ...WORKLOAD, id: "old-wait", name: "old-wait", status: "queued", submittedAt: at("10") },
      { ...WORKLOAD, id: "new-run", name: "new-run", submittedAt: at("12") },
    ]);
    const names = () => screen.getAllByRole("link").map((link) => link.textContent);
    expect(names()).toEqual(["new-run", "old-wait", "done"]);
    expect(screen.queryByRole("button", { name: "Clear" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Submitted" }));
    expect(names()).toEqual(["done", "new-run", "old-wait"]);
    fireEvent.click(screen.getByRole("button", { name: "Clear" }));
    expect(names()).toEqual(["new-run", "old-wait", "done"]);
  });

  it("says how long each workload waited or ran, and shows the whole hardware request", () => {
    vi.useFakeTimers({ now: new Date("2026-08-18T05:00:00Z"), toFake: ["Date"] });
    try {
      renderPage(vi.fn(), [
        { ...WORKLOAD, id: "run", startedAt: "2026-08-18T03:00:00Z" },
        {
          ...WORKLOAD,
          id: "wait",
          status: "queued",
          resources: { cpu: 1, memoryGb: 1, accelerator: "v6e-8", acceleratorCount: 8, replicas: 1, slices: 8 },
        },
        { ...WORKLOAD, id: "retry", status: "queued", attempt: 2 },
        { ...WORKLOAD, id: "done", status: "completed", updatedAt: "2026-08-18T00:30:00Z" },
      ]);
      expect(screen.getByText("Running at least 2 h")).toBeTruthy();
      expect(screen.getByText("Attempt 2, 5 h since submission")).toBeTruthy();
      expect(screen.getByText("Waiting 5 h")).toBeTruthy();
      expect(screen.getByText("30 min in total")).toBeTruthy();
      expect(screen.getByText("8 × v6e-8")).toBeTruthy();
      expect(screen.getByText("64 chips")).toBeTruthy();
    } finally {
      vi.useRealTimers();
    }
  });
});
