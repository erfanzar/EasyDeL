// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { workloadStatus } from "./api/client";
import { StagePipeline } from "./components/StagePipeline";

afterEach(cleanup);

describe("pipeline terminal progress", () => {
  it.each(["succeeded", "raw succeeded"])("completes every step of a %s workload despite a stale phase", (raw) => {
    const status = raw === "succeeded" ? workloadStatus(raw) : "succeeded";
    const { container } = render(<StagePipeline status={status} phase="provisioning" timeline={[]} />);

    expect(screen.getByText("Finished")).toBeTruthy();
    expect(container.querySelectorAll(".stage-done")).toHaveLength(8);
    expect(container.querySelector(".stage-active")).toBeNull();
  });

  it.each([
    ["failed", "Failed"],
    ["cancelled", "Cancelled"],
  ])("ends a %s workload without completing steps nobody recorded", (raw, label) => {
    const { container } = render(<StagePipeline status={workloadStatus(raw)} phase="provisioning" timeline={[]} />);

    expect(screen.getByText(label)).toBeTruthy();
    expect(container.querySelectorAll(".stage-done")).toHaveLength(1);
    expect(container.querySelector(".stage-active")).toBeNull();
  });

  it("keeps live workloads at their current phase", () => {
    const { container } = render(
      <StagePipeline status={workloadStatus("running")} phase="provisioning" timeline={[]} />,
    );

    expect(container.querySelectorAll(".stage-active")).toHaveLength(1);
    expect(container.querySelector(".stage-active")?.textContent).toContain("Provisioning");
    expect(container.querySelectorAll(".stage-done")).toHaveLength(2);
  });

  it("says so when no step times were recorded", () => {
    render(<StagePipeline status="succeeded" timeline={[]} variant="bar" />);
    expect(screen.getByText("No step times were recorded for this workload.")).toBeTruthy();
  });
});
