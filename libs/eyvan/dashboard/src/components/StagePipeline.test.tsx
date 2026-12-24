// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { workloadStatus } from "../api/client";
import type { TimelineEvent } from "../types";
import { pipelineCaption, pipelinePosition, StagePipeline } from "./StagePipeline";

/** Newest first, as the API lists them. Each entry is minutes since submission and the recorded change. */
const history = (...changes: Array<[number, string]>): TimelineEvent[] =>
  changes
    .map(([minute, detail], i) => ({
      id: `e${i}`,
      timestamp: new Date(Date.UTC(2026, 11, 18, 2, minute)).toISOString(),
      title: "workload.state_changed",
      detail,
      severity: "info" as const,
    }))
    .reverse();
const RAN: Array<[number, string]> = [
  [0, "new -> pending"],
  [14, "pending -> admitted"],
  [14, "admitted -> leased"],
  [15, "leased -> dispatching"],
  [16, "dispatching -> running"],
];

function steps(status: string, timeline: TimelineEvent[], startedAt?: string) {
  const html = renderToStaticMarkup(<StagePipeline status={status} timeline={timeline} startedAt={startedAt} />);
  return html
    .split("<li ")
    .slice(1)
    .map((li) => ({
      label: /class="stage-label"[^>]*>([^<]*)</.exec(li)?.[1],
      note: /class="stage-note">([^<]*)</.exec(li)?.[1],
      done: li.includes("stage-done"),
    }));
}

describe("the pipeline consumes the API adapter's statuses", () => {
  it.each(["succeeded", "failed", "cancelled"])("renders %s as finished despite an old acquisition phase", (raw) => {
    const status = workloadStatus(raw);
    expect(pipelinePosition(status, "provisioning").activeLabel).toBe("Finished");
    const html = renderToStaticMarkup(
      <StagePipeline status={status} phase="provisioning" timeline={[]} variant="rail" />,
    );
    expect(html).not.toContain('aria-current="step"');
    expect(html).not.toContain('class="spin"');
  });

  it.each([
    ["pending", "Capacity"],
    ["admitted", "Admitted"],
    ["leased", "Provisioning"],
    ["dispatching", "Provisioning"],
    ["running", "Running"],
    ["checkpointing", "Running"],
    ["cancelling", "Running"],
  ])("keeps %s past the submission stage", (raw, label) => {
    expect(pipelinePosition(workloadStatus(raw)).activeLabel).toBe(label);
  });

  it("uses a more precise live phase when one is available", () => {
    expect(pipelinePosition(workloadStatus("dispatching"), "waiting_for_dispatch").activeLabel).toBe("Dispatched");
  });
});

describe("a workload that stopped early", () => {
  it("does not tick steps a cancelled workload never reached", () => {
    const timeline = history([0, "new -> pending"], [20, "pending -> cancelled"]);
    const read = steps("cancelled", timeline);

    expect(read.filter((s) => s.done).map((s) => s.label)).toEqual(["Submitted"]);
    expect(read[1]).toMatchObject({ label: "Capacity", note: "Stopped here" });
    expect(read.slice(2, 7).map((s) => s.note)).toEqual(Array(5).fill("Not reached"));
    expect(read[7]).toMatchObject({ label: "Cancelled", done: false });
    expect(pipelineCaption({ status: "cancelled", timeline })).toBe("Cancelled while waiting for capacity");
  });

  it("says a workload failed while running", () => {
    const timeline = history(...RAN, [17, "running -> failed"]);
    const read = steps("failed", timeline);

    expect(read[6]).toMatchObject({ label: "Running", note: "Stopped here", done: false });
    expect(read.slice(0, 6).every((s) => s.done)).toBe(true);
    expect(read[7]).toMatchObject({ label: "Failed", done: false });
    expect(pipelineCaption({ status: "failed", timeline })).toBe("Failed while running");
  });

  it("reads the last attempt, not the furthest one", () => {
    const timeline = history(...RAN, [30, "running -> pending"], [40, "pending -> cancelled"]);
    expect(pipelineCaption({ status: "cancelled", timeline })).toBe("Cancelled while waiting for capacity");
  });

  it("falls back to the start time when no events survive", () => {
    expect(pipelineCaption({ status: "failed", timeline: [], startedAt: "2026-12-18T02:28:00Z" })).toBe(
      "Failed while running",
    );
  });

  it("admits it does not know rather than guessing", () => {
    const read = steps("cancelled", []);
    expect(read.slice(1, 7).map((s) => s.note)).toEqual(Array(6).fill("Unknown"));
    expect(pipelineCaption({ status: "cancelled", timeline: [] })).toBe("Cancelled. How far it got was not recorded.");
    expect(pipelineCaption({ status: "cancelled", timeline: [] }, true)).toContain("could not be loaded");
  });
});
