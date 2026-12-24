// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EyvanApiClient } from "../api/client";
import { getMockRun, getMockWorkload, mockRuns, mockWorkloads } from "../api/mockData";
import * as auth from "../auth/oidc";
import type { WorkloadDeviceMetrics } from "../types";
import { FleetPage } from "./FleetPage";
import { RunDetailPage } from "./RunDetailPage";
import { WorkloadDetailPage } from "./WorkloadDetailPage";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const workload = { ...getMockWorkload(mockWorkloads[0].id)!, id: "job/a", attempt: 1 };
const snapshot: WorkloadDeviceMetrics = {
  workload_id: workload.id,
  attempt: 1,
  state: "partial",
  reason: "some fields missing",
  as_of: "2026-09-10T00:05:00Z",
  latest_at: "2026-09-10T00:02:00Z",
  window_s: 300,
  bucket_s: 50,
  next_offset: null,
  devices: [
    {
      cell_id: "cell-a",
      host_id: "rank:0",
      device_id: "chip-2",
      platform: "tpu",
      source: "worker-probe",
      latest_at: "2026-09-10T00:02:00Z",
      stale: true,
      latest: {
        available: true,
        hbm_used_bytes: 2 ** 30,
        hbm_total_bytes: 8 * 2 ** 30,
        duty_cycle_percent: 0,
        power_watts: null,
        temperature_celsius: 43,
        throttled: false,
        errors: null,
      },
      reasons: { power_watts: "unsupported by probe" },
      series: [null, { samples: 2, duty_cycle_percent: 12.5, hbm_used_bytes: null }, null, null, null, null],
    },
  ],
};

function detail(changes: Partial<typeof workload> = {}) {
  return (
    <WorkloadDetailPage
      workload={{ ...workload, ...changes }}
      onBack={vi.fn()}
      onAction={vi.fn()}
      canOperate={false}
      loadCost={() => new Promise(() => {})}
      loadExplanation={() => new Promise(() => {})}
    />
  );
}
const click = (name: string) => fireEvent.click(screen.getByRole("button", { name }));
function mockFetch() {
  const fetch = vi.fn<typeof globalThis.fetch>();
  vi.stubGlobal("fetch", fetch);
  return fetch;
}

describe("device observations", () => {
  it("reads only on demand through the authenticated client and distinguishes gaps, zero and unsupported fields", async () => {
    vi.spyOn(auth, "apiAuthHeaders").mockReturnValue({ "X-Eyvan-User": "reader" });
    const fetch = mockFetch().mockResolvedValueOnce(Response.json(snapshot));
    const view = render(detail());
    expect(fetch).not.toHaveBeenCalled();
    click("Load device metrics");
    const panel = within(screen.getByRole("region", { name: "Device metrics" }));
    await panel.findByText(/chip-2/);
    expect(fetch).toHaveBeenCalledWith(
      "/api/v1/workloads/job%2Fa/device-metrics?attempt=1&window_s=300&points=6&offset=0",
      expect.objectContaining({ headers: expect.objectContaining({ "X-Eyvan-User": "reader" }) }),
    );
    for (const match of [
      /partial/i,
      /some fields missing/,
      /cell-a/,
      /rank:0/,
      /cell-local/i,
      /worker-probe/,
      /stale/i,
      /unsupported by probe/,
      /12.5%/,
      /gap/i,
      /unknown/i,
      /1 GiB/,
      /8 GiB/,
      /^0%$/,
      /43 °C/,
      /^No$/,
    ]) {
      expect(panel.getAllByText(match).length).toBeGreaterThan(0);
    }
    expect(panel.queryByText(/0 W/)).toBeNull();
    view.rerender(detail());
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("pins subsequent pages to the server's current attempt, drops old evidence on failure, and retries from the start", async () => {
    const fetch = mockFetch()
      .mockResolvedValueOnce(Response.json({ ...snapshot, attempt: 4, next_offset: 7 }))
      .mockResolvedValueOnce(
        Response.json({ ...snapshot, attempt: 4, devices: [{ ...snapshot.devices[0], device_id: "chip-9" }] }),
      )
      .mockResolvedValueOnce(Response.json({ detail: "private error" }, { status: 403 }))
      .mockResolvedValueOnce(
        Response.json({
          ...snapshot,
          state: "unavailable",
          reason: "no device observations",
          latest_at: null,
          devices: [],
        }),
      );
    render(detail({ attempt: undefined }));
    click("Load device metrics");
    await screen.findByText(/chip-2/);
    expect(fetch.mock.calls[0][0]).toBe("/api/v1/workloads/job%2Fa/device-metrics?window_s=300&points=6&offset=0");
    click("Next devices");
    await screen.findByText(/chip-9/);
    expect(fetch.mock.calls[1][0]).toContain("?attempt=4&window_s=300&points=6&offset=7");
    expect(new URL(fetch.mock.calls[1][0].toString(), "http://test").searchParams.get("end_at")).toBe(snapshot.as_of);
    expect(screen.queryByRole("button", { name: "Next devices" })).toBeNull();
    click("Refresh device metrics");
    await screen.findByRole("alert");
    expect(screen.queryByText(/chip-9|private error/)).toBeNull();
    click("Retry device metrics");
    expect(await screen.findByText(/no device observations/)).toBeTruthy();
    expect(fetch.mock.calls[3][0]).toBe(fetch.mock.calls[0][0]);
  });

  it("fences displayed and late responses when project or attempt changes", async () => {
    let complete!: (value: Response) => void;
    const fetch = mockFetch()
      .mockResolvedValueOnce(Response.json(snapshot))
      .mockReturnValueOnce(
        new Promise((resolve) => {
          complete = resolve;
        }),
      );
    const view = render(detail());
    click("Load device metrics");
    await screen.findByText(/chip-2/);
    view.rerender(detail({ project: "different" }));
    expect(screen.queryByText(/chip-2/)).toBeNull();
    click("Load device metrics");
    view.rerender(detail({ project: "different", attempt: 2 }));
    expect(fetch.mock.calls[1][1]?.signal?.aborted).toBe(true);
    await act(async () => complete(Response.json(snapshot)));
    expect(screen.queryByText(/chip-2/)).toBeNull();
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it("rejects out-of-scope replies, bad query bounds and demo reads", async () => {
    const fetch = mockFetch()
      .mockResolvedValueOnce(Response.json(snapshot))
      .mockResolvedValueOnce(Response.json(snapshot));
    const client = new EyvanApiClient("/api/v1", false);
    await expect(client.getWorkloadDeviceMetrics("other")).rejects.toThrow();
    await expect(client.getWorkloadDeviceMetrics(workload.id, { attempt: 2 })).rejects.toThrow();
    for (const options of [
      { points: 0 },
      { points: 11 },
      { points: 1.5 },
      { window_s: 59 },
      { window_s: 601 },
      { offset: -1 },
      { offset: 65 },
      { attempt: 0 },
    ]) {
      await expect(client.getWorkloadDeviceMetrics(workload.id, options)).rejects.toThrow();
    }
    await expect(new EyvanApiClient("/api/v1", true).getWorkloadDeviceMetrics(workload.id)).rejects.toThrow();
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it("fails closed on malformed replies instead of rendering partial objects as measurements", async () => {
    mockFetch().mockResolvedValueOnce(
      Response.json({ ...snapshot, devices: [{ ...snapshot.devices[0], latest: null }] }),
    );
    await expect(new EyvanApiClient("/api/v1", false).getWorkloadDeviceMetrics(workload.id)).rejects.toThrow();
  });

  it("discards observations when the authenticated session changes", async () => {
    const fetch = mockFetch().mockResolvedValueOnce(Response.json(snapshot));
    const revision = vi.spyOn(auth, "authRevision").mockReturnValue(3);
    render(detail());
    click("Load device metrics");
    await screen.findByText(/chip-2/);
    revision.mockReturnValue(4);
    act(() => {
      window.dispatchEvent(new Event(auth.AUTH_CHANGED_EVENT));
    });
    expect(screen.queryByText(/chip-2/)).toBeNull();
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("links an unpinned run without inferring an attempt or rendering raw profile traces", async () => {
    const fetch = mockFetch();
    const run = getMockRun(mockRuns[0].run_id)!;
    const onOpenWorkload = vi.fn();
    render(
      <RunDetailPage
        runId={run.run_id}
        onBack={vi.fn()}
        onOpenWorkload={onOpenWorkload}
        loadSeries={vi.fn()}
        loadRun={async () => ({
          ...run,
          keys: [],
          workload_id: workload.id,
          summary: { profile_summary: { step_time_ms: 42, trace: "private trace" }, loss: 0.9 },
        })}
      />,
    );
    expect(await screen.findByText(/current workload attempt/i)).toBeTruthy();
    expect(screen.getByText(/Profile summary/i)).toBeTruthy();
    expect(screen.getByText("step_time_ms")).toBeTruthy();
    expect(screen.queryByText(/private trace/)).toBeNull();
    expect(screen.getByText("loss")).toBeTruthy();
    click(workload.id);
    expect(onOpenWorkload).toHaveBeenCalledWith(workload.id);
    expect(fetch).not.toHaveBeenCalled();
  });

  it("only renders bounded profile totals for an identified tracker attempt", async () => {
    const run = getMockRun(mockRuns[0].run_id)!;
    const profile = {
      run_id: run.run_id,
      attempt: 0,
      first_step: 2,
      last_step: 5,
      total_ms: { input: 0, compute: 12 },
    };
    render(
      <RunDetailPage
        runId={run.run_id}
        onBack={vi.fn()}
        onOpenWorkload={vi.fn()}
        loadSeries={vi.fn()}
        loadRun={async () => ({
          ...run,
          keys: [],
          attempt_list: [0, 1, 2].map((attempt) => ({
            attempt,
            started_at: 1,
            first_step: 1,
            last_step: 7,
            status: null,
          })),
          summary: {
            profile_v1_0: profile,
            profile_v1_1: { ...profile, attempt: 1, last_step: 8, total_ms: { idle: 77 } },
            profile_v1_2: { ...profile, attempt: 2, run_id: "foreign", total_ms: { memory: 88 } },
            profile_v1_4: { trace: "private trace" },
            loss: 0.123,
          },
        })}
      />,
    );
    expect(await screen.findByRole("heading", { name: "Attempt 0 profile" })).toBeTruthy();
    expect(screen.getByText(/Steps 2 to 5\. Total time in ms/)).toBeTruthy();
    expect(screen.getByText("input")).toBeTruthy();
    expect(screen.getByText("compute")).toBeTruthy();
    expect(screen.getByText("loss")).toBeTruthy();
    expect(screen.queryByText(/profile_v1_|private trace|^idle$|^memory$|foreign/)).toBeNull();
  });

  it("labels fleet occupancy as scheduler allocation rather than device activity", () => {
    render(
      <FleetPage
        cells={[]}
        leases={[]}
        onRefresh={vi.fn()}
        loadWarmth={() => new Promise(() => {})}
        loadBilling={() => new Promise(() => {})}
        loadLaunchLatency={() => new Promise(() => {})}
      />,
    );
    expect(screen.getByText(/scheduler allocation/i)).toBeTruthy();
  });
});
