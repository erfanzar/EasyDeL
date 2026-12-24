// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { FleetPage } from "./pages/FleetPage";
import type { BillingReport, CapacityLease, CapacityPoolSummary, LaunchLatencyReport, WarmthReport } from "./types";

const billing = (overrides: Partial<BillingReport> = {}): BillingReport => ({
  observed_at: "2026-10-01T12:00:00Z",
  accrued_cost: 5,
  idle_cost: 2,
  cells: 1,
  billed_seconds: 3600,
  idle_seconds: 1800,
  unpriced_cells: 0,
  ...overrides,
});

const warmth = (held = 1): WarmthReport => ({
  observed_at: "2026-10-01T12:00:00Z",
  pools: [
    {
      pool_id: "owned-pool",
      floor: held,
      window_active: false,
      warm_cells: held,
      warm_idle_cells: held,
      provisioning_cells: 0,
      hourly_cost: held * 2,
    },
  ],
});

const latency = (seconds = 30): LaunchLatencyReport => ({
  observed_at: "2026-10-01T12:00:00Z",
  pools: [
    {
      pool_id: "owned-pool",
      p95_seconds: seconds,
      median_seconds: seconds,
      slowest_seconds: seconds,
      samples: 3,
      cells_in_cooldown: 0,
    },
  ],
});

const pools: CapacityPoolSummary[] = [
  {
    id: "owned-pool",
    fleetName: "owned-fleet",
    acceleratorType: null,
    capacityClass: "spot",
    zone: null,
    region: "local",
    maxCells: 2,
    minCells: 1,
    enabled: true,
  },
];

function props() {
  return {
    cells: [],
    leases: [],
    onRefresh: vi.fn(async () => {}),
    loadWarmth: vi.fn(async (_signal: AbortSignal) => warmth()),
    loadBilling: vi.fn(async (_signal: AbortSignal) => billing()),
    loadLaunchLatency: vi.fn(async (_signal: AbortSignal) => latency()),
    loadPools: vi.fn(async (_signal: AbortSignal) => pools),
  };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

afterEach(cleanup);

const openTab = (name: RegExp) => fireEvent.click(screen.getByRole("tab", { name }));
/** The value beside a label in the "Fleet cost" list. */
const costOf = async (label: string) => (await screen.findByText(label)).nextElementSibling?.textContent;
const TOTAL = "Fleet cost, all time";
const IDLE = "Idle cost, all time";

describe("Fleet report refresh revision", () => {
  it("reloads all reports with stable loaders after a same-scope refresh", async () => {
    const loaders = props();
    const page = render(<FleetPage {...loaders} refreshRevision={0} />);
    expect(await costOf(TOTAL)).toBe("$5");
    await screen.findByText("p95 30s over 3 provisions");
    await screen.findByText("owned-fleet");

    loaders.loadBilling.mockResolvedValue(billing({ accrued_cost: 99, idle_cost: 44 }));
    loaders.loadWarmth.mockResolvedValue(warmth(2));
    loaders.loadLaunchLatency.mockResolvedValue(latency(300));
    page.rerender(<FleetPage {...loaders} refreshRevision={1} />);

    await screen.findByText("$99");
    expect(await costOf(TOTAL)).toBe("$99");
    expect(await costOf(IDLE)).toBe("$44");
    expect(screen.getByText("Kept ready: 2 of 2, 2 idle")).toBeTruthy();
    expect(screen.getByText("p95 300s over 3 provisions")).toBeTruthy();
    for (const loader of [loaders.loadPools, loaders.loadBilling, loaders.loadWarmth, loaders.loadLaunchLatency]) {
      expect(loader).toHaveBeenCalledTimes(2);
    }
  });

  it("does not let superseded report replies overwrite the refreshed panels", async () => {
    const oldBilling = deferred<BillingReport>();
    const oldWarmth = deferred<WarmthReport>();
    const oldLatency = deferred<LaunchLatencyReport>();
    const loaders = props();
    loaders.loadBilling.mockReturnValueOnce(oldBilling.promise);
    loaders.loadWarmth.mockReturnValueOnce(oldWarmth.promise);
    loaders.loadLaunchLatency.mockReturnValueOnce(oldLatency.promise);
    const page = render(<FleetPage {...loaders} refreshRevision={0} />);

    loaders.loadBilling.mockResolvedValue(billing({ accrued_cost: 99 }));
    loaders.loadWarmth.mockResolvedValue(warmth(2));
    loaders.loadLaunchLatency.mockResolvedValue(latency(300));
    page.rerender(<FleetPage {...loaders} refreshRevision={1} />);
    await screen.findByText("$99");
    expect(loaders.loadBilling.mock.calls[0][0].aborted).toBe(true);

    await act(async () => {
      oldBilling.resolve(billing());
      oldWarmth.resolve(warmth());
      oldLatency.resolve(latency());
    });
    expect(await costOf(TOTAL)).toBe("$99");
    expect(screen.queryByText("$5")).toBeNull();
    expect(screen.getByText("Kept ready: 2 of 2, 2 idle")).toBeTruthy();
    expect(screen.getByText("p95 300s over 3 provisions")).toBeTruthy();
  });

  it("reports refresh failures and clears them on a later successful revision", async () => {
    const loaders = props();
    const page = render(<FleetPage {...loaders} refreshRevision={0} />);
    expect(await costOf(TOTAL)).toBe("$5");
    loaders.loadBilling.mockRejectedValueOnce(new Error("billing-refresh-failed"));
    loaders.loadLaunchLatency.mockRejectedValueOnce(new Error("latency-refresh-failed"));
    page.rerender(<FleetPage {...loaders} refreshRevision={1} />);
    await screen.findByText("billing-refresh-failed");
    await screen.findByText("latency-refresh-failed");

    page.rerender(<FleetPage {...loaders} refreshRevision={2} />);
    await waitFor(() => expect(loaders.loadBilling).toHaveBeenCalledTimes(3));
    expect(screen.queryByText("billing-refresh-failed")).toBeNull();
    expect(screen.queryByText("latency-refresh-failed")).toBeNull();
  });
});

describe("Fleet pool listing states", () => {
  it("shows an initial pool failure with no fleets and recovers on refresh", async () => {
    const loaders = props();
    loaders.loadPools.mockRejectedValueOnce(new Error("pool-list-503"));
    const page = render(<FleetPage {...loaders} refreshRevision={0} />);
    openTab(/^Fleets/);
    expect(await costOf(TOTAL)).toBe("$5");
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("pool-list-503");
    expect(screen.queryByText("No fleets are applied.")).toBeNull();

    page.rerender(<FleetPage {...loaders} refreshRevision={1} />);
    await screen.findByText("owned-fleet");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("distinguishes a pending listing from a successful empty listing", async () => {
    const pending = deferred<CapacityPoolSummary[]>();
    const loaders = props();
    loaders.loadPools.mockReturnValueOnce(pending.promise);
    render(<FleetPage {...loaders} />);
    openTab(/^Fleets/);
    const region = screen.getByRole("region", { name: "Applied fleets" });
    expect(within(region).getByText("Reading capacity pools…")).toBeTruthy();
    expect(within(region).queryByText("No fleets are applied.")).toBeNull();

    await act(async () => pending.resolve([]));
    expect(within(region).getByText("No fleets are applied.")).toBeTruthy();
    expect(within(region).queryByText("Reading capacity pools…")).toBeNull();
  });

  it("offers a local retry after an initial failure", async () => {
    const loaders = props();
    loaders.loadPools.mockRejectedValueOnce(new Error("pool-list-503"));
    render(<FleetPage {...loaders} />);
    openTab(/^Fleets/);
    await screen.findByRole("alert");
    fireEvent.click(screen.getByRole("button", { name: "Retry pool listing" }));
    await screen.findByText("owned-fleet");
    expect(screen.queryByRole("alert")).toBeNull();
    expect(loaders.loadPools).toHaveBeenCalledTimes(2);
  });
});

describe("Warm capacity ordering", () => {
  it("lists pools that keep cells ready, most first, and counts the rest", async () => {
    const loaders = props();
    const row = (pool_id: string, held: number, floor = held) => ({
      pool_id,
      floor,
      window_active: false,
      warm_cells: held,
      warm_idle_cells: 0,
      provisioning_cells: 0,
      hourly_cost: 0,
    });
    loaders.loadWarmth.mockResolvedValue({
      observed_at: "2026-10-01T12:00:00Z",
      pools: [row("b-zero", 0), row("a-zero", 0), row("z-one", 1), row("m-two", 2), row("c-floor", 0, 1)],
    });
    render(<FleetPage {...loaders} />);
    openTab(/^Cost and speed/);
    const panel = screen.getByRole("region", { name: "Warm capacity and cost" });
    await within(panel).findByText("m-two");
    const ready = panel.querySelector('[aria-label="Cells kept ready"]')!;
    const order = Array.from(ready.querySelectorAll("dt")).map((node) => node.textContent);
    expect(order).toEqual(["m-two", "z-one", "c-floor"]);
    expect(within(panel).getByText("Kept ready: 0 of 1")).toBeTruthy();
    expect(within(panel).getByText("2 pools keep no cells ready.")).toBeTruthy();
  });
});

describe("Fleet unknown-price contract", () => {
  it("says no price is set for fully unpriced capacity while retaining measured hours", async () => {
    const loaders = props();
    loaders.loadBilling.mockResolvedValue(billing({ unpriced_cells: 1, accrued_cost: 0, idle_cost: 0 }));
    render(<FleetPage {...loaders} />);
    openTab(/^Cost and speed/);
    const panel = screen.getByRole("region", { name: "Warm capacity and cost" });
    expect(await costOf(TOTAL)).toBe("No price set");
    expect(await costOf(IDLE)).toBe("No price set");
    expect(within(panel).queryByText("$0")).toBeNull();
    expect(within(panel).getByText(/No price set for 1 of 1 cell, so that cost is unknown, not free/)).toBeTruthy();
    expect(within(panel).getByText(/1.0h were billed and 0.5h of that was idle/)).toBeTruthy();
  });

  it("qualifies partial totals instead of presenting them as the whole fleet cost", async () => {
    const loaders = props();
    loaders.loadBilling.mockResolvedValue(billing({ cells: 2, unpriced_cells: 1 }));
    render(<FleetPage {...loaders} />);
    openTab(/^Cost and speed/);
    const panel = screen.getByRole("region", { name: "Warm capacity and cost" });
    expect(await costOf(TOTAL)).toBe("$5 (priced cells only)");
    expect(await costOf(IDLE)).toBe("$2 (priced cells only)");
    expect(within(panel).getByText(/No price set for 1 of 2 cells/)).toBeTruthy();
  });

  it("preserves declared zero prices as known zero cost", async () => {
    const loaders = props();
    loaders.loadBilling.mockResolvedValue(billing({ accrued_cost: 0, idle_cost: 0, unpriced_cells: 0 }));
    render(<FleetPage {...loaders} />);
    openTab(/^Cost and speed/);
    const panel = screen.getByRole("region", { name: "Warm capacity and cost" });
    expect(await costOf(TOTAL)).toBe("$0");
    expect(await costOf(IDLE)).toBe("$0");
    expect(within(panel).queryByText(/No price set|priced cells only/)).toBeNull();
  });

  const lease = (id: string, spendPerHour: number): CapacityLease => ({
    id,
    owner: "research",
    cell: "cell-a",
    resource: "TPU",
    amount: "1 x 8",
    state: "active",
    spendPerHour,
    expiresAt: "2026-10-02T12:00:00Z",
  });
  const rateCard = () => screen.getByText("Current rate").closest("article")!.textContent;

  it.each([
    ["every cell is unpriced", { cells: 2, unpriced_cells: 2 }, [0], ["Unknown", "No price set for 1 active lease"]],
    ["the zero could be real", { cells: 2, unpriced_cells: 1 }, [0], ["Unknown", "No price set, or free, for 1"]],
    ["every cell is priced", { cells: 2, unpriced_cells: 0 }, [0], ["$0/h", "For all active leases"]],
    ["only some leases are priced", { cells: 2, unpriced_cells: 1 }, [7, 0], ["At least $7/h"]],
  ])("states the current rate honestly when %s", async (_case, report, rates, expected) => {
    const loaders = props();
    loaders.loadBilling.mockResolvedValue(billing(report));
    render(<FleetPage {...loaders} leases={rates.map((rate, i) => lease(`ls-${i}`, rate))} />);
    for (const text of expected) await waitFor(() => expect(rateCard()).toContain(text));
  });

  it("does not call the rate zero while prices are unread", async () => {
    const loaders = props();
    loaders.loadBilling.mockRejectedValue(new Error("billing-503"));
    render(<FleetPage {...loaders} leases={[lease("ls-0", 0)]} />);
    await waitFor(() => expect(rateCard()).toContain("Could not check prices"));
    expect(rateCard()).toContain("Unknown");
    expect(rateCard()).not.toContain("$0");
  });
});
