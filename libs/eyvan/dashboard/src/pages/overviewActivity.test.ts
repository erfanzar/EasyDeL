// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { describe, expect, it } from "vitest";

import type { AuditEvent } from "../types";
import { activityDetail, flipTitle, groupActivity, groupSeverity, latestPerTarget } from "./overviewActivity";

let nextId = 0;
const event = (overrides: Partial<AuditEvent>): AuditEvent => ({
  id: `evt-${nextId++}`,
  timestamp: "2026-12-20T10:00:00Z",
  action: "lease.renewed",
  actor: "controller",
  target: "lease_1",
  category: "capacity",
  severity: "info",
  detail: "active -> active",
  ...overrides,
});
const quarantined = (target = "lease_1") =>
  event({ action: "lease.quarantined", detail: "active -> quarantined", severity: "warning", target });
const recovered = (target = "lease_1") =>
  event({ action: "lease.recovered", detail: "quarantined -> active", severity: "success", target });

describe("groupActivity", () => {
  it("collapses one lease flapping in and out of quarantine into a single warning", () => {
    const flapping = [recovered(), quarantined(), recovered(), quarantined()];
    const groups = groupActivity(flapping);

    expect(groups).toEqual([{ kind: "flips", events: flapping }]);
    expect(groupSeverity(flapping)).toBe("warning");
    expect(flipTitle(flapping)).toBe("Lease went in and out of quarantine 2 times");
    expect(flipTitle(flapping, "west-1")).toBe("Lease on cell west-1 went in and out of quarantine 2 times");
  });

  it("keeps the group at its newest change when other events are in between", () => {
    const other = event({ action: "workload.created", category: "workload", target: "wl_1", detail: "new -> pending" });
    const newest = recovered();
    const groups = groupActivity([newest, other, quarantined(), recovered()]);

    expect(groups.map((g) => [g.kind, g.events.length])).toEqual([
      ["flips", 3],
      ["event", 1],
    ]);
    expect(groups[0].events[0]).toBe(newest);
  });

  it("never merges different leases, a single recovery, or repeats in one direction", () => {
    expect(groupActivity([recovered("a"), quarantined("b"), recovered("b"), quarantined("a")])).toHaveLength(4);
    expect(groupActivity([recovered(), quarantined()])).toHaveLength(2);
    expect(groupActivity([quarantined(), quarantined(), quarantined()])).toHaveLength(3);
    expect(groupActivity([event({}), event({}), event({})])).toHaveLength(3);
  });

  it("does not call routine switching a warning", () => {
    const flips = ["running -> checkpointing", "checkpointing -> running", "running -> checkpointing"].map((detail) =>
      event({ action: "workload.state_changed", category: "workload", detail }),
    );
    expect(groupSeverity(flips)).toBe("info");
    expect(flipTitle(flips)).toBe("Workload switched between checkpointing and running 3 times");
  });

  it("groups adjacent per-rank uploads of one attempt only", () => {
    const upload = (attempt: number, rank: number) =>
      event({ action: "artifact.upload_reserved", target: `eyvan://logs/wl_1-a${attempt}-r${rank}`, detail: "x" });
    const groups = groupActivity([upload(2, 0), upload(2, 1), upload(1, 0)]);
    expect(groups.map((g) => [g.kind, g.events.length])).toEqual([
      ["uploads", 2],
      ["event", 1],
    ]);
  });
});

it("groups reserved and activated log chunks as one burst, counts files once, and keeps failures apart", () => {
  const chunk = (n: number, step: string, severity: AuditEvent["severity"] = "info") =>
    event({ action: `artifact.upload_${step}`, target: `eyvan://logs/wl_1-a1-c00000${n}`, severity });
  const groups = groupActivity([
    chunk(2, "activated"),
    chunk(2, "reserved"),
    chunk(1, "activated"),
    chunk(1, "reserved"),
    chunk(0, "failed", "critical"),
  ]);
  expect(groups.map((g) => [g.kind, g.events.length])).toEqual([
    ["uploads", 4],
    ["event", 1],
  ]);
  expect(latestPerTarget(groups[0].events).map((e) => e.action)).toEqual([
    "artifact.upload_activated",
    "artifact.upload_activated",
  ]);
});

describe("activityDetail", () => {
  it("uses the dashboard's words for workload states and leaves other entities and prose alone", () => {
    expect(activityDetail(event({ category: "workload", detail: "pending -> succeeded" }))).toBe("queued → completed");
    expect(activityDetail(event({ category: "capacity", detail: "pending -> active" }))).toBe("pending → active");
    expect(activityDetail(event({ detail: "Forecast reached 108% of the budget." }))).toBe(
      "Forecast reached 108% of the budget.",
    );
  });
});
