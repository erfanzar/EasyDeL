// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { describe, expect, it } from "vitest";

import { formatHardware, formatMesh } from "./format";
import {
  cellFailed,
  cellFailureSummary,
  cellStateLabel,
  cellTone,
  eventLabel,
  eventSeverity,
  isSystemActor,
} from "./status";

describe("cell state wording", () => {
  it("separates a failed teardown from a routine one", () => {
    const failed = { status: "deleting", unavailableReason: "provider_error" } as const;
    expect(cellStateLabel(failed)).toBe("Failed, deleting");
    expect(cellTone(failed)).toBe("unavailable");
    expect(cellStateLabel({ status: "deleting" })).toBe("Deleting");
    expect(cellFailed({ status: "draining" })).toBe(false);
    expect(cellStateLabel({ status: "unavailable" })).toBe("Unavailable");
    expect(cellStateLabel({ status: "healthy" })).toBe("Ready");
  });

  it("does not call a drain a failure because the provider reported it as the reason", () => {
    expect(cellStateLabel({ status: "draining", unavailableReason: "draining" })).toBe("Draining");
  });

  it("shows an unrecognised state instead of guessing", () => {
    expect(cellStateLabel({ status: "unknown", state: "hibernating" })).toBe("Unknown state (hibernating)");
  });

  it("turns provider text into something a person can act on", () => {
    expect(
      cellFailureSummary({
        status: "deleting",
        unavailableReason: "provider_error",
        unavailableDetail:
          "[ops@example.com] does not have permission to access projects instance [demo-project] (or it may not exist)",
      }),
    ).toBe("ops@example.com cannot access demo-project. Grant access or use another account.");
    expect(
      cellFailureSummary({
        status: "deleting",
        unavailableReason: "NEEDS_RECREATE",
        unavailableDetail: "queued resource is terminal (SUSPENDING)",
      }),
    ).toBe("Google Cloud stopped this request. The cell must be recreated.");
    expect(cellFailureSummary({ status: "healthy" })).toBeUndefined();
  });
});

describe("audit wording", () => {
  it.each([
    ["workload.failed", "critical"],
    ["workload.lost", "critical"],
    ["workload.orphaned", "critical"],
    ["workload.cross_region_transfer_banned", "critical"],
    ["lease.quarantined", "warning"],
    ["workload.preempted", "warning"],
    ["lease.recovered", "success"],
    ["cell.registered", "info"],
  ])("grades %s as %s", (action, severity) => expect(eventSeverity(action)).toBe(severity));

  it("names events and tells the plane's own activity from a person's", () => {
    expect(eventLabel("lease.quarantined")).toBe("Lease quarantined");
    for (const actor of ["eyvan-controller", "system:log-archiver", "reclaim:automatic"])
      expect(isSystemActor(actor)).toBe(true);
    expect(isSystemActor("erfan")).toBe(false);
  });
});

describe("hardware and mesh wording", () => {
  it("states the whole request, not one slice of it", () => {
    expect(formatHardware({ accelerator: "v6e-8", acceleratorCount: 8, replicas: 1, slices: 8 })).toEqual({
      label: "8 × v6e-8",
      chips: 64,
    });
    expect(formatHardware({ accelerator: "v6e-8", acceleratorCount: 8 })).toEqual({ label: "v6e-8", chips: 8 });
    expect(formatHardware({ cpu: 16, replicas: 2 })).toEqual({ label: "32 CPU" });
  });

  it("reads -1 as all remaining chips, never as a single device", () => {
    expect(formatMesh([1, 1, 1, 1, -1, 1])).toBe("Tensor parallel across all chips");
    expect(formatMesh([1, 2, 1, 1, -1, 1])).toBe("Data parallel 2, Tensor parallel across remaining chips");
    expect(formatMesh([1, 1, 1, 1, 1, 1])).toBe("Single device");
    expect(formatMesh(undefined)).toBe("Auto");
  });
});
