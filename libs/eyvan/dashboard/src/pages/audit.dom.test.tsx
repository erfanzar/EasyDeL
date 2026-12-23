// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { AuditEvent } from "../types";
import { AuditPage } from "./AuditPage";

afterEach(cleanup);

const event = (n: number, extra: Partial<AuditEvent> = {}): AuditEvent => ({
  id: `evt-${n}`,
  sequence: n,
  timestamp: new Date(Date.UTC(2026, 11, 20) + n * 1000).toISOString(),
  action: "workload.submitted",
  actor: "alice",
  target: `wl-${n}`,
  category: "workload",
  severity: "info",
  detail: "new -> pending",
  ...extra,
});
const controller = (n: number) =>
  event(n, { action: "lease.quarantined", actor: "eyvan-controller", category: "capacity", severity: "warning" });
const many = (count: number, make = event) => Array.from({ length: count }, (_, i) => make(i + 1));
const show = (events: AuditEvent[]) => render(<AuditPage events={events} onAction={() => {}} />);
const targets = () => [...document.querySelectorAll(".event-row .event-target")].map((cell) => cell.textContent);

describe("the audit page", () => {
  it("shows what people did first and keeps controller events one click away", () => {
    show([event(1), controller(2)]);
    expect(targets()).toEqual(["wl-1"]);

    fireEvent.click(screen.getByRole("button", { name: "Controller" }));
    expect(targets()).toEqual(["wl-2"]);
    expect(screen.getByText("Lease quarantined")).toBeDefined();

    fireEvent.click(screen.getByRole("button", { name: "All" }));
    expect(targets()).toEqual(["wl-2", "wl-1"]);
  });

  it("does not list the plane's own services as people", () => {
    show([event(1), event(2, { actor: "system:log-archiver" }), event(3, { actor: "reclaim:automatic" })]);
    expect(targets()).toEqual(["wl-1"]);

    fireEvent.click(screen.getByRole("button", { name: "Controller" }));
    expect(targets()).toEqual(["wl-3", "wl-2"]);
  });

  it("says controller events are hidden when no person did anything", () => {
    show(many(3, controller));
    expect(screen.getByText("No events from people")).toBeDefined();
    expect(screen.getByText("3 events from the controller are hidden by this filter.")).toBeDefined();

    fireEvent.click(screen.getByRole("button", { name: "Show all events" }));
    expect(targets()).toHaveLength(3);
  });

  it("opens with every row closed and keeps the raw event name in the detail", () => {
    show([event(1)]);
    const toggle = screen.getByRole("button", { name: "Expand Workload submitted" });
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByText("workload.submitted")).toBeNull();

    fireEvent.click(toggle);
    expect(screen.getByText("workload.submitted")).toBeDefined();
    expect(screen.getByText("new -> pending")).toBeDefined();
  });

  it("pages 25 at a time, newest first, and returns to the first page when a filter changes", () => {
    show(many(60));
    expect(targets()).toHaveLength(25);
    expect(targets()[0]).toBe("wl-60");
    expect(screen.getByText("1-25 of 60")).toBeDefined();

    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(screen.getByText("51-60 of 60")).toBeDefined();
    expect(targets()).toHaveLength(10);
    expect(screen.getByRole("button", { name: "Next" }).hasAttribute("disabled")).toBe(true);

    fireEvent.change(screen.getByLabelText("Search audit events"), { target: { value: "wl-" } });
    expect(screen.getByText("1-25 of 60")).toBeDefined();
  });

  it("claims a load limit only when the limit was reached", () => {
    const { unmount } = show(many(999));
    expect(screen.getByText("999 events")).toBeDefined();
    unmount();

    show(many(1000));
    expect(screen.getByText("Latest 1,000 events loaded")).toBeDefined();
  });

  it("offers to clear filters that match nothing", () => {
    show([event(1)]);
    fireEvent.change(screen.getByLabelText("Search audit events"), { target: { value: "nothing" } });
    expect(screen.getByText("No audit events match")).toBeDefined();

    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(targets()).toEqual(["wl-1"]);
  });
});
