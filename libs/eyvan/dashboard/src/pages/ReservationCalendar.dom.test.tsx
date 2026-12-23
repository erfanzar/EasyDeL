// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { EyvanApiClient } from "../api/client";
import { setTeamState } from "../auth/oidc";
import type { ReservationChoices } from "./ReservationCalendar";
import { TeamPage } from "./TeamPage";

const path = "/api/v1/team/reservations";
const scope = { org_id: "lab", project_id: "train" };
const inputs = {
  ...scope,
  workload_id: "w1",
  pool_id: "p1",
  cell_ids: ["a", "b"],
  starts_at: "2099-01-01T10:00:00.000Z",
  ends_at: "2099-01-01T11:00:00.000Z",
  deadline: "2099-01-01T10:05:00.000Z",
  grace_seconds: 30,
  cold_start_seconds: 0,
  best_effort: false,
};
const spec = { ...inputs, expected_generation: 2, reason: "private review" };
const row = { ...inputs, owner: "alice", generation: 2, revision: 1, status: "booked", template_fingerprint: "hash" };
const click = async (name: string) => fireEvent.click(await screen.findByRole("button", { name }));
const change = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  setTeamState(false, false);
});
function setup(admin = true, loadReservationChoices?: () => Promise<ReservationChoices>) {
  setTeamState(true, true);
  const client = new EyvanApiClient("/api/v1", false, { orgId: "lab", projectId: "train" });
  const state = {
    actor: "root",
    enabled: true,
    generation: 2,
    offline: false,
    permissions: ["manage_fleet"],
    items: [{ ...row, reservation_id: "r1" }],
  };
  const writes: RequestInit[] = [];
  const previews: RequestInit[] = [];
  const calls: RequestInit[] = [];
  vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
    if (url.endsWith("/users")) return Response.json({ users: [] });
    if (url.startsWith("/api/v1/capacity-pools"))
      return Response.json([
        { id: "p1", accelerator_type: "v6e-8", zone: "z1", max_cells: 2, enabled: true },
        { id: "off", max_cells: 2, enabled: false },
      ]);
    if (!url.startsWith(path) && !url.startsWith("/api/v1/session")) return Response.json(null);
    calls.push(init);
    if (url.startsWith("/api/v1/session"))
      return Response.json({ subject: state.actor, global_permissions: state.permissions });
    const item = state.items[0];
    if (url === path + "?org_id=lab&project_id=train&offset=0&limit=25")
      return Response.json({ items: state.items, next_offset: 25, enabled: state.enabled });
    if (url === path + "?org_id=lab&project_id=train&offset=25&limit=25")
      return Response.json({
        items: [{ ...item, reservation_id: "r2", best_effort: true }],
        next_offset: null,
        enabled: true,
      });
    if (url === path + "/preview") {
      previews.push(init);
      return Response.json({ ...row, generation: state.generation, enabled: state.enabled });
    }
    if (url !== path && url !== path + "/r1/cancel") throw Error(url);
    writes.push(init);
    if (state.offline) throw Error("offline");
    return Response.json({
      ...item,
      ...(url === path ? {} : { status: "cancelled", revision: item.revision + 1 }),
      replayed: true,
    });
  });
  render(
    <TeamPage
      client={client}
      canAdminister={admin}
      defaultOrg="lab"
      defaultProject="train"
      tab="reservations"
      loadReservationChoices={loadReservationChoices}
    />,
  );
  return { state, writes, previews, calls };
}
async function fill() {
  await click("Load reservations");
  await screen.findByLabelText("Workload ID");
  await screen.findByRole("option", { name: "p1, v6e-8, z1" });
  for (const [label, value] of Object.entries({
    "Workload ID": "w1",
    "Workload generation": "2",
    Pool: "p1",
    "Cell IDs (comma-separated)": "a, b",
    "Start (UTC)": "2099-01-01T10:00",
    "End (UTC)": "2099-01-01T11:00",
    "Deadline (UTC)": "2099-01-01T10:05",
    "Grace seconds": "30",
    "Reservation reason": spec.reason,
  }))
    change(label, value);
  await click("Preview reservation");
}
it("requires human review, binds identity and fingerprint, and reuses the retry key without bearer auth", async () => {
  const { state, writes, previews, calls } = setup();
  await fill();
  await screen.findByRole("button", { name: "Confirm reservation" });
  expect(writes).toHaveLength(0);
  expect(JSON.parse(String(previews[0].body))).toEqual(spec);
  state.offline = true;
  await click("Confirm reservation");
  await screen.findByRole("alert");
  state.offline = false;
  await click("Confirm reservation");
  await screen.findByText(/r1.*replayed/);
  expect(writes).toHaveLength(2);
  expect(JSON.parse(String(writes[0].body))).toEqual({
    ...spec,
    confirm: true,
    expected_subject: "root",
    expected_template_fingerprint: "hash",
  });
  const keys = writes.map((w) => new Headers(w.headers).get("Idempotency-Key"));
  expect(keys[0]).toBeTruthy();
  expect(keys[1]).toBe(keys[0]);
  for (const call of calls) {
    expect(call).toMatchObject({ credentials: "same-origin", mode: "same-origin", redirect: "error" });
    expect(new Headers(call.headers).has("Authorization")).toBe(false);
  }
});
it("books from pickers and sends the generation of the chosen workload", async () => {
  const load = vi.fn(async () => ({
    workloads: [
      { id: "w0", name: "other", generation: 9 },
      { id: "w1", name: "train", generation: 2 },
    ],
    cells: [
      { id: "a", poolId: "p1" },
      { id: "b", poolId: "p1" },
      { id: "c", poolId: "p2" },
    ],
  }));
  const { previews } = setup(true, load);
  await click("Load reservations");
  await screen.findByRole("option", { name: "train (w1)" });
  await screen.findByRole("option", { name: "p1, v6e-8, z1" });
  expect(screen.queryByRole("option", { name: /^off/ })).toBeNull();
  expect(screen.queryByLabelText(/generation/i)).toBeNull();
  for (const [label, value] of Object.entries({
    Workload: "w1",
    Pool: "p1",
    "Start (UTC)": "2099-01-01T10:00",
    "End (UTC)": "2099-01-01T11:00",
    "Deadline (UTC)": "2099-01-01T10:05",
    "Grace seconds": "30",
    "Reservation reason": spec.reason,
  }))
    change(label, value);
  expect(screen.queryByLabelText("c")).toBeNull();
  await click("Preview reservation");
  await screen.findByText("Choose at least one cell.");
  expect(previews).toHaveLength(0);
  fireEvent.click(screen.getByLabelText("a"));
  fireEvent.click(screen.getByLabelText("b"));
  await click("Preview reservation");
  await screen.findByRole("button", { name: "Confirm reservation" });
  expect(JSON.parse(String(previews[0].body))).toEqual(spec);
});
it.each([false, true])("retries only the same booking after review expiry (edit=%s)", async (edit) => {
  const { state, writes } = setup();
  await fill();
  state.offline = true;
  await click("Confirm reservation");
  await screen.findByRole("alert");
  const clock = vi.spyOn(Date, "now").mockReturnValue(Date.now() + 61_000);
  try {
    state.offline = false;
    await click("Confirm reservation");
    await screen.findByText(/Review expired/);
    expect(writes).toHaveLength(1);
    if (edit) change("Reservation reason", "new request");
    await click("Preview reservation");
    await click("Confirm reservation");
    await screen.findByText(/r1.*replayed/);
    const [first, second] = writes.map((w) => new Headers(w.headers).get("Idempotency-Key"));
    expect(first).toBeTruthy();
    expect(second === first).toBe(!edit);
  } finally {
    clock.mockRestore();
  }
});
it("discards edited previews and refuses changed administrators", async () => {
  const { state, writes } = setup();
  await fill();
  await screen.findByText("Confirm reservation");
  change("Reservation reason", "changed");
  expect(screen.queryByText("Confirm reservation")).toBeNull();
  await click("Preview reservation");
  await screen.findByText("Confirm reservation");
  state.actor = "other";
  await click("Confirm reservation");
  await screen.findByRole("alert");
  expect(writes).toHaveLength(0);
  expect(screen.queryByText("Confirm reservation")).toBeNull();
});
it("rejects mismatched and disabled previews", async () => {
  const { state } = setup();
  state.generation = 3;
  await fill();
  await screen.findByRole("alert");
  state.generation = 2;
  state.enabled = false;
  await click("Preview reservation");
  await screen.findByText(/reservations are disabled/i);
  expect(screen.queryByText("Confirm reservation")).toBeNull();
});
it("pages the calendar and requires revision-bound cancellation confirmation", async () => {
  const { writes } = setup();
  await click("Load reservations");
  await click("Next reservations");
  await screen.findByText(/Best effort only/);
  await click("Previous reservations");
  await click("Cancel r1");
  expect(writes).toHaveLength(0);
  await click("Confirm cancellation");
  await waitFor(() => expect(writes).toHaveLength(1));
  expect(JSON.parse(String(writes[0].body))).toEqual({
    ...scope,
    expected_revision: 1,
    expected_subject: "root",
    confirm: true,
  });
  expect(new Headers(writes[0].headers).get("Idempotency-Key")).toBeTruthy();
});
it.each([true, false])("only offers cancellation for eligible rows when enabled=%s", async (enabled) => {
  const { state } = setup();
  state.enabled = enabled;
  const eligible = ["booked", "preparing", "ready", "no_show"];
  state.items = [...eligible, "active", "expired", "cancelled", "unknown"].map((status) => ({
    ...row,
    status,
    reservation_id: status,
  }));
  await click("Load reservations");
  await screen.findByText("unknown", { selector: "strong" });
  expect(screen.queryAllByRole("button", { name: /^Cancel / }).map((button) => button.textContent)).toEqual(
    eligible.map((id) => `Cancel ${id}`),
  );
});
it("reviews and retries a scoped cancellation without a booking form", async () => {
  const { state, writes, calls, previews } = setup();
  state.enabled = false;
  state.items[0].revision = 7;
  await click("Load reservations");
  await click("Cancel r1");
  expect(screen.queryByLabelText("Workload ID")).toBeNull();
  screen.getByText("Cancel r1 revision 7 as root?");
  expect(writes).toHaveLength(0);
  state.offline = true;
  await click("Confirm cancellation");
  await screen.findByRole("alert");
  state.offline = false;
  await click("Confirm cancellation");
  await screen.findByText(/r1: cancelled.*replayed/);
  expect(previews).toHaveLength(0);
  expect(writes).toHaveLength(2);
  const key = new Headers(writes[0].headers).get("Idempotency-Key");
  expect(key).toBeTruthy();
  for (const write of writes) {
    expect(write.method).toBe("POST");
    expect(new Headers(write.headers).get("Idempotency-Key")).toBe(key);
    expect(JSON.parse(String(write.body))).toEqual({
      ...scope,
      expected_revision: 7,
      expected_subject: "root",
      confirm: true,
    });
  }
  for (const call of calls) {
    expect(call).toMatchObject({ credentials: "same-origin", mode: "same-origin", redirect: "error" });
    expect(new Headers(call.headers).has("Authorization")).toBe(false);
  }
});
it("rechecks the reviewing admin before cancelling with bookings disabled", async () => {
  const { state, writes } = setup();
  state.enabled = false;
  await click("Load reservations");
  await click("Cancel r1");
  state.actor = "other";
  await click("Confirm cancellation");
  await screen.findByRole("alert");
  expect(writes).toHaveLength(0);
  expect(screen.queryByText("Confirm cancellation")).toBeNull();
});
it("hides the panel for non-admins", async () => {
  setup(false);
  await screen.findByText(/Only fleet admins can manage the team/);
  expect(screen.queryByText("Load reservations")).toBeNull();
});
it("checks fleet permissions before reading the calendar", async () => {
  const { state, calls } = setup();
  state.permissions = [];
  await click("Load reservations");
  await screen.findByRole("alert");
  expect(calls).toHaveLength(1);
});
it("rejects off-origin and non-interactive clients before fetch", async () => {
  const fetch = vi.fn();
  vi.stubGlobal("fetch", fetch);
  const signal = new AbortController().signal;
  setTeamState(true, true);
  const external = new EyvanApiClient("https://other.invalid/api/v1", false);
  await expect(external.reservations.preview(spec, signal)).rejects.toMatchObject({ status: 403 });
  setTeamState(false, false);
  const local = new EyvanApiClient("/api/v1", false);
  await expect(local.reservations.list("lab", "train", 0, 25, signal)).rejects.toMatchObject({ status: 403 });
  expect(fetch).not.toHaveBeenCalled();
});
