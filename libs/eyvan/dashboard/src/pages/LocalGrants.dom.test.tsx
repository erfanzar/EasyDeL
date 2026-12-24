// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { EyvanApiClient } from "../api/client";
import { setTeamState } from "../auth/oidc";
import { TeamPage } from "./TeamPage";

const path = "/api/v1/team/local-grants";
const spec = {
  subject: "alice",
  org_id: "lab",
  project_id: "train",
  fleet: "east",
  shape: "v5",
  reason: "deadline",
  starts_at: "2099-01-01T00:00:00.000Z",
  expires_at: "2099-01-08T00:00:00.000Z",
  priority_ceiling: 0,
  tpu_quota_delta: 8,
};
const grant = {
  ...spec,
  id: "g1",
  revision: 4,
  issuer: "root",
  created_at: spec.starts_at,
  revoked_at: null,
  revoked_by: null,
};
function preview(draft = spec) {
  return {
    ...draft,
    effective_at: draft.starts_at,
    baseline: { max_tpu_units: 16, priority_ceiling: 100 },
    before: { max_tpu_units: 20, priority_ceiling: 200 },
    effective: { max_tpu_units: 24, priority_ceiling: 200 },
    at_expiry: { max_tpu_units: 16, priority_ceiling: 100 },
    stacking: "maximum quota delta and maximum priority ceiling, never added together",
    vetoes: [],
    unchanged_checks: ["submit", "fleet and shape", "approval", "borrowing", "quotas", "budget"],
    interrupts_running_jobs: false,
  };
}
const change = (name: string, value: string) => fireEvent.change(screen.getByLabelText(name), { target: { value } });
const click = async (name: string) => fireEvent.click(await screen.findByRole("button", { name }));
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  setTeamState(false, false);
});
function setup(admin = true, shapesError = false) {
  setTeamState(true, true);
  const client = new EyvanApiClient("/api/v1", false, { orgId: "lab", projectId: "train" });
  const state = {
    shapesError,
    actor: "root",
    fail: false,
    previewError: false,
    preview: undefined as unknown,
    wait: Promise.resolve(),
  };
  const writes: RequestInit[] = [];
  const previews: unknown[] = [];
  const calls: RequestInit[] = [];
  vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
    if (url.endsWith("/users")) return Response.json({ users: [{ subject: "alice" }] });
    if (url.startsWith("/api/v1/capacity?"))
      return state.shapesError
        ? Response.json({ detail: "down" }, { status: 503 })
        : Response.json({
            pools: [{ enabled: true, fleet: "east", pool: "p1", accelerator_type: "v5", region: "r1" }],
          });
    if (!url.startsWith(path) && !url.startsWith("/api/v1/session")) return Response.json(null);
    calls.push(init);
    if (url.startsWith("/api/v1/session"))
      return Response.json({ subject: state.actor, global_permissions: ["manage_fleet"] });
    if (url === path + "?subject=alice") return Response.json({ grants: [grant] });
    if (url === path + "/preview") {
      previews.push(JSON.parse(String(init.body)));
      await state.wait;
      return state.previewError
        ? Response.json({ detail: "Invalid fleet" }, { status: 400 })
        : Response.json(state.preview ?? preview(JSON.parse(String(init.body))));
    }
    if (url !== path && url !== path + "/g1/revoke") throw Error(url);
    writes.push(init);
    if (state.fail) throw Error("offline");
    return Response.json({
      grant: url === path ? { ...grant, id: "g2" } : { ...grant, revoked_at: spec.starts_at },
      replayed: true,
    });
  });
  render(<TeamPage client={client} canAdminister={admin} defaultOrg="lab" defaultProject="train" tab="grants" />);
  return { state, previews, writes, calls };
}
async function select(shapesError = false) {
  await screen.findByRole("option", { name: "alice" });
  change("User", "alice");
  await screen.findByText("g1");
  if (!shapesError) await screen.findByRole("option", { name: "east" });
}
async function fill(shapesError = false) {
  await select(shapesError);
  if (shapesError) await waitFor(() => expect(screen.getByLabelText("Fleet").tagName).toBe("INPUT"));
  for (const [field, value] of Object.entries({
    Fleet: "east",
    Shape: "v5",
    Reason: "deadline",
    "Extra TPU units": "8",
    "Priority ceiling": "0",
    "Starts (UTC)": "2099-01-01T00:00",
    "Expires (UTC)": "2099-01-08T00:00",
  }))
    change(field, value);
}
it("shows projected limits and unchanged checks", async () => {
  setup();
  await fill();
  await click("Review grant");
  await screen.findByRole("table", { name: "Projected limits" });
  for (const label of ["Baseline", "Before", "Effective", "At expiry"])
    expect(screen.getByRole("rowheader", { name: label })).toBeTruthy();
  expect(screen.getByText(/Unchanged checks: submit/)).toBeTruthy();
  expect(screen.getByText(/Effective at:/)).toBeTruthy();
});
it("offers only shapes from the chosen fleet, and typed fields when the list cannot be read", async () => {
  setup();
  await select();
  expect(screen.queryByRole("option", { name: "v5" })).toBeNull();
  change("Fleet", "east");
  expect(screen.getByRole("option", { name: "v5" })).toBeTruthy();
  cleanup();
  const { previews } = setup(true, true);
  await fill(true);
  await click("Review grant");
  await screen.findByRole("button", { name: "Issue grant" });
  expect(previews).toEqual([spec]);
});
it.each([
  { ...preview(), vetoes: ["Fleet is not allowed for this account"] },
  {},
  { ...preview(), effective: { max_tpu_units: "secret-token", priority_ceiling: 200 } },
  { ...preview(), subject: "someone-else" },
  { ...preview(), effective_at: "invalid" },
  { ...preview(), vetoes: ["secret-token"] },
  { ...preview(), unchanged_checks: ["secret-token"] },
  { ...preview(), baseline: null },
])("fails closed for vetoed or malformed previews %#", async (response) => {
  const { state, writes } = setup();
  state.preview = response;
  await fill();
  await click("Review grant");
  await screen.findByRole("alert");
  const issue = screen.queryByRole("button", { name: "Issue grant" });
  expect(issue === null || issue.hasAttribute("disabled")).toBe(true);
  expect(screen.queryByText(/secret-token/)).toBeNull();
  expect(writes).toHaveLength(0);
});
it("discards a preview returned after a draft edit", async () => {
  const { state, previews, writes } = setup();
  let release = () => {};
  state.wait = new Promise<void>((resolve) => {
    release = resolve;
  });
  await fill();
  await click("Review grant");
  await waitFor(() => expect(previews).toHaveLength(1));
  change("Reason", "changed while pending");
  release();
  await waitFor(() =>
    expect(screen.getByRole("button", { name: "Review grant" }).hasAttribute("disabled")).toBe(false),
  );
  expect(screen.queryByRole("button", { name: "Issue grant" })).toBeNull();
  expect(writes).toHaveLength(0);
});
it("expires the review before an issue request", async () => {
  const { writes } = setup();
  await fill();
  await click("Review grant");
  await screen.findByRole("button", { name: "Issue grant" });
  const clock = vi.spyOn(Date, "now").mockReturnValue(Date.now() + 61_000);
  try {
    await click("Issue grant");
    await screen.findByText(/stale/i);
    expect(writes).toHaveLength(0);
  } finally {
    clock.mockRestore();
  }
});
it("keeps a lost issue receipt across a fresh review of the same grant", async () => {
  const { state, writes, previews } = setup();
  await fill();
  await click("Review grant");
  state.fail = true;
  await click("Issue grant");
  await screen.findByRole("alert");
  const clock = vi.spyOn(Date, "now").mockReturnValue(Date.now() + 61_000);
  try {
    state.fail = false;
    await click("Issue grant");
    await screen.findByText(/stale/i);
    expect(writes).toHaveLength(1);
    await click("Review grant");
    await click("Issue grant");
    await screen.findByText(/issued.*replayed/);
    expect(previews).toHaveLength(2);
    checkRetry(writes);
  } finally {
    clock.mockRestore();
  }
});
it("keeps an uncertain issue key through cancel and a confirmed revoke until issuance is confirmed", async () => {
  const { state, writes } = setup();
  await fill();
  await click("Review grant");
  state.fail = true;
  await click("Issue grant");
  await screen.findByRole("alert");
  await click("Cancel");
  state.fail = false;
  await click("Revoke g1");
  await click("Confirm revoke");
  await screen.findByText(/Grant g1 revoked/);
  await click("Review grant");
  await click("Issue grant");
  await screen.findByText(/Grant g2 issued/);
  checkRetry([writes[0], writes[2]]);
  await click("Review grant");
  await click("Issue grant");
  await screen.findByText(/Grant g2 issued/);
  const keys = writes.map((w) => new Headers(w.headers).get("Idempotency-Key"));
  expect(new Set(keys).size).toBe(3);
});
it("keeps uncertain writes separate by admin when reselecting a grant subject", async () => {
  const { state, writes } = setup();
  state.fail = true;
  for (const actor of ["root", "bob", "root"]) {
    state.actor = actor;
    await fill();
    await click("Review grant");
    await click("Issue grant");
    await screen.findByRole("alert");
    change("User", "");
  }
  checkRetry([writes[0], writes[2]]);
  const keys = writes.map((w) => new Headers(w.headers).get("Idempotency-Key"));
  expect(keys[1]).not.toBe(keys[0]);
});
it("hides grants from non-admins", async () => {
  const { calls } = setup(false);
  await screen.findByText(/Only fleet admins can manage the team/);
  expect(screen.queryByLabelText("User")).toBeNull();
  expect(calls).toHaveLength(0);
});
it("reviews the exact spec, resets edits, retries with the same cookie-only key", async () => {
  const { state, previews, writes, calls } = setup();
  await fill();
  await click("Review grant");
  await screen.findByText("Issue grant");
  expect(previews).toEqual([spec]);
  expect(writes).toHaveLength(0);
  change("Reason", "edited");
  expect(screen.queryByText("Issue grant")).toBeNull();
  change("Reason", "deadline");
  await click("Review grant");
  state.fail = true;
  await click("Issue grant");
  await screen.findByRole("alert");
  state.fail = false;
  await click("Issue grant");
  await waitFor(() => expect(writes).toHaveLength(2));
  expect(JSON.parse(String(writes[0].body))).toEqual({ spec, expected_subject: "root" });
  checkRetry(writes);
  for (const call of calls) {
    expect(call).toMatchObject({ mode: "same-origin", credentials: "same-origin", redirect: "error" });
    expect(new Headers(call.headers).has("Authorization")).toBe(false);
  }
});
function checkRetry(writes: RequestInit[]) {
  const keys = writes.map((w) => new Headers(w.headers).get("Idempotency-Key"));
  expect(keys[0]).toBeTruthy();
  expect(keys[1]).toEqual(keys[0]);
}
it("requires a reason and a benefit but accepts a priority-only grant", async () => {
  const { previews } = setup();
  await fill();
  change("Reason", "   ");
  await click("Review grant");
  await screen.findByText(/reason are required/);
  change("Reason", "deadline");
  change("Extra TPU units", "");
  change("Priority ceiling", "");
  await click("Review grant");
  await screen.findByText(/positive whole number of extra TPU units/);
  expect(previews).toHaveLength(0);
  change("Priority ceiling", "1000");
  await click("Review grant");
  await screen.findByText("Issue grant");
  expect(previews).toEqual([{ ...spec, tpu_quota_delta: 0, priority_ceiling: 1000 }]);
});
it("refuses to fall back to another credential when the team session is lost", async () => {
  const { writes } = setup();
  await select();
  await click("Revoke g1");
  setTeamState(true, false);
  await click("Confirm revoke");
  await screen.findByText(/same-origin team session/);
  expect(screen.queryByText("Confirm revoke")).toBeNull();
  expect(writes).toHaveLength(0);
});
it("confirms revocation against the displayed revision", async () => {
  const { state, writes } = setup();
  await select();
  await click("Revoke g1");
  expect(writes).toHaveLength(0);
  state.fail = true;
  await click("Confirm revoke");
  await screen.findByRole("alert");
  state.fail = false;
  await click("Confirm revoke");
  await waitFor(() => expect(writes).toHaveLength(2));
  expect(JSON.parse(String(writes[0].body))).toEqual({ expected_revision: 4, expected_subject: "root" });
  checkRetry(writes);
});
it("rejects invalid duration and priority, shows preview refusal and invalidates on identity drift", async () => {
  const { state, writes, previews } = setup();
  await fill();
  change("Expires (UTC)", "2099-01-08T00:01");
  await click("Review grant");
  await screen.findByText(/at most 7 days/);
  change("Expires (UTC)", "2099-01-08T00:00");
  change("Priority ceiling", "1001");
  await click("Review grant");
  expect(previews).toHaveLength(0);
  change("Priority ceiling", "1000");
  state.previewError = true;
  await click("Review grant");
  await screen.findByRole("alert");
  state.previewError = false;
  await click("Review grant");
  await screen.findByText("Issue grant");
  state.actor = "bob";
  await click("Issue grant");
  await screen.findByText(/session changed/i);
  expect(screen.queryByText("Issue grant")).toBeNull();
  expect(writes).toHaveLength(0);
});
