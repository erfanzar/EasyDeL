// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { EyvanApiClient } from "../api/client";
import { SettingsPage } from "./SettingsPage";

const client = new EyvanApiClient("/api/v1", false, { orgId: "wrong", projectId: "wrong" });
const access = { client, subject: "ada", authorityKey: "read", guard: <T,>(request: () => Promise<T>) => request() };
const settings = {
  client,
  teamMode: true,
  canManageFleet: false,
  defaultOrg: "lab",
  defaultProject: "train",
  capacityAccess: access,
};
const capacity = {
  scope: "account",
  tier: "user",
  active_tpu_units: 8,
  active_tpu_by_priority: { batch: 6, interactive: 2 },
  borrowed_tpu_units: 0,
  guaranteed_tpu_units: 16,
  remaining_guarantee_tpu_units: 8,
  tpu_units_in_use_or_queued: 20,
  max_tpu_units: 32,
  cap_headroom_tpu_units: 12,
  can_borrow: true,
  approval_exempt: false,
  approval_tpu_threshold: 4,
};
const preview = {
  allowed: true,
  issued: false,
  choices: ["wait", "request_reclaim"],
  requester_usage: 8,
  requester_guarantee: 16,
  remaining_guarantee_tpu_units: 8,
  checkpoint_ready: true,
  can_requeue: true,
  freed_tpu_units: 8,
  grace_seconds_min: 60,
  grace_seconds_max: 120,
  preview_id: "a".repeat(64),
  victims: ["private-job"],
  borrowed_by: { "private-user": 8 },
  reason: "private-reason",
};
const receiptId = `reclaim_${"b".repeat(32)}`;
const reply = (data: unknown, status = 200) => Response.json(data, { status });
function transport(initial = reply(capacity)) {
  const request = vi.fn<(url: string, init: RequestInit) => Promise<Response>>().mockResolvedValueOnce(initial);
  vi.stubGlobal("fetch", (url: string, init: RequestInit) =>
    url === "/api/v1/team/tokens" ? reply({ tokens: [] }) : request(url, init),
  );
  return request;
}
const button = (name: string) => screen.findByRole<HTMLButtonElement>("button", { name });
const confirm = () => screen.queryByRole("button", { name: "Confirm reclaim" });
const edit = (name: RegExp, value: string) => fireEvent.change(screen.getByLabelText(name), { target: { value } });
async function plan() {
  await screen.findByLabelText("TPU units");
  edit(/TPU units/, "4");
  fireEvent.click(await button("Preview reclaim"));
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("excludes non-team, unauthenticated and demo sessions", () => {
  const request = transport();
  const { rerender } = render(<SettingsPage {...settings} teamMode={false} />);
  rerender(<SettingsPage {...settings} capacityAccess={undefined} />);
  const demo = new EyvanApiClient("/api/v1", true);
  rerender(<SettingsPage {...settings} client={demo} capacityAccess={{ ...access, client: demo }} />);
  expect(screen.queryByText("My TPU capacity")).toBeNull();
  expect(request).not.toHaveBeenCalled();
});

it("distinguishes account share from queued admission and validates the target before any preview", async () => {
  const request = transport();
  render(<SettingsPage {...settings} />);
  await screen.findByLabelText("TPU units");
  const text = document.body.textContent;
  for (const label of [
    "all projects",
    "8 active",
    "0 borrowed",
    "20 active + queued",
    "32 cap",
    "12 headroom",
    "8 remaining",
    "batch 6",
    "approval above 4",
  ])
    expect(text).toContain(label);
  const check = await button("Preview reclaim");
  for (const value of ["0", "-1", "1.5", "1e2", "1000001"]) {
    edit(/TPU units/, value);
    expect(check.disabled).toBe(true);
  }
  edit(/TPU units/, "4");
  edit(/Accelerator/, "a".repeat(129));
  expect(check.disabled).toBe(true);
  expect(request).toHaveBeenCalledTimes(1);
  expect(request.mock.calls[0][0]).toBe("/api/v1/team/me/capacity");
  expect(request.mock.calls[0][1].cache).toBe("no-store");
});

it("sanitizes denied capacity and never enables reclaim", async () => {
  transport(reply({ detail: "private-token" }, 403));
  render(<SettingsPage {...settings} />);
  await screen.findByRole("alert");
  expect(document.body.textContent).not.toContain("private-token");
  expect(screen.queryByLabelText("TPU units")).toBeNull();
});

it("does not render a malformed account snapshot", async () => {
  transport(reply({ ...capacity, active_tpu_units: "private-user" }));
  render(<SettingsPage {...settings} />);
  await screen.findByRole("alert");
  expect(document.body.textContent).not.toContain("private-user");
  expect(screen.queryByLabelText("TPU units")).toBeNull();
});

it("shows uncapped and exempt policy without inventing headroom; waiting never mutates", async () => {
  const request = transport(
    reply({ ...capacity, max_tpu_units: null, cap_headroom_tpu_units: null, approval_exempt: true }),
  ).mockResolvedValueOnce(reply(preview));
  render(<SettingsPage {...settings} />);
  await plan();
  expect(document.body.textContent).toContain("No cap");
  expect(document.body.textContent).toContain("approval exempt");
  expect(document.body.textContent).not.toContain("0 headroom");
  fireEvent.click(await button("Wait"));
  expect(confirm()).toBeNull();
  expect(request).toHaveBeenCalledTimes(2);
});

it.each([
  { allowed: false },
  { choices: ["wait"] },
  { can_requeue: false },
  { checkpoint_ready: false },
  { preview_id: "invalid" },
  { issued: true },
  { remaining_guarantee_tpu_units: 2 },
  { grace_seconds_min: null },
])("offers only a private wait explanation for an ineligible plan: %j", async (change) => {
  const request = transport().mockResolvedValueOnce(reply({ ...preview, ...change }));
  render(<SettingsPage {...settings} />);
  await plan();
  await screen.findByText(/Wait and preview again/);
  expect(confirm()).toBeNull();
  expect(document.body.textContent).not.toContain("private-");
  expect(request).toHaveBeenCalledTimes(2);
});

it("drops approval on either edit or conflict and requires a fresh preview", async () => {
  const request = transport()
    .mockResolvedValueOnce(reply(preview))
    .mockResolvedValueOnce(reply(preview))
    .mockResolvedValueOnce(reply(preview))
    .mockResolvedValueOnce(reply({ detail: "private-conflict" }, 409));
  render(<SettingsPage {...settings} />);
  await plan();
  await button("Confirm reclaim");
  edit(/TPU units/, "5");
  expect(confirm()).toBeNull();
  fireEvent.click(await button("Preview reclaim"));
  await button("Confirm reclaim");
  edit(/Accelerator/, "v6e-8");
  expect(confirm()).toBeNull();
  fireEvent.click(await button("Preview reclaim"));
  fireEvent.click(await button("Confirm reclaim"));
  expect((await screen.findByRole("alert")).textContent).toMatch(/preview again/i);
  expect(confirm()).toBeNull();
  expect(document.body.textContent).not.toContain("private-");
  expect(request).toHaveBeenCalledTimes(5);
});

it("only issues on confirmation and replays an uncertain request with its original preview and key", async () => {
  const request = transport()
    .mockResolvedValueOnce(reply(preview))
    .mockRejectedValueOnce(new Error("private-network"))
    .mockResolvedValueOnce(reply({ detail: "private-rate-limit" }, 429))
    .mockImplementationOnce(async (_, init) =>
      reply({
        issued: true,
        allowed: true,
        replayed: true,
        preview_id: preview.preview_id,
        idempotency_key: new Headers(init.headers).get("Idempotency-Key"),
        receipt_id: receiptId,
        deadline_at: "2030-05-01T10:00:00Z",
        victims: ["private-job"],
      }),
    );
  render(<SettingsPage {...settings} />);
  await screen.findByLabelText("TPU units");
  edit(/Accelerator/, " v6e-8 ");
  await plan();
  await button("Confirm reclaim");
  expect(request).toHaveBeenCalledTimes(2);
  expect(request.mock.calls[1][0]).toBe("/api/v1/team/reclaim/plan?tpu_units=4&required_accelerator_type=v6e-8");
  expect(document.body.textContent).toContain("60–120 s");
  expect(document.body.textContent).not.toContain("private-");
  fireEvent.click(await button("Confirm reclaim"));
  await screen.findByRole("alert");
  expect(request).toHaveBeenCalledTimes(3);
  expect(document.body.textContent).not.toContain("private-");
  fireEvent.click(await button("Retry same request"));
  await screen.findByText(/Outcome unknown/);
  expect(screen.getByLabelText<HTMLInputElement>("TPU units").disabled).toBe(true);
  expect((await button("Preview reclaim")).disabled).toBe(true);
  fireEvent.click(await button("Retry same request"));
  await screen.findByText(receiptId);
  expect(request).toHaveBeenCalledTimes(5);
  const key = new Headers(request.mock.calls[2][1].headers).get("Idempotency-Key");
  expect(key).toBeTruthy();
  for (const [path, init] of request.mock.calls.slice(2)) {
    expect(path).toBe("/api/v1/team/reclaim");
    expect(init.method).toBe("POST");
    expect(init.body).toBe(request.mock.calls[2][1].body);
    expect(new Headers(init.headers).get("Idempotency-Key")).toBe(key);
    expect(JSON.parse(String(init.body))).toEqual({
      tpu_units: 4,
      required_accelerator_type: "v6e-8",
      preview_id: preview.preview_id,
    });
  }
  expect(document.body.textContent).toMatch(/replayed/i);
  expect(document.body.textContent).toMatch(/not proof/i);
  expect(document.querySelector("time")?.dateTime).toBe("2030-05-01T10:00:00Z");
  expect(document.body.textContent).not.toContain("private-");
  expect(confirm()).toBeNull();
});

it("rejects mismatched receipts and drops retry state immediately on account change", async () => {
  transport()
    .mockResolvedValueOnce(reply(preview))
    .mockResolvedValueOnce(
      reply({
        issued: true,
        allowed: true,
        replayed: false,
        receipt_id: receiptId,
        preview_id: preview.preview_id,
        idempotency_key: "wrong",
        deadline_at: "2030-05-01T10:00:00Z",
      }),
    )
    .mockResolvedValueOnce(reply(capacity));
  const { rerender } = render(<SettingsPage {...settings} />);
  await plan();
  fireEvent.click(await button("Confirm reclaim"));
  await button("Retry same request");
  expect(screen.queryByText(receiptId)).toBeNull();
  rerender(<SettingsPage {...settings} capacityAccess={{ ...access, subject: "eve" }} />);
  expect(screen.queryByRole("button", { name: "Retry same request" })).toBeNull();
  expect((await screen.findByLabelText<HTMLInputElement>("TPU units")).value).toBe("");
});

it.each(["subject", "project", "authority"])("aborts and ignores a late preview on %s change", async (field) => {
  let finish: (value: Response) => void = () => {};
  const request = transport()
    .mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)))
    .mockResolvedValueOnce(reply({ ...capacity, active_tpu_units: 0 }));
  const { rerender } = render(<SettingsPage {...settings} />);
  await plan();
  rerender(
    <SettingsPage
      {...settings}
      defaultProject={field === "project" ? "next" : settings.defaultProject}
      capacityAccess={{
        ...access,
        subject: field === "subject" ? "eve" : "ada",
        authorityKey: field === "authority" ? "admin" : "read",
      }}
    />,
  );
  expect(request.mock.calls[1][1].signal?.aborted).toBe(true);
  await act(async () => finish(reply(preview)));
  expect(confirm()).toBeNull();
  expect(document.body.textContent).not.toContain("8 active");
  expect(request).toHaveBeenCalledTimes(3);
});
