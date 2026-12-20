// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { EyvanApiClient } from "../api/client";
import { getMockWorkload, mockWorkloads } from "../api/mockData";
import { SettingsPage } from "./SettingsPage";
import { WorkloadDetailPage } from "./WorkloadDetailPage";

const client = new EyvanApiClient("/api/v1", false, { orgId: "wrong", projectId: "wrong" });
const watchAccess = { client, subject: "ada", canWrite: true, guard: <T,>(read: () => Promise<T>) => read() };
const scope = { org_id: "lab", project_id: "train" };
const workload = getMockWorkload(mockWorkloads[0].id)!;
const onAction = vi.fn();
const detail = (subject = "ada", project = "train", id = "job") => (
  <WorkloadDetailPage
    workload={{ ...workload, org: "lab", project, id }}
    onBack={vi.fn()}
    onAction={onAction}
    canOperate={false}
    loadCost={() => new Promise(() => {})}
    loadExplanation={() => new Promise(() => {})}
    watchAccess={{ ...watchAccess, subject }}
  />
);
const receipt = {
  watch_id: "w1",
  workload_id: "job",
  destination_id: "ops",
  active: true,
  expires_at: "2099-12-01T10:00:00Z",
  source_sequence: 4,
  attempt: 1,
  event_types: [],
  replayed: false,
  delivery: { status: "ready", delivered_sequence: 15, attempts: 0, last_error: null, next_attempt_at: null },
};
const page = { watches: [receipt], destination_ids: ["inbox", "ops"], next_cursor: null };
const alert = {
  alert_id: "w1.6.digest",
  action: "workload.running",
  signals: ["workload.running", "workload.resumed"],
  restore_confirmed: false,
  sequence: 6,
  timestamp: "2026-10-10T10:00:00Z",
  attempt: 2,
  state: "running",
  acknowledged: false,
};
const alerts = { watch_id: "w1", workload_id: "job", alerts: [alert], next_cursor: null, resume_cursor: "resume" };
const reply = (data: unknown, status = 200) => Response.json(data, { status });
function transport() {
  const request = vi.fn<(url: string, init: RequestInit) => Promise<Response>>();
  vi.stubGlobal("fetch", request);
  return request;
}
const button = (name: string) => screen.findByRole("button", { name });
const open = () => fireEvent.click(screen.getByRole("tab", { name: "My alerts" }));
const url = (path: string) => new URL(path, "https://example.test");

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

it("uses only approved destinations, writes on opt-in and retries the same intent with the same key", async () => {
  const storage = vi.spyOn(Storage.prototype, "setItem");
  const request = transport()
    .mockResolvedValueOnce(reply({ ...page, watches: [] }))
    .mockResolvedValueOnce(reply({ detail: "Bearer secret-value" }, 503))
    .mockResolvedValueOnce(reply({ ...receipt, replayed: true }));
  render(detail());
  open();
  const select = await screen.findByRole<HTMLSelectElement>("combobox", { name: "Destination" });
  expect(select.value).toBe("inbox");
  expect([...select.options].map((o) => o.value)).toEqual(page.destination_ids);
  const [path, init] = request.mock.calls[0];
  expect(url(path).pathname).toBe("/api/v1/watches");
  expect(Object.fromEntries(url(path).searchParams)).toMatchObject({ ...scope, workload_id: "job" });
  expect(init.cache).toBe("no-store");
  fireEvent.change(select, { target: { value: "ops" } });
  expect(request).toHaveBeenCalledTimes(1);
  fireEvent.click(await button("Create watch"));
  await screen.findByRole("alert");
  expect(document.body.textContent).not.toContain("secret-value");
  expect(select.value).toBe("ops");
  fireEvent.click(await button("Create watch"));
  await button("View alerts");
  const key = new Headers(request.mock.calls[1][1].headers).get("Idempotency-Key");
  expect(key).toBeTruthy();
  for (const [path, init] of request.mock.calls.slice(1)) {
    expect(path).toBe("/api/v1/watches");
    expect(init.method).toBe("POST");
    expect(new Headers(init.headers).get("Idempotency-Key")).toBe(key);
    expect(JSON.parse(String(init.body))).toEqual({ ...scope, workload_id: "job", destination_id: "ops" });
  }
  expect(storage).not.toHaveBeenCalled();
});

it("does not silently switch a revoked destination to inbox on refresh", async () => {
  const request = transport()
    .mockResolvedValueOnce(reply(page))
    .mockResolvedValueOnce(reply({ ...page, destination_ids: ["inbox"] }))
    .mockResolvedValueOnce(reply({ ...receipt, watch_id: "w2", destination_id: "inbox" }));
  render(detail());
  open();
  fireEvent.change(await screen.findByRole("combobox"), { target: { value: "ops" } });
  fireEvent.click(await button("Refresh watches"));
  const select = await screen.findByRole<HTMLSelectElement>("combobox");
  expect(select.value).toBe("");
  fireEvent.click(await button("Create watch"));
  expect(request).toHaveBeenCalledTimes(2);
  fireEvent.change(select, { target: { value: "inbox" } });
  fireEvent.click(await button("Create watch"));
  await waitFor(() => expect(screen.getAllByRole("button", { name: "View alerts" })).toHaveLength(2));
  expect(JSON.parse(String(request.mock.calls[2][1].body)).destination_id).toBe("inbox");
  expect(screen.getAllByRole("button", { name: "Mute delivery" })).toHaveLength(1);
});

it("rejects another watch's alerts and a mismatched acknowledgment", async () => {
  transport()
    .mockResolvedValueOnce(reply(page))
    .mockResolvedValueOnce(reply({ ...alerts, watch_id: "w2" }))
    .mockResolvedValueOnce(reply(alerts))
    .mockResolvedValueOnce(reply({ alert_id: "a2", acknowledged: true }));
  render(detail());
  open();
  fireEvent.click(await button("View alerts"));
  await screen.findByRole("alert");
  expect(screen.queryByText(/workload.resumed/)).toBeNull();
  fireEvent.click(await button("Refresh alerts"));
  fireEvent.click(await button("Acknowledge"));
  await screen.findByText(/could not confirm acknowledgment/i);
  expect(screen.queryByText("Acknowledged")).toBeNull();
});

it("pages through alerts without implicit acknowledgment and stops only the watch", async () => {
  const storage = vi.spyOn(Storage.prototype, "setItem");
  const request = transport()
    .mockResolvedValueOnce(reply(page))
    .mockResolvedValueOnce(reply({ ...alerts, next_cursor: "opaque+1" }))
    .mockResolvedValueOnce(reply({ ...alerts, alerts: [{ ...alert, alert_id: "a2", signals: ["<img src=x>"] }] }))
    .mockResolvedValueOnce(reply({ alert_id: alert.alert_id, acknowledged: true, replayed: false }))
    .mockResolvedValueOnce(reply({ ...receipt, active: false }));
  render(detail());
  open();
  fireEvent.click(await button("View alerts"));
  await screen.findByText(/restore not verified/i);
  fireEvent.click(await button("Load more alerts"));
  await waitFor(() => expect(screen.getAllByRole("button", { name: "Acknowledge" })).toHaveLength(2));
  expect(document.querySelector('img[src="x"]')).toBeNull();
  expect(request.mock.calls.map(([, init]) => init.method ?? "GET")).toEqual(["GET", "GET", "GET"]);
  const more = url(request.mock.calls[2][0]);
  expect(more.pathname).toBe("/api/v1/alerts");
  expect(Object.fromEntries(more.searchParams)).toMatchObject({ ...scope, watch_id: "w1", cursor: "opaque+1" });
  fireEvent.click(screen.getAllByRole("button", { name: "Acknowledge" })[0]);
  await screen.findByText("Acknowledged");
  expect(screen.getAllByRole("button", { name: "Acknowledge" })).toHaveLength(1);
  expect(request.mock.calls[3]).toMatchObject([
    "/api/v1/alerts/w1.6.digest/ack?org_id=lab&project_id=train",
    { method: "POST" },
  ]);
  fireEvent.click(await button("Stop watch"));
  await screen.findByText(/no active watches/i);
  expect(request.mock.calls[4]).toMatchObject(["/api/v1/watches/w1?org_id=lab&project_id=train", { method: "DELETE" }]);
  expect(onAction).not.toHaveBeenCalled();
  expect(storage).not.toHaveBeenCalled();
});

it("retries dead letters only on request, then mutes and unmutes without leaking delivery errors", async () => {
  const delivery = (status: string) => ({
    ...receipt,
    delivery: { ...receipt.delivery, status, last_error: "<svg onload=bad()> token=private-key" },
  });
  const request = transport()
    .mockResolvedValueOnce(reply({ ...page, watches: [delivery("dead_letter")] }))
    .mockResolvedValueOnce(reply(delivery("retrying")))
    .mockResolvedValueOnce(reply(delivery("muted")))
    .mockResolvedValueOnce(reply(receipt));
  render(detail());
  open();
  await screen.findByText(/dead letter/i);
  expect(document.body.textContent).not.toContain("private-key");
  expect(request).toHaveBeenCalledTimes(1);
  for (const [index, label] of ["Retry delivery", "Mute delivery", "Unmute delivery"].entries()) {
    fireEvent.click(await button(label));
    const [path, init] = request.mock.calls[index + 1];
    expect(path).toBe("/api/v1/watches/w1/delivery");
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toEqual({ ...scope, action: ["retry", "mute", "unmute"][index] });
  }
  await screen.findByText(/ready/i);
  expect(screen.queryByRole("button", { name: "Retry delivery" })).toBeNull();
});

it("clears private rows, selection and pending reads across subject, project and workload changes", async () => {
  let finish!: (value: Response) => void;
  const request = transport()
    .mockResolvedValueOnce(reply(page))
    .mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)))
    .mockResolvedValueOnce(reply(page))
    .mockResolvedValueOnce(reply(page))
    .mockResolvedValueOnce(reply({ ...page, watches: [] }));
  const view = render(detail());
  open();
  fireEvent.click(await button("View alerts"));
  await waitFor(() => expect(request).toHaveBeenCalledTimes(2));
  for (const next of [detail("bob"), detail("bob", "eval"), detail("bob", "eval", "other")]) {
    fireEvent.change(screen.getByRole("combobox", { name: "Destination" }), { target: { value: "ops" } });
    view.rerender(next);
    expect(screen.queryByText(/expires/i)).toBeNull();
    expect((await screen.findByRole<HTMLSelectElement>("combobox", { name: "Destination" })).value).toBe("inbox");
  }
  expect(request.mock.calls[1][1].signal?.aborted).toBe(true);
  await act(async () => finish(reply(alerts)));
  expect(screen.queryByRole("button", { name: "Acknowledge" })).toBeNull();
  expect(Object.fromEntries(url(request.mock.calls[4][0]).searchParams)).toMatchObject({
    project_id: "eval",
    workload_id: "other",
  });
});

it("discards a late watch creation after switching people and never reuses their retry key", async () => {
  let finish!: (value: Response) => void;
  const empty = { ...page, watches: [] };
  const request = transport()
    .mockResolvedValueOnce(reply(empty))
    .mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)))
    .mockResolvedValueOnce(reply(empty))
    .mockResolvedValueOnce(reply(receipt));
  const view = render(detail());
  open();
  fireEvent.change(await screen.findByRole("combobox"), { target: { value: "ops" } });
  fireEvent.click(await button("Create watch"));
  view.rerender(detail("bob"));
  await screen.findByText(/no active watches/i);
  expect(request.mock.calls[1][1].signal?.aborted).toBe(true);
  await act(async () => finish(reply(receipt)));
  expect(screen.queryByRole("button", { name: "View alerts" })).toBeNull();
  fireEvent.change(await screen.findByRole("combobox"), { target: { value: "ops" } });
  fireEvent.click(await button("Create watch"));
  await button("View alerts");
  const key = (n: number) => new Headers(request.mock.calls[n][1].headers).get("Idempotency-Key");
  expect(key(1)).not.toBe(key(3));
});

it("lists just active project watches in Settings for a reader, with pagination and no mutations", async () => {
  const request = transport()
    .mockResolvedValueOnce(
      reply({ ...page, watches: [receipt, { ...receipt, active: false, workload_id: "old" }], next_cursor: "second" }),
    )
    .mockResolvedValueOnce(reply({ ...page, watches: [{ ...receipt, watch_id: "w2", workload_id: "job2" }] }));
  render(
    <SettingsPage
      client={client}
      teamMode={false}
      canManageFleet={false}
      defaultOrg="lab"
      defaultProject="train"
      watchAccess={{ ...watchAccess, canWrite: false }}
    />,
  );
  await screen.findByText("job");
  expect(screen.queryByText("old")).toBeNull();
  expect(screen.getByText(/expires/i)).toBeDefined();
  expect(url(request.mock.calls[0][0]).searchParams.has("workload_id")).toBe(false);
  fireEvent.click(await button("Load more watches"));
  await screen.findByText("job2");
  expect(Object.fromEntries(url(request.mock.calls[1][0]).searchParams)).toMatchObject({ ...scope, cursor: "second" });
  expect(screen.queryByRole("button", { name: /stop watch|mute delivery|create watch/i })).toBeNull();
});
