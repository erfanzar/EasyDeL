// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { EyvanApiClient } from "../api/client";
import type { WebhookCreateInput } from "../types";
import { WebhookSettings } from "./GovernanceSettingsCard";
import { SettingsPage, type SettingsPageProps } from "./SettingsPage";

const props = (): SettingsPageProps => ({
  client: new EyvanApiClient("/api/v1", true),
  teamMode: true,
  canManageFleet: true,
  defaultOrg: "demo",
  defaultProject: "rl",
});
const open = (name: string) => fireEvent.click(screen.getByRole("button", { name }));
const nav = () => within(screen.getByRole("navigation", { name: "Settings sections" })).getAllByRole("button");

beforeEach(() => window.history.replaceState(null, "", "/"));
afterEach(cleanup);

it("shows one section at a time, without team management", async () => {
  render(<SettingsPage {...props()} />);
  expect(nav().map((b) => b.textContent)).toEqual([
    "Personal",
    "Assistant",
    "Storage",
    "Webhooks",
    "Projects and access",
  ]);
  await screen.findByRole("region", { name: "My API tokens" });
  expect(screen.queryByRole("region", { name: "Webhook subscriptions" })).toBeNull();
  expect(screen.queryByRole("region", { name: "Users" })).toBeNull();
  open("Webhooks");
  await screen.findByRole("region", { name: "Webhook subscriptions" });
  expect(screen.queryByRole("region", { name: "My API tokens" })).toBeNull();
  expect(nav().filter((b) => b.getAttribute("aria-current") === "page")).toHaveLength(1);
});

it("gives project admins Webhooks but no fleet sections, and drops drafts on scope or permission changes", async () => {
  const admin = { ...props(), canManageFleet: false, canManageProject: true };
  const { rerender } = render(<SettingsPage {...admin} section="webhooks" />);
  expect(nav().map((button) => button.textContent)).toEqual(["Personal", "Webhooks"]);
  fireEvent.change(await screen.findByLabelText("Webhook URL"), { target: { value: "https://draft.example.org" } });
  rerender(<SettingsPage {...admin} defaultOrg="other" section="webhooks" />);
  expect(screen.getByLabelText("Webhook URL")).toHaveProperty("value", "");
  rerender(<SettingsPage {...admin} defaultOrg="other" canManageProject={false} section="webhooks" />);
  await screen.findByRole("region", { name: "My API tokens" });
  expect(screen.queryByLabelText("Webhook URL")).toBeNull();
});

it("keeps unsaved edits when another section is opened", async () => {
  render(<SettingsPage {...props()} />);
  open("Webhooks");
  fireEvent.change(await screen.findByLabelText("Webhook URL"), { target: { value: "https://draft.example.org" } });
  open("Storage");
  open("Webhooks");
  expect(screen.getByLabelText<HTMLInputElement>("Webhook URL").value).toBe("https://draft.example.org");
});

it("follows the given section and falls back when the role cannot see it", async () => {
  const onSectionChange = vi.fn();
  const { rerender } = render(<SettingsPage {...props()} section="access" onSectionChange={onSectionChange} />);
  await screen.findByRole("region", { name: "Projects and role grants" });
  open("Storage");
  expect(onSectionChange).toHaveBeenCalledWith("storage");
  rerender(<SettingsPage {...props()} canManageFleet={false} section="access" onSectionChange={onSectionChange} />);
  await screen.findByRole("region", { name: "My API tokens" });
  expect(screen.queryByRole("region", { name: "Projects and role grants" })).toBeNull();
});

it("opens Assistant when OpenRouter sends the browser back", async () => {
  window.history.replaceState(null, "", "/#/settings?assistant=openrouter-connected");
  const onSectionChange = vi.fn();
  render(<SettingsPage {...props()} onSectionChange={onSectionChange} />);
  await screen.findByText(/OpenRouter is connected/);
  expect(onSectionChange).toHaveBeenCalledWith("assistant");
});

it("sends a test event and says whether it arrived", async () => {
  const url = "https://a.example.org";
  const testWebhook = vi
    .fn()
    .mockResolvedValueOnce({ delivered: false, error: "HTTPStatusError: HTTP 500" })
    .mockResolvedValueOnce({ delivered: true, error: null });
  const listWebhooks = async () => [{ id: "h1", org_id: "o", project_id: "p", url, entity_types: [], actions: [] }];
  render(<WebhookSettings client={{ listWebhooks, testWebhook }} defaultOrg="o" defaultProject="p" />);
  const send = await screen.findByRole<HTMLButtonElement>("button", { name: `Send test event to ${url}` });
  const region = screen.getByRole("region", { name: "Webhook subscriptions" });
  fireEvent.click(send);
  await waitFor(() =>
    expect(region.textContent).toContain(`Test event failed for ${url}. The address answered with HTTP 500.`),
  );
  await waitFor(() => expect(send.disabled).toBe(false));
  fireEvent.click(send);
  await waitFor(() => expect(region.textContent).toContain(`Test event delivered to ${url}.`));
  expect(region.textContent).not.toContain("Test event failed");
  expect(testWebhook.mock.calls.map(([id]) => id)).toEqual(["h1", "h1"]);
});

it("sends chosen webhook events by exact name and shows saved names it does not know", async () => {
  const hook = { id: "h1", org_id: "o", project_id: "p", url: "https://a.example.org", entity_types: ["workload"] };
  const createWebhook = vi.fn(async (input: WebhookCreateInput) => ({
    ...hook,
    id: "h2",
    url: input.url,
    entity_types: [],
    actions: input.actions ?? [],
  }));
  render(
    <WebhookSettings
      client={{ listWebhooks: async () => [{ ...hook, actions: ["workload.fialed"] }], createWebhook }}
      defaultOrg="o"
      defaultProject="p"
    />,
  );
  await screen.findByText("workload.fialed");
  expect(screen.getByText("Only for workload")).toBeTruthy();
  fireEvent.change(screen.getByLabelText("Webhook URL"), { target: { value: "https://b.example.org" } });
  fireEvent.change(screen.getByLabelText("Webhook signing secret"), { target: { value: "0123456789abcdef" } });
  fireEvent.click(screen.getByLabelText(/All events/));
  open("Add webhook");
  await screen.findByText(/Choose at least one event/);
  expect(createWebhook).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("checkbox", { name: "Workload failed" }));
  fireEvent.click(screen.getByRole("checkbox", { name: "workload.fialed" }));
  open("Add webhook");
  await waitFor(() => expect(createWebhook).toHaveBeenCalledOnce());
  expect(createWebhook.mock.calls[0][0]).toMatchObject({
    entity_types: [],
    actions: ["workload.failed", "workload.fialed"],
  });
});
