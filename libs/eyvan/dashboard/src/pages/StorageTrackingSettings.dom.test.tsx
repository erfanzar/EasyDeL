// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiError, EyvanApiClient } from "../api/client";
import type { StorageStatus } from "../types";
import { SettingsPage } from "./SettingsPage";
import { StorageTrackingSettings } from "./StorageTrackingSettings";
import type { AssistantSettingsClient } from "./AssistantProvidersSettings";
import type { PersonalTokenClient } from "./UsersPage";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const SAMPLE_STORAGE: StorageStatus = {
  configured: true,
  auto_create: false,
  config_path: "/Users/operator/.eyvan/storage.json",
  project: "example-project-a",
  monitoring: {
    bucket: "eyvan-monitoring-example-project-a",
    uri: "gs://eyvan-monitoring-example-project-a/tracking",
    location: "us-central1",
    prefix: "tracking",
  },
  regional: {
    "us-central2": {
      bucket: "eyvan_us-central2",
      uri: "gs://eyvan_us-central2",
      location: "us-central2",
    },
    "europe-west4": {
      bucket: "eyvan_europe-west4",
      uri: "gs://eyvan_europe-west4",
      location: "europe-west4",
    },
  },
  context: {
    on_gcp: false,
    project: "example-project-a",
    zone: "us-central2-b",
    region: "us-central2",
    accelerator_type: null,
    source: "storage-config",
  },
};

describe("StorageTrackingSettings", () => {
  it("renders configured regional and monitoring buckets, tracker health, and copyable CLI commands", async () => {
    const writeText = vi.fn(async () => undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    const onNotify = vi.fn();

    render(
      <StorageTrackingSettings
        client={{
          getStorageStatus: vi.fn(async () => SAMPLE_STORAGE),
          listRuns: vi.fn(async () => []),
        }}
        defaultOrg="default"
        defaultProject="default"
        onNotify={onNotify}
      />,
    );

    const panel = screen.getByRole("region", { name: "Storage and experiment tracking" });
    expect(await within(panel).findByText("gs://eyvan-monitoring-example-project-a/tracking")).toBeDefined();
    expect(within(panel).getByText("eyvan_us-central2")).toBeDefined();
    expect(within(panel).getByText("eyvan_europe-west4")).toBeDefined();
    expect(within(panel).getByText("example-project-a")).toBeDefined();
    expect(await within(panel).findByText("Tracker Online")).toBeDefined();

    // Copy CLI command button works with feedback.
    fireEvent.click(within(panel).getByRole("button", { name: "Copy eyvan track pull --watch 5" }));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith("eyvan track pull --watch 5"));
    expect(onNotify).toHaveBeenCalledWith('Copied "eyvan track pull --watch 5"');

    // Copy regional bucket URI works too.
    fireEvent.click(within(panel).getByRole("button", { name: "Copy us-central2 bucket URI" }));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith("gs://eyvan_us-central2"));
  });

  it("handles 404 from older servers gracefully without rendering an error alert", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (String(input) === "/api/v1/storage/status") {
        return new Response(JSON.stringify({ detail: "Not Found" }), { status: 404 });
      }
      return new Response(JSON.stringify({ detail: "No tracker configured" }), { status: 503 });
    });

    const client = new EyvanApiClient("/api/v1", false);
    render(<StorageTrackingSettings client={client} defaultOrg="default" defaultProject="default" />);

    expect(await screen.findByText(/does not expose/)).toBeDefined();
    expect(screen.queryByRole("alert")).toBeNull();
    // Quick CLI commands stay available even on older servers.
    expect(screen.getByText("eyvan storage init")).toBeDefined();
    expect(screen.getByText("eyvan track pull --watch 5")).toBeDefined();
  });

  it("surfaces tracker 503 status cleanly and recovers storage read errors via Retry", async () => {
    const getStorageStatus = vi
      .fn<() => Promise<StorageStatus | null>>()
      .mockRejectedValueOnce(new ApiError("Eyvan API request failed with 500: boom", 500))
      .mockResolvedValueOnce(SAMPLE_STORAGE);

    render(
      <StorageTrackingSettings
        client={{
          getStorageStatus,
          listRuns: vi.fn(async () => {
            throw new ApiError("No tracker configured", 503);
          }),
        }}
        defaultOrg="default"
        defaultProject="default"
      />,
    );

    expect(await screen.findByRole("alert")).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("eyvan_us-central2")).toBeDefined();
    expect(await screen.findByText("Tracker Offline")).toBeDefined();
  });

  it("mounts inside SettingsPage for fleet admins", async () => {
    const teamClient: PersonalTokenClient = {
      listTeamTokens: vi.fn(async () => []),
      createTeamToken: vi.fn(),
      revokeTeamToken: vi.fn(),
    };
    const assistantClient: AssistantSettingsClient = {
      listAssistantProviders: vi.fn(async () => ({ providers: [], can_manage: true })),
      listAssistantPresets: vi.fn(async () => []),
      discoverAssistantModels: vi.fn(),
      createAssistantProvider: vi.fn(),
      updateAssistantProvider: vi.fn(),
      deleteAssistantProvider: vi.fn(),
      startOpenRouterSignIn: vi.fn(),
      getClaudeCodeStatus: vi.fn(),
      startClaudeCodeLogin: vi.fn(),
    };

    render(
      <SettingsPage
        client={{
          ...teamClient,
          ...assistantClient,
          getStorageStatus: vi.fn(async () => SAMPLE_STORAGE),
          listRuns: vi.fn(async () => []),
        }}
        teamMode={false}
        canManageFleet
        defaultOrg="default"
        defaultProject="default"
        section="storage"
      />,
    );

    expect(await screen.findByRole("region", { name: "Storage and experiment tracking" })).toBeDefined();
    expect(await screen.findByText("eyvan_us-central2")).toBeDefined();
  });

  it("lets fleet admins edit project, auto-create, monitoring, and regional buckets", async () => {
    const onNotify = vi.fn();
    let current: StorageStatus = structuredClone(SAMPLE_STORAGE);
    const updateStorageConfig = vi.fn(async (input) => {
      const next = structuredClone(current);
      if (input.clear_project || input.project === null) next.project = null;
      else if (input.project !== undefined) next.project = input.project;
      if (input.auto_create !== undefined) next.auto_create = input.auto_create;
      if (input.clear_monitoring || input.monitoring === null) next.monitoring = null;
      else if (input.monitoring) {
        const bucket = input.monitoring.bucket ?? next.monitoring?.bucket ?? "";
        const location = input.monitoring.location ?? next.monitoring?.location ?? "us-central1";
        const prefix = (input.monitoring.prefix ?? next.monitoring?.prefix ?? "").replace(/^\/+/, "");
        next.monitoring = { bucket, location, prefix, uri: prefix ? `gs://${bucket}/${prefix}` : `gs://${bucket}` };
      }
      for (const r of input.remove_regions ?? []) delete next.regional[r];
      for (const [r, b] of Object.entries(input.regional ?? {})) {
        next.regional[r] = { bucket: String(b), location: r, uri: `gs://${b}` };
      }
      next.context = { ...next.context, project: next.project ?? next.context.project };
      current = next;
      return structuredClone(current);
    });

    render(
      <StorageTrackingSettings
        client={{
          getStorageStatus: vi.fn(async () => structuredClone(current)),
          updateStorageConfig,
          listRuns: vi.fn(async () => []),
        }}
        defaultOrg="default"
        defaultProject="default"
        onNotify={onNotify}
      />,
    );

    const panel = screen.getByRole("region", { name: "Storage and experiment tracking" });
    expect(await within(panel).findByDisplayValue("example-project-a")).toBeDefined();

    // Update default project, monitoring settings (including leading slash normalization), and auto-create.
    fireEvent.change(within(panel).getByLabelText("Default GCP project"), { target: { value: "example-project-b" } });
    fireEvent.change(within(panel).getByLabelText("Monitoring bucket"), { target: { value: "demo-eu-west4" } });
    fireEvent.change(within(panel).getByLabelText("Monitoring location"), { target: { value: "europe-west4" } });
    fireEvent.change(within(panel).getByLabelText("Monitoring prefix"), { target: { value: "/eyvan-tracking" } });
    fireEvent.click(within(panel).getByLabelText("Auto-create missing regional buckets"));
    fireEvent.click(within(panel).getByRole("button", { name: "Save storage settings" }));

    await waitFor(() => expect(updateStorageConfig).toHaveBeenCalledTimes(1));
    expect(updateStorageConfig).toHaveBeenLastCalledWith({
      project: "example-project-b",
      auto_create: true,
      monitoring: { bucket: "demo-eu-west4", location: "europe-west4", prefix: "eyvan-tracking" },
    });
    expect(await within(panel).findByText("gs://demo-eu-west4/eyvan-tracking")).toBeDefined();
    expect(within(panel).getByText("example-project-b")).toBeDefined();
    expect(within(panel).getByText("Enabled")).toBeDefined();

    // Add a new regional bucket.
    fireEvent.change(within(panel).getByLabelText("Regional bucket region"), { target: { value: "us-east5" } });
    fireEvent.change(within(panel).getByLabelText("Regional bucket name"), { target: { value: "demo-east5" } });
    fireEvent.click(within(panel).getByRole("button", { name: "Add bucket" }));

    await waitFor(() => expect(updateStorageConfig).toHaveBeenCalledWith({ regional: { "us-east5": "demo-east5" } }));
    expect(await within(panel).findByText("demo-east5")).toBeDefined();

    // Edit an existing regional bucket row and save.
    fireEvent.click(within(panel).getByRole("button", { name: "Edit europe-west4 regional bucket" }));
    expect((within(panel).getByLabelText("Regional bucket region") as HTMLInputElement).value).toBe("europe-west4");
    fireEvent.change(within(panel).getByLabelText("Regional bucket name"), { target: { value: "demo-eu-west4" } });
    fireEvent.click(within(panel).getByRole("button", { name: "Update bucket" }));
    await waitFor(() =>
      expect(updateStorageConfig).toHaveBeenCalledWith({ regional: { "europe-west4": "demo-eu-west4" } }),
    );
    expect(await within(panel).findByText("demo-eu-west4")).toBeDefined();

    // Remove a regional bucket row.
    fireEvent.click(within(panel).getByRole("button", { name: "Remove us-central2 regional bucket" }));
    const removal = screen.getByRole("dialog", { name: "Remove the us-central2 bucket?" });
    expect(removal.textContent).toContain("files stay in Google Cloud");
    expect(updateStorageConfig).not.toHaveBeenCalledWith({ remove_regions: ["us-central2"] });
    fireEvent.click(within(removal).getByRole("button", { name: "Remove bucket" }));
    await waitFor(() => expect(updateStorageConfig).toHaveBeenCalledWith({ remove_regions: ["us-central2"] }));
    await waitFor(() => expect(within(panel).queryByText("eyvan_us-central2")).toBeNull());

    // Clear monitoring bucket.
    fireEvent.click(within(panel).getByRole("button", { name: "Clear monitoring bucket" }));
    const clearing = screen.getByRole("dialog", { name: "Clear the monitoring bucket?" });
    expect(updateStorageConfig).not.toHaveBeenCalledWith({ clear_monitoring: true });
    fireEvent.click(within(clearing).getByRole("button", { name: "Clear monitoring" }));
    await waitFor(() => expect(updateStorageConfig).toHaveBeenCalledWith({ clear_monitoring: true }));
    expect(await within(panel).findByText(/Not configured/)).toBeDefined();
    expect(onNotify).toHaveBeenCalledWith("Storage configuration saved");
  });

  it("keeps unsaved storage settings when a regional bucket is saved", async () => {
    const next = structuredClone(SAMPLE_STORAGE);
    next.regional["us-east5"] = { bucket: "new-bucket", uri: "gs://new-bucket", location: "us-east5" };
    render(
      <StorageTrackingSettings
        client={{ getStorageStatus: async () => SAMPLE_STORAGE, updateStorageConfig: async () => next }}
        defaultOrg="default"
        defaultProject="default"
      />,
    );
    const project = await screen.findByLabelText<HTMLInputElement>("Default GCP project");
    await waitFor(() => expect(project.value).toBe("example-project-a"));
    fireEvent.change(project, { target: { value: "draft-project" } });
    fireEvent.change(screen.getByLabelText("Regional bucket region"), { target: { value: "us-east5" } });
    fireEvent.change(screen.getByLabelText("Regional bucket name"), { target: { value: "new-bucket" } });
    fireEvent.click(screen.getByRole("button", { name: "Add bucket" }));
    await screen.findByText("new-bucket");
    expect(project.value).toBe("draft-project");
  });

  it("surfaces storage config API validation errors without crashing", async () => {
    const updateStorageConfig = vi.fn(async () => {
      throw new ApiError("invalid GCP project ID 'BAD!'", 400);
    });

    render(
      <StorageTrackingSettings
        client={{
          getStorageStatus: vi.fn(async () => SAMPLE_STORAGE),
          updateStorageConfig,
          listRuns: vi.fn(async () => []),
        }}
        defaultOrg="default"
        defaultProject="default"
      />,
    );

    const panel = screen.getByRole("region", { name: "Storage and experiment tracking" });
    fireEvent.change(await within(panel).findByLabelText("Default GCP project"), { target: { value: "BAD!" } });
    fireEvent.click(within(panel).getByRole("button", { name: "Save storage settings" }));

    const alert = await within(panel).findByRole("alert");
    expect(alert.textContent).toContain("invalid GCP project ID");
  });
});
