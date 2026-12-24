// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AddTpuModal, type AttachmentClient } from "./components/AddTpuModal";
import { EyvanApiClient, formatErrorDetail } from "./api/client";
import { mockAttachmentPlan, mockDiscoveredTpus } from "./api/mockData";
import { FleetPage } from "./pages/FleetPage";
import type { AttachmentInput, AttachmentJob, AttachmentPlan, DiscoveredTpus } from "./types";

const input: AttachmentInput = { target: "alice@203.0.113.20", kind: "ssh", fleet: null, project: null, zone: null };
const running: AttachmentJob = {
  id: "a".repeat(32),
  target: input.target,
  status: "running",
  progress: ["Installing worker"],
  result: null,
  error: null,
  started_at: "2026-10-25T10:00:00Z",
  finished_at: null,
};
const succeeded: AttachmentJob = {
  ...running,
  status: "succeeded",
  progress: ["Installing worker", "Opening tunnel"],
  result: { fleet: "tpu-demo", ready: true, cells: [], submit: 'init(fleet="tpu-demo")', limitations: [] },
  finished_at: "2026-10-25T10:01:00Z",
};

function client(): AttachmentClient {
  return {
    planAttachment: vi.fn(async (request) => mockAttachmentPlan(request)),
    startAttachment: vi.fn(async () => running),
    getAttachment: vi.fn(async () => succeeded),
    listAttachments: vi.fn(async () => []),
  };
}

const close = vi.fn();
const connected = vi.fn(async () => {});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

function openCloudTpus(): HTMLElement {
  fireEvent.click(screen.getByRole("tab", { name: /^Cloud TPUs/ }));
  return screen.getByRole("region", { name: "TPUs in your Google Cloud" });
}

function enterSshHost() {
  fireEvent.click(screen.getByRole("radio", { name: "Machine over SSH" }));
  fireEvent.change(screen.getByLabelText("SSH host or IP"), { target: { value: input.target } });
}

async function preview(api: AttachmentClient) {
  render(<AddTpuModal open client={api} onClose={close} onConnected={connected} />);
  enterSshHost();
  fireEvent.click(screen.getByRole("button", { name: "Check connection" }));
  await screen.findByRole("region", { name: "Attachment preview" });
}

const primary = "primary@example.com";
const other = "other@example.com";
const skipped = { restricted: "listing denied" };
const shared = { ...mockDiscoveredTpus.tpus[1], accounts: [primary, other] };
const discovery: DiscoveredTpus = {
  ...mockDiscoveredTpus,
  account: primary,
  skipped,
  accounts: [
    { account: primary, active: true, enabled: true, projects: mockDiscoveredTpus.projects, skipped, error: null },
    { account: other, active: false, enabled: true, projects: [shared.project], skipped, error: null },
  ],
  tpus: [{ ...mockDiscoveredTpus.tpus[0], accounts: [primary] }, shared],
};

function renderDiscovery(snapshot = discovery) {
  const api = {
    ...client(),
    listDiscoveredTpus: vi.fn<NonNullable<AttachmentClient["listDiscoveredTpus"]>>().mockResolvedValue(snapshot),
    setDiscoveryAccounts: vi.fn(async (_accounts: string[]) => {}),
  };
  render(
    <FleetPage
      cells={[]}
      leases={[]}
      onRefresh={async () => {}}
      loadWarmth={async () => ({ observed_at: "", pools: [] })}
      loadBilling={async () => ({
        observed_at: "",
        accrued_cost: 0,
        idle_cost: 0,
        cells: 0,
        billed_seconds: 0,
        idle_seconds: 0,
        unpriced_cells: 0,
      })}
      loadLaunchLatency={async () => ({ observed_at: "", pools: [] })}
      attachmentClient={api}
    />,
  );
  return { api, panel: within(openCloudTpus()) };
}

describe("Google Cloud discovery", () => {
  it.each([null, 0])("rechecks a pending inventory on first load (discovered_at: %s)", async (discovered_at) => {
    vi.useFakeTimers();
    const { api, panel } = renderDiscovery({ discovered_at, projects: [], tpus: [], skipped: {} });
    await act(async () => {});
    expect(panel.getByRole("status").textContent).toContain("reading your GCP projects");
    api.listDiscoveredTpus.mockResolvedValue(discovery);
    await act(() => vi.advanceTimersByTimeAsync(5000));
    expect(panel.getByText(shared.fleet)).toBeTruthy();
  });

  it("keeps polling when the new login is already enabled but its projects have not been scanned", async () => {
    vi.useFakeTimers();
    const login = { account: other, active: false, enabled: false, projects: [], skipped: {}, error: null };
    const empty = { ...discovery, projects: [], tpus: [], skipped: {}, accounts: [login] };
    const { api, panel } = renderDiscovery(empty);
    await act(async () => {});
    const enabled = { ...login, enabled: true };
    api.listDiscoveredTpus
      .mockResolvedValueOnce({ ...empty, discovered_at: null, accounts: [enabled] })
      .mockResolvedValue({
        ...empty,
        accounts: [{ ...enabled, projects: [shared.project] }],
        projects: [shared.project],
        tpus: [{ ...shared, accounts: [other] }],
      });
    fireEvent.click(panel.getByRole("checkbox", { name: `Discover as ${other}` }));
    fireEvent.click(panel.getByRole("button", { name: "Apply accounts" }));
    await act(async () => {});
    expect(api.setDiscoveryAccounts).toHaveBeenCalledWith([other]);
    expect(panel.getByText("Scanning projects…")).toBeTruthy();
    expect(panel.queryByText(/No TPU VMs observed/)).toBeNull();
    await act(() => vi.advanceTimersByTimeAsync(3000));
    expect(panel.getByText(shared.fleet)).toBeTruthy();
    expect(panel.getByText("1 TPU in 1 project")).toBeTruthy();
  });

  it("counts a shared TPU for both identities but lists it and overlapping failures only once", async () => {
    const { panel } = renderDiscovery();
    await panel.findByText(shared.fleet);
    expect(panel.getByText("2 TPUs in 2 projects")).toBeTruthy();
    expect(panel.getByText("1 TPU in 1 project")).toBeTruthy();
    expect(panel.getByText(/Active/)).toBeTruthy();
    expect(panel.getAllByText(/listing denied/)).toHaveLength(1);
    const project = panel.getByLabelText("Filter by project");
    const zone = panel.getByLabelText("Filter by zone");
    fireEvent.change(zone, { target: { value: discovery.tpus[0].zone } });
    expect(panel.queryByText(shared.fleet)).toBeNull();
    fireEvent.change(zone, { target: { value: "" } });
    fireEvent.change(project, { target: { value: shared.project } });
    expect(panel.queryByText(discovery.tpus[0].fleet)).toBeNull();
    expect(panel.getByText(shared.fleet)).toBeTruthy();
  });

  it("keeps incomplete scans out of empty counts and folds long failure lists above the inventory", async () => {
    const missing = ["blocked-a", "blocked-b", "blocked-c", "blocked-d", "blocked-e", "blocked-f"];
    const { panel } = renderDiscovery({
      ...mockDiscoveredTpus,
      projects: [shared.project, "empty", ...missing],
      tpus: [shared],
      skipped: Object.fromEntries(missing.map((name) => [name, "listing denied"])),
    });
    await panel.findByText(shared.fleet);
    expect(panel.getByText(/Listed across/).textContent).toContain("1 empty project, 6 incomplete projects");
    expect(panel.getByText(/empty \(0\)/).textContent).toContain("blocked-a (unknown)");
    expect(panel.getByText(/blocked-a: skipped/).closest("details")?.open).toBe(false);
  });

  it("labels partial TPU results without discarding the nodes that were listed", async () => {
    const { panel } = renderDiscovery({
      ...mockDiscoveredTpus,
      skipped: { [shared.project]: "unreachable locations: us-east5-b" },
    });
    await panel.findByText(shared.fleet);
    expect(panel.getByText(/Listed across/).textContent).toContain(`${shared.project} (1, incomplete)`);
  });

  it.each([primary, other])("previews and connects the shared TPU as %s", async (account) => {
    const { api, panel } = renderDiscovery();
    await panel.findByText(shared.fleet);
    const filter = panel.getByLabelText<HTMLSelectElement>("Filter by account");
    expect(filter.selectedOptions[0].textContent).toBe("All accounts");
    if (account === other) {
      fireEvent.change(filter, { target: { value: other } });
      expect(panel.queryByText(discovery.tpus[0].fleet)).toBeNull();
    }
    fireEvent.click(panel.getByRole("button", { name: "Connect" }));
    const facts = await screen.findByRole("region", { name: "Attachment preview" });
    expect(facts.textContent).toContain(account);
    const request = vi.mocked(api.planAttachment).mock.calls[0][0];
    expect(request).toMatchObject({ account, target: shared.name });
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Connect" }));
    await waitFor(() => expect(api.startAttachment).toHaveBeenCalledWith(request));
  });

  it("shows account-level errors with no projects and refetches past a pending scan when disabling all", async () => {
    vi.useFakeTimers();
    const failed = { account: other, active: false, enabled: true, projects: [], skipped: {}, error: "Login expired" };
    const empty = { ...discovery, projects: [], tpus: [], skipped: {}, accounts: [failed] };
    const { api, panel } = renderDiscovery(empty);
    await act(async () => {});
    expect(panel.getByText(/Login expired/)).toBeTruthy();
    expect(panel.getByText("0 TPUs in 0 projects")).toBeTruthy();
    api.listDiscoveredTpus
      .mockResolvedValueOnce({ discovered_at: null, projects: [], skipped: {}, tpus: [] })
      .mockResolvedValue({ ...empty, accounts: [{ ...failed, enabled: false, error: null }] });
    fireEvent.click(panel.getByRole("checkbox", { name: `Discover as ${other}` }));
    expect(api.setDiscoveryAccounts).not.toHaveBeenCalled();
    fireEvent.click(panel.getByRole("button", { name: "Apply accounts" }));
    await act(async () => {});
    expect(api.setDiscoveryAccounts).toHaveBeenCalledWith([]);
    expect(api.listDiscoveredTpus).toHaveBeenCalledTimes(2);
    await act(() => vi.advanceTimersByTimeAsync(5000));
    expect(panel.getByText(/Disabled/)).toBeTruthy();
    fireEvent.click(panel.getByRole("checkbox", { name: `Discover as ${other}` }));
    api.setDiscoveryAccounts.mockRejectedValueOnce(new Error("Could not save accounts"));
    fireEvent.click(panel.getByRole("button", { name: "Apply accounts" }));
    await act(async () => {});
    expect(api.setDiscoveryAccounts).toHaveBeenLastCalledWith([other]);
    expect(panel.getByText(/Could not save accounts/)).toBeTruthy();
  });

  it("keeps submitted accounts checked while a stale snapshot is replaced and stops fast polling afterwards", async () => {
    vi.useFakeTimers();
    const { api, panel } = renderDiscovery();
    await act(async () => {});
    const selected = () => panel.getByRole<HTMLInputElement>("checkbox", { name: `Discover as ${primary}` });
    fireEvent.click(selected());
    fireEvent.click(panel.getByRole("button", { name: "Apply accounts" }));
    await act(async () => {});
    expect(api.setDiscoveryAccounts).toHaveBeenCalledWith([other]);
    expect(selected().disabled).toBe(true);
    expect(selected().checked).toBe(false);
    const updated = {
      ...discovery,
      accounts: discovery.accounts?.map((a) => ({ ...a, enabled: a.account === other })),
      tpus: [{ ...shared, accounts: [other] }],
    };
    api.listDiscoveredTpus.mockResolvedValueOnce({ ...updated, discovered_at: 0 }).mockResolvedValue(updated);
    await act(() => vi.advanceTimersByTimeAsync(3000));
    expect(selected().disabled).toBe(true);
    await act(() => vi.advanceTimersByTimeAsync(5000));
    expect(selected().disabled).toBe(false);
    expect(panel.queryByText(discovery.tpus[0].fleet)).toBeNull();
    await act(() => vi.advanceTimersByTimeAsync(10_000));
    expect(api.listDiscoveredTpus).toHaveBeenCalledTimes(4);
  });

  it("excludes a disabled gcloud default even from a cached shared row", async () => {
    const { api, panel } = renderDiscovery({
      ...discovery,
      accounts: discovery.accounts?.map((a) => ({ ...a, enabled: a.account === other })),
    });
    await panel.findByText(shared.fleet);
    fireEvent.click(panel.getByRole("button", { name: "Connect" }));
    await screen.findByRole("region", { name: "Attachment preview" });
    expect(vi.mocked(api.planAttachment).mock.calls[0][0].account).toBe(other);
    const picker = screen.getByLabelText<HTMLSelectElement>("GCP account");
    expect(Array.from(picker.options, (option) => option.value).filter(Boolean)).toEqual([other]);
    expect(picker.textContent).not.toContain("gcloud default");
  });

  it("blocks a previewed identity if disabled while the dialog is open, including when none remain", async () => {
    const api = client();
    const initial: AttachmentInput = {
      kind: "tpu",
      account: primary,
      target: shared.name,
      fleet: shared.fleet,
      project: shared.project,
      zone: shared.zone,
    };
    const modal = (accounts: string[]) => (
      <AddTpuModal open client={api} initial={initial} accounts={accounts} onClose={close} onConnected={connected} />
    );
    const view = render(modal([primary, other]));
    await screen.findByRole("region", { name: "Attachment preview" });
    for (const available of [[other], []]) {
      view.rerender(modal(available));
      expect(screen.queryByRole("region", { name: "Attachment preview" })).toBeNull();
      expect(screen.queryByRole("option", { name: primary })).toBeNull();
      expect(screen.queryByRole("button", { name: "Connect" })).toBeNull();
      expect(screen.getByRole<HTMLButtonElement>("button", { name: "Check connection" }).disabled).toBe(true);
    }
    expect(api.startAttachment).not.toHaveBeenCalled();
    expect(api.planAttachment).toHaveBeenCalledTimes(1);
  });

  it("allows manual TPU account choice but never sends it for SSH", async () => {
    const { api, panel } = renderDiscovery();
    await panel.findByText(shared.fleet);
    fireEvent.click(screen.getByRole("button", { name: "Add TPU" }));
    fireEvent.click(screen.getByRole("radio", { name: "Google Cloud TPU" }));
    fireEvent.change(screen.getByLabelText("GCP account"), { target: { value: other } });
    fireEvent.change(screen.getByLabelText("TPU name"), { target: { value: shared.name } });
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Check connection" }).disabled).toBe(true);
    fireEvent.change(screen.getByLabelText("GCP project"), { target: { value: shared.project } });
    fireEvent.click(screen.getByRole("button", { name: "Check connection" }));
    await screen.findByRole("region", { name: "Attachment preview" });
    expect(api.planAttachment).toHaveBeenCalledWith(
      expect.objectContaining({ account: other, project: shared.project }),
    );
    fireEvent.click(screen.getByRole("radio", { name: "Machine over SSH" }));
    expect(screen.queryByLabelText("GCP account")).toBeNull();
    expect(screen.queryByRole("region", { name: "Attachment preview" })).toBeNull();
    enterSshHost();
    fireEvent.click(screen.getByRole("button", { name: "Check connection" }));
    await screen.findByRole("region", { name: "Attachment preview" });
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Connect" }));
    await waitFor(() => expect(api.startAttachment).toHaveBeenCalledWith(input));
  });
});

describe("Add TPU", () => {
  it("shows the plan facts and asks for a new check after an edit", async () => {
    const api = client();
    await preview(api);
    expect(api.planAttachment).toHaveBeenCalledWith(input);
    expect(screen.getByText("v5p-8")).toBeTruthy();
    expect(screen.getByText("spot")).toBeTruthy();
    expect(screen.getByText("tunnel")).toBeTruthy();
    expect(screen.getByText("Install the Eyvan worker on 2 hosts")).toBeTruthy();
    expect((screen.getByRole("button", { name: "Connect" }) as HTMLButtonElement).disabled).toBe(false);
    fireEvent.change(screen.getByLabelText("Fleet name (optional)"), { target: { value: "other" } });
    expect(screen.queryByRole("region", { name: "Attachment preview" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Connect" })).toBeNull();
    expect((screen.getByRole("button", { name: "Check connection" }) as HTMLButtonElement).disabled).toBe(false);
  });

  it("starts with the machine type and offers Connect only after the check", async () => {
    const api = client();
    render(<AddTpuModal open client={api} onClose={close} onConnected={connected} />);
    const check = screen.getByRole("button", { name: "Check connection" }) as HTMLButtonElement;
    expect(check.disabled).toBe(true);
    expect(screen.queryByRole("textbox")).toBeNull();
    enterSshHost();
    expect(check.disabled).toBe(false);
    expect(screen.queryByRole("button", { name: "Connect" })).toBeNull();
    fireEvent.click(check);
    const changes = await screen.findByRole("region", { name: "Attachment preview" });
    // Focus must not land on Connect: a second Enter would start the attachment.
    expect(document.activeElement).toBe(changes);
    expect(api.startAttachment).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Connect" }));
    await screen.findByText(/Connecting to/);
    expect(api.startAttachment).toHaveBeenCalledWith(input);
    expect(api.planAttachment).toHaveBeenCalledTimes(1);
  });

  it("accepts a TPU name with project and zone for a Google Cloud TPU", async () => {
    const api = client();
    render(<AddTpuModal open client={api} onClose={close} onConnected={connected} />);
    fireEvent.click(screen.getByRole("radio", { name: "Google Cloud TPU" }));
    fireEvent.change(screen.getByLabelText("TPU name"), { target: { value: "existing-tpu" } });
    fireEvent.change(screen.getByLabelText("GCP project"), { target: { value: "my-project" } });
    fireEvent.change(screen.getByLabelText("Zone"), { target: { value: "us-east5-a" } });
    fireEvent.click(screen.getByRole("button", { name: "Check connection" }));
    await waitFor(() =>
      expect(api.planAttachment).toHaveBeenCalledWith({
        ...input,
        target: "existing-tpu",
        kind: "tpu",
        project: "my-project",
        zone: "us-east5-a",
      }),
    );
  });

  it("survives transient polling failures, then shows and copies the successful fleet", async () => {
    const api = client();
    vi.mocked(api.getAttachment).mockRejectedValueOnce(new Error("plane restarting"));
    const copy = vi.fn(async () => {});
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText: copy } });
    await preview(api);
    vi.useFakeTimers();
    fireEvent.click(screen.getByRole("button", { name: "Connect" }));
    await act(async () => {});
    expect(screen.getByText(/Connecting to/)).toBeTruthy();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1500);
    });
    expect(screen.getByText(/Waiting for the local plane to reconnect/)).toBeTruthy();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1500);
    });
    expect(screen.getByText('init(fleet="tpu-demo")')).toBeTruthy();
    expect(screen.getByRole("log").textContent).toContain("Opening tunnel");
    fireEvent.click(screen.getByRole("button", { name: "Copy init snippet" }));
    await act(async () => {});
    expect(copy).toHaveBeenCalledWith('init(fleet="tpu-demo")');
    expect(connected).toHaveBeenCalled();
    expect(api.startAttachment).toHaveBeenCalledTimes(1);
  });

  it("recovers a running job after a fresh modal and reports its final error", async () => {
    const api = client();
    vi.mocked(api.listAttachments).mockResolvedValue([running]);
    vi.mocked(api.getAttachment).mockResolvedValue({ ...running, status: "failed", error: "SSH tunnel refused" });
    vi.useFakeTimers();
    render(<AddTpuModal open client={api} onClose={close} onConnected={connected} />);
    await act(async () => {});
    expect(screen.getByText(/Connecting to/)).toBeTruthy();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1500);
    });
    expect(screen.getByRole("alert").textContent).toContain("SSH tunnel refused");
    expect(api.startAttachment).not.toHaveBeenCalled();
  });

  it("shows a failed check, keeps Connect away and lets the check run again", async () => {
    const api = client();
    vi.mocked(api.planAttachment).mockRejectedValue(new Error("Use a local development plane"));
    render(<AddTpuModal open client={api} onClose={close} onConnected={connected} />);
    enterSshHost();
    fireEvent.click(screen.getByRole("button", { name: "Check connection" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Use a local development plane");
    expect(screen.queryByRole("button", { name: "Connect" })).toBeNull();
    expect((screen.getByRole("button", { name: "Check connection" }) as HTMLButtonElement).disabled).toBe(false);
  });

  it("only exposes Add TPU when FleetPage receives fleet-admin attachment authority", async () => {
    const props = {
      cells: [],
      leases: [],
      onRefresh: async () => {},
      loadWarmth: async () => ({ observed_at: "", pools: [] }),
      loadBilling: async () => ({
        observed_at: "",
        accrued_cost: 0,
        idle_cost: 0,
        cells: 0,
        billed_seconds: 0,
        idle_seconds: 0,
        unpriced_cells: 0,
      }),
      loadLaunchLatency: async () => ({ observed_at: "", pools: [] }),
    };
    const view = render(<FleetPage {...props} />);
    expect(screen.queryByRole("button", { name: "Add TPU" })).toBeNull();
    view.rerender(<FleetPage {...props} attachmentClient={client()} />);
    fireEvent.click(screen.getByRole("button", { name: "Add TPU" }));
    expect(screen.getByRole("dialog", { name: "Add TPU" })).toBeTruthy();
    await act(async () => {});
  });

  it("lists every discovered TPU and pre-fills Add TPU from an unconnected one", async () => {
    const api: AttachmentClient = {
      ...client(),
      listDiscoveredTpus: vi.fn(async () => ({
        ...mockDiscoveredTpus,
        skipped: { "locked-project": "no permission to list TPU nodes" },
      })),
    };
    render(
      <FleetPage
        cells={[]}
        leases={[]}
        onRefresh={async () => {}}
        loadWarmth={async () => ({ observed_at: "", pools: [] })}
        loadBilling={async () => ({
          observed_at: "",
          accrued_cost: 0,
          idle_cost: 0,
          cells: 0,
          billed_seconds: 0,
          idle_seconds: 0,
          unpriced_cells: 0,
        })}
        loadLaunchLatency={async () => ({ observed_at: "", pools: [] })}
        attachmentClient={api}
      />,
    );
    const panel = openCloudTpus();
    await waitFor(() => expect(panel.textContent).toContain("tpu-spot-b-5e6f7a8b"));
    expect(panel.textContent).toContain("tpu-train-a-1a2b3c4d");
    expect(panel.textContent).toContain("locked-project: skipped (no permission to list TPU nodes)");
    // Only the unconnected TPU offers Connect.
    const connects = Array.from(panel.querySelectorAll("button")).filter((b) => b.textContent === "Connect");
    expect(connects).toHaveLength(1);
    fireEvent.click(connects[0]);
    expect(screen.getByRole("dialog", { name: "Add TPU" })).toBeTruthy();
    expect((screen.getByLabelText("TPU name") as HTMLInputElement).value).toBe("spot-b");
    expect((screen.getByLabelText("GCP project") as HTMLInputElement).value).toBe("demo-lab");
    expect((screen.getByLabelText("Zone") as HTMLInputElement).value).toBe("us-east5-a");
    expect((screen.getByLabelText("Fleet name (optional)") as HTMLInputElement).value).toBe("tpu-spot-b-5e6f7a8b");
    // The check runs by itself for a discovered TPU, and Connect appears.
    await screen.findByRole("region", { name: "Attachment preview" });
    expect(vi.mocked(api.planAttachment).mock.calls[0][0]).toEqual({
      target: "spot-b",
      kind: "tpu",
      fleet: "tpu-spot-b-5e6f7a8b",
      project: "demo-lab",
      zone: "us-east5-a",
    });
    const dialog = screen.getByRole("dialog", { name: "Add TPU" });
    const connect = Array.from(dialog.querySelectorAll("button")).find((b) => b.textContent === "Connect");
    expect((connect as HTMLButtonElement).disabled).toBe(false);
  });

  it("reopens a plain Add TPU blank after a discovered TPU was used", async () => {
    const api = client();
    const initial: AttachmentInput = {
      target: "spot-b",
      kind: "tpu",
      fleet: "tpu-x",
      project: "demo-lab",
      zone: "us-east5-a",
    };
    const view = render(<AddTpuModal open client={api} initial={initial} onClose={close} onConnected={connected} />);
    await screen.findByRole("region", { name: "Attachment preview" });
    view.rerender(<AddTpuModal open={false} client={api} initial={null} onClose={close} onConnected={connected} />);
    view.rerender(<AddTpuModal open client={api} initial={null} onClose={close} onConnected={connected} />);
    // The very first render after reopening must already be the unanswered choice.
    expect(screen.queryByLabelText("TPU name")).toBeNull();
    expect(screen.getAllByRole<HTMLInputElement>("radio").map((r) => r.checked)).toEqual([false, false]);
    fireEvent.click(screen.getByRole("radio", { name: "Google Cloud TPU" }));
    expect((screen.getByLabelText("TPU name") as HTMLInputElement).value).toBe("");
    await act(async () => {});
  });

  it("says the check changes nothing", async () => {
    render(<AddTpuModal open client={client()} onClose={close} onConnected={connected} />);
    expect(screen.getByRole("note").textContent).toContain("without changing anything");
    await act(async () => {});
  });

  it("renders a FastAPI validation error as text, not [object Object]", () => {
    const detail = [{ loc: ["body", "target"], msg: "Value error, invalid TPU name", type: "value_error" }];
    expect(formatErrorDetail(detail)).toBe(": target: invalid TPU name");
    expect(formatErrorDetail("plain")).toBe(": plain");
    expect(formatErrorDetail(undefined)).toBe("");
  });

  it("reads discovered TPUs through the real client class without losing its receiver", async () => {
    // A plain object of vi.fn()s never touches `this`, so it hid a detached
    // method call that crashed the real client with "this.forceDemo".
    const real = new EyvanApiClient("/api/v1", true);
    render(
      <FleetPage
        cells={[]}
        leases={[]}
        onRefresh={async () => {}}
        loadWarmth={async () => ({ observed_at: "", pools: [] })}
        loadBilling={async () => ({
          observed_at: "",
          accrued_cost: 0,
          idle_cost: 0,
          cells: 0,
          billed_seconds: 0,
          idle_seconds: 0,
          unpriced_cells: 0,
        })}
        loadLaunchLatency={async () => ({ observed_at: "", pools: [] })}
        attachmentClient={real}
      />,
    );
    const panel = openCloudTpus();
    await waitFor(() => expect(panel.textContent).toContain(mockDiscoveredTpus.tpus[0].fleet));
    expect(panel.textContent).not.toContain("forceDemo");
    expect(panel.querySelector('[role="alert"]')).toBeNull();
  });

  it("shows a connected TPU's real cell state, with the error and automatic retry when it is failing", async () => {
    const [ready] = mockDiscoveredTpus.tpus;
    const api: AttachmentClient = {
      ...client(),
      listDiscoveredTpus: vi.fn(async () => ({
        ...mockDiscoveredTpus,
        tpus: [
          ready,
          {
            ...ready,
            fleet: "tpu-broken-9f9f9f9f",
            name: "broken",
            cell_state: "failing" as const,
            last_error: "could not read attached TPU node (HTTP 403)",
            next_attempt_at: "2026-11-01T12:10:00Z",
          },
        ],
      })),
    };
    render(
      <FleetPage
        cells={[]}
        leases={[]}
        onRefresh={async () => {}}
        loadWarmth={async () => ({ observed_at: "", pools: [] })}
        loadBilling={async () => ({
          observed_at: "",
          accrued_cost: 0,
          idle_cost: 0,
          cells: 0,
          billed_seconds: 0,
          idle_seconds: 0,
          unpriced_cells: 0,
        })}
        loadLaunchLatency={async () => ({ observed_at: "", pools: [] })}
        attachmentClient={api}
      />,
    );
    const panel = openCloudTpus();
    await waitFor(() => expect(panel.textContent).toContain("tpu-broken-9f9f9f9f"));
    expect(panel.textContent).toContain("Ready");
    expect(panel.textContent).toContain("Failing");
    expect(panel.textContent).toContain("could not read attached TPU node (HTTP 403)");
    expect(panel.textContent).toContain("Retrying automatically after");
    expect(panel.textContent).not.toContain("Connected");
  });

  it("names the listing account and every project with its TPU count, and clips long fleet names", async () => {
    const [first, second] = mockDiscoveredTpus.tpus;
    const longFleet = "tpu-ray-sc-foundation-us-east1-d-worker-90884e43-tpu-bb413fbf2";
    const api: AttachmentClient = {
      ...client(),
      listDiscoveredTpus: vi.fn(async () => ({
        ...mockDiscoveredTpus,
        account: "someone@example.com",
        projects: ["demo-empty", "demo-lab", "demo-research"],
        tpus: [first, { ...second, fleet: longFleet }],
      })),
    };
    render(
      <FleetPage
        cells={[]}
        leases={[]}
        onRefresh={async () => {}}
        loadWarmth={async () => ({ observed_at: "", pools: [] })}
        loadBilling={async () => ({
          observed_at: "",
          accrued_cost: 0,
          idle_cost: 0,
          cells: 0,
          billed_seconds: 0,
          idle_seconds: 0,
          unpriced_cells: 0,
        })}
        loadLaunchLatency={async () => ({ observed_at: "", pools: [] })}
        attachmentClient={api}
      />,
    );
    const panel = openCloudTpus();
    await waitFor(() => expect(panel.textContent).toContain("someone@example.com"));
    expect(panel.textContent).toContain("3 projects: demo-empty (0), demo-lab (1), demo-research (1)");
    const fleetCell = within(panel).getByText(longFleet);
    expect(fleetCell.classList.contains("discovered-fleet")).toBe(true);
    expect(fleetCell.getAttribute("title")).toBe(longFleet);
  });

  it("summarizes empty projects behind a disclosure when many projects are scanned", async () => {
    const [first] = mockDiscoveredTpus.tpus;
    const projects = ["empty-a", "empty-b", "empty-c", "empty-d", "empty-e", "empty-f", "empty-g", first.project];
    const api: AttachmentClient = {
      ...client(),
      listDiscoveredTpus: vi.fn(async () => ({
        ...mockDiscoveredTpus,
        account: "someone@example.com",
        projects,
        tpus: [first],
      })),
    };
    render(
      <FleetPage
        cells={[]}
        leases={[]}
        onRefresh={async () => {}}
        loadWarmth={async () => ({ observed_at: "", pools: [] })}
        loadBilling={async () => ({
          observed_at: "",
          accrued_cost: 0,
          idle_cost: 0,
          cells: 0,
          billed_seconds: 0,
          idle_seconds: 0,
          unpriced_cells: 0,
        })}
        loadLaunchLatency={async () => ({ observed_at: "", pools: [] })}
        attachmentClient={api}
      />,
    );
    const panel = openCloudTpus();
    await waitFor(() => expect(panel.textContent).toContain("someone@example.com"));
    const scopeSummary = panel.querySelector(".discovered-scope")?.textContent ?? "";
    expect(scopeSummary).toContain(`8 projects: ${first.project} (1), 7 empty projects.`);
    expect(scopeSummary).not.toContain("empty-a (0)");
    const details = panel.querySelector("details.discovered-projects-details");
    expect(details).not.toBeNull();
    expect(details?.textContent).toContain("empty-a (0)");
  });

  it("keeps the last discovered list and names the error when a refresh fails", async () => {
    const api: AttachmentClient = {
      ...client(),
      listDiscoveredTpus: vi.fn(async () => {
        throw new Error("plane unreachable");
      }),
    };
    render(
      <FleetPage
        cells={[]}
        leases={[]}
        onRefresh={async () => {}}
        loadWarmth={async () => ({ observed_at: "", pools: [] })}
        loadBilling={async () => ({
          observed_at: "",
          accrued_cost: 0,
          idle_cost: 0,
          cells: 0,
          billed_seconds: 0,
          idle_seconds: 0,
          unpriced_cells: 0,
        })}
        loadLaunchLatency={async () => ({ observed_at: "", pools: [] })}
        attachmentClient={api}
      />,
    );
    const panel = openCloudTpus();
    await waitFor(() => expect(panel.textContent).toContain("plane unreachable"));
    expect(panel.textContent).not.toContain("No TPU VMs observed");
  });

  it("traps Tab across dialog controls including links/selects/textareas and guards Escape while busy", async () => {
    let settlePlan: (plan: AttachmentPlan) => void = () => {};
    const api: AttachmentClient = {
      ...client(),
      planAttachment: vi.fn(
        () =>
          new Promise<AttachmentPlan>((resolve) => {
            settlePlan = resolve;
          }),
      ),
    };
    const onClose = vi.fn();
    render(<AddTpuModal open client={api} onClose={onClose} onConnected={connected} />);
    await act(async () => {});

    const dialog = screen.getByRole("dialog", { name: "Add TPU" });
    const closeBtn = screen.getByRole("button", { name: "Close dialog" });
    const injectedArea = document.createElement("textarea");
    injectedArea.setAttribute("aria-label", "Extra notes");
    dialog.appendChild(injectedArea);

    closeBtn.focus();
    const backwards = new KeyboardEvent("keydown", { key: "Tab", shiftKey: true, cancelable: true });
    window.dispatchEvent(backwards);
    expect(backwards.defaultPrevented).toBe(true);
    expect(document.activeElement).toBe(injectedArea);

    const forwards = new KeyboardEvent("keydown", { key: "Tab", cancelable: true });
    window.dispatchEvent(forwards);
    expect(forwards.defaultPrevented).toBe(true);
    expect(document.activeElement).toBe(closeBtn);
    injectedArea.remove();

    enterSshHost();
    fireEvent.click(screen.getByRole("button", { name: "Check connection" }));
    await waitFor(() => expect(api.planAttachment).toHaveBeenCalledTimes(1));

    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).not.toHaveBeenCalled();

    settlePlan(mockAttachmentPlan(input));
    await screen.findByRole("region", { name: "Attachment preview" });

    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
