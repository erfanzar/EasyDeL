// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { AvailableShape, CapacityAvailability, ResubmitSource, SubmitWorkloadInput } from "../types";
import { SubmitWorkloadModal } from "./SubmitWorkloadModal";

afterEach(cleanup);

const v6e = (zone: string): AvailableShape => ({
  fleet: "research",
  pool: `research-v6e-8-${zone}`,
  shape: "v6e-8",
  capacityClass: "spot",
  region: "us-east5",
  zone,
});

const cpu: AvailableShape = {
  fleet: "research",
  pool: "research-cpu-16",
  shape: "cpu-16",
  capacityClass: "on_demand",
  region: "us-east5",
  zone: "us-east5-a",
};

function renderForm(
  options: {
    shapes?: AvailableShape[];
    loading?: boolean;
    error?: string | null;
    startFrom?: ResubmitSource;
    initialTab?: "command" | "easydel";
    loadAvailability?: () => Promise<CapacityAvailability>;
  } = {},
) {
  const submitted: SubmitWorkloadInput[] = [];
  const onSubmit = vi.fn(async (input: SubmitWorkloadInput) => {
    submitted.push(input);
    return { id: "wl-1" } as never;
  });
  render(
    <SubmitWorkloadModal
      open
      project="research"
      shapes={options.shapes ?? [v6e("us-east5-a"), v6e("us-east5-b"), cpu]}
      loadingShapes={options.loading ?? false}
      shapesError={options.error ?? null}
      startFrom={options.startFrom}
      initialTab={options.initialTab}
      loadAvailability={options.loadAvailability}
      onClose={() => {}}
      onSubmit={onSubmit}
    />,
  );
  return { submitted, onSubmit };
}

const dialog = () => screen.getByRole("dialog");
const field = (name: string) => within(dialog()).getByLabelText(name) as HTMLInputElement & HTMLSelectElement;
const run = () => fireEvent.click(within(dialog()).getByRole("button", { name: "Submit workload" }));

describe("the form", () => {
  it("uses one name for the action and asks for the command first", () => {
    renderForm();
    expect(screen.getByRole("dialog", { name: "Submit workload" })).toBeDefined();
    const more = dialog().querySelector("details");
    const upFront = [...dialog().querySelectorAll("input, select, textarea")]
      .filter((el) => !more?.contains(el))
      .map((el) => el.closest("label")?.querySelector("span")?.textContent);
    expect(upFront).toEqual(["Command", "Hardware", "Pods", "Zone", "Name", "Priority", "Estimated duration (hours)"]);
    expect(more?.open).toBe(false);
    expect(more?.textContent).toContain("If the job is interrupted");
  });

  it("opens More options when a field inside it stops the submission", async () => {
    const { onSubmit } = renderForm();
    fireEvent.change(field("Hardware"), { target: { value: "research/v6e-8" } });
    fireEvent.change(field("Command"), { target: { value: "python train.py" } });
    fireEvent.change(field("Labels"), { target: { value: "broken" } });
    run();
    expect((await within(dialog()).findByRole("alert")).textContent).toContain("Labels must contain");
    const more = dialog().querySelector("details")!;
    expect(more.open).toBe(true);

    fireEvent.change(field("Labels"), { target: { value: "" } });
    fireEvent.click(within(dialog()).getByLabelText(/^Checkpointable/));
    more.open = false;
    run();
    expect(more.open).toBe(true);
    expect(onSubmit).not.toHaveBeenCalled();
  });
});

describe("choosing what to run on", () => {
  it("offers the shapes the fleet has, not a list of hardware", async () => {
    renderForm();

    const options = within(field("Hardware"))
      .getAllByRole("option")
      .map((option) => option.textContent);

    // Two zones of one shape are one choice: they are alternates, and picking
    // between them is the scheduler's job.
    expect(options).toEqual(["Choose hardware", "research/cpu-16 (1 pool)", "research/v6e-8 (2 pools)"]);
  });

  it("preselects the only thing on offer", async () => {
    renderForm({ shapes: [v6e("us-east5-a")] });

    await waitFor(() => expect(field("Hardware").value).toBe("research/v6e-8"));
  });

  it("offers the chosen shape's zones as a constraint, defaulting to unpinned", async () => {
    // Pinning withholds the cross-zone alternates, which is the entire reason
    // a shape exists in more than one zone.
    renderForm();

    fireEvent.change(field("Hardware"), { target: { value: "research/v6e-8" } });

    expect(field("Zone").value).toBe("");
    const zones = within(field("Zone"))
      .getAllByRole("option")
      .map((option) => option.textContent);
    expect(zones).toEqual(["Wherever there is capacity", "Pin to us-east5-a", "Pin to us-east5-b"]);
  });

  it("drops a zone that belonged to the previous shape", () => {
    // A leftover pin is a constraint nothing can satisfy, and the refusal would
    // name a zone the submitter never knowingly chose.
    renderForm({ shapes: [v6e("us-east5-a"), { ...cpu, zone: "us-central2-b" }] });

    fireEvent.change(field("Hardware"), { target: { value: "research/v6e-8" } });
    fireEvent.change(field("Zone"), { target: { value: "us-east5-a" } });
    fireEvent.change(field("Hardware"), { target: { value: "research/cpu-16" } });

    expect(field("Zone").value).toBe("");
  });

  it("says nothing is applied only when the read succeeded and found nothing", async () => {
    renderForm({ error: "Eyvan API request failed with 503" });

    const alerts = within(dialog())
      .getAllByRole("alert")
      .map((alert) => alert.textContent);
    expect(alerts.join(" ")).toContain("503");
    // An empty fleet and a failed read look identical on screen unless one of
    // them is named, and only one of them is fixed by running `eyvan up`.
    expect(alerts.join(" ")).not.toContain("No fleet is applied");
  });

  it("does not report a fleet still being read as an empty one", () => {
    renderForm({ shapes: [], loading: true });

    expect(within(dialog()).queryByText(/No fleet is applied/)).toBeNull();
  });
});

describe("what is free now", () => {
  const availability: CapacityAvailability = {
    observed_at: "2026-12-22T10:00:00Z",
    pools: [
      { pool: "research-v6e-8-us-east5-a", free_cells: { 1: 2 } },
      { pool: "research-v6e-8-us-east5-b", free_cells: {} },
      { pool: "research-cpu-16", free_cells: { 1: 1 } },
    ],
    waiting: [{ fleet: "research", accelerator_type: "v6e-8", workloads: 3 }],
  };
  const note = () => screen.queryByTestId("submit-availability")?.textContent;

  it("counts cells that fit the chosen zone and pods, and this project's waiting jobs", async () => {
    renderForm({ loadAvailability: async () => availability });
    await within(field("Hardware")).findByRole("option", { name: "research/v6e-8 (2 pools, 2 free)" });
    expect(note()).toBeUndefined();

    fireEvent.change(field("Hardware"), { target: { value: "research/v6e-8" } });
    const waiting = "3 workloads in this project already waiting for this hardware.";
    expect(note()).toBe(`2 matching cells free now. ${waiting}`);
    fireEvent.change(field("Zone"), { target: { value: "us-east5-b" } });
    expect(note()).toBe(`No matching cell is free now, so this job may wait. ${waiting}`);
    fireEvent.change(field("Zone"), { target: { value: "" } });
    fireEvent.change(within(dialog()).getByLabelText(/^Pods/), { target: { value: "2" } });
    expect(note()).toContain("No matching cell is free now");
  });

  it("leaves the queue out for someone who may not read it", async () => {
    renderForm({ shapes: [cpu], loadAvailability: async () => ({ ...availability, waiting: null }) });
    await waitFor(() => expect(note()).toBe("1 matching cell free now."));
  });

  it("still works when the counts cannot be read", async () => {
    const loadAvailability = vi.fn(async (): Promise<CapacityAvailability> => {
      throw new Error("404");
    });
    renderForm({ shapes: [cpu], loadAvailability });
    await waitFor(() => expect(loadAvailability).toHaveBeenCalled());
    await waitFor(() => expect(field("Hardware").value).toBe("research/cpu-16"));
    expect(note()).toBeUndefined();
    expect(within(dialog()).queryByRole("alert")).toBeNull();
  });
});

describe("starting from an existing workload", () => {
  const source = (poolIds: string[]): ResubmitSource => ({
    poolIds,
    form: {
      name: "sft-run",
      command: "python train.py",
      pods: 2,
      priority: "batch",
      estimatedDurationSeconds: 5000,
      checkpointable: false,
      environment: { WANDB_PROJECT: "runs", JAX_PLATFORMS: "tpu,cpu" },
      labels: { team: "research" },
    },
    hidden: { secretMounts: { HF_TOKEN: "hf" }, setup: { script: "make" }, maxRetries: 4 },
  });
  const poolA = "research-v6e-8-us-east5-a";
  const poolB = "research-v6e-8-us-east5-b";

  it("keeps a resubmission without a studio bridge on Command even if EasyDeL was requested", () => {
    renderForm({ startFrom: source([poolA]), initialTab: "easydel" });
    expect(within(dialog()).queryByRole("tab", { name: "EasyDeL" })).toBeNull();
    expect(field("Command").value).toBe("python train.py");
  });

  it("fills the form and resends what it cannot show, comma values included", async () => {
    const { submitted } = renderForm({ startFrom: source([poolA, poolB]) });
    await waitFor(() => expect(field("Hardware").value).toBe("research/v6e-8"));
    expect(field("Zone").value).toBe("");
    expect(field("Environment").value).toBe("WANDB_PROJECT=runs");
    expect(dialog().textContent).toContain("sft-run keeps waiting until you cancel it");
    expect(dialog().textContent).toContain("environment JAX_PLATFORMS; secrets HF_TOKEN; setup script");
    fireEvent.change(field("Command"), { target: { value: "python train.py --lr 1e-4" } });
    run();

    await waitFor(() => expect(submitted).toHaveLength(1));
    expect(submitted[0]).toMatchObject({
      fleet: "research",
      shape: "v6e-8",
      pods: 2,
      name: "sft-run",
      priority: "batch",
      command: "python train.py --lr 1e-4",
      estimatedDurationSeconds: 5400,
      environment: { WANDB_PROJECT: "runs", JAX_PLATFORMS: "tpu,cpu" },
      labels: { team: "research" },
      secretMounts: { HF_TOKEN: "hf" },
      setup: { script: "make" },
      maxRetries: 4,
    });
  });

  it("drops the settings it cannot show when asked to", async () => {
    const { submitted } = renderForm({ startFrom: source([poolA, poolB]) });
    await waitFor(() => expect(field("Hardware").value).toBe("research/v6e-8"));
    fireEvent.click(within(dialog()).getByLabelText(/^Keep other settings/));
    run();
    await waitFor(() => expect(submitted).toHaveLength(1));
    expect(submitted[0].environment).toEqual({ WANDB_PROJECT: "runs" });
    expect(submitted[0].secretMounts).toBeUndefined();
    expect(submitted[0].maxRetries).toBeUndefined();
  });

  it("keeps a job in its one zone, and says when its hardware is gone", async () => {
    renderForm({ startFrom: source([poolB]) });
    await waitFor(() => expect(field("Zone").value).toBe("us-east5-b"));
    cleanup();
    renderForm({ startFrom: source(["retired-pool"]), shapes: [cpu] });
    expect(field("Hardware").value).toBe("");
    expect(dialog().textContent).toContain("The original hardware is no longer offered");
  });
});

describe("what the submission carries", () => {
  it("sends the shape and pod count, and nothing the pool owns", async () => {
    const { submitted } = renderForm();

    fireEvent.change(field("Hardware"), { target: { value: "research/v6e-8" } });
    fireEvent.change(field("Pods"), { target: { value: "2" } });
    fireEvent.change(field("Command"), { target: { value: "python train.py" } });
    fireEvent.change(field("Name"), { target: { value: "sft-run" } });
    run();

    await waitFor(() => expect(submitted).toHaveLength(1));
    expect(submitted[0]).toEqual({
      fleet: "research",
      shape: "v6e-8",
      pods: 2,
      zone: undefined,
      name: "sft-run",
      priority: "interactive",
      command: "python train.py",
      estimatedDurationSeconds: 28_800,
      checkpointable: false,
      checkpointHook: undefined,
      checkpointUri: undefined,
      environment: {},
      labels: {},
    });
    // The four the pool owns. A browser that names any of them is guessing, and
    // two of the guesses used to make the job unplaceable.
    expect(Object.keys(submitted[0])).not.toContain("provider");
    expect(Object.keys(submitted[0])).not.toContain("resources");
  });

  it("carries a pinned zone through as the constraint it is", async () => {
    const { submitted } = renderForm();

    fireEvent.change(field("Hardware"), { target: { value: "research/v6e-8" } });
    fireEvent.change(field("Zone"), { target: { value: "us-east5-b" } });
    fireEvent.change(field("Command"), { target: { value: "python train.py" } });
    run();

    await waitFor(() => expect(submitted).toHaveLength(1));
    expect(submitted[0].zone).toBe("us-east5-b");
  });

  it("refuses a checkpointable job with nowhere to write", () => {
    // Both, or neither has any effect: the scheduler checkpoints on preemption
    // only when the job says it can and says how, so half of this pair is a
    // spot job that silently restarts from zero -- which looks like a job that
    // is simply slow.
    const { onSubmit } = renderForm();

    fireEvent.change(field("Hardware"), { target: { value: "research/v6e-8" } });
    fireEvent.change(field("Command"), { target: { value: "python train.py" } });
    fireEvent.click(within(dialog()).getByRole("checkbox"));
    fireEvent.change(field("Checkpoint hook"), { target: { value: "python checkpoint.py" } });
    run();

    expect(onSubmit).not.toHaveBeenCalled();
    expect(field("Checkpoint output").checkValidity()).toBe(false);
  });

  it("cannot be submitted against a fleet that has nothing", () => {
    renderForm({ shapes: [] });

    expect(within(dialog()).getByRole("button", { name: "Submit workload" }).hasAttribute("disabled")).toBe(true);
  });
});
