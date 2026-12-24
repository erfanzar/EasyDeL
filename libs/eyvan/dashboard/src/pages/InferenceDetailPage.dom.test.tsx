// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { EyvanApiClient } from "../api/client";
import * as Oidc from "../auth/oidc";
import { InferenceDetailPage, type InferenceDetailPageProps } from "./InferenceDetailPage";
import { parseRoute, routeHash } from "../routing";
import type { InferenceDeploymentDetailResponse } from "../types";

afterEach(cleanup);

function sampleDetail(): InferenceDeploymentDetailResponse {
  return {
    deployment: {
      id: "inf_01",
      slug: "qwen3-v6e8",
      name: "Qwen3 27B Spot Fleet",
      description: "8x v6e-8 Spot inference fleet",
      org_id: "org-a",
      project_id: "proj-a",
      owner: "alice",
      coordinator_workload_id: "wl_coord_1",
      state: "active",
      desired_replicas: 4,
      revision: 2,
      engine_spec: {
        engine: "esurge",
        model: "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
        served_model_name: "qwen3-27b",
        model_aliases: ["qwen3"],
        port: 8001,
        metrics_path: "/metrics",
        health_path: "/health",
        max_model_len: 262144,
        max_num_seqs: 8,
        hbm_utilization: 0.92,
        dtype: "bfloat16",
        enable_prefix_caching: true,
        compilation_cache_uri: "gs://bucket/jax_cc",
        elarge_config: {
          config: {
            model: { name_or_path: "huihui-ai/Huihui-Qwen3.8-27B-abliterated" },
            sharding: { axis_dims: [1, 1, 1, 1, 8, 1] },
          },
          actions: [{ serve: { port: 8001 } }],
        },
        extra_args: [],
        environment: {
          JAX_COMPILATION_CACHE_DIR: "gs://bucket/jax_cc",
          EJKERNEL_COMPILE_CACHE_DIR: "/mnt/cc/ejit",
        },
        secret_mounts: {},
        dependencies: [],
      },
      capacity_policy: {
        shape: "v6e-8",
        pods: 1,
        zones: ["us-central2-b", "us-east5-b"],
        capacity_class: "spot",
        spot_strict: true,
        multi_zone_race_width: 3,
      },
      drain_policy: {
        soft_overlap_fraction: 0.5,
        max_soft_overlap_s: 180,
        min_overlap_notice_s: 60,
        drain_timeout_s: 120,
        safety_margin_s: 10,
        max_surge_replicas: 2,
        hot_standby_replicas: 0,
        unhealthy_failure_threshold: 3,
      },
      autoscale_policy: {
        enabled: true,
        min_replicas: 1,
        target_replicas: 4,
        max_replicas: 8,
        target_inflight_per_replica: 16,
        scale_up_queue_threshold: 4,
        scale_up_kv_utilization: 0.8,
        scale_down_kv_utilization: 0.25,
        scale_up_cooldown_s: 60,
        scale_down_cooldown_s: 300,
        idle_scale_to_zero_s: 900,
        max_scale_up_step: 4,
        max_scale_down_step: 2,
        telemetry_staleness_s: 30,
        cold_start_hold_timeout_s: 300,
      },
      router_policy: {
        prefix_chunk_chars: 256,
        prefix_ttl_s: 300,
        prefix_max_entries: 50000,
        weight_prefix_hit: 0.45,
        weight_load: 0.3,
        weight_kv_pressure: 0.2,
        weight_ttft: 0.05,
        kv_soft_limit: 0.85,
        preemption_warn_penalty: 0.35,
        max_connect_retries: 2,
        request_timeout_s: 600,
      },
      api_key_prefix: "eyv_inf_abc123...",
      api_key_rotated_at: "2026-06-01T12:00:00Z",
      created_at: "2026-06-01T10:00:00Z",
      updated_at: "2026-06-01T12:00:00Z",
    },
    summary: {
      ready_replicas: 2,
      warming_replicas: 1,
      provisioning_replicas: 0,
      preemption_warn_replicas: 1,
      draining_replicas: 0,
      total_running_requests: 6,
      total_waiting_requests: 1,
      mean_kv_utilization: 0.42,
      total_tokens_per_second: 248.5,
      mean_prefix_hit_rate: 0.84,
      mean_ttft_ms: 95,
      mean_tpot_ms: 8.5,
    },
    replicas: [
      {
        deployment_id: "inf_01",
        replica_id: "wl_rep_1",
        deployment_revision: 2,
        workload_generation: 1,
        cell_id: "cell-1",
        zone: "us-central2-b",
        endpoint_url: "http://10.0.0.10:8001",
        state: "ready",
        is_surge: false,
        telemetry: {
          running_requests: 4,
          waiting_requests: 1,
          kv_cache_utilization: 0.48,
          active_tokens: 16384,
          tokens_per_second: 140.2,
          engine_cache_hit_rate: 0.88,
          consecutive_health_failures: 0,
        },
        created_at: "2026-06-01T10:05:00Z",
        updated_at: "2026-06-01T12:00:00Z",
      },
      {
        deployment_id: "inf_01",
        replica_id: "wl_rep_2",
        deployment_revision: 2,
        workload_generation: 1,
        cell_id: "cell-2",
        zone: "us-east5-b",
        endpoint_url: "http://10.0.0.11:8001",
        state: "preemption_warn",
        is_surge: false,
        replaced_by_replica_id: "wl_rep_3",
        interruption_notice: {
          kind: "scheduled_maintenance",
          source: "provider_poll",
          detected_at: "2026-06-01T11:58:00Z",
          notice_window_s: 300,
          detail: "TPU maintenance in 5m",
        },
        telemetry: {
          running_requests: 2,
          waiting_requests: 0,
          kv_cache_utilization: 0.36,
          active_tokens: 4096,
          tokens_per_second: 108.3,
          engine_cache_hit_rate: 0.8,
          consecutive_health_failures: 0,
        },
        created_at: "2026-06-01T10:05:00Z",
        updated_at: "2026-06-01T12:00:00Z",
      },
    ],
    decisions: [
      {
        deployment_id: "inf_01",
        sequence: 1,
        kind: "proactive_replace",
        from_replicas: 2,
        to_replicas: 3,
        replica_id: "wl_rep_2",
        replacement_replica_id: "wl_rep_3",
        reason: "scheduled maintenance detected 300s ahead",
        metrics_snapshot: {},
        decided_at: "2026-06-01T11:58:05Z",
      },
    ],
    telemetry_history: [
      {
        observed_at: "2026-06-01T11:59:00Z",
        ready_replicas: 1,
        desired_replicas: 4,
        total_tokens_per_second: 122.4,
        total_running_requests: 3,
        total_waiting_requests: 0,
        mean_kv_utilization: 0.31,
        mean_prefix_hit_rate: 0.78,
        mean_ttft_ms: 112,
      },
      {
        observed_at: "2026-06-01T12:00:00Z",
        ready_replicas: 2,
        desired_replicas: 4,
        total_tokens_per_second: 248.5,
        total_running_requests: 6,
        total_waiting_requests: 1,
        mean_kv_utilization: 0.42,
        mean_prefix_hit_rate: 0.84,
        mean_ttft_ms: 95,
      },
    ],
    unified_endpoint_path: "/inference/v1",
    deployment_endpoint_path: "/inference/qwen3-v6e8/v1",
    can_manage: true,
  };
}

describe("Reviewed inference lifecycle", () => {
  const approval = { approval_id: "ok-77", expires_at: "2099-01-02T00:00:00Z" };
  const target = { deployment_id: "inf_01", revision: 2, updated_at: "2026-06-01T12:00:00Z" };
  const scope = { orgId: "org-a", projectId: "proj-a" };
  const openLabel = "Review MCP change";
  const argsLabel = "apply_deployment_change arguments";

  afterEach(() => {
    Oidc.setTeamState(false, false);
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  function page(configure?: (detail: InferenceDeploymentDetailResponse) => void, team = true) {
    const detail = sampleDetail();
    detail.deployment.reviewed_hourly_limit = 25.75;
    configure?.(detail);
    Oidc.setTeamState(true, team);
    const client = new EyvanApiClient("/api/v1", false, { orgId: "other", projectId: "other" });
    const request = vi
      .fn<(url: string, init: RequestInit) => Promise<Response>>()
      .mockImplementation(async () => Response.json({ ...approval, api_key: "never-display" }));
    vi.stubGlobal("fetch", request);
    const props: InferenceDetailPageProps = {
      deploymentId: detail.deployment.id,
      loadDetail: vi.fn().mockResolvedValue(detail),
      loadShapes: vi.fn(),
      onUpdate: vi.fn(),
      onScale: vi.fn(),
      onPause: vi.fn(),
      onResume: vi.fn(),
      onDelete: vi.fn(),
      onRotateKey: vi.fn(),
      onRevealKey: vi.fn(),
      onDrainReplica: vi.fn(),
      onBack: vi.fn(),
      onOpenWorkload: vi.fn(),
      approvalAccess: team
        ? {
            ...scope,
            subject: "alice",
            approve: (change, signal) => client.approveInferenceLifecycle(change, scope, signal),
          }
        : undefined,
    };
    return { ...render(<InferenceDetailPage {...props} />), props, detail, request };
  }

  async function open() {
    fireEvent.click(await screen.findByRole("button", { name: openLabel }));
    return within(screen.getByRole("dialog"));
  }
  const change = (label: string, value: string) =>
    fireEvent.change(screen.getByLabelText(label), { target: { value } });
  const submit = () => {
    fireEvent.click(screen.getByRole("checkbox", { name: /I reviewed/ }));
    fireEvent.click(screen.getByRole("button", { name: "Record approval" }));
  };

  it("requires human review within fixed bounds and copies only the exact approved arguments", async () => {
    const { request } = page();
    const dialog = await open();
    const text = screen.getByRole("dialog").textContent;
    expect(text).toMatch(/org-a\/proj-a.*inf_01.*revision 2.*2026-06-01T12:00:00Z/i);
    expect(text).toMatch(/1–8 replicas.*hourly ceiling.*25.75/i);
    expect(text).toMatch(/in-flight.*120s/i);
    expect(text).toMatch(/rollback/i);
    expect(dialog.getByRole("option", { name: "Retire" }).matches(":disabled")).toBe(true);
    const review = dialog.getByRole("checkbox");
    const record = dialog.getByRole("button", { name: "Record approval" });
    for (const n of ["", "0", "9", "2.5"]) {
      change("Desired replicas", n);
      expect(review.matches(":disabled")).toBe(true);
    }
    change("Desired replicas", "3");
    fireEvent.click(review);
    change("Desired replicas", "5");
    expect(review.matches(":checked")).toBe(false);
    expect(record.matches(":disabled")).toBe(true);
    expect(request).not.toHaveBeenCalled();
    submit();
    const args = (await dialog.findByLabelText(argsLabel)).textContent ?? "";
    const spec = { ...target, action: "scale", desired_replicas: 5 };
    const ids = { org_id: "org-a", project_id: "proj-a" };
    expect(request).toHaveBeenCalledTimes(1);
    const [url, init] = request.mock.calls[0];
    expect(url).toBe("/api/v1/inference/lifecycle-approvals");
    expect(init).toMatchObject({ method: "POST", credentials: "same-origin", mode: "same-origin", redirect: "error" });
    expect(Object.fromEntries(new Headers(init.headers))).toEqual({
      accept: "application/json",
      "content-type": "application/json",
    });
    expect(JSON.parse(String(init.body))).toEqual({ ...ids, ...spec, expected_subject: "alice" });
    expect(JSON.parse(args)).toEqual({
      ...ids,
      change: spec,
      approval_id: approval.approval_id,
      idempotency_key: expect.stringMatching(/\S+/),
    });
    expect(dialog.getByText(approval.expires_at)).toBeTruthy();
    expect(screen.getByRole("dialog").textContent).not.toMatch(/never-display|eyv_inf|endpoint_url|secret_mounts/);
    const write = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("navigator", { clipboard: { writeText: write } });
    fireEvent.click(dialog.getByRole("button", { name: "Copy arguments" }));
    expect(write).toHaveBeenCalledWith(args);
    change("Desired replicas", "4");
    expect(dialog.queryByLabelText(argsLabel)).toBeNull();
    expect(review.matches(":checked")).toBe(false);
  });

  it("disables drain without eligible replicas", async () => {
    page((d) => {
      d.replicas[0].state = "warming";
    });
    const dialog = await open();
    expect(dialog.getByRole("option", { name: "Drain" }).matches(":disabled")).toBe(true);
  });

  it("only offers uninterrupted ready replicas of this revision and drops the receipt on retarget", async () => {
    const { request, props } = page((d) => {
      const [ready, warned] = d.replicas;
      d.replicas.push(
        { ...ready, replica_id: "old", deployment_revision: 1 },
        { ...ready, replica_id: "noticed", interruption_notice: warned.interruption_notice },
        { ...ready, replica_id: "warming", state: "warming" },
        { ...ready, replica_id: "another" },
      );
    });
    const dialog = await open();
    change("Action", "drain");
    expect(
      within(dialog.getByLabelText("Replica"))
        .getAllByRole("option")
        .map((o) => o.textContent),
    ).toEqual(["Select a replica", "wl_rep_1", "another"]);
    change("Replica", "wl_rep_1");
    submit();
    await dialog.findByLabelText(argsLabel);
    const body = (i: number) => JSON.parse(String(request.mock.calls[i][1].body));
    const ids = { org_id: "org-a", project_id: "proj-a", expected_subject: "alice", ...target };
    expect(body(0)).toEqual({ ...ids, action: "drain", replica_id: "wl_rep_1" });
    change("Replica", "another");
    expect(dialog.queryByLabelText(argsLabel)).toBeNull();
    change("Action", "pause");
    submit();
    await dialog.findByLabelText(argsLabel);
    expect(body(1)).toEqual({ ...ids, action: "pause" });
    expect(props.onPause).not.toHaveBeenCalled();
    expect(props.onDrainReplica).not.toHaveBeenCalled();
  });

  it.each([false, true])(
    "only permits irreversible retirement while paused and fully drained (drained=%s)",
    async (drained) => {
      const { request, props } = page((d) => {
        d.deployment.state = "paused";
        if (drained) {
          d.replicas = [];
          d.summary = {
            ...d.summary,
            ready_replicas: 0,
            warming_replicas: 0,
            preemption_warn_replicas: 0,
            total_running_requests: 0,
            total_waiting_requests: 0,
          };
        }
      });
      const dialog = await open();
      expect(dialog.getByRole("option", { name: "Retire" }).matches(":disabled")).toBe(!drained);
      const action = drained ? "retire" : "resume";
      change("Action", action);
      expect(screen.getByRole("dialog").textContent).toMatch(/irreversible.*paused.*fully drained/i);
      submit();
      await dialog.findByLabelText(argsLabel);
      expect(JSON.parse(String(request.mock.calls[0][1].body))).toEqual({
        org_id: "org-a",
        project_id: "proj-a",
        expected_subject: "alice",
        ...target,
        action,
      });
      expect(props.onDelete).not.toHaveBeenCalled();
      expect(props.onResume).not.toHaveBeenCalled();
    },
  );

  it.each(["read-only", "non-team", "deleted"])(
    "withholds lifecycle controls for %s sessions or deployments",
    async (kind) => {
      page((d) => {
        if (kind === "read-only") d.can_manage = false;
        if (kind === "deleted") d.deployment.state = "deleted";
      }, kind !== "non-team");
      await screen.findByTestId("kpi-replicas");
      expect(screen.queryByRole("button", { name: openLabel })).toBeNull();
      expect(
        screen.queryByRole("button", {
          name: /^(Scale|Pause|Resume|Edit|Delete|More actions|Drain and replace)$/,
        }),
      ).toBeNull();
    },
  );

  it.each(["identity", "demotion", "late reveal", "late rotation"])(
    "discards deployment keys on authority change: %s",
    async (scenario) => {
      const { props, detail, rerender } = page();
      if (!props.approvalAccess) throw Error("Missing access");
      const response = {
        deployment_id: detail.deployment.id,
        api_key: "dummy-full-key",
        api_key_prefix: "dummy",
        rotated_at: "2026-06-01T12:00:00Z",
      };
      let finish!: () => void;
      const pending = new Promise<typeof response>((resolve) => (finish = () => resolve(response)));
      const rotate = scenario === "demotion" || scenario === "late rotation";
      const action = rotate ? props.onRotateKey : props.onRevealKey;
      vi.mocked(action).mockReturnValueOnce(pending);
      fireEvent.click(await screen.findByRole("button", { name: rotate ? "Rotate" : "Reveal" }));
      if (rotate) fireEvent.click(screen.getByRole("button", { name: "Rotate key" }));
      expect(action).toHaveBeenCalledOnce();
      if (!scenario.startsWith("late")) {
        await act(async () => finish());
        expect(screen.getByTestId("api-key-display").textContent).toBe(response.api_key);
      }
      if (scenario === "identity") {
        rerender(<InferenceDetailPage {...props} approvalAccess={{ ...props.approvalAccess, subject: "bob" }} />);
      } else {
        const readOnly = async () => ({ ...detail, can_manage: false });
        rerender(<InferenceDetailPage {...props} loadDetail={readOnly} />);
        await waitFor(() => expect(screen.queryByRole("button", { name: "Rotate" })).toBeNull());
      }
      expect(document.body.textContent).not.toContain(response.api_key);
      if (scenario.startsWith("late")) {
        rerender(<InferenceDetailPage {...props} />);
        await screen.findByRole("button", { name: "Rotate" });
        await act(async () => finish());
        expect(document.body.textContent).not.toContain(response.api_key);
        expect(screen.queryByRole("dialog")).toBeNull();
      }
    },
  );

  it("does not expose direct changes and drops approval on a new deployment version or identity", async () => {
    const { props, detail, rerender } = page();
    await screen.findByTestId("kpi-replicas");
    expect(
      screen.queryByRole("button", { name: /^(Scale|Pause|Edit|Delete|More actions|Drain and replace)$/ }),
    ).toBeNull();
    expect(screen.getByRole("button", { name: "Reveal" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Rotate" })).toBeTruthy();
    await open();
    change("Action", "pause");
    submit();
    await screen.findByLabelText(argsLabel);
    const next = {
      ...props,
      loadDetail: async () => ({ ...detail, deployment: { ...detail.deployment, revision: 3 } }),
    };
    rerender(<InferenceDetailPage {...next} />);
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await open();
    if (!props.approvalAccess) throw Error("Missing access");
    rerender(<InferenceDetailPage {...next} approvalAccess={{ ...props.approvalAccess, subject: "bob" }} />);
    expect(screen.queryByRole("dialog")).toBeNull();
    rerender(<InferenceDetailPage {...next} approvalAccess={{ ...props.approvalAccess, projectId: "wrong" }} />);
    expect(screen.queryByRole("button", { name: openLabel })).toBeNull();
  });

  it.each(["reviewer", "draining", "notice", "revision"])("aborts a pending drain on %s change", async (kind) => {
    const { props, detail, rerender, request } = page();
    request.mockImplementationOnce(
      (_, { signal }) => new Promise((_, reject) => signal?.addEventListener("abort", () => reject(new Error()))),
    );
    await open();
    change("Action", "drain");
    change("Replica", "wl_rep_1");
    submit();
    const signal = request.mock.calls[0][1].signal;
    expect(signal?.aborted).toBe(false);
    if (kind === "reviewer") {
      if (!props.approvalAccess) throw Error("Missing access");
      rerender(<InferenceDetailPage {...props} approvalAccess={{ ...props.approvalAccess, subject: "bob" }} />);
    } else {
      const replica = { ...detail.replicas[0] };
      if (kind === "notice") replica.interruption_notice = detail.replicas[1].interruption_notice;
      if (kind === "revision") replica.deployment_revision = 1;
      if (kind === "draining") replica.state = "draining";
      const loadDetail = async () => ({ ...detail, replicas: [replica, detail.replicas[1]] });
      rerender(<InferenceDetailPage {...props} loadDetail={loadDetail} />);
    }
    await waitFor(() => expect(signal?.aborted).toBe(true));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("removes copyable arguments at expiry without requiring another edit", async () => {
    const { request } = page();
    const dialog = await open();
    change("Action", "pause");
    vi.useFakeTimers();
    request.mockResolvedValueOnce(
      Response.json({ ...approval, expires_at: new Date(Date.now() + 1000).toISOString() }),
    );
    await act(async () => submit());
    expect(dialog.getByLabelText(argsLabel)).toBeTruthy();
    act(() => vi.advanceTimersByTime(1000));
    expect(dialog.queryByLabelText(argsLabel)).toBeNull();
    expect(dialog.getByRole("alert").textContent).toMatch(/expired/);
  });

  it("preserves direct operator actions for an unreviewed deployment even in a team session", async () => {
    const { props, request } = page((d) => {
      d.deployment.reviewed_hourly_limit = null;
    });
    await screen.findByTestId("kpi-replicas");
    expect(screen.queryByRole("button", { name: openLabel })).toBeNull();
    const actions = screen.getByRole("button", { name: "Open playground" }).parentElement;
    if (!actions) throw Error("Missing actions");
    expect(
      within(actions)
        .getAllByRole("button")
        .map((b) => b.getAttribute("aria-label") ?? b.textContent),
    ).toEqual(["Open playground", "Scale", "Edit", "More actions"]);
    fireEvent.click(screen.getByRole("button", { name: "More actions" }));
    expect(screen.getAllByRole("menuitem").map((i) => i.textContent)).toEqual(["Pause", "Delete"]);

    // Pause asks first, and cancelling changes nothing.
    fireEvent.click(screen.getByRole("menuitem", { name: "Pause" }));
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Cancel" }));
    expect(props.onPause).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "More actions" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Pause" }));
    fireEvent.click(screen.getByRole("button", { name: "Pause deployment" }));
    await waitFor(() => expect(props.onPause).toHaveBeenCalledWith("inf_01"));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    // Delete still needs the slug typed.
    fireEvent.click(screen.getByRole("button", { name: "More actions" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Delete" }));
    expect(screen.getByRole("button", { name: "Delete deployment" }).matches(":disabled")).toBe(true);
    expect(props.onDelete).not.toHaveBeenCalled();
    expect(request).not.toHaveBeenCalled();
  });

  it("blocks a lost team session and rejects expired approvals", async () => {
    const { request } = page();
    const dialog = await open();
    change("Action", "pause");
    Oidc.setTeamState(true, false);
    submit();
    await dialog.findByRole("alert");
    expect(request).not.toHaveBeenCalled();
    Oidc.setTeamState(true, true);
    request.mockResolvedValueOnce(Response.json({ ...approval, expires_at: "2000-01-01" }));
    submit();
    await dialog.findByRole("alert");
    expect(request).toHaveBeenCalledTimes(1);
    expect(dialog.queryByLabelText(argsLabel)).toBeNull();
  });
});

describe("Editing a deployment while the page polls", () => {
  afterEach(() => vi.useRealTimers());

  it("keeps typed values when a poll delivers a changed record, and reloads only when asked", async () => {
    vi.useFakeTimers();
    const first = sampleDetail();
    const changed = sampleDetail();
    changed.deployment.name = "Renamed elsewhere";
    changed.deployment.revision = 3;
    changed.deployment.autoscale_policy.max_replicas = 12;
    const loadDetail = vi.fn().mockResolvedValue(first);
    render(
      <InferenceDetailPage
        deploymentId="inf_01"
        loadDetail={loadDetail}
        loadShapes={vi.fn().mockResolvedValue([])}
        onUpdate={vi.fn()}
        onScale={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDelete={vi.fn()}
        onRevealKey={vi.fn()}
        onRotateKey={vi.fn()}
        onDrainReplica={vi.fn()}
        onBack={vi.fn()}
        onOpenWorkload={vi.fn()}
      />,
    );
    await act(async () => vi.advanceTimersByTimeAsync(0));
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    await act(async () => vi.advanceTimersByTimeAsync(0));
    const dialog = within(screen.getByRole("dialog"));
    const name = () => dialog.getByLabelText<HTMLInputElement>("Name").value;
    fireEvent.change(dialog.getByLabelText("Name"), { target: { value: "My unsaved name" } });

    // A poll that returns an equal record must not touch the form either.
    loadDetail.mockResolvedValue(sampleDetail());
    await act(async () => vi.advanceTimersByTimeAsync(5000));
    expect(name()).toBe("My unsaved name");
    expect(dialog.queryByRole("button", { name: "Reload values" })).toBeNull();

    loadDetail.mockResolvedValue(changed);
    await act(async () => vi.advanceTimersByTimeAsync(5000));
    expect(loadDetail).toHaveBeenCalledTimes(3);
    expect(name()).toBe("My unsaved name");

    fireEvent.click(dialog.getByRole("button", { name: "Reload values" }));
    expect(name()).toBe("Renamed elsewhere");
    expect(dialog.getByLabelText<HTMLInputElement>("Maximum replicas").value).toBe("12");
    expect(dialog.queryByRole("button", { name: "Reload values" })).toBeNull();
  });
});

describe("InferenceDetailPage & inference routing", () => {
  it("parses and formats #/inference/<deploymentId> routes", () => {
    expect(parseRoute("#/inference/inf_01")).toEqual({ section: "inference", deploymentId: "inf_01" });
    expect(routeHash({ section: "inference", deploymentId: "inf_01" })).toBe("#/inference/inf_01");
  });

  it("renders live fleet telemetry, preemption warnings, key reveal, and drain actions", async () => {
    const detail = sampleDetail();
    const loadDetail = vi.fn().mockResolvedValue(detail);
    const onRevealKey = vi.fn().mockResolvedValue({
      deployment_id: "inf_01",
      api_key: "eyv_inf_full_revealed_secret_key",
      api_key_prefix: "eyv_inf_abc123...",
      rotated_at: "2026-06-01T12:00:00Z",
    });
    const onDrainReplica = vi.fn().mockResolvedValue(detail.replicas[0]);

    render(
      <InferenceDetailPage
        deploymentId="inf_01"
        loadDetail={loadDetail}
        loadShapes={vi.fn().mockResolvedValue([])}
        onUpdate={vi.fn()}
        onScale={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDelete={vi.fn()}
        onRevealKey={onRevealKey}
        onRotateKey={vi.fn()}
        onDrainReplica={onDrainReplica}
        onBack={vi.fn()}
        onOpenWorkload={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Qwen3 27B Spot Fleet")).toBeTruthy();
    });
    expect(screen.getByTestId("kpi-replicas").textContent).toContain("2 / 4");
    expect(screen.getByTestId("kpi-replicas").textContent).toContain("max 8");
    expect(screen.getByTestId("unified-endpoint-url").textContent).toContain("/inference/v1");
    expect(screen.getByTestId("inference-specs-section").textContent).toContain("Deployment specs");
    expect(screen.getByTestId("inference-telemetry-history").textContent).toContain("248.5 tok/s");
    expect(screen.getByTestId("replica-row-wl_rep_2").textContent).toContain("scheduled_maintenance (300s)");

    // Reveal shared API key
    fireEvent.click(screen.getByRole("button", { name: /Reveal/i }));
    await waitFor(() => {
      expect(screen.getByTestId("api-key-display").textContent).toBe("eyv_inf_full_revealed_secret_key");
    });
    expect(onRevealKey).toHaveBeenCalledWith("inf_01");

    // Manual drain and replace on replica 1
    const drainButtons = screen.getAllByRole("button", { name: /Drain and replace/i });
    fireEvent.click(drainButtons[0]);
    await waitFor(() => {
      expect(onDrainReplica).toHaveBeenCalledWith(
        "inf_01",
        "wl_rep_1",
        "operator requested drain & replace from dashboard",
      );
    });

    // Switch to Audit Decisions tab
    fireEvent.click(screen.getByRole("button", { name: /Audit Decisions/i }));
    await waitFor(() => {
      expect(screen.getByText("scheduled maintenance detected 300s ahead")).toBeTruthy();
    });

    // Switch to eLarge config and environment tab
    fireEvent.click(screen.getByRole("button", { name: /eLarge config and environment/i }));
    await waitFor(() => {
      expect(screen.getByText("EJKERNEL_COMPILE_CACHE_DIR")).toBeTruthy();
      expect(screen.getByText("/mnt/cc/ejit")).toBeTruthy();
      expect(screen.getByText(/EasyDeL eLarge Config/i)).toBeTruthy();
    });
  });
});
