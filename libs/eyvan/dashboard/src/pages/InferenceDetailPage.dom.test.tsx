// @vitest-environment jsdom
// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { InferenceDetailPage } from "./InferenceDetailPage";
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
    expect(screen.getByTestId("inference-specs-section").textContent).toContain("Deployment Specs");
    expect(screen.getByTestId("inference-telemetry-history").textContent).toContain("248.5 tok/s");
    expect(screen.getByTestId("replica-row-wl_rep_2").textContent).toContain("scheduled_maintenance (300s)");

    // Reveal shared API key
    fireEvent.click(screen.getByRole("button", { name: /Reveal/i }));
    await waitFor(() => {
      expect(screen.getByTestId("api-key-display").textContent).toBe("eyv_inf_full_revealed_secret_key");
    });
    expect(onRevealKey).toHaveBeenCalledWith("inf_01");

    // Manual Drain & Replace on replica 1
    const drainButtons = screen.getAllByRole("button", { name: /Drain & Replace/i });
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

    // Switch to eLarge & OS Flags tab
    fireEvent.click(screen.getByRole("button", { name: /eLarge & OS Flags/i }));
    await waitFor(() => {
      expect(screen.getByText("EJKERNEL_COMPILE_CACHE_DIR")).toBeTruthy();
      expect(screen.getByText("/mnt/cc/ejit")).toBeTruthy();
      expect(screen.getByText(/EasyDeL eLarge Config/i)).toBeTruthy();
    });
  });
});
