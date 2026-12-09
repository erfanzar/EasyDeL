# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase 1 unit tests for Eyvan Inference pure domain, telemetry, router, and key sealing."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from eyvan.domain.inference_autoscale import (
    AutoscaleActionKind,
    AutoscalePolicyConfig,
    AutoscaleReplicaLoad,
    plan_inference_autoscale,
)
from eyvan.domain.inference_policy import (
    DrainPolicyConfig,
    InterruptionActionKind,
    InterruptionSignal,
    ReplicaLifecycleSnapshot,
    ReplicaLifecycleState,
    plan_replica_lifecycle_actions,
)
from eyvan.domain.inference_router import (
    PrefixLocalityIndex,
    ReplicaRoutingCandidate,
    RouterScoringWeights,
    compute_prefix_chunk_hashes,
    extract_canonical_prefix,
    rank_replicas,
)
from eyvan.domain.inference_telemetry import (
    merge_telemetry_samples,
    parse_replica_telemetry,
)
from eyvan.identity.inference_keys import (
    InferenceKeyError,
    InferenceKeySealer,
    generate_inference_api_key,
    hash_inference_api_key,
    inference_api_key_prefix,
    validate_inference_api_key,
    verify_inference_api_key_digest,
)
from eyvan.records import (
    InferenceAutoscalePolicy,
    InferenceCapacityPolicy,
    InferenceDeploymentRecord,
    InferenceEngineKind,
    InferenceEngineSpec,
)

T0 = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)


@pytest.mark.fast
def test_inference_key_sealer_roundtrip_and_aad_binding() -> None:
    sealer = InferenceKeySealer(b"0123456789abcdef_secret_key")
    raw = generate_inference_api_key()
    assert raw.startswith("eyv_inf_")
    assert validate_inference_api_key(f"  {raw}  ") == raw
    assert inference_api_key_prefix(raw).startswith("eyv_inf_")

    sealed = sealer.seal("inf_dep_1", raw)
    assert raw not in sealed
    assert sealer.open("inf_dep_1", sealed) == raw
    digest = hash_inference_api_key(raw)
    assert verify_inference_api_key_digest(raw, digest)
    assert not verify_inference_api_key_digest(raw + "x", digest)

    # Ciphertext copied onto another deployment must not decrypt.
    with pytest.raises(InferenceKeyError):
        sealer.open("inf_dep_2", sealed)

    # Different server secret must not decrypt.
    other = InferenceKeySealer(b"fedcba9876543210_other_key")
    with pytest.raises(InferenceKeyError):
        other.open("inf_dep_1", sealed)


@pytest.mark.fast
def test_interruption_policy_long_maintenance_soft_overlap_and_early_exit() -> None:
    policy = DrainPolicyConfig(
        soft_overlap_fraction=0.5,
        max_soft_overlap_s=180,
        min_overlap_notice_s=60,
        drain_timeout_s=120,
        safety_margin_s=10,
        max_surge_replicas=2,
    )
    # 5-minute maintenance notice -> enters PREEMPTION_WARN with 150s soft overlap and spawns surge replacement.
    notice = InterruptionSignal(
        kind="scheduled_maintenance",
        detected_at=T0,
        deadline_at=T0 + timedelta(seconds=300),
        notice_window_s=300,
    )
    actions = plan_replica_lifecycle_actions(
        [ReplicaLifecycleSnapshot(replica_id="r1", state=ReplicaLifecycleState.READY, interruption=notice)],
        policy=policy,
        max_replicas=4,
        now=T0,
    )
    assert len(actions) == 1
    act = actions[0]
    assert act.kind is InterruptionActionKind.START_PREEMPTION_WARN
    assert act.next_state is ReplicaLifecycleState.PREEMPTION_WARN
    assert act.spawn_replacement is True
    assert act.soft_overlap_until == T0 + timedelta(seconds=150)

    # If paired replacement becomes READY early (at +90s), immediately transition to DRAINING without waiting 150s.
    actions_early = plan_replica_lifecycle_actions(
        [
            ReplicaLifecycleSnapshot(
                replica_id="r1",
                state=ReplicaLifecycleState.PREEMPTION_WARN,
                replaced_by_replica_id="r2",
                interruption=notice,
                soft_overlap_until=T0 + timedelta(seconds=150),
                inflight_requests=3,
            ),
            ReplicaLifecycleSnapshot(
                replica_id="r2",
                state=ReplicaLifecycleState.READY,
                is_surge=True,
                replacing_replica_id="r1",
            ),
        ],
        policy=policy,
        max_replicas=4,
        now=T0 + timedelta(seconds=90),
    )
    assert len(actions_early) == 1
    assert actions_early[0].replica_id == "r1"
    assert actions_early[0].kind is InterruptionActionKind.ENTER_DRAINING
    assert actions_early[0].spawn_replacement is False


@pytest.mark.fast
def test_interruption_policy_short_spot_notice_drains_immediately_and_respects_surge_cap() -> None:
    policy = DrainPolicyConfig(min_overlap_notice_s=60, safety_margin_s=10, max_surge_replicas=1)
    short_notice = InterruptionSignal(
        kind="spot_preemption",
        detected_at=T0,
        deadline_at=T0 + timedelta(seconds=30),
        notice_window_s=30,
    )
    actions = plan_replica_lifecycle_actions(
        [
            ReplicaLifecycleSnapshot(replica_id="r1", state=ReplicaLifecycleState.READY, interruption=short_notice),
            ReplicaLifecycleSnapshot(replica_id="r2", state=ReplicaLifecycleState.READY, interruption=short_notice),
        ],
        policy=policy,
        max_replicas=2,
        now=T0,
    )
    assert [a.next_state for a in actions] == [ReplicaLifecycleState.DRAINING, ReplicaLifecycleState.DRAINING]
    # Surge cap is 1 over max_replicas=2 -> first gets replacement immediately, second waits for budget.
    assert [a.spawn_replacement for a in actions] == [True, False]
    assert actions[0].drain_deadline_at == T0 + timedelta(seconds=20)

    # Once inflight reaches 0, DRAINING retires cleanly.
    retire = plan_replica_lifecycle_actions(
        [
            ReplicaLifecycleSnapshot(
                replica_id="r1",
                state=ReplicaLifecycleState.DRAINING,
                replaced_by_replica_id="r3",
                drain_deadline_at=T0 + timedelta(seconds=20),
                inflight_requests=0,
            ),
            ReplicaLifecycleSnapshot(replica_id="r3", state=ReplicaLifecycleState.PROVISIONING, is_surge=True),
        ],
        policy=policy,
        max_replicas=2,
        now=T0 + timedelta(seconds=5),
    )
    assert len(retire) == 1
    assert retire[0].kind is InterruptionActionKind.RETIRE_REPLICA


@pytest.mark.fast
def test_prefix_locality_index_and_composite_router_scoring() -> None:
    index = PrefixLocalityIndex(ttl_s=120.0, max_entries=1000)
    shared_sys = "You are a helpful systems architect. " * 25
    payload_a = {"messages": [{"role": "system", "content": shared_sys}, {"role": "user", "content": "Question 1"}]}
    payload_b = {"messages": [{"role": "system", "content": shared_sys}, {"role": "user", "content": "Question 2"}]}

    hashes_a = compute_prefix_chunk_hashes(extract_canonical_prefix(payload_a), chunk_chars=128)
    hashes_b = compute_prefix_chunk_hashes(extract_canonical_prefix(payload_b), chunk_chars=128)
    assert len(hashes_a) >= 4
    index.record_route(hashes_a, "r1", now=100.0)

    hits = index.match_fractions(hashes_b, ["r1", "r2"], now=110.0)
    assert hits["r1"] > 0.7
    assert hits["r2"] == 0.0

    # Under healthy load, prefix-hot replica r1 wins over cold r2.
    ranked = rank_replicas(
        [
            ReplicaRoutingCandidate("r1", "http://10.0.0.1:8000", running_requests=4, kv_cache_utilization=0.40),
            ReplicaRoutingCandidate("r2", "http://10.0.0.2:8000", running_requests=0, kv_cache_utilization=0.10),
        ],
        prefix_hits=hits,
        weights=RouterScoringWeights(),
    )
    assert ranked[0].replica_id == "r1"

    # Under extreme load + KV saturation (>85% knee), traffic spills to idle r2 despite r1 prefix cache.
    ranked_spill = rank_replicas(
        [
            ReplicaRoutingCandidate(
                "r1",
                "http://10.0.0.1:8000",
                running_requests=32,
                waiting_requests=16,
                capacity_seqs=32,
                kv_cache_utilization=0.98,
            ),
            ReplicaRoutingCandidate("r2", "http://10.0.0.2:8000", running_requests=0, kv_cache_utilization=0.10),
        ],
        prefix_hits=hits,
        weights=RouterScoringWeights(),
    )
    assert ranked_spill[0].replica_id == "r2"

    # Invalidation on drain clears every entry for r1.
    assert index.invalidate_replica("r1") > 0
    assert index.match_fractions(hashes_b, ["r1", "r2"], now=115.0)["r1"] == 0.0


@pytest.mark.fast
def test_autoscale_queue_kv_staleness_and_scale_to_zero() -> None:
    policy = AutoscalePolicyConfig(
        min_replicas=0,
        max_replicas=8,
        target_inflight_per_replica=16.0,
        scale_up_queue_threshold=4,
        scale_up_kv_utilization=0.80,
        scale_down_kv_utilization=0.25,
        idle_scale_to_zero_s=600,
        telemetry_staleness_s=30,
    )

    # Stale telemetry -> refuse to scale.
    assert (
        plan_inference_autoscale(
            desired_replicas=2,
            replicas=[
                AutoscaleReplicaLoad(
                    "r1",
                    is_ready=True,
                    is_warming=False,
                    is_surge=False,
                    waiting_requests=50,
                    observed_at=T0 - timedelta(seconds=120),
                )
            ],
            policy=policy,
            now=T0,
        )
        is None
    )

    # Fresh queue spike -> scales out.
    up = plan_inference_autoscale(
        desired_replicas=2,
        replicas=[
            AutoscaleReplicaLoad("r1", True, False, False, running_requests=16, waiting_requests=12, observed_at=T0),
            AutoscaleReplicaLoad("r2", True, False, False, running_requests=16, waiting_requests=12, observed_at=T0),
        ],
        policy=policy,
        now=T0,
    )
    assert up is not None
    assert up.kind is AutoscaleActionKind.SCALE_OUT
    assert up.to_replicas == 4

    # Completely idle past idle_scale_to_zero_s with min_replicas=0 -> scales to zero.
    zero = plan_inference_autoscale(
        desired_replicas=1,
        replicas=[
            AutoscaleReplicaLoad("r1", True, False, False, running_requests=0, kv_cache_utilization=0.05, observed_at=T0)
        ],
        policy=policy,
        now=T0,
        last_request_at=T0 - timedelta(seconds=900),
    )
    assert zero is not None
    assert zero.kind is AutoscaleActionKind.SCALE_TO_ZERO
    assert zero.to_replicas == 0


@pytest.mark.fast
def test_telemetry_parser_esurge_json_prometheus_vllm_and_sglang() -> None:
    esurge_json = json.dumps(
        {
            "status": "ready",
            "active_requests": 5,
            "average_tokens_per_second": 420.5,
            "engine_metrics": {
                "qwen3.8": {
                    "running_requests": 5,
                    "waiting_requests": 2,
                    "phase": {"prefill_tokens": 1024, "decode_tokens": 5},
                    "aggregate": {"token_cache_hit_rate": 0.65, "ttft_p50_s": 0.085, "output_tps": 430.0},
                }
            },
        }
    )
    esurge_health = json.dumps({"status": "ready", "max_generation_slots": 64})
    s_json = parse_replica_telemetry(
        content_type="application/json",
        body=esurge_json,
        health_body=esurge_health,
        observed_at=T0,
    )
    assert s_json.running_requests == 5
    assert s_json.waiting_requests == 2
    assert s_json.max_generation_slots == 64
    assert s_json.engine_cache_hit_rate == pytest.approx(0.65)
    assert s_json.ttft_ms_ewma == pytest.approx(85.0)
    assert s_json.tokens_per_second == pytest.approx(430.0)

    esurge_prom = """
    # TYPE esurge_cache_pages_used gauge
    esurge_cache_pages_used 600
    esurge_cache_pages_total 1000
    esurge_running_requests 5
    esurge_waiting_requests 2
    """
    s_prom = parse_replica_telemetry(content_type="text/plain", body=esurge_prom, observed_at=T0)
    merged = merge_telemetry_samples(s_json, s_prom)
    assert merged.kv_cache_utilization == pytest.approx(0.6)

    vllm_prom = """
    vllm:num_requests_running{model="m"} 12
    vllm:num_requests_waiting{model="m"} 4
    vllm:kv_cache_usage_perc{model="m"} 0.72
    vllm:time_to_first_token_seconds_sum{model="m"} 1.5
    vllm:time_to_first_token_seconds_count{model="m"} 10
    """
    s_vllm = parse_replica_telemetry(content_type="text/plain", body=vllm_prom, observed_at=T0)
    assert s_vllm.running_requests == 12
    assert s_vllm.waiting_requests == 4
    assert s_vllm.kv_cache_utilization == pytest.approx(0.72)
    assert s_vllm.ttft_ms_ewma == pytest.approx(150.0)

    sglang_prom = """
    sglang:num_running_reqs 8
    sglang:num_queue_reqs 1
    sglang:token_usage 0.55
    sglang:cache_hit_rate 0.80
    sglang:gen_throughput 512.5
    """
    s_sglang = parse_replica_telemetry(content_type="text/plain", body=sglang_prom, observed_at=T0)
    assert s_sglang.running_requests == 8
    assert s_sglang.kv_cache_utilization == pytest.approx(0.55)
    assert s_sglang.tokens_per_second == pytest.approx(512.5)


@pytest.mark.fast
def test_inference_deployment_record_validation() -> None:
    sealer = InferenceKeySealer(b"0123456789abcdef_secret_key")
    key = generate_inference_api_key()
    dep = InferenceDeploymentRecord(
        id="inf_abc123",
        slug="qwen38-spot-v6e8",
        name="Qwen3.8 Spot Fleet",
        org_id="org-1",
        project_id="proj-1",
        owner="erfan",
        coordinator_workload_id="wl_parent",
        desired_replicas=8,
        engine_spec=InferenceEngineSpec(
            engine=InferenceEngineKind.ESURGE,
            model="Qwen/Qwen3.8-27B",
            max_model_len=262144,
            max_num_seqs=8,
        ),
        capacity_policy=InferenceCapacityPolicy(shape="v6e-8"),
        autoscale_policy=InferenceAutoscalePolicy(min_replicas=1, target_replicas=8, max_replicas=10),
        api_key_sealed=sealer.seal("inf_abc123", key),
        api_key_sha256=hash_inference_api_key(key),
        api_key_prefix=inference_api_key_prefix(key),
    )
    assert dep.engine_spec.effective_served_name == "Qwen/Qwen3.8-27B"
    assert dep.engine_spec.matches_model("Qwen/Qwen3.8-27B")
