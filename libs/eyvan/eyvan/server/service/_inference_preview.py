# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure, bounded serving projections over one authorized deployment snapshot."""

from __future__ import annotations

import math
import typing as tp
from collections import Counter
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from eyvan import records as rec
from eyvan.domain import inference_autoscale as scale
from eyvan.domain import inference_router as router

if tp.TYPE_CHECKING:
    from eyvan.server.service._control_plane.inference import InferenceDeploymentDetailView

_RS = rec.InferenceReplicaState
_DK = rec.InferenceDecisionKind
_READY = {_RS.READY, _RS.PREEMPTION_WARN}
_WARMING = {_RS.PROVISIONING, _RS.WARMING}


class ScaleScenario(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    additional_waiting_requests: int = Field(default=0, ge=0, le=1_000_000)
    budget_pods: int | None = Field(default=None, ge=0, le=65536)
    unavailable_zones: list[tp.Annotated[str, Field(min_length=1, max_length=128, pattern=r"^\S+$")]] = Field(
        default_factory=list, max_length=64
    )
    scale_up_cooldown_s: int | None = Field(default=None, ge=5, le=3600)
    scale_down_cooldown_s: int | None = Field(default=None, ge=10, le=7200)


def _status(t: rec.InferenceReplicaTelemetry, now: datetime, limit: int) -> str:
    # Failed probes may advance observed_at without refreshing the counters.
    if t.last_probe_error is not None or t.consecutive_health_failures:
        return "failed"
    if t.observed_at is None:
        return "missing"
    if t.observed_at > now:
        return "future"
    return "stale" if (now - t.observed_at).total_seconds() > limit else "fresh"


def serving_health(detail: InferenceDeploymentDetailView, now: datetime) -> dict[str, object]:
    dep = detail.deployment
    limit = dep.autoscale_policy.telemetry_staleness_s
    counts = Counter(r.state.value for r in detail.replicas)
    active = [r for r in detail.replicas if r.state is not _RS.TERMINATED]
    ready = [r.telemetry for r in active if r.state in _READY]
    coverage = Counter(_status(t, now, limit) for t in ready)
    ages = [(now - t.observed_at).total_seconds() for t in ready if t.observed_at and t.observed_at <= now]
    unavailable = {"request_failures": "Request failure counts are not recorded in replica telemetry."}
    tel: dict[str, object] = {
        "staleness_s": limit,
        **{k: coverage[k] for k in ("fresh", "stale", "missing", "future", "failed")},
        "oldest_probe_age_s": max(ages, default=None),
        "request_failures": None,
        "unavailable": unavailable,
        "gauge_note": "Only metrics observed in every ready replica's latest fresh probe are shown.",
    }
    if not ages:
        unavailable["oldest_probe_age_s"] = "No valid ready probe timestamp."
    for key, field in (
        ("running_requests", "running_requests"),
        ("waiting_requests", "waiting_requests"),
        ("active_tokens", "active_tokens"),
        ("last_recorded_tokens_per_second", "tokens_per_second"),
        ("max_recorded_ttft_ms_ewma", "ttft_ms_ewma"),
        ("max_recorded_tpot_ms_ewma", "tpot_ms_ewma"),
    ):
        values = [getattr(t, field) for t in ready if field in t.observed_metrics]
        if not ready or coverage["fresh"] != len(ready):
            unavailable[key] = "No complete fresh ready telemetry."
        elif len(values) != len(ready) or any(v is None or not math.isfinite(v) for v in values):
            unavailable[key] = "Metric not recorded for every ready replica."
        tel[key] = None if key in unavailable else max(values) if key.startswith("max_") else sum(values)
    zones = Counter(r.zone for r in active if r.zone)
    return {
        "state": dep.state.value,
        "can_manage": detail.can_manage,
        "desired_replicas": dep.desired_replicas,
        "ready_replicas": len(ready),
        "preemption_warn_replicas": counts[_RS.PREEMPTION_WARN.value],
        "draining_replicas": counts[_RS.DRAINING.value],
        "replica_states": dict(counts),
        "ready_telemetry": tel,
        "consecutive_health_failures": sum(r.telemetry.consecutive_health_failures for r in active),
        "placement": {
            "placed_replicas": zones.total(),
            "unknown_zone_replicas": len(active) - zones.total(),
            "distinct_zones": len(zones),
            "pods_per_replica": dep.capacity_policy.pods,
        },
        "latest_decisions": [
            d.model_dump(mode="json", include={"sequence", "kind", "from_replicas", "to_replicas", "decided_at"})
            for d in detail.decisions[:5]
        ],
    }


def _load_exclusion(t: rec.InferenceReplicaTelemetry, now: datetime, limit: int) -> str | None:
    status = _status(t, now, limit)
    if status != "fresh":
        return status
    if not {"running_requests", "waiting_requests"}.issubset(t.observed_metrics):
        return "missing_requests"
    if "kv_cache_utilization" not in t.observed_metrics or t.kv_cache_utilization is None:
        return "missing_kv"
    return None


def _routing(detail: InferenceDeploymentDetailView, excluded: set[str], now: datetime) -> dict[str, object]:
    dep = detail.deployment
    candidates = []
    exclusions: Counter[str] = Counter()
    for r in detail.replicas:
        if r.state not in _READY:
            continue
        if r.zone in excluded:
            exclusions["unavailable_zone"] += 1
            continue
        t = r.telemetry
        slots = (
            t.max_generation_slots if "max_generation_slots" in t.observed_metrics else None
        ) or dep.engine_spec.max_num_seqs
        reason = _load_exclusion(t, now, dep.autoscale_policy.telemetry_staleness_s)
        if excluded and not r.zone:
            exclusions["unknown_zone"] += 1
        elif reason:
            exclusions[reason] += 1
        elif "ttft_ms_ewma" not in t.observed_metrics or t.ttft_ms_ewma is None or not math.isfinite(t.ttft_ms_ewma):
            exclusions["missing_ttft"] += 1
        elif not r.endpoint_url or not slots:
            exclusions["missing_endpoint" if not r.endpoint_url else "missing_capacity"] += 1
        else:
            candidates.append(
                router.ReplicaRoutingCandidate(
                    replica_id=r.replica_id,
                    endpoint_url=r.endpoint_url,
                    is_preemption_warn=r.state is _RS.PREEMPTION_WARN,
                    running_requests=t.running_requests,
                    waiting_requests=t.waiting_requests,
                    capacity_seqs=slots,
                    kv_cache_utilization=t.kv_cache_utilization,
                    ttft_ms_ewma=t.ttft_ms_ewma,
                )
            )
    weights = router.RouterScoringWeights(
        **dep.router_policy.model_dump(include=set(router.RouterScoringWeights.__dataclass_fields__))
    )
    incomplete = exclusions.total() > exclusions["unavailable_zone"]
    ranked = [] if incomplete else router.rank_replicas(candidates, weights=weights)
    return {
        "candidates": len(candidates),
        "exclusions": dict(exclusions),
        "coverage": "unknown" if not candidates else "mixed" if incomplete else "complete",
        "preferred_load": ranked[0].effective_load if ranked else None,
        "basis": "Recorded load before added demand; no live inflight, prefix locality or endpoint verification.",
        "reason": None if ranked else "No complete routing evidence for eligible ready replicas.",
    }


def _capacity(
    dep: rec.InferenceDeploymentRecord,
    policy: rec.InferenceAutoscalePolicy,
    scenario: ScaleScenario,
    desired: int,
) -> dict[str, object]:
    cp = dep.capacity_policy
    excluded = set(scenario.unavailable_zones)
    zones = set(cp.zones) - excluded
    standby = dep.drain_policy.hot_standby_replicas
    # Mirror controller reconciliation: standby is bounded by the policy ceiling, not provisioned at zero.
    target = min(policy.max_replicas, desired + standby) if desired else 0
    pods = target * cp.pods
    shortfall = None if scenario.budget_pods is None else max(0, pods - scenario.budget_pods)
    blocked = bool(shortfall or (target and cp.zones and not zones))
    return {
        "required_pods": pods,
        "budget_pods": scenario.budget_pods,
        "budget_shortfall_pods": shortfall,
        "budget_reason": "No scenario pod budget supplied." if shortfall is None else None,
        "eligible_zones": len(zones) if cp.zones else None,
        "zone_reason": None if cp.zones else "No explicit placement zones configured.",
        "feasible": False if blocked else None,
        "reason": "Insufficient pod budget or no eligible zone."
        if blocked
        else "Free capacity and admission are not verified.",
    }


def simulate_scale(
    detail: InferenceDeploymentDetailView,
    policy: rec.InferenceAutoscalePolicy,
    state: rec.InferenceDeploymentState,
    scenario: ScaleScenario,
    now: datetime,
) -> dict[str, object]:
    dep = detail.deployment
    target = policy.target_replicas if state is rec.InferenceDeploymentState.ACTIVE else 0
    excluded = set(scenario.unavailable_zones)
    replicas = [r for r in detail.replicas if r.state in _READY | _WARMING and r.zone not in excluded]
    ready = []
    exclusions: Counter[str] = Counter()
    for r in replicas:
        if r.state in _READY and not r.is_surge:
            if issue := _load_exclusion(r.telemetry, now, policy.telemetry_staleness_s):
                exclusions[issue] += 1
            else:
                ready.append(r)
    warming = [r for r in replicas if r.state in _WARMING and not r.is_surge]
    config = scale.AutoscalePolicyConfig(
        hot_standby_replicas=dep.drain_policy.hot_standby_replicas,
        **policy.model_dump(include=set(scale.AutoscalePolicyConfig.__dataclass_fields__)),
    )
    up = next((d.decided_at for d in detail.decisions if d.kind in {_DK.SCALE_OUT, _DK.WAKE_FROM_ZERO}), None)
    down = next((d.decided_at for d in detail.decisions if d.kind in {_DK.SCALE_IN, _DK.SCALE_TO_ZERO}), None)

    def remaining(at: datetime | None, seconds: int) -> int:
        return max(0, math.ceil(seconds - (now - at).total_seconds())) if at else 0

    decision = None
    if dep.state is not rec.InferenceDeploymentState.ACTIVE or not policy.enabled:
        reason = "Autoscaling inactive."
    elif excluded and any(not r.zone for r in replicas):
        reason = "Unknown replica placement under zone exclusion."
    elif exclusions:
        reason = "Incomplete, failed, future or stale ready telemetry."
    elif not ready and policy.min_replicas <= dep.desired_replicas <= policy.max_replicas:
        reason = "No ready non-surge replica with load evidence."
    else:
        # The planner sums queue counts. Add scenario demand once, never extrapolate replica throughput.
        loads = [
            scale.AutoscaleReplicaLoad(
                replica_id=r.replica_id,
                is_ready=r.state in _READY,
                is_warming=r.state in _WARMING,
                is_surge=False,
                running_requests=r.telemetry.running_requests,
                waiting_requests=r.telemetry.waiting_requests
                + (scenario.additional_waiting_requests if i == 0 and ready else 0),
                kv_cache_utilization=r.telemetry.kv_cache_utilization,
                observed_at=r.telemetry.observed_at,
            )
            for i, r in enumerate(ready + warming)
        ]
        decision = scale.plan_inference_autoscale(
            desired_replicas=dep.desired_replicas,
            replicas=loads,
            policy=config,
            now=now,
            last_scale_up_at=up,
            last_scale_down_at=down,
            last_request_at=dep.last_request_at,
        )
        reason = decision.reason if decision else "No change under policy, cooldown and warming capacity."
    return {
        "training_world_resize": False,
        "capacity": _capacity(dep, policy, scenario, target),
        "routing": _routing(detail, excluded, now),
        "autoscale": {
            "exclusions": dict(exclusions),
            "coverage": "unknown" if not ready else "mixed" if exclusions else "complete",
            "capacity": _capacity(dep, policy, scenario, decision.to_replicas) if decision else None,
            "basis": "Independent controller tick from current desired count, not the manual serving target.",
            "action": decision.kind.value if decision else None,
            "to_replicas": decision.to_replicas if decision else None,
            "reason": reason,
            "warming_replicas": len(warming),
            "fresh_ready_replicas": len(ready),
            "additional_waiting_requests": scenario.additional_waiting_requests,
            "scale_up_cooldown_remaining_s": remaining(up, config.scale_up_cooldown_s),
            "scale_down_cooldown_remaining_s": remaining(down, config.scale_down_cooldown_s),
        },
    }
