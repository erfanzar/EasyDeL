# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Autoscaling decision engine for managed inference deployments.

Pure domain module: computes desired replica counts from queue depth, in-flight
load, KV-cache utilization, idle timers, and separate scale-up/scale-down
cooldowns while refusing to act on stale telemetry.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from eyvan._internal.compat import StrEnum


class AutoscaleActionKind(StrEnum):
    """Type of autoscaling adjustment recommended by :func:`plan_inference_autoscale`."""

    SCALE_OUT = "scale_out"
    SCALE_IN = "scale_in"
    SCALE_TO_ZERO = "scale_to_zero"


@dataclass(frozen=True, slots=True)
class AutoscalePolicyConfig:
    """Thresholds, bounds, and cooldowns for inference deployment autoscaling."""

    enabled: bool = True
    min_replicas: int = 1
    max_replicas: int = 10
    hot_standby_replicas: int = 0
    target_inflight_per_replica: float = 16.0
    scale_up_queue_threshold: int = 4
    scale_up_kv_utilization: float = 0.80
    scale_down_kv_utilization: float = 0.25
    scale_up_cooldown_s: int = 60
    scale_down_cooldown_s: int = 300
    idle_scale_to_zero_s: int = 900
    max_scale_up_step: int = 4
    max_scale_down_step: int = 2
    telemetry_staleness_s: int = 30


@dataclass(frozen=True, slots=True)
class AutoscaleReplicaLoad:
    """Per-replica load reading fed into the autoscaler."""

    replica_id: str
    is_ready: bool
    is_warming: bool
    is_surge: bool
    running_requests: int = 0
    waiting_requests: int = 0
    kv_cache_utilization: float | None = None
    observed_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class AutoscaleDecision:
    """One committed scaling plan emitted by :func:`plan_inference_autoscale`."""

    kind: AutoscaleActionKind
    from_replicas: int
    to_replicas: int
    reason: str
    total_running: int
    total_waiting: int
    mean_kv_utilization: float | None


def plan_inference_autoscale(
    *,
    desired_replicas: int,
    replicas: Sequence[AutoscaleReplicaLoad],
    policy: AutoscalePolicyConfig,
    now: datetime,
    last_scale_up_at: datetime | None = None,
    last_scale_down_at: datetime | None = None,
    last_request_at: datetime | None = None,
) -> AutoscaleDecision | None:
    """Evaluate aggregate fleet pressure and return a scaling decision, or ``None``."""

    if not policy.enabled:
        return None

    floor_replicas = min(policy.max_replicas, max(0, policy.min_replicas))
    standby = max(0, policy.hot_standby_replicas)
    # Never count surge replacements or draining replicas in steady-state target math.
    non_surge = [r for r in replicas if not r.is_surge]
    ready = [r for r in non_surge if r.is_ready]
    warming = [r for r in non_surge if r.is_warming]

    if desired_replicas < floor_replicas:
        return AutoscaleDecision(
            kind=AutoscaleActionKind.SCALE_OUT,
            from_replicas=desired_replicas,
            to_replicas=floor_replicas,
            reason=f"enforcing minimum replica floor ({floor_replicas})",
            total_running=sum(r.running_requests for r in ready),
            total_waiting=sum(r.waiting_requests for r in ready),
            mean_kv_utilization=None,
        )

    if desired_replicas > policy.max_replicas:
        return AutoscaleDecision(
            kind=AutoscaleActionKind.SCALE_IN,
            from_replicas=desired_replicas,
            to_replicas=policy.max_replicas,
            reason=f"clamping desired replicas to max_replicas={policy.max_replicas}",
            total_running=sum(r.running_requests for r in ready),
            total_waiting=sum(r.waiting_requests for r in ready),
            mean_kv_utilization=None,
        )

    if not ready:
        return None

    # Staleness guard: refuse to act when no ready replica has fresh telemetry.
    fresh = [
        r
        for r in ready
        if r.observed_at is not None and (now - r.observed_at).total_seconds() <= policy.telemetry_staleness_s
    ]
    if not fresh:
        return None

    total_running = sum(max(0, r.running_requests) for r in fresh)
    total_waiting = sum(max(0, r.waiting_requests) for r in fresh)
    kv_readings = [r.kv_cache_utilization for r in fresh if r.kv_cache_utilization is not None]
    mean_kv = (sum(kv_readings) / len(kv_readings)) if kv_readings else None
    max_kv = max(kv_readings) if kv_readings else None

    target_per_rep = max(1.0, float(policy.target_inflight_per_replica))
    effective_capacity_count = len(ready) + len(warming)

    # --- Scale-up evaluation ---
    # ``desired_replicas`` tracks the serving replica target; ``hot_standby_replicas``
    # is added once at reconciliation time (capped by ``max_replicas``) so standby
    # headroom is never double-counted and ``min_replicas=0`` never oscillates.
    up_cooled = last_scale_up_at is None or (now - last_scale_up_at).total_seconds() >= policy.scale_up_cooldown_s
    if up_cooled and desired_replicas < policy.max_replicas:
        demand_by_load = math.ceil((total_running + total_waiting) / target_per_rep)
        reasons: list[str] = []
        proposed = desired_replicas

        if total_waiting >= max(1, policy.scale_up_queue_threshold):
            proposed = max(proposed, demand_by_load)
            reasons.append(f"waiting_requests={total_waiting} >= {policy.scale_up_queue_threshold}")

        mean_inflight = float(total_running + total_waiting) / float(max(1, len(fresh)))
        if mean_inflight > target_per_rep:
            proposed = max(proposed, demand_by_load)
            reasons.append(f"mean_inflight={mean_inflight:.1f} > {target_per_rep:.1f}")

        if max_kv is not None and max_kv >= policy.scale_up_kv_utilization:
            kv_ratio = max_kv / max(0.1, policy.scale_up_kv_utilization)
            serving_fresh = max(1, len(fresh) - standby)
            kv_target = math.ceil(serving_fresh * kv_ratio) + 1
            proposed = max(proposed, kv_target)
            reasons.append(f"kv_utilization={max_kv:.2f} >= {policy.scale_up_kv_utilization:.2f}")

        # Avoid overshooting while newly requested replicas (including standby) are still booting.
        needed_total = min(policy.max_replicas, proposed + standby)
        if reasons and needed_total > effective_capacity_count:
            next_count = min(policy.max_replicas, desired_replicas + max(1, policy.max_scale_up_step), proposed)
            if next_count > desired_replicas:
                return AutoscaleDecision(
                    kind=AutoscaleActionKind.SCALE_OUT,
                    from_replicas=desired_replicas,
                    to_replicas=next_count,
                    reason="; ".join(reasons),
                    total_running=total_running,
                    total_waiting=total_waiting,
                    mean_kv_utilization=mean_kv,
                )

    # --- Scale-down evaluation ---
    down_cooled = (
        last_scale_down_at is None or (now - last_scale_down_at).total_seconds() >= policy.scale_down_cooldown_s
    )
    if not down_cooled or desired_replicas <= policy.min_replicas:
        return None
    if total_waiting > 0:
        return None
    if mean_kv is not None and mean_kv > policy.scale_down_kv_utilization:
        return None

    # Scale-to-zero check (only when min_replicas == 0 and entire fleet has been idle).
    if policy.min_replicas == 0 and total_running == 0:
        idle_ref = last_request_at
        if idle_ref is not None and (now - idle_ref).total_seconds() >= policy.idle_scale_to_zero_s:
            return AutoscaleDecision(
                kind=AutoscaleActionKind.SCALE_TO_ZERO,
                from_replicas=desired_replicas,
                to_replicas=0,
                reason=f"idle for {int((now - idle_ref).total_seconds())}s >= {policy.idle_scale_to_zero_s}s",
                total_running=0,
                total_waiting=0,
                mean_kv_utilization=mean_kv,
            )

    # Hysteresis: require load to fit cleanly inside 50% of target capacity per remaining replica.
    hysteresis_target = max(1.0, 0.5 * target_per_rep)
    needed_serving = math.ceil(total_running / hysteresis_target)
    target_serving = max(floor_replicas, needed_serving)
    if target_serving < desired_replicas:
        next_count = max(
            floor_replicas,
            desired_replicas - max(1, policy.max_scale_down_step),
            target_serving,
        )
        if next_count < desired_replicas:
            return AutoscaleDecision(
                kind=AutoscaleActionKind.SCALE_IN,
                from_replicas=desired_replicas,
                to_replicas=next_count,
                reason=f"low utilization (running={total_running}, waiting=0, mean_kv={mean_kv})",
                total_running=total_running,
                total_waiting=0,
                mean_kv_utilization=mean_kv,
            )
    return None


__all__ = (
    "AutoscaleActionKind",
    "AutoscaleDecision",
    "AutoscalePolicyConfig",
    "AutoscaleReplicaLoad",
    "plan_inference_autoscale",
)
