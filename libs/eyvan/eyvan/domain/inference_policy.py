# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Adaptive preemption-aware replacement and drain state machine for inference replicas.

Pure domain decisions with zero cloud-provider names or transport imports.
Distinguishes short interruption notices (e.g. 30-second spot reclamation where
soft overlap would strand new requests) from longer scheduled maintenance
notices (e.g. 5-60 minutes where spawning a replacement immediately and serving
for up to ``soft_overlap_fraction`` of the notice preserves fleet throughput).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from eyvan._internal.compat import StrEnum


class ReplicaLifecycleState(StrEnum):
    """Lifecycle states of one managed inference replica."""

    PROVISIONING = "provisioning"
    WARMING = "warming"
    READY = "ready"
    PREEMPTION_WARN = "preemption_warn"
    DRAINING = "draining"
    REPLACING = "replacing"
    TERMINATED = "terminated"


class InterruptionActionKind(StrEnum):
    """Concrete controller action emitted by :func:`plan_replica_interruption`."""

    NOOP = "noop"
    START_PREEMPTION_WARN = "start_preemption_warn"
    ENTER_DRAINING = "enter_draining"
    RETIRE_REPLICA = "retire_replica"


@dataclass(frozen=True, slots=True)
class DrainPolicyConfig:
    """Timing and surge settings governing proactive replacement and draining."""

    soft_overlap_fraction: float = 0.5
    max_soft_overlap_s: int = 180
    min_overlap_notice_s: int = 60
    drain_timeout_s: int = 120
    safety_margin_s: int = 10
    max_surge_replicas: int = 2
    hot_standby_replicas: int = 0
    unhealthy_failure_threshold: int = 3


@dataclass(frozen=True, slots=True)
class InterruptionSignal:
    """Provider-neutral host interruption or maintenance notice."""

    kind: str  # "spot_preemption" | "scheduled_maintenance" | "host_unhealthy" | "operator_drain"
    detected_at: datetime
    deadline_at: datetime | None = None
    notice_window_s: int | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ReplicaLifecycleSnapshot:
    """Minimal state of one replica evaluated by the lifecycle planner."""

    replica_id: str
    state: ReplicaLifecycleState
    is_surge: bool = False
    replaced_by_replica_id: str | None = None
    replacing_replica_id: str | None = None
    interruption: InterruptionSignal | None = None
    soft_overlap_until: datetime | None = None
    drain_started_at: datetime | None = None
    drain_deadline_at: datetime | None = None
    inflight_requests: int = 0
    consecutive_health_failures: int = 0
    workload_terminal: bool = False


@dataclass(frozen=True, slots=True)
class ReplicaLifecycleAction:
    """Planned state transition and surge-replacement directive for one replica."""

    replica_id: str
    kind: InterruptionActionKind
    next_state: ReplicaLifecycleState
    spawn_replacement: bool = False
    soft_overlap_until: datetime | None = None
    drain_deadline_at: datetime | None = None
    reason: str = ""


def _effective_notice_seconds(signal: InterruptionSignal, now: datetime) -> int:
    if signal.deadline_at is not None:
        return max(0, int((signal.deadline_at - now).total_seconds()))
    if signal.notice_window_s is not None:
        elapsed = max(0.0, (now - signal.detected_at).total_seconds())
        return max(0, int(signal.notice_window_s - elapsed))
    return 0


def _compute_drain_deadline(
    *,
    now: datetime,
    signal: InterruptionSignal | None,
    policy: DrainPolicyConfig,
) -> datetime:
    default_deadline = now + timedelta(seconds=max(1, policy.drain_timeout_s))
    if signal is not None and signal.deadline_at is not None:
        safe_deadline = signal.deadline_at - timedelta(seconds=max(0, policy.safety_margin_s))
        if safe_deadline < now:
            return now
        return min(default_deadline, safe_deadline)
    if signal is not None and signal.notice_window_s is not None:
        inferred_deadline = signal.detected_at + timedelta(seconds=max(0, signal.notice_window_s))
        safe_deadline = inferred_deadline - timedelta(seconds=max(0, policy.safety_margin_s))
        if safe_deadline < now:
            return now
        return min(default_deadline, safe_deadline)
    return default_deadline


def plan_replica_lifecycle_actions(
    replicas: Sequence[ReplicaLifecycleSnapshot],
    *,
    policy: DrainPolicyConfig,
    max_replicas: int,
    now: datetime,
) -> list[ReplicaLifecycleAction]:
    """Compute proactive replacement, soft-overlap, drain, and retirement actions.

    Enforces:
    - Idempotent replacement pairing (never spawns a second surge replacement if
      ``replaced_by_replica_id`` is already active).
    - Bounded surge budget (``active_non_draining + active_surge <= max_replicas + max_surge_replicas``).
    - Adaptive drain: long notices (>= ``min_overlap_notice_s``) serve during the
      bounded soft-overlap window and exit early to ``DRAINING`` as soon as their
      paired replacement reaches ``READY``; short notices (< ``min_overlap_notice_s``)
      enter ``DRAINING`` immediately alongside replacement spawn.
    """

    by_id = {r.replica_id: r for r in replicas}
    active_non_terminal = [r for r in replicas if r.state is not ReplicaLifecycleState.TERMINATED]
    surge_budget_remaining = max(
        0,
        (max_replicas + max(0, policy.max_surge_replicas))
        - sum(
            1
            for r in active_non_terminal
            if r.state
            in {
                ReplicaLifecycleState.PROVISIONING,
                ReplicaLifecycleState.WARMING,
                ReplicaLifecycleState.READY,
                ReplicaLifecycleState.PREEMPTION_WARN,
            }
        ),
    )

    actions: list[ReplicaLifecycleAction] = []

    for r in replicas:
        if r.state is ReplicaLifecycleState.TERMINATED:
            continue

        # 1. Underlying workload already exited or vanished -> retire & replace if needed.
        if r.workload_terminal:
            has_live_replacement = (
                r.replaced_by_replica_id is not None
                and r.replaced_by_replica_id in by_id
                and by_id[r.replaced_by_replica_id].state is not ReplicaLifecycleState.TERMINATED
            )
            spawn = (not has_live_replacement) and (not r.is_surge) and surge_budget_remaining > 0
            if spawn:
                surge_budget_remaining -= 1
            actions.append(
                ReplicaLifecycleAction(
                    replica_id=r.replica_id,
                    kind=InterruptionActionKind.RETIRE_REPLICA,
                    next_state=ReplicaLifecycleState.TERMINATED,
                    spawn_replacement=spawn,
                    reason="underlying replica workload reached a terminal state",
                )
            )
            continue

        has_live_replacement = (
            r.replaced_by_replica_id is not None
            and r.replaced_by_replica_id in by_id
            and by_id[r.replaced_by_replica_id].state is not ReplicaLifecycleState.TERMINATED
        )
        replacement_ready = (
            r.replaced_by_replica_id is not None
            and r.replaced_by_replica_id in by_id
            and by_id[r.replaced_by_replica_id].state is ReplicaLifecycleState.READY
        )

        # 2. READY or WARMING replica receives an interruption notice or fails health threshold.
        if r.state in {ReplicaLifecycleState.READY, ReplicaLifecycleState.WARMING}:
            if r.interruption is not None:
                notice_s = _effective_notice_seconds(r.interruption, now)
                spawn = (not has_live_replacement) and surge_budget_remaining > 0
                if spawn:
                    surge_budget_remaining -= 1

                if (
                    r.state is ReplicaLifecycleState.READY
                    and r.interruption.kind != "operator_drain"
                    and notice_s >= policy.min_overlap_notice_s
                    and policy.soft_overlap_fraction > 0.0
                    and policy.max_soft_overlap_s > 0
                ):
                    overlap_s = min(
                        round(notice_s * policy.soft_overlap_fraction),
                        policy.max_soft_overlap_s,
                    )
                    overlap_until = now + timedelta(seconds=max(1, overlap_s))
                    drain_deadline = _compute_drain_deadline(now=overlap_until, signal=r.interruption, policy=policy)
                    actions.append(
                        ReplicaLifecycleAction(
                            replica_id=r.replica_id,
                            kind=InterruptionActionKind.START_PREEMPTION_WARN,
                            next_state=ReplicaLifecycleState.PREEMPTION_WARN,
                            spawn_replacement=spawn,
                            soft_overlap_until=overlap_until,
                            drain_deadline_at=drain_deadline,
                            reason=(
                                f"{r.interruption.kind} notice ({notice_s}s window): "
                                f"soft-overlap {overlap_s}s while replacement provisions"
                            ),
                        )
                    )
                else:
                    drain_deadline = _compute_drain_deadline(now=now, signal=r.interruption, policy=policy)
                    if r.interruption.kind == "operator_drain":
                        immediate_reason = f"{r.interruption.kind}: draining immediately" + (
                            " and launching replacement" if spawn else ""
                        )
                    elif r.state is not ReplicaLifecycleState.READY:
                        immediate_reason = (
                            f"{r.interruption.kind} while {r.state.value} ({notice_s}s remaining): "
                            "draining immediately" + (" and launching replacement" if spawn else "")
                        )
                    elif policy.soft_overlap_fraction <= 0.0 or policy.max_soft_overlap_s <= 0:
                        immediate_reason = (
                            f"{r.interruption.kind} ({notice_s}s remaining; soft-overlap disabled): "
                            "draining immediately" + (" and launching replacement" if spawn else "")
                        )
                    else:
                        immediate_reason = (
                            f"{r.interruption.kind} ({notice_s}s remaining < {policy.min_overlap_notice_s}s "
                            "overlap floor): draining immediately" + (" and launching replacement" if spawn else "")
                        )
                    actions.append(
                        ReplicaLifecycleAction(
                            replica_id=r.replica_id,
                            kind=InterruptionActionKind.ENTER_DRAINING,
                            next_state=ReplicaLifecycleState.DRAINING,
                            spawn_replacement=spawn,
                            drain_deadline_at=drain_deadline,
                            reason=immediate_reason,
                        )
                    )
                continue

            if r.state is ReplicaLifecycleState.READY and r.consecutive_health_failures >= max(
                1, policy.unhealthy_failure_threshold
            ):
                spawn = (not has_live_replacement) and surge_budget_remaining > 0
                if spawn:
                    surge_budget_remaining -= 1
                drain_deadline = now + timedelta(seconds=max(1, min(30, policy.drain_timeout_s)))
                actions.append(
                    ReplicaLifecycleAction(
                        replica_id=r.replica_id,
                        kind=InterruptionActionKind.ENTER_DRAINING,
                        next_state=ReplicaLifecycleState.DRAINING,
                        spawn_replacement=spawn,
                        drain_deadline_at=drain_deadline,
                        reason=f"replica failed {r.consecutive_health_failures} consecutive health probes",
                    )
                )
            continue

        # 3. PREEMPTION_WARN -> DRAINING when replacement is ready OR soft overlap expires.
        if r.state is ReplicaLifecycleState.PREEMPTION_WARN:
            spawn = (not has_live_replacement) and surge_budget_remaining > 0
            overlap_expired = r.soft_overlap_until is None or now >= r.soft_overlap_until
            if replacement_ready or overlap_expired:
                if spawn:
                    surge_budget_remaining -= 1
                drain_deadline = _compute_drain_deadline(now=now, signal=r.interruption, policy=policy)
                why = "paired replacement is ready" if replacement_ready else "soft-overlap window elapsed"
                actions.append(
                    ReplicaLifecycleAction(
                        replica_id=r.replica_id,
                        kind=InterruptionActionKind.ENTER_DRAINING,
                        next_state=ReplicaLifecycleState.DRAINING,
                        spawn_replacement=spawn,
                        drain_deadline_at=drain_deadline,
                        reason=f"stopping new request admission ({why})",
                    )
                )
            elif spawn:
                surge_budget_remaining -= 1
                actions.append(
                    ReplicaLifecycleAction(
                        replica_id=r.replica_id,
                        kind=InterruptionActionKind.START_PREEMPTION_WARN,
                        next_state=ReplicaLifecycleState.PREEMPTION_WARN,
                        spawn_replacement=True,
                        soft_overlap_until=r.soft_overlap_until,
                        drain_deadline_at=r.drain_deadline_at,
                        reason="spawning replacement replica now that surge budget is available",
                    )
                )
            continue

        # 4. DRAINING -> REPLACING/retire once inflight == 0 OR drain deadline passes.
        if r.state is ReplicaLifecycleState.DRAINING:
            deadline_hit = r.drain_deadline_at is not None and now >= r.drain_deadline_at
            if r.inflight_requests <= 0 or deadline_hit:
                why = "all in-flight requests drained" if r.inflight_requests <= 0 else "drain deadline reached"
                actions.append(
                    ReplicaLifecycleAction(
                        replica_id=r.replica_id,
                        kind=InterruptionActionKind.RETIRE_REPLICA,
                        next_state=ReplicaLifecycleState.REPLACING,
                        spawn_replacement=False,
                        reason=f"retiring drained replica ({why})",
                    )
                )
            continue

        # 5. REPLACING -> retire child workload if still open.
        if r.state is ReplicaLifecycleState.REPLACING:
            actions.append(
                ReplicaLifecycleAction(
                    replica_id=r.replica_id,
                    kind=InterruptionActionKind.RETIRE_REPLICA,
                    next_state=ReplicaLifecycleState.TERMINATED,
                    spawn_replacement=False,
                    reason="completing replica retirement",
                )
            )

    return actions


__all__ = (
    "DrainPolicyConfig",
    "InterruptionActionKind",
    "InterruptionSignal",
    "ReplicaLifecycleAction",
    "ReplicaLifecycleSnapshot",
    "ReplicaLifecycleState",
    "plan_replica_lifecycle_actions",
)
