# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Adaptive preemption-aware replacement and drain state machine for inference replicas."""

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
    """Concrete controller action emitted by :func:`plan_replica_lifecycle_actions`."""

    NOOP = "noop"
    START_PREEMPTION_WARN = "start_preemption_warn"
    ENTER_DRAINING = "enter_draining"
    RETIRE_REPLICA = "retire_replica"


_BUDGETED_STATES = frozenset(
    {
        ReplicaLifecycleState.PROVISIONING,
        ReplicaLifecycleState.WARMING,
        ReplicaLifecycleState.READY,
        ReplicaLifecycleState.PREEMPTION_WARN,
    }
)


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

    kind: str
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
        return max(0, int(signal.notice_window_s - max(0.0, (now - signal.detected_at).total_seconds())))
    return 0


def _compute_drain_deadline(*, now: datetime, signal: InterruptionSignal | None, policy: DrainPolicyConfig) -> datetime:
    default_deadline = now + timedelta(seconds=max(1, policy.drain_timeout_s))
    raw_deadline: datetime | None = None
    if signal is not None:
        if signal.deadline_at is not None:
            raw_deadline = signal.deadline_at
        elif signal.notice_window_s is not None:
            raw_deadline = signal.detected_at + timedelta(seconds=max(0, signal.notice_window_s))
    if raw_deadline is None:
        return default_deadline
    safe = raw_deadline - timedelta(seconds=max(0, policy.safety_margin_s))
    return now if safe < now else min(default_deadline, safe)


def _immediate_drain_reason(
    r: ReplicaLifecycleSnapshot, sig: InterruptionSignal, notice_s: int, policy: DrainPolicyConfig, spawn: bool
) -> str:
    suffix = " and launching replacement" if spawn else ""
    if sig.kind == "operator_drain":
        return f"{sig.kind}: draining immediately{suffix}"
    if r.state is not ReplicaLifecycleState.READY:
        return f"{sig.kind} while {r.state.value} ({notice_s}s remaining): draining immediately{suffix}"
    if policy.soft_overlap_fraction <= 0.0 or policy.max_soft_overlap_s <= 0:
        return f"{sig.kind} ({notice_s}s remaining; soft-overlap disabled): draining immediately{suffix}"
    return (
        f"{sig.kind} ({notice_s}s remaining < {policy.min_overlap_notice_s}s overlap floor): "
        f"draining immediately{suffix}"
    )


def plan_replica_lifecycle_actions(
    replicas: Sequence[ReplicaLifecycleSnapshot],
    *,
    policy: DrainPolicyConfig,
    max_replicas: int,
    now: datetime,
) -> list[ReplicaLifecycleAction]:
    """Compute proactive replacement, soft-overlap, drain, and retirement actions."""
    by_id = {r.replica_id: r for r in replicas}
    surge_budget = max(
        0, (max_replicas + max(0, policy.max_surge_replicas)) - sum(r.state in _BUDGETED_STATES for r in replicas)
    )
    actions: list[ReplicaLifecycleAction] = []
    S = ReplicaLifecycleState
    A = InterruptionActionKind

    def _claim_surge(allow: bool) -> bool:
        nonlocal surge_budget
        if allow and surge_budget > 0:
            surge_budget -= 1
            return True
        return False

    for r in replicas:
        if r.state is S.TERMINATED:
            continue
        repl = by_id.get(r.replaced_by_replica_id) if r.replaced_by_replica_id is not None else None
        has_live_repl = repl is not None and repl.state is not S.TERMINATED
        repl_ready = repl is not None and repl.state is S.READY

        if r.workload_terminal:
            actions.append(
                ReplicaLifecycleAction(
                    r.replica_id,
                    A.RETIRE_REPLICA,
                    S.TERMINATED,
                    spawn_replacement=_claim_surge(not has_live_repl and not r.is_surge),
                    reason="underlying replica workload reached a terminal state",
                )
            )
            continue

        if r.state in {S.READY, S.WARMING}:
            if (sig := r.interruption) is not None:
                notice_s = _effective_notice_seconds(sig, now)
                spawn = _claim_surge(not has_live_repl)
                if (
                    r.state is S.READY
                    and sig.kind != "operator_drain"
                    and notice_s >= policy.min_overlap_notice_s
                    and policy.soft_overlap_fraction > 0.0
                    and policy.max_soft_overlap_s > 0
                ):
                    overlap_s = min(round(notice_s * policy.soft_overlap_fraction), policy.max_soft_overlap_s)
                    overlap_until = now + timedelta(seconds=max(1, overlap_s))
                    actions.append(
                        ReplicaLifecycleAction(
                            r.replica_id,
                            A.START_PREEMPTION_WARN,
                            S.PREEMPTION_WARN,
                            spawn_replacement=spawn,
                            soft_overlap_until=overlap_until,
                            drain_deadline_at=_compute_drain_deadline(now=overlap_until, signal=sig, policy=policy),
                            reason=(
                                f"{sig.kind} notice ({notice_s}s window): "
                                f"soft-overlap {overlap_s}s while replacement provisions"
                            ),
                        )
                    )
                else:
                    actions.append(
                        ReplicaLifecycleAction(
                            r.replica_id,
                            A.ENTER_DRAINING,
                            S.DRAINING,
                            spawn_replacement=spawn,
                            drain_deadline_at=_compute_drain_deadline(now=now, signal=sig, policy=policy),
                            reason=_immediate_drain_reason(r, sig, notice_s, policy, spawn),
                        )
                    )
                continue
            if r.state is S.READY and r.consecutive_health_failures >= max(1, policy.unhealthy_failure_threshold):
                actions.append(
                    ReplicaLifecycleAction(
                        r.replica_id,
                        A.ENTER_DRAINING,
                        S.DRAINING,
                        spawn_replacement=_claim_surge(not has_live_repl),
                        drain_deadline_at=now + timedelta(seconds=max(1, min(30, policy.drain_timeout_s))),
                        reason=f"replica failed {r.consecutive_health_failures} consecutive health probes",
                    )
                )
        elif r.state is S.PREEMPTION_WARN:
            if repl_ready or r.soft_overlap_until is None or now >= r.soft_overlap_until:
                why = "paired replacement is ready" if repl_ready else "soft-overlap window elapsed"
                actions.append(
                    ReplicaLifecycleAction(
                        r.replica_id,
                        A.ENTER_DRAINING,
                        S.DRAINING,
                        spawn_replacement=_claim_surge(not has_live_repl),
                        drain_deadline_at=_compute_drain_deadline(now=now, signal=r.interruption, policy=policy),
                        reason=f"stopping new request admission ({why})",
                    )
                )
            elif _claim_surge(not has_live_repl):
                actions.append(
                    ReplicaLifecycleAction(
                        r.replica_id,
                        A.START_PREEMPTION_WARN,
                        S.PREEMPTION_WARN,
                        spawn_replacement=True,
                        soft_overlap_until=r.soft_overlap_until,
                        drain_deadline_at=r.drain_deadline_at,
                        reason="spawning replacement replica now that surge budget is available",
                    )
                )
        elif r.state is S.DRAINING:
            if r.inflight_requests <= 0 or (r.drain_deadline_at is not None and now >= r.drain_deadline_at):
                why = "all in-flight requests drained" if r.inflight_requests <= 0 else "drain deadline reached"
                actions.append(
                    ReplicaLifecycleAction(
                        r.replica_id, A.RETIRE_REPLICA, S.REPLACING, reason=f"retiring drained replica ({why})"
                    )
                )
        elif r.state is S.REPLACING:
            actions.append(
                ReplicaLifecycleAction(
                    r.replica_id, A.RETIRE_REPLICA, S.TERMINATED, reason="completing replica retirement"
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
