# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Service policy, reconciliation, health evaluation, replica lifecycle, and autoscaling."""

from __future__ import annotations

import json
import math
import typing as tp
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from eyvan.records import (
    CellRecord,
    CellState,
    LeaseRecord,
    LeaseState,
    ServiceDecisionKind,
    ServiceDecisionRecord,
    ServiceObservation,
    ServiceProbeOutcome,
    ServiceReplicaHealthRecord,
    ServiceReplicaHealthState,
    WorkloadRecord,
    WorkloadState,
)
from eyvan.server.service.errors import InputError
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES

_REPLICAS = "eyvan.service/replicas"
_REVISION = "eyvan.service/revision"
_MAX_UNAVAILABLE = "eyvan.service/max_unavailable"
_MAX_SURGE = "eyvan.service/max_surge"
_BACKOFF_S = "eyvan.service/restart_backoff_s"
_HEALTH_PATH = "eyvan.service/health_path"
_HEALTH_TIMEOUT_S = "eyvan.service/health_timeout_s"
_HEALTH_FAILURE_THRESHOLD = "eyvan.service/health_failure_threshold"
_AUTOSCALE = "eyvan.service/autoscale"
_MIN_REPLICAS = "eyvan.service/min_replicas"
_MAX_REPLICAS = "eyvan.service/max_replicas"
_SCALE_COOLDOWN_S = "eyvan.service/scale_cooldown_s"
_SCALE_STEP = "eyvan.service/scale_step"
_SCALE_OUT_LOAD = "eyvan.service/scale_out_load"
_SCALE_IN_LOAD = "eyvan.service/scale_in_load"
_LOAD_MAX_AGE_S = "eyvan.service/load_max_age_s"

CHILD_REVISION = "eyvan.service/child_revision"
_MAX_BACKOFF_S = 300.0
_PLACED_WORKLOAD_STATES = frozenset(
    {WorkloadState.LEASED, WorkloadState.DISPATCHING, WorkloadState.RUNNING, WorkloadState.CHECKPOINTING}
)
_DEAD_LEASE_STATES = frozenset({LeaseState.RELEASED, LeaseState.EXPIRED})


@dataclass(frozen=True, slots=True)
class ServicePolicy:
    """Desired state, roll bounds, health check, and autoscaling policy for a service."""

    replicas: int
    revision: str
    max_unavailable: int = 1
    max_surge: int = 0
    restart_backoff_s: float = 5.0
    health_path: str = ""
    health_timeout_s: float = 2.0
    health_failure_threshold: int = 3
    autoscale: bool = False
    min_replicas: int | None = None
    max_replicas: int | None = None
    scale_cooldown_s: float = 300.0
    scale_step: int = 1
    scale_out_load: float = 0.8
    scale_in_load: float = 0.3
    load_max_age_s: float = 60.0

    def __post_init__(self) -> None:
        checks = (
            (self.replicas < 0, "a service cannot have a negative replica count"),
            (not self.revision, "a service requires a revision"),
            (self.max_unavailable < 0 or self.max_surge < 0, "service roll bounds cannot be negative"),
            (
                self.max_unavailable == 0 and self.max_surge == 0 and bool(self.replicas),
                "a service roll requires max_unavailable or max_surge above zero",
            ),
            (
                not math.isfinite(self.restart_backoff_s) or self.restart_backoff_s < 0,
                "a service restart backoff must be finite and nonnegative",
            ),
            (bool(self.health_path) and not self.health_path.startswith("/"), "a service health path must be absolute"),
            (
                not math.isfinite(self.health_timeout_s) or self.health_timeout_s <= 0,
                "a service health timeout must be finite and positive",
            ),
            (self.health_failure_threshold < 1, "a service health failure threshold must be at least one"),
            (
                self.autoscale and (self.min_replicas is None or self.max_replicas is None),
                "an autoscaled service must declare explicit min_replicas and max_replicas",
            ),
            (
                (self.min_replicas is not None and self.min_replicas < 0)
                or (self.max_replicas is not None and self.max_replicas < 0),
                "service replica bounds cannot be negative",
            ),
            (
                self.min_replicas is not None
                and self.max_replicas is not None
                and self.min_replicas > self.max_replicas,
                "a service minimum replica count cannot exceed its maximum",
            ),
            (
                not math.isfinite(self.scale_cooldown_s) or self.scale_cooldown_s < 0,
                "a service scale cooldown must be finite and nonnegative",
            ),
            (self.scale_step < 1, "a service scale step must be at least one"),
            (
                not 0.0 <= self.scale_in_load < self.scale_out_load <= 1.0,
                "service scale thresholds must satisfy 0 <= scale_in < scale_out <= 1",
            ),
            (
                not math.isfinite(self.load_max_age_s) or self.load_max_age_s <= 0,
                "a service load observation window must be finite and positive",
            ),
        )
        for failed, message in checks:
            if failed:
                raise InputError(message)


@dataclass(frozen=True, slots=True)
class ServicePlan:
    """Reconciliation actions decided for one service."""

    submit: int = 0
    cancel: tuple[str, ...] = field(default_factory=tuple)
    wait_seconds: float = 0.0
    detail: str = ""


def service_policy(metadata: tp.Mapping[str, str]) -> ServicePolicy | None:
    """Parse a service policy from parent metadata, or ``None`` if not a service."""

    if _REPLICAS not in metadata:
        return None
    try:
        return ServicePolicy(
            replicas=int(metadata[_REPLICAS]),
            revision=metadata.get(_REVISION, ""),
            max_unavailable=int(metadata.get(_MAX_UNAVAILABLE, 1)),
            max_surge=int(metadata.get(_MAX_SURGE, 0)),
            restart_backoff_s=float(metadata.get(_BACKOFF_S, 5.0)),
            health_path=metadata.get(_HEALTH_PATH, ""),
            health_timeout_s=float(metadata.get(_HEALTH_TIMEOUT_S, 2.0)),
            health_failure_threshold=int(metadata.get(_HEALTH_FAILURE_THRESHOLD, 3)),
            autoscale=_flag(metadata.get(_AUTOSCALE, "")),
            min_replicas=_optional_count(metadata.get(_MIN_REPLICAS)),
            max_replicas=_optional_count(metadata.get(_MAX_REPLICAS)),
            scale_cooldown_s=float(metadata.get(_SCALE_COOLDOWN_S, 300.0)),
            scale_step=int(metadata.get(_SCALE_STEP, 1)),
            scale_out_load=float(metadata.get(_SCALE_OUT_LOAD, 0.8)),
            scale_in_load=float(metadata.get(_SCALE_IN_LOAD, 0.3)),
            load_max_age_s=float(metadata.get(_LOAD_MAX_AGE_S, 60.0)),
        )
    except (TypeError, ValueError) as exc:
        raise InputError(f"service policy is malformed: {exc}") from exc


def _flag(value: str) -> bool:
    if not value or value in {"off", "false", "0", "no"}:
        return False
    if value in {"on", "true", "1", "yes"}:
        return True
    raise InputError(f"service autoscale flag {value!r} is neither on nor off")


def _optional_count(value: str | None) -> int | None:
    return None if value is None else int(value)


def service_metadata(policy: ServicePolicy) -> dict[str, str]:
    """Serialize a policy into metadata, omitting unchanged default optional keys."""

    rendered = {
        _REPLICAS: str(policy.replicas),
        _REVISION: policy.revision,
        _MAX_UNAVAILABLE: str(policy.max_unavailable),
        _MAX_SURGE: str(policy.max_surge),
        _BACKOFF_S: str(policy.restart_backoff_s),
    }
    default = ServicePolicy(replicas=policy.replicas, revision=policy.revision)
    optional: tuple[tuple[str, object, object], ...] = (
        (_HEALTH_PATH, policy.health_path, default.health_path),
        (_HEALTH_TIMEOUT_S, policy.health_timeout_s, default.health_timeout_s),
        (_HEALTH_FAILURE_THRESHOLD, policy.health_failure_threshold, default.health_failure_threshold),
        (_AUTOSCALE, "on" if policy.autoscale else "off", "off"),
        (_MIN_REPLICAS, policy.min_replicas, default.min_replicas),
        (_MAX_REPLICAS, policy.max_replicas, default.max_replicas),
        (_SCALE_COOLDOWN_S, policy.scale_cooldown_s, default.scale_cooldown_s),
        (_SCALE_STEP, policy.scale_step, default.scale_step),
        (_SCALE_OUT_LOAD, policy.scale_out_load, default.scale_out_load),
        (_SCALE_IN_LOAD, policy.scale_in_load, default.scale_in_load),
        (_LOAD_MAX_AGE_S, policy.load_max_age_s, default.load_max_age_s),
    )
    for name, value, fallback in optional:
        if value != fallback and value is not None:
            rendered[name] = str(value)
    return rendered


def scaled_service_metadata(metadata: tp.Mapping[str, str], *, replicas: int) -> dict[str, str]:
    """Return service metadata updated with a new declared replica count."""

    if replicas < 0:
        raise InputError("a service cannot be scaled to a negative replica count")
    return {**metadata, _REPLICAS: str(replicas)}


def child_revision(child: WorkloadRecord) -> str:
    """Return the revision a replica was started for."""

    return child.spec.metadata.get(CHILD_REVISION, "")


def plan_service(policy: ServicePolicy, children: tp.Sequence[WorkloadRecord], *, now: datetime) -> ServicePlan:
    """Compute desired submissions/cancellations for one service from its children."""

    live = [c for c in children if c.state not in TERMINAL_WORKLOAD_STATES]
    current = [c for c in live if child_revision(c) == policy.revision]
    stale = [c for c in live if child_revision(c) != policy.revision]

    if policy.replicas == 0:
        return (
            ServicePlan(cancel=tuple(c.id for c in live), detail="scaling to zero")
            if live
            else ServicePlan(detail="stopped")
        )

    if stale:
        floor = policy.replicas - policy.max_unavailable
        serving = sum(c.state is WorkloadState.RUNNING for c in live)
        allowed_down = max(0, serving - floor)
        nonserving = [c.id for c in stale if c.state not in {WorkloadState.RUNNING, WorkloadState.CANCELLING}]
        running_stale = [c.id for c in stale if c.state is WorkloadState.RUNNING]
        retiring = (nonserving + running_stale)[: len(nonserving) + allowed_down]
        if retiring:
            return ServicePlan(cancel=tuple(retiring), detail=f"rolling to {policy.revision}")
        if len(current) + len(stale) < policy.replicas + policy.max_surge:
            return ServicePlan(submit=1, detail=f"surging to {policy.revision}")
        return ServicePlan(detail=f"waiting for a replica to stop before rolling to {policy.revision}")

    missing = policy.replicas - len(current)
    if missing > 0:
        wait = _restart_backoff(policy, children, now=now)
        if wait > 0:
            return ServicePlan(wait_seconds=wait, detail="backing off after repeated replica failures")
        return ServicePlan(submit=missing, detail=f"starting {missing} replica(s)")
    if missing < 0:
        return ServicePlan(cancel=tuple(c.id for c in current[missing:]), detail="scaling in")
    return ServicePlan(detail="steady")


def _restart_backoff(policy: ServicePolicy, children: tp.Sequence[WorkloadRecord], *, now: datetime) -> float:
    window = now - timedelta(seconds=_MAX_BACKOFF_S)
    recent = [c for c in children if c.state is WorkloadState.FAILED and c.updated_at >= window]
    if not recent:
        return 0.0
    last = max(c.updated_at for c in recent)
    delay = policy.restart_backoff_s
    if delay > 0:
        steps = len(recent) - 1
        _, base_exp = math.frexp(delay)
        _, ceil_exp = math.frexp(_MAX_BACKOFF_S)
        delay = _MAX_BACKOFF_S if base_exp + steps > ceil_exp else min(math.ldexp(delay, steps), _MAX_BACKOFF_S)
    return max(0.0, delay - (now - last).total_seconds())


@dataclass(frozen=True, slots=True)
class ServiceProbeResult:
    """Outcome of a single health probe attempt."""

    outcome: ServiceProbeOutcome
    detail: str = ""
    load: float | None = None


class ServiceHealthProbe(tp.Protocol):
    """Protocol for probing whether a single replica is serving."""

    async def __call__(self, *, endpoint: str, path: str, timeout_s: float) -> ServiceProbeResult: ...


def probe_from_response(status: int, body: str) -> ServiceProbeResult:
    """Classify one completed HTTP health exchange."""

    if 200 <= status < 300:
        return ServiceProbeResult(
            outcome=ServiceProbeOutcome.SUCCESS,
            detail=f"health endpoint answered {status}",
            load=reported_load(body),
        )
    return ServiceProbeResult(outcome=ServiceProbeOutcome.FAILURE, detail=f"health endpoint answered {status}")


def probe_unreachable(detail: str) -> ServiceProbeResult:
    """Record an indeterminate transport/timeout failure as UNKNOWN."""

    return ServiceProbeResult(outcome=ServiceProbeOutcome.UNKNOWN, detail=detail[:512])


def reported_load(body: str) -> float | None:
    """Extract a replica's self-reported load in ``[0, 1]`` from a JSON health body."""

    try:
        document = json.loads(body)
    except (TypeError, ValueError):
        return None
    if not isinstance(document, dict):
        return None
    value = document.get("load")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    load = float(value)
    return load if math.isfinite(load) and 0.0 <= load <= 1.0 else None


def apply_probe(
    previous: ServiceReplicaHealthRecord | None,
    result: ServiceProbeResult,
    *,
    service_id: str,
    replica_id: str,
    replica_generation: int,
    endpoint: str,
    now: datetime,
) -> ServiceReplicaHealthRecord:
    """Fold one probe result into durable health counters (discarding stale generations)."""

    if previous is not None and (previous.replica_generation != replica_generation or previous.endpoint != endpoint):
        previous = None
    failures = 0 if previous is None else previous.consecutive_failures
    unknowns = 0 if previous is None else previous.consecutive_unknowns
    last_success = None if previous is None else previous.last_success_at
    last_failure = None if previous is None else previous.last_failure_at
    load = None if previous is None else previous.observed_load
    load_at = None if previous is None else previous.load_observed_at
    if result.outcome is ServiceProbeOutcome.SUCCESS:
        failures, unknowns, last_success = 0, 0, now
        if result.load is not None:
            load, load_at = result.load, now
    elif result.outcome is ServiceProbeOutcome.FAILURE:
        failures, unknowns, last_failure = failures + 1, 0, now
    else:
        unknowns += 1
    return ServiceReplicaHealthRecord(
        service_id=service_id,
        replica_id=replica_id,
        replica_generation=replica_generation,
        endpoint=endpoint,
        last_outcome=result.outcome,
        last_detail=result.detail[:512],
        consecutive_failures=failures,
        consecutive_unknowns=unknowns,
        last_success_at=last_success,
        last_failure_at=last_failure,
        observed_at=now,
        observed_load=load,
        load_observed_at=load_at,
    )


def replica_health_state(
    replica: WorkloadRecord,
    health: ServiceReplicaHealthRecord | None,
    policy: ServicePolicy,
) -> ServiceReplicaHealthState:
    """Derive HEALTHY, UNHEALTHY, or UNKNOWN for one replica under ``policy``."""

    if (
        not policy.health_path
        or health is None
        or health.replica_generation != replica.generation
        or health.endpoint != replica.service_endpoint
    ):
        return ServiceReplicaHealthState.UNKNOWN
    if health.consecutive_failures >= policy.health_failure_threshold:
        return ServiceReplicaHealthState.UNHEALTHY
    if health.last_outcome is ServiceProbeOutcome.SUCCESS:
        return ServiceReplicaHealthState.HEALTHY
    return ServiceReplicaHealthState.UNKNOWN


@dataclass(frozen=True, slots=True)
class ReplicaObservation:
    """One replica paired with its lease, cell, and durable health records."""

    replica: WorkloadRecord
    lease: LeaseRecord | None = None
    cell: CellRecord | None = None
    health: ServiceReplicaHealthRecord | None = None


@dataclass(frozen=True, slots=True)
class ReplicaVerdict:
    """Replacement decision and reason for one replica."""

    replica_id: str
    generation: int
    replace: bool
    reason: str
    health: ServiceReplicaHealthState = ServiceReplicaHealthState.UNKNOWN


def plan_replica_lifecycle(
    policy: ServicePolicy,
    observations: tp.Sequence[ReplicaObservation],
) -> tuple[ReplicaVerdict, ...]:
    """Return a replacement verdict for every observed replica."""

    return tuple(_replica_verdict(policy, obs) for obs in observations)


def _replica_verdict(policy: ServicePolicy, observation: ReplicaObservation) -> ReplicaVerdict:
    replica = observation.replica
    health = replica_health_state(replica, observation.health, policy)

    def verdict(replace: bool, reason: str) -> ReplicaVerdict:
        return ReplicaVerdict(replica.id, replica.generation, replace, reason, health)

    if replica.state in TERMINAL_WORKLOAD_STATES:
        return verdict(False, f"already {replica.state.value}")
    if replica.state is WorkloadState.CANCELLING:
        return verdict(False, "already retiring")
    if child_revision(replica) != policy.revision:
        return verdict(False, "belongs to a superseded revision; the roll owns it")
    if replica.state not in _PLACED_WORKLOAD_STATES:
        return verdict(False, f"waiting to be placed ({replica.state.value})")
    if replica.lease_id is None:
        return verdict(True, f"is {replica.state.value} while holding no lease")
    lease = observation.lease
    if lease is None:
        return verdict(True, f"lease {replica.lease_id!r} no longer exists")
    if lease.workload_id != replica.id:
        return verdict(True, f"lease {lease.id!r} belongs to workload {lease.workload_id!r}")
    if lease.state in _DEAD_LEASE_STATES:
        return verdict(True, f"lease {lease.id!r} is {lease.state.value}")
    cell = observation.cell
    if cell is None:
        return verdict(True, f"execution cell {lease.cell_id!r} no longer exists")
    if cell.generation != lease.cell_generation:
        return verdict(
            True,
            f"execution cell {cell.id!r} moved to generation {cell.generation} "
            f"from the {lease.cell_generation} its lease was fenced at",
        )
    if cell.state is CellState.DELETED:
        return verdict(True, f"execution cell {cell.id!r} is deleted")
    if health is ServiceReplicaHealthState.UNHEALTHY:
        assert observation.health is not None
        return verdict(
            True,
            f"failed {observation.health.consecutive_failures} definite health probes in a row "
            f"against a threshold of {policy.health_failure_threshold}",
        )
    return verdict(False, f"holds lease {lease.id!r} on cell {cell.id!r}; health is {health.value}")


@dataclass(frozen=True, slots=True)
class ServiceScaleDecision:
    """Bounded autoscaling decision for one service."""

    from_replicas: int
    to_replicas: int
    reason: str
    observed: ServiceObservation
    kind: ServiceDecisionKind | None = None

    @property
    def changes(self) -> bool:
        return self.kind is not None


def service_observation(
    policy: ServicePolicy,
    observations: tp.Sequence[ReplicaObservation],
) -> ServiceObservation:
    """Summarize live current-revision replicas, health counts, and load."""

    live = [
        obs
        for obs in observations
        if obs.replica.state not in TERMINAL_WORKLOAD_STATES and child_revision(obs.replica) == policy.revision
    ]
    healthy = unhealthy = unknown = 0
    loads: list[float] = []
    oldest: datetime | None = None
    for obs in live:
        state = replica_health_state(obs.replica, obs.health, policy)
        if state is ServiceReplicaHealthState.HEALTHY:
            healthy += 1
        elif state is ServiceReplicaHealthState.UNHEALTHY:
            unhealthy += 1
        else:
            unknown += 1
        health = obs.health
        if (
            health is not None
            and health.observed_load is not None
            and health.load_observed_at is not None
            and health.replica_generation == obs.replica.generation
            and health.endpoint == obs.replica.service_endpoint
        ):
            loads.append(health.observed_load)
            oldest = health.load_observed_at if oldest is None else min(oldest, health.load_observed_at)
    return ServiceObservation(
        live_replicas=len(live),
        healthy_replicas=healthy,
        unhealthy_replicas=unhealthy,
        unknown_replicas=unknown,
        loaded_replicas=len(loads),
        average_load=min(1.0, sum(loads) / len(loads)) if loads else None,
        oldest_load_observed_at=oldest,
    )


def plan_autoscale(
    policy: ServicePolicy,
    observed: ServiceObservation,
    *,
    now: datetime,
    last_decision: ServiceDecisionRecord | None,
) -> ServiceScaleDecision:
    """Compute a bounded, cooldown- and staleness-checked autoscaling decision."""

    declared = policy.replicas

    def hold(reason: str) -> ServiceScaleDecision:
        return ServiceScaleDecision(declared, declared, reason, observed)

    def move(target: int, reason: str) -> ServiceScaleDecision:
        if target == declared:
            return hold(reason)
        kind = ServiceDecisionKind.SCALE_OUT if target > declared else ServiceDecisionKind.SCALE_IN
        return ServiceScaleDecision(declared, target, reason, observed, kind)

    if not policy.autoscale:
        return hold("autoscaling is off for this service")
    minimum, maximum = policy.min_replicas, policy.max_replicas
    if minimum is None or maximum is None:
        return hold("autoscaling is enabled without explicit replica bounds")
    if last_decision is not None:
        elapsed = (now - last_decision.decided_at).total_seconds()
        if elapsed < policy.scale_cooldown_s:
            return hold(
                f"cooling down for another {policy.scale_cooldown_s - elapsed:.0f}s after the "
                f"{last_decision.kind.value} at sequence {last_decision.sequence}"
            )
    if declared < minimum:
        return move(
            min(declared + policy.scale_step, minimum),
            f"declared {declared} replicas is below the minimum of {minimum}",
        )
    if declared > maximum:
        return move(
            max(declared - policy.scale_step, maximum),
            f"declared {declared} replicas is above the maximum of {maximum}",
        )
    if observed.live_replicas == 0:
        return hold("no live replicas are reporting, so there is no load to scale on")
    if observed.loaded_replicas != observed.live_replicas:
        return hold(
            f"only {observed.loaded_replicas} of {observed.live_replicas} live replicas reported a load; "
            "an incomplete view is not a basis for resizing"
        )
    assert observed.oldest_load_observed_at is not None and observed.average_load is not None
    age = (now - observed.oldest_load_observed_at).total_seconds()
    if age < 0:
        return hold(f"a load observation is dated {abs(age):.0f}s in the future; the clocks disagree")
    if age > policy.load_max_age_s:
        return hold(
            f"the oldest counted load observation is {age:.0f}s old, past the {policy.load_max_age_s:.0f}s window"
        )
    avg = observed.average_load
    if avg >= policy.scale_out_load:
        return move(
            min(declared + policy.scale_step, maximum),
            f"mean load {avg:.2f} over {observed.loaded_replicas} replicas is at or above "
            f"the scale-out threshold {policy.scale_out_load:.2f}",
        )
    if avg <= policy.scale_in_load:
        return move(
            max(declared - policy.scale_step, minimum),
            f"mean load {avg:.2f} over {observed.loaded_replicas} replicas is at or below "
            f"the scale-in threshold {policy.scale_in_load:.2f}",
        )
    return hold(f"mean load {avg:.2f} is inside the [{policy.scale_in_load:.2f}, {policy.scale_out_load:.2f}] band")


__all__ = (
    "CHILD_REVISION",
    "ReplicaObservation",
    "ReplicaVerdict",
    "ServiceHealthProbe",
    "ServicePlan",
    "ServicePolicy",
    "ServiceProbeResult",
    "ServiceScaleDecision",
    "apply_probe",
    "child_revision",
    "plan_autoscale",
    "plan_replica_lifecycle",
    "plan_service",
    "probe_from_response",
    "probe_unreachable",
    "replica_health_state",
    "reported_load",
    "scaled_service_metadata",
    "service_metadata",
    "service_observation",
    "service_policy",
)
