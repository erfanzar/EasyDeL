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

from eyvan import records as rec
from eyvan.server.service.errors import InputError
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES

_PREFIX = "eyvan.service/"
_REPLICAS = f"{_PREFIX}replicas"
CHILD_REVISION = f"{_PREFIX}child_revision"
_MAX_BACKOFF_S = 300.0
_PLACED_STATES = frozenset(
    {rec.WorkloadState.LEASED, rec.WorkloadState.DISPATCHING, rec.WorkloadState.RUNNING, rec.WorkloadState.CHECKPOINTING}
)
_DEAD_LEASE_STATES = frozenset({rec.LeaseState.RELEASED, rec.LeaseState.EXPIRED})


def _flag(value: str) -> bool:
    if not value or value in {"off", "false", "0", "no"}:
        return False
    if value in {"on", "true", "1", "yes"}:
        return True
    raise InputError(f"service autoscale flag {value!r} is neither on nor off")


def _opt_int(value: str | None) -> int | None:
    return None if value is None else int(value)


_ALWAYS_META = ("replicas", "revision", "max_unavailable", "max_surge", "restart_backoff_s")
_POLICY_SPECS: tuple[tuple[str, tp.Callable[[tp.Any], tp.Any], tp.Any], ...] = (
    ("replicas", int, None),
    ("revision", str, ""),
    ("max_unavailable", int, 1),
    ("max_surge", int, 0),
    ("restart_backoff_s", float, 5.0),
    ("health_path", str, ""),
    ("health_timeout_s", float, 2.0),
    ("health_failure_threshold", int, 3),
    ("autoscale", _flag, ""),
    ("min_replicas", _opt_int, None),
    ("max_replicas", _opt_int, None),
    ("scale_cooldown_s", float, 300.0),
    ("scale_step", int, 1),
    ("scale_out_load", float, 0.8),
    ("scale_in_load", float, 0.3),
    ("load_max_age_s", float, 60.0),
)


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
        lo = self.min_replicas
        hi = self.max_replicas
        for failed, msg in (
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
                self.autoscale and (lo is None or hi is None),
                "an autoscaled service must declare explicit min_replicas and max_replicas",
            ),
            ((lo is not None and lo < 0) or (hi is not None and hi < 0), "service replica bounds cannot be negative"),
            (lo is not None and hi is not None and lo > hi, "a service minimum replica count cannot exceed its maximum"),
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
        ):
            if failed:
                raise InputError(msg)


@dataclass(frozen=True, slots=True)
class ServicePlan:
    submit: int = 0
    cancel: tuple[str, ...] = field(default_factory=tuple)
    wait_seconds: float = 0.0
    detail: str = ""


def service_policy(metadata: tp.Mapping[str, str]) -> ServicePolicy | None:
    if _REPLICAS not in metadata:
        return None
    try:
        return ServicePolicy(
            **{name: parse(metadata.get(f"{_PREFIX}{name}", default)) for name, parse, default in _POLICY_SPECS}
        )
    except (TypeError, ValueError) as exc:
        raise InputError(f"service policy is malformed: {exc}") from exc


def service_metadata(policy: ServicePolicy) -> dict[str, str]:
    default = ServicePolicy(replicas=policy.replicas, revision=policy.revision)
    rendered = {f"{_PREFIX}{name}": str(getattr(policy, name)) for name in _ALWAYS_META}
    for name, _, _ in _POLICY_SPECS[len(_ALWAYS_META) :]:
        val = ("on" if policy.autoscale else "off") if name == "autoscale" else getattr(policy, name)
        fallback = "off" if name == "autoscale" else getattr(default, name)
        if val != fallback and val is not None:
            rendered[f"{_PREFIX}{name}"] = str(val)
    return rendered


def scaled_service_metadata(metadata: tp.Mapping[str, str], *, replicas: int) -> dict[str, str]:
    if replicas < 0:
        raise InputError("a service cannot be scaled to a negative replica count")
    return {**metadata, _REPLICAS: str(replicas)}


def child_revision(child: rec.WorkloadRecord) -> str:
    return child.spec.metadata.get(CHILD_REVISION, "")


def plan_service(policy: ServicePolicy, children: tp.Sequence[rec.WorkloadRecord], *, now: datetime) -> ServicePlan:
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
        serving = sum(c.state is rec.WorkloadState.RUNNING for c in live)
        allowed_down = max(0, serving - (policy.replicas - policy.max_unavailable))
        nonserving = [c.id for c in stale if c.state not in {rec.WorkloadState.RUNNING, rec.WorkloadState.CANCELLING}]
        running_stale = [c.id for c in stale if c.state is rec.WorkloadState.RUNNING]
        if retiring := (nonserving + running_stale)[: len(nonserving) + allowed_down]:
            return ServicePlan(cancel=tuple(retiring), detail=f"rolling to {policy.revision}")
        if len(current) + len(stale) < policy.replicas + policy.max_surge:
            return ServicePlan(submit=1, detail=f"surging to {policy.revision}")
        return ServicePlan(detail=f"waiting for a replica to stop before rolling to {policy.revision}")
    missing = policy.replicas - len(current)
    if missing > 0:
        if (wait := _restart_backoff(policy, children, now=now)) > 0:
            return ServicePlan(wait_seconds=wait, detail="backing off after repeated replica failures")
        return ServicePlan(submit=missing, detail=f"starting {missing} replica(s)")
    if missing < 0:
        return ServicePlan(cancel=tuple(c.id for c in current[missing:]), detail="scaling in")
    return ServicePlan(detail="steady")


def _restart_backoff(policy: ServicePolicy, children: tp.Sequence[rec.WorkloadRecord], *, now: datetime) -> float:
    window = now - timedelta(seconds=_MAX_BACKOFF_S)
    recent = [c for c in children if c.state is rec.WorkloadState.FAILED and c.updated_at >= window]
    if not recent:
        return 0.0
    delay = policy.restart_backoff_s
    if delay > 0:
        steps = len(recent) - 1
        delay = (
            _MAX_BACKOFF_S
            if math.frexp(delay)[1] + steps > math.frexp(_MAX_BACKOFF_S)[1]
            else min(math.ldexp(delay, steps), _MAX_BACKOFF_S)
        )
    return max(0.0, delay - (now - max(c.updated_at for c in recent)).total_seconds())


@dataclass(frozen=True, slots=True)
class ServiceProbeResult:
    outcome: rec.ServiceProbeOutcome
    detail: str = ""
    load: float | None = None


class ServiceHealthProbe(tp.Protocol):
    async def __call__(self, *, endpoint: str, path: str, timeout_s: float) -> ServiceProbeResult: ...


def probe_from_response(status: int, body: str) -> ServiceProbeResult:
    if 200 <= status < 300:
        return ServiceProbeResult(
            rec.ServiceProbeOutcome.SUCCESS, f"health endpoint answered {status}", reported_load(body)
        )
    return ServiceProbeResult(rec.ServiceProbeOutcome.FAILURE, f"health endpoint answered {status}")


def probe_unreachable(detail: str) -> ServiceProbeResult:
    return ServiceProbeResult(rec.ServiceProbeOutcome.UNKNOWN, detail[:512])


def reported_load(body: str) -> float | None:
    try:
        doc = json.loads(body)
    except (TypeError, ValueError):
        return None
    val = doc.get("load") if isinstance(doc, dict) else None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    load = float(val)
    return load if math.isfinite(load) and 0.0 <= load <= 1.0 else None


def apply_probe(
    previous: rec.ServiceReplicaHealthRecord | None,
    result: ServiceProbeResult,
    *,
    service_id: str,
    replica_id: str,
    replica_generation: int,
    endpoint: str,
    now: datetime,
) -> rec.ServiceReplicaHealthRecord:
    if previous is not None and (previous.replica_generation != replica_generation or previous.endpoint != endpoint):
        previous = None
    failures, unknowns = (0, 0) if previous is None else (previous.consecutive_failures, previous.consecutive_unknowns)
    last_ok, last_fail = (None, None) if previous is None else (previous.last_success_at, previous.last_failure_at)
    load, load_at = (None, None) if previous is None else (previous.observed_load, previous.load_observed_at)
    if result.outcome is rec.ServiceProbeOutcome.SUCCESS:
        failures = 0
        unknowns = 0
        last_ok = now
        if result.load is not None:
            load = result.load
            load_at = now
    elif result.outcome is rec.ServiceProbeOutcome.FAILURE:
        failures = failures + 1
        unknowns = 0
        last_fail = now
    else:
        unknowns += 1
    return rec.ServiceReplicaHealthRecord(
        service_id=service_id,
        replica_id=replica_id,
        replica_generation=replica_generation,
        endpoint=endpoint,
        last_outcome=result.outcome,
        last_detail=result.detail[:512],
        consecutive_failures=failures,
        consecutive_unknowns=unknowns,
        last_success_at=last_ok,
        last_failure_at=last_fail,
        observed_at=now,
        observed_load=load,
        load_observed_at=load_at,
    )


def replica_health_state(
    replica: rec.WorkloadRecord, health: rec.ServiceReplicaHealthRecord | None, policy: ServicePolicy
) -> rec.ServiceReplicaHealthState:
    if (
        not policy.health_path
        or health is None
        or health.replica_generation != replica.generation
        or health.endpoint != replica.service_endpoint
    ):
        return rec.ServiceReplicaHealthState.UNKNOWN
    if health.consecutive_failures >= policy.health_failure_threshold:
        return rec.ServiceReplicaHealthState.UNHEALTHY
    return (
        rec.ServiceReplicaHealthState.HEALTHY
        if health.last_outcome is rec.ServiceProbeOutcome.SUCCESS
        else rec.ServiceReplicaHealthState.UNKNOWN
    )


@dataclass(frozen=True, slots=True)
class ReplicaObservation:
    replica: rec.WorkloadRecord
    lease: rec.LeaseRecord | None = None
    cell: rec.CellRecord | None = None
    health: rec.ServiceReplicaHealthRecord | None = None


@dataclass(frozen=True, slots=True)
class ReplicaVerdict:
    replica_id: str
    generation: int
    replace: bool
    reason: str
    health: rec.ServiceReplicaHealthState = rec.ServiceReplicaHealthState.UNKNOWN


def plan_replica_lifecycle(
    policy: ServicePolicy, observations: tp.Sequence[ReplicaObservation]
) -> tuple[ReplicaVerdict, ...]:
    return tuple(_replica_verdict(policy, obs) for obs in observations)


def _replica_verdict(policy: ServicePolicy, obs: ReplicaObservation) -> ReplicaVerdict:
    r = obs.replica
    lease = obs.lease
    cell = obs.cell
    health = replica_health_state(r, obs.health, policy)

    def v(replace: bool, reason: str) -> ReplicaVerdict:
        return ReplicaVerdict(r.id, r.generation, replace, reason, health)

    if r.state in TERMINAL_WORKLOAD_STATES:
        return v(False, f"already {r.state.value}")
    if r.state is rec.WorkloadState.CANCELLING:
        return v(False, "already retiring")
    if child_revision(r) != policy.revision:
        return v(False, "belongs to a superseded revision; the roll owns it")
    if r.state not in _PLACED_STATES:
        return v(False, f"waiting to be placed ({r.state.value})")
    if r.lease_id is None:
        return v(True, f"is {r.state.value} while holding no lease")
    if lease is None:
        return v(True, f"lease {r.lease_id!r} no longer exists")
    if lease.workload_id != r.id:
        return v(True, f"lease {lease.id!r} belongs to workload {lease.workload_id!r}")
    if lease.state in _DEAD_LEASE_STATES:
        return v(True, f"lease {lease.id!r} is {lease.state.value}")
    if cell is None:
        return v(True, f"execution cell {lease.cell_id!r} no longer exists")
    if cell.generation != lease.cell_generation:
        return v(
            True,
            f"execution cell {cell.id!r} moved to generation {cell.generation} "
            f"from the {lease.cell_generation} its lease was fenced at",
        )
    if cell.state is rec.CellState.DELETED:
        return v(True, f"execution cell {cell.id!r} is deleted")
    if health is rec.ServiceReplicaHealthState.UNHEALTHY:
        assert obs.health is not None
        return v(
            True,
            f"failed {obs.health.consecutive_failures} definite health probes in a row "
            f"against a threshold of {policy.health_failure_threshold}",
        )
    return v(False, f"holds lease {lease.id!r} on cell {cell.id!r}; health is {health.value}")


@dataclass(frozen=True, slots=True)
class ServiceScaleDecision:
    from_replicas: int
    to_replicas: int
    reason: str
    observed: rec.ServiceObservation
    kind: rec.ServiceDecisionKind | None = None

    @property
    def changes(self) -> bool:
        return self.kind is not None


def service_observation(policy: ServicePolicy, observations: tp.Sequence[ReplicaObservation]) -> rec.ServiceObservation:
    live = [
        o
        for o in observations
        if o.replica.state not in TERMINAL_WORKLOAD_STATES and child_revision(o.replica) == policy.revision
    ]
    counts = {
        rec.ServiceReplicaHealthState.HEALTHY: 0,
        rec.ServiceReplicaHealthState.UNHEALTHY: 0,
        rec.ServiceReplicaHealthState.UNKNOWN: 0,
    }
    loads: list[float] = []
    oldest: datetime | None = None
    for obs in live:
        counts[replica_health_state(obs.replica, obs.health, policy)] += 1
        h = obs.health
        if (
            h is not None
            and h.observed_load is not None
            and h.load_observed_at is not None
            and h.replica_generation == obs.replica.generation
            and h.endpoint == obs.replica.service_endpoint
        ):
            loads.append(h.observed_load)
            oldest = h.load_observed_at if oldest is None else min(oldest, h.load_observed_at)
    return rec.ServiceObservation(
        live_replicas=len(live),
        healthy_replicas=counts[rec.ServiceReplicaHealthState.HEALTHY],
        unhealthy_replicas=counts[rec.ServiceReplicaHealthState.UNHEALTHY],
        unknown_replicas=counts[rec.ServiceReplicaHealthState.UNKNOWN],
        loaded_replicas=len(loads),
        average_load=min(1.0, sum(loads) / len(loads)) if loads else None,
        oldest_load_observed_at=oldest,
    )


def plan_autoscale(
    policy: ServicePolicy,
    observed: rec.ServiceObservation,
    *,
    now: datetime,
    last_decision: rec.ServiceDecisionRecord | None,
) -> ServiceScaleDecision:
    declared = policy.replicas

    def hold(reason: str) -> ServiceScaleDecision:
        return ServiceScaleDecision(declared, declared, reason, observed)

    def move(target: int, reason: str) -> ServiceScaleDecision:
        if target == declared:
            return hold(reason)
        kind = rec.ServiceDecisionKind.SCALE_OUT if target > declared else rec.ServiceDecisionKind.SCALE_IN
        return ServiceScaleDecision(declared, target, reason, observed, kind)

    if not policy.autoscale:
        return hold("autoscaling is off for this service")
    lo = policy.min_replicas
    hi = policy.max_replicas
    if lo is None or hi is None:
        return hold("autoscaling is enabled without explicit replica bounds")
    if (
        last_decision is not None
        and (elapsed := (now - last_decision.decided_at).total_seconds()) < policy.scale_cooldown_s
    ):
        return hold(
            f"cooling down for another {policy.scale_cooldown_s - elapsed:.0f}s after the "
            f"{last_decision.kind.value} at sequence {last_decision.sequence}"
        )
    if declared < lo:
        return move(min(declared + policy.scale_step, lo), f"declared {declared} replicas is below the minimum of {lo}")
    if declared > hi:
        return move(max(declared - policy.scale_step, hi), f"declared {declared} replicas is above the maximum of {hi}")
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
            min(declared + policy.scale_step, hi),
            f"mean load {avg:.2f} over {observed.loaded_replicas} replicas is at or above "
            f"the scale-out threshold {policy.scale_out_load:.2f}",
        )
    if avg <= policy.scale_in_load:
        return move(
            max(declared - policy.scale_step, lo),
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
