# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure team-governance decisions: fleet rules, approval holds and borrow/reclaim."""

from __future__ import annotations

import typing as tp
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime
from enum import Enum
from fractions import Fraction

from eyvan.records import (
    POOL_ALTERNATES_LABEL,
    POOL_LABEL,
    TRAINING_EVALUATION_OPERATION,
    PriorityBand,
    Role,
    RoleGrantRecord,
    TeamTier,
    UserRecord,
    WorkloadDefinition,
    WorkloadRecord,
    WorkloadState,
)

HELD_WORKLOAD_KEY: tp.Final = "held_workload_id"
ADMIT: tp.Final = "admit"
HOLD: tp.Final = "hold"
REFUSE: tp.Final = "refuse"
HOLDABLE_OPERATIONS = frozenset(
    {"workload.submit", "workload.submit_pool", "workload.submit_pool_callable", TRAINING_EVALUATION_OPERATION}
)
CALLABLE_NEEDS_CAP = "ask a fleet admin to set a positive quota for each resource your callable reserves"
_BAND_RANK: Mapping[str, int] = {band.value: index for index, band in enumerate(PriorityBand)}
_FINISHED_STATES = frozenset({WorkloadState.SUCCEEDED, WorkloadState.FAILED, WorkloadState.CANCELLED})


@dataclass(frozen=True, slots=True)
class QuotaUnits:
    """Reserved compute dimensions. CPU sums use exact wire-decimal quantities."""

    cpu: Fraction = Fraction(0)
    gpu: int = 0
    tpu: int = 0

    def __add__(self, other: QuotaUnits) -> QuotaUnits:
        return QuotaUnits(self.cpu + other.cpu, self.gpu + other.gpu, self.tpu + other.tpu)


def requested_units(spec: WorkloadDefinition) -> QuotaUnits:
    """Scale the actual reservation, not a kind inferred from an accelerator name."""
    count = (
        spec.gang.replicas
        * spec.cell_group_count
        * (spec.worker_count if spec.worker_resource_scope == "per_worker" else 1)
    )
    r = spec.gang.per_replica
    return QuotaUnits(Fraction(str(r.cpu)) * count, r.gpu * count, r.tpu * count)


def requested_tpu_units(spec: WorkloadDefinition) -> int:
    return requested_units(spec).tpu


def reclaim_checkpoint_ready(spec: WorkloadDefinition) -> bool:
    """Whether the reclaim command can request a checkpoint, not proof it will save one."""
    return bool(spec.checkpointable and spec.checkpoint_hook and spec.cell_group_count == 1)


def reclaim_grace(spec: WorkloadDefinition, default_seconds: int) -> int:
    return spec.checkpoint_grace_seconds or (default_seconds if default_seconds >= 0 else 600)


def has_approval_gate(workload: WorkloadRecord) -> bool:
    """Only a top-level non-coordinator uses the schedulable gate for approval."""
    return (
        not workload.schedulable
        and workload.parent_workload_id is None
        and not workload.depends_on
        and workload.coordination_kind is None
    )


def targeted_pool_ids(spec: WorkloadDefinition) -> tuple[str, ...]:
    """Return the pool ids a spec is pinned to (primary first), or ``()`` for a generic spec."""
    primary = spec.required_labels.get(POOL_LABEL) or ""
    alternates = spec.required_labels.get(POOL_ALTERNATES_LABEL) or ""
    return tuple(dict.fromkeys(v for v in (primary, *(x.strip() for x in alternates.split(","))) if v))


class RuleUnchanged(Enum):
    """Marker for a rule a partial update leaves exactly as it is stored."""

    UNCHANGED = "unchanged"


RULE_UNCHANGED: tp.Final = RuleUnchanged.UNCHANGED


def enabled_fleet_admins(users: Iterable[UserRecord], grants: Iterable[RoleGrantRecord], moment: datetime) -> set[str]:
    """Return the enabled accounts holding an active ``fleet_admin`` grant."""
    enabled = {u.subject for u in users if not u.disabled}
    return {
        g.subject for g in grants if g.subject in enabled and g.grant.role is Role.FLEET_ADMIN and g.active_at(moment)
    }


def team_tier(trusted: bool, grants: Iterable[RoleGrantRecord], moment: datetime) -> TeamTier:
    """Derive an account's tier: an active ``fleet_admin`` grant, else its ``trusted`` flag, else ``user``."""
    if any(g.grant.role is Role.FLEET_ADMIN and g.active_at(moment) for g in grants):
        return TeamTier.ADMIN
    return TeamTier.TRUSTED if trusted else TeamTier.USER


def units_in_use(workloads: Iterable[WorkloadRecord], subject: str, *, exclude_id: str | None = None) -> QuotaUnits:
    """Return the units ``subject`` has in use or queued, across every org and project."""
    return sum(
        (
            requested_units(w.spec)
            for w in workloads
            if w.created_by == subject
            and w.state not in _FINISHED_STATES
            and w.coordination_kind is None
            and w.id != exclude_id
        ),
        start=QuotaUnits(),
    )


def tpu_units_in_use(workloads: Iterable[WorkloadRecord], subject: str, *, exclude_id: str | None = None) -> int:
    return units_in_use(workloads, subject, exclude_id=exclude_id).tpu


def tpu_cap_refusal(max_tpu_units: int | None, in_use: int, requested: int) -> str | None:
    """Return why a request breaks a hard TPU cap, or ``None`` when it fits."""
    return UserRules(max_tpu_units=max_tpu_units).cap_refusal(QuotaUnits(tpu=in_use), QuotaUnits(tpu=requested))


@dataclass(frozen=True, slots=True)
class UserRules:
    """The governance rules one account carries; ``None`` means no rule."""

    allowed_fleets: tuple[str, ...] | None = None
    approval_tpu_threshold: int | None = None
    guaranteed_tpu_units: int | None = None
    max_tpu_units: int | None = None
    max_gpu_units: int | None = None
    max_cpu_units: float | None = None
    can_borrow: bool | None = None

    @property
    def caps(self) -> Mapping[str, int | Fraction | None]:
        return {
            "cpu": Fraction(str(self.max_cpu_units)) if self.max_cpu_units is not None else None,
            "gpu": self.max_gpu_units,
            "tpu": self.max_tpu_units,
        }

    @property
    def empty(self) -> bool:
        return (
            self.allowed_fleets is None
            and self.approval_tpu_threshold is None
            and self.guaranteed_tpu_units is None
            and self.can_borrow is None
            and all(cap is None for cap in self.caps.values())
        )

    def approval_reason(self, tpu_units: int) -> str | None:
        if (threshold := self.approval_tpu_threshold) is None or tpu_units <= threshold:
            return None
        return f"asks for {tpu_units} TPU units, above your approval threshold of {threshold}"

    def fleet_refusal(self, fleets: Iterable[str], *, pinned: bool) -> str | None:
        if self.allowed_fleets is None:
            return None
        allowed = set(self.allowed_fleets)
        permitted = ", ".join(sorted(allowed)) or "(none)"
        if not pinned:
            return f"your account may only submit to fleet(s) {permitted}; name one"
        targets = set(fleets)
        if (outside := sorted(targets - allowed)) or not targets:
            return f"your account may not submit to fleet {', '.join(outside or ['(unknown)'])}; allowed: {permitted}"
        return None

    def callable_refusal(self, requested: QuotaUnits | None) -> str | None:
        """An upload (no spec yet) needs some allowance; execution needs all it reserves."""
        caps = self.caps
        if requested is None:
            return None if any(cap is not None and cap > 0 for cap in caps.values()) else CALLABLE_NEEDS_CAP
        needed = [name for name in caps if getattr(requested, name) > 0]
        if not needed:
            return "callable has no resolved CPU, GPU or TPU reservation"
        for name in needed:
            if (cap := caps[name]) is None or cap <= 0:
                return f"{name.upper()} quota required: {CALLABLE_NEEDS_CAP}"
        return None

    def cap_refusal(self, in_use: QuotaUnits, requested: QuotaUnits) -> str | None:
        for name, cap in self.caps.items():
            used = getattr(in_use, name)
            extra = getattr(requested, name)
            if cap is not None and extra > 0 and used + extra > cap:
                unit = name.upper()
                return f"{unit} quota: you have {used} of {cap} {unit} units in use or queued; this job asks for {extra}"
        return None


def user_rules(user: UserRecord) -> UserRules:
    """Use exactly the persistent baseline, never a temporary grant, for borrowing decisions."""
    return UserRules(**{field.name: getattr(user, field.name) for field in fields(UserRules)})


def effective_can_borrow(rules: UserRules, tier: TeamTier) -> bool:
    """Return whether an account may borrow idle TPU capacity above its guarantee."""
    if rules.can_borrow is not None:
        return rules.can_borrow
    if tier in {TeamTier.ADMIN, TeamTier.TRUSTED}:
        return True
    if rules.guaranteed_tpu_units is not None and rules.guaranteed_tpu_units >= 0:
        return rules.max_tpu_units is not None and rules.max_tpu_units > rules.guaranteed_tpu_units
    return True


def borrow_cap_refusal(rules: UserRules, tier: TeamTier, in_use: QuotaUnits, requested: QuotaUnits) -> str | None:
    """Return why a TPU request exceeds non-borrowing guaranteed capacity, or ``None``."""
    if requested.tpu <= 0 or effective_can_borrow(rules, tier):
        return None
    guarantee = rules.guaranteed_tpu_units or 0
    if in_use.tpu + requested.tpu > guarantee:
        return (
            f"TPU borrowing disabled: you have {in_use.tpu} of {guarantee} guaranteed TPU units "
            f"in use or queued; this job asks for {requested.tpu}"
        )
    return None


@dataclass(frozen=True, slots=True)
class AdmissionVerdict:
    """What admission does with one submission under one person's rules."""

    action: tp.Literal["admit", "hold", "refuse"]
    reason: str = ""
    tpu_units: int = 0
    refusal: tp.Literal["fleet", "approval", ""] = ""


def admission_verdict(
    rules: UserRules,
    *,
    tpu_units: int,
    fleets: Iterable[str],
    pinned: bool,
    operation: str,
    top_level: bool,
    exempt_from_approval: bool = False,
) -> AdmissionVerdict:
    """Decide admit / hold / refuse for one submission."""
    if (fleet_refusal := rules.fleet_refusal(fleets, pinned=pinned)) is not None:
        return AdmissionVerdict(REFUSE, fleet_refusal, tpu_units, "fleet")
    reason = rules.approval_reason(tpu_units)
    if exempt_from_approval or reason is None:
        return AdmissionVerdict(ADMIT, "", tpu_units)
    if top_level and operation in HOLDABLE_OPERATIONS:
        return AdmissionVerdict(HOLD, f"{reason}; waiting for a fleet admin's approval", tpu_units)
    return AdmissionVerdict(
        REFUSE,
        f"this submission {reason}; submit it as a single job to request approval, "
        "or ask a fleet admin to raise your threshold",
        tpu_units,
        "approval",
    )


@dataclass(frozen=True, slots=True)
class RunningJob:
    """One running workload as the reclaim rule sees it."""

    workload_id: str
    subject: str
    tpu_units: int
    priority_band: str
    started_order: int
    reclaimable: bool = True
    pool_ids: tuple[str, ...] | None = None
    accelerator_type: str | None = None


@dataclass(frozen=True, slots=True)
class ReclaimPlan:
    """Which running jobs a reclaim takes, and why it may or may not."""

    allowed: bool
    reason: str
    victims: tuple[str, ...] = ()
    freed_tpu_units: int = 0
    requester_usage: int = 0
    requester_guarantee: int | None = None
    borrowed_by: Mapping[str, int] | None = None
    preview_id: str | None = None
    checkpoint_ready: bool = False
    can_requeue: bool = False
    grace_seconds: tuple[int, ...] = ()
    receipt_id: str | None = None
    deadline_at: str | None = None
    replayed: bool = False


def usage_by_subject(jobs: Iterable[RunningJob]) -> dict[str, int]:
    usage: dict[str, int] = {}
    for job in jobs:
        usage[job.subject] = usage.get(job.subject, 0) + job.tpu_units
    return usage


def plan_reclaim(
    requester: str,
    needed_tpu_units: int,
    jobs: Sequence[RunningJob],
    guarantees: Mapping[str, int],
    *,
    compatible_pool_ids: Iterable[str] | None = None,
    required_accelerator_type: str | None = None,
) -> ReclaimPlan:
    """Return the deterministic reclaim plan for ``requester`` asking for ``needed_tpu_units``."""
    if needed_tpu_units <= 0:
        return ReclaimPlan(False, "ask for a positive number of TPU units")
    usage = usage_by_subject(jobs)
    own_usage = usage.get(requester, 0)
    guarantee = guarantees.get(requester)
    if guarantee is None or guarantee <= 0:
        return ReclaimPlan(
            False,
            "you have no guaranteed TPU units, so there is nothing to reclaim for you",
            (),
            0,
            own_usage,
            guarantee,
        )
    if own_usage + needed_tpu_units > guarantee:
        return ReclaimPlan(
            False,
            f"you use {own_usage} of your {guarantee} guaranteed TPU units; {needed_tpu_units} more would exceed it",
            (),
            0,
            own_usage,
            guarantee,
        )
    compat_pools = (
        frozenset(p.strip() for p in compatible_pool_ids if p and p.strip()) if compatible_pool_ids is not None else None
    )
    req_accel = (
        required_accelerator_type.strip().lower()
        if isinstance(required_accelerator_type, str) and required_accelerator_type.strip()
        else None
    )
    borrowed = {
        s: used - guarantees.get(s, 0) for s, used in usage.items() if s != requester and used > guarantees.get(s, 0)
    }
    by_subject: dict[str, list[RunningJob]] = {}
    for job in jobs:
        if not (job.subject in borrowed and job.tpu_units > 0 and job.reclaimable):
            continue
        if compat_pools is not None and not any(pid in compat_pools for pid in (job.pool_ids or ())):
            continue
        if compat_pools is None and req_accel is not None and (job.accelerator_type or "").strip().lower() != req_accel:
            continue
        by_subject.setdefault(job.subject, []).append(job)

    remaining = dict(borrowed)
    victims = []
    freed = 0
    for subject in sorted(borrowed, key=lambda s: (-borrowed[s], s)):
        for job in sorted(
            by_subject.get(subject, ()),
            key=lambda j: (_BAND_RANK.get(j.priority_band, 0), -j.started_order, j.workload_id),
        ):
            if freed >= needed_tpu_units:
                break
            if job.tpu_units <= remaining[subject]:
                victims.append(job.workload_id)
                remaining[subject] -= job.tpu_units
                freed += job.tpu_units
        if freed >= needed_tpu_units:
            break
    if freed < needed_tpu_units:
        scope_note = " on compatible pools" if compat_pools is not None or req_accel is not None else ""
        return ReclaimPlan(
            False,
            f"only {freed} borrowed TPU units{scope_note} can be reclaimed without pushing anyone below "
            f"their guarantee; {needed_tpu_units} were asked for",
            (),
            0,
            own_usage,
            guarantee,
            borrowed,
        )
    return ReclaimPlan(True, "", tuple(victims), freed, own_usage, guarantee, borrowed)


__all__ = (
    "ADMIT",
    "CALLABLE_NEEDS_CAP",
    "HELD_WORKLOAD_KEY",
    "HOLD",
    "HOLDABLE_OPERATIONS",
    "REFUSE",
    "RULE_UNCHANGED",
    "AdmissionVerdict",
    "QuotaUnits",
    "ReclaimPlan",
    "RuleUnchanged",
    "RunningJob",
    "UserRules",
    "admission_verdict",
    "borrow_cap_refusal",
    "effective_can_borrow",
    "enabled_fleet_admins",
    "has_approval_gate",
    "plan_reclaim",
    "reclaim_checkpoint_ready",
    "reclaim_grace",
    "requested_tpu_units",
    "requested_units",
    "targeted_pool_ids",
    "team_tier",
    "tpu_cap_refusal",
    "tpu_units_in_use",
    "units_in_use",
    "usage_by_subject",
)
