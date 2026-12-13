# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Isolated adapter from persisted API records to the pure core scheduler."""

from __future__ import annotations

import typing as tp
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal, localcontext
from uuid import uuid4

from eyvan.domain import (
    Budget,
    CapacityCell,
    CapacityClass,
    CapacityLease,
    CheckpointMode,
    CheckpointPolicy,
    IdentityScope,
    PlacementMode,
    Quota,
    ResourceGang,
    ResourceVector,
    Scheduler,
    SchedulingResult,
    WorkerResourceScope,
    WorkloadIdentity,
    WorkloadSpec,
)
from eyvan.domain import PriorityBand as CorePriorityBand
from eyvan.domain._fast_scheduler import FastScheduler
from eyvan.domain.availability import p95_latency
from eyvan.records import (
    POOL_ALTERNATE_TEMPLATES_LABEL,
    POOL_ALTERNATES_LABEL,
    POOL_LABEL,
    POOL_TEMPLATE_LABEL,
    WORKER_COUNT_LABEL,
    BudgetRecord,
    CellRecord,
    CellState,
    LeaseRecord,
    PolicyRecord,
    PriorityBand,
    QuotaRecord,
    WorkloadRecord,
    WorkloadState,
    resource_quantities,
    utcnow,
)
from eyvan.records import CapacityClass as ApiCapacityClass
from eyvan.records import ResourceVector as ApiResourceVector
from eyvan.server.service.federation import (
    _MONEY_PRECISION,
    _QUOTA_PRECISION,
    BudgetGrantRecord,
    QuotaGrantRecord,
    _issuable_amount_exact,
    _outstanding_quota_exact,
    _quota_headroom_exact,
)
from eyvan.server.service.state import ACTIVE_LEASE_STATES


class SchedulingService(tp.Protocol):
    """Pure global scheduling boundary injected into reconciliation services."""

    def schedule(
        self,
        workloads: tp.Iterable[WorkloadRecord],
        cells: tp.Iterable[CellRecord],
        *,
        leases: tp.Iterable[LeaseRecord] = (),
        budgets: tp.Iterable[BudgetRecord] = (),
        quotas: tp.Iterable[QuotaRecord] = (),
        policies: tp.Iterable[PolicyRecord] = (),
        grants: tp.Iterable[BudgetGrantRecord] = (),
        quota_grants: tp.Iterable[QuotaGrantRecord] = (),
        plane_id: str = "",
        now: datetime | None = None,
    ) -> SchedulingResult: ...


_CAPACITY_CLASS_MAP: tp.Final[dict[ApiCapacityClass, CapacityClass]] = {
    entry: CapacityClass.parse(entry.value) for entry in ApiCapacityClass
}
_PRIORITY_MAP: tp.Final[dict[PriorityBand, CorePriorityBand]] = {
    entry: CorePriorityBand[entry.name] for entry in PriorityBand
}
_EMPTY_RESOURCE_VECTOR: tp.Final[ResourceVector] = ResourceVector()
_PERIOD_SECONDS: tp.Final[dict[str, float]] = {
    "hourly": 3_600.0,
    "daily": 86_400.0,
    "weekly": 604_800.0,
    "monthly": 2_592_000.0,
    "quarterly": 7_776_000.0,
    "yearly": 31_536_000.0,
}


def _resources(
    value: ApiResourceVector,
    cache: dict[tuple[tp.Any, ...], ResourceVector] | None = None,
) -> ResourceVector:
    custom = value.custom
    if cache is not None:
        key = (value.cpu, value.memory_gib, value.gpu, value.tpu, tuple(sorted(custom.items())) if custom else ())
        cached = cache.get(key)
        if cached is not None:
            return cached
    items: dict[str, tp.Any] = {}
    for name, qty in (("cpu", value.cpu), ("memory_gib", value.memory_gib), ("gpu", value.gpu), ("tpu", value.tpu)):
        if qty:
            items[name] = qty
    if custom:
        for name, qty in custom.items():
            if qty:
                items[name] = qty
    vec = ResourceVector(items) if items else _EMPTY_RESOURCE_VECTOR
    if cache is not None:
        cache[key] = vec
    return vec


def _priority(value: PriorityBand) -> CorePriorityBand:
    return _PRIORITY_MAP[value]


def _checkpoint(record: WorkloadRecord, landed_capacity_class: ApiCapacityClass | None = None) -> CheckpointPolicy:
    spec = record.spec
    return CheckpointPolicy(
        mode=CheckpointMode.ON_PREEMPTION if spec.checkpointable and spec.checkpoint_hook else CheckpointMode.NONE,
        grace_period_seconds=spec.checkpoint_grace_seconds,
        allow_forced_termination=(landed_capacity_class or spec.capacity_class) is ApiCapacityClass.SPOT,
    )


def _pool_choices(
    required_labels: dict[str, str],
) -> tuple[list[tuple[str, tuple[str, ...]]], tuple[tuple[tuple[str, str], ...], ...]]:
    """Convert cross-zone pool/alternate pins into allowed values and correlated combinations."""

    alternates = [v.strip() for v in required_labels.pop(POOL_ALTERNATES_LABEL, "").split(",") if v.strip()]
    templates = [v.strip() for v in required_labels.pop(POOL_ALTERNATE_TEMPLATES_LABEL, "").split(",") if v.strip()]
    primary = required_labels.get(POOL_LABEL)
    if not alternates or primary is None:
        return [], ()
    pools = tuple(dict.fromkeys((primary, *alternates)))
    required_labels.pop(POOL_LABEL)
    choices: list[tuple[str, tuple[str, ...]]] = [(POOL_LABEL, pools)]
    primary_template = required_labels.get(POOL_TEMPLATE_LABEL)
    if primary_template is not None and len(templates) == len(alternates):
        required_labels.pop(POOL_TEMPLATE_LABEL)
        combinations = tuple(
            ((POOL_LABEL, pool), (POOL_TEMPLATE_LABEL, tmpl))
            for pool, tmpl in zip((primary, *alternates), (primary_template, *templates), strict=True)
        )
        return choices, combinations
    return choices, ()


def to_core_workload(record: WorkloadRecord, policy: PolicyRecord | None = None) -> WorkloadSpec:
    """Convert one persisted workload without sharing mutable API types."""

    spec = record.spec
    required_labels = dict(spec.required_labels)
    for key, val in (("provider", spec.provider), ("region", spec.region), ("accelerator_type", spec.accelerator_type)):
        if val:
            required_labels[key] = val
    pool_choices, pool_combinations = _pool_choices(required_labels)
    if pool_choices:
        required_labels.pop("region", None)
    if spec.placement is PlacementMode.ELASTIC:
        required_labels.pop(WORKER_COUNT_LABEL, None)
    else:
        required_labels[WORKER_COUNT_LABEL] = str(spec.worker_count)

    portfolio = tuple(_CAPACITY_CLASS_MAP[entry] for entry in spec.capacity_class_portfolio)
    allowed_label_values: list[tuple[str, tuple[str, ...]]] = [
        (label, choices)
        for label, choices in (
            ("region", spec.allowed_regions),
            ("zone", spec.allowed_zones),
            ("accelerator_type", spec.allowed_accelerator_types),
        )
        if choices
    ]
    allowed_label_values.extend(pool_choices)
    denied_label_values: list[tuple[str, tuple[str, ...]]] = []
    if policy is not None:
        if not spec.provider and policy.allowed_providers:
            allowed_label_values.append(("provider", policy.allowed_providers))
        if not spec.allowed_regions and policy.allowed_regions:
            allowed_label_values.append(("region", policy.allowed_regions))
        if policy.denied_accelerator_types:
            denied_label_values.append(("accelerator_type", policy.denied_accelerator_types))
        if policy.allowed_regions:
            forbidden = tuple(r for r in spec.allowed_regions if r not in policy.allowed_regions)
            if forbidden:
                denied_label_values.append(("region", forbidden))

    return WorkloadSpec(
        workload_id=record.id,
        identity=WorkloadIdentity(record.org_id, record.project_id, record.created_by),
        gangs=(
            ResourceGang(
                gang_id=f"{record.id}-0",
                replicas=spec.gang.replicas,
                resources_per_replica=_resources(spec.gang.per_replica),
                required_topology=tuple(spec.gang.required_topology.items()),
            ),
        ),
        priority=_priority(spec.priority_band),
        attempt=record.attempt,
        generation=record.generation,
        queue_position=1000 - spec.intra_band_priority,
        runtime=spec.required_executor,
        required_labels=tuple(required_labels.items()),
        preferred_labels=tuple(spec.preferred_labels.items()),
        allowed_label_values=tuple(allowed_label_values),
        allowed_label_combinations=pool_combinations,
        denied_label_values=tuple(denied_label_values),
        preferred_cells=spec.preferred_cells,
        allowed_capacity_classes=frozenset(portfolio),
        capacity_class_preference=portfolio,
        checkpoint_policy=_checkpoint(record),
        estimated_duration_seconds=spec.estimated_duration_seconds,
        revocable=(spec.capacity_class is ApiCapacityClass.SPOT or spec.checkpointable)
        and (policy is None or policy.preemption_enabled),
        cell_group_count=spec.cell_group_count,
        worker_count=spec.worker_count,
        worker_resource_scope=spec.worker_resource_scope,
        placement=spec.placement,
        tpu_chip_count=None if spec.tpu_chips is None else spec.tpu_chips.count,
        tpu_chip_indexes=None if spec.tpu_chips is None else spec.tpu_chips.indexes,
    )


def to_core_cell(
    record: CellRecord,
    *,
    _rv_cache: dict[tuple[tp.Any, ...], ResourceVector] | None = None,
    _price_cache: dict[tuple[tuple[str, float], ...], ResourceVector] | None = None,
    _runtime_cache: dict[str, frozenset[str]] | None = None,
) -> CapacityCell:
    """Convert an inventory record to scheduler-visible allocatable capacity."""

    labels = {
        **record.labels,
        WORKER_COUNT_LABEL: str(record.worker_count),
        "provider": record.provider,
        "region": record.region,
    }
    if record.zone:
        labels["zone"] = record.zone
    if record.accelerator_type:
        labels["accelerator_type"] = record.accelerator_type
    avail = record.availability
    evidence = avail.success_evidence + avail.failure_evidence
    success_prob = avail.success_evidence / evidence if evidence else 1.0
    latency_p95 = (p95_latency(avail.provision_latencies_s) or 0) if avail.provision_latencies_s else 0
    interruption_rate = avail.interruptions / max(avail.successful_hours, 1)
    exclusive = record.executor in {"native-local", "eyvan-native"}

    if _runtime_cache is not None:
        runtimes = _runtime_cache.setdefault(record.executor, frozenset({record.executor}))
    else:
        runtimes = frozenset({record.executor})
    if not record.unit_prices:
        unit_prices = _EMPTY_RESOURCE_VECTOR
    elif _price_cache is not None:
        pkey = tuple(sorted(record.unit_prices.items()))
        unit_prices = _price_cache.get(pkey) or _price_cache.setdefault(pkey, ResourceVector(record.unit_prices))
    else:
        unit_prices = ResourceVector(record.unit_prices)

    return CapacityCell(
        cell_id=record.id,
        capacity=_resources(record.allocatable, _rv_cache),
        capacity_class=_CAPACITY_CLASS_MAP[record.capacity_class],
        labels=tuple(labels.items()),
        topology=tuple(record.topology.items()) if record.topology else (),
        runtimes=runtimes,
        unit_prices=unit_prices,
        route_priority=round((1 - success_prob) * 1000 + interruption_rate * 100),
        startup_latency_seconds=round(latency_p95),
        max_replica_resources=(
            _resources(record.max_replica_resources, _rv_cache) if record.max_replica_resources else None
        ),
        max_gang_replicas=(
            record.max_gang_replicas if record.max_gang_replicas is not None else (1 if exclusive else None)
        ),
        exclusive_workloads=exclusive,
        autoscale_request_workload_id=record.autoscale_request_workload_id,
        enabled=record.state is CellState.READY,
        worker_count=record.worker_count,
        chip_sharing=record.chip_sharing,
        chips_per_host=_chips_per_host(record) if record.chip_sharing else None,
    )


def _chips_per_host(record: CellRecord) -> int | None:
    from eyvan.capacity.hardware_catalog import shape_for

    shape = shape_for(record.accelerator_type or "") if record.accelerator_type else None
    return None if shape is None else shape.chips_per_host


def landed_capacity_classes(cells: tp.Iterable[CellRecord]) -> dict[str, ApiCapacityClass]:
    """Map cell ID to its capacity class."""

    return {cell.id: cell.capacity_class for cell in cells}


def to_core_lease(
    record: LeaseRecord,
    workload: WorkloadRecord,
    policy: PolicyRecord | None = None,
    landed_capacity_class: ApiCapacityClass | None = None,
    landed_worker_count: int | None = None,
    *,
    _rv_cache: dict[tuple[tp.Any, ...], ResourceVector] | None = None,
) -> CapacityLease:
    """Convert a durable lease, preserving exact budget reservation dimensions."""

    resources = _resources(record.resources.per_replica, _rv_cache)
    if record.resources.replicas != 1:
        resources = resources.scale(record.resources.replicas)
    if workload.spec.worker_resource_scope is WorkerResourceScope.PER_WORKER:
        wc = (
            landed_worker_count
            if workload.spec.placement is PlacementMode.ELASTIC and landed_worker_count is not None
            else workload.spec.worker_count
        )
        if wc != 1:
            resources = resources.scale(wc)
    return CapacityLease(
        lease_id=record.id,
        workload_id=record.workload_id,
        attempt=workload.attempt,
        identity=WorkloadIdentity(record.org_id, record.project_id, workload.created_by),
        cell_id=record.cell_id,
        resources=resources,
        priority=_priority(workload.spec.priority_band),
        hourly_cost=record.hourly_cost,
        reserved_cost=record.reserved_cost,
        resource_hours_reserved=_resources(record.resource_hours_reserved, _rv_cache),
        checkpoint_policy=_checkpoint(workload, landed_capacity_class),
        revocable=(
            (landed_capacity_class or workload.spec.capacity_class) is ApiCapacityClass.SPOT
            or workload.spec.checkpointable
        )
        and (policy is None or policy.preemption_enabled),
        fencing_epoch=record.generation,
        tpu_chips=record.tpu_chips or (),
    )


def rolled_budget(record: BudgetRecord, now: datetime) -> BudgetRecord:
    """Reset a budget whose declared period has elapsed."""

    length = _PERIOD_SECONDS.get(record.period.strip().lower())
    if length is None:
        return record
    started = record.period_started_at
    if started is None:
        return record.model_copy(
            update={"period_started_at": now, "settlement_period_id": uuid4().hex, "period_opening_spent": record.spent}
        )
    elapsed_s = (now - started).total_seconds()
    if elapsed_s < length:
        return record
    elapsed_periods = int(elapsed_s // length)
    return record.model_copy(
        update={
            "spent": 0.0,
            "accelerator_hours_spent": {},
            "alerted_thresholds": (),
            "period_started_at": started + timedelta(seconds=length * elapsed_periods),
            "settlement_period_id": uuid4().hex,
            "period_opening_spent": 0.0,
        }
    )


def to_core_budget(record: BudgetRecord, *, now: datetime | None = None) -> Budget:
    """Convert monetary and accelerator-hour hard limits after rolling any elapsed period."""

    record = rolled_budget(record, now or utcnow())
    return Budget(
        scope=IdentityScope(record.org_id, record.project_id),
        limit=record.limit,
        spent=record.spent,
        currency=record.currency,
        accelerator_hour_limits=ResourceVector(record.accelerator_hour_limits),
        accelerator_hours_spent=ResourceVector(record.accelerator_hours_spent),
        hard_limit=record.hard_limit,
    )


def to_core_quota(record: QuotaRecord) -> Quota:
    """Convert a hierarchical API quota to the exact core vector contract."""

    quantities = {
        "cpu": record.limits.cpu,
        "memory_gib": record.limits.memory_gib,
        "gpu": record.limits.gpu,
        "tpu": record.limits.tpu,
        **record.limits.custom,
    }
    return Quota(
        scope=IdentityScope(record.org_id, record.project_id, record.principal_id),
        limit=ResourceVector({name: quantities[name] for name in record.constrained_resources}),
        weight=record.weight,
    )


def federated_budgets(
    records: tp.Sequence[BudgetRecord],
    grants: tp.Sequence[BudgetGrantRecord],
    *,
    plane_id: str,
    now: datetime,
) -> list[Budget]:
    """Bound local budget admission by outgoing and inbound cross-plane grants."""

    outgoing: dict[tuple[str, str], list[BudgetGrantRecord]] = {}
    granted: dict[tuple[str, str], Decimal] = {}
    if plane_id:
        for grant in grants:
            key = (grant.org_id, grant.project_id)
            if grant.home_plane_id == plane_id:
                outgoing.setdefault(key, []).append(grant)
            if grant.grantee_plane_id == plane_id:
                granted.setdefault(key, Decimal(0))
                if grant.active_at(now):
                    granted[key] += Decimal(str(grant.amount))

    budgets: list[Budget] = []
    seen: set[tuple[str, str]] = set()
    for record in records:
        key = (record.org_id, record.project_id)
        seen.add(key)
        local = to_core_budget(record, now=now)
        if issued := outgoing.get(key):
            local = replace(local, limit=_issuable_amount_exact(record.limit, issued, now=now), hard_limit=True)
        if (allowance := granted.get(key)) is not None:
            local = replace(local, limit=min(allowance, local.limit), hard_limit=True)
        budgets.append(local)
    for org_id, project_id in sorted((granted.keys() | outgoing.keys()) - seen):
        budgets.append(
            Budget(scope=IdentityScope(org_id, project_id), limit=0.0, spent=0.0, currency="USD", hard_limit=True)
        )
    return budgets


def federated_quotas(
    records: tp.Sequence[QuotaRecord],
    grants: tp.Sequence[QuotaGrantRecord],
    *,
    plane_id: str,
    now: datetime,
    resource_names: tp.Iterable[str] = (),
) -> list[Quota]:
    """Bound local project quota admission by outgoing and inbound cross-plane quota grants."""

    dimensions = {"cpu", "memory_gib", "gpu", "tpu", *resource_names}
    for record in records:
        dimensions.update(record.limits.custom)
    for grant in grants:
        dimensions.update(grant.limits.custom)
    sorted_dims = sorted(dimensions)

    outgoing: dict[tuple[str, str], list[QuotaGrantRecord]] = {}
    granted: dict[tuple[str, str], dict[str, Decimal]] = {}
    if plane_id:
        for grant in grants:
            key = (grant.org_id, grant.project_id)
            if grant.home_plane_id == plane_id:
                outgoing.setdefault(key, []).append(grant)
            if grant.grantee_plane_id == plane_id:
                totals = granted.setdefault(key, dict.fromkeys(sorted_dims, Decimal(0)))
                if grant.active_at(now):
                    with localcontext(prec=_QUOTA_PRECISION):
                        for name, qty in resource_quantities(grant.limits).items():
                            totals[name] += Decimal(str(qty))

    quotas: list[Quota] = []
    seen: set[tuple[str, str]] = set()
    for record in records:
        if record.principal_id is not None or record.project_id is None:
            quotas.append(to_core_quota(record))
            continue
        key = (record.org_id, record.project_id)
        seen.add(key)
        local = to_core_quota(record)
        if issued := outgoing.get(key):
            retained = _outstanding_quota_exact(issued, now=now)
            headroom = _quota_headroom_exact(record.limits, issued, now=now)
            home_limits = local.limit.as_dict()
            for name, qty in retained.items():
                if qty > 0:
                    remaining = headroom.get(name, Decimal(0))
                    home_limits[name] = min(home_limits.get(name, remaining), remaining)
            local = replace(local, limit=ResourceVector(home_limits))
        allowance = granted.get(key)
        if allowance is None:
            quotas.append(local)
            continue
        local_limits = local.limit.as_dict()
        bounded = {
            name: min(local_limits.get(name, Decimal(str(qty))), Decimal(str(qty))) for name, qty in allowance.items()
        }
        quotas.append(replace(local, limit=ResourceVector(bounded)))

    for key in sorted((granted.keys() | outgoing.keys()) - seen):
        org_id, project_id = key
        allowance = dict.fromkeys(sorted_dims, Decimal(0)) if key in outgoing else granted[key]
        quotas.append(Quota(scope=IdentityScope(org_id, project_id), limit=ResourceVector(dict(allowance)), weight=1.0))
    return quotas


class CoreSchedulingService:
    """Adapter around :class:`eyvan.domain.Scheduler` (accelerated by ``eyvancore`` when available)."""

    def __init__(self, scheduler: Scheduler | None = None, *, use_native: bool | None = None):
        if scheduler is not None:
            self.scheduler: Scheduler = scheduler
        elif use_native is False:
            self.scheduler = Scheduler()
        else:
            self.scheduler = FastScheduler(use_native=use_native)

    def schedule(
        self,
        workloads: tp.Iterable[WorkloadRecord],
        cells: tp.Iterable[CellRecord],
        *,
        leases: tp.Iterable[LeaseRecord] = (),
        budgets: tp.Iterable[BudgetRecord] = (),
        quotas: tp.Iterable[QuotaRecord] = (),
        policies: tp.Iterable[PolicyRecord] = (),
        grants: tp.Iterable[BudgetGrantRecord] = (),
        quota_grants: tp.Iterable[QuotaGrantRecord] = (),
        plane_id: str = "",
        now: datetime | None = None,
    ) -> SchedulingResult:
        workload_records = list(workloads)
        workload_by_id = {w.id: w for w in workload_records}
        pending = [w for w in workload_records if w.state is WorkloadState.PENDING and w.schedulable]
        active_leases = [lease for lease in leases if lease.state in ACTIVE_LEASE_STATES]
        for lease in active_leases:
            if lease.workload_id not in workload_by_id:
                raise ValueError(f"active lease {lease.id!r} references a missing workload")
        if not pending and type(self.scheduler) in {Scheduler, FastScheduler}:
            return SchedulingResult(placements=(), infeasibilities=(), preemptions=(), considered_order=())
        cell_records = list(cells)
        class_by_cell = {cell.id: cell.capacity_class for cell in cell_records}
        workers_by_cell = {cell.id: cell.worker_count for cell in cell_records}
        policy_by_scope = {(p.org_id, p.project_id): p for p in policies}
        budget_records, budget_grants = list(budgets), list(grants)
        quota_records, quota_grant_records = list(quotas), list(quota_grants)
        moment = now or utcnow()
        with localcontext() as context:
            if quota_records or (plane_id and (budget_grants or quota_grant_records)):
                context.prec = max(context.prec, _MONEY_PRECISION, _QUOTA_PRECISION)
            core_quotas = (
                federated_quotas(
                    quota_records,
                    quota_grant_records,
                    plane_id=plane_id,
                    now=moment,
                    resource_names=(n for w in workload_records for n in w.spec.gang.per_replica.custom),
                )
                if (quota_records or (plane_id and quota_grant_records))
                else ()
            )
            core_budgets = (
                federated_budgets(budget_records, budget_grants, plane_id=plane_id, now=moment)
                if (budget_records or (plane_id and budget_grants))
                else ()
            )
            rv_cache: dict[tuple[tp.Any, ...], ResourceVector] = {}
            price_cache: dict[tuple[tuple[str, float], ...], ResourceVector] = {}
            runtime_cache: dict[str, frozenset[str]] = {}
            return self.scheduler.schedule(
                (to_core_workload(w, policy_by_scope.get((w.org_id, w.project_id))) for w in pending),
                (
                    to_core_cell(c, _rv_cache=rv_cache, _price_cache=price_cache, _runtime_cache=runtime_cache)
                    for c in cell_records
                ),
                leases=(
                    to_core_lease(
                        lease,
                        workload_by_id[lease.workload_id],
                        policy_by_scope.get((lease.org_id, lease.project_id)),
                        class_by_cell.get(lease.cell_id),
                        workers_by_cell.get(lease.cell_id),
                        _rv_cache=rv_cache,
                    )
                    for lease in active_leases
                ),
                quotas=core_quotas,
                budgets=core_budgets,
            )
