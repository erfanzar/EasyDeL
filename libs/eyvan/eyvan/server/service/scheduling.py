# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Isolated adapter from persisted API records to the pure core scheduler."""

from __future__ import annotations

import typing as tp
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
from uuid import uuid4

from eyvan import domain as dom
from eyvan import records as rec
from eyvan._internal.identifiers import stable_id
from eyvan.domain import CheckpointMode as CheckpointMode
from eyvan.domain._fast_scheduler import FastScheduler
from eyvan.domain.availability import p95_latency
from eyvan.server.service import federation as fed
from eyvan.server.service.reservation_calendar import ReservationCalendar
from eyvan.server.service.state import ACTIVE_LEASE_STATES

_G = tp.TypeVar("_G", fed.BudgetGrantRecord, fed.QuotaGrantRecord)

# Project the server-owned partition onto the existing hard label predicate in
# both schedulers. Never accept this value from either side's submitted labels.
_PARTITION = "__eyvan_capacity_partition"


def automatic(record: rec.CapacityPoolRecord | rec.CellRecord) -> bool:
    return record.automatic_project_id is not None or record.automatic_policy_id is not None


def _has_exact_spot_pin(job: rec.WorkloadRecord) -> bool:
    labels = job.spec.required_labels
    return (
        job.spec.capacity_class is rec.CapacityClass.SPOT
        and job.resolved_pool_id is not None
        and labels.get(rec.POOL_LABEL) == job.resolved_pool_id
        and bool(labels.get(rec.POOL_TEMPLATE_LABEL))
        and rec.POOL_ALTERNATES_LABEL not in labels
        and rec.POOL_ALTERNATE_TEMPLATES_LABEL not in labels
    )


def resolved_for_pool(job: rec.WorkloadRecord, pool: rec.CapacityPoolRecord) -> bool:
    return (
        job.resolved_pool_id == pool.id
        and job.spec.required_labels.get(rec.POOL_LABEL) == pool.id
        and job.spec.required_labels.get(rec.POOL_TEMPLATE_LABEL) == pool.template_fingerprint
        and (
            not automatic(pool)
            or (
                job.org_id == pool.owner_org_id
                and job.project_id == pool.automatic_project_id
                and _has_exact_spot_pin(job)
            )
        )
    )


class SchedulingService(tp.Protocol):
    """Pure global scheduling boundary injected into reconciliation services."""

    def schedule(
        self,
        workloads: tp.Iterable[rec.WorkloadRecord],
        cells: tp.Iterable[rec.CellRecord],
        *,
        leases: tp.Iterable[rec.LeaseRecord] = (),
        budgets: tp.Iterable[rec.BudgetRecord] = (),
        quotas: tp.Iterable[rec.QuotaRecord] = (),
        policies: tp.Iterable[rec.PolicyRecord] = (),
        grants: tp.Iterable[fed.BudgetGrantRecord] = (),
        quota_grants: tp.Iterable[fed.QuotaGrantRecord] = (),
        plane_id: str = "",
        now: datetime | None = None,
        calendar: ReservationCalendar | None = None,
    ) -> dom.SchedulingResult: ...


_CAPACITY_CLASS_MAP: tp.Final[dict[rec.CapacityClass, dom.CapacityClass]] = {
    entry: dom.CapacityClass.parse(entry.value) for entry in rec.CapacityClass
}
_PRIORITY_MAP: tp.Final[dict[rec.PriorityBand, dom.PriorityBand]] = {
    entry: dom.PriorityBand[entry.name] for entry in rec.PriorityBand
}
_EMPTY_RV: tp.Final[dom.ResourceVector] = dom.ResourceVector()
_PERIOD_SECONDS: tp.Final[dict[str, float]] = {
    "hourly": 3_600.0,
    "daily": 86_400.0,
    "weekly": 604_800.0,
    "monthly": 2_592_000.0,
    "quarterly": 7_776_000.0,
    "yearly": 31_536_000.0,
}


def _resources(
    value: rec.ResourceVector, cache: dict[tuple[tp.Any, ...], dom.ResourceVector] | None = None
) -> dom.ResourceVector:
    custom = value.custom
    if cache is not None:
        key = (value.cpu, value.memory_gib, value.gpu, value.tpu, tuple(sorted(custom.items())) if custom else ())
        if (cached := cache.get(key)) is not None:
            return cached
    items: dict[str, tp.Any] = {
        k: v
        for k, v in (("cpu", value.cpu), ("memory_gib", value.memory_gib), ("gpu", value.gpu), ("tpu", value.tpu))
        if v
    }
    if custom:
        items.update({k: v for k, v in custom.items() if v})
    vec = dom.ResourceVector(items) if items else _EMPTY_RV
    if cache is not None:
        cache[key] = vec
    return vec


def _checkpoint(record: rec.WorkloadRecord, landed_cls: rec.CapacityClass | None = None) -> dom.CheckpointPolicy:
    s = record.spec
    return dom.CheckpointPolicy(
        mode=dom.CheckpointMode.ON_PREEMPTION if s.checkpointable and s.checkpoint_hook else dom.CheckpointMode.NONE,
        grace_period_seconds=s.checkpoint_grace_seconds,
        allow_forced_termination=(landed_cls or s.capacity_class) is rec.CapacityClass.SPOT,
    )


def _pool_choices(
    required_labels: dict[str, str],
) -> tuple[list[tuple[str, tuple[str, ...]]], tuple[tuple[tuple[str, str], ...], ...]]:
    alternates = [v.strip() for v in required_labels.pop(rec.POOL_ALTERNATES_LABEL, "").split(",") if v.strip()]
    templates = [v.strip() for v in required_labels.pop(rec.POOL_ALTERNATE_TEMPLATES_LABEL, "").split(",") if v.strip()]
    primary = required_labels.get(rec.POOL_LABEL)
    if not alternates or primary is None:
        return [], ()
    pools = tuple(dict.fromkeys((primary, *alternates)))
    required_labels.pop(rec.POOL_LABEL)
    choices: list[tuple[str, tuple[str, ...]]] = [(rec.POOL_LABEL, pools)]
    primary_tmpl = required_labels.get(rec.POOL_TEMPLATE_LABEL)
    if primary_tmpl is not None and len(templates) == len(alternates):
        required_labels.pop(rec.POOL_TEMPLATE_LABEL)
        combos = tuple(
            ((rec.POOL_LABEL, pool), (rec.POOL_TEMPLATE_LABEL, tmpl))
            for pool, tmpl in zip((primary, *alternates), (primary_tmpl, *templates), strict=True)
        )
        return choices, combos
    return choices, ()


def _queue_entries(
    pending: list[rec.WorkloadRecord],
    policies: dict[tuple[str, str], rec.PolicyRecord],
    now: datetime,
) -> list[dom.WorkloadSpec]:
    """Feed the same ranks to both backends. Age only within the principal's strict band and DRF share."""
    # Once an hour old, serve in FIFO order ahead of even newly arrived priority 1000 jobs.
    # Count ranks instead of encoding a timestamp in the native queue_position integer.
    cutoff = now - timedelta(hours=1)
    aged = []
    for job in pending:
        created = job.created_at if job.created_at.tzinfo else job.created_at.replace(tzinfo=UTC)
        if created <= cutoff:
            aged.append((created, job.id))
    ranks = {wid: i for i, (_, wid) in enumerate(sorted(aged))}
    entries = []
    for job in pending:
        policy = policies.get((job.org_id, job.project_id))
        entry = to_core_workload(job, policy)
        change = job.queue_override(now, policy.max_priority if policy else 1000)
        if change is not None:
            # A queue edit changes rank, never authority to interrupt a running worker.
            entry = replace(
                entry,
                priority=_PRIORITY_MAP[change.scheduler_band],
                queue_position=1000 - change.intra_band_priority,
                may_preempt=False,
            )
        if ranks:
            entry = replace(entry, queue_position=ranks.get(job.id, len(ranks) + entry.queue_position))
        entries.append(entry)
    return entries


def to_core_workload(record: rec.WorkloadRecord, policy: rec.PolicyRecord | None = None) -> dom.WorkloadSpec:
    spec = record.spec
    req_labels = dict(spec.required_labels)
    req_labels.pop(_PARTITION, None)
    for k, v in (("provider", spec.provider), ("region", spec.region), ("accelerator_type", spec.accelerator_type)):
        if v:
            req_labels[k] = v
    pool_choices, pool_combos = _pool_choices(req_labels)
    if pool_choices:
        req_labels.pop("region", None)
    if spec.placement is dom.PlacementMode.ELASTIC:
        req_labels.pop(rec.WORKER_COUNT_LABEL, None)
    else:
        req_labels[rec.WORKER_COUNT_LABEL] = str(spec.worker_count)

    portfolio = tuple(_CAPACITY_CLASS_MAP[entry] for entry in spec.capacity_class_portfolio)
    allowed: list[tuple[str, tuple[str, ...]]] = [
        (lbl, ch)
        for lbl, ch in (
            ("region", spec.allowed_regions),
            ("zone", spec.allowed_zones),
            ("accelerator_type", spec.allowed_accelerator_types),
        )
        if ch
    ] + pool_choices
    # A reviewed request may also name an ordinary, operator-managed pool.
    # Its exact pool/template pin remains mandatory in either partition.
    partitions = ["ordinary"]
    if record.resolved_pool_id and _has_exact_spot_pin(record):
        partitions.append(stable_id("private", record.org_id, record.project_id, record.resolved_pool_id))
    allowed.append((_PARTITION, tuple(partitions)))
    denied: list[tuple[str, tuple[str, ...]]] = []
    if policy is not None:
        if not spec.provider and policy.allowed_providers:
            allowed.append(("provider", policy.allowed_providers))
        if not spec.allowed_regions and policy.allowed_regions:
            allowed.append(("region", policy.allowed_regions))
        if policy.denied_accelerator_types:
            denied.append(("accelerator_type", policy.denied_accelerator_types))
        if policy.allowed_regions and (
            forb := tuple(r for r in spec.allowed_regions if r not in policy.allowed_regions)
        ):
            denied.append(("region", forb))

    return dom.WorkloadSpec(
        workload_id=record.id,
        identity=dom.WorkloadIdentity(record.org_id, record.project_id, record.created_by),
        gangs=(
            dom.ResourceGang(
                gang_id=f"{record.id}-0",
                replicas=spec.gang.replicas,
                resources_per_replica=_resources(spec.gang.per_replica),
                required_topology=tuple(spec.gang.required_topology.items()),
            ),
        ),
        priority=_PRIORITY_MAP[spec.priority_band],
        attempt=record.attempt,
        generation=record.generation,
        queue_position=1000 - spec.intra_band_priority,
        runtime=spec.required_executor,
        required_labels=tuple(req_labels.items()),
        preferred_labels=tuple(spec.preferred_labels.items()),
        allowed_label_values=tuple(allowed),
        allowed_label_combinations=pool_combos,
        denied_label_values=tuple(denied),
        preferred_cells=spec.preferred_cells,
        allowed_capacity_classes=frozenset(portfolio),
        capacity_class_preference=portfolio,
        checkpoint_policy=_checkpoint(record),
        estimated_duration_seconds=spec.estimated_duration_seconds,
        revocable=(spec.capacity_class is rec.CapacityClass.SPOT or spec.checkpointable)
        and (policy is None or policy.preemption_enabled),
        cell_group_count=spec.cell_group_count,
        worker_count=spec.worker_count,
        worker_resource_scope=spec.worker_resource_scope,
        placement=spec.placement,
        tpu_chip_count=None if spec.tpu_chips is None else spec.tpu_chips.count,
        tpu_chip_indexes=None if spec.tpu_chips is None else spec.tpu_chips.indexes,
    )


def to_core_cell(
    record: rec.CellRecord,
    *,
    _rv_cache: dict[tuple[tp.Any, ...], dom.ResourceVector] | None = None,
    _price_cache: dict[tuple[tuple[str, float], ...], dom.ResourceVector] | None = None,
    _runtime_cache: dict[str, frozenset[str]] | None = None,
) -> dom.CapacityCell:
    # The scheduler includes actual label values in mismatch diagnostics; do
    # not emit another tenant's org, project or pool name in those messages.
    partition = "ordinary"
    if automatic(record):
        partition = stable_id(
            "private", record.automatic_org_id or "", record.automatic_project_id or "", record.pool_id or ""
        )
    labels = {
        **record.labels,
        _PARTITION: partition,
        rec.WORKER_COUNT_LABEL: str(record.worker_count),
        "provider": record.provider,
        "region": record.region,
    }
    if record.zone:
        labels["zone"] = record.zone
    if record.accelerator_type:
        labels["accelerator_type"] = record.accelerator_type
    avail = record.availability
    ev = avail.success_evidence + avail.failure_evidence
    success_prob = avail.success_evidence / ev if ev else 1.0
    latency_p95 = (p95_latency(avail.provision_latencies_s) or 0) if avail.provision_latencies_s else 0
    exclusive = record.executor in {"native-local", "eyvan-native"}
    runtimes = (
        _runtime_cache.setdefault(record.executor, frozenset({record.executor}))
        if _runtime_cache is not None
        else frozenset({record.executor})
    )
    if not record.unit_prices:
        unit_prices = _EMPTY_RV
    elif _price_cache is not None:
        pkey = tuple(sorted(record.unit_prices.items()))
        unit_prices = _price_cache.get(pkey) or _price_cache.setdefault(pkey, dom.ResourceVector(record.unit_prices))
    else:
        unit_prices = dom.ResourceVector(record.unit_prices)

    return dom.CapacityCell(
        cell_id=record.id,
        capacity=_resources(record.allocatable, _rv_cache),
        capacity_class=_CAPACITY_CLASS_MAP[record.capacity_class],
        labels=tuple(labels.items()),
        topology=tuple(record.topology.items()) if record.topology else (),
        runtimes=runtimes,
        unit_prices=unit_prices,
        route_priority=round((1 - success_prob) * 1000 + avail.interruptions / max(avail.successful_hours, 1) * 100),
        startup_latency_seconds=round(latency_p95),
        max_replica_resources=_resources(record.max_replica_resources, _rv_cache)
        if record.max_replica_resources
        else None,
        max_gang_replicas=record.max_gang_replicas
        if record.max_gang_replicas is not None
        else (1 if exclusive else None),
        exclusive_workloads=exclusive,
        autoscale_request_workload_id=record.autoscale_request_workload_id,
        enabled=record.state is rec.CellState.READY,
        worker_count=record.worker_count,
        chip_sharing=record.chip_sharing,
        chips_per_host=_chips_per_host(record) if record.chip_sharing else None,
    )


def _chips_per_host(record: rec.CellRecord) -> int | None:
    from eyvan.capacity.hardware_catalog import shape_for

    shape = shape_for(record.accelerator_type or "") if record.accelerator_type else None
    return None if shape is None else shape.chips_per_host


def landed_capacity_classes(cells: tp.Iterable[rec.CellRecord]) -> dict[str, rec.CapacityClass]:
    return {cell.id: cell.capacity_class for cell in cells}


def to_core_lease(
    record: rec.LeaseRecord,
    workload: rec.WorkloadRecord,
    policy: rec.PolicyRecord | None = None,
    landed_capacity_class: rec.CapacityClass | None = None,
    landed_worker_count: int | None = None,
    *,
    protected: bool = False,
    _rv_cache: dict[tuple[tp.Any, ...], dom.ResourceVector] | None = None,
) -> dom.CapacityLease:
    resources = _resources(record.resources.per_replica, _rv_cache)
    if record.resources.replicas != 1:
        resources = resources.scale(record.resources.replicas)
    if workload.spec.worker_resource_scope is dom.WorkerResourceScope.PER_WORKER:
        wc = (
            landed_worker_count
            if workload.spec.placement is dom.PlacementMode.ELASTIC and landed_worker_count is not None
            else workload.spec.worker_count
        )
        if wc != 1:
            resources = resources.scale(wc)
    return dom.CapacityLease(
        lease_id=record.id,
        workload_id=record.workload_id,
        attempt=workload.attempt,
        identity=dom.WorkloadIdentity(record.org_id, record.project_id, workload.created_by),
        cell_id=record.cell_id,
        resources=resources,
        priority=_PRIORITY_MAP[workload.spec.priority_band],
        hourly_cost=record.hourly_cost,
        reserved_cost=record.reserved_cost,
        resource_hours_reserved=_resources(record.resource_hours_reserved, _rv_cache),
        checkpoint_policy=_checkpoint(workload, landed_capacity_class),
        revocable=(
            (landed_capacity_class or workload.spec.capacity_class) is rec.CapacityClass.SPOT
            or workload.spec.checkpointable
        )
        and not protected
        and (policy is None or policy.preemption_enabled),
        fencing_epoch=record.generation,
        tpu_chips=record.tpu_chips or (),
    )


def rolled_budget(record: rec.BudgetRecord, now: datetime) -> rec.BudgetRecord:
    length = _PERIOD_SECONDS.get(record.period.strip().lower())
    if length is None:
        return record
    if (started := record.period_started_at) is None:
        return record.model_copy(
            update={"period_started_at": now, "settlement_period_id": uuid4().hex, "period_opening_spent": record.spent}
        )
    if (elapsed_s := (now - started).total_seconds()) < length:
        return record
    return record.model_copy(
        update={
            "spent": 0.0,
            "accelerator_hours_spent": {},
            "alerted_thresholds": (),
            "period_started_at": started + timedelta(seconds=length * int(elapsed_s // length)),
            "settlement_period_id": uuid4().hex,
            "period_opening_spent": 0.0,
        }
    )


def to_core_budget(record: rec.BudgetRecord, *, now: datetime | None = None) -> dom.Budget:
    r = rolled_budget(record, now or rec.utcnow())
    return dom.Budget(
        scope=dom.IdentityScope(r.org_id, r.project_id),
        limit=r.limit,
        spent=r.spent,
        currency=r.currency,
        accelerator_hour_limits=dom.ResourceVector(r.accelerator_hour_limits),
        accelerator_hours_spent=dom.ResourceVector(r.accelerator_hours_spent),
        hard_limit=r.hard_limit,
    )


def to_core_quota(record: rec.QuotaRecord) -> dom.Quota:
    q = rec.resource_quantities(record.limits)
    return dom.Quota(
        scope=dom.IdentityScope(record.org_id, record.project_id, record.principal_id),
        limit=dom.ResourceVector({name: q[name] for name in record.constrained_resources}),
        weight=record.weight,
    )


def _partition_grants(
    grants: tp.Sequence[_G], plane_id: str
) -> tuple[dict[tuple[str, str], list[_G]], dict[tuple[str, str], list[_G]]]:
    outgoing: dict[tuple[str, str], list[_G]] = {}
    inbound: dict[tuple[str, str], list[_G]] = {}
    if plane_id:
        for g in grants:
            key = (g.org_id, g.project_id)
            if g.home_plane_id == plane_id:
                outgoing.setdefault(key, []).append(g)
            if g.grantee_plane_id == plane_id:
                inbound.setdefault(key, []).append(g)
    return outgoing, inbound


def federated_budgets(
    records: tp.Sequence[rec.BudgetRecord], grants: tp.Sequence[fed.BudgetGrantRecord], *, plane_id: str, now: datetime
) -> list[dom.Budget]:
    outgoing, inbound = _partition_grants(grants, plane_id)
    granted = {k: sum((Decimal(str(g.amount)) for g in gs if g.active_at(now)), Decimal(0)) for k, gs in inbound.items()}
    budgets = []
    seen = set()
    for r in records:
        key = (r.org_id, r.project_id)
        seen.add(key)
        local = to_core_budget(r, now=now)
        if issued := outgoing.get(key):
            local = replace(local, limit=fed._issuable_amount_exact(r.limit, issued, now=now), hard_limit=True)
        if (allowance := granted.get(key)) is not None:
            local = replace(local, limit=min(allowance, local.limit), hard_limit=True)
        budgets.append(local)
    for org_id, project_id in sorted((granted.keys() | outgoing.keys()) - seen):
        budgets.append(
            dom.Budget(
                scope=dom.IdentityScope(org_id, project_id), limit=0.0, spent=0.0, currency="USD", hard_limit=True
            )
        )
    return budgets


def federated_quotas(
    records: tp.Sequence[rec.QuotaRecord],
    grants: tp.Sequence[fed.QuotaGrantRecord],
    *,
    plane_id: str,
    now: datetime,
    resource_names: tp.Iterable[str] = (),
) -> list[dom.Quota]:
    dims = {"cpu", "memory_gib", "gpu", "tpu", *resource_names}
    for r in records:
        dims.update(r.limits.custom)
    for g in grants:
        dims.update(g.limits.custom)
    sorted_dims = sorted(dims)
    outgoing, inbound = _partition_grants(grants, plane_id)
    granted: dict[tuple[str, str], dict[str, Decimal]] = {}
    with localcontext(prec=fed._QUOTA_PRECISION):
        for key, gs in inbound.items():
            totals = dict.fromkeys(sorted_dims, Decimal(0))
            for g in gs:
                if g.active_at(now):
                    for name, qty in rec.resource_quantities(g.limits).items():
                        totals[name] += Decimal(str(qty))
            granted[key] = totals

    quotas = []
    seen = set()
    for r in records:
        if r.principal_id is not None or r.project_id is None:
            quotas.append(to_core_quota(r))
            continue
        key = (r.org_id, r.project_id)
        seen.add(key)
        local = to_core_quota(r)
        if issued := outgoing.get(key):
            retained = fed._outstanding_quota_exact(issued, now=now)
            headroom = fed._quota_headroom_exact(r.limits, issued, now=now)
            home_limits = local.limit.as_dict()
            for name, qty in retained.items():
                if qty > 0:
                    rem = headroom.get(name, Decimal(0))
                    home_limits[name] = min(home_limits.get(name, rem), rem)
            local = replace(local, limit=dom.ResourceVector(home_limits))
        if (allowance := granted.get(key)) is None:
            quotas.append(local)
        else:
            ll = local.limit.as_dict()
            quotas.append(
                replace(
                    local,
                    limit=dom.ResourceVector(
                        {k: min(ll.get(k, Decimal(str(v))), Decimal(str(v))) for k, v in allowance.items()}
                    ),
                )
            )
    for key in sorted((granted.keys() | outgoing.keys()) - seen):
        allowance = dict.fromkeys(sorted_dims, Decimal(0)) if key in outgoing else granted[key]
        quotas.append(dom.Quota(scope=dom.IdentityScope(*key), limit=dom.ResourceVector(dict(allowance)), weight=1.0))
    return quotas


class CoreSchedulingService:
    """Adapter around :class:`eyvan.domain.Scheduler` (accelerated by ``eyvancore`` when available)."""

    def __init__(self, scheduler: dom.Scheduler | None = None, *, use_native: bool | None = None):
        if scheduler is not None:
            self.scheduler: dom.Scheduler = scheduler
        elif use_native is False:
            self.scheduler = dom.Scheduler()
        else:
            self.scheduler = FastScheduler(use_native=use_native)

    def schedule(
        self,
        workloads: tp.Iterable[rec.WorkloadRecord],
        cells: tp.Iterable[rec.CellRecord],
        *,
        leases: tp.Iterable[rec.LeaseRecord] = (),
        budgets: tp.Iterable[rec.BudgetRecord] = (),
        quotas: tp.Iterable[rec.QuotaRecord] = (),
        policies: tp.Iterable[rec.PolicyRecord] = (),
        grants: tp.Iterable[fed.BudgetGrantRecord] = (),
        quota_grants: tp.Iterable[fed.QuotaGrantRecord] = (),
        plane_id: str = "",
        now: datetime | None = None,
        calendar: ReservationCalendar | None = None,
    ) -> dom.SchedulingResult:
        wl_recs = list(workloads)
        wl_by_id = {w.id: w for w in wl_recs}
        pending = [w for w in wl_recs if w.state is rec.WorkloadState.PENDING and w.schedulable]
        active_leases = [ls for ls in leases if ls.state in ACTIVE_LEASE_STATES]
        for ls in active_leases:
            if ls.workload_id not in wl_by_id:
                raise ValueError(f"active lease {ls.id!r} references a missing workload")
        if not pending and type(self.scheduler) in {dom.Scheduler, FastScheduler}:
            return dom.SchedulingResult(placements=(), infeasibilities=(), preemptions=(), considered_order=())
        cell_recs = list(cells)
        class_by_cell = {c.id: c.capacity_class for c in cell_recs}
        workers_by_cell = {c.id: c.worker_count for c in cell_recs}
        policy_by_scope = {(p.org_id, p.project_id): p for p in policies}
        b_recs = list(budgets)
        b_grants = list(grants)
        q_recs = list(quotas)
        q_grants = list(quota_grants)
        moment = now or rec.utcnow()
        with localcontext() as ctx:
            if q_recs or (plane_id and (b_grants or q_grants)):
                ctx.prec = max(ctx.prec, fed._MONEY_PRECISION, fed._QUOTA_PRECISION)
            core_quotas = (
                federated_quotas(
                    q_recs,
                    q_grants,
                    plane_id=plane_id,
                    now=moment,
                    resource_names=(n for w in wl_recs for n in w.spec.gang.per_replica.custom),
                )
                if (q_recs or (plane_id and q_grants))
                else ()
            )
            core_budgets = (
                federated_budgets(b_recs, b_grants, plane_id=plane_id, now=moment)
                if (b_recs or (plane_id and b_grants))
                else ()
            )
            rv_cache: dict[tuple[tp.Any, ...], dom.ResourceVector] = {}
            price_cache: dict[tuple[tuple[str, float], ...], dom.ResourceVector] = {}
            rt_cache: dict[str, frozenset[str]] = {}
            entries = _queue_entries(pending, policy_by_scope, moment)
            core_cells = [
                to_core_cell(c, _rv_cache=rv_cache, _price_cache=price_cache, _runtime_cache=rt_cache) for c in cell_recs
            ]
            if calendar is not None:
                entries, core_cells = calendar.constrain(entries, core_cells, wl_by_id, cell_recs)
            return self.scheduler.schedule(
                entries,
                core_cells,
                leases=(
                    to_core_lease(
                        ls,
                        wl_by_id[ls.workload_id],
                        policy_by_scope.get((ls.org_id, ls.project_id)),
                        class_by_cell.get(ls.cell_id),
                        workers_by_cell.get(ls.cell_id),
                        protected=calendar is not None and ls.cell_id in calendar.held,
                        _rv_cache=rv_cache,
                    )
                    for ls in active_leases
                ),
                quotas=core_quotas,
                budgets=core_budgets,
            )
