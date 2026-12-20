# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Screen declared pool templates and project-safe observations without making provider requests."""

from __future__ import annotations

import math
import typing as tp
from collections import Counter, defaultdict
from datetime import datetime

from eyvan import records as rec
from eyvan.capacity.hardware_catalog import shape_for
from eyvan.capacity.planning import ACQUISITION_FAILURE_MEMORY_S, _PoolTemplateCache
from eyvan.domain import costing
from eyvan.domain.availability import p95_latency
from eyvan.domain.models import PlacementMode, SchedulingResult
from eyvan.server.service._control_plane.shared import _flex_start_refusal, _multislice_refusal
from eyvan.server.service.errors import ConflictError, InputError
from eyvan.server.service.pricing_resolver import accelerator_unit_price
from eyvan.server.service.state import ACTIVE_LEASE_STATES

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService


def _fresh(observed: datetime | None, now: datetime, ttl: float | None) -> bool:
    return (
        observed is not None
        and observed.utcoffset() is not None
        and ttl is not None
        and 0 <= (now - observed).total_seconds() <= ttl
    )


def _evidence(cells: list[rec.CellRecord], now: datetime) -> dict[str, object]:
    # Never present the unobserved (1, 1) prior as a measured success probability.
    observations = [
        c.availability for c in cells if _fresh(c.availability.last_observed_at, now, ACQUISITION_FAILURE_MEMORY_S)
    ]
    samples = [v for a in observations for v in a.provision_latencies_s if math.isfinite(v) and v >= 0]
    successes = sum(a.success_evidence for a in observations)
    evidence = successes + sum(a.failure_evidence for a in observations)
    hours = sum(a.successful_hours for a in observations)
    return {
        "startup_p95_s": p95_latency(samples),
        "startup_samples": len(samples),
        "provision_success_probability": successes / evidence if evidence else None,
        "interruptions_per_hour": sum(a.interruptions for a in observations) / hours if hours else None,
    }


def _settlements(
    spec: rec.WorkloadDefinition,
    workloads: list[rec.WorkloadRecord],
    leases: list[rec.LeaseRecord],
    fresh: dict[str, list[rec.CellRecord]],
    now: datetime,
) -> dict[str, list[tuple[float, bool]]]:
    """Recent realized costs, not a probability model for a future attempt.

    Require a complete single-cell history on one pool and current cell generation.
    Do not infer lost work from a provider interruption rate, or compare user code.
    """
    history: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    if spec.cell_group_count != 1:
        return history
    origins = {(c.id, c.generation): pid for pid, cells in fresh.items() for c in cells}
    attempts: dict[str, list[rec.LeaseRecord]] = defaultdict(list)
    for lease in leases:
        attempts[lease.workload_id].append(lease)
    for workload in workloads:
        previous = workload.spec
        if (
            workload.state is not rec.WorkloadState.SUCCEEDED
            or previous.gang != spec.gang
            or previous.worker_count != spec.worker_count
            or previous.worker_resource_scope != spec.worker_resource_scope
            or previous.cell_group_count != spec.cell_group_count
            or previous.estimated_duration_seconds != spec.estimated_duration_seconds
            or previous.tpu_chips != spec.tpu_chips
        ):
            continue
        records = attempts[workload.id]
        pools = {origins.get((ls.cell_id, ls.cell_generation)) for ls in records}
        if len(pools) != 1 or (pid := pools.pop()) is None:
            continue
        if sum(ls.settlement_reason == "succeeded" for ls in records) != 1 or not all(
            ls.hourly_cost > 0
            and _fresh(ls.settled_at, now, 86400)
            and ls.settlement_reason in {"preempted", "succeeded"}
            for ls in records
        ):
            continue
        history[pid].append((costing.total(*(ls.settled_cost for ls in records)), len(records) > 1))
    return history


def _eligible(
    svc: ControlPlaneService,
    cache: _PoolTemplateCache,
    job: rec.WorkloadRecord,
    pool: rec.CapacityPoolRecord,
    width: int,
) -> bool:
    spec = job.spec
    if not cache.eligible(job, pool, width):
        return False
    if _flex_start_refusal(
        pool, estimated_duration_seconds=spec.estimated_duration_seconds, checkpointable=spec.checkpointable
    ):
        return False
    if width > 1:
        shape = shape_for(pool.accelerator_type or "")
        if _multislice_refusal(pool) or (shape is not None and not shape.multislice_capable):
            return False
    if spec.tpu_chips is not None:
        try:
            svc._require_chip_sharing_pool(pool, spec.tpu_chips, fleet_name=pool.fleet_name)
        except (ConflictError, InputError):
            return False
    return True


def _option(
    pool: rec.CapacityPoolRecord,
    hourly: float | None,
    total: float | None,
    workers: int,
    spec: rec.WorkloadDefinition,
    transfer: rec.CrossRegionTransferPolicy,
    fresh: list[rec.CellRecord],
    occupied: set[str],
    history: list[tuple[float, bool]],
    now: datetime,
) -> dict[str, object]:
    shape = shape_for(pool.accelerator_type or "")
    priced = hourly is not None
    idle = [c for c in fresh if c.id not in occupied]
    if spec.tpu_chips:
        mode = "shared_host_local_chips"
    else:
        mode = "dedicated" if pool.executor in {"native-local", "eyvan-native"} else "shared_resources"
    return {
        "pool_id": pool.id,
        "provider": pool.provider,
        "region": pool.region,
        "zone": pool.zone,
        "accelerator_type": pool.accelerator_type,
        "capacity_class": pool.capacity_class.value,
        "mode": mode,
        "independent_slices": workers if pool.capacity.tpu else None,
        "quote_scope": "placement_share" if workers < spec.worker_count * spec.cell_group_count else "whole_request",
        "hosts_per_slice": shape.hosts if shape else None,
        "chips_per_host": shape.chips_per_host if shape else None,
        "chip_sharing_enabled": pool.chip_sharing,
        "warm": {
            "floor_worker_units": pool.warm_floor(now),
            "ready": len(fresh),
            "idle": len(idle),
            "idle_hourly_cost": costing.total(*(c.hourly_cost() for c in idle)) if priced and idle else None,
        },
        "price_source": f"pool:{pool.id}" if priced else None,
        "hourly_cost": hourly,
        "estimated_cost": total,
        "data_transfer_policy": transfer.value,
        "data_transfer_cost": None,
        "provider_preemptible": pool.capacity_class is rec.CapacityClass.SPOT,
        "history_samples": len(history),
        "requeued_fraction": sum(requeued for _, requeued in history) / len(history) if history else None,
        "interruption_adjusted_cost": (
            costing.total(*(cost for cost, _ in history)) / len(history) if history and priced else None
        ),
        **_evidence(fresh, now),
    }


def _placement_cost(
    result: SchedulingResult,
    job: rec.WorkloadRecord,
    candidates: dict[str, rec.CellRecord],
    rates: dict[str, float | None],
    ceiling: float | None,
    eligibility: dict[str, object],
) -> Counter[str]:
    """Accept only a complete decision, including every group member or packed elastic cell."""
    placement = next((x for x in result.placements if x.workload_id == job.id), None)
    preemption = next((x for x in result.preemptions if x.workload_id == job.id), None)
    leases = placement.all_leases if placement else (preemption.replacement_lease,) if preemption else ()
    workers: Counter[str] = Counter()
    for lease in leases:
        cell = candidates.get(lease.cell_id)
        if cell is None or cell.pool_id is None:
            raise ValueError("unexpected placement outside the candidate set")
        workers[cell.pool_id] += cell.worker_count
    spec = job.spec
    complete = workers.total() == spec.worker_count * spec.cell_group_count
    cost = None
    if complete and all(rates[pid] is not None for pid in workers):
        hourly = costing.total(*(candidates[ls.cell_id].hourly_cost() for ls in leases))
        cost = costing.cost_for_hours(hourly, spec.estimated_duration_seconds / 3600)
    placed = complete and (ceiling is None or (cost is not None and cost <= ceiling))
    eligibility.update(
        placeable_now=placed,
        requires_preemption=placed and preemption is not None,
        estimated_cost=cost if placed else None,
    )
    return workers if placed else Counter()


async def capacity_options(
    svc: ControlPlaneService,
    job: rec.WorkloadRecord,
    *,
    max_cost: float | None,
    stale_after_s: float | None,
    eligibility: dict[str, object],
    now: datetime,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Narrow the preflight verdict to fresh, visible supply matching the requested ceilings."""
    org, project, spec = job.org_id, job.project_id, job.spec
    async with svc._read_session() as tx:
        # Price the exact same pool records we authorize and match, never a later lookup by reusable pool ID.
        pools = {
            pool.id: pool
            for pool in await tx.list_capacity_pools()
            if pool.enabled and pool.max_cells > 0 and pool.owner_org_id in (None, org)
        }
        budget = await tx.get_budget(org, project)
        if budget is not None and budget.hard_limit:
            current = svc._rolled_budget(budget, now)
            remaining = max(0.0, costing.total(current.limit, -current.spent))
            max_cost = remaining if max_cost is None else min(max_cost, remaining)
        policy = await tx.get_policy(org, project)
        cache = _PoolTemplateCache((policy,) if policy else ())
        leases = await tx.list_leases()
        cells = [c for c in await tx.list_cells() if c.state is not rec.CellState.DELETED]
        workloads = await tx.list_workloads()
        context = await svc._load_policy_context(tx, now=now)
        workloads, _ = await svc._screen_local_queue(tx, workloads, context["policies"])
        # Never attribute another project's lease history, reserved cells or telemetry to this project.
        foreign = {ls.cell_id for ls in leases if (ls.org_id, ls.project_id) != (org, project)}
        occupied = {ls.cell_id for ls in leases if ls.state in ACTIVE_LEASE_STATES}
        if (calendar := context.get("calendar")) is not None:
            occupied.update(calendar.held)
            foreign.update(cid for cid, row in calendar.held.items() if (row.org_id, row.project_id) != (org, project))
        fresh: dict[str, list[rec.CellRecord]] = defaultdict(list)
        for cell in cells:
            if (
                cell.pool_id is not None
                and cell.pool_id in pools
                and cell.id not in foreign
                and cell.autoscale_request_workload_id is None
                and cell.chip_sharing == pools[cell.pool_id].chip_sharing
                and cell.state is rec.CellState.READY
                and cell.provider_failure_code is None
                and _fresh(cell.last_heartbeat_at, now, stale_after_s)
                and cache.cell_provides_supply(cell, pools[cell.pool_id], now)
            ):
                fresh[cell.pool_id].append(cell)
    scoped = [ls for ls in leases if (ls.org_id, ls.project_id) == (org, project)]
    selected = [w for w in workloads if (w.org_id, w.project_id) == (org, project)]
    history = _settlements(spec, selected, scoped, fresh, now)
    transfer = rec.strictest_cross_region_transfer_policy(
        policy.cross_region_transfer_policy if policy else rec.CrossRegionTransferPolicy.ALLOW,
        spec.cross_region_transfer_policy,
    )
    rows: dict[tuple[float, str], dict[str, object]] = {}
    excluded: Counter[str] = Counter()
    candidates: dict[str, rec.CellRecord] = {}
    rates: dict[str, float | None] = {}
    pinned = rec.candidate_pool_templates(spec.required_labels)
    hours = spec.estimated_duration_seconds / 3600
    width = 1 if spec.placement is PlacementMode.ELASTIC else spec.worker_count
    for pid, pool in pools.items():
        if pinned and (pid not in pinned or pinned[pid] not in (None, pool.template_fingerprint)):
            continue
        if not _eligible(svc, cache, job, pool, width):
            continue
        template = cache.template(pool, 1)
        if template is None:
            continue
        price = accelerator_unit_price(pool.unit_prices, capacity=pool.capacity)
        rate = template.hourly_cost() if price and price[1] > 0 else None
        if max_cost is not None and rate is None:
            excluded["unknown_price"] += 1
            continue
        rates[pid] = rate
        for cell in fresh[pid]:
            if cell.worker_count != width and not (
                spec.placement is PlacementMode.ELASTIC
                and cell.worker_count <= spec.worker_count
                and _eligible(svc, cache, job, pool, cell.worker_count)
            ):
                continue
            if max_cost is None or costing.cost_for_hours(cell.hourly_cost(), hours) <= max_cost:
                candidates[cell.id] = cell
    contributions: Counter[str] = Counter()
    eligibility["estimated_cost"] = None
    if eligibility["placeable_now"] and svc.scheduler is not None:
        # Add a private, pass-local constraint only to the preview job. Removing other jobs,
        # reservations or cells changes competition for the screened supply.
        marker = {job.id: "eligible"}
        screened = spec.model_copy(update={"required_labels": spec.required_labels | marker})
        candidate = job.model_copy(update={"spec": screened})
        fleet = [c.model_copy(update={"labels": c.labels | marker}) if c.id in candidates else c for c in cells]
        queued = [w for w in workloads if w.state is not rec.WorkloadState.PENDING or w.preemption_id is None]
        result = svc.scheduler.schedule([*queued, candidate], fleet, leases=leases, **context)
        contributions = _placement_cost(result, job, candidates, rates, max_cost, eligibility)
    for pid, rate in rates.items():
        pool = pools[pid]
        workers = contributions.get(pid, spec.worker_count * spec.cell_group_count)
        if pid not in contributions and workers > pool.max_cells:
            continue  # No standalone quote and no confirmed contribution to a mixed placement.
        hourly = costing.cost_for_hours(rate, workers) if rate is not None else None
        total = costing.cost_for_hours(hourly, hours) if hourly is not None else None
        if max_cost is not None and (total is None or total > max_cost):
            excluded["cost_ceiling"] += 1
            continue
        key = (total if total is not None else math.inf, pid)
        rows[key] = _option(pool, hourly, total, workers, spec, transfer, fresh[pid], occupied, history[pid], now)
    # Even returning a distinction between global no_cells and hard_constraint
    # reveals whether the fleet contains capacity outside the selected scope.
    if eligibility["approval_required"]:
        eligibility["reason"] = "approval_required"
    elif eligibility["placeable_now"] is False:
        eligibility["reason"] = "no_confirmed_fresh_placement"
    return [rows[key] for key in sorted(rows)], dict(excluded)
