# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only single-pool impact estimates, never provider deletion authority."""

from __future__ import annotations

from collections import Counter
from datetime import datetime

from eyvan import records as rec
from eyvan.capacity.drivers.base import backend_capabilities, capacity_backend_agent_family
from eyvan.capacity.planning import cell_provides_pool_supply
from eyvan.domain import costing
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service._control_plane.fleets import _disabled_pool, _fleet_pool_declaration
from eyvan.server.service.errors import InputError, NotFoundError
from eyvan.server.service.state import ACTIVE_LEASE_STATES

_DETAIL_LIMIT = 12


def _ownership(record: rec.CellRecord | rec.CapacityPoolRecord) -> str:
    backend = (record.capacity_backend or "").lower().replace("_", "-")
    provider = record.provider.lower().replace("_", "-")
    if {backend, provider} & {"gcp-attach", "onprem-ssh"}:
        return "attached"
    if backend_capabilities(backend).existing_hardware or backend_capabilities(provider).existing_hardware:
        return "manual"
    # Missing, local, plugin and contradictory backend evidence cannot establish cloud ownership.
    if backend in {"gcp", "gcp-tpu", "gcp-compute", "tpu", "compute", "aws-ec2", "aws", "ec2", "azure-vm", "azure"}:
        if capacity_backend_agent_family(backend) == provider:
            return "managed"
    return "unknown"


def _floor(pool: rec.CapacityPoolRecord, now: datetime) -> int:
    if not pool.enabled:
        return 0
    return min(pool.max_cells, pool.initial_target if pool.initialized_at is None else pool.warm_floor(now))


def _warm_quota_shortfall(
    members: dict[str, rec.CapacityPoolRecord],
    cells: list[rec.CellRecord],
    pool_id: str,
    warm_gap: int,
    now: datetime,
) -> int:
    """Check simultaneous floors against live commitments, not per-tick launch order."""
    missing = {pid: _floor(p, now) for pid, p in members.items()}
    missing[pool_id] = warm_gap
    live: Counter[str] = Counter()
    for cell in cells:
        pid = cell.pool_id
        if pid is None or pid not in members or cell.state == rec.CellState.DELETED:
            continue
        live[pid] += cell.worker_count
        if pid != pool_id and missing[pid] > 0 and cell_provides_pool_supply(cell, members[pid], now):
            missing[pid] -= cell.worker_count
    # Like CapacityPlanner, charge all non-deleted workers at their own pool's
    # rate, including retiring cells, and use the smallest limit across fleets.
    limit = min(p.quota_limit for p in members.values() if p.quota_limit is not None)
    required = sum(
        (live[pid] + max(0, missing[pid])) * p.quota_units_per_cell
        for pid, p in members.items()
        if p.quota_units_per_cell is not None
    )
    return max(0, required - limit)


async def fleet_preview(
    tx: RepositorySession, pool_id: str, action: str, cell_id: str | None, changes: dict[str, int]
) -> dict[str, object]:
    pool = await tx.get_capacity_pool(pool_id)
    if pool is None:
        raise NotFoundError("capacity pool not found")
    now = rec.utcnow()
    all_cells = await tx.list_cells()
    cells = sorted(
        (c for c in all_cells if c.pool_id == pool_id and c.state != rec.CellState.DELETED),
        key=lambda c: c.id,
    )
    owners = {c.id: _ownership(c) for c in cells}
    if cell_id is not None and cell_id not in owners:
        raise NotFoundError("live cell not found in this pool")
    owner = _ownership(pool)
    shutdown_blocked = action == "shutdown" and (owner != "managed" or any(o != "managed" for o in owners.values()))
    blocked_reason = "Managed shutdown requires managed pool and cell ownership" if shutdown_blocked else None
    members: dict[str, rec.CapacityPoolRecord] = {}
    proposed = pool
    if action in {"disable", "shutdown"} and not shutdown_blocked:
        proposed = _disabled_pool(pool, now)
    elif changes:
        limits = {k: v for k, v in changes.items() if k != "warm_cells"}
        try:
            proposed = rec.CapacityPoolRecord.model_validate({**pool.model_dump(), **limits, "enabled": True})
            if not pool.enabled or _fleet_pool_declaration(pool) != _fleet_pool_declaration(proposed):
                proposed = proposed.model_copy(update={"initialized_at": None})
            if proposed.quota_group:
                members = {p.id: p for p in await tx.list_capacity_pools() if p.quota_group == proposed.quota_group}
                members[pool_id] = proposed
                rec.validate_capacity_pool_quota_groups(p for p in members.values() if p.fleet_name == pool.fleet_name)
        except ValueError:
            raise InputError("Invalid pool limits, initial target or shared quota") from None
    before = _floor(pool, now)
    floor = _floor(proposed, now)
    warm = changes.get("warm_cells", floor)
    if not floor <= warm <= proposed.max_cells:
        raise InputError("warm_cells must be between the effective floor and max_cells")
    if action == "expand" and (
        proposed.min_cells < pool.min_cells
        or proposed.max_cells < pool.max_cells
        or warm < before
        or (proposed.max_cells == pool.max_cells and warm == before and proposed.min_cells == pool.min_cells)
    ):
        raise InputError("Expansion must increase a target without shrinking any limit")

    leases = sorted(
        (ls for ls in await tx.list_leases(states=ACTIVE_LEASE_STATES) if ls.cell_id in owners), key=lambda ls: ls.id
    )
    occupied = {ls.cell_id for ls in leases}
    generations = {c.id: c.generation for c in cells}
    units = sum(c.worker_count for c in cells)
    busy = sum(c.worker_count for c in cells if c.id in occupied)
    # A limit is not an eviction order. If even all idle capacity is insufficient,
    # report every potentially displaced workload instead of choosing victims.
    affected = set(owners) if not proposed.enabled or busy > proposed.max_cells else set()
    if cell_id:
        affected = {cell_id}
    if shutdown_blocked:
        affected.clear()
    jobs = sorted({ls.workload_id for ls in leases if ls.cell_id in affected})
    supply = [c for c in cells if c.id != cell_id and proposed.enabled and cell_provides_pool_supply(c, proposed, now)]
    ready = sum(c.worker_count for c in supply if c.state == rec.CellState.READY)
    supplied = sum(c.worker_count for c in supply)
    if members and warm > supplied:
        shortfall = _warm_quota_shortfall(members, all_cells, pool_id, warm - supplied, now)
        if shortfall:
            blocked_reason = f"Shared quota shortfall for live capacity and warm targets: {shortfall}"
    target = min(proposed.max_cells, max(warm, busy)) if proposed.enabled else 0
    rate = proposed.make_cell("preview").hourly_cost()
    observed_rates = [c.hourly_cost() for c in cells]
    rows = []
    for c in cells:
        if cell_id and c.id != cell_id:
            continue
        candidate = (
            action in {"shutdown", "disable"}
            and not shutdown_blocked
            and owner == owners[c.id] == "managed"
            and c.state != rec.CellState.DELETING
            and c.id not in occupied
        )
        rows.append(
            {
                "id": c.id,
                "generation": c.generation,
                "state": c.state.value,
                "worker_count": c.worker_count,
                "ownership": owners[c.id],
                "occupied": c.id in occupied,
                "managed_shutdown_candidate": candidate,
                "hardware_action": "review_managed_shutdown" if candidate else "preserve",
            }
        )
        if len(rows) == _DETAIL_LIMIT:
            break
    relevant = [ls for ls in leases if cell_id is None or ls.cell_id == cell_id]
    fields = {"enabled", "min_cells", "max_cells", "initial_cells"}
    return {
        "action": action,
        "applied": False,
        "blocked": blocked_reason is not None,
        "pool_id": pool_id,
        "ownership": owner,
        "ownership_counts": dict(Counter(owners.values())),
        "blocked_reason": blocked_reason,
        "generation": pool.generation,
        "enabled": pool.enabled,
        "observed_at": now.isoformat(),
        "before": {**pool.model_dump(include=fields), "warm_cells": before},
        "after": {**proposed.model_dump(include=fields), "warm_cells": warm},
        "observed_cells": len(cells),
        "occupied_cells": len(occupied),
        "cells": rows,
        "cells_above_proposed_max": max(0, units - proposed.max_cells),
        "active_lease_count": len(relevant),
        "active_leases": [
            {
                "id": ls.id,
                "cell_id": ls.cell_id,
                "workload_id": ls.workload_id,
                "state": ls.state.value,
                "generation": ls.generation,
                "cell_generation": ls.cell_generation,
                "stale": ls.expires_at <= now or ls.cell_generation != generations[ls.cell_id],
            }
            for ls in relevant[:_DETAIL_LIMIT]
        ],
        "displaced_jobs": jobs[:_DETAIL_LIMIT],
        "displaced_job_count": len(jobs),
        "truncated": max(len(relevant), len(jobs), len(cells) if not cell_id else 1) > _DETAIL_LIMIT,
        "ready_worker_units": ready,
        "target_worker_units": target,
        "replacement_gap": max(0, target - ready),
        "gap_after_acquisitions": max(0, target - supplied),
        "cost": {
            "observed_hourly_usd": costing.total(*observed_rates) if all(observed_rates) else None,
            "target_hourly_usd": costing.cost_for_hours(rate, target) if rate > 0 else None,
            "basis": "Configured capacity rates, not settled spend or savings. External hardware may keep billing.",
        },
        "requires_reviewed_mutation": True,
        "recheck_live_leases": True,
        "note": "Separate reviewed mutation required. Recheck live leases, generations and provider ownership first. "
        "Never delete attached/manual hardware on lease release. Displaced jobs are at risk, not evicted. "
        "Warm target is a worker-unit scenario, not a saved schedule. No queued demand or provider probe.",
    }
