# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only fleet health from controller evidence, never live provider probes."""

from __future__ import annotations

import re
import typing as tp
from collections import Counter, defaultdict
from datetime import datetime

from eyvan import records as rec
from eyvan.capacity import DEFINITIVE_CAPACITY_LOSS_STATUSES
from eyvan.capacity.acquisition_backoff import PoolAcquisitionBackoff, pool_acquisition_backoffs
from eyvan.capacity.hardware_catalog import shape_for
from eyvan.capacity.planning import cell_provides_pool_supply
from eyvan.server.api.mcp_results import fits_result, page_cursor, resume_position
from eyvan.server.api.mcp_routes import McpScope, McpToolError, _integer, _Obj, _opt_str
from eyvan.server.service.fleet_preview import _floor

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService

_QUEUE_LIMIT = 500
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,191}")
_ACTIONS = {
    "quota_exceeded": "review_provider_quota",
    "queue_admission_denied": "review_queue_admission",
    "configuration": "review_pool_configuration",
    "stockout": "review_alternate_zones",
    "preempted": "review_preemption_recovery",
}


async def _queue_depths(
    svc: ControlPlaneService, p: rec.Principal, sc: McpScope, pool_ids: set[str]
) -> tuple[Counter[str] | None, bool]:
    if not sc.org_id or not sc.project_id:
        return None, False
    pending = await svc.list_workloads(p, org_id=sc.org_id, project_id=sc.project_id, state=rec.WorkloadState.PENDING)
    counts: Counter[str] = Counter()
    for workload in pending[:_QUEUE_LIMIT]:
        candidates = rec.candidate_pool_templates(workload.spec.required_labels)
        counts.update(pool_ids.intersection(candidates))
    return counts, len(pending) > _QUEUE_LIMIT


def _provisioning_errors(cells: list[rec.CellRecord], backoff: PoolAcquisitionBackoff | None, now: datetime) -> _Obj:
    codes = Counter(c.provider_failure_code.value for c in cells if c.provider_failure_code is not None)
    consecutive = max((c.availability.consecutive_failures for c in cells), default=0)
    # The controller retains failed acquisitions across replacements. Never return
    # the operator-facing diagnostic, failed cell ID, or arbitrary provider text.
    recent = backoff if backoff and backoff.recent(now) else None
    attempts = recent.failed_attempts if recent else None
    return {
        "by_code": dict(codes),
        "max_consecutive": consecutive,
        "recent_failed_attempts": attempts,
        "recurring": max(consecutive, attempts or 0, *codes.values()) >= 2,
        "retry_after": recent.next_attempt_at.isoformat() if recent and recent.active(now) else None,
    }


def _chip_allocation(cell: rec.CellRecord) -> rec.ResourceLimits | None:
    allocated = cell.allocated
    if allocated is None or not (cell.allocatable.tpu or allocated.tpu):
        return allocated
    # A manual or legacy cell may declare quota units rather than chips.
    # Use the landed shape, which may differ from today's pool template.
    shape = shape_for(cell.accelerator_type) if cell.accelerator_type else None
    if not shape or cell.capacity.tpu != shape.schedulable_tpu * cell.worker_count:
        return None
    return allocated


def _pool_health(
    pool: rec.CapacityPoolRecord,
    cells: list[rec.CellRecord],
    backoff: PoolAcquisitionBackoff | None,
    now: datetime,
    stale_after: float | None,
) -> _Obj:
    states = Counter(c.state.value for c in cells)
    errors = _provisioning_errors(cells, backoff, now)
    actions = {_ACTIONS.get(code, "check_provider_status") for code in errors["by_code"]}
    if errors["recurring"]:
        actions.add("review_acquisition_backoff")
    if states[rec.CellState.UNAVAILABLE.value]:
        actions.add("inspect_unavailable_cells")
    ages: list[float] = []
    fresh = stale = ready = provisioning = 0
    ready_units = provisioning_units = 0
    allocated = {"tpu": 0, "gpu": 0}
    idle = {"tpu": 0, "gpu": 0}
    unknown_allocation = 0
    for cell in cells:
        heartbeat = cell.last_heartbeat_at
        age = (now - heartbeat).total_seconds() if heartbeat and heartbeat.utcoffset() is not None else None
        is_fresh = False
        if age is not None and age >= 0:
            ages.append(age)
            if stale_after is not None:
                is_fresh = age <= stale_after
                fresh += is_fresh
                stale += not is_fresh
        allocation = _chip_allocation(cell)
        if allocation is None:
            unknown_allocation += 1
        else:
            allocated["tpu"] += allocation.tpu
            allocated["gpu"] += allocation.gpu
        if cell.provider_phase in DEFINITIVE_CAPACITY_LOSS_STATUSES:
            actions.add("check_provider_status")
            continue
        if not pool.enabled or cell.provider_failure_code is not None:
            continue
        if not cell_provides_pool_supply(cell, pool, now):
            if cell.state is rec.CellState.READY:
                actions.add("review_pool_configuration")
            continue
        # Matching non-ready supply is still acquiring under the planner's timeouts.
        if cell.state is not rec.CellState.READY:
            provisioning += 1
            provisioning_units += cell.worker_count
            continue
        if not is_fresh:
            continue
        ready += 1
        ready_units += cell.worker_count
        if allocation is not None:
            idle["tpu"] += max(0, cell.allocatable.tpu - allocation.tpu)
            idle["gpu"] += max(0, cell.allocatable.gpu - allocation.gpu)

    if stale:
        actions.add("check_agent_heartbeat")
    if actions:
        health = "degraded"
    elif not pool.enabled:
        health = "disabled"
    elif ready and ready == states[rec.CellState.READY.value]:
        health = "healthy"
    elif provisioning and not states[rec.CellState.READY.value]:
        health = "provisioning"
    else:
        health = "unknown"
    if pool.enabled and ready < states[rec.CellState.READY.value]:
        actions.add("verify_cell_readiness")
    floor = _floor(pool, now)
    if ready_units + provisioning_units < floor:
        actions.add("review_warm_capacity")
    if not _IDENTIFIER.fullmatch(pool.id):
        raise McpToolError("Invalid pool identifier; inspect the fleet configuration.", status=400)
    row = pool.model_dump(mode="json", include={"id", "fleet_name", "enabled", "min_cells", "max_cells", "generation"})
    for field in ("region", "zone", "accelerator_type"):
        value = getattr(pool, field)
        row[field] = value if value and _IDENTIFIER.fullmatch(value) else None
    shape = shape_for(row["accelerator_type"]) if row["accelerator_type"] else None
    return {
        **row,
        "health": health,
        "cell_states": dict(states),
        "heartbeat": {
            "fresh": fresh,
            "stale": stale,
            "unknown": len(cells) - fresh - stale,
            "oldest_age_s": max(ages, default=None),
        },
        "allocated_chips": allocated if not unknown_allocation else None,
        "idle_chips": idle if not unknown_allocation else None,
        "topology": {
            "workers": sum(c.worker_count for c in cells),
            "multi_worker_cells": sum(c.worker_count > 1 for c in cells),
            "hosts_per_worker": shape.hosts if shape else None,
            "chips_per_host": shape.chips_per_host if shape else None,
        },
        "warm": {
            "floor": floor,
            "ready": ready,
            "provisioning": provisioning,
            "ready_worker_units": ready_units,
            "provisioning_worker_units": provisioning_units,
        },
        "provisioning_errors": errors,
        "recovery_actions": sorted(actions),
    }


async def fleet_health(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    fleet = _opt_str(args, "fleet_name", 96)
    pools = sorted(await svc.list_capacity_pools(p, fleet_name=fleet), key=lambda pool: pool.id)
    context = ("fleet", p.subject, fleet or "", sc.org_id or "", sc.project_id or "")
    anchor = resume_position(context, _opt_str(args, "cursor", 256))
    limit = _integer(args, "limit", default=15, low=1, high=50)
    start = 0
    if anchor:
        start = next((i + 1 for i, pool in enumerate(pools) if pool.id == anchor), 0)
        if not start:
            raise McpToolError("Fleet changed; restart from the first page.", status=409)
    page = pools[start : start + limit]
    ids = {pool.id for pool in page}
    cells = [cell for cell in await svc.list_cells(p) if cell.pool_id in ids]
    members: dict[str, list[rec.CellRecord]] = defaultdict(list)
    for cell in cells:
        if cell.pool_id and cell.state is not rec.CellState.DELETED:
            members[cell.pool_id].append(cell)
    report = await svc.launch_latency_report(p)
    latency = {row.pool_id: row for row in report.pools}
    backoffs = pool_acquisition_backoffs(page, cells, report.observed_at)
    depths, truncated = await _queue_depths(svc, p, sc, ids)
    # Unchanged heartbeats are deliberately coalesced by the controller. Allow
    # one observation tick after persistence is due, not the workload lease TTL.
    settings = sc.settings
    stale_after = settings.cell_heartbeat_persist_interval_s + settings.cell_reconcile_interval_s if settings else None
    rows: list[_Obj] = []
    doc: _Obj = {
        "pools": rows,
        "total": len(pools),
        "next_cursor": None,
        "observed_at": report.observed_at.isoformat(),
        "heartbeat_stale_after_s": stale_after,
        "queue_truncated": truncated,
        "basis": (
            "Control-plane observations, not live probes. Allocations are active lease reservations, not utilization. "
            "TPU chips require catalog-confirmed capacity, not provider quota units. "
            "Idle counts unallocated chips on fresh ready supply only. Topology uses catalog host counts. "
            "Warm floor is the initial or scheduled target in worker units; ready and provisioning count cells. "
            "Heartbeat freshness allows persistence plus one reconcile interval. Queue depth counts selected-project "
            "pending jobs explicitly targeting each pool, including alternates; lower bounds when truncated. "
            "Null means unknown. Recovery actions are suggestions only."
        ),
    }
    for i, pool in enumerate(page, start + 1):
        row = _pool_health(pool, members[pool.id], backoffs.get(pool.id), report.observed_at, stale_after)
        row["queue_depth"] = depths[pool.id] if depths is not None else None
        timing = latency.get(pool.id)
        row["launch"] = timing.model_dump(mode="json", exclude={"pool_id", "accelerator_type"}) if timing else None
        cursor = page_cursor(context, pool.id) if i < len(pools) else None
        if not fits_result({**doc, "pools": [*rows, row], "next_cursor": cursor}):
            if not rows:
                raise McpToolError("Pool summary exceeds the MCP limit; use the REST API.", status=413)
            break
        rows.append(row)
        doc["next_cursor"] = cursor
    return doc
