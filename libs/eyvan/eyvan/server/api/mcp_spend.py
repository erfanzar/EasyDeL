# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only project charge attribution. Fleet overhead is not a project ledger entry."""

from __future__ import annotations

import typing as tp
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from eyvan import records as rec
from eyvan.domain import costing
from eyvan.records import Permission, Principal, utcnow
from eyvan.server.api.mcp_results import fits_result, page_cursor, resume_position
from eyvan.server.api.mcp_routes import McpScope, McpToolError, _integer, _Obj, _opt_str
from eyvan.server.service._research_helpers import aware_utc
from eyvan.server.service.errors import NotFoundError
from eyvan.server.service.scheduling import to_core_lease
from eyvan.server.service.state import ACTIVE_LEASE_STATES, TERMINAL_WORKLOAD_STATES

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService


_WINDOWS = {"24h": timedelta(days=1), "7d": timedelta(days=7), "30d": timedelta(days=30)}
_GROUPS = {"workload": "workload_id", "subject": "subject", "pool": "pool_id"}
_Rates = dict[tuple[str, str, str, str], set[float]]


def _reference_rates(pools: list[rec.CapacityPoolRecord], org: str) -> _Rates:
    rates: _Rates = defaultdict(set)
    for pool in pools:
        if (
            pool.capacity_class is rec.CapacityClass.ON_DEMAND
            and pool.accelerator_type
            and pool.owner_org_id in (None, org)
            and pool.enabled
            and pool.max_cells
        ):
            for unit in ("gpu", "tpu"):
                if (price := pool.unit_prices.get(unit, 0)) > 0:
                    rates[pool.provider, pool.region, pool.accelerator_type, unit].add(price)
    return rates


def _reference_rate(cell: rec.CellRecord | None, lease: rec.LeaseRecord, rates: _Rates) -> float | None:
    if not cell or not cell.accelerator_type:
        return None
    res = lease.resources.per_replica
    if bool(res.gpu) == bool(res.tpu):
        return None
    unit = "gpu" if res.gpu else "tpu"
    if lease.settled_at and {k for k, v in lease.accelerator_hours_settled.items() if v} != {unit}:
        return None
    candidates = rates.get((cell.provider, cell.region, cell.accelerator_type, unit))
    return next(iter(candidates)) if candidates and len(candidates) == 1 else None


def _pending_hours(
    svc: ControlPlaneService,
    lease: rec.LeaseRecord,
    job: rec.WorkloadRecord | None,
    cell: rec.CellRecord | None,
    elapsed: float,
) -> dict[str, float]:
    if any(rec.resource_quantities(lease.resource_hours_reserved).values()):
        return svc._accelerator_hours(lease, elapsed, job)
    # Legacy leases can lack a reservation vector. Never use an elastic job's
    # requested width for one member when its actual landing is unknown.
    if job is None or (cell is None and job.spec.placement is rec.PlacementMode.ELASTIC):
        return {}
    landed = to_core_lease(lease, job, landed_worker_count=cell.worker_count if cell else None)
    return costing.scale({k: float(v) for k, v in landed.resources.items() if k not in ("cpu", "memory_gib")}, elapsed)


@dataclass(slots=True)
class _Charges:
    """One group, or the whole selection. Accumulate once per lease, never per attempt or cell."""

    workloads: set[str] = field(default_factory=set)
    leases: int = 0
    unsettled: int = 0
    unpriced: int = 0
    unpriced_settled: int = 0
    settled: float = 0
    reserved: float = 0
    pending: float = 0
    hourly: float = 0
    unknown_pending: int = 0
    hours: dict[str, float] = field(default_factory=dict)
    pending_hours: dict[str, float] = field(default_factory=dict)
    shapes: set[str | None] = field(default_factory=set)
    classes: set[str | None] = field(default_factory=set)
    rates: set[float | None] = field(default_factory=set)
    alternative: float | None = 0
    spot_preempted: int = 0
    spot_cost: float = 0
    unknown_cells: int = 0

    def add(
        self,
        ls: rec.LeaseRecord,
        job: rec.WorkloadRecord | None,
        cell: rec.CellRecord | None,
        rate: float | None,
        elapsed: float,
        pending_hours: dict[str, float],
    ) -> None:
        if job is not None:
            self.workloads.add(job.id)
        self.leases += 1
        self.shapes.add(cell.accelerator_type if cell else None)
        self.classes.add(cell.capacity_class.value if cell else None)
        self.unknown_cells += int(cell is None)
        self.rates.add(rate)
        self.unpriced += int(not ls.hourly_cost)
        if ls.settled_at is None:
            self.unsettled += 1
            self.reserved = costing.total(self.reserved, ls.reserved_cost)
            if ls.state not in ACTIVE_LEASE_STATES:
                self.unknown_pending += 1
                return
            self.hourly = costing.total(self.hourly, ls.hourly_cost)
            self.pending = costing.total(self.pending, costing.cost_for_hours(ls.hourly_cost, elapsed))
            self.unknown_pending += int(not ls.hourly_cost)
            for unit, qty in pending_hours.items():
                self.pending_hours[unit] = costing.total(self.pending_hours.get(unit, 0), qty)
            return
        self.unpriced_settled += int(not ls.hourly_cost)
        self.settled = costing.total(self.settled, ls.settled_cost)
        for unit, qty in ls.accelerator_hours_settled.items():
            self.hours[unit] = costing.total(self.hours.get(unit, 0), qty)
        if cell and cell.capacity_class is rec.CapacityClass.SPOT and ls.settlement_reason == "preempted":
            self.spot_preempted += 1
            self.spot_cost = costing.total(self.spot_cost, ls.settled_cost)
        if rate is None or not ls.hourly_cost:
            self.alternative = None
        elif self.alternative is not None:
            hours = sum(ls.accelerator_hours_settled.values())
            self.alternative = costing.total(self.alternative, costing.cost_for_hours(rate, hours))

    def summary(self) -> _Obj:
        saved = costing.total(self.alternative, -self.settled) if self.alternative else None
        return {
            "workloads": len(self.workloads),
            "leases": self.leases,
            "settled_cost": self.settled,
            "reserved_cost": self.reserved,
            "pending_cost": self.pending,
            "unsettled_leases": self.unsettled,
            "unknown_pending_leases": self.unknown_pending,
            "unpriced_leases": self.unpriced,
            "unpriced_cost": None if self.unpriced else 0,
            "unpriced_or_unsettled_leases": self.unsettled + self.unpriced_settled,
            "pricing_complete": bool(self.leases and not self.unpriced),
            "accelerator_hours": self.hours,
            "pending_accelerator_hours": self.pending_hours,
            "active_hourly_cost": self.hourly,
            "unknown_cell_leases": self.unknown_cells,
            "spot_preempted_leases": self.spot_preempted,
            "spot_preempted_settled_cost": self.spot_cost,
            "savings_vs_on_demand": saved,
            "discount_fraction": saved / self.alternative if saved is not None and self.alternative else None,
        }

    def workload(self, job: rec.WorkloadRecord) -> _Obj:
        # Keep the workload_cost wire shape, but only use leases in the selected scope and window.
        rate = next(iter(self.rates)) if len(self.rates) == 1 else None
        return rec.WorkloadSpendRecord(
            workload_id=job.id,
            state=job.state.value,
            accelerator_hours=self.hours,
            leases=self.leases,
            settled=self.settled,
            reserved=self.reserved,
            priced=bool(self.leases and not self.unpriced),
            shape=next(iter(self.shapes)) if len(self.shapes) == 1 else None,
            capacity_class=next(iter(self.classes)) if len(self.classes) == 1 else None,
            on_demand_hourly=rate,
            on_demand_source="matching declared unit rate" if rate else "unknown or mixed",
        ).model_dump(mode="json")


def _window_contributors(
    jobs: dict[str, rec.WorkloadRecord], selected: set[str], leases: list[rec.LeaseRecord]
) -> list[rec.SubjectUsageRecord]:
    # project_usage(since=...) filters submissions, not settlements. Keep the same wire
    # format for a settlement window, including old jobs that settled in this period.
    by_subject: dict[str, list[rec.WorkloadRecord]] = defaultdict(list)
    charges: dict[str, list[rec.LeaseRecord]] = defaultdict(list)
    for wid in selected:
        by_subject[jobs[wid].created_by].append(jobs[wid])
    for ls in leases:
        if job := jobs.get(ls.workload_id):
            charges[job.created_by].append(ls)
    rows = []
    for subject, runs in by_subject.items():
        held = charges[subject]
        rows.append(
            rec.SubjectUsageRecord(
                org_id=runs[0].org_id,
                project_id=runs[0].project_id,
                subject=subject,
                workloads=len(runs),
                settled_workloads=sum(w.state in TERMINAL_WORKLOAD_STATES for w in runs),
                leases=len(held),
                unpriced_leases=sum(not ls.hourly_cost for ls in held),
                accelerator_hours=sum(sum(ls.accelerator_hours_settled.values()) for ls in held),
                running_seconds=sum(ls.running_seconds for ls in held),
                queued_seconds=sum(ls.queued_seconds for ls in held),
                settled_cost=costing.total(*(ls.settled_cost for ls in held)),
                first_submitted_at=min(w.created_at for w in runs),
                last_submitted_at=max(w.created_at for w in runs),
            )
        )
    return sorted(rows, key=lambda row: (-row.settled_cost, -row.accelerator_hours, row.subject))


def _exhaustion(budget: rec.BudgetStatus | None, charges: _Charges, now: datetime) -> str | None:
    if not budget or not budget.period_ends_at or charges.unknown_pending or not charges.hourly:
        return None
    remaining = costing.total(budget.limit, -budget.spent, -charges.pending)
    until_reset = (aware_utc(budget.period_ends_at) - now).total_seconds() / 3600
    hours = max(remaining, 0) / charges.hourly
    return (now + timedelta(hours=hours)).isoformat() if hours < until_reset else None


async def _overhead(svc: ControlPlaneService, p: Principal, now: datetime) -> _Obj | None:
    if not svc.authorizer.allows(p, Permission.MANAGE_FLEET):
        return None
    billing = await svc.cell_billing_report(p)
    warm = await svc.warmth_report(p, now=now)
    return {
        "scope": "fleet",
        "allocated": False,
        "warm_idle_cells_now": sum(r.warm_idle_cells for r in warm.pools),
        "fleet_idle_cost": billing.idle_cost,
        "fleet_idle_seconds": billing.idle_seconds,
        "unpriced_cells": billing.unpriced_cells,
        "basis": "Cumulative fleet idle at declared prices, not just warm cells. Never added to project charges.",
    }


def _page(
    doc: _Obj, groups: dict[str | None, _Charges], context: tuple[str, ...], limit: int, token: str | None
) -> _Obj:
    ordered = sorted(groups, key=lambda k: (-groups[k].settled, k or ""))
    # Reject cursors after a reorder rather than silently skipping or repeating contributors.
    context = (*context, page_cursor(tuple(k or "" for k in ordered), "order"))
    after = resume_position(context, token) or "0"
    if not after.isascii() or not after.isdecimal() or int(after) > len(ordered):
        raise McpToolError("invalid spend cursor", status=400)
    start = int(after)
    rows: list[_Obj] = []
    doc.update(groups=rows, group_count=len(groups), next_cursor=None)
    for i, key in enumerate(ordered[start : start + limit], start + 1):
        row = {_GROUPS[doc["group_by"]]: key, **groups[key].summary()}
        cursor = page_cursor(context, str(i)) if i < len(ordered) else None
        if not fits_result({**doc, "groups": [*rows, row], "next_cursor": cursor}):
            if not rows:
                raise McpToolError("Spend detail exceeds the MCP limit; narrow the request.", status=413)
            break
        rows.append(row)
        doc["next_cursor"] = cursor
    if not rows and not fits_result(doc):
        raise McpToolError("Spend summary exceeds the MCP limit; narrow the request.", status=413)
    return doc


async def explain_spend(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    scope = {"org_id": org, "project_id": project}
    svc.authorizer.require(p, Permission.READ, **scope)
    wid = _opt_str(args, "workload_id")
    limit = _integer(args, "limit", default=10, low=1, high=100)
    cursor = _opt_str(args, "cursor")
    window = _opt_str(args, "window") or "all"
    group_by = _opt_str(args, "group_by") or "workload"
    if window not in ("all", "budget", *_WINDOWS) or group_by not in _GROUPS:
        raise McpToolError("invalid window or group_by", status=400)
    jobs = {w.id: w for w in await svc.list_workloads(p, **scope) if not wid or w.id == wid}
    if wid and not jobs:
        raise NotFoundError("workload not found in this project")
    now = utcnow()
    try:
        budget = await svc.budget_status(p, **scope, now=now)
    except NotFoundError:
        budget = None
    start = now - _WINDOWS[window] if window in _WINDOWS else None
    period_id = None
    if window == "budget":
        if not budget or not budget.period_started_at:
            raise McpToolError("No current budget window is available", status=400)
        start = aware_utc(budget.period_started_at)
        record = await svc.get_budget(p, **scope)
        if record.period_started_at == budget.period_started_at:
            period_id = record.settlement_period_id

    leases: list[rec.LeaseRecord] = []
    unattributed = 0
    for ls in await svc.list_leases(p, **scope, workload_id=wid):
        if aware_utc(ls.created_at) > now:
            continue
        if ls.settled_at:
            settled = aware_utc(ls.settled_at)
            if settled > now or (start and settled < start):
                continue
            if period_id and ls.settlement_budget_period_id not in (None, period_id):
                continue
        leases.append(ls)
    async with svc._read_session() as tx:
        cells = {key: await tx.get_cell(key) for key in {ls.cell_id for ls in leases}}
        rates = _reference_rates(await tx.list_capacity_pools(), org) if leases else {}

    total = _Charges()
    groups: dict[str | None, _Charges] = defaultdict(_Charges)
    for ls in leases:
        if (cell := cells[ls.cell_id]) and cell.generation != ls.cell_generation:
            cell = None
        job = jobs.get(ls.workload_id)
        if job is None:
            unattributed += 1
            key = None
        else:
            key = {"workload": job.id, "subject": job.created_by, "pool": cell.pool_id if cell else None}[group_by]
        rate = _reference_rate(cell, ls, rates)
        elapsed = 0.0
        pending_hours = {}
        if ls.settled_at is None and ls.state in ACTIVE_LEASE_STATES:
            elapsed = (now - aware_utc(ls.created_at)).total_seconds() / 3600
            pending_hours = _pending_hours(svc, ls, job, cell, elapsed)
        for charges in (total, groups[key]):
            charges.add(ls, job, cell, rate, elapsed, pending_hours)
    for job in jobs.values():
        if job.id not in total.workloads and (not start or aware_utc(job.created_at) >= start):
            total.workloads.add(job.id)
            if group_by != "pool":
                groups[job.id if group_by == "workload" else job.created_by].workloads.add(job.id)

    borrowing = None
    if sc.team_mode and (share := await svc.team_tpu_cap(p, include_share=True)):
        borrowing = {
            "scope": "caller across projects, now",
            "borrowed_tpu_units": share["borrowed_tpu_units"],
            "allocated": False,
        }
    doc: _Obj = {
        **scope,
        **total.summary(),
        "currency": "USD",
        "observed_at": now.isoformat(),
        "group_by": group_by,
        "window": window,
        "window_started_at": start.isoformat() if start else None,
        "budget": budget.model_dump(mode="json") if budget else None,
        "unattributed_leases": unattributed,
        "projected_exhaustion_at": None if wid or unattributed else _exhaustion(budget, total, now),
        "borrowing": borrowing,
        "warm_idle": await _overhead(svc, p, now),
        "basis": (
            "Whole leases by settlement time. Pending estimates active holds since creation; reservations overlap it. "
            "Unresolved workloads count under null, not toward a subject. "
            "TPU hours use scheduler units, not provider quota. "
            "Missing prices are unknown, not free. Spot preemptions are a subset, not extra charges or proven waste. "
            "Savings compare settled units at matching current on-demand rates, not invoiced discounts. "
            "Budget is project-wide; exhaustion assumes pending plus unchanged active rates until reset."
        ),
    }
    if wid:
        doc["workload"] = total.workload(jobs[wid])
        doc["retry_evidence"] = {
            "scope": "workload lifetime; counters do not identify a retry's incremental cost",
            "attempt": jobs[wid].attempt,
            "preemption_count": jobs[wid].preemption_count,
            "capacity_loss_count": jobs[wid].capacity_loss_count,
        }
    else:
        subjects = (
            (await svc.project_usage(p, **scope)).subjects
            if start is None
            else _window_contributors(jobs, total.workloads, leases)
        )
        doc.update(
            top_contributors=[r.model_dump(mode="json", exclude={"org_id", "project_id"}) for r in subjects[:10]],
            other_contributors=max(0, len(subjects) - 10),
        )
    context = ("spend", p.subject, org, project, wid or "", window, group_by, period_id or "")
    return _page(doc, groups, context, limit, cursor)
