# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.server.service._control_plane import shared as s
from eyvan.server.service.pricing_resolver import has_capacity_price
from eyvan.server.service.reservation_calendar import holds_cell

_CROSS_ZONE_IGNORED_LABELS = frozenset(
    {
        s.cap_plan.POOL_ALTERNATES_LABEL,
        s.cap_plan.POOL_ALTERNATE_TEMPLATES_LABEL,
        s.cap_plan.POOL_LABEL,
        s.cap_plan.POOL_TEMPLATE_LABEL,
    }
)
_BUDGET_STATUS_FIELDS = set(s.rec.BudgetStatus.model_fields) & set(s.rec.BudgetRecord.model_fields)


class EstimatesMixin:
    """Transactional cost estimate, queue trend, and budget status operations."""

    async def estimate_workload(
        self, principal: s.Principal, *, org_id: str, project_id: str, spec: s.WorkloadDefinition
    ) -> s.rec.WorkloadEstimate:
        """Estimate what one workload would cost from declared pool rates before submission."""
        self._auth(principal, s.Permission.READ, org_id, project_id)
        async with self.repository.transaction() as tx:
            return await self._estimate_in_transaction(tx, principal, org_id, project_id, spec)

    async def _estimate_in_transaction(
        self,
        tx: s.RepositorySession,
        principal: s.Principal,
        org_id: str,
        project_id: str,
        spec: s.WorkloadDefinition,
        *,
        lock_pricing: bool = False,
    ) -> s.rec.WorkloadEstimate:
        budget = await tx.get_budget(org_id, project_id)
        if lock_pricing:
            # Follow capacity admission's budget -> declaration lock order.
            # A new pool can change the highest matching rate just like an edit.
            await self._lock_capacity_declaration(tx)
        pools = await self._visible_capacity(tx, principal, org_id, project_id)
        if budget is not None:
            budget = self._rolled_budget(budget, s.utcnow())
        hours = spec.estimated_duration_seconds / 3_600
        candidates = []
        unpriced = []
        pinned = s.cap_plan.candidate_pool_templates(spec.required_labels)
        labels = {k: v for k, v in spec.required_labels.items() if not pinned or k not in _CROSS_ZONE_IGNORED_LABELS}
        for pool in pools:
            if not pool.enabled or not self._pool_admits_spec(pool, spec):
                continue
            if pinned and (pool.id not in pinned or pinned[pool.id] not in (None, pool.template_fingerprint)):
                continue
            try:
                template = pool.make_cell(f"estimate-{pool.id}", worker_count=spec.worker_count)
            except ValueError:
                continue
            # Scheduler-owned labels (fleet, worker count) exist on cells, not the raw pool.
            if any(template.labels.get(k) != v for k, v in labels.items()):
                continue
            hourly = s.costing.cost_for_hours(template.hourly_cost(), spec.cell_group_count)
            priced = has_capacity_price(template)
            if not priced:
                unpriced.append(pool.id)
            candidates.append(
                s.rec.PoolEstimate(
                    pool_id=pool.id,
                    accelerator_type=pool.accelerator_type,
                    capacity_class=str(pool.capacity_class),
                    region=pool.region,
                    zone=pool.zone,
                    cells=spec.cell_group_count,
                    hourly_cost=hourly,
                    estimated_cost=s.costing.cost_for_hours(hourly, hours),
                    price_source=f"pool:{pool.id}" if priced else None,
                )
            )
        candidates.sort(key=lambda e: (e.estimated_cost, e.pool_id))
        blocked = (
            tuple(e.pool_id for e in candidates if e.estimated_cost > max(0.0, budget.limit - budget.spent))
            if budget is not None and budget.hard_limit
            else ()
        )
        return s.rec.WorkloadEstimate(
            org_id=org_id,
            project_id=project_id,
            estimated_duration_seconds=spec.estimated_duration_seconds,
            candidates=tuple(candidates),
            budget_limit=None if budget is None else budget.limit,
            budget_spent=None if budget is None else budget.spent,
            budget_hard_limit=True if budget is None else budget.hard_limit,
            budget_blocked_pool_ids=blocked,
            unpriced_pool_ids=tuple(sorted(unpriced)),
        )

    @staticmethod
    def _pool_admits_spec(pool: s.rec.CapacityPoolRecord, spec: s.WorkloadDefinition) -> bool:
        if (
            (spec.required_executor is not None and pool.executor != spec.required_executor)
            or (spec.worker_count > 1 and not pool.hosts_multi_worker_cells)
            or (spec.accelerator_type and pool.accelerator_type != spec.accelerator_type)
            or pool.capacity_class not in spec.capacity_class_portfolio
            or (spec.allowed_accelerator_types and pool.accelerator_type not in spec.allowed_accelerator_types)
            or (spec.allowed_regions and pool.region not in spec.allowed_regions)
            or (spec.allowed_zones and pool.zone not in spec.allowed_zones)
            or (spec.provider and pool.provider != spec.provider)
        ):
            return False
        cross_zone = bool(spec.required_labels.get(s.cap_plan.POOL_ALTERNATES_LABEL))
        return not spec.region or pool.region == spec.region or cross_zone

    async def capacity_availability(
        self, principal: s.Principal, *, org_id: str, project_id: str
    ) -> s.rec.CapacityAvailability:
        """Report free cells in each pool this project can use, and the project's own waiting workloads."""
        self._auth(principal, s.Permission.SUBMIT, org_id, project_id)
        can_read = self.authorizer.allows(principal, s.Permission.READ, org_id=org_id, project_id=project_id)
        now = s.utcnow()
        async with self._read_session() as tx:
            visible = await self._visible_capacity(tx, principal, org_id, project_id)
            pools = [p for p in visible if p.enabled and p.max_cells > 0]
            cells = await tx.list_cells(state=s.CellState.READY)
            leases = await tx.list_leases(states=s.ACTIVE_LEASE_STATES)
            reservations = await tx.list_cell_reservations()
            pending = (
                await tx.list_workloads(org_id=org_id, project_id=project_id, state=s.WorkloadState.PENDING)
                if can_read
                else None
            )
        booked = {cid for row in reservations if holds_cell(row, now) for cid in row.cell_ids}
        free = s.cap_plan.ready_free_cells(pools, [c for c in cells if c.id not in booked], leases, now=now)
        waiting = None
        if pending is not None:
            counts = s.cap_plan.waiting_by_hardware(pools, pending)
            hardware = sorted({(p.fleet_name, p.accelerator_type or p.node_type) for p in pools})
            waiting = tuple(
                s.rec.WaitingHardware(fleet=fleet, accelerator_type=shape, workloads=counts[(fleet, shape)])
                for fleet, shape in hardware
            )
        return s.rec.CapacityAvailability(
            observed_at=now,
            pools=tuple(s.rec.PoolFreeCells(pool=p.id, free_cells=dict(free[p.id])) for p in pools),
            waiting=waiting,
        )

    async def queue_trend(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        window_s: float = 86_400.0,
        buckets: int = 24,
        now: s.datetime | None = None,
    ) -> s.rec.QueueTrend:
        """Report submitted-vs-admitted counts over recent wall-clock time buckets."""
        self._auth(principal, s.Permission.READ, org_id, project_id)
        if not s.math.isfinite(window_s) or not s.QUEUE_TREND_MIN_WINDOW_S <= window_s <= s.QUEUE_TREND_MAX_WINDOW_S:
            raise s.InputError(
                "queue trend window must be finite and between "
                f"{s.QUEUE_TREND_MIN_WINDOW_S:g} and {s.QUEUE_TREND_MAX_WINDOW_S:g} seconds"
            )
        if not 1 <= buckets <= s.QUEUE_TREND_MAX_BUCKETS:
            raise s.InputError(f"queue trend requires between 1 and {s.QUEUE_TREND_MAX_BUCKETS} buckets")
        moment = now or s.utcnow()
        start = moment - s.timedelta(seconds=window_s)
        width = window_s / buckets
        submitted = [0] * buckets
        admitted = [0] * buckets
        async with self._read_session() as tx:
            events = await tx.list_events(
                org_id=org_id,
                project_id=project_id,
                entity_type="workload",
                occurred_at_or_after=start,
                occurred_before=moment,
                newest_first=True,
                limit=s._QUEUE_TREND_MAX_EVENTS + 1,
            )
        if len(events) > s._QUEUE_TREND_MAX_EVENTS:
            raise s.InputError(
                f"queue trend is incomplete: the requested window contains more than {s._QUEUE_TREND_MAX_EVENTS} "
                "workload events; request a shorter window"
            )
        for event in events:
            idx = min(buckets - 1, int((event.timestamp - start).total_seconds() / width))
            if event.action == "workload.submitted":
                submitted[idx] += 1
            elif event.new_state == s.WorkloadState.ADMITTED.value:
                admitted[idx] += 1
        points = tuple(
            s.rec.QueueTrendPoint(
                started_at=start + s.timedelta(seconds=width * i), submitted=submitted[i], admitted=admitted[i]
            )
            for i in range(buckets)
        )
        return s.rec.QueueTrend(observed_at=moment, bucket_seconds=width, points=points)

    async def budget_status(
        self, principal: s.Principal, *, org_id: str, project_id: str, now: s.datetime | None = None
    ) -> s.rec.BudgetStatus:
        """Report one budget's window and its pessimistic projected end-of-period spend."""
        self._auth(principal, s.Permission.READ, org_id, project_id)
        moment = now or s.utcnow()
        async with self._read_session() as tx:
            if (budget := await tx.get_budget(org_id, project_id)) is None:
                raise s.NotFoundError(f"budget for {org_id}/{project_id} was not found")
            budget = self._rolled_budget(budget, moment)
            leases = [
                ls
                for ls in await tx.list_leases(org_id=org_id, project_id=project_id)
                if ls.state in s.ACTIVE_LEASE_STATES
            ]
        length = self._period_seconds(budget.period)
        started = budget.period_started_at
        ends_at = None if length is None or started is None else started + s.timedelta(seconds=length)
        forecast = None
        if ends_at is not None:
            rate = s.costing.total(*(ls.hourly_cost for ls in leases))
            rem_h = max(0.0, (ends_at - moment).total_seconds()) / 3_600
            forecast = s.costing.total(budget.spent, s.costing.cost_for_hours(rate, rem_h))
        return s.rec.BudgetStatus(
            **budget.model_dump(include=_BUDGET_STATUS_FIELDS), period_ends_at=ends_at, forecast=forecast
        )
