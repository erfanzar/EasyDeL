# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import statistics
from datetime import UTC

from eyvan.server.service._control_plane import shared as s


def _empty_usage_row() -> dict[str, s.tp.Any]:
    return {
        **dict.fromkeys(("workloads", "settled_workloads", "leases", "unpriced_leases"), 0),
        **dict.fromkeys(("accelerator_hours", "running_seconds", "queued_seconds", "settled_cost"), 0.0),
    }


class ReportingMixin:
    """Transactional billing, usage, carbon, warmth, and launch-latency reporting."""

    async def accrue_cell_billing(self, *, now: s.datetime | None = None) -> s.rec.CellBillingAccrual:
        """Advance every billable cell's elapsed clock and accrue idle time."""
        moment = now or s.utcnow()
        counted = 0
        accrued_s = idle_s = accrued_cost = idle_cost = 0.0
        async with self.repository.transaction() as tx:
            leased = {ls.cell_id for ls in await tx.list_leases() if ls.state in s.ACTIVE_LEASE_STATES}
            for cell in await tx.list_cells():
                if cell.state not in s.rec.BILLABLE_CELL_STATES:
                    if cell.billing_started_at is not None:
                        await tx.put_cell(
                            cell.model_copy(update={"billing_started_at": None, "billing_ticked_at": None})
                        )
                    continue
                if cell.billing_started_at is None:
                    await tx.put_cell(
                        cell.model_copy(update={"billing_started_at": moment, "billing_ticked_at": moment})
                    )
                    continue
                if not (
                    elapsed := max(0.0, (moment - (cell.billing_ticked_at or cell.billing_started_at)).total_seconds())
                ):
                    continue
                idle = cell.id not in leased
                cost = s.costing.cost_for_hours(cell.hourly_cost(), elapsed / 3_600)
                upd = {
                    "billing_ticked_at": moment,
                    "billed_seconds": s.costing.total(cell.billed_seconds, elapsed),
                    "idle_seconds": s.costing.total(cell.idle_seconds, elapsed if idle else 0.0),
                }
                await tx.put_cell(cell.model_copy(update=upd))
                counted += 1
                accrued_s += elapsed
                accrued_cost = s.costing.total(accrued_cost, cost)
                if idle:
                    idle_s += elapsed
                    idle_cost = s.costing.total(idle_cost, cost)
        return s.rec.CellBillingAccrual(
            cells=counted, accrued_seconds=accrued_s, idle_seconds=idle_s, accrued_cost=accrued_cost, idle_cost=idle_cost
        )

    async def carbon_report(self, principal: s.Principal, *, now: s.datetime | None = None) -> s.rec.CarbonReport:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        moment = now or s.utcnow()
        async with self._read_session() as tx:
            pools = await tx.list_capacity_pools()
        regions = tuple(
            s.rec.RegionCarbon(region=r, reason=rd.reason.value, detail=rd.detail)
            if isinstance((rd := s.fresh_reading(self.carbon.read(r), now=moment)), s.CarbonUnavailable)
            else s.rec.RegionCarbon(
                region=r, intensity=rd.grams_co2e_per_kwh, source=rd.source, observed_at=rd.observed_at
            )
            for r in sorted({p.region for p in pools if p.region})
        )
        return s.rec.CarbonReport(observed_at=moment, regions=regions)

    async def project_usage(
        self, principal: s.Principal, *, org_id: str, project_id: str, since: s.datetime | None = None
    ) -> s.rec.ProjectUsageReport:
        self._auth(principal, s.Permission.READ, org_id, project_id)
        if since is not None and since.utcoffset() is None:
            since = since.replace(tzinfo=UTC)
        async with self._read_session() as tx:
            workloads = await tx.list_workloads(org_id=org_id, project_id=project_id)
            leases = await tx.list_leases(org_id=org_id, project_id=project_id)
        by_id = {w.id: w for w in workloads}
        totals = {}
        seen = {}
        for w in workloads:
            if since is not None and w.created_at < since:
                continue
            row = totals.setdefault(w.created_by, _empty_usage_row())
            row["workloads"] += 1
            row["settled_workloads"] += int(w.state in s.TERMINAL_WORKLOAD_STATES)
            st = seen.setdefault(w.created_by, {})
            st["first"] = min(st.get("first", w.created_at), w.created_at)
            st["last"] = max(st.get("last", w.created_at), w.created_at)
        for ls in leases:
            if (w := by_id.get(ls.workload_id)) is None or (since is not None and w.created_at < since):
                continue
            row = totals.setdefault(w.created_by, _empty_usage_row())
            row["leases"] += 1
            row["accelerator_hours"] += sum((ls.accelerator_hours_settled or {}).values())
            row["running_seconds"] += ls.running_seconds or 0.0
            row["queued_seconds"] += ls.queued_seconds or 0.0
            row["unpriced_leases"] += int(
                ls.settled_cost is None or (ls.settled_cost == 0 and (ls.hourly_cost or 0) == 0)
            )
            row["settled_cost"] += ls.settled_cost or 0.0
        records = [
            s.rec.SubjectUsageRecord(
                subject=subj,
                org_id=org_id,
                project_id=project_id,
                **row,
                first_submitted_at=seen.get(subj, {}).get("first"),
                last_submitted_at=seen.get(subj, {}).get("last"),
            )
            for subj, row in totals.items()
        ]
        records.sort(key=lambda r: (-r.settled_cost, -r.accelerator_hours, r.subject))
        return s.rec.ProjectUsageReport(
            org_id=org_id, project_id=project_id, observed_at=s.utcnow(), subjects=tuple(records)
        )

    async def warmth_report(self, principal: s.Principal, *, now: s.datetime | None = None) -> s.rec.WarmthReport:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        moment = now or s.utcnow()
        async with self._read_session() as tx:
            pools = await tx.list_capacity_pools()
            cells = await tx.list_cells()
            leased = {ls.cell_id for ls in await tx.list_leases() if ls.state in s.ACTIVE_LEASE_STATES}
        warmth = []
        for pool in sorted(pools, key=lambda p: p.id):
            supplying = [
                c
                for c in cells
                if c.pool_id == pool.id
                and c.state is not s.CellState.DELETED
                and s.cap_plan.cell_provides_pool_supply(c, pool, moment)
            ]
            floor = pool.warm_floor(moment)
            reserved = sorted(supplying, key=lambda c: c.state is not s.CellState.READY)[: max(floor, 0)]
            warm = [c for c in reserved if c.state is s.CellState.READY]
            warmth.append(
                s.rec.PoolWarmth(
                    pool_id=pool.id,
                    floor=floor,
                    window_active=any(w.covers(moment) for w in pool.warm_windows),
                    warm_cells=len(warm),
                    provisioning_cells=len(reserved) - len(warm),
                    warm_idle_cells=sum(1 for c in warm if c.id not in leased),
                    hourly_cost=s.costing.total(*(c.hourly_cost() for c in warm)),
                )
            )
        return s.rec.WarmthReport(observed_at=moment, pools=tuple(warmth))

    async def launch_latency_report(
        self, principal: s.Principal, *, now: s.datetime | None = None
    ) -> s.rec.LaunchLatencyReport:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        moment = now or s.utcnow()
        async with self._read_session() as tx:
            pools = await tx.list_capacity_pools()
            cells = await tx.list_cells()
        by_pool: dict[str, list[s.CellRecord]] = {}
        for c in cells:
            if c.pool_id is not None and c.state is not s.CellState.DELETED:
                by_pool.setdefault(c.pool_id, []).append(c)
        entries = []
        for p in sorted(pools, key=lambda p: p.id):
            members = by_pool.get(p.id, [])
            samples = sorted(lat for c in members for lat in c.availability.provision_latencies_s)
            cooling = sum(1 for c in members if c.availability.cooldown_until and c.availability.cooldown_until > moment)
            entries.append(
                s.rec.PoolLaunchLatency(
                    pool_id=p.id,
                    accelerator_type=p.accelerator_type,
                    p95_seconds=s.p95_latency(samples),
                    median_seconds=statistics.median(samples) if samples else None,
                    slowest_seconds=samples[-1] if samples else None,
                    samples=len(samples),
                    cells_in_cooldown=cooling,
                )
            )
        return s.rec.LaunchLatencyReport(observed_at=moment, pools=tuple(entries))

    async def cell_billing_report(
        self, principal: s.Principal, *, pool_id: str | None = None
    ) -> s.rec.CellBillingReport:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self._read_session() as tx:
            cells = [c for c in await tx.list_cells() if pool_id is None or c.pool_id == pool_id]

        def _cost(attr: str) -> float:
            return s.costing.total(*(s.costing.cost_for_hours(c.hourly_cost(), getattr(c, attr) / 3_600) for c in cells))

        return s.rec.CellBillingReport(
            pool_id=pool_id,
            cells=len(cells),
            billed_seconds=sum(c.billed_seconds for c in cells),
            idle_seconds=sum(c.idle_seconds for c in cells),
            accrued_cost=_cost("billed_seconds"),
            idle_cost=_cost("idle_seconds"),
            unpriced_cells=sum(1 for c in cells if not c.unit_prices),
        )
