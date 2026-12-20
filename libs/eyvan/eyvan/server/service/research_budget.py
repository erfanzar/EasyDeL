# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reconcile research commitments from the plan and the workload lease ledger each tick."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from eyvan import records as rec
from eyvan.domain import costing
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service._research_helpers import (
    ObservedResearchWorkload,
    aware_utc,
    lease_chip_hours,
    research_budget_breach,
)
from eyvan.server.service.errors import InputError
from eyvan.server.service.state import ACTIVE_LEASE_STATES, TERMINAL_WORKLOAD_STATES


class AdmissionDeferred(Exception):
    """Outstanding reservations could release enough room for this job."""


def estimated_chip_hours(spec: rec.WorkloadDefinition) -> float:
    resources = spec.resources_per_cell
    return (resources.tpu + resources.gpu) * spec.cell_group_count * spec.estimated_duration_seconds / 3600


def _landed_lease(
    lease: rec.LeaseRecord, spec: rec.WorkloadDefinition, widths: Mapping[tuple[str, int], int]
) -> rec.LeaseRecord:
    """Expand a per-worker gang to this lease's physical allocation, not the entire elastic group."""
    if spec.worker_resource_scope is not rec.WorkerResourceScope.PER_WORKER:
        return lease
    gang = lease.resources
    workers = spec.worker_count
    if spec.placement is rec.PlacementMode.ELASTIC:
        reserved = lease.resource_hours_reserved
        chips = (gang.per_replica.gpu + gang.per_replica.tpu) * gang.replicas
        if chips and (reserved.gpu or reserved.tpu):
            # Scheduler reservations freeze each member's landed chip count times
            # the estimated duration, even if its cell has since been replaced.
            workers = round((reserved.gpu + reserved.tpu) * 3600 / (spec.estimated_duration_seconds * chips))
        else:
            workers = widths.get((lease.cell_id, lease.cell_generation), 1)
    if workers <= 1:
        return lease
    # Scale the held-time floor only. Settled totals already cover every worker.
    return lease.model_copy(update={"resources": gang.model_copy(update={"replicas": gang.replicas * workers})})


def quoted_cost(estimate: rec.WorkloadEstimate) -> float | None:
    """Scheduling isn't pinned to the cheapest quote. Require coverage of every matching pool."""
    if estimate.unpriced_pool_ids or any(not c.price_source or c.estimated_cost <= 0 for c in estimate.candidates):
        return None
    return max((c.estimated_cost for c in estimate.candidates), default=None)


@dataclass(slots=True)
class ResearchAccounting:
    observed: dict[str, ObservedResearchWorkload] = field(default_factory=dict)
    spent: rec.ResearchSpend = field(default_factory=rec.ResearchSpend)
    # Active charges are part of the outstanding cost reservation until the lease settles.
    active_cost_usd: float = 0
    unsettled: bool = False

    @classmethod
    async def observe(
        cls, tx: RepositorySession, plan: rec.ResearchPlanRecord, now: datetime | Callable[[], datetime]
    ) -> ResearchAccounting:
        ledger = {}
        widths: dict[tuple[str, int], int] = {}
        for item in plan.submitted:
            if (wid := item.workload_id) is None or wid in ledger:
                continue
            workload = await tx.get_workload(wid)
            leases = await tx.list_leases(workload_id=wid)
            spec = rec.WorkloadDefinition.model_validate(plan.jobs[item.job_index].spec)
            if spec.placement is rec.PlacementMode.ELASTIC:
                for lease in leases:
                    reserved = lease.resource_hours_reserved
                    key = (lease.cell_id, lease.cell_generation)
                    if reserved.gpu or reserved.tpu or key in widths:
                        continue
                    cell = await tx.get_cell(lease.cell_id)
                    if cell is not None and cell.generation == lease.cell_generation:
                        widths[key] = cell.worker_count
            ledger[wid] = (workload, spec, item.estimated_cost_usd, leases)
        # Every active lease accrues through the last ledger read, including the
        # first workload when a later lookup is slow. Explicit ticks stay fixed.
        observed_at = aware_utc(now() if callable(now) else now)
        result = cls()
        for wid, (workload, spec, quote, leases) in ledger.items():
            result.record(wid, workload, spec, quote, leases, observed_at, widths=widths)
        # Never refund already recorded usage if old leases disappear from the read view.
        result.spent = result.spent.model_copy(
            update={
                "chip_hours": max(result.spent.chip_hours, plan.spent.chip_hours),
                "settled_cost_usd": max(result.spent.settled_cost_usd, plan.spent.settled_cost_usd),
                "rounds": plan.spent.rounds,
            }
        )
        return result

    async def refresh(self, tx: RepositorySession, plan: rec.ResearchPlanRecord, clock: Callable[[], datetime]) -> None:
        """Replace the tick's ledger, including when a fresh check prevents admission."""
        latest = await self.observe(tx, plan, clock)
        self.observed = latest.observed
        self.spent = latest.spent
        self.active_cost_usd = latest.active_cost_usd
        self.unsettled = latest.unsettled

    def record(
        self,
        wid: str,
        workload: rec.WorkloadRecord | None,
        spec: rec.WorkloadDefinition,
        quote: float | None,
        leases: Sequence[rec.LeaseRecord],
        now: datetime,
        *,
        widths: Mapping[tuple[str, int], int] | None = None,
    ) -> None:
        if widths is None:
            widths = {}
        measured = sum(lease_chip_hours(_landed_lease(lease, spec, widths), now) for lease in leases)
        self.observed[wid] = ObservedResearchWorkload(workload, measured)
        settled = costing.total(*(lease.settled_cost for lease in leases))
        pending = workload is None or workload.state not in TERMINAL_WORKLOAD_STATES
        outstanding = remaining = 0.0
        covered = quote is not None
        if pending:
            remaining = max(0.0, estimated_chip_hours(spec) - measured)
            outstanding = max(0.0, costing.total(quote or 0, -settled))
        live = 0.0
        for lease in leases:
            if lease.settled_at is not None or lease.state not in ACTIVE_LEASE_STATES:
                continue
            self.unsettled = True
            hours = max(0.0, (now - aware_utc(lease.created_at)).total_seconds()) / 3600
            accrued = costing.cost_for_hours(lease.hourly_cost, hours)
            self.active_cost_usd = costing.total(self.active_cost_usd, accrued)
            live = costing.total(live, max(lease.reserved_cost, accrued))
            covered = covered and lease.hourly_cost > 0
        prior = self.spent
        self.spent = rec.ResearchSpend(
            jobs_submitted=prior.jobs_submitted + 1,
            rounds=prior.rounds,
            chip_hours=prior.chip_hours + measured,
            reserved_chip_hours=prior.reserved_chip_hours + remaining,
            settled_cost_usd=costing.total(prior.settled_cost_usd, settled),
            reserved_cost_usd=costing.total(prior.reserved_cost_usd, max(outstanding, live)),
            price_coverage_complete=prior.price_coverage_complete and covered,
        )

    def breach(self, plan: rec.ResearchPlanRecord, now: datetime, started_at: datetime) -> tuple[str, str] | None:
        if stop := research_budget_breach(plan, self.spent.chip_hours, now, started_at):
            return stop
        budget = plan.budget
        if budget.max_cost_usd is None:
            return None
        measured = costing.total(self.spent.settled_cost_usd, self.active_cost_usd)
        if measured >= budget.max_cost_usd:
            return "over_budget", f"cost budget reached: ${measured:g} of ${budget.max_cost_usd:g}"
        if not self.spent.price_coverage_complete:
            return "failed", "cost budget requires matching prices for every submitted job"
        committed = costing.total(self.spent.settled_cost_usd, self.spent.reserved_cost_usd)
        if committed > budget.max_cost_usd:
            return "over_budget", f"cost commitments exceed budget: ${committed:g} of ${budget.max_cost_usd:g}"
        return None

    def check_admission(self, budget: rec.ResearchBudget, spec: rec.WorkloadDefinition, quote: float | None) -> None:
        """Defer for outstanding reservations, but refuse permanently unaffordable jobs."""
        minimum = self.spent.chip_hours + estimated_chip_hours(spec)
        if minimum + self.spent.reserved_chip_hours > budget.max_chip_hours:
            error = AdmissionDeferred if minimum <= budget.max_chip_hours else InputError
            raise error("estimated commitment exceeds chip-hour budget")
        if budget.max_cost_usd is not None:
            if quote is None:
                raise InputError("cost budget requires matching pool prices")
            minimum = costing.total(self.spent.settled_cost_usd, quote)
            if costing.total(minimum, self.spent.reserved_cost_usd) > budget.max_cost_usd:
                error = AdmissionDeferred if minimum <= budget.max_cost_usd else InputError
                raise error("estimated commitment exceeds cost budget")
