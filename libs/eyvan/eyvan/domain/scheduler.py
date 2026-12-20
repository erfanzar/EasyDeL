# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Deterministic, side-effect-free Eyvan scheduling policy."""

from __future__ import annotations

import hashlib
import heapq
import typing as tp
from dataclasses import dataclass
from decimal import Decimal

from .models import (
    Budget,
    CapacityCell,
    CapacityLease,
    CellInfeasibility,
    IdentityScope,
    Infeasibility,
    InfeasibilityCode,
    PlacementDecision,
    PlacementMode,
    PlacementScore,
    PreemptionActionKind,
    PreemptionPlan,
    PreemptionVictim,
    PriorityBand,
    Quota,
    ResourceVector,
    SchedulingResult,
    WorkerResourceScope,
    WorkloadIdentity,
    WorkloadSpec,
)
from .tpu_chips import pick_chips

_EMPTY = ResourceVector()
_ZERO = Decimal(0)
_SECONDS_PER_HOUR = Decimal(3600)
_UNPRICED_CELL_MSG = (
    "cell declares no unit prices at all, so its cost is unknown; "
    "a hard budget cannot be enforced against unknown prices"
)
_ALL_UNPRICED_MSG = (
    "every feasible cell lacks declared prices entirely, so costs are unknown; "
    "hard budgets cannot be enforced against unknown prices"
)

_PreemptionSortKey: tp.TypeAlias = tuple[int, int, int, int, int, bool, Decimal, int, int, Decimal, tuple[str, ...], str]
_VictimSortKey: tp.TypeAlias = tuple[int, int, Decimal, int, Decimal, str]
_HeapEntry: tp.TypeAlias = tuple[Decimal, str, str, str, int, IdentityScope]
_WorkloadEntry: tp.TypeAlias = tuple[int, str, int, WorkloadSpec]
_GroupCandidate: tp.TypeAlias = tuple[CapacityCell, Decimal, Decimal, ResourceVector, PlacementScore]


def _scope_key(s: IdentityScope) -> tuple[str, str | None, str | None]:
    return (s.tenant_id, s.project_id, s.principal_id)


class _LeaseAccounting:
    """Incremental indexes over the scheduler's active lease snapshot."""

    def __init__(self, leases: tp.Iterable[CapacityLease], *, track_budgets: bool) -> None:
        self._leases_by_id: dict[str, CapacityLease] = {}
        self._leases_by_cell: dict[str, dict[str, CapacityLease]] = {}
        self._leases_by_workload: dict[str, dict[str, CapacityLease]] = {}
        self._usage_by_scope: dict[IdentityScope, ResourceVector] = {}
        self._usage_by_cell: dict[str, ResourceVector] = {}
        self._reserved_cost_by_scope: dict[IdentityScope, Decimal] = {}
        self._resource_hours_by_scope: dict[IdentityScope, ResourceVector] = {}
        self._track_budgets = track_budgets
        for lease in leases:
            self.add(lease)

    def add(self, lease: CapacityLease) -> None:
        self._leases_by_id[lease.lease_id] = lease
        self._leases_by_cell.setdefault(lease.cell_id, {})[lease.lease_id] = lease
        self._leases_by_workload.setdefault(lease.workload_id, {})[lease.lease_id] = lease
        self._usage_by_cell[lease.cell_id] = self._usage_by_cell.get(lease.cell_id, _EMPTY) + lease.resources
        for scope in lease.identity.scopes:
            self._usage_by_scope[scope] = self._usage_by_scope.get(scope, _EMPTY) + lease.resources
            if self._track_budgets:
                self._reserved_cost_by_scope[scope] = (
                    self._reserved_cost_by_scope.get(scope, _ZERO) + lease.reserved_cost
                )
                self._resource_hours_by_scope[scope] = (
                    self._resource_hours_by_scope.get(scope, _EMPTY) + lease.resource_hours_reserved
                )

    def usage(self, scope: IdentityScope) -> ResourceVector:
        return self._usage_by_scope.get(scope, _EMPTY)

    def reserved_cost(self, scope: IdentityScope) -> Decimal:
        return self._reserved_cost_by_scope.get(scope, _ZERO)

    def resource_hours(self, scope: IdentityScope) -> ResourceVector:
        return self._resource_hours_by_scope.get(scope, _EMPTY)

    def remaining(self, cell: CapacityCell) -> ResourceVector:
        used = self._usage_by_cell.get(cell.cell_id)
        if used is None:
            return cell.capacity
        cmap = cell.capacity._map
        umap = used._map
        rem = {
            k: (d if (d := cap - umap[k]) > _ZERO else _ZERO) if k in umap else cap for k, cap in cell.capacity._items
        }
        for k in umap:
            if k not in cmap:
                rem[k] = _ZERO
        return ResourceVector._from_map(rem)

    def has_leases(self, cell_id: str) -> bool:
        return bool(self._leases_by_cell.get(cell_id))

    def leases_for_workload(self, workload_id: str) -> tuple[CapacityLease, ...]:
        return tuple(self._leases_by_workload.get(workload_id, {}).values())

    def leases_for_cell(self, cell_id: str) -> tp.ValuesView[CapacityLease]:
        return self._leases_by_cell.get(cell_id, {}).values()


class _HierarchicalDRFQueue:
    """Incremental tenant/project/principal DRF queue with lazy heap updates."""

    def __init__(self, workloads: tp.Iterable[WorkloadSpec], share: tp.Callable[[IdentityScope], Decimal]) -> None:
        self._share = share
        self._workloads: dict[IdentityScope, list[_WorkloadEntry]] = {}
        self._parent: dict[IdentityScope, IdentityScope | None] = {}
        self._active_children: dict[IdentityScope | None, set[IdentityScope]] = {}
        self._heaps: dict[IdentityScope | None, list[_HeapEntry]] = {}
        self._versions: dict[IdentityScope, int] = {}
        self._next_version = 0

        for w in workloads:
            tenant, project, principal = w.identity.scopes
            self._parent[tenant] = None
            self._parent[project] = tenant
            self._parent[principal] = project
            self._active_children.setdefault(None, set()).add(tenant)
            self._active_children.setdefault(tenant, set()).add(project)
            self._active_children.setdefault(project, set()).add(principal)
            self._workloads.setdefault(principal, []).append((w.queue_position, w.workload_id, w.attempt, w))

        for wl_heap in self._workloads.values():
            heapq.heapify(wl_heap)
        for scope in self._parent:
            self._push(scope)

    def __bool__(self) -> bool:
        return bool(self._active_children.get(None))

    def pop(self) -> WorkloadSpec:
        principal = self._peek_child(self._peek_child(self._peek_child(None)))
        workload = heapq.heappop(self._workloads[principal])[3]
        if not self._workloads[principal]:
            self._deactivate(principal)
        return workload

    def refresh_identities(self, identities: tp.Iterable[WorkloadIdentity]) -> None:
        for scope in {s for identity in identities for s in identity.scopes}:
            if scope in self._versions:
                self._push(scope)

    def _push(self, scope: IdentityScope) -> None:
        self._next_version += 1
        version = self._next_version
        self._versions[scope] = version
        heapq.heappush(
            self._heaps.setdefault(self._parent[scope], []),
            (self._share(scope), scope.tenant_id, scope.project_id or "", scope.principal_id or "", version, scope),
        )

    def _peek_child(self, parent: IdentityScope | None) -> IdentityScope:
        heap = self._heaps[parent]
        while True:
            *_, version, scope = heap[0]
            if self._versions.get(scope) == version:
                return scope
            heapq.heappop(heap)

    def _deactivate(self, scope: IdentityScope) -> None:
        self._versions.pop(scope)
        parent = self._parent[scope]
        siblings = self._active_children[parent]
        siblings.remove(scope)
        if not siblings and parent is not None:
            self._deactivate(parent)


@dataclass(frozen=True, slots=True)
class _PreemptionCandidate:
    plan: PreemptionPlan
    victim_priority_sum: int
    victim_count: int

    @property
    def sort_key(self) -> _PreemptionSortKey:
        s = self.plan.score
        return (
            s.preferred_cell_rank,
            s.preferred_label_misses,
            s.route_priority,
            s.capacity_class_rank,
            s.startup_latency_seconds,
            s.cost_unknown,
            s.estimated_cost,
            self.victim_priority_sum,
            self.victim_count,
            s.fractional_waste,
            tuple(v.lease_id for v in self.plan.victims),
            s.cell_id,
        )


def _fractional_waste(cell: CapacityCell, remaining_before: ResourceVector, requested: ResourceVector) -> Decimal:
    rb_map = remaining_before._map
    req_map = requested._map
    waste = _ZERO
    for name, cap in cell.capacity._items:
        if cap > _ZERO:
            waste += (rb_map.get(name, _ZERO) - req_map.get(name, _ZERO)) / cap
    return waste


class Scheduler:
    """Apply Eyvan's global admission, fairness, and placement policy."""

    def __init__(self, *, currency: str = "USD") -> None:
        if not currency or currency != currency.strip():
            raise ValueError("currency must be a non-empty, trimmed string")
        self._currency = currency.upper()

    def schedule(
        self,
        workloads: tp.Iterable[WorkloadSpec],
        cells: tp.Iterable[CapacityCell],
        *,
        leases: tp.Iterable[CapacityLease] = (),
        quotas: tp.Iterable[Quota] = (),
        budgets: tp.Iterable[Budget] = (),
    ) -> SchedulingResult:
        """Schedule a snapshot of pending workloads."""
        pending = list(workloads)
        cell_list = list(cells)
        active_leases = list(leases)
        quota_list = list(quotas)
        budget_list = list(budgets)
        self._require_unique((c.cell_id for c in cell_list), "cell_id")
        self._require_unique((_scope_key(q.scope) for q in quota_list), "quota scope")
        self._require_unique((_scope_key(b.scope) for b in budget_list), "budget scope")
        cell_by_id = {c.cell_id: c for c in cell_list}
        quota_by_scope = {q.scope: q for q in quota_list}
        budget_by_scope = {b.scope: b for b in budget_list}
        self._validate_snapshot(pending, cell_by_id, active_leases, budget_by_scope)
        accounting = _LeaseAccounting(active_leases, track_budgets=bool(budget_by_scope))

        ordered_cells = sorted(cell_list, key=lambda c: c.cell_id)
        removed_cells: set[str] = set()
        placements: list[PlacementDecision] = []
        preemptions: list[PreemptionPlan] = []
        infeasibilities: list[Infeasibility] = []
        considered_order: list[str] = []
        aggregate_capacity = ResourceVector.total(c.capacity for c in cell_list if c.enabled)
        by_priority: dict[PriorityBand, list[WorkloadSpec]] = {p: [] for p in PriorityBand}
        for w in pending:
            by_priority[w.priority].append(w)

        for priority in sorted(PriorityBand, reverse=True):
            queue = _HierarchicalDRFQueue(
                by_priority[priority],
                lambda s: self._weighted_dominant_share(s, accounting, quota_by_scope, aggregate_capacity),
            )
            while queue:
                workload = queue.pop()
                considered_order.append(workload.workload_id)
                active = (
                    ordered_cells if not removed_cells else [c for c in ordered_cells if c.cell_id not in removed_cells]
                )
                decision = self._schedule_one(workload, active, accounting, quota_by_scope, budget_by_scope)
                if isinstance(decision, PlacementDecision):
                    placements.append(decision)
                    for lease in decision.all_leases:
                        accounting.add(lease)
                    queue.refresh_identities((decision.lease.identity,))
                elif isinstance(decision, PreemptionPlan):
                    preemptions.append(decision)
                    accounting.add(decision.replacement_lease)
                    queue.refresh_identities((decision.replacement_lease.identity,))
                    removed_cells.add(decision.cell_id)
                else:
                    infeasibilities.append(decision)

        return SchedulingResult(tuple(placements), tuple(preemptions), tuple(infeasibilities), tuple(considered_order))

    def _validate_snapshot(
        self,
        workloads: list[WorkloadSpec],
        cell_by_id: dict[str, CapacityCell],
        leases: list[CapacityLease],
        budget_by_scope: dict[IdentityScope, Budget],
    ) -> None:
        self._require_unique((w.workload_id for w in workloads), "workload_id")
        self._require_unique((ls.lease_id for ls in leases), "lease_id")
        if dup := sorted(
            {(w.workload_id, w.attempt) for w in workloads} & {(ls.workload_id, ls.attempt) for ls in leases}
        ):
            raise ValueError(f"pending workload already has an active lease: {dup[0]!r}")
        if unknown := sorted({ls.cell_id for ls in leases} - set(cell_by_id)):
            raise ValueError(f"lease references unknown cell {unknown[0]!r}")
        usage_by_cell: dict[str, ResourceVector] = {}
        for ls in leases:
            usage_by_cell[ls.cell_id] = usage_by_cell.get(ls.cell_id, _EMPTY) + ls.resources
        if over := sorted(cid for cid, used in usage_by_cell.items() if not used.fits_within(cell_by_id[cid].capacity)):
            raise ValueError(f"active leases overcommit cell {over[0]!r}")
        if wrong := sorted({b.currency for b in budget_by_scope.values()} - {self._currency}):
            raise ValueError(f"budget currency {wrong[0]!r} does not match scheduler currency {self._currency!r}")

    @staticmethod
    def _require_unique(values: tp.Iterable[tp.Hashable], field_name: str) -> None:
        seen: set[tp.Hashable] = set()
        for value in values:
            if value in seen:
                raise ValueError(f"duplicate {field_name} {value!r}")
            seen.add(value)

    @staticmethod
    def _weighted_dominant_share(
        scope: IdentityScope,
        accounting: _LeaseAccounting,
        quotas: dict[IdentityScope, Quota],
        aggregate_capacity: ResourceVector,
    ) -> Decimal:
        usage = accounting.usage(scope)
        quota = quotas.get(scope)
        if quota is None:
            return usage.dominant_share(aggregate_capacity)
        denom = aggregate_capacity.as_dict()
        denom.update(quota.limit._map)
        return usage.dominant_share(ResourceVector._from_map(denom)) / quota.weight

    @staticmethod
    def _hard_budgets_for(
        identity: WorkloadIdentity, budgets: dict[IdentityScope, Budget]
    ) -> tuple[tuple[IdentityScope, Budget], ...]:
        if not budgets:
            return ()
        return tuple((s, b) for s in identity.scopes if (b := budgets.get(s)) is not None and b.hard_limit)

    def _schedule_one(
        self,
        workload: WorkloadSpec,
        ordered_cells: list[CapacityCell],
        accounting: _LeaseAccounting,
        quotas: dict[IdentityScope, Quota],
        budgets: dict[IdentityScope, Budget],
    ) -> PlacementDecision | PreemptionPlan | Infeasibility:
        if workload.cell_group_count > 1:
            return self._schedule_cell_group(workload, ordered_cells, accounting, quotas, budgets)
        if workload.placement is PlacementMode.ELASTIC:
            return self._schedule_elastic(workload, ordered_cells, accounting, quotas, budgets)
        if not ordered_cells:
            return Infeasibility(workload.workload_id, InfeasibilityCode.NO_CELLS, "no capacity cells are registered")

        requested = workload.allocation_resources
        quota_failure = self._quota_infeasibility(workload, requested, accounting, quotas)
        static_failures: list[CellInfeasibility] = []
        feasible_cells: list[CapacityCell] = []
        for cell in ordered_cells:
            if (failure := self._static_cell_failure(workload, requested, cell)) is None:
                feasible_cells.append(cell)
            else:
                static_failures.append(failure)
        if not feasible_cells:
            return self._summarize_static_failures(workload, static_failures)

        duration_hours = Decimal(workload.estimated_duration_seconds) / _SECONDS_PER_HOUR
        resource_hours = requested.scale(duration_hours)
        hard_budgets = self._hard_budgets_for(workload.identity, budgets)
        has_hard_budget = bool(hard_budgets)
        hours_ok = True
        cost_checks: list[tuple[Decimal, Decimal]] = []
        for scope, budget in hard_budgets:
            cost_checks.append((budget.spent + accounting.reserved_cost(scope), budget.limit))
            if hours_ok and not (
                budget.accelerator_hours_spent + accounting.resource_hours(scope) + resource_hours
            ).within_limits(budget.accelerator_hour_limits):
                hours_ok = False

        pref_ranks = workload._pref_cell_ranks
        pref_default = len(workload.preferred_cells)
        pref_labels = workload.preferred_labels
        cap_ranks = workload._cap_class_ranks
        best_placement: tuple[PlacementScore, CapacityCell, Decimal, Decimal, ResourceVector, tuple[int, ...]] | None = (
            None
        )
        best_prefix: tuple[int, int, int, int, int, bool, Decimal] | None = None
        dynamic_failures: list[CellInfeasibility] = []
        budget_allowed_cells: list[CapacityCell] = []
        custom_cost = type(self)._cost is not Scheduler._cost

        for cell in feasible_cells:
            if custom_cost:
                hourly_cost, reserved_cost, cell_hours = self._cost(workload, requested, cell)
            else:
                hourly_cost = cell.hourly_cost(requested)
                reserved_cost = hourly_cost * duration_hours
                cell_hours = resource_hours
            if has_hard_budget and not cell.declares_prices:
                dynamic_failures.append(
                    CellInfeasibility(cell.cell_id, InfeasibilityCode.UNPRICED_CELL, _UNPRICED_CELL_MSG)
                )
                continue
            if has_hard_budget and (
                (not self._budget_allows(workload.identity, reserved_cost, cell_hours, accounting, budgets))
                if custom_cost
                else (not hours_ok or any(base + reserved_cost > limit for base, limit in cost_checks))
            ):
                dynamic_failures.append(
                    CellInfeasibility(
                        cell.cell_id,
                        InfeasibilityCode.BUDGET_EXCEEDED,
                        f"reservation cost {reserved_cost} exceeds an ancestor budget",
                    )
                )
                continue
            budget_allowed_cells.append(cell)
            remaining = accounting.remaining(cell)
            busy_reason, chips = self._cell_occupancy(workload, cell, accounting)
            if busy_reason is None and requested.fits_within(remaining) and quota_failure is None:
                prefix = (
                    pref_ranks.get(cell.cell_id, pref_default) if pref_default else 0,
                    sum(cell._labels_map.get(k) != v for k, v in pref_labels) if pref_labels else 0,
                    cell.route_priority,
                    cap_ranks[cell.capacity_class],
                    cell.startup_latency_seconds,
                    not cell.prices_cover(requested),
                    reserved_cost,
                )
                if best_prefix is not None and prefix > best_prefix:
                    continue
                score = PlacementScore(*prefix, _fractional_waste(cell, remaining, requested), cell.cell_id)
                if best_placement is None or score < best_placement[0]:
                    best_placement = (score, cell, hourly_cost, reserved_cost, cell_hours, chips)
                    best_prefix = prefix
            else:
                code = (
                    InfeasibilityCode.QUOTA_EXCEEDED
                    if quota_failure is not None
                    else InfeasibilityCode.INSUFFICIENT_CAPACITY
                )
                msg = (
                    quota_failure.message
                    if quota_failure is not None
                    else busy_reason
                    if busy_reason is not None
                    else f"gang requires {requested.as_dict()}, available {remaining.as_dict()}"
                )
                dynamic_failures.append(CellInfeasibility(cell.cell_id, code, msg))

        if best_placement is not None:
            score, cell, hourly_cost, reserved_cost, cell_hours, chips = best_placement
            return PlacementDecision(
                workload.workload_id,
                self._make_lease(workload, requested, cell, hourly_cost, reserved_cost, cell_hours, tpu_chips=chips),
                score,
            )

        preemption_plans: list[_PreemptionCandidate] = []
        unsafe_preemption = False
        for cell in budget_allowed_cells if workload.may_preempt and workload.tpu_chip_count is None else ():
            candidate, unsafe = self._preemption_candidate(workload, requested, cell, accounting, quotas)
            unsafe_preemption |= unsafe
            if candidate is not None:
                preemption_plans.append(candidate)
        if preemption_plans:
            return min(preemption_plans, key=lambda c: c.sort_key).plan

        if not budget_allowed_cells:
            if dynamic_failures and all(f.code is InfeasibilityCode.UNPRICED_CELL for f in dynamic_failures):
                code = InfeasibilityCode.UNPRICED_CELL
                message = _ALL_UNPRICED_MSG
            else:
                code = InfeasibilityCode.BUDGET_EXCEEDED
                message = "every feasible cell exceeds an ancestor budget"
        elif quota_failure is not None:
            code = InfeasibilityCode.QUOTA_EXCEEDED
            message = quota_failure.message
        elif unsafe_preemption:
            code = InfeasibilityCode.PREEMPTION_UNSAFE
            message = "capacity exists only behind lower-priority leases that cannot be safely preempted"
        else:
            code = InfeasibilityCode.INSUFFICIENT_CAPACITY
            message = "no feasible cell has enough unleased or safely reclaimable capacity for the whole gang"
        return Infeasibility(
            workload.workload_id, code, message, tuple(sorted(dynamic_failures, key=lambda f: f.cell_id))
        )

    def _collect_group_candidates(
        self,
        workload: WorkloadSpec,
        ordered_cells: list[CapacityCell],
        accounting: _LeaseAccounting,
        *,
        duration_hours: Decimal,
        has_hard_budget: bool,
        resources_for: tp.Callable[[CapacityCell], tuple[ResourceVector, ResourceVector]],
        require_worker_count_equality: bool,
        max_worker_count: int | None,
        subject_verb: str,
        unpriced_message: str,
    ) -> tuple[list[_GroupCandidate], list[CellInfeasibility], list[CellInfeasibility]]:
        static_failures: list[CellInfeasibility] = []
        dynamic_failures: list[CellInfeasibility] = []
        candidates: list[_GroupCandidate] = []
        custom_cost = type(self)._cost is not Scheduler._cost
        for cell in ordered_cells:
            per_cell, cell_hours = resources_for(cell)
            failure = self._static_cell_failure(
                workload, per_cell, cell, require_worker_count_equality=require_worker_count_equality
            )
            if failure is not None:
                static_failures.append(failure)
                continue
            if max_worker_count is not None and cell.worker_count > max_worker_count:
                continue
            remaining = accounting.remaining(cell)
            exclusive_busy = cell.exclusive_workloads and accounting.has_leases(cell.cell_id)
            if exclusive_busy or not per_cell.fits_within(remaining):
                dynamic_failures.append(
                    CellInfeasibility(
                        cell.cell_id,
                        InfeasibilityCode.INSUFFICIENT_CAPACITY,
                        "cell permits exactly one active workload"
                        if exclusive_busy
                        else f"{subject_verb} {per_cell.as_dict()}, available {remaining.as_dict()}",
                    )
                )
                continue
            if custom_cost:
                hourly_cost, reserved_cost, cell_hours = self._cost(workload, per_cell, cell)
            else:
                hourly_cost = cell.hourly_cost(per_cell)
                reserved_cost = hourly_cost * duration_hours
            if has_hard_budget and not cell.declares_prices:
                dynamic_failures.append(
                    CellInfeasibility(cell.cell_id, InfeasibilityCode.UNPRICED_CELL, unpriced_message)
                )
                continue
            candidates.append(
                (
                    cell,
                    hourly_cost,
                    reserved_cost,
                    cell_hours,
                    self._placement_score(workload, per_cell, cell, remaining, reserved_cost),
                )
            )
        return candidates, static_failures, dynamic_failures

    def _schedule_elastic(
        self,
        workload: WorkloadSpec,
        ordered_cells: list[CapacityCell],
        accounting: _LeaseAccounting,
        quotas: dict[IdentityScope, Quota],
        budgets: dict[IdentityScope, Budget],
    ) -> PlacementDecision | Infeasibility:
        if workload.worker_resource_scope is not WorkerResourceScope.PER_WORKER:
            return Infeasibility(
                workload.workload_id,
                InfeasibilityCode.HARD_CONSTRAINT,
                "elastic placement requires a per-worker resource scope; "
                "a gang that encodes a whole atomic cell has no per-worker shape to pack",
            )
        if not ordered_cells:
            return Infeasibility(workload.workload_id, InfeasibilityCode.NO_CELLS, "no capacity cells are registered")

        per_worker = workload.total_resources
        need = workload.worker_count
        duration_hours = Decimal(workload.estimated_duration_seconds) / _SECONDS_PER_HOUR
        quota_failure = self._quota_infeasibility(workload, per_worker.scale(need), accounting, quotas)
        scaled_cache: dict[int, tuple[ResourceVector, ResourceVector]] = {}

        def _elastic_res(cell: CapacityCell) -> tuple[ResourceVector, ResourceVector]:
            w = cell.worker_count
            if (scaled := scaled_cache.get(w)) is None:
                pc = per_worker.scale(w)
                scaled = scaled_cache[w] = (pc, pc.scale(duration_hours))
            return scaled

        candidates, static_failures, dynamic_failures = self._collect_group_candidates(
            workload,
            ordered_cells,
            accounting,
            duration_hours=duration_hours,
            has_hard_budget=bool(self._hard_budgets_for(workload.identity, budgets)),
            resources_for=_elastic_res,
            require_worker_count_equality=False,
            max_worker_count=need,
            subject_verb="packed workers require",
            unpriced_message="cell declares no unit prices at all, so its cost is unknown",
        )
        if quota_failure is not None:
            return quota_failure

        ordered = sorted(candidates, key=lambda item: (-item[0].worker_count, item[4], item[0].cell_id))
        packs: dict[int, tuple[int, ...]] = {0: ()}
        seen_by_width: dict[int, int] = {}
        for index, candidate in enumerate(ordered):
            width = candidate[0].worker_count
            seen = seen_by_width.get(width, 0)
            if seen >= need // width:
                continue
            seen_by_width[width] = seen + 1
            for total, members in tuple(packs.items()):
                combined = total + width
                if combined <= need and (combined not in packs or len(members) + 1 < len(packs[combined])):
                    packs[combined] = (*members, index)
        packed = max(packs)
        selected = [ordered[i] for i in packs[packed]]

        if packed < need:
            if not candidates and static_failures:
                return self._summarize_static_failures(workload, static_failures)
            return Infeasibility(
                workload.workload_id,
                InfeasibilityCode.INSUFFICIENT_CAPACITY,
                f"elastic placement requires {need} workers; "
                f"warm cells cover {packed} and no cell fits the remaining {need - packed}",
                tuple(sorted((*static_failures, *dynamic_failures), key=lambda f: f.cell_id)),
            )

        total_reserved_cost = sum((c[2] for c in selected), _ZERO)
        total_resource_hours = ResourceVector.total(c[3] for c in selected)
        if budgets and not self._budget_allows(
            workload.identity, total_reserved_cost, total_resource_hours, accounting, budgets
        ):
            affordable: dict[tuple[int, int], tuple[Decimal, tuple[int, ...]]] = {(0, 0): (_ZERO, ())}
            for index, candidate in enumerate(ordered):
                w = candidate[0].worker_count
                cand_cost = candidate[2]
                for (total, count), (cost, members) in tuple(affordable.items()):
                    if (combined := total + w) <= need:
                        key = (combined, count + 1)
                        price = cost + cand_cost
                        if key not in affordable or price < affordable[key][0]:
                            affordable[key] = (price, (*members, index))
            for _count, cost, members in sorted(
                (count, cost, members) for (total, count), (cost, members) in affordable.items() if total == need
            ):
                if self._budget_allows(workload.identity, cost, total_resource_hours, accounting, budgets):
                    selected = [ordered[i] for i in members]
                    total_reserved_cost = cost
                    break
            else:
                return Infeasibility(
                    workload.workload_id,
                    InfeasibilityCode.BUDGET_EXCEEDED,
                    f"elastic reservation cost {total_reserved_cost} exceeds an ancestor budget",
                )

        return self._finalize_group_decision(
            workload, selected, total_reserved_cost, resources_for=lambda c: scaled_cache[c.worker_count][0]
        )

    def _schedule_cell_group(
        self,
        workload: WorkloadSpec,
        ordered_cells: list[CapacityCell],
        accounting: _LeaseAccounting,
        quotas: dict[IdentityScope, Quota],
        budgets: dict[IdentityScope, Budget],
    ) -> PlacementDecision | Infeasibility:
        if not ordered_cells:
            return Infeasibility(workload.workload_id, InfeasibilityCode.NO_CELLS, "no capacity cells are registered")

        requested = workload.allocation_resources
        duration_hours = Decimal(workload.estimated_duration_seconds) / _SECONDS_PER_HOUR
        res_pair = (requested, requested.scale(duration_hours))
        quota_failure = self._quota_infeasibility(
            workload, requested.scale(workload.cell_group_count), accounting, quotas
        )
        candidates, static_failures, dynamic_failures = self._collect_group_candidates(
            workload,
            ordered_cells,
            accounting,
            duration_hours=duration_hours,
            has_hard_budget=bool(self._hard_budgets_for(workload.identity, budgets)),
            resources_for=lambda _c: res_pair,
            require_worker_count_equality=True,
            max_worker_count=None,
            subject_verb="pod requires",
            unpriced_message=_UNPRICED_CELL_MSG,
        )
        if quota_failure is not None:
            return quota_failure
        if len(candidates) < workload.cell_group_count:
            if not candidates and static_failures:
                return self._summarize_static_failures(workload, static_failures)
            if (
                not candidates
                and dynamic_failures
                and all(f.code is InfeasibilityCode.UNPRICED_CELL for f in dynamic_failures)
            ):
                return Infeasibility(
                    workload.workload_id,
                    InfeasibilityCode.UNPRICED_CELL,
                    _ALL_UNPRICED_MSG,
                    tuple(sorted(dynamic_failures, key=lambda f: f.cell_id)),
                )
            return Infeasibility(
                workload.workload_id,
                InfeasibilityCode.INSUFFICIENT_CAPACITY,
                f"pod group requires {workload.cell_group_count} distinct cells, "
                f"but only {len(candidates)} are currently free",
                tuple(sorted((*static_failures, *dynamic_failures), key=lambda f: f.cell_id)),
            )

        ordered = sorted(candidates, key=lambda c: c[4])
        selected = ordered[: workload.cell_group_count]
        total_reserved_cost = sum((c[2] for c in selected), _ZERO)
        total_resource_hours = ResourceVector.total(c[3] for c in selected)
        if budgets and not self._budget_allows(
            workload.identity, total_reserved_cost, total_resource_hours, accounting, budgets
        ):
            selected = []
            for index, candidate in enumerate(ordered):
                rem_count = workload.cell_group_count - len(selected) - 1
                completion = heapq.nsmallest(rem_count, ordered[index + 1 :], key=lambda item: item[2])
                if len(completion) < rem_count:
                    break
                completion_cost = sum((item[2] for item in (*selected, candidate, *completion)), _ZERO)
                if self._budget_allows(workload.identity, completion_cost, total_resource_hours, accounting, budgets):
                    selected.append(candidate)
                    if len(selected) == workload.cell_group_count:
                        break
            if len(selected) != workload.cell_group_count:
                return Infeasibility(
                    workload.workload_id,
                    InfeasibilityCode.BUDGET_EXCEEDED,
                    f"pod group reservation cost {total_reserved_cost} exceeds an ancestor budget",
                )
            total_reserved_cost = sum((c[2] for c in selected), _ZERO)

        return self._finalize_group_decision(workload, selected, total_reserved_cost, resources_for=lambda _c: requested)

    def _finalize_group_decision(
        self,
        workload: WorkloadSpec,
        selected: list[_GroupCandidate],
        total_reserved_cost: Decimal,
        *,
        resources_for: tp.Callable[[CapacityCell], ResourceVector],
    ) -> PlacementDecision:
        leases = tuple(
            self._make_lease(workload, resources_for(cell), cell, hourly, reserved, hours)
            for cell, hourly, reserved, hours, _ in selected
        )
        leader = selected[0][4]
        score = PlacementScore(
            leader.preferred_cell_rank,
            leader.preferred_label_misses,
            leader.route_priority,
            leader.capacity_class_rank,
            leader.startup_latency_seconds,
            any(c[4].cost_unknown for c in selected),
            total_reserved_cost,
            sum((c[4].fractional_waste for c in selected), _ZERO),
            leader.cell_id,
        )
        return PlacementDecision(workload.workload_id, leases[0], score, leases[1:])

    @staticmethod
    def _static_cell_failure(
        workload: WorkloadSpec,
        requested: ResourceVector,
        cell: CapacityCell,
        *,
        require_worker_count_equality: bool = True,
    ) -> CellInfeasibility | None:
        cid = cell.cell_id
        C = InfeasibilityCode
        if not cell.enabled:
            return CellInfeasibility(cid, C.HARD_CONSTRAINT, "cell is disabled")
        if workload.tpu_chip_count is not None and (not cell.chip_sharing or cell.chips_per_host is None):
            return CellInfeasibility(
                cid, C.HARD_CONSTRAINT, "cell does not allow TPU chip sharing (set chip_sharing: true on its pool)"
            )
        if require_worker_count_equality and workload.worker_count != cell.worker_count:
            return CellInfeasibility(
                cid,
                C.HARD_CONSTRAINT,
                f"atomic worker count {cell.worker_count} does not match workload worker count {workload.worker_count}",
            )
        if cell.autoscale_request_workload_id is not None and cell.autoscale_request_workload_id != workload.workload_id:
            return CellInfeasibility(cid, C.HARD_CONSTRAINT, "cell is reserved for another autoscale request")
        if workload.runtime is not None and workload.runtime not in cell.runtimes:
            return CellInfeasibility(cid, C.RUNTIME_UNSUPPORTED, f"runtime {workload.runtime!r} is not supported")
        if cell.capacity_class not in workload.allowed_capacity_classes:
            return CellInfeasibility(
                cid, C.CAPACITY_CLASS_MISMATCH, f"capacity class {cell.capacity_class.value!r} is not allowed"
            )

        labels = cell._labels_map
        if workload.required_labels and (missing := [(k, v) for k, v in workload.required_labels if labels.get(k) != v]):
            return CellInfeasibility(cid, C.HARD_CONSTRAINT, f"required labels do not match: {missing!r}")
        if workload.allowed_label_combinations and not any(
            all(labels.get(k) == v for k, v in combo) for combo in workload.allowed_label_combinations
        ):
            return CellInfeasibility(cid, C.HARD_CONSTRAINT, "cell does not match an allowed label combination")
        if workload.allowed_label_values or workload.denied_label_values:
            disallowed = [
                (k, labels.get(k), vals) for k, vals in workload.allowed_label_values if labels.get(k) not in vals
            ]
            denied = [(k, labels.get(k)) for k, vals in workload.denied_label_values if labels.get(k) in vals]
            if disallowed or denied:
                return CellInfeasibility(
                    cid,
                    C.HARD_CONSTRAINT,
                    f"cell violates allowed or denied label policy: allowed={disallowed!r}, denied={denied!r}",
                )

        topology = cell._topology_map
        for gang in workload.gangs:
            if cell.max_gang_replicas is not None and gang.replicas > cell.max_gang_replicas:
                return CellInfeasibility(
                    cid,
                    C.REPLICA_COUNT_UNSUPPORTED,
                    f"gang {gang.gang_id!r} has {gang.replicas} replicas; "
                    f"cell supports at most {cell.max_gang_replicas}",
                )
            if gang.required_topology and (
                mismatch := [(k, v) for k, v in gang.required_topology if topology.get(k) != v]
            ):
                return CellInfeasibility(
                    cid, C.TOPOLOGY_MISMATCH, f"gang {gang.gang_id!r} topology does not match: {mismatch!r}"
                )
            if cell.max_replica_resources is not None and not gang.resources_per_replica.fits_within(
                cell.max_replica_resources
            ):
                return CellInfeasibility(
                    cid,
                    C.REPLICA_TOO_LARGE,
                    f"gang {gang.gang_id!r} has a replica larger than the cell's placement unit",
                )

        if not requested.fits_within(cell.capacity):
            return CellInfeasibility(
                cid, C.INSUFFICIENT_CAPACITY, "the whole gang is larger than the cell's total capacity"
            )
        return None

    @staticmethod
    def _summarize_static_failures(workload: WorkloadSpec, failures: list[CellInfeasibility]) -> Infeasibility:
        codes = {f.code for f in failures}
        code = next(iter(codes)) if len(codes) == 1 else InfeasibilityCode.HARD_CONSTRAINT
        return Infeasibility(
            workload.workload_id, code, "no cell satisfies all hard workload constraints", tuple(failures)
        )

    @staticmethod
    def _quota_infeasibility(
        workload: WorkloadSpec,
        requested: ResourceVector,
        accounting: _LeaseAccounting,
        quotas: dict[IdentityScope, Quota],
        victims: tp.Iterable[CapacityLease] = (),
    ) -> Infeasibility | None:
        if not quotas:
            return None
        victim_list = tuple(victims)
        for scope in workload.identity.scopes:
            if (quota := quotas.get(scope)) is None:
                continue
            reclaimed = (
                ResourceVector.total(ls.resources for ls in victim_list if scope in ls.identity.scopes)
                if victim_list
                else _EMPTY
            )
            projected = accounting.usage(scope) - reclaimed + requested
            if not projected.within_limits(quota.limit):
                return Infeasibility(
                    workload.workload_id,
                    InfeasibilityCode.QUOTA_EXCEEDED,
                    f"projected usage {projected.as_dict()} exceeds quota at {scope!r}",
                )
        return None

    @staticmethod
    def _budget_allows(
        identity: WorkloadIdentity,
        reserved_cost: Decimal,
        resource_hours: ResourceVector,
        accounting: _LeaseAccounting,
        budgets: dict[IdentityScope, Budget],
    ) -> bool:
        for scope in identity.scopes:
            budget = budgets.get(scope)
            if budget is None or not budget.hard_limit:
                continue
            if budget.spent + accounting.reserved_cost(scope) + reserved_cost > budget.limit:
                return False
            if not (budget.accelerator_hours_spent + accounting.resource_hours(scope) + resource_hours).within_limits(
                budget.accelerator_hour_limits
            ):
                return False
        return True

    @staticmethod
    def _cost(
        workload: WorkloadSpec, requested: ResourceVector, cell: CapacityCell
    ) -> tuple[Decimal, Decimal, ResourceVector]:
        hourly = cell.hourly_cost(requested)
        duration_hours = Decimal(workload.estimated_duration_seconds) / _SECONDS_PER_HOUR
        return hourly, hourly * duration_hours, requested.scale(duration_hours)

    @staticmethod
    def _make_lease(
        workload: WorkloadSpec,
        requested: ResourceVector,
        cell: CapacityCell,
        hourly_cost: Decimal,
        reserved_cost: Decimal,
        resource_hours: ResourceVector,
        *,
        tpu_chips: tuple[int, ...] = (),
    ) -> CapacityLease:
        lease_key = f"{workload.workload_id}\0{workload.attempt}\0{workload.generation}\0{cell.cell_id}".encode()
        return CapacityLease(
            f"lease_{hashlib.sha256(lease_key).hexdigest()[:32]}",
            workload.workload_id,
            workload.attempt,
            workload.identity,
            cell.cell_id,
            requested,
            workload.priority,
            hourly_cost,
            reserved_cost,
            resource_hours,
            workload.checkpoint_policy,
            workload.revocable,
            tpu_chips=tpu_chips,
        )

    @staticmethod
    def _cell_occupancy(
        workload: WorkloadSpec, cell: CapacityCell, accounting: _LeaseAccounting
    ) -> tuple[str | None, tuple[int, ...]]:
        if workload.tpu_chip_count is None:
            if cell.exclusive_workloads and accounting.has_leases(cell.cell_id):
                return "cell permits exactly one active workload", ()
            return None, ()
        leases = tuple(accounting.leases_for_cell(cell.cell_id))
        if any(not ls.tpu_chips for ls in leases):
            return "cell is held whole by another workload", ()
        if cell.chips_per_host is None:
            return "cell does not allow TPU chip sharing", ()
        total = int(cell.capacity.get("tpu"))
        used = {chip for ls in leases for chip in ls.tpu_chips}
        chips = pick_chips(
            frozenset(range(total)) - used,
            workload.tpu_chip_count,
            workload.tpu_chip_indexes,
            total_chips=total,
            chips_per_host=cell.chips_per_host,
        )
        if chips is not None:
            return None, chips
        if workload.tpu_chip_indexes is not None:
            return f"TPU chips {sorted(set(workload.tpu_chip_indexes) & used)} are held by another workload", ()
        return f"no host has {workload.tpu_chip_count} free TPU chips", ()

    @staticmethod
    def _placement_score(
        workload: WorkloadSpec,
        requested: ResourceVector,
        cell: CapacityCell,
        remaining_before: ResourceVector,
        estimated_cost: Decimal,
    ) -> PlacementScore:
        pref_default = len(workload.preferred_cells)
        return PlacementScore(
            workload._pref_cell_ranks.get(cell.cell_id, pref_default) if pref_default else 0,
            sum(cell._labels_map.get(k) != v for k, v in workload.preferred_labels) if workload.preferred_labels else 0,
            cell.route_priority,
            workload._cap_class_ranks[cell.capacity_class],
            cell.startup_latency_seconds,
            not cell.prices_cover(requested),
            estimated_cost,
            _fractional_waste(cell, remaining_before, requested),
            cell.cell_id,
        )

    def _preemption_candidate(
        self,
        workload: WorkloadSpec,
        requested: ResourceVector,
        cell: CapacityCell,
        accounting: _LeaseAccounting,
        quotas: dict[IdentityScope, Quota],
    ) -> tuple[_PreemptionCandidate | None, bool]:
        cell_leases = tuple(accounting.leases_for_cell(cell.cell_id))
        exclusive_busy = cell.exclusive_workloads and bool(cell_leases)
        remaining = _EMPTY if exclusive_busy else accounting.remaining(cell)
        deficit = self._deficit(requested, remaining)
        lower_priority = [ls for ls in cell_leases if ls.priority < workload.priority and ls.revocable]
        eligible = sorted(
            (ls for ls in lower_priority if self._victim_eligible(ls, workload.priority)),
            key=lambda ls: self._victim_sort_key(ls, deficit),
        )

        def satisfies(victims: list[CapacityLease], freed: ResourceVector, freed_here: int) -> bool:
            return (
                (not exclusive_busy or freed_here == len(cell_leases))
                and requested.fits_within(remaining + freed)
                and self._quota_infeasibility(workload, requested, accounting, quotas, victims) is None
            )

        reclaimed = _EMPTY
        selected = []
        chosen_ids = set()
        selected_here = 0
        satisfied = False
        for lease in eligible:
            if lease.lease_id in chosen_ids:
                continue
            victims = tuple(s for s in accounting.leases_for_workload(lease.workload_id) if s.attempt == lease.attempt)
            if any(not self._victim_eligible(v, workload.priority) for v in victims):
                continue
            for victim in victims:
                if victim.lease_id not in chosen_ids:
                    chosen_ids.add(victim.lease_id)
                    selected.append(victim)
                    if victim.cell_id == cell.cell_id:
                        reclaimed = reclaimed + victim.resources
                        selected_here += 1
            if satisfies(selected, reclaimed, selected_here):
                satisfied = True
                break

        if not satisfied and not satisfies(selected, reclaimed, selected_here):
            all_reclaimable = ResourceVector.total(ls.resources for ls in lower_priority)
            unsafe = satisfies(lower_priority, all_reclaimable, len(lower_priority)) and len(eligible) < len(
                lower_priority
            )
            return None, unsafe

        victim_actions = tuple(
            PreemptionVictim(
                ls.lease_id,
                ls.workload_id,
                PreemptionActionKind.CHECKPOINT_AND_STOP
                if ls.checkpoint_policy.checkpointable
                else PreemptionActionKind.TERMINATE,
                ls.checkpoint_policy.grace_period_seconds,
            )
            for ls in selected
        )
        hourly_cost, reserved_cost, resource_hours = self._cost(workload, requested, cell)
        replacement = self._make_lease(workload, requested, cell, hourly_cost, reserved_cost, resource_hours)
        score = self._placement_score(workload, requested, cell, remaining + reclaimed, reserved_cost)
        plan = PreemptionPlan(workload.workload_id, cell.cell_id, victim_actions, replacement, score)
        return _PreemptionCandidate(plan, sum(int(ls.priority) for ls in selected), len(selected)), False

    @staticmethod
    def _victim_eligible(lease: CapacityLease, priority: PriorityBand) -> bool:
        return (
            lease.priority < priority
            and lease.revocable
            and (lease.checkpoint_policy.checkpointable or lease.checkpoint_policy.allow_forced_termination)
        )

    @staticmethod
    def _deficit(requested: ResourceVector, available: ResourceVector) -> ResourceVector:
        amap = available._map
        return ResourceVector._from_map(
            {k: (d if (d := qty - amap.get(k, _ZERO)) > _ZERO else _ZERO) for k, qty in requested._items}
        )

    @staticmethod
    def _victim_sort_key(lease: CapacityLease, deficit: ResourceVector) -> _VictimSortKey:
        lmap = lease.resources._map
        coverage = _ZERO
        for name, qty in deficit._items:
            if qty > _ZERO:
                lv = lmap.get(name, _ZERO)
                coverage += (lv if lv < qty else qty) / qty
        return (
            int(lease.priority),
            0 if lease.checkpoint_policy.checkpointable else 1,
            -coverage,
            lease.checkpoint_policy.grace_period_seconds,
            lease.reserved_cost,
            lease.lease_id,
        )
