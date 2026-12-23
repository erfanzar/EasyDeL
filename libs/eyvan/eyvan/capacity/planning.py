# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure worker-unit planning for declarative capacity pools."""

from __future__ import annotations

import heapq
import math
import re
import typing as tp
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime

from eyvan._internal.identifiers import stable_id
from eyvan.capacity import (
    DEFINITIVE_CAPACITY_LOSS_STATUSES,
    EXECUTION_PENDING_CAPACITY_STATUSES,
    QUEUED_CAPACITY_STATUSES,
)
from eyvan.capacity.acquisition_backoff import PoolAcquisitionBackoff, pool_acquisition_backoffs
from eyvan.capacity.drivers.base import CapacityProviderFailureCode, backend_capabilities
from eyvan.domain import Scheduler, SchedulingResult
from eyvan.domain.models import CapacityCell, PlacementMode, PriorityBand, ResourceVector, WorkloadSpec
from eyvan.records import (
    POOL_ALTERNATE_TEMPLATES_LABEL as POOL_ALTERNATE_TEMPLATES_LABEL,
)
from eyvan.records import (
    POOL_ALTERNATES_LABEL as POOL_ALTERNATES_LABEL,
)
from eyvan.records import (
    POOL_LABEL as POOL_LABEL,
)
from eyvan.records import (
    POOL_TEMPLATE_LABEL as POOL_TEMPLATE_LABEL,
)
from eyvan.records import (
    WORKER_COUNT_LABEL,
    CapacityPoolRecord,
    CellRecord,
    CellState,
    LeaseRecord,
    PolicyRecord,
    WorkloadRecord,
    WorkloadState,
    _tpu_node_prefix,
)
from eyvan.records import (
    candidate_pool_templates as candidate_pool_templates,
)
from eyvan.server.service.scheduling import to_core_cell, to_core_workload
from eyvan.server.service.state import ACTIVE_LEASE_STATES

_DEFRAG_MIN_PENDING_SECONDS = 180.0
_CELL_ID_LIMIT = 96
_CELL_EPOCH_CHARS = 6
_SLUG_RE = re.compile(r"[^a-z0-9-]+")
MAX_CONSECUTIVE_ACQUISITION_FAILURES = 5
ACQUISITION_FAILURE_MEMORY_S = 3600.0
_SUPPLY_STATES = frozenset({CellState.READY, CellState.REGISTERING, CellState.UNAVAILABLE})
_ACQUIRING_STATES = frozenset({CellState.REGISTERING, CellState.UNAVAILABLE})
_RECLAIMING_STATES = frozenset({CellState.DRAINING, CellState.DELETING})
_REPLACEMENT_FIELDS = (
    "automatic_org_id",
    "automatic_project_id",
    "automatic_policy_id",
    "provider",
    "capacity_backend",
    "provider_project",
    "region",
    "zone",
    "capacity",
    "accelerator_type",
    "capacity_class",
    "executor",
    "endpoint",
    "pool_id",
    "runtime",
    "worker_count",
)
_TEMPLATE_FIELDS = (
    *_REPLACEMENT_FIELDS,
    "allocatable",
    "unit_prices",
    "labels",
    "topology",
    "max_replica_resources",
    "max_gang_replicas",
)


def _virtual_pool_cell(pool: CapacityPoolRecord, cell_id: str, worker_count: int) -> CellRecord | None:
    if worker_count > min(pool.max_cells, backend_capabilities(pool.capacity_backend).max_workers_per_cell):
        return None
    if worker_count > 1 and not pool.hosts_multi_worker_cells:
        return None
    try:
        return pool.make_cell(cell_id, worker_count=worker_count).model_copy(update={"state": CellState.READY})
    except ValueError:
        return None


def _materialize_from_template(template: CellRecord, cell_id: str, width: int) -> CellRecord:
    if width <= 1:
        return template.model_copy(update={"id": cell_id})
    return template.model_copy(
        update={
            "id": cell_id,
            "provider_options": {**template.provider_options, "node_prefix": _tpu_node_prefix(cell_id)},
        }
    )


def _same_fields(cell: CellRecord, other: CellRecord, fields: tuple[str, ...]) -> bool:
    return all(getattr(cell, name) == getattr(other, name) for name in fields)


def _cell_matches_cached_template(cell: CellRecord, tpl: CellRecord) -> bool:
    if not _same_fields(cell, tpl, _TEMPLATE_FIELDS):
        return False
    expected = (
        tpl.provider_options
        if cell.worker_count <= 1
        else {**tpl.provider_options, "node_prefix": _tpu_node_prefix(cell.id)}
    )
    return cell.provider_options == expected


def _cell_supply_phase_ok(cell: CellRecord, pool: CapacityPoolRecord, now: datetime) -> bool:
    phase = cell.provider_phase
    if phase in DEFINITIVE_CAPACITY_LOSS_STATUSES:
        return False
    if cell.state is CellState.READY or phase is None:
        return True
    elapsed_s = max(0.0, (now - (cell.provider_phase_started_at or cell.created_at)).total_seconds())
    return (
        (pool.queue_timeout_s is None or elapsed_s < pool.queue_timeout_s)
        if phase in QUEUED_CAPACITY_STATUSES
        else (elapsed_s < pool.provisioning_timeout_s)
    )


class _PoolTemplateCache:
    """Per-pass cache of minted pool templates, core cells, and core workloads."""

    __slots__ = ("_core_cells", "_core_workloads", "_eligibility", "_policy_by_scope", "_templates")

    def __init__(self, policies: tuple[PolicyRecord, ...] = ()) -> None:
        self._policy_by_scope = {(p.org_id, p.project_id): p for p in policies}
        self._templates: dict[tuple[str, int], CellRecord | None] = {}
        self._core_cells: dict[tuple[str, int], CapacityCell | None] = {}
        self._core_workloads: dict[str, tuple[WorkloadSpec, bool]] = {}
        self._eligibility: dict[tuple[str, str, int], bool] = {}

    def template(self, pool: CapacityPoolRecord, width: int) -> CellRecord | None:
        key = (pool.id, width)
        if key not in self._templates:
            self._templates[key] = _virtual_pool_cell(pool, "_tpl", width)
        return self._templates[key]

    def raw_template(self, pool: CapacityPoolRecord, width: int) -> CellRecord | None:
        key = (f"raw:{pool.id}", width)
        if key not in self._templates:
            try:
                self._templates[key] = pool.make_cell("_tpl", worker_count=width)
            except ValueError:
                self._templates[key] = None
        return self._templates[key]

    def core_cell(self, pool: CapacityPoolRecord, width: int) -> CapacityCell | None:
        key = (pool.id, width)
        if key not in self._core_cells:
            tpl = self.template(pool, width)
            self._core_cells[key] = None if tpl is None else to_core_cell(tpl)
        return self._core_cells[key]

    def core_workload(self, workload: WorkloadRecord) -> tuple[WorkloadSpec, bool]:
        if (entry := self._core_workloads.get(workload.id)) is None:
            policy = self._policy_by_scope.get((workload.org_id, workload.project_id))
            entry = self._core_workloads[workload.id] = (
                to_core_workload(workload, policy),
                workload.spec.placement is PlacementMode.ELASTIC,
            )
        return entry

    def eligible(self, workload: WorkloadRecord, pool: CapacityPoolRecord, width: int) -> bool:
        if not pool.enabled:
            return False
        key = (workload.id, pool.id, width)
        if (cached := self._eligibility.get(key)) is not None:
            return cached
        if (core_cell := self.core_cell(pool, width)) is None:
            self._eligibility[key] = False
            return False
        core_w, elastic = self.core_workload(workload)
        requested: ResourceVector = core_w.total_resources.scale(width) if elastic else core_w.allocation_resources
        ok = self._eligibility[key] = (
            Scheduler._static_cell_failure(core_w, requested, core_cell, require_worker_count_equality=not elastic)
            is None
        )
        return ok

    def cell_provides_supply(self, cell: CellRecord, pool: CapacityPoolRecord, now: datetime) -> bool:
        return (
            cell.state in _SUPPLY_STATES
            and (tpl := self.raw_template(pool, cell.worker_count)) is not None
            and _cell_matches_cached_template(cell, tpl)
            and _cell_supply_phase_ok(cell, pool, now)
        )


def _candidate_pool_ids(workload: WorkloadRecord) -> tuple[str, ...]:
    primary = workload.spec.required_labels.get("eyvan_pool") or ""
    alternates = workload.spec.required_labels.get(POOL_ALTERNATES_LABEL) or ""
    return tuple(dict.fromkeys(pid for pid in (primary, *(n.strip() for n in alternates.split(","))) if pid))


def _preferred_candidate(
    candidates: list[CapacityPoolRecord],
    *,
    workload: WorkloadRecord,
    free_owned_exact_supply: Counter[tuple[str, int, str]],
    free_shared_exact_supply: Counter[tuple[str, int]],
    pool_cooling: Counter[str],
    pool_consecutive_failures: Counter[str],
) -> CapacityPoolRecord:
    width = workload.spec.worker_count
    wid = workload.id
    return min(
        enumerate(candidates),
        key=lambda item: (
            0 if free_owned_exact_supply[(item[1].id, width, wid)] else 1,
            0 if free_shared_exact_supply[(item[1].id, width)] else 1,
            pool_cooling[item[1].id],
            pool_consecutive_failures[item[1].id],
            item[0],
        ),
    )[1]


class _SupplyStats:
    """Single-pass supply counters shared by zone reporting and simulation build."""

    __slots__ = ("cooling", "failures", "free_owned", "free_shared", "owned_widths", "shared_widths")

    def __init__(self) -> None:
        self.free_owned: Counter[tuple[str, int, str]] = Counter()
        self.free_shared: Counter[tuple[str, int]] = Counter()
        self.cooling: Counter[str] = Counter()
        self.failures: Counter[str] = Counter()
        self.shared_widths: dict[str, set[int]] = {}
        self.owned_widths: dict[tuple[str, str], set[int]] = {}

    def record(self, cell: CellRecord, pool_id: str, now: datetime, leased: set[str]) -> None:
        if cell.id not in leased:
            if (owner := cell.autoscale_request_workload_id) is None:
                self.free_shared[(pool_id, cell.worker_count)] += 1
                self.shared_widths.setdefault(pool_id, set()).add(cell.worker_count)
            else:
                self.free_owned[(pool_id, cell.worker_count, owner)] += 1
                self.owned_widths.setdefault((pool_id, owner), set()).add(cell.worker_count)
        belief = cell.availability
        if belief.cooldown_until is not None and belief.cooldown_until > now:
            self.cooling[pool_id] += 1
        self.failures[pool_id] = max(self.failures[pool_id], int(belief.consecutive_failures))

    def preferred(self, candidates: list[CapacityPoolRecord], workload: WorkloadRecord) -> CapacityPoolRecord:
        return _preferred_candidate(
            candidates,
            workload=workload,
            free_owned_exact_supply=self.free_owned,
            free_shared_exact_supply=self.free_shared,
            pool_cooling=self.cooling,
            pool_consecutive_failures=self.failures,
        )


def candidate_zone_report(
    workload: WorkloadRecord,
    pools: tp.Sequence[CapacityPoolRecord],
    cells: tp.Sequence[CellRecord],
    leases: tp.Sequence[LeaseRecord],
    *,
    now: datetime,
) -> tuple[dict[str, object], ...]:
    """Describe every pool this workload accepts, best choice first."""
    candidate_ids = _candidate_pool_ids(workload)
    pools_by_id = {p.id: p for p in pools}
    candidates = [p for pid in candidate_ids if (p := pools_by_id.get(pid)) is not None and p.enabled]
    if len(candidate_ids) < 2 or len(candidates) < 2:
        return ()
    cache = _PoolTemplateCache()
    stats = _SupplyStats()
    leased = {ls.cell_id for ls in leases if ls.state in ACTIVE_LEASE_STATES}
    for cell in cells:
        pool = pools_by_id.get(cell.pool_id or "")
        if pool is not None and pool.enabled and cache.cell_provides_supply(cell, pool, now):
            stats.record(cell, pool.id, now, leased)
    pref = stats.preferred(candidates, workload)
    w = workload.spec.worker_count
    wid = workload.id
    pos = {pid: i for i, pid in enumerate(candidate_ids)}
    ordered = sorted(
        candidates,
        key=lambda p: (
            p.id != pref.id,
            -stats.free_owned[(p.id, w, wid)],
            -stats.free_shared[(p.id, w)],
            stats.cooling[p.id],
            stats.failures[p.id],
            pos[p.id],
        ),
    )
    return tuple(
        {
            "pool_id": p.id,
            "zone": p.zone,
            "preferred": p.id == pref.id,
            "free_owned_cells": stats.free_owned[(p.id, w, wid)],
            "free_shared_cells": stats.free_shared[(p.id, w)],
            "cooling_cells": stats.cooling[p.id],
            "consecutive_failures": stats.failures[p.id],
        }
        for p in ordered
    )


def ready_free_cells(
    pools: tp.Sequence[CapacityPoolRecord],
    cells: tp.Sequence[CellRecord],
    leases: tp.Sequence[LeaseRecord],
    *,
    now: datetime,
) -> dict[str, Counter[int]]:
    """Count, per pool and cell width, the ready cells that no workload holds or has reserved."""
    pools_by_id = {p.id: p for p in pools if p.enabled}
    leased = {ls.cell_id for ls in leases if ls.state in ACTIVE_LEASE_STATES}
    cache = _PoolTemplateCache()
    free: dict[str, Counter[int]] = {pid: Counter() for pid in pools_by_id}
    for cell in cells:
        if cell.state is not CellState.READY or cell.id in leased or cell.autoscale_request_workload_id is not None:
            continue
        pool = pools_by_id.get(cell.pool_id or "")
        if pool is not None and cache.cell_provides_supply(cell, pool, now):
            free[pool.id][cell.worker_count] += 1
    return free


def waiting_by_hardware(
    pools: tp.Sequence[CapacityPoolRecord], workloads: tp.Sequence[WorkloadRecord]
) -> Counter[tuple[str, str]]:
    """Count pending workloads per (fleet, hardware) they accept; one that accepts several counts for each."""
    hardware = {p.id: (p.fleet_name, p.accelerator_type or p.node_type) for p in pools}
    waiting: Counter[tuple[str, str]] = Counter()
    for workload in workloads:
        if workload.state is WorkloadState.PENDING:
            accepted = (workload.resolved_pool_id,) if workload.resolved_pool_id else _candidate_pool_ids(workload)
            waiting.update({hardware[pid] for pid in accepted if pid in hardware})
    return waiting


def _recent_failed_acquisition_streak(cells: list[CellRecord], now: datetime) -> int:
    horizon = now.timestamp() - ACQUISITION_FAILURE_MEMORY_S
    recent: list[tuple[datetime, str, CellRecord]] = []
    for cell in cells:
        moment = cell.availability.last_observed_at or cell.created_at
        at = moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)
        if cell.state is not CellState.DELETED or at.timestamp() >= horizon:
            recent.append((at, cell.id, cell))
    recent.sort(key=lambda item: (item[0], item[1]), reverse=True)
    streak = 0
    for _, _, cell in recent:
        if cell.availability.provision_latencies_s:
            break
        if cell.availability.consecutive_failures > 0:
            streak += 1
    return streak


def pool_cell_prefix(pool: CapacityPoolRecord) -> str:
    """Return the provider-safe prefix for physical cells in ``pool``."""
    return (_SLUG_RE.sub("-", f"{pool.fleet_name}-{pool.node_type}".lower()).strip("-") or "eyvan-cell")[:84].rstrip("-")


def pool_cell_epoch(pool: CapacityPoolRecord) -> str:
    """Return a short token naming this pool record's cell-id namespace."""
    return stable_id("cellns", pool.id, pool.created_at.isoformat()).split("_", 1)[1][:_CELL_EPOCH_CHARS]


def pool_cell_id(pool: CapacityPoolRecord, index: int) -> str:
    """Return the ``index``-th physical cell id for ``pool``."""
    suffix = f"-{pool_cell_epoch(pool)}-{index:04d}"
    return f"{pool_cell_prefix(pool)[: _CELL_ID_LIMIT - len(suffix)].rstrip('-')}{suffix}"


def next_pool_cell_index(pool: CapacityPoolRecord, cells: tp.Iterable[CellRecord]) -> int:
    """Return a strictly monotonic physical cell index for ``pool``."""
    prefix = f"{pool_cell_prefix(pool)}-{pool_cell_epoch(pool)}-"
    plen = len(prefix)
    return max((int(c.id[plen:]) for c in cells if c.id.startswith(prefix) and c.id[plen:].isdigit()), default=0) + 1


def _pool_matches_fields(cell: CellRecord, pool: CapacityPoolRecord, fields: tuple[str, ...]) -> bool:
    try:
        desired = pool.make_cell(cell.id, worker_count=cell.worker_count)
    except ValueError:
        return False
    return _same_fields(cell, desired, fields) and cell.provider_options == desired.provider_options


def cell_matches_template(cell: CellRecord, desired: CellRecord) -> bool:
    """Return whether a cell has the requested provisionable template."""
    return _same_fields(cell, desired, _TEMPLATE_FIELDS) and cell.provider_options == desired.provider_options


def cell_matches_pool(cell: CellRecord, pool: CapacityPoolRecord) -> bool:
    """Return whether a cell matches its pool template and physical shape."""
    return _pool_matches_fields(cell, pool, _TEMPLATE_FIELDS)


def cell_requires_replacement(cell: CellRecord, pool: CapacityPoolRecord) -> bool:
    """Return whether mutable metadata cannot reconcile a cell to its pool."""
    return not _pool_matches_fields(cell, pool, _REPLACEMENT_FIELDS)


def cell_provides_pool_supply(cell: CellRecord, pool: CapacityPoolRecord, now: datetime) -> bool:
    """Return whether a real cell supplies or is still acquiring its worker units."""
    return cell.state in _SUPPLY_STATES and cell_matches_pool(cell, pool) and _cell_supply_phase_ok(cell, pool, now)


def cell_execution_runtime_is_pending(cell: CellRecord) -> bool:
    """Return whether capacity exists but its native execution worker is unready."""
    return cell.provider_phase in EXECUTION_PENDING_CAPACITY_STATUSES


def _workload_band(record: WorkloadRecord | None) -> PriorityBand | None:
    return PriorityBand[record.spec.priority_band.name] if record is not None else None


@dataclass(frozen=True, slots=True)
class PoolDemand:
    """Scheduler-selected real capacity and exact virtual cell shapes."""

    real_cell_ids: frozenset[str]
    virtual_worker_counts: tuple[int, ...]
    virtual_workload_ids: tuple[str, ...]
    virtual_priorities: tuple[PriorityBand, ...] = ()
    virtual_pending_seconds: tuple[float, ...] = ()
    real_cell_priorities: tp.Mapping[str, PriorityBand] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.virtual_worker_counts) != len(self.virtual_workload_ids):
            raise ValueError("virtual worker counts must align with virtual workload ids")
        for name, values in (("priorities", self.virtual_priorities), ("pending seconds", self.virtual_pending_seconds)):
            if values and len(values) != len(self.virtual_worker_counts):
                raise ValueError(f"virtual {name} must align with virtual worker counts")


@dataclass(frozen=True, slots=True)
class CapacitySimulation:
    """Scheduler inventory plus ownership metadata for virtual capacity."""

    cells: tuple[CellRecord, ...]
    pool_by_cell_id: dict[str, str]
    virtual_worker_count_by_cell_id: dict[str, int]
    acquisition_exhausted_workload_ids: frozenset[str] = frozenset()
    queue_denied_pool_ids: dict[str, frozenset[str]] = field(default_factory=dict)
    exhausted_pool_ids: frozenset[str] = frozenset()
    acquiring_cell_ids: dict[str, int] = field(default_factory=dict)
    owned_pool_ids: dict[str, frozenset[str]] = field(default_factory=dict)
    stalled_pool_ids: dict[str, frozenset[str]] = field(default_factory=dict)
    policies: tuple[PolicyRecord, ...] | None = None

    @classmethod
    def build(
        cls,
        pools: tuple[CapacityPoolRecord, ...],
        cells: tuple[CellRecord, ...],
        workloads: tuple[WorkloadRecord, ...],
        leases: tuple[LeaseRecord, ...],
        now: datetime,
        *,
        policies: tuple[PolicyRecord, ...] = (),
    ) -> CapacitySimulation:
        """Build real supply and shape-exact virtual candidates for pending work."""
        pools_by_id = {p.id: p for p in pools}
        cache = _PoolTemplateCache(policies)
        stats = _SupplyStats()
        scheduler_cells: list[CellRecord] = []
        pool_by_cell_id: dict[str, str] = {}
        virtual_widths: dict[str, int] = {}
        active_lease_cells = {ls.cell_id for ls in leases if ls.state in ACTIVE_LEASE_STATES}
        pool_acq_failures: Counter[str] = Counter()
        incarnations: dict[str, list[CellRecord]] = {}
        queue_denied_pools: dict[str, set[str]] = {}
        pool_queue_denied: set[str] = set()
        owned_pools: dict[str, set[str]] = {}
        stalled_pools: dict[str, set[str]] = {}
        acquiring_cell_ids: dict[str, int] = {}

        for cell in cells:
            pid = cell.pool_id
            if cell.provider_failure_code is CapacityProviderFailureCode.QUEUE_ADMISSION_DENIED and pid is not None:
                if cell.autoscale_request_workload_id is not None:
                    queue_denied_pools.setdefault(cell.autoscale_request_workload_id, set()).add(pid)
                if cell.state is not CellState.DELETED:
                    pool_queue_denied.add(pid)
            if (pool := pools_by_id.get(pid or "")) is None:
                scheduler_cells.append(cell)
                continue
            pool_by_cell_id[cell.id] = pool.id
            incarnations.setdefault(pool.id, []).append(cell)
            if cell.state is not CellState.DELETED:
                pool_acq_failures[pool.id] = max(pool_acq_failures[pool.id], int(cell.availability.consecutive_failures))
            supplies = (
                pool.enabled
                and cell.provider_failure_code is not CapacityProviderFailureCode.QUEUE_ADMISSION_DENIED
                and cache.cell_provides_supply(cell, pool, now)
            )
            if (owner := cell.autoscale_request_workload_id) is not None:
                # An inconclusive reply or a pending release is not a refusal. The
                # provider may still grant this request even after its queue timeout.
                inconclusive = cell.provider_failure_code in {
                    None,
                    CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
                    CapacityProviderFailureCode.PROVIDER_ERROR,
                }
                if supplies:
                    stalled = cell.state is CellState.UNAVAILABLE and not inconclusive
                    (stalled_pools if stalled else owned_pools).setdefault(owner, set()).add(pool.id)
                elif (
                    inconclusive
                    and (cell.state in _ACQUIRING_STATES or cell.state in _RECLAIMING_STATES)
                    and cell.provider_phase not in DEFINITIVE_CAPACITY_LOSS_STATUSES
                ):
                    owned_pools.setdefault(owner, set()).add(pool.id)
                    stalled_pools.setdefault(owner, set()).add(pool.id)
            if supplies and cell.state is CellState.READY:
                scheduler_cells.append(cell)
            elif supplies and cell.state in _ACQUIRING_STATES:
                acquiring_cell_ids[cell.id] = cell.worker_count
                scheduler_cells.append(cell.model_copy(update={"state": CellState.READY}))
            elif cell.id in active_lease_cells:
                scheduler_cells.append(cell.model_copy(update={"state": CellState.DRAINING}))
            if supplies:
                stats.record(cell, pool.id, now, active_lease_cells)

        for pid, pool_cells in incarnations.items():
            pool_acq_failures[pid] = max(pool_acq_failures[pid], _recent_failed_acquisition_streak(pool_cells, now))
        exhausted_pools = frozenset(
            p.id for p in pools if pool_acq_failures[p.id] >= MAX_CONSECUTIVE_ACQUISITION_FAILURES
        )
        acq_exhausted_wids: set[str] = set()
        generic_workloads: list[WorkloadRecord] = []

        def emit_virtual(pool_id: str, tpl: CellRecord, cell_id: str, width: int) -> None:
            pool_by_cell_id[cell_id] = pool_id
            virtual_widths[cell_id] = width
            scheduler_cells.append(_materialize_from_template(tpl, cell_id, width))

        for workload in workloads:
            if workload.state is not WorkloadState.PENDING or not workload.schedulable:
                continue
            named = [p for pid in _candidate_pool_ids(workload) if (p := pools_by_id.get(pid)) is not None and p.enabled]
            denied_here = queue_denied_pools.get(workload.id, set()) | pool_queue_denied
            check_width = 1 if workload.spec.placement is PlacementMode.ELASTIC else workload.spec.worker_count
            eligible_named = [p for p in named if cache.eligible(workload, p, check_width)]
            if named and not eligible_named:
                continue
            candidates = [p for p in eligible_named if p.id not in exhausted_pools and p.id not in denied_here]
            if named and not candidates:
                acq_exhausted_wids.add(workload.id)
                continue
            if not candidates:
                generic_workloads.append(workload)
                continue
            exact_pool = stats.preferred(candidates, workload)
            if workload.spec.placement is PlacementMode.ELASTIC:
                packed = cls._consume_elastic_warm_supply(
                    workload,
                    candidates,
                    free_owned_exact_supply=stats.free_owned,
                    free_shared_exact_supply=stats.free_shared,
                    eligible_width=lambda pid, w, owner=workload: cache.eligible(owner, pools_by_id[pid], w),
                    shared_widths_by_pool=stats.shared_widths,
                    owned_widths_by_pool_owner=stats.owned_widths,
                )
                deficit = workload.spec.worker_count - packed
                if deficit and (tpl := cache.template(exact_pool, deficit)) is not None:
                    emit_virtual(
                        exact_pool.id, tpl, stable_id("virtual_cell", exact_pool.id, workload.id, "elastic"), deficit
                    )
                continue
            width = workload.spec.worker_count
            if (width > 1 and not exact_pool.hosts_multi_worker_cells) or (
                tpl := cache.template(exact_pool, width)
            ) is None:
                continue
            for member in range(workload.spec.cell_group_count):
                if stats.free_owned[(exact_pool.id, width, workload.id)]:
                    stats.free_owned[(exact_pool.id, width, workload.id)] -= 1
                elif stats.free_shared[(exact_pool.id, width)]:
                    stats.free_shared[(exact_pool.id, width)] -= 1
                else:
                    emit_virtual(
                        exact_pool.id, tpl, stable_id("virtual_cell", exact_pool.id, workload.id, member), width
                    )

        if generic_workloads:
            cls._append_generic_virtual_cells(
                pools, generic_workloads, cache, exhausted_pools, pool_queue_denied, queue_denied_pools, emit_virtual
            )

        return cls(
            tuple(scheduler_cells),
            pool_by_cell_id,
            virtual_widths,
            frozenset(acq_exhausted_wids),
            {wid: frozenset(pids) for wid, pids in queue_denied_pools.items()},
            exhausted_pools,
            acquiring_cell_ids,
            {wid: frozenset(pids) for wid, pids in owned_pools.items()},
            {wid: frozenset(pids) for wid, pids in stalled_pools.items()},
            policies,
        )

    @staticmethod
    def _append_generic_virtual_cells(
        pools: tuple[CapacityPoolRecord, ...],
        generic_workloads: list[WorkloadRecord],
        cache: _PoolTemplateCache,
        exhausted_pools: frozenset[str],
        pool_queue_denied: set[str],
        queue_denied_pools: dict[str, set[str]],
        emit_virtual: tp.Callable[[str, CellRecord, str, int], None],
    ) -> None:
        active_set: set[int] = set()
        multi_idx: set[int] = set()
        fallback: set[int] = set()
        by_label: dict[tuple[str, str], set[int]] = {}
        by_runtime: dict[str, set[int]] = {}
        by_class: dict[object, set[int]] = {}
        for idx, pool in enumerate(pools):
            if not pool.enabled or pool.id in exhausted_pools or pool.id in pool_queue_denied:
                continue
            active_set.add(idx)
            if pool.hosts_multi_worker_cells:
                multi_idx.add(idx)
            if (core_1 := cache.core_cell(pool, 1)) is None:
                if pool.max_cells >= 1:
                    fallback.add(idx)
                continue
            for k, v in core_1.labels:
                if k != WORKER_COUNT_LABEL:
                    by_label.setdefault((k, v), set()).add(idx)
            for rt in core_1.runtimes:
                by_runtime.setdefault(rt, set()).add(idx)
            by_class.setdefault(core_1.capacity_class, set()).add(idx)
        if not active_set:
            return

        matched: dict[int, list[WorkloadRecord]] = {}
        for workload in generic_workloads:
            core_w, _ = cache.core_workload(workload)
            width = workload.spec.worker_count
            cand = set(multi_idx) if width > 1 else set(active_set)
            if core_w.runtime is not None:
                cand &= by_runtime.get(core_w.runtime, set()) | fallback
            if cand:
                cand &= set().union(fallback, *(by_class.get(cc, ()) for cc in core_w.allowed_capacity_classes))
            for k, v in core_w.required_labels:
                if not cand:
                    break
                if k != WORKER_COUNT_LABEL:
                    cand &= by_label.get((k, v), set()) | fallback
            for k, choices in core_w.allowed_label_values:
                if not cand:
                    break
                if k != WORKER_COUNT_LABEL:
                    cand &= set().union(fallback, *(by_label.get((k, ch), ()) for ch in choices))
            w_denied = queue_denied_pools.get(workload.id)
            for idx in cand:
                pool = pools[idx]
                if (
                    (not w_denied or pool.id not in w_denied)
                    and cache.template(pool, width) is not None
                    and cache.eligible(workload, pool, width)
                ):
                    matched.setdefault(idx, []).append(workload)

        for idx in sorted(matched):
            pool = pools[idx]
            for workload in matched[idx]:
                width = workload.spec.worker_count
                tpl = cache.template(pool, width)
                assert tpl is not None
                for member in range(workload.spec.cell_group_count):
                    emit_virtual(pool.id, tpl, stable_id("virtual_cell", pool.id, "generic", workload.id, member), width)

    @staticmethod
    def _consume_elastic_warm_supply(
        workload: WorkloadRecord,
        candidate_pools: list[CapacityPoolRecord],
        *,
        free_owned_exact_supply: Counter[tuple[str, int, str]],
        free_shared_exact_supply: Counter[tuple[str, int]],
        eligible_width: tp.Callable[[str, int], bool] | None = None,
        shared_widths_by_pool: tp.Mapping[str, set[int]] | None = None,
        owned_widths_by_pool_owner: tp.Mapping[tuple[str, str], set[int]] | None = None,
    ) -> int:
        need = workload.spec.worker_count
        wid = workload.id
        entries: list[tuple[int, int, str, int]] = []
        if shared_widths_by_pool is not None and owned_widths_by_pool_owner is not None:
            for p in candidate_pools:
                for w in shared_widths_by_pool.get(p.id, ()):
                    entries.extend((-w, 1, p.id, w) for _ in range(free_shared_exact_supply[(p.id, w)]))
                for w in owned_widths_by_pool_owner.get((p.id, wid), ()):
                    entries.extend((-w, 0, p.id, w) for _ in range(free_owned_exact_supply[(p.id, w, wid)]))
        else:
            pids = {p.id for p in candidate_pools}
            for (pid, w), cnt in free_shared_exact_supply.items():
                if pid in pids:
                    entries.extend((-w, 1, pid, w) for _ in range(cnt))
            for (pid, w, owner), cnt in free_owned_exact_supply.items():
                if pid in pids and owner == wid:
                    entries.extend((-w, 0, pid, w) for _ in range(cnt))
        entries.sort()
        packed = 0
        for _, ownership, pid, w in entries:
            if need - packed < w or (eligible_width is not None and not eligible_width(pid, w)):
                continue
            counter: Counter[tp.Any] = free_owned_exact_supply if ownership == 0 else free_shared_exact_supply
            key: tp.Any = (pid, w, wid) if ownership == 0 else (pid, w)
            if counter[key]:
                counter[key] -= 1
                packed += w
        return packed

    def demand(
        self,
        pools: tuple[CapacityPoolRecord, ...],
        leases: tuple[LeaseRecord, ...],
        result: SchedulingResult,
        workloads: tuple[WorkloadRecord, ...] = (),
        now: datetime | None = None,
        race_width: int = 1,
    ) -> dict[str, PoolDemand]:
        """Resolve scheduler placements to physical cell shapes per pool."""
        if isinstance(race_width, bool) or not isinstance(race_width, int) or race_width < 1:
            raise ValueError("race_width must be a positive integer")
        real_ids: dict[str, set[str]] = {p.id: set() for p in pools}
        v_counts: dict[str, list[int]] = {p.id: [] for p in pools}
        v_wids: dict[str, list[str]] = {p.id: [] for p in pools}
        by_wid = {r.id: r for r in workloads}
        cell_prios: dict[str, dict[str, PriorityBand]] = {p.id: {} for p in pools}
        for lease in leases:
            if (
                lease.state not in ACTIVE_LEASE_STATES
                or (pid := self.pool_by_cell_id.get(lease.cell_id)) not in real_ids
            ):
                continue
            real_ids[pid].add(lease.cell_id)
            if (band := _workload_band(by_wid.get(lease.workload_id))) is not None:
                prev = cell_prios[pid].get(lease.cell_id)
                cell_prios[pid][lease.cell_id] = band if prev is None else max(prev, band)
        race_seeds: list[tuple[str, str, int]] = []
        primaries: list[tuple[str, str, int]] = []
        occupied = {wid: set(pids) for wid, pids in self.owned_pool_ids.items()}
        for placement in result.placements:
            for lease in placement.all_leases:
                if (pid := self.pool_by_cell_id.get(lease.cell_id)) not in real_ids:
                    continue
                if (wc := self.virtual_worker_count_by_cell_id.get(lease.cell_id)) is None:
                    real_ids[pid].add(lease.cell_id)
                    if lease.cell_id in self.acquiring_cell_ids:
                        occupied.setdefault(lease.workload_id, set()).add(pid)
                        race_seeds.append((pid, lease.workload_id, self.acquiring_cell_ids[lease.cell_id]))
                else:
                    primaries.append((pid, lease.workload_id, wc))
        # Account for in-flight supply first, regardless of gang member order.
        # Additional slices in a selected pool don't spend another pool slot.
        for pid, wid, wc in primaries:
            slots = occupied.setdefault(wid, set())
            if pid in slots and pid in self.stalled_pool_ids.get(wid, ()):
                # Not supplying capacity, but not released yet either.
                race_seeds.append((pid, wid, wc))
                continue
            if pid not in slots and len(slots) >= race_width:
                continue
            slots.add(pid)
            v_counts[pid].append(wc)
            v_wids[pid].append(wid)
        if race_width > 1:
            pools_by_id = {p.id: p for p in pools}
            rc = _PoolTemplateCache(self.policies or ()) if self.policies is not None else None
            self._race_alternates(
                v_counts,
                v_wids,
                by_workload_id=by_wid,
                race_width=race_width,
                denied_pool_ids=self.queue_denied_pool_ids,
                exhausted_pool_ids=self.exhausted_pool_ids,
                owned_pool_ids=self.owned_pool_ids,
                stalled_pool_ids=self.stalled_pool_ids,
                eligible_pool=(lambda w, pid, width: rc.eligible(w, pools_by_id[pid], width))
                if rc is not None
                else None,
                seeds=tuple(race_seeds),
            )
        return {
            p.id: PoolDemand(
                frozenset(real_ids[p.id]),
                tuple(v_counts[p.id]),
                tuple(v_wids[p.id]),
                tuple(_workload_band(by_wid.get(w)) or PriorityBand.BATCH for w in v_wids[p.id]) if by_wid else (),
                tuple(
                    0.0 if (rec := by_wid.get(w)) is None else max((now - rec.created_at).total_seconds(), 0.0)
                    for w in v_wids[p.id]
                )
                if by_wid and now is not None
                else (),
                dict(cell_prios[p.id]),
            )
            for p in pools
        }

    @staticmethod
    def _race_alternates(
        virtual_counts: dict[str, list[int]],
        virtual_workload_ids: dict[str, list[str]],
        *,
        by_workload_id: dict[str, WorkloadRecord],
        race_width: int,
        denied_pool_ids: tp.Mapping[str, frozenset[str]] | None = None,
        exhausted_pool_ids: frozenset[str] = frozenset(),
        owned_pool_ids: tp.Mapping[str, frozenset[str]] | None = None,
        stalled_pool_ids: tp.Mapping[str, frozenset[str]] | None = None,
        eligible_pool: tp.Callable[[WorkloadRecord, str, int], bool] | None = None,
        seeds: tuple[tuple[str, str, int], ...] = (),
    ) -> None:
        entries = [
            (pid, wid, virtual_counts[pid][i])
            for pid in list(virtual_counts)
            for i, wid in enumerate(list(virtual_workload_ids[pid]))
        ] + list(seeds)
        counts: Counter[tuple[str, str]] = Counter(
            (pid, wid) for pid, wids in virtual_workload_ids.items() for wid in wids
        )
        # Width is a per-workload pool budget, not a fresh allowance for each
        # lease. Members of one multislice placement share the same alternates.
        occupied: dict[str, set[str]] = {}
        for pid, wid, _ in entries:
            occupied.setdefault(wid, set()).add(pid)
        for wid, pids in occupied.items():
            pids.update((owned_pool_ids or {}).get(wid, ()))
        alternates: dict[str, set[str]] = {}
        for _, wid, wc in entries:
            if (workload := by_workload_id.get(wid)) is None:
                continue
            denied = (denied_pool_ids or {}).get(wid, frozenset())
            stalled = (stalled_pool_ids or {}).get(wid, frozenset())
            picked = alternates.setdefault(wid, set())
            for cand in _candidate_pool_ids(workload):
                if (
                    cand in occupied[wid]
                    or cand not in virtual_counts
                    or cand in denied
                    or cand in exhausted_pool_ids
                    or (cand not in picked and len(occupied[wid]) + len(picked) >= race_width)
                    or cand in stalled
                    or (eligible_pool is not None and not eligible_pool(workload, cand, wc))
                ):
                    continue
                picked.add(cand)
                if counts[(cand, wid)] < workload.spec.cell_group_count:
                    virtual_counts[cand].append(wc)
                    virtual_workload_ids[cand].append(wid)
                    counts[(cand, wid)] += 1


@dataclass(frozen=True, slots=True)
class PoolScaleIntent:
    """One pool's desired worker-unit changes before shared quota allocation."""

    pool: CapacityPoolRecord
    live: tuple[CellRecord, ...]
    matching_supply: tuple[CellRecord, ...]
    demand: PoolDemand
    target_worker_units: int
    requested_worker_counts: tuple[int, ...]
    requested_exact_count: int
    demanded_virtual_worker_counts: tuple[int, ...]
    shrink_since_update: datetime | None = None
    shrink_since_changed: bool = False
    shrink_held: bool = False
    acquisition_backoff: PoolAcquisitionBackoff | None = None
    withheld_worker_counts: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class PoolScalePlan:
    """Atomic launch and retention plan after max-worker and quota limits."""

    pool: CapacityPoolRecord
    live: tuple[CellRecord, ...]
    matching_supply: tuple[CellRecord, ...]
    target_worker_units: int
    launch_worker_counts: tuple[int, ...]
    launch_workload_ids: tuple[str | None, ...]
    protected_cell_ids: frozenset[str]
    forced_drain_cell_ids: frozenset[str]
    shrink_since_update: datetime | None = None
    shrink_since_changed: bool = False
    shrink_held: bool = False
    acquisition_backoff: PoolAcquisitionBackoff | None = None
    withheld_worker_counts: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if len(self.launch_worker_counts) != len(self.launch_workload_ids):
            raise ValueError("planned worker counts must align with planned workload ids")

    @property
    def supply_worker_units_after_launch(self) -> int:
        return sum(c.worker_count for c in self.matching_supply) + sum(self.launch_worker_counts)


@dataclass(frozen=True, slots=True)
class QuotaAllocation:
    """Shared-quota launches and the units that must be reclaimed to allow them."""

    launch_worker_counts: dict[str, tuple[int, ...]]
    reclaim_worker_units: dict[str, int]
    blocked_workload_ids: frozenset[str]
    donated_worker_units: dict[str, int] = field(default_factory=dict)


class CapacityPlanner:
    """Plan atomic physical cells while pool bounds remain worker-unit bounds."""

    def __init__(
        self,
        pools: tuple[CapacityPoolRecord, ...],
        cells_by_pool: dict[str, list[CellRecord]],
        now: datetime,
        defragmentation_min_pending_seconds: float = _DEFRAG_MIN_PENDING_SECONDS,
    ):
        self._pools = pools
        self._cells_by_pool = cells_by_pool
        self._now = now
        self._defrag_min_pending_seconds = defragmentation_min_pending_seconds
        self._quota_blocked_workload_ids: frozenset[str] = frozenset()
        self._cache = _PoolTemplateCache()
        self._acquisition_backoffs = pool_acquisition_backoffs(
            pools, (c for pcs in cells_by_pool.values() for c in pcs), now
        )

    @property
    def acquisition_backoffs(self) -> dict[str, PoolAcquisitionBackoff]:
        return dict(self._acquisition_backoffs)

    @property
    def quota_blocked_workload_ids(self) -> frozenset[str]:
        return self._quota_blocked_workload_ids

    def plan(self, demand_by_pool: dict[str, PoolDemand]) -> dict[str, PoolScalePlan]:
        """Return quota-safe atomic changes for every pool."""
        intents = {p.id: self._intent(p, demand_by_pool[p.id]) for p in self._pools}
        quota = self._allocate_shared_quota(intents)
        self._quota_blocked_workload_ids = quota.blocked_workload_ids
        return {
            p.id: self._finalize(
                intents[p.id],
                quota.launch_worker_counts[p.id],
                quota.reclaim_worker_units[p.id],
                quota.donated_worker_units.get(p.id, 0),
            )
            for p in self._pools
        }

    def _intent(self, pool: CapacityPoolRecord, demand: PoolDemand) -> PoolScaleIntent:
        feasible = tuple(
            i for i, w in enumerate(demand.virtual_worker_counts) if self._cache.template(pool, w) is not None
        )
        if len(feasible) != len(demand.virtual_worker_counts):
            demand = PoolDemand(
                demand.real_cell_ids,
                tuple(demand.virtual_worker_counts[i] for i in feasible),
                tuple(demand.virtual_workload_ids[i] for i in feasible),
                tuple(demand.virtual_priorities[i] for i in feasible) if demand.virtual_priorities else (),
                tuple(demand.virtual_pending_seconds[i] for i in feasible) if demand.virtual_pending_seconds else (),
                demand.real_cell_priorities,
            )
        live = tuple(
            c for c in sorted(self._cells_by_pool[pool.id], key=lambda c: c.id) if c.state is not CellState.DELETED
        )
        matching = tuple(c for c in live if self._cache.cell_provides_supply(c, pool, self._now))
        floor = pool.initial_target if pool.enabled and pool.initialized_at is None else pool.warm_floor(self._now)
        real_units = sum(c.worker_count for c in matching if c.id in demand.real_cell_ids)
        target = (
            0 if not pool.enabled else min(pool.max_cells, max(floor, real_units + sum(demand.virtual_worker_counts)))
        )
        matching_units = sum(c.worker_count for c in matching)
        shrink_update: datetime | None = None
        shrink_changed = shrink_held = False
        if pool.enabled and pool.shrink_stabilization_s > 0 and target < matching_units:
            since = pool.demand_below_supply_since
            if since is None or (self._now - since).total_seconds() < pool.shrink_stabilization_s:
                target = matching_units
                shrink_held = True
                if since is None:
                    shrink_update = self._now
                    shrink_changed = True
        elif pool.demand_below_supply_since is not None:
            shrink_changed = True

        avail = max(pool.max_cells - sum(c.worker_count for c in live), 0)
        if pool.upscaling_speed < 1.0 and matching:
            rate_limit = floor_limit = max(1, min(pool.launch_batch, math.ceil(len(matching) * pool.upscaling_speed)))
        else:
            rate_limit = max(pool.launch_batch, len(demand.virtual_worker_counts))
            floor_limit = pool.launch_batch
        requested: list[int] = []
        for w in demand.virtual_worker_counts:
            if len(requested) >= rate_limit or w > avail:
                break
            requested.append(w)
            avail -= w
        exact_count = len(requested)
        requested.extend(
            [1] * min(max(floor - matching_units - sum(requested), 0), avail, max(floor_limit - len(requested), 0))
        )

        backoff = self._acquisition_backoffs.get(pool.id)
        if backoff is not None and backoff.active(self._now):
            withheld = tuple(requested)
            requested = []
            exact_count = 0
        else:
            backoff = None
            withheld = ()
        return PoolScaleIntent(
            pool,
            live,
            matching,
            demand,
            target,
            tuple(requested),
            exact_count,
            demand.virtual_worker_counts,
            shrink_update,
            shrink_changed,
            shrink_held,
            backoff,
            withheld,
        )

    def _allocate_shared_quota(self, intents: dict[str, PoolScaleIntent]) -> QuotaAllocation:
        allowed = {pid: i.requested_worker_counts for pid, i in intents.items()}
        reclaim = {pid: 0 for pid in intents}
        donated: dict[str, int] = {}
        blocked_wids: set[str] = set()
        grouped: dict[str, list[PoolScaleIntent]] = {}
        for intent in intents.values():
            if intent.pool.quota_group is not None:
                grouped.setdefault(intent.pool.quota_group, []).append(intent)

        for members in grouped.values():
            if (group_limit := min(i.pool.quota_limit for i in members)) is None:
                raise ValueError("quota group pools must configure quota_limit")
            live_units = sum(
                c.worker_count * i.pool.quota_units_per_cell
                for i in members
                for c in i.live
                if i.pool.quota_units_per_cell is not None
            )
            remaining = max(group_limit - live_units, 0)
            accepted: dict[str, list[int]] = {i.pool.id: [] for i in members}
            heap: list[tuple[float, int, str, int, PoolScaleIntent]] = []
            for intent in members:
                if not intent.requested_worker_counts:
                    continue
                if (upw := intent.pool.quota_units_per_cell) is None:
                    raise ValueError("quota group pools must configure quota_units_per_cell")
                w0 = intent.requested_worker_counts[0]
                if w0 * upw <= remaining:
                    heapq.heappush(heap, (0.0, w0 * upw, intent.pool.id, w0, intent))
            while remaining and heap:
                _, cost, pid, w, intent = heapq.heappop(heap)
                if cost > remaining:
                    continue
                acc = accepted[pid]
                acc.append(w)
                remaining -= cost
                nxt = len(acc)
                total = len(intent.requested_worker_counts)
                if nxt < total:
                    assert intent.pool.quota_units_per_cell is not None
                    nw = intent.requested_worker_counts[nxt]
                    if (ncost := nw * intent.pool.quota_units_per_cell) <= remaining:
                        heapq.heappush(heap, (nxt / total, ncost, pid, nw, intent))

            for intent in members:
                pid = intent.pool.id
                allowed[pid] = tuple(accepted[pid])
                acc_exact = min(len(accepted[pid]), intent.requested_exact_count)
                blocked_wids.update(intent.demand.virtual_workload_ids[acc_exact : intent.requested_exact_count])
            if denied_exact := [i for i in members if len(accepted[i.pool.id]) < i.requested_exact_count]:
                intent = min(
                    denied_exact,
                    key=lambda c: (
                        len(accepted[c.pool.id]) / len(c.requested_worker_counts),
                        c.requested_worker_counts[len(accepted[c.pool.id])],
                        c.pool.id,
                    ),
                )
                acc_count = len(accepted[intent.pool.id])
                if (upw := intent.pool.quota_units_per_cell) is None:
                    raise ValueError("quota group pools must configure quota_units_per_cell")
                shortage = intent.requested_worker_counts[acc_count] * upw - remaining
                reclaim[intent.pool.id] = math.ceil(shortage / upw)
                self._donate_across_pools(
                    blocked=intent,
                    accepted_index=acc_count,
                    quota_shortage=shortage,
                    members=members,
                    denied_pool_ids={c.pool.id for c in denied_exact},
                    donated=donated,
                )
        return QuotaAllocation(allowed, reclaim, frozenset(blocked_wids), donated)

    def _donate_across_pools(
        self,
        *,
        blocked: PoolScaleIntent,
        accepted_index: int,
        quota_shortage: int,
        members: list[PoolScaleIntent],
        denied_pool_ids: set[str],
        donated: dict[str, int],
    ) -> None:
        if accepted_index >= len(blocked.demand.virtual_priorities):
            return
        waited = (
            blocked.demand.virtual_pending_seconds[accepted_index]
            if accepted_index < len(blocked.demand.virtual_pending_seconds)
            else 0.0
        )
        if waited < self._defrag_min_pending_seconds:
            return
        candidates: list[tuple[int, str, str, int]] = []
        for peer in members:
            if (
                peer.pool.id == blocked.pool.id
                or peer.pool.id in denied_pool_ids
                or (upw := peer.pool.quota_units_per_cell) is None
            ):
                continue
            idle = [
                c
                for c in peer.live
                if c.id not in peer.demand.real_cell_ids
                and c.autoscale_request_workload_id is None
                and c.state not in _RECLAIMING_STATES
            ]
            spare = sum(c.worker_count for c in idle) - peer.pool.warm_floor(self._now)
            for cell in sorted(idle, key=lambda c: (c.worker_count, c.id)):
                if spare < cell.worker_count:
                    break
                spare -= cell.worker_count
                candidates.append((cell.worker_count, cell.id, peer.pool.id, upw))
        candidates.sort()
        freed = 0
        taken = Counter[str]()
        for w, _, pid, upw in candidates:
            if freed >= quota_shortage:
                break
            taken[pid] += w
            freed += w * upw
        if freed >= quota_shortage:
            for pid, units in taken.items():
                donated[pid] = max(donated.get(pid, 0), units)

    def _finalize(
        self,
        intent: PoolScaleIntent,
        launch_worker_counts: tuple[int, ...],
        quota_reclaim_worker_units: int,
        donated_worker_units: int = 0,
    ) -> PoolScalePlan:
        if launch_worker_counts != intent.requested_worker_counts[: len(launch_worker_counts)]:
            raise ValueError("quota allocation must preserve the requested launch order")
        matching_by_id = {c.id: c for c in intent.matching_supply}
        protected = {cid for cid in intent.demand.real_cell_ids if cid in matching_by_id}
        protected.update(c.id for c in intent.matching_supply if c.autoscale_request_workload_id is not None)
        launch_sum = sum(launch_worker_counts)
        reclaiming = sum(c.worker_count for c in intent.live if c.state in _RECLAIMING_STATES)
        avail_after = max(intent.pool.max_cells - sum(c.worker_count for c in intent.live) - launch_sum, 0) + reclaiming
        launched_counts = Counter(launch_worker_counts)
        unlaunched: list[int] = []
        for w in intent.demanded_virtual_worker_counts:
            if launched_counts[w]:
                launched_counts[w] -= 1
            else:
                unlaunched.append(w)

        matching_units = sum(c.worker_count for c in intent.matching_supply)
        blocked_w = (
            unlaunched[0] if unlaunched else (1 if intent.target_worker_units > matching_units + launch_sum else None)
        )
        cap_free = blocked_w - avail_after if blocked_w is not None and blocked_w > avail_after else 0
        quota_free = max(quota_reclaim_worker_units - reclaiming, 0) if unlaunched else 0
        if intent.acquisition_backoff is not None:
            cap_free = quota_free = 0
        units_to_free = max(cap_free, quota_free, max(donated_worker_units - reclaiming, 0))
        forced_drain: set[str] = set()
        if units_to_free:
            freed = 0
            for cell in sorted(
                (c for c in intent.live if c.id not in protected and c.state not in _RECLAIMING_STATES),
                key=lambda c: (c.worker_count, c.id),
            ):
                forced_drain.add(cell.id)
                freed += cell.worker_count
                if freed >= units_to_free:
                    break

        protected_units = sum(matching_by_id[cid].worker_count for cid in protected)
        required_existing = max(intent.target_worker_units - launch_sum, 0)
        for cell in sorted(intent.matching_supply, key=lambda c: (c.worker_count, c.id)):
            if protected_units >= required_existing:
                break
            if cell.id not in protected and cell.id not in forced_drain:
                protected.add(cell.id)
                protected_units += cell.worker_count

        launched_exact = min(len(launch_worker_counts), intent.requested_exact_count)
        launch_wids = intent.demand.virtual_workload_ids[:launched_exact] + (None,) * (
            len(launch_worker_counts) - launched_exact
        )
        return PoolScalePlan(
            intent.pool,
            intent.live,
            intent.matching_supply,
            intent.target_worker_units,
            launch_worker_counts,
            launch_wids,
            frozenset(protected),
            frozenset(forced_drain),
            intent.shrink_since_update,
            intent.shrink_since_changed,
            intent.shrink_held,
            intent.acquisition_backoff,
            intent.withheld_worker_counts,
        )
