# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Managed asset staging contracts, byte accounting, and eviction planning."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass
from datetime import datetime

from eyvan.capacity.stage_policy import CellStagePolicy, StageEvictionPolicy
from eyvan.records import (
    CELL_STAGE_UNPROVEN_STATES,
    CellRecord,
    CellStageRecord,
    CellStageState,
    LeaseRecord,
    LeaseState,
    WorkloadRecord,
    WorkloadState,
)

_HOLDING_LEASE_STATES = frozenset({LeaseState.PENDING, LeaseState.ACTIVE, LeaseState.REVOKING, LeaseState.QUARANTINED})
_RUNNING_WORKLOAD_STATES = frozenset(
    {
        WorkloadState.LEASED,
        WorkloadState.DISPATCHING,
        WorkloadState.RUNNING,
        WorkloadState.CHECKPOINTING,
        WorkloadState.CANCELLING,
    }
)
MAX_STAGE_ACTIONS_PER_PASS = 32


class CellStageError(RuntimeError):
    """Base error raised by a cell stage executor."""


class CellStageInconclusiveError(CellStageError):
    """Transient/indeterminate staging failure (stage becomes UNKNOWN)."""


class CellStageRefusedError(CellStageError):
    """Permanent staging refusal (stage becomes BLOCKED)."""


class CellStageStaleError(CellStageError):
    """Executor rejected the request fence because the cell generation advanced."""


@dataclass(frozen=True, slots=True)
class CellStageRequest:
    """One fenced, byte-bounded instruction to a stage executor."""

    cell_id: str
    asset: str
    cell_generation: int
    fencing_token: str
    max_bytes: int


@dataclass(frozen=True, slots=True)
class CellStageMeasurement:
    """Observed size and optional digest for one staged asset."""

    size_bytes: int
    digest: str | None = None
    detail: str = ""


class CellStageExecutor(tp.Protocol):
    """Materialize, measure, and remove named assets on an execution host."""

    def measure(self, request: CellStageRequest) -> CellStageMeasurement: ...
    def stage(self, request: CellStageRequest) -> CellStageMeasurement: ...
    def evict(self, request: CellStageRequest) -> None: ...


@dataclass(frozen=True, slots=True)
class StageEviction:
    """One asset proposed for eviction and the bytes it releases."""

    asset: str
    reserved_bytes: int
    state: CellStageState
    last_used_at: datetime | None


@dataclass(frozen=True, slots=True)
class CellStageEvictionPlan:
    """Dry-run or live eviction plan for one cell."""

    cell_id: str
    cell_generation: int
    policy: StageEvictionPolicy
    charged_bytes: int
    budget_bytes: int
    wanted_bytes: int
    victims: tuple[StageEviction, ...] = ()
    protected_assets: tuple[str, ...] = ()
    shortfall_bytes: int = 0
    superseded_assets: tuple[str, ...] = ()

    @property
    def freed_bytes(self) -> int:
        return sum(v.reserved_bytes for v in self.victims)

    @property
    def deletes_anything(self) -> bool:
        return bool(self.victims)


def _describes(stage: CellStageRecord, cell: CellRecord) -> bool:
    return stage.cell_id == cell.id and stage.cell_generation == cell.generation


def charged_bytes(
    stages: tp.Iterable[CellStageRecord],
    *,
    cell: CellRecord,
    excluding: str | None = None,
) -> int:
    """Return bytes charged against ``cell``'s current-generation staging budget."""

    return sum(s.reserved_bytes for s in stages if _describes(s, cell) and s.asset != excluding)


def confirmed_stage_index(
    stages: tp.Iterable[CellStageRecord],
    cells: tp.Sequence[CellRecord],
) -> dict[str, tuple[str, ...]]:
    """Map each asset to cell IDs that provably hold it at their current generation."""

    by_id = {cell.id: cell for cell in cells}
    confirmed: dict[str, list[str]] = {}
    for stage in stages:
        cell = by_id.get(stage.cell_id)
        if cell is not None and stage.is_confirmed_on(cell):
            confirmed.setdefault(stage.asset, []).append(cell.id)
    return {asset: tuple(sorted(cids)) for asset, cids in confirmed.items()}


def declared_assets_on_cell(
    cell_id: str,
    workloads: tp.Sequence[WorkloadRecord],
    leases: tp.Sequence[LeaseRecord],
) -> frozenset[str]:
    """Return assets declared by active workloads currently holding ``cell_id``."""

    holders = {
        lease.workload_id for lease in leases if lease.cell_id == cell_id and lease.state in _HOLDING_LEASE_STATES
    }
    return frozenset(
        asset
        for w in workloads
        if w.id in holders and w.state in _RUNNING_WORKLOAD_STATES
        for asset in w.spec.named_assets
    )


def _ordering(policy: StageEvictionPolicy) -> tp.Callable[[CellStageRecord], tuple[object, ...]]:
    if policy is StageEvictionPolicy.LARGEST_FIRST:
        return lambda s: (-s.reserved_bytes, s.asset)
    return lambda s: ((0, 0.0) if s.last_used_at is None else (1, s.last_used_at.timestamp()), s.asset)


def plan_eviction(
    stages: tp.Sequence[CellStageRecord],
    *,
    cell: CellRecord,
    policy: CellStagePolicy,
    protected: tp.AbstractSet[str],
    wanted_bytes: int = 0,
) -> CellStageEvictionPlan:
    """Plan eviction victims to satisfy ``policy.budget_bytes`` plus ``wanted_bytes``."""

    if wanted_bytes < 0:
        raise ValueError("cell stage eviction wanted_bytes must not be negative")
    live = [s for s in stages if _describes(s, cell)]
    superseded = tuple(sorted(s.asset for s in stages if s.cell_id == cell.id and not _describes(s, cell)))
    charged = charged_bytes(stages, cell=cell)
    must_free = charged + wanted_bytes - policy.budget_bytes
    plan_protected = tuple(sorted(protected & {s.asset for s in live}))
    if must_free <= 0:
        return CellStageEvictionPlan(
            cell_id=cell.id,
            cell_generation=cell.generation,
            policy=policy.eviction,
            charged_bytes=charged,
            budget_bytes=policy.budget_bytes,
            wanted_bytes=wanted_bytes,
            protected_assets=plan_protected,
            superseded_assets=superseded,
        )
    candidates = [s for s in live if s.asset not in protected and s.state is not CellStageState.BLOCKED]
    victims: list[StageEviction] = []
    freed = 0
    for stage in sorted(candidates, key=_ordering(policy.eviction)):
        if freed >= must_free:
            break
        victims.append(StageEviction(stage.asset, stage.reserved_bytes, stage.state, stage.last_used_at))
        freed += stage.reserved_bytes
    return CellStageEvictionPlan(
        cell_id=cell.id,
        cell_generation=cell.generation,
        policy=policy.eviction,
        charged_bytes=charged,
        budget_bytes=policy.budget_bytes,
        wanted_bytes=wanted_bytes,
        victims=tuple(victims),
        protected_assets=plan_protected,
        shortfall_bytes=max(0, must_free - freed),
        superseded_assets=superseded,
    )


def stage_headroom_bytes(
    stages: tp.Iterable[CellStageRecord],
    *,
    cell: CellRecord,
    policy: CellStagePolicy,
    excluding: str | None = None,
) -> int:
    """Return the largest asset size this cell may currently admit."""

    return max(
        0, min(policy.max_stage_bytes, policy.budget_bytes - charged_bytes(stages, cell=cell, excluding=excluding))
    )


@dataclass(slots=True)
class StageOutcome:
    """Per-outcome counters for one staging or eviction pass."""

    staged: int = 0
    evicted: int = 0
    inconclusive: int = 0
    blocked: int = 0
    refused_by_budget: int = 0
    superseded: int = 0
    capped: int = 0
    actions: int = 0

    def exhausted(self, *, limit: int = MAX_STAGE_ACTIONS_PER_PASS) -> bool:
        return self.actions >= limit

    def as_counts(self) -> dict[str, int]:
        return {
            "staged": self.staged,
            "evicted": self.evicted,
            "inconclusive": self.inconclusive,
            "blocked": self.blocked,
            "refused_by_budget": self.refused_by_budget,
            "superseded": self.superseded,
            "capped": self.capped,
        }


__all__ = (
    "CELL_STAGE_UNPROVEN_STATES",
    "MAX_STAGE_ACTIONS_PER_PASS",
    "CellStageError",
    "CellStageEvictionPlan",
    "CellStageExecutor",
    "CellStageInconclusiveError",
    "CellStageMeasurement",
    "CellStagePolicy",
    "CellStageRefusedError",
    "CellStageRequest",
    "CellStageStaleError",
    "StageEviction",
    "StageEvictionPolicy",
    "StageOutcome",
    "charged_bytes",
    "confirmed_stage_index",
    "declared_assets_on_cell",
    "plan_eviction",
    "stage_headroom_bytes",
)
