# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Managed asset staging contracts, byte accounting, and eviction planning."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass
from datetime import datetime

from eyvan import records as rec
from eyvan.capacity.stage_policy import CellStagePolicy, StageEvictionPolicy
from eyvan.records import CELL_STAGE_UNPROVEN_STATES

_HOLDING_LEASE_STATES = frozenset(
    {rec.LeaseState.PENDING, rec.LeaseState.ACTIVE, rec.LeaseState.REVOKING, rec.LeaseState.QUARANTINED}
)
_RUNNING_WORKLOAD_STATES = frozenset(
    {
        rec.WorkloadState.LEASED,
        rec.WorkloadState.DISPATCHING,
        rec.WorkloadState.RUNNING,
        rec.WorkloadState.CHECKPOINTING,
        rec.WorkloadState.CANCELLING,
    }
)
MAX_STAGE_ACTIONS_PER_PASS = 32
_COUNT_FIELDS = ("staged", "evicted", "inconclusive", "blocked", "refused_by_budget", "superseded", "capped")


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
    cell_id: str
    asset: str
    cell_generation: int
    fencing_token: str
    max_bytes: int


@dataclass(frozen=True, slots=True)
class CellStageMeasurement:
    size_bytes: int
    digest: str | None = None
    detail: str = ""


class CellStageExecutor(tp.Protocol):
    def measure(self, request: CellStageRequest) -> CellStageMeasurement: ...
    def stage(self, request: CellStageRequest) -> CellStageMeasurement: ...
    def evict(self, request: CellStageRequest) -> None: ...


@dataclass(frozen=True, slots=True)
class StageEviction:
    asset: str
    reserved_bytes: int
    state: rec.CellStageState
    last_used_at: datetime | None


@dataclass(frozen=True, slots=True)
class CellStageEvictionPlan:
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


def _describes(stage: rec.CellStageRecord, cell: rec.CellRecord) -> bool:
    return stage.cell_id == cell.id and stage.cell_generation == cell.generation


def charged_bytes(
    stages: tp.Iterable[rec.CellStageRecord], *, cell: rec.CellRecord, excluding: str | None = None
) -> int:
    return sum(s.reserved_bytes for s in stages if _describes(s, cell) and s.asset != excluding)


def confirmed_stage_index(
    stages: tp.Iterable[rec.CellStageRecord], cells: tp.Sequence[rec.CellRecord]
) -> dict[str, tuple[str, ...]]:
    by_id = {c.id: c for c in cells}
    confirmed: dict[str, list[str]] = {}
    for stage in stages:
        if (cell := by_id.get(stage.cell_id)) is not None and stage.is_confirmed_on(cell):
            confirmed.setdefault(stage.asset, []).append(cell.id)
    return {asset: tuple(sorted(cids)) for asset, cids in confirmed.items()}


def declared_assets_on_cell(
    cell_id: str, workloads: tp.Sequence[rec.WorkloadRecord], leases: tp.Sequence[rec.LeaseRecord]
) -> frozenset[str]:
    holders = {ls.workload_id for ls in leases if ls.cell_id == cell_id and ls.state in _HOLDING_LEASE_STATES}
    return frozenset(
        a for w in workloads if w.id in holders and w.state in _RUNNING_WORKLOAD_STATES for a in w.spec.named_assets
    )


def _ordering(policy: StageEvictionPolicy) -> tp.Callable[[rec.CellStageRecord], tuple[object, ...]]:
    if policy is StageEvictionPolicy.LARGEST_FIRST:
        return lambda s: (-s.reserved_bytes, s.asset)
    return lambda s: ((0, 0.0) if s.last_used_at is None else (1, s.last_used_at.timestamp()), s.asset)


def plan_eviction(
    stages: tp.Sequence[rec.CellStageRecord],
    *,
    cell: rec.CellRecord,
    policy: CellStagePolicy,
    protected: tp.AbstractSet[str],
    wanted_bytes: int = 0,
) -> CellStageEvictionPlan:
    if wanted_bytes < 0:
        raise ValueError("cell stage eviction wanted_bytes must not be negative")
    live = [s for s in stages if _describes(s, cell)]
    superseded = tuple(sorted(s.asset for s in stages if s.cell_id == cell.id and not _describes(s, cell)))
    charged = charged_bytes(stages, cell=cell)
    must_free = charged + wanted_bytes - policy.budget_bytes
    plan_protected = tuple(sorted(protected & {s.asset for s in live}))
    victims: list[StageEviction] = []
    freed = 0
    if must_free > 0:
        candidates = [s for s in live if s.asset not in protected and s.state is not rec.CellStageState.BLOCKED]
        for s in sorted(candidates, key=_ordering(policy.eviction)):
            if freed >= must_free:
                break
            victims.append(StageEviction(s.asset, s.reserved_bytes, s.state, s.last_used_at))
            freed += s.reserved_bytes
    return CellStageEvictionPlan(
        cell_id=cell.id,
        cell_generation=cell.generation,
        policy=policy.eviction,
        charged_bytes=charged,
        budget_bytes=policy.budget_bytes,
        wanted_bytes=wanted_bytes,
        victims=tuple(victims),
        protected_assets=plan_protected,
        shortfall_bytes=max(0, must_free - freed) if must_free > 0 else 0,
        superseded_assets=superseded,
    )


def stage_headroom_bytes(
    stages: tp.Iterable[rec.CellStageRecord],
    *,
    cell: rec.CellRecord,
    policy: CellStagePolicy,
    excluding: str | None = None,
) -> int:
    return max(
        0, min(policy.max_stage_bytes, policy.budget_bytes - charged_bytes(stages, cell=cell, excluding=excluding))
    )


@dataclass(slots=True)
class StageOutcome:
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
        return {k: getattr(self, k) for k in _COUNT_FIELDS}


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
