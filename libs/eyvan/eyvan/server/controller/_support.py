# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared constants, errors, concurrency helpers, and value types for controller mixins."""

from __future__ import annotations

import asyncio
import logging
import typing as tp
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator

from eyvan._internal.compat import StrEnum
from eyvan._internal.json_types import JsonObject
from eyvan.capacity import (
    DEFINITIVE_CAPACITY_LOSS_STATUSES,
    PENDING_CAPACITY_STATUSES,
    QUEUED_CAPACITY_STATUSES,
    CapacityStatus,
)
from eyvan.capacity.audit import CapacityReplacementReason
from eyvan.capacity.drivers.base import ExecutionWorkloadStatus
from eyvan.capacity.planning import cell_requires_replacement
from eyvan.records import (
    ACQUISITION_EXHAUSTED_SCHEDULING_REASON,
    AuditEvent,
    CapacityPoolRecord,
    CellRecord,
    CellState,
    LeaseState,
    OutboxState,
    Principal,
    ResourceHours,
    Role,
    RoleGrant,
    WorkloadRecord,
    WorkloadState,
)
from eyvan.secrets import redact_secret_material
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES

logger = logging.getLogger(__name__)

_SHARED_TPU_QUOTA_SCHEDULING_REASON = "shared Spot TPU quota cannot fit this job's requested complete worker capacity"
_ACQUISITION_EXHAUSTED_SCHEDULING_REASON = ACQUISITION_EXHAUSTED_SCHEDULING_REASON
_SECRET_OUTPUT_SUPPRESSED = "output suppressed for secret-bearing execution"

_PREEMPTION_TERMINAL_WORKLOAD_STATUSES = frozenset(
    {
        ExecutionWorkloadStatus.STOPPED,
        ExecutionWorkloadStatus.FAILED,
        ExecutionWorkloadStatus.SUCCEEDED,
        ExecutionWorkloadStatus.LOST,
        ExecutionWorkloadStatus.NOT_FOUND,
    }
)
_PREEMPTION_OWNED_TERMINAL_WORKLOAD_STATUSES = _PREEMPTION_TERMINAL_WORKLOAD_STATUSES
_RECOVERABLE_WORKLOAD_STATUSES = frozenset({ExecutionWorkloadStatus.PENDING, ExecutionWorkloadStatus.RUNNING})
_RETRIABLE_OUTBOX_STATES = frozenset({OutboxState.PENDING, OutboxState.PROCESSING, OutboxState.FAILED})
_ACTIVE_CAPACITY_APPLY_STATES = _RETRIABLE_OUTBOX_STATES
_CAPACITY_APPLY_PROVIDER_RPC_STARTED_KEY = "provider_rpc_started"

_LIVE_WORKLOAD_STATES: tp.Final[frozenset[WorkloadState]] = frozenset(
    {
        WorkloadState.LEASED,
        WorkloadState.DISPATCHING,
        WorkloadState.RUNNING,
        WorkloadState.CHECKPOINTING,
        WorkloadState.CANCELLING,
    }
)
_NON_DELETED_CELL_STATES: tp.Final[frozenset[CellState]] = frozenset(
    state for state in CellState if state is not CellState.DELETED
)
_OBSERVABLE_CELL_STATES: tp.Final[frozenset[CellState]] = frozenset(
    {CellState.REGISTERING, CellState.READY, CellState.UNAVAILABLE}
)
_NON_TERMINAL_WORKLOAD_STATES: tp.Final[frozenset[WorkloadState]] = frozenset(
    state for state in WorkloadState if state not in TERMINAL_WORKLOAD_STATES
)
_QUARANTINABLE_LEASE_STATES: tp.Final[frozenset[LeaseState]] = frozenset(
    {LeaseState.PENDING, LeaseState.ACTIVE, LeaseState.REVOKING}
)

_T = tp.TypeVar("_T")
_R = tp.TypeVar("_R")


async def run_bounded(
    items: tp.Iterable[_T],
    fn: tp.Callable[[_T], tp.Awaitable[_R]],
    *,
    concurrency: int,
) -> list[_R]:
    """Run ``fn`` over ``items`` with an ``asyncio.Semaphore`` concurrency cap."""

    batch = list(items)
    if not batch:
        return []
    if concurrency <= 1 or len(batch) == 1:
        return [await fn(item) for item in batch]
    gate = asyncio.Semaphore(concurrency)

    async def _one(item: _T) -> _R:
        async with gate:
            return await fn(item)

    return list(await asyncio.gather(*(_one(item) for item in batch)))


async def drain_tasks(tasks: tp.Iterable[asyncio.Task[tp.Any]], *, timeout_s: float) -> None:
    """Wait up to ``timeout_s`` for tasks, then cancel and await any stragglers."""

    pending = [task for task in tasks if not task.done()]
    if not pending:
        return
    _done, unfinished = await asyncio.wait(pending, timeout=timeout_s)
    for task in unfinished:
        task.cancel()
    if unfinished:
        await asyncio.gather(*unfinished, return_exceptions=True)


async def load_missing_records(
    existing: dict[str, _T],
    needed_ids: tp.Iterable[str],
    getter: tp.Callable[[str], tp.Awaitable[_T | None]],
) -> dict[str, _T]:
    """Hydrate any IDs absent from ``existing`` using ``getter`` in sorted order."""

    for item_id in sorted(set(needed_ids) - existing.keys()):
        found = await getter(item_id)
        if found is not None:
            existing[item_id] = found
    return existing


def redact_for_workload(workload: WorkloadRecord | None, text: str) -> str:
    """Suppress or redact diagnostic text for a workload."""

    if workload is not None and workload.spec.secret_mounts:
        return _SECRET_OUTPUT_SUPPRESSED
    return redact_secret_material(text)


def new_audit_event(
    *,
    actor: str,
    org_id: str | None = None,
    project_id: str | None = None,
    entity_type: str,
    entity_id: str,
    action: str,
    previous_state: str | None = None,
    new_state: str | None = None,
    payload: JsonObject | None = None,
) -> AuditEvent:
    """Construct a controller AuditEvent with a fresh ``evt_`` identifier."""

    return AuditEvent(
        id=f"evt_{uuid.uuid4().hex}",
        actor=actor,
        org_id=org_id,
        project_id=project_id,
        entity_type=entity_type,
        entity_id=entity_id,
        action=action,
        previous_state=previous_state,
        new_state=new_state,
        payload=payload or {},
    )


class _LeaderCycleCache:
    """Short-lived per-cycle read cache invalidated on revision bumps or mutations."""

    __slots__ = ("_entries",)

    def __init__(self) -> None:
        self._entries: dict[str, tuple[int | None, tp.Any]] = {}

    def get(self, key: str, revision: int | None) -> tuple[bool, tp.Any]:
        entry = self._entries.get(key)
        if entry is None:
            return False, None
        cached_rev, value = entry
        if revision is not None and cached_rev != revision:
            del self._entries[key]
            return False, None
        return True, value

    def set(self, key: str, value: tp.Any, revision: int | None) -> None:
        self._entries[key] = (revision, value)

    def invalidate(self, *keys: str) -> None:
        if not keys:
            self._entries.clear()
            return
        for key in keys:
            self._entries.pop(key, None)


class _FleetCapacityGate:
    """Allow concurrent cell work while a fleet mutation briefly closes admission."""

    def __init__(self) -> None:
        self._condition = asyncio.Condition()
        self._writer_lock = asyncio.Lock()
        self._closing = False
        self._active_mutations = 0

    @asynccontextmanager
    async def operation(self) -> tp.AsyncIterator[None]:
        async with self._condition:
            await self._condition.wait_for(lambda: not self._closing)
        yield

    @asynccontextmanager
    async def mutation(self) -> tp.AsyncIterator[None]:
        async with self._condition:
            await self._condition.wait_for(lambda: not self._closing)
            self._active_mutations += 1
        try:
            yield
        finally:
            async with self._condition:
                self._active_mutations -= 1
                if self._active_mutations == 0:
                    self._condition.notify_all()

    @asynccontextmanager
    async def closing(self) -> tp.AsyncIterator[None]:
        async with self._writer_lock:
            is_closing = False
            try:
                async with self._condition:
                    self._closing = True
                    is_closing = True
                    await self._condition.wait_for(lambda: self._active_mutations == 0)
                yield
            finally:
                if is_closing:
                    async with self._condition:
                        self._closing = False
                        self._condition.notify_all()


class StaleOutboxCommand(RuntimeError):
    """An at-least-once command no longer owns the current aggregate generation."""


class CapacityApplySuperseded(StaleOutboxCommand):
    """A capacity apply no longer has a live desired cell to provision."""

    def __init__(self, message: str, *, provider_diagnostic: str | None = None) -> None:
        super().__init__(message)
        self.provider_diagnostic = provider_diagnostic


class PreemptionCheckpointError(RuntimeError):
    """A preemption checkpoint phase failed before any victim was stopped."""


class _PreemptionVictimOutcome(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    PREEMPTED = "preempted"


class _ProviderPhaseGroup(StrEnum):
    REQUESTING = "REQUESTING"
    QUEUED = "QUEUED"
    PROVISIONING = "PROVISIONING"


class _PreemptionVictim(BaseModel):
    """Strict durable identity and rollback state for one preemption victim."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    workload_id: str = Field(min_length=1, max_length=96)
    lease_id: str = Field(min_length=1, max_length=96)
    cell_id: str = Field(min_length=1, max_length=96)
    generation: int = Field(ge=0, strict=True)
    checkpoint: bool = Field(strict=True)
    grace_period_seconds: int = Field(ge=0, strict=True)
    hook: str | None
    output_uri: str | None
    workload_state: WorkloadState
    lease_state: LeaseState

    @model_validator(mode="after")
    def validate_restore_states(self) -> _PreemptionVictim:
        if self.workload_state not in {WorkloadState.LEASED, WorkloadState.DISPATCHING, WorkloadState.RUNNING}:
            raise ValueError("preemption victim has an invalid workload restore state")
        if self.lease_state not in {LeaseState.PENDING, LeaseState.ACTIVE, LeaseState.QUARANTINED}:
            raise ValueError("preemption victim has an invalid lease restore state")
        return self


class _DispatchLeaseMembership(BaseModel):
    """Validated lease membership that a workload-dispatch command may submit."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    lease_id: str = Field(min_length=1, max_length=96)
    lease_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_membership(self) -> _DispatchLeaseMembership:
        if not self.lease_ids:
            return self
        if len(self.lease_ids) < 2:
            raise ValueError("dispatch lease_ids must contain a complete group")
        if len(self.lease_ids) != len(set(self.lease_ids)):
            raise ValueError("dispatch lease_ids must not contain duplicates")
        if self.lease_ids[0] != self.lease_id:
            raise ValueError("dispatch leader lease must be the first group member")
        return self

    @property
    def ids(self) -> tuple[str, ...]:
        return self.lease_ids or (self.lease_id,)


class _PreemptionCheckpointUris(RootModel[dict[str, str | None]]):
    """Validated durable checkpoint outputs keyed by victim workload ID."""


class _PreemptionVictimOutcomes(RootModel[dict[str, _PreemptionVictimOutcome]]):
    """Validated durable terminal outcomes keyed by victim lease ID."""


class _PreemptionStoppedVictims(RootModel[list[str]]):
    """Validated durable ordered set of stopped victim lease IDs."""


@dataclass(frozen=True, slots=True)
class LeaderPhase:
    """One step of the leader cycle, with its cadence and freshness policy."""

    name: str
    run: tp.Callable[[], tp.Awaitable[object]]
    interval_s: float | None = None
    zero_interval_disables: bool = False
    requires: tuple[str, ...] = ()
    background: bool = False
    invalidates: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _LaunchedCheckpointHook:
    """A checkpoint hook unit started by this preemption attempt."""

    cell: CellRecord
    remote_id: str
    lease_id: str
    generation: int
    fencing_token: str


class LeaderElector(tp.Protocol):
    """Exclusive ownership for global scheduling decisions."""

    async def acquire(self) -> bool: ...

    async def release(self) -> None: ...


class _UnreachableAgentBackoff:
    """Exponential backoff per (cell_id, generation) for unreachable cell agents."""

    def __init__(self, *, base_s: float, max_s: float) -> None:
        self._base_s = base_s
        self._max_s = max_s
        self._failures: dict[tuple[str, int], tuple[int, datetime]] = {}

    @property
    def enabled(self) -> bool:
        return self._base_s > 0 and self._max_s > 0

    def ready(self, cell: CellRecord, now: datetime) -> bool:
        entry = self._failures.get((cell.id, cell.generation))
        return entry is None or not self.enabled or now >= entry[1]

    def backing_off(self, cell: CellRecord) -> bool:
        return (cell.id, cell.generation) in self._failures

    def failed(self, cell: CellRecord, now: datetime) -> bool:
        key = (cell.id, cell.generation)
        count = self._failures[key][0] + 1 if key in self._failures else 1
        delay_s = min(self._max_s, self._base_s * 2 ** min(count - 2, 30)) if self.enabled and count > 1 else 0.0
        self._failures[key] = (count, now + timedelta(seconds=delay_s))
        return count == 1

    def succeeded(self, cell: CellRecord) -> bool:
        return self._failures.pop((cell.id, cell.generation), None) is not None

    def retain(self, keys: tp.Collection[tuple[str, int]]) -> None:
        for key in [k for k in self._failures if k not in keys]:
            del self._failures[key]


@dataclass(slots=True)
class _StaleBuildScopeState:
    signature: tuple[str, str]
    first_drain_at: datetime
    drained_cell_ids: set[str]
    suppressed_until: datetime | None = None
    suppression_count: int = 0


class _StaleBuildRecycleBreaker:
    """Stop automatic stale-build recycling from entering an infinite churn loop."""

    def __init__(self, *, base_s: float = 600.0, max_s: float = 3600.0) -> None:
        self._base_s = base_s
        self._max_s = max_s
        self._scopes: dict[str, _StaleBuildScopeState] = {}

    @staticmethod
    def scope_for(cell: CellRecord) -> str:
        if cell.pool_id:
            return f"pool:{cell.pool_id}"
        if cell.endpoint:
            return f"endpoint:{cell.endpoint}"
        return f"cell:{cell.id}"

    @staticmethod
    def _is_agent_only_skew(description: str) -> bool:
        return description.startswith("agent ") and "worker " not in description

    def record_healthy_scopes(self, scopes: tp.Iterable[str]) -> None:
        for scope in scopes:
            self._scopes.pop(scope, None)

    def should_drain(
        self,
        cell: CellRecord,
        *,
        signature: tuple[str, str],
        now: datetime,
    ) -> tuple[bool, float, bool]:
        scope = self.scope_for(cell)
        state = self._scopes.get(scope)
        if state is None or state.signature != signature or cell.id in state.drained_cell_ids:
            return True, 0.0, False
        if cell.created_at <= state.first_drain_at and state.suppressed_until is None:
            return True, 0.0, False
        if state.suppressed_until is not None and now < state.suppressed_until:
            return False, max(0.0, (state.suppressed_until - now).total_seconds()), False

        _head_digest, description = signature
        if state.suppressed_until is not None and not self._is_agent_only_skew(description):
            state.first_drain_at = max(now, cell.created_at)
            state.suppressed_until = None
            return True, 0.0, False

        state.suppression_count += 1
        delay_s = min(self._max_s, self._base_s * (2 ** min(state.suppression_count - 1, 10)))
        state.suppressed_until = now + timedelta(seconds=delay_s)
        return False, delay_s, True

    def record_drained(self, cell: CellRecord, *, signature: tuple[str, str], now: datetime) -> None:
        scope = self.scope_for(cell)
        state = self._scopes.get(scope)
        if state is None or state.signature != signature:
            self._scopes[scope] = _StaleBuildScopeState(
                signature=signature,
                first_drain_at=max(now, cell.created_at),
                drained_cell_ids={cell.id},
            )
            return
        state.drained_cell_ids.add(cell.id)
        if cell.created_at > state.first_drain_at:
            state.first_drain_at = cell.created_at

    def retain_scopes(self, active_scopes: tp.Collection[str]) -> None:
        for scope in [key for key in self._scopes if key not in active_scopes]:
            del self._scopes[scope]


class SingleProcessLeader:
    """Leader implementation for single-process repositories."""

    async def acquire(self) -> bool:
        return True

    async def release(self) -> None:
        return None


def _system_principal() -> Principal:
    return Principal(subject="eyvan-controller", grants=(RoleGrant(role=Role.FLEET_ADMIN),))


def _api_resources(resources) -> ResourceHours:
    values = {name: float(value) for name, value in resources.items()}
    known = {name: values.pop(name, 0) for name in ("cpu", "memory_gib", "gpu", "tpu")}
    return ResourceHours(**known, custom=values)


def _provider_phase_group(phase: CapacityStatus | None) -> CapacityStatus | _ProviderPhaseGroup | None:
    if phase is CapacityStatus.REQUESTING:
        return _ProviderPhaseGroup.REQUESTING
    if phase in QUEUED_CAPACITY_STATUSES:
        return _ProviderPhaseGroup.QUEUED
    if phase in PENDING_CAPACITY_STATUSES:
        return _ProviderPhaseGroup.PROVISIONING
    return phase


def _provider_phase_start(cell: CellRecord, remote_state: CapacityStatus, observed_at: datetime) -> datetime:
    if cell.provider_phase_started_at is not None and _provider_phase_group(
        cell.provider_phase
    ) == _provider_phase_group(remote_state):
        return cell.provider_phase_started_at
    return observed_at


def _replacement_reason(cell: CellRecord, pool: CapacityPoolRecord) -> CapacityReplacementReason:
    if cell.provider_phase in DEFINITIVE_CAPACITY_LOSS_STATUSES:
        return CapacityReplacementReason.PROVIDER_LOST
    if cell_requires_replacement(cell, pool):
        return CapacityReplacementReason.TEMPLATE_CHANGED
    if cell.state is CellState.REGISTERING:
        return CapacityReplacementReason.PROVISIONING_TIMEOUT
    return CapacityReplacementReason.UNHEALTHY
