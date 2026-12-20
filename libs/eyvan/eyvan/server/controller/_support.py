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

from eyvan import capacity as _cap
from eyvan import records as rec
from eyvan._internal.compat import StrEnum
from eyvan._internal.json_types import JsonObject
from eyvan.capacity.audit import CapacityReplacementReason
from eyvan.capacity.drivers.base import ExecutionWorkloadStatus
from eyvan.capacity.planning import cell_requires_replacement
from eyvan.secrets import redact_secret_material
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES

logger = logging.getLogger(__name__)
_CS = rec.CellState
_LS = rec.LeaseState
_WS = rec.WorkloadState
_OS = rec.OutboxState
_ES = ExecutionWorkloadStatus

_SHARED_TPU_QUOTA_SCHEDULING_REASON = "shared Spot TPU quota cannot fit this job's requested complete worker capacity"
_ACQUISITION_EXHAUSTED_SCHEDULING_REASON = rec.ACQUISITION_EXHAUSTED_SCHEDULING_REASON
_SECRET_OUTPUT_SUPPRESSED = "output suppressed for secret-bearing execution"

_PREEMPTION_TERMINAL_WORKLOAD_STATUSES = frozenset({_ES.STOPPED, _ES.FAILED, _ES.SUCCEEDED, _ES.LOST, _ES.NOT_FOUND})
_PREEMPTION_OWNED_TERMINAL_WORKLOAD_STATUSES = _PREEMPTION_TERMINAL_WORKLOAD_STATUSES
_RECOVERABLE_WORKLOAD_STATUSES = frozenset({_ES.PENDING, _ES.RUNNING})
_RETRIABLE_OUTBOX_STATES = frozenset({_OS.PENDING, _OS.PROCESSING, _OS.FAILED})
_ACTIVE_CAPACITY_APPLY_STATES = _RETRIABLE_OUTBOX_STATES
_CAPACITY_APPLY_PROVIDER_RPC_STARTED_KEY = "provider_rpc_started"

_LIVE_WORKLOAD_STATES: tp.Final[frozenset[rec.WorkloadState]] = frozenset(
    {_WS.LEASED, _WS.DISPATCHING, _WS.RUNNING, _WS.CHECKPOINTING, _WS.CANCELLING}
)
_NON_DELETED_CELL_STATES: tp.Final[frozenset[rec.CellState]] = frozenset(s for s in _CS if s is not _CS.DELETED)
_OBSERVABLE_CELL_STATES: tp.Final[frozenset[rec.CellState]] = frozenset({_CS.REGISTERING, _CS.READY, _CS.UNAVAILABLE})
_NON_TERMINAL_WORKLOAD_STATES: tp.Final[frozenset[rec.WorkloadState]] = frozenset(
    s for s in _WS if s not in TERMINAL_WORKLOAD_STATES
)
_PREEMPT_WL_STATES: tp.Final[frozenset[rec.WorkloadState]] = frozenset({_WS.CHECKPOINTING, _WS.CANCELLING})
_PREEMPT_LEASE_STATES: tp.Final[frozenset[rec.LeaseState]] = frozenset({_LS.REVOKING, _LS.QUARANTINED})
_QUARANTINABLE_LEASE_STATES: tp.Final[frozenset[rec.LeaseState]] = frozenset({_LS.PENDING, _LS.ACTIVE, _LS.REVOKING})

_T = tp.TypeVar("_T")
_R = tp.TypeVar("_R")


async def run_bounded(items: tp.Iterable[_T], fn: tp.Callable[[_T], tp.Awaitable[_R]], *, concurrency: int) -> list[_R]:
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
    pending = [task for task in tasks if not task.done()]
    if not pending:
        return
    _done, unfinished = await asyncio.wait(pending, timeout=timeout_s)
    for task in unfinished:
        task.cancel()
    if unfinished:
        await asyncio.gather(*unfinished, return_exceptions=True)


async def poll_until(
    probe: tp.Callable[[], tp.Awaitable[_R]],
    *,
    is_done: tp.Callable[[_R], bool],
    timeout_s: float,
    poll_s: float,
    timeout_msg: str | None = None,
) -> tuple[_R, bool]:
    loop = asyncio.get_running_loop()
    if timeout_s <= 0:
        res = await probe()
        return res, is_done(res)
    deadline = loop.time() + timeout_s
    while True:
        res = await probe()
        if is_done(res):
            return res, True
        if (remaining := deadline - loop.time()) <= 0:
            if timeout_msg is not None:
                raise TimeoutError(timeout_msg)
            return res, False
        await asyncio.sleep(min(poll_s, remaining))


async def load_missing_records(
    existing: dict[str, _T], needed_ids: tp.Iterable[str], getter: tp.Callable[[str], tp.Awaitable[_T | None]]
) -> dict[str, _T]:
    for item_id in sorted(set(needed_ids) - existing.keys()):
        if (found := await getter(item_id)) is not None:
            existing[item_id] = found
    return existing


def redact_for_workload(workload: rec.WorkloadRecord | None, text: str) -> str:
    return (
        _SECRET_OUTPUT_SUPPRESSED
        if workload is not None and workload.spec.secret_mounts
        else redact_secret_material(text)
    )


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
) -> rec.AuditEvent:
    return rec.AuditEvent(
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
        if revision is None or (entry := self._entries.get(key)) is None:
            return False, None
        cached_rev, value = entry
        if cached_rev != revision:
            del self._entries[key]
            return False, None
        return True, value

    def set(self, key: str, value: tp.Any, revision: int | None) -> None:
        if revision is not None:
            self._entries[key] = (revision, value)

    def invalidate(self, *keys: str) -> None:
        if not keys:
            self._entries.clear()
        else:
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
                    self._closing = is_closing = True
                    await self._condition.wait_for(lambda: self._active_mutations == 0)
                yield
            finally:
                if is_closing:
                    async with self._condition:
                        self._closing = False
                        self._condition.notify_all()


class StaleOutboxCommand(RuntimeError):
    """An at-least-once command no longer owns the current aggregate generation."""


class ReclaimClaimTimeout(TimeoutError):
    """Retry via the outbox: repeated renewals outpaced a read or an unsent mutation."""


class CapacityApplySuperseded(StaleOutboxCommand):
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
    model_config = ConfigDict(extra="forbid", frozen=True)
    workload_id: str = Field(min_length=1, max_length=96)
    lease_id: str = Field(min_length=1, max_length=96)
    cell_id: str = Field(min_length=1, max_length=96)
    generation: int = Field(ge=0, strict=True)
    checkpoint: bool = Field(strict=True)
    grace_period_seconds: int = Field(ge=0, strict=True)
    hook: str | None
    output_uri: str | None
    workload_state: rec.WorkloadState
    lease_state: rec.LeaseState

    @model_validator(mode="after")
    def validate_restore_states(self) -> _PreemptionVictim:
        if self.workload_state not in {_WS.LEASED, _WS.DISPATCHING, _WS.RUNNING}:
            raise ValueError("preemption victim has an invalid workload restore state")
        if self.lease_state not in {_LS.PENDING, _LS.ACTIVE, _LS.QUARANTINED}:
            raise ValueError("preemption victim has an invalid lease restore state")
        return self


class _DispatchLeaseMembership(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    lease_id: str = Field(min_length=1, max_length=96)
    lease_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_membership(self) -> _DispatchLeaseMembership:
        if self.lease_ids:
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
    pass


class _PreemptionVictimOutcomes(RootModel[dict[str, _PreemptionVictimOutcome]]):
    pass


class _PreemptionStoppedVictims(RootModel[list[str]]):
    pass


@dataclass(frozen=True, slots=True)
class LeaderPhase:
    name: str
    run: tp.Callable[[], tp.Awaitable[object]]
    interval_s: float | None = None
    zero_interval_disables: bool = False
    requires: tuple[str, ...] = ()
    background: bool = False
    invalidates: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _LaunchedCheckpointHook:
    cell: rec.CellRecord
    remote_id: str
    lease_id: str
    generation: int
    fencing_token: str


class LeaderElector(tp.Protocol):
    async def acquire(self) -> bool: ...
    async def release(self) -> None: ...


class _UnreachableAgentBackoff:
    def __init__(self, *, base_s: float, max_s: float) -> None:
        self._base_s = base_s
        self._max_s = max_s
        self._failures: dict[tuple[str, int], tuple[int, datetime]] = {}

    @property
    def enabled(self) -> bool:
        return self._base_s > 0 and self._max_s > 0

    def ready(self, cell: rec.CellRecord, now: datetime) -> bool:
        entry = self._failures.get((cell.id, cell.generation))
        return entry is None or not self.enabled or now >= entry[1]

    def backing_off(self, cell: rec.CellRecord) -> bool:
        return (cell.id, cell.generation) in self._failures

    def failed(self, cell: rec.CellRecord, now: datetime) -> bool:
        key = (cell.id, cell.generation)
        count = self._failures[key][0] + 1 if key in self._failures else 1
        delay_s = min(self._max_s, self._base_s * 2 ** min(count - 2, 30)) if self.enabled and count > 1 else 0.0
        self._failures[key] = (count, now + timedelta(seconds=delay_s))
        return count == 1

    def succeeded(self, cell: rec.CellRecord) -> bool:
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
    def __init__(self, *, base_s: float = 600.0, max_s: float = 3600.0) -> None:
        self._base_s = base_s
        self._max_s = max_s
        self._scopes: dict[str, _StaleBuildScopeState] = {}

    @staticmethod
    def scope_for(cell: rec.CellRecord) -> str:
        return (
            f"pool:{cell.pool_id}"
            if cell.pool_id
            else (f"endpoint:{cell.endpoint}" if cell.endpoint else f"cell:{cell.id}")
        )

    @staticmethod
    def _is_agent_only_skew(description: str) -> bool:
        return description.startswith("agent ") and "worker " not in description

    def record_healthy_scopes(self, scopes: tp.Iterable[str]) -> None:
        for scope in scopes:
            self._scopes.pop(scope, None)

    def should_drain(
        self, cell: rec.CellRecord, *, signature: tuple[str, str], now: datetime
    ) -> tuple[bool, float, bool]:
        state = self._scopes.get(self.scope_for(cell))
        if state is None or state.signature != signature or cell.id in state.drained_cell_ids:
            return True, 0.0, False
        if cell.created_at <= state.first_drain_at and state.suppressed_until is None:
            return True, 0.0, False
        if state.suppressed_until is not None and now < state.suppressed_until:
            return False, max(0.0, (state.suppressed_until - now).total_seconds()), False
        if state.suppressed_until is not None and not self._is_agent_only_skew(signature[1]):
            state.first_drain_at = max(now, cell.created_at)
            state.suppressed_until = None
            return True, 0.0, False
        state.suppression_count += 1
        delay_s = min(self._max_s, self._base_s * (2 ** min(state.suppression_count - 1, 10)))
        state.suppressed_until = now + timedelta(seconds=delay_s)
        return False, delay_s, True

    def record_drained(self, cell: rec.CellRecord, *, signature: tuple[str, str], now: datetime) -> None:
        scope = self.scope_for(cell)
        state = self._scopes.get(scope)
        if state is None or state.signature != signature:
            self._scopes[scope] = _StaleBuildScopeState(signature, max(now, cell.created_at), {cell.id})
            return
        state.drained_cell_ids.add(cell.id)
        if cell.created_at > state.first_drain_at:
            state.first_drain_at = cell.created_at

    def retain_scopes(self, active_scopes: tp.Collection[str]) -> None:
        for scope in [k for k in self._scopes if k not in active_scopes]:
            del self._scopes[scope]


class SingleProcessLeader:
    async def acquire(self) -> bool:
        return True

    async def release(self) -> None:
        return None


def _system_principal() -> rec.Principal:
    return rec.Principal(subject="eyvan-controller", grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))


def _api_resources(resources) -> rec.ResourceHours:
    values = {name: float(value) for name, value in resources.items()}
    known = {name: values.pop(name, 0) for name in ("cpu", "memory_gib", "gpu", "tpu")}
    return rec.ResourceHours(**known, custom=values)


def _provider_phase_group(phase: _cap.CapacityStatus | None) -> _cap.CapacityStatus | _ProviderPhaseGroup | None:
    if phase is _cap.CapacityStatus.REQUESTING:
        return _ProviderPhaseGroup.REQUESTING
    if phase in _cap.QUEUED_CAPACITY_STATUSES:
        return _ProviderPhaseGroup.QUEUED
    if phase in _cap.PENDING_CAPACITY_STATUSES:
        return _ProviderPhaseGroup.PROVISIONING
    return phase


def _provider_phase_start(cell: rec.CellRecord, remote_state: _cap.CapacityStatus, observed_at: datetime) -> datetime:
    if cell.provider_phase_started_at is not None and _provider_phase_group(
        cell.provider_phase
    ) == _provider_phase_group(remote_state):
        return cell.provider_phase_started_at
    return observed_at


def _replacement_reason(cell: rec.CellRecord, pool: rec.CapacityPoolRecord) -> CapacityReplacementReason:
    if cell.provider_phase in _cap.DEFINITIVE_CAPACITY_LOSS_STATUSES:
        return CapacityReplacementReason.PROVIDER_LOST
    if cell_requires_replacement(cell, pool):
        return CapacityReplacementReason.TEMPLATE_CHANGED
    return (
        CapacityReplacementReason.PROVISIONING_TIMEOUT
        if cell.state is _CS.REGISTERING
        else CapacityReplacementReason.UNHEALTHY
    )
