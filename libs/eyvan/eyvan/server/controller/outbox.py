# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Claiming, delivering, and recovering durable outbox commands."""

from __future__ import annotations

import asyncio
import logging
import typing as tp
from datetime import datetime, timedelta

from pydantic import ValidationError

from eyvan._internal.correlation import traced_operation
from eyvan._internal.observability import trace_span
from eyvan._internal.trace_context import remote_trace_parent
from eyvan.capacity.audit import CapacityLifecycleEvent
from eyvan.capacity.drivers.base import CapacityProviderFailureCode
from eyvan.records import CellState, OutboxRecord, OutboxState, WorkloadRecord, WorkloadState, utcnow
from eyvan.secrets import redact_secret_material
from eyvan.server.controller._support import (
    _RETRIABLE_OUTBOX_STATES,
    _SECRET_OUTPUT_SUPPRESSED,
    CapacityApplySuperseded,
    StaleOutboxCommand,
    _DispatchLeaseMembership,
    logger,
)
from eyvan.server.service.errors import ConflictError, NotFoundError
from eyvan.worker.agent.client import (
    CellAgentBusyError,
    CellAgentCapacityProviderError,
    CellAgentInvalidConfigurationError,
    CellAgentStaleMutationError,
    CellAgentUnavailableError,
    CellAgentUnsupportedCapabilityError,
)

_TRANSIENT_RETRY_CEILING_S = 60
_STUCK_COMMAND_S = 300.0

_CELL_STALE_STATE_BY_TOPIC: tp.Final[dict[str, CellState]] = {
    "capacity.drain": CellState.DRAINING,
    "capacity.release": CellState.DELETING,
}
_WORKLOAD_STALE_STATE_BY_TOPIC: tp.Final[dict[str, WorkloadState]] = {
    "workload.dispatch": WorkloadState.LEASED,
    "workload.cancel": WorkloadState.CANCELLING,
    "workload.checkpoint": WorkloadState.CHECKPOINTING,
}
_DISPATCH_METHOD_BY_TOPIC: tp.Final[dict[str, str]] = {
    "capacity.apply": "_dispatch_capacity",
    "capacity.drain": "_dispatch_capacity_drain",
    "capacity.release": "_dispatch_capacity_release",
    "workload.dispatch": "_dispatch_workload",
    "workload.cancel": "_dispatch_cancel",
    "workload.checkpoint": "_dispatch_checkpoint",
    "workload.preempt": "_dispatch_preemption",
    "workload.reclaim": "_dispatch_reclaim",
}


def _exception_origin(exc: BaseException) -> str:
    """Return exception class name and innermost Eyvan code location (secret-safe)."""

    location = ""
    traceback = exc.__traceback__
    while traceback is not None:
        frame = traceback.tb_frame
        module = str(frame.f_globals.get("__name__", ""))
        if module.startswith("eyvan."):
            location = f" in {module}.{frame.f_code.co_name}:{traceback.tb_lineno}"
        traceback = traceback.tb_next
    return f"{type(exc).__name__}{location}"


def _suppressed_diagnostic(origin: str | None) -> str:
    return _SECRET_OUTPUT_SUPPRESSED if origin is None else f"{_SECRET_OUTPUT_SUPPRESSED} ({origin})"


def transient_retry_delay_s(age_s: float) -> int:
    return min(_TRANSIENT_RETRY_CEILING_S, max(1, int(max(0.0, age_s) // 30)))


def command_is_stuck(age_s: float) -> bool:
    return age_s >= _STUCK_COMMAND_S


class _ControllerOutbox:
    """Claiming, delivering, and recovering durable outbox commands."""

    def _owns_live_claim(self, current: OutboxRecord | None, now: datetime) -> bool:
        return (
            current is not None
            and current.state is OutboxState.PROCESSING
            and current.claimed_by == self.worker_id
            and current.claimed_until is not None
            and current.claimed_until > now
        )

    async def dispatch_outbox_once(self, *, limit: int = 32) -> int:
        """Deliver claimable commands concurrently across distinct aggregates, ordered within each."""

        if limit <= 0:
            return 0
        command_ids = list(await self.repository.snapshot_claimable_outbox_ids(limit=limit))
        if not command_ids:
            return 0

        pending = iter(command_ids)
        aggregate_locks: dict[tuple[str, str], asyncio.Lock] = {}
        delivered = 0

        async def _worker() -> None:
            nonlocal delivered
            while True:
                command_id = next(pending, None)
                if command_id is None:
                    return
                command = await self.repository.claim_outbox_id(
                    worker_id=self.worker_id,
                    command_id=command_id,
                    lease_seconds=self.settings.outbox_claim_ttl_s,
                )
                if command is None:
                    continue
                lock = aggregate_locks.setdefault((command.aggregate_type, command.aggregate_id), asyncio.Lock())
                async with lock:
                    await self._dispatch_claimed_outbox(command)
                delivered += 1

        workers = min(max(1, self.settings.outbox_dispatch_concurrency), len(command_ids))
        outcomes = await asyncio.gather(*(_worker() for _ in range(workers)), return_exceptions=True)
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                logger.exception("outbox delivery worker failed", exc_info=outcome)
        return delivered

    async def _dispatch_claimed_outbox(self, command: OutboxRecord) -> None:
        with remote_trace_parent(
            command.traceparent,
            enabled=self.settings.correlation_enabled and command.correlation_id is not None,
        ):
            await self._dispatch_claimed_outbox_in_context(command)

    async def _dispatch_claimed_outbox_in_context(self, command: OutboxRecord) -> None:
        try:
            with (
                self._measure_reconcile(command.topic),
                traced_operation("outbox." + command.topic, command.correlation_id),
                trace_span("eyvan.outbox_dispatch", topic=command.topic, command_id=command.id),
            ):
                await self._dispatch_with_claim_heartbeat(command)
        except CapacityApplySuperseded as exc:
            logger.info("discarding superseded capacity apply %s: %s", command.id, exc)
            await self._discard_outbox(command, provider_diagnostic=exc.provider_diagnostic)
        except StaleOutboxCommand as exc:
            logger.info("discarding stale outbox command %s: %s", command.id, exc)
            await self._finish_outbox(command)
        except CellAgentStaleMutationError as exc:
            await self._handle_stale_mutation(command, exc)
        except (CellAgentBusyError, CellAgentUnavailableError) as exc:
            await self._finish_outbox(command, error=str(exc), transient=True, error_origin=_exception_origin(exc))
        except CellAgentUnsupportedCapabilityError as exc:
            diagnostic = await self._safe_outbox_diagnostic(command, str(exc))
            logger.warning("cell agent does not support %s for command %s: %s", command.topic, command.id, diagnostic)
            await self._finish_outbox(command, error=f"unsupported by cell agent backend: {diagnostic}", terminal=True)
        except CellAgentInvalidConfigurationError as exc:
            diagnostic = await self._safe_outbox_diagnostic(command, str(exc))
            logger.warning("cell agent rejected the configuration for command %s: %s", command.id, diagnostic)
            await self._finish_outbox(command, error=f"invalid configuration: {diagnostic}", terminal=True)
        except CellAgentCapacityProviderError as exc:
            await self._finish_outbox(
                command, error=str(exc), failure_code=exc.code, error_origin=_exception_origin(exc)
            )
        except Exception as exc:
            await self._finish_outbox(command, error=str(exc), error_origin=_exception_origin(exc))
        else:
            await self._finish_outbox(command)

    async def _handle_stale_mutation(self, command: OutboxRecord, exc: CellAgentStaleMutationError) -> None:
        diagnostic = await self._safe_outbox_diagnostic(command, str(exc))
        logger.info("discarding cell-agent stale mutation %s: %s", command.id, diagnostic)
        topic = command.topic
        if topic == "capacity.apply":
            await self._record_cell_agent_fence_conflict(
                cell_id=command.aggregate_id, generation=command.generation, diagnostic=diagnostic
            )
            await self._discard_outbox(command, provider_diagnostic=diagnostic)
        elif topic in _CELL_STALE_STATE_BY_TOPIC:
            await self._recover_stale_cell_lifecycle_command(
                command, expected_state=_CELL_STALE_STATE_BY_TOPIC[topic], diagnostic=diagnostic
            )
        elif topic in _WORKLOAD_STALE_STATE_BY_TOPIC:
            await self._recover_stale_workload_command(
                command, expected_state=_WORKLOAD_STALE_STATE_BY_TOPIC[topic], diagnostic=diagnostic
            )
        elif topic == "workload.preempt":
            await self._recover_stale_preemption_command(command, diagnostic=diagnostic)
        elif topic == "workload.reclaim":
            await self._recover_stale_reclaim_command(command, diagnostic=diagnostic)
        else:
            await self._discard_outbox(command, provider_diagnostic=diagnostic)

    def _outbox_claim_heartbeat_s(self) -> float:
        return min(30.0, max(0.1, max(self.settings.outbox_claim_ttl_s, 1) / 3))

    @staticmethod
    def _consume_background_dispatch_result(task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        try:
            task.exception()
        except asyncio.CancelledError:
            return

    async def _dispatch_with_claim_heartbeat(self, command: OutboxRecord) -> None:
        active_command = await self._renew_outbox_claim(command)
        dispatch = asyncio.create_task(self._dispatch(active_command))
        try:
            while not dispatch.done():
                completed, _ = await asyncio.wait((dispatch,), timeout=self._outbox_claim_heartbeat_s())
                if not completed:
                    active_command = await self._renew_outbox_claim(active_command)
            await dispatch
        except BaseException:
            if not dispatch.done():
                dispatch.add_done_callback(self._consume_background_dispatch_result)
            raise

    async def _renew_outbox_claim(self, command: OutboxRecord) -> OutboxRecord:
        async with self.repository.transaction() as transaction:
            current = await transaction.get_outbox(command.id)
            if current is None:
                raise StaleOutboxCommand(f"outbox command {command.id!r} no longer exists")
            now = utcnow()
            if (
                not self._owns_live_claim(current, now)
                or current.topic != command.topic
                or current.aggregate_type != command.aggregate_type
                or current.aggregate_id != command.aggregate_id
                or current.generation != command.generation
            ):
                raise StaleOutboxCommand(f"outbox command {command.id!r} claim expired or moved to another worker")
            renewed = current.model_copy(
                update={
                    "claimed_until": now + timedelta(seconds=max(self.settings.outbox_claim_ttl_s, 1)),
                    "updated_at": now,
                }
            )
            await transaction.put_outbox(renewed)
            return renewed

    async def _dispatch(self, command: OutboxRecord) -> None:
        method_name = _DISPATCH_METHOD_BY_TOPIC.get(command.topic)
        if method_name is None:
            raise ValueError(f"unsupported outbox topic {command.topic!r}")
        await getattr(self, method_name)(command)

    async def _recover_stale_cell_lifecycle_command(
        self, command: OutboxRecord, *, expected_state: CellState, diagnostic: str
    ) -> None:
        try:
            previous = await self.service.get_cell(self._principal, command.aggregate_id)
            refenced, replayed = await self.service.refence_cell_lifecycle_command(
                self._principal,
                command.aggregate_id,
                expected_generation=command.generation,
                expected_state=expected_state,
                idempotency_key=f"agent-fence-refence:{command.id}",
            )
        except (ConflictError, NotFoundError) as exc:
            logger.info("stale %s command %s no longer owns its cell: %s", command.topic, command.id, exc)
        except Exception as exc:
            logger.warning("could not refence stale %s command %s: %s", command.topic, command.id, exc)
            await self._finish_outbox(command, error=f"stale mutation recovery failed: {exc}", transient=True)
            return
        else:
            if not replayed:
                self._capacity_lifecycle.event(
                    CapacityLifecycleEvent.RETRY,
                    refenced,
                    previous=previous,
                    reason=f"cell-agent rejected {command.topic}; issued generation {refenced.generation}",
                )
        await self._discard_outbox(command, provider_diagnostic=diagnostic)

    async def _recover_stale_workload_command(
        self, command: OutboxRecord, *, expected_state: WorkloadState, diagnostic: str
    ) -> None:
        raw_lease_id = command.payload.get("lease_id")
        if not isinstance(raw_lease_id, str) or not raw_lease_id:
            await self._discard_outbox(command, provider_diagnostic=diagnostic)
            return
        async with self._read_session() as transaction:
            workload = await transaction.get_workload(command.aggregate_id)
        if (
            workload is None
            or workload.generation != command.generation
            or workload.lease_id != raw_lease_id
            or workload.state is not expected_state
        ):
            await self._discard_outbox(command, provider_diagnostic=diagnostic)
            return
        try:
            members = await self._load_workload_members(workload)
        except StaleOutboxCommand as exc:
            logger.info("stale %s command %s has no current workload members: %s", command.topic, command.id, exc)
            await self._discard_outbox(command, provider_diagnostic=diagnostic)
            return
        if any(lease.generation != command.generation for lease, _cell in members):
            await self._discard_outbox(command, provider_diagnostic=diagnostic)
            return
        for lease, cell in members:
            await self._record_cell_agent_fence_conflict(
                cell_id=cell.id,
                generation=lease.cell_generation,
                diagnostic=f"workload {workload.id!r} {command.topic} fence conflict: {diagnostic}",
            )
        failure_reason = f"cell-agent {command.topic.removeprefix('workload.')} fence conflict: {diagnostic}"
        try:
            await self._archive_terminal_logs(workload)
        except Exception:
            logger.warning("could not archive logs for %s before release", workload.id, exc_info=True)
        try:
            await self.service.settle_terminal_workload(
                self._principal,
                workload.id,
                WorkloadState.FAILED,
                action="workload.agent_fence_conflict",
                failure_reason=failure_reason,
                expected_generation=workload.generation,
                expected_lease_id=raw_lease_id,
                expected_state=expected_state,
            )
        except (ConflictError, NotFoundError) as exc:
            logger.info("stale %s command %s settlement lost ownership: %s", command.topic, command.id, exc)
        else:
            await self.reconcile_unmanaged_capacity_recoveries_once()
        await self._discard_outbox(command, provider_diagnostic=diagnostic)

    async def _recover_stale_preemption_command(self, command: OutboxRecord, *, diagnostic: str) -> None:
        try:
            aborted = await self._abort_preemption_checkpoint_phase(command, diagnostic)
        except StaleOutboxCommand as exc:
            logger.info("stale preemption command %s already changed ownership: %s", command.id, exc)
            await self._discard_outbox(command, provider_diagnostic=diagnostic)
            return
        if aborted:
            await self._finish_outbox(command)
            return
        logger.error(
            "preemption command %s lost an agent fence after stopping began; explicit force-finalization is required",
            command.id,
        )
        await self._discard_outbox(command, provider_diagnostic=diagnostic)

    @staticmethod
    def _has_live_dispatch_command(
        workload: WorkloadRecord,
        lease_ids: tuple[str, ...],
        commands: tp.Iterable[OutboxRecord],
    ) -> bool:
        for command in commands:
            if (
                command.topic != "workload.dispatch"
                or command.aggregate_type != "workload"
                or command.aggregate_id != workload.id
                or command.generation != workload.generation
                or command.state not in _RETRIABLE_OUTBOX_STATES
            ):
                continue
            try:
                membership = _DispatchLeaseMembership.model_validate(command.payload)
            except ValidationError:
                return True
            if membership.ids == lease_ids:
                return True
        return False

    async def _safe_outbox_diagnostic(self, command: OutboxRecord, error: str) -> str:
        if command.aggregate_type == "workload":
            async with self._read_session() as transaction:
                workload = await transaction.get_workload(command.aggregate_id)
            if workload is not None and workload.spec.secret_mounts:
                return _SECRET_OUTPUT_SUPPRESSED
        return redact_secret_material(error)

    async def _finish_outbox(
        self,
        command: OutboxRecord,
        *,
        error: str | None = None,
        failure_code: CapacityProviderFailureCode | None = None,
        transient: bool = False,
        terminal: bool = False,
        error_origin: str | None = None,
    ) -> bool:
        """Settle an outbox command only while this controller still owns its live claim."""

        now = utcnow()
        async with self.repository.transaction() as transaction:
            current = await transaction.get_outbox(command.id)
            if not self._owns_live_claim(current, now):
                return False
            assert current is not None
            if error is not None:
                if current.aggregate_type == "workload":
                    workload = await transaction.get_workload(current.aggregate_id)
                    error = (
                        _suppressed_diagnostic(error_origin)
                        if workload is not None and workload.spec.secret_mounts
                        else redact_secret_material(error)
                    )
                else:
                    error = redact_secret_material(error)
            if error is None:
                if current.attempts > 1 or current.last_error is not None:
                    logger.warning(
                        "outbox %s (%s for %s %s) succeeded after %d attempt(s); last failure was: %s",
                        current.id,
                        current.topic,
                        current.aggregate_type,
                        current.aggregate_id,
                        current.attempts,
                        current.last_error or "not retained",
                    )
                updates: dict[str, tp.Any] = {
                    "state": OutboxState.SUCCEEDED,
                    "claimed_by": None,
                    "claimed_until": None,
                    "last_error": None,
                    "failure_code": None,
                    "updated_at": now,
                }
            elif terminal or failure_code in {
                CapacityProviderFailureCode.QUEUE_ADMISSION_DENIED,
                CapacityProviderFailureCode.CONFIGURATION,
            }:
                logger.warning(
                    "outbox %s (%s for %s %s) will not be retried: %s",
                    current.id,
                    current.topic,
                    current.aggregate_type,
                    current.aggregate_id,
                    error,
                )
                updates = {
                    "state": OutboxState.DISCARDED,
                    "claimed_by": None,
                    "claimed_until": None,
                    "last_error": error[:2000],
                    "failure_code": failure_code,
                    "updated_at": now,
                }
            else:
                age_s = max(0.0, (now - current.created_at).total_seconds())
                delay = (
                    transient_retry_delay_s(age_s) if transient else min(300, 5 * (2 ** min(current.attempts - 1, 6)))
                )
                logger.log(
                    logging.ERROR if command_is_stuck(age_s) else logging.WARNING,
                    "outbox %s (%s for %s %s) failed on attempt %d after %.0fs, retrying in %ds: %s",
                    current.id,
                    current.topic,
                    current.aggregate_type,
                    current.aggregate_id,
                    current.attempts,
                    age_s,
                    delay,
                    error,
                )
                updates = {
                    "state": OutboxState.FAILED,
                    "attempts": max(0, current.attempts - 1) if transient else current.attempts,
                    "claimed_by": None,
                    "claimed_until": None,
                    "last_error": error[:2000],
                    "failure_code": failure_code,
                    "available_at": now + timedelta(seconds=delay),
                    "updated_at": now,
                }
            await transaction.put_outbox(current.model_copy(update=updates))
        if error is not None and command.topic == "capacity.apply" and not transient:
            await self._record_capacity_failure(command, error, failure_code=failure_code)
        return True

    async def _discard_outbox(self, command: OutboxRecord, *, provider_diagnostic: str | None = None) -> None:
        now = utcnow()
        async with self.repository.transaction() as transaction:
            current = await transaction.get_outbox(command.id)
            if not self._owns_live_claim(current, now):
                return
            assert current is not None
            retained = current.last_error if current.last_error is not None else provider_diagnostic
            await transaction.put_outbox(
                current.model_copy(
                    update={
                        "state": OutboxState.DISCARDED,
                        "claimed_by": None,
                        "claimed_until": None,
                        "last_error": None if retained is None else retained[:2000],
                        "updated_at": now,
                    }
                )
            )
