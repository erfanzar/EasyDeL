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

from eyvan import records as rec
from eyvan._internal.correlation import traced_operation
from eyvan._internal.observability import trace_span
from eyvan._internal.trace_context import remote_trace_parent
from eyvan.capacity.audit import CapacityLifecycleEvent
from eyvan.capacity.drivers.base import CapacityProviderFailureCode
from eyvan.server.controller import _support as _sup
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service.errors import ConflictError, NotFoundError
from eyvan.server.service.provider_diagnostics import redact_provider_diagnostic
from eyvan.worker.agent import client as _ac

_TRANSIENT_RETRY_CEILING_S = 60
_STUCK_COMMAND_S = 300.0
_OS = rec.OutboxState
_CS = rec.CellState
_WS = rec.WorkloadState
_CELL_STALE_STATE: tp.Final[dict[str, rec.CellState]] = {
    "capacity.drain": _CS.DRAINING,
    "capacity.release": _CS.DELETING,
}
_WL_STALE_STATE: tp.Final[dict[str, rec.WorkloadState]] = {
    "workload.dispatch": _WS.LEASED,
    "workload.cancel": _WS.CANCELLING,
    "workload.checkpoint": _WS.CHECKPOINTING,
}
_DISPATCH_METHOD: tp.Final[dict[str, str]] = {
    "capacity.apply": "_dispatch_capacity",
    "capacity.drain": "_dispatch_capacity_drain",
    "capacity.release": "_dispatch_capacity_release",
    "workload.dispatch": "_dispatch_workload",
    "workload.cancel": "_dispatch_cancel",
    "workload.checkpoint": "_dispatch_checkpoint",
    "workload.preempt": "_dispatch_preemption",
    "workload.reclaim": "_dispatch_reclaim",
}
_TERMINAL_FAILURE_CODES = frozenset(
    {CapacityProviderFailureCode.QUEUE_ADMISSION_DENIED, CapacityProviderFailureCode.CONFIGURATION}
)


def _exception_origin(exc: BaseException) -> str:
    loc = ""
    tb = exc.__traceback__
    while tb is not None:
        if (mod := str(tb.tb_frame.f_globals.get("__name__", ""))).startswith("eyvan."):
            loc = f" in {mod}.{tb.tb_frame.f_code.co_name}:{tb.tb_lineno}"
        tb = tb.tb_next
    return f"{type(exc).__name__}{loc}"


def _outbox_diagnostic(wl: rec.WorkloadRecord | None, error: str, origin: str | None = None) -> str:
    if wl is not None and wl.spec.secret_mounts:
        return _sup._SECRET_OUTPUT_SUPPRESSED if origin is None else f"{_sup._SECRET_OUTPUT_SUPPRESSED} ({origin})"
    return redact_provider_diagnostic(error)


def transient_retry_delay_s(age_s: float) -> int:
    return min(_TRANSIENT_RETRY_CEILING_S, max(1, int(max(0.0, age_s) // 30)))


def command_is_stuck(age_s: float) -> bool:
    return age_s >= _STUCK_COMMAND_S


class _ControllerOutbox:
    """Claiming, delivering, and recovering durable outbox commands."""

    def _owns_live_claim(self, cur: rec.OutboxRecord | None, now: datetime) -> bool:
        return (
            cur is not None
            and cur.state is _OS.PROCESSING
            and cur.claimed_by == self.worker_id
            and cur.claimed_until is not None
            and cur.claimed_until > now
        )

    async def _require_live_outbox(self, tx: RepositorySession, command_id: str, label: str) -> rec.OutboxRecord:
        if (cur := await tx.get_outbox(command_id)) is None:
            raise _sup.StaleOutboxCommand(f"{label} command no longer exists")
        if not self._owns_live_claim(cur, rec.utcnow()):
            raise _sup.StaleOutboxCommand(f"{label} command claim expired or moved to another worker")
        return cur

    async def dispatch_outbox_once(self, *, limit: int = 32) -> int:
        if limit <= 0 or not (command_ids := list(await self.repository.snapshot_claimable_outbox_ids(limit=limit))):
            return 0
        pending = iter(command_ids)
        locks = {}
        delivered = 0

        async def _worker() -> None:
            nonlocal delivered
            while (cid := next(pending, None)) is not None:
                cmd = await self.repository.claim_outbox_id(
                    worker_id=self.worker_id, command_id=cid, lease_seconds=self.settings.outbox_claim_ttl_s
                )
                if cmd is None:
                    continue
                async with locks.setdefault((cmd.aggregate_type, cmd.aggregate_id), asyncio.Lock()):
                    await self._dispatch_claimed_outbox(cmd)
                delivered += 1

        workers = min(max(1, self.settings.outbox_dispatch_concurrency), len(command_ids))
        for outcome in await asyncio.gather(*(_worker() for _ in range(workers)), return_exceptions=True):
            if isinstance(outcome, BaseException):
                # The exception chain may still contain the original, unredacted RPC failure.
                _sup.logger.error("outbox delivery worker failed: %s", _exception_origin(outcome))
        return delivered

    async def _dispatch_claimed_outbox(self, command: rec.OutboxRecord) -> None:
        with remote_trace_parent(
            command.traceparent, enabled=self.settings.correlation_enabled and command.correlation_id is not None
        ):
            await self._dispatch_claimed_outbox_in_context(command)

    async def _dispatch_claimed_outbox_in_context(self, cmd: rec.OutboxRecord) -> None:
        try:
            with (
                self._measure_reconcile(cmd.topic),
                traced_operation("outbox." + cmd.topic, cmd.correlation_id),
                trace_span("eyvan.outbox_dispatch", topic=cmd.topic, command_id=cmd.id),
            ):
                await self._dispatch_with_claim_heartbeat(cmd)
        except _sup.CapacityApplySuperseded as exc:
            _sup.logger.info("discarding superseded capacity apply %s: %s", cmd.id, redact_provider_diagnostic(str(exc)))
            await self._discard_outbox(cmd, provider_diagnostic=exc.provider_diagnostic)
        except _sup.StaleOutboxCommand as exc:
            diag = await self._safe_outbox_diagnostic(cmd, str(exc))
            _sup.logger.info("discarding stale outbox command %s: %s", cmd.id, diag)
            await self._finish_outbox(cmd)
        except _ac.CellAgentStaleMutationError as exc:
            await self._handle_stale_mutation(cmd, exc)
        except (_ac.CellAgentBusyError, _ac.CellAgentUnavailableError) as exc:
            await self._finish_outbox(cmd, error=str(exc), transient=True, error_origin=_exception_origin(exc))
        except (_ac.CellAgentUnsupportedCapabilityError, _ac.CellAgentInvalidConfigurationError) as exc:
            prefix = (
                "unsupported by cell agent backend"
                if isinstance(exc, _ac.CellAgentUnsupportedCapabilityError)
                else "invalid configuration"
            )
            await self._finish_outbox(cmd, error=f"{prefix}: {exc}", terminal=True)
        except _ac.CellAgentCapacityProviderError as exc:
            await self._finish_outbox(cmd, error=str(exc), failure_code=exc.code, error_origin=_exception_origin(exc))
        except Exception as exc:
            await self._finish_outbox(cmd, error=str(exc), error_origin=_exception_origin(exc))
        else:
            await self._finish_outbox(cmd)

    async def _handle_stale_mutation(self, cmd: rec.OutboxRecord, exc: _ac.CellAgentStaleMutationError) -> None:
        diag = await self._safe_outbox_diagnostic(cmd, str(exc))
        _sup.logger.info("discarding cell-agent stale mutation %s: %s", cmd.id, diag)
        topic = cmd.topic
        if topic == "capacity.apply":
            await self._record_cell_agent_fence_conflict(
                cell_id=cmd.aggregate_id, generation=cmd.generation, diagnostic=diag
            )
            await self._discard_outbox(cmd, provider_diagnostic=diag)
        elif topic in _CELL_STALE_STATE:
            await self._recover_stale_cell_lifecycle_command(
                cmd, expected_state=_CELL_STALE_STATE[topic], diagnostic=diag
            )
        elif topic in _WL_STALE_STATE:
            await self._recover_stale_workload_command(cmd, expected_state=_WL_STALE_STATE[topic], diagnostic=diag)
        elif topic == "workload.preempt":
            await self._recover_stale_preemption_command(cmd, diagnostic=diag)
        elif topic == "workload.reclaim":
            await self._recover_stale_reclaim_command(cmd, diagnostic=diag)
        else:
            await self._discard_outbox(cmd, provider_diagnostic=diag)

    def _outbox_claim_heartbeat_s(self) -> float:
        return min(30.0, max(0.1, max(self.settings.outbox_claim_ttl_s, 1) / 3))

    @staticmethod
    def _consume_background_dispatch_result(task: asyncio.Task[None]) -> None:
        if not task.cancelled():
            try:
                task.exception()
            except asyncio.CancelledError:
                pass

    async def _dispatch_with_claim_heartbeat(self, command: rec.OutboxRecord) -> None:
        active = await self._renew_outbox_claim(command)
        dispatch = asyncio.create_task(self._dispatch(active))
        try:
            while not dispatch.done():
                completed, _ = await asyncio.wait((dispatch,), timeout=self._outbox_claim_heartbeat_s())
                if not completed:
                    active = await self._renew_outbox_claim(active)
            await dispatch
        except BaseException:
            if not dispatch.done():
                dispatch.add_done_callback(self._consume_background_dispatch_result)
            raise

    async def _renew_outbox_claim(self, cmd: rec.OutboxRecord) -> rec.OutboxRecord:
        async with self.repository.transaction() as tx:
            if (cur := await tx.get_outbox(cmd.id)) is None:
                raise _sup.StaleOutboxCommand(f"outbox command {cmd.id!r} no longer exists")
            now = rec.utcnow()
            if not self._owns_live_claim(cur, now) or (
                cur.topic,
                cur.aggregate_type,
                cur.aggregate_id,
                cur.generation,
                cur.attempts,
            ) != (
                cmd.topic,
                cmd.aggregate_type,
                cmd.aggregate_id,
                cmd.generation,
                cmd.attempts,
            ):
                raise _sup.StaleOutboxCommand(f"outbox command {cmd.id!r} claim expired or moved to another worker")
            renewed = cur.model_copy(
                update={
                    "claimed_until": now + timedelta(seconds=max(self.settings.outbox_claim_ttl_s, 1)),
                    "updated_at": now,
                }
            )
            await tx.put_outbox(renewed)
            return renewed

    async def _dispatch(self, cmd: rec.OutboxRecord) -> None:
        if (method := _DISPATCH_METHOD.get(cmd.topic)) is None:
            raise ValueError(f"unsupported outbox topic {cmd.topic!r}")
        await getattr(self, method)(cmd)

    async def _recover_stale_cell_lifecycle_command(
        self, cmd: rec.OutboxRecord, *, expected_state: rec.CellState, diagnostic: str
    ) -> None:
        try:
            prev = await self.service.get_cell(self._principal, cmd.aggregate_id)
            refenced, replayed = await self.service.refence_cell_lifecycle_command(
                self._principal,
                cmd.aggregate_id,
                expected_generation=cmd.generation,
                expected_state=expected_state,
                idempotency_key=f"agent-fence-refence:{cmd.id}",
            )
        except (ConflictError, NotFoundError) as exc:
            _sup.logger.info(
                "stale %s command %s no longer owns its cell: %s",
                cmd.topic,
                cmd.id,
                redact_provider_diagnostic(str(exc)),
            )
        except Exception as exc:
            await self._finish_outbox(cmd, error=f"stale mutation recovery failed: {exc}", transient=True)
            return
        else:
            if not replayed:
                self._capacity_lifecycle.event(
                    CapacityLifecycleEvent.RETRY,
                    refenced,
                    previous=prev,
                    reason=f"cell-agent rejected {cmd.topic}; issued generation {refenced.generation}",
                )
        await self._discard_outbox(cmd, provider_diagnostic=diagnostic)

    async def _recover_stale_workload_command(
        self, cmd: rec.OutboxRecord, *, expected_state: rec.WorkloadState, diagnostic: str
    ) -> None:
        raw_lid = cmd.payload.get("lease_id")
        if not isinstance(raw_lid, str) or not raw_lid:
            await self._discard_outbox(cmd, provider_diagnostic=diagnostic)
            return
        async with self._read_session() as tx:
            wl = await tx.get_workload(cmd.aggregate_id)
        if wl is None or wl.generation != cmd.generation or wl.lease_id != raw_lid or wl.state is not expected_state:
            await self._discard_outbox(cmd, provider_diagnostic=diagnostic)
            return
        try:
            members = await self._load_workload_members(wl)
        except _sup.StaleOutboxCommand as exc:
            _sup.logger.info(
                "stale %s command %s has no current workload members: %s",
                cmd.topic,
                cmd.id,
                _outbox_diagnostic(wl, str(exc)),
            )
            await self._discard_outbox(cmd, provider_diagnostic=diagnostic)
            return
        if any(ls.generation != cmd.generation for ls, _ in members):
            await self._discard_outbox(cmd, provider_diagnostic=diagnostic)
            return
        for ls, cell in members:
            await self._record_cell_agent_fence_conflict(
                cell_id=cell.id,
                generation=ls.cell_generation,
                diagnostic=f"workload {wl.id!r} {cmd.topic} fence conflict: {diagnostic}",
            )
        await self._best_effort_archive_logs(wl)
        try:
            await self.service.settle_terminal_workload(
                self._principal,
                wl.id,
                _WS.FAILED,
                action="workload.agent_fence_conflict",
                failure_reason=f"cell-agent {cmd.topic.removeprefix('workload.')} fence conflict: {diagnostic}",
                expected_generation=wl.generation,
                expected_lease_id=raw_lid,
                expected_state=expected_state,
            )
        except (ConflictError, NotFoundError) as exc:
            _sup.logger.info(
                "stale %s command %s settlement lost ownership: %s", cmd.topic, cmd.id, _outbox_diagnostic(wl, str(exc))
            )
        else:
            await self.reconcile_unmanaged_capacity_recoveries_once()
        await self._discard_outbox(cmd, provider_diagnostic=diagnostic)

    async def _recover_stale_preemption_command(self, cmd: rec.OutboxRecord, *, diagnostic: str) -> None:
        try:
            aborted = await self._abort_preemption_checkpoint_phase(cmd, diagnostic)
        except _sup.StaleOutboxCommand as exc:
            diag = await self._safe_outbox_diagnostic(cmd, str(exc))
            _sup.logger.info("stale preemption command %s already changed ownership: %s", cmd.id, diag)
            await self._discard_outbox(cmd, provider_diagnostic=diagnostic)
            return
        if aborted:
            await self._finish_outbox(cmd)
            return
        _sup.logger.error(
            "preemption command %s lost an agent fence after stopping began; explicit force-finalization is required",
            cmd.id,
        )
        await self._discard_outbox(cmd, provider_diagnostic=diagnostic)

    @staticmethod
    def _has_live_dispatch_command(
        wl: rec.WorkloadRecord, lease_ids: tuple[str, ...], cmds: tp.Iterable[rec.OutboxRecord]
    ) -> bool:
        for c in cmds:
            if (c.topic, c.aggregate_type, c.aggregate_id, c.generation) != (
                "workload.dispatch",
                "workload",
                wl.id,
                wl.generation,
            ) or c.state not in _sup._RETRIABLE_OUTBOX_STATES:
                continue
            try:
                if _sup._DispatchLeaseMembership.model_validate(c.payload).ids == lease_ids:
                    return True
            except ValidationError:
                return True
        return False

    async def _safe_outbox_diagnostic(self, cmd: rec.OutboxRecord, error: str) -> str:
        if cmd.aggregate_type == "workload":
            async with self._read_session() as tx:
                return _outbox_diagnostic(await tx.get_workload(cmd.aggregate_id), error)
        return redact_provider_diagnostic(error)

    async def _finish_outbox(
        self,
        command: rec.OutboxRecord,
        *,
        error: str | None = None,
        failure_code: CapacityProviderFailureCode | None = None,
        transient: bool = False,
        terminal: bool = False,
        error_origin: str | None = None,
    ) -> bool:
        async with self.repository.transaction() as tx:
            cur = await tx.get_outbox(command.id)
            now = rec.utcnow()
            if cur is None or cur.attempts != command.attempts or not self._owns_live_claim(cur, now):
                return False
            wl = None
            if cur.aggregate_type == "workload" and (error is not None or cur.last_error is not None):
                wl = await tx.get_workload(cur.aggregate_id)
            if error is not None:
                error = _outbox_diagnostic(wl, error, error_origin)
                if (
                    cur.topic == "workload.checkpoint"
                    and not transient
                    and not cur.payload.get("checkpoint_failure_reported")
                    and wl is not None
                    and wl.state is _WS.CHECKPOINTING
                    and wl.generation == cur.generation
                    and wl.lease_id == cur.payload.get("lease_id")
                ):
                    # Claims can expire before a result. Deduplicate on the committed diagnostic, not attempts.
                    await self._audit_workload(tx, wl, "workload.checkpoint_failed")
                    cur = cur.model_copy(update={"payload": {**cur.payload, "checkpoint_failure_reported": True}})
            base: dict[str, tp.Any] = {"claimed_by": None, "claimed_until": None, "updated_at": now}
            if error is None:
                if cur.attempts > 1 or cur.last_error is not None:
                    _sup.logger.warning(
                        "outbox %s (%s for %s %s) succeeded after %d attempt(s); last failure was: %s",
                        cur.id,
                        cur.topic,
                        cur.aggregate_type,
                        cur.aggregate_id,
                        cur.attempts,
                        _outbox_diagnostic(wl, cur.last_error) if cur.last_error else "not retained",
                    )
                upd = {**base, "state": _OS.SUCCEEDED, "last_error": None, "failure_code": None}
            elif terminal or failure_code in _TERMINAL_FAILURE_CODES:
                _sup.logger.warning(
                    "outbox %s (%s for %s %s) will not be retried: %s",
                    cur.id,
                    cur.topic,
                    cur.aggregate_type,
                    cur.aggregate_id,
                    error,
                )
                upd = {**base, "state": _OS.DISCARDED, "last_error": error[:2000], "failure_code": failure_code}
            else:
                age_s = max(0.0, (now - cur.created_at).total_seconds())
                delay = transient_retry_delay_s(age_s) if transient else min(300, 5 * (2 ** min(cur.attempts - 1, 6)))
                _sup.logger.log(
                    logging.ERROR if command_is_stuck(age_s) else logging.WARNING,
                    "outbox %s (%s for %s %s) failed on attempt %d after %.0fs, retrying in %ds: %s",
                    cur.id,
                    cur.topic,
                    cur.aggregate_type,
                    cur.aggregate_id,
                    cur.attempts,
                    age_s,
                    delay,
                    error,
                )
                upd = {
                    **base,
                    "state": _OS.FAILED,
                    "attempts": max(0, cur.attempts - 1) if transient else cur.attempts,
                    "last_error": error[:2000],
                    "failure_code": failure_code,
                    "available_at": now + timedelta(seconds=delay),
                }
            await tx.put_outbox(cur.model_copy(update=upd))
        if error is not None and command.topic == "capacity.apply" and not transient:
            await self._record_capacity_failure(command, error, failure_code=failure_code)
        return True

    async def _discard_outbox(self, command: rec.OutboxRecord, *, provider_diagnostic: str | None = None) -> None:
        async with self.repository.transaction() as tx:
            cur = await tx.get_outbox(command.id)
            now = rec.utcnow()
            if cur is None or cur.attempts != command.attempts or not self._owns_live_claim(cur, now):
                return
            retained = cur.last_error if cur.last_error is not None else provider_diagnostic
            if retained is not None:
                wl = await tx.get_workload(cur.aggregate_id) if cur.aggregate_type == "workload" else None
                retained = _outbox_diagnostic(wl, retained)
            await tx.put_outbox(
                cur.model_copy(
                    update={
                        "state": _OS.DISCARDED,
                        "claimed_by": None,
                        "claimed_until": None,
                        "last_error": None if retained is None else retained[:2000],
                        "updated_at": now,
                    }
                )
            )
