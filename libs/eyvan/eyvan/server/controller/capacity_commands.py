# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Applying, draining, and releasing capacity through the cell agent."""

from __future__ import annotations

import asyncio
import logging
import time
import typing as tp

import httpx

from eyvan import records as rec
from eyvan._internal.json_types import JsonObject
from eyvan.capacity import PENDING_CAPACITY_STATUSES, READY_CAPACITY_STATUSES, CapacityStatus
from eyvan.capacity.drivers.base import provision_outcome
from eyvan.domain import ProvisionOutcome
from eyvan.records import CellState, utcnow
from eyvan.server.controller import _support as _sup
from eyvan.server.persistence.base import RepositorySession
from eyvan.worker.agent.client import CellAgentStaleMutationError, CellAgentUnavailableError
from eyvan.worker.agent.models import CapacityRequest, WorkloadMutationRequest

logger = logging.getLogger(__name__)
_RPC_STARTED_KEY = _sup._CAPACITY_APPLY_PROVIDER_RPC_STARTED_KEY
_CS = CellState
_Cell: tp.TypeAlias = rec.CellRecord
_Cmd: tp.TypeAlias = rec.OutboxRecord
_Tx: tp.TypeAlias = RepositorySession


class _ControllerCapacityCommands:
    """Applying, draining, and releasing capacity through the cell agent."""

    def _cell_mut_req(self, cmd: _Cmd, cell: _Cell) -> WorkloadMutationRequest:
        return WorkloadMutationRequest(mutation=self._mutation(cmd, f"cell:{cell.id}:{cell.generation}"))

    async def _load_registering_apply_cell(
        self, tx: _Tx, cmd: _Cmd, cell_id: str, lost_msg: str, *, diagnostic: str | None = None
    ) -> tuple[_Cell | None, _sup.CapacityApplySuperseded | None]:
        """Validate registering-cell ownership and pool template inside ``tx``.

        Returns ``superseded`` instead of raising so any cleared pre-RPC marker commits first.
        """

        cur = await tx.get_cell(cell_id)
        if cur is None or cur.generation != cmd.generation or cur.state is not _CS.REGISTERING:
            return None, _sup.CapacityApplySuperseded(lost_msg, provider_diagnostic=diagnostic)
        try:
            await self._require_current_pool_template(tx, cur)
        except _sup.CapacityApplySuperseded as superseded:
            cur_cmd = await self._owned_outbox_command(tx, cmd, topic="capacity.apply", label="capacity apply")
            if cur_cmd.payload.get(_RPC_STARTED_KEY) is False and cur.provider_phase is CapacityStatus.REQUESTING:
                await tx.put_cell(
                    cur.model_copy(
                        update={"provider_phase": None, "provider_phase_started_at": None, "updated_at": utcnow()}
                    )
                )
            if diagnostic is not None:
                superseded = _sup.CapacityApplySuperseded(str(superseded), provider_diagnostic=diagnostic)
            return None, superseded
        return cur, None

    async def _dispatch_capacity(self, cmd: _Cmd) -> None:
        async with self._capacity_operation(await self._load_cell(cmd)):
            cell = await self._load_cell(cmd)
            if cell.state is _CS.UNAVAILABLE:
                raise _sup.CapacityApplySuperseded(
                    f"cell {cell.id!r} is unavailable after a prior capacity apply failure"
                )
            if cell.state is not _CS.REGISTERING:
                raise _sup.StaleOutboxCommand(f"cell {cell.id!r} is {cell.state.value}, not registering")
            mutation = self._mutation(cmd, f"cell:{cell.id}:{cell.generation}")
            desired: JsonObject = {k: v for k, v in cmd.payload.items() if k != _RPC_STARTED_KEY and v is not None}
            cell = await self._mark_capacity_apply_requesting(cmd, cell)
            await self._mark_capacity_apply_provider_rpc_started(cmd, cell)
            started = time.perf_counter()
            try:
                req = CapacityRequest(mutation=mutation, desired=desired)
                obs = await asyncio.to_thread(self._agent_factory(cell).apply_capacity, cell.id, req)
            except CellAgentStaleMutationError:
                raise
            except Exception as exc:
                async with self.repository.transaction() as tx:
                    msg = "capacity apply lost ownership while the remote mutation was running"
                    _, superseded = await self._load_registering_apply_cell(
                        tx, cmd, cell.id, msg, diagnostic=str(exc).strip() or None
                    )
                if superseded is not None:
                    raise superseded from exc
                raise

            remote = obs.state
            if remote in READY_CAPACITY_STATUSES:
                state = _CS.READY
                avail = self._observe_capacity_belief(
                    cell, ProvisionOutcome.SUCCESS, latency_s=time.perf_counter() - started
                )
            elif remote in PENDING_CAPACITY_STATUSES:
                state = _CS.REGISTERING
                avail = cell.availability
            else:
                state = _CS.UNAVAILABLE
                outcome = (
                    provision_outcome(obs.failure_code, remote)
                    if obs.failure_code is not None
                    else ProvisionOutcome.QUOTA_ERROR
                    if remote is CapacityStatus.HALTED_QUOTA
                    else ProvisionOutcome.STOCKOUT
                )
                avail = self._observe_capacity_belief(cell, outcome)

            now = utcnow()
            transition = None
            async with self.repository.transaction() as tx:
                msg = "capacity apply lost ownership before its observation was recorded"
                cur, superseded = await self._load_registering_apply_cell(tx, cmd, cell.id, msg)
                if cur is not None:
                    procs = obs.runtime_process_count or obs.observed_tpu_vms or cur.runtime_process_count
                    upd: dict[str, object] = {
                        "state": state,
                        "provider_phase": remote,
                        "provider_failure_code": obs.failure_code,
                        "observed_tpu_vms": obs.observed_tpu_vms,
                        "runtime_process_count": procs,
                        "provider_phase_started_at": _sup._provider_phase_start(cur, remote, now),
                        "availability": avail,
                        "last_heartbeat_at": now,
                        "updated_at": now,
                    }
                    if state is _CS.READY and cur.billing_started_at is None:
                        upd["billing_started_at"] = upd["billing_ticked_at"] = now
                    updated = cur.model_copy(update=upd)
                    await tx.put_cell(updated)
                    transition = cur, updated
            if superseded is not None:
                raise superseded
            if transition is not None:
                self._capacity_lifecycle.transition(*transition, reason=obs.detail or None)

    async def _mark_capacity_apply_requesting(self, cmd: _Cmd, cell: _Cell) -> _Cell:
        """Persist pre-provider REQUESTING phase before sending the agent RPC."""

        transition: tuple[_Cell, _Cell] | None = None
        async with self.repository.transaction() as tx:
            msg = "capacity apply lost ownership before capacity requesting began"
            cur, superseded = await self._load_registering_apply_cell(tx, cmd, cell.id, msg)
            if cur is not None:
                cur_cmd = await self._owned_outbox_command(tx, cmd, topic="capacity.apply", label="capacity apply")
                if cur.provider_phase not in {None, CapacityStatus.REQUESTING}:
                    raise _sup.CapacityApplySuperseded(
                        f"cell {cur.id!r} entered provider phase {cur.provider_phase.value} before capacity apply"
                    )
                if cur.provider_phase is CapacityStatus.REQUESTING:
                    return cur
                if cur_cmd.payload.get(_RPC_STARTED_KEY) is True:
                    raise _sup.CapacityApplySuperseded(
                        f"capacity apply {cmd.id!r} may have started a provider RPC before requesting was persisted"
                    )
                now = utcnow()
                payload = {**cur_cmd.payload, _RPC_STARTED_KEY: False}
                await tx.put_outbox(
                    cur_cmd.model_copy(
                        update={"payload": payload, "last_error": None, "failure_code": None, "updated_at": now}
                    )
                )
                upd = {
                    "provider_phase": CapacityStatus.REQUESTING,
                    "provider_failure_code": None,
                    "provider_phase_started_at": _sup._provider_phase_start(cur, CapacityStatus.REQUESTING, now),
                    "updated_at": now,
                }
                updated = cur.model_copy(update=upd)
                await tx.put_cell(updated)
                transition = cur, updated
        if superseded is not None:
            raise superseded
        if transition is not None:
            self._capacity_lifecycle.transition(*transition, reason="sending capacity request to cell agent")
            return transition[1]
        raise RuntimeError("capacity requesting transition unexpectedly had no persisted cell")

    async def _mark_capacity_apply_provider_rpc_started(self, cmd: _Cmd, cell: _Cell) -> None:
        async with self.repository.transaction() as tx:
            msg = "capacity apply lost ownership before its provider RPC began"
            cur, superseded = await self._load_registering_apply_cell(tx, cmd, cell.id, msg)
            if cur is not None:
                if cur.provider_phase is not CapacityStatus.REQUESTING:
                    raise _sup.CapacityApplySuperseded(
                        f"cell {cur.id!r} left capacity requesting before the provider RPC began"
                    )
                cur_cmd = await self._owned_outbox_command(tx, cmd, topic="capacity.apply", label="capacity apply")
                if cur_cmd.payload.get(_RPC_STARTED_KEY) is not True:
                    payload = {**cur_cmd.payload, _RPC_STARTED_KEY: True}
                    await tx.put_outbox(cur_cmd.model_copy(update={"payload": payload, "updated_at": utcnow()}))
        if superseded is not None:
            raise superseded

    async def _dispatch_capacity_drain(self, cmd: _Cmd) -> None:
        async with self._capacity_operation(await self._load_cell(cmd)):
            cell = await self._load_cell(cmd)
            await asyncio.to_thread(self._agent_factory(cell).drain, cell.id, self._cell_mut_req(cmd, cell))
            async with self.repository.transaction() as tx:
                cur = await tx.get_cell(cell.id)
                if cur and cur.generation == cmd.generation and cur.state is _CS.DRAINING:
                    await tx.put_cell(cur.model_copy(update={"state": _CS.DRAINING, "updated_at": utcnow()}))

    async def _dispatch_capacity_release(self, cmd: _Cmd) -> None:
        async with self._capacity_operation(await self._load_cell(cmd)):
            cell = await self._load_cell(cmd)
            if cell.state is not _CS.DELETING:
                raise _sup.StaleOutboxCommand(f"cell {cell.id!r} is no longer deleting")
            try:
                obs = await asyncio.to_thread(self._agent_factory(cell).release, cell.id, self._cell_mut_req(cmd, cell))
                # ABSENT is a point-in-time lookup, not proof that a late create was fenced.
                # Leave the release command retryable until its exact mutation is confirmed.
                if (
                    obs.cell_id != cell.id
                    or obs.generation != cmd.generation
                    or obs.state is not CapacityStatus.RELEASED
                ):
                    raise CellAgentUnavailableError("Agent did not confirm release of the requested cell generation")
            except httpx.HTTPStatusError as exc:
                # Local dev cells: 404 means the ephemeral agent is gone and another process owns the port.
                if cell.provider != "local" or exc.response.status_code != 404:
                    raise
                msg = "local cell %s release returned 404 from %s (not a cell agent); finalizing deletion"
                logger.warning(msg, cell.id, cell.endpoint)
            transition: tuple[_Cell, _Cell] | None = None
            async with self.repository.transaction() as tx:
                cur = await tx.get_cell(cell.id)
                if cur and cur.generation == cmd.generation and cur.state is _CS.DELETING:
                    upd = dict(state=_CS.DELETED, unavailable_reason=None, unavailable_detail=None, updated_at=utcnow())
                    updated = cur.model_copy(update=upd)
                    await tx.put_cell(updated)
                    transition = cur, updated
            if transition is not None:
                self._capacity_lifecycle.transition(*transition, reason="provider capacity released")

    @staticmethod
    def _is_active_capacity_apply(cmd: _Cmd) -> bool:
        return cmd.topic == "capacity.apply" and cmd.state in _sup._ACTIVE_CAPACITY_APPLY_STATES
