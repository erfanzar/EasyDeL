# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Administrative reclaim of a running workload: notice, checkpoint, stop, requeue."""

from __future__ import annotations

import asyncio
import typing as tp
from datetime import timedelta

from eyvan.capacity.drivers.base import ExecutionWorkloadStatus
from eyvan.records import CellRecord, LeaseRecord, LeaseState, OutboxRecord, WorkloadRecord, WorkloadState, utcnow
from eyvan.server.controller._support import (
    _PREEMPTION_TERMINAL_WORKLOAD_STATUSES,
    StaleOutboxCommand,
    _PreemptionVictimOutcome,
    logger,
)
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service.state import ensure_workload_transition
from eyvan.worker.agent.client import CellAgentStaleMutationError
from eyvan.worker.agent.models import (
    CheckpointRequest,
    GangReclaimNoticeRequest,
    GangWorkloadMutationRequest,
    MutationModel,
    ReclaimNoticeRequest,
    WorkloadMutationRequest,
)

_RECLAIM_WORKLOAD_STATES = frozenset({WorkloadState.CHECKPOINTING, WorkloadState.CANCELLING})
_RECLAIM_LEASE_STATES = frozenset({LeaseState.REVOKING, LeaseState.QUARANTINED})
_Members = tuple[tuple[LeaseRecord, CellRecord], ...]


class _ControllerReclaim:
    """Deliver ``workload.reclaim``: checkpoint, stop, then requeue or stop one workload."""

    async def _dispatch_reclaim(self, command: OutboxRecord) -> None:
        workload, members = await self._load_reclaim_state(command)
        status, message, observed_uri = await self._reclaim_remote_status(workload, members)
        if status in _PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
            await self._settle_reclaim(command, status, message, checkpoint_uri=observed_uri)
            return

        grace_s = self._reclaim_grace_seconds(command, workload)
        notice_delivered = (
            await self._deliver_reclaim_notice(command, workload, members, grace_s=grace_s) if grace_s > 0 else False
        )
        if workload.state is WorkloadState.CHECKPOINTING:
            checkpoint_uri = await self._run_reclaim_checkpoint(command, workload, members)
            workload = await self._record_reclaim_checkpoint(command, checkpoint_uri)

        status, message, observed_uri = await self._reclaim_remote_status(workload, members)
        if status not in _PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
            exited = False
            if notice_delivered and grace_s > 0:
                status, message, observed_uri, exited = await self._wait_for_graceful_reclaim_exit(
                    workload, members, timeout_s=grace_s
                )
            if not exited and status not in _PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
                await self._stop_reclaimed_workload(command, workload, members)
                status, message, observed_uri = await self._wait_for_reclaim_terminal(workload, members)
        await self._settle_reclaim(command, status, message, checkpoint_uri=observed_uri)

    @staticmethod
    def _reclaim_lease_ids(command: OutboxRecord) -> tuple[str, ...]:
        raw = command.payload.get("lease_ids")
        if not isinstance(raw, list) or not raw or not all(isinstance(item, str) and item for item in raw):
            raise StaleOutboxCommand("reclaim command has an invalid lease set")
        return tuple(str(item) for item in raw)

    def _require_reclaim_claim(self, command: OutboxRecord) -> None:
        if not self._owns_live_claim(command, utcnow()):
            raise StaleOutboxCommand("reclaim command claim expired or moved to another worker")

    async def _owned_reclaim_records(
        self, tx: RepositorySession, command: OutboxRecord
    ) -> tuple[WorkloadRecord, tuple[LeaseRecord, ...]] | None:
        lease_ids = self._reclaim_lease_ids(command)
        workload = await tx.get_workload(command.aggregate_id)
        leases = [await tx.get_lease(lid) for lid in lease_ids]
        if workload is None or any(lease is None for lease in leases):
            return None
        concrete = tuple(lease for lease in leases if lease is not None)
        if (
            workload.generation != command.generation
            or workload.state not in _RECLAIM_WORKLOAD_STATES
            or workload.preemption_id is not None
            or self._workload_lease_ids(workload) != lease_ids
            or any(
                lease.workload_id != workload.id
                or lease.generation != command.generation
                or lease.revocation_reason != "preemption"
                or lease.state not in _RECLAIM_LEASE_STATES
                for lease in concrete
            )
        ):
            return None
        return workload, concrete

    async def _load_reclaim_state(self, command: OutboxRecord) -> tuple[WorkloadRecord, _Members]:
        async with self._read_session() as tx:
            owned = await self._owned_reclaim_records(tx, command)
            if owned is None:
                raise StaleOutboxCommand("reclaim command no longer owns the workload generation and its leases")
            workload, leases = owned
            cells = [await tx.get_cell(lease.cell_id) for lease in leases]
        concrete_cells = tuple(cell for cell in cells if cell is not None)
        if len(concrete_cells) != len(leases):
            raise RuntimeError(f"reclaim of {workload.id!r} references a missing execution cell")
        if workload.remote_id is None:
            raise RuntimeError(f"reclaim of {workload.id!r} has no remote execution to stop")
        return workload, tuple(zip(leases, concrete_cells, strict=True))

    def _reclaim_grace_seconds(self, command: OutboxRecord, workload: WorkloadRecord) -> int:
        raw_reclaim = command.payload.get("reclaim_grace_seconds")
        if isinstance(raw_reclaim, int) and not isinstance(raw_reclaim, bool) and raw_reclaim >= 0:
            return raw_reclaim
        raw_legacy = command.payload.get("grace_period_seconds")
        if isinstance(raw_legacy, int) and not isinstance(raw_legacy, bool) and raw_legacy > 0:
            return raw_legacy
        if workload.spec.checkpoint_grace_seconds > 0:
            return workload.spec.checkpoint_grace_seconds
        default_grace = self.settings.default_reclaim_grace_s
        return default_grace if default_grace >= 0 else 600

    async def _deliver_reclaim_notice(
        self, command: OutboxRecord, workload: WorkloadRecord, members: _Members, *, grace_s: int
    ) -> bool:
        remote_id = str(workload.remote_id)
        deadline_dt = workload.reclaim_deadline_at or (utcnow() + timedelta(seconds=grace_s))
        raw_deadline = command.payload.get("reclaim_deadline_at")
        raw_epoch = command.payload.get("reclaim_deadline_epoch_s")
        raw_requested_by = command.payload.get("requested_by") or workload.reclaim_requested_by
        common: dict[str, tp.Any] = {
            "reason": str(command.payload.get("reason") or "reclaim requested")[:500],
            "requested_by": raw_requested_by if isinstance(raw_requested_by, str) and raw_requested_by else None,
            "deadline_at": raw_deadline if isinstance(raw_deadline, str) and raw_deadline else deadline_dt.isoformat(),
            "deadline_epoch_s": (
                float(raw_epoch)
                if isinstance(raw_epoch, (int, float)) and not isinstance(raw_epoch, bool)
                else deadline_dt.timestamp()
            ),
            "grace_seconds": grace_s,
            "policy": "stop"
            if (command.payload.get("reclaim_policy") or workload.spec.reclaim_policy) == "stop"
            else "requeue",
            "checkpoint_uri": workload.spec.checkpoint_output_uri or workload.checkpoint_uri,
            "workload_id": workload.id,
        }
        if len(members) > 1:
            ordered = self._ordered_gang_member_pairs(members)
            coord_lease, coord_cell = ordered[0]
            notifier = getattr(self._agent_factory(coord_cell), "reclaim_notice_gang", None)
            if not callable(notifier):
                return False
            gang_req = GangReclaimNoticeRequest(
                members=self._gang_members(
                    ordered,
                    idempotency_prefix=f"{command.idempotency_key}:notice",
                    correlation_id=command.correlation_id,
                ),
                **common,
            )
            return (
                await self._run_blocking(notifier, coord_lease.cell_id, workload.id, remote_id, gang_req)
            ) is not None

        lease, cell = members[0]
        notifier = getattr(self._agent_factory(cell), "reclaim_notice", None)
        if not callable(notifier):
            return False
        req = ReclaimNoticeRequest(
            mutation=MutationModel(
                idempotency_key=f"{command.idempotency_key}:{lease.id}:notice",
                generation=lease.generation,
                fencing_token=lease.fencing_token,
                correlation_id=command.correlation_id,
            ),
            **common,
        )
        return (await self._run_blocking(notifier, cell.id, remote_id, req)) is not None

    async def _reclaim_remote_status(
        self, workload: WorkloadRecord, members: _Members
    ) -> tuple[ExecutionWorkloadStatus, str | None, str | None]:
        remote_id = str(workload.remote_id)
        if len(members) > 1:
            coord_lease, coord_cell = self._ordered_gang_member_pairs(members)[0]
            obs = await self._run_blocking(
                self._agent_factory(coord_cell).gang_workload, coord_lease.cell_id, workload.id, remote_id
            )
        else:
            _lease, cell = members[0]
            obs = await self._run_blocking(self._agent_factory(cell).workload, cell.id, remote_id)
        return obs.status, obs.message, obs.checkpoint_uri

    async def _wait_for_graceful_reclaim_exit(
        self, workload: WorkloadRecord, members: _Members, *, timeout_s: int
    ) -> tuple[ExecutionWorkloadStatus, str | None, str | None, bool]:
        loop = asyncio.get_running_loop()
        remaining_budget = (
            max(0.0, (workload.reclaim_deadline_at - utcnow()).total_seconds())
            if workload.reclaim_deadline_at is not None
            else float(max(timeout_s, 0))
        )
        if remaining_budget <= 0.0:
            status, message, uri = await self._reclaim_remote_status(workload, members)
            return status, message, uri, status in _PREEMPTION_TERMINAL_WORKLOAD_STATUSES
        poll_s = 0.05 if remaining_budget <= 5.0 else 1.0
        deadline = loop.time() + remaining_budget
        while True:
            status, message, uri = await self._reclaim_remote_status(workload, members)
            if status in _PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
                return status, message, uri, True
            remaining = deadline - loop.time()
            if remaining <= 0:
                return status, message, uri, False
            await asyncio.sleep(min(poll_s, remaining))

    async def _wait_for_reclaim_terminal(
        self, workload: WorkloadRecord, members: _Members
    ) -> tuple[ExecutionWorkloadStatus, str | None, str | None]:
        timeout_s = self.settings.preemption_stop_grace_s
        deadline = asyncio.get_running_loop().time() + max(timeout_s, 1)
        while True:
            status, message, uri = await self._reclaim_remote_status(workload, members)
            if status in _PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
                return status, message, uri
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f"reclaimed workload {workload.id!r} did not stop within {timeout_s}s grace")
            await asyncio.sleep(0.1 if timeout_s <= 5 else 1.0)

    async def _run_reclaim_checkpoint(self, command: OutboxRecord, workload: WorkloadRecord, members: _Members) -> str:
        hook = command.payload.get("hook")
        output_uri = command.payload.get("output_uri")
        if not members or not isinstance(hook, str) or not hook:
            raise StaleOutboxCommand("reclaim checkpoint phase requires at least one cell and a hook")
        if output_uri is not None and not isinstance(output_uri, str):
            raise StaleOutboxCommand("reclaim checkpoint output URI must be a string when set")
        grace = command.payload.get("grace_period_seconds")
        timeout_s = (
            grace if isinstance(grace, int) and not isinstance(grace, bool) and grace > 0 else 0
        ) or self.settings.checkpoint_grace_s
        remote_id = str(workload.remote_id)
        is_gang = len(members) > 1
        hook_id: str | None = None
        single_lease, single_cell = members[0]
        agent = self._agent_factory(self._ordered_gang_member_pairs(members)[0][1] if is_gang else single_cell)
        try:
            if is_gang:
                ordered = self._ordered_gang_member_pairs(members)
                coord_lease, _coord_cell = ordered[0]
                checkpoint_gang = getattr(agent, "checkpoint_gang", None)
                if not callable(checkpoint_gang):
                    raise StaleOutboxCommand("reclaim gang checkpoint hook is not supported by cell agent")
                gang_members = self._gang_members(
                    ordered,
                    idempotency_prefix=f"{command.idempotency_key}:checkpoint",
                    correlation_id=command.correlation_id,
                )
                obs = await self._run_blocking(
                    checkpoint_gang,
                    coord_lease.cell_id,
                    workload.id,
                    remote_id,
                    gang_members,
                    hook=hook,
                    output_uri=output_uri,
                )
                await self._wait_for_checkpoint(agent, coord_lease.cell_id, obs.remote_id, timeout_s=timeout_s)
            else:
                req = CheckpointRequest(
                    mutation=MutationModel(
                        idempotency_key=f"{command.idempotency_key}:{single_lease.id}:checkpoint",
                        generation=single_lease.generation,
                        fencing_token=single_lease.fencing_token,
                        correlation_id=command.correlation_id,
                    ),
                    hook=hook,
                    output_uri=output_uri,
                )
                obs = await self._run_blocking(agent.checkpoint, single_cell.id, remote_id, req)
                hook_id = obs.remote_id
                await self._wait_for_checkpoint(agent, single_cell.id, obs.remote_id, timeout_s=timeout_s)
        except (StaleOutboxCommand, CellAgentStaleMutationError):
            raise
        except Exception as exc:
            errors: list[str] = []
            if not is_gang and hook_id is not None:
                retire = WorkloadMutationRequest(
                    mutation=MutationModel(
                        idempotency_key=f"{command.idempotency_key}:{single_lease.id}:hook-retire",
                        generation=single_lease.generation,
                        fencing_token=single_lease.fencing_token,
                        correlation_id=command.correlation_id,
                    )
                )
                try:
                    await self._run_blocking(agent.retire, single_cell.id, hook_id, retire)
                except Exception as retire_exc:
                    errors.append(f"checkpoint hook {hook_id} was not retired: {retire_exc}")
                    logger.warning("orphaned checkpoint hook %s after aborted reclaim %s", hook_id, command.id)
            reason = "; ".join([f"checkpoint failed: {exc}", *errors])
            if await self._abort_reclaim(command, reason):
                raise StaleOutboxCommand(f"reclaim aborted: {reason}") from exc
            raise StaleOutboxCommand("reclaim lost ownership during its checkpoint phase") from exc
        return obs.checkpoint_uri or output_uri or ""

    async def _stop_reclaimed_workload(self, command: OutboxRecord, workload: WorkloadRecord, members: _Members) -> None:
        remote_id = str(workload.remote_id)
        if len(members) > 1:
            ordered = self._ordered_gang_member_pairs(members)
            gang_req = GangWorkloadMutationRequest(
                members=self._gang_members(
                    ordered, idempotency_prefix=f"{command.idempotency_key}:stop", correlation_id=command.correlation_id
                )
            )
            coord_lease, coord_cell = ordered[0]
            await self._run_blocking(
                self._agent_factory(coord_cell).stop_gang, coord_lease.cell_id, workload.id, remote_id, gang_req
            )
            return
        lease, cell = members[0]
        req = WorkloadMutationRequest(
            mutation=MutationModel(
                idempotency_key=f"{command.idempotency_key}:{lease.id}:stop",
                generation=lease.generation,
                fencing_token=lease.fencing_token,
                correlation_id=command.correlation_id,
            )
        )
        await self._run_blocking(self._agent_factory(cell).stop, cell.id, remote_id, req)

    async def _record_reclaim_checkpoint(self, command: OutboxRecord, checkpoint_uri: str) -> WorkloadRecord:
        async with self.repository.transaction() as tx:
            current = await tx.get_outbox(command.id)
            if current is None:
                raise StaleOutboxCommand("reclaim command no longer exists")
            self._require_reclaim_claim(current)
            await self.service._lock_settlement(tx, command.aggregate_id)
            owned = await self._owned_reclaim_records(tx, command)
            if owned is None or owned[0].state is not WorkloadState.CHECKPOINTING:
                raise StaleOutboxCommand("reclaim lost ownership before recording its checkpoint")
            workload, _leases = owned
            ensure_workload_transition(workload.state, WorkloadState.CANCELLING)
            recorded = checkpoint_uri or workload.checkpoint_uri
            updated = workload.model_copy(
                update={
                    "state": WorkloadState.CANCELLING,
                    "checkpoint_uri": recorded,
                    "scheduling_reason": "reclaim: checkpoint saved; stopping",
                    "updated_at": utcnow(),
                }
            )
            await tx.put_workload(updated)
            await self.service._audit(
                tx,
                self._principal,
                updated,
                "workload.reclaim_checkpointed",
                previous_state=workload.state.value,
                new_state=updated.state.value,
                payload={"checkpoint_uri": recorded, "command_id": command.id},
            )
            return updated

    async def _abort_reclaim(self, command: OutboxRecord, reason: str) -> bool:
        async with self.repository.transaction() as tx:
            current = await tx.get_outbox(command.id)
            if current is None:
                raise StaleOutboxCommand("reclaim command no longer exists")
            self._require_reclaim_claim(current)
            await self.service._lock_settlement(tx, command.aggregate_id)
            owned = await self._owned_reclaim_records(tx, command)
            if owned is None or owned[0].state is not WorkloadState.CHECKPOINTING:
                return False
            workload, leases = owned
            await self.service._lock_admission_scope(tx, workload.org_id, workload.project_id)
            ensure_workload_transition(workload.state, WorkloadState.RUNNING)
            now = utcnow()
            restored = workload.model_copy(
                update={
                    "state": WorkloadState.RUNNING,
                    "scheduling_reason": f"reclaim aborted: {reason}"[:1000],
                    "reclaim_deadline_at": None,
                    "reclaim_requested_by": None,
                    "updated_at": now,
                }
            )
            await tx.put_workload(restored)
            prior_states = command.payload.get("lease_states")
            for lease in leases:
                prior = prior_states.get(lease.id) if isinstance(prior_states, dict) else None
                state = lease.state
                if lease.state is LeaseState.REVOKING:
                    state = LeaseState.QUARANTINED if prior == LeaseState.QUARANTINED.value else LeaseState.ACTIVE
                await tx.put_lease(
                    lease.model_copy(update={"state": state, "revocation_reason": None, "updated_at": now})
                )
            await self.service._audit(
                tx,
                self._principal,
                restored,
                "workload.reclaim_aborted",
                previous_state=workload.state.value,
                new_state=restored.state.value,
                payload={"reason": reason[:1000], "command_id": command.id},
            )
            await tx.put_outbox(
                current.model_copy(
                    update={"payload": {**current.payload, "aborted_reason": reason[:1000]}, "updated_at": now}
                )
            )
            return True

    async def _clear_reclaim_markers(
        self,
        workload_id: str,
        *,
        expected_generation: int | None = None,
        scheduling_reason: str | None = None,
    ) -> None:
        async with self.repository.transaction() as tx:
            current = await tx.get_workload(workload_id)
            if current is None or (expected_generation is not None and current.generation != expected_generation):
                return
            updates: dict[str, tp.Any] = {
                "reclaim_deadline_at": None,
                "reclaim_requested_by": None,
                "updated_at": utcnow(),
            }
            if scheduling_reason is not None:
                updates["scheduling_reason"] = scheduling_reason
            await tx.put_workload(current.model_copy(update=updates))

    async def _settle_reclaim(
        self,
        command: OutboxRecord,
        status: ExecutionWorkloadStatus,
        message: str | None,
        *,
        checkpoint_uri: str | None = None,
    ) -> None:
        outcome = self._preemption_outcome(status)
        workload, members = await self._load_reclaim_state(command)
        lease = members[0][0]
        effective_uri = checkpoint_uri or workload.checkpoint_uri
        if outcome in {_PreemptionVictimOutcome.SUCCEEDED, _PreemptionVictimOutcome.FAILED}:
            await self._clear_reclaim_markers(workload.id, expected_generation=workload.generation)
            if outcome is _PreemptionVictimOutcome.SUCCEEDED:
                await self._release_terminal(
                    workload, lease, WorkloadState.SUCCEEDED, "workload.succeeded_during_reclaim"
                )
            else:
                await self._release_terminal(
                    workload,
                    lease,
                    WorkloadState.FAILED,
                    "workload.failed_during_reclaim",
                    failure_reason=message or "execution backend reported failure during reclaim",
                )
            return
        actor = str(command.payload.get("actor") or "an administrator")
        reason = str(command.payload.get("reason") or "no reason given")
        policy = str(command.payload.get("reclaim_policy") or workload.spec.reclaim_policy or "requeue")
        if policy == "stop":
            await self._clear_reclaim_markers(
                workload.id,
                expected_generation=command.generation,
                scheduling_reason=f"reclaimed by {actor}: {reason}; stopped with checkpoint preserved",
            )
            await self.service.settle_terminal_workload(
                self._principal,
                workload.id,
                WorkloadState.CANCELLED,
                action="workload.reclaimed_stopped",
                checkpoint_uri=effective_uri,
                expected_generation=command.generation,
                expected_lease_id=lease.id,
                expected_state=workload.state,
            )
            return
        is_governance = bool(command.payload.get("governance_reclaim")) or actor.startswith("reclaim:")
        await self._clear_reclaim_markers(workload.id, expected_generation=command.generation)
        resumed, _lease, _budget = await self.service.settle_preempted_workload(
            self._principal,
            workload.id,
            checkpoint_uri=effective_uri,
            scheduling_reason=f"reclaimed by {actor}: {reason}; waiting to resume",
            action="workload.reclaimed",
            expected_generation=command.generation,
            expected_lease_id=lease.id,
            expected_state=workload.state,
            require_preemption_owner=True,
            provider_preempted=not is_governance,
        )
        if resumed.reclaim_deadline_at is not None or resumed.reclaim_requested_by is not None:
            await self._clear_reclaim_markers(resumed.id, expected_generation=resumed.generation)

    async def _recover_stale_reclaim_command(self, command: OutboxRecord, *, diagnostic: str) -> None:
        async with self._read_session() as tx:
            owned = await self._owned_reclaim_records(tx, command)
        if owned is None:
            await self._discard_outbox(command, provider_diagnostic=diagnostic)
            return
        await self._recover_stale_workload_command(command, expected_state=owned[0].state, diagnostic=diagnostic)
