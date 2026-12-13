# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The multi-phase preemption protocol and its checkpoint hooks."""

from __future__ import annotations

import asyncio
import typing as tp
from datetime import timedelta

from pydantic import ValidationError

from eyvan.capacity.drivers.base import ExecutionWorkloadStatus
from eyvan.records import (
    CellRecord,
    CellState,
    LeaseRecord,
    LeaseState,
    OutboxRecord,
    WorkloadRecord,
    WorkloadState,
    utcnow,
)
from eyvan.server.controller._support import (
    _NON_DELETED_CELL_STATES,
    _NON_TERMINAL_WORKLOAD_STATES,
    _PREEMPTION_TERMINAL_WORKLOAD_STATUSES,
    PreemptionCheckpointError,
    StaleOutboxCommand,
    _LaunchedCheckpointHook,
    _PreemptionCheckpointUris,
    _PreemptionStoppedVictims,
    _PreemptionVictim,
    _PreemptionVictimOutcome,
    _PreemptionVictimOutcomes,
    logger,
)
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service.control_plane import storage_scope
from eyvan.server.service.errors import InputError
from eyvan.server.service.state import ACTIVE_LEASE_STATES
from eyvan.worker.agent.client import CellAgentClient, CellAgentStaleMutationError
from eyvan.worker.agent.models import CheckpointRequest, MutationModel, WorkloadMutationRequest

_PREEMPT_WL_STATES = frozenset({WorkloadState.CHECKPOINTING, WorkloadState.CANCELLING})
_PREEMPT_LEASE_STATES = frozenset({LeaseState.REVOKING, LeaseState.QUARANTINED})


class _ControllerPreemption:
    """Multi-phase checkpoint-and-stop preemption protocol."""

    def _victim_already_released(
        self,
        workload: WorkloadRecord | None,
        lease: LeaseRecord | None,
        victim: _PreemptionVictim,
    ) -> bool:
        return (
            workload is not None
            and lease is not None
            and lease.state is LeaseState.RELEASED
            and workload.generation > victim.generation
            and lease.id not in self._workload_lease_ids(workload)
        )

    def _victim_owned(
        self,
        command_id: str,
        workload: WorkloadRecord | None,
        lease: LeaseRecord | None,
        victim: _PreemptionVictim,
    ) -> bool:
        return (
            workload is not None
            and lease is not None
            and workload.generation == victim.generation
            and lease.id in self._workload_lease_ids(workload)
            and workload.preemption_id == command_id
            and lease.generation == victim.generation
            and lease.cell_id == victim.cell_id
            and lease.revocation_reason == "preemption"
            and workload.state in _PREEMPT_WL_STATES
            and lease.state in _PREEMPT_LEASE_STATES
        )

    async def _lock_plan_scopes(
        self,
        tx: RepositorySession,
        workloads: tp.Mapping[str, WorkloadRecord | None],
        victim_ids: tp.Iterable[str],
        *,
        lock_budget: bool = False,
    ) -> None:
        for wid in sorted(set(victim_ids)):
            await self.service._lock_settlement(tx, wid)
        scopes = sorted({(w.org_id, w.project_id) for w in workloads.values() if w is not None})
        for org_id, project_id in scopes:
            await self.service._lock_admission_scope(tx, org_id, project_id)
            if lock_budget:
                scope = storage_scope(org_id, project_id)
                await tx.get_idempotency(scope, "budget.settle", scope)

    async def _dispatch_preemption(self, command: OutboxRecord) -> None:
        prepared = await self._prepare_preemption_plan(command)
        if prepared is None:
            raise StaleOutboxCommand("preemption plan is no longer admissible")
        if prepared.payload.get("execution_completed"):
            return

        phase = str(prepared.payload.get("phase") or "checkpointing")
        if phase == "checkpointing":
            checkpoint_uris: dict[str, str | None] = {}
            victim_outcomes: dict[str, _PreemptionVictimOutcome] = {}
            launched_hooks: list[_LaunchedCheckpointHook] = []
            try:
                for victim in self._preemption_victims(prepared):
                    prepared = await self._renew_preemption_claim(prepared)
                    state = await self._load_preemption_victim(prepared, victim)
                    if state is None:
                        continue
                    workload, lease, cell = state
                    checkpoint_uri: str | None = None
                    agent = self._agent_factory(cell)
                    if workload.remote_id:
                        source = await self._run_blocking(agent.workload, cell.id, workload.remote_id)
                        if source.checkpoint_uri:
                            checkpoint_uri = source.checkpoint_uri
                        if source.status in _PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
                            victim_outcomes[lease.id] = self._preemption_outcome(source.status)
                            checkpoint_uris[workload.id] = checkpoint_uri or checkpoint_uris.get(workload.id)
                            continue
                    if victim.checkpoint and victim.hook and workload.remote_id:
                        request = CheckpointRequest(
                            mutation=MutationModel(
                                idempotency_key=f"{prepared.idempotency_key}:{lease.id}",
                                generation=victim.generation,
                                fencing_token=lease.fencing_token,
                                correlation_id=prepared.correlation_id,
                            ),
                            hook=victim.hook,
                            output_uri=victim.output_uri,
                        )
                        checkpoint = await self._run_blocking(agent.checkpoint, cell.id, workload.remote_id, request)
                        launched_hooks.append(
                            _LaunchedCheckpointHook(
                                cell=cell,
                                remote_id=checkpoint.remote_id,
                                lease_id=lease.id,
                                generation=victim.generation,
                                fencing_token=lease.fencing_token,
                            )
                        )
                        await self._wait_for_checkpoint(
                            agent,
                            cell.id,
                            checkpoint.remote_id,
                            timeout_s=victim.grace_period_seconds or self.settings.checkpoint_grace_s,
                        )
                        checkpoint_uri = checkpoint.checkpoint_uri or victim.output_uri
                    checkpoint_uris[workload.id] = checkpoint_uri or checkpoint_uris.get(workload.id)
                prepared = await self._advance_preemption_to_stopping(prepared, checkpoint_uris, victim_outcomes)
            except StaleOutboxCommand:
                raise
            except Exception as exc:
                retire_errors = await self._retire_checkpoint_hooks(prepared, launched_hooks)
                reason = "; ".join([str(exc), *retire_errors])
                if await self._abort_preemption_checkpoint_phase(prepared, reason):
                    raise StaleOutboxCommand(f"preemption checkpoint phase aborted: {reason}") from exc
                prepared = await self._renew_preemption_claim(prepared)

        if str(prepared.payload.get("phase")) != "stopping":
            raise RuntimeError("started preemption plan has an invalid durable phase")
        stop_errors: list[str] = []
        for victim in self._preemption_victims(prepared):
            prepared = await self._renew_preemption_claim(prepared)
            if victim.lease_id in self._preemption_victim_outcomes(prepared):
                continue
            try:
                outcome = _PreemptionVictimOutcome.PREEMPTED
                state = await self._load_preemption_victim(prepared, victim)
                if state is not None:
                    workload, lease, cell = state
                    if workload.remote_id:
                        agent = self._agent_factory(cell)
                        status = (await self._run_blocking(agent.workload, cell.id, workload.remote_id)).status
                        if status not in _PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
                            request = WorkloadMutationRequest(
                                mutation=MutationModel(
                                    idempotency_key=f"{prepared.idempotency_key}:{lease.id}",
                                    generation=victim.generation,
                                    fencing_token=lease.fencing_token,
                                    correlation_id=prepared.correlation_id,
                                )
                            )
                            await self._run_blocking(agent.stop, cell.id, workload.remote_id, request)
                            status = await self._wait_for_workload_terminal(
                                agent, cell.id, workload.remote_id, timeout_s=self.settings.preemption_stop_grace_s
                            )
                        outcome = self._preemption_outcome(status)
                prepared = await self._record_preemption_victim_stopped(prepared.id, victim.lease_id, outcome)
            except (StaleOutboxCommand, CellAgentStaleMutationError):
                raise
            except Exception as exc:
                stop_errors.append(f"{victim.lease_id}: {exc}")
        if stop_errors:
            raise RuntimeError("preemption stop phase incomplete: " + "; ".join(stop_errors))

        await self._finalize_preemption_plan(prepared, self._preemption_checkpoint_uris(prepared))

    @staticmethod
    def _preemption_outcome(status: ExecutionWorkloadStatus) -> _PreemptionVictimOutcome:
        if status is ExecutionWorkloadStatus.SUCCEEDED:
            return _PreemptionVictimOutcome.SUCCEEDED
        if status is ExecutionWorkloadStatus.FAILED:
            return _PreemptionVictimOutcome.FAILED
        if status in {
            ExecutionWorkloadStatus.STOPPED,
            ExecutionWorkloadStatus.LOST,
            ExecutionWorkloadStatus.NOT_FOUND,
        }:
            return _PreemptionVictimOutcome.PREEMPTED
        raise RuntimeError(f"preemption outcome requires a terminal workload status, got {status.value}")

    @staticmethod
    def _parse_payload_model(raw: tp.Any, model_cls: tp.Any, message: str) -> tp.Any:
        try:
            return model_cls.model_validate(raw).root
        except ValidationError as exc:
            raise StaleOutboxCommand(message) from exc

    @staticmethod
    def _preemption_victims(command: OutboxRecord) -> tuple[_PreemptionVictim, ...]:
        raw = command.payload.get("victims")
        if not isinstance(raw, list) or not raw:
            raise StaleOutboxCommand("preemption plan has no victim set")
        try:
            return tuple(_PreemptionVictim.model_validate(item) for item in raw)
        except ValidationError as exc:
            raise StaleOutboxCommand("preemption plan contains an invalid victim") from exc

    @classmethod
    def _preemption_checkpoint_uris(cls, command: OutboxRecord) -> dict[str, str | None]:
        return cls._parse_payload_model(
            command.payload.get("checkpoint_uris", {}),
            _PreemptionCheckpointUris,
            "preemption plan contains invalid checkpoint URIs",
        )

    @classmethod
    def _preemption_victim_outcomes(cls, command: OutboxRecord) -> dict[str, _PreemptionVictimOutcome]:
        return cls._parse_payload_model(
            command.payload.get("victim_outcomes", {}),
            _PreemptionVictimOutcomes,
            "preemption plan contains invalid victim outcomes",
        )

    @classmethod
    def _preemption_stopped_victims(cls, command: OutboxRecord) -> list[str]:
        return cls._parse_payload_model(
            command.payload.get("stopped_victims", []),
            _PreemptionStoppedVictims,
            "preemption plan contains an invalid stopped-victim set",
        )

    async def _prepare_preemption_plan(self, command: OutboxRecord) -> OutboxRecord | None:
        async with self.repository.transaction() as tx:
            current = await tx.get_outbox(command.id)
            if current is None:
                raise StaleOutboxCommand("preemption command no longer exists")
            self._require_preemption_claim(current)
            if current.payload.get("execution_started"):
                return current

            victims = self._preemption_victims(current)
            victim_wids = sorted({v.workload_id for v in victims})
            target_id = str(current.payload["target_workload_id"])
            for wid in victim_wids:
                await self.service._lock_settlement(tx, wid)
            workloads = {wid: await tx.get_workload(wid) for wid in sorted({target_id, *victim_wids})}
            leases = {lid: await tx.get_lease(lid) for lid in sorted({v.lease_id for v in victims})}
            target = workloads.get(target_id)
            for org_id, project_id in sorted({(w.org_id, w.project_id) for w in workloads.values() if w is not None}):
                await self.service._lock_admission_scope(tx, org_id, project_id)

            stale = (
                target is None
                or target.state is not WorkloadState.PENDING
                or target.generation != int(current.payload["target_generation"])
                or target.attempt != int(current.payload["target_attempt"])
                or target.preemption_id != current.id
                or self.service.scheduler is None
                or any(
                    not self._victim_owned(current.id, workloads.get(v.workload_id), leases.get(v.lease_id), v)
                    for v in victims
                )
            )
            if not stale and target is not None and self.service.scheduler is not None:
                cell = await tx.get_cell(str(current.payload["cell_id"]))
                stale = cell is None or cell.state is not CellState.READY
                if not stale:
                    for lease in leases.values():
                        member_cell = None if lease is None else await tx.get_cell(lease.cell_id)
                        if (
                            lease is None
                            or member_cell is None
                            or member_cell.state is not CellState.READY
                            or lease.cell_generation != member_cell.generation
                        ):
                            stale = True
                            break
                policy = await tx.get_policy(target.org_id, target.project_id)
                if not stale and policy is not None:
                    try:
                        self.service._validate_workload_policy(target.spec, policy)
                    except InputError:
                        stale = True
                if not stale:
                    budget = await tx.get_budget(target.org_id, target.project_id)
                    active_leases = await tx.list_leases(states=ACTIVE_LEASE_STATES)
                    active_wids = {c.workload_id for c in active_leases}
                    val_workloads = [
                        c
                        for c in await tx.list_workloads(states=_NON_TERMINAL_WORKLOAD_STATES)
                        if c.id == target.id or c.id in active_wids
                    ]
                    loaded_ids = {c.id for c in val_workloads}
                    for missing_id in sorted(active_wids - loaded_ids):
                        owner = await tx.get_workload(missing_id)
                        if owner is not None:
                            val_workloads.append(owner)
                    refreshed = self.service.scheduler.schedule(
                        val_workloads,
                        await tx.list_cells(states=_NON_DELETED_CELL_STATES),
                        leases=active_leases,
                        budgets=() if budget is None else (budget,),
                        quotas=await tx.list_quotas(org_id=target.org_id),
                        policies=await tx.list_policies(),
                        grants=await tx.list_budget_grants() if self.service.plane_id else [],
                        quota_grants=await tx.list_quota_grants() if self.service.plane_id else [],
                        plane_id=self.service.plane_id,
                    )
                    current_plan = next((c for c in refreshed.preemptions if c.workload_id == target.id), None)
                    stale = (
                        current_plan is None
                        or current_plan.cell_id != str(current.payload["cell_id"])
                        or tuple(v.lease_id for v in current_plan.victims) != tuple(v.lease_id for v in victims)
                    )

            if stale:
                await self._rollback_preemption_plan(tx, current, workloads, leases)
                return None

            now = utcnow()
            prepared = current.model_copy(
                update={
                    "payload": {
                        **current.payload,
                        "execution_started": True,
                        "execution_started_at": now.isoformat(),
                        "phase": "checkpointing",
                        "checkpoint_uris": {},
                        "victim_outcomes": {},
                        "stopped_victims": [],
                    },
                    "updated_at": now,
                }
            )
            await tx.put_outbox(prepared)
            return prepared

    def _require_preemption_claim(self, command: OutboxRecord) -> None:
        if not self._owns_live_claim(command, utcnow()):
            raise StaleOutboxCommand("preemption command claim expired or moved to another worker")

    async def _renew_preemption_claim(self, command: OutboxRecord) -> OutboxRecord:
        if command.topic != "workload.preempt":
            raise StaleOutboxCommand(f"outbox command {command.id!r} is not a preemption command")
        return await self._renew_outbox_claim(command)

    async def _advance_preemption_to_stopping(
        self,
        command: OutboxRecord,
        checkpoint_uris: dict[str, str | None],
        victim_outcomes: dict[str, _PreemptionVictimOutcome],
    ) -> OutboxRecord:
        async with self.repository.transaction() as tx:
            current = await tx.get_outbox(command.id)
            if current is None:
                raise StaleOutboxCommand("preemption command no longer exists")
            self._require_preemption_claim(current)
            phase = str(current.payload.get("phase") or "checkpointing")
            if phase == "stopping":
                return current
            if phase != "checkpointing" or current.payload.get("execution_completed"):
                raise StaleOutboxCommand("preemption checkpoint phase is no longer active")
            now = utcnow()
            advanced = current.model_copy(
                update={
                    "payload": {
                        **current.payload,
                        "phase": "stopping",
                        "checkpoint_uris": checkpoint_uris,
                        "victim_outcomes": {lid: outcome.value for lid, outcome in victim_outcomes.items()},
                        "stopped_victims": self._preemption_stopped_victims(current),
                        "stopping_started_at": now.isoformat(),
                    },
                    "claimed_until": now + timedelta(seconds=max(self.settings.outbox_claim_ttl_s, 1)),
                    "updated_at": now,
                }
            )
            await tx.put_outbox(advanced)
            return advanced

    async def _record_preemption_victim_stopped(
        self, command_id: str, lease_id: str, outcome: _PreemptionVictimOutcome
    ) -> OutboxRecord:
        async with self.repository.transaction() as tx:
            current = await tx.get_outbox(command_id)
            if current is None:
                raise StaleOutboxCommand("preemption command no longer exists")
            self._require_preemption_claim(current)
            if str(current.payload.get("phase")) != "stopping" or current.payload.get("execution_completed"):
                raise StaleOutboxCommand("preemption stop phase is no longer active")
            stopped = list(dict.fromkeys([*self._preemption_stopped_victims(current), lease_id]))
            outcomes = {**self._preemption_victim_outcomes(current), lease_id: outcome}
            now = utcnow()
            updated = current.model_copy(
                update={
                    "payload": {
                        **current.payload,
                        "stopped_victims": stopped,
                        "victim_outcomes": {lid: val.value for lid, val in outcomes.items()},
                    },
                    "claimed_until": now + timedelta(seconds=max(self.settings.outbox_claim_ttl_s, 1)),
                    "updated_at": now,
                }
            )
            await tx.put_outbox(updated)
            return updated

    async def _rollback_preemption_plan(
        self,
        tx: RepositorySession,
        command: OutboxRecord,
        workloads: dict[str, WorkloadRecord | None],
        leases: dict[str, LeaseRecord | None],
    ) -> None:
        now = utcnow()
        for victim in self._preemption_victims(command):
            workload = workloads.get(victim.workload_id)
            lease = leases.get(victim.lease_id)
            if not self._victim_owned(command.id, workload, lease, victim):
                continue
            assert workload is not None and lease is not None
            await tx.put_workload(
                workload.model_copy(update={"state": victim.workload_state, "preemption_id": None, "updated_at": now})
            )
            await tx.put_lease(
                lease.model_copy(update={"state": victim.lease_state, "revocation_reason": None, "updated_at": now})
            )
            if (
                victim.workload_state is WorkloadState.LEASED
                and workload.remote_id is None
                and lease.id == workload.lease_id
            ):
                await self.service._outbox(
                    tx,
                    topic="workload.dispatch",
                    aggregate_type="workload",
                    aggregate_id=workload.id,
                    idempotency_key=f"dispatch:{lease.id}:{lease.generation}:rollback:{command.id}",
                    generation=lease.generation,
                    payload={"workload_id": workload.id, "lease_id": lease.id, "cell_id": lease.cell_id},
                )

        target = workloads.get(str(command.payload["target_workload_id"]))
        if target is not None and target.state is WorkloadState.PENDING and target.preemption_id == command.id:
            await tx.put_workload(
                target.model_copy(
                    update={
                        "preemption_id": None,
                        "scheduling_reason": "preemption invalidated; waiting for scheduling",
                        "updated_at": now,
                    }
                )
            )

    async def _retire_checkpoint_hooks(
        self, command: OutboxRecord, hooks: tp.Sequence[_LaunchedCheckpointHook]
    ) -> list[str]:
        errors: list[str] = []
        for hook in hooks:
            request = WorkloadMutationRequest(
                mutation=MutationModel(
                    idempotency_key=f"{command.idempotency_key}:{hook.lease_id}:hook-retire",
                    generation=hook.generation,
                    fencing_token=hook.fencing_token,
                    correlation_id=command.correlation_id,
                )
            )
            try:
                await self._run_blocking(self._agent_factory(hook.cell).retire, hook.cell.id, hook.remote_id, request)
            except Exception as exc:
                errors.append(f"checkpoint hook {hook.remote_id} was not retired: {exc}")
                logger.warning(
                    "orphaned checkpoint hook %s on cell %s after aborted preemption %s: %s",
                    hook.remote_id,
                    hook.cell.id,
                    command.id,
                    exc,
                )
        return errors

    async def _abort_preemption_checkpoint_phase(self, command: OutboxRecord, reason: str) -> bool:
        victims = self._preemption_victims(command)
        async with self.repository.transaction() as tx:
            current = await tx.get_outbox(command.id)
            if current is None:
                raise StaleOutboxCommand("preemption command no longer exists")
            self._require_preemption_claim(current)
            if str(current.payload.get("phase") or "checkpointing") != "checkpointing":
                return False
            victim_wids = [v.workload_id for v in victims]
            for wid in sorted(set(victim_wids)):
                await self.service._lock_settlement(tx, wid)
            wids = sorted({str(command.payload["target_workload_id"]), *victim_wids})
            workloads = {wid: await tx.get_workload(wid) for wid in wids}
            leases = {v.lease_id: await tx.get_lease(v.lease_id) for v in victims}
            for org_id, project_id in sorted({(w.org_id, w.project_id) for w in workloads.values() if w is not None}):
                await self.service._lock_admission_scope(tx, org_id, project_id)
            await self._rollback_preemption_plan(tx, current, workloads, leases)
            now = utcnow()
            await tx.put_outbox(
                current.model_copy(
                    update={
                        "payload": {
                            **current.payload,
                            "execution_completed": True,
                            "aborted_reason": reason[:1000],
                            "execution_completed_at": now.isoformat(),
                        },
                        "updated_at": now,
                    }
                )
            )
            return True

    async def _load_preemption_victim(
        self, command: OutboxRecord, victim: _PreemptionVictim
    ) -> tuple[WorkloadRecord, LeaseRecord, CellRecord] | None:
        async with self._read_session() as tx:
            workload = await tx.get_workload(victim.workload_id)
            lease = await tx.get_lease(victim.lease_id)
            if self._victim_already_released(workload, lease, victim):
                return None
            cell = await tx.get_cell(victim.cell_id)
            if workload is None or lease is None or cell is None:
                raise RuntimeError("started preemption plan references a missing workload, lease, or cell")
            if not self._victim_owned(command.id, workload, lease, victim):
                raise RuntimeError("started preemption plan lost ownership of a victim")
            return workload, lease, cell

    async def _finalize_preemption_plan(self, command: OutboxRecord, checkpoint_uris: dict[str, str | None]) -> None:
        victims = self._preemption_victims(command)
        members_by_workload: dict[str, list[_PreemptionVictim]] = {}
        for victim in victims:
            members_by_workload.setdefault(victim.workload_id, []).append(victim)
        outcomes = self._preemption_victim_outcomes(command)
        finished_outcomes = {_PreemptionVictimOutcome.SUCCEEDED, _PreemptionVictimOutcome.FAILED}
        if any(outcome in finished_outcomes for outcome in outcomes.values()):
            async with self._read_session() as tx:
                finished = [
                    await tx.get_workload(wid)
                    for wid, members in members_by_workload.items()
                    if any(outcomes.get(m.lease_id) in finished_outcomes for m in members)
                ]
            for workload in finished:
                if workload is not None:
                    try:
                        await self._archive_terminal_logs(workload)
                    except Exception:
                        logger.warning("could not archive logs for %s before release", workload.id, exc_info=True)
        async with self.repository.transaction() as tx:
            current_command = await tx.get_outbox(command.id)
            if current_command is None:
                raise StaleOutboxCommand("preemption command no longer exists")
            self._require_preemption_claim(current_command)
            if current_command.payload.get("execution_completed"):
                return
            outcomes = self._preemption_victim_outcomes(current_command)
            expected_lease_ids = {v.lease_id for v in victims}
            if str(current_command.payload.get("phase")) != "stopping" or not expected_lease_ids <= outcomes.keys():
                raise RuntimeError("preemption plan cannot finalize before every victim is terminal")
            victim_wids = [v.workload_id for v in victims]
            for wid in sorted(set(victim_wids)):
                await self.service._lock_settlement(tx, wid)
            workloads = {v.workload_id: await tx.get_workload(v.workload_id) for v in victims}
            leases = {v.lease_id: await tx.get_lease(v.lease_id) for v in victims}
            await self._lock_plan_scopes(tx, workloads, (), lock_budget=True)

            for victim in victims:
                workload = workloads.get(victim.workload_id)
                lease = leases.get(victim.lease_id)
                if self._victim_already_released(workload, lease, victim):
                    continue
                if not self._victim_owned(command.id, workload, lease, victim):
                    raise RuntimeError("started preemption plan cannot settle a victim it no longer owns")
                assert workload is not None and lease is not None
                members = members_by_workload[workload.id]
                member_outcomes = {outcomes[m.lease_id] for m in members}
                if _PreemptionVictimOutcome.FAILED in member_outcomes:
                    outcome = _PreemptionVictimOutcome.FAILED
                elif member_outcomes == {_PreemptionVictimOutcome.SUCCEEDED}:
                    outcome = _PreemptionVictimOutcome.SUCCEEDED
                else:
                    outcome = _PreemptionVictimOutcome.PREEMPTED
                settled, _, _ = await self.service._settle_lease(
                    tx, self._principal, workload, lease, reason=outcome.value
                )
                if victim.lease_id != members[-1].lease_id:
                    continue
                if outcome in finished_outcomes:
                    target_state = (
                        WorkloadState.SUCCEEDED
                        if outcome is _PreemptionVictimOutcome.SUCCEEDED
                        else WorkloadState.FAILED
                    )
                    terminal = await self.service._transition_workload(
                        tx, self._principal, workload, target_state, f"workload.{outcome.value}_during_preemption"
                    )
                    await tx.put_workload(terminal.model_copy(update={"preemption_id": None, "updated_at": utcnow()}))
                    continue
                now = utcnow()
                checkpoint_uri = checkpoint_uris.get(workload.id) or workload.checkpoint_uri
                next_gen = workload.generation + 1
                resumed = workload.model_copy(
                    update={
                        "state": WorkloadState.PENDING,
                        "attempt": workload.attempt + 1,
                        "generation": next_gen,
                        "spec": self.service.result_spec_for_generation(
                            workload.spec, workload_id=workload.id, generation=next_gen
                        ),
                        "lease_id": None,
                        "lease_ids": (),
                        "dispatch_reservation": None,
                        "remote_id": None,
                        "service_endpoint": None,
                        "checkpoint_uri": checkpoint_uri,
                        "scheduling_reason": "preempted; waiting to resume",
                        "preemption_id": None,
                        "updated_at": now,
                    }
                )
                await self.service._put_workload_keeping_references(tx, resumed)
                await self.service._audit(
                    tx,
                    self._principal,
                    resumed,
                    "workload.preempted",
                    previous_state=workload.state.value,
                    new_state=resumed.state.value,
                    payload={"checkpoint_uri": checkpoint_uri, "released_lease_id": settled.id},
                )

            now = utcnow()
            await tx.put_outbox(
                current_command.model_copy(
                    update={
                        "payload": {
                            **current_command.payload,
                            "execution_completed": True,
                            "execution_completed_at": now.isoformat(),
                        },
                        "updated_at": now,
                    }
                )
            )
            target = await tx.get_workload(str(command.payload["target_workload_id"]))
            if target is not None and target.preemption_id == command.id:
                await tx.put_workload(target.model_copy(update={"preemption_id": None, "updated_at": now}))

    async def _wait_for_checkpoint(
        self, agent: CellAgentClient, cell_id: str, checkpoint_job_id: str, *, timeout_s: int
    ) -> None:
        deadline = asyncio.get_running_loop().time() + max(timeout_s, 1)
        while True:
            status = (await self._run_blocking(agent.workload, cell_id, checkpoint_job_id)).status
            if status is ExecutionWorkloadStatus.SUCCEEDED:
                return
            if status in {ExecutionWorkloadStatus.FAILED, ExecutionWorkloadStatus.STOPPED}:
                raise PreemptionCheckpointError(f"checkpoint hook {checkpoint_job_id!r} ended in {status.value}")
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f"checkpoint hook {checkpoint_job_id!r} exceeded {timeout_s}s grace")
            await asyncio.sleep(1)

    async def _wait_for_workload_terminal(
        self, agent: CellAgentClient, cell_id: str, remote_id: str, *, timeout_s: int
    ) -> ExecutionWorkloadStatus:
        deadline = asyncio.get_running_loop().time() + max(timeout_s, 1)
        while True:
            status = (await self._run_blocking(agent.workload, cell_id, remote_id)).status
            if status in _PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
                return status
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f"remote workload {remote_id!r} did not stop within {timeout_s}s grace")
            await asyncio.sleep(1)
