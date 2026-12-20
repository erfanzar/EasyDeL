# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Administrative reclaim of a running workload: checkpoint, notice, stop, requeue."""

from __future__ import annotations

import typing as tp
from datetime import datetime, timedelta

from eyvan import records as rec
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers.base import ExecutionWorkloadStatus
from eyvan.domain import ProvisionOutcome
from eyvan.domain.governance import reclaim_grace
from eyvan.server.controller import _support as _sup
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service.errors import ConflictError
from eyvan.server.service.state import ensure_workload_transition
from eyvan.worker.agent import models as _am
from eyvan.worker.agent.client import CellAgentStaleMutationError

_WS = rec.WorkloadState
_LS = rec.LeaseState
_PO = _sup._PreemptionVictimOutcome
_Members = tuple[tuple[rec.LeaseRecord, rec.CellRecord], ...]
_P = tp.ParamSpec("_P")
_R = tp.TypeVar("_R")
# Allow one heartbeat race locally, then yield to the durable outbox backoff.
_CLAIM_TRIES = 2


class _ControllerReclaim:
    """Deliver ``workload.reclaim``: checkpoint, stop, then requeue or stop one workload."""

    async def _dispatch_reclaim(self, command: rec.OutboxRecord) -> None:
        command, wl, members = await self._load_reclaim_state(command)
        status, message, uri = await self._reclaim_remote_status(wl, members)
        if status in _sup._PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
            await self._settle_reclaim(command, status, message, checkpoint_uri=uri)
            return

        # Status I/O can outlive the claim or even the entire reclaim decision.
        command, wl, members = await self._load_reclaim_state(command)
        if wl.state is _WS.CHECKPOINTING:
            await self._record_reclaim_checkpoint(command, await self._run_reclaim_checkpoint(command, wl, members))
            command, wl, members = await self._load_reclaim_state(command)

        # Native workers can exit on notice. Never signal them until the required hook has succeeded.
        grace_s = self._reclaim_grace_seconds(command, wl)
        noticed = await self._deliver_reclaim_notice(command, wl, members, grace_s=grace_s) if grace_s > 0 else False
        status, message, uri = await self._reclaim_remote_status(wl, members)
        if status not in _sup._PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
            exited = False
            if noticed and grace_s > 0:
                status, message, uri, exited = await self._wait_for_graceful_reclaim_exit(wl, members, timeout_s=grace_s)
            if not exited and status not in _sup._PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
                # Cancellation or claim transfer during the grace wait supersedes this stop.
                command, wl, members = await self._load_reclaim_state(command)
                await self._stop_reclaimed_workload(command, wl, members)
                status, message, uri = await self._wait_for_reclaim_terminal(wl, members)
        await self._settle_reclaim(command, status, message, checkpoint_uri=uri)

    async def _owned_reclaim_records(
        self, tx: RepositorySession, cmd: rec.OutboxRecord
    ) -> tuple[rec.WorkloadRecord, tuple[rec.LeaseRecord, ...]] | None:
        wl = await tx.get_workload(cmd.aggregate_id)
        if wl is None:
            return None
        try:
            leases = await self.service._reclaim_leases(tx, wl, cmd)
        except ConflictError:
            return None
        return wl, leases

    async def _require_reclaim_claim(
        self, tx: RepositorySession, cmd: rec.OutboxRecord, *, snapshot_started_at: datetime | None = None
    ) -> rec.OutboxRecord:
        current = await self._owned_outbox_command(
            tx,
            cmd,
            topic="workload.reclaim",
            aggregate_type="workload",
            check_attempts=True,
            label="reclaim",
            snapshot_started_at=snapshot_started_at,
        )
        if "aborted_reason" in current.payload:
            raise _sup.StaleOutboxCommand("reclaim command was aborted")
        return current

    async def _load_reclaim_state(self, cmd: rec.OutboxRecord) -> tuple[rec.OutboxRecord, rec.WorkloadRecord, _Members]:
        for _ in range(_CLAIM_TRIES):
            # The heartbeat may renew while even the first get_outbox is in flight.
            # A claim expired before this snapshot is stale; one expiring during
            # it needs a fresh snapshot. Never use the earlier time for a write.
            started = rec.utcnow()
            async with self._read_session() as tx:
                claim = await self._require_reclaim_claim(tx, cmd, snapshot_started_at=started)
                if not self._owns_live_claim(claim, rec.utcnow()):
                    continue
                if (owned := await self._owned_reclaim_records(tx, cmd)) is None:
                    raise _sup.StaleOutboxCommand("reclaim no longer owns the workload generation and its leases")
                wl, leases = owned
                cells = [await tx.get_cell(ls.cell_id) for ls in leases]
            if self._owns_live_claim(claim, rec.utcnow()):
                break
        else:
            raise _sup.ReclaimClaimTimeout("reclaim claim repeatedly expired during member lookup")
        concrete = tuple(c for c in cells if c is not None)
        if len(concrete) != len(leases):
            raise RuntimeError(f"reclaim of {wl.id!r} references a missing execution cell")
        if wl.remote_id is None:
            raise RuntimeError(f"reclaim of {wl.id!r} has no remote execution to stop")
        return claim, wl, tuple(zip(leases, concrete, strict=True))

    async def _run_reclaim_mutation(
        self,
        claim: rec.OutboxRecord,
        wl: rec.WorkloadRecord,
        fn: tp.Callable[_P, _R],
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> _R:
        # Waiting for the executor can outlast the claim. Check inside the worker, not just
        # before enqueueing. Wrap the result because the agent itself may return None.
        def invoke() -> tuple[_R] | None:
            if not self._owns_live_claim(claim, rec.utcnow()):
                return None
            return (fn(*args, **kwargs),)

        for attempt in range(_CLAIM_TRIES):
            if attempt:
                # A heartbeat may have extended the same attempt. Never retry a sent RPC.
                claim, current, _ = await self._load_reclaim_state(claim)
                if current.state is not wl.state or current.remote_id != wl.remote_id:
                    raise _sup.StaleOutboxCommand("reclaim phase changed while waiting for the agent")
            if (result := await self._run_blocking(invoke)) is not None:
                return result[0]
        raise _sup.ReclaimClaimTimeout("reclaim claim repeatedly expired waiting for the agent executor")

    def _reclaim_grace_seconds(self, cmd: rec.OutboxRecord, wl: rec.WorkloadRecord) -> int:
        raw = cmd.payload.get("reclaim_grace_seconds")
        if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
            return raw
        legacy = cmd.payload.get("grace_period_seconds")
        if isinstance(legacy, int) and not isinstance(legacy, bool) and legacy > 0:
            return legacy
        return reclaim_grace(wl.spec, self.settings.default_reclaim_grace_s)

    async def _deliver_reclaim_notice(
        self, cmd: rec.OutboxRecord, wl: rec.WorkloadRecord, members: _Members, *, grace_s: int
    ) -> bool:
        remote_id = str(wl.remote_id)
        deadline_dt = wl.reclaim_deadline_at or (rec.utcnow() + timedelta(seconds=grace_s))
        raw_dl = cmd.payload.get("reclaim_deadline_at")
        raw_ep = cmd.payload.get("reclaim_deadline_epoch_s")
        req_by = cmd.payload.get("requested_by") or wl.reclaim_requested_by
        common: dict[str, tp.Any] = {
            "reason": str(cmd.payload.get("reason") or "reclaim requested")[:500],
            "requested_by": req_by if isinstance(req_by, str) and req_by else None,
            "deadline_at": raw_dl if isinstance(raw_dl, str) and raw_dl else deadline_dt.isoformat(),
            "deadline_epoch_s": float(raw_ep)
            if isinstance(raw_ep, (int, float)) and not isinstance(raw_ep, bool)
            else deadline_dt.timestamp(),
            "grace_seconds": grace_s,
            "policy": "stop" if (cmd.payload.get("reclaim_policy") or wl.spec.reclaim_policy) == "stop" else "requeue",
            "checkpoint_uri": wl.spec.checkpoint_output_uri or wl.checkpoint_uri,
            "workload_id": wl.id,
        }
        if len(members) > 1:
            ordered = self._ordered_gang_member_pairs(members)
            coord_ls, coord_cell = ordered[0]
            if not callable(notifier := getattr(self._agent_factory(coord_cell), "reclaim_notice_gang", None)):
                return False
            req = _am.GangReclaimNoticeRequest(
                members=self._gang_members(
                    ordered, idempotency_prefix=f"{cmd.idempotency_key}:notice", correlation_id=cmd.correlation_id
                ),
                **common,
            )
            notice = await self._run_reclaim_mutation(cmd, wl, notifier, coord_ls.cell_id, wl.id, remote_id, req)
            return notice is not None
        ls, cell = members[0]
        if not callable(notifier := getattr(self._agent_factory(cell), "reclaim_notice", None)):
            return False
        sreq = _am.ReclaimNoticeRequest(
            mutation=self._lease_mutation(
                cmd, lease_id=ls.id, generation=ls.generation, fencing_token=ls.fencing_token, suffix="notice"
            ),
            **common,
        )
        return (await self._run_reclaim_mutation(cmd, wl, notifier, cell.id, remote_id, sreq)) is not None

    async def _reclaim_remote_status(
        self, wl: rec.WorkloadRecord, members: _Members
    ) -> tuple[ExecutionWorkloadStatus, str | None, str | None]:
        rid = str(wl.remote_id)
        if len(members) > 1:
            ls, cell = self._ordered_gang_member_pairs(members)[0]
            obs = await self._run_blocking(self._agent_factory(cell).gang_workload, ls.cell_id, wl.id, rid)
        else:
            _, cell = members[0]
            obs = await self._run_blocking(self._agent_factory(cell).workload, cell.id, rid)
        return obs.status, obs.message, obs.checkpoint_uri

    async def _wait_for_graceful_reclaim_exit(
        self, wl: rec.WorkloadRecord, members: _Members, *, timeout_s: int
    ) -> tuple[ExecutionWorkloadStatus, str | None, str | None, bool]:
        budget = (
            max(0.0, (wl.reclaim_deadline_at - rec.utcnow()).total_seconds())
            if wl.reclaim_deadline_at is not None
            else float(max(timeout_s, 0))
        )
        (st, msg, uri), exited = await _sup.poll_until(
            lambda: self._reclaim_remote_status(wl, members),
            is_done=lambda obs: obs[0] in _sup._PREEMPTION_TERMINAL_WORKLOAD_STATUSES,
            timeout_s=budget,
            poll_s=0.05 if budget <= 5.0 else 1.0,
        )
        return st, msg, uri, exited

    async def _wait_for_reclaim_terminal(
        self, wl: rec.WorkloadRecord, members: _Members
    ) -> tuple[ExecutionWorkloadStatus, str | None, str | None]:
        timeout_s = self.settings.preemption_stop_grace_s
        obs, _ = await _sup.poll_until(
            lambda: self._reclaim_remote_status(wl, members),
            is_done=lambda res: res[0] in _sup._PREEMPTION_TERMINAL_WORKLOAD_STATUSES,
            timeout_s=max(timeout_s, 1),
            poll_s=0.1 if timeout_s <= 5 else 1.0,
            timeout_msg=f"reclaimed workload {wl.id!r} did not stop within {timeout_s}s grace",
        )
        return obs

    async def _run_reclaim_checkpoint(self, cmd: rec.OutboxRecord, wl: rec.WorkloadRecord, members: _Members) -> str:
        hook = cmd.payload.get("hook")
        output_uri = cmd.payload.get("output_uri")
        if not members or not isinstance(hook, str) or not hook:
            raise _sup.StaleOutboxCommand("reclaim checkpoint phase requires at least one cell and a hook")
        if output_uri is not None and not isinstance(output_uri, str):
            raise _sup.StaleOutboxCommand("reclaim checkpoint output URI must be a string when set")
        grace = cmd.payload.get("grace_period_seconds")
        timeout_s = (
            grace if isinstance(grace, int) and not isinstance(grace, bool) and grace > 0 else 0
        ) or self.settings.checkpoint_grace_s
        remote_id = str(wl.remote_id)
        is_gang = len(members) > 1
        hook_id = None
        s_ls, s_cell = members[0]
        agent = self._agent_factory(self._ordered_gang_member_pairs(members)[0][1] if is_gang else s_cell)
        try:
            if is_gang:
                ordered = self._ordered_gang_member_pairs(members)
                coord_ls, _ = ordered[0]
                if not callable(ckpt_gang := getattr(agent, "checkpoint_gang", None)):
                    raise _sup.StaleOutboxCommand("reclaim gang checkpoint hook is not supported by cell agent")
                gm = self._gang_members(
                    ordered, idempotency_prefix=f"{cmd.idempotency_key}:checkpoint", correlation_id=cmd.correlation_id
                )
                obs = await self._run_reclaim_mutation(
                    cmd, wl, ckpt_gang, coord_ls.cell_id, wl.id, remote_id, gm, hook=hook, output_uri=output_uri
                )
                await self._wait_for_checkpoint(agent, coord_ls.cell_id, obs.remote_id, timeout_s=timeout_s)
            else:
                req = _am.CheckpointRequest(
                    mutation=self._lease_mutation(
                        cmd,
                        lease_id=s_ls.id,
                        generation=s_ls.generation,
                        fencing_token=s_ls.fencing_token,
                        suffix="checkpoint",
                    ),
                    hook=hook,
                    output_uri=output_uri,
                )
                obs = await self._run_reclaim_mutation(cmd, wl, agent.checkpoint, s_cell.id, remote_id, req)
                hook_id = obs.remote_id
                await self._wait_for_checkpoint(agent, s_cell.id, obs.remote_id, timeout_s=timeout_s)
        except (_sup.StaleOutboxCommand, _sup.ReclaimClaimTimeout, CellAgentStaleMutationError):
            raise
        except Exception as exc:
            errs = []
            if not is_gang and hook_id is not None:
                # Polling can outlast the attempt. A successor may still need this hook.
                cmd, current, _ = await self._load_reclaim_state(cmd)
                if current.state is not _WS.CHECKPOINTING or current.remote_id != wl.remote_id:
                    raise _sup.StaleOutboxCommand("reclaim no longer owns its checkpoint hook") from None
                launched = _sup._LaunchedCheckpointHook(s_cell, hook_id, s_ls.id, s_ls.generation, s_ls.fencing_token)
                errs = await self._retire_checkpoint_hooks(cmd, [launched], reclaim=current)
            reason = "; ".join([f"checkpoint failed: {exc}", *errs])
            if await self._abort_reclaim(cmd, reason):
                # The outbox logs stale commands at INFO. Keep agent output in the redacted abort record only.
                raise _sup.StaleOutboxCommand("reclaim aborted: checkpoint failed") from None
            raise _sup.StaleOutboxCommand("reclaim lost ownership during its checkpoint phase") from None
        return obs.checkpoint_uri or output_uri or ""

    async def _stop_reclaimed_workload(self, cmd: rec.OutboxRecord, wl: rec.WorkloadRecord, members: _Members) -> None:
        rid = str(wl.remote_id)
        if len(members) > 1:
            ordered = self._ordered_gang_member_pairs(members)
            greq = _am.GangWorkloadMutationRequest(
                members=self._gang_members(
                    ordered, idempotency_prefix=f"{cmd.idempotency_key}:stop", correlation_id=cmd.correlation_id
                )
            )
            coord_ls, coord_cell = ordered[0]
            await self._run_reclaim_mutation(
                cmd, wl, self._agent_factory(coord_cell).stop_gang, coord_ls.cell_id, wl.id, rid, greq
            )
            return
        ls, cell = members[0]
        req = self._lease_mutation_req(
            cmd, lease_id=ls.id, generation=ls.generation, fencing_token=ls.fencing_token, suffix="stop"
        )
        await self._run_reclaim_mutation(cmd, wl, self._agent_factory(cell).stop, cell.id, rid, req)

    async def _record_reclaim_checkpoint(self, cmd: rec.OutboxRecord, ckpt_uri: str) -> rec.WorkloadRecord:
        async with self.repository.transaction() as tx:
            await self._require_reclaim_claim(tx, cmd)
            await self.service._lock_settlement(tx, cmd.aggregate_id)
            owned = await self._owned_reclaim_records(tx, cmd)
            if owned is None or owned[0].state is not _WS.CHECKPOINTING:
                raise _sup.StaleOutboxCommand("reclaim lost ownership before recording its checkpoint")
            wl, _ = owned
            ensure_workload_transition(wl.state, _WS.CANCELLING)
            recorded = ckpt_uri or wl.checkpoint_uri
            updated = wl.model_copy(
                update={
                    "state": _WS.CANCELLING,
                    "checkpoint_uri": recorded,
                    "scheduling_reason": "reclaim: checkpoint saved; stopping",
                    "updated_at": rec.utcnow(),
                }
            )
            await tx.put_workload(updated)
            await self.service._audit(
                tx,
                self._principal,
                updated,
                "workload.reclaim_checkpointed",
                previous_state=wl.state.value,
                new_state=updated.state.value,
                payload={"checkpoint_recorded": bool(recorded), "command_id": cmd.id},
            )
            return updated

    async def _abort_reclaim(self, cmd: rec.OutboxRecord, reason: str) -> bool:
        async with self.repository.transaction() as tx:
            cur = await self._require_reclaim_claim(tx, cmd)
            await self.service._lock_settlement(tx, cmd.aggregate_id)
            owned = await self._owned_reclaim_records(tx, cmd)
            if owned is None or owned[0].state is not _WS.CHECKPOINTING:
                return False
            wl, leases = owned
            reason = _sup.redact_for_workload(wl, reason)
            await self.service._lock_admission_scope(tx, wl.org_id, wl.project_id)
            ensure_workload_transition(wl.state, _WS.RUNNING)
            now = rec.utcnow()
            restored = wl.model_copy(
                update={
                    "state": _WS.RUNNING,
                    "scheduling_reason": f"reclaim aborted: {reason}"[:1000],
                    "reclaim_deadline_at": None,
                    "reclaim_requested_by": None,
                    "updated_at": now,
                }
            )
            await tx.put_workload(restored)
            prior_states = cmd.payload.get("lease_states")
            for ls in leases:
                prior = prior_states.get(ls.id) if isinstance(prior_states, dict) else None
                state = (
                    (_LS.QUARANTINED if prior == _LS.QUARANTINED.value else _LS.ACTIVE)
                    if ls.state is _LS.REVOKING
                    else ls.state
                )
                await tx.put_lease(ls.model_copy(update={"state": state, "revocation_reason": None, "updated_at": now}))
            await self.service._audit(
                tx,
                self._principal,
                restored,
                "workload.reclaim_aborted",
                previous_state=wl.state.value,
                new_state=restored.state.value,
                payload={"reason": reason[:1000], "command_id": cmd.id},
            )
            # A subsequent reclaim can reuse this generation and lease set. Retire this command in
            # the same commit that restores them, even if the controller dies before _finish_outbox.
            await tx.put_outbox(
                cur.model_copy(
                    update={
                        "state": rec.OutboxState.SUCCEEDED,
                        "claimed_by": None,
                        "claimed_until": None,
                        "last_error": None,
                        "failure_code": None,
                        "payload": {**cur.payload, "aborted_reason": reason[:1000]},
                        "updated_at": now,
                    }
                )
            )
            return True

    async def _settle_reclaim(
        self,
        cmd: rec.OutboxRecord,
        status: ExecutionWorkloadStatus,
        message: str | None,
        *,
        checkpoint_uri: str | None = None,
    ) -> None:
        cmd, wl, members = await self._load_reclaim_state(cmd)
        try:
            await self._apply_reclaim_outcome(
                cmd, wl, members[0][0], self._preemption_outcome(status), message, checkpoint_uri or wl.checkpoint_uri
            )
        except ConflictError:
            # Report a superseded command as stale, but don't swallow unrelated settlement failures.
            await self._load_reclaim_state(cmd)
            raise

    async def _apply_reclaim_outcome(
        self,
        cmd: rec.OutboxRecord,
        wl: rec.WorkloadRecord,
        ls: rec.LeaseRecord,
        outcome: _PO,
        message: str | None,
        uri: str | None,
    ) -> None:
        if outcome in {_PO.SUCCEEDED, _PO.FAILED}:
            ok = outcome is _PO.SUCCEEDED
            await self._release_terminal(
                wl,
                ls,
                _WS.SUCCEEDED if ok else _WS.FAILED,
                "workload.succeeded_during_reclaim" if ok else "workload.failed_during_reclaim",
                failure_reason=None if ok else (message or "execution backend reported failure during reclaim"),
                expected_reclaim_command=cmd,
            )
            return
        actor = str(cmd.payload.get("actor") or "an administrator")
        reason = str(cmd.payload.get("reason") or "no reason given")
        policy = str(cmd.payload.get("reclaim_policy") or wl.spec.reclaim_policy or "requeue")
        if policy == "stop":
            await self.service.settle_terminal_workload(
                self._principal,
                wl.id,
                _WS.CANCELLED,
                action="workload.reclaimed_stopped",
                checkpoint_uri=uri,
                reclaim_stop_reason=f"reclaimed by {actor}: {reason}; stopped with checkpoint preserved",
                expected_reclaim_command=cmd,
                expected_generation=cmd.generation,
                expected_lease_id=ls.id,
                expected_state=wl.state,
            )
            return
        is_gov = bool(cmd.payload.get("governance_reclaim")) or actor.startswith("reclaim:")
        await self.service.settle_preempted_workload(
            self._principal,
            wl.id,
            checkpoint_uri=uri,
            scheduling_reason=f"reclaimed by {actor}: {reason}; waiting to resume",
            action="workload.reclaimed",
            expected_reclaim_command=cmd,
            expected_generation=cmd.generation,
            expected_lease_id=ls.id,
            expected_state=wl.state,
            require_preemption_owner=True,
            provider_preempted=not is_gov,
        )

    async def _reclaim_fence_changes(
        self, tx: RepositorySession, leases: tuple[rec.LeaseRecord, ...], detail: str
    ) -> list[tuple[rec.CellRecord, rec.CellRecord]] | None:
        changes = []
        for ls in leases:
            cell = await tx.get_cell(ls.cell_id)
            if cell is None:
                return None
            if cell.generation != ls.cell_generation or cell.state not in {
                rec.CellState.REGISTERING,
                rec.CellState.READY,
                rec.CellState.UNAVAILABLE,
            }:
                continue
            updated = self._unavailable_cell_copy(
                cell,
                phase=CapacityStatus.NEEDS_RECREATE,
                reason="agent_fence_conflict",
                detail=detail[:2048],
                outcome=ProvisionOutcome.INTERRUPTED,
                now=rec.utcnow(),
            )
            changes.append((cell, updated))
        return changes

    async def _recover_stale_reclaim_command(self, cmd: rec.OutboxRecord, *, diagnostic: str) -> None:
        try:
            async with self._read_session() as tx:
                await self._require_reclaim_claim(tx, cmd)
                observed = await self._owned_reclaim_records(tx, cmd)
            if observed is not None:
                await self._best_effort_archive_logs(observed[0])

            # The workload, leases and even their states can be reused during log I/O. Lock the
            # original attempt again and commit its discard, cell fences and settlement together.
            detail = f"workload {cmd.aggregate_id!r} {cmd.topic} fence conflict: {diagnostic}"
            async with self.repository.transaction() as tx:
                cur = await self._require_reclaim_claim(tx, cmd)
                await self.service._lock_settlement(tx, cmd.aggregate_id)
                owned = await self._owned_reclaim_records(tx, cmd)
                await tx.put_outbox(
                    cur.model_copy(
                        update={
                            "state": rec.OutboxState.DISCARDED,
                            "claimed_by": None,
                            "claimed_until": None,
                            "last_error": (cur.last_error if cur.last_error is not None else diagnostic)[:2000],
                            "updated_at": rec.utcnow(),
                        }
                    )
                )
                if observed is None or owned is None or owned[0].state is not observed[0].state:
                    return
                wl, leases = owned
                await self.service._lock_admission_scope(tx, wl.org_id, wl.project_id)
                changes = await self._reclaim_fence_changes(tx, leases, detail)
                if changes is None:
                    return
                if not self._owns_live_claim(cur, rec.utcnow()):
                    raise _sup.StaleOutboxCommand("reclaim claim expired while locking settlement")
                for _, updated in changes:
                    await tx.put_cell(updated)
                failed = await self.service._transition_workload(
                    tx,
                    self._principal,
                    wl,
                    _WS.FAILED,
                    "workload.agent_fence_conflict",
                    updates={
                        "failure_reason": f"cell-agent reclaim fence conflict: {diagnostic}",
                        "reclaim_deadline_at": None,
                        "reclaim_requested_by": None,
                    },
                )
                await self.service._settle_workload_leases(tx, self._principal, failed, leases, _WS.FAILED.value)
        except _sup.StaleOutboxCommand:
            # Even discarding by worker ID alone could retire a later attempt on this worker.
            return
        for before, after in changes:
            self._capacity_lifecycle.transition(before, after, reason=detail)
        await self.reconcile_unmanaged_capacity_recoveries_once()
