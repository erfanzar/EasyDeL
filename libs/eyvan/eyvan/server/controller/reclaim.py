# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Administrative reclaim of a running workload: notice, checkpoint, stop, requeue."""

from __future__ import annotations

import typing as tp
from datetime import timedelta

from eyvan import records as rec
from eyvan.capacity.drivers.base import ExecutionWorkloadStatus
from eyvan.server.controller import _support as _sup
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service.state import ensure_workload_transition
from eyvan.worker.agent import models as _am
from eyvan.worker.agent.client import CellAgentStaleMutationError

_WS = rec.WorkloadState
_LS = rec.LeaseState
_PO = _sup._PreemptionVictimOutcome
_Members = tuple[tuple[rec.LeaseRecord, rec.CellRecord], ...]


class _ControllerReclaim:
    """Deliver ``workload.reclaim``: checkpoint, stop, then requeue or stop one workload."""

    async def _dispatch_reclaim(self, command: rec.OutboxRecord) -> None:
        wl, members = await self._load_reclaim_state(command)
        status, message, uri = await self._reclaim_remote_status(wl, members)
        if status in _sup._PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
            await self._settle_reclaim(command, status, message, checkpoint_uri=uri)
            return

        grace_s = self._reclaim_grace_seconds(command, wl)
        noticed = await self._deliver_reclaim_notice(command, wl, members, grace_s=grace_s) if grace_s > 0 else False
        if wl.state is _WS.CHECKPOINTING:
            wl = await self._record_reclaim_checkpoint(command, await self._run_reclaim_checkpoint(command, wl, members))

        status, message, uri = await self._reclaim_remote_status(wl, members)
        if status not in _sup._PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
            exited = False
            if noticed and grace_s > 0:
                status, message, uri, exited = await self._wait_for_graceful_reclaim_exit(wl, members, timeout_s=grace_s)
            if not exited and status not in _sup._PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
                await self._stop_reclaimed_workload(command, wl, members)
                status, message, uri = await self._wait_for_reclaim_terminal(wl, members)
        await self._settle_reclaim(command, status, message, checkpoint_uri=uri)

    @staticmethod
    def _reclaim_lease_ids(cmd: rec.OutboxRecord) -> tuple[str, ...]:
        raw = cmd.payload.get("lease_ids")
        if not isinstance(raw, list) or not raw or not all(isinstance(i, str) and i for i in raw):
            raise _sup.StaleOutboxCommand("reclaim command has an invalid lease set")
        return tuple(str(i) for i in raw)

    async def _owned_reclaim_records(
        self, tx: RepositorySession, cmd: rec.OutboxRecord
    ) -> tuple[rec.WorkloadRecord, tuple[rec.LeaseRecord, ...]] | None:
        lids = self._reclaim_lease_ids(cmd)
        wl = await tx.get_workload(cmd.aggregate_id)
        leases = [await tx.get_lease(lid) for lid in lids]
        if wl is None or any(ls is None for ls in leases):
            return None
        concrete = tuple(ls for ls in leases if ls is not None)
        if (
            wl.generation != cmd.generation
            or wl.state not in _sup._PREEMPT_WL_STATES
            or wl.preemption_id is not None
            or self._workload_lease_ids(wl) != lids
            or any(
                ls.workload_id != wl.id
                or ls.generation != cmd.generation
                or ls.revocation_reason != "preemption"
                or ls.state not in _sup._PREEMPT_LEASE_STATES
                for ls in concrete
            )
        ):
            return None
        return wl, concrete

    async def _load_reclaim_state(self, cmd: rec.OutboxRecord) -> tuple[rec.WorkloadRecord, _Members]:
        async with self._read_session() as tx:
            if (owned := await self._owned_reclaim_records(tx, cmd)) is None:
                raise _sup.StaleOutboxCommand("reclaim command no longer owns the workload generation and its leases")
            wl, leases = owned
            cells = [await tx.get_cell(ls.cell_id) for ls in leases]
        concrete = tuple(c for c in cells if c is not None)
        if len(concrete) != len(leases):
            raise RuntimeError(f"reclaim of {wl.id!r} references a missing execution cell")
        if wl.remote_id is None:
            raise RuntimeError(f"reclaim of {wl.id!r} has no remote execution to stop")
        return wl, tuple(zip(leases, concrete, strict=True))

    def _reclaim_grace_seconds(self, cmd: rec.OutboxRecord, wl: rec.WorkloadRecord) -> int:
        raw = cmd.payload.get("reclaim_grace_seconds")
        if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
            return raw
        legacy = cmd.payload.get("grace_period_seconds")
        if isinstance(legacy, int) and not isinstance(legacy, bool) and legacy > 0:
            return legacy
        if wl.spec.checkpoint_grace_seconds > 0:
            return wl.spec.checkpoint_grace_seconds
        return self.settings.default_reclaim_grace_s if self.settings.default_reclaim_grace_s >= 0 else 600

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
            return (await self._run_blocking(notifier, coord_ls.cell_id, wl.id, remote_id, req)) is not None
        ls, cell = members[0]
        if not callable(notifier := getattr(self._agent_factory(cell), "reclaim_notice", None)):
            return False
        sreq = _am.ReclaimNoticeRequest(
            mutation=self._lease_mutation(
                cmd, lease_id=ls.id, generation=ls.generation, fencing_token=ls.fencing_token, suffix="notice"
            ),
            **common,
        )
        return (await self._run_blocking(notifier, cell.id, remote_id, sreq)) is not None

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
                obs = await self._run_blocking(
                    ckpt_gang, coord_ls.cell_id, wl.id, remote_id, gm, hook=hook, output_uri=output_uri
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
                obs = await self._run_blocking(agent.checkpoint, s_cell.id, remote_id, req)
                hook_id = obs.remote_id
                await self._wait_for_checkpoint(agent, s_cell.id, obs.remote_id, timeout_s=timeout_s)
        except (_sup.StaleOutboxCommand, CellAgentStaleMutationError):
            raise
        except Exception as exc:
            errs = (
                await self._retire_checkpoint_hooks(
                    cmd, [_sup._LaunchedCheckpointHook(s_cell, hook_id, s_ls.id, s_ls.generation, s_ls.fencing_token)]
                )
                if not is_gang and hook_id is not None
                else []
            )
            reason = "; ".join([f"checkpoint failed: {exc}", *errs])
            if await self._abort_reclaim(cmd, reason):
                raise _sup.StaleOutboxCommand(f"reclaim aborted: {reason}") from exc
            raise _sup.StaleOutboxCommand("reclaim lost ownership during its checkpoint phase") from exc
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
            await self._run_blocking(self._agent_factory(coord_cell).stop_gang, coord_ls.cell_id, wl.id, rid, greq)
            return
        ls, cell = members[0]
        req = self._lease_mutation_req(
            cmd, lease_id=ls.id, generation=ls.generation, fencing_token=ls.fencing_token, suffix="stop"
        )
        await self._run_blocking(self._agent_factory(cell).stop, cell.id, rid, req)

    async def _record_reclaim_checkpoint(self, cmd: rec.OutboxRecord, ckpt_uri: str) -> rec.WorkloadRecord:
        async with self.repository.transaction() as tx:
            await self._require_live_outbox(tx, cmd.id, "reclaim")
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
                payload={"checkpoint_uri": recorded, "command_id": cmd.id},
            )
            return updated

    async def _abort_reclaim(self, cmd: rec.OutboxRecord, reason: str) -> bool:
        async with self.repository.transaction() as tx:
            cur = await self._require_live_outbox(tx, cmd.id, "reclaim")
            await self.service._lock_settlement(tx, cmd.aggregate_id)
            owned = await self._owned_reclaim_records(tx, cmd)
            if owned is None or owned[0].state is not _WS.CHECKPOINTING:
                return False
            wl, leases = owned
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
            await tx.put_outbox(
                cur.model_copy(update={"payload": {**cur.payload, "aborted_reason": reason[:1000]}, "updated_at": now})
            )
            return True

    async def _clear_reclaim_markers(
        self, workload_id: str, *, expected_generation: int | None = None, scheduling_reason: str | None = None
    ) -> None:
        async with self.repository.transaction() as tx:
            cur = await tx.get_workload(workload_id)
            if cur is None or (expected_generation is not None and cur.generation != expected_generation):
                return
            upd: dict[str, tp.Any] = {
                "reclaim_deadline_at": None,
                "reclaim_requested_by": None,
                "updated_at": rec.utcnow(),
            }
            if scheduling_reason is not None:
                upd["scheduling_reason"] = scheduling_reason
            await tx.put_workload(cur.model_copy(update=upd))

    async def _settle_reclaim(
        self,
        cmd: rec.OutboxRecord,
        status: ExecutionWorkloadStatus,
        message: str | None,
        *,
        checkpoint_uri: str | None = None,
    ) -> None:
        outcome = self._preemption_outcome(status)
        wl, members = await self._load_reclaim_state(cmd)
        ls = members[0][0]
        uri = checkpoint_uri or wl.checkpoint_uri
        if outcome in {_PO.SUCCEEDED, _PO.FAILED}:
            await self._clear_reclaim_markers(wl.id, expected_generation=wl.generation)
            ok = outcome is _PO.SUCCEEDED
            await self._release_terminal(
                wl,
                ls,
                _WS.SUCCEEDED if ok else _WS.FAILED,
                "workload.succeeded_during_reclaim" if ok else "workload.failed_during_reclaim",
                failure_reason=None if ok else (message or "execution backend reported failure during reclaim"),
            )
            return
        actor = str(cmd.payload.get("actor") or "an administrator")
        reason = str(cmd.payload.get("reason") or "no reason given")
        policy = str(cmd.payload.get("reclaim_policy") or wl.spec.reclaim_policy or "requeue")
        if policy == "stop":
            await self._clear_reclaim_markers(
                wl.id,
                expected_generation=cmd.generation,
                scheduling_reason=f"reclaimed by {actor}: {reason}; stopped with checkpoint preserved",
            )
            await self.service.settle_terminal_workload(
                self._principal,
                wl.id,
                _WS.CANCELLED,
                action="workload.reclaimed_stopped",
                checkpoint_uri=uri,
                expected_generation=cmd.generation,
                expected_lease_id=ls.id,
                expected_state=wl.state,
            )
            return
        is_gov = bool(cmd.payload.get("governance_reclaim")) or actor.startswith("reclaim:")
        await self._clear_reclaim_markers(wl.id, expected_generation=cmd.generation)
        resumed, _, _ = await self.service.settle_preempted_workload(
            self._principal,
            wl.id,
            checkpoint_uri=uri,
            scheduling_reason=f"reclaimed by {actor}: {reason}; waiting to resume",
            action="workload.reclaimed",
            expected_generation=cmd.generation,
            expected_lease_id=ls.id,
            expected_state=wl.state,
            require_preemption_owner=True,
            provider_preempted=not is_gov,
        )
        if resumed.reclaim_deadline_at is not None or resumed.reclaim_requested_by is not None:
            await self._clear_reclaim_markers(resumed.id, expected_generation=resumed.generation)

    async def _recover_stale_reclaim_command(self, cmd: rec.OutboxRecord, *, diagnostic: str) -> None:
        async with self._read_session() as tx:
            owned = await self._owned_reclaim_records(tx, cmd)
        if owned is None:
            await self._discard_outbox(cmd, provider_diagnostic=diagnostic)
        else:
            await self._recover_stale_workload_command(cmd, expected_state=owned[0].state, diagnostic=diagnostic)
