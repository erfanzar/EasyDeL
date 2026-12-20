# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The multi-phase preemption protocol and its checkpoint hooks."""

from __future__ import annotations

import typing as tp
from datetime import timedelta

from pydantic import ValidationError

from eyvan import records as rec
from eyvan.capacity.drivers.base import ExecutionWorkloadStatus
from eyvan.server.controller import _support as _sup
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service.control_plane import storage_scope
from eyvan.server.service.errors import ConflictError, InputError
from eyvan.server.service.state import ACTIVE_LEASE_STATES
from eyvan.worker.agent.client import CellAgentClient, CellAgentStaleMutationError
from eyvan.worker.agent.models import CheckpointRequest

_WS = rec.WorkloadState
_LS = rec.LeaseState
_ES = ExecutionWorkloadStatus
_PO = _sup._PreemptionVictimOutcome
_OUTCOME_BY_STATUS: tp.Final[dict[ExecutionWorkloadStatus, _sup._PreemptionVictimOutcome]] = {
    _ES.SUCCEEDED: _PO.SUCCEEDED,
    _ES.FAILED: _PO.FAILED,
    _ES.STOPPED: _PO.PREEMPTED,
    _ES.LOST: _PO.PREEMPTED,
    _ES.NOT_FOUND: _PO.PREEMPTED,
}
_FINISHED_OUTCOMES: tp.Final[frozenset[_sup._PreemptionVictimOutcome]] = frozenset({_PO.SUCCEEDED, _PO.FAILED})


class _ControllerPreemption:
    """Multi-phase checkpoint-and-stop preemption protocol."""

    def _victim_already_released(
        self, wl: rec.WorkloadRecord | None, ls: rec.LeaseRecord | None, v: _sup._PreemptionVictim
    ) -> bool:
        return (
            wl is not None
            and ls is not None
            and ls.state is _LS.RELEASED
            and wl.generation > v.generation
            and ls.id not in self._workload_lease_ids(wl)
        )

    def _victim_owned(
        self, cmd_id: str, wl: rec.WorkloadRecord | None, ls: rec.LeaseRecord | None, v: _sup._PreemptionVictim
    ) -> bool:
        return (
            wl is not None
            and ls is not None
            and wl.generation == v.generation
            and ls.id in self._workload_lease_ids(wl)
            and wl.preemption_id == cmd_id
            and ls.generation == v.generation
            and ls.cell_id == v.cell_id
            and ls.revocation_reason == "preemption"
            and wl.state in _sup._PREEMPT_WL_STATES
            and ls.state in _sup._PREEMPT_LEASE_STATES
        )

    async def _load_and_lock_plan(
        self,
        tx: RepositorySession,
        victims: tuple[_sup._PreemptionVictim, ...],
        *,
        extra_wids: tp.Iterable[str] = (),
        lock_budget: bool = False,
    ) -> tuple[dict[str, rec.WorkloadRecord | None], dict[str, rec.LeaseRecord | None]]:
        vwids = sorted({v.workload_id for v in victims})
        for wid in vwids:
            await self.service._lock_settlement(tx, wid)
        wls = {wid: await tx.get_workload(wid) for wid in sorted({*vwids, *extra_wids})}
        leases = {lid: await tx.get_lease(lid) for lid in sorted({v.lease_id for v in victims})}
        for org_id, project_id in sorted({(w.org_id, w.project_id) for w in wls.values() if w is not None}):
            await self.service._lock_admission_scope(tx, org_id, project_id)
            if lock_budget:
                scope = storage_scope(org_id, project_id)
                await tx.get_idempotency(scope, "budget.settle", scope)
        return wls, leases

    async def _dispatch_preemption(self, command: rec.OutboxRecord) -> None:
        prepared = await self._prepare_preemption_plan(command)
        if prepared is None:
            raise _sup.StaleOutboxCommand("preemption plan is no longer admissible")
        if prepared.payload.get("execution_completed"):
            return
        if str(prepared.payload.get("phase") or "checkpointing") == "checkpointing":
            prepared = await self._run_preemption_checkpoint_phase(prepared)
        if str(prepared.payload.get("phase")) != "stopping":
            raise RuntimeError("started preemption plan has an invalid durable phase")

        stop_errors: list[str] = []
        for victim in self._preemption_victims(prepared):
            prepared = await self._renew_preemption_claim(prepared)
            if victim.lease_id in self._preemption_victim_outcomes(prepared):
                continue
            try:
                outcome = _PO.PREEMPTED
                if (state := await self._load_preemption_victim(prepared, victim)) is not None:
                    wl, lease, cell = state
                    if wl.remote_id:
                        agent = self._agent_factory(cell)
                        status = (await self._run_blocking(agent.workload, cell.id, wl.remote_id)).status
                        if status not in _sup._PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
                            req = self._lease_mutation_req(
                                prepared,
                                lease_id=lease.id,
                                generation=victim.generation,
                                fencing_token=lease.fencing_token,
                            )
                            await self._run_blocking(agent.stop, cell.id, wl.remote_id, req)
                            status = await self._wait_for_workload_terminal(
                                agent, cell.id, wl.remote_id, timeout_s=self.settings.preemption_stop_grace_s
                            )
                        outcome = self._preemption_outcome(status)
                prepared = await self._record_preemption_victim_stopped(prepared.id, victim.lease_id, outcome)
            except (_sup.StaleOutboxCommand, CellAgentStaleMutationError):
                raise
            except Exception as exc:
                stop_errors.append(f"{victim.lease_id}: {exc}")
        if stop_errors:
            raise RuntimeError("preemption stop phase incomplete: " + "; ".join(stop_errors))
        await self._finalize_preemption_plan(prepared, self._preemption_checkpoint_uris(prepared))

    async def _run_preemption_checkpoint_phase(self, prepared: rec.OutboxRecord) -> rec.OutboxRecord:
        ckpt_uris: dict[str, str | None] = {}
        outcomes: dict[str, _sup._PreemptionVictimOutcome] = {}
        hooks: list[_sup._LaunchedCheckpointHook] = []
        checkpointing: str | None = None
        saved: set[str] = set()
        try:
            for victim in self._preemption_victims(prepared):
                prepared = await self._renew_preemption_claim(prepared)
                if (state := await self._load_preemption_victim(prepared, victim)) is None:
                    continue
                wl, lease, cell = state
                uri: str | None = None
                agent = self._agent_factory(cell)
                if wl.remote_id:
                    source = await self._run_blocking(agent.workload, cell.id, wl.remote_id)
                    uri = source.checkpoint_uri or None
                    if source.status in _sup._PREEMPTION_TERMINAL_WORKLOAD_STATUSES:
                        outcomes[lease.id] = self._preemption_outcome(source.status)
                        ckpt_uris[wl.id] = uri or ckpt_uris.get(wl.id)
                        continue
                if victim.checkpoint and victim.hook and wl.remote_id:
                    req = CheckpointRequest(
                        mutation=self._lease_mutation(
                            prepared, lease_id=lease.id, generation=victim.generation, fencing_token=lease.fencing_token
                        ),
                        hook=victim.hook,
                        output_uri=victim.output_uri,
                    )
                    checkpointing = wl.id
                    ckpt = await self._run_blocking(agent.checkpoint, cell.id, wl.remote_id, req)
                    hooks.append(
                        _sup._LaunchedCheckpointHook(
                            cell, ckpt.remote_id, lease.id, victim.generation, lease.fencing_token
                        )
                    )
                    await self._wait_for_checkpoint(
                        agent,
                        cell.id,
                        ckpt.remote_id,
                        timeout_s=victim.grace_period_seconds or self.settings.checkpoint_grace_s,
                    )
                    uri = ckpt.checkpoint_uri or victim.output_uri
                    checkpointing = None
                    if uri:
                        saved.add(wl.id)
                ckpt_uris[wl.id] = uri or ckpt_uris.get(wl.id)
            return await self._advance_preemption_to_stopping(prepared, ckpt_uris, outcomes, saved=saved)
        except _sup.StaleOutboxCommand:
            raise
        except Exception as exc:
            reason = "; ".join([str(exc), *await self._retire_checkpoint_hooks(prepared, hooks)])
            if await self._abort_preemption_checkpoint_phase(prepared, reason, failed_workload_id=checkpointing):
                raise _sup.StaleOutboxCommand(f"preemption checkpoint phase aborted: {reason}") from exc
            return await self._renew_preemption_claim(prepared)

    @staticmethod
    def _preemption_outcome(status: ExecutionWorkloadStatus) -> _sup._PreemptionVictimOutcome:
        if (outcome := _OUTCOME_BY_STATUS.get(status)) is None:
            raise RuntimeError(f"preemption outcome requires a terminal workload status, got {status.value}")
        return outcome

    @staticmethod
    def _parse_payload_model(raw: tp.Any, model_cls: tp.Any, message: str) -> tp.Any:
        try:
            return model_cls.model_validate(raw).root
        except ValidationError as exc:
            raise _sup.StaleOutboxCommand(message) from exc

    @staticmethod
    def _preemption_victims(command: rec.OutboxRecord) -> tuple[_sup._PreemptionVictim, ...]:
        raw = command.payload.get("victims")
        if not isinstance(raw, list) or not raw:
            raise _sup.StaleOutboxCommand("preemption plan has no victim set")
        try:
            return tuple(_sup._PreemptionVictim.model_validate(item) for item in raw)
        except ValidationError as exc:
            raise _sup.StaleOutboxCommand("preemption plan contains an invalid victim") from exc

    @classmethod
    def _preemption_checkpoint_uris(cls, cmd: rec.OutboxRecord) -> dict[str, str | None]:
        return cls._parse_payload_model(
            cmd.payload.get("checkpoint_uris", {}),
            _sup._PreemptionCheckpointUris,
            "preemption plan contains invalid checkpoint URIs",
        )

    @classmethod
    def _preemption_victim_outcomes(cls, cmd: rec.OutboxRecord) -> dict[str, _sup._PreemptionVictimOutcome]:
        return cls._parse_payload_model(
            cmd.payload.get("victim_outcomes", {}),
            _sup._PreemptionVictimOutcomes,
            "preemption plan contains invalid victim outcomes",
        )

    @classmethod
    def _preemption_stopped_victims(cls, cmd: rec.OutboxRecord) -> list[str]:
        return cls._parse_payload_model(
            cmd.payload.get("stopped_victims", []),
            _sup._PreemptionStoppedVictims,
            "preemption plan contains an invalid stopped-victim set",
        )

    async def _prepare_preemption_plan(self, command: rec.OutboxRecord) -> rec.OutboxRecord | None:
        async with self.repository.transaction() as tx:
            cur = await self._require_live_outbox(tx, command.id, "preemption")
            if cur.payload.get("execution_started"):
                return cur
            victims = self._preemption_victims(cur)
            target_id = str(cur.payload["target_workload_id"])
            wls, leases = await self._load_and_lock_plan(tx, victims, extra_wids=(target_id,))
            target = wls.get(target_id)
            stale = (
                target is None
                or target.state is not _WS.PENDING
                or target.generation != int(cur.payload["target_generation"])
                or target.attempt != int(cur.payload["target_attempt"])
                or target.preemption_id != cur.id
                or self.service.scheduler is None
                or any(
                    not self._victim_owned(cur.id, wls.get(v.workload_id), leases.get(v.lease_id), v) for v in victims
                )
            )
            if not stale and target is not None:
                cell = await tx.get_cell(str(cur.payload["cell_id"]))
                stale = cell is None or cell.state is not rec.CellState.READY
                if not stale:
                    for ls in leases.values():
                        mc = None if ls is None else await tx.get_cell(ls.cell_id)
                        if (
                            ls is None
                            or mc is None
                            or mc.state is not rec.CellState.READY
                            or ls.cell_generation != mc.generation
                        ):
                            stale = True
                            break
                if not stale and cell is not None:
                    try:
                        await self.service._require_current_placement(tx, target, [cell])
                        await self.service._require_automatic_placement(tx, target, [cell])
                    except (ConflictError, InputError):
                        stale = True
                if not stale:
                    active = await tx.list_leases(states=ACTIVE_LEASE_STATES)
                    stale = (
                        await self._revalidate_preemption_plan(
                            tx,
                            target,
                            active,
                            cell_id=str(cur.payload["cell_id"]),
                            victim_lease_ids=tuple(v.lease_id for v in victims),
                        )
                        is None
                    )
            if stale:
                await self._rollback_preemption_plan(tx, cur, wls, leases)
                return None
            return await self._update_preemption_outbox(
                tx,
                cur,
                {
                    "execution_started": True,
                    "execution_started_at": rec.utcnow().isoformat(),
                    "phase": "checkpointing",
                    "checkpoint_uris": {},
                    "victim_outcomes": {},
                    "stopped_victims": [],
                },
            )

    async def _renew_preemption_claim(self, command: rec.OutboxRecord) -> rec.OutboxRecord:
        if command.topic != "workload.preempt":
            raise _sup.StaleOutboxCommand(f"outbox command {command.id!r} is not a preemption command")
        return await self._renew_outbox_claim(command)

    async def _update_preemption_outbox(
        self, tx: RepositorySession, cur: rec.OutboxRecord, patch: dict[str, tp.Any], *, extend_claim: bool = False
    ) -> rec.OutboxRecord:
        now = rec.utcnow()
        updates: dict[str, tp.Any] = {"payload": {**cur.payload, **patch}, "updated_at": now}
        if extend_claim:
            updates["claimed_until"] = now + timedelta(seconds=max(self.settings.outbox_claim_ttl_s, 1))
        updated = cur.model_copy(update=updates)
        await tx.put_outbox(updated)
        return updated

    async def _advance_preemption_to_stopping(
        self,
        command: rec.OutboxRecord,
        ckpt_uris: dict[str, str | None],
        outcomes: dict[str, _sup._PreemptionVictimOutcome],
        *,
        saved: set[str] | None = None,
    ) -> rec.OutboxRecord:
        async with self.repository.transaction() as tx:
            cur = await self._require_live_outbox(tx, command.id, "preemption")
            phase = str(cur.payload.get("phase") or "checkpointing")
            if phase == "stopping":
                return cur
            if phase != "checkpointing" or cur.payload.get("execution_completed"):
                raise _sup.StaleOutboxCommand("preemption checkpoint phase is no longer active")
            # A URI from a previous execution or an observation is not a new successful hook.
            for wid in sorted(saved or ()):
                wl = await tx.get_workload(wid)
                if wl is not None and wl.preemption_id == cur.id and wl.state is _WS.CHECKPOINTING:
                    await self._audit_workload(tx, wl, "workload.checkpoint_saved")
            return await self._update_preemption_outbox(
                tx,
                cur,
                {
                    "phase": "stopping",
                    "checkpoint_uris": ckpt_uris,
                    "victim_outcomes": {lid: o.value for lid, o in outcomes.items()},
                    "stopped_victims": self._preemption_stopped_victims(cur),
                    "stopping_started_at": rec.utcnow().isoformat(),
                },
                extend_claim=True,
            )

    async def _record_preemption_victim_stopped(
        self, command_id: str, lease_id: str, outcome: _sup._PreemptionVictimOutcome
    ) -> rec.OutboxRecord:
        async with self.repository.transaction() as tx:
            cur = await self._require_live_outbox(tx, command_id, "preemption")
            if str(cur.payload.get("phase")) != "stopping" or cur.payload.get("execution_completed"):
                raise _sup.StaleOutboxCommand("preemption stop phase is no longer active")
            stopped = list(dict.fromkeys([*self._preemption_stopped_victims(cur), lease_id]))
            outcomes = {**self._preemption_victim_outcomes(cur), lease_id: outcome}
            return await self._update_preemption_outbox(
                tx,
                cur,
                {"stopped_victims": stopped, "victim_outcomes": {lid: v.value for lid, v in outcomes.items()}},
                extend_claim=True,
            )

    async def _rollback_preemption_plan(
        self,
        tx: RepositorySession,
        cmd: rec.OutboxRecord,
        wls: dict[str, rec.WorkloadRecord | None],
        leases: dict[str, rec.LeaseRecord | None],
    ) -> None:
        now = rec.utcnow()
        for v in self._preemption_victims(cmd):
            wl = wls.get(v.workload_id)
            ls = leases.get(v.lease_id)
            if not self._victim_owned(cmd.id, wl, ls, v):
                continue
            assert wl is not None and ls is not None
            await tx.put_workload(
                wl.model_copy(update={"state": v.workload_state, "preemption_id": None, "updated_at": now})
            )
            await tx.put_lease(
                ls.model_copy(update={"state": v.lease_state, "revocation_reason": None, "updated_at": now})
            )
            if v.workload_state is _WS.LEASED and wl.remote_id is None and ls.id == wl.lease_id:
                await self.service._outbox(
                    tx,
                    topic="workload.dispatch",
                    aggregate_type="workload",
                    aggregate_id=wl.id,
                    idempotency_key=f"dispatch:{ls.id}:{ls.generation}:rollback:{cmd.id}",
                    generation=ls.generation,
                    payload={"workload_id": wl.id, "lease_id": ls.id, "cell_id": ls.cell_id},
                )
        target = wls.get(str(cmd.payload["target_workload_id"]))
        if target is not None and target.state is _WS.PENDING and target.preemption_id == cmd.id:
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
        self,
        cmd: rec.OutboxRecord,
        hooks: tp.Sequence[_sup._LaunchedCheckpointHook],
        *,
        reclaim: rec.WorkloadRecord | None = None,
    ) -> list[str]:
        errors: list[str] = []
        for h in hooks:
            req = self._lease_mutation_req(
                cmd, lease_id=h.lease_id, generation=h.generation, fencing_token=h.fencing_token, suffix="hook-retire"
            )
            try:
                retire = self._agent_factory(h.cell).retire
                if reclaim is None:
                    await self._run_blocking(retire, h.cell.id, h.remote_id, req)
                else:
                    await self._run_reclaim_mutation(cmd, reclaim, retire, h.cell.id, h.remote_id, req)
            except (_sup.StaleOutboxCommand, _sup.ReclaimClaimTimeout):
                raise
            except Exception:
                # Both the warning and the persisted abort reason can outlive the worker's private output.
                errors.append(f"checkpoint hook on cell {h.cell.id} was not retired")
                _sup.logger.warning("orphaned checkpoint hook on cell %s after aborted %s", h.cell.id, cmd.id)
        return errors

    async def _abort_preemption_checkpoint_phase(
        self, cmd: rec.OutboxRecord, reason: str, *, failed_workload_id: str | None = None
    ) -> bool:
        victims = self._preemption_victims(cmd)
        async with self.repository.transaction() as tx:
            cur = await self._require_live_outbox(tx, cmd.id, "preemption")
            if (
                cur.payload.get("execution_completed")
                or str(cur.payload.get("phase") or "checkpointing") != "checkpointing"
            ):
                return False
            wls, leases = await self._load_and_lock_plan(
                tx, victims, extra_wids=(str(cmd.payload["target_workload_id"]),)
            )
            await self._rollback_preemption_plan(tx, cur, wls, leases)
            if failed_workload_id is not None and (wl := wls.get(failed_workload_id)) is not None:
                if wl.preemption_id == cur.id and wl.state is _WS.CHECKPOINTING:
                    await self._audit_workload(tx, wl, "workload.checkpoint_failed")
            await self._update_preemption_outbox(
                tx,
                cur,
                {
                    "execution_completed": True,
                    "aborted_reason": reason[:1000],
                    "execution_completed_at": rec.utcnow().isoformat(),
                },
            )
            return True

    async def _load_preemption_victim(
        self, cmd: rec.OutboxRecord, v: _sup._PreemptionVictim
    ) -> tuple[rec.WorkloadRecord, rec.LeaseRecord, rec.CellRecord] | None:
        async with self._read_session() as tx:
            wl = await tx.get_workload(v.workload_id)
            ls = await tx.get_lease(v.lease_id)
            if self._victim_already_released(wl, ls, v):
                return None
            cell = await tx.get_cell(v.cell_id)
            if wl is None or ls is None or cell is None:
                raise RuntimeError("started preemption plan references a missing workload, lease, or cell")
            if not self._victim_owned(cmd.id, wl, ls, v):
                raise RuntimeError("started preemption plan lost ownership of a victim")
            return wl, ls, cell

    async def _finalize_preemption_plan(self, cmd: rec.OutboxRecord, ckpt_uris: dict[str, str | None]) -> None:
        victims = self._preemption_victims(cmd)
        by_wl: dict[str, list[_sup._PreemptionVictim]] = {}
        for v in victims:
            by_wl.setdefault(v.workload_id, []).append(v)
        outcomes = self._preemption_victim_outcomes(cmd)
        if any(o in _FINISHED_OUTCOMES for o in outcomes.values()):
            async with self._read_session() as tx:
                finished = [
                    await tx.get_workload(wid)
                    for wid, ms in by_wl.items()
                    if any(outcomes.get(m.lease_id) in _FINISHED_OUTCOMES for m in ms)
                ]
            for wl in finished:
                if wl is not None:
                    await self._best_effort_archive_logs(wl)
        async with self.repository.transaction() as tx:
            cur = await self._require_live_outbox(tx, cmd.id, "preemption")
            if cur.payload.get("execution_completed"):
                return
            outcomes = self._preemption_victim_outcomes(cur)
            if str(cur.payload.get("phase")) != "stopping" or not {v.lease_id for v in victims} <= outcomes.keys():
                raise RuntimeError("preemption plan cannot finalize before every victim is terminal")
            wls, leases = await self._load_and_lock_plan(tx, victims, lock_budget=True)

            for v in victims:
                wl = wls.get(v.workload_id)
                ls = leases.get(v.lease_id)
                if self._victim_already_released(wl, ls, v):
                    continue
                if not self._victim_owned(cmd.id, wl, ls, v):
                    raise RuntimeError("started preemption plan cannot settle a victim it no longer owns")
                assert wl is not None and ls is not None
                members = by_wl[wl.id]
                m_out = {outcomes[m.lease_id] for m in members}
                outcome = (
                    _PO.FAILED if _PO.FAILED in m_out else (_PO.SUCCEEDED if m_out == {_PO.SUCCEEDED} else _PO.PREEMPTED)
                )
                settled, _, _ = await self.service._settle_lease(tx, self._principal, wl, ls, reason=outcome.value)
                if v.lease_id != members[-1].lease_id:
                    continue
                if outcome in _FINISHED_OUTCOMES:
                    tgt = _WS.SUCCEEDED if outcome is _PO.SUCCEEDED else _WS.FAILED
                    term = await self.service._transition_workload(
                        tx, self._principal, wl, tgt, f"workload.{outcome.value}_during_preemption"
                    )
                    await tx.put_workload(term.model_copy(update={"preemption_id": None, "updated_at": rec.utcnow()}))
                    continue
                uri = ckpt_uris.get(wl.id) or wl.checkpoint_uri
                await self.service._retry_after_settlement(
                    tx,
                    self._principal,
                    wl,
                    action="workload.preempted",
                    reason="preempted; waiting to resume",
                    evidence={"checkpoint_recorded": bool(uri), "released_lease_id": settled.id},
                    extra={"attempt": wl.attempt + 1, "checkpoint_uri": uri, "preemption_id": None},
                )
            now = rec.utcnow()
            await self._update_preemption_outbox(
                tx, cur, {"execution_completed": True, "execution_completed_at": now.isoformat()}
            )
            target = await tx.get_workload(str(cmd.payload["target_workload_id"]))
            if target is not None and target.preemption_id == cmd.id:
                await tx.put_workload(target.model_copy(update={"preemption_id": None, "updated_at": now}))

    async def _wait_for_checkpoint(
        self, agent: CellAgentClient, cell_id: str, checkpoint_job_id: str, *, timeout_s: int
    ) -> None:
        async def _probe() -> ExecutionWorkloadStatus:
            st = (await self._run_blocking(agent.workload, cell_id, checkpoint_job_id)).status
            if st in {_ES.FAILED, _ES.STOPPED}:
                raise _sup.PreemptionCheckpointError(f"checkpoint hook {checkpoint_job_id!r} ended in {st.value}")
            return st

        await _sup.poll_until(
            _probe,
            is_done=lambda s: s is _ES.SUCCEEDED,
            timeout_s=max(timeout_s, 1),
            poll_s=1.0,
            timeout_msg=f"checkpoint hook {checkpoint_job_id!r} exceeded {timeout_s}s grace",
        )

    async def _wait_for_workload_terminal(
        self, agent: CellAgentClient, cell_id: str, remote_id: str, *, timeout_s: int
    ) -> ExecutionWorkloadStatus:
        st, _ = await _sup.poll_until(
            lambda: self._poll_agent_status(agent, cell_id, remote_id),
            is_done=lambda s: s in _sup._PREEMPTION_TERMINAL_WORKLOAD_STATUSES,
            timeout_s=max(timeout_s, 1),
            poll_s=1.0,
            timeout_msg=f"remote workload {remote_id!r} did not stop within {timeout_s}s grace",
        )
        return st

    async def _poll_agent_status(self, agent: CellAgentClient, cell_id: str, remote_id: str) -> ExecutionWorkloadStatus:
        return (await self._run_blocking(agent.workload, cell_id, remote_id)).status
