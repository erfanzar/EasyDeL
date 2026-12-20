# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""An owner's decision is one transaction, not one fresh decision per retry or borrower."""

import asyncio
import json
import logging
from datetime import timedelta

import pytest
from click.testing import CliRunner
from starlette.testclient import TestClient
from test_mcp_server import DEV_ALICE, ORIGIN, _call
from test_mcp_server import _isolated_home as _isolated_home
from test_observable_workload_cli_addressing_admission import _session
from test_reclaim import ADMIN, OPERATOR, FailedCheckpointAgent, FakeAgent, _reclaim_commands, _running, _workload

from eyvan import records as rec
from eyvan.capacity.drivers.base import ExecutionWorkloadStatus
from eyvan.config import EyvanSettings
from eyvan.sdk.commands.team import users
from eyvan.server.api.app import create_app
from eyvan.server.controller._support import StaleOutboxCommand
from eyvan.server.service.errors import ConflictError
from eyvan.worker.agent.client import CellAgentStaleMutationError

OWNER = rec.Principal(subject="owner")
OTHER = rec.Principal(subject="other")
HEADERS = {**DEV_ALICE, "X-Eyvan-User": OWNER.subject}
REQUEST = {"tpu_units": 8, "reason": "scheduled evaluation", "idempotency_key": "handoff"}


async def _borrowed(*, checkpointable=True, agent=None):
    repo, svc, controller, wl = await _running(agent or FakeAgent(), checkpointable=checkpointable)
    svc.governance_enabled = True
    async with repo.transaction() as tx:
        for p in (OWNER, OTHER):
            await tx.put_user(
                rec.UserRecord(
                    subject=p.subject, email=f"{p.subject}@example.org", created_by="root", guaranteed_tpu_units=8
                )
            )
    return repo, svc, controller, wl


@pytest.mark.asyncio
async def test_lost_response_replays_entire_decision_without_replanning():
    agent = FakeAgent()
    repo, svc, ctl, wl = await _borrowed(agent=agent)
    plan, issued = await svc.reclaim_borrowed(OWNER, **REQUEST)
    assert issued == [wl.id]
    assert await ctl.dispatch_outbox_once() == 1
    assert (await _workload(repo, wl.id)).state is rec.WorkloadState.PENDING
    retry, again = await svc.reclaim_borrowed(OWNER, **REQUEST)
    assert retry.replayed and not plan.replayed and retry.receipt_id == plan.receipt_id
    assert again == issued and retry.freed_tpu_units == plan.freed_tpu_units == 8
    with pytest.raises(ConflictError, match="different request"):
        await svc.reclaim_borrowed(OWNER, **{**REQUEST, "reason": "changed"})
    assert len(await _reclaim_commands(repo)) == len(agent.stops) == 1


@pytest.mark.asyncio
async def test_changed_borrower_or_competing_owner_cannot_retarget_a_decision():
    repo, svc, _, wl = await _borrowed()
    first = await svc.plan_reclaim_for(OWNER, tpu_units=8)
    async with repo.transaction() as tx:
        await tx.put_workload(wl.model_copy(update={"created_by": "new-borrower"}))
    with pytest.raises(ConflictError, match="preview"):
        await svc.reclaim_borrowed(OWNER, **REQUEST, preview_id=first.preview_id)
    assert not await _reclaim_commands(repo)
    previews = [await svc.plan_reclaim_for(p, tpu_units=8) for p in (OWNER, OTHER)]
    assert previews[0].preview_id != previews[1].preview_id
    results = await asyncio.gather(
        *(
            svc.reclaim_borrowed(p, **REQUEST, preview_id=view.preview_id)
            for p, view in zip((OWNER, OTHER), previews, strict=True)
        ),
        return_exceptions=True,
    )
    assert sum(isinstance(result, ConflictError) for result in results) == 1
    assert len(await _reclaim_commands(repo)) == 1


@pytest.mark.asyncio
async def test_owner_cannot_silently_stop_uncheckpointable_work():
    repo, svc, _, wl = await _borrowed(checkpointable=False)
    with pytest.raises(ConflictError, match="checkpoint"):
        await svc.reclaim_borrowed(OWNER, **REQUEST)
    assert (await _workload(repo, wl.id)).state is rec.WorkloadState.RUNNING
    assert not await _reclaim_commands(repo)


@pytest.mark.asyncio
async def test_multiple_victims_roll_back_together_on_lease_failure():
    repo, svc, _, wl = await _borrowed()
    async with repo.transaction() as tx:
        owner = await tx.get_user(OWNER.subject)
        await tx.put_user(owner.model_copy(update={"guaranteed_tpu_units": 16}))
        # Older job is selected second and cannot be revoked. No part of the decision may escape.
        await tx.put_workload(wl.model_copy(update={"id": "a-missing-lease", "lease_id": None, "lease_ids": ()}))
    assert (await svc.plan_reclaim_for(OWNER, tpu_units=16)).victims == (wl.id, "a-missing-lease")
    with pytest.raises(ConflictError, match="unavailable"):
        await svc.reclaim_borrowed(OWNER, **{**REQUEST, "tpu_units": 16})
    assert (await _workload(repo, wl.id)).state is rec.WorkloadState.RUNNING
    assert not await _reclaim_commands(repo)


@pytest.mark.asyncio
async def test_inflight_promises_do_not_count_as_available_borrowing():
    repo, svc, _, wl = await _borrowed()
    async with repo.transaction() as tx:
        borrower = rec.UserRecord(
            subject=wl.created_by, email="borrower@example.org", created_by="root", guaranteed_tpu_units=8
        )
        await tx.put_user(borrower)
        await tx.put_workload(wl.model_copy(update={"id": "a-protected-job"}))
    assert (await svc.reclaim_borrowed(OWNER, **REQUEST))[1] == [wl.id]
    assert not (await svc.plan_reclaim_for(OTHER, tpu_units=8)).allowed
    assert (await svc.plan_reclaim_for(OWNER, tpu_units=8)).requester_usage == 8


@pytest.mark.asyncio
async def test_checkpoint_failure_preserves_work_and_retry_does_not_restart_the_decision():
    agent = FailedCheckpointAgent()
    repo, svc, ctl, wl = await _borrowed(agent=agent)
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    await ctl.dispatch_outbox_once()
    assert (await _workload(repo, wl.id)).state is rec.WorkloadState.RUNNING
    assert (await svc.reclaim_borrowed(OWNER, **REQUEST))[0].replayed
    assert len(await _reclaim_commands(repo)) == 1 and not agent.stops


@pytest.mark.asyncio
async def test_aborted_reclaim_does_not_log_checkpoint_exception(monkeypatch, caplog):
    agent = FakeAgent()
    repo, svc, ctl, wl = await _borrowed(agent=agent)

    async def fail(*args, **kwargs):
        raise TimeoutError("private-checkpoint-output")

    def fail_retirement(*args, **kwargs):
        raise RuntimeError("private-retirement-output")

    monkeypatch.setattr(ctl, "_wait_for_checkpoint", fail)
    monkeypatch.setattr(agent, "retire", fail_retirement)
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    with caplog.at_level(logging.INFO):
        assert await ctl.dispatch_outbox_once() == 1
    assert (await _workload(repo, wl.id)).state is rec.WorkloadState.RUNNING
    assert "reclaim aborted" in caplog.text
    assert "orphaned checkpoint hook" in caplog.text
    assert "private-checkpoint-output" not in caplog.text
    assert "private-retirement-output" not in caplog.text
    (command,) = await _reclaim_commands(repo)
    assert "private-retirement-output" not in command.payload["aborted_reason"]


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [False, True])
async def test_failed_or_timed_out_hook_never_sends_a_destructive_notice(monkeypatch, timeout):
    class StopOnNotice(FailedCheckpointAgent):
        def reclaim_notice(self, cell_id, remote_id, request):
            return self.stop(cell_id, remote_id, request)

    async def expired(*args, **kwargs):
        raise TimeoutError("checkpoint hook exceeded its grace")

    agent = StopOnNotice()
    repo, svc, ctl, wl = await _borrowed(agent=agent)
    if timeout:
        monkeypatch.setattr(ctl, "_wait_for_checkpoint", expired)
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    assert await ctl.dispatch_outbox_once() == 1
    assert not agent.stops
    assert (await _workload(repo, wl.id)).state is rec.WorkloadState.RUNNING
    assert len(agent.checkpoints) == len(agent.retires) == 1


@pytest.mark.asyncio
async def test_aborted_claim_is_retired_before_another_decision_can_reuse_the_generation():
    repo, svc, ctl, wl = await _borrowed()
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    (first,) = await _reclaim_commands(repo)
    claim = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=first.id, lease_seconds=60)
    # Simulate controller loss before the normal outbox finalizer runs.
    assert await ctl._abort_reclaim(claim, "failed checkpoint")
    await svc.reclaim_borrowed(OTHER, **REQUEST)
    async with repo.transaction() as tx:
        retired = await tx.get_outbox(first.id)
    assert retired.state is rec.OutboxState.SUCCEEDED and retired.claimed_by is None and retired.claimed_until is None
    with pytest.raises(StaleOutboxCommand):
        await ctl._load_reclaim_state(claim)
    assert (await _workload(repo, wl.id)).reclaim_requested_by == OTHER.subject


@pytest.mark.asyncio
@pytest.mark.parametrize("during_archive", [False, True], ids=["status", "archive"])
async def test_replaced_reclaim_cannot_checkpoint_or_settle_after_remote_io(monkeypatch, during_archive):
    agent = FakeAgent()
    repo, svc, ctl, wl = await _borrowed(agent=agent)
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    (first,) = await _reclaim_commands(repo)
    claim = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=first.id, lease_seconds=60)

    async def handover(*args, **kwargs):
        assert await ctl._abort_reclaim(claim, "failed checkpoint")
        assert (await svc.reclaim_borrowed(OTHER, **REQUEST))[1] == [wl.id]
        return ExecutionWorkloadStatus.RUNNING, None, None

    if during_archive:
        agent.remote_status = ExecutionWorkloadStatus.SUCCEEDED
        monkeypatch.setattr(ctl, "_best_effort_archive_logs", handover)
    else:
        monkeypatch.setattr(ctl, "_reclaim_remote_status", handover)
    with pytest.raises(StaleOutboxCommand):
        await ctl._dispatch_reclaim(claim)
    assert not agent.checkpoints and not agent.stops
    async with repo.transaction() as tx:
        current = await tx.get_workload(wl.id)
        assert current.state is rec.WorkloadState.CHECKPOINTING and current.reclaim_requested_by == OTHER.subject
        assert current.reclaim_deadline_at is not None
        assert (await tx.get_lease(wl.lease_id)).state is rec.LeaseState.REVOKING


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["stop", "requeue"])
async def test_reclaimed_stop_requires_original_attempt_and_preserves_markers_on_handover(monkeypatch, policy):
    repo, svc, ctl, wl = await _borrowed()
    async with repo.transaction() as tx:
        await tx.put_workload(wl.model_copy(update={"spec": wl.spec.model_copy(update={"reclaim_policy": policy})}))
    await svc.reclaim_workload(ADMIN, wl.id, idempotency_key="reclaim", reason="maintenance")
    (first,) = await _reclaim_commands(repo)
    claim = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=first.id, lease_seconds=60)
    before = await ctl._record_reclaim_checkpoint(claim, "gs://checkpoints/saved")
    method = "settle_terminal_workload" if policy == "stop" else "settle_preempted_workload"
    settle = getattr(svc, method)

    async def handover(*args, **kwargs):
        async with repo.transaction() as tx:
            await tx.put_outbox(claim.model_copy(update={"claimed_until": rec.utcnow()}))
        live = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=first.id, lease_seconds=60)
        assert live.attempts > claim.attempts
        return await settle(*args, **kwargs)

    monkeypatch.setattr(svc, method, handover)
    with pytest.raises(StaleOutboxCommand):
        await ctl._settle_reclaim(claim, ExecutionWorkloadStatus.STOPPED, None)
    assert await _workload(repo, wl.id) == before
    async with repo.transaction() as tx:
        assert (await tx.get_lease(wl.lease_id)).state is rec.LeaseState.REVOKING
        current = await tx.get_outbox(first.id)
    monkeypatch.setattr(svc, method, settle)
    await ctl._settle_reclaim(current, ExecutionWorkloadStatus.STOPPED, None)
    settled = await _workload(repo, wl.id)
    assert settled.state is (rec.WorkloadState.CANCELLED if policy == "stop" else rec.WorkloadState.PENDING)
    assert settled.reclaim_deadline_at is None and settled.reclaim_requested_by is None
    assert "maintenance" in settled.scheduling_reason


@pytest.mark.asyncio
async def test_cancellation_during_archive_supersedes_reclaim_even_in_same_state(monkeypatch):
    repo, svc, ctl, wl = await _borrowed()
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    (first,) = await _reclaim_commands(repo)
    claim = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=first.id, lease_seconds=60)
    await ctl._record_reclaim_checkpoint(claim, "gs://checkpoints/saved")

    async def cancel(*args, **kwargs):
        await svc.cancel_workload(OPERATOR, wl.id, idempotency_key="cancel")

    monkeypatch.setattr(ctl, "_best_effort_archive_logs", cancel)
    with pytest.raises(StaleOutboxCommand):
        await ctl._settle_reclaim(claim, ExecutionWorkloadStatus.FAILED, "late failure")
    async with repo.transaction() as tx:
        assert (await tx.get_workload(wl.id)).state is rec.WorkloadState.CANCELLING
        lease = await tx.get_lease(wl.lease_id)
        assert lease.state is rec.LeaseState.REVOKING and lease.revocation_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize("during_archive", [False, True])
async def test_late_agent_fence_cannot_fail_a_replacement_reclaim(monkeypatch, during_archive):
    repo, svc, ctl, wl = await _borrowed()
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    (first,) = await _reclaim_commands(repo)
    claim = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=first.id, lease_seconds=60)
    async with repo.transaction() as tx:
        cell = await tx.get_cell("cell-0")

    async def replace_decision(*args, **kwargs):
        assert await ctl._abort_reclaim(claim, "failed checkpoint")
        assert (await svc.reclaim_borrowed(OTHER, **REQUEST))[1] == [wl.id]

    if during_archive:
        # A valid claim at the start of recovery can be retired while logs are being fetched.
        monkeypatch.setattr(ctl, "_best_effort_archive_logs", replace_decision)
    else:
        await replace_decision()
    await ctl._handle_stale_mutation(claim, CellAgentStaleMutationError("late fence rejection"))
    async with repo.transaction() as tx:
        current = await tx.get_workload(wl.id)
        assert current.state is rec.WorkloadState.CHECKPOINTING and current.reclaim_requested_by == OTHER.subject
        assert (await tx.get_lease(wl.lease_id)).state is rec.LeaseState.REVOKING
        assert await tx.get_cell(cell.id) == cell
        assert (await tx.get_outbox(first.id)).state is rec.OutboxState.SUCCEEDED
    assert await ctl.dispatch_outbox_once() == 1
    assert (await _workload(repo, wl.id)).state is rec.WorkloadState.PENDING


@pytest.mark.asyncio
async def test_only_the_current_reclaim_attempt_can_recover_an_agent_fence():
    repo, svc, ctl, wl = await _borrowed()
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    (cmd,) = await _reclaim_commands(repo)
    stale = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=cmd.id, lease_seconds=0)
    live = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=cmd.id, lease_seconds=60)
    assert live.attempts > stale.attempts
    await ctl._handle_stale_mutation(stale, CellAgentStaleMutationError("old attempt"))
    async with repo.transaction() as tx:
        assert await tx.get_outbox(cmd.id) == live
        assert (await tx.get_workload(wl.id)).state is rec.WorkloadState.CHECKPOINTING
        cell = await tx.get_cell("cell-0")
        assert cell.state is rec.CellState.READY

    await ctl._handle_stale_mutation(live, CellAgentStaleMutationError("current attempt"))
    async with repo.transaction() as tx:
        failed = await tx.get_workload(wl.id)
        assert failed.state is rec.WorkloadState.FAILED and "current attempt" in failed.failure_reason
        assert failed.reclaim_deadline_at is None and failed.reclaim_requested_by is None
        assert (await tx.get_lease(wl.lease_id)).state is rec.LeaseState.RELEASED
        assert (await tx.get_cell(cell.id)).generation > cell.generation
        assert (await tx.get_outbox(cmd.id)).state is rec.OutboxState.DISCARDED


@pytest.mark.asyncio
@pytest.mark.parametrize("after_status", [False, True])
async def test_reclaim_claim_expires_during_cell_lookup_before_remote_action(monkeypatch, after_status):
    agent = FakeAgent()
    repo, svc, ctl, _ = await _borrowed(agent=agent)
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    (cmd,) = await _reclaim_commands(repo)
    claim = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=cmd.id, lease_seconds=60)
    get_cell = repo.session_type.get_cell
    observed = False

    async def delayed_cell(tx, cell_id):
        cell = await get_cell(tx, cell_id)
        # Advance past the unrenewed claim while the last member is being loaded.
        if observed == after_status:
            monkeypatch.setattr(rec, "utcnow", lambda: claim.claimed_until)
        return cell

    async def status(*args, **kwargs):
        nonlocal observed
        observed = True
        return ExecutionWorkloadStatus.RUNNING, None, None

    monkeypatch.setattr(repo.session_type, "get_cell", delayed_cell)
    monkeypatch.setattr(ctl, "_reclaim_remote_status", status)
    with pytest.raises(StaleOutboxCommand):
        await ctl._dispatch_reclaim(claim)
    assert observed == after_status and not agent.checkpoints and not agent.stops


@pytest.mark.asyncio
@pytest.mark.parametrize("lookup", ["get_outbox", "get_cell"])
async def test_reclaim_heartbeat_during_lookup_does_not_finish_without_dispatch(monkeypatch, lookup):
    agent = FakeAgent()
    repo, svc, ctl, wl = await _borrowed(agent=agent)
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    (cmd,) = await _reclaim_commands(repo)
    original = getattr(repo.session_type, lookup)
    dispatch = ctl._dispatch_reclaim

    async def renew_during_lookup(tx, key):
        monkeypatch.setattr(repo.session_type, lookup, original)
        old_row = await original(tx, key)
        claim = await tx.get_outbox(cmd.id)
        until = claim.claimed_until + timedelta(seconds=60)
        async with repo.transaction() as writer:
            await writer.put_outbox(claim.model_copy(update={"claimed_until": until}))
        monkeypatch.setattr(rec, "utcnow", lambda: claim.claimed_until)
        monkeypatch.setattr("eyvan.server.controller.settlement.utcnow", rec.utcnow)
        return old_row

    async def dispatch_with_heartbeat(claim):
        # Intercept the snapshot read, not the transaction that first acquires the claim.
        monkeypatch.setattr(repo.session_type, lookup, renew_during_lookup)
        await dispatch(claim)

    monkeypatch.setattr(ctl, "_dispatch_reclaim", dispatch_with_heartbeat)
    assert await ctl.dispatch_outbox_once() == 1
    assert (await _reclaim_commands(repo))[0].state is rec.OutboxState.SUCCEEDED
    assert len(agent.checkpoints) == len(agent.stops) == 1
    assert (await _workload(repo, wl.id)).state is rec.WorkloadState.PENDING


@pytest.mark.asyncio
@pytest.mark.parametrize("delay", ["member", "executor"])
async def test_repeated_renewals_yield_to_durable_reclaim_retry(monkeypatch, delay):
    agent = FakeAgent()
    repo, svc, ctl, wl = await _borrowed(agent=agent)
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    (cmd,) = await _reclaim_commands(repo)
    get_cell = repo.session_type.get_cell
    run_blocking = ctl._run_blocking
    renewals = 0

    async def renew():
        nonlocal renewals
        # Stop injecting delays after six cycles so even an unbounded loop fails promptly.
        if renewals == 6:
            return
        renewals += 1
        async with repo.transaction() as writer:
            claim = await writer.get_outbox(cmd.id)
            until = claim.claimed_until + timedelta(seconds=60)
            await writer.put_outbox(claim.model_copy(update={"claimed_until": until}))
        monkeypatch.setattr(rec, "utcnow", lambda: claim.claimed_until)
        monkeypatch.setattr("eyvan.server.controller.settlement.utcnow", rec.utcnow)

    async def delayed_cell(tx, key):
        row = await get_cell(tx, key)
        await renew()
        return row

    async def delayed_mutation(fn, *args, **kwargs):
        await renew()
        return await run_blocking(fn, *args, **kwargs)

    async def running(*args):
        monkeypatch.setattr(ctl, "_reclaim_remote_status", status)
        monkeypatch.setattr(ctl, "_run_blocking", delayed_mutation)
        return ExecutionWorkloadStatus.RUNNING, None, None

    status = ctl._reclaim_remote_status
    if delay == "member":
        monkeypatch.setattr(repo.session_type, "get_cell", delayed_cell)
    else:
        monkeypatch.setattr(ctl, "_reclaim_remote_status", running)
    assert await ctl.dispatch_outbox_once() == 1
    (retry,) = await _reclaim_commands(repo)
    assert retry.state is rec.OutboxState.FAILED and retry.claimed_by is None
    assert 1 < renewals < 6 and not agent.checkpoints and not agent.stops
    assert (await _workload(repo, wl.id)).state is rec.WorkloadState.CHECKPOINTING

    monkeypatch.setattr(repo.session_type, "get_cell", get_cell)
    monkeypatch.setattr(ctl, "_reclaim_remote_status", status)
    monkeypatch.setattr(ctl, "_run_blocking", run_blocking)
    monkeypatch.setattr(rec, "utcnow", lambda: retry.available_at)
    monkeypatch.setattr("eyvan.server.controller.settlement.utcnow", rec.utcnow)
    assert await ctl.dispatch_outbox_once() == 1
    assert (await _reclaim_commands(repo))[0].state is rec.OutboxState.SUCCEEDED
    assert len(agent.checkpoints) == len(agent.stops) == 1
    assert (await _workload(repo, wl.id)).state is rec.WorkloadState.PENDING


@pytest.mark.asyncio
async def test_late_heartbeat_cannot_extend_a_new_attempt_on_the_same_worker():
    repo, svc, ctl, _ = await _borrowed()
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    (cmd,) = await _reclaim_commands(repo)
    first = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=cmd.id, lease_seconds=0)
    second = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=cmd.id, lease_seconds=60)
    assert second.attempts > first.attempts
    with pytest.raises(StaleOutboxCommand):
        await ctl._renew_outbox_claim(first)
    await ctl._discard_outbox(first)
    assert (await _reclaim_commands(repo))[0] == second


@pytest.mark.asyncio
@pytest.mark.parametrize("finalizer", ["_finish_outbox", "_discard_outbox"])
async def test_claim_expiring_during_final_read_cannot_be_settled(monkeypatch, finalizer):
    repo, svc, ctl, _ = await _borrowed()
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    (cmd,) = await _reclaim_commands(repo)
    claim = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=cmd.id, lease_seconds=60)
    get_outbox = repo.session_type.get_outbox

    async def delayed(tx, key):
        row = await get_outbox(tx, key)
        monkeypatch.setattr(rec, "utcnow", lambda: claim.claimed_until)
        return row

    monkeypatch.setattr(repo.session_type, "get_outbox", delayed)
    await getattr(ctl, finalizer)(claim)
    assert (await _reclaim_commands(repo))[0] == claim


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["expired", "reassigned", "queued", "renewed"])
async def test_reclaim_timeout_can_only_retire_the_current_attempts_hook(monkeypatch, outcome):
    agent = FakeAgent()
    repo, svc, ctl, wl = await _borrowed(agent=agent)
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    (cmd,) = await _reclaim_commands(repo)
    claim = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=cmd.id, lease_seconds=60)

    async def timeout(*args, **kwargs):
        if outcome == "queued":
            run_blocking = ctl._run_blocking

            async def delay_retirement(fn, *args, **kwargs):
                monkeypatch.setattr(rec, "utcnow", lambda: claim.claimed_until)
                return await run_blocking(fn, *args, **kwargs)

            monkeypatch.setattr(ctl, "_run_blocking", delay_retirement)
        elif outcome == "reassigned":
            async with repo.transaction() as tx:
                await tx.put_outbox(claim.model_copy(update={"claimed_until": rec.utcnow()}))
            next_claim = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=cmd.id, lease_seconds=120)
            assert next_claim.attempts > claim.attempts
        else:
            if outcome == "renewed":
                async with repo.transaction() as tx:
                    until = claim.claimed_until + timedelta(seconds=60)
                    await tx.put_outbox(claim.model_copy(update={"claimed_until": until}))
            monkeypatch.setattr(rec, "utcnow", lambda: claim.claimed_until)
        raise TimeoutError("checkpoint still running")

    monkeypatch.setattr(ctl, "_wait_for_checkpoint", timeout)
    with pytest.raises(StaleOutboxCommand):
        await ctl._dispatch_reclaim(claim)
    assert len(agent.checkpoints) == 1 and not agent.stops
    if outcome == "renewed":
        assert len(agent.retires) == 1
        assert (await _workload(repo, wl.id)).state is rec.WorkloadState.RUNNING
    else:
        assert not agent.retires
        assert (await _workload(repo, wl.id)).state is rec.WorkloadState.CHECKPOINTING


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["expired", "renewed", "reassigned"])
async def test_reclaim_claim_expires_in_checkpoint_executor_queue(monkeypatch, outcome):
    agent = FakeAgent()
    repo, svc, ctl, wl = await _borrowed(agent=agent)
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    (cmd,) = await _reclaim_commands(repo)
    claim = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=cmd.id, lease_seconds=60)
    run_blocking = ctl._run_blocking

    async def delay_checkpoint(fn, *args, **kwargs):
        # The checkpoint is queued after the post-status reload. A heartbeat may have
        # extended this same attempt while it waited for an executor thread.
        monkeypatch.setattr(ctl, "_run_blocking", run_blocking)
        if outcome == "renewed":
            async with repo.transaction() as tx:
                until = claim.claimed_until + timedelta(seconds=60)
                await tx.put_outbox(claim.model_copy(update={"claimed_until": until}))
        elif outcome == "reassigned":
            async with repo.transaction() as tx:
                await tx.put_outbox(claim.model_copy(update={"claimed_until": rec.utcnow()}))
            live = await repo.claim_outbox_id(worker_id=ctl.worker_id, command_id=cmd.id, lease_seconds=120)
            assert live.attempts > claim.attempts
        monkeypatch.setattr(rec, "utcnow", lambda: claim.claimed_until)
        return await run_blocking(fn, *args, **kwargs)

    async def initial_status(fn, *args, **kwargs):
        monkeypatch.setattr(ctl, "_run_blocking", delay_checkpoint)
        return await run_blocking(fn, *args, **kwargs)

    monkeypatch.setattr(ctl, "_run_blocking", initial_status)
    if outcome == "renewed":
        await ctl._dispatch_reclaim(claim)
        assert len(agent.checkpoints) == len(agent.stops) == 1
        assert (await _workload(repo, wl.id)).state is rec.WorkloadState.PENDING
    else:
        with pytest.raises(StaleOutboxCommand):
            await ctl._dispatch_reclaim(claim)
        assert not agent.checkpoints and not agent.stops
        assert (await _workload(repo, wl.id)).state is rec.WorkloadState.CHECKPOINTING


@pytest.mark.asyncio
async def test_cancellation_during_grace_fences_late_reclaim_stop(monkeypatch):
    agent = FakeAgent()
    repo, svc, ctl, wl = await _borrowed(agent=agent)
    await svc.reclaim_borrowed(OWNER, **REQUEST)

    async def notified(*args, **kwargs):
        return True

    async def cancel_during_wait(*args, **kwargs):
        await svc.cancel_workload(OPERATOR, wl.id, idempotency_key="cancel")
        return agent.remote_status, None, None, False

    monkeypatch.setattr(ctl, "_deliver_reclaim_notice", notified)
    monkeypatch.setattr(ctl, "_wait_for_graceful_reclaim_exit", cancel_during_wait)
    assert await ctl.dispatch_outbox_once() == 1
    assert not agent.stops
    await ctl.dispatch_outbox_once()
    assert len(agent.stops) == 1
    assert (await _workload(repo, wl.id)).state is rec.WorkloadState.CANCELLED


def test_mcp_requires_explicit_review_and_rest_replays_without_disclosing_borrower():
    repo, _, _, wl = asyncio.run(_borrowed())
    settings = EyvanSettings(team_mode=True, dev_auth_enabled=True, artifact_token_key="k" * 32)
    http = TestClient(create_app(settings=settings, repository=repo), base_url=ORIGIN)
    failed, preview = _call(http, "preview_reclaim", {"tpu_units": 8}, headers=HEADERS)
    assert not failed and preview["checkpoint_ready"] and "request_reclaim" in preview["choices"]
    assert wl.id not in str(preview) and wl.created_by not in str(preview)
    args = {**REQUEST, "confirm": True, "preview_id": preview["preview_id"]}
    for change in ({"confirm": False}, {"confirm": 1}, {"tpu_units": True}, {"preview_id": "stale"}, {"force": True}):
        assert _call(http, "request_reclaim", {**args, **change}, headers=HEADERS)[0]
    for path in ("/api/v1/team/reclaim", f"/api/v1/team/workloads/{wl.id}/reclaim"):
        denied, doc = _call(http, "eyvan_api_call", {"method": "POST", "path": path, "body": {}}, headers=HEADERS)
        assert denied and doc["status"] == 403
    assert not asyncio.run(_reclaim_commands(repo))
    failed, receipt = _call(http, "request_reclaim", args, headers=HEADERS)
    assert not failed and receipt["issued"] and not receipt["replayed"], receipt
    assert receipt["receipt_id"] and receipt["deadline_at"] and receipt["reclaimed"] == 1
    assert wl.id not in str(receipt) and wl.created_by not in str(receipt)
    response = http.post(
        "/api/v1/team/reclaim",
        headers={**HEADERS, "Idempotency-Key": REQUEST["idempotency_key"]},
        json={k: v for k, v in args.items() if k not in {"confirm", "idempotency_key"}},
    )
    assert response.status_code == 200 and response.headers["Idempotent-Replay"] == "true"
    assert response.json() == {**receipt, "replayed": True}
    assert len(asyncio.run(_reclaim_commands(repo))) == 1


def test_cli_binds_the_reviewed_plan_and_recovers_the_same_receipt(tmp_path):
    repo, _, _, wl = asyncio.run(_borrowed())
    settings = EyvanSettings(team_mode=True, dev_auth_enabled=True, artifact_token_key="k" * 32)
    http = TestClient(create_app(settings=settings, repository=repo), base_url=ORIGIN)

    class LocalPlane:
        def request(self, method, path, *, headers=None, **options):
            response = http.request(method, path, headers={**HEADERS, **(headers or {})}, **options)
            assert response.is_success, response.text
            return response.json()

    def invoke(*args):
        result = CliRunner().invoke(users, [*args, "--json"], obj=_session(LocalPlane(), tmp_path))
        assert result.exit_code == 0, (result.output, result.exception)
        return json.loads(result.output)

    plan = invoke("reclaim-plan", "8")
    assert plan["checkpoint_ready"] and wl.id not in str(plan)
    args = ("reclaim", "8", "--preview-id", plan["preview_id"], "--reason", "next run", "--idempotency-key", "stable")
    receipt = invoke(*args)
    assert receipt["idempotency_key"] == "stable" and receipt["preview_id"] == plan["preview_id"]
    assert invoke(*args) == {**receipt, "replayed": True}
    assert len(asyncio.run(_reclaim_commands(repo))) == 1
