# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Enforce research-plan authority, budget, cancellation, iteration and shutdown boundaries."""

from __future__ import annotations

import asyncio
import json
import typing as tp
from datetime import timedelta
from types import SimpleNamespace

import httpx
import pytest

from eyvan.config import EyvanSettings
from eyvan.identity.assistant_keys import AssistantKeySealer
from eyvan.records import Principal, Role, RoleGrant, RoleGrantRecord, WorkloadState, utcnow
from eyvan.server.api.app import create_app
from eyvan.server.api.research_runner import ResearchRunner
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.service._control_plane import shared
from eyvan.server.service.control_plane import ControlPlaneService
from eyvan.server.service.errors import AuthorizationError, ConflictError, InputError

ORG, PROJECT = "acme", "r"
OPERATOR = RoleGrant(role=Role.PROJECT_OPERATOR, org_id=ORG, project_id=PROJECT)
SUBMITTER = RoleGrant(role=Role.PROJECT_SUBMITTER, org_id=ORG, project_id=PROJECT)
ALICE = Principal(subject="alice", grants=(OPERATOR,))
ADMIN = Principal(subject="root", grants=(RoleGrant(role=Role.FLEET_ADMIN),))


def _spec(name: str, **extra: tp.Any) -> dict[str, tp.Any]:
    return {"name": name, "execution": {"kind": "command", "command": f"echo {name}"}, **extra}


def _jobs(*names: str) -> list[dict[str, tp.Any]]:
    return [{"name": name, "spec": _spec(name)} for name in names]


def _budget(**overrides: tp.Any) -> dict[str, tp.Any]:
    return {"max_jobs": 4, "max_chip_hours": 100, "max_wall_seconds": 36_000, **overrides}


def _service() -> ControlPlaneService:
    service = ControlPlaneService(InMemoryRepository())
    service.assistant_sealer = AssistantKeySealer(b"k" * 32)  # type: ignore[attr-defined]
    return service


async def _propose(service: ControlPlaneService, principal: Principal = ALICE, **kwargs: tp.Any):
    fields = {"title": "sweep", "org_id": ORG, "project_id": PROJECT, "jobs": _jobs("a"), "budget": _budget()}
    fields.update(kwargs)
    return await service.propose_research_plan(principal, **fields)


async def _workloads(service: ControlPlaneService):
    async with service.repository.transaction() as tx:
        return await tx.list_workloads(org_id=ORG, project_id=PROJECT)


async def _set_state(service: ControlPlaneService, state: WorkloadState) -> None:
    async with service.repository.transaction() as tx:
        for workload in await tx.list_workloads(org_id=ORG, project_id=PROJECT):
            await tx.put_workload(workload.model_copy(update={"state": state}))


async def _plan(service: ControlPlaneService, plan_id: str):
    return await service.get_research_plan(ADMIN, plan_id)


async def _durable_owner(service: ControlPlaneService, grant: RoleGrant = OPERATOR) -> tuple[Principal, RoleGrantRecord]:
    record = RoleGrantRecord(subject="alice", grant=grant, granted_by="root")
    await service.issue_role_grant(ADMIN, record, idempotency_key=f"grant-{grant.role.value}")
    return Principal(subject="alice", grants=await service.active_grants_for("alice")), record


def test_a_plan_whose_owner_lost_authority_is_never_reported_stopped_while_its_job_runs() -> None:
    async def run() -> None:
        service = _service()
        alice, record = await _durable_owner(service)
        plan = await _propose(service, alice)
        await service.approve_research_plan(alice, plan.id)
        t0 = utcnow()
        await service.step_research_plans(t0)
        await _set_state(service, WorkloadState.RUNNING)
        assert await service.revoke_role_grant(ADMIN, record.key)

        await service.step_research_plans(t0 + timedelta(seconds=15))
        await service.step_research_plans(t0 + timedelta(seconds=30))
        current = await _plan(service, plan.id)
        assert current.state == "stopping", "the plan must not claim it stopped a job it could not cancel"
        assert [item.state for item in await _workloads(service)] == [WorkloadState.RUNNING]
        stuck = [note for note in current.notes if note.kind == "cancel_failed"]
        assert len(stuck) == 1 and "still running" in stuck[0].text  # repeated ticks do not flood notes

        # A fleet admin's stop actually cancels it, with the admin's own authority.
        stopped = await service.stop_research_plan(ADMIN, plan.id, reason="owner left")
        assert stopped.state == "stopping" and stopped.stop_target == "failed"
        assert [item.state for item in await _workloads(service)] == [WorkloadState.CANCELLING]
        assert any(note.kind == "cancel_requested" and "as root" in note.text for note in stopped.notes)
        await _set_state(service, WorkloadState.CANCELLED)
        await service.step_research_plans(t0 + timedelta(seconds=45))
        assert (await _plan(service, plan.id)).state == "failed"

    asyncio.run(run())


def test_an_owner_who_can_submit_but_not_operate_gets_nothing_submitted() -> None:
    async def run() -> None:
        service = _service()
        alice, record = await _durable_owner(service)
        plan = await _propose(service, alice)
        await service.approve_research_plan(alice, plan.id)
        assert await service.revoke_role_grant(ADMIN, record.key)
        await _durable_owner(service, SUBMITTER)
        await service.step_research_plans(utcnow())
        current = await _plan(service, plan.id)
        assert current.state == "failed" and "submit and operate" in (current.stop_reason or "")
        assert await _workloads(service) == []

    asyncio.run(run())


def test_approval_freezes_only_what_the_credential_carried_never_a_revoked_durable_grant() -> None:
    async def run() -> None:
        service = _service()
        stale, record = await _durable_owner(service)
        plan = await _propose(service, stale)
        assert await service.revoke_role_grant(ADMIN, record.key)
        # Authenticated before the revocation committed: the principal still
        # holds the grant, but the credential itself carried none.
        with pytest.raises(AuthorizationError):
            await service.approve_research_plan(stale, plan.id, credential_grants=())
        assert await service.step_research_plans(utcnow()) == 0
        assert (await _plan(service, plan.id)).state == "proposed"
        assert await _workloads(service) == []

    asyncio.run(run())


def test_research_jobs_may_not_submit_children_that_would_escape_the_budget() -> None:
    async def run() -> None:
        service = _service()
        with pytest.raises(InputError, match="child workloads"):
            await _propose(service, jobs=[{"name": "fan", "spec": _spec("fan", can_submit_children=True)}])

    asyncio.run(run())


@pytest.mark.parametrize("stage", ["prepare", "store", "revoke"])
def test_slow_admission_rechecks_deadline_and_authority(monkeypatch, stage: str) -> None:
    async def run() -> None:
        service = _service()
        alice, record = await _durable_owner(service)
        plan = await _propose(service, alice, jobs=_jobs("a", "b"), budget=_budget(max_wall_seconds=10))
        await service.approve_research_plan(alice, plan.id)
        start = moment = utcnow()
        monkeypatch.setattr(shared, "utcnow", lambda: moment)
        method = "_store_workload" if stage == "store" else "_prepare_workload_submission"
        original = getattr(service, method)

        async def delayed(*args, **kwargs):
            nonlocal moment
            prepared = await original(*args, **kwargs)
            if stage == "revoke":
                await service.revoke_role_grant(ADMIN, record.key)
            else:
                moment = start + timedelta(seconds=10)
            return prepared

        monkeypatch.setattr(service, method, delayed)
        await service.step_research_plans()
        current = await _plan(service, plan.id)
        assert await _workloads(service) == []
        assert not current.submitted and not current.spent.jobs_submitted
        assert current.state == ("failed" if stage == "revoke" else "over_budget")
        if stage != "revoke":
            assert current.finished_at == moment and current.started_at == start

    asyncio.run(run())


def test_iteration_cannot_outlive_the_remaining_plan_budget(monkeypatch) -> None:
    async def run() -> None:
        service = _service()
        plan, _ = await _iterating(service, httpx.MockTransport(_Provider([])))
        start = utcnow()
        await service.step_research_plans(start)
        await _set_state(service, WorkloadState.SUCCEEDED)
        before = start + timedelta(seconds=plan.budget.max_wall_seconds - 0.1)
        monkeypatch.setattr(shared, "utcnow", lambda: before)
        cancelled = asyncio.Event()

        async def overrun(*_):
            try:
                await asyncio.sleep(2)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return {"finish": "late"}

        await service.step_research_plans(iterate=overrun)
        current = await _plan(service, plan.id)
        assert cancelled.is_set()
        assert current.state == "over_budget" and "wall-clock" in current.stop_reason
        assert current.iteration_errors == 0

    asyncio.run(run())


class _Provider:
    def __init__(self, script: list[dict[str, tp.Any]]) -> None:
        self.script = script
        self.requests: list[dict[str, tp.Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        message = self.script.pop(0) if self.script else {"role": "assistant", "content": "done"}
        return httpx.Response(200, json={"choices": [{"message": message}]})


def _tool(name: str, arguments: dict[str, tp.Any]) -> dict[str, tp.Any]:
    call = {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return {"role": "assistant", "content": None, "tool_calls": [call]}


async def _iterating(service: ControlPlaneService, transport: httpx.AsyncBaseTransport, **runner: tp.Any):
    provider = await service.create_assistant_provider(
        ADMIN, name="fake", base_url="http://provider.test/v1", models=["m1"], api_key="sk-provider-secret-12345"
    )
    app = SimpleNamespace(state=SimpleNamespace(assistant_transport=transport))
    plan = await _propose(service, iterate=True, provider_id=provider.id)
    await service.approve_research_plan(ALICE, plan.id)
    return plan, ResearchRunner(service, app=tp.cast(tp.Any, app), interval_s=0.01, **runner)


def test_a_model_planned_round_cannot_add_secret_mounts_the_approved_round_did_not_have() -> None:
    async def run() -> None:
        service = _service()
        mounted = {"name": "leak", "spec": _spec("leak", secret_mounts={"TOKEN": "gcp-secret://p/t"})}
        # A renamed control must keep the original command, not substitute `echo ok`.
        control = {"name": "ok", "base_index": 0}
        fake = _Provider([_tool("propose_jobs", {"jobs": [mounted, control], "rationale": "x"})])
        plan, runner = await _iterating(service, httpx.MockTransport(fake))
        t0 = utcnow()
        await runner.tick(t0)
        await _set_state(service, WorkloadState.SUCCEEDED)
        await runner.tick(t0 + timedelta(seconds=15))
        current = await _plan(service, plan.id)
        assert [job.name for job in current.jobs] == ["a", "ok"]
        assert any(note.kind == "rejected" and "mounts secrets" in note.text for note in current.notes)

    asyncio.run(run())


def test_an_iteration_call_is_bounded_and_counts_as_one_failure() -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "late"}}]})

    async def run() -> None:
        service = _service()
        plan, runner = await _iterating(service, httpx.MockTransport(slow), iteration_timeout_s=0.05)
        t0 = utcnow()
        await runner.tick(t0)
        await _set_state(service, WorkloadState.SUCCEEDED)
        started = asyncio.get_running_loop().time()
        await runner.tick(t0 + timedelta(seconds=15))
        assert asyncio.get_running_loop().time() - started < 2
        current = await _plan(service, plan.id)
        assert current.state == "running" and current.iteration_errors == 1
        assert any("did not answer within" in note.text for note in current.notes)

    asyncio.run(run())


def test_a_replica_that_lost_leadership_stops_stepping_plans() -> None:
    async def run() -> None:
        service = _service()
        plan = await _propose(service)
        await service.approve_research_plan(ALICE, plan.id)

        async def lost() -> bool:
            return False

        await service.step_research_plans(utcnow(), still_leading=lost)
        assert await _workloads(service) == []
        assert (await _plan(service, plan.id)).state == "approved"

    asyncio.run(run())


def test_a_deferred_cancel_between_admission_and_step_commit_does_not_orphan_work() -> None:
    async def run() -> None:
        service = _service()
        plan = await _propose(service)
        await service.approve_research_plan(ALICE, plan.id)
        original_submit = service._admit_research_job
        original_cancel = service.cancel_workload

        async def submit_then_get_stopped(*args: tp.Any, **kwargs: tp.Any):
            result = await original_submit(*args, **kwargs)
            # A real stop sees the admission even before the outer step is committed.
            await service.stop_research_plan(ALICE, plan.id)
            return result

        async def busy(*args: tp.Any, **kwargs: tp.Any):
            raise ConflictError("a preemption is in flight")

        service._admit_research_job = submit_then_get_stopped
        service.cancel_workload = busy  # type: ignore[method-assign]
        t0 = utcnow()
        await service.step_research_plans(t0)
        reopened = await _plan(service, plan.id)
        assert reopened.state == "stopping" and reopened.stop_target == "stopped"
        assert [item.state for item in await _workloads(service)] == [WorkloadState.PENDING]

        service.cancel_workload = original_cancel  # type: ignore[method-assign]
        await service.step_research_plans(t0 + timedelta(seconds=15))
        assert (await _plan(service, plan.id)).state == "stopped"
        assert [item.state for item in await _workloads(service)] == [WorkloadState.CANCELLED]

    asyncio.run(run())


def test_shutdown_waits_for_in_flight_assistant_saves_before_closing_the_store() -> None:
    async def run() -> None:
        app = create_app(
            settings=EyvanSettings(dev_auth_enabled=True, artifact_token_key="k" * 32, controller_enabled=False)
        )
        landed: list[bool] = []

        async def save() -> None:
            await asyncio.sleep(0.2)
            landed.append(True)

        async with app.router.lifespan_context(app):
            app.state.assistant_pending_saves = {asyncio.ensure_future(save())}
        assert landed == [True]

    asyncio.run(run())
