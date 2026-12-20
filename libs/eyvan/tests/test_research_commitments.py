# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Research admissions reserve estimates, while lease observations measure actual usage."""

import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from eyvan import records as rec
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.service.control_plane import ControlPlaneService
from eyvan.server.service.errors import ConflictError
from eyvan.server.service.research_budget import ResearchAccounting
from eyvan.server.service.scheduling import CoreSchedulingService

ORG, PROJECT = "acme", "search"
OWNER = rec.Principal(
    subject="alice", grants=(rec.RoleGrant(role=rec.Role.PROJECT_OPERATOR, org_id=ORG, project_id=PROJECT),)
)


async def _approve(
    service: ControlPlaneService,
    *,
    jobs: int = 6,
    iterate: bool = False,
    fallback: bool = False,
    retries: int = 0,
    **limits: float,
) -> str:
    plan = await service.propose_research_plan(
        OWNER,
        title="search",
        org_id=ORG,
        project_id=PROJECT,
        iterate=iterate,
        jobs=[
            {
                "spec": {
                    "name": f"candidate-{i}",
                    "execution": {"kind": "command", "command": "echo training"},
                    "gang": {"replicas": 2, "per_replica": {"tpu": 4}},
                    "accelerator_type": "v5p-16",
                    "estimated_duration_seconds": 9000,
                    **({"max_failure_retries": retries} if retries else {}),
                    **({"capacity_class": "spot", "additional_capacity_classes": ["on_demand"]} if fallback else {}),
                }
            }
            for i in range(jobs)
        ],
        budget={"max_jobs": jobs, "max_chip_hours": 100, "max_wall_seconds": 86400, **limits},
    )
    return (await service.approve_research_plan(OWNER, plan.id)).id


async def _step(service: ControlPlaneService, plan_id: str, now: datetime) -> rec.ResearchPlanRecord:
    await service.step_research_plans(now)
    return await service.get_research_plan(OWNER, plan_id)


async def _lease(
    service: ControlPlaneService,
    item: rec.ResearchSubmission,
    start: datetime,
    *,
    hours: float | None = None,
    hourly: float = 0,
) -> None:
    assert item.workload_id
    async with service.repository.transaction() as tx:
        workload = await tx.get_workload(item.workload_id)
        assert workload
        end = None if hours is None else start + timedelta(hours=hours)
        state = rec.WorkloadState.SUCCEEDED if end else rec.WorkloadState.RUNNING
        await tx.put_workload(workload.model_copy(update={"state": state}))
        await tx.put_lease(
            rec.LeaseRecord(
                id=f"lease-{workload.id}",
                workload_id=workload.id,
                cell_id=f"cell-{workload.id}",
                org_id=ORG,
                project_id=PROJECT,
                resources=workload.spec.gang,
                state=rec.LeaseState.RELEASED if end else rec.LeaseState.ACTIVE,
                fencing_token="fence",
                expires_at=start + timedelta(days=1),
                created_at=start,
                run_started_at=start,
                hourly_cost=hourly,
                reserved_cost=hourly * 2.5,
                settled_at=end,
                settlement_reason="done" if end else None,
                settled_cost=hourly * (hours or 0),
            )
        )


async def _pool(
    service: ControlPlaneService,
    name: str,
    *,
    capacity_class: rec.CapacityClass = rec.CapacityClass.ON_DEMAND,
    cpu_only: bool = False,
    **prices: float,
) -> None:
    resources = rec.ResourceLimits(cpu=8, memory_gib=32, tpu=0 if cpu_only else 8)
    async with service.repository.transaction() as tx:
        await tx.put_capacity_pool(
            rec.CapacityPoolRecord(
                id=name,
                fleet_name="search",
                node_type="cpu" if cpu_only else "v5p-16",
                provider="manual",
                capacity_backend="manual",
                region="us-east5",
                agent_endpoint="http://agent:8080",
                capacity=resources,
                allocatable=resources,
                accelerator_type=None if cpu_only else "v5p-16",
                unit_prices=prices,
                capacity_class=capacity_class,
                max_cells=10,
            )
        )


@pytest.mark.parametrize("per_worker", [True, False])
def test_active_gpu_lease_counts_workers_only_for_per_worker_resources(per_worker: bool) -> None:
    start = rec.utcnow()
    # Admission currently allows multi-worker requests only on TPU. Exercise
    # accounting independently of that provider restriction for GPU records.
    spec = rec.WorkloadDefinition.model_validate(
        {
            "name": "trial",
            "execution": {"kind": "command", "command": "echo training"},
            "gang": {"per_replica": {"gpu": 4}},
            "worker_resource_scope": "per_worker" if per_worker else "atomic_cell",
            "estimated_duration_seconds": 9000,
        }
    ).model_copy(update={"worker_count": 2})
    lease = rec.LeaseRecord(
        id="lease",
        workload_id="trial",
        cell_id="cell",
        org_id=ORG,
        project_id=PROJECT,
        resources=spec.gang,
        state=rec.LeaseState.ACTIVE,
        fencing_token="fence",
        expires_at=start + timedelta(days=1),
        created_at=start,
    )
    accounting = ResearchAccounting()
    accounting.record("trial", None, spec, None, [lease], start + timedelta(hours=2))
    assert accounting.spent.chip_hours == (16 if per_worker else 8)
    assert accounting.spent.reserved_chip_hours == (4 if per_worker else 2)


@pytest.mark.parametrize("reservation", [True, False])
async def test_elastic_chip_hours_count_each_landed_width_once(reservation: bool) -> None:
    service = ControlPlaneService(InMemoryRepository())
    spec = {
        "name": "elastic",
        "execution": {"kind": "command", "command": "echo training"},
        "gang": {"per_replica": {"tpu": 4}},
        "provider": "gcp",
        "required_executor": "eyvan-native",
        "worker_resource_scope": "per_worker",
        "worker_count": 4,
        "placement": "elastic",
        "estimated_duration_seconds": 9000,
    }
    plan = await service.propose_research_plan(
        OWNER,
        title="elastic",
        org_id=ORG,
        project_id=PROJECT,
        jobs=[{"spec": spec}],
        budget={"max_jobs": 1, "max_chip_hours": 50, "max_wall_seconds": 86400},
    )
    await service.approve_research_plan(OWNER, plan.id)
    start = rec.utcnow()
    (item,) = (await _step(service, plan.id, start)).submitted
    await _lease(service, item, start)
    async with service.repository.transaction() as tx:
        (lease,) = await tx.list_leases(workload_id=item.workload_id)
        for i, width in enumerate((1, 3)):
            cell_id = f"cell-{i}"
            if not reservation:
                resources = rec.ResourceLimits(tpu=4 * width)
                await tx.put_cell(
                    rec.CellRecord(
                        id=cell_id,
                        provider="gcp",
                        provider_project="example",
                        region="us-east5",
                        zone="us-east5-a",
                        capacity_backend="gcp-tpu",
                        accelerator_type="v5p-8",
                        executor="eyvan-native",
                        capacity=resources,
                        allocatable=resources,
                        worker_count=width,
                        provider_options={"node_count": width, **({"node_prefix": "worker"} if width > 1 else {})},
                    )
                )
            await tx.put_lease(
                lease.model_copy(
                    update={
                        "id": lease.id if i == 0 else "member",
                        "cell_id": cell_id,
                        "group_id": "group",
                        "group_index": i,
                        "created_at": start + timedelta(hours=i),
                        "resource_hours_reserved": rec.ResourceHours(tpu=10 * width if reservation else 0),
                    }
                )
            )
    current = await _step(service, plan.id, start + timedelta(hours=2))
    # One worker held for two hours and three workers for one hour, four chips each.
    assert current.spent.chip_hours == 20 and current.spent.reserved_chip_hours == 20


async def test_six_candidates_reserve_at_most_100_and_reuse_only_released_hours() -> None:
    service = ControlPlaneService(InMemoryRepository())
    plan_id = await _approve(service)
    now = rec.utcnow()
    plan = await _step(service, plan_id, now)
    assert plan.spent.jobs_submitted == 5
    assert plan.spent.chip_hours == 0 and plan.spent.reserved_chip_hours == 100
    assert not plan.spent.price_coverage_complete
    assert len(plan.submitted) == 5  # deferred, not permanently refused
    await _lease(service, plan.submitted[0], now)
    service = ControlPlaneService(service.repository)
    running = await _step(service, plan_id, now + timedelta(hours=1))
    assert running.spent.jobs_submitted == 5
    assert running.spent.chip_hours == 8 and running.spent.reserved_chip_hours == 92
    await _lease(service, plan.submitted[0], now, hours=1)
    await _lease(service, plan.submitted[1], now, hours=1)
    current = await _step(service, plan_id, now + timedelta(hours=2))
    assert current.spent.jobs_submitted == 6
    assert current.spent.chip_hours == 16 and current.spent.reserved_chip_hours == 80
    assert (await _step(service, plan_id, now + timedelta(hours=3))).spent == current.spent
    for item in current.submitted[2:]:
        await _lease(service, item, now, hours=1)
    finished = await _step(service, plan_id, now + timedelta(hours=4))
    assert finished.state == "finished"
    assert finished.spent.chip_hours == 48 and finished.spent.reserved_chip_hours == 0


@pytest.mark.parametrize("remaining", [0, 0.05])
async def test_blocked_loss_read_cannot_delay_wall_cancellation(remaining: float) -> None:
    service = ControlPlaneService(InMemoryRepository())
    plan_id = await _approve(service, jobs=2, max_wall_seconds=60)
    start = rec.utcnow()
    done, running = (await _step(service, plan_id, start)).submitted
    await _lease(service, done, start, hours=0.01)
    await _lease(service, running, start)
    reads = []

    async def blocked(wid: str) -> str:
        reads.append(wid)
        await asyncio.Event().wait()
        return ""

    moment = start + timedelta(seconds=60 - remaining)
    async with asyncio.timeout(1):
        await service.step_research_plans(clock=lambda: moment, read_logs=blocked)
    assert reads == ([done.workload_id] if remaining else [])
    current = await service.get_research_plan(OWNER, plan_id)
    assert current.state == "stopping" and current.stop_target == "over_budget"
    assert "wall-clock" in current.stop_reason
    async with service.repository.transaction() as tx:
        workload = await tx.get_workload(running.workload_id)
        assert workload.state is rec.WorkloadState.CANCELLING


async def test_blocked_logs_on_a_day_long_plan_do_not_starve_another_plans_deadline() -> None:
    service = ControlPlaneService(InMemoryRepository())
    await _approve(service, jobs=1)
    await _approve(service, jobs=1)
    start = rec.utcnow()
    await service.step_research_plans(start)
    async with service.repository.transaction() as tx:
        first, second = await tx.list_research_plans(states=rec.RESEARCH_PLAN_ACTIVE_STATES)
        short = second.budget.model_copy(update={"max_wall_seconds": 60})
        await tx.put_research_plan(second.model_copy(update={"budget": short}))
    await _lease(service, first.submitted[0], start, hours=0.01)
    await _lease(service, second.submitted[0], start)
    moment = start + timedelta(seconds=59)
    cancelled = asyncio.Event()

    async def blocked(wid: str) -> str:
        nonlocal moment
        assert wid == first.submitted[0].workload_id
        moment += timedelta(seconds=1)
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        return ""

    async with asyncio.timeout(2):
        await service.step_research_plans(clock=lambda: moment, read_logs=blocked)
    assert cancelled.is_set()
    waiting = await service.get_research_plan(OWNER, first.id)
    assert waiting.state == "running" and not waiting.stop_target and waiting.submitted[0].loss is None
    stopping = await service.get_research_plan(OWNER, second.id)
    assert stopping.state == "stopping" and stopping.stop_target == "over_budget"
    async with service.repository.transaction() as tx:
        workload = await tx.get_workload(second.submitted[0].workload_id)
        assert workload.state is rec.WorkloadState.CANCELLING
    await service.step_research_plans(moment, read_logs=AsyncMock(return_value="loss=0.25"))
    finished = await service.get_research_plan(OWNER, first.id)
    assert finished.state == "finished" and finished.submitted[0].loss.final == 0.25


async def test_log_reads_use_the_remaining_injected_time_between_trials() -> None:
    service = ControlPlaneService(InMemoryRepository())
    plan_id = await _approve(service, jobs=3, max_wall_seconds=60)
    start = rec.utcnow()
    first, second, running = (await _step(service, plan_id, start)).submitted
    await _lease(service, first, start, hours=0.01)
    await _lease(service, second, start, hours=0.01)
    await _lease(service, running, start)
    moment = start + timedelta(seconds=40)
    reads = []

    async def delayed(wid: str) -> str:
        nonlocal moment
        reads.append(wid)
        if wid == first.workload_id:
            moment = start + timedelta(seconds=59.95)
            return "loss=0.5"
        await asyncio.Event().wait()
        return ""

    async with asyncio.timeout(1):
        await service.step_research_plans(clock=lambda: moment, read_logs=delayed)
    assert reads == [first.workload_id, second.workload_id]
    current = await service.get_research_plan(OWNER, plan_id)
    assert current.state == "stopping" and current.stop_target == "over_budget"
    assert current.submitted[0].loss.final == 0.5


async def test_log_reader_cancellation_is_not_a_wall_timeout() -> None:
    service = ControlPlaneService(InMemoryRepository())
    plan_id = await _approve(service, jobs=2)
    now = rec.utcnow()
    done, running = (await _step(service, plan_id, now)).submitted
    await _lease(service, done, now, hours=0.01)
    await _lease(service, running, now)
    with pytest.raises(asyncio.CancelledError):
        await service.step_research_plans(
            now + timedelta(minutes=1), read_logs=AsyncMock(side_effect=asyncio.CancelledError)
        )
    current = await service.get_research_plan(OWNER, plan_id)
    assert current.state == "running" and not current.stop_target


@pytest.mark.parametrize(
    ("stage", "hours"), [("estimate_workload", 1), ("_store_workload", 1), ("_store_workload", 2.5), ("list_leases", 1)]
)
async def test_admission_rechecks_live_chip_hours_after_slow_step(
    monkeypatch: pytest.MonkeyPatch, stage: str, hours: float
) -> None:
    service = ControlPlaneService(InMemoryRepository())
    plan_id = await _approve(service, jobs=2, max_chip_hours=40)
    start = rec.utcnow()
    estimate = service.estimate_workload

    async def interrupt_second(*args, **kwargs):
        if kwargs["spec"].name == "candidate-1":
            raise asyncio.CancelledError
        return await estimate(*args, **kwargs)

    monkeypatch.setattr(service, "estimate_workload", interrupt_second)
    with pytest.raises(asyncio.CancelledError):
        await service.step_research_plans(start)
    (first,) = (await service.get_research_plan(OWNER, plan_id)).submitted
    await _lease(service, first, start)
    restarted = ControlPlaneService(service.repository)
    moment = start + timedelta(hours=2.5)
    if stage == "list_leases":
        async with restarted.repository.transaction() as tx:
            session = type(tx)
        list_leases = session.list_leases
        reads = {}

        async def slow_second_read(tx, **kwargs):
            nonlocal moment
            result = await list_leases(tx, **kwargs)
            if kwargs.get("workload_id") == first.workload_id:
                reads[tx] = reads.get(tx, 0) + 1
                if reads[tx] == 2:  # final admission check after storage
                    moment += timedelta(hours=hours)
            return result

        monkeypatch.setattr(session, stage, slow_second_read)
    else:
        original = getattr(restarted, stage)

        async def slow_step(*args, **kwargs):
            nonlocal moment
            result = await original(*args, **kwargs)
            moment += timedelta(hours=hours)
            return result

        monkeypatch.setattr(restarted, stage, slow_step)
    await restarted.step_research_plans(clock=lambda: moment)
    assert moment == start + timedelta(hours=2.5 + hours)
    current = await restarted.get_research_plan(OWNER, plan_id)
    assert current.spent.jobs_submitted == 1 and current.spent.chip_hours == 20 + 8 * hours
    assert current.spent.reserved_chip_hours == 0
    if hours == 1:
        assert current.submitted[1].error and "chip-hour" in current.submitted[1].error
    else:
        assert current.state == "stopping" and current.stop_target == "over_budget"
        assert "chip-hour" in current.stop_reason and len(current.submitted) == 1
    async with restarted.repository.transaction() as tx:
        assert len(await tx.list_workloads(org_id=ORG, project_id=PROJECT)) == 1
        events = await tx.list_events(entity_type="research_plan", limit=50)
        assert [e.payload["workload_ids"] for e in events if e.action == "research_plan.submitted"] == [
            [first.workload_id]
        ]


async def test_replay_recovers_actual_overshoot_before_new_admissions(monkeypatch: pytest.MonkeyPatch) -> None:
    service = ControlPlaneService(InMemoryRepository())
    plan_id = await _approve(service, max_chip_hours=25)
    now = rec.utcnow()
    monkeypatch.setattr(service, "_commit_research_step", AsyncMock(side_effect=RuntimeError("crash")))
    assert len((await _step(service, plan_id, now)).submitted) == 1
    async with service.repository.transaction() as tx:
        (workload,) = await tx.list_workloads(org_id=ORG, project_id=PROJECT)
    submission = rec.ResearchSubmission(job_index=0, round=0, workload_id=workload.id, submitted_at=now)
    await _lease(service, submission, now, hours=4)
    restarted = ControlPlaneService(service.repository)
    submit = AsyncMock(wraps=restarted.submit_workload)
    monkeypatch.setattr(restarted, "submit_workload", submit)
    final = await _step(restarted, plan_id, now + timedelta(hours=4))
    submit.assert_not_awaited()
    assert final.state == "over_budget" and final.spent.jobs_submitted == 1
    assert final.spent.chip_hours == 32 and final.spent.reserved_chip_hours == 0
    async with service.repository.transaction() as tx:
        assert len(await tx.list_workloads(org_id=ORG, project_id=PROJECT)) == 1


@pytest.mark.parametrize("new_price", [0.5, 2])
async def test_recover_bound_jobs_before_new_admissions_despite_repricing(
    monkeypatch: pytest.MonkeyPatch, new_price: float
) -> None:
    service = ControlPlaneService(InMemoryRepository())
    await _pool(service, "pool", tpu=1)
    plan_id = await _approve(service, jobs=3, max_cost_usd=40)
    now = rec.utcnow()
    monkeypatch.setattr(service, "_commit_research_step", AsyncMock(side_effect=RuntimeError("crash")))
    assert (await _step(service, plan_id, now)).spent.reserved_cost_usd == 40
    async with service.repository.transaction() as tx:
        before = await tx.list_workloads(org_id=ORG, project_id=PROJECT)
    assert len(before) == 2
    await _pool(service, "pool", tpu=new_price)
    restarted = ControlPlaneService(service.repository)
    submit = AsyncMock(wraps=restarted.submit_workload)
    monkeypatch.setattr(restarted, "submit_workload", submit)
    recovered = await _step(restarted, plan_id, now + timedelta(seconds=1))
    submit.assert_not_awaited()
    assert {item.workload_id for item in recovered.submitted} == {w.id for w in before}
    assert recovered.spent.reserved_cost_usd == 40
    assert [item.estimated_cost_usd for item in recovered.submitted] == [20, 20]
    current = await _step(restarted, plan_id, now + timedelta(seconds=2))
    assert current.spent.jobs_submitted == 2


@pytest.mark.parametrize("legacy", [False, True])
async def test_stop_after_crash_recovers_every_bound_job(monkeypatch: pytest.MonkeyPatch, legacy: bool) -> None:
    service = ControlPlaneService(InMemoryRepository())
    plan_id = await _approve(service, jobs=2)
    before = await service.get_research_plan(OWNER, plan_id)
    monkeypatch.setattr(service, "_commit_research_step", AsyncMock(side_effect=RuntimeError("crash")))
    await _step(service, plan_id, rec.utcnow())
    if legacy:
        # A previous plane could commit the workloads but lose the entire plan update.
        async with service.repository.transaction() as tx:
            await tx.put_research_plan(before)
    restarted = ControlPlaneService(service.repository)
    stopped = await restarted.stop_research_plan(OWNER, plan_id)
    assert stopped.state == "stopped" and stopped.spent.jobs_submitted == 2
    async with service.repository.transaction() as tx:
        workloads = await tx.list_workloads(org_id=ORG, project_id=PROJECT)
    assert len(workloads) == 2 and all(w.state is rec.WorkloadState.CANCELLED for w in workloads)


async def test_stop_waits_for_terminal_work_and_final_lease_charge() -> None:
    service = ControlPlaneService(InMemoryRepository())
    await _pool(service, "p", tpu=1)
    plan_id = await _approve(service, jobs=1, max_cost_usd=20)
    now = rec.utcnow()
    (item,) = (await _step(service, plan_id, now)).submitted
    await _lease(service, item, now, hourly=8)
    assert (await service.stop_research_plan(OWNER, plan_id)).state == "stopping"
    assert (await _step(service, plan_id, now + timedelta(hours=1))).state == "stopping"
    async with service.repository.transaction() as tx:
        workload = await tx.get_workload(item.workload_id)
        assert workload.state is rec.WorkloadState.CANCELLING
        await tx.put_workload(workload.model_copy(update={"state": rec.WorkloadState.CANCELLED}))
    assert (await _step(service, plan_id, now + timedelta(hours=2))).state == "stopping"
    await _lease(service, item, now, hours=3, hourly=8)
    final = await _step(service, plan_id, now + timedelta(hours=3))
    assert final.state == "stopped" and final.spent.settled_cost_usd == 24
    assert final.spent.chip_hours == 24 and final.spent.reserved_cost_usd == 0


async def test_admission_rolls_back_if_plan_write_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    service = ControlPlaneService(InMemoryRepository())
    plan_id = await _approve(service, jobs=1)
    async with service.repository.transaction() as tx:
        session = type(tx)
    with monkeypatch.context() as patch:
        patch.setattr(session, "put_research_plan", AsyncMock(side_effect=RuntimeError("storage failure")))
        await service.step_research_plans()
    async with service.repository.transaction() as tx:
        assert not await tx.list_workloads(org_id=ORG, project_id=PROJECT)
    assert (await _step(service, plan_id, rec.utcnow())).spent.jobs_submitted == 1


async def test_replay_does_not_adopt_another_actors_key_or_submit_around_it() -> None:
    service = ControlPlaneService(InMemoryRepository())
    plan_id = await _approve(service, jobs=2)
    plan = await service.get_research_plan(OWNER, plan_id)
    other, _ = await service.submit_workload(
        rec.Principal(subject="bob", grants=OWNER.grants),
        org_id=ORG,
        project_id=PROJECT,
        spec=rec.WorkloadDefinition.model_validate(plan.jobs[0].spec),
        idempotency_key=f"research:{plan_id}:0",
    )
    now = rec.utcnow()
    await service.step_research_plans(now)
    current = await _step(service, plan_id, now + timedelta(seconds=1))
    assert current.spent.jobs_submitted == 0 and current.state == "failed"
    async with service.repository.transaction() as tx:
        assert await tx.list_workloads(org_id=ORG, project_id=PROJECT) == [other]


async def test_round_two_cannot_spend_round_ones_settled_hours_again() -> None:
    service = ControlPlaneService(InMemoryRepository())
    admin = rec.Principal(subject="root", grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))
    await service.create_assistant_provider(admin, name="fake", base_url="http://provider.test/v1", models=["m1"])
    plan_id = await _approve(service, jobs=1, iterate=True, max_jobs=2, max_chip_hours=25)
    now = rec.utcnow()
    first = await _step(service, plan_id, now)
    await _lease(service, first.submitted[0], now, hours=1)
    next_job = {"spec": {**first.jobs[0].spec, "name": "second"}}
    await service.step_research_plans(now + timedelta(hours=1), iterate=AsyncMock(return_value={"jobs": [next_job]}))
    final = await _step(service, plan_id, now + timedelta(hours=2))
    assert final.current_round == 1 and final.spent.rounds == 2
    assert final.spent.jobs_submitted == 1 and final.spent.chip_hours == 8
    assert final.spent.reserved_chip_hours == 0 and final.submitted[1].error


async def test_research_admission_serializes_quote_with_pool_declarations(monkeypatch) -> None:
    service = ControlPlaneService(InMemoryRepository())
    await _pool(service, "pool", tpu=1)
    plan_id = await _approve(service, jobs=1, max_cost_usd=25)
    session = service.repository.session_type
    get_key, list_pools = session.get_idempotency, session.list_capacity_pools
    traces = {}

    async def lock(tx, scope, op, key):
        if (scope, op, key) == ("fleet", "capacity.declaration", "global") or op == "workload.submit":
            traces.setdefault(tx, []).append(op)
        return await get_key(tx, scope, op, key)

    async def read(tx, **kwargs):
        traces.setdefault(tx, []).append("read")
        return await list_pools(tx, **kwargs)

    monkeypatch.setattr(session, "get_idempotency", lock)
    monkeypatch.setattr(session, "list_capacity_pools", read)
    assert (await _step(service, plan_id, rec.utcnow())).spent.jobs_submitted == 1
    (admission,) = [trace for trace in traces.values() if "workload.submit" in trace and "read" in trace]
    assert "capacity.declaration" in admission[: admission.index("read")]


@pytest.mark.parametrize("prices", [{"tpu": 2.0}, {}])
async def test_admission_rechecks_pool_price_after_preparation(monkeypatch, prices) -> None:
    service = ControlPlaneService(InMemoryRepository())
    await _pool(service, "pool", tpu=1)
    plan_id = await _approve(service, jobs=1, max_cost_usd=25)
    prepare = service._prepare_workload_submission

    async def reprice(*args, **kwargs):
        prepared = await prepare(*args, **kwargs)
        await _pool(service, "pool", **prices)
        return prepared

    monkeypatch.setattr(service, "_prepare_workload_submission", reprice)
    plan = await _step(service, plan_id, rec.utcnow())
    assert plan.spent.jobs_submitted == 0 and plan.spent.reserved_cost_usd == 0
    async with service.repository.transaction() as tx:
        assert not await tx.list_workloads(org_id=ORG, project_id=PROJECT)


@pytest.mark.parametrize(("prices", "cap", "reserved"), [({"tpu": 3.5}, 30, 0), ({}, 100, 0), ({"tpu": 3.5}, 80, 70)])
async def test_cost_budget_covers_every_eligible_capacity_class(prices, cap, reserved) -> None:
    service = ControlPlaneService(InMemoryRepository())
    await _pool(service, "spot", capacity_class=rec.CapacityClass.SPOT, tpu=1)
    await _pool(service, "fallback", **prices)
    await _pool(service, "ineligible", capacity_class=rec.CapacityClass.RESERVED)
    plan_id = await _approve(service, jobs=1, fallback=True, max_cost_usd=cap)
    plan = await _step(service, plan_id, rec.utcnow())
    assert plan.spent.reserved_cost_usd == reserved
    async with service.repository.transaction() as tx:
        assert bool(await tx.list_workloads(org_id=ORG, project_id=PROJECT)) == bool(reserved)
    estimate = await service.estimate_workload(
        OWNER, org_id=ORG, project_id=PROJECT, spec=rec.WorkloadDefinition.model_validate(plan.jobs[0].spec)
    )
    assert {c.pool_id for c in estimate.candidates} == {"spot", "fallback"}
    assert estimate.unpriced_pool_ids == (() if prices else ("fallback",))


@pytest.mark.parametrize(("rate", "cap", "expected"), [(3.5, 30, 0), (0, 100, 0), (3.5, 80, 70), (1, 30, 20)])
async def test_cpu_fallback_quote_and_actual_lease_reservation(rate, cap, expected) -> None:
    service = ControlPlaneService(InMemoryRepository(), scheduler=CoreSchedulingService())
    admin = rec.Principal(subject="admin", grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))
    await _pool(service, "spot", cpu_only=True, capacity_class=rec.CapacityClass.SPOT, cpu=1)
    await _pool(service, "fallback", cpu_only=True, cpu=rate)
    spec = {
        "name": "cpu",
        "execution": {"kind": "command", "command": "echo training"},
        "gang": {"replicas": 1, "per_replica": {"cpu": 8}},
        "estimated_duration_seconds": 9000,
        "capacity_class": "spot",
        "additional_capacity_classes": ["on_demand"],
    }
    draft = await service.propose_research_plan(
        OWNER,
        title="CPU fallback",
        org_id=ORG,
        project_id=PROJECT,
        jobs=[{"spec": spec}],
        budget={"max_jobs": 1, "max_chip_hours": 1, "max_wall_seconds": 86400, "max_cost_usd": cap},
    )
    await service.approve_research_plan(OWNER, draft.id)
    now = rec.utcnow()
    plan = await _step(service, draft.id, now)
    assert plan.spent.reserved_cost_usd == expected
    if not expected:
        assert not plan.spent.jobs_submitted
        return
    async with service.repository.transaction() as tx:
        workload = await tx.get_workload(plan.submitted[0].workload_id)
        pool = await tx.get_capacity_pool("fallback")
        # Only the on-demand cell is ready. Its current price can differ from admission.
        cell = pool.make_cell("cpu-only").model_copy(update={"state": rec.CellState.READY, "unit_prices": {"cpu": 3.5}})
        await tx.put_cell(cell)
    (placement,) = (await service.schedule_once(admin)).placements
    lease = service._lease_from_proposal(workload, placement.lease, cell, now + timedelta(hours=1), fencing_token="test")
    assert lease.hourly_cost == 28 and lease.reserved_cost == 70
    if lease.reserved_cost > expected:
        with pytest.raises(ConflictError, match="research"):
            await service.create_lease(admin, lease, idempotency_key="cpu")
        async with service.repository.transaction() as tx:
            assert not await tx.list_leases(workload_id=workload.id)
        return
    stored, _ = await service.create_lease(admin, lease, idempotency_key="cpu")
    assert stored.hourly_cost == 28 and stored.reserved_cost == expected
    assert (await _step(service, draft.id, now + timedelta(seconds=1))).spent.reserved_cost_usd == expected


async def test_manual_retry_cannot_reuse_a_released_research_reservation():
    service = ControlPlaneService(InMemoryRepository())
    await _pool(service, "pool", tpu=1)
    plan_id = await _approve(service, jobs=2, retries=1, max_cost_usd=30)
    now = rec.utcnow()
    plan = await _step(service, plan_id, now)
    (first,) = plan.submitted
    async with service.repository.transaction() as tx:
        workload = await tx.get_workload(first.workload_id)
        await tx.put_workload(workload.model_copy(update={"state": rec.WorkloadState.FAILED}))
    # Job 2 took the $20 that job 1 released; both cannot fit the $30 cap.
    plan = await _step(service, plan_id, now + timedelta(seconds=1))
    assert len(plan.submitted) == 2 and plan.spent.reserved_cost_usd == 20
    with pytest.raises(ConflictError, match="research budget"):
        await service.retry_workload(OWNER, workload.id, idempotency_key="retry")
    async with service.repository.transaction() as tx:
        assert (await tx.get_workload(workload.id)).state is rec.WorkloadState.FAILED
        assert await tx.get_research_plan(plan_id) == plan


async def test_cost_capped_research_cannot_accept_unvalidated_lease_charges():
    service = ControlPlaneService(InMemoryRepository())
    admin = rec.Principal(subject="admin", grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))
    await _pool(service, "pool", tpu=1)
    plan_id = await _approve(service, jobs=1, max_cost_usd=30)
    plan = await _step(service, plan_id, rec.utcnow())
    async with service.repository.transaction() as tx:
        workload = await tx.get_workload(plan.submitted[0].workload_id)
        pool = await tx.get_capacity_pool("pool")
        cell = pool.make_cell("candidate").model_copy(update={"state": rec.CellState.READY})
        await tx.put_cell(cell)
    lease = rec.LeaseRecord(
        id="free",
        workload_id=workload.id,
        cell_id=cell.id,
        org_id=ORG,
        project_id=PROJECT,
        resources=workload.spec.gang,
        fencing_token="test",
        expires_at=rec.utcnow() + timedelta(hours=1),
    )
    with pytest.raises(ConflictError, match="scheduler validation"):
        await service.create_lease(admin, lease, idempotency_key="free")
    async with service.repository.transaction() as tx:
        assert not await tx.list_leases(workload_id=workload.id)


@pytest.mark.parametrize("prices", [{"tpu": 3.5}, {"tpu": 1.25}, {}, {"cpu": 1}])
async def test_research_placement_rechecks_actual_cell_against_frozen_quote(prices) -> None:
    service = ControlPlaneService(InMemoryRepository())
    await _pool(service, "pool", tpu=1)
    plan_id = await _approve(service, jobs=1, max_cost_usd=30)
    plan = await _step(service, plan_id, rec.utcnow())
    assert plan.spent.reserved_cost_usd == 20
    async with service.repository.transaction() as tx:
        workload = await tx.get_workload(plan.submitted[0].workload_id)
        pool = await tx.get_capacity_pool("pool")
        cell = pool.make_cell("candidate", autoscale_request_workload_id=workload.id)
        await service._require_current_placement(tx, workload, [cell])
        await service._require_reviewed_acquisition(tx, cell, workload)
        changed = cell.model_copy(update={"unit_prices": prices})
        with pytest.raises(ConflictError, match="research"):
            await service._require_current_placement(tx, workload, [changed])
        with pytest.raises(ConflictError, match="research"):
            await service._require_reviewed_acquisition(tx, changed, workload)


async def test_cost_reserves_highest_quote_then_replaces_it_with_lease_settlement() -> None:
    service = ControlPlaneService(InMemoryRepository())
    await _pool(service, "low", tpu=1)
    await _pool(service, "high", tpu=2)
    plan_id = await _approve(service, jobs=2, max_cost_usd=50)
    now = rec.utcnow()
    plan = await _step(service, plan_id, now)
    assert plan.spent.jobs_submitted == 1 and plan.spent.reserved_cost_usd == 40
    await _pool(service, "high", tpu=1)
    await _lease(service, plan.submitted[0], now, hourly=8)
    running = await _step(ControlPlaneService(service.repository), plan_id, now + timedelta(hours=1))
    assert running.spent.jobs_submitted == 1 and running.spent.reserved_cost_usd == 40
    assert running.spent.settled_cost_usd == 0
    await _lease(service, plan.submitted[0], now, hours=1, hourly=8)
    next_plan = await _step(service, plan_id, now + timedelta(hours=2))
    assert next_plan.spent.jobs_submitted == 2 and next_plan.spent.reserved_cost_usd == 20
    assert next_plan.spent.settled_cost_usd == 8
    await _lease(service, next_plan.submitted[1], now, hours=6, hourly=8)
    final = await _step(service, plan_id, now + timedelta(hours=6))
    assert final.state == "over_budget" and final.spent.settled_cost_usd == 56
    assert final.spent.reserved_cost_usd == 0 and final.spent.chip_hours == 56


@pytest.mark.parametrize("partial", [False, True])
async def test_cost_cap_fails_closed_on_missing_or_incomplete_pricing(partial: bool) -> None:
    service = ControlPlaneService(InMemoryRepository())
    if partial:
        await _pool(service, "priced", tpu=1)
        await _pool(service, "wrong-dimension", gpu=1, cpu=1)
    plan_id = await _approve(service, jobs=1, max_cost_usd=100)
    plan = await _step(service, plan_id, rec.utcnow())
    assert plan.spent.jobs_submitted == 0 and plan.spent.reserved_cost_usd == 0
    assert any("pric" in note.text for note in plan.notes)
    async with service.repository.transaction() as tx:
        assert not await tx.list_workloads(org_id=ORG, project_id=PROJECT)


async def test_stale_step_cannot_erase_or_duplicate_concurrent_reservations() -> None:
    service = ControlPlaneService(InMemoryRepository())
    plan_id = await _approve(service, jobs=2)
    stale = await service.get_research_plan(OWNER, plan_id)
    now = rec.utcnow()
    plan = await _step(service, plan_id, now)
    await _lease(service, plan.submitted[0], now, hours=1, hourly=8)
    await service._advance_research_plan(stale, now + timedelta(hours=2), None)
    current = await service.get_research_plan(OWNER, plan_id)
    assert current.spent.jobs_submitted == 2
    assert current.spent.chip_hours == 8 and current.spent.reserved_chip_hours == 20
    assert current.spent.settled_cost_usd == 8
    async with service.repository.transaction() as tx:
        events = await tx.list_events(entity_type="research_plan", limit=50)
    recorded = [
        wid for event in events if event.action == "research_plan.submitted" for wid in event.payload["workload_ids"]
    ]
    assert sorted(recorded) == sorted(item.workload_id for item in current.submitted)


async def test_stop_racing_with_submission_releases_cancelled_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    service = ControlPlaneService(InMemoryRepository())
    plan_id = await _approve(service, jobs=1)
    commit = service._commit_research_step

    async def stop_then_commit(*args, **kwargs):
        await service.stop_research_plan(OWNER, plan_id)
        return await commit(*args, **kwargs)

    monkeypatch.setattr(service, "_commit_research_step", stop_then_commit)
    plan = await _step(service, plan_id, rec.utcnow())
    assert plan.state == "stopped" and plan.spent.jobs_submitted == 1
    assert plan.spent.reserved_chip_hours == 0


def test_legacy_research_models_have_zero_spend_defaults() -> None:
    spent = rec.ResearchSpend.model_validate({"chip_hours": 5, "jobs_submitted": 1, "rounds": 1})
    assert spent.reserved_chip_hours == spent.reserved_cost_usd == spent.settled_cost_usd == 0
    assert rec.ResearchBudget(max_jobs=1, max_chip_hours=1, max_wall_seconds=1).max_cost_usd is None
