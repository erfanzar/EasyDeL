# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""An expired exception cannot pay for a later placement, preemption or autoscale."""

from datetime import UTC, datetime, timedelta

import pytest
from test_controller import FakeAgent
from test_governance_auto_reclaim import ADMIN, BOB, _tpu_pool, _tpu_spec

from eyvan import records as rec
from eyvan.domain import InfeasibilityCode
from eyvan.server.api.mcp_routes import McpScope
from eyvan.server.api.mcp_workloads import preflight_workload
from eyvan.server.controller import EyvanController
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.persistence.memory import InMemorySession
from eyvan.server.service import ControlPlaneService
from eyvan.server.service._control_plane import shared
from eyvan.server.service.errors import ConflictError, InputError
from eyvan.server.service.scheduling import CoreSchedulingService

START = datetime(2026, 12, 1, tzinfo=UTC)
END = START + timedelta(days=7)
SCOPE = {"org_id": "acme", "project_id": "research"}
POOL = _tpu_pool("west/train")
GRANT = rec.LocalGrantRecord(
    id="local_0000000000000001",
    **SCOPE,
    subject="bob",
    issuer="admin",
    fleet="west",
    shape="v5p-128",
    reason="conference deadline",
    starts_at=START,
    expires_at=END,
    tpu_quota_delta=64,
    priority_ceiling=55,
)


def _spec(name="training", priority=50, units=128, **labels):
    return _tpu_spec(name, tpu=units).model_copy(
        update={
            "intra_band_priority": priority,
            "required_labels": {rec.POOL_LABEL: POOL.id, **labels},
        }
    )


@pytest.fixture
async def plane(monkeypatch):
    monkeypatch.setattr(shared, "utcnow", lambda: START)
    svc = ControlPlaneService(
        InMemoryRepository(), scheduler=CoreSchedulingService(use_native=False), governance_enabled=True
    )
    async with svc.repository.transaction() as tx:
        await tx.put_user(rec.UserRecord(subject="bob", email="bob@example.org", created_by="root", max_tpu_units=64))
        await tx.put_role_grant(rec.RoleGrantRecord(subject="bob", grant=BOB.grants[0], granted_by="root"))
        await tx.put_policy(rec.PolicyRecord(**SCOPE, updated_by="admin", max_priority=20))
        await tx.put_capacity_pool(POOL)
        await tx.put_capacity_pool(_tpu_pool("east/train"))
        await tx.put_cell(POOL.make_cell("train-0").model_copy(update={"state": rec.CellState.READY}))
        await tx.put_local_grant(GRANT)
    return svc


async def _submit(svc, spec):
    job, replay = await svc.submit_workload(BOB, **SCOPE, spec=spec, idempotency_key=spec.name)
    assert not replay
    return job


@pytest.mark.parametrize("pinned", [True, False])
async def test_admission_and_rechecks_use_placement_lock_order(plane, monkeypatch, pinned):
    order = []
    get_policy = InMemorySession.get_policy
    get_user = InMemorySession.get_user
    lock = plane._lock_resource_caps

    async def policy(tx, org_id, project_id):
        order.append("policy")
        return await get_policy(tx, org_id, project_id)

    async def user(tx, subject):
        order.append("user")
        return await get_user(tx, subject)

    async def cap(tx, subject):
        order.append("cap")
        await lock(tx, subject)

    monkeypatch.setattr(InMemorySession, "get_policy", policy)
    monkeypatch.setattr(InMemorySession, "get_user", user)
    monkeypatch.setattr(plane, "_lock_resource_caps", cap)
    spec = _spec(priority=10, units=64)
    if not pinned:
        spec = spec.model_copy(update={"required_labels": {}})
    job = await _submit(plane, spec)
    assert list(dict.fromkeys(order)) == ["policy", "cap", "user"]
    async with plane.repository.transaction() as tx:
        order.clear()
        await plane._governance_readmission(tx, job, "retry: ")
        assert list(dict.fromkeys(order)) == ["policy", "cap", "user"]
        order.clear()
        await plane._require_current_placement(tx, job)
        assert list(dict.fromkeys(order)) == ["policy", "cap", "user"]


@pytest.mark.parametrize("action", ["admit", "retry", "place"])
async def test_expiry_while_waiting_for_user_lock(plane, monkeypatch, action):
    job = await _submit(plane, _spec()) if action != "admit" else None
    get_user = InMemorySession.get_user

    async def delayed(tx, subject):
        user = await get_user(tx, subject)
        monkeypatch.setattr(shared, "utcnow", lambda: END)
        return user

    monkeypatch.setattr(InMemorySession, "get_user", delayed)
    with pytest.raises((InputError, ConflictError), match=r"priority|quota"):
        if action == "admit":
            await _submit(plane, _spec())
        else:
            async with plane.repository.transaction() as tx:
                if action == "retry":
                    await plane._governance_readmission(tx, job, "retry: ")
                else:
                    await plane._require_current_placement(tx, job)


async def test_active_grant_preflight_admit_schedule_and_commit(plane):
    spec = _spec()
    result = await preflight_workload(
        plane, BOB, McpScope(**SCOPE, team_mode=True), {"spec": spec.model_dump(mode="json")}
    )
    assert result["eligibility"]["placeable_now"], result
    job = await _submit(plane, spec)
    proposal = (await plane.schedule_once(ADMIN)).placements[0].lease
    async with plane.repository.transaction() as tx:
        cell = await tx.get_cell(proposal.cell_id)
        assert (await tx.get_user("bob")).max_tpu_units == 64
        assert (await tx.get_policy(**SCOPE)).max_priority == 20
    lease = plane._lease_from_proposal(job, proposal, cell, END, fencing_token="fence")
    await plane.create_lease(ADMIN, lease, idempotency_key="commit")
    assert (await plane.get_workload(ADMIN, job.id)).state is rec.WorkloadState.LEASED


@pytest.mark.parametrize(
    "priority,units,code", [(50, 64, InfeasibilityCode.HARD_CONSTRAINT), (10, 128, InfeasibilityCode.QUOTA_EXCEEDED)]
)
async def test_expiry_blocks_queued_and_stale_commit_without_mutating_owner(plane, monkeypatch, priority, units, code):
    job = await _submit(plane, _spec(priority=priority, units=units))
    before = await plane.schedule_once(ADMIN)
    proposal = before.placements[0].lease
    async with plane.repository.transaction() as tx:
        cell = await tx.get_cell(proposal.cell_id)
    monkeypatch.setattr(shared, "utcnow", lambda: END)
    stale = plane._lease_from_proposal(job, proposal, cell, END + timedelta(minutes=5), fencing_token="fence")
    after = await plane.schedule_once(ADMIN, preloaded=([job], [cell], []))
    assert not after.placements and not after.preemptions
    assert after.infeasibilities[0].code == code
    assert (await plane.explain_workload(ADMIN, job.id)).code == code
    assert not await plane.group_is_placeable(ADMIN, member_ids=[job.id])
    with pytest.raises((ConflictError, InputError)):
        await plane.create_lease(ADMIN, stale, idempotency_key="stale")
    assert await plane.get_workload(ADMIN, job.id) == job
    with pytest.raises((ConflictError, InputError)):
        await _submit(plane, _spec("after", priority, units))


@pytest.mark.parametrize("timing", ["valid", "queued", "reconcile", "before_rpc"])
async def test_grant_must_still_authorize_manual_pool_at_provider_dispatch(plane, monkeypatch, timing):
    owner = await _submit(plane, _spec())
    assert owner.resolved_pool_id is None
    cold = POOL.make_cell("train-1", autoscale_request_workload_id=owner.id)
    await plane.upsert_cell(ADMIN, cold, idempotency_key="launch")
    agent = FakeAgent()
    controller = EyvanController(plane.repository, plane, agent_factory=lambda _: agent)
    if timing == "before_rpc":
        requesting = controller._mark_capacity_apply_requesting

        async def expire_before_rpc(cmd, cell):
            current = await requesting(cmd, cell)
            monkeypatch.setattr(shared, "utcnow", lambda: END)
            await controller.reconcile_capacity_pools_once()
            return current

        monkeypatch.setattr(controller, "_mark_capacity_apply_requesting", expire_before_rpc)
    elif timing != "valid":
        monkeypatch.setattr(shared, "utcnow", lambda: END)
        if timing == "reconcile":
            await controller.reconcile_capacity_pools_once()
            async with plane.repository.transaction() as tx:
                current = await tx.get_cell(cold.id)
                assert current.state is rec.CellState.DRAINING
                assert current.autoscale_request_workload_id is None
    await controller.dispatch_outbox_once()
    await controller.close()
    assert len(agent.capacity_requests) == int(timing == "valid")


async def test_revocation_and_scope_drift_do_not_retain_priority(plane):
    job = await _submit(plane, _spec())
    async with plane.repository.transaction() as tx:
        await tx.put_local_grant(GRANT.model_copy(update={"revoked_at": START, "revoked_by": "admin", "revision": 2}))
    assert not (await plane.schedule_once(ADMIN)).placements
    async with plane.repository.transaction() as tx:
        await tx.put_local_grant(GRANT.model_copy(update={"id": "local_0000000000000002"}))
        await tx.put_capacity_pool(POOL.model_copy(update={"fleet_name": "east"}))
    assert not (await plane.explain_workload(ADMIN, job.id)).placeable


async def test_nonstacking_unpinned_alternate_and_borrowing(plane):
    async with plane.repository.transaction() as tx:
        await tx.put_local_grant(GRANT.model_copy(update={"id": "local_0000000000000002", "tpu_quota_delta": 32}))
    with pytest.raises(ConflictError, match="TPU quota"):
        await _submit(plane, _spec(units=144, priority=10))
    for spec in (_spec(**{rec.POOL_ALTERNATES_LABEL: "east/train"}), _spec().model_copy(update={"required_labels": {}})):
        with pytest.raises(InputError, match="priority"):
            await _submit(plane, spec)
    async with plane.repository.transaction() as tx:
        user = await tx.get_user("bob")
        await tx.put_user(user.model_copy(update={"guaranteed_tpu_units": 64}))
    with pytest.raises(ConflictError, match="borrowing disabled"):
        await _submit(plane, _spec())


async def test_expired_quota_does_not_deadlock_baseline_or_terminate_running(plane, monkeypatch):
    first = await _submit(plane, _spec("baseline", 10, 64))
    later = await _submit(plane, _spec("extra", 10, 64))
    monkeypatch.setattr(shared, "utcnow", lambda: END)
    result = await plane.schedule_once(ADMIN)
    assert [p.workload_id for p in result.placements] == [first.id]
    assert [f.workload_id for f in result.infeasibilities] == [later.id]
    async with plane.repository.transaction() as tx:
        running = first.model_copy(update={"state": rec.WorkloadState.RUNNING})
        await tx.put_workload(running)
    assert not (await plane.schedule_once(ADMIN)).placements
    assert await plane.get_workload(ADMIN, first.id) == running


@pytest.mark.parametrize("retry", [False, True])
async def test_expired_pending_job_frees_quota_for_new_work_or_retry(plane, monkeypatch, retry):
    blocked = await _submit(plane, _spec("over-budget", priority=10))
    monkeypatch.setattr(shared, "utcnow", lambda: END)
    assert (await plane.team_tpu_cap(BOB, include_share=True))["cap_headroom_tpu_units"] == 64
    spec = _spec("ordinary", 10, 64).model_copy(update={"max_failure_retries": 1})
    if retry:
        failed = rec.WorkloadRecord(id="failed", **SCOPE, created_by="bob", spec=spec, state=rec.WorkloadState.FAILED)
        async with plane.repository.transaction() as tx:
            await tx.put_workload(failed)
        ordinary, _ = await plane.retry_workload(ADMIN, failed.id, idempotency_key="retry")
    else:
        ordinary = await _submit(plane, spec)
    assert [p.workload_id for p in (await plane.schedule_once(ADMIN)).placements] == [ordinary.id]
    assert (await plane.get_workload(ADMIN, blocked.id)) == blocked
    with pytest.raises(ConflictError, match="TPU quota"):
        await _submit(plane, _spec("excess", 10, 1))


async def test_quota_delta_cannot_enable_implicit_borrowing_at_zero(plane):
    job = await _submit(plane, _spec(priority=10, units=64))
    await plane.set_user_rules(ADMIN, "bob", guaranteed_tpu_units=0, max_tpu_units=0)
    assert not (await plane.explain_workload(ADMIN, job.id)).placeable
    with pytest.raises(ConflictError, match="borrowing disabled"):
        await _submit(plane, _spec("blocked", priority=10, units=64))


async def test_restored_grant_cannot_overbook_other_resource_dimensions(plane, monkeypatch):
    await plane.set_user_rules(ADMIN, "bob", max_cpu_units=1)

    def spec(name, priority):
        return _spec(name, priority, 64).model_copy(
            update={"gang": rec.ResourceGang(per_replica=rec.ResourceVector(tpu=64, cpu=1))}
        )

    first = await _submit(plane, spec("earlier", 50))
    monkeypatch.setattr(shared, "utcnow", lambda: END)
    later = await _submit(plane, spec("later", 10))
    async with plane.repository.transaction() as tx:
        await tx.put_local_grant(
            GRANT.model_copy(
                update={"id": "local_0000000000000002", "starts_at": END, "expires_at": END + timedelta(days=1)}
            )
        )
        eligible, blocked = await plane._screen_local_queue(tx, [first, later], await tx.list_policies())
    assert [w.id for w in eligible] == [first.id]
    assert "CPU quota" in blocked[later.id].message


@pytest.mark.parametrize("disabled", ["org", "project", "unregistered"])
async def test_grant_cannot_survive_disabled_scope_at_placement_or_retry(plane, disabled):
    job = await _submit(plane, _spec())
    async with plane.repository.transaction() as tx:
        await tx.put_organization(
            rec.OrganizationRecord(id="acme", created_by="root", owner="root", enabled=disabled != "org")
        )
        if disabled != "unregistered":
            await tx.put_project(
                rec.ProjectRecord(
                    org_id="acme", id="research", created_by="root", owner="root", enabled=disabled != "project"
                )
            )
    assert not (await plane.schedule_once(ADMIN)).placements
    async with plane.repository.transaction() as tx:
        with pytest.raises(ConflictError, match=r"disabled|not registered"):
            await plane._require_current_placement(tx, job)
        with pytest.raises(ConflictError, match=r"disabled|not registered"):
            await plane._governance_readmission(tx, job, "retry: ")


@pytest.mark.parametrize("primary,alternate", [(False, "valid"), (True, ""), (True, "valid,extra"), (True, "valid,")])
async def test_grant_rejects_malformed_multi_pool_pins(plane, primary, alternate):
    pool = _tpu_pool("west/second")
    async with plane.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
    labels = {
        rec.POOL_ALTERNATES_LABEL: pool.id,
        rec.POOL_ALTERNATE_TEMPLATES_LABEL: alternate.replace("valid", pool.template_fingerprint),
    }
    if primary:
        labels[rec.POOL_TEMPLATE_LABEL] = POOL.template_fingerprint
    with pytest.raises(InputError, match="priority"):
        await _submit(plane, _spec(**labels))


async def test_grant_plan_skips_stale_cell_and_commits_current_template(plane):
    job = await _submit(plane, _spec())
    async with plane.repository.transaction() as tx:
        cell = await tx.get_cell("train-0")
        await tx.put_cell(cell.model_copy(update={"labels": cell.labels | {rec.POOL_TEMPLATE_LABEL: "stale"}}))
    assert not (await plane.schedule_once(ADMIN)).placements
    assert not (await plane.explain_workload(ADMIN, job.id)).placeable
    async with plane.repository.transaction() as tx:
        await tx.put_workload(job.model_copy(update={"state": rec.WorkloadState.CANCELLED}))
    result = await preflight_workload(
        plane, BOB, McpScope(**SCOPE, team_mode=True), {"spec": job.spec.model_dump(mode="json")}
    )
    assert not result["eligibility"]["placeable_now"]
    fresh = POOL.make_cell("train-1").model_copy(update={"state": rec.CellState.READY})
    async with plane.repository.transaction() as tx:
        await tx.put_workload(job)
        await tx.put_cell(fresh)
    proposal = (await plane.schedule_once(ADMIN)).placements[0].lease
    assert proposal.cell_id == fresh.id
    lease = plane._lease_from_proposal(job, proposal, fresh, END, fencing_token="fence")
    await plane.create_lease(ADMIN, lease, idempotency_key="commit")
    assert (await plane.get_workload(ADMIN, job.id)).spec == job.spec


@pytest.mark.parametrize("mode", ["failure", "preempt", "lost", "unstarted"])
async def test_expired_retry_settles_without_issuing_another_generation(plane, monkeypatch, mode):
    job = await _submit(plane, _spec().model_copy(update={"max_failure_retries": 2}))
    proposal = (await plane.schedule_once(ADMIN)).placements[0].lease
    async with plane.repository.transaction() as tx:
        cell = await tx.get_cell(proposal.cell_id)
    lease = plane._lease_from_proposal(job, proposal, cell, END, fencing_token="fence")
    await plane.create_lease(ADMIN, lease, idempotency_key="commit")
    monkeypatch.setattr(shared, "utcnow", lambda: END)
    with pytest.raises(ConflictError, match="TPU quota"):
        await _submit(plane, _spec("while-leased", priority=10, units=64))
    if mode == "unstarted":
        result, settled = await plane.requeue_unstarted_workload(
            ADMIN,
            job.id,
            scheduling_reason="lost",
            expected_generation=job.generation,
            expected_lease_id=lease.id,
            expected_cell_generation=cell.generation,
            expected_cell_state=cell.state,
            expected_unavailable_reason=None,
        )
    else:
        ckpt = "gs://test/ckpt"
        if mode == "failure":
            result, settled, _ = await plane.settle_failed_workload(ADMIN, job.id, checkpoint_uri=ckpt)
        else:
            result, settled, _ = await plane.settle_preempted_workload(
                ADMIN, job.id, checkpoint_uri=ckpt, provider_preempted=mode == "preempt"
            )
        assert result.checkpoint_uri == ckpt
    assert settled.state is rec.LeaseState.RELEASED
    assert result.state is rec.WorkloadState.FAILED and "priority" in result.failure_reason
    assert result.generation == job.generation and result.attempt == job.attempt
    assert result == await plane.get_workload(ADMIN, job.id)
    await _submit(plane, _spec("after-release", priority=10, units=64))
