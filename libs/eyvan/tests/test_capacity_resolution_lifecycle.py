# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Automatic Spot is private supply, including in the simulated scheduler snapshot."""

from datetime import timedelta

import pytest
import test_capacity_resolution as resolution
from test_capacity_resolution_admission import submit
from test_controller import FakeAgent
from test_governance_auto_reclaim import ADMIN, BOB, _tpu_pool
from test_mcp_server import DEV_ALICE, _client
from test_reservations import SCOPE, job, plane

from eyvan import records as rec
from eyvan._internal.identifiers import stable_id
from eyvan.capacity.drivers.base import ExecutionWorkloadStatus
from eyvan.capacity.planning import CapacitySimulation
from eyvan.domain._fast_scheduler import is_eyvancore_available
from eyvan.server.controller import CapacityApplySuperseded, EyvanController
from eyvan.server.controller._support import _LeaderCycleCache
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.service.errors import ConflictError
from eyvan.server.service.scheduling import CoreSchedulingService

POOL = _tpu_pool("west/auto").model_copy(
    update={
        "owner_org_id": "acme",
        "automatic_project_id": "research",
        "automatic_policy_id": "spot",
        "capacity_class": rec.CapacityClass.SPOT,
        "idle_timeout_s": 0,
        "shrink_stabilization_s": 0,
    }
)
PIN = {rec.POOL_LABEL: POOL.id, rec.POOL_TEMPLATE_LABEL: POOL.template_fingerprint}
USER = rec.UserRecord(subject=BOB.subject, created_by=ADMIN.subject, email="bob@example.com", allowed_fleets=("west",))


class Profile:
    def allows(self, pool, org_id, project_id):
        return (org_id, project_id, pool.automatic_policy_id) == ("acme", "research", "spot")


def pending(name="ok", *, labels=PIN, **changes):
    w = job(name)
    spec = w.spec.model_copy(update={"capacity_class": rec.CapacityClass.SPOT, "required_labels": labels})
    return w.model_copy(update={"spec": spec, "resolved_pool_id": POOL.id, **changes})


def ready():
    return POOL.make_cell("warm").model_copy(update={"state": rec.CellState.READY})


@pytest.fixture
async def svc():
    service = plane(InMemoryRepository())
    service.automatic_capacity = Profile()
    async with service.repository.transaction() as tx:
        await tx.put_capacity_pool(POOL)
        await tx.put_user(USER)
        await tx.put_role_grant(rec.RoleGrantRecord(subject=BOB.subject, grant=BOB.grants[0], granted_by=ADMIN.subject))
    return service


@pytest.mark.parametrize("native", [False, True])
def test_real_and_virtual_cells_require_exact_proof(native):
    if native and not is_eyvancore_available():
        pytest.skip("compatible eyvancore not installed")
    scheduler = CoreSchedulingService(use_native=native)
    for w in (
        pending(labels={}, resolved_pool_id=None),
        pending(resolved_pool_id=None),
        pending(
            labels={**PIN, "__eyvan_capacity_partition": stable_id("private", "acme", "research", POOL.id)},
            resolved_pool_id=None,
        ),
        pending(labels={rec.POOL_LABEL: POOL.id}),
        pending(labels={**PIN, rec.POOL_ALTERNATES_LABEL: "west/other"}),
        pending(labels={**PIN, rec.POOL_TEMPLATE_LABEL: "stale"}),
        pending(labels={}, attempt=2),
        pending(project_id="other"),
        pending(org_id="other"),
    ):
        assert not scheduler.schedule([w], [ready()]).placements
        sim = CapacitySimulation.build((POOL,), (), (w,), (), rec.utcnow())
        assert not sim.virtual_worker_count_by_cell_id
    assert scheduler.schedule([pending()], [ready()]).placements


async def test_reviewed_manual_pool_still_works_without_automatic_capacity(svc):
    manual = _tpu_pool("west/manual").model_copy(update={"capacity_class": rec.CapacityClass.SPOT})
    labels = {rec.POOL_LABEL: manual.id, rec.POOL_TEMPLATE_LABEL: manual.template_fingerprint}
    w = pending(labels=labels, resolved_pool_id=manual.id)
    svc.automatic_capacity = None
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(manual)
        await tx.put_workload(w)
    agent = FakeAgent()
    controller = EyvanController(svc.repository, svc, agent_factory=lambda _: agent)
    assert (await controller.reconcile_capacity_pools_once())["launched"] == 1
    assert await controller.dispatch_outbox_once() == 1
    assert len(agent.capacity_requests) == 1
    assert (await controller.reconcile_once()).placements
    await controller.close()


@pytest.mark.parametrize("direct", [False, True])
async def test_manual_reuse_executes_without_durable_automatic_identity(direct):
    pool = resolution.pool()
    service = await resolution.service(pool, registered=False, grant=None)
    service.automatic_capacity = None
    service.scheduler = CoreSchedulingService(use_native=False)
    reviewed = await resolution.review(service)
    assert reviewed.decision == "reuse"
    job_record, _ = await submit(service, reviewed)
    assert job_record.resolved_pool_id == pool.id
    cell = pool.make_cell("existing", worker_count=2).model_copy(update={"state": rec.CellState.READY})
    async with service.repository.transaction() as tx:
        await tx.put_cell(cell)
    agent = FakeAgent()
    controller = EyvanController(service.repository, service, agent_factory=lambda _: agent)
    assert not (await controller.reconcile_capacity_pools_once())["launched"]
    if direct:
        (decision,) = (await service.schedule_once(ADMIN)).placements
        lease = service._lease_from_proposal(
            job_record, decision.lease, cell, rec.utcnow() + timedelta(hours=1), fencing_token="f"
        )
        service.scheduler = None
        await service.create_lease(ADMIN, lease, idempotency_key="direct")
    else:
        (decision,) = (await controller.reconcile_once()).placements
    assert decision.lease.cell_id == cell.id
    assert await controller.dispatch_outbox_once() == 1
    assert not agent.capacity_requests and agent.submissions[0][0] == cell.id
    agent.remote_status = ExecutionWorkloadStatus.SUCCEEDED
    assert await controller.observe_workloads_once() == 1
    async with service.repository.transaction() as tx:
        assert (await tx.get_workload(job_record.id)).state is rec.WorkloadState.SUCCEEDED
        (lease,) = await tx.list_leases()
        assert lease.state is rec.LeaseState.RELEASED
    await controller.close()


async def test_automatic_submitter_needs_current_stored_grant_and_enabled_user(svc):
    async with svc.repository.transaction() as tx:
        assert await svc._automatic_submitter(tx, BOB.subject, **SCOPE) == USER
        assert await svc._automatic_submitter(tx, "unknown", **SCOPE) is None
        assert await svc._automatic_submitter(tx, BOB.subject, "acme", "other") is None
        await tx.put_user(USER.model_copy(update={"disabled": True}))
        assert await svc._automatic_submitter(tx, BOB.subject, **SCOPE) is None
        await tx.put_user(USER)
        (role,) = await tx.list_role_grants(subject=BOB.subject)
        assert await tx.delete_role_grant(role.key)
        assert await svc._automatic_submitter(tx, BOB.subject, **SCOPE) is None
        now = rec.utcnow()
        expired = role.model_copy(update={"granted_at": now - timedelta(days=1), "expires_at": now})
        await tx.put_role_grant(expired)
        assert await svc._automatic_submitter(tx, BOB.subject, **SCOPE) is None


@pytest.mark.parametrize("dispatch", ["capacity", "workload"])
async def test_withdrawal_after_enqueue_prevents_agent_call(svc, dispatch):
    agent = FakeAgent()
    controller = EyvanController(svc.repository, svc, agent_factory=lambda _: agent)
    async with svc.repository.transaction() as tx:
        await tx.put_workload(pending())
        if dispatch == "workload":
            await tx.put_cell(ready())
    if dispatch == "workload":
        assert (await controller.reconcile_once()).placements
    else:
        assert (await controller.reconcile_capacity_pools_once())["launched"] == 1
    restarted = EyvanController(svc.repository, plane(svc.repository), agent_factory=lambda _: agent)
    await restarted.dispatch_outbox_once()
    assert not agent.capacity_requests and not agent.submissions


@pytest.mark.parametrize("withdraw", [False, True])
async def test_first_pool_commits_during_empty_cache_read_and_profile_is_checked_at_rpc(monkeypatch, withdraw):
    service = plane(InMemoryRepository())
    service.automatic_capacity = Profile()
    agent = FakeAgent()
    controller = EyvanController(service.repository, service, agent_factory=lambda _: agent)
    controller._cycle_cache = _LeaderCycleCache()

    async def read_then_admit(snapshot):
        pools = await snapshot.list_capacity_pools()
        async with service.repository.transaction() as tx:
            await tx.put_user(USER)
            grant = rec.RoleGrantRecord(subject=BOB.subject, grant=BOB.grants[0], granted_by=ADMIN.subject)
            await tx.put_role_grant(grant)
            await tx.put_capacity_pool(POOL)
            await tx.put_workload(pending())
        return pools

    assert not await controller._cycle_list("capacity_pools", read_then_admit)
    assert (await controller.reconcile_capacity_pools_once())["launched"] == 1
    requesting = controller._mark_capacity_apply_requesting
    checked = []

    async def before_rpc(cmd, cell):
        current = await requesting(cmd, cell)
        checked.append(current.id)
        if withdraw:
            monkeypatch.setattr(service.automatic_capacity, "allows", lambda *_: False)
        return current

    monkeypatch.setattr(controller, "_mark_capacity_apply_requesting", before_rpc)
    await controller.dispatch_outbox_once()
    assert len(checked) == 1
    assert [cell_id for cell_id, _ in agent.capacity_requests] == ([] if withdraw else checked)


async def test_lost_provenance_cannot_be_used_for_direct_placement(svc):
    fields = ("automatic_org_id", "automatic_project_id", "automatic_policy_id")
    stripped = ready().model_copy(update=dict.fromkeys(fields))
    async with svc.repository.transaction() as tx:
        with pytest.raises(ConflictError):
            await svc._require_automatic_placement(tx, pending(resolved_pool_id=None), [stripped])


async def test_direct_creation_cannot_duplicate_ready_supply_or_bypass_lease_scheduler(svc):
    w = pending()
    async with svc.repository.transaction() as tx:
        await tx.put_cell(ready())
        await tx.put_workload(w)
    cold = POOL.make_cell("aaa", autoscale_request_workload_id=w.id)
    with pytest.raises(ConflictError):
        await svc.upsert_cell(ADMIN, cold, idempotency_key="excess")
    (decision,) = (await svc.schedule_once(ADMIN)).placements
    lease = svc._lease_from_proposal(w, decision.lease, ready(), rec.utcnow() + timedelta(hours=1), fencing_token="f")
    svc.scheduler = None
    with pytest.raises(ConflictError):
        await svc.create_lease(ADMIN, lease, idempotency_key="no-scheduler")


async def test_scoped_rest_discovery_and_estimate_never_return_foreign_supply(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    client = _client(team_mode=False)
    svc = client.app.state.service
    svc.automatic_capacity = Profile()
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(POOL)
    scope = {"org_id": "acme", "project_id": "r"}
    listing = client.get("/api/v1/capacity", params=scope, headers=DEV_ALICE)
    payload = scope | {"spec": pending().spec.model_dump(mode="json")}
    estimate = client.post("/api/v1/workloads/estimate", json=payload, headers=DEV_ALICE)
    assert listing.status_code == estimate.status_code == 200
    assert POOL.id not in listing.text and POOL.id not in estimate.text


async def test_scoped_discovery_and_estimates(svc):
    for scope in (SCOPE | {"org_id": "other"}, SCOPE | {"project_id": "other"}):
        assert not await svc.list_capacity(ADMIN, **scope)
        assert not await svc.list_submit_fleets(ADMIN, **scope)
        assert not (await svc.estimate_workload(ADMIN, **scope, spec=pending().spec)).candidates
    assert await svc.list_capacity(BOB, **SCOPE) == [POOL]
    async with svc.repository.transaction() as tx:
        await tx.put_user(USER.model_copy(update={"allowed_fleets": ()}))
    assert not await svc.list_capacity(BOB, **SCOPE)
    assert not (await svc.estimate_workload(BOB, **SCOPE, spec=pending().spec)).candidates


@pytest.mark.parametrize("reason", ["disabled", "withdrawn", "user", "role", "fleet", "policy", "proof", "cancel"])
async def test_restart_rechecks_authority_before_placement_lease_and_apply(svc, reason):
    w = pending()
    cold = POOL.make_cell("cold", autoscale_request_workload_id=w.id)
    async with svc.repository.transaction() as tx:
        await tx.put_cell(ready())
        await tx.put_workload(w)
    (decision,) = (await svc.schedule_once(ADMIN)).placements
    lease = svc._lease_from_proposal(w, decision.lease, ready(), rec.utcnow() + timedelta(hours=1), fencing_token="f")
    restarted = plane(svc.repository)
    restarted.automatic_capacity = Profile()
    async with svc.repository.transaction() as tx:
        if reason == "disabled":
            restarted.automatic_capacity = None
        elif reason == "withdrawn":
            await tx.put_capacity_pool(POOL.model_copy(update={"automatic_policy_id": "gone"}))
        elif reason == "user":
            await tx.put_user(USER.model_copy(update={"disabled": True}))
        elif reason == "role":
            await tx.put_user(USER.model_copy(update={"subject": "other", "email": "other@example.com"}))
            await tx.put_workload(w.model_copy(update={"created_by": "other"}))
        elif reason == "fleet":
            await tx.put_user(USER.model_copy(update={"allowed_fleets": ()}))
        elif reason == "policy":
            await tx.put_policy(rec.PolicyRecord(**SCOPE, updated_by="admin", allowed_providers=("aws",)))
        elif reason == "proof":
            await tx.put_workload(pending(resolved_pool_id=None, attempt=2))
    if reason == "cancel":
        await restarted.cancel_workload(ADMIN, w.id, idempotency_key="cancel")
    assert not (await restarted.schedule_once(ADMIN)).placements
    with pytest.raises(ConflictError):
        await restarted.create_lease(ADMIN, lease, idempotency_key="stale")
    with pytest.raises(ConflictError):
        await restarted.upsert_cell(ADMIN, cold, idempotency_key="stale")
    controller = EyvanController(svc.repository, restarted)
    async with svc.repository.transaction() as tx:
        with pytest.raises(CapacityApplySuperseded):
            await controller._require_current_pool_template(tx, cold)


@pytest.mark.parametrize("timing", ["before_dispatch", "before_reconcile", "before_rpc"])
async def test_cancelled_review_never_turns_into_manual_warm_supply(svc, monkeypatch, timing):
    pool = _tpu_pool("west/manual").model_copy(update={"capacity_class": rec.CapacityClass.SPOT})
    labels = {rec.POOL_LABEL: pool.id, rec.POOL_TEMPLATE_LABEL: pool.template_fingerprint}
    agent = FakeAgent()
    controller = EyvanController(svc.repository, svc, agent_factory=lambda _: agent)
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        await tx.put_workload(pending(labels=labels, resolved_pool_id=pool.id))
    assert (await controller.reconcile_capacity_pools_once())["launched"] == 1
    if timing == "before_rpc":
        requesting = controller._mark_capacity_apply_requesting

        async def cancel_before_rpc(cmd, cell):
            current = await requesting(cmd, cell)
            await svc.cancel_workload(ADMIN, "ok", idempotency_key="cancel-reviewed")
            await controller.reconcile_capacity_pools_once()
            return current

        monkeypatch.setattr(controller, "_mark_capacity_apply_requesting", cancel_before_rpc)
    else:
        await svc.cancel_workload(ADMIN, "ok", idempotency_key="cancel-reviewed")
    if timing == "before_reconcile":
        await controller.reconcile_capacity_pools_once()
    await controller.dispatch_outbox_once()
    for _ in range(3):
        await controller.reconcile_capacity_pools_once()
        await controller.dispatch_outbox_once()
    assert not agent.capacity_requests
    async with svc.repository.transaction() as tx:
        (cold,) = await tx.list_cells()
        assert cold.state is rec.CellState.DELETED
    await controller.close()


@pytest.mark.parametrize("cancel_first", [True, False], ids=["cancelled", "outprioritized"])
async def test_superseded_apply_does_not_strand_the_next_request(svc, cancel_first):
    pool = POOL.model_copy(update={"max_cells": 1})
    labels = {rec.POOL_LABEL: pool.id, rec.POOL_TEMPLATE_LABEL: pool.template_fingerprint}
    agent = FakeAgent()
    controller = EyvanController(svc.repository, svc, agent_factory=lambda _: agent)
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        await tx.put_workload(pending("first", labels=labels))
    assert (await controller.reconcile_capacity_pools_once())["launched"] == 1
    async with svc.repository.transaction() as tx:
        (cold,) = await tx.list_cells()
        assert cold.provider_phase is None and cold.autoscale_request_workload_id == "first"
    if cancel_first:
        await svc.cancel_workload(ADMIN, "first", idempotency_key="cancel-first")
    replacement = pending("next", labels=labels)
    priority = replacement.spec.model_copy(update={"priority_band": rec.PriorityBand.PRODUCTION})
    async with svc.repository.transaction() as tx:
        await tx.put_workload(replacement.model_copy(update={"spec": priority}))
    if not cancel_first:
        await controller.dispatch_outbox_once()
        assert not agent.capacity_requests
    # The old request must not be counted as reusable capacity or sent to the provider.
    for _ in range(5):
        await controller.reconcile_capacity_pools_once()
        await controller.dispatch_outbox_once()
        if agent.capacity_requests:
            break
    assert len(agent.capacity_requests) == 1
    replacement_id, _ = agent.capacity_requests[0]
    assert replacement_id != cold.id
    (decision,) = (await controller.reconcile_once()).placements
    assert decision.workload_id == "next" and decision.lease.cell_id == replacement_id
    if not cancel_first:
        async with svc.repository.transaction() as tx:
            assert (await tx.get_workload("first")).state is rec.WorkloadState.PENDING
    await controller.close()


async def test_zero_on_generic_then_launch_reuse_and_idle_drain(svc):
    controller = EyvanController(svc.repository, svc)
    async with svc.repository.transaction() as tx:
        await tx.put_workload(pending("generic", labels={}, resolved_pool_id=None))
        await tx.put_workload(pending("forged", resolved_pool_id=None))
    assert not (await controller.reconcile_capacity_pools_once())["launched"]
    async with svc.repository.transaction() as tx:
        await tx.put_workload(pending())
    assert (await controller.reconcile_capacity_pools_once())["launched"] == 1
    async with svc.repository.transaction() as tx:
        (cell,) = await tx.list_cells()
        assert cell.autoscale_request_workload_id == "ok"
        await controller._require_current_pool_template(tx, cell)
        await tx.put_cell(cell.model_copy(update={"state": rec.CellState.READY}))
        await tx.put_workload(pending("next"))
    await svc.cancel_workload(ADMIN, "ok", idempotency_key="cancel")
    assert await controller.reconcile_capacity_pools_once() == {"launched": 0, "drained": 0, "deleted": 0}
    (decision,) = (await svc.schedule_once(ADMIN)).placements
    assert decision.workload_id == "next" and decision.lease.cell_id == cell.id
    await svc.cancel_workload(ADMIN, "next", idempotency_key="cancel-next")
    svc.automatic_capacity = None
    assert (await controller.reconcile_capacity_pools_once())["drained"] == 1


async def test_operator_disable_does_not_make_capacity_public(svc):
    disabled, _ = await svc.disable_capacity_pool(ADMIN, POOL.id, idempotency_key="disable")
    assert not disabled.enabled and disabled.automatic_project_id == "research"
    with pytest.raises(ConflictError):
        await svc.upsert_capacity_pool(ADMIN, POOL, idempotency_key="enable")
    with pytest.raises(ConflictError):
        await svc.apply_fleet(ADMIN, "west", [_tpu_pool(POOL.id)], idempotency_key="replace")
    assert await svc.get_capacity_pool(ADMIN, pool_id=POOL.id) == disabled


@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize("operation", ["apply", "upsert"])
async def test_manual_declaration_cannot_join_or_implicitly_disable_automatic_fleet(svc, disabled, operation):
    original = POOL
    if disabled:
        original, _ = await svc.disable_capacity_pool(ADMIN, POOL.id, idempotency_key="disable")
    other = _tpu_pool("west/manual")
    with pytest.raises(ConflictError):
        if operation == "apply":
            await svc.apply_fleet(ADMIN, POOL.fleet_name, [other], idempotency_key="manual")
        else:
            await svc.upsert_capacity_pool(ADMIN, other, idempotency_key="manual")
    async with svc.repository.transaction() as tx:
        assert await tx.list_capacity_pools() == [original]
        assert not await tx.list_events(entity_type="fleet")


@pytest.mark.parametrize("operation", ["apply", "upsert"])
async def test_manual_declaration_locks_fleet_and_missing_pool_ids_before_membership_read(monkeypatch, operation):
    service = plane(InMemoryRepository())
    session = service.repository.session_type
    get_key, list_pools = session.get_idempotency, session.list_capacity_pools
    seen = []

    async def record_lock(tx, scope, op, key):
        if scope == "fleet" and op.endswith(".identifier"):
            seen.append((op, key))
        return await get_key(tx, scope, op, key)

    async def record_read(tx, **kwargs):
        seen.append("read")
        return await list_pools(tx, **kwargs)

    monkeypatch.setattr(session, "get_idempotency", record_lock)
    monkeypatch.setattr(session, "list_capacity_pools", record_read)
    pools = [_tpu_pool("west/b"), _tpu_pool("west/a")]
    if operation == "apply":
        await service.apply_fleet(ADMIN, "west", pools, idempotency_key="manual")
    else:
        pools = pools[:1]
        await service.upsert_capacity_pool(ADMIN, pools[0], idempotency_key="manual")
    expected = [("fleet.identifier", "west")]
    expected.extend(("capacity_pool.identifier", pid) for pid in sorted(p.id for p in pools))
    assert seen[: len(expected) + 1] == [*expected, "read"]


async def test_revoked_owner_releases_warm_supply_even_outside_team_mode(svc):
    svc.governance_enabled = False
    async with svc.repository.transaction() as tx:
        await tx.put_workload(pending("revoked", created_by="gone"))
        await tx.put_workload(pending("next"))
        await tx.put_cell(ready().model_copy(update={"autoscale_request_workload_id": "revoked"}))
    controller = EyvanController(svc.repository, svc)
    assert not (await controller.reconcile_capacity_pools_once())["launched"]
    (decision,) = (await controller.reconcile_once()).placements
    assert decision.workload_id == "next" and decision.lease.cell_id == "warm"
    svc.automatic_capacity = None
    assert not (await controller.reconcile_capacity_pools_once())["drained"]
    async with svc.repository.transaction() as tx:
        assert (await tx.get_cell("warm")).state is rec.CellState.READY
