# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generic workload operations cannot override a reviewed serving decision."""

from datetime import timedelta

import pytest
from test_inference_controller import _mark_workload_serving
from test_mcp_deployments import SCOPE, _approve, _create
from test_mcp_deployments import serving as serving
from test_mcp_server import ADMIN, HELLO, _call

from eyvan import records as rec
from eyvan.server.service._control_plane.shared import STUCK_CANCEL_AFTER_S
from eyvan.server.service.errors import ConflictError
from eyvan.server.service.services import ServicePolicy, service_metadata

pytestmark = pytest.mark.anyio
ROOT = rec.Principal(subject="root", grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def reviewed(serving):
    http, token, spec = serving
    did = _create(http, token, _approve(http, spec))["deployment_id"]
    http.cookies.clear()
    svc = http.app.state.service
    replica = await svc.spawn_inference_replica(did)
    async with svc.repository.transaction() as tx:
        child = await tx.get_workload(replica.replica_id)
        coord = await tx.get_workload(child.parent_workload_id)
    return http, token, svc, coord, child


@pytest.mark.parametrize("target", ["coordinator", "replica"])
@pytest.mark.parametrize("action", ["checkpoint", "retry", "cancel", "reclaim"])
async def test_rest_and_mcp_workload_mutations_require_deployment_review(reviewed, target, action):
    http, token, svc, coord, child = reviewed
    wl = coord if target == "coordinator" else child
    if action == "reclaim":
        path = f"/api/v1/team/workloads/{wl.id}/reclaim"
        response = http.post(path, headers=ADMIN | {"Idempotency-Key": action}, json={"reason": "free capacity"})
    else:
        path = f"/api/v1/workloads/{wl.id}/{action}"
        response = http.post(path, headers=token | {"Idempotency-Key": action})
    assert response.status_code == 409 and "reviewed" in response.text
    if action != "reclaim":
        args = {"workload_id": wl.id, "idempotency_key": f"tool-{action}"}
        if action == "cancel":
            args["cascade"] = False
        else:
            args.update(expected_generation=wl.generation, confirm=True)
            if action == "retry":
                args["mode"] = "fresh"
        failed, detail = _call(http, f"{action}_workload", args, headers=token)
        assert failed and detail["status"] == 409 and "reviewed" in detail["error"]
    assert await svc.get_workload(ROOT, coord.id) == coord
    assert await svc.get_workload(ROOT, child.id) == child


async def test_no_direct_children_even_with_child_capability(reviewed):
    http, token, svc, coord, child = reviewed
    for parent in (coord, child):
        args = {"spec": HELLO, "parent_workload_id": parent.id}
        failed, detail = _call(http, "submit_workload", args, headers=token)
        assert failed and detail["status"] == 409 and "reviewed" in detail["error"]
        response = http.post("/api/v1/workloads", headers=token | {"Idempotency-Key": parent.id}, json=SCOPE | args)
        assert response.status_code == 409 and "reviewed" in response.text
    capable = child.model_copy(update={"spec": child.spec.model_copy(update={"can_submit_children": True})})
    async with svc.repository.transaction() as tx:
        await tx.put_workload(capable)
    with pytest.raises(ConflictError, match="reviewed"):
        await svc.submit_child_workload(
            parent=capable, spec=rec.WorkloadDefinition.model_validate(HELLO), idempotency_key="sub"
        )
    async with svc.repository.transaction() as tx:
        assert await tx.list_child_workloads(coord.id) == [capable]
        assert not await tx.list_child_workloads(child.id)


async def test_replica_link_blocks_an_ancestor_cascade_atomically(reviewed):
    _, _, svc, _, child = reviewed
    # Even if the parent pointer diverges, the replica record still belongs to the deployment.
    ordinary, _ = await svc.submit_workload(ROOT, **SCOPE, spec=child.spec, idempotency_key="copied-metadata")
    clean = child.spec.model_copy(update={"metadata": {}})
    moved = child.model_copy(update={"parent_workload_id": ordinary.id, "spec": clean})
    async with svc.repository.transaction() as tx:
        await tx.put_workload(moved)
    with pytest.raises(ConflictError, match="reviewed"):
        await svc.cancel_workload(ROOT, ordinary.id, idempotency_key="cascade")
    assert await svc.get_workload(ROOT, ordinary.id) == ordinary
    assert await svc.get_workload(ROOT, child.id) == moved
    cancelled, _ = await svc.cancel_workload(ROOT, ordinary.id, idempotency_key="only-parent", cascade=False)
    assert cancelled.state is rec.WorkloadState.CANCELLED


async def test_controller_cancellation_and_pruned_replica_retry(reviewed):
    _, _, svc, _, child = reviewed
    async with svc.repository.transaction() as tx:
        cancelled = await svc._cancel_one(tx, ROOT, child, "inference_deployment.replica_cancelled")
        assert cancelled.state is rec.WorkloadState.CANCELLED
        await tx.delete_inference_replica(child.id)
        # A retained child with retry budget must stay protected even after replica history pruning.
        spec = child.spec.model_copy(update={"metadata": {}, "max_retries": 1})
        await tx.put_workload(cancelled.model_copy(update={"spec": spec}))
    with pytest.raises(ConflictError, match="reviewed"):
        await svc.retry_workload(ROOT, child.id, idempotency_key="retry")


@pytest.mark.parametrize("recovery", ["preemption", "force-finalize"])
async def test_running_replica_rejects_reclaim_but_allows_system_recovery(reviewed, recovery):
    _, _, svc, _, child = reviewed
    await _mark_workload_serving(svc.repository, child.id, "http://worker.invalid", "cell-a")
    async with svc.repository.transaction() as tx:
        running = (await tx.get_workload(child.id)).model_copy(update={"remote_id": "job"})
        await tx.put_workload(running)
    with pytest.raises(ConflictError, match="reviewed"):
        await svc.reclaim_workload(ROOT, child.id, idempotency_key="reclaim", reason="free capacity")
    async with svc.repository.transaction() as tx:
        assert await tx.get_workload(child.id) == running
        assert (await tx.get_lease(running.lease_id)).state is rec.LeaseState.ACTIVE
        if recovery == "force-finalize":
            await svc._cancel_one(tx, ROOT, running, "inference_replica.retired")
    if recovery == "preemption":
        resumed, _, _ = await svc.settle_preempted_workload(ROOT, child.id, provider_preempted=True)
        assert resumed.state is rec.WorkloadState.PENDING and resumed.generation == child.generation + 1
    else:
        later = rec.utcnow() + timedelta(seconds=STUCK_CANCEL_AFTER_S + 1)
        settled, _ = await svc.force_finalize_stuck_workload(
            ROOT, child.id, reason="stuck", idempotency_key="finalize", now=later
        )
        assert settled.state is rec.WorkloadState.CANCELLED


async def test_generic_service_mutations_cannot_replace_reviewed_lifecycle(reviewed):
    _, _, svc, coord, child = reviewed
    policy = service_metadata(ServicePolicy(replicas=1, revision="v1"))
    async with svc.repository.transaction() as tx:
        await tx.put_workload(coord.model_copy(update={"spec": coord.spec.model_copy(update={"metadata": policy})}))
    observed = rec.ServiceObservation(
        live_replicas=1, healthy_replicas=0, unhealthy_replicas=0, unknown_replicas=1, loaded_replicas=0
    )
    options = dict(service_id=coord.id, expected_generation=1, reason="repair", observed=observed)
    with pytest.raises(ConflictError, match="reviewed"):
        await svc.scale_service(ROOT, **options, from_replicas=1, to_replicas=2)
    with pytest.raises(ConflictError, match="reviewed"):
        await svc.replace_service_replica(ROOT, **options, replica_id=child.id)
    assert not await svc.service_decisions(ROOT, coord.id)


async def test_unreviewed_inference_workloads_keep_generic_operations(reviewed):
    _, _, svc, coord, child = reviewed
    async with svc.repository.transaction() as tx:
        dep = await tx.get_inference_deployment_by_coordinator_workload(coord.id)
        await tx.put_inference_deployment(dep.model_copy(update={"reviewed_hourly_limit": None}))
    extra, _ = await svc.submit_workload(
        ROOT, **SCOPE, parent_workload_id=coord.id, spec=child.spec, idempotency_key="new"
    )
    await svc.cancel_workload(ROOT, coord.id, idempotency_key="normal")
    for wl in (coord, child, extra):
        assert (await svc.get_workload(ROOT, wl.id)).state is rec.WorkloadState.CANCELLED
