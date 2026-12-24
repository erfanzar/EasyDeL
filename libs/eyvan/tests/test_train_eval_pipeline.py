# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exercise the isolated training output gate without a worker, cloud or model download."""

import asyncio
import hashlib
import json
from datetime import timedelta
from unittest.mock import AsyncMock, Mock

import pytest
from test_eval_kickoff_api import SHA_MAIN, _auth, _build_env, _extract_yaml_from_command, _serve_config, _TestVerifier
from test_mcp_workflows import CONFIRMED, SCOPE, _jobs, _tool, _training
from test_workflow_service_and_api import _sft_config

from eyvan.artifacts.managed import LocalManagedArtifactStore, result_uri
from eyvan.capacity.drivers.base import CapacityProviderFailureCode
from eyvan.records import BudgetRecord, CapacityClass, CellState, LeaseState, WorkloadState, utcnow
from eyvan.server.controller import EyvanController
from eyvan.server.service.control_plane import ControlPlaneService
from eyvan.server.service.errors import ConflictError
from eyvan.server.service.scheduling import CoreSchedulingService

DIGEST = "b" * 64
MODEL = f"gs://team-bucket/sealed/{DIGEST}"


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    client, service, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    service.scheduler = CoreSchedulingService()
    service.artifact_store = LocalManagedArtifactStore(tmp_path / "outputs")
    source = _training(client)
    launched = _tool(client, "launch_workflow", {**CONFIRMED, "workflow_id": source, "revision": 1})
    wid = launched["workload_id"]
    response = client.post(
        "/api/v1/workflows",
        headers=_auth("bob"),
        json={
            **SCOPE,
            "name": "reviewed-inference",
            "elarge_config": {**_serve_config(), "model": {"name_or_path": MODEL}},
            "runtime": {"install_mode": "preinstalled"},
            "hardware": {"fleet": "main", "shape": "v5p-16", "estimated_duration_seconds": 3600},
        },
    )
    assert response.status_code == 201, response.text
    manifest = {
        "version": 2,
        **SCOPE,
        "workload_id": wid,
        "launch_id": launched["launch_id"],
        "generation": 1,
        "attempt": 1,
        "owner": "bob",
        "checkpoint_sha256": DIGEST,
        "model_uri_sha256": hashlib.sha256(MODEL.encode()).hexdigest(),
    }
    args = {
        "confirm": True,
        "idempotency_key": "eval-approval",
        "spec": {
            "inference_workflow_id": response.json()["workflow"]["id"],
            "inference_version": 1,
            "benchmarks": ["aime25"],
            "training_output": {
                "workload_id": wid,
                "generation": 1,
                "manifest_sha256": "0" * 64,
                "max_estimated_cost_usd": 40,
                "max_retries": 1,
            },
        },
    }

    async def publish(*, state=WorkloadState.SUCCEEDED, spot=True, available=True, budget=100.0, **changes):
        async with service.repository.transaction() as tx:
            parent = await tx.get_workload(wid)
            await tx.put_workload(parent.model_copy(update={"state": state, "checkpoint_uri": MODEL}))
            (pool,) = await tx.list_capacity_pools()
            if spot:
                await tx.put_capacity_pool(pool.model_copy(update={"capacity_class": CapacityClass.SPOT}))
            await tx.put_budget(BudgetRecord(**SCOPE, limit=budget, updated_by="admin"))
        if available:
            # Simulate the trusted publisher, never a tracker row, project member or an RPC field.
            manifest["evaluation"] = {
                "inference_workflow_id": response.json()["workflow"]["id"],
                "inference_version": 1,
                "benchmarks": ["aime25"],
                "max_estimated_cost_usd": 40,
                "max_retries": args["spec"]["training_output"]["max_retries"],
                "expires_at_epoch_s": int((utcnow() + timedelta(hours=4)).timestamp()),
            }
            artifact = await service.upload_managed_artifact(
                **SCOPE, uri=result_uri(f"trained-{wid}-g1"), payload=json.dumps(manifest | changes).encode()
            )
            args["spec"]["training_output"]["manifest_sha256"] = artifact.sha256

    return client, service, args, publish


def test_isolated_approval_uses_exact_output_once_and_never_promotes_training_to_serving(pipeline):
    client, service, args, publish = pipeline
    asyncio.run(publish())
    _tool(client, "start_evaluation", args, error=503)  # disabled on ordinary planes
    service.training_handoff_enabled = True
    receipt = _tool(client, "start_evaluation", args)
    assert not receipt["replayed"]
    assert _tool(client, "start_evaluation", args) == {**receipt, "replayed": True}
    # A new service/client and a different transport key cannot start the same approved work twice.
    replacement = ControlPlaneService(
        service.repository, artifact_store=service.artifact_store, training_handoff_enabled=True
    )
    resubmitted = asyncio.run(
        replacement.kickoff_evaluation(
            _principal(), **SCOPE, **args["spec"], idempotency_key="second-transport", require_latest=True
        )
    )
    assert resubmitted[-1] and resubmitted[0].id == receipt["workload_id"]
    assert len(_jobs(client)) == 2
    job = next(item for item in _jobs(client) if item["id"] == receipt["workload_id"])
    spec = job["spec"]
    assert spec["metadata"]["eyvan.training_workload_id"] == args["spec"]["training_output"]["workload_id"]
    assert spec["capacity_class"] == "spot" and spec["max_retries"] == 1
    assert spec["max_failure_retries"] == 0 and spec["max_preemption_retries"] == 1
    config = _extract_yaml_from_command(spec["execution"]["command"])
    assert config["model"]["name_or_path"] == MODEL
    assert [list(action) for action in config["actions"]] == [["eval"]]
    assert "trainer" not in config and _sft_config()["model"]["name_or_path"] not in str(config)
    assert "gs://" not in str(receipt)
    changed = {**args["spec"], "benchmarks": ["gpqa_diamond"]}
    _tool(client, "start_evaluation", {**args, "spec": changed}, error=409)
    assert len(_jobs(client)) == 2


def _principal():
    return _TestVerifier._PRINCIPALS["bob"]


@pytest.mark.parametrize("via_mcp", [False, True])
def test_publisher_must_authorize_first_evaluation_not_just_seal_the_model(pipeline, via_mcp):
    client, service, args, publish = pipeline
    service.training_handoff_enabled = True
    asyncio.run(publish())
    args["spec"]["training_output"]["max_estimated_cost_usd"] = 400
    if via_mcp:
        _tool(client, "start_evaluation", args, error=409)
    else:
        response = client.post(
            "/api/v1/workflows/eval-kickoff",
            headers={**_auth("bob"), "Idempotency-Key": "changed-first-approval"},
            json={**SCOPE, **args["spec"]},
        )
        assert response.status_code == 409, response.text
    assert len(_jobs(client)) == 1


def test_approval_expires_before_commit_and_cannot_be_extended_by_caller(pipeline, monkeypatch):
    client, service, args, publish = pipeline
    service.training_handoff_enabled = True
    asyncio.run(publish())
    original = service._wf_render_plan

    async def delayed(*inner, **kw):
        monkeypatch.setattr("eyvan.server.service._control_plane.shared.utcnow", lambda: utcnow() + timedelta(days=1))
        return await original(*inner, **kw)

    monkeypatch.setattr(service, "_wf_render_plan", delayed)
    _tool(client, "start_evaluation", args, error=409)
    args["spec"]["training_output"]["expires_at_epoch_s"] = int((utcnow() + timedelta(days=2)).timestamp())
    _tool(client, "start_evaluation", args, error=400)
    assert len(_jobs(client)) == 1


@pytest.mark.parametrize("change", [{"benchmarks": ["gpqa_diamond"]}, {"eval_options": {"k": 2}}, {"pods": 1}])
def test_approval_is_not_a_blank_check_for_another_evaluation(pipeline, change):
    client, service, args, publish = pipeline
    service.training_handoff_enabled = True
    asyncio.run(publish())
    args["spec"].update(change)
    _tool(client, "start_evaluation", args, error=409)
    assert len(_jobs(client)) == 1


def test_output_identity_survives_transport_retention_and_inference_rename(pipeline):
    client, service, args, _ = pipeline
    _, _, wid = _queued(pipeline)

    async def expire_receipts_and_rename():
        async with service.repository.transaction() as tx:
            assert await tx.prune_idempotency(before=utcnow() + timedelta(days=31)) > 0
            wf = await tx.get_workflow(args["spec"]["inference_workflow_id"])
            await tx.put_workflow(wf.model_copy(update={"name": "renamed"}))

    asyncio.run(expire_receipts_and_rename())
    replay = _tool(client, "start_evaluation", {**args, "idempotency_key": "after-retention"})
    assert replay["replayed"] and replay["workload_id"] == wid
    assert len(_jobs(client)) == 2


@pytest.mark.parametrize("change", [{"max_estimated_cost_usd": 41}, {"max_retries": 0}])
def test_new_transport_key_cannot_reset_evaluation_allowance(pipeline, change):
    client, _, args, _ = pipeline
    _queued(pipeline)
    args["spec"]["training_output"].update(change)
    _tool(client, "start_evaluation", {**args, "idempotency_key": "another-key"}, error=409)
    assert len(_jobs(client)) == 2


@pytest.mark.parametrize("override", [{"python_executable": "/bin/true"}, {"python_imports": ("custom",)}])
def test_approved_evaluation_requires_qualified_runtime(pipeline, override):
    client, service, args, publish = pipeline
    service.training_handoff_enabled = True

    async def setup():
        await publish()
        async with service.repository.transaction() as tx:
            rev = await tx.get_workflow_revision(args["spec"]["inference_workflow_id"], 1)
            await tx.put_workflow_revision(rev.model_copy(update={"runtime": rev.runtime.model_copy(update=override)}))

    asyncio.run(setup())
    _tool(client, "start_evaluation", args, error=409)
    assert len(_jobs(client)) == 1


@pytest.mark.parametrize(
    ("publish_kw", "status"),
    [
        ({"available": False}, 404),
        ({"version": 1}, 409),
        ({"evaluation": None}, 409),
        ({"owner": "alice"}, 404),
        ({"project_id": "other"}, 404),
        ({"state": WorkloadState.CANCELLED}, 409),
        ({"state": WorkloadState.RUNNING}, 409),
        ({"generation": 2}, 409),
        ({"attempt": 2}, 409),
        ({"launch_id": "previous"}, 409),
        ({"model_uri_sha256": "f" * 64}, 409),
        ({"checkpoint_sha256": "d" * 64}, 409),
        ({"spot": False}, 409),
        ({"budget": 0}, 409),
    ],
)
def test_no_evaluation_without_matching_owned_output_and_available_spot_budget(pipeline, publish_kw, status):
    client, service, args, publish = pipeline
    service.training_handoff_enabled = True
    asyncio.run(publish(**publish_kw))
    error = _tool(client, "start_evaluation", args, error=status)
    assert MODEL not in str(error)
    assert len(_jobs(client)) == 1


def test_manifest_change_and_overspend_are_not_silently_accepted(pipeline):
    client, service, args, publish = pipeline
    service.training_handoff_enabled = True
    asyncio.run(publish())
    for change in ({"manifest_sha256": "c" * 64}, {"max_estimated_cost_usd": 20}, {"generation": 2}):
        spec = {**args["spec"], "training_output": args["spec"]["training_output"] | change}
        _tool(client, "start_evaluation", {**args, "spec": spec}, error=409)
    assert len(_jobs(client)) == 1


def _queued(pipeline):
    client, service, args, publish = pipeline
    service.training_handoff_enabled = True
    asyncio.run(publish())
    evaluation = _tool(client, "start_evaluation", args)["workload_id"]
    return service, args["spec"]["training_output"]["workload_id"], evaluation


async def _lease(service, evaluation, *, tpu_unit_price=None, state=LeaseState.ACTIVE):
    async with service.repository.transaction() as tx:
        (pool,) = await tx.list_capacity_pools()
        wl = await tx.get_workload(evaluation)
        cell = pool.make_cell(f"cell-{wl.generation}").model_copy(update={"state": CellState.READY})
        if tpu_unit_price is not None:
            cell = cell.model_copy(update={"unit_prices": {"tpu": tpu_unit_price}})
        await tx.put_cell(cell)
    plan = await service.schedule_once(_TestVerifier._PRINCIPALS["fleet_admin"])
    assert len(plan.placements) == 1, plan.infeasibilities
    (placement,) = plan.placements
    assert placement.workload_id == evaluation and placement.lease.cell_id == cell.id
    await EyvanController(service.repository, service)._commit_placement(placement)
    # Admission only creates pending leases. Loss and cleanup scenarios start
    # after the worker has acknowledged dispatch, unlike the expiry scenarios.
    async with service.repository.transaction() as tx:
        lease = await tx.get_lease(placement.lease.lease_id)
        assert lease.state is LeaseState.PENDING
        if state is LeaseState.ACTIVE:
            lease = lease.model_copy(update={"state": LeaseState.ACTIVE})
            await tx.put_lease(lease)
    return lease, cell


@pytest.mark.parametrize("provider_first", [True, False])
def test_spot_loss_retries_only_eval_and_charges_one_shared_retry_budget(pipeline, provider_first):
    service, parent, evaluation = _queued(pipeline)

    async def lose_twice():
        controller = EyvanController(service.repository, service)
        for i, provider in enumerate((provider_first, not provider_first)):
            lease, cell = await _lease(service, evaluation)
            async with service.repository.transaction() as tx:
                lost = cell.model_copy(
                    update={
                        "state": CellState.UNAVAILABLE,
                        "provider_failure_code": CapacityProviderFailureCode.PREEMPTED if provider else None,
                    }
                )
                await tx.put_cell(lost)
                wl = (await tx.get_workload(evaluation)).model_copy(update={"state": WorkloadState.RUNNING})
                await tx.put_workload(wl)
            await controller._recover_lost_workload(wl, lease, "lost Spot cell", lost_cell=lost)
            async with service.repository.transaction() as tx:
                source = await tx.get_workload(parent)
                assert (source.state, source.attempt, source.checkpoint_uri) == (WorkloadState.SUCCEEDED, 1, MODEL)
                job = await tx.get_workload(evaluation)
                assert job.attempt == job.generation == 2
                assert job.state is (WorkloadState.FAILED if i else WorkloadState.PENDING)
                assert (await tx.get_lease(lease.id)).state is LeaseState.RELEASED
                refs = await tx.list_artifact_references(**SCOPE, workload_id=evaluation, active_only=True)
                assert len(refs) == (0 if i else 1)
        with pytest.raises(ConflictError):
            await service.retry_workload(_principal(), evaluation, mode="fresh", idempotency_key="retry")

    asyncio.run(lose_twice())


@pytest.mark.parametrize("delay", ["factory", "executor"])
@pytest.mark.parametrize("replay", [False, True])
def test_evaluation_expiring_at_submit_never_reaches_worker(pipeline, monkeypatch, delay, replay):
    service, _, evaluation = _queued(pipeline)

    async def dispatch():
        controller = EyvanController(service.repository, service)
        lease, _ = await _lease(service, evaluation, state=LeaseState.PENDING)
        monkeypatch.setattr(controller, "_refuse_stale_cell_builds", AsyncMock())
        agent = Mock()
        agent.submit.side_effect = TimeoutError("lost admission response")
        monkeypatch.setattr(controller, "_agent_factory", lambda cell: agent)
        if replay:
            await controller.dispatch_outbox_once()
            agent.submit.assert_called_once()
            agent.reset_mock()
            async with service.repository.transaction() as tx:
                reservation = (await tx.get_workload(evaluation)).dispatch_reservation
                cmd = await tx.get_outbox(reservation.outbox_id)
                await tx.put_outbox(cmd.model_copy(update={"available_at": utcnow() - timedelta(seconds=1)}))

        now = utcnow()
        late = now + timedelta(days=1)
        monkeypatch.setattr("eyvan.server.controller.workload_commands.utcnow", lambda: now)
        to_thread = asyncio.to_thread

        async def queued(fn, *args, **kwargs):
            def start():
                nonlocal now
                now = late
                return fn(*args, **kwargs)

            return await to_thread(start)

        def factory(cell):
            nonlocal now
            if delay == "factory":
                now = late
            else:
                monkeypatch.setattr(asyncio, "to_thread", queued)
            return agent

        monkeypatch.setattr(controller, "_agent_factory", factory)
        await controller.dispatch_outbox_once()
        assert now == late
        agent.submit.assert_not_called()
        async with service.repository.transaction() as tx:
            job = await tx.get_workload(evaluation)
            assert job.remote_id is None
            if replay:
                assert job.state is WorkloadState.LEASED
                assert job.dispatch_reservation.outbox_id == reservation.outbox_id
                assert (await tx.get_lease(lease.id)).state is LeaseState.PENDING
            else:
                assert job.state is WorkloadState.FAILED and "expired" in job.failure_reason
                assert job.dispatch_reservation is None
                assert (await tx.get_lease(lease.id)).state is LeaseState.RELEASED

    asyncio.run(dispatch())


def test_lease_price_change_rejected_before_dispatch(pipeline):
    service, _, evaluation = _queued(pipeline)
    # Eight TPUs at $6 for an hour exceed the $40 approval, not the $100 project budget.
    with pytest.raises(ConflictError, match="exceed the approved evaluation estimate"):
        asyncio.run(_lease(service, evaluation, tpu_unit_price=6.0))


@pytest.mark.parametrize("leased", [False, True])
def test_expired_evaluation_cannot_acquire_capacity_or_launch_a_worker(pipeline, monkeypatch, leased):
    client, _, args, _ = pipeline
    service, parent, evaluation = _queued(pipeline)

    async def expire():
        controller = EyvanController(service.repository, service)
        if leased:
            await _lease(service, evaluation, state=LeaseState.PENDING)
        late = utcnow() + timedelta(days=1)
        if leased:
            # Only the grant has expired, not the controller's fresh outbox claim.
            monkeypatch.setattr("eyvan.server.controller.workload_commands.utcnow", lambda: late)
            await controller.dispatch_outbox_once()
        else:
            monkeypatch.setattr("eyvan.server.controller.settlement.utcnow", lambda: late)
            monkeypatch.setattr("eyvan.server.service._control_plane.shared.utcnow", lambda: late)
            with pytest.raises(ConflictError, match="expired"):
                await _lease(service, evaluation)
            assert await controller.expire_training_evaluations_once() == 1
            assert await controller.expire_training_evaluations_once() == 0
        async with service.repository.transaction() as tx:
            job = await tx.get_workload(evaluation)
            assert job.state is WorkloadState.FAILED and "expired" in job.failure_reason
            assert job.remote_id is None and job.dispatch_reservation is None
            assert (await tx.get_workload(parent)).state is WorkloadState.SUCCEEDED
            assert not await tx.list_artifact_references(**SCOPE, workload_id=evaluation, active_only=True)
            assert all(ls.state is LeaseState.RELEASED for ls in await tx.list_leases(workload_id=evaluation))

    asyncio.run(expire())
    replay = _tool(client, "start_evaluation", args)
    assert replay["replayed"] and replay["workload_id"] == evaluation


@pytest.mark.parametrize("recycle", [False, True])
def test_administrative_requeue_cannot_bypass_zero_approved_retries(pipeline, recycle):
    pipeline[2]["spec"]["training_output"]["max_retries"] = 0
    service, _, evaluation = _queued(pipeline)

    async def interrupt():
        lease, _ = await _lease(service, evaluation)
        admin = _TestVerifier._PRINCIPALS["fleet_admin"]
        async with service.repository.transaction() as tx:
            wl = await tx.get_workload(evaluation)
            await tx.put_workload(wl.model_copy(update={"state": WorkloadState.RUNNING}))
        finished, settled, _ = await service.settle_preempted_workload(admin, evaluation, recycle=recycle)
        assert finished.state is WorkloadState.FAILED and finished.attempt == 1
        assert settled.id == lease.id and settled.state is LeaseState.RELEASED
        async with service.repository.transaction() as tx:
            assert not await tx.list_artifact_references(**SCOPE, workload_id=evaluation, active_only=True)

    asyncio.run(interrupt())


def test_cancel_releases_only_eval_and_orphan_cleanup_failure_is_reconcilable(pipeline, monkeypatch, caplog):
    service, parent, evaluation = _queued(pipeline)

    async def reconcile():
        controller = EyvanController(service.repository, service)
        lease, _ = await _lease(service, evaluation)
        admin = _TestVerifier._PRINCIPALS["fleet_admin"]
        await service.cancel_workload(_principal(), evaluation, idempotency_key="cancel-eval")
        await service.settle_terminal_workload(admin, evaluation, WorkloadState.CANCELLED)
        async with service.repository.transaction() as tx:
            assert not await tx.list_artifact_references(**SCOPE, workload_id=evaluation, active_only=True)
            # Simulate a leftover lease from a crashed previous attempt, not a second training resource.
            orphan = lease.model_copy(update={"id": "orphan", "updated_at": utcnow() - timedelta(days=1)})
            await tx.put_lease(orphan)

        async def fail_once(*args, **kwargs):
            raise ConflictError("transient cleanup conflict")

        with monkeypatch.context() as patch:
            patch.setattr(service, "settle_orphaned_lease", fail_once)
            assert await controller.settle_orphaned_leases_once() == 0
            assert "orphan sweep could not settle lease orphan" in caplog.text
        assert await controller.settle_orphaned_leases_once() == 1
        assert await controller.settle_orphaned_leases_once() == 0
        async with service.repository.transaction() as tx:
            assert (await tx.get_workload(parent)).checkpoint_uri == MODEL
            assert (await tx.get_workload(evaluation)).state is WorkloadState.CANCELLED
            assert (await tx.get_lease("orphan")).state is LeaseState.RELEASED
            assert [e.action for e in await tx.list_events(entity_type="lease", entity_id="orphan")] == ["lease.settled"]
            assert len(await tx.list_managed_artifacts(**SCOPE)) == 1

    asyncio.run(reconcile())
