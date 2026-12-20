# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checkpoint ranks follow the writing dispatch, not mutable cell observations."""

from __future__ import annotations

import hashlib

import pytest

from eyvan.config import EyvanSettings
from eyvan.records import (
    ApplicationRestoreReport,
    CellRecord,
    CellState,
    LeaseState,
    OutboxState,
    PriorityBand,
    ResourceVector,
    TpuChipRequest,
    WorkloadRecord,
    WorkloadState,
)
from eyvan.server.controller import EyvanController
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service.restore_evidence import summarize_restore
from eyvan.server.service.scheduling import CoreSchedulingService
from tests.test_attempt_topology import topology_repository as topology_repository
from tests.test_reclaim import ADMIN, OPERATOR, FakeAgent, _spec, _workload
from tests.test_tpu_chip_sharing import _plane, _pool, _submit

_URI = "gs://checkpoints/job/step-5"


async def _start(widths: tuple[int, ...], *, initial_uri: str | None = None, shape: str | None = "v6e-8"):
    repo = InMemoryRepository()
    service = ControlPlaneService(repo, scheduler=CoreSchedulingService())
    agent = FakeAgent()
    controller = EyvanController(repo, service, settings=EyvanSettings(), agent_factory=lambda _cell: agent)
    job, _ = await service.submit_workload(
        OPERATOR,
        org_id="acme",
        project_id="research",
        spec=_spec(checkpointable=True, cell_group_count=len(widths)).model_copy(update={"max_failure_retries": 2}),
        idempotency_key="train",
    )
    async with repo.transaction() as tx:
        if initial_uri:
            await tx.put_workload(job.model_copy(update={"checkpoint_uri": initial_uri}))
        for i, width in enumerate(widths):
            await tx.put_cell(
                CellRecord(
                    id=f"source-{i}",
                    provider="local",
                    region="local",
                    state=CellState.READY,
                    capacity=ResourceVector(tpu=8),
                    allocatable=ResourceVector(tpu=8),
                    accelerator_type=shape,
                    runtime_process_count=width,
                    endpoint="http://agent:8090",
                )
            )
    await controller.reconcile_once()
    assert await controller.dispatch_outbox_once() == 1
    assert len(agent.submissions + agent.gang_submissions) == 1
    return controller, agent, job.id


async def _replace(controller, widths: tuple[int, ...], *, shape: str | None = "v6e-8") -> None:
    async with controller.repository.transaction() as tx:
        for i, width in enumerate(widths):
            source = await tx.get_cell(f"source-{i}")
            # Even the original cells now report the new shape. Reconstructing
            # the writer from the fleet at settlement would accept this retry.
            changed = source.model_copy(update={"runtime_process_count": width, "accelerator_type": shape})
            await tx.put_cell(changed.model_copy(update={"state": CellState.DRAINING}))
            await tx.put_cell(
                changed.model_copy(update={"id": f"new-{i}", "generation": 3, "endpoint": "http://new:8090"})
            )


async def _dispatch_retry(controller, job_id: str) -> WorkloadRecord:
    await controller.reconcile_once()
    leased = await _workload(controller.repository, job_id)
    assert leased.state is WorkloadState.LEASED
    assert await controller.dispatch_outbox_once() == 1
    return await _workload(controller.repository, job_id)


async def _assert_refused(controller, agent, job_id: str) -> None:
    submitted = len(agent.submissions + agent.gang_submissions)
    result = await _dispatch_retry(controller, job_id)
    assert len(agent.submissions + agent.gang_submissions) == submitted
    assert result.state is WorkloadState.FAILED
    assert result.remote_id is None and result.dispatch_reservation is None
    assert "checkpoint" in result.failure_reason.lower() and "layout" in result.failure_reason.lower()
    async with controller.repository.transaction() as tx:
        assert await tx.get_workload_topology(job_id, result.attempt) is None
        leases = await tx.list_leases(workload_id=job_id)
        assert leases and all(lease.state is LeaseState.RELEASED for lease in leases)
        assert all(cmd.state is OutboxState.SUCCEEDED for cmd in await tx.list_outbox())
    assert await controller.dispatch_outbox_once() == 0


@pytest.mark.parametrize(
    ("before", "after", "shape"),
    [((2,), (1,), "v6e-8"), ((1, 2), (2, 1), "v6e-8"), ((2,), (2,), "v5e-8")],
)
async def test_checkpoint_retry_refuses_different_world_rank_partition_or_accelerator(before, after, shape) -> None:
    controller, agent, job_id = await _start(before)
    await _replace(controller, after, shape=shape)
    await controller.service.settle_preempted_workload(ADMIN, job_id, checkpoint_uri=_URI)
    await _assert_refused(controller, agent, job_id)


@pytest.mark.parametrize("shape", [None, "unknown"])
async def test_matching_unidentified_accelerators_do_not_prove_checkpoint_compatibility(shape) -> None:
    controller, agent, job_id = await _start((1,), shape=shape)
    await _replace(controller, (1,), shape=shape)
    await controller.service.settle_preempted_workload(ADMIN, job_id, checkpoint_uri=_URI)
    await _assert_refused(controller, agent, job_id)


async def test_priority_preemption_preserves_the_hook_writers_layout() -> None:
    controller, agent, job_id = await _start((2,))
    await controller.observe_workloads_once()
    writer = await _workload(controller.repository, job_id)
    assert writer.state is WorkloadState.RUNNING
    priority, _ = await controller.service.submit_workload(
        OPERATOR,
        org_id=writer.org_id,
        project_id=writer.project_id,
        spec=_spec(checkpointable=False).model_copy(update={"priority_band": PriorityBand.PRODUCTION}),
        idempotency_key="urgent",
    )
    result = await controller.reconcile_once()
    assert result.preemptions[0].workload_id == priority.id
    assert await controller.dispatch_outbox_once() == 1
    queued = await _workload(controller.repository, job_id)
    assert agent.checkpoints and queued.checkpoint_uri == writer.spec.checkpoint_output_uri
    assert queued.checkpoint_layout_digest == writer.checkpoint_layout_digest
    await controller.service.cancel_workload(OPERATOR, priority.id, idempotency_key="cancel")
    await _replace(controller, (1,))
    await _assert_refused(controller, agent, job_id)


async def test_legacy_checkpoint_retry_does_not_infer_a_source_from_replacement_cells() -> None:
    controller, agent, job_id = await _start((2,))
    queued, _, _ = await controller.service.settle_failed_workload(ADMIN, job_id, checkpoint_uri=_URI)
    legacy = queued.model_dump(mode="json")
    legacy.pop("checkpoint_layout_digest", None)
    async with controller.repository.transaction() as tx:
        await tx.put_workload(WorkloadRecord.model_validate(legacy))
    await _assert_refused(controller, agent, job_id)


async def test_replacement_gang_can_resume_and_a_second_loss_does_not_discard_its_checkpoint() -> None:
    controller, agent, job_id = await _start((1, 2))
    await _replace(controller, (1, 2))
    await controller.service.settle_preempted_workload(ADMIN, job_id, checkpoint_uri=_URI)
    resumed = await _dispatch_retry(controller, job_id)
    assert resumed.state is WorkloadState.DISPATCHING
    cell, request = agent.gang_submissions[-1]
    assert cell == "new-0" and request.spec["environment"]["EYVAN_RESUME_CHECKPOINT_URI"] == _URI
    await controller.service.settle_failed_workload(ADMIN, job_id)
    async with controller.repository.transaction() as tx:
        cell = await tx.get_cell("new-0")
        await tx.put_cell(cell.model_copy(update={"runtime_process_count": 2}))
    await _assert_refused(controller, agent, job_id)
    assert (await _workload(controller.repository, job_id)).checkpoint_uri == _URI


async def test_initial_checkpoint_hint_and_cold_retry_do_not_require_a_previous_layout() -> None:
    _, agent, _ = await _start((1,), initial_uri=_URI)
    assert agent.submissions[0][1].spec["environment"]["EYVAN_RESUME_CHECKPOINT_URI"] == _URI
    controller, agent, job_id = await _start((1,))
    await _replace(controller, (2,))
    await controller.service.settle_failed_workload(ADMIN, job_id)
    assert (await _dispatch_retry(controller, job_id)).state is WorkloadState.DISPATCHING
    assert agent.submissions[-1][1].spec["environment"]["EYVAN_RESUME_CHECKPOINT_URI"] == ""


@pytest.mark.parametrize(("chips", "compatible"), [((2, 3), True), ((1, 2), False), ((0, 2), False)])
async def test_chip_share_compares_logical_process_bounds_not_visible_chip_ids(chips, compatible) -> None:
    pool = _pool(chip_sharing=True)
    repo, service = await _plane(pool)
    agent = FakeAgent()
    controller = EyvanController(repo, service, settings=EyvanSettings(), agent_factory=lambda _cell: agent)
    async with repo.transaction() as tx:
        await tx.put_cell(pool.make_cell(f"{pool.id}-0001").model_copy(update={"state": CellState.READY}))
    job = await _submit(service, "pair", TpuChipRequest(count=2))
    await controller.reconcile_once()
    assert await controller.dispatch_outbox_once() == 1
    assert agent.submissions[0][1].spec["environment"]["TPU_VISIBLE_CHIPS"] == "0,1"
    await service.settle_preempted_workload(ADMIN, job.id, checkpoint_uri=_URI)
    await controller.reconcile_once()
    async with repo.transaction() as tx:
        retry = await tx.get_workload(job.id)
        lease = await tx.get_lease(retry.lease_id)
        await tx.put_lease(lease.model_copy(update={"tpu_chips": chips}))
    assert await controller.dispatch_outbox_once() == 1
    result = await _workload(repo, job.id)
    assert len(agent.submissions) == (2 if compatible else 1)
    assert result.state is (WorkloadState.DISPATCHING if compatible else WorkloadState.FAILED)


async def test_chip_share_on_second_host_reports_one_local_restore_not_two_slice_ranks() -> None:
    capacity = {"cpu": 416, "memory_gib": 896, "tpu": 8}
    pool = _pool(
        accelerator_type="v5p-16", node_type="v5p-16", capacity=capacity, allocatable=capacity, chip_sharing=True
    )
    repo, service = await _plane(pool)
    agent = FakeAgent()
    controller = EyvanController(repo, service, settings=EyvanSettings(), agent_factory=lambda _cell: agent)
    job, _ = await service.submit_pool_workload(
        OPERATOR,
        fleet_name=pool.fleet_name,
        node_type=pool.node_type,
        org_id="acme",
        project_id="research",
        command="python share.py",
        tpu_chips=TpuChipRequest(count=2, indexes=(4, 5)),
        idempotency_key="second-host",
    )
    async with repo.transaction() as tx:
        await tx.put_workload(job.model_copy(update={"checkpoint_uri": _URI}))
        cell = pool.make_cell(f"{pool.id}-0001")
        await tx.put_cell(cell.model_copy(update={"state": CellState.READY, "runtime_process_count": 2}))
    await controller.reconcile_once()
    assert await controller.dispatch_outbox_once() == 1
    ((_, request),) = agent.submissions
    assert request.spec["submission_id"].endswith("-tpuhost1")
    assert request.spec["environment"]["EYVAN_RESUME_CHECKPOINT_URI"] == _URI
    report = await service.record_progress_report(
        workload_id=job.id,
        attempt=job.attempt,
        expected_generation=job.generation,
        rank=0,
        restore=ApplicationRestoreReport(checkpoint_uri_sha256=hashlib.sha256(_URI.encode()).hexdigest(), step=4),
    )
    async with repo.transaction() as tx:
        topo = await tx.get_workload_topology(job.id, job.attempt)
    evidence = summarize_restore(job, topo, [report])
    assert evidence["status"] == "reported" and evidence["total_ranks"] == 1


async def test_checkpoint_source_survives_repository_restart(topology_repository) -> None:
    controller, _, job_id = await _start((1, 2))
    queued, _, _ = await controller.service.settle_preempted_workload(ADMIN, job_id, checkpoint_uri=_URI)
    async with topology_repository.transaction() as tx:
        await tx.put_workload(queued)
    await topology_repository.close()
    await topology_repository.open()
    restored = await _workload(topology_repository, job_id)
    assert restored.checkpoint_layout_digest and restored.checkpoint_layout_digest == queued.checkpoint_layout_digest
    assert restored.checkpoint_uri == _URI
