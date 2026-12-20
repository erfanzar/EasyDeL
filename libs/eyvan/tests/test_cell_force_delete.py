# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for force-deleting stuck releasing cells and local 404 release recovery."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from eyvan.capacity import CapacityStatus
from eyvan.config import EyvanSettings
from eyvan.records import (
    CellRecord,
    CellState,
    LeaseRecord,
    LeaseState,
    OutboxState,
    Principal,
    ResourceGang,
    ResourceVector,
    Role,
    RoleGrant,
    utcnow,
)
from eyvan.sdk.client.requests import cell_action_target
from eyvan.server.api.app import create_app
from eyvan.server.controller import EyvanController
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service.errors import ConflictError
from eyvan.worker.agent.models import AgentObservation, WorkloadMutationRequest


def _admin() -> Principal:
    return Principal(subject="operator", grants=(RoleGrant(role=Role.FLEET_ADMIN),))


def _cell(*, cell_id: str, provider: str = "local", state: CellState = CellState.UNAVAILABLE) -> CellRecord:
    return CellRecord(
        id=cell_id,
        provider=provider,
        capacity_backend="local" if provider == "local" else "gcp-tpu",
        provider_project=None if provider == "local" else "gcp-project-a",
        region="local" if provider == "local" else "us-central2",
        zone=None if provider == "local" else "us-central2-b",
        state=state,
        capacity=ResourceVector(cpu=2, memory_gib=4),
        allocatable=ResourceVector(cpu=2, memory_gib=4),
        accelerator_type="cpu" if provider == "local" else "v6e-8",
        endpoint="http://127.0.0.1:8095",
        unavailable_reason="agent_unreachable",
        unavailable_detail="Client error '404 Not Found'",
    )


class _NotFoundReleaseAgent:
    def release(self, cell_id: str, _request: object) -> None:
        request = httpx.Request("DELETE", f"http://127.0.0.1:8095/api/v1/cells/{cell_id}")
        response = httpx.Response(404, request=request)
        raise httpx.HTTPStatusError("404 Not Found", request=request, response=response)


def test_local_cell_release_404_finalizes_to_deleted() -> None:
    """A local dev cell whose port now serves a non-agent (404) finalizes cleanly."""

    async def _run() -> None:
        repository = InMemoryRepository()
        await repository.open()
        service = ControlPlaneService(repository)
        controller = EyvanController(
            repository,
            service,
            settings=EyvanSettings(),
            agent_factory=lambda _cell: _NotFoundReleaseAgent(),
        )
        async with repository.transaction() as tx:
            await tx.put_cell(_cell(cell_id="laptop-cpu-0001", provider="local"))

        await controller.delete_cell(_admin(), "laptop-cpu-0001", idempotency_key="del-local-1")
        delivered = await controller.dispatch_outbox_once()
        assert delivered == 1

        async with repository.transaction() as tx:
            stored = await tx.get_cell("laptop-cpu-0001")
            outbox = await tx.list_outbox(limit=20)
        assert stored is not None
        assert stored.state is CellState.DELETED
        assert stored.unavailable_reason is None
        assert stored.unavailable_detail is None
        assert outbox[0].state is OutboxState.SUCCEEDED

    asyncio.run(_run())


def test_cloud_cell_release_404_does_not_silently_delete() -> None:
    """Cloud cells never auto-delete on 404 so billable VMs cannot be dropped silently."""

    async def _run() -> None:
        repository = InMemoryRepository()
        await repository.open()
        service = ControlPlaneService(repository)
        controller = EyvanController(
            repository,
            service,
            settings=EyvanSettings(),
            agent_factory=lambda _cell: _NotFoundReleaseAgent(),
        )
        async with repository.transaction() as tx:
            await tx.put_cell(_cell(cell_id="gcp-v6e-0001", provider="gcp"))

        await controller.delete_cell(_admin(), "gcp-v6e-0001", idempotency_key="del-gcp-1")
        await controller.dispatch_outbox_once()

        async with repository.transaction() as tx:
            stored = await tx.get_cell("gcp-v6e-0001")
            outbox = await tx.list_outbox(limit=20)
        assert stored is not None
        assert stored.state is CellState.DELETING
        assert outbox[0].state is OutboxState.FAILED

    asyncio.run(_run())


@pytest.mark.parametrize("reply", ["pending", "absent", "wrong_cell", "wrong_generation"])
def test_release_requires_matching_confirmation_and_retries_the_same_command(reply: str) -> None:
    calls: list[WorkloadMutationRequest] = []

    class Agent:
        def release(self, cell_id: str, request: WorkloadMutationRequest) -> AgentObservation:
            calls.append(request)
            observation = AgentObservation(
                cell_id=cell_id, generation=request.mutation.generation, state=CapacityStatus.RELEASED
            )
            if len(calls) > 1:
                return observation
            return observation.model_copy(
                update={
                    "pending": {"state": CapacityStatus.DELETING},
                    "absent": {"state": CapacityStatus.ABSENT},
                    "wrong_cell": {"cell_id": "another-cell"},
                    "wrong_generation": {"generation": observation.generation - 1},
                }[reply]
            )

    async def run() -> None:
        repository = InMemoryRepository()
        await repository.open()
        service = ControlPlaneService(repository)

        def controller() -> EyvanController:
            return EyvanController(repository, service, settings=EyvanSettings(), agent_factory=lambda _: Agent())

        cell = _cell(cell_id="gcp-late", provider="gcp")
        async with repository.transaction() as tx:
            await tx.put_cell(cell)
        first = controller()
        await first.delete_cell(_admin(), cell.id, idempotency_key="release-late")
        assert await first.dispatch_outbox_once() == 1
        async with repository.transaction() as tx:
            assert (await tx.get_cell(cell.id)).state is CellState.DELETING
            (command,) = await tx.list_outbox()
            assert command.state is OutboxState.FAILED
            await tx.put_outbox(command.model_copy(update={"available_at": utcnow() - timedelta(seconds=1)}))
        assert await controller().dispatch_outbox_once() == 1
        assert len(calls) == 2 and calls[0].mutation == calls[1].mutation
        async with repository.transaction() as tx:
            assert (await tx.get_cell(cell.id)).state is CellState.DELETED
            assert (await tx.get_outbox(command.id)).state is OutboxState.SUCCEEDED

    asyncio.run(run())


@pytest.mark.asyncio
async def test_another_delete_or_drain_cannot_supersede_a_live_release() -> None:
    repository = InMemoryRepository()
    service = ControlPlaneService(repository)
    cell = _cell(cell_id="pending-release", provider="gcp")
    async with repository.transaction() as tx:
        await tx.put_cell(cell)
    pending, _ = await service.delete_cell(_admin(), cell.id, idempotency_key="delete")
    duplicate, _ = await service.delete_cell(_admin(), cell.id, idempotency_key="second-delete")
    assert duplicate == pending
    assert (await service.delete_cell(_admin(), cell.id, idempotency_key="second-delete"))[1]
    with pytest.raises(ConflictError, match="drain"):
        await service.drain_cell(_admin(), cell.id, idempotency_key="late-drain")
    async with repository.transaction() as tx:
        assert await tx.get_cell(cell.id) == pending
        (command,) = await tx.list_outbox()
        assert command.topic == "capacity.release" and command.generation == pending.generation


def test_force_delete_cell_clears_stuck_outbox_and_is_idempotent() -> None:
    """Explicit force-delete finalizes a stuck DELETING cell and discards retries."""

    async def _run() -> None:
        repository = InMemoryRepository()
        await repository.open()
        service = ControlPlaneService(repository)
        controller = EyvanController(
            repository,
            service,
            settings=EyvanSettings(),
            agent_factory=lambda _cell: _NotFoundReleaseAgent(),
        )
        async with repository.transaction() as tx:
            await tx.put_cell(_cell(cell_id="gcp-stuck-0001", provider="gcp"))

        deleting, _ = await controller.delete_cell(_admin(), "gcp-stuck-0001", idempotency_key="del-1")
        assert deleting.state is CellState.DELETING
        await controller.dispatch_outbox_once()

        forced, replayed = await controller.delete_cell(
            _admin(), "gcp-stuck-0001", idempotency_key="force-del-1", force=True
        )
        assert replayed is False
        assert forced.state is CellState.DELETED
        assert forced.generation == deleting.generation + 1
        assert forced.unavailable_reason is None
        assert forced.unavailable_detail is None

        replayed_cell, was_replayed = await controller.delete_cell(
            _admin(), "gcp-stuck-0001", idempotency_key="force-del-1", force=True
        )
        assert was_replayed is True
        assert replayed_cell.state is CellState.DELETED

        async with repository.transaction() as tx:
            outbox = await tx.list_outbox(limit=20)
            events = await tx.list_events(entity_type="cell", entity_id="gcp-stuck-0001", limit=20)
        assert all(cmd.state is OutboxState.DISCARDED for cmd in outbox)
        assert any(event.action == "cell.force_deleted" and event.new_state == "deleted" for event in events)

    asyncio.run(_run())


def test_force_delete_replay_with_expected_cell_generation_succeeds() -> None:
    """Idempotent replay of force-delete with expected_cell_generation must replay, not 409."""

    async def _run() -> None:
        repository = InMemoryRepository()
        await repository.open()
        service = ControlPlaneService(repository)
        async with repository.transaction() as tx:
            await tx.put_cell(_cell(cell_id="gcp-gen-0001", provider="gcp", state=CellState.DELETING))

        first, first_replayed = await service.delete_cell(
            _admin(),
            "gcp-gen-0001",
            idempotency_key="force-gen-1",
            force=True,
            expected_cell_generation=1,
        )
        assert first_replayed is False
        assert first.state is CellState.DELETED
        assert first.generation == 2

        second, second_replayed = await service.delete_cell(
            _admin(),
            "gcp-gen-0001",
            idempotency_key="force-gen-1",
            force=True,
            expected_cell_generation=1,
        )
        assert second_replayed is True
        assert second.state is CellState.DELETED
        assert second.generation == 2

    asyncio.run(_run())


def test_force_delete_bypasses_blocked_per_cell_capacity_lock() -> None:
    """Force-delete finalizes immediately even while an unreachable agent holds the cell capacity lock."""

    async def _run() -> None:
        repository = InMemoryRepository()
        await repository.open()
        service = ControlPlaneService(repository)
        controller = EyvanController(
            repository,
            service,
            settings=EyvanSettings(),
            agent_factory=lambda _cell: _NotFoundReleaseAgent(),
        )
        async with repository.transaction() as tx:
            await tx.put_cell(_cell(cell_id="gcp-wedged-0001", provider="gcp", state=CellState.DELETING))

        # Hold the per-cell capacity lock to simulate a 700s/1800s stuck agent call.
        lock = controller._cell_capacity_lock("gcp-wedged-0001")
        await lock.acquire()
        try:
            forced, replayed = await asyncio.wait_for(
                controller.delete_cell(_admin(), "gcp-wedged-0001", idempotency_key="force-wedged-1", force=True),
                timeout=1.0,
            )
            assert replayed is False
            assert forced.state is CellState.DELETED
        finally:
            lock.release()

    asyncio.run(_run())


def test_force_delete_cell_refuses_active_leases() -> None:
    """Force-delete never orphans a cell that still owns an active lease."""

    async def _run() -> None:
        repository = InMemoryRepository()
        await repository.open()
        service = ControlPlaneService(repository)
        async with repository.transaction() as tx:
            await tx.put_cell(_cell(cell_id="busy-cell", provider="local", state=CellState.DRAINING))
            await tx.put_lease(
                LeaseRecord(
                    id="lease-active-1",
                    workload_id="wl-1",
                    org_id="default",
                    project_id="default",
                    cell_id="busy-cell",
                    state=LeaseState.ACTIVE,
                    resources=ResourceGang(per_replica=ResourceVector(cpu=1, memory_gib=1), replicas=1),
                    fencing_token="tok-1",
                    expires_at=utcnow() + timedelta(hours=1),
                )
            )

        with pytest.raises(ConflictError, match="active lease"):
            await service.delete_cell(_admin(), "busy-cell", idempotency_key="force-busy", force=True)

    asyncio.run(_run())


def test_http_delete_cell_force_query_param(tmp_path: Path) -> None:
    """DELETE /api/v1/cells/{id}?force=true finalizes a stuck DELETING cell over HTTP."""

    repository = InMemoryRepository()

    async def _seed() -> None:
        await repository.open()
        async with repository.transaction() as tx:
            await tx.put_cell(_cell(cell_id="laptop-cpu-0004", provider="local", state=CellState.DELETING))

    asyncio.run(_seed())
    app = create_app(
        repository=repository,
        settings=EyvanSettings(dev_auth_enabled=True, artifact_store_uri=str(tmp_path / "artifacts")),
    )
    headers = {
        "X-Eyvan-User": "operator",
        "X-Eyvan-Roles": "fleet_admin",
        "Idempotency-Key": "http-force-del-1",
    }
    with TestClient(app) as client:
        first = client.delete("/api/v1/cells/laptop-cpu-0004?force=true", headers=headers)
        assert first.status_code == 200, first.text
        assert first.json()["state"] == "deleted"
        assert first.headers.get("Idempotent-Replay") is None

        replay = client.delete("/api/v1/cells/laptop-cpu-0004?force=true", headers=headers)
        assert replay.status_code == 200, replay.text
        assert replay.json()["state"] == "deleted"
        assert replay.headers.get("Idempotent-Replay") == "true"


def test_cell_action_target_and_cli_force_flag() -> None:
    """SDK request helper and CLI `--force` flag both target `?force=true`."""

    assert cell_action_target("cell-1", "delete") == ("DELETE", "/api/v1/cells/cell-1")
    assert cell_action_target("cell-1", "delete", force=True) == ("DELETE", "/api/v1/cells/cell-1?force=true")

    from eyvan.sdk.commands.operations import delete_cell

    calls: list[tuple[str, str]] = []

    class _FakeClient:
        def request(self, method: str, path: str, **_kwargs: object) -> dict[str, str]:
            calls.append((method, path))
            return {"id": "cell-1", "state": "deleted"}

    class _FakeSession:
        client = _FakeClient()

    result = CliRunner().invoke(delete_cell, ["cell-1", "--force"], obj=_FakeSession())
    assert result.exit_code == 0, result.output
    assert calls == [("DELETE", "/api/v1/cells/cell-1?force=true")]
