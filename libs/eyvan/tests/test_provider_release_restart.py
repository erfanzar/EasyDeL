# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A missed create reply must leave a durable release, not a billable orphan."""

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from test_aws_capacity import FakeEc2, context, desired
from test_cell_force_delete import _admin, _cell
from test_gcp_driver import FakeProvider, make_driver
from test_gcp_driver import desired as gcp_desired

from eyvan.capacity.drivers.aws import AwsEc2CapacityDriver
from eyvan.capacity.drivers.base import CapacityProviderFailureCode
from eyvan.capacity.fleet_state import FleetStateStore
from eyvan.capacity.providers.gcp import GcpQueuedResourceState, QueuedResource
from eyvan.config import EyvanSettings
from eyvan.records import CellState, OutboxState, utcnow
from eyvan.server.controller import EyvanController
from eyvan.server.persistence.sqlite_migration import LocalSqliteRepository
from eyvan.server.service import ControlPlaneService
from eyvan.worker.agent.app import create_agent_app
from eyvan.worker.agent.client import CellAgentClient
from eyvan.worker.agent.service import CellAgentService


class _DelayedEc2(FakeEc2):
    def run_instances(self, params):
        (self.late,) = super().run_instances(params)
        self.instances.clear()
        raise TimeoutError("reply lost")


class _DelayedTpu(FakeProvider):
    visible = False

    def ensure(self, record):
        self.owner = record.metadata["management_uid"]
        raise TimeoutError("reply lost")

    def describe_qr(self, qr_id, *, project, zone):
        if self.visible:
            labels = {"eyvan-uid": self.owner}
            return QueuedResource(qr_id, GcpQueuedResourceState.ACTIVE, (), None, {"labels": labels})
        return None

    def delete(self, qr_id, *, project, zone, management_uid=None):
        assert self.visible and management_uid == self.owner
        super().delete(qr_id, project=project, zone=zone, management_uid=management_uid)
        self.visible = False
        return True


@pytest.mark.fast
@pytest.mark.parametrize("provider", ["aws", "gcp"])
async def test_release_outbox_settles_a_late_create_across_restarts(tmp_path, provider):
    ec2, tpu = _DelayedEc2(), _DelayedTpu()
    cell = _cell(cell_id="late", provider="gcp")
    if provider == "aws":
        cell = cell.model_copy(update={"provider": "aws", "capacity_backend": "aws-ec2", "accelerator_type": "cpu"})
    settings = EyvanSettings(
        agent_shared_secret="test-secret", agent_state_dir=str(tmp_path / "agent"), native_worker_root_secret="k" * 32
    )
    command_id = None
    for step in ("absent", "still_absent", "visible"):
        # Reconstruct the controller, repository, agent and driver. Only the fake cloud and the files survive.
        repo = LocalSqliteRepository(tmp_path / "plane.sqlite3")
        await repo.open()
        if provider == "aws":
            state = FleetStateStore.from_uri(str(tmp_path / "fleet.json"))
            capacity = AwsEc2CapacityDriver(state, api=ec2)
        else:
            state, _, capacity = make_driver(tmp_path, tpu)
        agent = CellAgentService(capacity=capacity, state=state, settings=settings)
        http = TestClient(create_agent_app(agent, settings), headers={"Authorization": "Bearer test-secret"})
        client = CellAgentClient("http://agent", client=http)
        controller = EyvanController(
            repo, ControlPlaneService(repo), settings=settings, agent_factory=lambda _, agent=client: agent
        )
        try:
            if step == "absent":
                with pytest.raises(TimeoutError):
                    spec = desired() if provider == "aws" else gcp_desired()
                    capacity.apply_capacity(cell.id, spec, context("launch"))
                async with repo.transaction() as tx:
                    await tx.put_cell(cell)
                await controller.delete_cell(_admin(), cell.id, idempotency_key="delete")
            else:
                async with repo.transaction() as tx:
                    command = await tx.get_outbox(command_id)
                    assert command.state is OutboxState.FAILED
                    await tx.put_outbox(command.model_copy(update={"available_at": utcnow() - timedelta(seconds=1)}))
                if step == "still_absent":
                    await controller.delete_cell(_admin(), cell.id, idempotency_key="duplicate-delete")
                elif provider == "aws":
                    ec2.instances[ec2.late.instance_id] = ec2.late
                else:
                    tpu.visible = True
            assert await controller.dispatch_outbox_once() == 1
            async with repo.transaction() as tx:
                (command,) = await tx.list_outbox()
                assert command.topic == "capacity.release" and command.generation == cell.generation + 1
                assert command_id is None or command.id == command_id
                command_id = command.id
                stored = await tx.get_cell(cell.id)
            if step != "visible":
                assert stored.state is CellState.DELETING and command.state is OutboxState.FAILED
                assert command.failure_code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE
                assert command.available_at > command.updated_at and state.get(cell.id) is not None
                assert not ec2.terminated and not tpu.deleted
            else:
                assert stored.state is CellState.DELETED and command.state is OutboxState.SUCCEEDED
                assert state.get(cell.id) is None
                if provider == "aws":
                    assert ec2.terminated == [ec2.late.instance_id] and not ec2.live_for(cell.id)
                else:
                    assert tpu.deleted == [("late-r1", "project-a", "us-central2-b")]
                    assert tpu.deleted_ownership_uids == [tpu.owner]
                assert await controller.dispatch_outbox_once() == 0
        finally:
            await controller.close()
            client.close()
            agent.close()
            await repo.close()
