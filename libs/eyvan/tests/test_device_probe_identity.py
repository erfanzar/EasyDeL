# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exercise the authenticated submit and read paths against durable, fake systemd launches."""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from test_device_probe_transport import (
    AGENT_AUTH,
    REMOTE,
    RUNNING,
    WORKER_AUTH,
    WORKER_PATH,
    _body,
    _executor,
    _scope,
    _worker_body,
)
from test_systemd_transient import FakeSystemd, _environment_from_launch, _spec

from eyvan.capacity.drivers.base import (
    CapacityDriver,
    CapacityStatus,
    CellCapabilities,
    CellObservation,
    MutationContext,
)
from eyvan.capacity.fleet_state import FleetStateStore, LocalBackend
from eyvan.config import EyvanSettings
from eyvan.worker.agent import models as m
from eyvan.worker.agent.app import create_agent_app
from eyvan.worker.agent.client import CellAgentClient
from eyvan.worker.agent.service import CellAgentService
from eyvan.worker.runtime.local_process import LocalProcessExecutor
from eyvan.worker.runtime.native_gang import NativeGangExecutor, NativeGangMember
from eyvan.worker.runtime.native_remote import NativeRemoteExecutor
from eyvan.worker.runtime.native_slice import NativeSliceExecutor
from eyvan.worker.runtime.native_worker import create_native_worker_app
from eyvan.worker.runtime.systemd_transient import SystemdTransientServiceExecutor

KEY = "_eyvan_device_scopes"
MUTATION = m.MutationModel(idempotency_key="submit", generation=2, fencing_token="fence")


def _worker(path, runner, owner=None):
    executor = SystemdTransientServiceExecutor(path, command_runner=runner)
    return TestClient(create_native_worker_app(executor, secret="worker", tpu_snapshots=owner))


def _agent(path, resolver, *, backend="eyvan-native"):
    capacity = Mock(spec=CapacityDriver)
    capacity.capabilities.return_value = CellCapabilities("fake", backend, ("tpu",), ("spot",))
    capacity.observe.side_effect = lambda cell: CellObservation(
        cell, CapacityStatus.HEALTHY, 8, "local" if backend == "native-local" else f"http://{cell}"
    )
    state = FleetStateStore(LocalBackend(path / "fleet.json"))
    settings = EyvanSettings(agent_shared_secret="agent")
    service = CellAgentService(capacity, state=state, executors=resolver, settings=settings)
    http = TestClient(create_agent_app(service, settings), headers=AGENT_AUTH)
    return CellAgentClient("http://agent", client=http), state


def _launch(*scopes):
    spec = _spec(submission_id=REMOTE, workload_id="job")
    for scope in scopes:
        spec.setdefault(KEY, {}).setdefault(scope.cell_id, []).append(scope.model_dump(mode="json"))
    return spec


@pytest.mark.parametrize(
    "fields",
    [{}, {"fencing_token": None}, {"fencing_token": ""}, {"fencing_token": " "}, {"fencing_token": "stale"}],
    ids=["omitted", "null", "empty", "blank", "stale"],
)
def test_native_probe_requires_the_running_dispatch_fence(tmp_path, fields) -> None:
    owner = Mock(return_value=[])
    worker = _worker(tmp_path, FakeSystemd(), owner)
    resolver = Mock()
    resolver.resolve.return_value = NativeRemoteExecutor("http://worker", secret="worker", client=worker)
    client, _ = _agent(tmp_path, resolver)
    client.submit("cell", m.WorkloadRequest(spec=_launch(_scope()), mutation=MUTATION))
    assert client.workload("cell", REMOTE).status == RUNNING.status
    response = worker.post(WORKER_PATH, json=_body(_scope()) | fields, headers=WORKER_AUTH)
    if fields.get("fencing_token") == "stale":
        assert response.status_code == 200 and response.json() == []
    else:
        assert response.status_code == 422
    owner.assert_not_called()
    assert len(client.device_metrics("cell", REMOTE, [_scope()])) == 1
    owner.assert_called_once()


@pytest.mark.parametrize("backend", ["native-local", "eyvan-native"])
def test_process_launch_only_binds_inventory_behind_native_worker(tmp_path, monkeypatch, backend) -> None:
    executor = LocalProcessExecutor(tmp_path / "local")
    monkeypatch.setattr("eyvan.worker.runtime.local_process.subprocess.Popen", Mock(return_value=Mock(pid=123)))
    monkeypatch.setattr("eyvan.worker.runtime.local_process._process_start_marker", lambda _: "started")
    monkeypatch.setattr("eyvan.worker.runtime.local_process._wait_until", lambda *_: True)
    monkeypatch.setattr(executor, "status", Mock(return_value=RUNNING))
    resolver = Mock()
    if backend == "native-local":
        resolver.resolve.return_value = executor
    else:
        worker = TestClient(create_native_worker_app(executor, secret="worker"))
        resolver.resolve.return_value = NativeRemoteExecutor("http://worker", secret="worker", client=worker)
    client, _ = _agent(tmp_path, resolver, backend=backend)
    launched = client.submit("cell", m.WorkloadRequest(spec=_launch(_scope()), mutation=MUTATION))
    assert launched.remote_id == REMOTE
    assert client.workload("cell", REMOTE).status == RUNNING.status
    samples = client.device_metrics("cell", REMOTE, [_scope()])
    if backend == "native-local":
        assert samples == []
        assert executor.device_launch(REMOTE, "job") is None
    else:
        assert len(samples) == 1


def test_running_without_launch_is_not_authority() -> None:
    owner = Mock(return_value=[])
    worker = TestClient(create_native_worker_app(_executor(), secret="worker", tpu_snapshots=owner))
    assert worker.post(WORKER_PATH, json=_worker_body(_scope()), headers=WORKER_AUTH).json() == []
    owner.assert_not_called()


@pytest.mark.parametrize(
    "forged",
    [{"lease_id": "other"}, {"cell_id": "other"}, {"device_id": "3"}, {"platform": "cpu"}, {"host_id": "rank:1"}],
)
def test_worker_rejects_relabelled_launch_before_sampling(tmp_path, forged) -> None:
    owner = Mock(return_value=[])
    worker = _worker(tmp_path, FakeSystemd(), owner)
    driver = NativeRemoteExecutor("http://worker", secret="worker", client=worker)
    resolver = Mock()
    resolver.resolve.return_value = driver
    client, _ = _agent(tmp_path, resolver)
    client.submit("cell", m.WorkloadRequest(spec=_launch(_scope()), mutation=MUTATION))
    fake = _scope().model_copy(update=forged)
    rank = fake.host_id.split(":")[1]
    assert worker.post(f"{WORKER_PATH}?rank={rank}", json=_worker_body(fake), headers=WORKER_AUTH).json() == []
    if fake.cell_id == "cell":
        assert client.device_metrics("cell", REMOTE, [fake]) == []
    owner.assert_not_called()
    assert len(client.device_metrics("cell", REMOTE, [_scope()])) == 1
    owner.assert_called_once()


def test_replay_cannot_install_or_replace_inventory_even_after_restart(tmp_path) -> None:
    runner = FakeSystemd()
    resolver = Mock()
    for device in [0, 1]:
        worker = _worker(tmp_path, runner)
        resolver.resolve.return_value = NativeRemoteExecutor("http://worker", secret="worker", client=worker)
        client, _ = _agent(tmp_path, resolver)
        spec = _launch(_scope(device=device))
        spec["environment"]["EYVAN_REPLICA_INDEX"] = "4"
        client.submit("cell", m.WorkloadRequest(spec=spec, mutation=MUTATION))
        if device == 0:
            launch = next(c for c in runner.commands if c[0] == "systemd-run")
            assert KEY not in str(launch) and KEY not in str(_environment_from_launch(launch))
    assert client.device_metrics("cell", REMOTE, [_scope(device=1)]) == []
    assert len(client.device_metrics("cell", REMOTE, [_scope()])) == 1
    launches = [c for c in runner.commands if c[0] == "systemd-run"]
    assert len(launches) == 1


def test_environment_and_nested_hints_do_not_grant_authority(tmp_path) -> None:
    runner = FakeSystemd()
    resolver = Mock()
    worker = _worker(tmp_path, runner)
    resolver.resolve.return_value = NativeRemoteExecutor("http://worker", secret="worker", client=worker)
    client, _ = _agent(tmp_path, resolver)
    spec = _launch()
    for source in (spec["metadata"], spec.setdefault("backend_options", {}), spec["environment"]):
        source[KEY] = str(_launch(_scope())[KEY])
    client.submit("cell", m.WorkloadRequest(spec=spec, mutation=MUTATION))
    assert KEY not in _environment_from_launch(next(c for c in runner.commands if c[0] == "systemd-run"))
    client.submit("cell", m.WorkloadRequest(spec=_launch(_scope()), mutation=MUTATION))
    assert client.device_metrics("cell", REMOTE, [_scope()]) == []


def test_agent_requires_current_cell_and_remote_fence(tmp_path) -> None:
    resolver = Mock()
    client, state = _agent(tmp_path, resolver)
    assert client.device_metrics("cell", REMOTE, [_scope()]) == []
    state.claim_workload_fence("job", 2, "fence", remote_id=REMOTE, cell_id="other")
    assert client.device_metrics("cell", REMOTE, [_scope()]) == []
    state.claim_workload_fence("job", 3, "new", remote_id="job-a14-g3", cell_id="cell")
    assert client.device_metrics("cell", REMOTE, [_scope()]) == []
    resolver.resolve.assert_not_called()


def test_agent_discards_result_if_ownership_changes_during_sampling(tmp_path) -> None:
    def turnover():
        state.claim_workload_fence("job", 3, "new", remote_id="job-a14-g3", cell_id="cell")
        return []

    worker = _worker(tmp_path, FakeSystemd(), turnover)
    resolver = Mock()
    resolver.resolve.return_value = NativeRemoteExecutor("http://worker", secret="worker", client=worker)
    client, state = _agent(tmp_path, resolver)
    client.submit("cell", m.WorkloadRequest(spec=_launch(_scope()), mutation=MUTATION))
    assert client.device_metrics("cell", REMOTE, [_scope()]) == []
    assert state.workload_fence("job")["generation"] == 3


def test_same_remote_relaunch_during_sampling_invalidates_the_first_read(tmp_path, monkeypatch) -> None:
    # Distinct systemd incarnations must not depend on clock resolution.
    monkeypatch.setattr("eyvan.worker.runtime._runtime_common.utcnow", lambda: "2026-01-01T00:00:00+00:00")
    executor = SystemdTransientServiceExecutor(tmp_path, command_runner=FakeSystemd())
    spec = _launch(_scope())
    executor.submit(spec, MutationContext("first", 2, "fence"))

    def relaunch():
        executor.retire(REMOTE, MutationContext("retire", 2, "fence"))
        executor.submit(spec, MutationContext("second", 2, "fence"))
        return []

    worker = TestClient(create_native_worker_app(executor, secret="worker", tpu_snapshots=relaunch))
    assert worker.post(WORKER_PATH, json=_worker_body(_scope()), headers=WORKER_AUTH).json() == []
    assert executor.status(REMOTE).status.value == "RUNNING"


def test_slice_launch_requires_matching_fence_and_only_its_host_inventory(tmp_path) -> None:
    workers = [_worker(tmp_path / str(i), FakeSystemd()) for i in range(2)]
    resolver = Mock()
    driver = NativeSliceExecutor(("http://a0", "http://a1"), secret="worker", clients=workers)
    resolver.resolve.return_value = driver
    client, _ = _agent(tmp_path, resolver)
    scopes = [_scope(), _scope(1)]
    client.submit("cell", m.WorkloadRequest(spec=_launch(*scopes), mutation=MUTATION))
    assert driver.device_metrics(REMOTE, scopes, fencing_token="wrong") == []
    assert workers[0].post(WORKER_PATH, json=_worker_body(_scope(1)), headers=WORKER_AUTH).json() == []
    assert [s.host_id for s in client.device_metrics("cell", REMOTE, scopes)] == ["rank:0", "rank:1"]


def test_gang_launch_separates_cells_and_local_ranks(tmp_path) -> None:
    a0, a1 = _scope(), _scope(1)
    b0 = a0.model_copy(update={"cell_id": "second", "lease_id": "second-lease"})
    workers = [_worker(tmp_path / str(i), FakeSystemd()) for i in range(3)]
    endpoints = {"cell": ("http://a0", "http://a1"), "second": ("http://b0",)}
    resolver = Mock()
    resolver.resolve_gang.side_effect = lambda cells: NativeGangExecutor(
        [NativeGangMember(c.cell_id, endpoints[c.cell_id], "worker", c.context) for c in cells], clients=workers
    )
    drivers = {
        "cell": NativeSliceExecutor(endpoints["cell"], secret="worker", clients=workers[:2]),
        "second": NativeRemoteExecutor("http://b0", secret="worker", client=workers[2]),
    }
    resolver.resolve.side_effect = lambda cell, _: drivers[cell]
    client, _ = _agent(tmp_path, resolver)
    members = tuple(
        m.GangWorkloadMember(
            cell_id=cell, agent_endpoint="http://agent", mutation=MUTATION.model_copy(update={"fencing_token": cell})
        )
        for cell in endpoints
    )
    client.submit_gang("cell", m.GangWorkloadRequest(members=members, spec=_launch(a0, a1, b0)))
    other = a0.model_copy(update={"cell_id": "third"})
    assert client.device_metrics("third", REMOTE, [other]) == []
    resolver.resolve.assert_not_called()
    for worker, actual, wrong in zip(workers, (a0, a1, b0), (a1, b0, a0), strict=True):
        rank = wrong.host_id.split(":")[1]
        body = _worker_body(wrong, token=actual.cell_id)
        assert worker.post(f"{WORKER_PATH}?rank={rank}", json=body, headers=WORKER_AUTH).json() == []
    assert [s.host_id for s in client.device_metrics("cell", REMOTE, [a0, a1])] == ["rank:0", "rank:1"]
    assert [s.lease_id for s in client.device_metrics("second", REMOTE, [b0])] == ["second-lease"]
