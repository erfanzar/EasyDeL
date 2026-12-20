# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""In-process device probes: no discovery, accelerator runtime, or network."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Event
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from eyvan.capacity.drivers.base import (
    CapacityDriver,
    CapacityStatus,
    CellCapabilities,
    CellObservation,
    ExecutionDriver,
    ExecutionDriverResolver,
    ExecutionWorkloadObservation,
    ExecutionWorkloadStatus,
)
from eyvan.capacity.fleet_state import FleetStateStore
from eyvan.config import EyvanSettings
from eyvan.worker.agent.app import create_agent_app
from eyvan.worker.agent.client import CellAgentClient
from eyvan.worker.agent.service import CellAgentService
from eyvan.worker.device_metrics import DeviceSample, DeviceSampler, DeviceScope, TpuSnapshot
from eyvan.worker.device_probe import DeviceLaunch
from eyvan.worker.runtime.local_process import LocalProcessExecutor
from eyvan.worker.runtime.native_remote import NativeRemoteExecutor
from eyvan.worker.runtime.native_slice import NativeSliceExecutor
from eyvan.worker.runtime.native_worker import create_native_worker_app

REMOTE = "job-a13-g2"
WORKER_PATH = f"/api/v1/workloads/{REMOTE}/device-metrics"
AGENT_PATH = f"/api/v1/cells/cell/workloads/{REMOTE}/device-metrics"
WORKER_AUTH = {"Authorization": "Bearer worker"}
AGENT_AUTH = {"Authorization": "Bearer agent"}
RUNNING = ExecutionWorkloadObservation(REMOTE, ExecutionWorkloadStatus.RUNNING)


def _scope(rank: int = 0, device: int = 0) -> DeviceScope:
    return DeviceScope(
        cell_id="cell",
        host_id=f"rank:{rank}",
        platform="tpu",
        device_id=str(device),
        workload_id="job",
        workload_generation=2,
        lease_id="lease",
    )


def _body(*scopes: DeviceScope) -> dict:
    return {"scopes": [scope.model_dump(mode="json") for scope in scopes]}


def _worker_body(*scopes: DeviceScope, token: str = "fence") -> dict:
    return _body(*scopes) | {"fencing_token": token}


def _executor(*scopes: DeviceScope) -> Mock:
    executor = Mock(spec=LocalProcessExecutor if scopes else ExecutionDriver)
    if scopes:
        executor.device_launch.return_value = DeviceLaunch(frozenset(scopes), "fence", "created")
    executor.status.return_value = RUNNING
    return executor


def _agent(executor, *, backend="eyvan-native", endpoint="http://worker") -> TestClient:
    capacity = Mock(spec=CapacityDriver)
    capacity.capabilities.return_value = CellCapabilities("fake", backend, ("tpu",), ("spot",))
    capacity.observe.return_value = CellObservation("cell", CapacityStatus.HEALTHY, 8, endpoint)
    resolver = Mock(spec=ExecutionDriverResolver)
    resolver.resolve.return_value = executor
    settings = EyvanSettings(agent_shared_secret="agent")
    state = Mock(spec=FleetStateStore)
    state.workload_fence.return_value = {
        "cell_id": "cell",
        "remote_id": REMOTE,
        "generation": 2,
        "fencing_token": "fence",
    }
    service = CellAgentService(capacity, state=state, executors=resolver, settings=settings)
    return TestClient(create_agent_app(service, settings))


def test_authenticated_round_trip_owner_snapshot_and_worker_throttle() -> None:
    executor = _executor(_scope(), _scope(device=1))
    snapshot = TpuSnapshot(scope=_scope(), sampled_at=datetime.now(UTC), bytes_in_use=20, bytes_limit=40)
    worker = TestClient(create_native_worker_app(executor, secret="worker", tpu_snapshots=lambda: [snapshot]))
    agent = _agent(NativeRemoteExecutor("http://worker", secret="worker", client=worker))
    for http, path in [(worker, WORKER_PATH), (agent, AGENT_PATH)]:
        body = _worker_body if http is worker else _body
        assert http.post(path, json=body(_scope())).status_code == 401
    executor.status.assert_not_called()
    agent.headers.update(AGENT_AUTH)
    client = CellAgentClient("http://agent", client=agent)
    samples = client.device_metrics("cell", REMOTE, [_scope(), _scope(device=1)])
    assert len(samples) == 2
    assert isinstance(samples[0], DeviceSample)
    assert samples[0].sampled_at == snapshot.sampled_at
    assert samples[0].hbm_used_bytes == 20
    assert samples[1].available is None and samples[1].reasons["available"] == "no_snapshot"
    assert executor.status.call_count == 2
    assert client.device_metrics("cell", REMOTE, [_scope()]) == []


def test_invalid_batches_never_touch_status() -> None:
    executor = _executor()
    worker = TestClient(create_native_worker_app(executor, secret="worker"))
    agent = _agent(NativeRemoteExecutor("http://worker", secret="worker", client=worker))
    first = _scope().model_dump()
    batches = [[], [first, first], [_scope(device=i).model_dump() for i in range(65)]]
    for update in (
        {"host_id": "rank:01"},
        {"host_id": "rank:-1"},
        {"host_id": "rank:\uff10"},
        {"device_id": 0},
        {"lease_id": None, "workload_id": None, "workload_generation": None},
        {"workload_generation": "2"},
        {"lease_id": None},
        {"extra": "field"},
    ):
        batches.append([first | update])
    for key, value in [("cell_id", "elsewhere"), ("lease_id", "old"), ("workload_id", "x"), ("workload_generation", 3)]:
        batches.append([first, first | {key: value, "device_id": "1"}])
    for http, path, headers in [(worker, WORKER_PATH, WORKER_AUTH), (agent, AGENT_PATH, AGENT_AUTH)]:
        body = _worker_body if http is worker else _body
        for batch in batches:
            assert http.post(path, json=body() | {"scopes": batch}, headers=headers).status_code in (400, 422)
        for bad in ("other-a13-g2", "job-a0-g2", "job-a01-g2", "job-a1-g3", "job-a2-g2-tpuhost0"):
            response = http.post(path.replace(REMOTE, bad), json=body(_scope()), headers=headers)
            assert response.status_code in (400, 422)
    assert agent.post(AGENT_PATH.replace("/cell/", "/x/"), json=_body(_scope()), headers=AGENT_AUTH).is_error
    assert worker.post(WORKER_PATH, json=_worker_body(_scope(1)), headers=WORKER_AUTH).json() == []
    assert agent.post(AGENT_PATH, json=_body(_scope(1)), headers=AGENT_AUTH).json() == []
    executor.status.assert_not_called()


@pytest.mark.parametrize("workload", ["../escape", "job%2Fstop", "job?x", "job#x", "job\\x"])
def test_client_refuses_path_escapes_before_http(workload: str) -> None:
    client = CellAgentClient("http://agent", client=Mock(spec=httpx.Client))
    scope = _scope().model_copy(update={"workload_id": workload})
    with pytest.raises(ValueError):
        client.device_metrics("cell", f"{workload}-a1-g2", [scope])
    client.client.request.assert_not_called()


def test_client_rechecks_typed_scopes_before_http() -> None:
    http = Mock(spec=httpx.Client)
    client = CellAgentClient("http://agent", client=http)
    sample = DeviceSampler().collect([_scope()])[0]
    for bad in [_scope().model_copy(update={"lease_id": None}), _scope().model_dump(), sample]:
        with pytest.raises(ValueError):
            client.device_metrics("cell", REMOTE, [bad])
    http.request.assert_not_called()


@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize(
    "bad",
    [
        None,
        RuntimeError("unknown"),
        ExecutionWorkloadObservation("other", RUNNING.status),
        ExecutionWorkloadObservation(REMOTE, ExecutionWorkloadStatus.STOPPED),
    ],
)
def test_absent_wrong_or_turned_over_remote_discards_samples(before, bad) -> None:
    executor = _executor(_scope())
    executor.status.side_effect = [bad] if before else [RUNNING, bad]
    owner = Mock(return_value=[])
    worker = TestClient(create_native_worker_app(executor, secret="worker", tpu_snapshots=owner))
    response = worker.post(WORKER_PATH, json=_worker_body(_scope()), headers=WORKER_AUTH)
    assert response.status_code == 200 and response.json() == []
    assert owner.call_count == (0 if before else 1)


def test_busy_worker_skips_concurrent_read_without_waiting() -> None:
    entered, release = Event(), Event()

    def owner():
        entered.set()
        assert release.wait(5)
        return []

    executor = _executor(_scope())
    worker = TestClient(create_native_worker_app(executor, secret="worker", tpu_snapshots=owner))
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(worker.post, WORKER_PATH, json=_worker_body(_scope()), headers=WORKER_AUTH)
        try:
            assert entered.wait(5)
            assert worker.post(WORKER_PATH, json=_worker_body(_scope()), headers=WORKER_AUTH).json() == []
            assert executor.status.call_count == 1
        finally:
            release.set()
        assert len(pending.result().json()) == 1


def test_slice_only_visits_requested_local_ranks_and_survives_partial_loss() -> None:
    executors = [_executor(_scope(i)) for i in range(3)]
    executors[2].status.return_value = None
    clients = [TestClient(create_native_worker_app(ex, secret="worker")) for ex in executors]
    driver = NativeSliceExecutor([f"http://w{i}" for i in range(3)], secret="worker", clients=clients)
    agent = _agent(driver)
    agent.headers.update(AGENT_AUTH)
    client = CellAgentClient("http://agent", client=agent)
    result = client.device_metrics("cell", REMOTE, [_scope(1), _scope(2), _scope(4)])
    assert [s.host_id for s in result] == ["rank:1"]
    assert [ex.status.call_count for ex in executors] == [0, 2, 1]


def test_bad_replies_and_old_peers_cannot_supply_an_observation() -> None:
    sample = DeviceSampler().collect([_scope()])[0].model_dump(mode="json")
    for response in (
        httpx.Response(404),
        httpx.Response(501),
        httpx.Response(200, content=b"not-json"),
        httpx.Response(200, json=[sample, sample]),
        httpx.Response(200, json=[sample | {"sampled_at": "2026-01-01T00:00:00"}]),
        httpx.Response(200, json=[sample | {"workload_generation": "2"}]),
        httpx.Response(200, json=[sample | {"lease_id": "previous"}]),
        httpx.Response(200, json=[sample | {"host_id": "rank:1"}]),
    ):
        with httpx.Client(base_url="http://peer", transport=httpx.MockTransport(lambda _, r=response: r)) as peer:
            assert CellAgentClient("http://peer", client=peer).device_metrics("cell", REMOTE, [_scope()]) == []
            native = NativeRemoteExecutor("http://peer", secret="worker", client=peer)
            assert native.device_metrics(REMOTE, [_scope()], fencing_token="fence") == []


def test_rank_cannot_report_its_neighbor_even_when_requested_in_the_same_batch() -> None:
    neighbor = DeviceSampler().collect([_scope(1)])
    peer = Mock(spec=NativeRemoteExecutor)
    peer.device_metrics.return_value = neighbor
    other = Mock(spec=NativeRemoteExecutor)
    other.device_metrics.side_effect = httpx.ConnectError("unreachable")
    driver = NativeSliceExecutor.__new__(NativeSliceExecutor)
    driver._workers = (peer, other)
    assert driver.device_metrics(REMOTE, [_scope(0), _scope(1)], fencing_token="fence") == []
    peer.device_metrics.assert_called_once()
    other.device_metrics.assert_called_once()


def test_agent_does_not_fall_back_to_local_sampling_or_forward_wrong_reply() -> None:
    for executor in [_executor(), Mock(spec=NativeRemoteExecutor)]:
        executor.device_metrics = Mock(return_value=DeviceSampler().collect([_scope(1)]))
        agent = _agent(executor)
        assert agent.post(AGENT_PATH, json=_body(_scope()), headers=AGENT_AUTH).json() == []
        executor.status.assert_not_called()


def test_native_local_never_probes_even_with_existing_launch_inventory() -> None:
    executor = _executor(_scope())
    executor.read_checkpoint_uri.return_value = None
    for endpoint in ["http://remote", "local"]:
        agent = _agent(executor, backend="native-local", endpoint=endpoint)
        agent.headers.update(AGENT_AUTH)
        client = CellAgentClient("http://agent", client=agent)
        assert client.workload("cell", REMOTE).status == RUNNING.status
        assert executor.status.call_count == 1
        executor.status.reset_mock()
        assert client.device_metrics("cell", REMOTE, [_scope()]) == []
        executor.status.assert_not_called()
        executor.device_launch.assert_not_called()
