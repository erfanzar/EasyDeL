# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Authenticated probes -> immutable attempt logs -> shared REST and MCP views."""

import asyncio
from datetime import timedelta

import pytest
from test_mcp_server import ADMIN, DEV_ALICE, HELLO, _call, _client
from test_mcp_server import _isolated_home as _isolated_home

from eyvan import records as rec
from eyvan.config import EyvanSettings
from eyvan.server.controller.device_metrics import _scopes
from eyvan.server.service.device_history import DeviceFrame, frame_uri
from eyvan.worker.device_metrics import DeviceSample


class _Worker:
    def __init__(self):
        self.calls = 0
        self.fault = ""

    def device_metrics(self, cell_id, remote_id, scopes):
        self.calls += 1
        assert cell_id in {"node-a", "node-b"} and remote_id.endswith("-a1-g1")
        assert len(scopes) == 8 and all(s.cell_id == cell_id and s.lease_id == f"lease-{cell_id[-1]}" for s in scopes)
        if self.fault == "offline":
            raise TimeoutError("private://endpoint")
        rows = []
        for scope in scopes:
            record = scope.model_dump()
            if self.fault == "foreign":
                record["lease_id"] = "foreign"
            if self.fault in {"no_snapshot", "stale"} or (self.fault == "mixed" and scope.device_id == "0"):
                rows.append(
                    DeviceSample(
                        **record,
                        source="tpu-runtime",
                        sampled_at=rec.utcnow(),
                        reasons=dict.fromkeys(
                            (
                                "available",
                                "hbm_used_bytes",
                                "hbm_total_bytes",
                                "duty_cycle_percent",
                                "power_watts",
                                "temperature_celsius",
                                "throttled",
                                "errors",
                            ),
                            "no_snapshot" if self.fault == "mixed" else self.fault,
                        ),
                    )
                )
                continue
            rows.append(
                DeviceSample(
                    **record,
                    source="nvidia-smi" if scope.platform == "gpu" else "tpu-runtime",
                    sampled_at=rec.utcnow() - timedelta(seconds=90 if self.fault == "old" else 0),
                    available=True,
                    duty_cycle_percent=float(scope.device_id),
                    hbm_used_bytes=0,
                    hbm_total_bytes=1024,
                    reasons=dict.fromkeys(("power_watts", "temperature_celsius", "throttled", "errors"), "unsupported"),
                )
            )
        return rows * 2 if self.fault == "duplicate" else rows


def _running(tmp_path, *, gang=False, shared_host=False, executor="eyvan-native"):
    http = _client(artifact_store_uri=str(tmp_path / "artifacts"), device_metrics_interval_s=15.0)
    controller = http.app.state.controller
    worker = _Worker()
    controller._agent_factory = lambda _: worker
    failed, result = _call(http, "submit_workload", {"spec": HELLO}, headers=DEV_ALICE)
    assert not failed, result
    wid = result["workload"]["id"]
    resources = rec.ResourceVector(tpu=8) if gang and not shared_host else rec.ResourceVector(gpu=8)
    cell = rec.CellRecord(
        id="node-a",
        provider="local",
        executor=executor,
        region="local",
        state=rec.CellState.READY,
        capacity=resources,
        allocatable=resources,
        endpoint="http://private.invalid:9000",
    )
    now = rec.utcnow()
    lease = rec.LeaseRecord(
        id="lease-a",
        workload_id=wid,
        cell_id=cell.id,
        org_id="acme",
        project_id="r",
        state=rec.LeaseState.ACTIVE,
        fencing_token="never-emit",
        resources=rec.ResourceGang(per_replica=resources),
        expires_at=now + timedelta(minutes=5),
        run_started_at=now,
    )

    async def activate():
        async with controller.repository.transaction() as tx:
            job = await tx.get_workload(wid)
            job = job.model_copy(
                update={"state": rec.WorkloadState.RUNNING, "remote_id": f"{wid}-a1-g1", "lease_id": lease.id}
            )
            pairs = [(lease, cell)]
            if gang:
                pairs = []
                for index, suffix in enumerate("ab"):
                    hosts = [f"http://{suffix}-{i if not shared_host else 0}:{9000 + i}" for i in range(2)]
                    member = cell.model_copy(
                        update={
                            "id": f"node-{suffix}",
                            "runtime_process_count": 2,
                            "provider_options": {"hosts": hosts},
                            "accelerator_type": None if shared_host else "v5p-16",
                        }
                    )
                    update = {"id": f"lease-{suffix}", "cell_id": member.id, "group_id": "group", "group_index": index}
                    pairs.append((lease.model_copy(update=update), member))
                job = job.model_copy(update={"lease_ids": ("lease-a", "lease-b")})
            for ls, node in pairs:
                await tx.put_cell(node)
                await tx.put_lease(ls)
            await tx.put_workload(job)
            topology = controller._freeze_attempt_topology(job, [node for _, node in pairs])
            topology, _ = controller._device_dispatch(job, topology, pairs)
            await tx.put_workload_topology(topology)

    asyncio.run(activate())
    return http, controller, worker, wid


def test_telemetry_phase_is_off_by_default_and_obeys_sampling_floor():
    assert EyvanSettings().device_metrics_interval_s == 0
    for interval in (float("inf"), -1, 0.1, 14.9):
        with pytest.raises(ValueError):
            EyvanSettings(device_metrics_interval_s=interval)


def test_real_device_archive_roundtrip_gaps_zero_scope_replay_and_bounds(tmp_path):
    http, controller, worker, wid = _running(tmp_path)
    phase = next(p for p in controller._leader_phases() if p.name == "device-metrics")
    assert phase.background and phase.zero_interval_disables and phase.interval_s == 15
    args = {"workload_id": wid, "attempt": 1}
    url = f"/api/v1/workloads/{wid}/device-metrics"
    failed, empty = _call(http, "device_metrics", args, headers=DEV_ALICE)
    assert not failed and empty["state"] == "unavailable" and worker.calls == 0
    assert asyncio.run(controller.collect_device_metrics_once()) == 1
    assert asyncio.run(controller.collect_device_metrics_once()) == 0
    assert worker.calls == 1
    failed, first = _call(http, "device_metrics", args, headers=DEV_ALICE)
    assert not failed and first["state"] == "partial", first
    assert first["latest_at"] and first["next_cursor"]
    item = first["devices"][0]
    assert item["latest"]["duty_cycle_percent"] == 0 and item["latest"]["power_watts"] is None
    assert item["reasons"]["power_watts"] == "unsupported" and not item["stale"]
    assert item["series"][:-1] == [None] * 5 and item["series"][-1]["hbm_used_bytes"] == 0
    assert not any(word in str(first) for word in ("private.invalid", "never-emit", "lease-a"))
    failed, second = _call(http, "device_metrics", {**args, "cursor": first["next_cursor"]}, headers=DEV_ALICE)
    assert not failed and second["as_of"] == first["as_of"] and second["next_cursor"] is None
    assert {d["device_id"] for d in first["devices"] + second["devices"]} == set(map(str, range(8)))
    for change in ({"points": 2, "cursor": first["next_cursor"]}, {"window_s": 601}, {"attempt": True}, {"offset": -1}):
        assert _call(http, "device_metrics", {**args, **change}, headers=DEV_ALICE)[0]
    other = {**args, "project_id": "other", "org_id": "acme"}
    assert _call(http, "device_metrics", other, headers=ADMIN)[1]["status"] == 404
    assert http.get(url, headers={**DEV_ALICE, "X-Eyvan-Project": "other"}).status_code == 403
    response = http.get(url, headers=DEV_ALICE, params={"attempt": 1})
    assert response.status_code == 200 and response.json()["devices"] == first["devices"]
    assert worker.calls == 1


@pytest.mark.parametrize("fault", ["foreign", "old", "offline", "duplicate", "expired", "shared", "retry", "topology"])
def test_collector_rejects_misattribution_without_affecting_a_job(tmp_path, fault):
    http, controller, worker, wid = _running(tmp_path)
    worker.fault = fault

    async def probe():
        async with controller.repository.transaction() as tx:
            lease = await tx.get_lease("lease-a")
            cell = await tx.get_cell("node-a")
            job = await tx.get_workload(wid)
            if fault == "expired":
                await tx.put_lease(lease.model_copy(update={"expires_at": rec.utcnow() - timedelta(minutes=1)}))
            if fault in {"shared", "topology"}:
                delta = {"chip_sharing": True} if fault == "shared" else {"runtime_process_count": 2}
                await tx.put_cell(cell.model_copy(update=delta))
            if fault == "retry":
                await tx.put_workload(job.model_copy(update={"generation": 2, "attempt": 2}))
        assert await controller.collect_device_metrics_once() == 0
        async with controller.repository.transaction() as tx:
            assert (await tx.get_workload(wid)).state == rec.WorkloadState.RUNNING

    asyncio.run(probe())
    failed, doc = _call(http, "device_metrics", {"workload_id": wid}, headers=DEV_ALICE)
    assert not failed and not doc["devices"] and doc["state"] == "unavailable" and "private" not in str(doc)
    assert worker.calls == int(fault in {"foreign", "old", "offline", "duplicate"})


def test_gang_inventory_uses_frozen_rank_width_instead_of_worker_count(tmp_path):
    http, controller, worker, wid = _running(tmp_path, gang=True)
    assert asyncio.run(controller.collect_device_metrics_once()) == 1
    assert worker.calls == 2
    devices = []
    args = {"workload_id": wid}
    while True:
        failed, doc = _call(http, "device_metrics", args, headers=DEV_ALICE)
        assert not failed, doc
        devices.extend((r["cell_id"], r["host_id"], r["device_id"]) for r in doc["devices"])
        if not doc["next_cursor"]:
            break
        args["cursor"] = doc["next_cursor"]
    assert devices == [(f"node-{s}", f"rank:{r}", str(i)) for s in "ab" for r in range(2) for i in range(4)]


def test_unproven_shared_gpu_offsets_are_not_sampled(tmp_path):
    _, controller, worker, _ = _running(tmp_path, gang=True, shared_host=True)
    assert asyncio.run(controller.collect_device_metrics_once()) == 0
    assert worker.calls == 0


def test_logical_local_capacity_does_not_prove_physical_device_ownership(tmp_path):
    http, controller, worker, wid = _running(tmp_path, executor="native-local")
    assert asyncio.run(controller.collect_device_metrics_once()) == 0 and worker.calls == 0
    failed, doc = _call(http, "device_metrics", {"workload_id": wid}, headers=DEV_ALICE)
    assert not failed and doc["reason"] == "no_verified_device_assignment"


def test_multislice_tpu_and_per_worker_cpu_inventory(tmp_path):
    _, controller, _, wid = _running(tmp_path)

    async def inventory():
        async with controller.repository.transaction() as tx:
            job = await tx.get_workload(wid)
            lease = await tx.get_lease("lease-a")
        tpu = rec.ResourceVector(tpu=16)
        cell = rec.CellRecord(
            id="node-a",
            provider="gcp",
            region="us-east1",
            zone="us-east1-c",
            provider_project="owner",
            capacity_backend="gcp-tpu",
            accelerator_type="v5p-16",
            capacity=tpu,
            allocatable=tpu,
            worker_count=2,
            provider_options={"node_count": 2, "node_prefix": "demo"},
            runtime_process_count=4,
        )
        grant = lease.model_copy(update={"resources": rec.ResourceGang(per_replica=tpu)})
        scopes = _scopes(job, grant, cell)
        assert [(s.host_id, s.device_id) for s in scopes] == [(f"rank:{h}", str(i)) for h in range(4) for i in range(4)]
        assert not _scopes(job, grant, cell.model_copy(update={"runtime_process_count": 2}))
        spec = job.spec.model_copy(
            update={"worker_count": 2, "worker_resource_scope": rec.WorkerResourceScope.PER_WORKER}
        )
        cpu = rec.ResourceVector(cpu=8)
        cell = cell.model_copy(update={"capacity": cpu, "allocatable": cpu, "runtime_process_count": 2})
        grant = lease.model_copy(update={"resources": rec.ResourceGang(per_replica=rec.ResourceVector(cpu=4))})
        assert len(_scopes(job.model_copy(update={"spec": spec}), grant, cell)) == 8
        assert not _scopes(job, grant, cell)

    asyncio.run(inventory())


def test_partial_window_keeps_unavailable_chips_without_synthesizing_samples(tmp_path):
    http, controller, worker, wid = _running(tmp_path, gang=True)
    worker.fault = "mixed"
    assert asyncio.run(controller.collect_device_metrics_once()) == 1
    failed, doc = _call(http, "device_metrics", {"workload_id": wid}, headers=DEV_ALICE)
    assert not failed and doc["state"] == "partial" and doc["device_count"] == 16
    missing, healthy = doc["devices"][:2]
    assert missing["device_id"] == "0" and missing["latest_at"] is None
    assert set(missing["reasons"].values()) == {"no_snapshot"}
    assert not any(missing["series"]) and all(value is None for value in missing["latest"].values())
    assert healthy["device_id"] == "1" and healthy["latest_at"] is not None


@pytest.mark.parametrize("reason", ["stale", "no_snapshot"])
def test_probe_diagnostics_never_create_measurements(tmp_path, reason):
    http, controller, worker, wid = _running(tmp_path, gang=True)
    worker.fault = reason
    assert asyncio.run(controller.collect_device_metrics_once()) == 1
    failed, doc = _call(http, "device_metrics", {"workload_id": wid}, headers=DEV_ALICE)
    assert not failed and doc["state"] == "unavailable" and doc["latest_at"] is None
    assert not doc["devices"] and doc["reason"] == reason


@pytest.mark.parametrize(
    "override", [{"lease_id": "lease-b"}, {"device_id": "44"}, {"platform": "tpu", "source": "tpu-runtime"}]
)
def test_archive_rejects_well_formed_rows_outside_original_inventory(tmp_path, override):
    http, controller, _, wid = _running(tmp_path)

    async def forge():
        async with controller.repository.transaction() as tx:
            topology = await tx.get_workload_topology(wid, 1)
        now = rec.utcnow()
        values = {
            "cell_id": "node-a",
            "host_id": "rank:0",
            "device_id": "0",
            "platform": "gpu",
            "lease_id": "lease-a",
            "workload_id": wid,
            "workload_generation": 1,
            "source": "nvidia-smi",
            "sampled_at": now,
            "available": True,
            "duty_cycle_percent": 50,
            "hbm_used_bytes": 0,
            "hbm_total_bytes": 1024,
            "reasons": dict.fromkeys(("power_watts", "temperature_celsius", "throttled", "errors"), "unsupported"),
        }
        row = DeviceSample.model_validate(values | override)
        frame = DeviceFrame(attempt=1, topology_digest=topology.digest, expected=8, observed_at=now, samples=[row])
        await controller.service.upload_managed_artifact(
            org_id="acme",
            project_id="r",
            uri=frame_uri(wid, 1, now),
            payload=frame.model_dump_json().encode(),
            actor="system:device-observer",
        )

    asyncio.run(forge())
    failed, doc = _call(http, "device_metrics", {"workload_id": wid}, headers=DEV_ALICE)
    assert not failed and doc["state"] == "unavailable" and doc["reason"] == "unreadable_frames"
