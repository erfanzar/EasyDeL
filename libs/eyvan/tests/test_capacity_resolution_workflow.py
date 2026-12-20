# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One real plane, two researchers, no fleet, fake quota and a fake worker agent."""

import json
import sys
from dataclasses import replace
from datetime import timedelta

import pytest
from click.testing import CliRunner
from starlette.testclient import TestClient
from test_capacity_autocreate import PROFILE, Discovery, quota
from test_controller import FakeAgent
from test_mcp_server import HELLO, ORIGIN, _bearer, _call

import eyvan
import eyvan.sdk.cli as cli
import eyvan.sdk.client.transport as transport
import eyvan.sdk.execution as execution
from eyvan import records as rec
from eyvan.capacity.drivers.base import ExecutionWorkloadStatus
from eyvan.config import EyvanSettings
from eyvan.server.api.app import create_app
from eyvan.server.controller import EyvanController, fleets
from eyvan.server.service._control_plane import shared


@pytest.fixture
def plane(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    billing = PROFILE | {"org_id": "acme", "project_id": "r", "runtime_python": f"3.{sys.version_info.minor}"}
    path = tmp_path / "platform.yaml"
    path.write_text(json.dumps({"version": 1, "automatic_capacity": billing}), encoding="utf-8")
    settings = EyvanSettings(
        dev_auth_enabled=True,
        team_mode=True,
        trusted_callable_projects=("acme/r",),
        artifact_store_uri=str(tmp_path / "artifacts"),
        public_url="https://plane.example.org",
        platform_config_path=str(path),
        artifact_token_key="k" * 32,
        controller_enabled=False,
    )
    discovery = Discovery(quota())
    app = create_app(settings=settings, quota_discovery=discovery)
    client = TestClient(app, base_url=ORIGIN)
    return client, settings, discovery


@pytest.mark.anyio
async def test_quota_expiring_while_waiting_for_admission_cannot_create_a_pool(plane, monkeypatch):
    client, _, discovery = plane
    alice = _bearer(client, "alice")
    svc = client.app.state.service
    now = rec.utcnow()
    discovery.rows = (replace(quota(), usage_observed_at=now - timedelta(seconds=290)),)
    lock = svc._lock_admission_scope

    async def delayed_lock(*args):
        await lock(*args)
        monkeypatch.setattr(shared, "utcnow", lambda: now + timedelta(seconds=11))

    monkeypatch.setattr(svc, "_lock_admission_scope", delayed_lock)
    target = {"accelerator_type": "v6e-8", "zone": "us-east5-b", "capacity_class": "spot"}
    scope = {"org_id": "acme", "project_id": "r", "capacity": target}
    preview = client.post("/api/v1/capacity/resolve", json=scope, headers=alice).json()
    assert preview["decision"] == "would_create", preview
    body = scope | {"capacity_fingerprint": preview["fingerprint"], "spec": HELLO}
    reply = client.post("/api/v1/workloads", json=body, headers=alice | {"Idempotency-Key": "quota-stale"})
    assert reply.status_code == 409 and "quota" in reply.text.lower(), reply.text
    assert len(discovery.calls) == 2
    async with svc.repository.transaction() as tx:
        assert not await tx.list_capacity_pools() and not await tx.list_workloads()
        assert not await tx.list_events(entity_type="capacity_pool")


@pytest.mark.anyio
async def test_exact_mcp_job_from_empty_plane_to_release(plane, monkeypatch):
    client, settings, discovery = plane
    alice = _bearer(client, "alice")
    bob = _bearer(client, "bob")
    other = _bearer(client, "outsider", project="other")
    svc = client.app.state.service
    repo = svc.repository
    agent = FakeAgent()
    controller = EyvanController(repo, svc, settings=settings, agent_factory=lambda _: agent)
    target = {"accelerator_type": "v6e-8", "zone": "us-east5-b", "capacity_class": "spot"}
    args = {"name": "job", "command": "python train.py", **target}
    failed, result = _call(client, "draft_workload", args, headers=alice)
    assert not failed, result
    draft = result["draft"]
    request = {"spec": draft["spec"], "capacity": draft["capacity"]}
    failed, preview = _call(client, "preflight_workload", request, headers=alice)
    assert not failed and preview["capacity"]["decision"] == "would_create", preview
    assert not preview["submitted"] and not preview["capacity"]["supply_guaranteed"]
    assert preview["capacity"]["estimated_cost_usd"] == 8 * PROFILE["unit_prices"]["tpu"]
    assert PROFILE["provider_account"] not in json.dumps(preview)
    async with repo.transaction() as tx:
        assert not await tx.list_capacity_pools() and not await tx.list_workloads()
        assert not await tx.list_outbox() and not await tx.list_cells()
    payload = request | {"idempotency_key": "exactly-once", "capacity_fingerprint": preview["capacity_fingerprint"]}
    failed, submitted = _call(client, "submit_workload", payload, headers=alice)
    assert not failed and submitted["submitted"], submitted
    wid = submitted["workload"]["id"]
    reads = len(discovery.calls)
    failed, replay = _call(client, "submit_workload", payload, headers=alice)
    assert not failed and replay["replayed"] and replay["workload"]["id"] == wid, replay
    lookup = {"operation": "submit_workload", "idempotency_key": "exactly-once"}
    failed, receipt = _call(client, "get_operation_receipt", lookup, headers=alice)
    assert not failed and receipt["status"] == "committed" and receipt["workload_id"] == wid, receipt
    failed, reuse = _call(client, "preflight_workload", request, headers=bob)
    assert not failed and reuse["capacity"]["decision"] == "reuse", reuse
    blocked = client.post(
        "/api/v1/capacity/resolve", json={"org_id": "acme", "project_id": "other", "capacity": target}, headers=other
    )
    assert blocked.status_code == 200 and blocked.json()["decision"] == "blocked", blocked.text
    assert preview["capacity"]["pool_id"] not in blocked.text and len(discovery.calls) == reads
    async with repo.transaction() as tx:
        (pool,) = await tx.list_capacity_pools()
        (job,) = await tx.list_workloads()
        assert job.id == wid and job.created_by == "alice" and job.resolved_pool_id == pool.id
        assert job.spec.required_labels[rec.POOL_TEMPLATE_LABEL] == pool.template_fingerprint
        assert pool.initial_target == pool.min_cells == 0 and not await tx.list_cells()
    assert (await controller.reconcile_capacity_pools_once())["launched"] == 1
    assert await controller.dispatch_outbox_once() == 1
    assert len(agent.capacity_requests) == 1
    assert [p.workload_id for p in (await controller.reconcile_once()).placements] == [wid]
    assert await controller.dispatch_outbox_once() == 1
    assert agent.submissions[0][1].spec["entrypoint"] == "python train.py"
    assert await controller.observe_workloads_once() == 1
    agent.remote_status = ExecutionWorkloadStatus.SUCCEEDED
    assert await controller.observe_workloads_once() == 1
    async with repo.transaction() as tx:
        assert (await tx.get_workload(wid)).state is rec.WorkloadState.SUCCEEDED
        (lease,) = await tx.list_leases()
        assert lease.state is rec.LeaseState.RELEASED and lease.workload_id == wid
    now = rec.utcnow()
    monkeypatch.setattr(fleets, "utcnow", lambda: now)
    assert (await controller.reconcile_capacity_pools_once())["drained"] == 0
    now += timedelta(seconds=pool.shrink_stabilization_s + 1)
    await controller.reconcile_capacity_pools_once()
    now += timedelta(seconds=pool.idle_timeout_s + 1)
    await controller.reconcile_capacity_pools_once()
    await controller.dispatch_outbox_once()
    await controller.reconcile_capacity_pools_once()
    await controller.dispatch_outbox_once()
    assert len(agent.releases) == 1
    async with repo.transaction() as tx:
        (cell,) = await tx.list_cells()
        assert cell.state is rec.CellState.DELETED
        assert (await tx.get_capacity_pool(pool.id)).enabled
    await controller.close()


@pytest.mark.anyio
async def test_cli_workspace_then_sdk_callable_share_the_same_pool(plane, tmp_path, monkeypatch):
    client, settings, discovery = plane
    alice = _bearer(client, "alice")["Authorization"].removeprefix("Bearer ")
    repo = client.app.state.service.repository
    async with repo.transaction() as tx:
        user = await tx.get_user("alice")
        await tx.put_user(user.model_copy(update={"max_tpu_units": 16, "max_cpu_units": 1024}))
    for key in ("EYVAN_FLEET", "EYVAN_DEV_USER", "EYVAN_ARTIFACT_URI", "EYVAN_CALLABLE_SIGNING_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("EYVAN_CONFIG_FILE", str(tmp_path / "context.json"))
    monkeypatch.setenv("EYVAN_TOKEN", alice)
    monkeypatch.setattr(execution, "discover_node_context", lambda env: None)
    monkeypatch.setattr(execution, "_context", None)

    def connect(*, base_url, headers, **options):
        assert base_url.rstrip("/") == settings.public_url
        return TestClient(client.app, base_url=base_url, headers=headers)

    monkeypatch.setattr(transport.httpx, "Client", connect)
    workspace = tmp_path / "code"
    workspace.mkdir()
    (workspace / "train.py").write_text("print(42)\n", encoding="utf-8")
    args = ["--url", settings.public_url, "--org", "acme", "--project", "r", "run", "--tpu", "v6e-8"]
    args += ["--zone", "us-east5-b", "--spot", "--workspace", str(workspace), "--no-wait"]
    command = ["--", "python", "train.py"]
    runner = CliRunner()
    dry = runner.invoke(cli.main, [*args, "--dry-run", *command], catch_exceptions=False)
    assert dry.exit_code == 0 and "would_create" in dry.output, dry.output
    async with repo.transaction() as tx:
        assert not await tx.list_capacity_pools() and not await tx.list_workloads()
    result = runner.invoke(cli.main, [*args, *command], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    first = json.loads(result.stdout)
    assert first["spec"]["execution"]["command"] == "python train.py" and first["spec"]["workspace"]
    reads = len(discovery.calls)
    eyvan.init(settings.public_url, org_id="acme", project_id="r", token=alice)

    @eyvan.execute(tpu="v6e-8", zone="us-east5-b", spot=True, workspace=False)
    def train():
        return 42

    second = train.submit()
    assert len(discovery.calls) == reads
    async with repo.transaction() as tx:
        (pool,) = await tx.list_capacity_pools()
        jobs = await tx.list_workloads()
        assert len(jobs) == 2 and {w.id for w in jobs} == {first["id"], second.id}
        assert {w.resolved_pool_id for w in jobs} == {pool.id}
        assert all(w.spec.allowed_zones == (pool.zone,) and w.created_by == "alice" for w in jobs)
        assert not await tx.list_outbox()
