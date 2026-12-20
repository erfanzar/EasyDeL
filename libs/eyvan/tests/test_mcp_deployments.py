# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""An MCP bearer can spend an interactive decision, never manufacture one."""

import asyncio
import json
from datetime import timedelta

import pytest
from test_controller import FakeAgent
from test_eval_kickoff_api import _serve_config
from test_mcp_fleet_preview import ADMIN, _pool
from test_mcp_server import ORIGIN, PASSWORD, _bearer, _call, _client, _rpc

from eyvan import records as rec
from eyvan.capacity.planning import CapacitySimulation
from eyvan.server.controller import EyvanController
from eyvan.server.service._control_plane import shared

APPROVE = "/api/v1/inference/deployment-approvals"
DEPLOYMENTS = "/api/v1/inference/deployments"
SCOPE = {"org_id": "acme", "project_id": "r"}
REVIEWER = SCOPE | {"expected_subject": "alice"}
BROWSER = {"Origin": ORIGIN}


def _supply(http, rate=2.0):
    async def put():
        async with http.app.state.service.repository.transaction() as tx:
            pool = _pool().model_copy(update={"capacity_class": rec.CapacityClass.SPOT, "unit_prices": {"tpu": rate}})
            await tx.put_capacity_pool(pool)

    asyncio.run(put())


@pytest.fixture
def serving(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    http = _client(public_url=ORIGIN)
    token = _bearer(http, "alice")
    _supply(http)
    created = http.post(
        "/api/v1/workflows",
        headers=token,
        json={
            **SCOPE,
            "name": "reviewed",
            "elarge_config": _serve_config(),
            "runtime": {"install_mode": "preinstalled"},
            "hardware": {"fleet": "research", "shape": "v6e-8", "pods": 1},
            "environment": {"PRIVATE_LABEL": "never-echo-in-a-receipt"},
        },
    )
    assert created.status_code == 201, created.text
    login = http.post("/api/v1/team/login", json={"email": "alice@example.com", "password": PASSWORD})
    assert login.status_code == 200 and http.cookies
    spec = {
        "name": "Reviewed deployment",
        "slug": "reviewed",
        "engine_spec": {"workflow_id": created.json()["workflow"]["id"], "workflow_version": 1},
        "capacity_policy": {"fleet": "research", "shape": "v6e-8", "pods": 1},
        "autoscale_policy": {"min_replicas": 1, "target_replicas": 1, "max_replicas": 2},
        "max_hourly_cost": 32,
    }
    return http, token, spec


def _approve(http, spec):
    approved = http.post(APPROVE, json=REVIEWER | spec, headers=BROWSER)
    assert approved.status_code == 201, approved.text
    assert approved.headers["cache-control"] == "no-store"
    row = approved.json()
    assert row["max_pods"] == 2 and row["expires_at"] and "api_key" not in approved.text
    return {"approval_id": row["approval_id"], "spec": spec, "idempotency_key": "safe-retry"}


def _create(http, headers, args, expected=None):
    response = _rpc(
        http,
        "tools/call",
        {"name": "create_deployment", "arguments": args},
        headers={**headers, "MCP-Protocol-Version": "2025-06-18"},
    ).json()
    assert "result" in response, response
    result = response["result"]
    data = json.loads(result["content"][0]["text"])
    assert result["structuredContent"] == data
    assert not any(word in json.dumps(result) for word in ("api_key", "never-echo", "hidden.local", "secret_mounts"))
    assert result["isError"] is (expected is not None), data
    if expected:
        assert data["status"] == expected, data
    return data


def test_review_does_not_skip_unresolved_runtime_installation(serving, monkeypatch):
    http, token, spec = serving
    service = http.app.state.service
    hydrate = service._hydrate_and_validate_engine_spec

    async def unresolved(*args, **kwargs):
        engine = await hydrate(*args, **kwargs)
        runtime = rec.EasyDeLRuntimeSpec(install_mode="easydel_setup", ref="main", pin_ref=False)
        return engine.model_copy(update={"easydel_runtime": runtime})

    monkeypatch.setattr(service, "_hydrate_and_validate_engine_spec", unresolved)
    failed, result = _call(http, "preview_deployment", {"spec": spec}, headers=token)
    assert failed and result["status"] == 409, result
    response = http.post(APPROVE, json=REVIEWER | spec, headers=BROWSER)
    assert response.status_code == 409 and "commit" in response.text


def test_approval_is_browser_only_bounded_and_not_a_submit(serving):
    http, token, spec = serving
    assert http.post(APPROVE, headers=token | BROWSER, json=SCOPE | spec).status_code == 401
    assert http.post(APPROVE, json=SCOPE | spec).status_code == 403
    denied, reason = _call(
        http, "eyvan_api_call", {"method": "POST", "path": APPROVE, "body": SCOPE | spec}, headers=token
    )
    assert denied and reason["status"] == 403
    assert http.post(APPROVE, headers=BROWSER, json=SCOPE | spec).status_code == 422
    assert http.post(APPROVE, headers=BROWSER, json=REVIEWER | spec | {"expected_subject": "bob"}).status_code == 409
    assert http.post(APPROVE, headers=BROWSER, json=REVIEWER | spec | {"max_hourly_cost": 31}).status_code == 409
    for unsafe in ({"model": "file:///artifact"}, {"command_override": "exit 1"}, {"workflow_version": True}):
        body = REVIEWER | spec | {"engine_spec": spec["engine_spec"] | unsafe}
        assert http.post(APPROVE, headers=BROWSER, json=body).status_code == 422
    _approve(http, spec)
    assert http.get(DEPLOYMENTS, headers=token).json() == []
    failed, preview = _call(http, "preview_deployment", {"spec": spec}, headers=token)
    assert not failed and not preview["submitted"] and preview["projected_max_hourly_cost"] == 32
    assert preview["requires_dashboard_approval"] and preview["max_pods"] == 2


def test_single_use_replay_and_human_key_handoff(serving, monkeypatch):
    http, token, spec = serving
    args = _approve(http, spec)
    _create(http, token, args | {"confirm": True}, 400)
    _create(http, token, args | {"spec": spec | {"slug": "another"}}, 409)
    _create(http, token, args | {"spec": spec | {"engine_spec": {"model": "unapproved"}}}, 422)
    first = _create(http, token, args)
    assert first["replayed"] is False and first["state"] == "active"
    assert first["deployment_endpoint_path"] == "/inference/reviewed/v1" and first["idempotency_key"] == "safe-retry"
    assert _create(http, token, args) == first | {"replayed": True}
    _create(http, token, args | {"idempotency_key": "second"}, 409)
    deployments = http.get(DEPLOYMENTS, headers=token).json()
    assert len(deployments) == 1 and deployments[0]["deployment"]["id"] == first["deployment_id"]
    path = f"{DEPLOYMENTS}/{first['deployment_id']}/api-key/reveal"
    assert http.post(path, headers=token).status_code in (401, 403)
    key = http.post(path, headers=BROWSER).json()["api_key"]
    assert key and key not in json.dumps(first)
    failed, rows = _call(http, "eyvan_api_get", {"path": DEPLOYMENTS}, headers=token)
    assert not failed and key not in json.dumps(rows) and "never-echo" not in json.dumps(rows)
    now = shared.utcnow()
    monkeypatch.setattr(shared, "utcnow", lambda: now + timedelta(hours=1))
    assert _create(http, token, args) == first | {"replayed": True}


def test_expiry_tenant_owner_and_repricing_are_fenced(serving, monkeypatch):
    http, token, spec = serving
    args = _approve(http, spec)
    http.cookies.clear()
    bob = _bearer(http, "bob")
    _create(http, bob, args, 403)
    _create(http, token, args | {"org_id": "acme", "project_id": "foreign"}, 403)
    _supply(http, 1.0)
    _create(http, token, args, 409)
    _supply(http)
    now = shared.utcnow()
    monkeypatch.setattr(shared, "utcnow", lambda: now + timedelta(hours=1))
    _create(http, token, args, 409)
    assert http.get(DEPLOYMENTS, headers=token).json() == []


def test_team_bearer_cannot_bypass_via_raw_rest_create(serving):
    http, token, spec = serving
    body = SCOPE | {k: v for k, v in spec.items() if k != "max_hourly_cost"}
    assert http.post(DEPLOYMENTS, headers=token, json=body).status_code in (401, 403)
    assert http.get(DEPLOYMENTS, headers=token).json() == []


def test_create_lost_response_has_recovery_receipt(serving, monkeypatch):
    http, token, spec = serving
    args = _approve(http, spec)
    service = http.app.state.service
    original = service.create_reviewed_deployment

    async def lose_response(*a, **kw):
        await original(*a, **kw)
        raise RuntimeError("never-echo")

    with monkeypatch.context() as patch:
        patch.setattr(service, "create_reviewed_deployment", lose_response)
        lost = _create(http, token, args, 500)
        assert lost["type"] == "WriteOutcomeUnknown" and lost["idempotency_key"] == "safe-retry"
    assert _create(http, token, args)["replayed"]
    assert len(http.get(DEPLOYMENTS, headers=token).json()) == 1


def test_invalid_replica_order_fails_before_approval(serving):
    http, _, spec = serving
    spec["autoscale_policy"]["min_replicas"] = 2
    assert http.post(APPROVE, headers=BROWSER, json=REVIEWER | spec).status_code == 422


def test_reviewed_replica_never_races_two_paid_zones(serving):
    http, token, spec = serving
    service = http.app.state.service

    async def add_alternate():
        async with service.repository.transaction() as tx:
            pool = await tx.get_capacity_pool("pool")
            await tx.put_capacity_pool(pool.model_copy(update={"id": "pool-2", "zone": "us-east5-b"}))

    asyncio.run(add_alternate())
    did = _create(http, token, _approve(http, spec))["deployment_id"]

    async def demand():
        rep = await service.spawn_inference_replica(did)
        async with service.repository.transaction() as tx:
            return await tx.get_workload(rep.replica_id)

    child = asyncio.run(demand())
    counts = {"pool": [1], "pool-2": []}
    ids = {"pool": [child.id], "pool-2": []}
    CapacitySimulation._race_alternates(counts, ids, by_workload_id={child.id: child}, race_width=2)
    assert counts == {"pool": [1], "pool-2": []}
    assert rec.POOL_ALTERNATES_LABEL not in child.spec.required_labels


def test_reviewed_replica_spawn_rechecks_price_and_capacity(serving):
    http, token, spec = serving
    did = _create(http, token, _approve(http, spec))["deployment_id"]
    service = http.app.state.service
    _supply(http, 3.0)
    with pytest.raises(shared.ConflictError):
        asyncio.run(service.spawn_inference_replica(did))
    _supply(http)
    assert asyncio.run(service.spawn_inference_replica(did, is_surge=True)) is None
    assert asyncio.run(service.spawn_inference_replica(did))
    assert asyncio.run(service.spawn_inference_replica(did)) is None


@pytest.mark.parametrize("manual", [False, True])
def test_review_excludes_automatic_supply_before_race_width(serving, manual):
    http, token, spec = serving
    service = http.app.state.service

    async def add_automatic():
        async with service.repository.transaction() as tx:
            pool = await tx.get_capacity_pool("pool")
            automatic = pool.model_copy(
                update={
                    "id": "aaa-auto" if manual else pool.id,
                    "owner_org_id": "acme",
                    "automatic_project_id": "r",
                    "automatic_policy_id": "spot",
                    "unit_prices": {"tpu": 1.0},
                }
            )
            await tx.put_capacity_pool(automatic)

    asyncio.run(add_automatic())
    failed, preview = _call(http, "preview_deployment", {"spec": spec}, headers=token)
    if not manual:
        assert failed and preview["status"] == 409
        assert http.post(APPROVE, json=REVIEWER | spec, headers=BROWSER).status_code == 409
        return
    assert not failed and preview["projected_max_hourly_cost"] == 32
    did = _create(http, token, _approve(http, spec))["deployment_id"]

    async def check_pin():
        rep = await service.spawn_inference_replica(did)
        async with service.repository.transaction() as tx:
            child = await tx.get_workload(rep.replica_id)
            assert child.spec.required_labels[rec.POOL_LABEL] == "pool"

    asyncio.run(check_pin())


@pytest.mark.parametrize("rate", [6.0, 3.0, 0.0, 2.0])
def test_reviewed_pending_replica_lease_checks_actual_cell_at_max_scale(serving, rate):
    http, token, spec = serving
    service = http.app.state.service
    did = _create(http, token, _approve(http, spec))["deployment_id"]

    async def place():
        rep = await service.spawn_inference_replica(did)
        async with service.repository.transaction() as tx:
            child = await tx.get_workload(rep.replica_id)
            pool = await tx.get_capacity_pool("pool")
            # The pool still quotes $16. Only the landed cell has drifted.
            cell = pool.make_cell("warm").model_copy(update={"state": rec.CellState.READY, "unit_prices": {"tpu": rate}})
            await tx.put_cell(cell)
        (decision,) = (await service.schedule_once(ADMIN)).placements
        proposal = service._lease_from_proposal(
            child, decision.lease, cell, rec.utcnow() + timedelta(hours=1), fencing_token="test"
        )
        assert proposal.hourly_cost == 8 * rate
        if rate == 2.0:
            scheduler = service.scheduler
            service.scheduler = None
            free = proposal.model_copy(update={"hourly_cost": 0, "reserved_cost": 0})
            with pytest.raises(shared.ConflictError, match="scheduler validation"):
                await service.create_lease(ADMIN, free, idempotency_key="free")
            service.scheduler = scheduler
            stored, _ = await service.create_lease(ADMIN, proposal, idempotency_key="place")
            assert stored.hourly_cost == 16
            return
        with pytest.raises(shared.ConflictError, match="hourly ceiling" if rate else "priced Spot"):
            await service.create_lease(ADMIN, proposal, idempotency_key="place")
        async with service.repository.transaction() as tx:
            assert not await tx.list_leases()
            assert (await tx.get_workload(child.id)).state is rec.WorkloadState.PENDING

    asyncio.run(place())


def test_reviewed_pending_replica_acquisition_rechecks_repriced_pool(serving):
    http, token, spec = serving
    service = http.app.state.service
    did = _create(http, token, _approve(http, spec))["deployment_id"]
    rep = asyncio.run(service.spawn_inference_replica(did))
    _supply(http, 6.0)

    async def acquire():
        async with service.repository.transaction() as tx:
            pool = await tx.get_capacity_pool("pool")
            cell = pool.make_cell("cold", autoscale_request_workload_id=rep.replica_id)
        with pytest.raises(shared.ConflictError, match="hourly ceiling"):
            await service.upsert_cell(ADMIN, cell, idempotency_key="cold")
        async with service.repository.transaction() as tx:
            assert not await tx.list_cells()

    asyncio.run(acquire())


@pytest.mark.parametrize("rate", [2.0, 6.0])
def test_reviewed_pending_replica_rechecks_manual_capacity_at_dispatch(serving, rate):
    http, token, spec = serving
    service = http.app.state.service
    did = _create(http, token, _approve(http, spec))["deployment_id"]

    async def dispatch():
        rep = await service.spawn_inference_replica(did)
        async with service.repository.transaction() as tx:
            pool = await tx.get_capacity_pool("pool")
        cell = pool.make_cell("cold", autoscale_request_workload_id=rep.replica_id)
        stored, _ = await service.upsert_cell(ADMIN, cell, idempotency_key="cold")
        # A queued capacity.apply is not permission to spend at a new price.
        async with service.repository.transaction() as tx:
            prices = {"unit_prices": {"tpu": rate}}
            await tx.put_capacity_pool(pool.model_copy(update=prices))
            await tx.put_cell(stored.model_copy(update=prices))
        agent = FakeAgent()
        controller = EyvanController(service.repository, service, agent_factory=lambda _: agent)
        try:
            await controller.dispatch_outbox_once()
            assert [cid for cid, _ in agent.capacity_requests] == ([cell.id] if rate == 2.0 else [])
        finally:
            await controller.close()

    asyncio.run(dispatch())
