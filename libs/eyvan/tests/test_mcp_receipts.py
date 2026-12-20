# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reconcile a lost write response without submitting anything or exposing another actor's key."""

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import timedelta

import pytest
from test_mcp_deployment_lifecycle import _apply, _decision
from test_mcp_deployment_lifecycle import active as active
from test_mcp_deployments import serving as serving
from test_mcp_recovery import CHECKPOINT, OPERATOR, _seed
from test_mcp_server import DEV_ALICE, HELLO, _bearer, _call, _client, _rpc

from eyvan import records as rec
from eyvan.server.api.mcp_routes import TOOLS, McpScope, call_tool
from eyvan.server.persistence.sqlite_migration import LocalSqliteRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service._control_plane.shared import storage_scope
from eyvan.server.service.errors import AuthorizationError

pytestmark = pytest.mark.fast
SCOPE = {"org_id": "acme", "project_id": "r"}
BOB = DEV_ALICE | {"X-Eyvan-User": "bob"}
KEY = "before-send-34"
SUBMIT = {"spec": HELLO, "idempotency_key": KEY}
QUERY = {"operation": "submit_workload", "idempotency_key": KEY}
MISSING = {"operation": "submit_workload", "status": "not_found_or_expired"}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))


def _lookup(http, args=QUERY, headers=DEV_ALICE):
    result = _rpc(
        http,
        "tools/call",
        {"name": "get_operation_receipt", "arguments": args},
        headers={**headers, "MCP-Protocol-Version": "2025-06-18"},
    ).json()["result"]
    assert result["isError"] is False, result
    assert result["structuredContent"] == json.loads(result["content"][0]["text"])
    return result["structuredContent"]


def test_catalog_only_offers_curated_keyed_writes():
    tool = TOOLS["get_operation_receipt"]
    assert tool.annotations["readOnlyHint"] and tool.scoped
    operations = tool.input_schema["properties"]["operation"]["enum"]
    assert set(operations) == {
        name
        for name, entry in TOOLS.items()
        if not entry.annotations["readOnlyHint"]
        and name != "eyvan_api_call"
        and "idempotency_key" in entry.input_schema["properties"]
    }
    http = _client()
    for params in ({"operation": "eyvan_api_call"}, {"operation": "inference.approval"}, {"idempotency_key": " "}):
        failed, detail = _call(http, "get_operation_receipt", QUERY | params, headers=DEV_ALICE)
        assert failed and detail["status"] == 400


def test_lost_reply_and_same_project_collision_never_adopt_another_actor(monkeypatch):
    http = _client()
    svc = http.app.state.service
    original = svc.submit_workload

    async def lose(*args, **kwargs):
        await original(*args, **kwargs)
        raise RuntimeError("transport went away")

    with monkeypatch.context() as patch:
        patch.setattr(svc, "submit_workload", lose)
        failed, unknown = _call(http, "submit_workload", SUBMIT, headers=DEV_ALICE)
    assert failed and unknown["type"] == "WriteOutcomeUnknown"
    assert unknown["next_action"] == {"tool": "get_operation_receipt", "arguments": QUERY | SCOPE}
    result = _lookup(http)
    wid = result["workload_id"]
    assert result == {"operation": "submit_workload", "status": "committed", "workload_id": wid, "state": "pending"}
    assert _lookup(http, headers=BOB) == MISSING
    for headers, request in ((BOB, SUBMIT), (DEV_ALICE, SUBMIT | {"spec": HELLO | {"name": "different"}})):
        failed, error = _call(http, "submit_workload", request, headers=headers)
        assert failed and error["status"] == 409 and wid not in str(error)
    failed, error = _call(http, "get_operation_receipt", QUERY | {**SCOPE, "project_id": "other"}, headers=BOB)
    assert failed and error["status"] == 403 and wid not in str(error)
    other = BOB | {"X-Eyvan-Project": "other"}
    assert _lookup(http, headers=other) == MISSING
    failed, created = _call(http, "submit_workload", SUBMIT, headers=other)
    assert not failed and created["workload"]["id"] != wid
    assert _lookup(http, headers=other)["workload_id"] == created["workload"]["id"]
    assert _lookup(http) == result


def test_lifecycle_proof_belongs_to_operator_not_workload_owner():
    http = _client()
    failed, first = _call(http, "submit_workload", SUBMIT, headers=DEV_ALICE)
    assert not failed
    wid = first["workload"]["id"]
    args = {"workload_id": wid, "idempotency_key": KEY}
    failed, cancelled = _call(http, "cancel_workload", args, headers=BOB)
    assert not failed and not cancelled["replayed"]
    query = QUERY | {"operation": "cancel_workload"}
    assert _lookup(http, query, BOB) == {
        "operation": "cancel_workload",
        "status": "committed",
        "state": "cancelled",
        "workload_id": wid,
    }
    assert _lookup(http, query) == MISSING | {"operation": "cancel_workload"}
    failed, error = _call(http, "cancel_workload", args, headers=DEV_ALICE)
    assert failed and error["status"] == 409
    assert _lookup(http)["state"] == "cancelled"


@asynccontextmanager
async def _open(tmp_path):
    repo = LocalSqliteRepository(tmp_path / "receipts.sqlite3")
    await repo.open()
    try:
        yield ControlPlaneService(repo)
    finally:
        await repo.close()


async def _receipt(svc, args=QUERY):
    result = await call_tool(
        TOOLS["get_operation_receipt"],
        args,
        service=svc,
        principal=OPERATOR,
        scope=McpScope(**SCOPE, credential_grants=OPERATOR.grants),
    )
    assert not result["isError"], result
    return json.loads(result["content"][0]["text"])


async def test_concurrent_commit_reopen_and_pruning_have_one_underlying_effect(tmp_path):
    async with _open(tmp_path) as svc:

        async def submit():
            return await svc.submit_workload(
                OPERATOR, **SCOPE, spec=rec.WorkloadDefinition.model_validate(HELLO), idempotency_key=KEY
            )

        replies = await asyncio.gather(submit(), submit())
        assert sorted(replayed for _, replayed in replies) == [False, True]

    # No in-process state or request payload is available to the recovering client.
    async with _open(tmp_path) as svc:
        receipt = await _receipt(svc)
        assert receipt["status"] == "committed"
        assert await _receipt(svc) == receipt
        async with svc.repository.transaction() as tx:
            (job,) = await tx.list_workloads(**SCOPE)
            assert job.id == receipt["workload_id"]
            assert [event.action for event in await tx.list_events(**SCOPE)] == ["workload.submitted"]
            assert await tx.prune_idempotency(before=rec.utcnow() + timedelta(days=1)) == 1
        assert await _receipt(svc) == MISSING
        assert await svc.list_workloads(OPERATOR, **SCOPE) == [job]


async def test_legacy_mutation_without_actor_proof_and_revoked_grant(tmp_path):
    async with _open(tmp_path) as svc:
        job = await _seed(svc)
        async with svc.repository.transaction() as tx:
            await svc._record_idempotency(
                tx, storage_scope("acme", "r"), "workload.cancel", KEY, "fp", "workload", job.id
            )
        cancellation = {"operation": "cancel_workload"}
        assert await _receipt(svc, QUERY | cancellation) == MISSING | cancellation
        await svc.submit_workload(OPERATOR, **SCOPE, spec=job.spec, idempotency_key=KEY)
        with pytest.raises(AuthorizationError):
            await svc.get_operation_receipt(OPERATOR, **QUERY, scope=("acme", "r"), credential_grants=())


@pytest.mark.parametrize("operation", ["submit_workload", "cancel_workload"])
async def test_public_receipt_loses_durable_grant_without_reissuing_write(operation):
    http = _client(controller_enabled=False)
    svc = http.app.state.service
    # Keep a real personal token valid, but grant no credential-carried access to the target project.
    token = _bearer(http, "alice", project="other", role="project_viewer")
    admin = rec.Principal(subject="root", grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))
    record = rec.RoleGrantRecord(subject="alice", grant=OPERATOR.grants[0], granted_by=admin.subject)
    granted, replayed = await svc.issue_role_grant(admin, record, idempotency_key="receipt-access")
    assert granted.key == record.key and not replayed

    failed, submitted = _call(http, "submit_workload", SUBMIT | SCOPE, headers=token)
    assert not failed and not submitted["replayed"], submitted
    wid = submitted["workload"]["id"]
    state = "pending"
    actions = ["workload.submitted"]
    if operation == "cancel_workload":
        failed, cancelled = _call(http, operation, {"workload_id": wid, "idempotency_key": KEY} | SCOPE, headers=token)
        assert not failed and not cancelled["replayed"], cancelled
        state = "cancelled"
        actions.append("workload.cancel_requested")

    async def evidence():
        async with svc.repository.transaction() as tx:
            return (
                await tx.list_workloads(**SCOPE),
                await tx.list_events(),
                await tx.list_outbox(),
                await tx.get_idempotency(storage_scope(**SCOPE), f"workload.{operation.split('_')[0]}", KEY),
            )

    before = await evidence()
    workloads, events, outbox, binding = before
    assert len(workloads) == 1 and workloads[0].id == wid and workloads[0].state == state
    assert [event.action for event in events if event.action.startswith("workload.")] == actions
    assert outbox == [] and binding is not None and binding.resource_id == wid
    query = QUERY | SCOPE | {"operation": operation}
    for _ in range(2):
        assert _lookup(http, query, token) == {
            "operation": operation,
            "status": "committed",
            "workload_id": wid,
            "state": state,
        }
    assert await evidence() == before

    assert await svc.revoke_role_grant(admin, record.key)
    revoked = await evidence()
    assert (revoked[0], revoked[2], revoked[3]) == (workloads, outbox, binding)
    assert len(revoked[1]) == len(events) + 1
    assert [event.action for event in revoked[1] if event not in events] == ["grant.revoked"]
    # The same credential still authenticates; it can no longer disclose this target's receipt.
    for _ in range(2):
        response = _rpc(
            http,
            "tools/call",
            {"name": "get_operation_receipt", "arguments": query},
            headers=token | {"MCP-Protocol-Version": "2025-06-18"},
        )
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["isError"] is True
        detail = json.loads(result["content"][0]["text"])
        assert result["structuredContent"] == detail
        assert detail["status"] == 403 and detail["type"] == "AuthorizationError"
        assert wid not in response.text and "workload_id" not in response.text
    assert await evidence() == revoked


async def test_retry_receipt_survives_restart_without_a_second_generation(tmp_path):
    async with _open(tmp_path) as svc:
        await _seed(svc, state="failed", spec={"max_failure_retries": 1})
        updated, _ = await svc.retry_workload(OPERATOR, "w", expected_generation=1, mode="fresh", idempotency_key=KEY)
    async with _open(tmp_path) as svc:
        assert await _receipt(svc, QUERY | {"operation": "retry_workload"}) == {
            "status": "committed",
            "operation": "retry_workload",
            "workload_id": "w",
            "state": "pending",
        }
        assert (await svc.get_workload(OPERATOR, "w")).generation == updated.generation == 2


async def test_checkpoint_receipt_does_not_log_or_duplicate_the_command(tmp_path):
    async with _open(tmp_path) as svc:
        await _seed(svc, state="running", spec=CHECKPOINT, remote_id="private-remote", lease_id="lease")
        await svc.checkpoint_workload(OPERATOR, "w", expected_generation=1, idempotency_key=KEY)
        receipt = await _receipt(svc, QUERY | {"operation": "checkpoint_workload"})
        assert receipt == {
            "operation": "checkpoint_workload",
            "status": "committed",
            "workload_id": "w",
            "state": "checkpointing",
        }
        async with svc.repository.transaction() as tx:
            (command,) = await tx.list_outbox()
            assert command.topic == "workload.checkpoint"


def test_reviewed_creation_and_change_only_return_live_deployment_identity(active):
    http, token, did = active
    args = _decision(active, "scale", desired_replicas=2)
    _apply(active, args)
    http.cookies.clear()
    other = _bearer(http, "bob")
    for operation, key in (("create_deployment", "safe-retry"), ("apply_deployment_change", args["idempotency_key"])):
        query = {"operation": operation, "idempotency_key": key}
        result = _lookup(http, query, token)
        assert set(result) == {"status", "operation", "deployment_id", "state"}
        assert result["status"] == "committed" and result["deployment_id"] == did
        assert _lookup(http, query, other) == MISSING | {"operation": operation}
