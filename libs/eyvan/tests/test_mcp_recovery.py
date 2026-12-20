# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generation-fenced recovery through MCP handlers and the real in-memory lifecycle."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
from test_mcp_server import ADMIN, HELLO, _call, _client

from eyvan import records as rec
from eyvan.server.api import mcp_workloads as tools
from eyvan.server.api.mcp_routes import McpScope, McpToolError
from eyvan.server.service._control_plane.shared import storage_scope
from eyvan.server.service.errors import AuthorizationError, ConflictError, InputError

pytestmark = pytest.mark.anyio
SCOPE = McpScope("acme", "r")
TARGET = {"workload_id": "w"}
REQUEST = TARGET | {"expected_generation": 1, "confirm": True, "idempotency_key": "one-request"}
FRESH = REQUEST | {"mode": "fresh"}
CHECKPOINT = {"checkpointable": True, "checkpoint_hook": "private-hook", "checkpoint_output_uri": "gs://private-path"}


def _principal(role):
    return rec.Principal(subject="alice", grants=(rec.RoleGrant(role=role, org_id="acme", project_id="r"),))


OPERATOR = _principal(rec.Role.PROJECT_OPERATOR)
VIEWER = _principal(rec.Role.PROJECT_VIEWER)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def svc(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    return _client().app.state.service


async def _seed(svc, *, spec=None, **fields):
    wl = rec.WorkloadRecord(
        id="w",
        org_id="acme",
        project_id="r",
        created_by="alice",
        spec=rec.WorkloadDefinition.model_validate(HELLO | (spec or {})),
        **fields,
    )
    async with svc.repository.transaction() as tx:
        await tx.put_workload(wl)
        if wl.lease_id:
            resources = rec.ResourceLimits(cpu=1)
            await tx.put_cell(
                rec.CellRecord(
                    id="cell",
                    provider="local",
                    region="local",
                    capacity=resources,
                    allocatable=resources,
                    state=rec.CellState.READY,
                )
            )
            await tx.put_lease(
                rec.LeaseRecord(
                    id=wl.lease_id,
                    workload_id=wl.id,
                    org_id=wl.org_id,
                    project_id=wl.project_id,
                    cell_id="cell",
                    state=rec.LeaseState.ACTIVE,
                    resources=wl.spec.gang,
                    fencing_token="private-token",
                    expires_at=rec.utcnow() + timedelta(hours=1),
                )
            )
    return wl


async def test_status_distinguishes_defaults_from_effective_budgets_and_manual_debit(svc):
    await _seed(
        svc,
        state="failed",
        spec={"max_failure_retries": 1, "max_retries": 2},
        failure_count=1,
        capacity_loss_count=1,
        preemption_count=3,
    )
    status = await tools.recovery_status(svc, VIEWER, SCOPE, TARGET)
    assert status["retry_budgets"] == {
        "failure": {"used": 1, "ceiling": 1, "remaining": 0},
        "capacity_loss": {"used": 1, "ceiling": 2, "remaining": 1},
        "preemption": {"used": 3, "ceiling": 10, "remaining": 7},
    }
    assert status["defaults"]["workload_spec"]["max_retries"] == 0
    assert status["defaults"]["pool_submission"]["max_retries"] == rec.DEFAULT_MAX_RETRIES
    assert status["supported_retry_modes"] == ["fresh"]
    assert status["manual_retry_counter"] == "capacity_loss_count"
    assert not status["checkpoint_eligible"] and not status["resume_confirmed"]
    await tools.retry_workload(svc, OPERATOR, SCOPE, FRESH)
    wl = await svc.get_workload(VIEWER, "w")
    assert (wl.capacity_loss_count, wl.failure_count, wl.preemption_count) == (2, 1, 3)


@pytest.mark.parametrize("action", ["checkpoint_workload", "retry_workload"])
async def test_requires_exact_confirmation_generation_and_stable_key(svc, action):
    call = getattr(tools, action)
    args = FRESH if action == "retry_workload" else REQUEST
    for key in args:
        with pytest.raises(McpToolError):
            await call(svc, OPERATOR, SCOPE, {k: v for k, v in args.items() if k != key})
    for value in (True, "1", 1.0, -1, 0, None):
        with pytest.raises(McpToolError):
            await call(svc, OPERATOR, SCOPE, args | {"expected_generation": value})
    for bad in ({"confirm": 1}, {"confirm": False}, {"idempotency_key": " "}, {"idempotency_key": "token=secret"}):
        with pytest.raises(McpToolError):
            await call(svc, OPERATOR, SCOPE, args | bad)
    if action == "retry_workload":
        with pytest.raises(McpToolError):
            await call(svc, OPERATOR, SCOPE, args | {"mode": "auto"})


@pytest.mark.parametrize("retry", [False, True])
async def test_replay_is_original_receipt_not_live_state_and_requires_operate(svc, retry):
    if retry:
        await _seed(svc, state="cancelled", spec={"max_retries": 1})
        call, args = tools.retry_workload, FRESH
    else:
        await _seed(svc, state="running", spec=CHECKPOINT, remote_id="private-remote", lease_id="lease")
        call, args = tools.checkpoint_workload, REQUEST
        status = await tools.recovery_status(svc, VIEWER, SCOPE, TARGET)
        assert status["checkpoint_eligible"] and "private-" not in json.dumps(status)
    with pytest.raises(AuthorizationError):
        await call(svc, VIEWER, SCOPE, args)
    with pytest.raises(ConflictError, match="generation"):
        await call(svc, OPERATOR, SCOPE, args | {"expected_generation": 2})
    result = await call(svc, OPERATOR, SCOPE, args)
    assert result["replayed"] is False and "private-" not in json.dumps(result)
    assert result["generation"] == (2 if retry else 1)
    async with svc.repository.transaction() as tx:
        wl = await tx.get_workload("w")
        assert wl.state == (rec.WorkloadState.PENDING if retry else rec.WorkloadState.CHECKPOINTING)
        assert wl.generation == result["generation"]
        assert [cmd.topic for cmd in await tx.list_outbox()] == ([] if retry else ["workload.checkpoint"])
        before = await tx.list_events()
        newer = wl.model_copy(update={"generation": 5, "state": rec.WorkloadState.SUCCEEDED})
        await tx.put_workload(newer)
    with pytest.raises(AuthorizationError):
        await call(svc, VIEWER, SCOPE, args)
    with pytest.raises(AuthorizationError):
        await call(svc, OPERATOR, McpScope("acme", "other"), args)
    with pytest.raises(ConflictError, match="different request"):
        await call(svc, OPERATOR.model_copy(update={"subject": "bob"}), SCOPE, args)
    with pytest.raises(ConflictError, match="different request"):
        await call(svc, OPERATOR, SCOPE, args | {"expected_generation": 5})
    if retry:
        with pytest.raises(ConflictError, match="different request"):
            await call(svc, OPERATOR, SCOPE, args | {"mode": "resume"})
    assert await call(svc, OPERATOR, SCOPE, args) == result | {"replayed": True}
    async with svc.repository.transaction() as tx:
        assert await tx.get_workload("w") == newer
        assert await tx.list_events() == before
        assert len(await tx.list_outbox()) == (0 if retry else 1)


@pytest.mark.parametrize("uri", [None, "gs://private-checkpoint"])
async def test_no_restore_contract_means_no_resume_or_implicit_fallback(svc, uri):
    wl = await _seed(svc, state="failed", spec=CHECKPOINT | {"max_failure_retries": 1}, checkpoint_uri=uri)
    status = await tools.recovery_status(svc, VIEWER, SCOPE, TARGET)
    assert status["checkpoint_recorded"] == bool(uri) and status["resume_confirmed"] is False
    assert status["supported_retry_modes"] == ([] if uri else ["fresh"])
    assert "private-" not in json.dumps(status)
    with pytest.raises(ConflictError, match="resume"):
        await tools.retry_workload(svc, OPERATOR, SCOPE, REQUEST | {"mode": "resume"})
    if uri:
        with pytest.raises(ConflictError, match="checkpoint"):
            await tools.retry_workload(svc, OPERATOR, SCOPE, FRESH)
    assert await svc.get_workload(VIEWER, "w") == wl


def test_selected_project_limits_workload_views_and_cancel_for_admin(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    client = _client()
    selected = {"org_id": "acme", "project_id": "r"}
    failed, receipt = _call(client, "submit_workload", {"spec": HELLO, **selected}, headers=ADMIN)
    assert not failed, receipt
    target = {"workload_id": receipt["workload"]["id"]}
    other = {**ADMIN, "X-Eyvan-Org": "acme", "X-Eyvan-Project": "s"}
    for action in ("get_workload", "get_workload_logs", "recovery_status", "diagnose_workload", "cancel_workload"):
        failed, detail = _call(client, action, target, headers=other)
        assert failed and detail["status"] in {403, 404}, (action, detail)
    failed, workload = _call(client, "get_workload", {**target, **selected}, headers=ADMIN)
    assert not failed and workload["state"] == "pending", workload


@pytest.mark.parametrize("name", ["recovery_status", "diagnose_workload"])
async def test_selected_project_limits_evidence_even_with_both_grants(svc, name):
    await _seed(svc)
    both = VIEWER.model_copy(
        update={"grants": (*VIEWER.grants, VIEWER.grants[0].model_copy(update={"project_id": "s"}))}
    )
    with pytest.raises(McpToolError, match="selected project"):
        await getattr(tools, name)(svc, both, McpScope("acme", "s"), TARGET)


@pytest.mark.parametrize("stale", ["lease", "expired", "cell", "preemption"])
async def test_checkpoint_rechecks_eligibility_after_review(svc, stale):
    wl = await _seed(svc, state="running", spec=CHECKPOINT, remote_id="job", lease_id="lease")
    assert (await tools.recovery_status(svc, VIEWER, SCOPE, TARGET))["checkpoint_eligible"]
    async with svc.repository.transaction() as tx:
        if stale == "lease":
            lease = await tx.get_lease("lease")
            await tx.put_lease(lease.model_copy(update={"generation": 2}))
        elif stale == "expired":
            lease = await tx.get_lease("lease")
            await tx.put_lease(lease.model_copy(update={"expires_at": rec.utcnow() - timedelta(days=1)}))
        elif stale == "cell":
            cell = await tx.get_cell("cell")
            await tx.put_cell(cell.model_copy(update={"generation": 2}))
        else:
            await tx.put_workload(wl.model_copy(update={"preemption_id": "pending"}))
    with pytest.raises(ConflictError):
        await tools.checkpoint_workload(svc, OPERATOR, SCOPE, REQUEST)
    status = await tools.recovery_status(svc, VIEWER, SCOPE, TARGET)
    assert not status["checkpoint_eligible"] and status["checkpoint_blocker"]
    async with svc.repository.transaction() as tx:
        assert not await tx.list_outbox()


@pytest.mark.parametrize("fields", [{"state": "failed"}, {"state": "running"}, {"state": "cancelled"}])
async def test_preemption_budget_alone_cannot_fund_retry_and_no_remote_cannot_checkpoint(svc, fields):
    wl = await _seed(svc, spec=CHECKPOINT, **fields)
    status = await tools.recovery_status(svc, VIEWER, SCOPE, TARGET)
    assert not status["checkpoint_eligible"] and status["supported_retry_modes"] == []
    with pytest.raises(ConflictError):
        await tools.retry_workload(svc, OPERATOR, SCOPE, FRESH)
    with pytest.raises(ConflictError):
        await tools.checkpoint_workload(svc, OPERATOR, SCOPE, REQUEST)
    assert await svc.get_workload(VIEWER, "w") == wl


@pytest.mark.parametrize("action", ["checkpoint", "retry"])
async def test_service_locks_before_checking_generation_and_preserves_legacy_fingerprint(svc, action, monkeypatch):
    await _seed(svc, state="failed", spec={"max_failure_retries": 1})
    call = getattr(svc, f"{action}_workload")
    key, fp = svc._idemp_key_fp("legacy", TARGET)
    async with svc.repository.transaction() as tx:
        await svc._record_idempotency(tx, storage_scope("acme", "r"), f"workload.{action}", key, fp, "workload", "w")
    assert (await call(OPERATOR, "w", idempotency_key="legacy"))[1]
    with pytest.raises(InputError):
        await call(OPERATOR, "w", idempotency_key="new", expected_generation=True)

    async def concurrent_settlement(tx, workload_id):
        wl = await tx.get_workload(workload_id)
        await tx.put_workload(wl.model_copy(update={"generation": 2}))

    monkeypatch.setattr(svc, "_lock_settlement", concurrent_settlement)
    with pytest.raises(ConflictError, match="generation"):
        await call(OPERATOR, "w", idempotency_key="new", expected_generation=1)
