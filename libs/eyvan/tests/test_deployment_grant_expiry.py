# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A durable deployment grant can expire while a transaction is waiting."""

from datetime import timedelta

import pytest
from test_local_grants import NOW, _role
from test_mcp_deployments import SCOPE
from test_mcp_deployments import serving as serving

from eyvan import records as rec
from eyvan.server.persistence.memory import InMemorySession
from eyvan.server.service import deployment_review as review
from eyvan.server.service._control_plane import shared
from eyvan.server.service.errors import AuthorizationError, ConflictError

OPERATOR = rec.RoleGrant(role=rec.Role.PROJECT_OPERATOR, **SCOPE)
ALICE = rec.Principal(subject="alice", grants=(OPERATOR,))
EXPIRY = NOW + timedelta(seconds=1)


@pytest.fixture
async def deployment(serving, monkeypatch):
    http, _, spec = serving
    svc = http.app.state.service
    monkeypatch.setattr(shared, "utcnow", lambda: NOW)
    async with svc.repository.transaction() as tx:
        await tx.put_role_grant(_role(ALICE).model_copy(update={"expires_at": EXPIRY}))
    return svc, review.DeploymentReview.model_validate(SCOPE | spec)


@pytest.mark.parametrize("change", [False, True], ids=["create", "scale"])
@pytest.mark.parametrize("stage", ["approve-input", "approve-write", "execute-input", "execute-write", "replay"])
async def test_expired_operator_cannot_approve_execute_or_replay(deployment, monkeypatch, change, stage):
    svc, intent = deployment
    approve, execute = svc.approve_inference_deployment, svc.create_reviewed_deployment
    if change:
        permit = await approve(ALICE, intent, credential_grants=())
        receipt, _ = await execute(
            ALICE, intent, credential_grants=(), approval_id=permit["approval_id"], idempotency_key="setup"
        )
        async with svc.repository.transaction() as tx:
            dep = await tx.get_inference_deployment(receipt.id)
        intent = review.DeploymentChange(
            **SCOPE,
            deployment_id=dep.id,
            revision=dep.revision,
            updated_at=dep.updated_at.isoformat(),
            action="scale",
            desired_replicas=2,
        )
        approve, execute = svc.approve_deployment_change, svc.apply_deployment_change

    if stage.startswith("approve"):
        operation = approve(ALICE, intent, credential_grants=())
    else:
        permit = await approve(ALICE, intent, credential_grants=())
        kwargs = {"credential_grants": (), "approval_id": permit["approval_id"], "idempotency_key": "retry"}
        if stage == "replay":
            _, replayed = await execute(ALICE, intent, **kwargs)
            assert not replayed
        operation = execute(ALICE, intent, **kwargs)

    order = []

    def observe(method, label):
        async def wait(*args, **kwargs):
            result = await method(*args, **kwargs)
            order.append(args[1].operation if label == "put_idempotency" else label)
            return result

        return wait

    for name in ("get_organization", "get_user", "get_policy", "list_capacity_pools", "append_event", "put_idempotency"):
        monkeypatch.setattr(InMemorySession, name, observe(getattr(InMemorySession, name), name))
    monkeypatch.setattr(svc, "_idempotent_resource", observe(svc._idempotent_resource, "receipt"))
    wait = {
        "approve-input": "list_capacity_pools",
        "approve-write": "append_event",
        "execute-input": "list_capacity_pools",
        "execute-write": review.CONSUME,
        "replay": "receipt",
    }[stage]
    monkeypatch.setattr(shared, "utcnow", lambda: EXPIRY if wait in order else NOW)
    before = svc.repository._state
    with pytest.raises(AuthorizationError):
        await operation
    assert wait in order
    assert order.index("get_organization") < order.index("get_policy") < order.index("get_user") < order.index(wait)
    if stage.endswith("input"):
        assert not {review.ISSUE, review.CHANGE, review.EXECUTE, review.CONSUME}.intersection(order)
    # Copy-on-write rollback covers approval, deployment, coordinator, audit and receipts together.
    assert svc.repository._state == before


@pytest.mark.parametrize("credential", [False, True])
async def test_remaining_authority_survives_expiry(deployment, monkeypatch, credential):
    svc, intent = deployment
    other = rec.RoleGrant(role=rec.Role.PROJECT_ADMIN, **SCOPE)
    actor = ALICE.model_copy(update={"grants": (OPERATOR, other)})
    if not credential:
        async with svc.repository.transaction() as tx:
            await tx.put_role_grant(_role(actor).model_copy(update={"grant": other}))
    issue = review.issue

    async def delayed(*args):
        result = await issue(*args)
        monkeypatch.setattr(shared, "utcnow", lambda: EXPIRY)
        return result

    monkeypatch.setattr(review, "issue", delayed)
    assert await svc.approve_inference_deployment(actor, intent, credential_grants=(OPERATOR,) if credential else ())


async def test_permit_expires_during_final_authority_check(deployment, monkeypatch):
    svc, intent = deployment
    permit = await svc.approve_inference_deployment(ALICE, intent, credential_grants=())
    record = svc._record_idempotency
    live = review.live_principal

    async def delayed(*args):
        actor = await live(*args)
        monkeypatch.setattr(shared, "utcnow", lambda: NOW + review.LIFETIME)
        return actor

    async def consume(tx, scope, operation, *args, **kwargs):
        await record(tx, scope, operation, *args, **kwargs)
        if operation == review.CONSUME:
            monkeypatch.setattr(review, "live_principal", delayed)

    monkeypatch.setattr(svc, "_record_idempotency", consume)
    before = svc.repository._state
    with pytest.raises(ConflictError, match="Expired"):
        await svc.create_reviewed_deployment(
            ALICE, intent, approval_id=permit["approval_id"], idempotency_key="late", credential_grants=(OPERATOR,)
        )
    assert svc.repository._state == before
