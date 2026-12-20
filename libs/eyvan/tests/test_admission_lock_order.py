# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Simulate time crossing an authority boundary while admission waits for a lock."""

from datetime import timedelta

import pytest
from test_local_grants import ADMIN, AUTH, HOUR, NOW, SCOPE, USER, _role, _spec
from test_local_grants import service as service

from eyvan import records as rec
from eyvan.server.persistence.memory import InMemorySession
from eyvan.server.service._control_plane import shared
from eyvan.server.service._control_plane.research import _ResearchWindow
from eyvan.server.service.errors import AuthorizationError, InputError
from eyvan.server.service.research_budget import ResearchAccounting


@pytest.mark.parametrize("issuer", ["admin", "zoe"])
async def test_issue_locks_both_accounts_in_order_before_sampling_time(service, monkeypatch, issuer):
    actor = ADMIN.model_copy(update={"subject": issuer})
    get_user = InMemorySession.get_user
    locked = []

    async def delayed(tx, subject):
        user = await get_user(tx, subject)
        locked.append(subject)
        if subject == USER.subject:
            monkeypatch.setattr(shared, "utcnow", lambda: NOW + HOUR)
        return user

    monkeypatch.setattr(InMemorySession, "get_user", delayed)
    with pytest.raises(InputError, match="unexpired"):
        await service.issue_local_grant(
            actor, _spec(), expected_subject=issuer, credential_grants=actor.grants, idempotency_key="issue"
        )
    assert list(dict.fromkeys(locked)) == sorted([issuer, USER.subject])
    assert not await service.list_local_grants(USER, subject=USER.subject)


@pytest.mark.parametrize("action", ["issue", "replay", "revoke", "revoke_replay"])
async def test_grant_mutations_reauthorize_after_lock_waits(service, monkeypatch, action):
    grant, _ = await service.issue_local_grant(ADMIN, _spec(), **AUTH, idempotency_key="issue")

    async def revoke():
        return await service.revoke_local_grant(ADMIN, grant.id, **AUTH, expected_revision=1, idempotency_key="remove")

    if action == "revoke_replay":
        grant, _ = await revoke()
    async with service.repository.transaction() as tx:
        await tx.put_role_grant(_role(ADMIN).model_copy(update={"expires_at": NOW + HOUR}))
    get_user = InMemorySession.get_user
    get_idempotency = InMemorySession.get_idempotency

    async def delayed_user(tx, subject):
        user = await get_user(tx, subject)
        if subject == USER.subject:
            monkeypatch.setattr(shared, "utcnow", lambda: NOW + HOUR)
        return user

    async def delayed_receipt(tx, scope, operation, key):
        receipt = await get_idempotency(tx, scope, operation, key)
        if operation == "local_grant.revoke":
            monkeypatch.setattr(shared, "utcnow", lambda: NOW + HOUR)
        return receipt

    monkeypatch.setattr(InMemorySession, "get_user", delayed_user)
    monkeypatch.setattr(InMemorySession, "get_idempotency", delayed_receipt)
    with pytest.raises(AuthorizationError):
        if action.startswith("revoke"):
            await revoke()
        else:
            key = "issue" if action == "replay" else "fresh"
            await service.issue_local_grant(ADMIN, _spec(), **AUTH, idempotency_key=key)
    assert await service.list_local_grants(USER, subject=USER.subject) == [grant]


@pytest.mark.parametrize("wait", [None, "cap", "user", "storage"])
async def test_research_admission_orders_locks_and_rechecks_live_operator(service, monkeypatch, wait):
    operator = rec.RoleGrant(role=rec.Role.PROJECT_OPERATOR, **SCOPE)
    owner = rec.Principal(subject=USER.subject, grants=(operator,))
    expiry = NOW + timedelta(seconds=1)
    async with service.repository.transaction() as tx:
        account = await tx.get_user(owner.subject)
        await tx.put_user(account.model_copy(update={"allowed_fleets": None}))
        await tx.put_role_grant(_role(owner).model_copy(update={"expires_at": expiry}))
    plan = await service.propose_research_plan(
        owner,
        **SCOPE,
        title="sweep",
        jobs=[{"name": "job", "spec": {"name": "job", "execution": {"kind": "command", "command": "echo ok"}}}],
        budget={"max_jobs": 1, "max_chip_hours": 1, "max_wall_seconds": 3600},
    )
    plan = await service.approve_research_plan(owner, plan.id, credential_grants=())
    spec = rec.WorkloadDefinition.model_validate(plan.jobs[0].spec)
    order = []
    window = _ResearchWindow(NOW, 3600, lambda: expiry if wait in order else NOW)

    def observe(method, lock):
        async def record(*args, **kwargs):
            result = await method(*args, **kwargs)
            order.append(lock)
            return result

        return record

    for name, lock in (("get_organization", "scope"), ("get_policy", "policy"), ("get_user", "user")):
        monkeypatch.setattr(InMemorySession, name, observe(getattr(InMemorySession, name), lock))
    monkeypatch.setattr(service, "_lock_resource_caps", observe(service._lock_resource_caps, "cap"))
    monkeypatch.setattr(service, "_store_workload", observe(service._store_workload, "storage"))
    admission = service._admit_research_job(plan, owner, 0, spec, None, ResearchAccounting(), window)
    if wait is None:
        assert (await admission).submitted
        assert list(dict.fromkeys(order)) == ["scope", "policy", "cap", "user", "storage"]
    else:
        with pytest.raises(AuthorizationError):
            await admission
        assert ("storage" in order) == (wait == "storage")
        async with service.repository.transaction() as tx:
            assert not await tx.list_workloads(**SCOPE)
            key = f"research:{plan.id}:0"
            assert not await tx.get_idempotency(shared.storage_scope(**SCOPE), "workload.submit", key)
            assert await tx.get_research_plan(plan.id) == plan
