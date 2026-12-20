# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Temporary grants are scoped overlays, not account, role or workload edits."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from eyvan import records as rec
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service._control_plane import shared
from eyvan.server.service._control_plane.local_grants import LocalGrantSpec
from eyvan.server.service.errors import AuthorizationError, ConflictError, InputError, NotFoundError

NOW = datetime(2026, 12, 1, tzinfo=UTC)
HOUR = timedelta(hours=1)
ADMIN = rec.Principal(subject="admin", grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))
USER = rec.Principal(
    subject="alice", grants=(rec.RoleGrant(role=rec.Role.PROJECT_SUBMITTER, org_id="lab", project_id="train"),)
)
SCOPE = {"org_id": "lab", "project_id": "train"}
AUTH = {"expected_subject": "admin", "credential_grants": ()}


def _spec(**changes: object) -> LocalGrantSpec:
    return LocalGrantSpec.model_validate(
        {
            **SCOPE,
            "subject": "alice",
            "fleet": "west",
            "shape": "v6e-8",
            "reason": "  private justification  ",
            "starts_at": NOW,
            "expires_at": NOW + HOUR,
            "tpu_quota_delta": 8,
            "priority_ceiling": 50,
            **changes,
        }
    )


def _role(p: rec.Principal) -> rec.RoleGrantRecord:
    return rec.RoleGrantRecord(subject=p.subject, grant=p.grants[0], granted_by="root", granted_at=NOW - HOUR)


@pytest.fixture
async def service(monkeypatch: pytest.MonkeyPatch) -> ControlPlaneService:
    monkeypatch.setattr(shared, "utcnow", lambda: NOW)
    svc = ControlPlaneService(InMemoryRepository(), governance_enabled=True)
    async with svc.repository.transaction() as tx:
        for p in (ADMIN, USER):
            await tx.put_user(
                rec.UserRecord(
                    subject=p.subject,
                    email=f"{p.subject}@example.org",
                    created_by="root",
                    allowed_fleets=("west",),
                    max_tpu_units=16,
                    approval_tpu_threshold=8,
                )
            )
            await tx.put_role_grant(_role(p))
        await tx.put_capacity_pool(
            rec.CapacityPoolRecord(
                id="west/spot",
                fleet_name="west",
                node_type="spot",
                accelerator_type="v6e-8",
                provider="gcp",
                provider_project="lab",
                zone="us-west1-a",
                region="us-west1",
                capacity={"tpu": 8},
                allocatable={"tpu": 8},
                executor="eyvan-native",
                agent_endpoint="http://agent:8090",
            )
        )
        await tx.put_policy(rec.PolicyRecord(**SCOPE, updated_by="admin", max_priority=20))
    return svc


@pytest.mark.parametrize(
    "changes",
    [
        {"reason": "   "},
        {"shape": ""},
        {"org_id": " "},
        {"starts_at": NOW.replace(tzinfo=None)},
        {"starts_at": 0, "expires_at": 3600},
        {"expires_at": NOW.replace(tzinfo=None) + HOUR},
        {"expires_at": NOW},
        {"expires_at": NOW + timedelta(days=7, seconds=1)},
        {"tpu_quota_delta": -1},
        {"tpu_quota_delta": True},
        {"tpu_quota_delta": 0, "priority_ceiling": None},
        {"priority_ceiling": 1001},
        {"priority_ceiling": -1},
        {"priority_ceiling": "123"},
        {"issuer": "someone"},
    ],
)
def test_input_contract(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _spec(**changes)


async def test_issue_revoke_replay_revision_and_redacted_audit(service: ControlPlaneService) -> None:
    async def issue(spec: LocalGrantSpec):
        return await service.issue_local_grant(ADMIN, spec, **AUTH, idempotency_key="secret-key")

    grant, replay = await issue(_spec())
    assert not replay and grant.revision == 1 and grant.issuer == ADMIN.subject
    assert grant.active_at(NOW) and not grant.active_at(NOW + HOUR)
    assert grant.reason == "private justification"
    assert await issue(_spec()) == (grant, True)
    with pytest.raises(ConflictError):
        await issue(_spec(reason="other"))
    assert await service.list_local_grants(USER, subject="alice") == [grant]
    with pytest.raises(AuthorizationError):
        await service.list_local_grants(USER, subject="admin")

    async def revoke(key: str, rev: int):
        return await service.revoke_local_grant(ADMIN, grant.id, **AUTH, idempotency_key=key, expected_revision=rev)

    with pytest.raises(ConflictError):
        await revoke("stale", 2)
    revoked, replay = await revoke("remove", 1)
    assert not replay and revoked.revision == 2 and revoked.revoked_by == ADMIN.subject
    assert not revoked.active_at(NOW)
    assert await revoke("remove", 1) == (revoked, True)
    assert await issue(_spec()) == (revoked, True)  # a retry must not resurrect the grant
    for key in ("remove", "other"):
        with pytest.raises(ConflictError):
            await revoke(key, 2)
    assert await service.list_local_grants(ADMIN, subject="alice") == [revoked]
    async with service.repository.transaction() as tx:
        events = await tx.list_events(**SCOPE, limit=10)
        assert sorted(event.action for event in events) == ["local_grant.issued", "local_grant.revoked"]
        assert all(e.actor == "admin" and e.entity_id == grant.id for e in events)
        assert "private justification" not in repr(events) and "secret-key" not in repr(events)
        assert (await tx.get_user("alice")).max_tpu_units == 16
        assert (await tx.get_policy(**SCOPE)).max_priority == 20
        assert await tx.list_role_grants(subject="alice") == [_role(USER)]


async def test_issuer_rechecked_even_for_replays_and_no_elevation(service: ControlPlaneService) -> None:
    spec = _spec()
    grant, _ = await service.issue_local_grant(ADMIN, spec, **AUTH, idempotency_key="once")
    for principal, expected, credentials in (
        (ADMIN, " admin", ()),
        (ADMIN.model_copy(update={"grants": ()}), "admin", ADMIN.grants),
        (USER, "alice", USER.grants),
    ):
        with pytest.raises(AuthorizationError):
            await service.issue_local_grant(
                principal, spec, expected_subject=expected, credential_grants=credentials, idempotency_key="once"
            )
    async with service.repository.transaction() as tx:
        await tx.delete_role_grant(_role(ADMIN).key)
    with pytest.raises(AuthorizationError):
        await service.issue_local_grant(ADMIN, spec, **AUTH, idempotency_key="once")
    with pytest.raises(AuthorizationError):
        await service.revoke_local_grant(ADMIN, grant.id, **AUTH, expected_revision=1, idempotency_key="remove")
    async with service.repository.transaction() as tx:
        user = await tx.get_user("admin")
        await tx.put_user(user.model_copy(update={"disabled": True}))
    with pytest.raises(AuthorizationError):
        await service.issue_local_grant(
            ADMIN, spec, expected_subject="admin", credential_grants=ADMIN.grants, idempotency_key="once"
        )
    assert await service.list_local_grants(USER, subject="alice") == [grant]


async def test_team_only_scoped_and_usable_beneficiary(service: ControlPlaneService) -> None:
    with pytest.raises(AuthorizationError):
        await service.preview_local_grant(USER, _spec())
    for changes in (
        {"subject": "admin"},
        {"subject": "unknown"},
        {"org_id": "other"},
        {"project_id": "other"},
        {"fleet": "other"},
        {"shape": "v5p-128"},
    ):
        with pytest.raises((AuthorizationError, NotFoundError, ConflictError, InputError)):
            await service.issue_local_grant(ADMIN, _spec(**changes), **AUTH, idempotency_key="deny")
    async with service.repository.transaction() as tx:
        await tx.put_role_grant(_role(USER).model_copy(update={"expires_at": NOW}))
    with pytest.raises(AuthorizationError):
        await service.issue_local_grant(ADMIN, _spec(), **AUTH, idempotency_key="deny")
    async with service.repository.transaction() as tx:
        await tx.put_role_grant(_role(USER))
        user = await tx.get_user("alice")
        await tx.put_user(user.model_copy(update={"disabled": True}))
    with pytest.raises(AuthorizationError):
        await service.issue_local_grant(ADMIN, _spec(), **AUTH, idempotency_key="deny")
    assert await service.list_local_grants(ADMIN, subject="alice") == []
    service.governance_enabled = False
    with pytest.raises(AuthorizationError):
        await service.list_local_grants(ADMIN, subject="alice")


async def test_window_baseline_and_ceiling(service: ControlPlaneService) -> None:
    for start in (NOW - HOUR, NOW + timedelta(days=8)):
        with pytest.raises(InputError):
            await service.issue_local_grant(
                ADMIN, _spec(starts_at=start, expires_at=start + HOUR), **AUTH, idempotency_key="issue"
            )
    for cap in (999_993, None):
        await service.set_user_rules(ADMIN, "alice", max_tpu_units=cap)
        with pytest.raises((InputError, ConflictError)):
            await service.issue_local_grant(ADMIN, _spec(), **AUTH, idempotency_key="issue")
    grant, _ = await service.issue_local_grant(ADMIN, _spec(tpu_quota_delta=0), **AUTH, idempotency_key="issue")
    assert grant.priority_ceiling == 50


async def test_preview_read_only_half_open_nonstacking_and_policy(service: ControlPlaneService) -> None:
    first, _ = await service.issue_local_grant(ADMIN, _spec(), **AUTH, idempotency_key="first")
    spec = _spec(tpu_quota_delta=4, priority_ceiling=70)
    impact = await service.preview_local_grant(ADMIN, spec)
    assert impact["baseline"] == {"max_tpu_units": 16, "priority_ceiling": 20}
    assert impact["effective"] == {"max_tpu_units": 24, "priority_ceiling": 70}
    assert impact["expires_at"] == spec.model_dump(mode="json")["expires_at"]
    assert impact["interrupts_running_jobs"] is False
    assert impact["policy"]["approval_tpu_threshold"] == 8
    later = _spec(starts_at=NOW + HOUR, expires_at=NOW + 2 * HOUR, tpu_quota_delta=4, priority_ceiling=10)
    after = await service.preview_local_grant(ADMIN, later)
    assert after["effective"] == {"max_tpu_units": 20, "priority_ceiling": 20}
    assert await service.list_local_grants(ADMIN, subject="alice") == [first]
    async with service.repository.transaction() as tx:
        assert len(await tx.list_events(**SCOPE, limit=10)) == 1
        await tx.put_policy(rec.PolicyRecord(**SCOPE, updated_by="admin", denied_accelerator_types=("v6e-8",)))
    denied = await service.preview_local_grant(ADMIN, spec)
    assert denied["vetoes"] and denied["policy"]["denied_accelerator_types"] == ["v6e-8"]
    with pytest.raises((AuthorizationError, ConflictError)):
        await service.issue_local_grant(ADMIN, spec, **AUTH, idempotency_key="denied")


async def test_failed_audit_rolls_back_record_and_receipt(service: ControlPlaneService, monkeypatch: pytest.MonkeyPatch):
    async def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("audit failed")

    with monkeypatch.context() as patch:
        patch.setattr(service, "_audit_scoped", fail)
        with pytest.raises(RuntimeError, match="audit failed"):
            await service.issue_local_grant(ADMIN, _spec(), **AUTH, idempotency_key="retry")
    assert await service.list_local_grants(USER, subject="alice") == []
    _, replay = await service.issue_local_grant(ADMIN, _spec(), **AUTH, idempotency_key="retry")
    assert not replay


async def test_racing_edits_are_serialized(service: ControlPlaneService) -> None:
    async def issue():
        return await service.issue_local_grant(ADMIN, _spec(), **AUTH, idempotency_key="one")

    (first, replay), (other, second_replay) = await asyncio.gather(issue(), issue())
    assert first == other and replay != second_replay

    async def revoke(key: str):
        return await service.revoke_local_grant(ADMIN, first.id, **AUTH, idempotency_key=key, expected_revision=1)

    results = await asyncio.gather(revoke("a"), revoke("b"), return_exceptions=True)
    assert sum(isinstance(item, ConflictError) for item in results) == 1
    assert sum(isinstance(item, tuple) and not item[1] for item in results) == 1


async def test_no_bootstrap_or_non_team_mutations(service: ControlPlaneService) -> None:
    bootstrap = ADMIN.model_copy(update={"subject": "eyvan-bootstrap"})
    with pytest.raises(AuthorizationError):
        await service.issue_local_grant(
            bootstrap, _spec(), expected_subject=bootstrap.subject, credential_grants=ADMIN.grants, idempotency_key="no"
        )
    service.governance_enabled = False
    with pytest.raises(AuthorizationError):
        await service.issue_local_grant(ADMIN, _spec(), **AUTH, idempotency_key="no")


async def test_live_credential_admin_and_scheduled_grant(service: ControlPlaneService) -> None:
    admin = ADMIN.model_copy(update={"subject": "oidc-admin"})
    week = timedelta(days=7)
    spec = _spec(starts_at=NOW + week, expires_at=NOW + 2 * week)
    grant, _ = await service.issue_local_grant(
        admin, spec, expected_subject=admin.subject, credential_grants=admin.grants, idempotency_key="scheduled"
    )
    assert not grant.active_at(NOW) and grant.active_at(spec.starts_at) and not grant.active_at(spec.expires_at)
    assert (await service.preview_local_grant(ADMIN, _spec()))["before"]["max_tpu_units"] == 16


async def test_preview_clamps_existing_allowance_after_account_edit(service: ControlPlaneService) -> None:
    await service.issue_local_grant(ADMIN, _spec(), **AUTH, idempotency_key="first")
    await service.set_user_rules(ADMIN, "alice", max_tpu_units=999_999)
    impact = await service.preview_local_grant(ADMIN, _spec(tpu_quota_delta=0, priority_ceiling=80))
    assert impact["before"] == {"max_tpu_units": 1_000_000, "priority_ceiling": 50}
    assert impact["effective"] == {"max_tpu_units": 1_000_000, "priority_ceiling": 80}


async def test_cap_lock_fences_issue_and_revoke(service: ControlPlaneService, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = service._lock_resource_caps
    observed = []

    async def observe(tx: shared.RepositorySession, subject: str) -> None:
        await lock(tx, subject)
        rows = await tx.list_local_grants(subject=subject)
        observed.append((subject, [row.revision for row in rows]))
        if rows:
            # A competing edit before this lock was acquired must invalidate the old read.
            await tx.put_local_grant(rows[0].model_copy(update={"revision": 2}))

    monkeypatch.setattr(service, "_lock_resource_caps", observe)
    grant, _ = await service.issue_local_grant(ADMIN, _spec(), **AUTH, idempotency_key="issue")
    with pytest.raises(ConflictError):
        await service.revoke_local_grant(ADMIN, grant.id, **AUTH, expected_revision=1, idempotency_key="remove")
    assert observed == [("alice", []), ("alice", [1])]
    assert await service.list_local_grants(USER, subject="alice") == [grant]


async def test_admin_role_rechecked_after_waiting_for_cap_lock(
    service: ControlPlaneService, monkeypatch: pytest.MonkeyPatch
) -> None:
    grant, _ = await service.issue_local_grant(ADMIN, _spec(), **AUTH, idempotency_key="issue")
    lock = service._lock_resource_caps

    async def lose_role(tx: shared.RepositorySession, subject: str) -> None:
        await lock(tx, subject)
        await tx.delete_role_grant(_role(ADMIN).key)

    monkeypatch.setattr(service, "_lock_resource_caps", lose_role)
    with pytest.raises(AuthorizationError):
        await service.issue_local_grant(ADMIN, _spec(), **AUTH, idempotency_key="another")
    with pytest.raises(AuthorizationError):
        await service.revoke_local_grant(ADMIN, grant.id, **AUTH, expected_revision=1, idempotency_key="remove")
    assert await service.list_local_grants(USER, subject="alice") == [grant]
