# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Placement reviews use scoped declarations, not worker availability or fleet administration."""

from datetime import timedelta

import pytest

from eyvan import records as rec
from eyvan.capacity.intent import CapacityIntent
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service.callable_trust import CallableProjectTrustPolicy
from eyvan.server.service.errors import AuthorizationError, ConflictError

SCOPE = {"org_id": "acme", "project_id": "train"}
USER = rec.Principal(subject="alice", grants=(rec.RoleGrant(role=rec.Role.PROJECT_OPERATOR, **SCOPE),))
GRANT = rec.RoleGrantRecord(subject=USER.subject, grant=USER.grants[0], granted_by="ops")


def intent(**changes):
    return CapacityIntent(
        **{
            "accelerator_type": "v6e-8",
            "zone": "us-east5-a",
            "capacity_class": rec.CapacityClass.SPOT,
            "pods": 2,
            "estimated_duration_seconds": 1800,
            **changes,
        }
    )


def pool(**changes):
    resources = rec.ResourceVector(cpu=16, memory_gib=64, tpu=8)
    return rec.CapacityPoolRecord(
        **{
            "id": "east",
            "fleet_name": "research",
            "node_type": "training",
            "provider": "gcp",
            "capacity_backend": "gcp-tpu",
            "provider_project": "private-infra",
            "region": "us-east5",
            "zone": "us-east5-a",
            "capacity": resources,
            "allocatable": resources,
            "accelerator_type": "v6e-8",
            "capacity_class": "spot",
            "agent_endpoint": "http://private-agent",
            "max_cells": 4,
            "unit_prices": {"tpu": 2},
            "runtime": {"python": "3.11"},
            **changes,
        }
    )


class Proposer:
    def __init__(self):
        self.calls = 0
        self.enabled = True
        self.rejection = None

    def fleet_name(self, org_id, project_id, capacity):
        return "auto-train" if self.enabled else None

    def allows(self, candidate, org_id, project_id):
        return self.enabled and candidate.automatic_policy_id == "approved"

    async def propose(self, org_id, project_id, capacity, pools):
        self.calls += 1
        if self.rejection:
            raise ValueError(self.rejection)
        candidate = pool(
            id="auto-east",
            fleet_name="auto-train",
            owner_org_id=org_id,
            automatic_policy_id="approved",
            automatic_project_id=project_id,
        )
        return candidate, rec.utcnow() + timedelta(minutes=5)


async def service(*pools, user=None, registered=True, grant=GRANT, budget=None, policy=None, enabled=True):
    svc = ControlPlaneService(
        InMemoryRepository(),
        governance_enabled=user is not None,
        callable_trust=CallableProjectTrustPolicy.from_projects({"acme/train"}),
    )
    svc.automatic_capacity = Proposer()
    async with svc.repository.transaction() as tx:
        await tx.put_organization(rec.OrganizationRecord(id="acme", owner="ops", created_by="ops"))
        await tx.put_project(
            rec.ProjectRecord(org_id="acme", id="train", owner="ops", created_by="ops", enabled=enabled)
        )
        for candidate in pools:
            await tx.put_capacity_pool(candidate)
        if registered:
            await tx.put_user(
                rec.UserRecord(subject="alice", email="alice@example.org", created_by="ops", **(user or {}))
            )
        if grant is not None:
            await tx.put_role_grant(grant)
        if budget is not None:
            await tx.put_budget(rec.BudgetRecord(**SCOPE, updated_by="ops", **budget))
        if policy is not None:
            await tx.put_policy(rec.PolicyRecord(**SCOPE, updated_by="ops", **policy))
    return svc


async def review(svc, **changes):
    return await svc.resolve_capacity(USER, **SCOPE, capacity=intent(**changes))


@pytest.mark.parametrize(
    "provenance",
    [
        {"enabled": False},
        {"owner_org_id": "acme", "automatic_project_id": "other", "automatic_policy_id": "approved"},
        {"owner_org_id": "acme", "automatic_project_id": "train", "automatic_policy_id": "retired"},
    ],
)
async def test_automatic_proposal_cannot_join_an_unrelated_fleet(provenance):
    svc = await service(pool(fleet_name="auto-train", accelerator_type="v5p-8", **provenance))
    result = await review(svc)
    assert result.decision == "blocked" and not result.pool_id and not result.fingerprint
    assert svc.automatic_capacity.calls == 0


async def test_another_shape_in_the_same_approved_fleet_allows_discovery():
    peer = pool(
        fleet_name="auto-train",
        accelerator_type="v5p-8",
        owner_org_id="acme",
        automatic_project_id="train",
        automatic_policy_id="approved",
    )
    svc = await service(peer)
    assert (await review(svc)).decision == "would_create"
    assert svc.automatic_capacity.calls == 1


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("reason", ["missing_user", "missing_grant", "expired", "wrong_scope"])
async def test_automatic_supply_requires_durable_scoped_submit(reason, existing):
    grant = GRANT
    if reason == "missing_grant":
        grant = None
    elif reason == "expired":
        yesterday = rec.utcnow() - timedelta(days=1)
        grant = rec.RoleGrantRecord(
            subject=USER.subject,
            grant=USER.grants[0],
            granted_by="ops",
            granted_at=yesterday - timedelta(days=1),
            expires_at=yesterday,
        )
    elif reason == "wrong_scope":
        grant = GRANT.model_copy(update={"grant": USER.grants[0].model_copy(update={"project_id": "other"})})
    svc = await service(registered=reason != "missing_user", grant=grant)
    if existing:
        generated, _ = await Proposer().propose("acme", "train", intent(), [])
        async with svc.repository.transaction() as tx:
            await tx.put_capacity_pool(generated)
    result = await review(svc)
    assert result.decision == "blocked" and not result.pool_id and not result.fingerprint and not result.candidates
    assert svc.automatic_capacity.calls == 0


async def test_exact_authorized_pool_is_reused_without_workers_or_provider():
    svc = await service(
        pool(),
        pool(id="foreign", owner_org_id="other"),
        pool(id="wrong-zone", zone="us-east5-b"),
        pool(id="wrong-class", capacity_class="on_demand"),
        pool(id="private", fleet_name="restricted"),
        user={"allowed_fleets": ("research",)},
    )
    result = await review(svc, python="3.11")
    assert (result.decision, result.pool_id, result.fleet_name) == ("reuse", "east", "research")
    assert (result.hourly_cost_usd, result.estimated_cost_usd) == (32, 16)
    assert not result.supply_guaranteed and result.fingerprint
    assert result == await review(svc, python="3.11")
    assert "private" not in str(result) and "foreign" not in str(result)
    assert svc.automatic_capacity.calls == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"enabled": False},
        {"max_cells": 0},
        {"max_cells": 1},
        {"capacity_backend": "gcp-attach"},
        {"runtime": {"python": "3.12"}},
        {"unit_prices": {}},
        {"allocatable": rec.ResourceVector(tpu=4)},
        {"max_replica_resources": rec.ResourceVector(tpu=4)},
    ],
)
async def test_unusable_declaration_is_not_missing(changes):
    svc = await service(pool(**changes))
    result = await review(svc, python="3.11")
    assert result.decision == "blocked" and not result.fingerprint and result.blocking_reasons
    assert svc.automatic_capacity.calls == 0


@pytest.mark.parametrize(
    "settings",
    [
        {"budget": {"limit": 15}},
        {"budget": {"limit": 50, "accelerator_hour_limits": {"tpu": 7}}},
        {"policy": {"allowed_regions": ("us-west1",)}},
        {"policy": {"allowed_providers": ("aws",)}},
        {"policy": {"allowed_capacity_classes": ("on_demand",)}},
        {"policy": {"denied_accelerator_types": ("v6e-8",)}},
    ],
)
async def test_budget_and_policy_block_before_selection(settings):
    svc = await service(pool(), **settings)
    assert (await review(svc)).decision == "blocked"
    assert svc.automatic_capacity.calls == 0


async def test_ambiguity_is_visible_only_within_scope_and_explicit_fleet_never_creates():
    svc = await service(pool(), pool(id="other", fleet_name="other"), pool(id="secret", owner_org_id="other"))
    ambiguous = await review(svc)
    assert ambiguous.decision == "blocked" and ambiguous.candidates == ("east", "other")
    assert (await review(svc, fleet_name="research")).pool_id == "east"
    assert (await review(svc, fleet_name="missing")).decision == "blocked"
    assert svc.automatic_capacity.calls == 0


async def test_authorize_before_discovery_and_fail_closed_when_disabled():
    svc = await service(user={"allowed_fleets": ("research",)})
    with pytest.raises(AuthorizationError):
        await svc.resolve_capacity(rec.Principal(subject="eve", grants=()), **SCOPE, capacity=intent())
    assert (await review(svc)).decision == "blocked"
    assert svc.automatic_capacity.calls == 0
    svc = await service(enabled=False)
    with pytest.raises(ConflictError):
        await review(svc)
    assert svc.automatic_capacity.calls == 0
    svc = await service()
    svc.automatic_capacity = None
    assert (await review(svc)).decision == "blocked"


async def test_review_is_pure_and_provider_rejections_are_safe():
    svc = await service()
    result = await review(svc)
    assert (result.decision, result.pool_id, result.fleet_name) == ("would_create", "auto-east", "auto-train")
    assert result.fingerprint and not result.supply_guaranteed and result == await review(svc)
    async with svc.repository.transaction() as tx:
        assert not await tx.list_capacity_pools() and not await tx.list_events()
    svc.automatic_capacity.rejection = "quota_unavailable"
    assert (await review(svc)).blocking_reasons == ("quota_unavailable",)
    svc.automatic_capacity.rejection = "unexpected detail: private-infra"
    assert "private-infra" not in str(await review(svc))
