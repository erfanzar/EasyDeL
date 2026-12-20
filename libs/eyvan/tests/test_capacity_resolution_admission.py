# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Review is not authority: admission must re-resolve and commit atomically."""

import asyncio

import pytest
from test_capacity_resolution import GRANT, SCOPE, USER, intent, pool, review, service

from eyvan import records as rec
from eyvan.server.service.errors import (
    AuthorizationError,
    ConflictError,
    InputError,
    NoMatchingCapacityPoolError,
    NotFoundError,
)


def command(**changes):
    return rec.WorkloadDefinition(
        **{
            "name": "job",
            "execution": rec.CommandExecution(command="train"),
            "estimated_duration_seconds": 1800,
            "capacity_class": "spot",
            "metadata": {"note": "keep"},
            "environment": {"X": "yes"},
            "cross_region_transfer_policy": "ban",
            "max_failure_retries": 1,
            **changes,
        }
    )


async def submit(svc, result, route="generic", *, key="request", actor=USER, capacity=None, **changes):
    target = capacity or intent(python="3.11" if route == "callable" else None)
    opts = dict(**SCOPE, idempotency_key=key, capacity=target, capacity_fingerprint=result.fingerprint)
    if route == "generic":
        return await svc.submit_workload(actor, **opts, spec=command(**changes))
    opts.update(fleet_name=result.fleet_name, pods=2, estimated_duration_seconds=1800)
    opts.update(changes)
    if route == "callable":
        execution = rec.CallableExecution(
            artifact_uri="gs://bucket/train.pkl",
            sha256="a" * 64,
            python="3.11",
            result_uri="gs://bucket/results/out.pkl",
        )
        return await svc.submit_pool_callable(actor, accelerator_type="v6e-8", execution=execution, **opts)
    return await svc.submit_pool_workload(
        actor, **{"command": "train", "zone": "us-east5-a", "node_type": "v6e-8", **opts}
    )


@pytest.mark.parametrize("route", ["generic", "command", "callable"])
async def test_atomic_creation_pin_replay_and_actor_binding(route):
    svc = await service()
    result = await review(svc, python="3.11" if route == "callable" else None)
    job, replayed = await submit(svc, result, route)
    assert not replayed and job.resolved_pool_id == "auto-east"
    spec = job.spec
    assert spec.required_labels[rec.POOL_LABEL] == job.resolved_pool_id
    assert spec.capacity_class is rec.CapacityClass.SPOT and spec.allowed_zones == ("us-east5-a",)
    assert spec.worker_count == 2 and spec.resources_per_cell.tpu == 16
    if route == "generic":
        original = command()
        assert spec.metadata["note"] == "keep" and spec.environment == original.environment
        assert (
            spec.cross_region_transfer_policy == original.cross_region_transfer_policy and spec.max_failure_retries == 1
        )
    async with svc.repository.transaction() as tx:
        assert len(await tx.list_capacity_pools()) == 1
        assert len(await tx.list_events(entity_type="capacity_pool")) == 1
        assert not await tx.list_outbox()
    svc.automatic_capacity.enabled = False
    assert (await review(svc)).decision == "blocked"
    assert await submit(svc, result, route) == (job, True)
    with pytest.raises(ConflictError):
        await submit(svc, result, route, actor=USER.model_copy(update={"subject": "mallory"}))
    with pytest.raises(ConflictError):
        await submit(svc, result, route, key="fresh")
    assert svc.automatic_capacity.calls == 2


async def test_equivalent_create_races_reuse_one_declaration(monkeypatch):
    svc = await service()
    result = await review(svc)
    propose = svc.automatic_capacity.propose
    gate = asyncio.Barrier(2)

    async def concurrent(*args):
        candidate = await propose(*args)
        await gate.wait()
        return candidate

    monkeypatch.setattr(svc.automatic_capacity, "propose", concurrent)
    async with asyncio.timeout(3):
        first, second = await asyncio.gather(submit(svc, result), submit(svc, result, key="other"))
    assert first[0].id != second[0].id and not first[1] and not second[1]
    async with svc.repository.transaction() as tx:
        assert len(await tx.list_capacity_pools()) == len(await tx.list_events(entity_type="capacity_pool")) == 1
        assert len(await tx.list_workloads(**SCOPE)) == 2


async def test_no_side_effects_on_failed_storage_or_hold_launch():
    svc = await service(
        user={"approval_tpu_threshold": 1, "allowed_fleets": ("auto-train",)}, policy={"max_priority": 0}
    )
    result = await review(svc)
    with pytest.raises(InputError):
        await submit(svc, result, intra_band_priority=1)
    async with svc.repository.transaction() as tx:
        assert not await tx.list_capacity_pools() and not await tx.list_workloads(**SCOPE) and not await tx.list_events()
    job, _ = await submit(svc, result)
    assert not job.schedulable
    async with svc.repository.transaction() as tx:
        assert not await tx.list_outbox()
        assert (await tx.get_capacity_pool(job.resolved_pool_id)).initial_target == 0


@pytest.mark.parametrize(
    "change", [{"unit_prices": {"tpu": 3}}, {"generation": 2}, {"enabled": False}, {"topology": {"mesh": "new"}}]
)
async def test_stale_preview_never_overwrites_or_binds_key(change):
    svc = await service(pool())
    result = await review(svc)
    changed = pool(**change)
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(changed)
    with pytest.raises(ConflictError):
        await submit(svc, result)
    async with svc.repository.transaction() as tx:
        assert await tx.get_capacity_pool("east") == changed
        assert not await tx.list_workloads(**SCOPE)


@pytest.mark.parametrize(
    ("route", "changes"),
    [
        ("command", {"fleet_name": "elsewhere"}),
        ("command", {"node_type": "other"}),
        ("command", {"zone": "us-east5-b"}),
        ("callable", {"pods": 1}),
        ("callable", {"capacity_class": rec.CapacityClass.ON_DEMAND}),
        ("generic", {"capacity_class": "on_demand"}),
        ("generic", {"required_labels": {"eyvan_pool": "fake"}}),
        ("generic", {"additional_capacity_classes": ("on_demand",)}),
        ("generic", {"allowed_zones": ("us-east5-b",)}),
        ("generic", {"gang": rec.ResourceGang(per_replica=rec.ResourceVector(tpu=4))}),
        ("generic", {"cell_group_count": 2}),
        ("generic", {"backend_options": {"zone": "us-east5-b"}}),
    ],
)
async def test_request_cannot_override_review(route, changes):
    svc = await service(pool())
    result = await review(svc, python="3.11" if route == "callable" else None)
    with pytest.raises((InputError, ConflictError)):
        await submit(svc, result, route, **changes)
    async with svc.repository.transaction() as tx:
        assert not await tx.list_workloads(**SCOPE)


async def test_review_required_and_ordinary_labels_never_mint_resolution():
    svc = await service(pool())
    with pytest.raises(InputError):
        await svc.submit_workload(USER, **SCOPE, spec=command(), idempotency_key="missing", capacity=intent())
    job, _ = await svc.submit_workload(
        USER, **SCOPE, spec=command(required_labels={"eyvan_pool": "east"}), idempotency_key="ordinary"
    )
    assert job.resolved_pool_id is None


async def test_default_command_gang_is_not_an_explicit_cpu_or_memory_constraint():
    resources = rec.ResourceLimits(tpu=8)
    svc = await service(pool(capacity=resources, allocatable=resources))
    job, _ = await submit(svc, await review(svc))
    assert job.spec.resources_per_cell.tpu == 16


@pytest.mark.parametrize("outcome", ["reuse", "would_create", "blocked"])
async def test_mcp_review_returns_admission_resources_without_writes(outcome):
    svc = await service(*([pool()] if outcome == "reuse" else []))
    svc.automatic_capacity.enabled = outcome != "blocked"
    fields = {
        "allowed_zones": ("us-east5-a",),
        "accelerator_type": "v6e-8",
        "worker_count": 2,
        "cell_group_count": 1,
        "worker_resource_scope": rec.WorkerResourceScope.PER_WORKER,
        "required_executor": "eyvan-native",
        "provider": "gcp",
        "gang": rec.ResourceGang(per_replica=rec.ResourceVector(tpu=8, cpu=0, memory_gib=0)),
    }
    original = command(**fields)
    decision, spec = await svc.resolve_capacity_spec(USER, **SCOPE, capacity=intent(), spec=original)
    assert decision.decision == outcome
    assert svc.automatic_capacity.calls == int(outcome == "would_create")
    async with svc.repository.transaction() as tx:
        assert len(await tx.list_capacity_pools()) == int(outcome == "reuse")
        assert not await tx.list_workloads() and not await tx.list_events()
    if outcome == "blocked":
        assert spec == original
    else:
        assert spec.resources_per_cell.tpu == 16 and spec.resources_per_cell.cpu == 32
        job, _ = await submit(svc, decision, **fields)
        assert spec == job.spec


@pytest.mark.parametrize("route", ["generic", "command", "callable"])
async def test_changed_fleet_cannot_spend_an_existing_key_again(route):
    svc = await service(pool())
    kwargs = {"python": "3.11"} if route == "callable" else {}
    first = await review(svc, **kwargs)
    job, _ = await submit(svc, first, route)
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool(enabled=False))
        await tx.put_capacity_pool(pool(id="replacement", fleet_name="another"))
    second = await review(svc, **kwargs)
    assert second.pool_id == "replacement"
    assert await submit(svc, first, route) == (job, True)
    if route == "generic":
        assert await submit(svc, second, route) == (job, True)
    else:
        with pytest.raises(ConflictError):
            await submit(svc, second, route)
    async with svc.repository.transaction() as tx:
        assert await tx.list_workloads() == [job]


async def test_automatic_insert_locks_fleet_before_missing_target_id(monkeypatch):
    svc = await service()
    decision = await review(svc)
    session = svc.repository.session_type
    get_key = session.get_idempotency
    seen = []

    async def record_lock(tx, scope, op, key):
        if scope == "fleet" and op.endswith(".identifier"):
            seen.append((op, key))
        return await get_key(tx, scope, op, key)

    monkeypatch.setattr(session, "get_idempotency", record_lock)
    await submit(svc, decision)
    assert seen == [("fleet.identifier", decision.fleet_name), ("capacity_pool.identifier", decision.pool_id)]


@pytest.mark.parametrize(
    "provenance",
    [
        {},
        {"owner_org_id": "acme", "automatic_project_id": "other", "automatic_policy_id": "approved"},
        {"owner_org_id": "acme", "automatic_project_id": "train", "automatic_policy_id": "retired"},
    ],
)
async def test_unrelated_fleet_claim_during_discovery_blocks_automatic_insert(monkeypatch, provenance):
    svc = await service()
    decision = await review(svc)
    propose = svc.automatic_capacity.propose
    peer = pool(
        fleet_name=decision.fleet_name, zone="us-west1-a", region="us-west1", accelerator_type="v5p-8", **provenance
    )

    async def claim(*args):
        async with svc.repository.transaction() as tx:
            await tx.put_capacity_pool(peer)
        return await propose(*args)

    monkeypatch.setattr(svc.automatic_capacity, "propose", claim)
    with pytest.raises(ConflictError):
        await submit(svc, decision)
    async with svc.repository.transaction() as tx:
        assert await tx.list_capacity_pools() == [peer]
        assert not await tx.list_workloads() and not await tx.list_events()


async def test_disable_winning_the_declaration_lock_rejects_submission(monkeypatch):
    svc = await service(pool())
    decision = await review(svc)
    session = svc.repository.session_type
    get_pool = session.get_capacity_pool

    async def disable_at_lock(tx, pool_id):
        candidate = await get_pool(tx, pool_id)
        disabled = candidate.model_copy(update={"enabled": False, "generation": 2})
        await tx.put_capacity_pool(disabled)
        return disabled

    monkeypatch.setattr(session, "get_capacity_pool", disable_at_lock)
    with pytest.raises(ConflictError):
        await submit(svc, decision)
    async with svc.repository.transaction() as tx:
        assert not await tx.list_workloads() and not await tx.list_events()


async def test_revoked_team_credential_is_not_still_authority_for_discovery():
    svc = await service(user={})
    actor = USER.model_copy()
    actor._team_token_id = "revoked"
    with pytest.raises(AuthorizationError):
        await svc.resolve_capacity(actor, **SCOPE, capacity=intent())
    assert svc.automatic_capacity.calls == 0


@pytest.mark.parametrize("project", ["other", "train"])
@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("zone", [None, "us-east5-b"])
async def test_legacy_command_cannot_match_or_reveal_automatic_pools(project, preview, zone):
    private = pool(owner_org_id="acme", automatic_project_id=project, automatic_policy_id="approved")
    svc = await service(private)
    args = dict(**SCOPE, fleet_name="research", node_type="v6e-8", command="train", pods=1, zone=zone)
    with pytest.raises(NotFoundError, match="was not found"):
        if preview:
            await svc.preview_pool_workload(USER, **args, handoff=None)
        else:
            await svc.submit_pool_workload(USER, **args, idempotency_key="legacy")
    async with svc.repository.transaction() as tx:
        assert not await tx.list_workloads()


@pytest.mark.parametrize("fleet, accelerator", [("private", "v6e-8"), ("private", "v5p-8"), ("missing", "v6e-8")])
async def test_legacy_callable_excludes_automatic_matches_and_suggestions(fleet, accelerator):
    private = pool(
        id="secret",
        fleet_name="private",
        owner_org_id="acme",
        automatic_project_id="other",
        automatic_policy_id="approved",
    )
    svc = await service(pool(), private)
    execution = rec.CallableExecution(
        artifact_uri="gs://bucket/train.pkl", sha256="a" * 64, python="3.11", result_uri="gs://bucket/results/out.pkl"
    )
    with pytest.raises(NoMatchingCapacityPoolError) as error:
        await svc.submit_pool_callable(
            USER,
            **SCOPE,
            fleet_name=fleet,
            accelerator_type=accelerator,
            pods=1,
            execution=execution,
            idempotency_key="job",
        )
    assert not error.value.available_enabled_accelerator_types
    assert error.value.available_fleets == ("research",)
    assert error.value.fleets_providing_requested_type == (("research",) if accelerator == "v6e-8" else ())
    async with svc.repository.transaction() as tx:
        assert not await tx.list_workloads()


async def test_manual_capacity_still_accepts_scoped_dev_principal():
    svc = await service(pool(), registered=False, grant=None)
    result = await review(svc)
    assert result.decision == "reuse"
    job, _ = await submit(svc, result)
    assert job.resolved_pool_id == "east" and svc.automatic_capacity.calls == 0


@pytest.mark.parametrize("phase", ["review", "submit", "store"])
async def test_revoked_grant_during_automatic_work_is_not_authority(monkeypatch, phase):
    svc = await service()
    result = await review(svc)
    if phase == "store":
        store = svc._store_workload

        async def revoke_at_store(tx, *args, **kwargs):
            job = await store(tx, *args, **kwargs)
            assert await tx.delete_role_grant(GRANT.key)
            return job

        monkeypatch.setattr(svc, "_store_workload", revoke_at_store)
    else:
        propose = svc.automatic_capacity.propose

        async def revoke_during_discovery(*args):
            async with svc.repository.transaction() as tx:
                assert await tx.delete_role_grant(GRANT.key)
            return await propose(*args)

        monkeypatch.setattr(svc.automatic_capacity, "propose", revoke_during_discovery)
    if phase == "review":
        denied = await review(svc)
        assert denied.decision == "blocked" and not denied.pool_id and not denied.fingerprint
    else:
        with pytest.raises((AuthorizationError, ConflictError)):
            await submit(svc, result)
    async with svc.repository.transaction() as tx:
        assert not await tx.list_capacity_pools() and not await tx.list_workloads() and not await tx.list_events()


async def test_disabled_actor_cannot_replay_a_reviewed_job():
    svc = await service()
    result = await review(svc)
    await submit(svc, result)
    async with svc.repository.transaction() as tx:
        await tx.put_user(rec.UserRecord(subject="alice", email="alice@example.org", created_by="ops", disabled=True))
    with pytest.raises(AuthorizationError):
        await submit(svc, result)
    assert svc.automatic_capacity.calls == 2


async def test_proposal_quota_group_cannot_disagree_with_another_fleet(monkeypatch):
    quota = {"quota_group": "shared", "quota_units_per_cell": 8, "quota_limit": 32}
    svc = await service(pool(zone="us-east5-b", **quota))
    propose = svc.automatic_capacity.propose

    async def conflicting(*args):
        candidate, expires_at = await propose(*args)
        return candidate.model_copy(update=quota), expires_at

    monkeypatch.setattr(svc.automatic_capacity, "propose", conflicting)
    assert (await review(svc)).decision == "blocked"


async def test_zone_overlap_during_discovery_cannot_hide_behind_a_different_region(monkeypatch):
    svc = await service()
    result = await review(svc)
    propose = svc.automatic_capacity.propose
    # Manual declarations have separate zone and region fields. The provider
    # quota is still shared for the same project, generation and exact zone.
    manual = pool(region="east", accelerator_type="v6e-16")

    async def insert_peer(*args):
        proposal = await propose(*args)
        async with svc.repository.transaction() as tx:
            await tx.put_capacity_pool(manual)
        return proposal

    monkeypatch.setattr(svc.automatic_capacity, "propose", insert_peer)
    with pytest.raises(ConflictError, match="Capacity changed during discovery"):
        await submit(svc, result)
    async with svc.repository.transaction() as tx:
        assert await tx.list_capacity_pools() == [manual]
        assert not await tx.list_workloads()


async def test_generation_policy_withdrawn_before_commit_rolls_back(monkeypatch):
    svc = await service()
    result = await review(svc)
    store = svc._store_workload

    async def withdraw(*args, **kwargs):
        job = await store(*args, **kwargs)
        svc.automatic_capacity = None
        return job

    monkeypatch.setattr(svc, "_store_workload", withdraw)
    with pytest.raises(ConflictError):
        await submit(svc, result)
    async with svc.repository.transaction() as tx:
        assert not await tx.list_capacity_pools() and not await tx.list_workloads() and not await tx.list_events()


async def test_budget_changed_during_discovery_is_checked_under_lock(monkeypatch):
    svc = await service()
    result = await review(svc)
    propose = svc.automatic_capacity.propose

    async def changed(*args):
        async with svc.repository.transaction() as tx:
            await tx.put_budget(rec.BudgetRecord(**SCOPE, updated_by="ops", limit=1))
        return await propose(*args)

    monkeypatch.setattr(svc.automatic_capacity, "propose", changed)
    with pytest.raises(ConflictError):
        async with asyncio.timeout(3):
            await submit(svc, result)
    async with svc.repository.transaction() as tx:
        assert not await tx.list_capacity_pools() and not await tx.list_workloads()
