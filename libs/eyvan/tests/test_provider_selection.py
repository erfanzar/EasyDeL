# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Project placement previews exercise the real in-memory control plane and scheduler."""

import json
from datetime import timedelta

import pytest
from test_mcp_fleet_preview import _pool
from test_mcp_policy import ADMIN, MANAGER, PROJECT, _job
from test_mcp_server import HELLO, _client
from test_mcp_server import _isolated_home as _isolated_home
from test_reservation_persistence import _reservation

from eyvan import records as rec
from eyvan.config import EyvanSettings
from eyvan.server.api.mcp_placement import preview_capacity_options, preview_placement
from eyvan.server.api.mcp_results import fits_result
from eyvan.server.api.mcp_routes import TOOLS, McpScope, McpToolError, call_tool
from eyvan.server.service.errors import AuthorizationError, InputError

SCOPE = McpScope(**PROJECT, settings=EyvanSettings(capacity_race_width=2, gang_init_deadline_s=240))
SPEC = HELLO | {"gang": {"per_replica": {"tpu": 8}}}


@pytest.fixture
def svc():
    return _client().app.state.service


def _supply(name="pool", **update):
    limits = rec.ResourceLimits(cpu=8, memory_gib=32, tpu=8)
    return _pool().model_copy(
        update={"id": name, "accelerator_type": "v5p-16", "capacity": limits, "allocatable": limits, **update}
    )


def _ready(pool, name="hidden-cell", **update):
    return pool.make_cell(name).model_copy(
        update={"state": rec.CellState.READY, "last_heartbeat_at": rec.utcnow(), **update}
    )


async def test_fresh_shared_chips_require_one_host_and_do_not_mutate(svc):
    pool = _supply(chip_sharing=True)
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        await tx.put_capacity_pool(_supply("dedicated"))
        await tx.put_cell(_ready(pool))
        before = await tx.list_events(), await tx.list_cells(), await tx.list_capacity_pools()
    spec = HELLO | {"gang": {"per_replica": {"tpu": 2}}, "tpu_chips": {"count": 2, "indexes": [4, 5]}}
    doc = await preview_placement(svc, MANAGER, SCOPE, {"spec": spec})
    assert doc["submitted"] is False and doc["eligibility"]["placeable_now"] is True
    (row,) = doc["options"]
    assert row["mode"] == "shared_host_local_chips" and row["chips_per_host"] == 4
    assert row["hosts_per_slice"] == 2 and row["warm"]["idle"] == 1
    assert doc["placement"]["gang_initialization"]["initialization_timeout_s"] == 240
    assert doc["placement"]["in_place_subdivision"] == doc["placement"]["online_training_resize"] == "unsupported"
    assert "hidden" not in str(doc)
    spec["tpu_chips"]["indexes"] = [3, 4]
    bad = await preview_placement(svc, MANAGER, SCOPE, {"spec": spec})
    assert bad["options"] == [] and bad["eligibility"]["placeable_now"] is False
    async with svc.repository.transaction() as tx:
        assert (await tx.list_events(), await tx.list_cells(), await tx.list_capacity_pools()) == before
        assert not await tx.list_leases() and not await tx.list_workloads()


@pytest.mark.parametrize("project", ["r", "foreign-project"])
async def test_future_holds_are_not_advertised_as_idle_supply(svc, project):
    pool = _supply()
    cell = _ready(
        pool, availability=rec.CapacityBeliefState(provision_latencies_s=(4321,), last_observed_at=rec.utcnow())
    )
    start = rec.utcnow() + timedelta(hours=1)
    hold = _reservation(
        org_id=PROJECT["org_id"],
        project_id=project,
        cell_ids=(cell.id,),
        pool_id=pool.id,
        template_fingerprint=pool.template_fingerprint,
        starts_at=start,
        ends_at=start + timedelta(hours=1),
        deadline=start + timedelta(minutes=5),
    )
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        await tx.put_cell(cell)
        await tx.put_cell_reservation(hold)
    doc = await preview_capacity_options(svc, MANAGER, SCOPE, {"spec": SPEC})
    (row,) = doc["options"]
    assert not doc["eligibility"]["placeable_now"]
    assert row["warm"]["idle"] == 0 and row["warm"]["idle_hourly_cost"] is None
    assert hold.id not in str(doc) and cell.id not in str(doc)
    if project != PROJECT["project_id"]:
        assert row["warm"]["ready"] == 0 and row["startup_p95_s"] is None


async def test_independent_slices_are_not_an_in_place_split_or_resize(svc):
    pool = _supply()
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        await tx.put_cell(_ready(pool))
    args = {"spec": SPEC | {"cell_group_count": 2}, "duration_hours": 1.5}
    doc = await preview_placement(svc, MANAGER, SCOPE, args)
    (row,) = doc["options"]
    assert row["mode"] == "dedicated" and row["independent_slices"] == 2
    assert row["estimated_cost"] == 48 and doc["eligibility"]["placeable_now"] is False
    async with svc.repository.transaction() as tx:
        await tx.put_cell(_ready(pool, "second"))
    assert (await preview_placement(svc, MANAGER, SCOPE, args))["eligibility"]["placeable_now"] is True
    multi = SPEC | {"worker_count": 2, "provider": "gcp", "required_executor": "eyvan-native"}
    doc = await preview_placement(svc, MANAGER, SCOPE, {"spec": multi})
    assert doc["options"][0]["independent_slices"] == 2 and doc["eligibility"]["placeable_now"] is False


async def test_spot_price_observations_and_races_are_not_promises(svc):
    now = rec.utcnow()
    belief = rec.CapacityBeliefState(
        success_evidence=3,
        failure_evidence=1,
        provision_latencies_s=(10, 30),
        interruptions=1,
        successful_hours=5,
        last_observed_at=now,
    )
    spot = _supply("spot", capacity_class=rec.CapacityClass.SPOT, unit_prices={"tpu": 0.5})
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(spot)
        await tx.put_capacity_pool(_supply())
        await tx.put_cell(_ready(spot, availability=belief))
    args = {"spec": SPEC | {"additional_capacity_classes": ["spot"], "cross_region_transfer_policy": "ban"}}
    doc = await preview_capacity_options(svc, MANAGER, SCOPE, args)
    assert doc["acquisition"] == {
        "started": False,
        "fleet_race_width": 2,
        "inference_race": "separate_deployment_policy",
    }
    row, ondemand = doc["options"]
    assert row["pool_id"] == "spot" and row["estimated_cost"] == 4 and row["price_source"] == "pool:spot"
    assert row["startup_p95_s"] == 30 and row["provision_success_probability"] == 0.75
    assert row["interruptions_per_hour"] == 0.2 and row["provider_preemptible"]
    assert row["warm"]["idle_hourly_cost"] == 4 and row["data_transfer_policy"] == "ban"
    assert row["data_transfer_cost"] is None and row["requeued_fraction"] is None
    assert row["interruption_adjusted_cost"] is None  # no measured lost work
    assert ondemand["startup_p95_s"] is None and ondemand["provision_success_probability"] is None
    assert not ondemand["provider_preemptible"] and "hidden" not in str(doc)


async def test_no_stale_or_foreign_evidence_even_for_admin(svc):
    pool = _supply()
    old = rec.utcnow() - timedelta(days=8)
    belief = rec.CapacityBeliefState(last_observed_at=old, provision_latencies_s=(9876,), successful_hours=4)
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        await tx.put_capacity_pool(_supply("hidden-pool", owner_org_id="other"))
        await tx.put_cell(_ready(pool, last_heartbeat_at=old, availability=belief))
        await tx.put_workload(_job("hidden-parent", project="hidden-project", state=rec.WorkloadState.RUNNING))
        await tx.put_cell(
            _ready(
                pool,
                "owned",
                autoscale_request_workload_id="hidden-parent",
                availability=belief.model_copy(update={"last_observed_at": rec.utcnow()}),
            )
        )
    doc = await preview_capacity_options(svc, ADMIN, SCOPE, {"spec": SPEC})
    (row,) = doc["options"]
    assert row["warm"]["idle"] == 0 and not doc["eligibility"]["placeable_now"]
    assert row["startup_p95_s"] is row["interruptions_per_hour"] is row["provision_success_probability"] is None
    assert "hidden" not in str(doc) and "9876" not in str(doc)
    with pytest.raises(McpToolError) as err:
        await preview_placement(svc, ADMIN, SCOPE, {"spec": SPEC, "parent_workload_id": "hidden-parent"})
    assert err.value.status == 404 and "hidden" not in str(err.value)


async def test_adjustment_requires_priced_matching_project_history(svc):
    pool = _supply(capacity_class=rec.CapacityClass.SPOT)
    spec = SPEC | {"capacity_class": "spot"}
    now = rec.utcnow()
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        for project, charge in (("r", 2), ("other", 9876)):
            cell = _ready(pool, f"hidden-{project}")
            job = _job(
                project, project=project, state=rec.WorkloadState.SUCCEEDED, gang=spec["gang"], capacity_class="spot"
            )
            await tx.put_workload(job)
            await tx.put_cell(cell)
            for reason, cost in (("preempted", charge), ("succeeded", 16)):
                await tx.put_lease(
                    rec.LeaseRecord(
                        id=f"{project}-{reason}",
                        workload_id=job.id,
                        cell_id=cell.id,
                        org_id="acme",
                        project_id=project,
                        state=rec.LeaseState.RELEASED,
                        resources=job.spec.gang,
                        expires_at=now,
                        fencing_token="hidden",
                        settled_at=now,
                        settlement_reason=reason,
                        settled_cost=cost,
                        hourly_cost=16,
                    )
                )
    doc = await preview_capacity_options(svc, ADMIN, SCOPE, {"spec": spec})
    (row,) = doc["options"]
    assert row["interruption_adjusted_cost"] == 18 and row["history_samples"] == 1
    assert row["requeued_fraction"] == 1
    assert row["warm"]["idle"] == 1 and "9876" not in str(doc)


async def test_limits_unknown_prices_and_region_policy(svc):
    async with svc.repository.transaction() as tx:
        for pool in (
            _supply(),
            _supply("missing", unit_prices={}),
            _supply("west", region="us-west1"),
            _supply("south", region="south"),
            _supply("gpu-only", unit_prices={"gpu": 3}),
        ):
            await tx.put_capacity_pool(pool)
        await tx.put_policy(rec.PolicyRecord(**PROJECT, updated_by="root", allowed_regions=("us-east5", "south")))
    args = {"spec": SPEC | {"allowed_regions": ["us-east5", "us-west1"]}}
    doc = await preview_capacity_options(svc, MANAGER, SCOPE, args)
    assert [r["pool_id"] for r in doc["options"]] == ["pool", "gpu-only", "missing"]
    assert doc["options"][1]["estimated_cost"] is doc["options"][2]["hourly_cost"] is None
    assert (await preview_capacity_options(svc, MANAGER, SCOPE, args | {"max_cost": 16}))["total"] == 1
    assert (await preview_capacity_options(svc, MANAGER, SCOPE, args | {"max_cost": 15}))["total"] == 0
    async with svc.repository.transaction() as tx:
        await tx.put_budget(rec.BudgetRecord(**PROJECT, updated_by="root", limit=20, spent=5))
    assert (await preview_capacity_options(svc, MANAGER, SCOPE, args))["options"] == []
    with pytest.raises(InputError):
        await preview_placement(svc, MANAGER, SCOPE, {"spec": SPEC | {"region": "us-west1"}})


async def test_cursor_binds_scope_request_and_tool_beyond_preflight_top_ten(svc):
    async with svc.repository.transaction() as tx:
        for i in range(13):
            await tx.put_capacity_pool(_supply(f"p{i:02}"))
    args = {"spec": SPEC, "limit": 10}
    first = await preview_capacity_options(svc, ADMIN, SCOPE, args)
    more = args | {"cursor": first["next_cursor"]}
    last = await preview_capacity_options(svc, ADMIN, SCOPE, more)
    assert fits_result(first) and len(first["options"]) == 10 and last["next_cursor"] is None
    assert [row["pool_id"] for row in last["options"]] == ["p10", "p11", "p12"]
    for handler, scope, request in (
        (preview_placement, SCOPE, more),
        (preview_capacity_options, McpScope("acme", "s"), more),
        (preview_capacity_options, SCOPE, more | {"max_cost": 20}),
    ):
        with pytest.raises(ValueError, match="cursor"):
            await handler(svc, ADMIN, scope, request)


@pytest.mark.parametrize("handler", [preview_placement, preview_capacity_options])
async def test_repricing_cannot_move_an_unseen_pool_behind_the_cursor(svc, handler):
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(_supply("a", unit_prices={"tpu": 2}))
        await tx.put_capacity_pool(_supply("b", unit_prices={"tpu": 3}))
    args = {"spec": SPEC, "limit": 1}
    first = await handler(svc, ADMIN, SCOPE, args)
    assert first["options"][0]["pool_id"] == "a" and first["next_cursor"]
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(_supply("b", unit_prices={"tpu": 1}))
    with pytest.raises(McpToolError, match="restart") as stale:
        await handler(svc, ADMIN, SCOPE, args | {"cursor": first["next_cursor"]})
    assert stale.value.status == 409
    fresh = await handler(svc, ADMIN, SCOPE, args)
    assert fresh["options"][0]["pool_id"] == "b"


@pytest.mark.parametrize("handler", [preview_placement, preview_capacity_options])
async def test_scope_and_scalar_validation(svc, handler):
    with pytest.raises(AuthorizationError):
        await handler(svc, MANAGER, McpScope("acme", "other"), {"spec": SPEC})
    with pytest.raises(McpToolError):
        await handler(svc, ADMIN, McpScope(None, None), {"spec": SPEC})
    for arg in ({"duration_hours": 0}, {"max_cost": -1}, {"max_cost": True}, {"max_cost": float("inf")}, {"limit": 0}):
        with pytest.raises(McpToolError):
            await handler(svc, MANAGER, SCOPE, {"spec": SPEC, **arg})


async def test_hidden_pool_cannot_change_reported_eligibility(svc):
    before = await preview_placement(svc, ADMIN, SCOPE, {"spec": SPEC})
    async with svc.repository.transaction() as tx:
        pool = _supply("other-org", owner_org_id="other")
        await tx.put_capacity_pool(pool)
        await tx.put_cell(_ready(pool))
    after = await preview_placement(svc, ADMIN, SCOPE, {"spec": SPEC})
    assert before["eligibility"] == after["eligibility"] and not after["options"]


@pytest.mark.parametrize("handler", [preview_placement, preview_capacity_options])
async def test_orphan_in_global_snapshot_never_returns_foreign_identifiers(svc, handler):
    async with svc.repository.transaction() as tx:
        await tx.put_lease(
            rec.LeaseRecord(
                id="hidden-lease",
                workload_id="hidden-job",
                cell_id="hidden-cell",
                org_id="other",
                project_id="hidden-project",
                resources=_job("example").spec.gang,
                expires_at=rec.utcnow() + timedelta(hours=1),
                fencing_token="hidden-token",
            )
        )
    with pytest.raises(McpToolError) as err:
        await handler(svc, MANAGER, SCOPE, {"spec": SPEC})
    assert err.value.status == 503 and "hidden" not in str(err.value)
    result = await call_tool(TOOLS[handler.__name__], {"spec": SPEC}, service=svc, principal=MANAGER, scope=SCOPE)
    assert result["isError"] and "hidden" not in str(result)
    assert json.loads(result["content"][0]["text"])["status"] == 503


@pytest.mark.parametrize("competitor_pool,can_fit", [("cheap", False), ("costly", True)])
async def test_price_screen_only_restricts_candidate_not_competing_project(svc, competitor_pool, can_fit):
    async with svc.repository.transaction() as tx:
        for pool in (_supply("cheap"), _supply("costly", unit_prices={"tpu": 6})):
            await tx.put_capacity_pool(pool)
            await tx.put_cell(_ready(pool, f"hidden-{pool.id}"))
        await tx.put_workload(
            _job(
                "hidden-competitor",
                project="other",
                gang=SPEC["gang"],
                intra_band_priority=999,
                preferred_cells=(f"hidden-{competitor_pool}",),
            )
        )
    uncapped = await preview_placement(svc, MANAGER, SCOPE, {"spec": SPEC})
    assert uncapped["eligibility"]["placeable_now"] is True
    doc = await preview_placement(svc, MANAGER, SCOPE, {"spec": SPEC, "max_cost": 16})
    assert doc["eligibility"]["placeable_now"] is can_fit
    assert [r["pool_id"] for r in doc["options"]] == ["cheap"] and "hidden" not in str(doc)


async def test_rate_and_ownership_from_one_snapshot(svc, monkeypatch):
    pool = _supply()
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        await tx.put_cell(_ready(pool))
    estimate = svc.estimate_workload

    async def replaced_estimate(*args, **kwargs):
        async with svc.repository.transaction() as tx:
            await tx.put_capacity_pool(_supply(owner_org_id="other", unit_prices={"tpu": 9876}))
        return await estimate(*args, **kwargs)

    monkeypatch.setattr(svc, "estimate_workload", replaced_estimate)
    doc = await preview_capacity_options(svc, MANAGER, SCOPE, {"spec": SPEC})
    assert doc["options"][0]["estimated_cost"] == 16
    assert doc["options"][0]["warm"]["idle_hourly_cost"] == 16


@pytest.mark.parametrize(
    "placement",
    [
        {"cell_group_count": 2},
        {
            "placement": "elastic",
            "worker_count": 2,
            "worker_resource_scope": "per_worker",
            "provider": "gcp",
            "required_executor": "eyvan-native",
        },
    ],
)
async def test_two_single_unit_pools_form_one_priced_placement(svc, placement):
    async with svc.repository.transaction() as tx:
        for name, rate in (("first", 1), ("second", 3)):
            pool = _supply(name, min_cells=0, max_cells=1, unit_prices={"tpu": rate})
            await tx.put_capacity_pool(pool)
            await tx.put_cell(_ready(pool, f"hidden-{name}"))
    args = {"spec": SPEC | placement, "duration_hours": 1.5}
    doc = await preview_placement(svc, MANAGER, SCOPE, args | {"max_cost": 48})
    assert doc["eligibility"]["placeable_now"] is True
    assert doc["eligibility"]["estimated_cost"] == 48
    assert [r["estimated_cost"] for r in doc["options"]] == [12, 36]
    assert all(r["quote_scope"] == "placement_share" and r["independent_slices"] == 1 for r in doc["options"])
    assert "hidden" not in str(doc)
    over = await preview_placement(svc, MANAGER, SCOPE, args | {"max_cost": 47})
    assert over["eligibility"]["placeable_now"] is False
    assert not over["options"]
