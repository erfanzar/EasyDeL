# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Targeted regression, parity, and zero-leak tests for arch-capacity consolidation."""

from __future__ import annotations

import json
import subprocess
import urllib.request
from collections import Counter
from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
from io import BytesIO
from pathlib import Path

import pytest

from eyvan._internal.ssh import SshDestination
from eyvan.capacity.drivers._common import (
    FencedCapacityDriverBase,
    accept_mutation,
    assert_owns_record,
    stamp_mutation,
)
from eyvan.capacity.drivers.base import (
    CapacityProviderFailureCode,
    MutationContext,
    StaleMutationError,
)
from eyvan.capacity.drivers.gcp import _CELL_MUTATION_LOCK_USERS, _CELL_MUTATION_LOCKS, _cell_mutation_lock
from eyvan.capacity.drivers.gcp_attach import _MAX_SSH_READERS, GcpAttachCapacityDriver
from eyvan.capacity.drivers.kubernetes import _MAX_CACHED_QUEUES, KubernetesCapacityDriver
from eyvan.capacity.fleet_state import (
    _EXCLUSIVE_LOCKS,
    _MAX_EXCLUSIVE_LOCKS,
    FleetCellRecord,
    FleetStateStore,
    LocalBackend,
    _lock_for,
)
from eyvan.capacity.hardware_catalog import hardware_catalog
from eyvan.capacity.planning import (
    CapacityPlanner,
    CapacitySimulation,
    _cell_matches_cached_template,
    _materialize_from_template,
    cell_matches_template,
)
from eyvan.capacity.providers._common import (
    classify_http_error,
    normalize_content_addressed_gcs_uri,
    sanitized_gcp_name,
    validate_quota_bounds,
)
from eyvan.capacity.providers.gcp.compute_instances import (
    _MAX_PREFLIGHT_PROJECTS,
    GcloudNativeWorkerArtifactAccessStore,
    GcloudNativeWorkerSecretStore,
)
from eyvan.capacity.providers.gcp.quota_discovery import GcpTpuQuotaDiscovery
from eyvan.capacity.providers.gcp.tpu_ssh import SshTpuNodeReader
from eyvan.domain import (
    Budget,
    CapacityCell,
    CapacityClass,
    CapacityLease,
    CheckpointMode,
    CheckpointPolicy,
    IdentityScope,
    PlacementMode,
    PriorityBand,
    ResourceGang,
    ResourceVector,
    Scheduler,
    WorkerResourceScope,
    WorkloadIdentity,
    WorkloadSpec,
)
from eyvan.domain._fast_scheduler import FastScheduler, is_eyvancore_available
from eyvan.domain.inference_router import (
    PrefixLocalityIndex,
    ReplicaRoutingCandidate,
    compute_prefix_chunk_hashes,
    extract_canonical_prefix,
    rank_replicas,
)
from eyvan.records import (
    CapacityPoolRecord,
    CellState,
    CommandExecution,
    WorkloadDefinition,
    WorkloadRecord,
    WorkloadState,
)
from eyvan.records import ResourceGang as ApiResourceGang
from eyvan.records import ResourceVector as ApiResourceVector

_NOW = datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC)


def _pool(
    pool_id: str,
    *,
    zone: str = "us-central1-a",
    max_cells: int = 8,
    min_cells: int = 0,
    capacity_class: CapacityClass = CapacityClass.ON_DEMAND,
    quota_group: str | None = None,
    quota_limit: int | None = None,
    quota_units_per_cell: int | None = None,
    labels: dict[str, str] | None = None,
) -> CapacityPoolRecord:
    return CapacityPoolRecord(
        id=pool_id,
        fleet_name="demo",
        node_type=pool_id,
        provider="gcp",
        capacity_backend="gcp-tpu",
        provider_project="example-project-1",
        region=zone.rsplit("-", 1)[0],
        zone=zone,
        capacity=ApiResourceVector(cpu=32, memory_gib=128, tpu=4),
        allocatable=ApiResourceVector(cpu=32, memory_gib=128, tpu=4),
        unit_prices={"cpu": 0.01, "memory_gib": 0.002, "tpu": 1.25},
        accelerator_type="v5litepod-4",
        capacity_class=capacity_class,
        executor="eyvan-native",
        agent_endpoint="http://127.0.0.1:8090",
        labels={"eyvan_pool": pool_id, **(labels or {})},
        min_cells=min_cells,
        max_cells=max_cells,
        initial_cells=min_cells,
        quota_group=quota_group,
        quota_limit=quota_limit,
        quota_units_per_cell=quota_units_per_cell,
        initialized_at=_NOW - timedelta(hours=1),
        created_at=_NOW - timedelta(hours=1),
    )


def _workload(
    wid: str,
    *,
    required_labels: dict[str, str] | None = None,
    worker_count: int = 1,
    placement: PlacementMode = PlacementMode.ATOMIC,
    created_at: datetime | None = None,
) -> WorkloadRecord:
    return WorkloadRecord(
        id=wid,
        org_id="org-1",
        project_id="proj-1",
        created_by="user-1",
        state=WorkloadState.PENDING,
        created_at=created_at or (_NOW - timedelta(minutes=10)),
        spec=WorkloadDefinition(
            name=wid,
            gang=ApiResourceGang(
                replicas=1,
                per_replica=ApiResourceVector(cpu=4, memory_gib=16, tpu=4),
            ),
            execution=CommandExecution(command="echo ok"),
            provider="gcp" if worker_count > 1 else None,
            required_executor="eyvan-native" if worker_count > 1 else None,
            required_labels=required_labels or {},
            worker_count=worker_count,
            worker_resource_scope=WorkerResourceScope.PER_WORKER,
            placement=placement,
        ),
    )


# ---- Shared driver & provider primitives -----------------------------------


def test_shared_fencing_and_contract_validation(tmp_path: Path) -> None:
    record = FleetCellRecord(name="cell-1")
    ctx1 = MutationContext(generation=1, fencing_token="tok-a", idempotency_key="k1")
    assert accept_mutation(record, ctx1) is True
    stamp_mutation(record, ctx1)
    assert accept_mutation(record, ctx1) is False

    # Wrong fencing token at same generation and stale generation are both rejected.
    with pytest.raises(StaleMutationError):
        accept_mutation(record, MutationContext(generation=1, fencing_token="tok-b", idempotency_key="k2"))
    with pytest.raises(StaleMutationError):
        assert_owns_record(
            record, "cell-1", MutationContext(generation=0, fencing_token="tok-a", idempotency_key="k3"), action="delete"
        )

    # Idempotency window is bounded at 64 entries.
    for i in range(100):
        stamp_mutation(record, MutationContext(generation=2, fencing_token="tok-c", idempotency_key=f"k-{i}"))
    assert len(record.idempotency_keys) == 64
    assert record.idempotency_keys[-1] == "k-99"

    class _DummyDriver(FencedCapacityDriverBase):
        provider_name = "dummy"
        execution_backend = "eyvan-native"
        capacity_classes = ("spot", "on-demand")

    drv = _DummyDriver(FleetStateStore(LocalBackend(tmp_path / "fleet.json")))
    assert (
        drv._validate_contract(
            {
                "provider": "dummy",
                "capacity_backend": "dummy",
                "executor": "eyvan-native",
                "capacity_class": "on_demand",
            }
        )
        == "on-demand"
    )
    with pytest.raises(ValueError, match="unsupported dummy capacity class"):
        drv._validate_contract(
            {
                "provider": "dummy",
                "capacity_backend": "dummy",
                "executor": "eyvan-native",
                "capacity_class": "reserved",
            }
        )


def test_shared_provider_helpers_classify_and_normalize() -> None:
    stockout = classify_http_error(
        "TestCloud",
        code="OutOfCapacity",
        message="none left",
        capacity_codes=frozenset({"OutOfCapacity"}),
        conclusive_codes=frozenset({"InvalidParam"}),
    )
    assert stockout.code is CapacityProviderFailureCode.STOCKOUT

    throttled = classify_http_error(
        "TestCloud",
        code="",
        message="slow down",
        capacity_codes=frozenset(),
        conclusive_codes=frozenset(),
        status_code=429,
    )
    assert throttled.code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE

    conclusive = classify_http_error(
        "TestCloud",
        code="InvalidParam",
        message="bad",
        capacity_codes=frozenset(),
        conclusive_codes=frozenset({"InvalidParam"}),
        status_code=400,
    )
    assert conclusive.code is CapacityProviderFailureCode.CONFIGURATION

    name = sanitized_gcp_name("123_VERY_LONG_" + "x" * 90, suffix="-r1", require_alpha=True)
    assert len(name) <= 63
    assert name[0].isalpha()
    assert name.endswith("-r1")

    digest = "a" * 64
    uri = f"gs://example-bucket/prefix/runtime/wheels/{digest}/eyvan-1.0-py3-none-any.whl"
    assert (
        normalize_content_addressed_gcs_uri(
            uri,
            artifact_root_uri="gs://example-bucket/prefix",
            subdir="wheels",
            label="wheel",
            layout_hint="root/runtime/wheels/<sha>/<whl>",
            error_cls=ValueError,
            validate_sha256=lambda s: s if len(s) == 64 else (_ for _ in ()).throw(ValueError("bad sha")),
            validate_filename=lambda n: n if n.endswith(".whl") else (_ for _ in ()).throw(ValueError("bad whl")),
        )
        == uri
    )
    with pytest.raises(ValueError):
        normalize_content_addressed_gcs_uri(
            f"gs://other-bucket/prefix/runtime/wheels/{digest}/eyvan.whl",
            artifact_root_uri="gs://example-bucket/prefix",
            subdir="wheels",
            label="wheel",
            layout_hint="root/runtime/wheels/<sha>/<whl>",
            error_cls=ValueError,
            validate_sha256=lambda s: s,
            validate_filename=lambda n: n,
        )

    validate_quota_bounds(None, None, None)
    validate_quota_bounds(32, 16, _NOW)
    with pytest.raises(ValueError, match="unlimited quota"):
        validate_quota_bounds(None, 4, None)
    with pytest.raises(ValueError, match="must not exceed"):
        validate_quota_bounds(8, 16, None)
    with pytest.raises(ValueError, match="timezone-aware"):
        validate_quota_bounds(8, 4, datetime(2026, 2, 1, 12, 0))


# ---- Capacity planning O(N) index & materialization parity -----------------


def test_planning_template_materialization_and_generic_index_parity() -> None:
    pool_a = _pool("pool-a", labels={"tier": "gold", "region_tag": "east"})
    pool_b = _pool("pool-b", labels={"tier": "silver", "region_tag": "west"})
    tpl_1 = pool_a.make_cell("_tpl", worker_count=1).model_copy(update={"state": CellState.READY})
    tpl_4 = pool_a.make_cell("_tpl", worker_count=4).model_copy(update={"state": CellState.READY})

    mat_1 = _materialize_from_template(tpl_1, "cell-alpha", 1)
    ref_1 = pool_a.make_cell("cell-alpha", worker_count=1).model_copy(update={"state": CellState.READY})
    assert mat_1.id == ref_1.id and cell_matches_template(mat_1, ref_1)
    assert _cell_matches_cached_template(mat_1, tpl_1)

    mat_4 = _materialize_from_template(tpl_4, "cell-multi-1", 4)
    ref_4 = pool_a.make_cell("cell-multi-1", worker_count=4).model_copy(update={"state": CellState.READY})
    assert mat_4.id == ref_4.id and cell_matches_template(mat_4, ref_4)
    assert mat_4.provider_options["node_prefix"] == ref_4.provider_options["node_prefix"]
    assert _cell_matches_cached_template(mat_4, tpl_4)

    # Generic workload matching via inverted index matches only pool-a.
    w_generic = _workload("w-gen", required_labels={"tier": "gold", "region_tag": "east"})
    sim = CapacitySimulation.build((pool_a, pool_b), (), (w_generic,), (), _NOW)
    virtual_pools = {sim.pool_by_cell_id[cid] for cid in sim.virtual_worker_count_by_cell_id}
    assert virtual_pools == {"pool-a"}


def test_elastic_warm_supply_indexed_matches_unindexed_fallback() -> None:
    pools = [_pool("p1"), _pool("p2")]
    w = _workload("w-elastic", worker_count=5, placement=PlacementMode.ELASTIC)

    owned_a: Counter[tuple[str, int, str]] = Counter({("p1", 2, "w-elastic"): 1, ("p2", 1, "other"): 2})
    shared_a: Counter[tuple[str, int]] = Counter({("p1", 4): 1, ("p2", 2): 1, ("p2", 1): 2})
    owned_b = Counter(owned_a)
    shared_b = Counter(shared_a)

    packed_indexed = CapacitySimulation._consume_elastic_warm_supply(
        w,
        pools,
        free_owned_exact_supply=owned_a,
        free_shared_exact_supply=shared_a,
        shared_widths_by_pool={"p1": {4}, "p2": {1, 2}},
        owned_widths_by_pool_owner={("p1", "w-elastic"): {2}},
    )
    packed_fallback = CapacitySimulation._consume_elastic_warm_supply(
        w,
        pools,
        free_owned_exact_supply=owned_b,
        free_shared_exact_supply=shared_b,
    )
    assert packed_indexed == packed_fallback == 5
    assert owned_a == owned_b
    assert shared_a == shared_b


def test_shared_quota_min_heap_fairness_and_cross_pool_donation() -> None:
    p1 = _pool("p1", quota_group="qg", quota_limit=8, quota_units_per_cell=4, max_cells=4)
    p2 = _pool("p2", quota_group="qg", quota_limit=8, quota_units_per_cell=4, max_cells=4)
    # p2 holds 2 idle cells (8 quota units); p1 has a pending workload waiting > 180s.
    idle_cells = (
        p2.make_cell("p2-0001", worker_count=1).model_copy(update={"state": CellState.READY}),
        p2.make_cell("p2-0002", worker_count=1).model_copy(update={"state": CellState.READY}),
    )
    w_p1 = _workload("w-p1", required_labels={"eyvan_pool": "p1"}, created_at=_NOW - timedelta(minutes=10))
    sim = CapacitySimulation.build((p1, p2), idle_cells, (w_p1,), (), _NOW)
    from eyvan.server.service.scheduling import to_core_cell, to_core_workload

    result = Scheduler().schedule(
        (to_core_workload(w_p1, None),),
        tuple(to_core_cell(c) for c in sim.cells),
    )
    demand = sim.demand((p1, p2), (), result, (w_p1,), _NOW)
    planner = CapacityPlanner((p1, p2), {"p1": [], "p2": list(idle_cells)}, _NOW)
    plans = planner.plan(demand)
    assert "w-p1" in planner.quota_blocked_workload_ids
    assert len(plans["p2"].forced_drain_cell_ids) == 1


# ---- Domain ResourceVector Decimal precision & Scheduler/Router parity -----


def test_resource_vector_exact_ibm_decimal_context_semantics() -> None:
    a = ResourceVector(cpu=Decimal("1.23456"), gpu=Decimal("2"))
    b = ResourceVector(memory_gib=Decimal("9.87654"), gpu=Decimal("3"))
    with localcontext() as ctx:
        ctx.prec = 4
        summed = a + b
        assert summed["cpu"] == Decimal("1.235")
        assert summed["memory_gib"] == Decimal("9.877")
        assert summed["gpu"] == Decimal("5")
        diff = summed - ResourceVector(gpu=Decimal("1"))
        assert diff["cpu"] == Decimal("1.235")
        assert diff["gpu"] == Decimal("4")
        totaled = ResourceVector.total((a, b))
        assert totaled == summed
    assert ResourceVector(cpu=2, gpu=1) == ResourceVector([("gpu", 1), ("cpu", 2)])
    assert hash(ResourceVector(cpu=2, gpu=1)) == hash(ResourceVector([("gpu", 1), ("cpu", 2)]))
    assert ResourceVector(cpu=4, gpu=2).dot(ResourceVector(cpu=Decimal("0.5"), gpu=Decimal("3.0"))) == Decimal("8.0")
    assert ResourceVector(cpu=2, gpu=4).dominant_share(ResourceVector(cpu=8, gpu=8)) == Decimal("0.5")
    assert ResourceVector(cpu=1).dominant_share(ResourceVector(gpu=4)).is_infinite()


def _scheduler_fixture() -> tuple[
    tuple[WorkloadSpec, WorkloadSpec],
    list[CapacityCell],
    tuple[CapacityLease, ...],
    tuple[Budget, ...],
]:
    ident = WorkloadIdentity("t1", "p1", "u1")
    cells = [
        CapacityCell(
            f"cell-{i}",
            ResourceVector(cpu=16, memory_gib=64, tpu=4),
            CapacityClass.SPOT if i % 2 == 0 else CapacityClass.ON_DEMAND,
            unit_prices=ResourceVector(cpu=Decimal("0.01"), memory_gib=Decimal("0.002"), tpu=Decimal(1 + i % 3)),
            route_priority=i % 4,
            worker_count=1 if i < 6 else 2,
        )
        for i in range(10)
    ]
    w_ord = WorkloadSpec(
        "w-ord",
        ident,
        (ResourceGang("g1", 1, ResourceVector(cpu=4, memory_gib=16, tpu=4)),),
        priority=PriorityBand.PRODUCTION,
        preferred_cells=("cell-3", "cell-1"),
    )
    w_elastic = WorkloadSpec(
        "w-el",
        ident,
        (ResourceGang("g1", 1, ResourceVector(cpu=4, memory_gib=16, tpu=2)),),
        priority=PriorityBand.INTERACTIVE,
        worker_count=3,
        worker_resource_scope=WorkerResourceScope.PER_WORKER,
        placement=PlacementMode.ELASTIC,
    )
    budgets = (Budget(IdentityScope("t1"), Decimal("500")),)
    existing = (
        CapacityLease(
            "ls-low",
            "w-low",
            1,
            ident,
            "cell-0",
            ResourceVector(cpu=16, memory_gib=64, tpu=4),
            PriorityBand.BATCH,
            Decimal("4"),
            Decimal("4"),
            ResourceVector(cpu=16, memory_gib=64, tpu=4),
            CheckpointPolicy(CheckpointMode.ON_PREEMPTION, grace_period_seconds=30),
        ),
    )
    return (w_ord, w_elastic), cells, existing, budgets


def test_scheduler_fast_path_parity_and_cost_subclass_hook() -> None:
    workloads, cells, existing, budgets = _scheduler_fixture()
    w_ord = workloads[0]

    py_res = Scheduler().schedule(workloads, cells, leases=existing, budgets=budgets)
    fallback_res = FastScheduler(use_native=False).schedule(workloads, cells, leases=existing, budgets=budgets)
    assert py_res == fallback_res
    assert {p.lease.workload_id for p in py_res.placements} == {"w-ord", "w-el"}

    class _CustomCostScheduler(Scheduler):
        called = 0

        @staticmethod
        def _cost(
            workload: WorkloadSpec, requested: ResourceVector, cell: CapacityCell
        ) -> tuple[Decimal, Decimal, ResourceVector]:
            _CustomCostScheduler.called += 1
            return Decimal("7.5"), Decimal("7.5"), requested

    custom = _CustomCostScheduler().schedule((w_ord,), cells[:2], budgets=budgets)
    assert _CustomCostScheduler.called >= 1
    assert custom.placements[0].lease.reserved_cost == Decimal("7.5")


@pytest.mark.skipif(not is_eyvancore_available(), reason="eyvancore native extension not installed")
def test_scheduler_native_eyvancore_parity() -> None:
    workloads, cells, existing, budgets = _scheduler_fixture()
    py_res = Scheduler().schedule(workloads, cells, leases=existing, budgets=budgets)
    native_res = FastScheduler(use_native=True).schedule(workloads, cells, leases=existing, budgets=budgets)
    assert py_res == native_res


def test_prefix_locality_index_ttl_lru_invalidation_and_ranking() -> None:
    idx = PrefixLocalityIndex(ttl_s=10.0, max_entries=64)
    p1 = extract_canonical_prefix({"system": "sys", "messages": [{"role": "user", "content": "alpha " * 80}]})
    hashes = compute_prefix_chunk_hashes(p1, chunk_chars=64)
    assert len(hashes) >= 4

    idx.record_route(hashes, "rep-a", now=100.0)
    idx.record_route(hashes[:2], "rep-b", now=100.0)
    fracs = idx.match_fractions(hashes, ("rep-a", "rep-b", "rep-c"), now=105.0)
    assert fracs["rep-a"] == pytest.approx(1.0)
    assert fracs["rep-b"] == pytest.approx(2 / len(hashes))
    assert fracs["rep-c"] == 0.0

    # TTL expiration cleans up expired replica references.
    expired = idx.match_fractions(hashes, ("rep-a", "rep-b"), now=120.0)
    assert expired == {"rep-a": 0.0, "rep-b": 0.0}

    # LRU eviction keeps nodes bounded at max_entries=64 and prunes empty _replica_keys.
    for i in range(120):
        h = compute_prefix_chunk_hashes(f"unique-prompt-{i}-" + "z" * 80, chunk_chars=64)
        idx.record_route(h, f"rep-{i}", now=200.0 + i)
    assert len(idx) <= 64
    assert all(len(keys) > 0 for keys in idx._replica_keys.values())

    # Explicit invalidation removes replica completely.
    idx.record_route(hashes, "rep-del", now=400.0)
    assert idx.invalidate_replica("rep-del") == len(hashes)
    assert idx.replica_cached_chunks("rep-del") == 0

    cands = [
        ReplicaRoutingCandidate("r1", "http://192.0.2.1:8000", running_requests=0, kv_cache_utilization=0.1),
        ReplicaRoutingCandidate("r2", "http://192.0.2.2:8000", running_requests=0, kv_cache_utilization=0.1),
    ]
    r_a = rank_replicas(cands, tie_break_seed=42)
    r_b = rank_replicas(cands, tie_break_seed=42)
    assert [r.replica_id for r in r_a] == [r.replica_id for r in r_b]


# ---- Zero-leak bounded cache & lock churn invariants -----------------------


def test_bounded_caches_and_locks_do_not_leak_under_churn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. GCP per-cell mutation locks clean up on exit.
    before_locks = set(_CELL_MUTATION_LOCKS)
    for i in range(150):
        with _cell_mutation_lock("test-scope-churn", f"cell-{i}"):
            assert ("test-scope-churn", f"cell-{i}") in _CELL_MUTATION_LOCKS
    assert set(_CELL_MUTATION_LOCKS) == before_locks
    assert not any(k[0] == "test-scope-churn" for k in _CELL_MUTATION_LOCK_USERS)

    # 2. FleetStateStore exclusive lock table is bounded.
    for i in range(_MAX_EXCLUSIVE_LOCKS + 80):
        _lock_for("owner-churn", f"scope-{i}")
    assert len(_EXCLUSIVE_LOCKS) <= _MAX_EXCLUSIVE_LOCKS

    # 3. HardwareCatalog derived cache is bounded at 512.
    cat = hardware_catalog()
    for i in range(600):
        cat.get(f"synthetic-accel-{i}")
    assert len(cat._derived_cache) <= 512

    # 4. GcpAttachCapacityDriver SSH reader pool is bounded.
    attach = GcpAttachCapacityDriver(FleetStateStore(LocalBackend(tmp_path / "attach.json")))
    for i in range(_MAX_SSH_READERS + 40):
        attach._reader(f"user{i}@192.0.2.{(i % 250) + 1}", account=None)
    assert len(attach._ssh_readers) <= _MAX_SSH_READERS

    # 5. KubernetesCapacityDriver TTL caches are bounded.
    k8s = KubernetesCapacityDriver(FleetStateStore(LocalBackend(tmp_path / "k8s.json")), cluster_capacity_ttl_s=60.0)
    for i in range(_MAX_CACHED_QUEUES + 40):
        k8s._ttl_get(k8s._local_queue_cache, ("ns", f"q-{i}"), lambda v=i: f"cq-{v}")
    assert len(k8s._local_queue_cache) <= _MAX_CACHED_QUEUES

    # 6. Artifact bucket lock pool is bounded.
    for i in range(GcloudNativeWorkerArtifactAccessStore._MAX_BUCKET_LOCKS + 50):
        GcloudNativeWorkerArtifactAccessStore._bucket_lock(f"gs://example-bucket-{i}")
    assert len(GcloudNativeWorkerArtifactAccessStore._BUCKET_LOCKS) <= (
        GcloudNativeWorkerArtifactAccessStore._MAX_BUCKET_LOCKS
    )

    # 7. Secret preflight cache is bounded through the real caller_bind_state path.
    class _FakeResp:
        def __enter__(self) -> BytesIO:
            return BytesIO(json.dumps({"permissions": list(GcloudNativeWorkerSecretStore._BIND_PERMISSIONS)}).encode())

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(urllib.request, "urlopen", lambda _req, timeout=30: _FakeResp())
    sec = GcloudNativeWorkerSecretStore(runner=lambda _args: subprocess.CompletedProcess([], 0, "tok-1\n", ""))
    for i in range(_MAX_PREFLIGHT_PROJECTS + 40):
        ok, err = sec.caller_bind_state(project=f"example-project-{i}")
        assert ok is True and err is None
    assert len(sec._preflight_ok) <= _MAX_PREFLIGHT_PROJECTS

    # 8. SshTpuNodeReader node cache is bounded at 256.
    ssh_reader = SshTpuNodeReader(
        SshDestination.parse("user@192.0.2.10"),
        runner=lambda _argv, **_kw: subprocess.CompletedProcess([], 1, "", "NOT_FOUND"),
    )
    for i in range(300):
        assert ssh_reader.get_node("example-project-1", "us-central1-a", f"tpu-{i}") is None
    assert len(ssh_reader._cache) <= 256

    # 9. GcpTpuQuotaDiscovery response cache (<=128) & account child cache (<=32) are bounded.
    disc = GcpTpuQuotaDiscovery(runner=lambda _args: subprocess.CompletedProcess([], 0, "[]", ""))
    disc._quota_catalog = None  # type: ignore[assignment]
    for i in range(160):
        disc._quota_limits(f"example-project-{i}", preemptible=True)
    assert len(disc._quota_response_cache) <= 128

    monkeypatch.setattr(GcpTpuQuotaDiscovery, "_quota_limits", lambda self, p, *, preemptible: ({}, {}))
    disc_acct = GcpTpuQuotaDiscovery(runner=lambda _args: subprocess.CompletedProcess([], 0, "[]", ""))
    for i in range(45):
        assert disc_acct.discover(project="example-project-1", account=f"acct-{i}@example.invalid") == ()
    assert len(disc_acct._account_discoveries) <= 32
