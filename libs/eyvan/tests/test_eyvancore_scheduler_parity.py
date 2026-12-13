# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Differential parity and fallback tests for the optional Rust ``eyvancore`` scheduler.

Compares :class:`eyvan.domain.scheduler.Scheduler` (pure-Python reference) against
:class:`eyvan.domain._fast_scheduler.FastScheduler` backed by ``eyvancore`` across:
- Adapter fallback and explicit backend selection (``use_native``)
- Exact ``tpu_chips`` allocation and validation parity
- Golden scenarios covering DRF, hard/soft constraints, budgets, quotas, elastic packing,
  multi-cell pod groups, atomic multi-cell gang preemption, TPU chip sharing, validation
  errors, and high-precision ``localcontext(prec=2048)`` federation arithmetic
- Hypothesis property-based randomized snapshots asserting exact ``SchedulingResult`` equality
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from dataclasses import replace
from datetime import timedelta
from decimal import ROUND_HALF_UP, Decimal, localcontext
from itertools import permutations
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from eyvan.domain import (
    Budget,
    CapacityCell,
    CapacityClass,
    CapacityLease,
    CheckpointMode,
    CheckpointPolicy,
    IdentityScope,
    InfeasibilityCode,
    PlacementMode,
    PriorityBand,
    Quota,
    ResourceGang,
    ResourceVector,
    Scheduler,
    WorkerResourceScope,
    WorkloadIdentity,
    WorkloadSpec,
)
from eyvan.domain import (
    tpu_chips as py_tpu_chips,
)
from eyvan.domain._fast_scheduler import (
    FastScheduler,
    eyvancore_version,
    is_eyvancore_available,
)
from eyvan.records import (
    CapacityClass as ApiCapacityClass,
)
from eyvan.records import (
    CellRecord,
    CellState,
    CommandExecution,
    LeaseRecord,
    LeaseState,
    ResourceHours,
    WorkloadDefinition,
    WorkloadRecord,
    WorkloadState,
    utcnow,
)
from eyvan.records import (
    PriorityBand as ApiPriorityBand,
)
from eyvan.records import (
    ResourceGang as ApiResourceGang,
)
from eyvan.records import (
    ResourceVector as ApiResourceVector,
)
from eyvan.server.service.scheduling import CoreSchedulingService


def _ensure_workspace_eyvancore_loaded() -> None:
    """Load a workspace-built ``eyvancore`` cdylib when the wheel is not installed."""

    if is_eyvancore_available():
        return
    eyvan_root = Path(__file__).resolve().parents[1]
    rust_dir = eyvan_root / "rust"
    pkg_dir = rust_dir / "crates" / "eyvancore" / "eyvancore"
    init_py = pkg_dir / "__init__.py"
    if not init_py.is_file():
        return
    target_dirs = (
        rust_dir / "target" / "release",
        rust_dir / "crates" / "eyvancore" / "target" / "release",
        rust_dir / "target" / "debug",
        rust_dir / "crates" / "eyvancore" / "target" / "debug",
    )
    cdylib: Path | None = None
    for target_dir in target_dirs:
        for filename in ("libeyvancore.dylib", "libeyvancore.so", "eyvancore.pyd", "eyvancore.dll"):
            candidate = target_dir / filename
            if candidate.is_file():
                cdylib = candidate
                break
        if cdylib is not None:
            break
    if cdylib is None:
        return
    ext_loader = importlib.machinery.ExtensionFileLoader("eyvancore._native", str(cdylib))
    ext_spec = importlib.util.spec_from_loader("eyvancore._native", ext_loader)
    pkg_spec = importlib.util.spec_from_file_location(
        "eyvancore",
        str(init_py),
        submodule_search_locations=[str(pkg_dir)],
    )
    if ext_spec is None or pkg_spec is None or pkg_spec.loader is None:
        return
    ext_mod = importlib.util.module_from_spec(ext_spec)
    pkg_mod = importlib.util.module_from_spec(pkg_spec)
    try:
        ext_loader.exec_module(ext_mod)
        sys.modules["eyvancore._native"] = ext_mod
        sys.modules["eyvancore"] = pkg_mod
        pkg_spec.loader.exec_module(pkg_mod)
    except Exception:
        sys.modules.pop("eyvancore._native", None)
        sys.modules.pop("eyvancore", None)


_ensure_workspace_eyvancore_loaded()
_NATIVE_AVAILABLE = is_eyvancore_available()
_requires_eyvancore = pytest.mark.skipif(
    not _NATIVE_AVAILABLE,
    reason="optional eyvancore native extension is not built/installed in this environment",
)


def _identity(tenant: str = "tenant", project: str = "project", principal: str = "user") -> WorkloadIdentity:
    return WorkloadIdentity(tenant, project, principal)


def _cell(
    cell_id: str,
    *,
    capacity: ResourceVector | None = None,
    capacity_class: CapacityClass = CapacityClass.ON_DEMAND,
    labels: tuple[tuple[str, str], ...] = (),
    topology: tuple[tuple[str, str], ...] = (),
    runtimes: frozenset[str] = frozenset({"eyvan-native"}),
    unit_prices: ResourceVector | None = None,
    route_priority: int = 0,
    startup_latency_seconds: int = 0,
    max_replica_resources: ResourceVector | None = None,
    max_gang_replicas: int | None = None,
    exclusive_workloads: bool = False,
    autoscale_request_workload_id: str | None = None,
    enabled: bool = True,
    worker_count: int = 1,
    chip_sharing: bool = False,
    chips_per_host: int | None = None,
) -> CapacityCell:
    return CapacityCell(
        cell_id=cell_id,
        capacity=capacity or ResourceVector(cpu=8),
        capacity_class=capacity_class,
        labels=labels,
        topology=topology,
        runtimes=runtimes,
        unit_prices=unit_prices if unit_prices is not None else ResourceVector(),
        route_priority=route_priority,
        startup_latency_seconds=startup_latency_seconds,
        max_replica_resources=max_replica_resources,
        max_gang_replicas=max_gang_replicas,
        exclusive_workloads=exclusive_workloads,
        autoscale_request_workload_id=autoscale_request_workload_id,
        enabled=enabled,
        worker_count=worker_count,
        chip_sharing=chip_sharing,
        chips_per_host=chips_per_host,
    )


def _workload(
    workload_id: str,
    *,
    identity: WorkloadIdentity | None = None,
    resources: ResourceVector | None = None,
    replicas: int = 1,
    topology: tuple[tuple[str, str], ...] = (),
    gangs: tuple[ResourceGang, ...] | None = None,
    priority: PriorityBand = PriorityBand.INTERACTIVE,
    attempt: int = 1,
    generation: int = 1,
    queue_position: int = 0,
    runtime: str | None = None,
    required_labels: tuple[tuple[str, str], ...] = (),
    preferred_labels: tuple[tuple[str, str], ...] = (),
    allowed_label_values: tuple[tuple[str, tuple[str, ...]], ...] = (),
    denied_label_values: tuple[tuple[str, tuple[str, ...]], ...] = (),
    allowed_label_combinations: tuple[tuple[tuple[str, str], ...], ...] = (),
    preferred_cells: tuple[str, ...] = (),
    allowed_capacity_classes: frozenset[CapacityClass] | None = None,
    capacity_class_preference: tuple[CapacityClass, ...] = (
        CapacityClass.RESERVED,
        CapacityClass.ON_DEMAND,
        CapacityClass.SPOT,
    ),
    checkpoint_policy: CheckpointPolicy | None = None,
    estimated_duration_seconds: int = 3600,
    revocable: bool = True,
    cell_group_count: int = 1,
    worker_count: int = 1,
    worker_resource_scope: WorkerResourceScope = WorkerResourceScope.ATOMIC_CELL,
    placement: PlacementMode = PlacementMode.ATOMIC,
    tpu_chip_count: int | None = None,
    tpu_chip_indexes: tuple[int, ...] | None = None,
) -> WorkloadSpec:
    resolved_gangs = (
        gangs
        if gangs is not None
        else (ResourceGang("workers", replicas, resources or ResourceVector(cpu=1), topology),)
    )
    return WorkloadSpec(
        workload_id=workload_id,
        identity=identity or _identity(),
        gangs=resolved_gangs,
        priority=priority,
        attempt=attempt,
        generation=generation,
        queue_position=queue_position,
        runtime=runtime,
        required_labels=required_labels,
        preferred_labels=preferred_labels,
        allowed_label_values=allowed_label_values,
        denied_label_values=denied_label_values,
        allowed_label_combinations=allowed_label_combinations,
        preferred_cells=preferred_cells,
        allowed_capacity_classes=(
            allowed_capacity_classes if allowed_capacity_classes is not None else frozenset(CapacityClass)
        ),
        capacity_class_preference=capacity_class_preference,
        checkpoint_policy=checkpoint_policy or CheckpointPolicy(),
        estimated_duration_seconds=estimated_duration_seconds,
        revocable=revocable,
        cell_group_count=cell_group_count,
        worker_count=worker_count,
        worker_resource_scope=worker_resource_scope,
        placement=placement,
        tpu_chip_count=tpu_chip_count,
        tpu_chip_indexes=tpu_chip_indexes,
    )


def _lease(
    lease_id: str,
    *,
    workload_id: str | None = None,
    attempt: int = 1,
    identity: WorkloadIdentity | None = None,
    cell_id: str = "cell-a",
    resources: ResourceVector | None = None,
    priority: PriorityBand = PriorityBand.BATCH,
    hourly_cost: Decimal = Decimal(0),
    reserved_cost: Decimal = Decimal(0),
    resource_hours: ResourceVector | None = None,
    checkpoint_policy: CheckpointPolicy | None = None,
    revocable: bool = True,
    tpu_chips: tuple[int, ...] = (),
) -> CapacityLease:
    return CapacityLease(
        lease_id=lease_id,
        workload_id=workload_id or f"wl-{lease_id}",
        attempt=attempt,
        identity=identity or _identity(),
        cell_id=cell_id,
        resources=resources or ResourceVector(cpu=4),
        priority=priority,
        hourly_cost=hourly_cost,
        reserved_cost=reserved_cost,
        resource_hours_reserved=resource_hours or ResourceVector(),
        checkpoint_policy=checkpoint_policy or CheckpointPolicy(),
        revocable=revocable,
        tpu_chips=tpu_chips,
    )


def _assert_exact_parity(
    workloads,
    cells,
    *,
    leases=(),
    quotas=(),
    budgets=(),
    currency: str = "USD",
):
    py_res = Scheduler(currency=currency).schedule(
        workloads,
        cells,
        leases=leases,
        quotas=quotas,
        budgets=budgets,
    )
    rs_res = FastScheduler(currency=currency, use_native=True).schedule(
        workloads,
        cells,
        leases=leases,
        quotas=quotas,
        budgets=budgets,
    )
    assert rs_res == py_res
    return rs_res


# --- Adapter & fallback behavior (always runs even without native build) -----


def test_fast_scheduler_transparent_python_fallback_when_native_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    import eyvan.domain._fast_scheduler as fast_mod

    monkeypatch.setattr(fast_mod, "_load_native", lambda: None)
    assert fast_mod.is_eyvancore_available() is False
    assert fast_mod.eyvancore_version() is None

    sched = FastScheduler()
    assert isinstance(sched, Scheduler)
    assert sched.using_native is False
    assert sched.backend == "python"

    workloads = (_workload("w1"),)
    cells = (_cell("c1"),)
    assert sched.schedule(workloads, cells) == Scheduler().schedule(workloads, cells)

    with pytest.raises(RuntimeError, match="use_native=True"):
        FastScheduler(use_native=True)


def test_fast_scheduler_explicit_python_and_currency_validation() -> None:
    sched = FastScheduler(currency=" eur ".strip(), use_native=False)
    assert sched.using_native is False
    assert sched.backend == "python"

    with pytest.raises(ValueError, match="currency"):
        FastScheduler(currency="", use_native=False)
    with pytest.raises(ValueError, match="currency"):
        FastScheduler(currency=" USD", use_native=False)


def test_core_scheduling_service_wires_fast_scheduler_cleanly() -> None:
    py_service = CoreSchedulingService(use_native=False)
    assert isinstance(py_service.scheduler, Scheduler)
    assert type(py_service.scheduler) is Scheduler

    auto_service = CoreSchedulingService()
    assert isinstance(auto_service.scheduler, FastScheduler)
    assert auto_service.scheduler.using_native is _NATIVE_AVAILABLE


def test_non_default_decimal_rounding_mode_falls_back_to_python_reference() -> None:
    workloads = (_workload("w-round", estimated_duration_seconds=1000, resources=ResourceVector(cpu=1)),)
    cells = (_cell("c1", capacity=ResourceVector(cpu=3), unit_prices=ResourceVector(cpu=Decimal("1.5"))),)
    with localcontext() as ctx:
        ctx.prec = 10
        ctx.rounding = ROUND_HALF_UP
        py_res = Scheduler().schedule(workloads, cells)
        fast_res = FastScheduler().schedule(workloads, cells)
    assert fast_res == py_res


# --- Native eyvancore parity tests -------------------------------------------


@_requires_eyvancore
def test_eyvancore_reports_version_and_tpu_chips_parity() -> None:
    import eyvancore

    assert eyvancore_version() == eyvancore.__version__
    assert FastScheduler(use_native=True).backend == "eyvancore"

    for cph in (0, 1, 2, 4, 8, 16):
        assert eyvancore.allowed_chip_counts(cph) == py_tpu_chips.allowed_chip_counts(cph)

    error_cases = [
        (1, None, 8, 4),
        (2, None, 8, 4),
        (3, None, 8, 4),
        (4, None, 8, 4),
        (2, (0, 2), 8, 4),
        (2, (1, 3), 8, 4),
        (2, (4, 6), 8, 4),
        (2, (0, 1), 8, 4),
        (2, (2, 3), 8, 4),
        (2, (1, 2), 8, 4),
        (2, (0, 3), 8, 4),
        (2, (3, 4), 8, 4),
        (1, (8,), 8, 4),
        (2, (1,), 8, 4),
        (1, None, 7, 4),
        (2, None, 8, 8),
        (1, None, 8, 8),
    ]
    for count, indexes, total, cph in error_cases:
        assert eyvancore.chip_request_error(count, indexes, total, cph) == py_tpu_chips.chip_request_error(
            count, indexes, total_chips=total, chips_per_host=cph
        )

    # Exhaustive 4-chip host free-set parity across all 16 subsets and requests.
    for mask in range(16):
        free = frozenset(i for i in range(4) if mask & (1 << i))
        for count, idxs in (
            (1, None),
            (2, None),
            (4, None),
            (2, (0, 1)),
            (2, (2, 1)),
            (2, (0, 2)),
            (1, (3,)),
        ):
            assert eyvancore.pick_chips(free, count, idxs, 4, 4) == py_tpu_chips.pick_chips(
                free, count, idxs, total_chips=4, chips_per_host=4
            )

    # Multi-host 8-chip slice parity.
    for free in (
        frozenset(range(8)),
        frozenset(range(1, 8)),
        frozenset({0, 2, 5, 6}),
        frozenset({1, 2, 4, 7}),
        frozenset({0, 2, 4, 6}),
    ):
        for count in (1, 2, 4):
            assert eyvancore.pick_chips(free, count, None, 8, 4) == py_tpu_chips.pick_chips(
                free, count, None, total_chips=8, chips_per_host=4
            )


@_requires_eyvancore
def test_golden_drf_priority_scoring_and_tiebreakers_parity() -> None:
    t_a = _identity("tenant-a", "proj-1", "alice")
    t_b = _identity("tenant-b", "proj-1", "bob")
    t_c = _identity("tenant-a", "proj-2", "carol")

    cells = (
        _cell(
            "cell-z",
            capacity=ResourceVector(cpu=16, tpu=8),
            capacity_class=CapacityClass.SPOT,
            labels=(("fabric", "ethernet"), ("region", "us-central1")),
            unit_prices=ResourceVector(cpu=Decimal("0.25"), tpu=Decimal("1.5")),
            route_priority=10,
            startup_latency_seconds=45,
        ),
        _cell(
            "cell-a",
            capacity=ResourceVector(cpu=16, tpu=8),
            capacity_class=CapacityClass.ON_DEMAND,
            labels=(("fabric", "rdma"), ("region", "us-central1")),
            unit_prices=ResourceVector(cpu=Decimal("0.5"), tpu=Decimal("2.0")),
            route_priority=5,
            startup_latency_seconds=15,
        ),
        _cell(
            "cell-unpriced",
            capacity=ResourceVector(cpu=16, tpu=8),
            capacity_class=CapacityClass.ON_DEMAND,
            labels=(("fabric", "rdma"), ("region", "us-central1")),
            route_priority=5,
            startup_latency_seconds=15,
        ),
        _cell(
            "cell-partial",
            capacity=ResourceVector(cpu=16, tpu=8),
            capacity_class=CapacityClass.ON_DEMAND,
            labels=(("fabric", "rdma"), ("region", "us-central1")),
            unit_prices=ResourceVector(cpu=Decimal("0.1")),
            route_priority=5,
            startup_latency_seconds=15,
        ),
        _cell(
            "cell-free",
            capacity=ResourceVector(cpu=16, tpu=8),
            capacity_class=CapacityClass.RESERVED,
            labels=(("fabric", "rdma"), ("region", "us-central1")),
            unit_prices=ResourceVector(cpu=0, tpu=0),
            route_priority=5,
            startup_latency_seconds=15,
        ),
        _cell("cell-disabled", capacity=ResourceVector(cpu=64, tpu=32), enabled=False),
    )

    leases = (
        _lease("l-a", identity=t_a, cell_id="cell-a", resources=ResourceVector(cpu=4, tpu=2)),
        _lease("l-b", identity=t_b, cell_id="cell-z", resources=ResourceVector(cpu=4, tpu=2)),
    )
    quotas = (
        Quota(IdentityScope("tenant-a"), ResourceVector(cpu=32, tpu=16), weight=Decimal("1")),
        Quota(IdentityScope("tenant-b"), ResourceVector(cpu=32, tpu=16), weight=Decimal("2")),
        # Zero denominator exercises Decimal("Infinity") dominant share path
        Quota(IdentityScope("tenant-a", "proj-2"), ResourceVector(gpu=0), weight=Decimal("1")),
    )
    workloads = (
        _workload(
            "w-batch",
            identity=t_a,
            resources=ResourceVector(cpu=2, tpu=1),
            priority=PriorityBand.BATCH,
            estimated_duration_seconds=1000,
        ),
        _workload(
            "w-prod",
            identity=t_b,
            resources=ResourceVector(cpu=3, tpu=2),
            priority=PriorityBand.PRODUCTION,
            preferred_labels=(("fabric", "rdma"),),
            estimated_duration_seconds=7000,
        ),
        _workload(
            "w-int-a",
            identity=t_a,
            resources=ResourceVector(cpu=2, tpu=1),
            priority=PriorityBand.INTERACTIVE,
            preferred_cells=("cell-z", "cell-a"),
            estimated_duration_seconds=1800,
        ),
        _workload(
            "w-int-c",
            identity=t_c,
            resources=ResourceVector(cpu=2, tpu=1),
            priority=PriorityBand.INTERACTIVE,
            estimated_duration_seconds=900,
        ),
    )
    budgets = (
        Budget(IdentityScope("tenant-a"), limit=Decimal("100"), spent=Decimal("10"), hard_limit=True),
        Budget(IdentityScope("tenant-b"), limit=Decimal("1"), spent=Decimal("5"), hard_limit=False),
    )

    for w_order in (workloads, tuple(reversed(workloads))):
        for c_order in (cells, tuple(reversed(cells))):
            _assert_exact_parity(w_order, c_order, leases=leases, quotas=quotas, budgets=budgets)


@_requires_eyvancore
def test_golden_hard_constraints_and_infeasibility_diagnostics_parity() -> None:
    cells = (
        _cell("c-disabled", enabled=False),
        _cell("c-no-share", chip_sharing=False),
        _cell("c-wrong-workers", worker_count=2, capacity=ResourceVector(cpu=16)),
        _cell("c-autoscale-other", autoscale_request_workload_id="other-wl"),
        _cell("c-wrong-runtime", runtimes=frozenset({"ray-jobs"})),
        _cell("c-wrong-class", capacity_class=CapacityClass.SPOT),
        _cell("c-wrong-label", labels=(("region", "eu"), ("pool", "p1"), ("tpl", "t1"))),
        _cell("c-wrong-combo", labels=(("region", "us"), ("pool", "p1"), ("tpl", "t2"))),
        _cell("c-denied", labels=(("region", "us"), ("pool", "p1"), ("tpl", "t1"), ("accel", "bad"))),
        _cell("c-max-rep", labels=(("region", "us"), ("pool", "p1"), ("tpl", "t1")), max_gang_replicas=1),
        _cell("c-topo", labels=(("region", "us"), ("pool", "p1"), ("tpl", "t1")), topology=(("mesh", "2x2"),)),
        _cell(
            "c-rep-large",
            labels=(("region", "us"), ("pool", "p1"), ("tpl", "t1")),
            topology=(("mesh", "4x4"),),
            max_replica_resources=ResourceVector(cpu=1),
        ),
        _cell(
            "c-small-cap",
            capacity=ResourceVector(cpu=3),
            labels=(("region", "us"), ("pool", "p1"), ("tpl", "t1")),
            topology=(("mesh", "4x4"),),
        ),
    )
    workload = _workload(
        "strict",
        gangs=(
            ResourceGang(
                "g0",
                replicas=2,
                resources_per_replica=ResourceVector(cpu=2),
                required_topology=(("mesh", "4x4"),),
            ),
        ),
        runtime="eyvan-native",
        allowed_capacity_classes=frozenset({CapacityClass.ON_DEMAND}),
        required_labels=(("region", "us"),),
        allowed_label_combinations=((("pool", "p1"), ("tpl", "t1")), (("pool", "p2"), ("tpl", "t2"))),
        allowed_label_values=(("pool", ("p1", "p2")),),
        denied_label_values=(("accel", ("bad",)),),
    )
    res = _assert_exact_parity((workload,), cells)
    assert not res.placements
    assert res.infeasibilities[0].code is InfeasibilityCode.HARD_CONSTRAINT
    assert len(res.infeasibilities[0].cells) == len(cells)

    # Empty cell set
    _assert_exact_parity((workload,), ())
    # Unpriced under hard budget with no priced alternative
    _assert_exact_parity(
        (_workload("w-unpriced", resources=ResourceVector(tpu=2)),),
        (_cell("unpriced", capacity=ResourceVector(tpu=8)),),
        budgets=(Budget(IdentityScope("tenant"), limit=Decimal("15")),),
    )


@_requires_eyvancore
def test_golden_elastic_and_cell_group_packing_with_budgets_parity() -> None:
    # Elastic: 3+2+2 for 4 workers -> 2+2
    elastic_wl = _workload(
        "elastic-4",
        resources=ResourceVector(tpu=8),
        worker_count=4,
        worker_resource_scope=WorkerResourceScope.PER_WORKER,
        placement=PlacementMode.ELASTIC,
        estimated_duration_seconds=1800,
    )
    cells_322 = tuple(
        _cell(f"cell-{i}", capacity=ResourceVector(tpu=8 * w), worker_count=w, unit_prices=ResourceVector(tpu=1))
        for i, w in enumerate((3, 2, 2))
    )
    for perm in permutations(cells_322):
        _assert_exact_parity((elastic_wl,), perm)

    # Elastic budget fallback
    cells_budget = (
        _cell("expensive", capacity=ResourceVector(tpu=32), worker_count=4, unit_prices=ResourceVector(tpu=10)),
        _cell("cheap-a", capacity=ResourceVector(tpu=16), worker_count=2, unit_prices=ResourceVector(tpu=1)),
        _cell("cheap-b", capacity=ResourceVector(tpu=16), worker_count=2, unit_prices=ResourceVector(tpu=1)),
    )
    _assert_exact_parity(
        (replace(elastic_wl, estimated_duration_seconds=3600),),
        cells_budget,
        budgets=(Budget(IdentityScope("tenant"), limit=Decimal("40")),),
    )
    # Elastic legacy ATOMIC_CELL rejection and partial pack rejection
    _assert_exact_parity(
        (replace(elastic_wl, worker_resource_scope=WorkerResourceScope.ATOMIC_CELL),),
        cells_budget,
    )
    _assert_exact_parity(
        (replace(elastic_wl, worker_count=9),),
        cells_budget,
    )

    # Atomic cell group with budget-constrained lexicographic completion
    group_wl = _workload(
        "pod-group",
        resources=ResourceVector(tpu=1),
        cell_group_count=2,
        preferred_cells=("expensive", "preferred", "second"),
        estimated_duration_seconds=3600,
    )
    group_cells = (
        _cell("expensive", capacity=ResourceVector(tpu=1), unit_prices=ResourceVector(tpu=100)),
        _cell("cheap-a", capacity=ResourceVector(tpu=1), unit_prices=ResourceVector(tpu=1)),
        _cell("cheap-b", capacity=ResourceVector(tpu=1), unit_prices=ResourceVector(tpu=1)),
        _cell("preferred", capacity=ResourceVector(tpu=1), unit_prices=ResourceVector(tpu=2)),
        _cell("second", capacity=ResourceVector(tpu=1), unit_prices=ResourceVector(tpu=4)),
    )
    for limit in (Decimal("1"), Decimal("2"), Decimal("3"), Decimal("101")):
        _assert_exact_parity(
            (group_wl,),
            group_cells,
            budgets=(Budget(IdentityScope("tenant"), limit=limit),),
        )


@_requires_eyvancore
def test_golden_preemption_and_atomic_multicell_gangs_parity() -> None:
    # Multi-cell gang preemption + exclusive cell + unrelated neighbour + different attempt
    gang_a = _lease(
        "g-a",
        workload_id="gang-wl",
        attempt=1,
        cell_id="cell-a",
        resources=ResourceVector(cpu=4),
        priority=PriorityBand.BATCH,
        checkpoint_policy=CheckpointPolicy(CheckpointMode.ON_PREEMPTION, grace_period_seconds=60),
        revocable=True,
    )
    gang_b = _lease(
        "g-b",
        workload_id="gang-wl",
        attempt=1,
        cell_id="cell-b",
        resources=ResourceVector(cpu=4),
        priority=PriorityBand.BATCH,
        checkpoint_policy=CheckpointPolicy(allow_forced_termination=True, grace_period_seconds=15),
        revocable=True,
    )
    gang_other_attempt = _lease(
        "g-a2",
        workload_id="gang-wl",
        attempt=2,
        cell_id="cell-c",
        resources=ResourceVector(cpu=4),
        priority=PriorityBand.PRODUCTION,
        revocable=False,
    )
    neighbour = _lease(
        "neighbour",
        workload_id="other-wl",
        attempt=1,
        cell_id="cell-a",
        resources=ResourceVector(cpu=4),
        priority=PriorityBand.BATCH,
        checkpoint_policy=CheckpointPolicy(allow_forced_termination=True, grace_period_seconds=10),
        revocable=True,
        reserved_cost=Decimal("5"),
    )
    cells = (
        _cell("cell-a", capacity=ResourceVector(cpu=8), exclusive_workloads=True, unit_prices=ResourceVector(cpu=2)),
        _cell("cell-b", capacity=ResourceVector(cpu=4), exclusive_workloads=True, unit_prices=ResourceVector(cpu=2)),
        _cell("cell-c", capacity=ResourceVector(cpu=4), exclusive_workloads=True, unit_prices=ResourceVector(cpu=2)),
    )
    urgent = _workload("urgent", resources=ResourceVector(cpu=8), priority=PriorityBand.PRODUCTION)
    follower = _workload("follower", resources=ResourceVector(cpu=4), priority=PriorityBand.INTERACTIVE)

    _assert_exact_parity(
        (urgent, follower),
        cells,
        leases=(gang_a, gang_b, gang_other_attempt, neighbour),
        quotas=(Quota(IdentityScope("tenant"), ResourceVector(cpu=16)),),
    )

    # Unrevocable sibling protects the whole gang -> PREEMPTION_UNSAFE / INSUFFICIENT_CAPACITY
    _assert_exact_parity(
        (urgent,),
        cells[:2],
        leases=(gang_a, replace(gang_b, revocable=False), neighbour),
    )

    # Unsafe non-checkpointable victim
    unsafe_lease = _lease(
        "unsafe-l",
        cell_id="cell-a",
        resources=ResourceVector(cpu=8),
        priority=PriorityBand.BATCH,
        checkpoint_policy=CheckpointPolicy(),
        revocable=True,
    )
    res_unsafe = _assert_exact_parity((urgent,), (cells[0],), leases=(unsafe_lease,))
    assert res_unsafe.infeasibilities[0].code is InfeasibilityCode.PREEMPTION_UNSAFE


@_requires_eyvancore
def test_golden_tpu_chip_sharing_parity() -> None:
    sharing_cell = _cell(
        "tpu-cell",
        capacity=ResourceVector(cpu=32, tpu=8),
        exclusive_workloads=True,
        chip_sharing=True,
        chips_per_host=4,
        unit_prices=ResourceVector(tpu=Decimal("4.5")),
    )
    workloads = (
        _workload("chip-1", resources=ResourceVector(cpu=4, tpu=1), tpu_chip_count=1, queue_position=0),
        _workload(
            "chip-pair-pin",
            resources=ResourceVector(cpu=8, tpu=2),
            tpu_chip_count=2,
            tpu_chip_indexes=(1, 2),
            queue_position=1,
        ),
        _workload(
            "chip-clash",
            resources=ResourceVector(cpu=4, tpu=1),
            tpu_chip_count=1,
            tpu_chip_indexes=(2,),
            queue_position=2,
        ),
        _workload("chip-host", resources=ResourceVector(cpu=16, tpu=4), tpu_chip_count=4, queue_position=3),
        _workload("whole", resources=ResourceVector(cpu=32, tpu=8), queue_position=4),
    )
    _assert_exact_parity(workloads, (sharing_cell,))


@_requires_eyvancore
def test_validation_error_parity() -> None:
    c = _cell("cell-a", capacity=ResourceVector(cpu=4))
    w = _workload("wl-1", resources=ResourceVector(cpu=2))
    lease = _lease("l-1", workload_id="wl-1", attempt=1, cell_id="cell-a", resources=ResourceVector(cpu=2))

    error_cases = [
        ((w,), (c, c), (), (), (), "USD"),
        (
            (),
            (c,),
            (),
            (Quota(IdentityScope("t"), ResourceVector(cpu=1)), Quota(IdentityScope("t"), ResourceVector(cpu=2))),
            (),
            "USD",
        ),
        (
            (),
            (c,),
            (),
            (),
            (Budget(IdentityScope("t"), limit=1), Budget(IdentityScope("t"), limit=2)),
            "USD",
        ),
        ((w, w), (c,), (), (), (), "USD"),
        ((), (c,), (lease, lease), (), (), "USD"),
        ((w,), (c,), (lease,), (), (), "USD"),
        ((), (c,), (_lease("l-x", cell_id="missing"),), (), (), "USD"),
        ((), (c,), (_lease("l-big", cell_id="cell-a", resources=ResourceVector(cpu=8)),), (), (), "USD"),
        ((), (c,), (), (), (Budget(IdentityScope("t"), limit=10, currency="EUR"),), "USD"),
    ]
    for workloads, cells, leases, quotas, budgets, currency in error_cases:
        with pytest.raises(ValueError) as py_exc:
            Scheduler(currency=currency).schedule(workloads, cells, leases=leases, quotas=quotas, budgets=budgets)
        with pytest.raises(ValueError) as rs_exc:
            FastScheduler(currency=currency, use_native=True).schedule(
                workloads, cells, leases=leases, quotas=quotas, budgets=budgets
            )
        assert str(rs_exc.value) == str(py_exc.value)


@_requires_eyvancore
def test_high_precision_federation_context_and_core_service_parity() -> None:
    with localcontext() as ctx:
        ctx.prec = 2048
        w = _workload("tiny", resources=ResourceVector(cpu=Decimal("1E-300")), estimated_duration_seconds=3600)
        c = _cell("c1", capacity=ResourceVector(cpu=Decimal("1E+300")), unit_prices=ResourceVector(cpu=Decimal("1")))
        budget_tight = Budget(
            IdentityScope("tenant"),
            limit=Decimal("1E+300"),
            spent=Decimal("1E+300"),
            hard_limit=True,
        )
        res = _assert_exact_parity((w,), (c,), budgets=(budget_tight,))
        assert not res.placements
        assert res.infeasibilities[0].code is InfeasibilityCode.BUDGET_EXCEEDED

    # CoreSchedulingService parity (Python vs eyvancore) on spot preemption
    victim_spec = WorkloadDefinition(
        name="victim",
        execution=CommandExecution(command="true"),
        gang=ApiResourceGang(replicas=1, per_replica=ApiResourceVector(cpu=8, memory_gib=8)),
        capacity_class=ApiCapacityClass.SPOT,
        priority_band=ApiPriorityBand.BATCH,
    )
    claimant_spec = WorkloadDefinition(
        name="claimant",
        execution=CommandExecution(command="true"),
        gang=ApiResourceGang(replicas=1, per_replica=ApiResourceVector(cpu=8, memory_gib=8)),
        capacity_class=ApiCapacityClass.SPOT,
        priority_band=ApiPriorityBand.PRODUCTION,
    )
    victim = WorkloadRecord(
        id="wl-victim", org_id="acme", project_id="proj", spec=victim_spec, state=WorkloadState.RUNNING, created_by="u"
    )
    claimant = WorkloadRecord(
        id="wl-claimant",
        org_id="acme",
        project_id="proj",
        spec=claimant_spec,
        state=WorkloadState.PENDING,
        created_by="u",
    )
    cell = CellRecord(
        id="cell-a",
        provider="local",
        region="local",
        state=CellState.READY,
        capacity=ApiResourceVector(cpu=8, memory_gib=8),
        allocatable=ApiResourceVector(cpu=8, memory_gib=8),
        capacity_class=ApiCapacityClass.SPOT,
    )
    lease = LeaseRecord(
        id="lease-v",
        workload_id=victim.id,
        cell_id=cell.id,
        cell_generation=1,
        org_id=victim.org_id,
        project_id=victim.project_id,
        state=LeaseState.ACTIVE,
        resources=victim_spec.gang,
        hourly_cost=1.0,
        reserved_cost=1.0,
        resource_hours_reserved=ResourceHours(cpu=8.0, memory_gib=8.0, gpu=0.0, tpu=0.0),
        generation=1,
        fencing_token="fence",
        expires_at=utcnow() + timedelta(minutes=5),
    )
    now = utcnow()
    py_out = CoreSchedulingService(use_native=False).schedule([victim, claimant], [cell], leases=[lease], now=now)
    rs_out = CoreSchedulingService(use_native=True).schedule([victim, claimant], [cell], leases=[lease], now=now)
    assert rs_out == py_out


@_requires_eyvancore
def test_stateless_churn_parity_retains_no_cross_call_state() -> None:
    fast = FastScheduler(use_native=True)
    ref = Scheduler()
    for step in range(50):
        cells = tuple(
            _cell(
                f"ephemeral-{step}-{i}",
                capacity=ResourceVector(cpu=4 + (i % 3)),
                unit_prices=ResourceVector(cpu=Decimal("0.5") + Decimal(i % 4)),
                exclusive_workloads=(i % 2 == 0),
            )
            for i in range(12)
        )
        workloads = tuple(
            _workload(
                f"req-{step}-{j}",
                identity=_identity(f"t-{j % 3}", f"p-{j % 2}", f"u-{j}"),
                resources=ResourceVector(cpu=1 + (j % 4)),
                priority=PriorityBand(j % 3),
                estimated_duration_seconds=600 * (1 + (j % 5)),
            )
            for j in range(6)
        )
        assert fast.schedule(workloads, cells) == ref.schedule(workloads, cells)


# --- Hypothesis property-based differential parity ---------------------------


@settings(max_examples=100, deadline=None, suppress_health_check=list(HealthCheck))
@given(
    supply=st.lists(st.tuples(st.integers(1, 5), st.integers(0, 10)), min_size=1, max_size=7),
    requests=st.lists(st.integers(1, 10), min_size=1, max_size=4),
    limit=st.one_of(st.none(), st.integers(0, 400)),
    duration=st.sampled_from((900, 1000, 1800, 3600, 7000)),
)
@_requires_eyvancore
def test_hypothesis_elastic_packing_parity(supply, requests, limit, duration) -> None:
    cells = tuple(
        _cell(
            f"cell-{index}",
            capacity=ResourceVector(tpu=8 * width),
            worker_count=width,
            unit_prices=ResourceVector(tpu=price) if price > 0 else ResourceVector(),
            exclusive_workloads=(index % 2 == 0),
        )
        for index, (width, price) in enumerate(supply)
    )
    workloads = tuple(
        _workload(
            f"elastic-{index}",
            identity=_identity(f"tenant-{index % 2}"),
            resources=ResourceVector(tpu=8),
            worker_count=workers,
            worker_resource_scope=WorkerResourceScope.PER_WORKER,
            placement=PlacementMode.ELASTIC,
            estimated_duration_seconds=duration,
        )
        for index, workers in enumerate(requests)
    )
    budgets = () if limit is None else (Budget(IdentityScope("tenant-0"), limit=Decimal(limit)),)
    _assert_exact_parity(workloads, cells, budgets=budgets)


@settings(max_examples=120, deadline=None, suppress_health_check=list(HealthCheck))
@given(
    cell_specs=st.lists(
        st.tuples(
            st.integers(2, 16),
            st.sampled_from((CapacityClass.RESERVED, CapacityClass.ON_DEMAND, CapacityClass.SPOT)),
            st.integers(0, 5),
            st.booleans(),
            st.sampled_from(("us", "eu")),
        ),
        min_size=1,
        max_size=6,
    ),
    workload_specs=st.lists(
        st.tuples(
            st.integers(1, 12),
            st.sampled_from((PriorityBand.BATCH, PriorityBand.INTERACTIVE, PriorityBand.PRODUCTION)),
            st.sampled_from(("t0", "t1")),
            st.sampled_from(("p0", "p1")),
            st.integers(0, 5),
            st.sampled_from((600, 1000, 3600, 7000)),
            st.booleans(),
        ),
        min_size=1,
        max_size=6,
    ),
    active_lease_count=st.integers(0, 3),
    quota_limit=st.one_of(st.none(), st.integers(4, 24)),
    budget_limit=st.one_of(st.none(), st.integers(0, 120)),
)
@_requires_eyvancore
def test_hypothesis_mixed_ordinary_preemption_drf_parity(
    cell_specs,
    workload_specs,
    active_lease_count,
    quota_limit,
    budget_limit,
) -> None:
    cells = tuple(
        _cell(
            f"c-{i}",
            capacity=ResourceVector(cpu=cap),
            capacity_class=cc,
            unit_prices=ResourceVector(cpu=Decimal(price)) if price > 0 else ResourceVector(),
            exclusive_workloads=excl,
            labels=(("region", region),),
            route_priority=i % 3,
            startup_latency_seconds=(i * 7) % 30,
        )
        for i, (cap, cc, price, excl, region) in enumerate(cell_specs)
    )
    leases = []
    for li in range(min(active_lease_count, len(cells))):
        cell = cells[li]
        cap_cpu = int(cell.capacity["cpu"])
        used_cpu = max(1, cap_cpu // 2)
        leases.append(
            _lease(
                f"active-{li}",
                workload_id=f"running-{li}",
                identity=_identity(f"t{li % 2}", f"p{li % 2}", "runner"),
                cell_id=cell.cell_id,
                resources=ResourceVector(cpu=used_cpu),
                priority=PriorityBand.BATCH if li % 2 == 0 else PriorityBand.INTERACTIVE,
                reserved_cost=Decimal(used_cpu),
                checkpoint_policy=CheckpointPolicy(
                    mode=CheckpointMode.ON_PREEMPTION if li % 2 == 0 else CheckpointMode.NONE,
                    grace_period_seconds=30 * li,
                    allow_forced_termination=(li == 1),
                ),
                revocable=(li < 2),
            )
        )
    workloads = tuple(
        _workload(
            f"w-{i}",
            identity=_identity(tenant, proj, f"u-{i % 2}"),
            resources=ResourceVector(cpu=req),
            priority=prio,
            queue_position=qpos,
            estimated_duration_seconds=dur,
            preferred_labels=(("region", "us"),) if pref_us else (),
            revocable=True,
        )
        for i, (req, prio, tenant, proj, qpos, dur, pref_us) in enumerate(workload_specs)
    )
    quotas = (
        ()
        if quota_limit is None
        else (Quota(IdentityScope("t0"), ResourceVector(cpu=quota_limit), weight=Decimal("1.5")),)
    )
    budgets = () if budget_limit is None else (Budget(IdentityScope("t0"), limit=Decimal(budget_limit)),)
    _assert_exact_parity(workloads, cells, leases=tuple(leases), quotas=quotas, budgets=budgets)


@settings(max_examples=80, deadline=None, suppress_health_check=list(HealthCheck))
@given(
    prices=st.lists(st.integers(0, 12), min_size=2, max_size=7),
    group_count=st.integers(2, 4),
    limit=st.integers(0, 40),
)
@_requires_eyvancore
def test_hypothesis_atomic_cell_group_budget_parity(prices, group_count, limit) -> None:
    cells = tuple(
        _cell(
            f"gcell-{i}",
            capacity=ResourceVector(tpu=2),
            unit_prices=ResourceVector(tpu=Decimal(p)),
            route_priority=i % 3,
        )
        for i, p in enumerate(prices)
    )
    wl = _workload(
        "group-wl",
        resources=ResourceVector(tpu=2),
        cell_group_count=group_count,
        preferred_cells=tuple(c.cell_id for c in cells[:3]),
        estimated_duration_seconds=3600,
    )
    _assert_exact_parity(
        (wl,),
        tuple(reversed(cells)),
        budgets=(Budget(IdentityScope("tenant"), limit=Decimal(limit)),),
    )


@settings(max_examples=80, deadline=None, suppress_health_check=list(HealthCheck))
@given(
    gang_revocable=st.tuples(st.booleans(), st.booleans()),
    gang_checkpointable=st.tuples(st.booleans(), st.booleans()),
    gang_forced=st.tuples(st.booleans(), st.booleans()),
    cpu_price=st.sampled_from((Decimal("0"), Decimal("0.1"), Decimal("0.3"), Decimal("1.25"), Decimal("3.33"))),
    duration=st.sampled_from((1, 1000, 1800, 3600, 7000)),
    tpu_hour_limit=st.one_of(st.none(), st.sampled_from((Decimal("0.5"), Decimal("2"), Decimal("8")))),
)
@_requires_eyvancore
def test_hypothesis_multicell_gang_fractional_decimal_and_accel_hours_parity(
    gang_revocable,
    gang_checkpointable,
    gang_forced,
    cpu_price,
    duration,
    tpu_hour_limit,
) -> None:
    cells = (
        _cell(
            "cell-a",
            capacity=ResourceVector(cpu=Decimal("4.5"), tpu=4),
            unit_prices=ResourceVector(cpu=cpu_price, tpu=Decimal("2.5")),
            exclusive_workloads=True,
        ),
        _cell(
            "cell-b",
            capacity=ResourceVector(cpu=Decimal("4.5"), tpu=4),
            unit_prices=ResourceVector(cpu=cpu_price, tpu=Decimal("2.5")),
            exclusive_workloads=True,
        ),
    )
    leases = (
        _lease(
            "gang-a",
            workload_id="gang-job",
            attempt=1,
            cell_id="cell-a",
            resources=ResourceVector(cpu=Decimal("2.5"), tpu=2),
            priority=PriorityBand.BATCH,
            reserved_cost=Decimal("1.5"),
            resource_hours=ResourceVector(tpu=Decimal("0.5")),
            checkpoint_policy=CheckpointPolicy(
                mode=CheckpointMode.ON_PREEMPTION if gang_checkpointable[0] else CheckpointMode.NONE,
                grace_period_seconds=45,
                allow_forced_termination=gang_forced[0],
            ),
            revocable=gang_revocable[0],
        ),
        _lease(
            "gang-b",
            workload_id="gang-job",
            attempt=1,
            cell_id="cell-b",
            resources=ResourceVector(cpu=Decimal("2.5"), tpu=2),
            priority=PriorityBand.BATCH,
            reserved_cost=Decimal("1.5"),
            resource_hours=ResourceVector(tpu=Decimal("0.5")),
            checkpoint_policy=CheckpointPolicy(
                mode=CheckpointMode.ON_PREEMPTION if gang_checkpointable[1] else CheckpointMode.NONE,
                grace_period_seconds=30,
                allow_forced_termination=gang_forced[1],
            ),
            revocable=gang_revocable[1],
        ),
    )
    workloads = (
        _workload(
            "urgent-multi-gang",
            gangs=(
                ResourceGang("g0", replicas=1, resources_per_replica=ResourceVector(cpu=Decimal("1.5"), tpu=1)),
                ResourceGang("g1", replicas=2, resources_per_replica=ResourceVector(cpu=Decimal("1.25"), tpu=1)),
            ),
            priority=PriorityBand.PRODUCTION,
            estimated_duration_seconds=duration,
        ),
    )
    budgets = (
        ()
        if tpu_hour_limit is None
        else (
            Budget(
                IdentityScope("tenant"),
                limit=Decimal("500"),
                accelerator_hour_limits=ResourceVector(tpu=tpu_hour_limit),
                accelerator_hours_spent=ResourceVector(tpu=Decimal("0.25")),
            ),
        )
    )
    _assert_exact_parity(workloads, cells, leases=leases, budgets=budgets)


def test_benchmark_reconcile_split_smoke(tmp_path) -> None:
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    receipt = tmp_path / "reconcile-split.json"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/benchmark_reconcile_split.py",
            "--cells",
            "24",
            "--iterations",
            "2",
            "--output",
            str(receipt),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(receipt.read_text())
    assert data["schema"] == "eyvan.reconcile-split-benchmark.v1"
    scale = data["scales"]["24"]
    split = scale["sqlite_wal_reconcile_split"]
    assert len(split["db_snapshot"]["samples_ms"]) == 2
    assert len(split["schedule_python"]["samples_ms"]) == 2
    assert len(split["db_commit"]["samples_ms"]) == 2
    if data["eyvancore_available"]:
        assert scale["pure_domain"]["parity_verified"] is True
        assert len(split["schedule_eyvancore"]["samples_ms"]) == 2
