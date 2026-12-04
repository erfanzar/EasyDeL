# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Regression tests for monotonic pool cell pruning and spent autoscale index recovery."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path

import pytest

from eyvan.capacity.planning import next_pool_cell_index, pool_cell_id
from eyvan.config import EyvanSettings
from eyvan.records import (
    CapacityPoolRecord,
    CellRecord,
    CellState,
    CommandExecution,
    IdempotencyRecord,
    PlacementMode,
    Principal,
    ResourceGang,
    ResourceVector,
    Role,
    RoleGrant,
    WorkerResourceScope,
    WorkloadDefinition,
    utcnow,
)
from eyvan.server.controller import EyvanController
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.persistence.sqlalchemy import SqlAlchemyRepository, create_schema
from eyvan.server.service import ControlPlaneService, CoreSchedulingService


def _pool(pool_id: str, *, fleet_name: str, min_cells: int = 1, generation: int = 7) -> CapacityPoolRecord:
    return CapacityPoolRecord(
        id=pool_id,
        fleet_name=fleet_name,
        node_type="cpu",
        provider="local",
        capacity_backend="local",
        executor="native-local",
        region="local",
        accelerator_type="cpu",
        capacity=ResourceVector(cpu=2, memory_gib=4),
        allocatable=ResourceVector(cpu=2, memory_gib=4),
        agent_endpoint="http://127.0.0.1:8090",
        min_cells=min_cells,
        max_cells=10,
        generation=generation,
    )


def _deleted_pool_cell(pool: CapacityPoolRecord, index: int, *, age_days: int) -> CellRecord:
    stamp = utcnow() - timedelta(days=age_days)
    cell_id = pool_cell_id(pool, index)
    return pool.make_cell(cell_id, worker_count=1).model_copy(
        update={
            "state": CellState.DELETED,
            "created_at": stamp,
            "updated_at": stamp,
        }
    )


def test_prune_deleted_cells_preserves_highest_index_high_water_mark() -> None:
    """Pruning reclaims old churned pool cells without letting next_pool_cell_index rewind."""

    async def _run() -> None:
        repository = InMemoryRepository()
        await repository.open()
        pool = _pool("research-cpu", fleet_name="research", min_cells=0)
        async with repository.transaction() as tx:
            await tx.put_capacity_pool(pool)
            for idx in (71, 72, 73):
                await tx.put_cell(_deleted_pool_cell(pool, idx, age_days=30))

        async with repository.transaction() as tx:
            removed = await tx.prune_deleted_cells(before=utcnow() - timedelta(days=7))
        assert removed == 2

        async with repository.transaction() as tx:
            surviving = await tx.list_cells()
        assert [cell.id for cell in surviving] == [pool_cell_id(pool, 73)]
        assert next_pool_cell_index(pool, surviving) == 74

        # Once 0074 exists, 0073 is no longer the high-water mark and can be pruned.
        async with repository.transaction() as tx:
            await tx.put_cell(pool.make_cell(pool_cell_id(pool, 74), worker_count=1))
            removed_again = await tx.prune_deleted_cells(before=utcnow() - timedelta(days=7))
        assert removed_again == 1

    asyncio.run(_run())


def test_reconcile_capacity_pools_skips_spent_autoscale_idempotency_keys() -> None:
    """A pool whose tail deleted cells were already pruned advances past spent keys instead of wedging."""

    async def _run() -> None:
        repository = InMemoryRepository()
        await repository.open()
        service = ControlPlaneService(repository, scheduler=CoreSchedulingService())
        controller = EyvanController(repository, service, settings=EyvanSettings())
        pool = _pool("research-cpu", fleet_name="research", min_cells=1, generation=7)

        async with repository.transaction() as tx:
            await tx.put_capacity_pool(pool)
            # Only 0071 survives; 0072 and 0073 were pruned earlier while their
            # autoscale idempotency keys are still within the 30-day retention window.
            await tx.put_cell(_deleted_pool_cell(pool, 71, age_days=60))
            # 0072 collides on fingerprint ("Idempotency-Key was already used with a different request").
            cell_72 = pool_cell_id(pool, 72)
            await tx.put_idempotency(
                IdempotencyRecord(
                    scope="fleet",
                    operation="cell.upsert",
                    key=f"autoscale:create:{cell_72}:g7",
                    fingerprint="a" * 64,
                    resource_type="cell",
                    resource_id=cell_72,
                    created_at=utcnow() - timedelta(days=20),
                )
            )
            # 0073 matches fingerprint exactly, triggering "idempotency record points to a missing cell".
            cell_73 = pool_cell_id(pool, 73)
            from datetime import datetime

            from eyvan.server.service._control_plane.shared import _fingerprint

            candidate_73 = pool.make_cell(cell_73, worker_count=1)
            fp_73 = _fingerprint(
                candidate_73.model_copy(update={"created_at": datetime.min, "updated_at": datetime.min})
            )
            await tx.put_idempotency(
                IdempotencyRecord(
                    scope="fleet",
                    operation="cell.upsert",
                    key=f"autoscale:create:{cell_73}:g7",
                    fingerprint=fp_73,
                    resource_type="cell",
                    resource_id=cell_73,
                    created_at=utcnow() - timedelta(days=20),
                )
            )

        summary = await controller.reconcile_capacity_pools_once()
        assert summary["launched"] == 1

        async with repository.transaction() as tx:
            live = [cell for cell in await tx.list_cells() if cell.state is not CellState.DELETED]
        assert [cell.id for cell in live] == [pool_cell_id(pool, 74)]

    asyncio.run(_run())


def test_one_broken_pool_does_not_block_later_pools_from_launching() -> None:
    """An exception while launching for pool A must not starve pool B."""

    async def _run() -> None:
        repository = InMemoryRepository()
        await repository.open()
        service = ControlPlaneService(repository, scheduler=CoreSchedulingService())
        controller = EyvanController(repository, service, settings=EyvanSettings())
        pool_a = _pool("alpha-pool", fleet_name="alpha", min_cells=1, generation=1)
        pool_b = _pool("zeta-pool", fleet_name="zeta", min_cells=1, generation=1)

        async with repository.transaction() as tx:
            await tx.put_capacity_pool(pool_a)
            await tx.put_capacity_pool(pool_b)

        original = controller._autoscale_upsert_cell

        async def _flaky_upsert(pool: CapacityPoolRecord, cell_id: str, *args: object, **kwargs: object):
            if pool.id == "alpha-pool":
                raise RuntimeError("simulated pool A failure")
            return await original(pool, cell_id, *args, **kwargs)  # type: ignore[arg-type]

        controller._autoscale_upsert_cell = _flaky_upsert  # type: ignore[method-assign]
        summary = await controller.reconcile_capacity_pools_once()
        assert summary["launched"] == 1

        async with repository.transaction() as tx:
            live = [cell for cell in await tx.list_cells() if cell.state is not CellState.DELETED]
        assert [cell.pool_id for cell in live] == ["zeta-pool"]

    asyncio.run(_run())


def test_failed_atomic_launch_does_not_supersede_drain_healthy_warm_cells() -> None:
    """When an atomic replacement launch fails, existing READY smaller warm cells must NOT be drained."""

    async def _run() -> None:
        repository = InMemoryRepository()
        await repository.open()
        service = ControlPlaneService(repository, scheduler=CoreSchedulingService())
        controller = EyvanController(repository, service, settings=EyvanSettings())
        admin = Principal(subject="alice", grants=(RoleGrant(role=Role.FLEET_ADMIN),))
        pool = CapacityPoolRecord(
            id="atomic-pool",
            fleet_name="atomic",
            node_type="v5p-16",
            provider="gcp",
            provider_project="project-a",
            capacity_backend="gcp-tpu",
            executor="eyvan-native",
            region="us-central1",
            zone="us-central1-c",
            accelerator_type="v5p-16",
            capacity=ResourceVector(cpu=32, memory_gib=64, tpu=8),
            allocatable=ResourceVector(cpu=32, memory_gib=64, tpu=8),
            agent_endpoint="http://127.0.0.1:8090",
            min_cells=0,
            max_cells=10,
            launch_batch=4,
            generation=1,
            idle_timeout_s=3600,
        )
        applied_pools, _ = await service.apply_fleet(admin, "atomic", (pool,), idempotency_key="fleet-atomic")
        pool = applied_pools[0]
        warm_cell = pool.make_cell(pool_cell_id(pool, 1), worker_count=1).model_copy(
            update={"state": CellState.READY, "idle_since": utcnow()}
        )
        async with repository.transaction() as tx:
            await tx.put_cell(warm_cell)
        await service.submit_workload(
            admin,
            org_id="acme",
            project_id="research",
            spec=WorkloadDefinition(
                name="atomic-2w",
                execution=CommandExecution(command="echo hi"),
                gang=ResourceGang(per_replica=ResourceVector(cpu=32, memory_gib=64, tpu=8), replicas=1),
                provider="gcp",
                region="us-central1",
                accelerator_type="v5p-16",
                capacity_class=pool.capacity_class,
                required_executor="eyvan-native",
                required_labels={"eyvan_pool": pool.id},
                placement=PlacementMode.ATOMIC,
                worker_count=2,
                worker_resource_scope=WorkerResourceScope.PER_WORKER,
            ),
            idempotency_key="submit-atomic-2w",
        )

        attempted_worker_counts: list[int] = []

        async def _always_fail_upsert(_pool: object, _cell_id: str, worker_count: int, **_kwargs: object):
            attempted_worker_counts.append(worker_count)
            raise RuntimeError("simulated launch failure")

        controller._autoscale_upsert_cell = _always_fail_upsert  # type: ignore[method-assign]
        summary = await controller.reconcile_capacity_pools_once()
        assert attempted_worker_counts == [2]
        assert summary["launched"] == 0
        assert summary["drained"] == 0

        async with repository.transaction() as tx:
            stored = await tx.get_cell(warm_cell.id)
        assert stored is not None
        assert stored.state is CellState.READY

    asyncio.run(_run())


def test_sqlalchemy_prune_deleted_cells_preserves_high_water_mark(tmp_path: Path) -> None:
    """SqlAlchemySession.prune_deleted_cells retains the highest-indexed cell per pool prefix."""

    pytest.importorskip("aiosqlite")
    from sqlalchemy.ext.asyncio import create_async_engine

    async def _run() -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'retention.db'}")
        await create_schema(engine)
        repository = SqlAlchemyRepository(engine)
        await repository.open()
        try:
            pool = _pool("sql-pool", fleet_name="sql", min_cells=0)
            async with repository.transaction() as tx:
                await tx.put_capacity_pool(pool)
                for idx in (10, 11, 12):
                    await tx.put_cell(_deleted_pool_cell(pool, idx, age_days=30))

            async with repository.transaction() as tx:
                removed = await tx.prune_deleted_cells(before=utcnow() - timedelta(days=7))
            assert removed == 2

            async with repository.transaction() as tx:
                surviving = await tx.list_cells()
            assert [cell.id for cell in surviving] == [pool_cell_id(pool, 12)]
            assert next_pool_cell_index(pool, surviving) == 13
        finally:
            await engine.dispose()

    asyncio.run(_run())
