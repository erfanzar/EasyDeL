# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Persistence and Alembic migration tests for managed inference deployments."""

from __future__ import annotations

import asyncio
import io
import json
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alembic import command
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine

from eyvan.identity.inference_keys import (
    InferenceKeySealer,
    generate_inference_api_key,
    hash_inference_api_key,
    inference_api_key_prefix,
)
from eyvan.records import (
    CapacityClass,
    HostInterruptionNotice,
    InferenceAutoscalePolicy,
    InferenceCapacityPolicy,
    InferenceDecisionKind,
    InferenceDecisionRecord,
    InferenceDeploymentRecord,
    InferenceDeploymentState,
    InferenceDrainPolicy,
    InferenceEngineKind,
    InferenceEngineSpec,
    InferenceReplicaRecord,
    InferenceReplicaState,
    InferenceReplicaTelemetry,
    InferenceRouterPolicy,
    InterruptionKind,
    InterruptionSource,
)
from eyvan.server.persistence.local import (
    LOCAL_CONTROL_PLANE_INFERENCE_SCHEMA_VERSION,
    LOCAL_CONTROL_PLANE_SCHEMA_VERSION,
    LocalControlPlaneSchemaError,
    LocalJsonRepository,
    local_control_plane_document,
)
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.persistence.migrate import build_alembic_config
from eyvan.server.persistence.sqlalchemy import (
    SCHEMA_REVISION,
    Base,
    SqlAlchemyRepository,
    create_schema,
)

pytestmark = pytest.mark.fast

T0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
SEALER = InferenceKeySealer(b"persistence-test-master-secret")


def _sample_deployment(
    *,
    dep_id: str = "inf_01",
    slug: str = "qwen3-v6e8",
    org_id: str = "org-a",
    project_id: str = "proj-a",
    coordinator_workload_id: str = "wl-svc-01",
    state: InferenceDeploymentState = InferenceDeploymentState.ACTIVE,
    key_raw: str | None = None,
    updated_at: datetime = T0,
) -> InferenceDeploymentRecord:
    raw = key_raw or generate_inference_api_key()
    return InferenceDeploymentRecord(
        id=dep_id,
        org_id=org_id,
        project_id=project_id,
        slug=slug,
        name=f"Deployment {slug}",
        owner="alice",
        coordinator_workload_id=coordinator_workload_id,
        state=state,
        desired_replicas=2,
        engine_spec=InferenceEngineSpec(
            engine=InferenceEngineKind.ESURGE,
            model="Qwen/Qwen3-32B",
            served_model_name="qwen3-32b",
            model_aliases=("qwen3",),
            port=8001,
            max_model_len=65536,
            max_num_seqs=16,
            compilation_cache_uri="gs://bucket/jax-cc",
        ),
        capacity_policy=InferenceCapacityPolicy(
            shape="v6e-8",
            zones=("us-central2-b", "us-east5-b"),
            capacity_class=CapacityClass.SPOT,
            spot_strict=True,
        ),
        drain_policy=InferenceDrainPolicy(),
        autoscale_policy=InferenceAutoscalePolicy(min_replicas=1, target_replicas=2, max_replicas=8),
        router_policy=InferenceRouterPolicy(),
        api_key_sealed=SEALER.seal(dep_id, raw),
        api_key_sha256=hash_inference_api_key(raw),
        api_key_prefix=inference_api_key_prefix(raw),
        created_at=T0,
        updated_at=updated_at,
    )


def _sample_replica(
    *,
    replica_id: str = "wl-rep-01",
    deployment_id: str = "inf_01",
    state: InferenceReplicaState = InferenceReplicaState.READY,
    cell_id: str | None = "cell-1",
    created_at: datetime = T0,
) -> InferenceReplicaRecord:
    return InferenceReplicaRecord(
        deployment_id=deployment_id,
        replica_id=replica_id,
        state=state,
        zone="us-central2-b",
        cell_id=cell_id,
        endpoint_url="http://10.0.0.10:8001",
        metrics_url="http://10.0.0.10:8001/metrics",
        telemetry=InferenceReplicaTelemetry(
            running_requests=3,
            waiting_requests=1,
            kv_cache_utilization=0.45,
            engine_cache_hit_rate=0.72,
            tokens_per_second=142.5,
            observed_at=T0,
        ),
        created_at=created_at,
        updated_at=created_at,
    )


def _sample_decision(
    *,
    deployment_id: str = "inf_01",
    sequence: int = 1,
    kind: InferenceDecisionKind = InferenceDecisionKind.PROACTIVE_REPLACE,
) -> InferenceDecisionRecord:
    return InferenceDecisionRecord(
        deployment_id=deployment_id,
        sequence=sequence,
        kind=kind,
        reason="spot preemption detected via metadata watcher",
        from_replicas=2,
        to_replicas=3,
        replica_id="wl-rep-01",
        replacement_replica_id="wl-rep-02",
        decided_at=T0 + timedelta(seconds=sequence),
    )


async def _exercise_repository(repo) -> None:
    dep1 = _sample_deployment(dep_id="inf_01", slug="qwen3-v6e8", coordinator_workload_id="wl-svc-01")
    dep2 = _sample_deployment(
        dep_id="inf_02",
        slug="glm-v6e8",
        org_id="org-b",
        project_id="proj-b",
        coordinator_workload_id="wl-svc-02",
        state=InferenceDeploymentState.PAUSED,
        updated_at=T0 + timedelta(minutes=5),
    )
    rep1 = _sample_replica(replica_id="wl-rep-01", deployment_id=dep1.id)
    rep2 = _sample_replica(
        replica_id="wl-rep-02",
        deployment_id=dep1.id,
        state=InferenceReplicaState.PREEMPTION_WARN,
        created_at=T0 + timedelta(seconds=10),
    ).model_copy(
        update={
            "interruption_notice": HostInterruptionNotice(
                kind=InterruptionKind.SCHEDULED_MAINTENANCE,
                source=InterruptionSource.PROVIDER_POLL,
                detected_at=T0 + timedelta(seconds=15),
                deadline_at=T0 + timedelta(minutes=10),
                notice_window_s=585,
                detail="upcoming maintenance",
            )
        }
    )

    async with repo.transaction() as tx:
        await tx.put_inference_deployment(dep1)
        await tx.put_inference_deployment(dep2)
        await tx.put_inference_replica(rep1)
        await tx.put_inference_replica(rep2)
        for seq in range(1, 5):
            await tx.put_inference_decision(_sample_decision(deployment_id=dep1.id, sequence=seq))

    async with repo.transaction() as tx:
        assert await tx.get_inference_deployment(dep1.id) == dep1
        assert await tx.get_inference_deployment_by_slug("org-a", "proj-a", "qwen3-v6e8") == dep1
        assert await tx.get_inference_deployment_by_api_key_sha256(dep1.api_key_sha256) == dep1
        assert await tx.get_inference_deployment_by_coordinator_workload("wl-svc-01") == dep1
        assert await tx.get_inference_deployment("inf_missing") is None

        all_deps = await tx.list_inference_deployments()
        assert [d.id for d in all_deps] == ["inf_02", "inf_01"]
        active_deps = await tx.list_inference_deployments(state=InferenceDeploymentState.ACTIVE)
        assert [d.id for d in active_deps] == ["inf_01"]
        org_a_deps = await tx.list_inference_deployments(org_id="org-a", project_id="proj-a")
        assert [d.id for d in org_a_deps] == ["inf_01"]

        assert await tx.get_inference_replica("wl-rep-01") == rep1
        assert await tx.get_inference_replica("wl-rep-02") == rep2
        reps = await tx.list_inference_replicas(dep1.id)
        assert [r.replica_id for r in reps] == ["wl-rep-01", "wl-rep-02"]
        warn_reps = await tx.list_inference_replicas(dep1.id, states=frozenset({InferenceReplicaState.PREEMPTION_WARN}))
        assert [r.replica_id for r in warn_reps] == ["wl-rep-02"]

        decisions = await tx.list_inference_decisions(dep1.id, limit=2)
        assert [d.sequence for d in decisions] == [4, 3]
        removed = await tx.delete_inference_decisions_before(dep1.id, sequence=3)
        assert removed == 2
        remaining = await tx.list_inference_decisions(dep1.id, limit=10)
        assert [d.sequence for d in remaining] == [4, 3]

        assert await tx.delete_inference_replica("wl-rep-02") is True
        assert await tx.delete_inference_replica("wl-rep-02") is False
        assert [r.replica_id for r in await tx.list_inference_replicas(dep1.id)] == ["wl-rep-01"]

    # Cascade delete removes deployment, replicas, and decisions.
    async with repo.transaction() as tx:
        await tx.delete_inference_deployment(dep1.id)
    async with repo.transaction() as tx:
        assert await tx.get_inference_deployment(dep1.id) is None
        assert await tx.list_inference_replicas(dep1.id) == []
        assert await tx.list_inference_decisions(dep1.id) == []
        assert await tx.get_inference_deployment(dep2.id) == dep2


def test_inference_persistence_in_memory() -> None:
    repo = InMemoryRepository()
    asyncio.run(_exercise_repository(repo))


def test_inference_persistence_local_json_v13_roundtrip_and_rollback(tmp_path: Path) -> None:
    path = tmp_path / "control-plane.json"

    async def _run() -> None:
        repo = LocalJsonRepository(path)
        await repo.open()
        try:
            await _exercise_repository(repo)
            # dep2 still exists -> file is v13.
            raw = json.loads(path.read_text())
            assert raw["version"] == LOCAL_CONTROL_PLANE_INFERENCE_SCHEMA_VERSION == 13
            assert len(raw["inference_deployments"]) == 1
        finally:
            await repo.close()

        # Reopen from disk and confirm full fidelity, then remove last inference row -> reverts to v2.
        reopened = LocalJsonRepository(path)
        await reopened.open()
        try:
            async with reopened.transaction() as tx:
                deps = await tx.list_inference_deployments()
                assert len(deps) == 1
                assert deps[0].id == "inf_02"
                await tx.delete_inference_deployment("inf_02")
            assert json.loads(path.read_text())["version"] == LOCAL_CONTROL_PLANE_SCHEMA_VERSION == 2
            assert local_control_plane_document(reopened._state).version == 2
        finally:
            await reopened.close()

    asyncio.run(_run())


def test_local_v13_rejects_duplicate_slug_on_load(tmp_path: Path) -> None:
    path = tmp_path / "dup.json"
    dep1 = _sample_deployment(dep_id="inf_01", slug="same-slug", coordinator_workload_id="wl-1")
    dep2 = _sample_deployment(dep_id="inf_02", slug="same-slug", coordinator_workload_id="wl-2")
    payload = {
        "schema": "eyvan.control-plane",
        "version": 13,
        "revision": 1,
        "inference_deployments": [dep1.model_dump(mode="json"), dep2.model_dump(mode="json")],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    path.chmod(0o600)

    async def _load() -> None:
        repo = LocalJsonRepository(path)
        with pytest.raises(LocalControlPlaneSchemaError):
            await repo.open()

    asyncio.run(_load())


def test_inference_persistence_sqlalchemy_sqlite(tmp_path: Path) -> None:
    pytest.importorskip("aiosqlite")
    db_path = tmp_path / "inference.db"
    database_url = f"sqlite+aiosqlite:///{db_path}"

    async def _run() -> None:
        engine = create_async_engine(database_url)
        try:
            await create_schema(engine)
            repo = SqlAlchemyRepository(engine)
            await repo.open()
            await _exercise_repository(repo)
        finally:
            await engine.dispose()

    asyncio.run(_run())


def test_alembic_0026_inference_deployments_upgrade_downgrade_and_postgres_ddl(tmp_path: Path) -> None:
    pytest.importorskip("aiosqlite")
    db_path = tmp_path / "alembic_0026.db"
    database_url = f"sqlite+aiosqlite:///{db_path}"
    alembic_cfg = build_alembic_config(database_url)

    # Put a decision in the last pre-MCP schema before applying the additive migrations.
    command.stamp(alembic_cfg, "0025_workflows")
    command.upgrade(alembic_cfg, "0026_inference_deployments")
    previous = _sample_decision(deployment_id="inf_legacy")

    async def _seed_0026_decision() -> None:
        engine = create_async_engine(database_url)
        try:
            async with engine.begin() as conn:
                await conn.execute(
                    Base.metadata.tables["inference_decisions"]
                    .insert()
                    .values(
                        deployment_id=previous.deployment_id,
                        sequence=previous.sequence,
                        kind=previous.kind.value,
                        decided_at=previous.decided_at,
                        data=previous.model_dump(mode="json"),
                    )
                )
        finally:
            await engine.dispose()

    asyncio.run(_seed_0026_decision())
    command.upgrade(alembic_cfg, "head")

    async def _verify_upgraded() -> None:
        engine = create_async_engine(database_url)
        try:
            async with engine.connect() as conn:

                def _inspect(sync_conn):
                    insp = inspect(sync_conn)
                    tables = set(insp.get_table_names())
                    dep_indexes = {idx["name"]: idx["unique"] for idx in insp.get_indexes("inference_deployments")}
                    rep_indexes = {idx["name"]: idx["unique"] for idx in insp.get_indexes("inference_replicas")}
                    dec_pk = insp.get_pk_constraint("inference_decisions")["constrained_columns"]
                    return tables, dep_indexes, rep_indexes, dec_pk

                tables, dep_indexes, rep_indexes, dec_pk = await conn.run_sync(_inspect)
                version = (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar_one()
                assert version == SCHEMA_REVISION == "0029_cell_reservations"
                assert {"workload_watches", "alert_acks", "local_grants", "cell_reservations"} <= tables
                assert {"inference_deployments", "inference_replicas", "inference_decisions"} <= tables
                assert dep_indexes["ix_inference_deployments_api_key_sha256"]
                assert dep_indexes["ix_inference_deployments_coordinator_workload_id"]
                assert "ix_inference_deployments_scope_state" in dep_indexes
                assert "ix_inference_replicas_dep_state" in rep_indexes
                assert dec_pk == ["deployment_id", "sequence"]

            with pytest.raises(IntegrityError):
                async with engine.begin() as conn:
                    await conn.execute(
                        text(
                            "INSERT INTO inference_decisions (deployment_id, sequence, kind, decided_at, data) "
                            "VALUES ('inf_01', 0, 'scale_out', '2026-06-01T12:00:00+00:00', '{}')"
                        )
                    )

            repo = SqlAlchemyRepository(engine)
            await repo.open()
            async with repo.transaction() as tx:
                assert await tx.list_inference_decisions(previous.deployment_id) == [previous]
            await _exercise_repository(repo)
        finally:
            await engine.dispose()

    asyncio.run(_verify_upgraded())

    command.downgrade(alembic_cfg, "0025_workflows")

    async def _verify_downgraded() -> None:
        engine = create_async_engine(database_url)
        try:
            async with engine.connect() as conn:
                tables = await conn.run_sync(lambda sync_conn: set(inspect(sync_conn).get_table_names()))
                version = (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar_one()
                assert version == "0025_workflows"
                assert not ({"workload_watches", "alert_acks", "local_grants", "cell_reservations"} & tables)
                assert not ({"inference_deployments", "inference_replicas", "inference_decisions"} & tables)
        finally:
            await engine.dispose()

    asyncio.run(_verify_downgraded())


def test_alembic_0026_offline_postgres_ddl_and_orm_metadata() -> None:
    assert {"inference_deployments", "inference_replicas", "inference_decisions"} <= set(Base.metadata.tables)
    pg_cfg = build_alembic_config("postgresql+asyncpg://eyvan@127.0.0.1:5432/eyvan")
    upgrade_sql = io.StringIO()
    with redirect_stdout(upgrade_sql):
        command.upgrade(pg_cfg, "0025_workflows:0026_inference_deployments", sql=True)
    sql = upgrade_sql.getvalue()
    assert "CREATE TABLE inference_deployments (" in sql
    assert "CREATE TABLE inference_replicas (" in sql
    assert "CREATE TABLE inference_decisions (" in sql
    assert "uq_inference_deployments_scope_slug" in sql
    assert "ck_inference_decisions_sequence_positive" in sql

    downgrade_sql = io.StringIO()
    with redirect_stdout(downgrade_sql):
        command.downgrade(pg_cfg, "0026_inference_deployments:0025_workflows", sql=True)
    down = downgrade_sql.getvalue()
    assert "DROP TABLE inference_decisions" in down
    assert "DROP TABLE inference_replicas" in down
    assert "DROP TABLE inference_deployments" in down
