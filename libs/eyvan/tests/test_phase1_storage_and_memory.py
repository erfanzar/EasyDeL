# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase 1 control-plane storage, query pushdown, proxy caching, and memory tests."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sqlite3
import stat
import subprocess
import sys
import threading
import typing as tp
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from sqlalchemy import event, text
from starlette.requests import Request

import eyvan.server.persistence.sqlite_migration as sqlite_migration_mod
from eyvan.artifacts.managed import result_uri
from eyvan.config import EyvanSettings, RepositoryBackend
from eyvan.identity.inference_keys import (
    InferenceKeySealer,
    hash_inference_api_key,
    inference_api_key_prefix,
)
from eyvan.records import (
    AuditEvent,
    CellRecord,
    CellState,
    CommandExecution,
    InferenceAutoscalePolicy,
    InferenceCapacityPolicy,
    InferenceDeploymentRecord,
    InferenceDeploymentState,
    InferenceEngineSpec,
    InferenceReplicaRecord,
    InferenceReplicaState,
    InferenceRouterPolicy,
    LeaseRecord,
    LeaseState,
    ManagedArtifactRecord,
    ManagedArtifactState,
    OrganizationRecord,
    OutboxRecord,
    OutboxState,
    ProjectRecord,
    ResourceGang,
    ResourceVector,
    WebhookRecord,
    WorkloadDefinition,
    WorkloadRecord,
    WorkloadState,
    utcnow,
)
from eyvan.server.api.app import create_app
from eyvan.server.api.inference_proxy import InferenceRouterRuntime
from eyvan.server.controller import EyvanController
from eyvan.server.persistence.local import LocalJsonRepository
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.persistence.sqlalchemy import (
    SCHEMA_REVISION,
    SqlAlchemyRepository,
    configure_sqlite_engine,
    create_schema,
    create_sqlite_async_engine,
)
from eyvan.server.persistence.sqlite_migration import (
    MIGRATED_JSON_BACKUP_SUFFIX,
    LocalSqliteRepository,
    SqliteMigrationError,
    migrate_local_json_to_sqlite,
    resolve_local_sqlite_paths,
)
from eyvan.server.service import ControlPlaneService
from eyvan.server.service._inference_helpers import build_replica_workload_definition
from eyvan.server.service.collaboration import CollaborationStore

pytestmark = pytest.mark.fast


def _cell(cell_id: str, *, state: CellState = CellState.READY, ip_octet: int = 10) -> CellRecord:
    return CellRecord(
        id=cell_id,
        provider="synthetic",
        region="us-central2",
        state=state,
        capacity={"cpu": 8.0, "memory_gib": 32.0},
        allocatable={"cpu": 8.0, "memory_gib": 32.0},
        endpoint=f"http://192.0.2.{ip_octet}:8443",
    )


def _workload(
    workload_id: str,
    *,
    org_id: str = "acme",
    project_id: str = "research",
    state: WorkloadState = WorkloadState.RUNNING,
    lease_id: str | None = None,
    updated_at: tp.Any = None,
) -> WorkloadRecord:
    ts = updated_at or utcnow()
    return WorkloadRecord(
        id=workload_id,
        org_id=org_id,
        project_id=project_id,
        created_by="alice",
        spec=WorkloadDefinition(
            name=f"job-{workload_id}",
            execution=CommandExecution(command="python train.py"),
        ),
        state=state,
        lease_id=lease_id,
        lease_ids=(lease_id,) if lease_id else (),
        created_at=ts,
        updated_at=ts,
    )


def _lease(
    lease_id: str,
    *,
    workload_id: str,
    cell_id: str,
    org_id: str = "acme",
    project_id: str = "research",
    state: LeaseState = LeaseState.ACTIVE,
) -> LeaseRecord:
    now = utcnow()
    return LeaseRecord(
        id=lease_id,
        workload_id=workload_id,
        cell_id=cell_id,
        org_id=org_id,
        project_id=project_id,
        state=state,
        resources=ResourceGang(replicas=1, per_replica=ResourceVector(cpu=1)),
        fencing_token=f"fence-{lease_id}",
        expires_at=now + timedelta(hours=1),
        created_at=now,
        updated_at=now,
    )


def _inference_deployment(
    sealer: InferenceKeySealer,
    *,
    deployment_id: str = "dep-1",
    slug: str = "qwen-test",
    api_key_plain: str = "eyv_inf_test_synthetic_secret_0001",
    last_request_at: tp.Any = None,
    revision: int = 1,
) -> InferenceDeploymentRecord:
    now = utcnow()
    return InferenceDeploymentRecord(
        id=deployment_id,
        slug=slug,
        name=f"Deployment {slug}",
        org_id="acme",
        project_id="research",
        owner="alice",
        coordinator_workload_id=f"coord-{deployment_id}",
        state=InferenceDeploymentState.ACTIVE,
        desired_replicas=1,
        revision=revision,
        api_key_sealed=sealer.seal(deployment_id, api_key_plain),
        api_key_sha256=hash_inference_api_key(api_key_plain),
        api_key_prefix=inference_api_key_prefix(api_key_plain),
        last_request_at=last_request_at,
        engine_spec=InferenceEngineSpec(model="org/test-model", served_model_name=slug),
        capacity_policy=InferenceCapacityPolicy(shape="v6e-8", zones=("us-central2-b",)),
        autoscale_policy=InferenceAutoscalePolicy(min_replicas=1, target_replicas=1, max_replicas=4),
        router_policy=InferenceRouterPolicy(),
        created_at=now,
        updated_at=now,
    )


def _inference_replica(
    deployment_id: str,
    replica_id: str,
    *,
    cell_id: str = "cell-1",
    endpoint_url: str = "http://192.0.2.10:8000",
    state: InferenceReplicaState = InferenceReplicaState.READY,
) -> InferenceReplicaRecord:
    return InferenceReplicaRecord(
        deployment_id=deployment_id,
        replica_id=replica_id,
        cell_id=cell_id,
        state=state,
        endpoint_url=endpoint_url,
        ready_at=utcnow(),
    )


def _replica_workload(dep: InferenceDeploymentRecord, replica: InferenceReplicaRecord) -> WorkloadRecord:
    return _workload(replica.replica_id, org_id=dep.org_id, project_id=dep.project_id).model_copy(
        update={
            "parent_workload_id": dep.coordinator_workload_id,
            "generation": replica.workload_generation,
            "service_endpoint": replica.endpoint_url,
            "spec": build_replica_workload_definition(dep, (), replica.replica_id),
        }
    )


def _make_proxy_request(path: str = "/inference/v1/chat/completions") -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": [(b"content-type", b"application/json")],
        "query_string": b"",
        "scheme": "http",
        "server": ("127.0.0.1", 8000),
        "client": ("127.0.0.1", 50001),
    }
    return Request(scope)


# ---------------------------------------------------------------------------
# 1. SQLite WAL PRAGMAs & LocalSqliteRepository lifecycle
# ---------------------------------------------------------------------------


def test_sqlite_wal_pragmas_configured_on_engine(tmp_path: Path) -> None:
    async def _run() -> None:
        db_path = tmp_path / "wal-pragmas.sqlite3"
        engine = create_sqlite_async_engine(db_path)
        # Idempotent re-configuration must not duplicate listeners or error.
        configure_sqlite_engine(engine)
        try:
            async with engine.connect() as conn:
                journal_mode = (await conn.execute(text("PRAGMA journal_mode"))).scalar_one()
                synchronous = (await conn.execute(text("PRAGMA synchronous"))).scalar_one()
                busy_timeout = (await conn.execute(text("PRAGMA busy_timeout"))).scalar_one()
                foreign_keys = (await conn.execute(text("PRAGMA foreign_keys"))).scalar_one()
                cache_size = (await conn.execute(text("PRAGMA cache_size"))).scalar_one()
                temp_store = (await conn.execute(text("PRAGMA temp_store"))).scalar_one()

            assert str(journal_mode).lower() == "wal"
            assert int(synchronous) == 1  # NORMAL
            assert int(busy_timeout) == 30000
            assert int(foreign_keys) == 1  # ON
            assert int(cache_size) == -16000
            assert int(temp_store) == 2  # MEMORY
        finally:
            await engine.dispose()

    asyncio.run(_run())


def test_local_sqlite_repository_permissions_revision_and_waiter(tmp_path: Path) -> None:
    async def _run() -> None:
        state_path = tmp_path / "control-plane.json"
        repo = LocalSqliteRepository(state_path, owns_engine=True)
        try:
            await repo.open()
            assert repo.sqlite_path.exists()
            assert stat.S_IMODE(repo.sqlite_path.stat().st_mode) == 0o600
            assert repo.committed_revision == 0

            # Read-only transaction does not bump committed_revision.
            async with repo.transaction() as tx:
                assert await tx.list_workloads() == []
            assert repo.committed_revision == 0

            # Concurrent waiter wakes when a write commits.
            async def _writer() -> None:
                await asyncio.sleep(0.02)
                async with repo.transaction() as tx:
                    await tx.put_organization(OrganizationRecord(id="acme", owner="alice", created_by="alice"))

            writer_task = asyncio.create_task(_writer())
            woke = await repo.wait_for_commit(0, timeout=2.0)
            await writer_task
            assert woke is True
            assert repo.committed_revision == 1

            # Lock-free snapshot reads see committed data.
            async with repo.snapshot() as snap:
                org = await snap.get_organization("acme")
                assert org is not None and org.id == "acme"
        finally:
            await repo.close()

    asyncio.run(_run())


def test_local_sqlite_repository_disposes_self_created_engine_and_threads_on_close(tmp_path: Path) -> None:
    async def _run() -> None:
        # 1. Default constructor (engine=None, owns_engine omitted) owns and disposes its engine.
        threads_before = threading.active_count()
        for idx in range(3):
            repo = LocalSqliteRepository(tmp_path / f"self-owned-{idx}.json")
            assert repo._owns_engine is True
            await repo.open()
            async with repo.transaction() as tx:
                await tx.put_organization(OrganizationRecord(id=f"org-{idx}", owner="alice", created_by="alice"))
            await repo.close()
        # Allow aiosqlite worker threads a brief moment to finish exiting after dispose().
        for _ in range(50):
            if threading.active_count() <= threads_before:
                break
            await asyncio.sleep(0.01)
        assert threading.active_count() <= threads_before

        # 2. Caller-supplied engine remains caller-owned across repo.close().
        caller_path = tmp_path / "caller-owned.sqlite3"
        caller_engine = create_sqlite_async_engine(caller_path)
        try:
            caller_repo = LocalSqliteRepository(caller_path, engine=caller_engine)
            assert caller_repo._owns_engine is False
            await caller_repo.open()
            await caller_repo.close()
            # Caller engine must still be usable until the caller disposes it.
            async with caller_engine.connect() as conn:
                val = (await conn.execute(text("SELECT 1"))).scalar_one()
                assert int(val) == 1
        finally:
            await caller_engine.dispose()

    asyncio.run(_run())


def test_sqlite_engine_handles_special_chars_in_path(tmp_path: Path) -> None:
    async def _run() -> None:
        special_path = tmp_path / "dir#1" / "plane?v=2.sqlite3"
        engine = create_sqlite_async_engine(special_path)
        try:
            async with engine.connect() as conn:
                journal_mode = (await conn.execute(text("PRAGMA journal_mode"))).scalar_one()
            assert str(journal_mode).lower() == "wal"
            assert special_path.exists()
        finally:
            await engine.dispose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Atomic one-time legacy JSON -> SQLite WAL migration
# ---------------------------------------------------------------------------


def test_migrate_local_json_to_sqlite_preserves_collections_and_audit_sequence_gaps(tmp_path: Path) -> None:
    async def _run() -> None:
        json_path = tmp_path / "control-plane.json"
        sqlite_path, resolved_json = resolve_local_sqlite_paths(json_path)
        assert resolved_json == json_path.resolve()
        assert sqlite_path == (tmp_path / "control-plane.sqlite3").resolve()

        legacy = LocalJsonRepository(json_path)
        await legacy.open()
        now = utcnow()
        sealer = InferenceKeySealer(b"migration-test-secret-0000000000")
        dep = _inference_deployment(sealer, deployment_id="dep-mig-1", slug="mig-model")
        rep = _inference_replica(dep.id, "rep-mig-1", cell_id="cell-1")

        async with legacy.transaction() as tx:
            await tx.put_organization(OrganizationRecord(id="acme", owner="alice", created_by="alice"))
            await tx.put_project(ProjectRecord(org_id="acme", id="research", owner="alice", created_by="alice"))
            await tx.put_cell(_cell("cell-1", state=CellState.READY, ip_octet=10))
            await tx.put_cell(_cell("cell-2", state=CellState.DELETED, ip_octet=11))
            await tx.put_workload(_workload("wl-active", state=WorkloadState.RUNNING, lease_id="lease-active"))
            await tx.put_workload(_workload("wl-done", state=WorkloadState.SUCCEEDED))
            await tx.put_lease(
                _lease("lease-active", workload_id="wl-active", cell_id="cell-1", state=LeaseState.ACTIVE)
            )
            await tx.put_lease(_lease("lease-done", workload_id="wl-done", cell_id="cell-1", state=LeaseState.RELEASED))
            await tx.put_webhook(
                WebhookRecord(
                    id="wh-1",
                    org_id="acme",
                    project_id="research",
                    url="https://198.51.100.10/hook",
                    secret="synthetic-webhook-hmac-secret-0001",
                    actions=("workload.completed",),
                    created_by="alice",
                )
            )
            await tx.put_managed_artifact(
                ManagedArtifactRecord(
                    uri=result_uri("wl-done"),
                    kind="results",
                    org_id="acme",
                    project_id="research",
                    state=ManagedArtifactState.ACTIVE,
                    record_generation=1,
                    sha256="a" * 64,
                    size_bytes=128,
                    object_version="v1",
                    activated_at=now,
                    quarantine_reason=None,
                    created_at=now,
                    updated_at=now,
                )
            )
            await tx.put_outbox(
                OutboxRecord(
                    id="out-1",
                    topic="dispatch_workload",
                    aggregate_type="workload",
                    aggregate_id="wl-active",
                    idempotency_key="idem-out-1",
                    generation=1,
                    payload={"workload_id": "wl-active"},
                    state=OutboxState.PENDING,
                    created_at=now,
                    updated_at=now,
                )
            )
            await tx.put_inference_deployment(dep)
            await tx.put_inference_replica(rep)

        # Inject explicit non-contiguous audit sequences + higher revision to verify exact preservation.
        raw_doc = json.loads(json_path.read_text(encoding="utf-8"))
        raw_doc["revision"] = 19
        raw_doc["next_event_sequence"] = 43
        raw_doc["events"] = [
            AuditEvent(
                id="evt-7",
                sequence=7,
                timestamp=now,
                actor="alice",
                org_id="acme",
                project_id="research",
                entity_type="workload",
                entity_id="wl-active",
                action="workload.submitted",
            ).model_dump(mode="json"),
            AuditEvent(
                id="evt-42",
                sequence=42,
                timestamp=now,
                actor="alice",
                org_id="acme",
                project_id="research",
                entity_type="workload",
                entity_id="wl-done",
                action="workload.completed",
            ).model_dump(mode="json"),
        ]
        json_path.write_text(json.dumps(raw_doc), encoding="utf-8")
        await legacy.close()

        # Perform atomic one-time migration.
        result = await migrate_local_json_to_sqlite(json_path, sqlite_path)
        assert result.migrated is True
        assert result.source_revision == 19
        assert result.schema_revision == SCHEMA_REVISION
        assert result.collection_counts["workloads"] == 2
        assert result.collection_counts["cells"] == 2
        assert result.collection_counts["leases"] == 2
        assert result.collection_counts["events"] == 2
        assert result.collection_counts["inference_deployments"] == 1
        assert result.collection_counts["inference_replicas"] == 1
        assert result.collection_counts["webhooks"] == 1
        assert result.collection_counts["managed_artifacts"] == 1
        assert result.collection_counts["outbox"] == 1

        # Verify files on disk: .sqlite3 present (0o600), legacy .json moved to .migrated.bak, no .tmp leftovers.
        expected_backup = tmp_path / f"control-plane.json{MIGRATED_JSON_BACKUP_SUFFIX}"
        assert sqlite_path.exists()
        assert not json_path.exists()
        assert result.backup_path == expected_backup.resolve()
        assert expected_backup.exists()
        assert stat.S_IMODE(sqlite_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(expected_backup.stat().st_mode) == 0o600
        assert [p.name for p in tmp_path.glob("*.tmp*")] == []

        # Verify migrated SQLite contents, schema stamps, and next audit sequence.
        repo = LocalSqliteRepository(json_path, owns_engine=True)
        try:
            await repo.open()
            async with repo.engine.connect() as conn:
                alembic_ver = (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar_one()
                schema_ver = (await conn.execute(text("SELECT revision FROM schema_revisions"))).scalar_one()
                assert alembic_ver == SCHEMA_REVISION
                assert schema_ver == SCHEMA_REVISION

            async with repo.transaction() as tx:
                events = await tx.list_events()
                assert [ev.sequence for ev in events] == [7, 42]
                assert len(await tx.list_workloads()) == 2
                assert len(await tx.list_cells()) == 2
                assert len(await tx.list_leases()) == 2
                assert len(await tx.list_webhooks()) == 1
                assert await tx.get_inference_deployment(dep.id) is not None
                assert await tx.get_inference_replica(rep.replica_id) is not None

                next_ev = await tx.append_event(
                    AuditEvent(
                        id="evt-next",
                        timestamp=utcnow(),
                        actor="alice",
                        org_id="acme",
                        project_id="research",
                        entity_type="workload",
                        entity_id="wl-active",
                        action="workload.updated",
                    )
                )
                assert next_ev.sequence == 43
        finally:
            await repo.close()

        # Idempotent second call must not touch existing SQLite DB.
        second = await migrate_local_json_to_sqlite(json_path, sqlite_path)
        assert second.migrated is False

    asyncio.run(_run())


def test_migrate_local_json_to_sqlite_is_atomic_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        json_path = tmp_path / "control-plane.json"
        sqlite_path = tmp_path / "control-plane.sqlite3"
        legacy = LocalJsonRepository(json_path)
        await legacy.open()
        async with legacy.transaction() as tx:
            await tx.put_organization(OrganizationRecord(id="acme", owner="alice", created_by="alice"))
        await legacy.close()
        original_bytes = json_path.read_bytes()

        async def _boom(*_args: tp.Any, **_kwargs: tp.Any) -> dict[str, int]:
            raise SqliteMigrationError("injected count verification failure")

        monkeypatch.setattr(sqlite_migration_mod, "_verify_migrated_database", _boom)

        with pytest.raises(SqliteMigrationError, match="injected count verification failure"):
            await migrate_local_json_to_sqlite(json_path, sqlite_path)

        # Target SQLite must not exist, no temp artifacts leaked, original JSON intact.
        assert not sqlite_path.exists()
        assert json_path.exists()
        assert json_path.read_bytes() == original_bytes
        assert [p.name for p in tmp_path.glob("*.tmp*")] == []

    asyncio.run(_run())


def test_create_app_local_defaults_to_sqlite_wal_and_preserves_legacy_compat(tmp_path: Path) -> None:
    async def _run() -> None:
        # 1. Seed a legacy JSON store and boot default LOCAL app -> auto-migrates to SQLite WAL.
        state_path = tmp_path / "default-plane" / "control-plane.json"
        legacy = LocalJsonRepository(state_path)
        await legacy.open()
        async with legacy.transaction() as tx:
            await tx.put_organization(OrganizationRecord(id="acme", owner="alice", created_by="alice"))
            await tx.put_project(ProjectRecord(org_id="acme", id="research", owner="alice", created_by="alice"))
            await tx.put_workload(_workload("wl-migrated", state=WorkloadState.SUCCEEDED))
        await legacy.close()

        settings = EyvanSettings(
            repository_backend=RepositoryBackend.LOCAL,
            local_state_path=state_path,
            artifact_store_uri=str(tmp_path / "artifacts-1"),
            local_artifact_token_key_path=tmp_path / "artifact-1.key",
            controller_enabled=False,
        )
        app = create_app(settings=settings)
        assert isinstance(app.state.service.repository, LocalSqliteRepository)

        async with app.router.lifespan_context(app):
            assert state_path.with_suffix(".sqlite3").exists()
            assert not state_path.exists()
            assert Path(f"{state_path}{MIGRATED_JSON_BACKUP_SUFFIX}").exists()
            async with app.state.service.repository.snapshot() as snap:
                wl = await snap.get_workload("wl-migrated")
                assert wl is not None and wl.state is WorkloadState.SUCCEEDED

        # 2. Explicit use_legacy_json_store=True preserves LocalJsonRepository compatibility.
        legacy_settings = EyvanSettings(
            repository_backend=RepositoryBackend.LOCAL,
            local_state_path=tmp_path / "legacy-opt-in" / "control-plane.json",
            artifact_store_uri=str(tmp_path / "artifacts-2"),
            local_artifact_token_key_path=tmp_path / "artifact-2.key",
            controller_enabled=False,
        )
        legacy_app = create_app(settings=legacy_settings, use_legacy_json_store=True)
        assert isinstance(legacy_app.state.service.repository, LocalJsonRepository)
        async with legacy_app.router.lifespan_context(legacy_app):
            async with legacy_app.state.service.repository.transaction() as tx:
                await tx.put_organization(OrganizationRecord(id="acme", owner="alice", created_by="alice"))
            assert (tmp_path / "legacy-opt-in" / "control-plane.json").exists()
            assert not (tmp_path / "legacy-opt-in" / "control-plane.sqlite3").exists()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. SQL-pushed state/states filters on list_leases & list_cells + controller invariant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_list_leases_and_list_cells_state_filters_parity(tmp_path: Path, backend: str) -> None:
    async def _run() -> None:
        executed_sql: list[str] = []
        engine = None
        if backend == "memory":
            repo: tp.Any = InMemoryRepository()
        else:
            engine = create_sqlite_async_engine(tmp_path / "filters.sqlite3")
            await create_schema(engine)

            def _capture_sql(_conn: tp.Any, _cursor: tp.Any, statement: str, *_rest: tp.Any) -> None:
                executed_sql.append(statement)

            event.listen(engine.sync_engine, "before_cursor_execute", _capture_sql)
            repo = SqlAlchemyRepository(engine)

        try:
            await repo.open()
            async with repo.transaction() as tx:
                await tx.put_cell(_cell("c-ready", state=CellState.READY, ip_octet=1))
                await tx.put_cell(_cell("c-unavail", state=CellState.UNAVAILABLE, ip_octet=2))
                await tx.put_cell(_cell("c-draining", state=CellState.DRAINING, ip_octet=3))
                await tx.put_cell(_cell("c-deleted", state=CellState.DELETED, ip_octet=4))

                await tx.put_lease(
                    _lease(
                        "l-pend",
                        workload_id="w1",
                        cell_id="c-ready",
                        org_id="o1",
                        project_id="p1",
                        state=LeaseState.PENDING,
                    )
                )
                await tx.put_lease(
                    _lease(
                        "l-act-1",
                        workload_id="w1",
                        cell_id="c-ready",
                        org_id="o1",
                        project_id="p1",
                        state=LeaseState.ACTIVE,
                    )
                )
                await tx.put_lease(
                    _lease(
                        "l-act-2",
                        workload_id="w2",
                        cell_id="c-ready",
                        org_id="o2",
                        project_id="p2",
                        state=LeaseState.ACTIVE,
                    )
                )
                await tx.put_lease(
                    _lease(
                        "l-rel",
                        workload_id="w1",
                        cell_id="c-ready",
                        org_id="o1",
                        project_id="p1",
                        state=LeaseState.RELEASED,
                    )
                )
                await tx.put_lease(
                    _lease(
                        "l-quar",
                        workload_id="w3",
                        cell_id="c-ready",
                        org_id="o1",
                        project_id="p1",
                        state=LeaseState.QUARANTINED,
                    )
                )

            executed_sql.clear()
            async with repo.transaction() as tx:
                assert {c.id for c in await tx.list_cells(state=CellState.UNAVAILABLE)} == {"c-unavail"}
                assert {c.id for c in await tx.list_cells(states=frozenset({CellState.READY, CellState.DRAINING}))} == {
                    "c-ready",
                    "c-draining",
                }
                assert await tx.list_cells(states=frozenset()) == []

                assert {ls.id for ls in await tx.list_leases(state=LeaseState.ACTIVE)} == {"l-act-1", "l-act-2"}
                assert {
                    ls.id
                    for ls in await tx.list_leases(
                        states=frozenset({LeaseState.PENDING, LeaseState.ACTIVE}),
                        org_id="o1",
                        project_id="p1",
                    )
                } == {"l-pend", "l-act-1"}
                assert {
                    ls.id
                    for ls in await tx.list_leases(
                        workload_id="w1",
                        states=frozenset({LeaseState.ACTIVE, LeaseState.RELEASED}),
                    )
                } == {"l-act-1", "l-rel"}
                assert await tx.list_leases(states=frozenset()) == []

            if backend == "sqlite":
                cell_selects = [s for s in executed_sql if "FROM cells" in s]
                lease_selects = [s for s in executed_sql if "FROM leases" in s]
                assert cell_selects and all("cells.state" in s for s in cell_selects)
                assert lease_selects and all("leases.state" in s for s in lease_selects)
        finally:
            await repo.close()
            if engine is not None:
                await engine.dispose()

    asyncio.run(_run())


def test_controller_steady_state_ticks_do_not_decode_terminal_history(tmp_path: Path) -> None:
    async def _run() -> None:
        state_path = tmp_path / "controller-steady.json"
        repo = LocalSqliteRepository(state_path, owns_engine=True)
        await repo.open()
        service = ControlPlaneService(repo)
        controller = EyvanController(
            repo,
            service,
            settings=EyvanSettings(
                local_state_path=state_path,
                artifact_store_uri=str(tmp_path / "artifacts"),
                controller_enabled=False,
            ),
        )
        try:
            async with repo.transaction() as tx:
                await tx.put_organization(OrganizationRecord(id="acme", owner="alice", created_by="alice"))
                await tx.put_project(ProjectRecord(org_id="acme", id="research", owner="alice", created_by="alice"))
                # 2 live cells + 10 DELETED historical cells.
                for idx in range(2):
                    await tx.put_cell(_cell(f"cell-live-{idx}", state=CellState.READY, ip_octet=20 + idx))
                for idx in range(10):
                    await tx.put_cell(_cell(f"cell-dead-{idx}", state=CellState.DELETED, ip_octet=40 + idx))

                # 2 active workloads/leases (past orphan grace so orphan settlement inspects leases)
                # + 40 terminal workloads/released leases.
                stale_ts = utcnow() - timedelta(hours=1)
                for idx in range(2):
                    wl_id = f"wl-live-{idx}"
                    ls_id = f"lease-live-{idx}"
                    await tx.put_workload(
                        _workload(wl_id, state=WorkloadState.RUNNING, lease_id=ls_id, updated_at=stale_ts)
                    )
                    await tx.put_lease(
                        _lease(ls_id, workload_id=wl_id, cell_id=f"cell-live-{idx}", state=LeaseState.ACTIVE)
                    )
                for idx in range(40):
                    wl_id = f"wl-term-{idx:02d}"
                    ls_id = f"lease-term-{idx:02d}"
                    term_state = WorkloadState.SUCCEEDED if idx % 2 == 0 else WorkloadState.FAILED
                    await tx.put_workload(_workload(wl_id, state=term_state))
                    await tx.put_lease(
                        _lease(ls_id, workload_id=wl_id, cell_id="cell-live-0", state=LeaseState.RELEASED)
                    )

            # Record all SQL queries executed during steady-state reconciliation ticks.
            queries: list[str] = []

            def _record_sql(_conn: tp.Any, _cursor: tp.Any, statement: str, *_rest: tp.Any) -> None:
                queries.append(statement)

            event.listen(repo.engine.sync_engine, "before_cursor_execute", _record_sql)

            # 1. settle_orphaned_workloads_once must query leases AT MOST ONCE (duplicate removed).
            queries.clear()
            await controller.settle_orphaned_workloads_once()
            lease_queries = [q for q in queries if "FROM leases" in q]
            workload_queries = [q for q in queries if "FROM workloads" in q]
            assert len(lease_queries) == 1
            assert all("leases.state" in q for q in lease_queries)
            assert all("workloads.state" in q for q in workload_queries)

            # 2. All other steady-state reconciliation phases push state filters into SQL.
            queries.clear()
            await controller.settle_orphaned_leases_once()
            await controller.quarantine_expired_leases_once()
            await controller.release_ready_dag_nodes_once()
            await controller.reconcile_unmanaged_capacity_recoveries_once()
            await controller.recycle_stale_build_cells_once()
            await controller.stage_cell_assets_once()
            await controller.evict_cell_stages_once()

            for table in ("workloads", "leases", "cells"):
                table_selects = [q for q in queries if f"FROM {table}" in q]
                for stmt in table_selects:
                    # Every table scan must filter by state or by primary-key lookup (id = / IN).
                    assert (f"{table}.state" in stmt) or (f"{table}.id" in stmt), (
                        f"unfiltered full-table scan detected on {table}: {stmt}"
                    )
        finally:
            await controller.close()
            await repo.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Background housekeeping phases in loops.py
# ---------------------------------------------------------------------------


def test_housekeeping_phases_are_background_and_non_blocking(tmp_path: Path) -> None:
    async def _run() -> None:
        repo = InMemoryRepository()
        service = ControlPlaneService(repo)
        controller = EyvanController(
            repo,
            service,
            settings=EyvanSettings(
                local_state_path=tmp_path / "state.json",
                artifact_store_uri=str(tmp_path / "artifacts"),
                controller_enabled=False,
            ),
        )
        try:
            phases = controller._leader_phases()
            by_name = {phase.name: phase for phase in phases}
            order = [phase.name for phase in phases]

            expected_background = {
                "archive-live-logs",
                "retention",
                "mark-superseded",
                "collect-artifacts",
                "export-metrics",
                "deliver-webhooks",
            }
            for name in expected_background:
                assert by_name[name].background is True, f"{name} must be background=True"

            for critical in (
                "schedule",
                "observe-workloads",
                "settle-orphans",
                "settle-orphan-leases",
                "quarantine-leases",
            ):
                assert by_name[critical].background is False, f"{critical} must stay on critical path"

            assert order.index("mark-superseded") < order.index("collect-artifacts")
            assert order.index("schedule") < order.index("collect-artifacts")

            # A slow background housekeeping phase must not stall the foreground leader tick.
            gate = asyncio.Event()
            started = asyncio.Event()

            async def _slow_export_metrics() -> None:
                started.set()
                await gate.wait()

            controller.export_metrics_once = _slow_export_metrics  # type: ignore[method-assign]
            tick_start = asyncio.get_running_loop().time()
            await controller._run_leader_phases(now=tick_start, due={})
            elapsed = asyncio.get_running_loop().time() - tick_start
            assert elapsed < 1.0
            await asyncio.wait_for(started.wait(), timeout=1.0)
            gate.set()
        finally:
            await controller.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Deferred OpenAPI & bounded asyncio default executor in app.py
# ---------------------------------------------------------------------------


def test_create_app_defers_openapi_and_bounds_io_executor(tmp_path: Path) -> None:
    async def _run() -> None:
        settings = EyvanSettings(
            repository_backend=RepositoryBackend.MEMORY,
            local_state_path=tmp_path / "state.json",
            artifact_store_uri=str(tmp_path / "artifacts"),
            controller_enabled=False,
        )

        with pytest.raises(ValueError, match="executor_max_workers"):
            create_app(settings=settings, executor_max_workers=0)
        with pytest.raises(ValueError, match="openapi_cache_ttl_s"):
            create_app(settings=settings, openapi_cache_ttl_s=-1.0)

        app = create_app(
            settings=settings,
            executor_max_workers=3,
            openapi_cache_ttl_s=60.0,
        )
        # OpenAPI must NOT be materialized at create_app() time.
        assert app.openapi_schema is None

        loop = asyncio.get_running_loop()
        previous_executor = getattr(loop, "_default_executor", None)

        async with app.router.lifespan_context(app):
            io_exec = app.state.io_executor
            assert isinstance(io_exec, concurrent.futures.ThreadPoolExecutor)
            assert io_exec._max_workers == 3

            # Concurrent asyncio.to_thread calls stay strictly within the 3-thread pool.
            seen_threads: set[str] = set()
            seen_lock = threading.Lock()

            def _work() -> str:
                name = threading.current_thread().name
                with seen_lock:
                    seen_threads.add(name)
                return name

            await asyncio.gather(*[asyncio.to_thread(_work) for _ in range(24)])
            assert len(seen_threads) <= 3
            assert all(name.startswith("eyvan-io") for name in seen_threads)

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                health = await client.get("/healthz")
                assert health.status_code == 200
                # Normal non-docs traffic must not materialize OpenAPI schema.
                assert app.openapi_schema is None

                spec = await client.get("/openapi.json")
                assert spec.status_code == 200
                assert "paths" in spec.json()
                assert app.openapi_schema is not None

        # Lifespan exit clears cached OpenAPI schema and tears down + restores executor cleanly.
        assert app.openapi_schema is None
        assert app.state.io_executor is None
        assert getattr(loop, "_default_executor", None) is previous_executor

        # openapi_cache_ttl_s=0 serves schema without retaining it in RAM.
        app_zero_ttl = create_app(settings=settings, openapi_cache_ttl_s=0.0)
        schema = app_zero_ttl.openapi()
        assert "paths" in schema
        assert app_zero_ttl.openapi_schema is None

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. InferenceRouterRuntime caching, invalidation, debounced touch & churn
# ---------------------------------------------------------------------------


def test_inference_proxy_caches_snapshot_key_and_debounces_touches() -> None:
    async def _run() -> None:
        repo = InMemoryRepository()
        service = ControlPlaneService(repo)
        sealer = InferenceKeySealer(b"proxy-cache-secret-key-000000000")
        service.inference_sealer = sealer

        now = utcnow()
        dep = _inference_deployment(sealer, deployment_id="dep-cache-1", slug="cached-model", last_request_at=now)
        rep = _inference_replica(dep.id, "rep-cache-1", cell_id="cell-1", endpoint_url="http://192.0.2.21:8000")
        async with repo.transaction() as tx:
            await tx.put_cell(_cell("cell-1", ip_octet=21))
            await tx.put_inference_deployment(dep)
            await tx.put_inference_replica(rep)
            await tx.put_workload(_replica_workload(dep, rep))

        counts = {"snapshot": 0, "key": 0, "touch": 0}
        orig_snapshot = service.get_inference_routing_snapshot
        orig_key = service.open_inference_deployment_key_internal
        orig_touch = service.touch_inference_deployment_request

        async def _snap(deployment_id: str) -> tp.Any:
            counts["snapshot"] += 1
            return await orig_snapshot(deployment_id)

        async def _open_key(deployment_id: str) -> str:
            counts["key"] += 1
            return await orig_key(deployment_id)

        async def _touch(deployment_id: str, *, now: tp.Any = None) -> None:
            counts["touch"] += 1
            await orig_touch(deployment_id, now=now)

        service.get_inference_routing_snapshot = _snap  # type: ignore[method-assign]
        service.open_inference_deployment_key_internal = _open_key  # type: ignore[method-assign]
        service.touch_inference_deployment_request = _touch  # type: ignore[method-assign]

        fake_now = [100.0]

        def _transport(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"id": "cmpl", "choices": [{"message": {"content": "ok"}}]})

        router = InferenceRouterRuntime(
            service,
            transport=httpx.MockTransport(_transport),
            allow_loopback_upstreams=True,
            snapshot_cache_ttl_s=2.0,
            key_cache_ttl_s=30.0,
            touch_debounce_s=30.0,
            clock=lambda: fake_now[0],
        )
        body = {"model": "cached-model", "messages": [{"role": "user", "content": "hi"}]}
        body_bytes = json.dumps(body).encode("utf-8")

        # 20 requests within 1.5s: 1 snapshot read, 1 key open, 0 DB touch writes!
        for i in range(20):
            fake_now[0] = 100.0 + (i * 0.05)
            resp = await router.route_and_proxy(
                _make_proxy_request(),
                deployment=dep,
                upstream_path="/v1/chat/completions",
                api_format="openai",
                body_bytes=body_bytes,
                body_json=body,
            )
            assert resp.status_code == 200

        assert counts["snapshot"] == 1
        assert counts["key"] == 1
        assert counts["touch"] == 0

        # Advance past snapshot TTL (2s) but below key/touch TTL (30s).
        fake_now[0] = 103.0
        resp = await router.route_and_proxy(
            _make_proxy_request(),
            deployment=dep,
            upstream_path="/v1/chat/completions",
            api_format="openai",
            body_bytes=body_bytes,
            body_json=body,
        )
        assert resp.status_code == 200
        assert counts["snapshot"] == 2
        assert counts["key"] == 1
        assert counts["touch"] == 0

        # Advance past touch_debounce_s (30s) -> flushes 1 touch write and refreshes key TTL.
        fake_now[0] = 131.0
        resp = await router.route_and_proxy(
            _make_proxy_request(),
            deployment=dep,
            upstream_path="/v1/chat/completions",
            api_format="openai",
            body_bytes=body_bytes,
            body_json=body,
        )
        assert resp.status_code == 200
        assert counts["touch"] == 1
        assert counts["key"] == 2

        # Another request inside the new 30s window buffers pending touch (still 1 DB write).
        fake_now[0] = 135.0
        resp = await router.route_and_proxy(
            _make_proxy_request(),
            deployment=dep,
            upstream_path="/v1/chat/completions",
            api_format="openai",
            body_bytes=body_bytes,
            body_json=body,
        )
        assert resp.status_code == 200
        assert counts["touch"] == 1

        # close() flushes trailing pending touch and clears all caches.
        await router.close()
        assert counts["touch"] == 2
        assert len(router._snapshot_cache) == 0
        assert len(router._opened_key_cache) == 0
        assert len(router._touch_pending) == 0
        assert len(router._touch_last_flushed) == 0

    asyncio.run(_run())


def test_inference_proxy_invalidation_on_replica_drain_and_key_rotation() -> None:
    async def _run() -> None:
        repo = InMemoryRepository()
        service = ControlPlaneService(repo)
        sealer = InferenceKeySealer(b"proxy-inval-secret-key-000000000")
        service.inference_sealer = sealer

        key_v1 = "eyv_inf_synthetic_key_version_0001"
        key_v2 = "eyv_inf_synthetic_key_version_0002"
        dep = _inference_deployment(
            sealer,
            deployment_id="dep-inv-1",
            slug="inv-model",
            api_key_plain=key_v1,
            last_request_at=utcnow(),
        )
        rep_a = _inference_replica(dep.id, "rep-a", cell_id="cell-a", endpoint_url="http://192.0.2.31:8000")
        rep_b = _inference_replica(dep.id, "rep-b", cell_id="cell-b", endpoint_url="http://192.0.2.32:8000")
        async with repo.transaction() as tx:
            await tx.put_cell(_cell("cell-a", ip_octet=31))
            await tx.put_cell(_cell("cell-b", ip_octet=32))
            await tx.put_inference_deployment(dep)
            await tx.put_inference_replica(rep_a)
            await tx.put_inference_replica(rep_b)
            await tx.put_workload(_replica_workload(dep, rep_a))
            await tx.put_workload(_replica_workload(dep, rep_b))

        seen_requests: list[tuple[str, str]] = []

        def _transport(req: httpx.Request) -> httpx.Response:
            seen_requests.append((str(req.url), req.headers.get("authorization", "")))
            return httpx.Response(200, json={"id": "cmpl", "choices": [{"message": {"content": "ok"}}]})

        router = InferenceRouterRuntime(
            service,
            transport=httpx.MockTransport(_transport),
            allow_loopback_upstreams=True,
            snapshot_cache_ttl_s=60.0,
            key_cache_ttl_s=60.0,
            clock=lambda: 10.0,
        )
        try:
            body = {"model": "inv-model", "messages": [{"role": "user", "content": "cache test"}]}
            body_bytes = json.dumps(body).encode("utf-8")

            # Prime caches.
            resp1 = await router.route_and_proxy(
                _make_proxy_request(),
                deployment=dep,
                upstream_path="/v1/chat/completions",
                api_format="openai",
                body_bytes=body_bytes,
                body_json=body,
            )
            assert resp1.status_code == 200
            assert seen_requests[-1][1] == f"Bearer {key_v1}"

            # Drain rep-a in DB and immediately invalidate replica in router (same clock tick!).
            async with repo.transaction() as tx:
                await tx.put_inference_replica(rep_a.model_copy(update={"state": InferenceReplicaState.DRAINING}))
            router.invalidate_replica(dep.id, rep_a.replica_id)

            resp2 = await router.route_and_proxy(
                _make_proxy_request(),
                deployment=dep,
                upstream_path="/v1/chat/completions",
                api_format="openai",
                body_bytes=body_bytes,
                body_json=body,
            )
            assert resp2.status_code == 200
            # Must route exclusively to rep-b even though snapshot TTL has not elapsed.
            assert "192.0.2.32" in seen_requests[-1][0]

            # Rotate deployment key (same clock tick!) -> opened key cache must immediately invalidate.
            rotated_dep = dep.model_copy(
                update={
                    "api_key_sealed": sealer.seal(dep.id, key_v2),
                    "api_key_sha256": hash_inference_api_key(key_v2),
                    "api_key_prefix": inference_api_key_prefix(key_v2),
                    "revision": dep.revision + 1,
                    "updated_at": utcnow(),
                }
            )
            async with repo.transaction() as tx:
                await tx.put_inference_deployment(rotated_dep)

            # The previous generation must never receive the rotated credential.
            stale = await router.route_and_proxy(
                _make_proxy_request(),
                deployment=rotated_dep,
                upstream_path="/v1/chat/completions",
                api_format="openai",
                body_bytes=body_bytes,
                body_json=body,
            )
            assert stale.status_code == 503
            assert len(seen_requests) == 2
            replacement = rep_b.model_copy(update={"replica_id": "rep-c", "deployment_revision": rotated_dep.revision})
            async with repo.transaction() as tx:
                await tx.put_inference_replica(replacement)
                await tx.put_workload(_replica_workload(rotated_dep, replacement))

            resp3 = await router.route_and_proxy(
                _make_proxy_request(),
                deployment=rotated_dep,
                upstream_path="/v1/chat/completions",
                api_format="openai",
                body_bytes=body_bytes,
                body_json=body,
            )
            assert resp3.status_code == 200
            assert seen_requests[-1][1] == f"Bearer {key_v2}"
        finally:
            await router.close()

    asyncio.run(_run())


def test_inference_proxy_zero_memory_leak_across_churn() -> None:
    async def _run() -> None:
        repo = InMemoryRepository()
        service = ControlPlaneService(repo)
        sealer = InferenceKeySealer(b"proxy-churn-secret-key-000000000")
        service.inference_sealer = sealer

        def _transport(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"id": "cmpl", "choices": [{"message": {"content": "ok"}}]})

        router = InferenceRouterRuntime(
            service,
            transport=httpx.MockTransport(_transport),
            allow_loopback_upstreams=True,
            snapshot_cache_ttl_s=60.0,
            snapshot_cache_max_entries=12,
            key_cache_ttl_s=60.0,
            key_cache_max_entries=12,
            max_tracked_deployments=12,
            max_tracked_replicas=24,
        )
        try:
            async with repo.transaction() as tx:
                await tx.put_cell(_cell("cell-churn", ip_octet=50))

            body = {"model": "churn", "messages": [{"role": "user", "content": "churn prefix payload"}]}
            body_bytes = json.dumps(body).encode("utf-8")
            created_ids: list[str] = []

            for idx in range(60):
                dep_id = f"dep-churn-{idx:03d}"
                rep_id = f"rep-churn-{idx:03d}"
                dep = _inference_deployment(
                    sealer,
                    deployment_id=dep_id,
                    slug=f"churn-{idx:03d}",
                    api_key_plain=f"eyv_inf_churn_key_{idx:05d}_abcd",
                    last_request_at=utcnow(),
                )
                rep = _inference_replica(dep_id, rep_id, cell_id="cell-churn", endpoint_url="http://192.0.2.50:8000")
                async with repo.transaction() as tx:
                    await tx.put_inference_deployment(dep)
                    await tx.put_inference_replica(rep)
                    await tx.put_workload(_replica_workload(dep, rep))
                created_ids.append(dep_id)

                resp = await router.route_and_proxy(
                    _make_proxy_request(),
                    deployment=dep,
                    upstream_path="/v1/chat/completions",
                    api_format="openai",
                    body_bytes=body_bytes,
                    body_json=body,
                )
                assert resp.status_code == 200

                # Every dynamic cache must respect its upper bound throughout churn.
                assert len(router._snapshot_cache) <= 12
                assert len(router._opened_key_cache) <= 12
                assert len(router._prefix_indices) <= 12
                assert len(router._deployment_replicas) <= 12
                assert len(router._touch_last_flushed) <= 12
                assert len(router._touch_pending) <= 12
                assert len(router._router_ttft_ms) <= 24

            # Explicit invalidation on deletion must leave zero residual entries.
            for dep_id in created_ids:
                router.invalidate_deployment(dep_id)

            assert len(router._snapshot_cache) == 0
            assert len(router._opened_key_cache) == 0
            assert len(router._prefix_indices) == 0
            assert len(router._deployment_replicas) == 0
            assert len(router._touch_last_flushed) == 0
            assert len(router._touch_pending) == 0
            assert len(router._router_ttft_ms) == 0
            assert len(router._router_inflight) == 0
        finally:
            await router.close()

    asyncio.run(_run())


def test_inference_proxy_inflight_completion_after_invalidation_leaves_zero_entries() -> None:
    async def _run() -> None:
        repo = InMemoryRepository()
        service = ControlPlaneService(repo)
        sealer = InferenceKeySealer(b"proxy-inflight-secret-0000000000")
        service.inference_sealer = sealer

        dep = _inference_deployment(
            sealer,
            deployment_id="dep-inflight",
            slug="inflight-model",
            last_request_at=utcnow(),
        )
        rep = _inference_replica(dep.id, "rep-inflight", cell_id="cell-1", endpoint_url="http://192.0.2.60:8000")
        async with repo.transaction() as tx:
            await tx.put_cell(_cell("cell-1", ip_octet=60))
            await tx.put_inference_deployment(dep)
            await tx.put_inference_replica(rep)
            await tx.put_workload(_replica_workload(dep, rep))

        entered = asyncio.Event()
        release = asyncio.Event()

        async def _slow_transport(_req: httpx.Request) -> httpx.Response:
            entered.set()
            await release.wait()
            return httpx.Response(200, json={"id": "cmpl", "choices": [{"message": {"content": "ok"}}]})

        router = InferenceRouterRuntime(
            service,
            transport=httpx.MockTransport(_slow_transport),
            allow_loopback_upstreams=True,
        )
        try:
            body = {"model": "inflight-model", "messages": [{"role": "user", "content": "in-flight prefix"}]}
            body_bytes = json.dumps(body).encode("utf-8")

            task = asyncio.create_task(
                router.route_and_proxy(
                    _make_proxy_request(),
                    deployment=dep,
                    upstream_path="/v1/chat/completions",
                    api_format="openai",
                    body_bytes=body_bytes,
                    body_json=body,
                )
            )
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            # Invalidate the deployment while the upstream request is still in-flight.
            router.invalidate_deployment(dep.id)
            release.set()
            resp = await task
            assert resp.status_code == 200

            # Post-completion hooks must NOT re-insert stale TTFT or prefix-index entries.
            assert len(router._router_inflight) == 0
            assert len(router._router_ttft_ms) == 0
            assert len(router._prefix_indices) == 0
            assert len(router._snapshot_cache) == 0
            assert len(router._deployment_replicas) == 0
        finally:
            await router.close()

    asyncio.run(_run())


def test_inference_proxy_concurrent_invalidation_mid_fetch_does_not_reinsert_stale_cache() -> None:
    async def _run() -> None:
        repo = InMemoryRepository()
        service = ControlPlaneService(repo)
        sealer = InferenceKeySealer(b"proxy-race-secret-key-0000000000")
        service.inference_sealer = sealer

        key_v1 = "eyv_inf_race_synthetic_key_00001"
        dep = _inference_deployment(
            sealer,
            deployment_id="dep-race",
            slug="race-model",
            api_key_plain=key_v1,
            last_request_at=utcnow(),
        )
        rep_a = _inference_replica(dep.id, "rep-a", cell_id="cell-a", endpoint_url="http://192.0.2.71:8000")
        rep_b = _inference_replica(dep.id, "rep-b", cell_id="cell-b", endpoint_url="http://192.0.2.72:8000")
        async with repo.transaction() as tx:
            await tx.put_cell(_cell("cell-a", ip_octet=71))
            await tx.put_cell(_cell("cell-b", ip_octet=72))
            await tx.put_inference_deployment(dep)
            await tx.put_inference_replica(rep_a)
            await tx.put_inference_replica(rep_b)

        # 1. Suspend get_inference_routing_snapshot mid-await and invalidate rep-a before it resumes.
        orig_snapshot = service.get_inference_routing_snapshot
        snap_entered = asyncio.Event()
        snap_release = asyncio.Event()
        block_next_snap = [True]

        async def _racing_snapshot(deployment_id: str) -> tp.Any:
            result = await orig_snapshot(deployment_id)
            if block_next_snap[0]:
                block_next_snap[0] = False
                snap_entered.set()
                await snap_release.wait()
            return result

        # 2. Suspend open_inference_deployment_key_internal mid-await and invalidate deployment before it resumes.
        orig_open_key = service.open_inference_deployment_key_internal
        key_entered = asyncio.Event()
        key_release = asyncio.Event()
        block_next_key = [True]

        async def _racing_open_key(deployment_id: str) -> str:
            result = await orig_open_key(deployment_id)
            if block_next_key[0]:
                block_next_key[0] = False
                key_entered.set()
                await key_release.wait()
            return result

        service.get_inference_routing_snapshot = _racing_snapshot  # type: ignore[method-assign]
        service.open_inference_deployment_key_internal = _racing_open_key  # type: ignore[method-assign]

        router = InferenceRouterRuntime(
            service,
            allow_loopback_upstreams=True,
            snapshot_cache_ttl_s=60.0,
            key_cache_ttl_s=60.0,
            clock=lambda: 50.0,
        )
        try:
            snap_task = asyncio.create_task(router._get_routing_snapshot(dep))
            await asyncio.wait_for(snap_entered.wait(), timeout=2.0)
            # Drain rep-a in DB and invalidate replica while the pre-drain read is suspended.
            async with repo.transaction() as tx:
                await tx.put_inference_replica(rep_a.model_copy(update={"state": InferenceReplicaState.DRAINING}))
            router.invalidate_replica(dep.id, rep_a.replica_id)
            snap_release.set()
            await snap_task

            # Stale pre-invalidation snapshot MUST NOT be cached or re-admitted into _deployment_replicas.
            assert dep.id not in router._snapshot_cache
            assert dep.id not in router._deployment_replicas

            # Next call must hit DB and observe rep-a as DRAINING.
            fresh_snap = await router._get_routing_snapshot(dep)
            assert fresh_snap is not None
            states_by_id = {r.replica_id: r.state for r in fresh_snap.replicas}
            assert states_by_id["rep-a"] is InferenceReplicaState.DRAINING
            assert states_by_id["rep-b"] is InferenceReplicaState.READY

            # Same mid-await race check for _get_upstream_api_key.
            key_task = asyncio.create_task(router._get_upstream_api_key(dep))
            await asyncio.wait_for(key_entered.wait(), timeout=2.0)
            router.invalidate_deployment(dep.id)
            key_release.set()
            opened = await key_task
            assert opened == key_v1
            assert dep.id not in router._opened_key_cache
        finally:
            await router.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 7. assistant_knowledge lazy JSON catalog loading
# ---------------------------------------------------------------------------


def test_assistant_knowledge_lazy_loads_catalogs_not_on_import() -> None:
    probe = (
        "import eyvan.assistant_knowledge as ak; "
        "import eyvan.server.api.app; "
        "assert ak.is_catalog_loaded() is False, 'catalog loaded eagerly on import'; "
        "trainers = ak.list_trainers(); "
        "assert len(trainers) > 0; "
        "assert ak.is_catalog_loaded() is True; "
        "ak.clear_catalog_cache(); "
        "assert ak.is_catalog_loaded() is False"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, f"lazy catalog probe failed:\n{completed.stderr}"


# ---------------------------------------------------------------------------
# 8. CollaborationStore bounded SQLite read-connection pool & clean teardown
# ---------------------------------------------------------------------------


def test_collaboration_store_bounded_read_pool_and_clean_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connect_calls = 0
    real_connect = sqlite3.connect

    def _counting_connect(*args: tp.Any, **kwargs: tp.Any) -> sqlite3.Connection:
        nonlocal connect_calls
        connect_calls += 1
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", _counting_connect)

    db_path = tmp_path / "collaboration.sqlite3"
    store = CollaborationStore(db_path, max_read_connections=3)
    try:
        assert store.max_read_connections == 3
        exp = store.create_experiment(
            org_id="acme",
            project_id="research",
            name="Phase 1 Pool Experiment",
            owner="alice",
        )
        store.upsert_run_overlay(
            org_id="acme",
            project_id="research",
            run_id="run-1",
            updated_by="alice",
            visibility="team",
            experiment_id=exp["id"],
        )
        store.create_note(
            org_id="acme",
            project_id="research",
            target_type="experiment",
            target_id=exp["id"],
            author="alice",
            body="pool concurrency note",
        )

        # Verify read connections enforce PRAGMA query_only = ON.
        with store._read_connection() as rconn:
            query_only = rconn.execute("PRAGMA query_only").fetchone()[0]
            assert int(query_only) == 1

        # Hammer with 12 threads x 15 reads (180+ reads) + concurrent writes.
        errors: list[BaseException] = []

        def _reader(worker_idx: int) -> None:
            try:
                for _ in range(15):
                    exps = store.list_experiments(org_id="acme", project_id="research")
                    assert any(e["id"] == exp["id"] for e in exps)
                    notes = store.list_notes(
                        org_id="acme",
                        project_id="research",
                        target_type="experiment",
                        target_id=exp["id"],
                    )
                    assert len(notes) >= 1
                    ov = store.get_run_overlay(org_id="acme", project_id="research", run_id="run-1")
                    assert ov is not None
                if worker_idx % 4 == 0:
                    store.create_note(
                        org_id="acme",
                        project_id="research",
                        target_type="experiment",
                        target_id=exp["id"],
                        author=f"worker-{worker_idx}",
                        body="concurrent write",
                    )
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_reader, args=(i,)) for i in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert not errors, f"concurrent collaboration pool errors: {errors}"
        # At most 1 persistent writer + 3 pooled readers = 4 SQLite connections opened across 500+ ops!
        assert connect_calls <= 4, f"expected bounded pool (<=4 connects), got {connect_calls}"
        assert store.open_connection_count <= 4
    finally:
        store.close()

    # Clean teardown: zero leaked connections, and idempotent second close().
    assert store.open_connection_count == 0
    store.close()
    assert store.open_connection_count == 0

    # Context manager protocol also closes cleanly.
    with CollaborationStore(db_path, max_read_connections=2) as scoped:
        assert scoped.list_experiments(org_id="acme", project_id="research")
        assert scoped.open_connection_count <= 3
    assert scoped.open_connection_count == 0


async def test_sqlite_write_lock_is_task_reentrant_while_serializing_concurrent_tasks(tmp_path: Path) -> None:
    """Nested same-task SQLite transactions must not self-deadlock while sibling tasks serialize."""

    db_path = tmp_path / "reentrant.sqlite3"
    engine = create_sqlite_async_engine(db_path)
    try:
        await create_schema(engine)
        repo = SqlAlchemyRepository(engine)

        # 1. Nested transaction on the same task completes without deadlock.
        async with repo.transaction() as outer_tx:
            assert await outer_tx.list_cells() == []
            async with repo.transaction() as inner_tx:
                await inner_tx.put_organization(OrganizationRecord(id="org-nested", owner="alice", created_by="alice"))

        # 2. Distinct concurrent tasks serialize cleanly under the write lock.
        events: list[str] = []
        entered_first = asyncio.Event()
        release_first = asyncio.Event()

        async def _holder() -> None:
            async with repo.transaction():
                events.append("holder-enter")
                entered_first.set()
                await release_first.wait()
                events.append("holder-exit")

        async def _waiter() -> None:
            await entered_first.wait()
            async with repo.transaction():
                events.append("waiter-enter")

        t1 = asyncio.create_task(_holder())
        t2 = asyncio.create_task(_waiter())
        await entered_first.wait()
        await asyncio.sleep(0.02)
        assert events == ["holder-enter"]
        release_first.set()
        await asyncio.gather(t1, t2)
        assert events == ["holder-enter", "holder-exit", "waiter-enter"]
    finally:
        await engine.dispose()
