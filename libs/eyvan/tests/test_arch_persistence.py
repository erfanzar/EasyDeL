# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Targeted architecture, correctness, and zero-leak tests for Eyvan persistence."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from eyvan.records import (
    ArtifactReferenceRecord,
    AuditEvent,
    CellRecord,
    CellState,
    CommandExecution,
    LeaseRecord,
    LeaseState,
    ManagedArtifactRecord,
    ManagedArtifactState,
    OrganizationRecord,
    ProjectRecord,
    ResourceGang,
    ResourceVector,
    Role,
    RoleGrant,
    RoleGrantRecord,
    UserProgressReport,
    UserRecord,
    WorkloadDefinition,
    WorkloadRecord,
    WorkloadState,
    utcnow,
)
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.persistence.local import (
    LOCAL_CONTROL_PLANE_INFERENCE_SCHEMA_VERSION,
    LocalControlPlaneDocument,
    LocalControlPlaneSchemaError,
    LocalControlPlaneStore,
    LocalControlPlaneV11Document,
    LocalControlPlaneV13Document,
    LocalJsonRepository,
)
from eyvan.server.persistence.sqlalchemy import (
    SqlAlchemyRepository,
    SqlAlchemySession,
    _DecodeCache,
    create_schema,
    create_sqlite_async_engine,
)
from eyvan.server.persistence.sqlalchemy_models import ArtifactReferenceRow, ManagedArtifactRow, OrganizationRow
from eyvan.server.persistence.sqlite_migration import LocalSqliteRepository
from eyvan.server.persistence.state import StateSession

pytestmark = pytest.mark.fast


def _make_workload(
    wl_id: str,
    *,
    org_id: str = "org-a",
    project_id: str = "proj-a",
    state: WorkloadState = WorkloadState.PENDING,
    offset_s: int = 0,
) -> WorkloadRecord:
    now = utcnow()
    return WorkloadRecord(
        id=wl_id,
        org_id=org_id,
        project_id=project_id,
        created_by="tester",
        spec=WorkloadDefinition(
            name=f"job-{wl_id}",
            execution=CommandExecution(command=f"python run.py --id={wl_id}"),
            metadata={"env": "bench"},
        ),
        state=state,
        created_at=now + timedelta(seconds=offset_s),
        updated_at=now + timedelta(seconds=offset_s),
    )


def _make_cell(cell_id: str, *, state: CellState = CellState.READY, ip_octet: int = 10) -> CellRecord:
    now = utcnow()
    return CellRecord(
        id=cell_id,
        provider="synthetic",
        region="us-central2",
        state=state,
        capacity={"cpu": 8.0, "memory_gib": 32.0},
        allocatable={"cpu": 8.0, "memory_gib": 32.0},
        endpoint=f"http://192.0.2.{ip_octet}:8443",
        created_at=now,
        updated_at=now,
    )


def _make_lease(lease_id: str, workload_id: str, cell_id: str, *, state: LeaseState = LeaseState.ACTIVE) -> LeaseRecord:
    now = utcnow()
    return LeaseRecord(
        id=lease_id,
        workload_id=workload_id,
        cell_id=cell_id,
        org_id="org-a",
        project_id="proj-a",
        resources=ResourceGang(replicas=1, per_replica=ResourceVector(cpu=2)),
        fencing_token=f"fence-{lease_id}",
        state=state,
        created_at=now,
        updated_at=now,
        expires_at=now + timedelta(hours=1),
    )


async def _open_sqlite_repo(db_path: Path) -> tuple[SqlAlchemyRepository, object]:
    engine = create_sqlite_async_engine(db_path)
    await create_schema(engine)
    repo = SqlAlchemyRepository(engine)
    await repo.open()
    return repo, engine


@pytest.mark.asyncio
async def test_core_raw_json_roundtrip_and_composite_pks(tmp_path: Path) -> None:
    repo, engine = await _open_sqlite_repo(tmp_path / "roundtrip.sqlite3")
    try:
        org = OrganizationRecord(id="org-a", owner="alice", created_by="alice")
        proj = ProjectRecord(org_id="org-a", id="proj-a", owner="alice", created_by="alice")
        cell = _make_cell("cell-1")
        wl = _make_workload("wl-1", state=WorkloadState.RUNNING)
        lease = _make_lease("lease-1", "wl-1", "cell-1")
        grant = RoleGrantRecord(
            subject="alice",
            grant=RoleGrant(role=Role.PROJECT_ADMIN, org_id="org-a", project_id="proj-a"),
            granted_by="admin",
        )
        report = UserProgressReport(rank=0, attempt=1, step=42, message="training")

        async with repo.transaction() as tx:
            await tx.put_organization(org)
            await tx.put_project(proj)
            await tx.put_cell(cell)
            await tx.put_workload(wl)
            await tx.put_lease(lease)
            await tx.put_role_grant(grant)
            await tx.put_progress_report("wl-1", report)

        async with repo.transaction() as tx:
            assert await tx.get_organization("org-a") == org
            assert await tx.get_project("org-a", "proj-a") == proj
            assert await tx.get_cell("cell-1") == cell
            assert await tx.get_workload("wl-1") == wl
            assert await tx.get_lease("lease-1") == lease
            assert await tx.list_role_grants(subject="alice") == [grant]
            assert await tx.list_progress_reports("wl-1") == [report]
            assert await tx.delete_role_grant(grant.key) is True
            assert await tx.delete_role_grant(grant.key) is False
    finally:
        await repo.close()
        await engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_corrupt_row_skipped_without_leaking_payload_and_never_cached(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    repo, engine = await _open_sqlite_repo(tmp_path / "corrupt.sqlite3")
    secret_sentinel = "SYNTHETIC_SECRET_SHOULD_NEVER_LOG_987654"
    try:
        good = _make_workload("wl-good")
        bad = _make_workload("wl-bad")
        async with repo.transaction() as tx:
            await tx.put_organization(OrganizationRecord(id="org-a", owner="alice", created_by="alice"))
            await tx.put_project(ProjectRecord(org_id="org-a", id="proj-a", owner="alice", created_by="alice"))
            await tx.put_workload(good)
            await tx.put_workload(bad)

        corrupt_json = json.dumps({"id": "wl-bad", "state": secret_sentinel, "extra_secret": secret_sentinel})
        async with repo.transaction() as tx:
            await tx.session.execute(
                text("UPDATE workloads SET data = :data WHERE id = 'wl-bad'"), {"data": corrupt_json}
            )

        with caplog.at_level(logging.ERROR):
            async with repo.transaction() as tx:
                items = await tx.list_workloads()

        assert [item.id for item in items] == ["wl-good"]
        assert "wl-bad" in caplog.text
        assert "state" in caplog.text
        assert secret_sentinel not in caplog.text
        assert repo._decode_cache is not None
        assert repo._decode_cache.get(WorkloadRecord, corrupt_json) is None
    finally:
        await repo.close()
        await engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_decode_cache_invalidates_on_out_of_band_sql_update_and_cleans_up_on_close(tmp_path: Path) -> None:
    repo, engine = await _open_sqlite_repo(tmp_path / "cache.sqlite3")
    try:
        wl = _make_workload("wl-cache", state=WorkloadState.PENDING)
        async with repo.transaction() as tx:
            await tx.put_organization(OrganizationRecord(id="org-a", owner="alice", created_by="alice"))
            await tx.put_project(ProjectRecord(org_id="org-a", id="proj-a", owner="alice", created_by="alice"))
            await tx.put_workload(wl)

        async with repo.transaction() as tx:
            first = await tx.get_workload("wl-cache")
            assert first is not None and first.state == WorkloadState.PENDING

        assert repo._decode_cache is not None
        assert len(repo._decode_cache._order) == 1

        # Out-of-band SQL UPDATE mutates the stored JSON bytes directly.
        updated_wl = wl.model_copy(update={"state": WorkloadState.RUNNING})
        async with repo.transaction() as tx:
            await tx.session.execute(
                text("UPDATE workloads SET state = :st, data = :data WHERE id = 'wl-cache'"),
                {"st": WorkloadState.RUNNING.value, "data": updated_wl.model_dump_json()},
            )

        async with repo.transaction() as tx:
            second = await tx.get_workload("wl-cache")
            assert second is not None and second.state == WorkloadState.RUNNING

        await repo.close()
        assert len(repo._decode_cache._order) == 0
        assert repo._decode_cache._by_model == {}
        assert repo._decode_cache._total_bytes == 0
    finally:
        await engine.dispose()  # type: ignore[attr-defined]


def test_decode_cache_enforces_entry_byte_and_item_bounds_under_churn() -> None:
    cache = _DecodeCache(max_entries=16, max_bytes=4096, max_item_bytes=512)
    sample = OrganizationRecord(id="org-0", owner="alice", created_by="alice")

    # Oversized item is never retained.
    big_raw = "x" * 600
    cache.put(OrganizationRecord, big_raw, sample)
    assert cache.get(OrganizationRecord, big_raw) is None
    assert len(cache._order) == 0
    assert cache._total_bytes == 0

    # Churn 200 distinct items and verify strict entry & byte bounds at every step.
    for i in range(200):
        raw = f'{{"id":"org-{i:04d}","pad":"' + ("a" * 180) + '"}'
        cache.put(OrganizationRecord, raw, sample)
        assert len(cache._order) <= 16
        assert cache._total_bytes <= 4096
        total_bucket_entries = sum(len(bucket) for bucket in cache._by_model.values())
        assert total_bucket_entries == len(cache._order)

    cache.clear()
    assert len(cache._order) == 0
    assert cache._by_model == {}
    assert cache._total_bytes == 0


@pytest.mark.asyncio
async def test_batched_puts_coalescing_read_your_writes_and_immediate_unique_flush(tmp_path: Path) -> None:
    repo, engine = await _open_sqlite_repo(tmp_path / "batch.sqlite3")
    try:
        async with repo.transaction() as tx:
            await tx.put_organization(OrganizationRecord(id="org-a", owner="alice", created_by="alice"))
            await tx.put_project(ProjectRecord(org_id="org-a", id="proj-a", owner="alice", created_by="alice"))

            # Coalesce multiple updates to the same PK before flush.
            w0 = _make_workload("wl-1", state=WorkloadState.PENDING)
            w1 = w0.model_copy(update={"state": WorkloadState.RUNNING})
            w2 = w1.model_copy(update={"state": WorkloadState.SUCCEEDED})
            await tx.put_workload(w0)
            await tx.put_workload(w1)
            await tx.put_workload(w2)

            # Read-your-writes flushes buffered puts transparently.
            got = await tx.get_workload("wl-1")
            assert got is not None and got.state == WorkloadState.SUCCEEDED

            # Delete after buffered put removes the row cleanly.
            grant = RoleGrantRecord(
                subject="temp-user",
                grant=RoleGrant(role=Role.PROJECT_VIEWER, org_id="org-a", project_id="proj-a"),
                granted_by="admin",
            )
            await tx.put_role_grant(grant)
            assert await tx.delete_role_grant(grant.key) is True
            assert await tx.list_role_grants(subject="temp-user") == []

            # Prune after buffered put sees the newly buffered deleted cell.
            old_ts = utcnow() - timedelta(hours=2)
            old_cell = _make_cell("cell-old", state=CellState.DELETED, ip_octet=77).model_copy(
                update={"created_at": old_ts, "updated_at": old_ts}
            )
            await tx.put_cell(old_cell)
            pruned = await tx.prune_deleted_cells(before=utcnow() - timedelta(hours=1), limit=10)
            assert pruned == 1

        # Immediate-flush secondary UNIQUE enforcement raises IntegrityError at put_user().
        u1 = UserRecord(subject="user-alice", email="alice@example.com", created_by="admin")
        u2 = UserRecord(subject="user-bob", email="alice@example.com", created_by="admin")
        async with repo.transaction() as tx:
            await tx.put_user(u1)
            with pytest.raises(IntegrityError):
                await tx.put_user(u2)
            await tx.session.rollback()

        # Mixing ORM session.add() with Core list_*() autoflushes ORM writes cleanly.
        org_b = OrganizationRecord(id="org-b", owner="bob", created_by="bob")
        async with repo.transaction() as tx:
            tx.session.add(OrganizationRow(id="org-b", data=org_b.model_dump(mode="json")))
            orgs = await tx.list_organizations()
            assert {item.id for item in orgs} == {"org-a", "org-b"}
    finally:
        await repo.close()
        await engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_local_sqlite_repository_revision_wakeup_snapshot_and_close(tmp_path: Path) -> None:
    repo = LocalSqliteRepository(tmp_path / "local.sqlite3")
    await repo.open()
    try:
        assert repo.committed_revision == 0

        # Read-only transaction does not advance revision.
        async with repo.transaction() as tx:
            assert await tx.list_workloads() == []
        assert repo.committed_revision == 0

        # Rolled-back write transaction does not advance revision.
        with pytest.raises(RuntimeError, match="abort"):
            async with repo.transaction() as tx:
                await tx.put_organization(OrganizationRecord(id="org-a", owner="alice", created_by="alice"))
                raise RuntimeError("abort")
        assert repo.committed_revision == 0

        # Core write advances revision and wakes concurrent waiter.
        waiter = asyncio.create_task(repo.wait_for_commit(0, timeout=2.0))
        await asyncio.sleep(0.01)
        async with repo.transaction() as tx:
            await tx.put_organization(OrganizationRecord(id="org-a", owner="alice", created_by="alice"))
            await tx.put_project(ProjectRecord(org_id="org-a", id="proj-a", owner="alice", created_by="alice"))
            await tx.put_workload(_make_workload("wl-1"))
        assert await waiter is True
        assert repo.committed_revision == 1

        # append_event also advances revision.
        async with repo.transaction() as tx:
            ev = await tx.append_event(
                AuditEvent(
                    id="evt-1",
                    org_id="org-a",
                    project_id="proj-a",
                    actor="tester",
                    action="workload.submit",
                    entity_type="workload",
                    entity_id="wl-1",
                )
            )
            assert ev.sequence == 1
        assert repo.committed_revision == 2

        # Snapshot reads committed state without bumping revision.
        async with repo.snapshot() as snap:
            assert [w.id for w in await snap.list_workloads()] == ["wl-1"]
        assert repo.committed_revision == 2

        # Delete advances revision.
        grant = RoleGrantRecord(
            subject="del-user",
            grant=RoleGrant(role=Role.PROJECT_VIEWER, org_id="org-a", project_id="proj-a"),
            granted_by="admin",
        )
        async with repo.transaction() as tx:
            await tx.put_role_grant(grant)
        assert repo.committed_revision == 3
        async with repo.transaction() as tx:
            assert await tx.delete_role_grant(grant.key) is True
        assert repo.committed_revision == 4
    finally:
        await repo.close()
        assert repo._decode_cache is not None
        assert len(repo._decode_cache._order) == 0


def test_local_schema_table_codec_version_gating_duplicate_check_and_v1_backup(tmp_path: Path) -> None:
    # Lower version refuses newer collection fields (extra="forbid").
    with pytest.raises(ValidationError):
        LocalControlPlaneV11Document.model_validate({"version": 11, "workflows": []})
    with pytest.raises(ValidationError):
        LocalControlPlaneDocument.model_validate({"version": 2, "webhooks": []})

    # Duplicate collection keys rejected by schema validator.
    wl = _make_workload("dup-1")
    with pytest.raises(ValidationError, match="unique IDs"):
        LocalControlPlaneV13Document.model_validate(
            {"version": LOCAL_CONTROL_PLANE_INFERENCE_SCHEMA_VERSION, "workloads": [wl, wl]}
        )

    # v1 upgrade refuses non-owner-only permissions, then creates .v1.bak backup on 0600 file.
    state_path = tmp_path / "control-plane.json"
    v1_payload = json.dumps({"schema": "eyvan.control-plane", "version": 1, "revision": 3}) + "\n"
    state_path.write_text(v1_payload, encoding="utf-8")
    os.chmod(state_path, 0o644)
    with pytest.raises(LocalControlPlaneSchemaError, match="group- or world-readable"):
        LocalControlPlaneStore(state_path).load()
    os.chmod(state_path, 0o600)
    store = LocalControlPlaneStore(state_path)
    loaded = store.load()
    assert loaded.revision == 3
    store.save(loaded)
    backup = state_path.with_name(f"{state_path.name}.v1.bak")
    assert backup.exists()
    assert backup.read_text(encoding="utf-8") == v1_payload

    # Rewriting v1 file with a conflicting backup already on disk must fail closed.
    state_path.write_text(
        json.dumps({"schema": "eyvan.control-plane", "version": 1, "revision": 9}) + "\n",
        encoding="utf-8",
    )
    os.chmod(state_path, 0o600)
    store2 = LocalControlPlaneStore(state_path)
    loaded2 = store2.load()
    with pytest.raises(RuntimeError, match="backup"):
        store2.save(loaded2)


@pytest.mark.asyncio
async def test_sqlalchemy_and_local_json_repository_query_parity(tmp_path: Path) -> None:
    sql_repo, engine = await _open_sqlite_repo(tmp_path / "parity.sqlite3")
    json_repo = LocalJsonRepository(tmp_path / "parity.json")
    await json_repo.open()
    try:
        org = OrganizationRecord(id="org-a", owner="alice", created_by="alice")
        proj = ProjectRecord(org_id="org-a", id="proj-a", owner="alice", created_by="alice")
        cells = [
            _make_cell("cell-1", state=CellState.READY, ip_octet=1),
            _make_cell("cell-2", state=CellState.DRAINING, ip_octet=2),
        ]
        workloads = [
            _make_workload("wl-1", state=WorkloadState.PENDING, offset_s=1),
            _make_workload("wl-2", state=WorkloadState.RUNNING, offset_s=2),
            _make_workload("wl-3", state=WorkloadState.SUCCEEDED, offset_s=3),
        ]
        leases = [
            _make_lease("lease-1", "wl-2", "cell-1", state=LeaseState.ACTIVE),
            _make_lease("lease-2", "wl-3", "cell-2", state=LeaseState.RELEASED),
        ]

        event = AuditEvent(
            id="evt-parity-1",
            org_id="org-a",
            project_id="proj-a",
            actor="tester",
            action="test.parity",
            entity_type="workload",
            entity_id="wl-1",
        )

        for repo in (sql_repo, json_repo):
            async with repo.transaction() as tx:
                await tx.put_organization(org)
                await tx.put_project(proj)
                for c in cells:
                    await tx.put_cell(c)
                for w in workloads:
                    await tx.put_workload(w)
                for ls in leases:
                    await tx.put_lease(ls)
                await tx.append_event(event)

        async with sql_repo.transaction() as stx, json_repo.transaction() as jtx:
            assert await stx.list_workloads() == await jtx.list_workloads()
            assert await stx.list_workloads(state=WorkloadState.RUNNING) == await jtx.list_workloads(
                state=WorkloadState.RUNNING
            )
            assert await stx.list_workloads(
                states=frozenset({WorkloadState.PENDING, WorkloadState.RUNNING})
            ) == await jtx.list_workloads(states=frozenset({WorkloadState.PENDING, WorkloadState.RUNNING}))
            assert await stx.list_cells(state=CellState.READY) == await jtx.list_cells(state=CellState.READY)
            assert await stx.list_leases(workload_id="wl-2", state=LeaseState.ACTIVE) == await jtx.list_leases(
                workload_id="wl-2", state=LeaseState.ACTIVE
            )
            assert await stx.list_events(org_id="org-a") == await jtx.list_events(org_id="org-a")
    finally:
        await sql_repo.close()
        await json_repo.close()
        await engine.dispose()  # type: ignore[attr-defined]


def test_concrete_sessions_implement_every_repository_session_protocol_method() -> None:
    proto_methods = [
        name for name, member in RepositorySession.__dict__.items() if not name.startswith("_") and callable(member)
    ]
    assert len(proto_methods) >= 90
    for session_cls in (SqlAlchemySession, StateSession):
        missing = [
            name for name in proto_methods if getattr(session_cls, name, None) is getattr(RepositorySession, name)
        ]
        assert missing == [], f"{session_cls.__name__} failed to bind RepositorySession methods: {missing}"


def test_records_fast_paths_wire_omission_and_openapi_build() -> None:
    # Legacy CellRecord provider_options.node_count upgrade works alongside modern fast-path payloads.
    legacy = CellRecord.model_validate(
        {
            "id": "cell-legacy",
            "provider": "gcp",
            "provider_project": "example-project",
            "region": "us-central2",
            "zone": "us-central2-b",
            "capacity_backend": "gcp-tpu",
            "accelerator_type": "v4-32",
            "capacity": {"cpu": 8.0, "memory_gib": 32.0, "tpu": 16.0},
            "allocatable": {"cpu": 8.0, "memory_gib": 32.0, "tpu": 16.0},
            "endpoint": "http://192.0.2.42:8443",
            "provider_options": {"node_count": 4, "node_prefix": "tpu-pod"},
        }
    )
    assert legacy.worker_count == 4
    modern = _make_cell("cell-modern", ip_octet=43)
    assert CellRecord.model_validate_json(modern.model_dump_json()) == modern

    # Wire omission for default chip_sharing=False vs explicit chip_sharing=True on CellRecord.
    assert "chip_sharing" not in modern.model_dump(mode="json")
    shared_cell = modern.model_copy(update={"chip_sharing": True})
    assert shared_cell.model_dump(mode="json")["chip_sharing"] is True

    # Defer-built EyvanModel subclasses assemble a complete FastAPI OpenAPI document cleanly.
    from eyvan.config import EyvanSettings, RepositoryBackend
    from eyvan.server.api.app import create_app

    app = create_app(settings=EyvanSettings(repository_backend=RepositoryBackend.MEMORY))
    schema = app.openapi()
    assert len(schema["paths"]) >= 150
    assert len(schema["components"]["schemas"]) >= 200


def test_lazy_init_exports_and_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import eyvan
    from eyvan.config import EyvanSettings, RepositoryBackend

    assert len(eyvan.__all__) > 20
    for symbol in ("EyvanSettings", "CapacityClass", "EyvanClient", "storage_path"):
        assert symbol in eyvan.__all__
        assert getattr(eyvan, symbol) is not None

    monkeypatch.setenv("EYVAN_REPOSITORY_BACKEND", "memory")
    monkeypatch.setenv("EYVAN_AUTH_AUDIT_ENABLED", "true")
    monkeypatch.setenv("EYVAN_RETENTION_BATCH_LIMIT", "250")
    monkeypatch.setenv("EYVAN_SCHEDULER_INTERVAL_S", "3.5")
    settings = EyvanSettings.from_env()
    assert settings.repository_backend is RepositoryBackend.MEMORY
    assert settings.auth_audit_enabled is True
    assert settings.retention_batch_limit == 250
    assert settings.scheduler_interval_s == 3.5


def test_sqlalchemy_metadata_and_table_specs_consistency() -> None:
    from eyvan.server.persistence.sqlalchemy import _TABLE_SPECS
    from eyvan.server.persistence.sqlalchemy_models import Base

    assert len(Base.metadata.tables) == 44
    assert {"workload_watches", "alert_acks", "local_grants", "cell_reservations"} <= Base.metadata.tables.keys()
    for name, spec in _TABLE_SPECS.items():
        assert name in Base.metadata.tables
        tbl = Base.metadata.tables[name]
        assert tuple(c.name for c in tbl.primary_key.columns) == spec.pk_cols
        assert "data" in tbl.c


@pytest.mark.asyncio
async def test_orm_reads_never_see_stale_identity_map_after_core_writes(tmp_path: Path) -> None:
    repo, engine = await _open_sqlite_repo(tmp_path / "orm_staleness.sqlite3")
    now = utcnow()
    uri = "file:///tmp/synthetic-artifacts/model.bin"
    pending = ManagedArtifactRecord(
        org_id="org-a",
        project_id="proj-a",
        uri=uri,
        kind="checkpoint",
        state=ManagedArtifactState.PENDING_UPLOAD,
        record_generation=1,
        size_bytes=0,
        sha256="0" * 64,
        upload_started_at=now,
        quarantine_reason=None,
        created_at=now,
        updated_at=now,
    )
    ref = ArtifactReferenceRecord(
        id="ref-stale-1",
        org_id="org-a",
        project_id="proj-a",
        uri=uri,
        workload_id="wl-1",
        created_at=now,
        released_at=None,
    )
    try:
        async with repo.transaction() as tx:
            await tx.put_managed_artifact(pending)
            await tx.put_artifact_reference(ref)

        # In one transaction: keep live ORM rows in identity_map, mutate via Core put_*, then re-read via ORM.
        async with repo.transaction() as tx:
            live_artifact_row = await tx.session.get(ManagedArtifactRow, ("org-a", "proj-a", uri))
            live_ref_row = (await tx.session.scalars(select(ArtifactReferenceRow))).one()
            assert live_artifact_row is not None and live_ref_row is not None
            assert len(tx.session.sync_session.identity_map) >= 2

            before = await tx.get_managed_artifact("org-a", "proj-a", uri)
            assert before is not None
            assert before.state is ManagedArtifactState.PENDING_UPLOAD
            assert before.record_generation == 1
            active_refs_before = await tx.list_artifact_references(org_id="org-a", project_id="proj-a", active_only=True)
            assert [r.id for r in active_refs_before] == ["ref-stale-1"]

            activated = pending.model_copy(
                update={
                    "state": ManagedArtifactState.ACTIVE,
                    "record_generation": 2,
                    "size_bytes": 4096,
                    "object_version": "v2",
                    "activated_at": now + timedelta(seconds=5),
                    "updated_at": now + timedelta(seconds=5),
                }
            )
            released = ref.model_copy(update={"released_at": now + timedelta(seconds=5)})
            await tx.put_managed_artifact(activated)
            await tx.put_artifact_reference(released)

            after = await tx.get_managed_artifact("org-a", "proj-a", uri)
            assert after is not None
            assert after.state is ManagedArtifactState.ACTIVE
            assert after.record_generation == 2
            assert after.size_bytes == 4096

            listed = await tx.list_managed_artifacts(org_id="org-a", project_id="proj-a")
            assert len(listed) == 1
            assert listed[0].state is ManagedArtifactState.ACTIVE
            assert listed[0].record_generation == 2

            active_refs_after = await tx.list_artifact_references(org_id="org-a", project_id="proj-a", active_only=True)
            assert active_refs_after == []
            assert live_artifact_row.record_generation == 2
    finally:
        await repo.close()
        await engine.dispose()  # type: ignore[attr-defined]


def test_decode_cache_edge_bounds_zero_entries_and_total_bytes() -> None:
    sample = OrganizationRecord(id="org-0", owner="alice", created_by="alice")

    zero_entries = _DecodeCache(max_entries=0, max_bytes=4096, max_item_bytes=512)
    zero_entries.put(OrganizationRecord, '{"id":"org-0"}', sample)
    assert len(zero_entries._order) == 0
    assert zero_entries._total_bytes == 0

    tight_bytes = _DecodeCache(max_entries=10, max_bytes=16, max_item_bytes=128)
    tight_bytes.put(OrganizationRecord, "x" * 32, sample)
    assert len(tight_bytes._order) == 0
    assert tight_bytes._total_bytes == 0


@pytest.mark.asyncio
async def test_bound_crud_methods_accept_protocol_kwargs_and_reject_internal_params(tmp_path: Path) -> None:
    for session_cls in (SqlAlchemySession, StateSession):
        assert inspect.signature(session_cls.put_cell) == inspect.signature(RepositorySession.put_cell)
        assert inspect.signature(session_cls.put_workload) == inspect.signature(RepositorySession.put_workload)
        assert inspect.signature(session_cls.get_workload) == inspect.signature(RepositorySession.get_workload)
        assert inspect.signature(session_cls.get_user_by_email) == inspect.signature(RepositorySession.get_user_by_email)

    sql_repo, engine = await _open_sqlite_repo(tmp_path / "kwargs.sqlite3")
    json_repo = LocalJsonRepository(tmp_path / "kwargs.json")
    await json_repo.open()
    try:
        cell = _make_cell("cell-kw", ip_octet=12)
        wl = _make_workload("wl-kw")
        user = UserRecord(subject="user-kw", email="kw@example.com", created_by="admin")

        for repo in (sql_repo, json_repo):
            async with repo.transaction() as tx:
                await tx.put_cell(cell=cell)
                await tx.put_workload(workload=wl)
                await tx.put_user(user=user)
                assert await tx.get_cell(cell_id="cell-kw") == cell
                assert await tx.get_workload(workload_id="wl-kw") == wl
                assert await tx.get_user_by_email(email="KW@EXAMPLE.COM") == user

                with pytest.raises(TypeError):
                    await tx.put_cell(cell, None)  # type: ignore[call-arg]
                with pytest.raises(TypeError):
                    await tx.put_cell(wrong_name=cell)  # type: ignore[call-arg]
                with pytest.raises(TypeError):
                    await tx.get_workload("wl-kw", _s=None)  # type: ignore[call-arg]
                with pytest.raises(TypeError):
                    await tx.get_user_by_email("kw@example.com", _g=None)  # type: ignore[call-arg]
    finally:
        await sql_repo.close()
        await json_repo.close()
        await engine.dispose()  # type: ignore[attr-defined]
