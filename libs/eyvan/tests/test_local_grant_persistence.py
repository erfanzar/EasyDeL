# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Local quota and priority grants: record boundaries and durable repository parity."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from alembic import command
from pydantic import ValidationError
from sqlalchemy import create_engine, inspect
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import create_async_engine

from eyvan.records import LocalGrantRecord
from eyvan.server.persistence.base import CRUD_DEFS, Repository
from eyvan.server.persistence.local import LocalControlPlaneSchemaError, LocalControlPlaneStore, LocalJsonRepository
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.persistence.migrate import build_alembic_config
from eyvan.server.persistence.sqlalchemy import (
    _TABLE_SPECS,
    SCHEMA_REVISION,
    SqlAlchemyRepository,
    _build_get_stmt,
    create_schema,
)
from eyvan.server.persistence.sqlite_migration import LocalSqliteRepository

pytestmark = pytest.mark.fast

START = datetime(2026, 6, 1, tzinfo=UTC)
END = START + timedelta(days=7)


def _grant(**changes: object) -> LocalGrantRecord:
    return LocalGrantRecord.model_validate(
        {
            "id": "local_0123456789abcdef",
            "subject": "alice",
            "org_id": "org-a",
            "project_id": "proj-a",
            "issuer": "admin",
            "fleet": "training",
            "shape": "v6e-8",
            "priority_ceiling": 0,
            "reason": "temporary capacity",
            "starts_at": START,
            "expires_at": END,
            **changes,
        }
    )


def test_local_grant_boundaries_and_revocation() -> None:
    grant = _grant()
    assert grant.revision == 1 and grant.tpu_quota_delta == 0
    assert grant.created_at.utcoffset() == timedelta(0)
    assert not grant.active_at(START - timedelta(microseconds=1))
    assert grant.active_at(START)
    assert grant.active_at(END - timedelta(microseconds=1))
    assert not grant.active_at(END)
    with pytest.raises(ValueError):
        grant.active_at(START.replace(tzinfo=None))
    assert not _grant(revoked_at=START, revoked_by="admin").active_at(START)
    assert _grant(priority_ceiling=1000, reason="a" * 256).active_at(START)
    assert _grant(priority_ceiling=None, tpu_quota_delta=1_000_000).active_at(START)


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "local_0123456789abcdeF"},
        {"id": "local_0123456789abcde"},
        {"subject": "Alice"},
        {"issuer": " "},
        {"reason": " \t"},
        {"reason": "x" * 257},
        {"priority_ceiling": None},
        {"priority_ceiling": -1},
        {"priority_ceiling": 1001},
        {"priority_ceiling": False},
        {"tpu_quota_delta": -1},
        {"tpu_quota_delta": 1_000_001},
        {"tpu_quota_delta": True},
        {"expires_at": START},
        {"expires_at": START - timedelta(seconds=1)},
        {"expires_at": END + timedelta(microseconds=1)},
        {"starts_at": START.replace(tzinfo=None)},
        {"expires_at": END.replace(tzinfo=None)},
        {"created_at": START.replace(tzinfo=None)},
        {"revoked_at": START.replace(tzinfo=None), "revoked_by": "admin"},
        {"revoked_by": "admin"},
        {"revoked_at": START},
        {"revoked_at": START, "revoked_by": " "},
        {"revision": 0},
    ],
)
def test_invalid_local_grant(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _grant(**changes)


async def _exercise_grants(repo: Repository) -> LocalGrantRecord:
    grant = _grant(created_at=START)
    other_user = _grant(id="local_1000000000000000", subject="bob", created_at=START)
    other_org = _grant(id="local_2000000000000000", org_id="org-b", created_at=START)
    earlier = (START - timedelta(hours=1)).astimezone(timezone(timedelta(hours=2)))
    other_project = _grant(id="local_3000000000000000", project_id="proj-b", created_at=earlier)
    async with repo.transaction() as tx:
        assert await tx.get_local_grant(grant_id=grant.id) is None
        assert await tx.list_local_grants() == []
        for item in (other_org, other_user, other_project, grant):
            await tx.put_local_grant(grant=item)
        assert await tx.get_local_grant(grant.id) == grant
    async with repo.transaction() as tx:
        assert await tx.list_local_grants() == [other_project, grant, other_user, other_org]
        assert await tx.list_local_grants(subject="alice") == [other_project, grant, other_org]
        assert await tx.list_local_grants(org_id="org-a") == [other_project, grant, other_user]
        assert await tx.list_local_grants(project_id="proj-a") == [grant, other_user, other_org]
        assert await tx.list_local_grants(subject="alice", org_id="org-a", project_id="proj-a") == [grant]
        assert await tx.list_local_grants(subject="bob", org_id="org-b") == []
        revoked = _grant(created_at=START, revision=2, revoked_at=START, revoked_by="admin")
        await tx.put_local_grant(revoked)
    with pytest.raises(RuntimeError, match="rollback"):
        async with repo.transaction() as tx:
            await tx.put_local_grant(grant)
            raise RuntimeError("rollback")
    async with repo.transaction() as tx:
        assert await tx.get_local_grant(grant.id) == revoked
        assert await tx.list_local_grants(subject="alice", org_id="org-a", project_id="proj-a") == [revoked]
    return revoked


@pytest.mark.asyncio
async def test_local_grants_in_memory() -> None:
    await _exercise_grants(InMemoryRepository())


@pytest.mark.asyncio
async def test_local_grants_snapshot_upgrade_and_reopen(tmp_path: Path) -> None:
    path = tmp_path / "control-plane.json"
    path.write_text(json.dumps({"schema": "eyvan.control-plane", "version": 14, "revision": 3}))
    path.chmod(0o600)
    repo = LocalJsonRepository(path)
    await repo.open()
    try:
        revoked = await _exercise_grants(repo)
    finally:
        await repo.close()
    document = json.loads(path.read_text())
    assert document["version"] == 15
    reopened = LocalJsonRepository(path)
    await reopened.open()
    try:
        async with reopened.transaction() as tx:
            assert await tx.get_local_grant(revoked.id) == revoked
            assert len(await tx.list_local_grants()) == 4
    finally:
        await reopened.close()
    document["local_grants"].append(document["local_grants"][0])
    path.write_text(json.dumps(document))
    with pytest.raises(LocalControlPlaneSchemaError):
        LocalControlPlaneStore(path).load()


@pytest.mark.asyncio
async def test_local_grants_json_to_sqlite(tmp_path: Path) -> None:
    path = tmp_path / "control-plane.json"
    grant = _grant()
    store = LocalControlPlaneStore(path)
    state = store.load()
    store.save(state)
    default = json.loads(path.read_text())
    assert default["version"] == 2 and "local_grants" not in default
    state.local_grants[grant.id] = grant
    store.save(state)
    repo = LocalSqliteRepository(path)
    try:
        await repo.open()
        assert repo.last_migration is not None and repo.last_migration.collection_counts["local_grants"] == 1
        async with repo.transaction() as tx:
            assert await tx.get_local_grant(grant.id) == grant
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_local_grants_sqlite(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'grants.db'}")
    try:
        await create_schema(engine)
        repo = SqlAlchemyRepository(engine)
        await repo.open()
        await _exercise_grants(repo)
    finally:
        await engine.dispose()


def test_local_grant_get_locks_postgres_row() -> None:
    crud = next(item for item in CRUD_DEFS if item.entity == "local_grant")
    spec = _TABLE_SPECS[crud.table]
    statement = _build_get_stmt(spec.row_model.__table__, spec.pk_cols, "postgresql", crud.sql_lock)
    assert "FOR UPDATE" in str(statement.compile(dialect=postgresql.dialect()))


def test_local_grants_migration(tmp_path: Path) -> None:
    path = tmp_path / "migration.db"
    config = build_alembic_config(f"sqlite+aiosqlite:///{path}")
    command.stamp(config, "0027_workload_watches")
    command.upgrade(config, "head")
    engine = create_engine(f"sqlite:///{path}")
    try:
        assert SCHEMA_REVISION == "0029_cell_reservations"
        indexes = inspect(engine).get_indexes("local_grants")
        assert any(index["column_names"][:3] == ["subject", "org_id", "project_id"] for index in indexes)
        command.downgrade(config, "0027_workload_watches")
        assert not inspect(engine).has_table("local_grants")
    finally:
        engine.dispose()
