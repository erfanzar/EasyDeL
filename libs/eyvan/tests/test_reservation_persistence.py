# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Whole-cell reservation validation, transaction parity, and schema evolution."""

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

from eyvan import records as rec
from eyvan.domain.reservations import ReservationStatus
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
END = START + timedelta(hours=1)


def _reservation(**changes: object) -> rec.CellReservationRecord:
    return rec.CellReservationRecord.model_validate(
        {
            "id": "res-a",
            "org_id": "org-a",
            "project_id": "proj-a",
            "owner": "alice",
            "workload_id": "job-a",
            "generation": 2,
            "pool_id": "pool-a",
            "template_fingerprint": "a" * 64,
            "cell_ids": ("cell-b", "cell-a"),
            "starts_at": START,
            "ends_at": END,
            "deadline": END,
            "grace_seconds": 60,
            "created_by": "admin",
            **changes,
        }
    )


def test_reservation_record_defaults_and_domain_status_roundtrip() -> None:
    record = _reservation()
    assert record.revision == 1 and record.status is ReservationStatus.BOOKED
    assert record.cold_start_seconds == 0 and not record.best_effort
    assert record.created_at.utcoffset() == record.updated_at.utcoffset() == timedelta(0)
    for status in ReservationStatus:
        record = _reservation(status=status.value, revision=3, cold_start_seconds=60, best_effort=True)
        restored = rec.CellReservationRecord.model_validate_json(record.model_dump_json())
        assert restored == record
        window = restored.to_window()
        assert window.status is status and window.reservation_id == record.id
        assert window.hold_from == START - timedelta(minutes=1)
        assert window.revision == 3 and window.cell_ids == ("cell-b", "cell-a")


@pytest.mark.parametrize(
    "changes",
    [
        {"id": " "},
        {"org_id": ""},
        {"project_id": " "},
        {"owner": " "},
        {"created_by": " "},
        {"workload_id": ""},
        {"pool_id": " "},
        {"template_fingerprint": ""},
        {"generation": 0},
        {"generation": True},
        {"cell_ids": []},
        {"cell_ids": "cell-a"},
        {"cell_ids": [" "]},
        {"cell_ids": ["a", "a"]},
        {"starts_at": START.replace(tzinfo=None)},
        {"ends_at": END.astimezone(timezone(timedelta(hours=2)))},
        {"deadline": END.replace(tzinfo=None)},
        {"ends_at": START},
        {"deadline": START},
        {"deadline": END + timedelta(microseconds=1)},
        {"grace_seconds": 0},
        {"grace_seconds": True},
        {"cold_start_seconds": -1},
        {"cold_start_seconds": 1},
        {"cold_start_seconds": 10**15, "best_effort": True},
        {"best_effort": 1},
        {"revision": 0},
        {"revision": 1.0},
        {"status": "running"},
        {"created_at": START.replace(tzinfo=None)},
        {"updated_at": END.replace(tzinfo=None)},
    ],
)
def test_invalid_reservation(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _reservation(**changes)


async def _exercise(repo: Repository) -> rec.CellReservationRecord:
    first = _reservation()
    other_job = _reservation(id="res-b", workload_id="job-b")
    earlier = _reservation(id="res-c", pool_id="pool-b", starts_at=START - timedelta(days=1))
    async with repo.transaction() as tx:
        assert await tx.get_cell_reservation(reservation_id=first.id) is None
        assert await tx.list_cell_reservations() == []
        for item in (other_job, earlier, first):
            await tx.put_cell_reservation(record=item)
        assert await tx.get_cell_reservation(first.id) == first
    async with repo.transaction() as tx:
        assert await tx.list_cell_reservations() == [earlier, first, other_job]
        assert await tx.list_cell_reservations(pool_id="pool-a") == [first, other_job]
        assert await tx.list_cell_reservations(workload_id="job-a") == [earlier, first]
        assert await tx.list_cell_reservations(pool_id="pool-a", workload_id="job-a") == [first]
        assert await tx.list_cell_reservations(pool_id="pool-b", workload_id="job-b") == []
        cancelled = _reservation(status="cancelled", revision=2, reason="changed plans", created_at=first.created_at)
        await tx.put_cell_reservation(cancelled)
    with pytest.raises(RuntimeError, match="rollback"):
        async with repo.transaction() as tx:
            await tx.put_cell_reservation(first)
            raise RuntimeError("rollback")
    async with repo.transaction() as tx:
        assert await tx.get_cell_reservation(first.id) == cancelled
        assert await tx.list_cell_reservations(pool_id="pool-a") == [cancelled, other_job]
    return cancelled


@pytest.mark.asyncio
async def test_reservations_in_memory() -> None:
    await _exercise(InMemoryRepository())


@pytest.mark.asyncio
async def test_reservations_snapshot_upgrade_reopen_and_sqlite_import(tmp_path: Path) -> None:
    path = tmp_path / "control-plane.json"
    path.write_text(json.dumps({"schema": "eyvan.control-plane", "version": 15, "revision": 3}))
    path.chmod(0o600)
    repo = LocalJsonRepository(path)
    await repo.open()
    try:
        cancelled = await _exercise(repo)
    finally:
        await repo.close()
    raw = json.loads(path.read_text())
    assert raw["version"] == 16
    assert LocalControlPlaneStore(path).load().cell_reservations[cancelled.id] == cancelled
    rows = raw["cell_reservations"]
    path.write_text(json.dumps({**raw, "cell_reservations": [*rows, rows[0]]}))
    with pytest.raises(LocalControlPlaneSchemaError):
        LocalControlPlaneStore(path).load()
    path.write_text(json.dumps(raw))
    sqlite = LocalSqliteRepository(path)
    try:
        await sqlite.open()
        assert sqlite.last_migration is not None
        assert sqlite.last_migration.collection_counts["cell_reservations"] == 3
        async with sqlite.transaction() as tx:
            assert await tx.get_cell_reservation(cancelled.id) == cancelled
    finally:
        await sqlite.close()


@pytest.mark.asyncio
async def test_reservations_sqlite(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'reservations.db'}")
    try:
        await create_schema(engine)
        repo = SqlAlchemyRepository(engine)
        await repo.open()
        try:
            await _exercise(repo)
        finally:
            await repo.close()
    finally:
        await engine.dispose()


def test_reservation_get_locks_postgres_row() -> None:
    crud = next(item for item in CRUD_DEFS if item.entity == "cell_reservation")
    spec = _TABLE_SPECS[crud.table]
    statement = _build_get_stmt(spec.row_model.__table__, spec.pk_cols, "postgresql", crud.sql_lock)
    assert "FOR UPDATE" in str(statement.compile(dialect=postgresql.dialect()))


def test_reservation_migration(tmp_path: Path) -> None:
    path = tmp_path / "migration.db"
    config = build_alembic_config(f"sqlite+aiosqlite:///{path}")
    command.stamp(config, "0028_local_grants")
    command.upgrade(config, "head")
    engine = create_engine(f"sqlite:///{path}")
    try:
        assert SCHEMA_REVISION == "0029_cell_reservations"
        indexes = inspect(engine).get_indexes("cell_reservations")
        assert {tuple(index["column_names"]) for index in indexes} == {
            ("pool_id", "starts_at", "id"),
            ("workload_id", "starts_at", "id"),
        }
        command.downgrade(config, "0028_local_grants")
        assert not inspect(engine).has_table("cell_reservations")
    finally:
        engine.dispose()
