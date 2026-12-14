# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Atomic one-time migration from legacy local JSON state to SQLite WAL."""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import secrets
import stat
import typing as tp
from contextlib import asynccontextmanager
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import event, func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from eyvan.server.persistence.base import ensure_private_dir
from eyvan.server.persistence.local import LocalControlPlaneLease, LocalControlPlaneStore
from eyvan.server.persistence.sqlalchemy import (
    _TABLE_SPECS,
    SCHEMA_REVISION,
    SqlAlchemyRepository,
    SqlAlchemySession,
    _build_insert_stmt,
    create_schema,
    create_sqlite_async_engine,
)
from eyvan.server.persistence.sqlalchemy_models import AuditEventRow, IdempotencyRow, ProgressReportRow
from eyvan.server.persistence.state import ControlPlaneState

logger = logging.getLogger(__name__)

_SQLITE_SUFFIXES: tp.Final[frozenset[str]] = frozenset({".sqlite3", ".sqlite", ".db"})
MIGRATED_JSON_BACKUP_SUFFIX: tp.Final[str] = ".migrated.bak"

_COUNT_TABLES: tp.Final[tuple[tuple[str, tp.Any], ...]] = (
    *((spec.state_attr, spec.row_model) for spec in _TABLE_SPECS.values() if spec.state_attr is not None),
    ("progress_reports", ProgressReportRow),
    ("idempotency", IdempotencyRow),
    ("events", AuditEventRow),
)
_MIGRATED_STATE_FIELDS: tp.Final[frozenset[str]] = frozenset(name for name, _ in _COUNT_TABLES) | {
    "next_event_sequence",
    "revision",
}


class SqliteMigrationError(RuntimeError):
    """Raised when migrating legacy local JSON state into SQLite WAL fails verification."""


@dataclass(frozen=True, slots=True)
class SqliteMigrationResult:
    """Outcome and verification receipt of one JSON-to-SQLite migration attempt."""

    migrated: bool
    sqlite_path: Path
    legacy_json_path: Path
    backup_path: Path | None
    source_revision: int
    schema_revision: str
    collection_counts: dict[str, int]


def resolve_local_sqlite_paths(local_state_path: Path | str) -> tuple[Path, Path]:
    """Map a configured ``local_state_path`` to ``(sqlite_path, legacy_json_path)``."""

    expanded = Path(local_state_path).expanduser()
    if expanded.suffix.lower() in _SQLITE_SUFFIXES:
        return expanded, expanded.with_suffix(".json")
    return expanded.with_suffix(".sqlite3"), expanded


def _expected_collection_counts(state: ControlPlaneState) -> dict[str, int]:
    declared = {item.name for item in fields(ControlPlaneState)}
    missing = declared - _MIGRATED_STATE_FIELDS
    if missing:
        raise SqliteMigrationError(f"ControlPlaneState defines unmigrated durable fields: {', '.join(sorted(missing))}")
    return {
        name: (
            sum(len(by_rank) for by_rank in state.progress_reports.values())
            if name == "progress_reports"
            else len(getattr(state, name))
        )
        for name, _ in _COUNT_TABLES
    }


def _migration_backup_path(json_path: Path) -> Path:
    """Return a non-clobbering ``.migrated.bak`` path alongside ``json_path``."""

    candidate = json_path.with_name(json_path.name + MIGRATED_JSON_BACKUP_SUFFIX)
    if not candidate.exists():
        return candidate
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    numbered = json_path.with_name(f"{json_path.name}.{stamp}{MIGRATED_JSON_BACKUP_SUFFIX}")
    if not numbered.exists():
        return numbered
    return json_path.with_name(f"{json_path.name}.{stamp}.{secrets.token_hex(4)}{MIGRATED_JSON_BACKUP_SUFFIX}")


def _fsync_file(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise OSError(errno.ENOTDIR, "migration target parent is not a directory", directory)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _enforce_owner_only_sqlite_files(sqlite_path: Path) -> None:
    """Keep the local SQLite database and its WAL/SHM sidecars owner-only (0600)."""

    for suffix in ("", "-wal", "-shm"):
        try:
            os.chmod(Path(f"{sqlite_path}{suffix}"), 0o600)
        except OSError:
            continue


def _cleanup_sqlite_artifacts(sqlite_path: Path) -> None:
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(f"{sqlite_path}{suffix}").unlink(missing_ok=True)


def _noop_result(target: Path, source: Path) -> SqliteMigrationResult:
    return SqliteMigrationResult(
        migrated=False,
        sqlite_path=target,
        legacy_json_path=source,
        backup_path=None,
        source_revision=0,
        schema_revision=SCHEMA_REVISION,
        collection_counts={},
    )


async def _populate_state_in_tx(tx: SqlAlchemySession, state: ControlPlaneState) -> None:
    for spec in _TABLE_SPECS.values():
        if spec.state_attr is not None:
            for record in getattr(state, spec.state_attr).values():
                await tx._put(spec.name, record)
    for workload_id, by_rank in state.progress_reports.items():
        for report in by_rank.values():
            await tx.put_progress_report(workload_id, report)
    await tx.flush()
    dialect = tx._fast_dialect or "sqlite"
    if state.idempotency:
        idem_rows = [
            {
                "scope": idem.scope,
                "operation": idem.operation,
                "key": idem.key,
                "created_at": idem.created_at,
                "data": idem.model_dump_json(),
            }
            for idem in state.idempotency.values()
        ]
        await tx.session.execute(_build_insert_stmt(IdempotencyRow.__table__, dialect, exclude_cols=("id",)), idem_rows)
    # Preserve exact event sequences (including retention gaps) so cursors stay valid.
    if state.events:
        event_rows = [
            {
                "sequence": ev.sequence,
                "id": ev.id,
                "org_id": ev.org_id,
                "project_id": ev.project_id,
                "entity_type": ev.entity_type,
                "entity_id": ev.entity_id,
                "occurred_at": ev.timestamp,
                "data": ev.model_dump_json(),
            }
            for ev in sorted(state.events, key=lambda item: item.sequence)
        ]
        await tx.session.execute(_build_insert_stmt(AuditEventRow.__table__, dialect), event_rows)


async def _verify_migrated_database(
    engine: AsyncEngine,
    *,
    expected_counts: dict[str, int],
    state: ControlPlaneState,
) -> dict[str, int]:
    actual_counts: dict[str, int] = {}
    async with engine.connect() as conn:
        stamped = await SqlAlchemyRepository._stamped_revision(conn)
        if stamped != SCHEMA_REVISION:
            raise SqliteMigrationError(
                f"migrated SQLite schema revision {stamped!r} does not match expected {SCHEMA_REVISION!r}"
            )
        schema_rev = (await conn.execute(text("SELECT revision FROM schema_revisions LIMIT 1"))).scalar_one_or_none()
        if schema_rev != SCHEMA_REVISION:
            raise SqliteMigrationError(
                f"migrated SQLite schema_revisions stamp {schema_rev!r} does not match {SCHEMA_REVISION!r}"
            )
        for name, row_model in _COUNT_TABLES:
            count = int((await conn.execute(select(func.count()).select_from(row_model))).scalar_one())
            actual_counts[name] = count
            if count != expected_counts[name]:
                raise SqliteMigrationError(
                    f"migrated SQLite collection {name!r} count mismatch: expected {expected_counts[name]}, got {count}"
                )
        if state.events:
            expected_max_seq = max(item.sequence for item in state.events)
            actual_max_seq = int((await conn.execute(select(func.max(AuditEventRow.sequence)))).scalar_one() or 0)
            if actual_max_seq != expected_max_seq:
                raise SqliteMigrationError(
                    f"migrated SQLite audit max sequence mismatch: expected {expected_max_seq}, got {actual_max_seq}"
                )
    return actual_counts


async def migrate_local_json_to_sqlite(json_path: Path | str, sqlite_path: Path | str) -> SqliteMigrationResult:
    """Atomically migrate a legacy local JSON store into SQLite WAL if not already migrated."""

    source = Path(json_path).expanduser()
    target = Path(sqlite_path).expanduser()
    if target.exists() or not source.exists():
        return _noop_result(target, source)

    lease = LocalControlPlaneLease(source)
    lease.acquire()
    temp_path: Path | None = None
    temp_engine: AsyncEngine | None = None
    try:
        if target.exists() or not source.exists():
            return _noop_result(target, source)
        state = LocalControlPlaneStore(source).load()
        if state.revision < 0:
            raise SqliteMigrationError(f"legacy local JSON state has invalid negative revision {state.revision}")
        expected_counts = _expected_collection_counts(state)

        ensure_private_dir(target.parent)

        temp_path = target.with_name(f".{target.name}.{secrets.token_hex(8)}.tmp")
        fd = os.open(temp_path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        os.close(fd)

        temp_engine = create_sqlite_async_engine(temp_path, use_null_pool=True)
        await create_schema(temp_engine)
        sessions = async_sessionmaker(temp_engine, expire_on_commit=False)
        async with sessions.begin() as sa_session:
            await _populate_state_in_tx(
                SqlAlchemySession(sa_session, dialect_name="sqlite", batch_puts=True),  # type: ignore[abstract]
                state,
            )

        actual_counts = await _verify_migrated_database(temp_engine, expected_counts=expected_counts, state=state)

        async with temp_engine.connect() as conn:
            await conn.execute(text("PRAGMA wal_checkpoint(TRUNCATE)"))
            await conn.execute(text("PRAGMA journal_mode = DELETE"))
        await temp_engine.dispose()
        temp_engine = None
        for sidecar in ("-wal", "-shm", "-journal"):
            Path(f"{temp_path}{sidecar}").unlink(missing_ok=True)

        os.chmod(temp_path, 0o600)
        _fsync_file(temp_path)
        os.replace(temp_path, target)
        temp_path = None

        backup_path = _migration_backup_path(source)
        os.replace(source, backup_path)
        try:
            os.chmod(backup_path, 0o600)
        except OSError:
            pass
        _fsync_directory(target.parent)

        logger.info(
            "Migrated legacy local Eyvan control-plane JSON (%s, revision=%d, %d rows) to SQLite WAL (%s); "
            "backup preserved at %s",
            source,
            state.revision,
            sum(actual_counts.values()),
            target,
            backup_path,
        )
        return SqliteMigrationResult(
            migrated=True,
            sqlite_path=target,
            legacy_json_path=source,
            backup_path=backup_path,
            source_revision=state.revision,
            schema_revision=SCHEMA_REVISION,
            collection_counts=actual_counts,
        )
    except BaseException:
        if temp_engine is not None:
            await temp_engine.dispose()
        if temp_path is not None:
            _cleanup_sqlite_artifacts(temp_path)
        raise
    finally:
        lease.release()


class LocalSqliteRepository(SqlAlchemyRepository):
    """Single-host SQLite WAL repository with one-time legacy JSON migration."""

    def __init__(
        self,
        local_state_path: Path | str,
        *,
        engine: AsyncEngine | None = None,
        owns_engine: bool | None = None,
    ) -> None:
        self.sqlite_path, self.legacy_json_path = resolve_local_sqlite_paths(local_state_path)
        resolved_engine = engine if engine is not None else create_sqlite_async_engine(self.sqlite_path)
        super().__init__(resolved_engine)
        self._owns_engine = (engine is None) if owns_engine is None else owns_engine
        self._initialized = False
        self._init_lock = asyncio.Lock()
        self._committed_revision = 0
        self._commit_condition = asyncio.Condition()
        self.last_migration: SqliteMigrationResult | None = None

    @property
    def committed_revision(self) -> int:
        """Monotonic in-process commit counter used by the controller idle backoff."""

        return self._committed_revision

    async def wait_for_commit(self, after_revision: int, *, timeout: float) -> bool:
        """Wait until an in-process write transaction advances ``committed_revision``."""

        if self._committed_revision != after_revision:
            return True
        try:
            async with self._commit_condition:
                await asyncio.wait_for(
                    self._commit_condition.wait_for(lambda: self._committed_revision != after_revision),
                    timeout=timeout,
                )
        except TimeoutError:
            return False
        return True

    async def open(self) -> None:
        """Migrate legacy JSON if present, bootstrap schema if fresh, and verify revision."""

        async with self._init_lock:
            if not self._initialized:
                if self.legacy_json_path.exists() and not self.sqlite_path.exists():
                    self.last_migration = await migrate_local_json_to_sqlite(self.legacy_json_path, self.sqlite_path)
                ensure_private_dir(self.sqlite_path.parent)
                async with self.engine.connect() as conn:
                    stamped = await self._stamped_revision(conn)
                if stamped is None:
                    await create_schema(self.engine)
                _enforce_owner_only_sqlite_files(self.sqlite_path)
                await super().open()
                self._initialized = True
                return
        await super().open()

    @asynccontextmanager
    async def snapshot(self) -> tp.AsyncIterator[SqlAlchemySession]:
        """Yield a lock-free concurrent SQLite WAL read snapshot."""

        if not self._initialized:
            await self.open()
        async with self._sessions() as session:
            try:
                yield SqlAlchemySession(  # type: ignore[abstract]
                    session, dialect_name=self._dialect_name, decode_cache=self._decode_cache
                )
            finally:
                await session.rollback()

    @asynccontextmanager
    async def transaction(self) -> tp.AsyncIterator[SqlAlchemySession]:
        """Run one serialized SQLite WAL transaction and wake idle waiters on writes."""

        if not self._initialized:
            await self.open()
        wrote = False
        async with super().transaction() as tx:
            sync_session = tx.session.sync_session

            def _mark_dirty(sess: tp.Any, _flush_context: tp.Any, _instances: tp.Any) -> None:
                nonlocal wrote
                if sess.new or sess.dirty or sess.deleted:
                    wrote = True

            event.listen(sync_session, "before_flush", _mark_dirty)
            try:
                yield tx
                if tx._wrote or sync_session.new or sync_session.dirty or sync_session.deleted:
                    wrote = True
            finally:
                event.remove(sync_session, "before_flush", _mark_dirty)
        if wrote:
            self._committed_revision += 1
            async with self._commit_condition:
                self._commit_condition.notify_all()

    async def close(self) -> None:
        """Clear decode cache and dispose owned engine if configured."""

        await super().close()
        if self._owns_engine:
            await self.engine.dispose()
            self._initialized = False
        return None


__all__ = (
    "MIGRATED_JSON_BACKUP_SUFFIX",
    "LocalSqliteRepository",
    "SqliteMigrationError",
    "SqliteMigrationResult",
    "migrate_local_json_to_sqlite",
    "resolve_local_sqlite_paths",
)
