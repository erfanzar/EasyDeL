# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Async SQLAlchemy/Postgres/SQLite repository implementing Eyvan transactions."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sqlite3
import time
import typing as tp
from collections import deque
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum
from functools import lru_cache
from operator import attrgetter
from pathlib import Path

from pydantic import BaseModel, ValidationError
from sqlalchemy import (
    JSON,
    Connection,
    DateTime,
    Table,
    Text,
    and_,
    bindparam,
    case,
    cast,
    delete,
    event,
    func,
    insert,
    inspect,
    or_,
    select,
    text,
    type_coerce,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import URL
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import aliased
from sqlalchemy.pool import ConnectionPoolEntry, NullPool, PoolProxiedConnection
from sqlalchemy.sql.elements import ColumnElement

from eyvan import records as rec
from eyvan._internal.json_types import JsonObject, model_json
from eyvan.server.persistence import sqlalchemy_models as m
from eyvan.server.persistence.base import (
    SORT_CREATED_ID,
    SORT_UPDATED_ID,
    ArtifactProtectionCounts,
    CrudDef,
    GetByDef,
    LeaseAlreadyExists,
    ListDef,
    ReadOnlyQueryResult,
    ReadOnlyQueryUnsupported,
    RepositorySession,
    SchemaRevisionMismatch,
    TransientRepositoryError,
    bind_crud_methods,
    bind_list_methods,
    ensure_private_dir,
    high_water_pool_cell_ids,
)
from eyvan.server.persistence.sqlalchemy_models import Base
from eyvan.server.service.federation import BudgetGrantRecord, PlanePeerRecord, QuotaGrantRecord

SCHEMA_REVISION = "0029_cell_reservations"
SQLITE_WAL_PRAGMAS: tp.Final[tuple[str, ...]] = (
    "PRAGMA busy_timeout = 30000",
    "PRAGMA journal_mode = WAL",
    "PRAGMA synchronous = NORMAL",
    "PRAGMA foreign_keys = ON",
    "PRAGMA cache_size = -16000",
    "PRAGMA temp_store = MEMORY",
)
logger = logging.getLogger(__name__)
_PRUNABLE_OUTBOX_STATES = frozenset({rec.OutboxState.SUCCEEDED, rec.OutboxState.DISCARDED})
_FAST_DIALECTS: tp.Final[frozenset[str]] = frozenset({"sqlite", "postgresql"})
_Record = tp.TypeVar("_Record", bound=BaseModel)


def __getattr__(name: str) -> tp.Any:
    if hasattr(m, name):
        return getattr(m, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def configure_sqlite_engine(engine: AsyncEngine) -> AsyncEngine:
    """Attach idempotent SQLite WAL and bounded-cache PRAGMAs to ``engine``."""

    if engine.dialect.name != "sqlite" or getattr(engine.sync_engine, "_eyvan_sqlite_wal_configured", False):
        return engine

    # Schema creation may have populated the pool before this listener was attached.
    # Configure each physical connection on first checkout, before any read snapshot
    # can prevent another connection from switching the database to WAL.
    @event.listens_for(engine.sync_engine, "checkout")
    def _apply_sqlite_pragmas(
        dbapi_connection: DBAPIConnection, connection_record: ConnectionPoolEntry, _proxy: PoolProxiedConnection
    ) -> None:
        if connection_record.info.get("eyvan_sqlite_pragmas"):
            return
        cursor = dbapi_connection.cursor()
        try:
            for pragma in SQLITE_WAL_PRAGMAS:
                cursor.execute(pragma)
        finally:
            cursor.close()
        connection_record.info["eyvan_sqlite_pragmas"] = True

    engine.sync_engine._eyvan_sqlite_wal_configured = True  # type: ignore[attr-defined]
    return engine


def create_sqlite_async_engine(
    db_path: Path | str, *, use_null_pool: bool = False, pool_size: int = 4, max_overflow: int = 4
) -> AsyncEngine:
    """Build a WAL-tuned ``sqlite+aiosqlite`` async engine with bounded memory."""

    if str(db_path) == ":memory:":
        return configure_sqlite_engine(
            create_async_engine("sqlite+aiosqlite:///:memory:", connect_args={"timeout": 30.0})
        )
    resolved = Path(db_path).expanduser()
    ensure_private_dir(resolved.parent)
    kwargs: dict[str, tp.Any] = {"connect_args": {"timeout": 30.0}}
    if use_null_pool:
        kwargs["poolclass"] = NullPool
    else:
        kwargs.update(pool_size=max(1, int(pool_size)), max_overflow=max(0, int(max_overflow)), pool_recycle=300)
    return configure_sqlite_engine(create_async_engine(URL.create("sqlite+aiosqlite", database=str(resolved)), **kwargs))


def _transaction_sqlstate(error: BaseException | None) -> str | None:
    sqlstate = getattr(error, "sqlstate", None)
    return sqlstate if isinstance(sqlstate, str) else getattr(error, "pgcode", None)


def _managed_artifact_row_matches(row: m.ManagedArtifactRow, record: rec.ManagedArtifactRecord) -> bool:
    return (
        (record.org_id, record.project_id, record.uri) == (row.org_id, row.project_id, row.uri)
        and row.kind == record.kind
        and row.state == record.state.value
        and row.record_generation == record.record_generation
        and row.object_version == record.object_version
        and row.size_bytes == record.size_bytes
    )


def _validation_fields(model: type[BaseModel], error: ValidationError) -> list[str]:
    """Expose only declared top-level fields, never input, custom messages or keys."""

    return sorted(
        {
            "<record>"
            if not detail["loc"]
            else (str(detail["loc"][0]) if detail["loc"][0] in model.model_fields else "<extra>")
            for detail in error.errors(include_input=False, include_context=False, include_url=False)
        }
    )


def _decode_managed_artifact_rows(rows: tp.Iterable[m.ManagedArtifactRow]) -> list[rec.ManagedArtifactRecord]:
    records: list[rec.ManagedArtifactRecord] = []
    for row in rows:
        try:
            record = rec.ManagedArtifactRecord.model_validate(row.data)
        except ValidationError as error:
            logger.error(
                "skipping unreadable managed_artifacts row %r; invalid fields=%s",
                row.uri,
                _validation_fields(rec.ManagedArtifactRecord, error),
            )
            continue
        if not _managed_artifact_row_matches(row, record):
            logger.error("skipping managed_artifacts row %r with mismatched typed lifecycle", row.uri)
            continue
        records.append(record)
    return records


def _claimable_outbox_clause(now: datetime) -> ColumnElement[bool]:
    ready = m.OutboxRow.state.in_((rec.OutboxState.PENDING.value, rec.OutboxState.FAILED.value))
    abandoned = and_(m.OutboxRow.state == rec.OutboxState.PROCESSING.value, m.OutboxRow.claimed_until <= now)
    in_flight = aliased(m.OutboxRow)
    live_same_aggregate = (
        select(in_flight.id)
        .where(
            in_flight.state == rec.OutboxState.PROCESSING.value,
            in_flight.claimed_until > now,
            in_flight.data["aggregate_type"].as_string() == m.OutboxRow.data["aggregate_type"].as_string(),
            in_flight.data["aggregate_id"].as_string() == m.OutboxRow.data["aggregate_id"].as_string(),
        )
        .exists()
    )
    return and_(m.OutboxRow.available_at <= now, or_(ready, abandoned), ~live_same_aggregate)


class _DecodeCache:
    """Bounded byte-exact memoization of pure ``model.model_validate_json(raw)``."""

    __slots__ = ("_by_model", "_max_bytes", "_max_entries", "_max_item_bytes", "_order", "_total_bytes")

    def __init__(
        self, *, max_entries: int = 32768, max_bytes: int = 48 * 1024 * 1024, max_item_bytes: int = 16384
    ) -> None:
        self._by_model: dict[type[BaseModel], dict[str, BaseModel]] = {}
        self._order: deque[tuple[type[BaseModel], str]] = deque()
        self._max_entries, self._max_bytes, self._max_item_bytes, self._total_bytes = (
            max_entries,
            max_bytes,
            max_item_bytes,
            0,
        )

    def bucket(self, model: type[BaseModel]) -> dict[str, BaseModel]:
        return self._by_model.setdefault(model, {})

    def get(self, model: type[_Record], raw: str) -> _Record | None:
        bucket = self._by_model.get(model)
        return None if bucket is None else bucket.get(raw)  # type: ignore[return-value]

    def put(self, model: type[BaseModel], raw: str, value: BaseModel) -> None:
        size = len(raw)
        if size > self._max_item_bytes or size > self._max_bytes or self._max_entries <= 0:
            return
        bucket = self._by_model.setdefault(model, {})
        if raw in bucket:
            return
        while self._order and (len(self._order) >= self._max_entries or self._total_bytes + size > self._max_bytes):
            old_model, old_raw = self._order.popleft()
            old_bucket = self._by_model.get(old_model)
            if old_bucket is not None and old_bucket.pop(old_raw, None) is not None:
                self._total_bytes -= len(old_raw)
        bucket[raw] = value
        self._order.append((model, raw))
        self._total_bytes += size

    def clear(self) -> None:
        self._by_model.clear()
        self._order.clear()
        self._total_bytes = 0


def _validate_raw(model: type[_Record], raw: tp.Any, cache: _DecodeCache | None = None) -> _Record:
    if type(raw) is str:
        if cache is not None and (cached := cache.get(model, raw)) is not None:
            return cached
        parsed = model.model_validate_json(raw)
        if cache is not None:
            cache.put(model, raw, parsed)
        return parsed
    return model.model_validate_json(raw) if isinstance(raw, (bytes, bytearray)) else model.model_validate(raw)


def _decode_rows(model: type[_Record], rows: tp.Iterable[tp.Any], *, table: str) -> list[_Record]:
    return _decode_items(model, ((getattr(row, "id", "<unknown>"), row.data) for row in rows), table=table, paired=True)


def _decode_items(
    model: type[_Record], items: tp.Iterable[tp.Any], *, table: str, paired: bool, cache: _DecodeCache | None = None
) -> list[_Record]:
    validate_json, validate_obj = model.model_validate_json, model.model_validate
    decoded: list[_Record] = []
    append = decoded.append
    bucket_get = None if cache is None else cache.bucket(model).get
    put = None if cache is None else cache.put
    for entry in items:
        row_id, raw = entry if paired else ("<unknown>", entry)
        if bucket_get is not None and type(raw) is str and (cached := bucket_get(raw)) is not None:
            append(cached)  # type: ignore[arg-type]
            continue
        try:
            parsed = validate_json(raw) if isinstance(raw, (str, bytes, bytearray)) else validate_obj(raw)
        except ValidationError as error:
            logger.error(
                "skipping unreadable %s row %r; invalid fields=%s; it is invisible to this process until repaired",
                table,
                row_id,
                _validation_fields(model, error),
            )
            continue
        if put is not None and type(raw) is str:
            put(model, raw, parsed)
        append(parsed)
    return decoded


def _dump(model: BaseModel) -> JsonObject:
    return model_json(model)


def _composite_key(prefix: str, *parts: str | None) -> str:
    return f"{prefix}_{hashlib.sha256(json.dumps(parts, ensure_ascii=True, separators=(',', ':')).encode()).hexdigest()}"


def _quota_key(org_id: str, project_id: str | None, principal_id: str | None) -> str:
    return _composite_key("quota", org_id, project_id, principal_id)


def _raw_data_expr(col: tp.Any, dialect: str) -> tp.Any:
    return type_coerce(col, Text()) if dialect == "sqlite" else cast(col, Text())


def _data_bind(dialect_name: str) -> tp.Any:
    param = bindparam("data", type_=Text())
    return cast(param, JSON()) if dialect_name == "postgresql" else param


@lru_cache(maxsize=128)
def _build_upsert_stmt(table: Table, dialect_name: str) -> tp.Any:
    pk_names = tuple(col.name for col in table.primary_key.columns)
    values = {
        c.name: _data_bind(dialect_name) if c.name == "data" else bindparam(c.name, type_=c.type) for c in table.columns
    }
    stmt = (pg_insert if dialect_name == "postgresql" else sqlite_insert)(table).values(**values)
    return stmt.on_conflict_do_update(
        index_elements=pk_names, set_={c.name: stmt.excluded[c.name] for c in table.columns if c.name not in pk_names}
    )


@lru_cache(maxsize=64)
def _build_insert_stmt(table: Table, dialect_name: str, exclude_cols: tuple[str, ...] = ()) -> tp.Any:
    excluded = frozenset(exclude_cols)
    values = {
        c.name: _data_bind(dialect_name) if c.name == "data" else bindparam(c.name, type_=c.type)
        for c in table.columns
        if c.name not in excluded
    }
    return insert(table).values(**values)


@lru_cache(maxsize=128)
def _build_get_stmt(table: Table, pk_cols: tuple[str, ...], dialect_name: str, lock: bool) -> tp.Any:
    stmt = select(_raw_data_expr(table.c.data, dialect_name)).where(
        *(table.c[col] == bindparam(col, type_=table.c[col].type) for col in pk_cols)
    )
    return stmt.with_for_update() if lock and dialect_name == "postgresql" else stmt


@lru_cache(maxsize=128)
def _build_delete_pk_stmt(table: Table, pk_cols: tuple[str, ...]) -> tp.Any:
    return delete(table).where(*(table.c[col] == bindparam(col, type_=table.c[col].type) for col in pk_cols))


def _detect_fast_dialect(session: AsyncSession) -> str | None:
    if not isinstance(session, AsyncSession) or type(session).__module__.startswith("unittest.mock"):
        return None
    try:
        dialect = getattr(getattr(session.get_bind(), "dialect", None), "name", None)
    except Exception:
        return None
    return dialect if dialect in _FAST_DIALECTS else None


@dataclass(frozen=True, slots=True)
class _TableSpec:
    name: str
    row_model: type[tp.Any]
    record_model: type[BaseModel]
    pk_cols: tuple[str, ...]
    extract: tp.Callable[[tp.Any], dict[str, tp.Any]]
    immediate_flush: bool = False
    state_attr: str | None = None
    log_id_col: tp.Any = None


_UNSET_ATTR: tp.Final[object] = object()


def _spec(
    row_model: type[tp.Any],
    record_model: type[BaseModel],
    *,
    overrides: dict[str, tp.Callable[[tp.Any], tp.Any]] | None = None,
    custom: tp.Callable[[tp.Any], dict[str, tp.Any]] | None = None,
    flush: bool = False,
    state_attr: str | None | object = _UNSET_ATTR,
) -> _TableSpec:
    table = row_model.__table__
    ov = overrides or {}
    direct_cols = tuple(c.name for c in table.columns if c.name != "data" and c.name not in ov)
    if custom is not None:
        extractor = custom
    else:

        def extractor(r: tp.Any) -> dict[str, tp.Any]:
            out: dict[str, tp.Any] = {}
            for col in direct_cols:
                v = getattr(r, col)
                out[col] = v.value if isinstance(v, Enum) else v
            for col, fn in ov.items():
                out[col] = fn(r)
            return out

    return _TableSpec(
        table.name,
        row_model,
        record_model,
        tuple(c.name for c in table.primary_key.columns),
        extractor,
        flush,
        table.name if state_attr is _UNSET_ATTR else tp.cast(str | None, state_attr),
        table.c.get("id"),
    )


_TABLE_SPECS: tp.Final[dict[str, _TableSpec]] = {
    s.name: s
    for s in (
        _spec(m.WorkloadRow, rec.WorkloadRecord),
        _spec(m.CellRow, rec.CellRecord),
        _spec(m.CapacityPoolRow, rec.CapacityPoolRecord),
        _spec(m.CellReservationRow, rec.CellReservationRecord),
        _spec(m.LeaseRow, rec.LeaseRecord),
        _spec(
            m.PolicyRow, rec.PolicyRecord, overrides={"id": lambda r: _composite_key("policy", r.org_id, r.project_id)}
        ),
        _spec(
            m.QuotaRow, rec.QuotaRecord, overrides={"id": lambda r: _quota_key(r.org_id, r.project_id, r.principal_id)}
        ),
        _spec(
            m.BudgetRow, rec.BudgetRecord, overrides={"id": lambda r: _composite_key("budget", r.org_id, r.project_id)}
        ),
        _spec(m.WebhookRow, rec.WebhookRecord),
        _spec(
            m.RoleGrantRow,
            rec.RoleGrantRecord,
            custom=lambda r: {
                "subject": r.key[0],
                "role": r.key[1],
                "org_id": r.key[2],
                "project_id": r.key[3],
                "expires_at": r.expires_at,
            },
        ),
        _spec(m.LocalGrantRow, rec.LocalGrantRecord, overrides={"created_at": lambda r: r.created_at.astimezone(UTC)}),
        _spec(m.UserRow, rec.UserRecord, flush=True),
        _spec(m.InviteRow, rec.InviteRecord, flush=True),
        _spec(m.ApiTokenRow, rec.ApiTokenRecord, flush=True),
        _spec(m.TeamRequestRow, rec.TeamRequestRecord),
        # SQLite drops offsets when binding DateTime. Keep indexed comparisons
        # in UTC at full precision without wrapping columns in SQL functions.
        _spec(
            m.WorkloadWatchRow,
            rec.WorkloadWatchRecord,
            overrides={
                "expires_at": lambda r: r.expires_at.astimezone(UTC),
                "stopped_at": lambda r: r.stopped_at and r.stopped_at.astimezone(UTC),
                "delivery_due_at": lambda r: r.delivery_due_at and r.delivery_due_at.astimezone(UTC),
            },
        ),
        _spec(m.AlertAcknowledgmentRow, rec.AlertAcknowledgmentRecord),
        _spec(m.AssistantProviderRow, rec.AssistantProviderRecord),
        _spec(m.AssistantConversationRow, rec.AssistantConversationRecord),
        _spec(m.ResearchPlanRow, rec.ResearchPlanRecord),
        _spec(m.WorkflowRow, rec.WorkflowRecord),
        _spec(m.WorkflowRevisionRow, rec.WorkflowRevisionRecord),
        _spec(m.WorkflowLaunchRow, rec.WorkflowLaunchRecord, flush=True),
        _spec(
            m.InferenceDeploymentRow,
            rec.InferenceDeploymentRecord,
            overrides={"model_name": lambda r: r.engine_spec.model},
            flush=True,
        ),
        _spec(m.InferenceReplicaRow, rec.InferenceReplicaRecord),
        _spec(m.InferenceDecisionRow, rec.InferenceDecisionRecord),
        _spec(m.OrganizationRow, rec.OrganizationRecord),
        _spec(m.ProjectRow, rec.ProjectRecord),
        _spec(
            m.ProgressReportRow,
            rec.UserProgressReport,
            custom=lambda p: {"workload_id": p[0], "rank": p[1].rank},
            state_attr=None,
        ),
        _spec(m.WorkloadTopologyRow, rec.WorkloadAttemptTopology),
        _spec(m.CredentialRotationRow, rec.CredentialRotationRecord, overrides={"state": lambda r: str(r.state)}),
        _spec(m.CellStageRow, rec.CellStageRecord),
        _spec(m.ExpansionAdmissionRow, rec.ExpansionAdmissionRecord, flush=True),
        _spec(m.ServiceReplicaHealthRow, rec.ServiceReplicaHealthRecord),
        _spec(m.ServiceDecisionRow, rec.ServiceDecisionRecord),
        _spec(m.PlanePeerRow, PlanePeerRecord),
        _spec(m.BudgetGrantRow, BudgetGrantRecord),
        _spec(m.QuotaGrantRow, QuotaGrantRecord),
        _spec(m.ManagedArtifactRow, rec.ManagedArtifactRecord),
        _spec(m.ArtifactReferenceRow, rec.ArtifactReferenceRecord, flush=True),
        _spec(m.OutboxRow, rec.OutboxRecord),
    )
}


def _sql_time(value: datetime, postgres: bool) -> tp.Any:
    return value if postgres else func.julianday(value)


def _eq_clauses(*pairs: tuple[tp.Any, tp.Any]) -> list[tp.Any]:
    return [col == val for col, val in pairs if val is not None]


def _managed_artifact_lifecycle_exprs(postgres: bool) -> tuple[tp.Any, tp.Any, tp.Any, tp.Any, tp.Any]:
    data = m.ManagedArtifactRow.data
    ts = (lambda v: cast(v, DateTime(timezone=True))) if postgres else func.julianday
    created = ts(data["created_at"].as_string())
    activated = func.coalesce(ts(data["activated_at"].as_string()), created)
    uploaded = func.coalesce(ts(data["upload_started_at"].as_string()), created)
    expiry = ts(data["hold"]["expires_at"].as_string())
    live_ref = (
        select(m.ArtifactReferenceRow.uri)
        .where(
            m.ArtifactReferenceRow.org_id == m.ManagedArtifactRow.org_id,
            m.ArtifactReferenceRow.project_id == m.ManagedArtifactRow.project_id,
            m.ArtifactReferenceRow.uri == m.ManagedArtifactRow.uri,
            m.ArtifactReferenceRow.released_at.is_(None),
        )
        .exists()
    )
    return data, activated, uploaded, expiry, live_ref


def _apply_query_opts(
    stmt: tp.Any, clauses: tp.Sequence[tp.Any], order_by: tp.Sequence[tp.Any], limit: int | None, lock: bool
) -> tp.Any:
    if clauses:
        stmt = stmt.where(*clauses)
    if order_by:
        stmt = stmt.order_by(*order_by)
    if limit is not None:
        stmt = stmt.limit(limit)
    return stmt.with_for_update() if lock else stmt


class SqlAlchemySession(RepositorySession):
    """Repository transaction backed by one SQLAlchemy ``AsyncSession``."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        dialect_name: str | None = None,
        batch_puts: bool = False,
        decode_cache: _DecodeCache | None = None,
    ):
        self.session = session
        self._fast_dialect = dialect_name if dialect_name in _FAST_DIALECTS else _detect_fast_dialect(session)
        self._batch_puts = bool(batch_puts and self._fast_dialect is not None)
        self._decode_cache = decode_cache
        self._pending_puts: dict[str, dict[tuple[tp.Any, ...], dict[str, tp.Any]]] = {}
        self._wrote = False

    def _dialect(self) -> str:
        return self._fast_dialect or str(getattr(getattr(self.session.get_bind(), "dialect", None), "name", ""))

    async def _conn(self) -> AsyncConnection:
        sync = self.session.sync_session
        if sync.new or sync.dirty or sync.deleted:
            await self.session.flush()
        return await self.session.connection()

    def _expire_orm_if_loaded(self) -> None:
        if self.session.sync_session.identity_map:
            self.session.expire_all()

    async def flush(self, *, only: str | None = None) -> None:
        """Flush buffered Core upserts via ``executemany`` before reads or commit."""

        if not self._pending_puts:
            return
        assert self._fast_dialect is not None
        if only is not None:
            keyed = self._pending_puts.pop(only, None)
            batches = [(only, keyed)] if keyed else []
        else:
            batches = list(self._pending_puts.items())
            self._pending_puts = {}
        conn = await self._conn()
        wrote = False
        for spec_name, keyed_rows in batches:
            if keyed_rows:
                rows = list(keyed_rows.values())
                stmt = _build_upsert_stmt(_TABLE_SPECS[spec_name].row_model.__table__, self._fast_dialect)
                await conn.execute(stmt, rows[0] if len(rows) == 1 else rows)
                wrote = True
        if wrote:
            self._expire_orm_if_loaded()

    async def _get_locked(self, model: tp.Any, key: tp.Any) -> tp.Any:
        if self._fast_dialect is not None:
            return await self.session.get(model, key, with_for_update=True, populate_existing=True)
        return await self.session.get(model, key, with_for_update=True)

    @staticmethod
    def _pk_params(spec: _TableSpec, key: tp.Any) -> dict[str, tp.Any]:
        if isinstance(key, dict):
            return key
        return dict(zip(spec.pk_cols, key, strict=True)) if isinstance(key, tuple) else {spec.pk_cols[0]: key}

    async def _get(self, spec_name: str, key: tp.Any, *, lock: bool = True) -> tp.Any:
        await self.flush()
        spec = _TABLE_SPECS[spec_name]
        if self._fast_dialect is None:
            row = await self.session.get(spec.row_model, key, with_for_update=lock)
            return None if row is None else spec.record_model.model_validate(row.data)
        stmt = _build_get_stmt(spec.row_model.__table__, spec.pk_cols, self._fast_dialect, lock)
        conn = await self._conn()
        raw = (await conn.execute(stmt, self._pk_params(spec, key))).scalar_one_or_none()
        return None if raw is None else _validate_raw(spec.record_model, raw, self._decode_cache)

    async def _get_by(self, spec_name: str, *clauses: tp.Any, lock: bool = False, first: bool = False) -> tp.Any:
        await self.flush()
        spec = _TABLE_SPECS[spec_name]
        if self._fast_dialect is None:
            stmt = select(spec.row_model).where(*clauses)
            res = await self.session.scalars(stmt.with_for_update() if lock else stmt)
            row = res.first() if first else res.one_or_none()
            return None if row is None else spec.record_model.model_validate(row.data)
        stmt = select(_raw_data_expr(spec.row_model.__table__.c.data, self._fast_dialect)).where(*clauses)
        conn = await self._conn()
        res = (
            await conn.execute(stmt.with_for_update() if lock and self._fast_dialect == "postgresql" else stmt)
        ).scalars()
        raw = res.first() if first else res.one_or_none()
        return None if raw is None else _validate_raw(spec.record_model, raw, self._decode_cache)

    async def _list(
        self,
        spec_name: str,
        *,
        clauses: tp.Sequence[tp.Any] = (),
        order_by: tp.Sequence[tp.Any] = (),
        limit: int | None = None,
        lock: bool = False,
        post_filter: tp.Callable[[tp.Any], bool] | None = None,
        sort_key: tp.Callable[[tp.Any], tp.Any] | None = None,
        reverse: bool = False,
    ) -> list[tp.Any]:
        await self.flush()
        spec = _TABLE_SPECS[spec_name]
        if self._fast_dialect is None:
            stmt = _apply_query_opts(select(spec.row_model), clauses, order_by, limit, lock)
            items = _decode_rows(spec.record_model, (await self.session.scalars(stmt)).all(), table=spec.name)
        else:
            raw_expr = _raw_data_expr(spec.row_model.__table__.c.data, self._fast_dialect)
            paired = spec.log_id_col is not None
            base_stmt = select(spec.log_id_col, raw_expr) if paired else select(raw_expr)
            conn = await self._conn()
            res = await conn.execute(
                _apply_query_opts(base_stmt, clauses, order_by, limit, lock and self._fast_dialect == "postgresql")
            )
            items = _decode_items(
                spec.record_model,
                res.tuples() if paired else res.scalars(),
                table=spec.name,
                paired=paired,
                cache=self._decode_cache,
            )
        if post_filter is not None:
            items = [item for item in items if post_filter(item)]
        if sort_key is not None:
            items.sort(key=sort_key, reverse=reverse)
        return items

    async def _dispatch_list(
        self, spec: ListDef, eq: dict[str, tp.Any] | None, states: frozenset[tp.Any] | None
    ) -> list[tp.Any]:
        if states is not None and not states:
            return []
        cols = _TABLE_SPECS[spec.table].row_model.__table__.c
        active_eq = [(k, v) for k, v in (eq or {}).items() if v is not None]
        clauses: list[tp.Any] = [cols[k] == (v.value if isinstance(v, Enum) else v) for k, v in active_eq]
        if states is not None:
            clauses.append(cols["state"].in_(sorted(s.value if isinstance(s, Enum) else s for s in states)))
        post: tp.Callable[[tp.Any], bool] | None = (
            (lambda item: all(getattr(item, a) == v for a, v in active_eq) and (states is None or item.state in states))
            if spec.sql_post and (active_eq or states is not None)
            else None
        )
        return await self._list(
            spec.table,
            clauses=clauses,
            order_by=tuple(cols[col] for col in spec.sql_order),
            lock=spec.sql_lock,
            post_filter=post,
            sort_key=spec.sort_key if spec.sql_sort else None,
            reverse=spec.reverse,
        )

    async def _put(self, spec_name: str, record: tp.Any, *, payload_model: BaseModel | None = None) -> None:
        spec = _TABLE_SPECS[spec_name]
        params = spec.extract(record)
        model = record if payload_model is None else payload_model
        if self._fast_dialect is None:
            await self.session.merge(spec.row_model(**params, data=_dump(model)))
            return
        self._wrote = True
        params["data"] = model.model_dump_json()
        if self._batch_puts and not spec.immediate_flush:
            self._pending_puts.setdefault(spec_name, {})[tuple(params[c] for c in spec.pk_cols)] = params
            return
        if spec_name in self._pending_puts:
            await self.flush(only=spec_name)
        conn = await self._conn()
        await conn.execute(_build_upsert_stmt(spec.row_model.__table__, self._fast_dialect), params)
        self._expire_orm_if_loaded()

    async def _delete(self, spec_name: str, key: tp.Any, *, lock: bool = True) -> bool:
        await self.flush()
        spec = _TABLE_SPECS[spec_name]
        if self._fast_dialect is None:
            row = await self.session.get(spec.row_model, key, with_for_update=lock)
            if row is None:
                return False
            await self.session.delete(row)
            return True
        conn = await self._conn()
        res = await conn.execute(
            _build_delete_pk_stmt(spec.row_model.__table__, spec.pk_cols), self._pk_params(spec, key)
        )
        removed = bool(res.rowcount and res.rowcount > 0)
        if removed:
            self._wrote = True
            self._expire_orm_if_loaded()
        return removed

    async def _delete_where(self, row_model: type[tp.Any], *clauses: tp.Any) -> int:
        await self.flush()
        if self._fast_dialect is None:
            rows = (await self.session.scalars(select(row_model).where(*clauses).with_for_update())).all()
            for row in rows:
                await self.session.delete(row)
            return len(rows)
        conn = await self._conn()
        count = int((await conn.execute(delete(row_model).where(*clauses))).rowcount or 0)
        if count > 0:
            self._wrote = True
            self._expire_orm_if_loaded()
        return count

    async def _prune_by_pk(
        self, row_model: type[tp.Any], pk_col: tp.Any, where: tuple[tp.Any, ...], order_by: tp.Any, limit: int
    ) -> int:
        await self.flush()
        if self._fast_dialect is None:
            rows = (await self.session.scalars(select(row_model).where(*where).order_by(order_by).limit(limit))).all()
            for row in rows:
                await self.session.delete(row)
            return len(rows)
        conn = await self._conn()
        ids = list((await conn.execute(select(pk_col).where(*where).order_by(order_by).limit(limit))).scalars().all())
        if not ids:
            return 0
        self._wrote = True
        for offset in range(0, len(ids), 500):
            await conn.execute(delete(row_model).where(pk_col.in_(ids[offset : offset + 500])))
        self._expire_orm_if_loaded()
        return len(ids)

    async def insert_lease(self, lease: rec.LeaseRecord) -> None:
        # A buffered upsert must neither hide an existing ID nor replace a concurrent winner.
        await self.flush(only="leases")
        table = m.LeaseRow.__table__
        params = _TABLE_SPECS["leases"].extract(lease)
        conn = await self._conn()
        if self._fast_dialect is None:
            await conn.execute(insert(table), {**params, "data": _dump(lease)})
        else:
            stmt = (pg_insert if self._fast_dialect == "postgresql" else sqlite_insert)(table)
            stmt = stmt.values(data=_data_bind(self._fast_dialect)).on_conflict_do_nothing(index_elements=[table.c.id])
            result = await conn.execute(stmt, {**params, "data": lease.model_dump_json()})
            if result.rowcount != 1:
                raise LeaseAlreadyExists
        self._wrote = True
        self._expire_orm_if_loaded()

    # --- Custom queries (JSON-path filters, cascades, bounded sequences) ---

    async def list_workloads_created_by(
        self, created_by: str, *, states: frozenset[rec.WorkloadState] | None = None
    ) -> list[rec.WorkloadRecord]:
        if states is not None and not states:
            return []
        clauses: list[tp.Any] = [m.WorkloadRow.data["created_by"].as_string() == created_by]
        if states is not None:
            clauses.append(m.WorkloadRow.state.in_(sorted(item.value for item in states)))
        return await self._list(
            "workloads",
            clauses=clauses,
            post_filter=lambda i: i.created_by == created_by and (states is None or i.state in states),
            sort_key=SORT_CREATED_ID,
        )

    async def list_child_workloads(self, parent_workload_id: str) -> list[rec.WorkloadRecord]:
        return await self._list(
            "workloads",
            clauses=(m.WorkloadRow.data["parent_workload_id"].as_string() == parent_workload_id,),
            order_by=(m.WorkloadRow.id,),
        )

    async def list_cells_for_autoscale_request(self, workload_id: str) -> list[rec.CellRecord]:
        return await self._list(
            "cells",
            clauses=(m.CellRow.data["autoscale_request_workload_id"].as_string() == workload_id,),
            order_by=(m.CellRow.id,),
        )

    async def list_personal_watches(
        self,
        *,
        subject: str,
        org_id: str,
        project_id: str,
        now: datetime,
        workload_id: str | None = None,
        after_id: str | None = None,
        limit: int = 51,
    ) -> list[rec.WorkloadWatchRecord]:
        row = m.WorkloadWatchRow
        clauses = [
            row.subject == subject,
            row.org_id == org_id,
            row.project_id == project_id,
            row.stopped_at.is_(None),
            row.expires_at > now.astimezone(UTC),
        ]
        if workload_id is not None:
            clauses.append(row.workload_id == workload_id)
        if after_id is not None:
            clauses.append(row.id > after_id)
        return await self._list(
            "workload_watches",
            clauses=clauses,
            order_by=(row.id,),
            limit=max(0, limit),
            post_filter=lambda w: w.subject == subject and w.org_id == org_id and w.project_id == project_id,
        )

    async def list_due_watch_deliveries(self, *, now: datetime, limit: int = 50) -> list[rec.WorkloadWatchRecord]:
        row = m.WorkloadWatchRow
        now = now.astimezone(UTC)
        return await self._list(
            "workload_watches",
            clauses=(
                row.stopped_at.is_(None),
                row.expires_at > now,
                row.delivery_due_at.is_not(None),
                row.delivery_due_at <= now,
            ),
            order_by=(row.delivery_due_at, row.id),
            limit=max(0, limit),
        )

    async def delete_workflow(self, workflow_id: str) -> None:
        await self._delete("workflows", workflow_id)
        await self._delete_where(m.WorkflowRevisionRow, m.WorkflowRevisionRow.workflow_id == workflow_id)
        await self._delete_where(m.WorkflowLaunchRow, m.WorkflowLaunchRow.workflow_id == workflow_id)

    async def list_workflows(
        self, *, org_id: str | None = None, project_id: str | None = None, include_archived: bool = False
    ) -> list[rec.WorkflowRecord]:
        clauses = _eq_clauses((m.WorkflowRow.org_id, org_id), (m.WorkflowRow.project_id, project_id))
        if not include_archived:
            clauses.append(m.WorkflowRow.archived.is_(False))
        return await self._list(
            "workflows",
            clauses=clauses,
            post_filter=lambda i: (
                (org_id is None or i.org_id == org_id)
                and (project_id is None or i.project_id == project_id)
                and (include_archived or not i.archived)
            ),
            sort_key=SORT_UPDATED_ID,
            reverse=True,
        )

    async def list_workflow_launches(
        self, workflow_id: str, *, limit: int | None = None
    ) -> list[rec.WorkflowLaunchRecord]:
        if limit is not None and limit <= 0:
            return []
        return await self._list(
            "workflow_launches",
            clauses=(m.WorkflowLaunchRow.workflow_id == workflow_id,),
            order_by=(m.WorkflowLaunchRow.created_at.desc(), m.WorkflowLaunchRow.id.desc()),
            limit=limit,
            sort_key=SORT_CREATED_ID,
            reverse=True,
        )

    async def delete_inference_deployment(self, deployment_id: str) -> None:
        await self._delete("inference_deployments", deployment_id)
        await self._delete_where(m.InferenceReplicaRow, m.InferenceReplicaRow.deployment_id == deployment_id)
        await self._delete_where(m.InferenceDecisionRow, m.InferenceDecisionRow.deployment_id == deployment_id)

    async def _list_decisions(self, table: str, owner_col: tp.Any, owner_id: str, limit: int) -> list[tp.Any]:
        if limit <= 0:
            return []
        row_model = _TABLE_SPECS[table].row_model
        return await self._list(
            table,
            clauses=(owner_col == owner_id,),
            order_by=(row_model.sequence.desc(),),
            limit=limit,
            lock=True,
            sort_key=attrgetter("sequence"),
            reverse=True,
        )

    async def list_inference_decisions(
        self, deployment_id: str, *, limit: int = 50
    ) -> list[rec.InferenceDecisionRecord]:
        return await self._list_decisions(
            "inference_decisions", m.InferenceDecisionRow.deployment_id, deployment_id, limit
        )

    async def delete_inference_decisions_before(self, deployment_id: str, *, sequence: int) -> int:
        return await self._delete_where(
            m.InferenceDecisionRow,
            m.InferenceDecisionRow.deployment_id == deployment_id,
            m.InferenceDecisionRow.sequence < sequence,
        )

    async def list_service_decisions(self, service_id: str, *, limit: int = 50) -> list[rec.ServiceDecisionRecord]:
        return await self._list_decisions("service_decisions", m.ServiceDecisionRow.service_id, service_id, limit)

    async def delete_service_decisions_before(self, service_id: str, *, sequence: int) -> int:
        return await self._delete_where(
            m.ServiceDecisionRow, m.ServiceDecisionRow.service_id == service_id, m.ServiceDecisionRow.sequence < sequence
        )

    async def put_progress_report(self, workload_id: str, report: rec.UserProgressReport) -> None:
        await self._put("progress_reports", (workload_id, report), payload_model=report)

    async def list_progress_reports(self, workload_id: str) -> list[rec.UserProgressReport]:
        return await self._list(
            "progress_reports",
            clauses=(m.ProgressReportRow.workload_id == workload_id,),
            order_by=(m.ProgressReportRow.rank,),
        )

    async def list_cell_stages(
        self, *, cell_id: str | None = None, assets: tp.Sequence[str] | None = None
    ) -> list[rec.CellStageRecord]:
        clauses = [m.CellStageRow.cell_id == cell_id] if cell_id is not None else []
        if assets is not None:
            wanted = sorted(set(assets))
            if not wanted:
                return []
            clauses.append(m.CellStageRow.asset.in_(wanted))
        return await self._list("cell_stages", clauses=clauses, order_by=(m.CellStageRow.cell_id, m.CellStageRow.asset))

    async def latest_credential_rotation(self, credential: str) -> rec.CredentialRotationRecord | None:
        items = await self._list(
            "credential_rotations",
            clauses=(m.CredentialRotationRow.credential == credential,),
            order_by=(m.CredentialRotationRow.generation.desc(),),
            limit=1,
            lock=True,
        )
        return items[0] if items else None

    # --- Managed artifacts & references ---

    async def _query_managed_artifacts(
        self, clauses: tp.Sequence[tp.Any], order_by: tp.Sequence[tp.Any], limit: int
    ) -> list[rec.ManagedArtifactRecord]:
        await self.flush()
        stmt = select(m.ManagedArtifactRow).where(*clauses).order_by(*order_by).limit(limit)
        if self._fast_dialect is not None:
            stmt = stmt.execution_options(populate_existing=True)
        return _decode_managed_artifact_rows((await self.session.scalars(stmt)).all())

    async def get_managed_artifact(self, org_id: str, project_id: str, uri: str) -> rec.ManagedArtifactRecord | None:
        await self.flush()
        row = await self._get_locked(m.ManagedArtifactRow, (org_id, project_id, uri))
        if row is None:
            return None
        record = rec.ManagedArtifactRecord.model_validate(row.data)
        if not _managed_artifact_row_matches(row, record):
            logger.error("managed_artifacts typed lifecycle disagrees with its JSON record for %r", uri)
            return None
        return record

    async def list_managed_artifacts(
        self, *, org_id: str, project_id: str, kind: str | None = None, limit: int = 1000
    ) -> list[rec.ManagedArtifactRecord]:
        clauses = _eq_clauses(
            (m.ManagedArtifactRow.org_id, org_id),
            (m.ManagedArtifactRow.project_id, project_id),
            (m.ManagedArtifactRow.kind, kind),
        )
        rows = await self._query_managed_artifacts(
            clauses, (m.ManagedArtifactRow.created_at, m.ManagedArtifactRow.uri), limit
        )
        return [r for r in rows if r.org_id == org_id and r.project_id == project_id]

    async def list_managed_artifacts_page(
        self, *, org_id: str, project_id: str, after_uri: str | None, limit: int
    ) -> list[rec.ManagedArtifactRecord]:
        clauses: list[tp.Any] = [
            m.ManagedArtifactRow.org_id == org_id,
            m.ManagedArtifactRow.project_id == project_id,
            m.ManagedArtifactRow.state != rec.ManagedArtifactState.DELETED.value,
        ]
        if after_uri is not None:
            clauses.append(m.ManagedArtifactRow.uri > after_uri)
        rows = await self._query_managed_artifacts(clauses, (m.ManagedArtifactRow.uri,), limit)
        return [
            r
            for r in rows
            if r.org_id == org_id
            and r.project_id == project_id
            and r.state is not rec.ManagedArtifactState.DELETED
            and (after_uri is None or r.uri > after_uri)
        ]

    async def list_managed_artifact_projects(self, *, limit: int = 1000) -> list[tuple[str, str]]:
        await self.flush()
        stmt = (
            select(m.ManagedArtifactRow.org_id, m.ManagedArtifactRow.project_id)
            .distinct()
            .order_by(m.ManagedArtifactRow.org_id, m.ManagedArtifactRow.project_id)
            .limit(limit)
        )
        return [(str(o), str(p)) for o, p in (await self.session.execute(stmt)).all()]

    async def list_managed_artifacts_by_state(
        self,
        *,
        state: rec.ManagedArtifactState,
        org_id: str | None = None,
        project_id: str | None = None,
        updated_before: datetime | None = None,
        limit: int = 100,
    ) -> list[rec.ManagedArtifactRecord]:
        clauses = _eq_clauses(
            (m.ManagedArtifactRow.state, state.value),
            (m.ManagedArtifactRow.org_id, org_id),
            (m.ManagedArtifactRow.project_id, project_id),
        )
        if updated_before is not None:
            clauses.append(m.ManagedArtifactRow.updated_at <= updated_before)
        order = (
            m.ManagedArtifactRow.updated_at,
            m.ManagedArtifactRow.org_id,
            m.ManagedArtifactRow.project_id,
            m.ManagedArtifactRow.uri,
        )
        rows = await self._query_managed_artifacts(clauses, order, limit)
        return [
            r
            for r in rows
            if r.state is state
            and (org_id is None or r.org_id == org_id)
            and (project_id is None or r.project_id == project_id)
            and (updated_before is None or r.updated_at <= updated_before)
        ]

    async def list_collectable_managed_artifacts(
        self,
        *,
        org_id: str,
        project_id: str,
        now: datetime,
        grace_period_s: float,
        retention_by_kind: tp.Mapping[str, float | None],
        limit: int = 100,
    ) -> list[rec.ManagedArtifactRecord]:
        postgres = self._dialect() == "postgresql"
        data, activated, uploaded, expiry, live_ref = _managed_artifact_lifecycle_exprs(postgres)

        def aged(w: float) -> ColumnElement[bool]:
            b = _sql_time(now - timedelta(seconds=w), postgres)
            return and_(activated <= b, uploaded <= b)

        windows = [and_(m.ManagedArtifactRow.kind == k, aged(w)) for k, w in retention_by_kind.items() if w is not None]
        windows.append(and_(m.ManagedArtifactRow.kind.not_in(tuple(retention_by_kind)), aged(grace_period_s)))
        return await self._query_managed_artifacts(
            (
                m.ManagedArtifactRow.org_id == org_id,
                m.ManagedArtifactRow.project_id == project_id,
                m.ManagedArtifactRow.state == rec.ManagedArtifactState.ACTIVE.value,
                or_(data["hold"].as_string().is_(None), expiry <= _sql_time(now, postgres)),
                ~live_ref,
                or_(*windows),
            ),
            (m.ManagedArtifactRow.updated_at, m.ManagedArtifactRow.uri),
            limit,
        )

    async def count_managed_artifact_protections(
        self,
        *,
        org_id: str,
        project_id: str,
        now: datetime,
        grace_period_s: float,
        retention_by_kind: tp.Mapping[str, float | None],
    ) -> ArtifactProtectionCounts:
        await self.flush()
        postgres = self._dialect() == "postgresql"
        data, activated, uploaded, expiry, live_ref = _managed_artifact_lifecycle_exprs(postgres)
        held = and_(data["hold"].as_string().is_not(None), or_(expiry.is_(None), expiry > _sql_time(now, postgres)))

        def young(w: float) -> ColumnElement[bool]:
            b = _sql_time(now - timedelta(seconds=w), postgres)
            return or_(activated > b, uploaded > b)

        windows = [
            m.ManagedArtifactRow.kind == k if w is None else and_(m.ManagedArtifactRow.kind == k, young(w))
            for k, w in retention_by_kind.items()
        ]
        windows.append(and_(m.ManagedArtifactRow.kind.not_in(tuple(retention_by_kind)), young(grace_period_s)))
        stmt = select(
            func.count(case((held, 1))),
            func.count(case((and_(~held, live_ref), 1))),
            func.count(case((and_(~held, ~live_ref, or_(*windows)), 1))),
        ).where(
            m.ManagedArtifactRow.org_id == org_id,
            m.ManagedArtifactRow.project_id == project_id,
            m.ManagedArtifactRow.state == rec.ManagedArtifactState.ACTIVE.value,
        )
        counts = (await self.session.execute(stmt)).one()
        return ArtifactProtectionCounts(int(counts[0]), int(counts[1]), int(counts[2]))

    async def _artifact_aggregate(
        self, expr: tp.Any, *, org_id: str | None = None, project_id: str | None = None
    ) -> int:
        await self.flush()
        clauses = [
            m.ManagedArtifactRow.state != rec.ManagedArtifactState.DELETED.value,
            *_eq_clauses((m.ManagedArtifactRow.org_id, org_id), (m.ManagedArtifactRow.project_id, project_id)),
        ]
        return int(await self.session.scalar(select(expr).select_from(m.ManagedArtifactRow).where(*clauses)) or 0)

    async def sum_managed_artifact_bytes(self, *, org_id: str, project_id: str | None = None) -> int:
        return await self._artifact_aggregate(
            func.coalesce(func.sum(m.ManagedArtifactRow.size_bytes), 0), org_id=org_id, project_id=project_id
        )

    async def count_managed_artifacts(self, *, org_id: str, project_id: str | None = None) -> int:
        return await self._artifact_aggregate(func.count(), org_id=org_id, project_id=project_id)

    async def sum_all_managed_artifact_bytes(self) -> int:
        return await self._artifact_aggregate(func.coalesce(func.sum(m.ManagedArtifactRow.size_bytes), 0))

    async def list_artifact_references(
        self,
        *,
        org_id: str,
        project_id: str,
        uri: str | None = None,
        workload_id: str | None = None,
        active_only: bool = False,
    ) -> list[rec.ArtifactReferenceRecord]:
        await self.flush()
        clauses = _eq_clauses(
            (m.ArtifactReferenceRow.org_id, org_id),
            (m.ArtifactReferenceRow.project_id, project_id),
            (m.ArtifactReferenceRow.uri, uri),
            (m.ArtifactReferenceRow.workload_id, workload_id),
        )
        if active_only:
            stmt = (
                select(m.ArtifactReferenceRow)
                .where(*clauses, m.ArtifactReferenceRow.released_at.is_(None))
                .order_by(m.ArtifactReferenceRow.created_at, m.ArtifactReferenceRow.id)
            )
            if self._fast_dialect is not None:
                stmt = stmt.execution_options(populate_existing=True)
            records = []
            for row in (await self.session.scalars(stmt)).all():
                try:
                    record = rec.ArtifactReferenceRecord.model_validate(row.data)
                except ValidationError:
                    raise RuntimeError("unreadable active artifact reference; refusing to prove absence") from None
                if (record.org_id, record.project_id, record.uri, record.workload_id, record.released_at) != (
                    row.org_id,
                    row.project_id,
                    row.uri,
                    row.workload_id,
                    None,
                ):
                    raise RuntimeError("inconsistent active artifact reference; refusing to prove absence")
                records.append(record)
            return records
        return await self._list(
            "artifact_references",
            clauses=clauses,
            order_by=(m.ArtifactReferenceRow.created_at, m.ArtifactReferenceRow.id),
            post_filter=lambda r: r.org_id == org_id and r.project_id == project_id,
        )

    # --- Idempotency, outbox, retention, audit events ---

    async def get_idempotency(self, scope: str, operation: str, key: str) -> rec.IdempotencyRecord | None:
        await self.flush()
        if self._dialect() == "postgresql":
            await self.session.execute(
                text("SELECT pg_advisory_xact_lock(hashtextextended(:lock_key, 0))"),
                {"lock_key": f"{scope}\x1f{operation}\x1f{key}"},
            )
        clauses = (m.IdempotencyRow.scope == scope, m.IdempotencyRow.operation == operation, m.IdempotencyRow.key == key)
        if self._fast_dialect is None:
            row = (await self.session.scalars(select(m.IdempotencyRow).where(*clauses))).one_or_none()
            return None if row is None else rec.IdempotencyRecord.model_validate(row.data)
        raw = (
            await self.session.scalars(
                select(_raw_data_expr(m.IdempotencyRow.__table__.c.data, self._fast_dialect)).where(*clauses)
            )
        ).one_or_none()
        return None if raw is None else _validate_raw(rec.IdempotencyRecord, raw, self._decode_cache)

    async def put_idempotency(self, record: rec.IdempotencyRecord) -> None:
        if await self.get_idempotency(record.scope, record.operation, record.key) is not None:
            return
        vals = {"scope": record.scope, "operation": record.operation, "key": record.key, "created_at": record.created_at}
        if self._fast_dialect is None:
            self.session.add(m.IdempotencyRow(**vals, data=_dump(record)))
            return
        self._wrote = True
        await self.session.execute(
            _build_insert_stmt(m.IdempotencyRow.__table__, self._fast_dialect, exclude_cols=("id",)),
            {**vals, "data": record.model_dump_json()},
        )
        self._expire_orm_if_loaded()

    async def list_outbox(
        self, *, state: rec.OutboxState | None = None, limit: int = 100, created_before: datetime | None = None
    ) -> list[rec.OutboxRecord]:
        clauses = [m.OutboxRow.state == state.value] if state is not None else []
        order: tuple[tp.Any, ...] = (m.OutboxRow.available_at, m.OutboxRow.id)
        if created_before is not None:
            raw_created = m.OutboxRow.data["created_at"].as_string()
            created, cutoff = (
                (func.julianday(raw_created), func.julianday(created_before.isoformat()))
                if self._dialect() == "sqlite"
                else (cast(raw_created, DateTime(timezone=True)), created_before)
            )
            clauses.append(created < cutoff)
            order = (created, m.OutboxRow.id)
        return await self._list(
            "outbox",
            clauses=clauses,
            order_by=order,
            limit=limit,
            post_filter=None if created_before is None else lambda r: r.created_at < created_before,
        )

    async def list_outbox_for_aggregates(
        self, aggregate_type: str, aggregate_generations: tp.Mapping[str, int], topic: str | None = None
    ) -> list[rec.OutboxRecord]:
        if not aggregate_generations:
            return []
        clauses: list[tp.Any] = [
            m.OutboxRow.data["aggregate_type"].as_string() == aggregate_type,
            m.OutboxRow.data["aggregate_id"].as_string().in_(tuple(aggregate_generations)),
        ]
        if topic is not None:
            clauses.append(m.OutboxRow.data["topic"].as_string() == topic)
        return await self._list(
            "outbox",
            clauses=clauses,
            order_by=(m.OutboxRow.available_at, m.OutboxRow.id),
            post_filter=lambda r: (
                r.aggregate_id in aggregate_generations and r.generation == aggregate_generations[r.aggregate_id]
            ),
        )

    async def prune_outbox(self, *, before: datetime, limit: int = 1000) -> int:
        return await self._prune_by_pk(
            m.OutboxRow,
            m.OutboxRow.id,
            (
                m.OutboxRow.state.in_(tuple(s.value for s in _PRUNABLE_OUTBOX_STATES)),
                m.OutboxRow.updated_at.is_not(None),
                m.OutboxRow.updated_at < before,
            ),
            m.OutboxRow.updated_at,
            limit,
        )

    async def prune_events(self, *, before: datetime, limit: int = 1000) -> int:
        if limit <= 0:
            return 0
        await self.flush()
        events = m.AuditEventRow
        before = before.astimezone(UTC)
        # Preserve timestamp-only retention without watches. Capture the high
        # watermark in the same snapshot so a concurrent watch creation and
        # its subsequent events cannot enter that unrestricted prune.
        watched = select(m.WorkloadWatchRow.id).exists()
        latest, has_watches = (await self.session.execute(select(func.max(events.sequence), watched))).one()
        if latest is None:
            return 0
        if not has_watches:
            return await self._prune_by_pk(
                events, events.sequence, (events.sequence <= latest, events.occurred_at < before), events.sequence, limit
            )
        # Scan a bounded primary-key page, not a timestamp-filtered page: a
        # backdated append after a retained watch anchor must remain readable.
        page = select(events.sequence, events.occurred_at < before).order_by(events.sequence).limit(limit)
        removed = 0
        last = None
        for sequence, expired in await self.session.execute(page.with_for_update()):
            if not expired:
                break
            last = sequence
            removed += 1
        if last is not None:
            await self.session.execute(delete(events).where(events.sequence <= last))
            self._wrote = True
        return removed

    async def prune_idempotency(self, *, before: datetime, limit: int = 1000) -> int:
        return await self._prune_by_pk(
            m.IdempotencyRow,
            m.IdempotencyRow.id,
            (
                m.IdempotencyRow.operation != rec.TRAINING_EVALUATION_OPERATION,
                m.IdempotencyRow.created_at.is_not(None),
                m.IdempotencyRow.created_at < before,
            ),
            m.IdempotencyRow.created_at,
            limit,
        )

    async def prune_workload_watches(self, *, before: datetime, limit: int = 1000) -> int:
        await self.flush()
        watches = m.WorkloadWatchRow
        acks = m.AlertAcknowledgmentRow
        before = before.astimezone(UTC)
        expired = select(watches.id).where(watches.expires_at < before).order_by(watches.expires_at, watches.id)
        ids = (await self.session.scalars(expired.limit(limit).with_for_update())).all()
        for offset in range(0, len(ids), 500):
            batch = ids[offset : offset + 500]
            await self.session.execute(delete(acks).where(acks.watch_id.in_(batch)))
            await self.session.execute(delete(watches).where(watches.id.in_(batch)))
            self._wrote = True
        return len(ids)

    async def prune_deleted_cells(self, *, before: datetime, limit: int = 1000) -> int:
        await self.flush()
        rows_to_check: list[tuple[str, tp.Any, m.CellRow | None]]
        if self._fast_dialect is None:
            referenced = {
                cid
                for row in (await self.session.scalars(select(m.LeaseRow))).all()
                if isinstance(row.data, dict) and isinstance((cid := row.data.get("cell_id")), str)
            }
            all_cells = (await self.session.scalars(select(m.CellRow))).all()
            protected = referenced | high_water_pool_cell_ids(
                (r.id, pid if isinstance(r.data, dict) and isinstance((pid := r.data.get("pool_id")), str) else None)
                for r in all_cells
            )
            rows_to_check = [(r.id, r.data, r) for r in all_cells if r.state == rec.CellState.DELETED.value]
        else:
            referenced = {
                cid
                for cid in (await self.session.scalars(select(m.LeaseRow.data["cell_id"].as_string()).distinct())).all()
                if isinstance(cid, str)
            }
            protected = referenced | high_water_pool_cell_ids(
                (cid, pid)
                for cid, pid in (
                    await self.session.execute(select(m.CellRow.id, m.CellRow.data["pool_id"].as_string()))
                ).all()
            )
            raw_expr = _raw_data_expr(m.CellRow.__table__.c.data, self._fast_dialect)
            rows_to_check = [
                (cid, raw, None)
                for cid, raw in (
                    await self.session.execute(
                        select(m.CellRow.id, raw_expr).where(m.CellRow.state == rec.CellState.DELETED.value)
                    )
                ).all()
            ]
        victims: list[tuple[datetime, str, tp.Any]] = []
        for cid, raw, orm_row in rows_to_check:
            if cid in protected:
                continue
            try:
                cell = _validate_raw(rec.CellRecord, raw, self._decode_cache)
            except ValidationError:
                continue
            if cell.state is rec.CellState.DELETED and cell.updated_at < before:
                victims.append((cell.updated_at, cid, orm_row))
        if not victims:
            return 0
        victims.sort(key=lambda item: (item[0], item[1]))
        chosen = victims[:limit]
        if self._fast_dialect is None:
            for _ts, _cid, orm_row in chosen:
                await self.session.delete(orm_row)
        else:
            victim_ids = [cid for _ts, cid, _row in chosen]
            self._wrote = True
            for offset in range(0, len(victim_ids), 500):
                await self.session.execute(delete(m.CellRow).where(m.CellRow.id.in_(victim_ids[offset : offset + 500])))
            self._expire_orm_if_loaded()
        return len(chosen)

    async def append_event(self, event: rec.AuditEvent) -> rec.AuditEvent:
        await self.flush()
        dialect = self._dialect()
        base_cols = {
            "id": event.id,
            "org_id": event.org_id,
            "project_id": event.project_id,
            "entity_type": event.entity_type,
            "entity_id": event.entity_id,
            "occurred_at": event.timestamp.astimezone(UTC),
        }
        if dialect == "sqlite" and self._fast_dialect == "sqlite":
            seq = int(await self.session.scalar(select(func.coalesce(func.max(m.AuditEventRow.sequence), 0) + 1)) or 1)
            stored = event.model_copy(update={"sequence": seq})
            self._wrote = True
            await self.session.execute(
                _build_insert_stmt(m.AuditEventRow.__table__, "sqlite"),
                {**base_cols, "sequence": seq, "data": stored.model_dump_json()},
            )
            self._expire_orm_if_loaded()
            return stored
        if dialect == "postgresql":
            acquired = await self.session.scalar(
                text("SELECT pg_try_advisory_xact_lock(hashtextextended(:lock_key, 0))"),
                {"lock_key": "eyvan:audit-event-sequence"},
            )
            if not acquired:
                raise TransientRepositoryError("audit sequence allocation is busy; retry the transaction")
        data = {**_dump(event), "sequence": 0}
        seq_val = (
            int(await self.session.scalar(select(func.coalesce(func.max(m.AuditEventRow.sequence), 0) + 1)) or 1)
            if dialect == "sqlite"
            else None
        )
        row = m.AuditEventRow(sequence=seq_val, **base_cols, data=data)
        self.session.add(row)
        await self.session.flush()
        stored = event.model_copy(update={"sequence": row.sequence})
        row.data = _dump(stored)
        self._wrote = True
        return stored

    async def list_events(
        self,
        *,
        after_sequence: int = 0,
        org_id: str | None = None,
        project_id: str | None = None,
        entity_type: str | None = None,
        entity_id: str | None = None,
        occurred_at_or_after: datetime | None = None,
        occurred_before: datetime | None = None,
        newest_first: bool = False,
        limit: int = 100,
    ) -> list[rec.AuditEvent]:
        await self.flush()
        clauses: list[tp.Any] = [
            m.AuditEventRow.sequence > after_sequence,
            *_eq_clauses(
                (m.AuditEventRow.org_id, org_id),
                (m.AuditEventRow.project_id, project_id),
                (m.AuditEventRow.entity_type, entity_type),
                (m.AuditEventRow.entity_id, entity_id),
            ),
        ]
        if occurred_at_or_after is not None:
            clauses.append(m.AuditEventRow.occurred_at >= occurred_at_or_after)
        if occurred_before is not None:
            clauses.append(m.AuditEventRow.occurred_at < occurred_before)
        ordering = m.AuditEventRow.sequence.desc() if newest_first else m.AuditEventRow.sequence
        if self._fast_dialect is None:
            rows = (
                await self.session.scalars(select(m.AuditEventRow).where(*clauses).order_by(ordering).limit(limit))
            ).all()
            return _decode_rows(rec.AuditEvent, rows, table="audit_events")
        raw_expr = _raw_data_expr(m.AuditEventRow.__table__.c.data, self._fast_dialect)
        conn = await self._conn()
        res = await conn.execute(
            select(m.AuditEventRow.__table__.c.id, raw_expr).where(*clauses).order_by(ordering).limit(limit)
        )
        return _decode_items(rec.AuditEvent, res.tuples(), table="audit_events", paired=True, cache=self._decode_cache)


def _resolve_sql_key(spec: CrudDef, vals: tuple[tp.Any, ...]) -> tp.Any:
    kind = spec.sql_key
    if not kind:
        return vals[0]
    if kind.startswith("hash:"):
        return _composite_key(kind[5:], *vals)
    if kind == "quota":
        return _quota_key(*vals)
    if kind == "role_grant":
        s, r, o, p = vals[0]
        return {"subject": s, "role": r, "org_id": o, "project_id": p}
    if kind.startswith("pair:"):
        k1, k2 = kind[5:].split(":")
        return {k1: vals[0], k2: vals[1]}
    return dict(zip(spec.params, vals, strict=True))


def _bind_sql_session() -> None:
    def _sql_get_by(self: SqlAlchemySession, gb: GetByDef, vals: tuple[tp.Any, ...]) -> tp.Any:
        cols = _TABLE_SPECS[gb.table].row_model.__table__.c
        clauses = tuple(cols[c] == (v.lower() if gb.lower else v) for c, v in zip(gb.cols, vals, strict=True))
        return self._get_by(gb.table, *clauses, lock=gb.sql_lock, first=gb.sql_first)

    bind_crud_methods(
        SqlAlchemySession,
        is_sql=True,
        on_get=lambda self, s, vals: self._get(s.table, _resolve_sql_key(s, vals), lock=s.sql_lock),
        on_put=lambda self, s, rec_val: self._put(s.table, rec_val),
        on_delete=lambda self, s, vals: self._delete(s.table, _resolve_sql_key(s, vals), lock=s.sql_lock),
        on_get_by=_sql_get_by,
    )
    bind_list_methods(SqlAlchemySession, lambda self, spec, eq, states: self._dispatch_list(spec, eq, states))


_bind_sql_session()


class _TransactionBodyFailure(Exception):
    """Marks an exception raised by a transaction's caller, not its commit."""


class _ReentrantAsyncLock:
    """Task-reentrant async lock that serializes distinct tasks without self-deadlock."""

    __slots__ = ("_depth", "_lock", "_owner")

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._owner: asyncio.Task[tp.Any] | None = None
        self._depth = 0

    async def __aenter__(self) -> _ReentrantAsyncLock:
        current = asyncio.current_task()
        if current is not None and self._owner is current:
            self._depth += 1
            return self
        await self._lock.acquire()
        self._owner, self._depth = current, 1
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._depth -= 1
        if self._depth <= 0:
            self._depth, self._owner = 0, None
            self._lock.release()


class SqlAlchemyRepository:
    """Production repository; each service operation commits as one DB transaction."""

    _RETRYABLE_SQLSTATES: tp.ClassVar[frozenset[str]] = frozenset({"40001", "40P01"})
    MAX_TRANSACTION_ATTEMPTS: tp.ClassVar[int] = 6
    _sqlite_write_lock: _ReentrantAsyncLock | None = None
    _dialect_name: str | None = None
    _decode_cache: _DecodeCache | None = None

    def __init__(self, engine: AsyncEngine):
        dialect = engine.dialect.name
        is_sqlite = dialect == "sqlite"
        if is_sqlite:
            configure_sqlite_engine(engine)
        self._dialect_name = dialect if dialect in _FAST_DIALECTS else None
        self._decode_cache = _DecodeCache()
        self.engine = engine if is_sqlite else engine.execution_options(isolation_level="SERIALIZABLE")
        self._sessions = async_sessionmaker(self.engine, expire_on_commit=False)
        self._sqlite_write_lock = _ReentrantAsyncLock() if is_sqlite else None
        claim_engine = self.engine if is_sqlite else engine.execution_options(isolation_level="READ COMMITTED")
        self._claim_sessions = async_sessionmaker(claim_engine, expire_on_commit=False)

    async def readonly_query(self, statement: str, *, limit: int, timeout_ms: int) -> ReadOnlyQueryResult:
        if self.engine.dialect.name != "postgresql":
            raise ReadOnlyQueryUnsupported(
                f"a {self.engine.dialect.name!r} database cannot enforce a read-only transaction; "
                "this console is available on PostgreSQL-backed planes"
            )
        async with self.engine.connect() as connection:
            await connection.execute(text("SET TRANSACTION READ ONLY"))
            await connection.execute(text(f"SET LOCAL statement_timeout = {int(timeout_ms)}"))
            result = await connection.execute(text(statement))
            if result.returns_rows is False:
                return ReadOnlyQueryResult(columns=(), rows=(), truncated=False)
            fetched = result.fetchmany(limit + 1)
            return ReadOnlyQueryResult(
                tuple(str(k) for k in result.keys()), tuple(tuple(r) for r in fetched[:limit]), len(fetched) > limit
            )

    async def open(self) -> None:
        async with self.engine.connect() as connection:
            stamped = await self._stamped_revision(connection)
        if stamped is not None and stamped != SCHEMA_REVISION:
            raise SchemaRevisionMismatch(
                f"database schema is at revision {stamped!r} but this build expects "
                f"{SCHEMA_REVISION!r}; run `eyvan-migrate upgrade head` (or deploy the matching build)"
            )

    @staticmethod
    async def _stamped_revision(connection: AsyncConnection) -> str | None:
        for table, statement in (
            ("alembic_version", text("SELECT version_num FROM alembic_version LIMIT 1")),
            ("schema_revisions", text("SELECT revision FROM schema_revisions LIMIT 1")),
        ):
            exists = await connection.run_sync(lambda sc, tn: inspect(sc).has_table(tn), table)
            if not exists:
                continue
            revision = (await connection.execute(statement)).scalar_one_or_none()
            if revision is not None:
                return str(revision)
        return None

    async def ping(self) -> None:
        async with self.engine.connect() as connection:
            await connection.execute(text("SELECT 1"))

    async def close(self) -> None:
        if self._decode_cache is not None:
            self._decode_cache.clear()
        return None

    @staticmethod
    def _translated(exc: DBAPIError) -> BaseException:
        sqlstate = _transaction_sqlstate(exc.orig)
        if sqlstate in {"23505", "40001", "40P01"}:
            return TransientRepositoryError(f"retryable PostgreSQL transaction conflict ({sqlstate})")
        if isinstance(exc.orig, sqlite3.OperationalError) and "locked" in str(exc.orig).lower():
            return TransientRepositoryError("retryable SQLite lock contention")
        return exc

    @asynccontextmanager
    async def transaction(self) -> tp.AsyncIterator[SqlAlchemySession]:
        async with AsyncExitStack() as stack:
            if self._sqlite_write_lock is not None:
                await stack.enter_async_context(self._sqlite_write_lock)
            for attempt in range(self.MAX_TRANSACTION_ATTEMPTS):
                body_started = False
                try:
                    async with self._sessions.begin() as session:
                        # sqlite3's legacy mode does not start a transaction for SELECT.
                        # Take a WAL snapshot before admission reads so a competing
                        # writer invalidates the stale transaction at its first write.
                        # In-memory SQLite shares one connection across nested sessions.
                        if self._sqlite_write_lock is not None and self.engine.url.database not in (
                            None,
                            "",
                            ":memory:",
                        ):
                            connection = await session.connection()
                            if not connection.sync_connection.connection.driver_connection.in_transaction:
                                await connection.exec_driver_sql("BEGIN")
                        body_started = True
                        tx = SqlAlchemySession(  # type: ignore[abstract]
                            session, dialect_name=self._dialect_name, batch_puts=True, decode_cache=self._decode_cache
                        )
                        try:
                            yield tx
                            await tx.flush()
                        except BaseException as body_exc:
                            raise _TransactionBodyFailure(body_exc) from body_exc
                except _TransactionBodyFailure as wrapper:
                    original = wrapper.__cause__
                    assert original is not None
                    if isinstance(original, DBAPIError):
                        translated = self._translated(original)
                        raise (original if translated is original else translated) from original
                    raise original from None
                except DBAPIError as exc:
                    sqlstate = _transaction_sqlstate(exc.orig)
                    retryable = sqlstate is not None and sqlstate in self._RETRYABLE_SQLSTATES
                    if body_started or not retryable or attempt == self.MAX_TRANSACTION_ATTEMPTS - 1:
                        translated = self._translated(exc)
                        raise (exc if translated is exc else translated) from exc
                    await asyncio.sleep(min(0.05 * (2**attempt), 1.0))
                else:
                    return

    async def wait_for_events(
        self,
        *,
        after_sequence: int,
        org_id: str | None = None,
        project_id: str | None = None,
        timeout: float | None = None,
    ) -> list[rec.AuditEvent]:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            async with self.transaction() as tx:
                events = await tx.list_events(after_sequence=after_sequence, org_id=org_id, project_id=project_id)
            if events:
                return events
            if deadline is not None and time.monotonic() >= deadline:
                return []
            await asyncio.sleep(0.25)

    async def claim_outbox(self, *, worker_id: str, limit: int = 10, lease_seconds: int = 60) -> list[rec.OutboxRecord]:
        return await self._claim_outbox(worker_id=worker_id, limit=limit, lease_seconds=lease_seconds, candidate_id=None)

    async def snapshot_claimable_outbox_ids(self, *, limit: int = 10) -> tuple[str, ...]:
        now = rec.utcnow()
        stmt = (
            select(m.OutboxRow.id)
            .where(_claimable_outbox_clause(now))
            .order_by(m.OutboxRow.available_at, m.OutboxRow.id)
            .limit(limit)
        )
        async with self._sessions.begin() as session:
            return tuple((await session.scalars(stmt)).all())

    async def claim_outbox_id(
        self, *, worker_id: str, command_id: str, lease_seconds: int = 60
    ) -> rec.OutboxRecord | None:
        claimed = await self._claim_outbox(
            worker_id=worker_id, limit=1, lease_seconds=lease_seconds, candidate_id=command_id
        )
        return claimed[0] if claimed else None

    async def _claim_outbox(
        self, *, worker_id: str, limit: int, lease_seconds: int, candidate_id: str | None
    ) -> list[rec.OutboxRecord]:
        async with AsyncExitStack() as stack:
            if self._sqlite_write_lock is not None:
                await stack.enter_async_context(self._sqlite_write_lock)
            now = rec.utcnow()
            statement = select(m.OutboxRow).where(_claimable_outbox_clause(now))
            if candidate_id is not None:
                statement = statement.where(m.OutboxRow.id == candidate_id)
            statement = (
                statement.order_by(m.OutboxRow.available_at, m.OutboxRow.id)
                .with_for_update(skip_locked=True)
                .limit(limit)
            )
            claimed: list[rec.OutboxRecord] = []
            try:
                async with self._claim_sessions.begin() as session:
                    if session.get_bind().dialect.name == "postgresql":
                        await session.connection(execution_options={"isolation_level": "READ COMMITTED"})
                    rows = (await session.scalars(statement)).all()
                    claimed_aggregates: set[tuple[str, str]] = set()
                    for row in rows:
                        record = rec.OutboxRecord.model_validate(row.data)
                        aggregate = (record.aggregate_type, record.aggregate_id)
                        if aggregate in claimed_aggregates:
                            continue
                        if session.get_bind().dialect.name == "postgresql":
                            acquired = await session.scalar(
                                text("SELECT pg_try_advisory_xact_lock(hashtextextended(:lock_key, 0))"),
                                {"lock_key": json.dumps(("eyvan:outbox-claim", *aggregate), separators=(",", ":"))},
                            )
                            if not acquired:
                                continue
                        eligible = await session.scalar(
                            select(m.OutboxRow.id).where(m.OutboxRow.id == row.id, _claimable_outbox_clause(now))
                        )
                        if eligible is None:
                            continue
                        updated = record.model_copy(
                            update={
                                "state": rec.OutboxState.PROCESSING,
                                "attempts": record.attempts + 1,
                                "claimed_by": worker_id,
                                "claimed_until": now + timedelta(seconds=lease_seconds),
                                "updated_at": now,
                            }
                        )
                        row.state, row.claimed_until, row.data = (
                            updated.state.value,
                            updated.claimed_until,
                            _dump(updated),
                        )
                        claimed.append(updated)
                        claimed_aggregates.add(aggregate)
            except DBAPIError as exc:
                translated = self._translated(exc)
                if translated is exc:
                    raise
                raise translated from exc
            return claimed


def _stamp_alembic_head(connection: Connection) -> None:
    from alembic.migration import MigrationContext
    from alembic.script import ScriptDirectory

    from eyvan.server.persistence.migrate import build_alembic_config

    script = ScriptDirectory.from_config(build_alembic_config())
    head = script.get_current_head()
    if head is None:
        raise RuntimeError("packaged Alembic migrations declare no head revision")
    if head != SCHEMA_REVISION:
        raise RuntimeError(
            f"packaged migrations are at {head!r} but this build declares SCHEMA_REVISION "
            f"{SCHEMA_REVISION!r}; the two stamps would disagree"
        )
    context = MigrationContext.configure(connection)
    context._ensure_version_table()
    context.stamp(script, head)


async def create_schema(engine: AsyncEngine) -> None:
    """Create the current schema and stamp both ``alembic_version`` and ``schema_revisions``."""

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        await connection.run_sync(_stamp_alembic_head)
    async with async_sessionmaker(engine).begin() as session:
        await session.merge(m.SchemaRevisionRow(revision=SCHEMA_REVISION))
