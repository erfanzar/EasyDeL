# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Durable SQLite store and access policy for collaborative runs, experiments, speedruns, and team notes."""

from __future__ import annotations

import collections
import json
import math
import sqlite3
import threading
import typing as tp
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from eyvan.server.service.errors import InputError

VALID_VISIBILITIES: frozenset[str] = frozenset({"private", "shared", "team"})
VALID_EXPERIMENT_KINDS: frozenset[str] = frozenset({"experiment", "speedrun"})
VALID_GOALS: frozenset[str] = frozenset({"min", "max"})
VALID_NOTE_TARGETS: frozenset[str] = frozenset({"run", "experiment"})

_UNSET: tp.Any = object()
_OVERLAY_JSON = ("shared_with_json",)
_OVERLAY_BOOL = ("pinned",)
_EXP_JSON = ("tag_filter_json", "shared_with_json")
_OVERLAY_COLS = (
    "org_id project_id run_id owner visibility shared_with_json experiment_id pinned updated_at updated_by".split()
)
_EXP_COLS = (
    "id org_id project_id name subject kind description metric_key goal target_value group_filter "
    "tag_filter_json visibility shared_with_json owner pinned_baseline_run_id created_at updated_at"
).split()
_EXP_UPDATE_SQL = ", ".join(
    f"{c} = :{c}" for c in _EXP_COLS if c not in {"id", "org_id", "project_id", "owner", "created_at"}
)
_OVERLAY_UPDATE_SQL = ", ".join(
    f"{c} = excluded.{c}" for c in _OVERLAY_COLS if c not in {"org_id", "project_id", "run_id"}
)
_OVERLAY_UPSERT_SQL = (
    f"INSERT INTO run_overlays ({', '.join(_OVERLAY_COLS)}) VALUES ({', '.join(f':{c}' for c in _OVERLAY_COLS)}) "
    f"ON CONFLICT(org_id, project_id, run_id) DO UPDATE SET {_OVERLAY_UPDATE_SQL} RETURNING *"
)
_EXP_INSERT_SQL = (
    f"INSERT INTO experiments ({', '.join(_EXP_COLS)}) VALUES ({', '.join(f':{c}' for c in _EXP_COLS)}) RETURNING *"
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS run_overlays (
    org_id TEXT NOT NULL, project_id TEXT NOT NULL, run_id TEXT NOT NULL,
    owner TEXT, visibility TEXT NOT NULL DEFAULT 'team', shared_with_json TEXT NOT NULL DEFAULT '[]',
    experiment_id TEXT, pinned INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL, updated_by TEXT NOT NULL,
    PRIMARY KEY (org_id, project_id, run_id)
);
CREATE INDEX IF NOT EXISTS run_overlays_scope ON run_overlays(org_id, project_id);
CREATE INDEX IF NOT EXISTS run_overlays_experiment ON run_overlays(org_id, project_id, experiment_id);
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY, org_id TEXT NOT NULL, project_id TEXT NOT NULL,
    name TEXT NOT NULL, subject TEXT NOT NULL DEFAULT '', kind TEXT NOT NULL DEFAULT 'experiment',
    description TEXT NOT NULL DEFAULT '', metric_key TEXT, goal TEXT NOT NULL DEFAULT 'min',
    target_value REAL, group_filter TEXT, tag_filter_json TEXT NOT NULL DEFAULT '[]',
    visibility TEXT NOT NULL DEFAULT 'team', shared_with_json TEXT NOT NULL DEFAULT '[]',
    owner TEXT NOT NULL, pinned_baseline_run_id TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS experiments_scope ON experiments(org_id, project_id);
CREATE TABLE IF NOT EXISTS notes (
    id TEXT PRIMARY KEY, org_id TEXT NOT NULL, project_id TEXT NOT NULL,
    target_type TEXT NOT NULL, target_id TEXT NOT NULL, author TEXT NOT NULL,
    body TEXT NOT NULL, metric_ref TEXT, step_ref INTEGER, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS notes_target ON notes(org_id, project_id, target_type, target_id, created_at);
"""


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _close_quietly(conn: sqlite3.Connection) -> None:
    try:
        conn.close()
    except Exception:
        pass


def _validate_choice(value: str, allowed: frozenset[str], message: str) -> str:
    if not isinstance(value, str) or (cleaned := value.strip().lower()) not in allowed:
        raise InputError(message)
    return cleaned


def validate_visibility(value: str) -> str:
    return _validate_choice(value, VALID_VISIBILITIES, 'visibility must be "private", "shared", or "team"')


def validate_experiment_kind(value: str) -> str:
    return _validate_choice(value, VALID_EXPERIMENT_KINDS, 'kind must be "experiment" or "speedrun"')


def validate_goal(value: str) -> str:
    return _validate_choice(value, VALID_GOALS, 'goal must be "min" or "max"')


def validate_note_target_type(value: str) -> str:
    return _validate_choice(value, VALID_NOTE_TARGETS, 'target_type must be "run" or "experiment"')


def _normalize_string_set(
    values: tp.Sequence[str], field_name: str, item_label: str, max_item_len: int, max_items: int
) -> list[str]:
    if isinstance(values, str):
        raise InputError(f"{field_name} must be a list of {item_label} strings")
    result: set[str] = set()
    for raw in values:
        if not isinstance(raw, str):
            raise InputError(f"{field_name} entries must be strings")
        if not (cleaned := raw.strip()):
            continue
        if len(cleaned) > max_item_len:
            raise InputError(f"{item_label} {cleaned[:32]!r}... exceeds {max_item_len} characters")
        result.add(cleaned)
    if len(result) > max_items:
        raise InputError(f"{field_name} accepts at most {max_items} {item_label}s")
    return sorted(result)


def normalize_subjects(values: tp.Sequence[str], *, max_items: int = 64) -> list[str]:
    return _normalize_string_set(values, "shared_with", "subject", 128, max_items)


def normalize_tags(values: tp.Sequence[str], *, max_items: int = 32) -> list[str]:
    return _normalize_string_set(values, "tag_filter", "tag", 64, max_items)


def _vtext(
    value: tp.Any, field_name: str, max_len: int = 128, *, required: bool = False, allow_empty: bool = False
) -> str | None:
    if not isinstance(value, str):
        if value is None and not required:
            return "" if allow_empty else None
        raise InputError(f"{field_name} must be a string")
    if not (cleaned := value.strip()):
        if required:
            raise InputError(f"{field_name} must not be empty")
        return "" if allow_empty else None
    if len(cleaned) > max_len:
        raise InputError(f"{field_name} must be at most {max_len} characters")
    return cleaned


def _vreq(value: tp.Any, field_name: str, max_len: int = 128) -> str:
    res = _vtext(value, field_name, max_len, required=True)
    assert res is not None
    return res


def _vfloat(value: float | None, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise InputError(f"{field_name} must be a finite number")
    return float(value)


def _vstep(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InputError("step_ref must be a non-negative integer")
    return value


def _vbool(value: tp.Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise InputError(f"{field_name} must be a boolean")
    return value


def _norm_scope(org_id: str, project_id: str) -> tuple[str, str]:
    return _vreq(org_id, "org_id"), _vreq(project_id, "project_id")


def can_view(
    principal_subject: str, *, owner: str | None, visibility: str, shared_with: tp.Sequence[str], is_admin: bool
) -> bool:
    return bool(
        is_admin
        or visibility == "team"
        or (owner and owner == principal_subject)
        or (visibility == "shared" and principal_subject in shared_with)
    )


def can_manage(principal_subject: str, *, owner: str | None, is_admin: bool) -> bool:
    return bool(is_admin or (bool(owner) and owner == principal_subject))


def _row_dict(row: sqlite3.Row, json_cols: tuple[str, ...] = (), bool_cols: tuple[str, ...] = ()) -> dict[str, tp.Any]:
    out = dict(row)
    for col in json_cols:
        out[col.removesuffix("_json")] = json.loads(out.pop(col))
    for col in bool_cols:
        out[col] = bool(out[col])
    return out


_FieldSpec: tp.TypeAlias = tuple[str, tp.Any, tp.Callable[[tp.Any], tp.Any]]
_OVERLAY_SPECS: tuple[_FieldSpec, ...] = (
    ("owner", None, lambda v: _vtext(v, "owner")),
    ("visibility", "team", validate_visibility),
    ("shared_with", (), normalize_subjects),
    ("experiment_id", None, lambda v: _vtext(v, "experiment_id")),
    ("pinned", False, lambda v: _vbool(v, "pinned")),
)
_EXPERIMENT_SPECS: tuple[_FieldSpec, ...] = (
    ("name", _UNSET, lambda v: _vreq(v, "name", 160)),
    ("subject", "", lambda v: _vtext(v, "subject", 120, allow_empty=True)),
    ("kind", "experiment", validate_experiment_kind),
    ("description", "", lambda v: _vtext(v, "description", 4000, allow_empty=True)),
    ("metric_key", None, lambda v: _vtext(v, "metric_key", 128)),
    ("goal", "min", validate_goal),
    ("target_value", None, lambda v: _vfloat(v, "target_value")),
    ("group_filter", None, lambda v: _vtext(v, "group_filter", 256)),
    ("tag_filter", (), normalize_tags),
    ("visibility", "team", validate_visibility),
    ("shared_with", (), normalize_subjects),
    ("pinned_baseline_run_id", None, lambda v: _vtext(v, "pinned_baseline_run_id", 128)),
)


def _resolve_fields(
    specs: tuple[_FieldSpec, ...],
    raw: tp.Mapping[str, tp.Any],
    existing: tp.Mapping[str, tp.Any] | None = None,
    *,
    json_keys: tuple[str, ...] = (),
    bool_keys: tuple[str, ...] = (),
    strict_label: str | None = None,
) -> dict[str, tp.Any]:
    if strict_label and (unknown := set(raw) - {k for k, _, _ in specs}):
        raise TypeError(f"unexpected {strict_label} keyword arguments: {sorted(unknown)}")
    out = {
        k: (existing[k] if existing is not None and k in existing else fn(default))
        if (val := raw.get(k, _UNSET)) is _UNSET
        else fn(val)
        for k, default, fn in specs
    }
    for key in json_keys:
        out[f"{key}_json"] = json.dumps(out.pop(key))
    for key in bool_keys:
        out[key] = int(out[key])
    return out


def _require_speedrun_target(fields: tp.Mapping[str, tp.Any]) -> None:
    if fields["kind"] == "speedrun" and (fields["metric_key"] is None or fields["target_value"] is None):
        raise InputError("a speedrun ranks runs by time to reach a target, so it needs metric_key and target_value")


class CollaborationStore:
    """Thread-safe SQLite store with bounded read pooling for runs, experiments, speedruns, and team notes."""

    def __init__(self, db_path: str | Path = ":memory:", *, max_read_connections: int = 4) -> None:
        if (
            isinstance(max_read_connections, bool)
            or not isinstance(max_read_connections, int)
            or max_read_connections < 1
        ):
            raise ValueError("max_read_connections must be a positive integer")
        self._lock = threading.RLock()
        self._pool_lock = threading.Lock()
        self._is_memory = str(db_path) == ":memory:"
        self.db_path: Path | None = None if self._is_memory else Path(db_path).expanduser().resolve()
        self._max_read_connections = max_read_connections
        self._read_semaphore = threading.BoundedSemaphore(max_read_connections)
        self._read_pool: collections.deque[sqlite3.Connection] = collections.deque()
        self._all_read_conns: set[sqlite3.Connection] = set()
        self._pool_generation = 0
        self._memory_conn: sqlite3.Connection | None = None
        self._write_conn: sqlite3.Connection | None = None
        self._init_schema()

    @property
    def max_read_connections(self) -> int:
        return self._max_read_connections

    @property
    def open_connection_count(self) -> int:
        with self._lock, self._pool_lock:
            return len(self._all_read_conns) + int(self._memory_conn is not None) + int(self._write_conn is not None)

    def __enter__(self) -> CollaborationStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _open_connection(self, *, read_only: bool) -> sqlite3.Connection:
        target: str | Path = ":memory:"
        if not self._is_memory:
            assert self.db_path is not None
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            target = self.db_path
        conn = sqlite3.connect(target, timeout=30, check_same_thread=False)
        try:
            conn.row_factory = sqlite3.Row
            pragmas: tuple[str, ...] = ("PRAGMA busy_timeout = 30000", "PRAGMA foreign_keys = ON")
            if not self._is_memory:
                pragmas += ("PRAGMA cache_size = -4000", "PRAGMA temp_store = MEMORY")
                pragmas += (
                    ("PRAGMA query_only = ON",)
                    if read_only
                    else ("PRAGMA journal_mode = WAL", "PRAGMA synchronous = NORMAL")
                )
            for p in pragmas:
                conn.execute(p)
        except BaseException:
            conn.close()
            raise
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._open_connection(read_only=False)
            try:
                conn.executescript(_SCHEMA)
            except BaseException:
                conn.close()
                raise
            if self._is_memory:
                self._memory_conn = conn
            else:
                self._write_conn = conn

    def close(self) -> None:
        with self._lock:
            for attr in ("_memory_conn", "_write_conn"):
                if (conn := getattr(self, attr)) is not None:
                    try:
                        conn.close()
                    finally:
                        setattr(self, attr, None)
            with self._pool_lock:
                self._pool_generation += 1
                idle = list(self._read_pool)
                self._read_pool.clear()
                self._all_read_conns.difference_update(idle)
            for conn in idle:
                _close_quietly(conn)

    @contextmanager
    def _write_connection(self) -> tp.Iterator[sqlite3.Connection]:
        with self._lock:
            if self._is_memory:
                if self._memory_conn is None:
                    self._init_schema()
                assert self._memory_conn is not None
                with self._memory_conn:
                    yield self._memory_conn
                return
            if self._write_conn is None:
                self._write_conn = self._open_connection(read_only=False)
            conn = self._write_conn
            try:
                with conn:
                    yield conn
            except sqlite3.DatabaseError:
                self._write_conn = None
                _close_quietly(conn)
                raise

    @contextmanager
    def _read_connection(self) -> tp.Iterator[sqlite3.Connection]:
        if self._is_memory:
            with self._write_connection() as conn:
                yield conn
            return
        self._read_semaphore.acquire()
        conn: sqlite3.Connection | None = None
        acquired_gen = 0
        healthy = True
        try:
            with self._pool_lock:
                acquired_gen = self._pool_generation
                if self._read_pool:
                    conn = self._read_pool.popleft()
            if conn is None:
                conn = self._open_connection(read_only=True)
                with self._pool_lock:
                    self._all_read_conns.add(conn)
            try:
                yield conn
            except sqlite3.DatabaseError:
                healthy = False
                raise
        finally:
            if conn is not None:
                should_close = not healthy
                with self._pool_lock:
                    if not should_close and acquired_gen == self._pool_generation:
                        self._read_pool.append(conn)
                    else:
                        should_close = True
                        self._all_read_conns.discard(conn)
                if should_close:
                    _close_quietly(conn)
            self._read_semaphore.release()

    @contextmanager
    def _connection(self) -> tp.Iterator[sqlite3.Connection]:
        with self._write_connection() as conn:
            yield conn

    def _get_scoped(
        self,
        table: str,
        id_col: str,
        field_name: str,
        org_id: str,
        project_id: str,
        item_id: str,
        json_cols: tuple[str, ...] = (),
        bool_cols: tuple[str, ...] = (),
    ) -> dict[str, tp.Any] | None:
        org, proj, norm_id = *_norm_scope(org_id, project_id), _vreq(item_id, field_name)
        with self._read_connection() as db:
            row = db.execute(
                f"SELECT * FROM {table} WHERE org_id = ? AND project_id = ? AND {id_col} = ?", (org, proj, norm_id)
            ).fetchone()
            return _row_dict(row, json_cols, bool_cols) if row is not None else None

    def _list_scoped(
        self,
        table: str,
        org_id: str,
        project_id: str,
        filters: list[tuple[str, tp.Any]],
        order_by: str,
        json_cols: tuple[str, ...] = (),
        limit: int | None = None,
    ) -> list[dict[str, tp.Any]]:
        org, proj = _norm_scope(org_id, project_id)
        clauses = ["org_id = ?", "project_id = ?", *(c for c, _ in filters)]
        params: list[tp.Any] = [org, proj, *(v for _, v in filters)]
        sql = f"SELECT * FROM {table} WHERE {' AND '.join(clauses)} ORDER BY {order_by}" + (
            " LIMIT ?" if limit is not None else ""
        )
        if limit is not None:
            params.append(limit)
        with self._read_connection() as db:
            return [_row_dict(r, json_cols) for r in db.execute(sql, params).fetchall()]

    def get_run_overlay(self, org_id: str, project_id: str, run_id: str) -> dict[str, tp.Any] | None:
        return self._get_scoped(
            "run_overlays", "run_id", "run_id", org_id, project_id, run_id, _OVERLAY_JSON, _OVERLAY_BOOL
        )

    def list_run_overlays(self, org_id: str, project_id: str) -> dict[str, dict[str, tp.Any]]:
        org, proj = _norm_scope(org_id, project_id)
        with self._read_connection() as db:
            rows = db.execute("SELECT * FROM run_overlays WHERE org_id = ? AND project_id = ?", (org, proj)).fetchall()
            return {r["run_id"]: _row_dict(r, _OVERLAY_JSON, _OVERLAY_BOOL) for r in rows}

    def upsert_run_overlay(
        self,
        org_id: str,
        project_id: str,
        run_id: str,
        *,
        updated_by: str,
        owner: str | None = _UNSET,
        visibility: str = _UNSET,
        shared_with: tp.Sequence[str] = _UNSET,
        experiment_id: str | None = _UNSET,
        pinned: bool = _UNSET,
    ) -> dict[str, tp.Any]:
        raw = {
            "owner": owner,
            "visibility": visibility,
            "shared_with": shared_with,
            "experiment_id": experiment_id,
            "pinned": pinned,
        }
        org, proj, run, actor = (
            *_norm_scope(org_id, project_id),
            _vreq(run_id, "run_id"),
            _vreq(updated_by, "updated_by"),
        )
        with self._connection() as db:
            row0 = db.execute(
                "SELECT * FROM run_overlays WHERE org_id = ? AND project_id = ? AND run_id = ?", (org, proj, run)
            ).fetchone()
            ex = _row_dict(row0, _OVERLAY_JSON, _OVERLAY_BOOL) if row0 is not None else None
            params = {
                **_resolve_fields(_OVERLAY_SPECS, raw, ex, json_keys=("shared_with",), bool_keys=("pinned",)),
                "org_id": org,
                "project_id": proj,
                "run_id": run,
                "updated_at": _utcnow_iso(),
                "updated_by": actor,
            }
            row = db.execute(_OVERLAY_UPSERT_SQL, params).fetchone()
            assert row is not None
            return _row_dict(row, _OVERLAY_JSON, _OVERLAY_BOOL)

    def create_experiment(
        self, org_id: str, project_id: str, *, name: str, owner: str, **fields: tp.Any
    ) -> dict[str, tp.Any]:
        org, proj, now = *_norm_scope(org_id, project_id), _utcnow_iso()
        resolved = _resolve_fields(
            _EXPERIMENT_SPECS,
            {"name": name, **fields},
            json_keys=("tag_filter", "shared_with"),
            strict_label="experiment",
        )
        _require_speedrun_target(resolved)
        params = {
            **resolved,
            "id": f"exp_{uuid.uuid4().hex[:12]}",
            "org_id": org,
            "project_id": proj,
            "owner": _vreq(owner, "owner"),
            "created_at": now,
            "updated_at": now,
        }
        with self._connection() as db:
            row = db.execute(_EXP_INSERT_SQL, params).fetchone()
            assert row is not None
            return _row_dict(row, _EXP_JSON)

    def get_experiment(self, org_id: str, project_id: str, exp_id: str) -> dict[str, tp.Any] | None:
        return self._get_scoped("experiments", "id", "exp_id", org_id, project_id, exp_id, _EXP_JSON)

    def list_experiments(
        self,
        org_id: str,
        project_id: str,
        *,
        kind: str | None = None,
        subject: str | None = None,
        visibility: str | None = None,
    ) -> list[dict[str, tp.Any]]:
        filters: list[tuple[str, tp.Any]] = []
        if kind is not None:
            filters.append(("kind = ?", validate_experiment_kind(kind)))
        if subject is not None and subject.strip():
            filters.append(("LOWER(subject) = LOWER(?)", subject.strip()))
        if visibility is not None:
            filters.append(("visibility = ?", validate_visibility(visibility)))
        return self._list_scoped("experiments", org_id, project_id, filters, "updated_at DESC, id ASC", _EXP_JSON)

    def update_experiment(self, org_id: str, project_id: str, exp_id: str, **fields: tp.Any) -> dict[str, tp.Any] | None:
        org, proj, exp = *_norm_scope(org_id, project_id), _vreq(exp_id, "exp_id")
        with self._connection() as db:
            row0 = db.execute(
                "SELECT * FROM experiments WHERE id = ? AND org_id = ? AND project_id = ?", (exp, org, proj)
            ).fetchone()
            if row0 is None:
                return None
            resolved = _resolve_fields(
                _EXPERIMENT_SPECS,
                fields,
                _row_dict(row0, _EXP_JSON),
                json_keys=("tag_filter", "shared_with"),
                strict_label="experiment",
            )
            # Speedruns saved before this rule can still be renamed or shared.
            if fields.keys() & {"kind", "metric_key", "target_value"}:
                _require_speedrun_target(resolved)
            params = {**resolved, "updated_at": _utcnow_iso(), "id": exp, "org_id": org, "project_id": proj}
            row = db.execute(
                f"UPDATE experiments SET {_EXP_UPDATE_SQL} "
                "WHERE id = :id AND org_id = :org_id AND project_id = :project_id RETURNING *",
                params,
            ).fetchone()
            assert row is not None
            return _row_dict(row, _EXP_JSON)

    def delete_experiment(self, org_id: str, project_id: str, exp_id: str) -> bool:
        org, proj, exp = *_norm_scope(org_id, project_id), _vreq(exp_id, "exp_id")
        with self._connection() as db:
            if not db.execute(
                "DELETE FROM experiments WHERE id = ? AND org_id = ? AND project_id = ?", (exp, org, proj)
            ).rowcount:
                return False
            db.execute(
                "UPDATE run_overlays SET experiment_id = NULL WHERE org_id = ? AND project_id = ? AND experiment_id = ?",
                (org, proj, exp),
            )
            db.execute(
                "DELETE FROM notes WHERE org_id = ? AND project_id = ? AND target_type = 'experiment' AND target_id = ?",
                (org, proj, exp),
            )
            return True

    def create_note(
        self,
        org_id: str,
        project_id: str,
        *,
        target_type: str,
        target_id: str,
        author: str,
        body: str,
        metric_ref: str | None = None,
        step_ref: int | None = None,
    ) -> dict[str, tp.Any]:
        org, proj = _norm_scope(org_id, project_id)
        params = (
            f"note_{uuid.uuid4().hex[:12]}",
            org,
            proj,
            validate_note_target_type(target_type),
            _vreq(target_id, "target_id"),
            _vreq(author, "author"),
            _vreq(body, "body", 4000),
            _vtext(metric_ref, "metric_ref"),
            _vstep(step_ref),
            _utcnow_iso(),
        )
        with self._connection() as db:
            row = db.execute(
                "INSERT INTO notes (id, org_id, project_id, target_type, target_id, author, body, metric_ref, "
                "step_ref, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING *",
                params,
            ).fetchone()
            assert row is not None
            return dict(row)

    def get_note(self, org_id: str, project_id: str, note_id: str) -> dict[str, tp.Any] | None:
        return self._get_scoped("notes", "id", "note_id", org_id, project_id, note_id)

    def list_notes(
        self,
        org_id: str,
        project_id: str,
        *,
        target_type: str | None = None,
        target_id: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, tp.Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise InputError("limit must be an integer between 1 and 1000")
        filters: list[tuple[str, tp.Any]] = []
        if target_type is not None:
            filters.append(("target_type = ?", validate_note_target_type(target_type)))
        if target_id is not None:
            filters.append(("target_id = ?", _vreq(target_id, "target_id")))
        return self._list_scoped("notes", org_id, project_id, filters, "created_at DESC, id DESC", limit=limit)

    def delete_note(self, org_id: str, project_id: str, note_id: str) -> bool:
        org, proj, note = *_norm_scope(org_id, project_id), _vreq(note_id, "note_id")
        with self._connection() as db:
            return (
                db.execute(
                    "DELETE FROM notes WHERE id = ? AND org_id = ? AND project_id = ?", (note, org, proj)
                ).rowcount
                > 0
            )

    def count_notes_by_target(self, org_id: str, project_id: str, target_type: str) -> dict[str, int]:
        org, proj, tt = *_norm_scope(org_id, project_id), validate_note_target_type(target_type)
        with self._read_connection() as db:
            rows = db.execute(
                "SELECT target_id, COUNT(*) AS cnt FROM notes "
                "WHERE org_id = ? AND project_id = ? AND target_type = ? GROUP BY target_id",
                (org, proj, tt),
            ).fetchall()
            return {r["target_id"]: int(r["cnt"]) for r in rows}


__all__ = (
    "VALID_EXPERIMENT_KINDS",
    "VALID_GOALS",
    "VALID_NOTE_TARGETS",
    "VALID_VISIBILITIES",
    "CollaborationStore",
    "can_manage",
    "can_view",
    "normalize_subjects",
    "normalize_tags",
    "validate_experiment_kind",
    "validate_goal",
    "validate_note_target_type",
    "validate_visibility",
)
