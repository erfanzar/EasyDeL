# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Rebuildable SQLite index over immutable tracking segments.

The database is disposable: all timestamps, ordering and values come from the
store, never from ingestion order. Write transactions serialize on a
process-local lock while file-backed WAL readers acquire isolated read-only
snapshots without waiting on concurrent readers or background scans.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import tempfile
import threading
import time
import typing as tp
import weakref
import zlib
from collections import deque
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from eyvan.track._format import (
    FINISH_STATUSES,
    FORMAT_VERSION,
    META_OPS,
    STREAMS,
    SegmentName,
    decode_segment,
    decode_value,
    validate_run_id,
)
from eyvan.track._store import TrackingStore, TrackingStoreError
from eyvan.track.tracker import aggregates, phase2, phase3, phase3_records
from eyvan.track.tracker.phase3_index import PhaseThreeIndexMixin
from eyvan.track.tracker.records import integer, validate_episode, validate_histogram

_METRIC_KEY = re.compile(r"[A-Za-z0-9_./-]{1,128}")
_DROP_KEYS = ("keys", "rate", "invalid", "queue")
_VALID_VISIBILITIES = frozenset({"private", "shared", "team"})
_PRESERVE_IDENTITY_IF_NONE = frozenset({"workload_id", "owner", "visibility", "experiment"})
_IMMUTABLE_FIRST_IDENTITY = frozenset({"owner", "visibility"})
_MAX_LATEST_METRICS = 256
_RECORD_STATS_TABLES = ("scalar_records", "histogram_records", "episode_records", "content_records")
_RUN_RECORD_STATS_SQL = (
    "SELECT attempt, MIN(first_t) first_t, MAX(last_t) last_t, "
    "MIN(first_step) first_step, MAX(last_step) last_step FROM ("
    + " UNION ALL ".join(
        f"SELECT s.attempt, MIN(r.t) first_t, MAX(r.t) last_t, "
        f"MIN(r.step) first_step, MAX(r.step) last_step "
        f"FROM segments s JOIN {table} r USING(segment) "
        f"WHERE s.org = ? AND s.project = ? AND s.run = ? GROUP BY s.attempt"
        for table in _RECORD_STATS_TABLES
    )
    + ") GROUP BY attempt"
)
_PROJECT_RECORD_STATS_SQL = (
    "SELECT run, attempt, MIN(first_t) first_t, MAX(last_t) last_t, "
    "MIN(first_step) first_step, MAX(last_step) last_step FROM ("
    + " UNION ALL ".join(
        f"SELECT s.run, s.attempt, MIN(r.t) first_t, MAX(r.t) last_t, "
        f"MIN(r.step) first_step, MAX(r.step) last_step "
        f"FROM segments s JOIN {table} r USING(segment) "
        f"WHERE s.org = ? AND s.project = ? GROUP BY s.run, s.attempt"
        for table in _RECORD_STATS_TABLES
    )
    + ") GROUP BY run, attempt"
)
_LATEST_METRIC_PRIORITY_SQL = """CASE
    WHEN metric LIKE 'grad_norm/parameters/%'
      OR metric LIKE 'parameters/%'
      OR metric LIKE 'weights/%'
      OR metric LIKE 'activations/%' THEN 3
    WHEN metric LIKE 'grad_norm/%' THEN 2
    WHEN metric LIKE 'train/%'
      OR metric LIKE 'eval/%'
      OR metric LIKE 'val/%'
      OR metric LIKE 'rl/%'
      OR metric LIKE 'reward%'
      OR metric LIKE 'loss%' THEN 0
    ELSE 1
  END"""
_SCHEMA = """
CREATE TABLE IF NOT EXISTS segments (
    segment TEXT PRIMARY KEY, org TEXT NOT NULL, project TEXT NOT NULL, run TEXT NOT NULL,
    stream TEXT NOT NULL, attempt INTEGER NOT NULL, rank INTEGER NOT NULL,
    writer TEXT NOT NULL, seq INTEGER NOT NULL, error TEXT
);
CREATE INDEX IF NOT EXISTS segments_scope ON segments(org, project, run);
CREATE TABLE IF NOT EXISTS metadata (
    segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    t REAL NOT NULL, op TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY(segment, line)
);
CREATE TABLE IF NOT EXISTS scalar_records (
    segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    step INTEGER NOT NULL, t REAL NOT NULL, axes TEXT NOT NULL,
    PRIMARY KEY(segment, line)
);
CREATE TABLE IF NOT EXISTS scalars (
    segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    metric TEXT NOT NULL, step INTEGER NOT NULL, t REAL NOT NULL, value REAL,
    axes TEXT NOT NULL, PRIMARY KEY(segment, line, metric)
);
CREATE INDEX IF NOT EXISTS scalar_metric ON scalars(metric, segment, step);
CREATE TABLE IF NOT EXISTS latest_scalars (
    org TEXT NOT NULL, project TEXT NOT NULL, run TEXT NOT NULL,
    metric TEXT NOT NULL, rank INTEGER NOT NULL,
    step INTEGER NOT NULL, attempt INTEGER NOT NULL, seq INTEGER NOT NULL,
    line INTEGER NOT NULL, writer TEXT NOT NULL, value REAL NOT NULL,
    PRIMARY KEY(org, project, run, metric, rank)
);
CREATE INDEX IF NOT EXISTS latest_scalars_scope ON latest_scalars(org, project, run, metric, rank);
CREATE TABLE IF NOT EXISTS run_metrics (
    org TEXT NOT NULL, project TEXT NOT NULL, run TEXT NOT NULL, metric TEXT NOT NULL,
    PRIMARY KEY(org, project, run, metric)
);
CREATE TABLE IF NOT EXISTS scan_state (id INTEGER PRIMARY KEY CHECK(id = 1), last_scan_at REAL);
"""


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Outcome of a scan; corrupt segments count as ingested, but not as data."""

    ingested_segments: int
    indexed_segments: int
    errors: int
    last_scan_at: float


def _finite(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


def _count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("expected a nonnegative integer")
    # SQLite INTEGER is signed 64-bit; reject the segment instead of stopping a scan.
    if value > 2**63 - 1:
        raise ValueError("integer exceeds index range")
    return value


def _metric(value: object) -> str:
    if not isinstance(value, str) or not _METRIC_KEY.fullmatch(value):
        raise ValueError("invalid metric or axis name")
    return value


def _validate_records(stream: str, records: list[dict[str, object]]) -> list[dict[str, tp.Any]]:
    validated: list[dict[str, tp.Any]] = []
    for record in records:
        if stream in phase3_records.STREAMS:
            validated.append(phase3_records.validate_record(stream, record))
            continue
        if stream == "hist":
            validated.append(validate_histogram(record))
            continue
        if stream == "episodes":
            validated.append(validate_episode(record))
            continue
        t = _finite(record.get("t"))
        if stream == "scalars":
            step = _count(record.get("step"))
            values = record.get("v")
            axes = record.get("x", {})
            if not isinstance(values, dict) or not isinstance(axes, dict):
                raise ValueError("scalar values and axes must be objects")
            validated.append(
                {
                    "step": step,
                    "t": t,
                    "v": {_metric(key): decode_value(value) for key, value in values.items()},
                    "x": {_metric(key): _finite(value) for key, value in axes.items()},
                }
            )
            continue
        op = record.get("op")
        if not isinstance(op, str):
            raise ValueError("metadata operation must be a string")
        if op not in META_OPS:
            continue  # Additive metadata operations do not break older readers.
        if op == "start":
            if record.get("fmt", FORMAT_VERSION) != FORMAT_VERSION:
                raise ValueError("unsupported tracking format version")
            for field in ("name", "group", "workload_id", "owner", "experiment"):
                if record.get(field) is not None and not isinstance(record[field], str):
                    raise ValueError("invalid run identity metadata")
            if record.get("visibility") is not None and (
                not isinstance(record["visibility"], str) or record["visibility"] not in _VALID_VISIBILITIES
            ):
                raise ValueError("invalid run visibility metadata")
            if "tags" in record and (
                not isinstance(record["tags"], list) or not all(isinstance(tag, str) for tag in record["tags"])
            ):
                raise ValueError("run tags must be strings")
        elif op in {"config", "summary"}:
            if not isinstance(record.get(op), dict):
                raise ValueError(f"{op} must be an object")
        elif op == "finish":
            if record.get("status") not in FINISH_STATUSES:
                raise ValueError("invalid terminal run status")
        elif op == "stats":
            _count(record.get("records"))
            _count(record.get("spilled"))
            drops = record.get("dropped")
            if not isinstance(drops, dict):
                raise ValueError("dropped stats must be an object")
            for key in _DROP_KEYS:
                _count(drops.get(key, 0))
        # Reject non-standard JSON such as NaN even in nested metadata values.
        json.dumps(record, allow_nan=False, ensure_ascii=False).encode("utf-8")
        validated.append({**record, "t": t})
    return validated


def _segment_identity(key: str) -> tuple[str, str, str, str, SegmentName] | None:
    parts = key.split("/")
    if len(parts) != 5 or parts[3] not in STREAMS:
        return None
    org, project, run, stream, filename = parts
    try:
        for value in (org, project, run):
            validate_run_id(value)
        name = SegmentName.parse(filename)
    except ValueError:
        return None
    return (org, project, run, stream, name) if name is not None else None


def _drain_pooled_connections(pool: deque[sqlite3.Connection], lock: threading.Lock) -> None:
    """Close every idle pooled SQLite connection without raising."""

    with lock:
        drained = list(pool)
        pool.clear()
    for conn in drained:
        with suppress(sqlite3.Error):
            conn.close()


class TrackingIndex(PhaseThreeIndexMixin):
    """Disposable, thread-safe tracking index backed by a local SQLite file."""

    def __init__(self, db_path: str | Path, *, max_read_connections: int = 8) -> None:
        if (
            isinstance(max_read_connections, bool)
            or not isinstance(max_read_connections, int)
            or max_read_connections < 1
        ):
            raise ValueError("max_read_connections must be a positive integer")
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path) if self._is_memory else Path(db_path).expanduser().resolve()
        self._lock = threading.RLock()
        self._scan_lock = threading.Lock()
        self._memory_conn: sqlite3.Connection | None = None
        self._max_read_connections = max_read_connections
        self._read_pool_lock = threading.Lock()
        self._read_pool_semaphore = threading.BoundedSemaphore(max_read_connections)
        self._read_pool: deque[sqlite3.Connection] = deque()
        self._read_pool_generation = 0
        self._closed = False
        self._finalizer = weakref.finalize(self, _drain_pooled_connections, self._read_pool, self._read_pool_lock)
        self._init_schema()
        with self._connection() as db:
            phase3.populate_summaries(db)
            self._populate_latest_scalars(db)
            self._populate_run_metrics(db)

    def _invalidate_read_pool(self) -> None:
        """Close all idle read connections and bump generation so in-flight handles close on return."""

        with self._read_pool_lock:
            self._read_pool_generation += 1
            drained = list(self._read_pool)
            self._read_pool.clear()
        for conn in drained:
            with suppress(sqlite3.Error):
                conn.close()

    def close(self) -> None:
        """Close all pooled read connections and release database handles."""

        with self._read_pool_lock:
            self._closed = True
            self._read_pool_generation += 1
            drained = list(self._read_pool)
            self._read_pool.clear()
        for conn in drained:
            with suppress(sqlite3.Error):
                conn.close()
        with self._lock:
            if self._memory_conn is not None:
                with suppress(sqlite3.Error):
                    self._memory_conn.close()
                self._memory_conn = None

    def __enter__(self) -> TrackingIndex:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        """Create schema and enable WAL mode once when opening the index."""

        with self._lock:
            if self._is_memory:
                conn = sqlite3.connect(":memory:", check_same_thread=False)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA foreign_keys = ON")
                conn.execute("PRAGMA busy_timeout = 30000")
                conn.executescript(_SCHEMA + phase2.SCHEMA + phase3.SCHEMA)
                self._memory_conn = conn
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.db_path, timeout=30)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
                conn.execute("PRAGMA busy_timeout = 30000")
                conn.execute("PRAGMA foreign_keys = ON")
                conn.executescript(_SCHEMA + phase2.SCHEMA + phase3.SCHEMA)
            finally:
                conn.close()

    @staticmethod
    def _populate_latest_scalars(db: sqlite3.Connection) -> None:
        """Backfill ``latest_scalars`` for any run/metric/rank missing from the materialized table."""

        missing = db.execute(
            """SELECT 1
               FROM scalars v
               JOIN segments s USING(segment)
               WHERE v.value IS NOT NULL
                 AND NOT EXISTS (
                     SELECT 1 FROM latest_scalars ls
                     WHERE ls.org = s.org AND ls.project = s.project AND ls.run = s.run
                       AND ls.metric = v.metric AND ls.rank = s.rank
                 )
               LIMIT 1"""
        ).fetchone()
        if missing is None:
            return
        db.execute(
            """INSERT OR REPLACE INTO latest_scalars
               (org, project, run, metric, rank, step, attempt, seq, line, writer, value)
               SELECT org, project, run, metric, rank, step, attempt, seq, line, writer, value
               FROM (
                   SELECT s.org, s.project, s.run, v.metric, s.rank, v.step, s.attempt, s.seq,
                          v.line, s.writer, v.value,
                          ROW_NUMBER() OVER (
                              PARTITION BY s.org, s.project, s.run, v.metric, s.rank
                              ORDER BY v.step DESC, s.attempt DESC, s.seq DESC, v.line DESC, s.writer DESC
                          ) AS rn
                   FROM scalars v
                   JOIN segments s USING(segment)
                   WHERE v.value IS NOT NULL
                     AND NOT EXISTS (
                         SELECT 1 FROM latest_scalars ls
                         WHERE ls.org = s.org AND ls.project = s.project AND ls.run = s.run
                           AND ls.metric = v.metric AND ls.rank = s.rank
                     )
               )
               WHERE rn = 1"""
        )

    @staticmethod
    def _populate_run_metrics(db: sqlite3.Connection) -> None:
        """Backfill ``run_metrics`` for any run/metric missing from the materialized table."""

        missing = db.execute(
            """SELECT 1
               FROM (SELECT DISTINCT metric, segment FROM scalars) v
               JOIN segments s USING(segment)
               WHERE NOT EXISTS (
                   SELECT 1 FROM run_metrics rm
                   WHERE rm.org = s.org AND rm.project = s.project
                     AND rm.run = s.run AND rm.metric = v.metric
               )
               LIMIT 1"""
        ).fetchone()
        if missing is None:
            return
        db.execute(
            """INSERT OR IGNORE INTO run_metrics (org, project, run, metric)
               SELECT DISTINCT s.org, s.project, s.run, v.metric
               FROM (SELECT DISTINCT metric, segment FROM scalars) v
               JOIN segments s USING(segment)
               WHERE NOT EXISTS (
                   SELECT 1 FROM run_metrics rm
                   WHERE rm.org = s.org AND rm.project = s.project
                     AND rm.run = s.run AND rm.metric = v.metric
               )"""
        )

    @contextmanager
    def _connection(self) -> tp.Iterator[sqlite3.Connection]:
        with self._lock:
            if self._is_memory:
                if self._memory_conn is None:
                    self._init_schema()
                assert self._memory_conn is not None
                with self._memory_conn:
                    yield self._memory_conn
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.db_path, timeout=30)
            connection.row_factory = sqlite3.Row
            try:
                connection.execute("PRAGMA foreign_keys = ON")
                connection.execute("PRAGMA busy_timeout = 30000")
                with connection:
                    yield connection
            finally:
                connection.close()

    def _open_readonly_connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30, isolation_level=None, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA busy_timeout = 30000")
            connection.execute("PRAGMA query_only = ON")
            connection.execute("PRAGMA cache_size = -4000")
            connection.execute("PRAGMA temp_store = MEMORY")
        except BaseException:
            connection.close()
            raise
        return connection

    @contextmanager
    def _read_connection(self) -> tp.Iterator[sqlite3.Connection]:
        """Acquire a pooled consistent read-only snapshot connection.

        File-backed indexes run in WAL mode with a bounded pool of reusable
        read-only connections (``PRAGMA query_only = ON`` + ``BEGIN``) without
        acquiring ``self._lock``. Concurrent HTTP reads and background ``scan()``
        writes therefore proceed in parallel without opening a new SQLite handle
        per request or tearing multi-query snapshots. In-memory indexes share
        one connection and continue synchronizing on ``self._lock``.
        """

        if self._is_memory:
            with self._lock:
                if self._closed:
                    raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
                if self._memory_conn is None:
                    self._init_schema()
                assert self._memory_conn is not None
                yield self._memory_conn
            return

        self._read_pool_semaphore.acquire()
        connection: sqlite3.Connection | None = None
        generation = 0
        healthy = True
        try:
            with self._read_pool_lock:
                if self._closed:
                    raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
                generation = self._read_pool_generation
                if self._read_pool:
                    connection = self._read_pool.pop()
            if connection is None:
                connection = self._open_readonly_connection()
            try:
                connection.execute("BEGIN")
            except sqlite3.Error:
                with suppress(sqlite3.Error):
                    connection.close()
                connection = self._open_readonly_connection()
                connection.execute("BEGIN")
            yield connection
        except BaseException:
            healthy = False
            raise
        finally:
            if connection is not None:
                try:
                    if connection.in_transaction:
                        connection.execute("ROLLBACK")
                except sqlite3.Error:
                    healthy = False
                requeued = False
                if healthy:
                    with self._read_pool_lock:
                        if (
                            not self._closed
                            and generation == self._read_pool_generation
                            and len(self._read_pool) < self._max_read_connections
                        ):
                            self._read_pool.append(connection)
                            requeued = True
                if not requeued:
                    with suppress(sqlite3.Error):
                        connection.close()
            self._read_pool_semaphore.release()

    def scan_state(self) -> dict[str, int | float | None]:
        """Return the remembered segment count and last successful scan time."""

        with self._read_connection() as db:
            row = db.execute("SELECT last_scan_at FROM scan_state WHERE id = 1").fetchone()
            return {
                "indexed_segments": db.execute("SELECT COUNT(*) FROM segments").fetchone()[0],
                "last_scan_at": row[0] if row else None,
            }

    def scan(self, store: TrackingStore) -> ScanResult:
        """Ingest unseen segment keys, isolating corrupt segments from valid ones.

        A download failure is retried on the next scan, not remembered as corrupt.
        Invalid compressed data or records are remembered with a credential-free
        diagnostic and never prevent other segments from being indexed.
        """

        ingested = errors = 0
        with self._scan_lock:
            with self._read_connection() as db:
                seen = {row[0] for row in db.execute("SELECT segment FROM segments")}
            for key in sorted(store.list()):
                if key in seen or (identity := _segment_identity(key)) is None:
                    continue
                org, project, run, stream, name = identity
                try:
                    data = store.get(key)
                except (TrackingStoreError, FileNotFoundError):
                    continue
                error = None
                try:
                    records = _validate_records(stream, decode_segment(data))
                except (ValueError, TypeError, OverflowError, RecursionError, zlib.error):
                    error = "corrupt or invalid tracking segment"
                    records = []
                    errors += 1
                with self._connection() as db:
                    if db.execute("SELECT 1 FROM segments WHERE segment = ?", (key,)).fetchone():
                        continue
                    db.execute(
                        "INSERT INTO segments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (key, org, project, run, stream, name.attempt, name.rank, name.writer, name.seq, error),
                    )
                    self._insert_records(db, key, stream, records, segment_identity=(org, project, run, name))
                ingested += 1
                seen.add(key)
            now = time.time()
            with self._connection() as db:
                db.execute("INSERT OR REPLACE INTO scan_state VALUES (1, ?)", (now,))
                total = db.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
        return ScanResult(ingested, total, errors, now)

    @staticmethod
    def _insert_records(
        db: sqlite3.Connection,
        key: str,
        stream: str,
        records: list[dict[str, tp.Any]],
        *,
        segment_identity: tuple[str, str, str, SegmentName] | None = None,
    ) -> None:
        latest_finite: dict[str, tuple[int, int, float]] = {}
        seen_metrics: set[str] = set()
        for line, r in enumerate(records):
            payload = json.dumps(r, allow_nan=False) if stream != "scalars" else ""
            if stream in phase3_records.STREAMS:
                db.execute("INSERT INTO content_records VALUES (?, ?, ?, ?, ?)", (key, line, r["step"], r["t"], payload))
                phase3.insert_summary(db, key, line, stream, r)
            elif stream == "meta":
                db.execute("INSERT INTO metadata VALUES (?, ?, ?, ?, ?)", (key, line, r["t"], r["op"], payload))
            elif stream == "hist":
                db.execute(
                    "INSERT INTO histogram_records VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (key, line, r["key"], r["step"], r["t"], json.dumps(r["x"]), payload),
                )
            elif stream == "episodes":
                db.execute(
                    "INSERT INTO episode_records VALUES (?, ?, ?, ?, ?, ?)",
                    (key, line, r["step"], r["t"], json.dumps(r["x"]), payload),
                )
            else:
                db.execute(
                    "INSERT INTO scalar_records VALUES (?, ?, ?, ?, ?)",
                    (key, line, r["step"], r["t"], json.dumps(r["x"])),
                )
                step = r["step"]
                rows_to_insert = []
                axes_json = json.dumps(r["x"])
                for metric, value in r["v"].items():
                    seen_metrics.add(metric)
                    finite_value = value if math.isfinite(value) else None
                    rows_to_insert.append((key, line, metric, step, r["t"], finite_value, axes_json))
                    if finite_value is not None:
                        previous = latest_finite.get(metric)
                        if previous is None or (step, line) >= (previous[0], previous[1]):
                            latest_finite[metric] = (step, line, finite_value)
                db.executemany("INSERT INTO scalars VALUES (?, ?, ?, ?, ?, ?, ?)", rows_to_insert)
        if stream == "scalars" and segment_identity is not None:
            org, project, run, seg_name = segment_identity
            if seen_metrics:
                db.executemany(
                    "INSERT OR IGNORE INTO run_metrics (org, project, run, metric) VALUES (?, ?, ?, ?)",
                    [(org, project, run, metric) for metric in seen_metrics],
                )
            if latest_finite:
                db.executemany(
                    """INSERT INTO latest_scalars
                       (org, project, run, metric, rank, step, attempt, seq, line, writer, value)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(org, project, run, metric, rank) DO UPDATE SET
                           step = excluded.step,
                           attempt = excluded.attempt,
                           seq = excluded.seq,
                           line = excluded.line,
                           writer = excluded.writer,
                           value = excluded.value
                       WHERE (excluded.step, excluded.attempt, excluded.seq, excluded.line, excluded.writer)
                           >= (latest_scalars.step, latest_scalars.attempt, latest_scalars.seq,
                               latest_scalars.line, latest_scalars.writer)""",
                    [
                        (
                            org,
                            project,
                            run,
                            metric,
                            seg_name.rank,
                            step,
                            seg_name.attempt,
                            seg_name.seq,
                            line,
                            seg_name.writer,
                            value,
                        )
                        for metric, (step, line, value) in latest_finite.items()
                    ],
                )

    def rebuild(self, store: TrackingStore) -> ScanResult:
        """Clear only index data and reconstruct it from the authoritative store."""

        # Build beside the live database without holding its query lock. Readers
        # continue to see the complete old snapshot until atomic publication.
        with self._scan_lock:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(prefix=".tracking-rebuild-", dir=self.db_path.parent)
            os.close(descriptor)
            try:
                candidate = TrackingIndex(temporary)
                try:
                    result = candidate.scan(store)
                    # Close pooled read connections on candidate before switching out of WAL.
                    candidate._invalidate_read_pool()
                    # Checkpoint and collapse candidate WAL into a single self-contained file
                    # before replacing the live DB path so no frames are stranded in -wal.
                    with candidate._connection() as cand_db:
                        cand_db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                        cand_db.execute("PRAGMA journal_mode = DELETE")
                finally:
                    candidate.close()
                with self._lock:
                    Path(f"{self.db_path}-wal").unlink(missing_ok=True)
                    Path(f"{self.db_path}-shm").unlink(missing_ok=True)
                    os.replace(temporary, self.db_path)
                    conn = sqlite3.connect(self.db_path, timeout=30)
                    try:
                        conn.execute("PRAGMA journal_mode = WAL")
                        conn.execute("PRAGMA synchronous = NORMAL")
                        conn.execute("PRAGMA busy_timeout = 30000")
                    finally:
                        conn.close()
                    self._invalidate_read_pool()
                return result
            finally:
                Path(temporary).unlink(missing_ok=True)
                Path(f"{temporary}-wal").unlink(missing_ok=True)
                Path(f"{temporary}-shm").unlink(missing_ok=True)

    @staticmethod
    def _scope(org: str, project: str, run: str | None = None) -> tuple[str, ...]:
        return tuple(validate_run_id(value) for value in (org, project, run) if value is not None)

    @staticmethod
    def _apply_start_identity(
        identity: dict[str, tp.Any],
        identity_order: dict[str, tuple[tp.Any, ...]],
        record: dict[str, tp.Any],
        order: tuple[tp.Any, ...],
    ) -> None:
        """Merge one ``start`` metadata record into ``identity``.

        ``owner`` and ``visibility`` lock to the earliest non-``None`` start record
        so a later rogue segment or attempt cannot flip ``private`` to ``team`` or
        hijack ownership. Mutable display fields continue to follow the latest start.
        """

        for key in identity:
            if key not in record:
                continue
            value = record[key]
            if key in _IMMUTABLE_FIRST_IDENTITY:
                if value is None:
                    continue
                if key not in identity_order or order < identity_order[key]:
                    identity[key] = value
                    identity_order[key] = order
            elif (value is not None or key not in _PRESERVE_IDENTITY_IF_NONE) and order > identity_order.get(key, ()):
                identity[key] = value
                identity_order[key] = order

    def run_access_metadata(self, org: str, project: str, run_id: str) -> dict[str, str | None] | None:
        """Return lightweight ``owner``, ``visibility``, and ``workload_id`` for access checks."""

        scope = self._scope(org, project, run_id)
        with self._read_connection() as db:
            exists = db.execute(
                "SELECT 1 FROM segments WHERE org = ? AND project = ? AND run = ? LIMIT 1", scope
            ).fetchone()
            if exists is None:
                return None
            meta = db.execute(
                """SELECT m.t, m.line, m.payload, s.attempt, s.rank, s.writer, s.seq
                   FROM metadata m
                   JOIN segments s USING(segment)
                   WHERE s.org = ? AND s.project = ? AND s.run = ? AND m.op = 'start'
                   ORDER BY m.t, s.attempt, s.seq, m.line, s.rank, s.writer""",
                scope,
            ).fetchall()
        identity: dict[str, tp.Any] = {"owner": None, "visibility": "team", "workload_id": None}
        identity_order: dict[str, tuple[tp.Any, ...]] = {}
        for row in meta:
            record = json.loads(row["payload"])
            order = (row["attempt"], row["t"], row["seq"], row["line"], row["rank"], row["writer"])
            self._apply_start_identity(identity, identity_order, record, order)
        return {
            "owner": identity["owner"],
            "visibility": identity["visibility"],
            "workload_id": identity["workload_id"],
        }

    def list_runs(self, org: str, project: str, status: str | None = None, limit: int = 200) -> list[dict[str, tp.Any]]:
        """Return scoped run summaries, newest first, optionally filtered by status."""

        scope = self._scope(org, project)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        now = time.time()
        with self._read_connection() as db:
            attempts_by_run: dict[str, list[int]] = {}
            for row in db.execute(
                "SELECT DISTINCT run, attempt FROM segments WHERE org = ? AND project = ?",
                scope,
            ):
                attempts_by_run.setdefault(row["run"], []).append(row["attempt"])
            if not attempts_by_run:
                return []
            meta_by_run: dict[str, list[sqlite3.Row]] = {}
            for row in db.execute(
                """SELECT s.run, m.t, m.line, m.op, m.payload, s.attempt, s.rank, s.writer, s.seq
                   FROM segments s JOIN metadata m USING(segment)
                   WHERE s.org = ? AND s.project = ?
                   ORDER BY s.run, m.t, s.attempt, s.seq, m.line, s.rank, s.writer""",
                scope,
            ):
                meta_by_run.setdefault(row["run"], []).append(row)
            stats_by_run: dict[str, list[sqlite3.Row]] = {}
            for row in db.execute(_PROJECT_RECORD_STATS_SQL, scope * len(_RECORD_STATS_TABLES)):
                stats_by_run.setdefault(row["run"], []).append(row)
            keys_count_by_run: dict[str, int] = {
                row["run"]: int(row["keys_count"])
                for row in db.execute(
                    """SELECT run, COUNT(*) AS keys_count
                       FROM run_metrics
                       WHERE org = ? AND project = ?
                       GROUP BY run""",
                    scope,
                )
            }
            latest_by_run: dict[str, list[sqlite3.Row]] = {}
            for row in db.execute(
                f"""SELECT run, metric, value
                    FROM (
                        SELECT run, metric, value,
                               ROW_NUMBER() OVER (
                                   PARTITION BY run
                                   ORDER BY {_LATEST_METRIC_PRIORITY_SQL}, metric
                               ) AS metric_rn
                        FROM (
                            SELECT ls.run, ls.metric, ls.value,
                                   ROW_NUMBER() OVER (
                                       PARTITION BY ls.run, ls.metric ORDER BY ls.rank
                                   ) AS rank_rn
                            FROM latest_scalars ls
                            WHERE ls.org = ? AND ls.project = ?
                        )
                        WHERE rank_rn = 1
                    )
                    WHERE metric_rn <= ?
                    ORDER BY run, metric_rn""",
                (*scope, _MAX_LATEST_METRICS),
            ):
                latest_by_run.setdefault(row["run"], []).append(row)
        summaries = [
            self._build_run_summary(
                org,
                project,
                run,
                attempt_numbers,
                meta_by_run.get(run, ()),
                stats_by_run.get(run, ()),
                keys_count_by_run.get(run, 0),
                latest_by_run.get(run, ()),
                now,
            )[0]
            for run, attempt_numbers in attempts_by_run.items()
        ]
        selected = [r for r in summaries if status is None or r["status"] == status]
        selected.sort(key=lambda r: (-(r["updated_at"] if r["updated_at"] is not None else -math.inf), r["run_id"]))
        return selected[:limit]

    def run_detail(self, org: str, project: str, run_id: str) -> dict[str, tp.Any] | None:
        """Return one run's metadata and ingestion errors, or ``None`` if absent."""

        self._scope(org, project, run_id)
        with self._read_connection() as db:
            return self._detail(db, org, project, run_id, time.time(), include_detail=True)

    @staticmethod
    def _build_run_summary(
        org: str,
        project: str,
        run: str,
        attempt_numbers: tp.Iterable[int],
        meta: tp.Sequence[sqlite3.Row],
        scalar_stats: tp.Sequence[sqlite3.Row],
        keys_count: int,
        latest_rows: tp.Sequence[sqlite3.Row],
        now: float,
    ) -> tuple[
        dict[str, tp.Any],
        dict[int, dict[str, tp.Any]],
        dict[str, tp.Any],
        dict[tuple[int, int, str], dict[str, tp.Any]],
    ]:
        attempts: dict[int, dict[str, tp.Any]] = {}
        times: dict[int, list[float]] = {}
        for attempt in attempt_numbers:
            attempts.setdefault(
                attempt, {"attempt": attempt, "started_at": None, "first_step": None, "last_step": None, "status": None}
            )
            times.setdefault(attempt, [])
        for row in scalar_stats:
            attempt = row["attempt"]
            times[attempt].extend([row["first_t"], row["last_t"]])
            attempts[attempt].update(first_step=row["first_step"], last_step=row["last_step"])
        config: dict[str, tp.Any] = {}
        summary: dict[str, tp.Any] = {}
        config_order: tuple[tp.Any, ...] = ()
        identity_order: dict[str, tuple[tp.Any, ...]] = {}
        identity: dict[str, tp.Any] = {
            "name": run,
            "group": None,
            "tags": [],
            "workload_id": None,
            "owner": None,
            "visibility": "team",
            "experiment": None,
        }
        writer_stats: dict[tuple[int, int, str], dict[str, tp.Any]] = {}
        for row in meta:
            record = json.loads(row["payload"])
            attempt, op = row["attempt"], row["op"]
            times[attempt].append(row["t"])
            order = (attempt, row["t"], row["seq"], row["line"], row["rank"], row["writer"])
            if op == "start":
                TrackingIndex._apply_start_identity(identity, identity_order, record, order)
            elif op == "config" and order > config_order:
                config = record["config"]
                config_order = order
            elif op == "summary":
                summary.update(record["summary"])
            elif op == "finish":
                attempts[attempt]["status"] = record["status"]
                if isinstance(record.get("summary"), dict):
                    summary.update(record["summary"])
            elif op == "stats":
                writer_stats[(attempt, row["rank"], row["writer"])] = record
        for attempt, entry in attempts.items():
            entry["started_at"] = min(times[attempt]) if times[attempt] else None
        all_times = [t for values in times.values() for t in values]
        latest = max(attempts)
        terminal = attempts[latest]["status"]
        last_t = max(times[latest]) if times[latest] else None
        status = terminal or ("running" if last_t is not None and 0 <= now - last_t <= 300 else "unknown")
        latest_metrics = {
            row["metric"]: float(row["value"])
            for row in latest_rows
            if isinstance(row["value"], int | float) and math.isfinite(row["value"])
        }
        last_steps = [r["last_step"] for r in attempts.values() if r["last_step"] is not None]
        started_at = min(all_times) if all_times else None
        updated_at = max(all_times) if all_times else None
        duration_s = (
            round(updated_at - started_at, 3)
            if isinstance(started_at, int | float) and isinstance(updated_at, int | float)
            else None
        )
        result = {
            "run_id": run,
            "org_id": org,
            "project_id": project,
            **identity,
            "status": status,
            "attempts": len(attempts),
            "started_at": started_at,
            "updated_at": updated_at,
            "duration_s": duration_s,
            "last_step": max(last_steps) if last_steps else None,
            "keys_count": keys_count,
            "summary": summary,
            "latest_metrics": latest_metrics,
        }
        return result, attempts, config, writer_stats

    @staticmethod
    def _detail(
        db: sqlite3.Connection, org: str, project: str, run: str, now: float, *, include_detail: bool
    ) -> dict[str, tp.Any] | None:
        scope = (org, project, run)
        segments = db.execute(
            "SELECT * FROM segments WHERE org = ? AND project = ? AND run = ? ORDER BY segment", scope
        ).fetchall()
        if not segments:
            return None
        meta = db.execute(
            """SELECT m.*, s.attempt, s.rank, s.writer, s.seq FROM metadata m
                           JOIN segments s USING(segment) WHERE s.org = ? AND s.project = ? AND s.run = ?
                           ORDER BY m.t, s.attempt, s.seq, m.line, s.rank, s.writer""",
            scope,
        ).fetchall()
        scalar_stats = db.execute(_RUN_RECORD_STATS_SQL, scope * len(_RECORD_STATS_TABLES)).fetchall()
        metric_rows = db.execute(
            "SELECT metric FROM run_metrics WHERE org = ? AND project = ? AND run = ? ORDER BY metric",
            scope,
        ).fetchall()
        keys = [row[0] for row in metric_rows]
        latest_rows = db.execute(
            f"""SELECT ls.metric, ls.value
                FROM latest_scalars ls
                WHERE ls.org = ? AND ls.project = ? AND ls.run = ?
                  AND ls.rank = (
                      SELECT MIN(rank) FROM latest_scalars
                      WHERE org = ls.org AND project = ls.project AND run = ls.run AND metric = ls.metric
                  )
                ORDER BY {_LATEST_METRIC_PRIORITY_SQL}, ls.metric
                LIMIT ?""",
            (*scope, _MAX_LATEST_METRICS),
        ).fetchall()
        result, attempts, config, writer_stats = TrackingIndex._build_run_summary(
            org,
            project,
            run,
            (segment["attempt"] for segment in segments),
            meta,
            scalar_stats,
            len(keys),
            latest_rows,
            now,
        )
        if not include_detail:
            return result
        axes_rows = db.execute(
            """SELECT DISTINCT axes FROM scalar_records JOIN segments USING(segment)
                                  WHERE org = ? AND project = ? AND run = ?""",
            scope,
        ).fetchall()
        axes = sorted({axis for row in axes_rows for axis in json.loads(row[0])})
        stats = {
            "records": sum(s["records"] for s in writer_stats.values()),
            "dropped": {key: sum(s["dropped"].get(key, 0) for s in writer_stats.values()) for key in _DROP_KEYS},
            "spilled": sum(s["spilled"] for s in writer_stats.values()),
        }
        hist_keys = [
            row[0]
            for row in db.execute(
                """SELECT DISTINCT metric FROM histogram_records JOIN segments USING(segment)
                   WHERE org = ? AND project = ? AND run = ? ORDER BY metric""",
                scope,
            )
        ]
        episode_rows = phase2.episode_rows(db, scope)
        visible_episodes = [row for row in episode_rows if not row["replayed"]]
        return {
            **result,
            **phase3.detail_fields(db, scope),
            "hist_keys": hist_keys,
            "episodes": {kind: sum(row["kind"] == kind for row in visible_episodes) for kind in ("train", "eval")},
            "episode_axes": sorted({axis for row in visible_episodes for axis in row["x"]}),
            "envs": sorted({row["env"] for row in visible_episodes if row["env"] is not None}),
            "actors": len({row["actor"] for row in visible_episodes if row["actor"] is not None}),
            "config": config,
            "keys": keys,
            "axes": axes,
            "attempt_list": [attempts[attempt] for attempt in sorted(attempts)],
            "stats": stats,
            "errors": [{"segment": row["segment"], "error": row["error"]} for row in segments if row["error"]],
        }

    def histograms(
        self,
        org: str,
        project: str,
        run_id: str,
        key: str,
        x: str = "step",
        points: int = 200,
        bins: int = 64,
        rank: int | None = None,
    ) -> dict[str, tp.Any] | None:
        """Return winning histogram snapshots rebinned onto a common display grid."""

        scope = self._scope(org, project, run_id)
        phase2.validate_histogram_query(key, x, points, bins, rank)
        with self._read_connection() as db:
            if not phase2.exists(db, scope):
                return None
            return phase2.histograms(db, scope, key, x=x, points=points, bins=bins, rank=rank)

    def episodes(
        self,
        org: str,
        project: str,
        run_id: str,
        kind: str | None = None,
        actor: str | None = None,
        env: str | None = None,
        limit: int = 100,
        offset: int = 0,
        include_replayed: bool = False,
    ) -> dict[str, tp.Any] | None:
        """Return newest-first episode records with global replay flags and filters."""

        scope = self._scope(org, project, run_id)
        phase2.validate_episode_query(kind, actor, env)
        integer(limit, minimum=1, maximum=1000)
        integer(offset, minimum=0)
        if not isinstance(include_replayed, bool):
            raise ValueError("include_replayed must be boolean")
        with self._read_connection() as db:
            if not phase2.exists(db, scope):
                return None
            return phase2.episodes(
                db,
                scope,
                kind=kind,
                actor=actor,
                env=env,
                limit=limit,
                offset=offset,
                include_replayed=include_replayed,
            )

    def episode_curve(
        self,
        org: str,
        project: str,
        run_id: str,
        metric: str = "return",
        kind: str = "train",
        x: str = "step",
        points: int = 200,
        env: str | None = None,
        actor: str | None = None,
    ) -> dict[str, tp.Any] | None:
        """Return contiguous episode buckets with finite-only type-seven statistics."""

        scope = self._scope(org, project, run_id)
        phase2.validate_episode_query(kind, actor, env)
        if kind is None or metric not in ("return", "length"):
            raise ValueError("invalid episode curve metric or kind")
        _metric(x)
        integer(points, minimum=1, maximum=2000)
        with self._read_connection() as db:
            if not phase2.exists(db, scope):
                return None
            return phase2.episode_curve(db, scope, metric=metric, kind=kind, x=x, points=points, env=env, actor=actor)

    def episode_breakdown(
        self,
        org: str,
        project: str,
        run_id: str,
        kind: str = "train",
        last: int = 200,
    ) -> dict[str, tp.Any] | None:
        """Return actor windows, environment totals, train policy lag and eval groups."""

        scope = self._scope(org, project, run_id)
        phase2.validate_episode_query(kind)
        if kind is None:
            raise ValueError("episode breakdown kind is required")
        integer(last, minimum=1, maximum=5000)
        with self._read_connection() as db:
            if not phase2.exists(db, scope):
                return None
            return phase2.episode_breakdown(db, scope, kind=kind, last=last)

    def series(
        self,
        org: str,
        project: str,
        run_id: str,
        keys: tp.Sequence[str],
        x: str = "step",
        points: int = 1000,
        rank: int | None = None,
        include_replayed: bool = False,
        now: float | None = None,
    ) -> dict[str, tp.Any] | None:
        """Return raw or bucketed display values with optional overridden attempts.

        Within an attempt, sequence and line order win; writer id breaks exact
        cross-writer ties deterministically. Display points are ordered by step,
        including when a different x-axis is selected. ``now`` is accepted for
        callers using the same clock as run-status queries; series are timeless.
        """

        scope = self._scope(org, project, run_id)
        if isinstance(points, bool) or not isinstance(points, int) or not 1 <= points <= 5000:
            raise ValueError("points must be an integer from 1 through 5000")
        if not 1 <= len(keys) <= 32:
            raise ValueError("request between 1 and 32 metric keys")
        for key in keys:
            _metric(key)
        _metric(x)
        if rank is not None:
            _count(rank)
        with self._read_connection() as db:
            if (
                db.execute("SELECT 1 FROM segments WHERE org = ? AND project = ? AND run = ? LIMIT 1", scope).fetchone()
                is None
            ):
                return None
            result = [self._one_series(db, scope, key, x, points, rank, include_replayed) for key in keys]
        return {"run_id": run_id, "x": x, "series": result}

    @staticmethod
    def _one_series(
        db: sqlite3.Connection,
        scope: tuple[str, ...],
        key: str,
        x: str,
        points: int,
        rank: int | None,
        include_replayed: bool,
    ) -> dict[str, tp.Any]:
        if rank is None:
            row = db.execute(
                """SELECT MIN(rank) FROM scalars JOIN segments USING(segment)
                                WHERE org = ? AND project = ? AND run = ? AND metric = ?""",
                (*scope, key),
            ).fetchone()
            rank = row[0] if row[0] is not None else 0
        rows = db.execute(
            """SELECT v.*, s.attempt, s.seq, s.writer FROM scalars v JOIN segments s USING(segment)
                             WHERE s.org = ? AND s.project = ? AND s.run = ? AND v.metric = ? AND s.rank = ?
                             ORDER BY s.attempt, s.seq, v.line, s.writer""",
            (*scope, key, rank),
        ).fetchall()
        # First resolve same-attempt overwrites, then select the highest attempt
        # at each step. Missing custom axes never resurrect an older attempt.
        per_attempt: dict[int, dict[int, sqlite3.Row]] = {}
        for row in rows:
            per_attempt.setdefault(row["attempt"], {})[row["step"]] = row
        display: dict[int, sqlite3.Row] = {}
        for attempt in sorted(per_attempt):
            display.update(per_attempt[attempt])

        def x_value(row: sqlite3.Row) -> float | int | None:
            return row["step"] if x == "step" else row["t"] if x == "time" else json.loads(row["axes"]).get(x)

        values = [(axis, row["value"]) for _, row in sorted(display.items()) if (axis := x_value(row)) is not None]
        replayed = []
        boundaries = []
        for attempt, by_step in sorted(per_attempt.items()):
            attempt_values = [(axis, row) for _, row in sorted(by_step.items()) if (axis := x_value(row)) is not None]
            if attempt_values:
                boundaries.append({"attempt": attempt, "first_x": attempt_values[0][0]})
            if include_replayed:
                old = [[axis, row["value"]] for axis, row in attempt_values if display[row["step"]]["attempt"] > attempt]
                if old:
                    replayed.append({"attempt": attempt, "points": old})
        n = len(values)
        downsampled = n > points
        buckets = []
        if not downsampled:
            buckets = [[axis, value, value, value] for axis, value in values]
        else:
            for i in range(points):
                bucket = values[i * n // points : (i + 1) * n // points]
                finite = [value for _, value in bucket if value is not None]
                mean = aggregates.mean(finite)
                buckets.append([bucket[0][0], mean, min(finite) if finite else None, max(finite) if finite else None])
        return {
            "key": key,
            "rank": rank,
            "points": buckets,
            "downsampled": downsampled,
            "total": n,
            "nonfinite": sum(value is None for _, value in values),
            "attempts": boundaries,
            "replayed": replayed,
        }


__all__ = ("ScanResult", "TrackingIndex")
