# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Rebuildable SQLite index over immutable tracking segments."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import sqlite3
import tempfile
import threading
import time
import typing as tp
import weakref
import zlib
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from eyvan._internal.json_types import JsonObject, is_json_object
from eyvan.track._format import STREAMS, SegmentName, decode_segment, decode_value, encode_json, ensure, validate_run_id
from eyvan.track._store import TrackingStore, TrackingStoreError
from eyvan.track.tracker import phase3

_DROP_KEYS = ("keys", "rate", "invalid", "queue")
_IMMUTABLE_FIRST = frozenset(("owner", "visibility", "workload_id"))
_MAX_LATEST = 256
_MAX_I64 = 2**63 - 1
_SCAN_BATCH_SEGMENTS = 256
_SCAN_BATCH_SCALARS = 250_000
_REMOTE_FETCH_WORKERS = 4
_BULK_ROWS = 512 if sqlite3.sqlite_version_info >= (3, 32, 0) else 128
_FLOAT_TYPE_SET = frozenset((float,))
_RECORD_STATS_TABLES = ("scalar_records", "histogram_records", "episode_records", "content_records")
_SegIdent = tuple[str, str, str, str, SegmentName]
_Writer = tuple[int, int, str]  # attempt, rank, writer token within one run


def _metadata_object(payload: str) -> JsonObject:
    # Missing starts are legal; unreadable ones cannot establish visibility.
    try:
        value = json.loads(payload)
    except ValueError as exc:
        raise sqlite3.DatabaseError("Invalid tracking metadata") from exc
    if not is_json_object(value):
        raise sqlite3.DatabaseError("Invalid tracking metadata")
    return value


def _record_stats_sql(by_run: bool) -> str:
    sel, where, grp, sub = ("run, ", "", "run, attempt", "s.run, ") if by_run else ("", " AND s.run = ?", "attempt", "")
    parts = [
        f"SELECT {sub}s.attempt, MIN(r.t) first_t, MAX(r.t) last_t, MIN(r.step) first_step, MAX(r.step) last_step "
        f"FROM segments s JOIN {t} r USING(segment) WHERE s.org = ? AND s.project = ?{where} GROUP BY {sub}s.attempt"
        for t in _RECORD_STATS_TABLES
    ]
    cols = "MIN(first_t) first_t, MAX(last_t) last_t, MIN(first_step) first_step, MAX(last_step) last_step"
    return f"SELECT {sel}attempt, {cols} FROM (" + " UNION ALL ".join(parts) + f") GROUP BY {grp}"


_RUN_RECORD_STATS_SQL = _record_stats_sql(by_run=False)
_PROJECT_RECORD_STATS_SQL = _record_stats_sql(by_run=True)

# Match workflow_routes score precedence before the generic cap, as in Rust metric_priority.
_LATEST_PRI = (
    "CASE WHEN metric GLOB 'eval/?*/*' AND substr(metric, 6, 1) != '/' THEN "
    "CASE substr(metric, 6 + instr(substr(metric, 6), '/')) "
    "WHEN 'score' THEN -7 WHEN 'avg_at_k' THEN -6 WHEN 'pass_rate' THEN -5 WHEN 'pass_at_k' THEN -4 "
    "WHEN 'acc_norm' THEN -3 WHEN 'acc' THEN -2 WHEN 'exact_match' THEN -1 ELSE 0 END "
    "WHEN metric LIKE 'grad_norm/parameters/%' OR metric LIKE 'parameters/%' OR metric LIKE 'weights/%' "
    "OR metric LIKE 'activations/%' THEN 3 WHEN metric LIKE 'grad_norm/%' THEN 2 "
    "WHEN metric LIKE 'train/%' OR metric LIKE 'eval/%' OR metric LIKE 'val/%' OR metric LIKE 'rl/%' "
    "OR metric LIKE 'reward%' OR metric LIKE 'loss%' THEN 0 ELSE 1 END"
)


def _latest_metrics_sql(*, single_run: bool, run_filter: str = "") -> str:
    # Reserve the best score per (run, benchmark) before filling slots with extras.
    if single_run:
        run_filter = "AND run=?"
    columns = "metric, value" if single_run else "run, metric, value"
    return f"""
        WITH ranked AS (
            SELECT run, metric, value, ROW_NUMBER() OVER (PARTITION BY run, metric ORDER BY rank) AS rrn
            FROM latest_scalars WHERE org=? AND project=? {run_filter}
        ), prioritized AS (
            SELECT run, metric, value, {_LATEST_PRI} AS priority FROM ranked WHERE rrn=1
        ), scored AS (
            SELECT *, MIN(priority) OVER (
                PARTITION BY run, CASE WHEN priority < 0 THEN substr(metric, 6, instr(substr(metric, 6), '/') - 1) END
            ) AS best FROM prioritized
        ), capped AS (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY run ORDER BY (priority < 0 AND priority = best) DESC, priority, metric
            ) AS mrn FROM scored
        )
        SELECT {columns} FROM capped WHERE mrn<=? ORDER BY run, mrn
    """


_SCHEMA = """
CREATE TABLE IF NOT EXISTS segments (segment TEXT PRIMARY KEY, org TEXT NOT NULL, project TEXT NOT NULL,
    run TEXT NOT NULL, stream TEXT NOT NULL, attempt INTEGER NOT NULL, rank INTEGER NOT NULL,
    writer TEXT NOT NULL, seq INTEGER NOT NULL, error TEXT);
CREATE INDEX IF NOT EXISTS segments_scope ON segments(org, project, run);
CREATE TABLE IF NOT EXISTS metadata (segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    t REAL NOT NULL, op TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(segment, line));
CREATE TABLE IF NOT EXISTS scalar_records (segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    step INTEGER NOT NULL, t REAL NOT NULL, axes TEXT NOT NULL, PRIMARY KEY(segment, line));
CREATE TABLE IF NOT EXISTS scalars (segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    metric TEXT NOT NULL, step INTEGER NOT NULL, t REAL NOT NULL, value REAL, axes TEXT NOT NULL,
    PRIMARY KEY(segment, metric, line)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS latest_scalars (org TEXT NOT NULL, project TEXT NOT NULL, run TEXT NOT NULL,
    metric TEXT NOT NULL, rank INTEGER NOT NULL, step INTEGER NOT NULL, attempt INTEGER NOT NULL, seq INTEGER NOT NULL,
    line INTEGER NOT NULL, writer TEXT NOT NULL, value REAL NOT NULL,
    PRIMARY KEY(org, project, run, metric, rank)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS run_metrics (org TEXT NOT NULL, project TEXT NOT NULL, run TEXT NOT NULL,
    metric TEXT NOT NULL, PRIMARY KEY(org, project, run, metric));
CREATE TABLE IF NOT EXISTS segment_record_stats (segment TEXT PRIMARY KEY REFERENCES segments(segment) ON DELETE CASCADE,
    first_t REAL, last_t REAL, first_step INTEGER, last_step INTEGER, axes_keys TEXT);
CREATE TABLE IF NOT EXISTS scan_state (id INTEGER PRIMARY KEY CHECK(id = 1), last_scan_at REAL);
"""

_BATCH_ATTRS = tuple("segments stats meta scalar_records scalars histograms episodes content summaries".split())
_BATCH_SQL = (
    ("segments", "INSERT INTO segments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"),
    ("stats", "INSERT OR REPLACE INTO segment_record_stats VALUES (?, ?, ?, ?, ?, ?)"),
    ("meta", "INSERT INTO metadata VALUES (?, ?, ?, ?, ?)"),
    ("histograms", "INSERT INTO histogram_records VALUES (?, ?, ?, ?, ?, ?, ?)"),
    ("episodes", "INSERT INTO episode_records VALUES (?, ?, ?, ?, ?, ?)"),
    ("content", "INSERT INTO content_records VALUES (?, ?, ?, ?, ?)"),
    ("summaries", "INSERT INTO content_summaries VALUES (?, ?, ?)"),
)
_LS_COLS = "org, project, run, metric, rank, step, attempt, seq, line, writer, value"


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Outcome of a scan; corrupt segments count as ingested, but not as data."""

    ingested_segments: int
    indexed_segments: int
    errors: int
    last_scan_at: float


def _segment_identity(key: str) -> _SegIdent | None:
    parts = key.split("/")
    if len(parts) != 5 or parts[3] not in STREAMS:
        return None
    org, project, run, stream, filename = parts
    try:
        for v in (org, project, run):
            validate_run_id(v)
        name = SegmentName.parse(filename)
    except ValueError:
        return None
    return (org, project, run, stream, name) if name is not None else None


def _drain_pool(pool: deque[sqlite3.Connection], lock: threading.Lock) -> None:
    with lock:
        drained = list(pool)
        pool.clear()
    for conn in drained:
        with suppress(sqlite3.Error):
            conn.close()


def _bulk_insert(db: sqlite3.Connection, prefix: str, cols: int, rows: list[tuple[tp.Any, ...]]) -> None:
    if not rows:
        return
    ph = "(" + ",".join("?" * cols) + ")"
    n = len(rows)
    i = 0
    flat = itertools.chain.from_iterable
    if n >= _BULK_ROWS:
        sql = prefix + ",".join((ph,) * _BULK_ROWS)
        limit = n - _BULK_ROWS
        while i <= limit:
            db.execute(sql, list(flat(rows[i : i + _BULK_ROWS])))
            i += _BULK_ROWS
    if i < n:
        db.execute(prefix + ",".join((ph,) * (n - i)), list(flat(rows[i:])))


class _IngestBatch:
    """Accumulates validated rows across multiple segments for one SQLite transaction."""

    __slots__ = (*_BATCH_ATTRS, "latest", "run_metrics")

    def __init__(self) -> None:
        for attr in _BATCH_ATTRS:
            setattr(self, attr, [])
        self.run_metrics: set[tuple[str, str, str, str]] = set()
        self.latest: dict[tuple[str, str, str, str, int], tuple[int, int, int, int, str, float]] = {}

    def add_segment(self, key: str, ident: _SegIdent, raw_records: list[dict[str, object]], vm: set[str]) -> None:
        org, project, run, stream, name = ident
        seg_row = (key, org, project, run, stream, name.attempt, name.rank, name.writer, name.seq, None)
        if stream == "scalars":
            self._parse_scalars(seg_row, key, ident, raw_records, vm)
            return
        if stream == "meta":
            vmeta = phase3.validate_meta
            rows = [(key, i, v["t"], v["op"], encode_json(v)) for i, r in enumerate(raw_records) if (v := vmeta(r))]
            self.segments.append(seg_row)
            self.meta.extend(rows)
            return
        if stream == "hist":
            parsed = [phase3.validate_histogram(r) for r in raw_records]
            h_rows = [
                (key, i, r["key"], r["step"], r["t"], encode_json(r["x"]), encode_json(r)) for i, r in enumerate(parsed)
            ]
            self.histograms.extend(h_rows)
        elif stream == "episodes":
            parsed = [phase3.validate_episode(r) for r in raw_records]
            e_rows = [(key, i, r["step"], r["t"], encode_json(r["x"]), encode_json(r)) for i, r in enumerate(parsed)]
            self.episodes.extend(e_rows)
        else:
            parsed = [phase3.validate_rich_record(stream, r) for r in raw_records]
            self.content.extend((key, i, r["step"], r["t"], encode_json(r)) for i, r in enumerate(parsed))
            self.summaries.extend((key, i, phase3.build_summary_json(stream, r)) for i, r in enumerate(parsed))
        self.segments.append(seg_row)
        if parsed:
            ts = [r["t"] for r in parsed]
            st = [r["step"] for r in parsed if r["step"] is not None]
            self.stats.append((key, min(ts), max(ts), min(st) if st else None, max(st) if st else None, None))

    def _parse_scalars(
        self, seg_row: tuple[tp.Any, ...], key: str, ident: _SegIdent, raw_records: list[dict[str, object]], vm: set[str]
    ) -> None:
        org, project, run, _, name = ident
        sr_rows: list[tuple[tp.Any, ...]] = []
        by_metric: dict[str, list[tuple[tp.Any, ...]]] = {}
        seg_axes: set[str] = set()
        isf = math.isfinite
        fm = phase3._METRIC_RE.fullmatch
        ftypes = _FLOAT_TYPE_SET
        ft = lt = fs = ls = prev_step = None
        monotonic = True

        for line, raw in enumerate(raw_records):
            tr = raw.get("t")
            sr = raw.get("step")
            t = tr if (type(tr) is float and isf(tr)) else phase3.finite(tr)
            step = sr if (type(sr) is int and 0 <= sr <= _MAX_I64) else phase3.integer(sr, minimum=0, maximum=_MAX_I64)
            if prev_step is not None and step < prev_step:
                monotonic = False
            prev_step = step
            values = raw.get("v")
            axes_raw = raw.get("x")
            ensure(type(values) is dict, "scalar values and axes must be objects")
            if axes_raw is None or (type(axes_raw) is dict and not axes_raw):
                axes_json = "{}"
            elif type(axes_raw) is not dict:
                raise ValueError("scalar values and axes must be objects")
            elif len(axes_raw) == 1:
                ak, av = next(iter(axes_raw.items()))
                ok_v = (type(av) is float and isf(av)) or (type(av) is int and -(10**15) <= av <= 10**15)
                if ak in vm and ok_v:
                    seg_axes.add(ak)
                    axes_json = f'{{"{ak}":{float(av)}}}'
                else:
                    axes_json = self._clean_axes(axes_raw, vm, seg_axes, fm, isf)
            else:
                axes_json = self._clean_axes(axes_raw, vm, seg_axes, fm, isf)
            if ft is None:
                ft = lt = t
                fs = ls = step
            else:
                ft = t if t < ft else ft
                lt = t if t > lt else lt
                fs = step if step < fs else fs
                ls = step if step > ls else ls
            sr_rows.append((key, line, step, t, axes_json))
            if not vm.issuperset(values):
                for mk in values:
                    ensure(type(mk) is str and bool(fm(mk)), "invalid metric or axis name")
                    if len(vm) < 8192:
                        vm.add(mk)
            all_f = ftypes.issuperset(map(type, values.values())) and isf(sum(values.values()))
            for mk, mv in values.items():
                if all_f:
                    fv: float | None = mv
                elif type(mv) is float:
                    fv = mv if isf(mv) else None
                elif type(mv) is int:
                    fv = float(mv)
                else:
                    fv = d if isf(d := decode_value(mv)) else None
                try:
                    by_metric[mk].append((key, line, mk, step, t, fv, axes_json))
                except KeyError:
                    by_metric[mk] = [(key, line, mk, step, t, fv, axes_json)]

        self.segments.append(seg_row)
        self.scalar_records.extend(sr_rows)
        if ft is not None:
            self.stats.append((key, ft, lt, fs, ls, encode_json(sorted(seg_axes))))
        att = name.attempt
        seq = name.seq
        writer = name.writer
        rank = name.rank
        ext = self.scalars.extend
        rm_add = self.run_metrics.add
        latest = self.latest
        for mk in sorted(by_metric):
            mrows = by_metric[mk]
            ext(mrows)
            rm_add((org, project, run, mk))
            if monotonic:
                best = next((r for r in reversed(mrows) if r[5] is not None), None)
            else:
                best = max((r for r in mrows if r[5] is not None), key=lambda r: (r[3], r[1]), default=None)
            if best is not None:
                lk = (org, project, run, mk, rank)
                cand = (best[3], att, seq, best[1], writer, best[5])
                if (cur := latest.get(lk)) is None or cand[:5] >= cur[:5]:
                    latest[lk] = cand

    @staticmethod
    def _clean_axes(raw: dict[object, object], vm: set[str], seg_axes: set[str], fm: tp.Any, isf: tp.Any) -> str:
        cleaned: dict[str, float] = {}
        for ak, av in raw.items():
            if type(ak) is not str or ak not in vm:
                ensure(isinstance(ak, str) and bool(fm(ak)), "invalid metric or axis name")
                if len(vm) < 8192:
                    vm.add(tp.cast(str, ak))
            k = tp.cast(str, ak)
            cleaned[k] = av if (type(av) is float and isf(av)) else (float(av) if type(av) is int else phase3.finite(av))
            seg_axes.add(k)
        return encode_json(cleaned)

    def flush(self, db: sqlite3.Connection) -> int:
        if not self.segments:
            return 0
        seg_keys = [r[0] for r in self.segments]
        ph = ",".join("?" * len(seg_keys))
        if existing := {r[0] for r in db.execute(f"SELECT segment FROM segments WHERE segment IN ({ph})", seg_keys)}:
            for attr in _BATCH_ATTRS:
                setattr(self, attr, [r for r in getattr(self, attr) if r[0] not in existing])
        if not self.segments:
            return 0
        db.execute("PRAGMA foreign_keys = OFF")
        try:
            for attr, sql in _BATCH_SQL:
                if rows := getattr(self, attr):
                    db.executemany(sql, rows)
            _bulk_insert(db, "INSERT INTO scalar_records VALUES ", 5, self.scalar_records)
            _bulk_insert(db, "INSERT INTO scalars VALUES ", 7, self.scalars)
            if self.run_metrics:
                db.executemany("INSERT OR IGNORE INTO run_metrics VALUES (?, ?, ?, ?)", self.run_metrics)
            if self.latest:
                q_ls = (
                    f"INSERT INTO latest_scalars ({_LS_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(org, project, run, metric, rank) DO UPDATE SET "
                    "step=excluded.step, attempt=excluded.attempt, seq=excluded.seq, "
                    "line=excluded.line, writer=excluded.writer, value=excluded.value WHERE "
                    "(excluded.step, excluded.attempt, excluded.seq, excluded.line, excluded.writer) >= "
                    "(latest_scalars.step, latest_scalars.attempt, latest_scalars.seq, "
                    "latest_scalars.line, latest_scalars.writer)"
                )
                db.executemany(q_ls, [(*k, *v) for k, v in self.latest.items()])
        finally:
            db.execute("PRAGMA foreign_keys = ON")
        return len(self.segments)


class TrackingIndex(phase3._RichQueryMixin):
    """Disposable, thread-safe tracking index backed by a local SQLite file."""

    def __init__(self, db_path: str | Path, *, max_read_connections: int = 8) -> None:
        m = max_read_connections
        ensure(not isinstance(m, bool) and isinstance(m, int) and m >= 1, "max_read_connections must be positive int")
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path) if self._is_memory else Path(db_path).expanduser().resolve()
        self._lock = threading.RLock()
        self._scan_lock = threading.Lock()
        self._snapshot = threading.local()
        self._read_pool_lock = threading.Lock()
        self._memory_conn: sqlite3.Connection | None = None
        self._max_read_connections = m
        self._read_pool_generation = 0
        self._closed = False
        self._read_pool_semaphore = threading.BoundedSemaphore(m)
        self._read_pool = deque()
        self._finalizer = weakref.finalize(self, _drain_pool, self._read_pool, self._read_pool_lock)
        self._init_schema()
        with self._connection() as db:
            phase3.populate_summaries(db)
            self._backfill_tables(db)

    def _invalidate_read_pool(self, *, close_index: bool = False) -> None:
        with self._read_pool_lock:
            self._closed = self._closed or close_index
            self._read_pool_generation += 1
        _drain_pool(self._read_pool, self._read_pool_lock)

    def close(self) -> None:
        self._invalidate_read_pool(close_index=True)
        with self._lock:
            if self._memory_conn is not None:
                with suppress(sqlite3.Error):
                    self._memory_conn.close()
                self._memory_conn = None

    def __enter__(self) -> TrackingIndex:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _open_conn(self, *, readonly: bool = False, wal: bool = False, memory: bool = False) -> sqlite3.Connection:
        if not readonly and not memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        kw: dict[str, tp.Any] = {"check_same_thread": False} if (readonly or memory) else {}
        if readonly:
            kw["isolation_level"] = None
        conn = sqlite3.connect(":memory:" if memory else self.db_path, timeout=30, **kw)
        try:
            conn.row_factory = sqlite3.Row
            wp = ("synchronous = NORMAL", "foreign_keys = ON", "cache_size = -64000")
            rw = (("journal_mode = WAL",) if wal else ()) + wp
            for p in (
                "busy_timeout = 30000",
                "temp_store = MEMORY",
                *(("query_only = ON", "cache_size = -8000") if readonly else rw),
            ):
                conn.execute(f"PRAGMA {p}")
        except BaseException:
            conn.close()
            raise
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._open_conn(memory=True) if self._is_memory else self._open_conn(wal=True)
            if self._is_memory:
                self._memory_conn = conn
                conn.executescript(_SCHEMA + phase3.SCHEMA)
                return
            try:
                conn.executescript(_SCHEMA + phase3.SCHEMA)
            finally:
                conn.close()

    @staticmethod
    def _backfill_tables(db: sqlite3.Connection) -> None:
        miss_ls = (
            "v.value IS NOT NULL AND NOT EXISTS (SELECT 1 FROM latest_scalars ls "
            "WHERE ls.org=s.org AND ls.project=s.project AND ls.run=s.run AND ls.metric=v.metric AND ls.rank=s.rank)"
        )
        if db.execute(f"SELECT 1 FROM scalars v JOIN segments s USING(segment) WHERE {miss_ls} LIMIT 1").fetchone():
            db.execute(
                f"INSERT OR REPLACE INTO latest_scalars ({_LS_COLS}) SELECT {_LS_COLS} FROM ("
                "SELECT s.org, s.project, s.run, v.metric, s.rank, v.step, s.attempt, s.seq, "
                "v.line, s.writer, v.value, ROW_NUMBER() OVER (PARTITION BY s.org, s.project, s.run, "
                "v.metric, s.rank ORDER BY v.step DESC, s.attempt DESC, s.seq DESC, v.line DESC, s.writer DESC) AS rn "
                f"FROM scalars v JOIN segments s USING(segment) WHERE {miss_ls}) WHERE rn = 1"
            )
        sub_rm = (
            "FROM (SELECT DISTINCT metric, segment FROM scalars) v JOIN segments s USING(segment) "
            "WHERE NOT EXISTS (SELECT 1 FROM run_metrics rm "
            "WHERE rm.org=s.org AND rm.project=s.project AND rm.run=s.run AND rm.metric=v.metric)"
        )
        if db.execute(f"SELECT 1 {sub_rm} LIMIT 1").fetchone():
            db.execute(f"INSERT OR IGNORE INTO run_metrics SELECT DISTINCT s.org, s.project, s.run, v.metric {sub_rm}")
        if "axes_keys" not in {r[1] for r in db.execute("PRAGMA table_info(segment_record_stats)")}:
            db.execute("ALTER TABLE segment_record_stats ADD COLUMN axes_keys TEXT")
        ex_any = " OR ".join(f"EXISTS (SELECT 1 FROM {t} r WHERE r.segment = s.segment)" for t in _RECORD_STATS_TABLES)
        chk = (
            "SELECT 1 FROM segments s WHERE s.error IS NULL AND s.stream != 'meta' "
            f"AND NOT EXISTS (SELECT 1 FROM segment_record_stats st WHERE st.segment = s.segment) AND ({ex_any}) LIMIT 1"
        )
        if db.execute(chk).fetchone():
            cols = "segment, first_t, last_t, first_step, last_step"
            for t in _RECORD_STATS_TABLES:
                sel = f"SELECT segment, MIN(t), MAX(t), MIN(step), MAX(step) FROM {t} GROUP BY segment"
                db.execute(f"INSERT OR IGNORE INTO segment_record_stats ({cols}) {sel}")
        q_need = (
            "SELECT s.segment FROM segments s JOIN segment_record_stats st USING(segment) "
            "WHERE s.stream = 'scalars' AND s.error IS NULL AND st.axes_keys IS NULL"
        )
        if needing := [r[0] for r in db.execute(q_need)]:
            upd = []
            for seg in needing:
                rows = db.execute("SELECT DISTINCT axes FROM scalar_records WHERE segment = ?", (seg,))
                upd.append((encode_json(sorted({k for r in rows for k in json.loads(r[0])})), seg))
            db.executemany("UPDATE segment_record_stats SET axes_keys = ? WHERE segment = ?", upd)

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
            conn = self._open_conn()
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    @contextmanager
    def read_snapshot(self) -> tp.Iterator[None]:
        """Share one SQLite read across synchronous queries on the calling thread."""
        if hasattr(self._snapshot, "db"):
            yield
            return
        with self._read_connection() as db:
            self._snapshot.db = db
            try:
                yield
            finally:
                del self._snapshot.db

    @contextmanager
    def _read_connection(self) -> tp.Iterator[sqlite3.Connection]:
        if hasattr(self._snapshot, "db"):
            yield self._snapshot.db
            return
        if self._is_memory:
            with self._lock:
                ensure(not self._closed, "Cannot operate on a closed database.", sqlite3.ProgrammingError)
                if self._memory_conn is None:
                    self._init_schema()
                assert self._memory_conn is not None
                yield self._memory_conn
            return
        self._read_pool_semaphore.acquire()
        conn = None
        gen = 0
        healthy = True
        try:
            with self._read_pool_lock:
                ensure(not self._closed, "Cannot operate on a closed database.", sqlite3.ProgrammingError)
                gen = self._read_pool_generation
                conn = self._read_pool.pop() if self._read_pool else None
            conn = conn or self._open_conn(readonly=True)
            try:
                conn.execute("BEGIN")
            except sqlite3.Error:
                with suppress(sqlite3.Error):
                    conn.close()
                conn = self._open_conn(readonly=True)
                conn.execute("BEGIN")
            yield conn
        except BaseException:
            healthy = False
            raise
        finally:
            if conn is not None:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except sqlite3.Error:
                    healthy = False
                kept = False
                if healthy:
                    with self._read_pool_lock:
                        can_keep = not self._closed and gen == self._read_pool_generation
                        if can_keep and len(self._read_pool) < self._max_read_connections:
                            self._read_pool.append(conn)
                            kept = True
                if not kept:
                    with suppress(sqlite3.Error):
                        conn.close()
            self._read_pool_semaphore.release()

    @contextmanager
    def _scoped_db(
        self, org: str, project: str, run_id: str
    ) -> tp.Iterator[tuple[sqlite3.Connection, tuple[str, ...]] | None]:
        scope = self._scope(org, project, run_id)
        with self._read_connection() as db:
            yield (db, scope) if phase3.exists(db, scope) else None

    def scan_state(self) -> dict[str, int | float | None]:
        with self._read_connection() as db:
            row = db.execute("SELECT last_scan_at FROM scan_state WHERE id = 1").fetchone()
            cnt = db.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
            return {"indexed_segments": cnt, "last_scan_at": row[0] if row else None}

    def scan(self, store: TrackingStore) -> ScanResult:
        """Ingest unseen segment keys in batched transactions, isolating corrupt segments."""
        from eyvan.track._gcs import GcsTrackingStore, _urllib_transport

        ingested = 0
        errors = 0
        vm = set()
        with self._scan_lock:
            with self._read_connection() as db:
                seen = {r[0] for r in db.execute("SELECT segment FROM segments")}
            pending: list[tuple[str, _SegIdent]] = []
            for key in sorted(store.list()):
                if key in seen or (ident := _segment_identity(key)) is None:
                    continue
                pending.append((key, ident))

            def _priority(item: tuple[str, _SegIdent]) -> int:
                # Initial run starts, then remaining metadata, then scalar/rich-media backfills.
                _, _, _, stream, name = item[1]
                return (0 if name.seq == 0 else 1) if stream == "meta" else 2

            pending.sort(key=_priority)

            def _fetch_one(item: tuple[str, _SegIdent]) -> tuple[str, _SegIdent, bytes | None]:
                try:
                    return item[0], item[1], store.get(item[0])
                except (TrackingStoreError, FileNotFoundError):
                    return item[0], item[1], None

            use_pool = isinstance(store, GcsTrackingStore) and store._transport is _urllib_transport and len(pending) > 1
            batch = _IngestBatch()

            def _ingest_fetched(fetched: tp.Iterable[tuple[str, _SegIdent, bytes | None]]) -> None:
                nonlocal ingested, errors, batch
                for key, ident, data in fetched:
                    if data is None:
                        continue
                    org, project, run, stream, name = ident
                    try:
                        batch.add_segment(key, ident, decode_segment(data), vm)
                    except (ValueError, TypeError, OverflowError, RecursionError, zlib.error):
                        nm = name
                        err = "corrupt or invalid tracking segment"
                        batch.segments.append(
                            (key, org, project, run, stream, nm.attempt, nm.rank, nm.writer, nm.seq, err)
                        )
                        errors += 1
                    seen.add(key)
                    if len(batch.segments) >= _SCAN_BATCH_SEGMENTS or len(batch.scalars) >= _SCAN_BATCH_SCALARS:
                        with self._connection() as db:
                            ingested += batch.flush(db)
                        batch = _IngestBatch()

            if use_pool:
                # Each response can be 256 MiB. Consume ready objects within a priority
                # class and release their futures before refilling the small window.
                with ThreadPoolExecutor(max_workers=_REMOTE_FETCH_WORKERS) as pool:
                    for _, group in itertools.groupby(pending, key=_priority):
                        inflight = {
                            pool.submit(_fetch_one, item) for item in itertools.islice(group, _REMOTE_FETCH_WORKERS)
                        }
                        while inflight:
                            done, inflight = wait(inflight, return_when=FIRST_COMPLETED)
                            _ingest_fetched(future.result() for future in done)
                            count = len(done)
                            done.clear()
                            inflight.update(pool.submit(_fetch_one, item) for item in itertools.islice(group, count))
            else:
                _ingest_fetched(_fetch_one(item) for item in pending)
            now = time.time()
            with self._connection() as db:
                ingested += batch.flush(db)
                db.execute("INSERT OR REPLACE INTO scan_state VALUES (1, ?)", (now,))
                total = db.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
        return ScanResult(ingested, total, errors, now)

    def rebuild(self, store: TrackingStore) -> ScanResult:
        """Clear only index data and reconstruct it atomically from the authoritative store."""
        with self._scan_lock:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            fd, temp = tempfile.mkstemp(prefix=".tracking-rebuild-", dir=self.db_path.parent)
            os.close(fd)
            try:
                with TrackingIndex(temp) as cand:
                    result = cand.scan(store)
                    cand._invalidate_read_pool()
                    with cand._connection() as cdb:
                        for p in ("wal_checkpoint(TRUNCATE)", "journal_mode = DELETE"):
                            cdb.execute(f"PRAGMA {p}")
                with self._lock:
                    for suf in ("-wal", "-shm"):
                        Path(f"{self.db_path}{suf}").unlink(missing_ok=True)
                    os.replace(temp, self.db_path)
                    self._open_conn(wal=True).close()
                    self._invalidate_read_pool()
                return result
            finally:
                for suf in ("", "-wal", "-shm"):
                    Path(f"{temp}{suf}").unlink(missing_ok=True)

    @staticmethod
    def _scope(org: str, project: str, run: str | None = None) -> tuple[str, ...]:
        return tuple(validate_run_id(v) for v in (org, project, run) if v is not None)

    @staticmethod
    def _apply_start(
        ident: dict[str, tp.Any], omap: dict[str, tuple[tp.Any, ...]], rec: dict[str, tp.Any], order: tuple[tp.Any, ...]
    ) -> None:
        # Metrics are aggregated by run, not workload. Bind even an unscoped first
        # start (run-id fallback), using logical order rather than scan order.
        for k in ident:
            if k != "workload_id" and k not in rec:
                continue
            val = rec.get(k)
            if k in _IMMUTABLE_FIRST:
                if (k == "workload_id" or val is not None) and (k not in omap or order < omap[k]):
                    ident[k] = val
                    omap[k] = order
            elif (val is not None or k != "experiment") and order > omap.get(k, ()):
                ident[k] = val
                omap[k] = order

    def run_access_metadata(self, org: str, project: str, run_id: str) -> dict[str, str | None] | None:
        with self._scoped_db(org, project, run_id) as ctx:
            if ctx is None:
                return None
            db, sc = ctx
            q = (
                "SELECT m.t, m.line, m.payload, s.attempt, s.rank, s.writer, s.seq "
                "FROM metadata m JOIN segments s USING(segment) "
                "WHERE s.org=? AND s.project=? AND s.run=? AND s.error IS NULL AND m.op='start' "
                "ORDER BY m.t, s.attempt, s.seq, m.line, s.rank, s.writer"
            )
            meta = db.execute(q, sc).fetchall()
        ident: dict[str, tp.Any] = {"owner": None, "visibility": "team", "workload_id": None}
        omap: dict[str, tuple[tp.Any, ...]] = {}
        for r in meta:
            self._apply_start(
                ident,
                omap,
                _metadata_object(r["payload"]),
                (r["attempt"], r["t"], r["seq"], r["line"], r["rank"], r["writer"]),
            )
        return ident

    @staticmethod
    def _fetch_run_meta_stats(cur: sqlite3.Cursor, scope: tuple[str, ...], single: bool) -> tuple[tp.Any, tp.Any]:
        and_r, pre = (" AND s.run = ?", "") if single else ("", "s.run, ")
        meta_q = (
            f"SELECT {pre}m.t, m.line, m.op, m.payload, s.attempt, s.rank, s.writer, s.seq "
            f"FROM segments s JOIN metadata m USING(segment) WHERE s.org=? AND s.project=?{and_r} AND s.error IS NULL "
            f"ORDER BY {pre}m.t, s.attempt, s.seq, m.line, s.rank, s.writer"
        )
        stat_q = (
            f"SELECT {pre}s.attempt, MIN(st.first_t), MAX(st.last_t), MIN(st.first_step), MAX(st.last_step) "
            f"FROM segments s JOIN segment_record_stats st USING(segment) "
            f"WHERE s.org=? AND s.project=?{and_r} AND s.error IS NULL GROUP BY {pre}s.attempt"
        )
        if single:
            return cur.execute(meta_q, scope).fetchall(), cur.execute(stat_q, scope).fetchall()
        m_map: dict[str, list[tuple[tp.Any, ...]]] = {}
        for r in cur.execute(meta_q, scope):
            m_map.setdefault(r[0], []).append(r[1:])
        s_map: dict[str, list[tuple[tp.Any, ...]]] = {}
        for r in cur.execute(stat_q, scope):
            s_map.setdefault(r[0], []).append(r[1:])
        return m_map, s_map

    @staticmethod
    def _scalar_writers(cur: sqlite3.Cursor, scope: tuple[str, ...]) -> dict[str, set[_Writer]]:
        # A writer may have uploaded scalars before its start segment arrived.
        # Check segment identities, not individual samples or only the latest winners.
        query = (
            "SELECT DISTINCT run, attempt, rank, writer FROM segments "
            "WHERE org=? AND project=? AND stream='scalars' AND error IS NULL"
        )
        if len(scope) == 3:
            query += " AND run=?"
        writers: dict[str, set[_Writer]] = {}
        for run, attempt, rank, writer in cur.execute(query, scope):
            writers.setdefault(run, set()).add((attempt, rank, writer))
        return writers

    def list_runs(
        self, org: str, project: str, status: str | None = None, limit: int = 200, *, workload_id: str | None = None
    ) -> list[dict[str, tp.Any]]:
        """Return scoped summaries, applying workload and status filters before the page limit."""
        scope = self._scope(org, project)
        ensure(not isinstance(limit, bool) and isinstance(limit, int) and limit >= 1, "limit must be a positive integer")
        now = time.time()
        with self._read_connection() as db:
            cur = db.cursor()
            cur.row_factory = None
            atts_by_run: dict[str, list[int]] = {}
            for run, att in cur.execute("SELECT DISTINCT run, attempt FROM segments WHERE org=? AND project=?", scope):
                atts_by_run.setdefault(run, []).append(att)
            if not atts_by_run:
                return []
            m_by_run, s_by_run = self._fetch_run_meta_stats(cur, scope, single=False)
            if workload_id is not None:
                # Only prune impossible matches. _build_summary still resolves the first
                # logical start, legacy run-id fallback and conflicting writers below.
                atts_by_run = {
                    run: atts
                    for run, atts in atts_by_run.items()
                    if run == workload_id
                    or any(
                        op == "start" and _metadata_object(payload).get("workload_id") == workload_id
                        for _, _, op, payload, *_ in m_by_run.get(run, ())
                    )
                }
                if not atts_by_run:
                    return []
            writers = self._scalar_writers(cur, scope)
            k_cnt: dict[str, int] = {}
            l_by_run: dict[str, list[tuple[str, float]]] = {}
            candidates = list(atts_by_run) if workload_id is not None else []
            for start in range(0, len(candidates) or 1, _BULK_ROWS):
                ids = candidates[start : start + _BULK_ROWS]
                run_filter = f"AND run IN ({','.join('?' * len(ids))})" if ids else ""
                count_q = f"SELECT run, COUNT(*) FROM run_metrics WHERE org=? AND project=? {run_filter} GROUP BY run"
                k_cnt.update(cur.execute(count_q, (*scope, *ids)))
                latest_q = _latest_metrics_sql(single_run=False, run_filter=run_filter)
                for run, mn, val in cur.execute(latest_q, (*scope, *ids, _MAX_LATEST)):
                    l_by_run.setdefault(run, []).append((mn, val))
        sel = []
        for run, atts in atts_by_run.items():
            args = ((org, project, run), atts, m_by_run.get(run, ()), s_by_run.get(run, ()))
            rec = self._build_summary(*args, k_cnt.get(run, 0), l_by_run.get(run, ()), now, writers.get(run, ()))[0]
            if workload_id is not None and (rec.get("workload_id") or run) != workload_id:
                continue
            if status is None or rec["status"] == status:
                sel.append(rec)
        sel.sort(key=lambda r: (-(r["updated_at"] if r["updated_at"] is not None else -math.inf), r["run_id"]))
        return sel[:limit]

    @staticmethod
    def _build_summary(
        sc: tuple[str, str, str],
        att_nums: tp.Iterable[int],
        meta: tp.Sequence[tp.Any],
        sstats: tp.Sequence[tp.Any],
        kcnt: int,
        lrows: tp.Sequence[tp.Any],
        now: float,
        scalar_writers: tp.Iterable[_Writer],
    ) -> tuple[tp.Any, ...]:
        org, project, run = sc
        base = {"started_at": None, "first_step": None, "last_step": None, "status": None}
        attempts = {a: {"attempt": a, **base} for a in att_nums}
        times: dict[int, list[float]] = {a: [] for a in attempts}
        for a, ft, lt, fs, ls in sstats:
            times[a].extend((ft, lt))
            attempts[a]["first_step"] = fs
            attempts[a]["last_step"] = ls
        config = {}
        summary = {}
        c_ord = ()
        id_ord = {}
        workload_conflict = False
        ident: dict[str, tp.Any] = {"name": run, "group": None, "tags": [], "workload_id": None}
        ident.update(owner=None, visibility="team", experiment=None)
        wstats: dict[_Writer, dict[str, tp.Any]] = {}
        started: set[_Writer] = set()
        contributors = set(scalar_writers)
        for tv, ln, op, payload, a, rk, wr, sq in meta:
            rec = _metadata_object(payload)
            ord_k = (a, tv, sq, ln, rk, wr)
            times[a].append(tv)
            if op in {"summary", "finish", "config"}:
                contributors.add((a, rk, wr))
            if op == "start":
                started.add((a, rk, wr))
                # Summary and scalar rows are run-wide, not attributable to a
                # workload once two writers disagree, even in one attempt.
                if "workload_id" in id_ord and rec.get("workload_id") != ident["workload_id"]:
                    workload_conflict = True
                TrackingIndex._apply_start(ident, id_ord, rec, ord_k)
            elif op == "config" and ord_k > c_ord:
                config = rec["config"]
                c_ord = ord_k
            elif op == "summary":
                summary.update(rec["summary"])
            elif op == "finish":
                attempts[a]["status"] = rec["status"]
                if isinstance(rec.get("summary"), dict):
                    summary.update(rec["summary"])
            elif op == "stats":
                wstats[(a, rk, wr)] = rec
        all_t: list[float] = []
        for a, ent in attempts.items():
            if tl := times[a]:
                ent["started_at"] = min(tl)
                all_t.extend(tl)
        lat = max(attempts)
        last_t = max(times[lat]) if times[lat] else None
        status = attempts[lat]["status"] or ("running" if last_t is not None and 0 <= now - last_t <= 300 else "unknown")
        lmet = {m: float(v) for m, v in lrows if isinstance(v, int | float) and math.isfinite(v)}
        lsteps = [r["last_step"] for r in attempts.values() if r["last_step"] is not None]
        st, upd = (min(all_t), max(all_t)) if all_t else (None, None)
        dur = round(upd - st, 3) if st is not None and upd is not None else None
        res = {"run_id": run, "org_id": org, "project_id": project, **ident, "status": status, "attempts": len(attempts)}
        res.update(started_at=st, updated_at=upd, duration_s=dur, last_step=max(lsteps) if lsteps else None)
        res.update(keys_count=kcnt, summary=summary, latest_metrics=lmet)
        if workload_conflict or not contributors.issubset(started):
            res["workload_conflict"] = True
        return res, attempts, config, wstats

    def run_detail(self, org: str, project: str, run_id: str) -> dict[str, tp.Any] | None:
        """Return one run's metadata, keys, axes, rich counts, and ingestion errors."""
        scope = self._scope(org, project, run_id)
        now = time.time()
        with self._read_connection() as db:
            cur = db.cursor()
            cur.row_factory = None
            q_s = "SELECT segment, attempt, error FROM segments WHERE org=? AND project=? AND run=? ORDER BY segment"
            segs = cur.execute(q_s, scope).fetchall()
            if not segs:
                return None
            meta, sstats = self._fetch_run_meta_stats(cur, scope, single=True)
            q_k = "SELECT metric FROM run_metrics WHERE org=? AND project=? AND run=? ORDER BY metric"
            keys = [r[0] for r in cur.execute(q_k, scope)]
            lat_q = _latest_metrics_sql(single_run=True)
            lrows = cur.execute(lat_q, (*scope, _MAX_LATEST)).fetchall()
            att_it = (r[1] for r in segs)
            writers = self._scalar_writers(cur, scope).get(run_id, ())
            res, atts, cfg, ws = self._build_summary(
                (org, project, run_id), att_it, meta, sstats, len(keys), lrows, now, writers
            )
            ax_q = (
                "SELECT st.axes_keys FROM segments s JOIN segment_record_stats st USING(segment) "
                "WHERE s.org=? AND s.project=? AND s.run=? AND s.stream='scalars' AND st.axes_keys IS NOT NULL"
            )
            axes_set = {k for (rk,) in cur.execute(ax_q, scope) for k in json.loads(rk)}
            h_q = (
                "SELECT DISTINCT metric FROM histogram_records JOIN segments USING(segment) "
                "WHERE org=? AND project=? AND run=? ORDER BY metric"
            )
            h_keys = [r[0] for r in cur.execute(h_q, scope)]
            vis_eps = [r for r in phase3.episode_rows(db, scope) if not r["replayed"]]
            rich = phase3.detail_fields(db, scope)
        drops = {k: sum(s["dropped"].get(k, 0) for s in ws.values()) for k in _DROP_KEYS}
        stats = {
            "records": sum(s["records"] for s in ws.values()),
            "dropped": drops,
            "spilled": sum(s["spilled"] for s in ws.values()),
        }
        ep_c = {k: sum(r["kind"] == k for r in vis_eps) for k in ("train", "eval")}
        out: dict[str, tp.Any] = {**res, **rich, "hist_keys": h_keys, "episodes": ep_c, "config": cfg, "keys": keys}
        out.update(axes=sorted(axes_set), episode_axes=sorted({a for r in vis_eps for a in r["x"]}))
        out.update(envs=sorted({r["env"] for r in vis_eps if r["env"] is not None}))
        out.update(actors=len({r["actor"] for r in vis_eps if r["actor"] is not None}))
        out.update(attempt_list=[atts[a] for a in sorted(atts)], stats=stats)
        out["errors"] = [{"segment": s, "error": e} for s, _, e in segs if e]
        return out

    def samples(
        self, org: str, project: str, run_id: str, key: str, limit: int = 50, offset: int = 0
    ) -> dict[str, object] | None:
        """Page raw metric rows and fingerprint all scalar segments in the same read snapshot."""
        phase3.metric(key)
        phase3.integer(limit, minimum=1, maximum=100)
        phase3.integer(offset, minimum=0, maximum=2**53 - 1)
        segments = (
            "SELECT segment FROM segments WHERE org=? AND project=? AND run=? AND stream='scalars' AND error IS NULL"
        )
        with self._scoped_db(org, project, run_id) as ctx:
            if ctx is None:
                return None
            db, scope = ctx
            revision = hashlib.sha256()
            for (segment,) in db.execute(f"{segments} ORDER BY segment COLLATE BINARY ASC", scope):
                revision.update(segment.encode("utf-8"))
                revision.update(b"\n")

            # Walk the segment and (segment, metric, line) primary keys in order
            # rather than sorting the entire joined sample set for deep offsets.
            query = (
                "SELECT s.attempt, s.rank, v.step, v.t, v.value FROM segments s JOIN scalars v USING(segment) "
                f"WHERE s.segment IN ({segments}) AND v.metric=? "
                "ORDER BY s.segment COLLATE BINARY ASC, v.line ASC LIMIT ? OFFSET ?"
            )
            rows = db.execute(query, (*scope, key, limit + 1, offset)).fetchall()
        return {
            "run_id": run_id,
            "key": key,
            "offset": offset,
            "samples": [
                [attempt, rank, step, t, value if value is not None and math.isfinite(value) else None]
                for attempt, rank, step, t, value in rows[:limit]
            ],
            "has_more": len(rows) > limit,
            "revision": revision.hexdigest(),
        }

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
        """Return raw or bucketed display values with optional overridden attempts."""
        del now
        phase3.integer(points, minimum=1, maximum=5000)
        ensure(1 <= len(keys) <= 32, "request between 1 and 32 metric keys")
        for k in (*keys, x):
            phase3.metric(k)
        if rank is not None:
            phase3.integer(rank, minimum=0, maximum=_MAX_I64)
        with self._scoped_db(org, project, run_id) as ctx:
            if ctx is None:
                return None
            db, sc = ctx
            cur = db.cursor()
            cur.row_factory = None
            opts = (x, points, rank, include_replayed)
            return {"run_id": run_id, "x": x, "series": [self._one_series(cur, sc, k, opts) for k in keys]}

    @staticmethod
    def _one_series(
        cur: sqlite3.Cursor, scope: tuple[str, ...], key: str, opts: tuple[str, int, int | None, bool]
    ) -> dict[str, tp.Any]:
        x, points, rank, include_replayed = opts
        if rank is None:
            q1 = "SELECT MIN(rank) FROM latest_scalars WHERE org=? AND project=? AND run=? AND metric=?"
            row = cur.execute(q1, (*scope, key)).fetchone()
            if row is None or row[0] is None:
                q2 = (
                    "SELECT MIN(rank) FROM scalars JOIN segments USING(segment) "
                    "WHERE org=? AND project=? AND run=? AND metric=?"
                )
                row = cur.execute(q2, (*scope, key)).fetchone()
            rank = row[0] if row and row[0] is not None else 0
        q_seg = (
            "SELECT segment, attempt FROM segments WHERE org=? AND project=? AND run=? "
            "AND stream='scalars' AND rank=? AND error IS NULL ORDER BY attempt, seq, writer"
        )
        segs = cur.execute(q_seg, (*scope, rank)).fetchall()
        atts = {att for _, att in segs}
        is_step = x == "step"
        ax_expr, extra = (
            ("step", None) if is_step else (("t", None) if x == "time" else ("json_extract(axes, ?)", f'$."{x}"'))
        )
        base_sql = f"SELECT step, {ax_expr}, value FROM scalars WHERE segment = ? AND metric = ?"
        values: list[tuple[tp.Any, float | None]] = []
        boundaries: list[dict[str, tp.Any]] = []
        replayed: list[dict[str, tp.Any]] = []

        if len(atts) == 1:
            single_att = next(iter(atts))
            mono = True
            prev = None
            fast = []
            sql = "SELECT step, value FROM scalars WHERE segment = ? AND metric = ?" if is_step else base_sql
            for seg, _ in segs:
                params = (seg, key) if extra is None else (extra, seg, key)
                if is_step:
                    for step, val in cur.execute(sql, params):
                        if prev is not None and step <= prev:
                            mono = False
                            break
                        prev = step
                        fast.append((step, val))
                else:
                    for step, ax, val in cur.execute(sql, params):
                        if prev is not None and step <= prev:
                            mono = False
                            break
                        prev = step
                        if ax is not None:
                            fast.append((ax, val))
                if not mono:
                    break
            if mono:
                values = fast
                boundaries = [{"attempt": single_att, "first_x": fast[0][0]}] if fast else []
            else:
                atts = set()

        if segs and len(atts) != 1:
            per_att: dict[int, dict[int, tuple[tp.Any, float | None]]] = {}
            for seg, att in segs:
                bs = per_att.setdefault(att, {})
                p = (seg, key) if extra is None else (extra, seg, key)
                for step, ax, val in cur.execute(base_sql + " ORDER BY line", p):
                    bs[step] = (ax, val)
            disp = {st: (ax, val, att) for att in sorted(per_att) for st, (ax, val) in per_att[att].items()}
            values = [(ax, val) for _, (ax, val, _) in sorted(disp.items()) if ax is not None]
            for att, bs in sorted(per_att.items()):
                if av := [(st, ax, val) for st, (ax, val) in sorted(bs.items()) if ax is not None]:
                    boundaries.append({"attempt": att, "first_x": av[0][1]})
                if include_replayed and (old := [[ax, val] for st, ax, val in av if disp[st][2] > att]):
                    replayed.append({"attempt": att, "points": old})

        n = len(values)
        down = len(values) > points
        if not down:
            buckets = [[ax, val, val, val] for ax, val in values]
        else:
            isf = math.isfinite
            mean_fn = phase3.mean
            buckets = []
            for i in range(points):
                b = values[i * n // points : (i + 1) * n // points]
                if fin := [v for _, v in b if v is not None]:
                    avg = sum(fin) / len(fin)
                    buckets.append([b[0][0], avg if isf(avg) else mean_fn(fin), min(fin), max(fin)])
                else:
                    buckets.append([b[0][0], None, None, None])
        out: dict[str, tp.Any] = {"key": key, "rank": rank, "points": buckets, "downsampled": down, "total": n}
        out.update(nonfinite=sum(v is None for _, v in values), attempts=boundaries, replayed=replayed)
        return out


__all__ = ("ScanResult", "TrackingIndex")
