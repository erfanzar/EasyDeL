// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Rebuildable SQLite WAL tracking index with bounded read pooling and parallel segment ingest.
//!
//! Shares the exact SQLite schema and query semantics of `eyvan/track/tracker/index.py`,
//! `phase2.py`, `phase3.py`, `rich_sql.py`, and `replay.py` so databases created by
//! Python and Rust are 100% interchangeable.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OpenFlags, OptionalExtension, Row};
use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};

use crate::aggregates::{
    self, completion_stats_buckets, completion_summary, f64_value, opt_f64_value, round_3,
    AxisValue, EpisodeRow, HistColumnInput,
};
use crate::format::{
    blob_key, decode_segment, is_allowed_media_type, segment_identity, validate_metric_key,
    validate_run_id, validate_sha256, FormatError, SegmentIdentity, SegmentName,
    STREAM_COMPLETIONS, STREAM_EPISODES, STREAM_HIST, STREAM_MEDIA, STREAM_META, STREAM_ROLLOUTS,
    STREAM_SCALARS, STREAM_TABLES,
};
use crate::records::{
    decode_and_validate_scalar_segment, is_phase3_stream, validate_records, DecodedScalarSegment,
    ValidatedRecord, DROP_KEYS, MAX_BLOB_BYTES,
};
use crate::store::{expand_tilde, StoreError, TrackingStore};

const MAX_LATEST_METRICS: i64 = 256;
const DEFAULT_READ_POOL_SIZE: usize = 8;
const SCAN_CONCURRENCY: usize = 16;
const SCAN_CHANNEL_BOUND: usize = 32;
const ACCESS_CACHE_MAX_ENTRIES: usize = 512;
const SCALAR_MULTI_INSERT_BATCH: usize = 128;
const SCALAR_RECORD_MULTI_INSERT_BATCH: usize = 128;

const SCHEMA_SQL: &str = r#"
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
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS scalars (
    segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    metric TEXT NOT NULL, step INTEGER NOT NULL, t REAL NOT NULL, value REAL,
    axes TEXT NOT NULL, PRIMARY KEY(segment, metric, line)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS latest_scalars (
    org TEXT NOT NULL, project TEXT NOT NULL, run TEXT NOT NULL,
    metric TEXT NOT NULL, rank INTEGER NOT NULL,
    step INTEGER NOT NULL, attempt INTEGER NOT NULL, seq INTEGER NOT NULL,
    line INTEGER NOT NULL, writer TEXT NOT NULL, value REAL NOT NULL,
    PRIMARY KEY(org, project, run, metric, rank)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS run_metrics (
    org TEXT NOT NULL, project TEXT NOT NULL, run TEXT NOT NULL, metric TEXT NOT NULL,
    PRIMARY KEY(org, project, run, metric)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS segment_record_stats (
    segment TEXT PRIMARY KEY REFERENCES segments(segment) ON DELETE CASCADE,
    first_t REAL, last_t REAL, first_step INTEGER, last_step INTEGER,
    axes_keys TEXT
);
CREATE TABLE IF NOT EXISTS scan_state (id INTEGER PRIMARY KEY CHECK(id = 1), last_scan_at REAL);
CREATE TABLE IF NOT EXISTS histogram_records (
    segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    metric TEXT NOT NULL, step INTEGER NOT NULL, t REAL NOT NULL, axes TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY(segment, line)
);
CREATE INDEX IF NOT EXISTS histogram_metric ON histogram_records(metric, segment, step);
CREATE TABLE IF NOT EXISTS episode_records (
    segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    step INTEGER, t REAL NOT NULL, axes TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY(segment, line)
);
CREATE TABLE IF NOT EXISTS content_records (
    segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    step INTEGER, t REAL NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY(segment, line)
);
CREATE TABLE IF NOT EXISTS content_summaries (
    segment TEXT NOT NULL, line INTEGER NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY(segment, line),
    FOREIGN KEY(segment, line) REFERENCES content_records(segment, line) ON DELETE CASCADE
);
CREATE TRIGGER IF NOT EXISTS invalidate_content_summary AFTER UPDATE ON content_records
BEGIN DELETE FROM content_summaries WHERE segment = OLD.segment AND line = OLD.line; END;
"#;

const LATEST_METRIC_PRIORITY_SQL: &str = "CASE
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
  END";

const RUN_RECORD_STATS_SQL: &str =
    "SELECT s.attempt, MIN(st.first_t) first_t, MAX(st.last_t) last_t, \
    MIN(st.first_step) first_step, MAX(st.last_step) last_step \
    FROM segments s JOIN segment_record_stats st USING(segment) \
    WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3 GROUP BY s.attempt";

const PROJECT_RECORD_STATS_SQL: &str =
    "SELECT s.run, s.attempt, MIN(st.first_t) first_t, MAX(st.last_t) last_t, \
    MIN(st.first_step) first_step, MAX(st.last_step) last_step \
    FROM segments s JOIN segment_record_stats st USING(segment) \
    WHERE s.org = ?1 AND s.project = ?2 GROUP BY s.run, s.attempt";

const RICH_CTE: &str = "
WITH scoped AS (
    SELECT * FROM segments WHERE org = ?1 AND project = ?2 AND run = ?3 AND error IS NULL
), frontiers AS (
    SELECT s.attempt, MIN(r.step) frontier FROM (
        SELECT segment, step FROM episode_records
        UNION ALL SELECT segment, step FROM content_records
    ) r JOIN scoped s USING(segment) GROUP BY s.attempt
), later AS (
    SELECT attempt, MIN(frontier) OVER (
        ORDER BY attempt DESC ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) frontier FROM frontiers
), records AS (
    SELECT r.*, q.payload summary, s.attempt, s.rank, s.writer, s.seq, s.stream,
           COALESCE(r.step >= later.frontier, 0) replayed
    FROM content_records r JOIN scoped s USING(segment)
    JOIN content_summaries q USING(segment, line) LEFT JOIN later USING(attempt)
)
";

const RICH_ORDER: &str = "t DESC, attempt DESC, seq DESC, line DESC, writer DESC, rank DESC";

#[derive(Debug)]
pub enum IndexError {
    Validation(String),
    BlobIntegrity(String),
    Store(StoreError),
    Db(String),
}

impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IndexError::Validation(m) => f.write_str(m),
            IndexError::BlobIntegrity(m) => f.write_str(m),
            IndexError::Store(e) => write!(f, "{e}"),
            IndexError::Db(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for IndexError {}

impl From<FormatError> for IndexError {
    fn from(err: FormatError) -> Self {
        IndexError::Validation(err.0)
    }
}

impl From<rusqlite::Error> for IndexError {
    fn from(err: rusqlite::Error) -> Self {
        IndexError::Db(err.to_string())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ScanResult {
    pub ingested_segments: usize,
    pub indexed_segments: i64,
    pub errors: usize,
    pub last_scan_at: f64,
}

#[derive(Debug, Clone)]
pub struct RunAccessMetadata {
    pub owner: Option<String>,
    pub visibility: String,
    pub workload_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct BlobReference {
    pub content_type: Option<String>,
    pub bytes: Option<i64>,
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Bounded read-only SQLite connection pool (`PRAGMA query_only = ON`, WAL snapshots).
struct ReadPool {
    db_path: PathBuf,
    max_size: usize,
    state: Mutex<ReadPoolState>,
    available: Condvar,
}

struct ReadPoolState {
    idle: Vec<Connection>,
    checked_out: usize,
    generation: u64,
    closed: bool,
}

struct PooledReadConn<'a> {
    pool: &'a ReadPool,
    conn: Option<Connection>,
    generation: u64,
}

impl<'a> std::ops::Deref for PooledReadConn<'a> {
    type Target = Connection;
    fn deref(&self) -> &Self::Target {
        self.conn.as_ref().expect("connection present")
    }
}

impl<'a> Drop for PooledReadConn<'a> {
    fn drop(&mut self) {
        if let Some(conn) = self.conn.take() {
            let _ = conn.execute_batch("ROLLBACK");
            let mut guard = self.pool.state.lock().unwrap();
            guard.checked_out = guard.checked_out.saturating_sub(1);
            if !guard.closed
                && self.generation == guard.generation
                && guard.idle.len() < self.pool.max_size
            {
                guard.idle.push(conn);
            }
            // Otherwise `conn` is dropped and cleanly closed.
            self.pool.available.notify_one();
        }
    }
}

impl ReadPool {
    fn new(db_path: PathBuf, max_size: usize) -> Self {
        Self {
            db_path,
            max_size: max_size.max(1),
            state: Mutex::new(ReadPoolState {
                idle: Vec::new(),
                checked_out: 0,
                generation: 0,
                closed: false,
            }),
            available: Condvar::new(),
        }
    }

    fn open_readonly(path: &Path) -> Result<Connection, rusqlite::Error> {
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.execute_batch(
            "PRAGMA busy_timeout = 30000;
             PRAGMA query_only = ON;
             PRAGMA cache_size = -2000;
             PRAGMA temp_store = MEMORY;",
        )?;
        Ok(conn)
    }

    fn acquire(&self) -> Result<PooledReadConn<'_>, IndexError> {
        let mut guard = self.state.lock().unwrap();
        loop {
            if guard.closed {
                return Err(IndexError::Db("tracking index pool is closed".into()));
            }
            if let Some(conn) = guard.idle.pop() {
                let generation = guard.generation;
                guard.checked_out += 1;
                drop(guard);
                if conn.execute_batch("BEGIN").is_ok() {
                    return Ok(PooledReadConn {
                        pool: self,
                        conn: Some(conn),
                        generation,
                    });
                }
                // Stale/broken connection: drop it and open a fresh one below.
                let mut g = self.state.lock().unwrap();
                g.checked_out = g.checked_out.saturating_sub(1);
                self.available.notify_one();
                guard = g;
                continue;
            }
            if guard.checked_out < self.max_size {
                let generation = guard.generation;
                guard.checked_out += 1;
                drop(guard);
                match Self::open_readonly(&self.db_path) {
                    Ok(conn) => {
                        if let Err(err) = conn.execute_batch("BEGIN") {
                            let mut g = self.state.lock().unwrap();
                            g.checked_out = g.checked_out.saturating_sub(1);
                            self.available.notify_one();
                            return Err(err.into());
                        }
                        return Ok(PooledReadConn {
                            pool: self,
                            conn: Some(conn),
                            generation,
                        });
                    }
                    Err(err) => {
                        let mut g = self.state.lock().unwrap();
                        g.checked_out = g.checked_out.saturating_sub(1);
                        self.available.notify_one();
                        return Err(err.into());
                    }
                }
            }
            guard = self.available.wait(guard).unwrap();
        }
    }

    fn close(&self) {
        let mut guard = self.state.lock().unwrap();
        guard.closed = true;
        guard.generation = guard.generation.wrapping_add(1);
        guard.idle.clear();
        self.available.notify_all();
    }

    #[cfg(test)]
    fn stats(&self) -> (usize, usize) {
        let guard = self.state.lock().unwrap();
        (guard.idle.len(), guard.checked_out)
    }
}

type AccessCacheKey = (String, String, String);

pub struct TrackingIndex {
    db_path: PathBuf,
    writer: Mutex<Connection>,
    read_pool: Option<ReadPool>,
    scan_lock: tokio::sync::Mutex<()>,
    access_cache: Mutex<HashMap<AccessCacheKey, Option<RunAccessMetadata>>>,
}

impl TrackingIndex {
    pub fn open(db_path: impl AsRef<Path>) -> Result<Self, IndexError> {
        Self::open_with_pool_size(db_path, DEFAULT_READ_POOL_SIZE)
    }

    pub fn open_with_pool_size(
        db_path: impl AsRef<Path>,
        read_pool_size: usize,
    ) -> Result<Self, IndexError> {
        let raw = db_path.as_ref().to_string_lossy();
        let is_memory = raw == ":memory:";
        let resolved_path = if is_memory {
            PathBuf::from(":memory:")
        } else {
            let expanded = expand_tilde(&raw);
            if let Some(parent) = expanded.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| IndexError::Db(format!("cannot create db dir: {e}")))?;
                }
            }
            expanded
        };

        let mut conn = if is_memory {
            Connection::open_in_memory()?
        } else {
            Connection::open_with_flags(
                &resolved_path,
                OpenFlags::SQLITE_OPEN_READ_WRITE
                    | OpenFlags::SQLITE_OPEN_CREATE
                    | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )?
        };

        if is_memory {
            conn.execute_batch(
                "PRAGMA foreign_keys = ON;
                 PRAGMA busy_timeout = 30000;
                 PRAGMA temp_store = MEMORY;",
            )?;
        } else {
            conn.execute_batch(
                "PRAGMA page_size = 8192;
                 PRAGMA journal_mode = WAL;
                 PRAGMA synchronous = NORMAL;
                 PRAGMA busy_timeout = 30000;
                 PRAGMA foreign_keys = ON;
                 PRAGMA cache_size = -4000;
                 PRAGMA temp_store = MEMORY;",
            )?;
        }
        conn.execute_batch(SCHEMA_SQL)?;
        {
            let tx = conn.transaction()?;
            populate_summaries(&tx)?;
            populate_latest_scalars(&tx)?;
            populate_run_metrics(&tx)?;
            populate_segment_record_stats(&tx)?;
            tx.commit()?;
        }
        let _ = conn.execute_batch("PRAGMA shrink_memory;");

        let read_pool = if is_memory {
            None
        } else {
            Some(ReadPool::new(resolved_path.clone(), read_pool_size))
        };

        Ok(Self {
            db_path: resolved_path,
            writer: Mutex::new(conn),
            read_pool,
            scan_lock: tokio::sync::Mutex::new(()),
            access_cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn close(&self) {
        self.access_cache.lock().unwrap().clear();
        if let Some(ref pool) = self.read_pool {
            pool.close();
        }
    }

    fn with_reader<T, F>(&self, f: F) -> Result<T, IndexError>
    where
        F: FnOnce(&Connection) -> Result<T, IndexError>,
    {
        if let Some(ref pool) = self.read_pool {
            let conn = pool.acquire()?;
            f(&conn)
        } else {
            let guard = self.writer.lock().unwrap();
            f(&guard)
        }
    }

    pub fn scan_state(&self) -> Result<(i64, Option<f64>), IndexError> {
        self.with_reader(|db| {
            let last_scan_at: Option<f64> = db
                .query_row(
                    "SELECT last_scan_at FROM scan_state WHERE id = 1",
                    [],
                    |r| r.get(0),
                )
                .optional()?
                .flatten();
            let indexed_segments: i64 =
                db.query_row("SELECT COUNT(*) FROM segments", [], |r| r.get(0))?;
            Ok((indexed_segments, last_scan_at))
        })
    }

    /// Parallel async segment scan with bounded channel pipeline and batched SQLite writes.
    pub async fn scan(self: &Arc<Self>, store: &TrackingStore) -> Result<ScanResult, IndexError> {
        let _scan_guard = self.scan_lock.lock().await;

        let seen: HashSet<String> = {
            let this = Arc::clone(self);
            tokio::task::spawn_blocking(move || -> Result<HashSet<String>, IndexError> {
                this.with_reader(|db| {
                    let mut stmt = db.prepare("SELECT segment FROM segments")?;
                    let mut rows = stmt.query([])?;
                    let mut set = HashSet::new();
                    while let Some(row) = rows.next()? {
                        set.insert(row.get::<_, String>(0)?);
                    }
                    Ok(set)
                })
            })
            .await
            .map_err(|_| IndexError::Db("scan seen-set task failed".into()))??
        };

        let listed = store.list("").await.map_err(IndexError::Store)?;
        let mut pending: Vec<(String, SegmentIdentity)> = listed
            .into_iter()
            .filter(|k| !seen.contains(k))
            .filter_map(|k| {
                let id = segment_identity(&k)?;
                Some((k, id))
            })
            .collect();
        // Sort by segment key so clustered WITHOUT ROWID inserts append monotonically.
        pending.sort_by(|a, b| a.0.cmp(&b.0));

        let is_cold_bulk = seen.is_empty() && pending.len() >= 16;
        let (ingested, errors) = if pending.is_empty() {
            (0usize, 0usize)
        } else {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<PreparedSegment>(SCAN_CHANNEL_BOUND);
            let store_for_prod = store.clone();
            let producer = tokio::spawn(async move {
                let mut in_flight: VecDeque<tokio::task::JoinHandle<Option<PreparedSegment>>> =
                    VecDeque::with_capacity(SCAN_CONCURRENCY);
                for (key, identity) in pending {
                    let store_c = store_for_prod.clone();
                    in_flight.push_back(tokio::spawn(async move {
                        let data = match store_c.get(&key).await {
                            Ok(bytes) => bytes,
                            // Transient download failures retry on the next scan.
                            Err(_) => return None,
                        };
                        let stream = identity.stream.clone();
                        let parsed = tokio::task::spawn_blocking(move || {
                            if stream == STREAM_SCALARS {
                                decode_and_validate_scalar_segment(&data)
                                    .map(PreparedPayload::Scalars)
                            } else {
                                let raw = decode_segment(&data)?;
                                validate_records(&stream, raw).map(PreparedPayload::Other)
                            }
                        })
                        .await;
                        Some(match parsed {
                            Ok(Ok(payload)) => PreparedSegment {
                                key,
                                identity,
                                payload,
                                error: None,
                            },
                            _ => PreparedSegment {
                                key,
                                identity,
                                payload: PreparedPayload::Empty,
                                error: Some("corrupt or invalid tracking segment"),
                            },
                        })
                    }));
                    if in_flight.len() >= SCAN_CONCURRENCY {
                        if let Some(handle) = in_flight.pop_front() {
                            if let Ok(Some(seg)) = handle.await {
                                if tx.send(seg).await.is_err() {
                                    break;
                                }
                            }
                        }
                    }
                }
                while let Some(handle) = in_flight.pop_front() {
                    if let Ok(Some(seg)) = handle.await {
                        if tx.send(seg).await.is_err() {
                            break;
                        }
                    }
                }
            });

            let this = Arc::clone(self);
            let writer_res = tokio::task::spawn_blocking(move || -> Result<(usize, usize), IndexError> {
                let mut conn = this.writer.lock().unwrap();
                let mut ingested = 0usize;
                let mut errors = 0usize;
                if is_cold_bulk {
                    // Cold initial bulk ingest: single WAL transaction with larger page cache.
                    // If opening an empty Python-created DB that already has `scalar_metric`,
                    // drop and rebuild it in one pass.
                    let had_scalar_metric: bool = conn
                        .query_row(
                            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'scalar_metric'",
                            [],
                            |r| r.get::<_, i64>(0),
                        )
                        .optional()?
                        .is_some();
                    let _ = conn.execute_batch(
                        "PRAGMA foreign_keys = OFF; PRAGMA cache_size = -32000;",
                    );
                    let bulk_res = (|| -> Result<(), IndexError> {
                        let tx = conn.transaction()?;
                        if had_scalar_metric {
                            tx.execute_batch("DROP INDEX IF EXISTS scalar_metric;")?;
                        }
                        while let Some(seg) = rx.blocking_recv() {
                            insert_one_segment(&tx, seg, &mut ingested, &mut errors)?;
                        }
                        if had_scalar_metric {
                            tx.execute_batch(
                                "CREATE INDEX IF NOT EXISTS scalar_metric ON scalars(metric, segment, step);",
                            )?;
                        }
                        tx.commit()?;
                        Ok(())
                    })();
                    let _ = conn.execute_batch(
                        "PRAGMA foreign_keys = ON; PRAGMA cache_size = -4000; PRAGMA shrink_memory;",
                    );
                    bulk_res?;
                } else {
                    let _ = conn.execute_batch("PRAGMA foreign_keys = OFF;");
                    let inc_res = (|| -> Result<(), IndexError> {
                        loop {
                            let Some(first) = rx.blocking_recv() else {
                                break;
                            };
                            let tx = conn.transaction()?;
                            insert_one_segment(&tx, first, &mut ingested, &mut errors)?;
                            let mut batch_count = 1usize;
                            while batch_count < 64 {
                                match rx.try_recv() {
                                    Ok(seg) => {
                                        insert_one_segment(&tx, seg, &mut ingested, &mut errors)?;
                                        batch_count += 1;
                                    }
                                    Err(_) => break,
                                }
                            }
                            tx.commit()?;
                        }
                        Ok(())
                    })();
                    let _ = conn.execute_batch("PRAGMA foreign_keys = ON; PRAGMA shrink_memory;");
                    inc_res?;
                }
                Ok((ingested, errors))
            })
            .await
            .map_err(|_| IndexError::Db("scan writer task failed".into()))?;
            let _ = producer.await;
            writer_res?
        };

        if ingested > 0 {
            self.access_cache.lock().unwrap().clear();
        }

        let now = unix_now();
        let this = Arc::clone(self);
        let total = tokio::task::spawn_blocking(move || -> Result<i64, IndexError> {
            let mut conn = this.writer.lock().unwrap();
            let tx = conn.transaction()?;
            tx.execute(
                "INSERT OR REPLACE INTO scan_state VALUES (1, ?1)",
                params![now],
            )?;
            let count: i64 = tx.query_row("SELECT COUNT(*) FROM segments", [], |r| r.get(0))?;
            tx.commit()?;
            let _ = conn.execute_batch("PRAGMA shrink_memory;");
            Ok(count)
        })
        .await
        .map_err(|_| IndexError::Db("scan state update task failed".into()))??;

        Ok(ScanResult {
            ingested_segments: ingested,
            indexed_segments: total,
            errors,
            last_scan_at: now,
        })
    }

    pub fn run_access_metadata(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
    ) -> Result<Option<RunAccessMetadata>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        let cache_key = (org.to_owned(), project.to_owned(), run_id.to_owned());
        if let Some(cached) = self.access_cache.lock().unwrap().get(&cache_key).cloned() {
            return Ok(cached);
        }
        let result = self.with_reader(|db| {
            let exists: Option<i64> = db
                .query_row(
                    "SELECT 1 FROM segments WHERE org = ?1 AND project = ?2 AND run = ?3 LIMIT 1",
                    params![org, project, run_id],
                    |r| r.get(0),
                )
                .optional()?;
            if exists.is_none() {
                return Ok(None);
            }
            let mut stmt = db.prepare_cached(
                "SELECT m.t, m.line, m.payload, s.attempt, s.rank, s.writer, s.seq
                 FROM metadata m
                 JOIN segments s USING(segment)
                 WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3 AND m.op = 'start'
                 ORDER BY m.t, s.attempt, s.seq, m.line, s.rank, s.writer",
            )?;
            let mut rows = stmt.query(params![org, project, run_id])?;
            let mut identity = RunIdentityState::new(run_id);
            while let Some(row) = rows.next()? {
                let t: f64 = row.get(0)?;
                let line: i64 = row.get(1)?;
                let payload: String = row.get(2)?;
                let attempt: i64 = row.get(3)?;
                let rank: i64 = row.get(4)?;
                let writer: String = row.get(5)?;
                let seq: i64 = row.get(6)?;
                if let Ok(Value::Object(rec)) = serde_json::from_str::<Value>(&payload) {
                    let order = MetaOrder::new(attempt, t, seq, line, rank, writer);
                    identity.apply_start(&rec, &order);
                }
            }
            Ok(Some(RunAccessMetadata {
                owner: identity.owner,
                visibility: identity.visibility,
                workload_id: identity.workload_id,
            }))
        })?;
        let mut cache = self.access_cache.lock().unwrap();
        if cache.len() >= ACCESS_CACHE_MAX_ENTRIES {
            cache.clear();
        }
        cache.insert(cache_key, result.clone());
        Ok(result)
    }

    pub fn list_runs(
        &self,
        org: &str,
        project: &str,
        status_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        if limit == 0 {
            return Err(IndexError::Validation(
                "limit must be a positive integer".into(),
            ));
        }
        let now = unix_now();
        self.with_reader(|db| {
            let mut attempts_by_run: HashMap<String, Vec<i64>> = HashMap::new();
            {
                let mut stmt = db.prepare_cached(
                    "SELECT DISTINCT run, attempt FROM segments WHERE org = ?1 AND project = ?2",
                )?;
                let mut rows = stmt.query(params![org, project])?;
                while let Some(row) = rows.next()? {
                    let run: String = row.get(0)?;
                    let attempt: i64 = row.get(1)?;
                    attempts_by_run.entry(run).or_default().push(attempt);
                }
            }
            if attempts_by_run.is_empty() {
                return Ok(Vec::new());
            }

            let mut meta_by_run: HashMap<String, Vec<MetaRow>> = HashMap::new();
            {
                let mut stmt = db.prepare_cached(
                    "SELECT s.run, m.t, m.line, m.op, m.payload, s.attempt, s.rank, s.writer, s.seq
                     FROM segments s JOIN metadata m USING(segment)
                     WHERE s.org = ?1 AND s.project = ?2
                     ORDER BY s.run, m.t, s.attempt, s.seq, m.line, s.rank, s.writer",
                )?;
                let mut rows = stmt.query(params![org, project])?;
                while let Some(row) = rows.next()? {
                    let run: String = row.get(0)?;
                    meta_by_run.entry(run).or_default().push(MetaRow {
                        t: row.get(1)?,
                        line: row.get(2)?,
                        op: row.get(3)?,
                        payload: row.get(4)?,
                        attempt: row.get(5)?,
                        rank: row.get(6)?,
                        writer: row.get(7)?,
                        seq: row.get(8)?,
                    });
                }
            }

            let mut stats_by_run: HashMap<String, Vec<RecordStatRow>> = HashMap::new();
            {
                let mut stmt = db.prepare_cached(PROJECT_RECORD_STATS_SQL)?;
                let mut rows = stmt.query(params![org, project])?;
                while let Some(row) = rows.next()? {
                    let run: String = row.get(0)?;
                    stats_by_run.entry(run).or_default().push(RecordStatRow {
                        attempt: row.get(1)?,
                        first_t: row.get(2)?,
                        last_t: row.get(3)?,
                        first_step: row.get(4)?,
                        last_step: row.get(5)?,
                    });
                }
            }

            let mut keys_count_by_run: HashMap<String, i64> = HashMap::new();
            {
                let mut stmt = db.prepare_cached(
                    "SELECT run, COUNT(*) AS keys_count FROM run_metrics
                     WHERE org = ?1 AND project = ?2 GROUP BY run",
                )?;
                let mut rows = stmt.query(params![org, project])?;
                while let Some(row) = rows.next()? {
                    keys_count_by_run.insert(row.get(0)?, row.get(1)?);
                }
            }

            let mut latest_by_run: HashMap<String, Vec<(String, f64)>> = HashMap::new();
            {
                let sql = format!(
                    "SELECT run, metric, value
                     FROM (
                         SELECT run, metric, value,
                                ROW_NUMBER() OVER (
                                    PARTITION BY run
                                    ORDER BY {LATEST_METRIC_PRIORITY_SQL}, metric
                                ) AS metric_rn
                         FROM (
                             SELECT ls.run, ls.metric, ls.value,
                                    ROW_NUMBER() OVER (
                                        PARTITION BY ls.run, ls.metric ORDER BY ls.rank
                                    ) AS rank_rn
                             FROM latest_scalars ls
                             WHERE ls.org = ?1 AND ls.project = ?2
                         )
                         WHERE rank_rn = 1
                     )
                     WHERE metric_rn <= ?3
                     ORDER BY run, metric_rn"
                );
                let mut stmt = db.prepare(&sql)?;
                let mut rows = stmt.query(params![org, project, MAX_LATEST_METRICS])?;
                while let Some(row) = rows.next()? {
                    let run: String = row.get(0)?;
                    let metric: String = row.get(1)?;
                    let val: Option<f64> = row.get(2)?;
                    if let Some(v) = val.filter(|v| v.is_finite()) {
                        latest_by_run.entry(run).or_default().push((metric, v));
                    }
                }
            }

            let mut summaries: Vec<(Option<f64>, String, Value)> = Vec::new();
            for (run, attempt_nums) in attempts_by_run {
                let built = build_run_summary(
                    org,
                    project,
                    &run,
                    &attempt_nums,
                    meta_by_run.get(&run).map(Vec::as_slice).unwrap_or(&[]),
                    stats_by_run.get(&run).map(Vec::as_slice).unwrap_or(&[]),
                    keys_count_by_run.get(&run).copied().unwrap_or(0),
                    latest_by_run.get(&run).map(Vec::as_slice).unwrap_or(&[]),
                    now,
                );
                if let Some(want) = status_filter {
                    if built.status != want {
                        continue;
                    }
                }
                summaries.push((built.updated_at, run, Value::Object(built.summary_map)));
            }
            summaries.sort_by(|a, b| {
                let ta = a.0.unwrap_or(f64::NEG_INFINITY);
                let tb = b.0.unwrap_or(f64::NEG_INFINITY);
                tb.total_cmp(&ta).then_with(|| a.1.cmp(&b.1))
            });
            summaries.truncate(limit);
            Ok(summaries.into_iter().map(|(_, _, v)| v).collect())
        })
    }

    pub fn run_detail(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
    ) -> Result<Option<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        let now = unix_now();
        self.with_reader(|db| {
            let mut segments_attempts: Vec<i64> = Vec::new();
            let mut seg_errors: Vec<Value> = Vec::new();
            {
                let mut stmt = db.prepare_cached(
                    "SELECT segment, attempt, error FROM segments
                     WHERE org = ?1 AND project = ?2 AND run = ?3 ORDER BY segment",
                )?;
                let mut rows = stmt.query(params![org, project, run_id])?;
                while let Some(row) = rows.next()? {
                    let seg: String = row.get(0)?;
                    let attempt: i64 = row.get(1)?;
                    let err: Option<String> = row.get(2)?;
                    segments_attempts.push(attempt);
                    if let Some(e) = err {
                        let mut emap = Map::new();
                        emap.insert("segment".into(), Value::String(seg));
                        emap.insert("error".into(), Value::String(e));
                        seg_errors.push(Value::Object(emap));
                    }
                }
            }
            if segments_attempts.is_empty() {
                return Ok(None);
            }

            let mut meta = Vec::new();
            {
                let mut stmt = db.prepare_cached(
                    "SELECT m.t, m.line, m.op, m.payload, s.attempt, s.rank, s.writer, s.seq
                     FROM metadata m JOIN segments s USING(segment)
                     WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3
                     ORDER BY m.t, s.attempt, s.seq, m.line, s.rank, s.writer",
                )?;
                let mut rows = stmt.query(params![org, project, run_id])?;
                while let Some(row) = rows.next()? {
                    meta.push(MetaRow {
                        t: row.get(0)?,
                        line: row.get(1)?,
                        op: row.get(2)?,
                        payload: row.get(3)?,
                        attempt: row.get(4)?,
                        rank: row.get(5)?,
                        writer: row.get(6)?,
                        seq: row.get(7)?,
                    });
                }
            }

            let mut scalar_stats = Vec::new();
            {
                let mut stmt = db.prepare_cached(RUN_RECORD_STATS_SQL)?;
                let mut rows = stmt.query(params![org, project, run_id])?;
                while let Some(row) = rows.next()? {
                    scalar_stats.push(RecordStatRow {
                        attempt: row.get(0)?,
                        first_t: row.get(1)?,
                        last_t: row.get(2)?,
                        first_step: row.get(3)?,
                        last_step: row.get(4)?,
                    });
                }
            }

            let mut keys: Vec<String> = Vec::new();
            {
                let mut stmt = db.prepare_cached(
                    "SELECT metric FROM run_metrics
                     WHERE org = ?1 AND project = ?2 AND run = ?3 ORDER BY metric",
                )?;
                let mut rows = stmt.query(params![org, project, run_id])?;
                while let Some(row) = rows.next()? {
                    keys.push(row.get(0)?);
                }
            }

            let mut latest_rows: Vec<(String, f64)> = Vec::new();
            {
                let sql = format!(
                    "SELECT ls.metric, ls.value
                     FROM latest_scalars ls
                     WHERE ls.org = ?1 AND ls.project = ?2 AND ls.run = ?3
                       AND ls.rank = (
                           SELECT MIN(rank) FROM latest_scalars
                           WHERE org = ls.org AND project = ls.project AND run = ls.run AND metric = ls.metric
                       )
                     ORDER BY {LATEST_METRIC_PRIORITY_SQL}, ls.metric
                     LIMIT ?4"
                );
                let mut stmt = db.prepare(&sql)?;
                let mut rows = stmt.query(params![org, project, run_id, MAX_LATEST_METRICS])?;
                while let Some(row) = rows.next()? {
                    let m: String = row.get(0)?;
                    let v: Option<f64> = row.get(1)?;
                    if let Some(f) = v.filter(|x| x.is_finite()) {
                        latest_rows.push((m, f));
                    }
                }
            }

            let built = build_run_summary(
                org,
                project,
                run_id,
                &segments_attempts,
                &meta,
                &scalar_stats,
                keys.len() as i64,
                &latest_rows,
                now,
            );

            let mut axes_set = BTreeSet::new();
            {
                let mut stmt = db.prepare_cached(
                    "SELECT st.axes_keys FROM segments s
                     JOIN segment_record_stats st USING(segment)
                     WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3
                       AND s.stream = 'scalars' AND st.axes_keys IS NOT NULL",
                )?;
                let mut rows = stmt.query(params![org, project, run_id])?;
                while let Some(row) = rows.next()? {
                    let s: String = row.get(0)?;
                    if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&s) {
                        for item in items {
                            if let Some(k) = item.as_str() {
                                axes_set.insert(k.to_owned());
                            }
                        }
                    }
                }
                // Fallback for any scalar segment inserted externally without `axes_keys`.
                let mut fb_stmt = db.prepare_cached(
                    "SELECT DISTINCT sr.axes FROM scalar_records sr
                     JOIN segments s USING(segment)
                     LEFT JOIN segment_record_stats st USING(segment)
                     WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3
                       AND (st.segment IS NULL OR st.axes_keys IS NULL)",
                )?;
                let mut fb_rows = fb_stmt.query(params![org, project, run_id])?;
                while let Some(row) = fb_rows.next()? {
                    let s: String = row.get(0)?;
                    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&s) {
                        for k in map.keys() {
                            axes_set.insert(k.clone());
                        }
                    }
                }
            }

            let mut hist_keys = Vec::new();
            {
                let mut stmt = db.prepare_cached(
                    "SELECT DISTINCT metric FROM histogram_records JOIN segments USING(segment)
                     WHERE org = ?1 AND project = ?2 AND run = ?3 ORDER BY metric",
                )?;
                let mut rows = stmt.query(params![org, project, run_id])?;
                while let Some(row) = rows.next()? {
                    hist_keys.push(Value::String(row.get(0)?));
                }
            }

            let episode_rows = load_episode_rows(db, org, project, run_id)?;
            let mut train_eps = 0i64;
            let mut eval_eps = 0i64;
            let mut ep_axes = BTreeSet::new();
            let mut envs = BTreeSet::new();
            let mut actors = HashSet::new();
            for row in &episode_rows {
                if row.replayed {
                    continue;
                }
                if row.kind == "train" {
                    train_eps += 1;
                } else if row.kind == "eval" {
                    eval_eps += 1;
                }
                for k in row.x.keys() {
                    ep_axes.insert(k.clone());
                }
                if let Some(ref e) = row.env {
                    envs.insert(e.clone());
                }
                if let Some(ref a) = row.actor {
                    actors.insert(a.clone());
                }
            }
            let mut episodes_counts = Map::new();
            episodes_counts.insert("train".into(), Value::Number(Number::from(train_eps)));
            episodes_counts.insert("eval".into(), Value::Number(Number::from(eval_eps)));

            // Phase 3 detail fields
            let mut p3_counts: HashMap<String, i64> = HashMap::new();
            {
                let sql = format!(
                    "{RICH_CTE} SELECT stream, COUNT(*) FROM records WHERE NOT replayed GROUP BY stream"
                );
                let mut stmt = db.prepare_cached(&sql)?;
                let mut rows = stmt.query(params![org, project, run_id])?;
                while let Some(row) = rows.next()? {
                    p3_counts.insert(row.get(0)?, row.get(1)?);
                }
            }
            let fetch_p3_keys = |stream: &str| -> Result<Vec<Value>, IndexError> {
                let sql = format!(
                    "{RICH_CTE} SELECT DISTINCT json_extract(summary, '$.key') name
                     FROM records WHERE NOT replayed AND stream = ?4 ORDER BY name"
                );
                let mut stmt = db.prepare_cached(&sql)?;
                let mut rows = stmt.query(params![org, project, run_id, stream])?;
                let mut out = Vec::new();
                while let Some(row) = rows.next()? {
                    if let Some(name) = row.get::<_, Option<String>>(0)? {
                        out.push(Value::String(name));
                    }
                }
                Ok(out)
            };
            let table_keys = fetch_p3_keys("tables")?;
            let media_keys = fetch_p3_keys("media")?;

            // Stats aggregation across per-writer latest records
            let mut total_records = 0i64;
            let mut total_spilled = 0i64;
            let mut dropped_map = Map::new();
            for &dk in DROP_KEYS {
                dropped_map.insert(dk.into(), Value::Number(Number::from(0)));
            }
            for rec in built.writer_stats.values() {
                total_records += rec.get("records").and_then(Value::as_i64).unwrap_or(0);
                total_spilled += rec.get("spilled").and_then(Value::as_i64).unwrap_or(0);
                if let Some(drops) = rec.get("dropped").and_then(Value::as_object) {
                    for &dk in DROP_KEYS {
                        let prev = dropped_map[dk].as_i64().unwrap_or(0);
                        let add = drops.get(dk).and_then(Value::as_i64).unwrap_or(0);
                        dropped_map.insert(dk.into(), Value::Number(Number::from(prev + add)));
                    }
                }
            }
            let mut stats_obj = Map::new();
            stats_obj.insert("records".into(), Value::Number(Number::from(total_records)));
            stats_obj.insert("dropped".into(), Value::Object(dropped_map));
            stats_obj.insert("spilled".into(), Value::Number(Number::from(total_spilled)));

            let mut out = built.summary_map;
            out.insert(
                "rollouts".into(),
                Value::Number(Number::from(p3_counts.get("rollouts").copied().unwrap_or(0))),
            );
            out.insert(
                "completion_groups".into(),
                Value::Number(Number::from(
                    p3_counts.get("completions").copied().unwrap_or(0),
                )),
            );
            out.insert("table_keys".into(), Value::Array(table_keys));
            out.insert("media_keys".into(), Value::Array(media_keys));
            out.insert("hist_keys".into(), Value::Array(hist_keys));
            out.insert("episodes".into(), Value::Object(episodes_counts));
            out.insert(
                "episode_axes".into(),
                Value::Array(ep_axes.into_iter().map(Value::String).collect()),
            );
            out.insert(
                "envs".into(),
                Value::Array(envs.into_iter().map(Value::String).collect()),
            );
            out.insert("actors".into(), Value::Number(Number::from(actors.len())));
            out.insert("config".into(), Value::Object(built.config));
            out.insert(
                "keys".into(),
                Value::Array(keys.into_iter().map(Value::String).collect()),
            );
            out.insert(
                "axes".into(),
                Value::Array(axes_set.into_iter().map(Value::String).collect()),
            );
            out.insert("attempt_list".into(), Value::Array(built.attempt_list));
            out.insert("stats".into(), Value::Object(stats_obj));
            out.insert("errors".into(), Value::Array(seg_errors));
            Ok(Some(Value::Object(out)))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn series(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
        keys: &[String],
        x: &str,
        points: usize,
        rank: Option<i64>,
        include_replayed: bool,
    ) -> Result<Option<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        if !(1..=5000).contains(&points) {
            return Err(IndexError::Validation(
                "points must be an integer from 1 through 5000".into(),
            ));
        }
        if !(1..=32).contains(&keys.len()) {
            return Err(IndexError::Validation(
                "request between 1 and 32 metric keys".into(),
            ));
        }
        for key in keys {
            validate_metric_key(key)?;
        }
        validate_metric_key(x)?;
        if let Some(r) = rank {
            if !(0..=9999).contains(&r) {
                return Err(IndexError::Validation("invalid rank".into()));
            }
        }

        self.with_reader(|db| {
            if !run_exists(db, org, project, run_id)? {
                return Ok(None);
            }
            let mut series_list = Vec::with_capacity(keys.len());
            for key in keys {
                series_list.push(query_one_series(
                    db,
                    org,
                    project,
                    run_id,
                    key,
                    x,
                    points,
                    rank,
                    include_replayed,
                )?);
            }
            let mut out = Map::new();
            out.insert("run_id".into(), Value::String(run_id.to_owned()));
            out.insert("x".into(), Value::String(x.to_owned()));
            out.insert("series".into(), Value::Array(series_list));
            Ok(Some(Value::Object(out)))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn histograms(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
        key: &str,
        x: &str,
        points: usize,
        bins: usize,
        rank: Option<i64>,
    ) -> Result<Option<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        validate_metric_key(key)?;
        validate_metric_key(x)?;
        if !(1..=1000).contains(&points) || !(1..=256).contains(&bins) {
            return Err(IndexError::Validation("invalid histogram query".into()));
        }
        if let Some(r) = rank {
            if !(0..=9999).contains(&r) {
                return Err(IndexError::Validation("invalid rank".into()));
            }
        }

        self.with_reader(|db| {
            if !run_exists(db, org, project, run_id)? {
                return Ok(None);
            }
            let selected_rank: i64 = match rank {
                Some(r) => r,
                None => {
                    let min_r: Option<i64> = db
                        .query_row(
                            "SELECT MIN(rank) FROM histogram_records JOIN segments USING(segment)
                             WHERE org = ?1 AND project = ?2 AND run = ?3 AND metric = ?4",
                            params![org, project, run_id, key],
                            |r| r.get(0),
                        )
                        .optional()?
                        .flatten();
                    min_r.unwrap_or(0)
                }
            };

            let mut display: BTreeMap<i64, (i64, String)> = BTreeMap::new();
            {
                let mut stmt = db.prepare_cached(
                    "SELECT h.payload, h.step, s.attempt FROM histogram_records h JOIN segments s USING(segment)
                     WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3 AND h.metric = ?4 AND s.rank = ?5
                     ORDER BY s.attempt, s.seq, h.line, s.writer",
                )?;
                let mut rows = stmt.query(params![org, project, run_id, key, selected_rank])?;
                while let Some(row) = rows.next()? {
                    let payload: String = row.get(0)?;
                    let step: i64 = row.get(1)?;
                    let attempt: i64 = row.get(2)?;
                    display.insert(step, (attempt, payload));
                }
            }

            let mut columns = Vec::new();
            for (step, (attempt, payload)) in display {
                let obj: Map<String, Value> = match serde_json::from_str(&payload) {
                    Ok(m) => m,
                    Err(_) => continue,
                };
                let t = obj.get("t").and_then(Value::as_f64).unwrap_or(0.0);
                let axes = obj
                    .get("x")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                let Some(display_x) = aggregates::resolve_axis(Some(step), t, &axes, x) else {
                    continue;
                };
                let edges: Vec<f64> = obj
                    .get("edges")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_f64).collect())
                    .unwrap_or_default();
                let counts: Vec<f64> = obj
                    .get("counts")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_f64).collect())
                    .unwrap_or_default();
                columns.push(HistColumnInput {
                    step,
                    attempt,
                    display_x,
                    edges,
                    counts,
                    n: obj.get("n").cloned().unwrap_or(Value::Null),
                    under: obj.get("under").cloned().unwrap_or(Value::Null),
                    over: obj.get("over").cloned().unwrap_or(Value::Null),
                    nonfinite: obj.get("nonfinite").cloned().unwrap_or(Value::Null),
                    min: obj.get("min").cloned().unwrap_or(Value::Null),
                    max: obj.get("max").cloned().unwrap_or(Value::Null),
                    mean: obj.get("mean").cloned().unwrap_or(Value::Null),
                    std: obj.get("std").cloned().unwrap_or(Value::Null),
                });
            }

            let total = columns.len();
            let downsampled = total > points;
            if downsampled {
                let indices: Vec<usize> = if points == 1 {
                    vec![total - 1]
                } else {
                    let mut set = BTreeSet::new();
                    for i in 0..points {
                        let idx = ((i * (total - 1)) as f64 / ((points - 1) as f64))
                            .round_ties_even() as usize;
                        set.insert(idx);
                    }
                    set.into_iter().collect()
                };
                columns = indices.into_iter().map(|i| columns[i].clone()).collect();
            }
            let (edges, grid_columns) = aggregates::histogram_grid(&columns, bins);

            let mut out = Map::new();
            out.insert("run_id".into(), Value::String(run_id.to_owned()));
            out.insert("key".into(), Value::String(key.to_owned()));
            out.insert("rank".into(), Value::Number(Number::from(selected_rank)));
            out.insert("x".into(), Value::String(x.to_owned()));
            out.insert(
                "edges".into(),
                Value::Array(edges.into_iter().map(f64_value).collect()),
            );
            out.insert("columns".into(), Value::Array(grid_columns));
            out.insert("total".into(), Value::Number(Number::from(total)));
            out.insert("downsampled".into(), Value::Bool(downsampled));
            Ok(Some(Value::Object(out)))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn episodes(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
        kind: Option<&str>,
        actor: Option<&str>,
        env: Option<&str>,
        limit: usize,
        offset: u64,
        include_replayed: bool,
    ) -> Result<Option<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        validate_episode_filters(kind, actor, env)?;
        if !(1..=1000).contains(&limit) {
            return Err(IndexError::Validation("invalid episode limit".into()));
        }
        let sql_offset = offset.min(i64::MAX as u64) as i64;
        self.with_reader(|db| {
            if !run_exists(db, org, project, run_id)? {
                return Ok(None);
            }
            let base = format!(
                "{RICH_CTE}, episode_selection AS (
                    SELECT e.*, s.attempt, s.rank, s.writer, s.seq,
                           COALESCE(e.step >= later.frontier, 0) replayed
                    FROM episode_records e JOIN scoped s USING(segment) LEFT JOIN later USING(attempt)
                ) "
            );
            let where_clause = "WHERE (?4 OR NOT replayed) \
                AND (?5 IS NULL OR json_extract(payload, '$.kind') = ?5) \
                AND (?6 IS NULL OR json_extract(payload, '$.actor') = ?6) \
                AND (?7 IS NULL OR json_extract(payload, '$.env') = ?7)";
            let inc_int: i64 = i64::from(include_replayed);
            let total: i64 = {
                let sql = format!("{base} SELECT COUNT(*) FROM episode_selection {where_clause}");
                let mut stmt = db.prepare_cached(&sql)?;
                stmt.query_row(params![org, project, run_id, inc_int, kind, actor, env], |r| {
                    r.get(0)
                })?
            };
            let mut items = Vec::new();
            {
                let sql = format!(
                    "{base} SELECT payload, attempt, rank, replayed FROM episode_selection \
                     {where_clause} ORDER BY {RICH_ORDER} LIMIT ?8 OFFSET ?9"
                );
                let mut stmt = db.prepare_cached(&sql)?;
                let mut rows = stmt.query(params![
                    org,
                    project,
                    run_id,
                    inc_int,
                    kind,
                    actor,
                    env,
                    limit as i64,
                    sql_offset
                ])?;
                while let Some(row) = rows.next()? {
                    let payload: String = row.get(0)?;
                    let attempt: i64 = row.get(1)?;
                    let rank: i64 = row.get(2)?;
                    let replayed: i64 = row.get(3)?;
                    let mut map: Map<String, Value> = serde_json::from_str(&payload)
                        .map_err(|e| IndexError::Db(e.to_string()))?;
                    map.insert("attempt".into(), Value::Number(Number::from(attempt)));
                    map.insert("rank".into(), Value::Number(Number::from(rank)));
                    map.insert("replayed".into(), Value::Bool(replayed != 0));
                    items.push(Value::Object(map));
                }
            }
            let mut out = Map::new();
            out.insert("episodes".into(), Value::Array(items));
            out.insert("total".into(), Value::Number(Number::from(total)));
            Ok(Some(Value::Object(out)))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn episode_curve(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
        metric: &str,
        kind: &str,
        x: &str,
        points: usize,
        env: Option<&str>,
        actor: Option<&str>,
    ) -> Result<Option<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        validate_episode_filters(Some(kind), actor, env)?;
        if !matches!(metric, "return" | "length") {
            return Err(IndexError::Validation(
                "invalid episode curve metric".into(),
            ));
        }
        validate_metric_key(x)?;
        if !(1..=2000).contains(&points) {
            return Err(IndexError::Validation("invalid points".into()));
        }

        self.with_reader(|db| {
            if !run_exists(db, org, project, run_id)? {
                return Ok(None);
            }
            let all_rows = load_episode_rows(db, org, project, run_id)?;
            let filtered: Vec<&EpisodeRow> = all_rows
                .iter()
                .filter(|r| {
                    r.kind == kind
                        && actor.is_none_or(|a| r.actor.as_deref() == Some(a))
                        && env.is_none_or(|e| r.env.as_deref() == Some(e))
                })
                .collect();
            let excluded = filtered.iter().filter(|r| r.replayed).count();
            let visible: Vec<&EpisodeRow> = filtered
                .into_iter()
                .filter(|r| !r.replayed && aggregates::resolve_axis(r.step, r.t, &r.x, x).is_some())
                .collect();
            let nonfinite = if metric == "return" {
                visible.iter().filter(|r| r.ret_is_str).count()
            } else {
                0
            };
            let buckets = aggregates::curve_buckets(&visible, metric, x, points);
            let mut out = Map::new();
            out.insert("run_id".into(), Value::String(run_id.to_owned()));
            out.insert("metric".into(), Value::String(metric.to_owned()));
            out.insert("kind".into(), Value::String(kind.to_owned()));
            out.insert("x".into(), Value::String(x.to_owned()));
            out.insert("buckets".into(), Value::Array(buckets));
            out.insert("total".into(), Value::Number(Number::from(visible.len())));
            out.insert("nonfinite".into(), Value::Number(Number::from(nonfinite)));
            out.insert(
                "replayed_excluded".into(),
                Value::Number(Number::from(excluded)),
            );
            Ok(Some(Value::Object(out)))
        })
    }

    pub fn episode_breakdown(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
        kind: &str,
        last: usize,
    ) -> Result<Option<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        validate_episode_filters(Some(kind), None, None)?;
        if !(1..=5000).contains(&last) {
            return Err(IndexError::Validation("invalid last window".into()));
        }

        self.with_reader(|db| {
            if !run_exists(db, org, project, run_id)? {
                return Ok(None);
            }
            let all_rows = load_episode_rows(db, org, project, run_id)?;
            let excluded = all_rows.iter().filter(|r| r.replayed).count();
            let visible: Vec<&EpisodeRow> = all_rows.iter().filter(|r| !r.replayed).collect();
            let mut out = aggregates::breakdown(&visible, kind, last);
            out.insert(
                "replayed_excluded".into(),
                Value::Number(Number::from(excluded)),
            );
            Ok(Some(Value::Object(out)))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rollouts_db(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
        kind: Option<&str>,
        actor: Option<&str>,
        limit: usize,
        offset: u64,
        include_replayed: bool,
    ) -> Result<Option<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        validate_episode_filters(kind, actor, None)?;
        if !(1..=500).contains(&limit) {
            return Err(IndexError::Validation("invalid rollouts limit".into()));
        }
        let sql_offset = offset.min(i64::MAX as u64) as i64;
        self.with_reader(|db| {
            if !run_exists(db, org, project, run_id)? {
                return Ok(None);
            }
            let inc_int = i64::from(include_replayed);
            let where_clause = "stream = 'rollouts' AND (?4 OR NOT replayed) \
                AND (?5 IS NULL OR json_extract(summary, '$.kind') = ?5) \
                AND (?6 IS NULL OR json_extract(summary, '$.actor') = ?6)";
            let total: i64 = {
                let sql = format!("{RICH_CTE} SELECT COUNT(*) FROM records WHERE {where_clause}");
                let mut stmt = db.prepare_cached(&sql)?;
                stmt.query_row(params![org, project, run_id, inc_int, kind, actor], |r| {
                    r.get(0)
                })?
            };
            let mut items = Vec::new();
            {
                let sql = format!(
                    "{RICH_CTE} SELECT summary, attempt, rank, writer, seq, line, replayed \
                     FROM records WHERE {where_clause} ORDER BY {RICH_ORDER} LIMIT ?7 OFFSET ?8"
                );
                let mut stmt = db.prepare_cached(&sql)?;
                let mut rows = stmt.query(params![
                    org,
                    project,
                    run_id,
                    inc_int,
                    kind,
                    actor,
                    limit as i64,
                    sql_offset
                ])?;
                while let Some(row) = rows.next()? {
                    let mut map = decode_rich_row(row)?;
                    map.remove("writer");
                    map.remove("_stream");
                    map.remove("_refs");
                    // Mark video ref for availability annotation outside DB lock.
                    if let Some(Value::Object(ref mut vid)) = map.get_mut("video") {
                        vid.insert("available".into(), Value::Bool(false));
                    }
                    items.push(Value::Object(map));
                }
            }
            let mut out = Map::new();
            out.insert("rollouts".into(), Value::Array(items));
            out.insert("total".into(), Value::Number(Number::from(total)));
            Ok(Some(Value::Object(out)))
        })
    }

    pub fn rollout_detail_db(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
        rollout_id: &str,
    ) -> Result<Option<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        let parsed = parse_rich_id(rollout_id)?;
        self.with_reader(|db| {
            if !run_exists(db, org, project, run_id)? {
                return Ok(None);
            }
            let Some(mut map) = fetch_rich_detail(db, org, project, run_id, "rollouts", &parsed)?
            else {
                return Ok(None);
            };
            strip_internal_public_keys(&mut map);
            if let Some(Value::Object(ref mut vid)) = map.get_mut("video") {
                vid.insert("available".into(), Value::Bool(false));
            }
            Ok(Some(Value::Object(map)))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn completions(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
        step: Option<i64>,
        limit: usize,
        offset: u64,
        sort: &str,
        include_replayed: bool,
    ) -> Result<Option<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        if let Some(s) = step {
            if s < 0 {
                return Err(IndexError::Validation("invalid step".into()));
            }
        }
        if !matches!(sort, "recent" | "zero_variance" | "reward") {
            return Err(IndexError::Validation("invalid completion sort".into()));
        }
        if !(1..=500).contains(&limit) {
            return Err(IndexError::Validation("invalid completions limit".into()));
        }
        let sql_offset = offset.min(i64::MAX as u64) as i64;

        self.with_reader(|db| {
            if !run_exists(db, org, project, run_id)? {
                return Ok(None);
            }
            let inc_int = i64::from(include_replayed);
            let where_clause =
                "stream = 'completions' AND (?4 OR NOT replayed) AND (?5 IS NULL OR step = ?5)";
            let order_clause = match sort {
                "zero_variance" => {
                    format!("json_extract(summary, '$.zero_variance') DESC, {RICH_ORDER}")
                }
                "reward" => format!(
                    "json_extract(summary, '$.mean_reward') IS NULL, \
                     json_extract(summary, '$.mean_reward') DESC, {RICH_ORDER}"
                ),
                _ => RICH_ORDER.to_owned(),
            };
            let total: i64 = {
                let sql = format!("{RICH_CTE} SELECT COUNT(*) FROM records WHERE {where_clause}");
                let mut stmt = db.prepare_cached(&sql)?;
                stmt.query_row(params![org, project, run_id, inc_int, step], |r| r.get(0))?
            };

            let mut groups = Vec::new();
            {
                let sql = format!(
                    "{RICH_CTE} SELECT summary, attempt, rank, writer, seq, line, replayed \
                     FROM records WHERE {where_clause} ORDER BY {order_clause} LIMIT ?6 OFFSET ?7"
                );
                let mut stmt = db.prepare(&sql)?;
                let mut rows = stmt.query(params![
                    org,
                    project,
                    run_id,
                    inc_int,
                    step,
                    limit as i64,
                    sql_offset
                ])?;
                while let Some(row) = rows.next()? {
                    let attempt: i64 = row.get(1)?;
                    let rank: i64 = row.get(2)?;
                    let writer: String = row.get(3)?;
                    let seq: i64 = row.get(4)?;
                    let line: i64 = row.get(5)?;
                    let mut map = decode_rich_row(row)?;
                    let needs_preview = map
                        .get("prompt_preview")
                        .and_then(Value::as_str)
                        .is_none_or(str::is_empty);
                    map.remove("writer");
                    map.remove("seq");
                    map.remove("line");
                    map.remove("_stream");
                    map.remove("_refs");
                    map.remove("_stats");
                    if needs_preview {
                        let sql_full = format!(
                            "{RICH_CTE} SELECT json_extract(payload, '$.prompt') FROM records \
                             WHERE stream = 'completions' AND attempt = ?4 AND rank = ?5 \
                             AND writer = ?6 AND seq = ?7 AND line = ?8 LIMIT 1"
                        );
                        let full_prompt: Option<String> = db
                            .query_row(
                                &sql_full,
                                params![org, project, run_id, attempt, rank, writer, seq, line],
                                |r| r.get(0),
                            )
                            .optional()?
                            .flatten();
                        let fallback = map.get("prompt").and_then(Value::as_str).unwrap_or("");
                        let source = full_prompt.as_deref().unwrap_or(fallback);
                        map.insert(
                            "prompt_preview".into(),
                            Value::String(aggregates::extract_prompt_preview(source, 240)),
                        );
                    }
                    groups.push(Value::Object(map));
                }
            }

            let mut steps = Vec::new();
            {
                let sql = format!(
                    "{RICH_CTE} SELECT DISTINCT step FROM records \
                     WHERE stream = 'completions' AND (?4 OR NOT replayed) AND step IS NOT NULL \
                     ORDER BY step LIMIT 2000"
                );
                let mut stmt = db.prepare_cached(&sql)?;
                let mut rows = stmt.query(params![org, project, run_id, inc_int])?;
                while let Some(row) = rows.next()? {
                    steps.push(Value::Number(Number::from(row.get::<_, i64>(0)?)));
                }
            }

            let mut out = Map::new();
            out.insert("groups".into(), Value::Array(groups));
            out.insert("total".into(), Value::Number(Number::from(total)));
            out.insert("steps".into(), Value::Array(steps));
            Ok(Some(Value::Object(out)))
        })
    }

    pub fn completion_detail(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
        completion_id: &str,
    ) -> Result<Option<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        let parsed = parse_rich_id(completion_id)?;
        self.with_reader(|db| {
            if !run_exists(db, org, project, run_id)? {
                return Ok(None);
            }
            let Some(mut row) =
                fetch_rich_detail(db, org, project, run_id, "completions", &parsed)?
            else {
                return Ok(None);
            };
            let id = row
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let attempt = row.get("attempt").and_then(Value::as_i64).unwrap_or(0);
            let rank = row.get("rank").and_then(Value::as_i64).unwrap_or(0);
            let replayed = row
                .get("replayed")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let mut merged = completion_summary(&row, &id, attempt, rank, replayed);
            strip_internal_public_keys(&mut row);
            // Public full record overrides truncated prompt from completion_summary.
            for (k, v) in row {
                merged.insert(k, v);
            }
            Ok(Some(Value::Object(merged)))
        })
    }

    pub fn completion_stats(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
        points: usize,
    ) -> Result<Option<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        if !(1..=2000).contains(&points) {
            return Err(IndexError::Validation("invalid points".into()));
        }
        self.with_reader(|db| {
            if !run_exists(db, org, project, run_id)? {
                return Ok(None);
            }
            let mut by_step: BTreeMap<i64, Vec<Map<String, Value>>> = BTreeMap::new();
            let sql = format!(
                "{RICH_CTE} SELECT summary, attempt, rank, writer, seq, line, replayed \
                 FROM records WHERE stream = 'completions' AND NOT replayed AND step IS NOT NULL"
            );
            let mut stmt = db.prepare_cached(&sql)?;
            let mut rows = stmt.query(params![org, project, run_id])?;
            while let Some(row) = rows.next()? {
                let map = decode_rich_row(row)?;
                if let Some(s) = map.get("step").and_then(Value::as_i64) {
                    by_step.entry(s).or_default().push(map);
                }
            }
            let buckets = completion_stats_buckets(&by_step, points);
            let mut out = Map::new();
            out.insert("steps".into(), Value::Array(buckets));
            Ok(Some(Value::Object(out)))
        })
    }

    pub fn tables_db(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
        key: Option<&str>,
        step: Option<i64>,
    ) -> Result<Option<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        if let Some(k) = key {
            validate_metric_key(k)?;
        }
        if let Some(s) = step {
            if s < 0 {
                return Err(IndexError::Validation("invalid step".into()));
            }
        }
        self.with_reader(|db| {
            if !run_exists(db, org, project, run_id)? {
                return Ok(None);
            }
            let Some(table_key) = key else {
                let sql = format!(
                    "{RICH_CTE} SELECT json_extract(summary, '$.key') name, COUNT(*), MAX(step) \
                     FROM records WHERE stream = 'tables' AND NOT replayed \
                     GROUP BY name ORDER BY name"
                );
                let mut stmt = db.prepare_cached(&sql)?;
                let mut rows = stmt.query(params![org, project, run_id])?;
                let mut keys = Vec::new();
                while let Some(row) = rows.next()? {
                    let name: String = row.get(0)?;
                    let count: i64 = row.get(1)?;
                    let last_step: Option<i64> = row.get(2)?;
                    let mut entry = Map::new();
                    entry.insert("key".into(), Value::String(name));
                    entry.insert("count".into(), Value::Number(Number::from(count)));
                    entry.insert(
                        "last_step".into(),
                        last_step
                            .map(|s| Value::Number(Number::from(s)))
                            .unwrap_or(Value::Null),
                    );
                    keys.push(Value::Object(entry));
                }
                let mut out = Map::new();
                out.insert("keys".into(), Value::Array(keys));
                return Ok(Some(Value::Object(out)));
            };

            let sql = format!(
                "{RICH_CTE} SELECT payload, attempt, rank, writer, seq, line, replayed \
                 FROM records WHERE stream = 'tables' AND NOT replayed \
                 AND json_extract(summary, '$.key') = ?4 AND (?5 IS NULL OR step = ?5) \
                 ORDER BY step IS NOT NULL DESC, step DESC, attempt DESC, seq DESC, line DESC, writer DESC, rank DESC \
                 LIMIT 1"
            );
            let mut stmt = db.prepare_cached(&sql)?;
            let selected = stmt
                .query_row(params![org, project, run_id, table_key, step], decode_rich_row)
                .optional()?;
            let Some(row_map) = selected else {
                return Ok(None);
            };
            let mut steps = Vec::new();
            {
                let steps_sql = format!(
                    "{RICH_CTE} SELECT DISTINCT step FROM records \
                     WHERE stream = 'tables' AND NOT replayed \
                     AND json_extract(summary, '$.key') = ?4 AND step IS NOT NULL ORDER BY step"
                );
                let mut sstmt = db.prepare_cached(&steps_sql)?;
                let mut srows = sstmt.query(params![org, project, run_id, table_key])?;
                while let Some(r) = srows.next()? {
                    steps.push(Value::Number(Number::from(r.get::<_, i64>(0)?)));
                }
            }
            let mut annotated_rows = Vec::new();
            if let Some(Value::Array(raw_rows)) = row_map.get("rows") {
                for r in raw_rows {
                    if let Some(cells) = r.as_array() {
                        let mut out_cells = Vec::with_capacity(cells.len());
                        for cell in cells {
                            if let Some(obj) = cell.as_object() {
                                let mut c = obj.clone();
                                c.insert("available".into(), Value::Bool(false));
                                out_cells.push(Value::Object(c));
                            } else {
                                out_cells.push(cell.clone());
                            }
                        }
                        annotated_rows.push(Value::Array(out_cells));
                    }
                }
            }
            let mut out = Map::new();
            for field in ["key", "step", "t", "columns"] {
                out.insert(
                    field.into(),
                    row_map.get(field).cloned().unwrap_or(Value::Null),
                );
            }
            out.insert("rows".into(), Value::Array(annotated_rows));
            out.insert("steps".into(), Value::Array(steps));
            Ok(Some(Value::Object(out)))
        })
    }

    pub fn media_db(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
        key: Option<&str>,
        limit: usize,
        offset: u64,
    ) -> Result<Option<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        if let Some(k) = key {
            validate_metric_key(k)?;
        }
        if !(1..=1000).contains(&limit) {
            return Err(IndexError::Validation("invalid media limit".into()));
        }
        let sql_offset = offset.min(i64::MAX as u64) as i64;
        self.with_reader(|db| {
            if !run_exists(db, org, project, run_id)? {
                return Ok(None);
            }
            let where_clause = "stream = 'media' AND NOT replayed \
                AND (?4 IS NULL OR json_extract(summary, '$.key') = ?4)";
            let total: i64 = {
                let sql = format!("{RICH_CTE} SELECT COUNT(*) FROM records WHERE {where_clause}");
                let mut stmt = db.prepare_cached(&sql)?;
                stmt.query_row(params![org, project, run_id, key], |r| r.get(0))?
            };
            let mut items = Vec::new();
            {
                let sql = format!(
                    "{RICH_CTE} SELECT payload, attempt, rank, writer, seq, line, replayed \
                     FROM records WHERE {where_clause} ORDER BY {RICH_ORDER} LIMIT ?5 OFFSET ?6"
                );
                let mut stmt = db.prepare_cached(&sql)?;
                let mut rows =
                    stmt.query(params![org, project, run_id, key, limit as i64, sql_offset])?;
                while let Some(row) = rows.next()? {
                    let row_map = decode_rich_row(row)?;
                    let mut entry = Map::new();
                    for field in ["key", "step", "t", "caption"] {
                        entry.insert(
                            field.into(),
                            row_map.get(field).cloned().unwrap_or(Value::Null),
                        );
                    }
                    let mut blob_val = row_map.get("blob").cloned().unwrap_or(Value::Null);
                    if let Value::Object(ref mut bmap) = blob_val {
                        bmap.insert("available".into(), Value::Bool(false));
                    }
                    entry.insert("blob".into(), blob_val);
                    items.push(Value::Object(entry));
                }
            }
            let mut out = Map::new();
            out.insert("media".into(), Value::Array(items));
            out.insert("total".into(), Value::Number(Number::from(total)));
            Ok(Some(Value::Object(out)))
        })
    }

    pub fn blob_reference(
        &self,
        org: &str,
        project: &str,
        run_id: &str,
        digest: &str,
    ) -> Result<Option<BlobReference>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        validate_run_id(run_id)?;
        validate_sha256(digest)?;
        self.with_reader(|db| {
            if !run_exists(db, org, project, run_id)? {
                return Ok(None);
            }
            let mut stmt = db.prepare_cached(
                "SELECT json_extract(ref.value, '$.content_type'), json_extract(ref.value, '$.bytes')
                 FROM content_summaries q JOIN content_records c USING(segment, line)
                 JOIN segments s USING(segment), json_each(q.payload, '$._refs') ref
                 WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3 AND s.error IS NULL
                   AND json_extract(ref.value, '$.sha256') = ?4
                 ORDER BY s.attempt, s.seq, c.line, s.writer, s.rank, s.stream LIMIT 1",
            )?;
            let row = stmt
                .query_row(params![org, project, run_id, digest], |r| {
                    Ok(BlobReference {
                        content_type: r.get(0)?,
                        bytes: r.get(1)?,
                    })
                })
                .optional()?;
            Ok(row)
        })
    }
}

/// Annotate blob reference availability via a single lazy store listing (after DB connection release).
pub async fn annotate_availability(
    value: &mut Value,
    store: &TrackingStore,
    org: &str,
    project: &str,
    run_id: &str,
) {
    if !contains_blob_ref(value) {
        return;
    }
    let prefix = format!("{org}/{project}/{run_id}/blobs/");
    let keys: HashSet<String> = store
        .list(&prefix)
        .await
        .map(|v| v.into_iter().collect())
        .unwrap_or_default();
    mark_availability(value, &prefix, &keys);
}

fn contains_blob_ref(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            if map.contains_key("available") && map.contains_key("sha256") {
                return true;
            }
            map.values().any(contains_blob_ref)
        }
        Value::Array(items) => items.iter().any(contains_blob_ref),
        _ => false,
    }
}

fn mark_availability(value: &mut Value, prefix: &str, keys: &HashSet<String>) {
    match value {
        Value::Object(map) => {
            if map.contains_key("available") && map.contains_key("sha256") {
                let is_avail = map
                    .get("sha256")
                    .and_then(Value::as_str)
                    .is_some_and(|sha| keys.contains(&format!("{prefix}{sha}")));
                map.insert("available".into(), Value::Bool(is_avail));
                return;
            }
            for v in map.values_mut() {
                mark_availability(v, prefix, keys);
            }
        }
        Value::Array(items) => {
            for item in items {
                mark_availability(item, prefix, keys);
            }
        }
        _ => {}
    }
}

/// Verify and load an authorized blob from the object store (after DB connection release).
pub async fn fetch_verified_blob(
    reference: Option<BlobReference>,
    org: &str,
    project: &str,
    run_id: &str,
    digest: &str,
    store: &TrackingStore,
) -> Result<Option<(Vec<u8>, String)>, IndexError> {
    validate_sha256(digest)?;
    let Some(r) = reference else {
        return Ok(None);
    };
    let Some(content_type) = r.content_type else {
        return Ok(None);
    };
    if !is_allowed_media_type(&content_type) {
        return Ok(None);
    }
    match r.bytes {
        Some(n) if n >= 0 && (n as u64) <= MAX_BLOB_BYTES => {}
        _ => {
            return Err(IndexError::BlobIntegrity(
                "blob integrity check failed".into(),
            ))
        }
    }
    let rel = blob_key(run_id, digest)?;
    let key = format!("{org}/{project}/{rel}");
    let data = match store.get_bounded(&key, (MAX_BLOB_BYTES as usize) + 1).await {
        Ok(bytes) => bytes,
        Err(StoreError::NotFound) => return Ok(None),
        Err(StoreError::SizeLimit) => {
            return Err(IndexError::BlobIntegrity(
                "blob integrity check failed".into(),
            ))
        }
        Err(err) => return Err(IndexError::Store(err)),
    };
    if (data.len() as u64) > MAX_BLOB_BYTES {
        return Err(IndexError::BlobIntegrity(
            "blob integrity check failed".into(),
        ));
    }
    let actual_hex = sha256_hex(&data);
    if actual_hex != digest {
        return Err(IndexError::BlobIntegrity(
            "blob integrity check failed".into(),
        ));
    }
    Ok(Some((data, content_type)))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

// =========================================================================
// Internal helpers
// =========================================================================

enum PreparedPayload {
    Empty,
    Scalars(DecodedScalarSegment),
    Other(Vec<ValidatedRecord>),
}

struct PreparedSegment {
    key: String,
    identity: SegmentIdentity,
    payload: PreparedPayload,
    error: Option<&'static str>,
}

fn populate_summaries(db: &Connection) -> Result<(), IndexError> {
    let mut to_insert: Vec<(String, i64, String, String)> = Vec::new();
    {
        let mut stmt = db.prepare(
            "SELECT c.segment, c.line, c.payload, s.stream FROM content_records c
             JOIN segments s USING(segment) LEFT JOIN content_summaries q USING(segment, line)
             WHERE q.segment IS NULL",
        )?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            to_insert.push((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?));
        }
    }
    for (segment, line, payload, stream) in to_insert {
        if let Ok(Value::Object(record)) = serde_json::from_str::<Value>(&payload) {
            insert_content_summary(db, &segment, line, &stream, &record)?;
        }
    }
    Ok(())
}

fn populate_latest_scalars(db: &Connection) -> Result<(), IndexError> {
    let missing: Option<i64> = db
        .query_row(
            "SELECT 1
             FROM scalars v
             JOIN segments s USING(segment)
             WHERE v.value IS NOT NULL
               AND NOT EXISTS (
                   SELECT 1 FROM latest_scalars ls
                   WHERE ls.org = s.org AND ls.project = s.project AND ls.run = s.run
                     AND ls.metric = v.metric AND ls.rank = s.rank
               )
             LIMIT 1",
            [],
            |r| r.get(0),
        )
        .optional()?;
    if missing.is_none() {
        return Ok(());
    }
    db.execute(
        "INSERT OR REPLACE INTO latest_scalars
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
         WHERE rn = 1",
        [],
    )?;
    Ok(())
}

fn populate_run_metrics(db: &Connection) -> Result<(), IndexError> {
    let missing: Option<i64> = db
        .query_row(
            "SELECT 1
             FROM (SELECT DISTINCT metric, segment FROM scalars) v
             JOIN segments s USING(segment)
             WHERE NOT EXISTS (
                 SELECT 1 FROM run_metrics rm
                 WHERE rm.org = s.org AND rm.project = s.project
                   AND rm.run = s.run AND rm.metric = v.metric
             )
             LIMIT 1",
            [],
            |r| r.get(0),
        )
        .optional()?;
    if missing.is_none() {
        return Ok(());
    }
    db.execute(
        "INSERT OR IGNORE INTO run_metrics (org, project, run, metric)
         SELECT DISTINCT s.org, s.project, s.run, v.metric
         FROM (SELECT DISTINCT metric, segment FROM scalars) v
         JOIN segments s USING(segment)
         WHERE NOT EXISTS (
             SELECT 1 FROM run_metrics rm
             WHERE rm.org = s.org AND rm.project = s.project
               AND rm.run = s.run AND rm.metric = v.metric
         )",
        [],
    )?;
    Ok(())
}

fn insert_one_segment(
    tx: &Connection,
    seg: PreparedSegment,
    ingested: &mut usize,
    errors: &mut usize,
) -> Result<(), IndexError> {
    let exists: Option<i64> = {
        let mut check = tx.prepare_cached("SELECT 1 FROM segments WHERE segment = ?1")?;
        check
            .query_row(params![&seg.key], |r| r.get(0))
            .optional()?
    };
    if exists.is_some() {
        return Ok(());
    }
    if seg.error.is_some() {
        *errors += 1;
    }
    {
        let mut ins_seg = tx.prepare_cached(
            "INSERT INTO segments VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
        )?;
        ins_seg.execute(params![
            &seg.key,
            &seg.identity.org,
            &seg.identity.project,
            &seg.identity.run,
            &seg.identity.stream,
            i64::from(seg.identity.name.attempt),
            i64::from(seg.identity.name.rank),
            &seg.identity.name.writer,
            i64::from(seg.identity.name.seq),
            seg.error,
        ])?;
    }
    match seg.payload {
        PreparedPayload::Empty => {}
        PreparedPayload::Scalars(decoded) => {
            insert_scalar_segment(tx, &seg.key, &seg.identity, &decoded)?;
        }
        PreparedPayload::Other(records) => {
            insert_segment_records(tx, &seg.key, &seg.identity, &records)?;
        }
    }
    *ingested += 1;
    Ok(())
}

fn populate_segment_record_stats(db: &Connection) -> Result<(), IndexError> {
    // Ensure `axes_keys` column exists when opening a pre-existing DB created before it was added.
    let has_axes_col: bool = {
        let mut stmt = db.prepare("PRAGMA table_info(segment_record_stats)")?;
        let mut rows = stmt.query([])?;
        let mut found = false;
        while let Some(row) = rows.next()? {
            if row.get::<_, String>(1)?.as_str() == "axes_keys" {
                found = true;
                break;
            }
        }
        found
    };
    if !has_axes_col {
        db.execute_batch("ALTER TABLE segment_record_stats ADD COLUMN axes_keys TEXT;")?;
    }

    let missing_stats: Option<i64> = db
        .query_row(
            "SELECT 1 FROM segments s
             WHERE s.error IS NULL AND s.stream != 'meta'
               AND NOT EXISTS (SELECT 1 FROM segment_record_stats st WHERE st.segment = s.segment)
               AND (
                   EXISTS (SELECT 1 FROM scalar_records r WHERE r.segment = s.segment)
                   OR EXISTS (SELECT 1 FROM histogram_records r WHERE r.segment = s.segment)
                   OR EXISTS (SELECT 1 FROM episode_records r WHERE r.segment = s.segment)
                   OR EXISTS (SELECT 1 FROM content_records r WHERE r.segment = s.segment)
               )
             LIMIT 1",
            [],
            |r| r.get(0),
        )
        .optional()?;
    if missing_stats.is_some() {
        db.execute_batch(
            "INSERT OR IGNORE INTO segment_record_stats (segment, first_t, last_t, first_step, last_step)
             SELECT segment, MIN(t), MAX(t), MIN(step), MAX(step) FROM scalar_records GROUP BY segment;
             INSERT OR IGNORE INTO segment_record_stats (segment, first_t, last_t, first_step, last_step)
             SELECT segment, MIN(t), MAX(t), MIN(step), MAX(step) FROM histogram_records GROUP BY segment;
             INSERT OR IGNORE INTO segment_record_stats (segment, first_t, last_t, first_step, last_step)
             SELECT segment, MIN(t), MAX(t), MIN(step), MAX(step) FROM episode_records GROUP BY segment;
             INSERT OR IGNORE INTO segment_record_stats (segment, first_t, last_t, first_step, last_step)
             SELECT segment, MIN(t), MAX(t), MIN(step), MAX(step) FROM content_records GROUP BY segment;",
        )?;
    }

    // Backfill `axes_keys` for any scalar segment missing it (e.g. Python-created DBs).
    let mut segs_needing_axes: Vec<String> = Vec::new();
    {
        let mut stmt = db.prepare(
            "SELECT s.segment FROM segments s
             JOIN segment_record_stats st USING(segment)
             WHERE s.stream = 'scalars' AND s.error IS NULL AND st.axes_keys IS NULL",
        )?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            segs_needing_axes.push(row.get(0)?);
        }
    }
    if !segs_needing_axes.is_empty() {
        let mut q_axes =
            db.prepare_cached("SELECT DISTINCT axes FROM scalar_records WHERE segment = ?1")?;
        let mut upd =
            db.prepare_cached("UPDATE segment_record_stats SET axes_keys = ?2 WHERE segment = ?1")?;
        for seg in segs_needing_axes {
            let mut key_set = BTreeSet::new();
            let mut rows = q_axes.query(params![&seg])?;
            while let Some(row) = rows.next()? {
                let raw: String = row.get(0)?;
                if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&raw) {
                    for k in map.keys() {
                        key_set.insert(k.clone());
                    }
                }
            }
            let json = serde_json::to_string(&key_set.into_iter().collect::<Vec<_>>())
                .unwrap_or_else(|_| "[]".to_owned());
            upd.execute(params![&seg, &json])?;
        }
    }
    Ok(())
}

fn build_multi_insert_sql(prefix: &str, cols: usize, rows: usize) -> String {
    let mut sql = String::with_capacity(prefix.len() + rows * (cols * 3 + 3));
    sql.push_str(prefix);
    let mut param_idx = 1usize;
    for r in 0..rows {
        if r > 0 {
            sql.push(',');
        }
        sql.push('(');
        for c in 0..cols {
            if c > 0 {
                sql.push(',');
            }
            use std::fmt::Write as _;
            let _ = write!(&mut sql, "?{param_idx}");
            param_idx += 1;
        }
        sql.push(')');
    }
    sql
}

fn scalar_batch_sql() -> &'static str {
    static SQL: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SQL.get_or_init(|| {
        build_multi_insert_sql("INSERT INTO scalars VALUES ", 7, SCALAR_MULTI_INSERT_BATCH)
    })
}

fn scalar_record_batch_sql() -> &'static str {
    static SQL: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SQL.get_or_init(|| {
        build_multi_insert_sql(
            "INSERT INTO scalar_records VALUES ",
            5,
            SCALAR_RECORD_MULTI_INSERT_BATCH,
        )
    })
}

fn insert_scalar_segment(
    db: &Connection,
    key: &str,
    identity: &SegmentIdentity,
    decoded: &DecodedScalarSegment,
) -> Result<(), IndexError> {
    if decoded.records.is_empty() {
        return Ok(());
    }
    // 1. Batch-insert `scalar_records` in ascending `(segment, line)` order.
    {
        let mut ins_sr_batch = db.prepare_cached(scalar_record_batch_sql())?;
        let mut ins_sr_one =
            db.prepare_cached("INSERT INTO scalar_records VALUES (?1, ?2, ?3, ?4, ?5)")?;
        let total = decoded.records.len();
        let full_chunks = total / SCALAR_RECORD_MULTI_INSERT_BATCH;
        for chunk_idx in 0..full_chunks {
            let base = chunk_idx * SCALAR_RECORD_MULTI_INSERT_BATCH;
            let mut idx = 1usize;
            for offset in 0..SCALAR_RECORD_MULTI_INSERT_BATCH {
                let line = (base + offset) as i64;
                let rec = &decoded.records[base + offset];
                ins_sr_batch.raw_bind_parameter(idx, key)?;
                ins_sr_batch.raw_bind_parameter(idx + 1, line)?;
                ins_sr_batch.raw_bind_parameter(idx + 2, rec.step)?;
                ins_sr_batch.raw_bind_parameter(idx + 3, rec.t)?;
                ins_sr_batch.raw_bind_parameter(idx + 4, rec.axes_json.as_str())?;
                idx += 5;
            }
            ins_sr_batch.raw_execute()?;
        }
        for (line_idx, rec) in decoded
            .records
            .iter()
            .enumerate()
            .skip(full_chunks * SCALAR_RECORD_MULTI_INSERT_BATCH)
        {
            ins_sr_one.execute(params![
                key,
                line_idx as i64,
                rec.step,
                rec.t,
                rec.axes_json.as_str()
            ])?;
        }
    }

    // 2. Batch-insert `scalars` grouped by sorted `(metric, line)` so inserts into
    //    `PRIMARY KEY(segment, metric, line) WITHOUT ROWID` append monotonically.
    if !decoded.series.is_empty() {
        let mut ins_s_batch = db.prepare_cached(scalar_batch_sql())?;
        let mut ins_s_one =
            db.prepare_cached("INSERT INTO scalars VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)")?;
        let mut batch_count = 0usize;
        for ser in &decoded.series {
            let metric = ser.metric.as_str();
            for &(line_u32, val_opt) in &ser.points {
                let rec = &decoded.records[line_u32 as usize];
                let base_idx = batch_count * 7 + 1;
                ins_s_batch.raw_bind_parameter(base_idx, key)?;
                ins_s_batch.raw_bind_parameter(base_idx + 1, i64::from(line_u32))?;
                ins_s_batch.raw_bind_parameter(base_idx + 2, metric)?;
                ins_s_batch.raw_bind_parameter(base_idx + 3, rec.step)?;
                ins_s_batch.raw_bind_parameter(base_idx + 4, rec.t)?;
                ins_s_batch.raw_bind_parameter(base_idx + 5, val_opt)?;
                ins_s_batch.raw_bind_parameter(base_idx + 6, rec.axes_json.as_str())?;
                batch_count += 1;
                if batch_count == SCALAR_MULTI_INSERT_BATCH {
                    ins_s_batch.raw_execute()?;
                    batch_count = 0;
                }
            }
        }
        if batch_count > 0 {
            // Re-walk the tail `batch_count` entries directly without allocating a buffer.
            let mut rem = batch_count;
            let mut tail: Vec<(&str, u32, Option<f64>)> = Vec::with_capacity(batch_count);
            'outer: for ser in decoded.series.iter().rev() {
                for &(line_u32, val_opt) in ser.points.iter().rev() {
                    tail.push((ser.metric.as_str(), line_u32, val_opt));
                    rem -= 1;
                    if rem == 0 {
                        break 'outer;
                    }
                }
            }
            for (metric, line_u32, val_opt) in tail.into_iter().rev() {
                let rec = &decoded.records[line_u32 as usize];
                ins_s_one.execute(params![
                    key,
                    i64::from(line_u32),
                    metric,
                    rec.step,
                    rec.t,
                    val_opt,
                    rec.axes_json.as_str()
                ])?;
            }
        }

        // 3. Populate `run_metrics` and `latest_scalars` from pre-computed worker summaries.
        let mut ins_rm = db.prepare_cached(
            "INSERT OR IGNORE INTO run_metrics (org, project, run, metric) VALUES (?1, ?2, ?3, ?4)",
        )?;
        let mut ins_ls = db.prepare_cached(
            "INSERT INTO latest_scalars
             (org, project, run, metric, rank, step, attempt, seq, line, writer, value)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
             ON CONFLICT(org, project, run, metric, rank) DO UPDATE SET
                 step = excluded.step,
                 attempt = excluded.attempt,
                 seq = excluded.seq,
                 line = excluded.line,
                 writer = excluded.writer,
                 value = excluded.value
             WHERE (excluded.step, excluded.attempt, excluded.seq, excluded.line, excluded.writer)
                 >= (latest_scalars.step, latest_scalars.attempt, latest_scalars.seq,
                     latest_scalars.line, latest_scalars.writer)",
        )?;
        let rank_i64 = i64::from(identity.name.rank);
        let attempt_i64 = i64::from(identity.name.attempt);
        let seq_i64 = i64::from(identity.name.seq);
        for ser in &decoded.series {
            ins_rm.execute(params![
                &identity.org,
                &identity.project,
                &identity.run,
                ser.metric.as_str()
            ])?;
            if let Some((step, line, val)) = ser.latest_finite {
                ins_ls.execute(params![
                    &identity.org,
                    &identity.project,
                    &identity.run,
                    ser.metric.as_str(),
                    rank_i64,
                    step,
                    attempt_i64,
                    seq_i64,
                    line,
                    &identity.name.writer,
                    val,
                ])?;
            }
        }
    }

    // 4. Persist pre-computed `segment_record_stats` including `axes_keys`.
    let axes_keys_json =
        serde_json::to_string(&decoded.axes_keys).unwrap_or_else(|_| "[]".to_owned());
    let mut ins_st = db.prepare_cached(
        "INSERT OR REPLACE INTO segment_record_stats
         (segment, first_t, last_t, first_step, last_step, axes_keys)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
    )?;
    ins_st.execute(params![
        key,
        decoded.min_t,
        decoded.max_t,
        decoded.min_step,
        decoded.max_step,
        &axes_keys_json,
    ])?;
    Ok(())
}

fn insert_segment_records(
    db: &Connection,
    key: &str,
    identity: &SegmentIdentity,
    records: &[ValidatedRecord],
) -> Result<(), IndexError> {
    if records.is_empty() {
        return Ok(());
    }
    let mut min_t: Option<f64> = None;
    let mut max_t: Option<f64> = None;
    let mut min_step: Option<i64> = None;
    let mut max_step: Option<i64> = None;
    let mut has_record_stats = false;

    let mut track_stat = |t: f64, step: Option<i64>| {
        has_record_stats = true;
        min_t = Some(min_t.map_or(t, |cur| cur.min(t)));
        max_t = Some(max_t.map_or(t, |cur| cur.max(t)));
        if let Some(s) = step {
            min_step = Some(min_step.map_or(s, |cur| cur.min(s)));
            max_step = Some(max_step.map_or(s, |cur| cur.max(s)));
        }
    };

    match identity.stream.as_str() {
        STREAM_META => {
            let mut ins = db.prepare_cached("INSERT INTO metadata VALUES (?1, ?2, ?3, ?4, ?5)")?;
            for (line_idx, rec) in records.iter().enumerate() {
                if let ValidatedRecord::Meta {
                    t,
                    op,
                    payload_json,
                } = rec
                {
                    ins.execute(params![key, line_idx as i64, t, op, payload_json])?;
                }
            }
        }
        STREAM_HIST => {
            let mut ins = db.prepare_cached(
                "INSERT INTO histogram_records VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?;
            for (line_idx, rec) in records.iter().enumerate() {
                if let ValidatedRecord::Histogram {
                    key: metric_key,
                    step,
                    t,
                    axes_json,
                    payload_json,
                } = rec
                {
                    track_stat(*t, Some(*step));
                    ins.execute(params![
                        key,
                        line_idx as i64,
                        metric_key,
                        step,
                        t,
                        axes_json,
                        payload_json
                    ])?;
                }
            }
        }
        STREAM_EPISODES => {
            let mut ins =
                db.prepare_cached("INSERT INTO episode_records VALUES (?1, ?2, ?3, ?4, ?5, ?6)")?;
            for (line_idx, rec) in records.iter().enumerate() {
                if let ValidatedRecord::Episode {
                    step,
                    t,
                    axes_json,
                    payload_json,
                } = rec
                {
                    track_stat(*t, *step);
                    ins.execute(params![
                        key,
                        line_idx as i64,
                        step,
                        t,
                        axes_json,
                        payload_json
                    ])?;
                }
            }
        }
        stream if is_phase3_stream(stream) => {
            let mut ins =
                db.prepare_cached("INSERT INTO content_records VALUES (?1, ?2, ?3, ?4, ?5)")?;
            for (line_idx, rec) in records.iter().enumerate() {
                let line = line_idx as i64;
                if let ValidatedRecord::Content {
                    step,
                    t,
                    record,
                    payload_json,
                } = rec
                {
                    track_stat(*t, *step);
                    ins.execute(params![key, line, step, t, payload_json])?;
                    insert_content_summary(db, key, line, stream, record)?;
                }
            }
        }
        _ => {}
    }

    if has_record_stats {
        let mut ins_st = db.prepare_cached(
            "INSERT OR REPLACE INTO segment_record_stats (segment, first_t, last_t, first_step, last_step)
             VALUES (?1, ?2, ?3, ?4, ?5)",
        )?;
        ins_st.execute(params![key, min_t, max_t, min_step, max_step])?;
    }
    Ok(())
}

fn collect_references(stream: &str, record: &Map<String, Value>) -> Vec<Value> {
    match stream {
        STREAM_ROLLOUTS => record
            .get("video")
            .filter(|v| v.is_object())
            .cloned()
            .into_iter()
            .collect(),
        STREAM_MEDIA => record
            .get("blob")
            .filter(|v| v.is_object())
            .cloned()
            .into_iter()
            .collect(),
        STREAM_TABLES => {
            let mut refs = Vec::new();
            if let Some(Value::Array(rows)) = record.get("rows") {
                for row in rows {
                    if let Some(cells) = row.as_array() {
                        for cell in cells {
                            if cell.is_object() {
                                refs.push(cell.clone());
                            }
                        }
                    }
                }
            }
            refs
        }
        _ => Vec::new(),
    }
}

fn insert_content_summary(
    db: &Connection,
    segment: &str,
    line: i64,
    stream: &str,
    record: &Map<String, Value>,
) -> Result<(), IndexError> {
    let mut summary = match stream {
        STREAM_COMPLETIONS => {
            let mut s = completion_summary(record, "", 0, 0, false);
            let mut stats = Vec::new();
            if let Some(Value::Array(responses)) = record.get("responses") {
                for resp in responses {
                    if let Some(obj) = resp.as_object() {
                        let mut st = Map::new();
                        for k in ["reward", "rewards", "tokens", "truncated"] {
                            st.insert(k.into(), obj.get(k).cloned().unwrap_or(Value::Null));
                        }
                        stats.push(Value::Object(st));
                    }
                }
            }
            s.insert("_stats".into(), Value::Array(stats));
            s
        }
        STREAM_ROLLOUTS => {
            let mut s = Map::new();
            for (k, v) in record {
                if k != "tracks" && k != "actions" {
                    s.insert(k.clone(), v.clone());
                }
            }
            let mut track_names: Vec<String> = record
                .get("tracks")
                .and_then(Value::as_object)
                .map(|m| m.keys().cloned().collect())
                .unwrap_or_default();
            track_names.sort();
            s.insert(
                "track_names".into(),
                Value::Array(track_names.into_iter().map(Value::String).collect()),
            );
            s
        }
        STREAM_TABLES => {
            let mut s = Map::new();
            s.insert(
                "key".into(),
                record.get("key").cloned().unwrap_or(Value::Null),
            );
            s
        }
        _ => record.clone(),
    };
    summary.insert(
        "_refs".into(),
        Value::Array(collect_references(stream, record)),
    );
    let json = serde_json::to_string(&Value::Object(summary))
        .map_err(|e| IndexError::Db(e.to_string()))?;
    let mut stmt = db.prepare_cached("INSERT INTO content_summaries VALUES (?1, ?2, ?3)")?;
    stmt.execute(params![segment, line, json])?;
    Ok(())
}

fn run_exists(db: &Connection, org: &str, project: &str, run_id: &str) -> Result<bool, IndexError> {
    let found: Option<i64> = db
        .query_row(
            "SELECT 1 FROM segments WHERE org = ?1 AND project = ?2 AND run = ?3 LIMIT 1",
            params![org, project, run_id],
            |r| r.get(0),
        )
        .optional()?;
    Ok(found.is_some())
}

#[derive(Clone, Debug, PartialEq)]
struct MetaOrder {
    attempt: i64,
    t: f64,
    seq: i64,
    line: i64,
    rank: i64,
    writer: String,
}

impl MetaOrder {
    fn new(attempt: i64, t: f64, seq: i64, line: i64, rank: i64, writer: String) -> Self {
        Self {
            attempt,
            t,
            seq,
            line,
            rank,
            writer,
        }
    }

    fn cmp_order(&self, other: &Self) -> Ordering {
        self.attempt
            .cmp(&other.attempt)
            .then_with(|| self.t.total_cmp(&other.t))
            .then_with(|| self.seq.cmp(&other.seq))
            .then_with(|| self.line.cmp(&other.line))
            .then_with(|| self.rank.cmp(&other.rank))
            .then_with(|| self.writer.cmp(&other.writer))
    }
}

struct RunIdentityState {
    name: Value,
    group: Value,
    tags: Value,
    workload_id: Option<String>,
    owner: Option<String>,
    visibility: String,
    experiment: Option<String>,
    orders: HashMap<&'static str, MetaOrder>,
}

impl RunIdentityState {
    fn new(run_id: &str) -> Self {
        Self {
            name: Value::String(run_id.to_owned()),
            group: Value::Null,
            tags: Value::Array(Vec::new()),
            workload_id: None,
            owner: None,
            visibility: "team".to_owned(),
            experiment: None,
            orders: HashMap::new(),
        }
    }

    fn apply_start(&mut self, record: &Map<String, Value>, order: &MetaOrder) {
        // Immutable earliest non-null identity fields: owner, visibility
        if let Some(Value::String(s)) = record.get("owner") {
            let replace = self
                .orders
                .get("owner")
                .is_none_or(|prev| order.cmp_order(prev) == Ordering::Less);
            if replace {
                self.owner = Some(s.clone());
                self.orders.insert("owner", order.clone());
            }
        }
        if let Some(Value::String(s)) = record.get("visibility") {
            let replace = self
                .orders
                .get("visibility")
                .is_none_or(|prev| order.cmp_order(prev) == Ordering::Less);
            if replace {
                self.visibility = s.clone();
                self.orders.insert("visibility", order.clone());
            }
        }
        // Preserve-if-none latest fields: workload_id, experiment
        if let Some(Value::String(s)) = record.get("workload_id") {
            let replace = self
                .orders
                .get("workload_id")
                .is_none_or(|prev| order.cmp_order(prev) == Ordering::Greater);
            if replace {
                self.workload_id = Some(s.clone());
                self.orders.insert("workload_id", order.clone());
            }
        }
        if let Some(Value::String(s)) = record.get("experiment") {
            let replace = self
                .orders
                .get("experiment")
                .is_none_or(|prev| order.cmp_order(prev) == Ordering::Greater);
            if replace {
                self.experiment = Some(s.clone());
                self.orders.insert("experiment", order.clone());
            }
        }
        // Mutable latest fields: name, group, tags
        for key in ["name", "group", "tags"] {
            if let Some(val) = record.get(key) {
                let replace = self
                    .orders
                    .get(key)
                    .is_none_or(|prev| order.cmp_order(prev) == Ordering::Greater);
                if replace {
                    match key {
                        "name" => self.name = val.clone(),
                        "group" => self.group = val.clone(),
                        "tags" => self.tags = val.clone(),
                        _ => {}
                    }
                    self.orders.insert(key, order.clone());
                }
            }
        }
    }
}

struct MetaRow {
    t: f64,
    line: i64,
    op: String,
    payload: String,
    attempt: i64,
    rank: i64,
    writer: String,
    seq: i64,
}

struct RecordStatRow {
    attempt: i64,
    first_t: Option<f64>,
    last_t: Option<f64>,
    first_step: Option<i64>,
    last_step: Option<i64>,
}

struct BuiltRunSummary {
    summary_map: Map<String, Value>,
    status: String,
    updated_at: Option<f64>,
    attempt_list: Vec<Value>,
    config: Map<String, Value>,
    writer_stats: HashMap<(i64, i64, String), Map<String, Value>>,
}

struct AttemptEntry {
    attempt: i64,
    first_step: Option<i64>,
    last_step: Option<i64>,
    status: Option<String>,
    times: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn build_run_summary(
    org: &str,
    project: &str,
    run: &str,
    attempt_numbers: &[i64],
    meta: &[MetaRow],
    scalar_stats: &[RecordStatRow],
    keys_count: i64,
    latest_rows: &[(String, f64)],
    now: f64,
) -> BuiltRunSummary {
    let mut attempts: BTreeMap<i64, AttemptEntry> = BTreeMap::new();
    for &a in attempt_numbers {
        attempts.entry(a).or_insert_with(|| AttemptEntry {
            attempt: a,
            first_step: None,
            last_step: None,
            status: None,
            times: Vec::new(),
        });
    }
    for row in scalar_stats {
        let entry = attempts.entry(row.attempt).or_insert_with(|| AttemptEntry {
            attempt: row.attempt,
            first_step: None,
            last_step: None,
            status: None,
            times: Vec::new(),
        });
        if let Some(ft) = row.first_t {
            entry.times.push(ft);
        }
        if let Some(lt) = row.last_t {
            entry.times.push(lt);
        }
        entry.first_step = row.first_step;
        entry.last_step = row.last_step;
    }

    let mut config: Map<String, Value> = Map::new();
    let mut summary: Map<String, Value> = Map::new();
    let mut config_order: Option<MetaOrder> = None;
    let mut identity = RunIdentityState::new(run);
    let mut writer_stats: HashMap<(i64, i64, String), Map<String, Value>> = HashMap::new();

    for row in meta {
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(&row.payload) else {
            continue;
        };
        if let Some(entry) = attempts.get_mut(&row.attempt) {
            entry.times.push(row.t);
        }
        let order = MetaOrder::new(
            row.attempt,
            row.t,
            row.seq,
            row.line,
            row.rank,
            row.writer.clone(),
        );
        match row.op.as_str() {
            "start" => identity.apply_start(&record, &order),
            "config" => {
                let replace = config_order
                    .as_ref()
                    .is_none_or(|prev| order.cmp_order(prev) == Ordering::Greater);
                if replace {
                    if let Some(Value::Object(cfg)) = record.get("config") {
                        config = cfg.clone();
                        config_order = Some(order);
                    }
                }
            }
            "summary" => {
                if let Some(Value::Object(sum)) = record.get("summary") {
                    for (k, v) in sum {
                        summary.insert(k.clone(), v.clone());
                    }
                }
            }
            "finish" => {
                if let Some(st) = record.get("status").and_then(Value::as_str) {
                    if let Some(entry) = attempts.get_mut(&row.attempt) {
                        entry.status = Some(st.to_owned());
                    }
                }
                if let Some(Value::Object(sum)) = record.get("summary") {
                    for (k, v) in sum {
                        summary.insert(k.clone(), v.clone());
                    }
                }
            }
            "stats" => {
                writer_stats.insert((row.attempt, row.rank, row.writer.clone()), record);
            }
            _ => {}
        }
    }

    let mut all_times: Vec<f64> = Vec::new();
    let mut last_steps: Vec<i64> = Vec::new();
    let mut attempt_list = Vec::with_capacity(attempts.len());
    for entry in attempts.values() {
        let started_at = entry.times.iter().copied().min_by(f64::total_cmp);
        all_times.extend_from_slice(&entry.times);
        if let Some(ls) = entry.last_step {
            last_steps.push(ls);
        }
        let mut aobj = Map::new();
        aobj.insert("attempt".into(), Value::Number(Number::from(entry.attempt)));
        aobj.insert("started_at".into(), opt_f64_value(started_at));
        aobj.insert(
            "first_step".into(),
            entry
                .first_step
                .map(|s| Value::Number(Number::from(s)))
                .unwrap_or(Value::Null),
        );
        aobj.insert(
            "last_step".into(),
            entry
                .last_step
                .map(|s| Value::Number(Number::from(s)))
                .unwrap_or(Value::Null),
        );
        aobj.insert(
            "status".into(),
            entry
                .status
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null),
        );
        attempt_list.push(Value::Object(aobj));
    }

    let latest_entry = attempts.values().next_back();
    let status = match latest_entry {
        Some(entry) => {
            if let Some(ref term) = entry.status {
                term.clone()
            } else {
                let last_t = entry.times.iter().copied().max_by(f64::total_cmp);
                if let Some(lt) = last_t {
                    let delta = now - lt;
                    if (0.0..=300.0).contains(&delta) {
                        "running".to_owned()
                    } else {
                        "unknown".to_owned()
                    }
                } else {
                    "unknown".to_owned()
                }
            }
        }
        None => "unknown".to_owned(),
    };

    let started_at = all_times.iter().copied().min_by(f64::total_cmp);
    let updated_at = all_times.iter().copied().max_by(f64::total_cmp);
    let duration_s = match (started_at, updated_at) {
        (Some(s), Some(u)) => Some(round_3(u - s)),
        _ => None,
    };
    let last_step = last_steps.into_iter().max();

    let mut latest_metrics = Map::new();
    for (m, v) in latest_rows {
        latest_metrics.insert(m.clone(), f64_value(*v));
    }

    let mut result = Map::new();
    result.insert("run_id".into(), Value::String(run.to_owned()));
    result.insert("org_id".into(), Value::String(org.to_owned()));
    result.insert("project_id".into(), Value::String(project.to_owned()));
    result.insert("name".into(), identity.name);
    result.insert("group".into(), identity.group);
    result.insert("tags".into(), identity.tags);
    result.insert(
        "workload_id".into(),
        identity
            .workload_id
            .map(Value::String)
            .unwrap_or(Value::Null),
    );
    result.insert(
        "owner".into(),
        identity.owner.map(Value::String).unwrap_or(Value::Null),
    );
    result.insert("visibility".into(), Value::String(identity.visibility));
    result.insert(
        "experiment".into(),
        identity
            .experiment
            .map(Value::String)
            .unwrap_or(Value::Null),
    );
    result.insert("status".into(), Value::String(status.clone()));
    result.insert(
        "attempts".into(),
        Value::Number(Number::from(attempts.len())),
    );
    result.insert("started_at".into(), opt_f64_value(started_at));
    result.insert("updated_at".into(), opt_f64_value(updated_at));
    result.insert("duration_s".into(), opt_f64_value(duration_s));
    result.insert(
        "last_step".into(),
        last_step
            .map(|s| Value::Number(Number::from(s)))
            .unwrap_or(Value::Null),
    );
    result.insert("keys_count".into(), Value::Number(Number::from(keys_count)));
    result.insert("summary".into(), Value::Object(summary));
    result.insert("latest_metrics".into(), Value::Object(latest_metrics));

    BuiltRunSummary {
        summary_map: result,
        status,
        updated_at,
        attempt_list,
        config,
        writer_stats,
    }
}

#[allow(clippy::too_many_arguments)]
fn query_one_series(
    db: &Connection,
    org: &str,
    project: &str,
    run_id: &str,
    key: &str,
    x: &str,
    points: usize,
    rank_opt: Option<i64>,
    include_replayed: bool,
) -> Result<Value, IndexError> {
    let rank: i64 = match rank_opt {
        Some(r) => r,
        None => {
            // Fast PK lookup on latest_scalars; fall back to scalars only for all-nonfinite metrics.
            let fast_r: Option<i64> = db
                .query_row(
                    "SELECT MIN(rank) FROM latest_scalars
                     WHERE org = ?1 AND project = ?2 AND run = ?3 AND metric = ?4",
                    params![org, project, run_id, key],
                    |r| r.get(0),
                )
                .optional()?
                .flatten();
            match fast_r {
                Some(r) => r,
                None => db
                    .query_row(
                        "SELECT MIN(rank) FROM scalars JOIN segments USING(segment)
                         WHERE org = ?1 AND project = ?2 AND run = ?3 AND metric = ?4",
                        params![org, project, run_id, key],
                        |r| r.get(0),
                    )
                    .optional()?
                    .flatten()
                    .unwrap_or(0),
            }
        }
    };

    // Fetch matching scalar segments in exact overwrite order `(attempt, seq, writer)`.
    let mut segs: Vec<(String, i64)> = Vec::new();
    let mut distinct_attempts: BTreeSet<i64> = BTreeSet::new();
    {
        let mut stmt = db.prepare_cached(
            "SELECT segment, attempt FROM segments
             WHERE org = ?1 AND project = ?2 AND run = ?3 AND stream = 'scalars' AND rank = ?4 AND error IS NULL
             ORDER BY attempt, seq, writer",
        )?;
        let mut rows = stmt.query(params![org, project, run_id, rank])?;
        while let Some(row) = rows.next()? {
            let seg: String = row.get(0)?;
            let attempt: i64 = row.get(1)?;
            distinct_attempts.insert(attempt);
            segs.push((seg, attempt));
        }
    }

    let need_axes = x != "step" && x != "time";
    let (values, boundaries, replayed) = if distinct_attempts.len() == 1 && !need_axes {
        // Fast path for single-attempt runs on `step` or `time`: stream straight from
        // `scalar_metric(metric, segment, step)` without SQL TEMP B-TREE or BTreeMap clones.
        let single_attempt = *distinct_attempts.iter().next().unwrap();
        let mut flat: Vec<(i64, f64, Option<f64>)> = Vec::new();
        let mut strictly_monotonic = true;
        let mut prev_step: Option<i64> = None;
        let mut stmt = db.prepare_cached(
            "SELECT step, t, value FROM scalars WHERE metric = ?1 AND segment = ?2",
        )?;
        for (seg, _) in &segs {
            let mut rows = stmt.query(params![key, seg])?;
            while let Some(row) = rows.next()? {
                let step: i64 = row.get(0)?;
                let t: f64 = row.get(1)?;
                let val: Option<f64> = row.get(2)?;
                if let Some(ps) = prev_step {
                    if step <= ps {
                        strictly_monotonic = false;
                        break;
                    }
                }
                prev_step = Some(step);
                flat.push((step, t, val));
            }
            if !strictly_monotonic {
                break;
            }
        }
        if strictly_monotonic {
            let vals: Vec<(AxisValue, Option<f64>)> = flat
                .into_iter()
                .map(|(step, t, val)| {
                    let ax = if x == "step" {
                        AxisValue::Int(step)
                    } else {
                        AxisValue::Float(t)
                    };
                    (ax, val)
                })
                .collect();
            let mut bounds = Vec::new();
            if let Some(&(first_ax, _)) = vals.first() {
                let mut b = Map::new();
                b.insert(
                    "attempt".into(),
                    Value::Number(Number::from(single_attempt)),
                );
                b.insert("first_x".into(), first_ax.to_json());
                bounds.push(Value::Object(b));
            }
            (vals, bounds, Vec::new())
        } else {
            query_one_series_general(db, &segs, key, x, include_replayed)?
        }
    } else {
        query_one_series_general(db, &segs, key, x, include_replayed)?
    };

    let n = values.len();
    let downsampled = n > points;
    let buckets: Vec<Value> = if !downsampled {
        values
            .iter()
            .map(|&(ax, val)| {
                let v = opt_f64_value(val);
                Value::Array(vec![ax.to_json(), v.clone(), v.clone(), v])
            })
            .collect()
    } else {
        let mut out = Vec::with_capacity(points);
        for i in 0..points {
            let bucket = &values[i * n / points..(i + 1) * n / points];
            let finite: Vec<f64> = bucket.iter().filter_map(|&(_, v)| v).collect();
            let avg = aggregates::mean(&finite);
            let mn = finite.iter().copied().min_by(f64::total_cmp);
            let mx = finite.iter().copied().max_by(f64::total_cmp);
            out.push(Value::Array(vec![
                bucket[0].0.to_json(),
                opt_f64_value(avg),
                opt_f64_value(mn),
                opt_f64_value(mx),
            ]));
        }
        out
    };
    let nonfinite = values.iter().filter(|&&(_, v)| v.is_none()).count();

    let mut out = Map::new();
    out.insert("key".into(), Value::String(key.to_owned()));
    out.insert("rank".into(), Value::Number(Number::from(rank)));
    out.insert("points".into(), Value::Array(buckets));
    out.insert("downsampled".into(), Value::Bool(downsampled));
    out.insert("total".into(), Value::Number(Number::from(n)));
    out.insert("nonfinite".into(), Value::Number(Number::from(nonfinite)));
    out.insert("attempts".into(), Value::Array(boundaries));
    out.insert("replayed".into(), Value::Array(replayed));
    Ok(Value::Object(out))
}

#[allow(clippy::type_complexity)]
fn query_one_series_general(
    db: &Connection,
    segs: &[(String, i64)],
    key: &str,
    x: &str,
    include_replayed: bool,
) -> Result<(Vec<(AxisValue, Option<f64>)>, Vec<Value>, Vec<Value>), IndexError> {
    #[derive(Clone)]
    struct ScalarPoint {
        step: i64,
        t: f64,
        value: Option<f64>,
        axes: Option<String>,
        attempt: i64,
        order_key: (usize, i64),
    }

    let need_axes = x != "step" && x != "time";
    let mut per_attempt: BTreeMap<i64, BTreeMap<i64, ScalarPoint>> = BTreeMap::new();
    if need_axes {
        let mut stmt = db.prepare_cached(
            "SELECT step, t, value, axes, line FROM scalars WHERE metric = ?1 AND segment = ?2",
        )?;
        for (seg_idx, (seg, attempt)) in segs.iter().enumerate() {
            let by_step = per_attempt.entry(*attempt).or_default();
            let mut rows = stmt.query(params![key, seg])?;
            while let Some(row) = rows.next()? {
                let step: i64 = row.get(0)?;
                let t: f64 = row.get(1)?;
                let value: Option<f64> = row.get(2)?;
                let axes: Option<String> = Some(row.get(3)?);
                let line: i64 = row.get(4)?;
                let order_key = (seg_idx, line);
                let replace = by_step
                    .get(&step)
                    .is_none_or(|prev| order_key >= prev.order_key);
                if replace {
                    by_step.insert(
                        step,
                        ScalarPoint {
                            step,
                            t,
                            value,
                            axes,
                            attempt: *attempt,
                            order_key,
                        },
                    );
                }
            }
        }
    } else {
        let mut stmt = db.prepare_cached(
            "SELECT step, t, value, line FROM scalars WHERE metric = ?1 AND segment = ?2",
        )?;
        for (seg_idx, (seg, attempt)) in segs.iter().enumerate() {
            let by_step = per_attempt.entry(*attempt).or_default();
            let mut rows = stmt.query(params![key, seg])?;
            while let Some(row) = rows.next()? {
                let step: i64 = row.get(0)?;
                let t: f64 = row.get(1)?;
                let value: Option<f64> = row.get(2)?;
                let line: i64 = row.get(3)?;
                let order_key = (seg_idx, line);
                let replace = by_step
                    .get(&step)
                    .is_none_or(|prev| order_key >= prev.order_key);
                if replace {
                    by_step.insert(
                        step,
                        ScalarPoint {
                            step,
                            t,
                            value,
                            axes: None,
                            attempt: *attempt,
                            order_key,
                        },
                    );
                }
            }
        }
    }

    let mut display: BTreeMap<i64, ScalarPoint> = BTreeMap::new();
    for by_step in per_attempt.values() {
        for (&step, pt) in by_step {
            display.insert(step, pt.clone());
        }
    }

    let x_value = |pt: &ScalarPoint| -> Option<AxisValue> {
        if x == "step" {
            Some(AxisValue::Int(pt.step))
        } else if x == "time" {
            Some(AxisValue::Float(pt.t))
        } else {
            let axes_str = pt.axes.as_deref()?;
            let map: Map<String, Value> = serde_json::from_str(axes_str).ok()?;
            map.get(x).and_then(Value::as_f64).map(AxisValue::Float)
        }
    };

    let mut values: Vec<(AxisValue, Option<f64>)> = Vec::with_capacity(display.len());
    for pt in display.values() {
        if let Some(ax) = x_value(pt) {
            values.push((ax, pt.value));
        }
    }

    let mut boundaries = Vec::new();
    let mut replayed = Vec::new();
    for (&attempt, by_step) in &per_attempt {
        let mut first_x: Option<AxisValue> = None;
        let mut old_points: Vec<Value> = Vec::new();
        for pt in by_step.values() {
            let Some(ax) = x_value(pt) else {
                continue;
            };
            if first_x.is_none() {
                first_x = Some(ax);
            }
            if include_replayed {
                if let Some(winning) = display.get(&pt.step) {
                    if winning.attempt > attempt {
                        old_points.push(Value::Array(vec![ax.to_json(), opt_f64_value(pt.value)]));
                    }
                }
            }
        }
        if let Some(fx) = first_x {
            let mut b = Map::new();
            b.insert("attempt".into(), Value::Number(Number::from(attempt)));
            b.insert("first_x".into(), fx.to_json());
            boundaries.push(Value::Object(b));
        }
        if include_replayed && !old_points.is_empty() {
            let mut r = Map::new();
            r.insert("attempt".into(), Value::Number(Number::from(attempt)));
            r.insert("points".into(), Value::Array(old_points));
            replayed.push(Value::Object(r));
        }
    }
    Ok((values, boundaries, replayed))
}

fn later_frontiers(
    db: &Connection,
    org: &str,
    project: &str,
    run_id: &str,
) -> Result<HashMap<i64, Option<i64>>, IndexError> {
    let mut stmt = db.prepare_cached(
        "SELECT s.attempt, MIN(r.step) frontier FROM (
             SELECT segment, step FROM episode_records
             UNION ALL SELECT segment, step FROM content_records
         ) r JOIN segments s USING(segment)
         WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3 GROUP BY s.attempt
         ORDER BY s.attempt DESC",
    )?;
    let mut rows = stmt.query(params![org, project, run_id])?;
    let mut later = HashMap::new();
    let mut frontier: Option<i64> = None;
    while let Some(row) = rows.next()? {
        let attempt: i64 = row.get(0)?;
        let cur: Option<i64> = row.get(1)?;
        later.insert(attempt, frontier);
        if let Some(c) = cur {
            frontier = Some(match frontier {
                Some(f) => f.min(c),
                None => c,
            });
        }
    }
    Ok(later)
}

fn load_episode_rows(
    db: &Connection,
    org: &str,
    project: &str,
    run_id: &str,
) -> Result<Vec<EpisodeRow>, IndexError> {
    let later = later_frontiers(db, org, project, run_id)?;
    let mut stmt = db.prepare_cached(
        "SELECT e.payload, e.step, e.line, s.attempt, s.rank, s.writer, s.seq
         FROM episode_records e JOIN segments s USING(segment)
         WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3
         ORDER BY s.attempt, s.seq, e.line, s.writer, s.rank",
    )?;
    let mut rows = stmt.query(params![org, project, run_id])?;
    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        let payload: String = row.get(0)?;
        let step: Option<i64> = row.get(1)?;
        let line: i64 = row.get(2)?;
        let attempt: i64 = row.get(3)?;
        let rank: i64 = row.get(4)?;
        let writer: String = row.get(5)?;
        let seq: i64 = row.get(6)?;
        let replayed = match (step, later.get(&attempt).copied().flatten()) {
            (Some(st), Some(fr)) => st >= fr,
            _ => false,
        };
        if let Some(ep) =
            EpisodeRow::from_json_row(&payload, attempt, rank, writer, seq, line, replayed)
        {
            out.push(ep);
        }
    }
    Ok(out)
}

fn validate_episode_filters(
    kind: Option<&str>,
    actor: Option<&str>,
    env: Option<&str>,
) -> Result<(), IndexError> {
    if let Some(k) = kind {
        if !matches!(k, "train" | "eval") {
            return Err(IndexError::Validation("invalid episode kind".into()));
        }
    }
    if let Some(a) = actor {
        if a.chars().count() > 64 {
            return Err(IndexError::Validation("invalid actor".into()));
        }
    }
    if let Some(e) = env {
        if e.chars().count() > 128 {
            return Err(IndexError::Validation("invalid env".into()));
        }
    }
    Ok(())
}

struct ParsedRichId {
    attempt: i64,
    rank: i64,
    writer: String,
    seq: i64,
    line: Option<i64>,
}

/// Validate canonical deterministic rich-record id `a<attempt>-r<rank>-<writer>-<seq>-<line>`.
pub fn validate_rich_id(value: &str) -> Result<(), IndexError> {
    let _ = parse_rich_id(value)?;
    Ok(())
}

fn parse_rich_id(value: &str) -> Result<ParsedRichId, IndexError> {
    let parts: Vec<&str> = value.split('-').collect();
    if parts.len() != 5 {
        return Err(IndexError::Validation("invalid tracking record id".into()));
    }
    let attempt_s = parts[0]
        .strip_prefix('a')
        .ok_or_else(|| IndexError::Validation("invalid tracking record id".into()))?;
    let rank_s = parts[1]
        .strip_prefix('r')
        .ok_or_else(|| IndexError::Validation("invalid tracking record id".into()))?;
    let writer = parts[2];
    let seq_s = parts[3];
    let line_s = parts[4];
    if attempt_s.is_empty()
        || rank_s.is_empty()
        || seq_s.is_empty()
        || line_s.is_empty()
        || !attempt_s.bytes().all(|b| b.is_ascii_digit())
        || !rank_s.bytes().all(|b| b.is_ascii_digit())
        || !seq_s.bytes().all(|b| b.is_ascii_digit())
        || !line_s.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(IndexError::Validation("invalid tracking record id".into()));
    }
    let attempt: u32 = attempt_s
        .parse()
        .map_err(|_| IndexError::Validation("invalid tracking record id".into()))?;
    let rank: u32 = rank_s
        .parse()
        .map_err(|_| IndexError::Validation("invalid tracking record id".into()))?;
    let seq: u32 = seq_s
        .parse()
        .map_err(|_| IndexError::Validation("invalid tracking record id".into()))?;
    let name = SegmentName::new(attempt, rank, writer.to_owned(), seq)?;
    let line_bi = crate::bigint::BigInt::parse_json_int(line_s)
        .ok_or_else(|| IndexError::Validation("invalid tracking record id".into()))?;
    let canonical = format!(
        "a{}-r{}-{}-{}-{}",
        name.attempt, name.rank, name.writer, name.seq, line_bi
    );
    if value != canonical {
        return Err(IndexError::Validation(
            "non-canonical tracking record id".into(),
        ));
    }
    Ok(ParsedRichId {
        attempt: i64::from(name.attempt),
        rank: i64::from(name.rank),
        writer: name.writer,
        seq: i64::from(name.seq),
        line: line_bi.to_i64(),
    })
}

fn decode_rich_row(row: &Row<'_>) -> Result<Map<String, Value>, rusqlite::Error> {
    let payload: String = row.get(0)?;
    let attempt: i64 = row.get(1)?;
    let rank: i64 = row.get(2)?;
    let writer: String = row.get(3)?;
    let seq: i64 = row.get(4)?;
    let line: i64 = row.get(5)?;
    let replayed: i64 = row.get(6)?;
    let mut map: Map<String, Value> = serde_json::from_str(&payload).unwrap_or_default();
    map.insert("attempt".into(), Value::Number(Number::from(attempt)));
    map.insert("rank".into(), Value::Number(Number::from(rank)));
    map.insert("writer".into(), Value::String(writer.clone()));
    map.insert("seq".into(), Value::Number(Number::from(seq)));
    map.insert("line".into(), Value::Number(Number::from(line)));
    map.insert(
        "id".into(),
        Value::String(format!("a{attempt}-r{rank}-{writer}-{seq}-{line}")),
    );
    map.insert("replayed".into(), Value::Bool(replayed != 0));
    Ok(map)
}

fn fetch_rich_detail(
    db: &Connection,
    org: &str,
    project: &str,
    run_id: &str,
    stream: &str,
    parsed: &ParsedRichId,
) -> Result<Option<Map<String, Value>>, IndexError> {
    let Some(line) = parsed.line else {
        // Syntactically valid line > i64::MAX simply names an absent row.
        return Ok(None);
    };
    let sql = format!(
        "{RICH_CTE} SELECT payload, attempt, rank, writer, seq, line, replayed \
         FROM records WHERE stream = ?4 AND attempt = ?5 AND rank = ?6 \
         AND writer = ?7 AND seq = ?8 AND line = ?9 LIMIT 1"
    );
    let mut stmt = db.prepare_cached(&sql)?;
    let row = stmt
        .query_row(
            params![
                org,
                project,
                run_id,
                stream,
                parsed.attempt,
                parsed.rank,
                &parsed.writer,
                parsed.seq,
                line
            ],
            decode_rich_row,
        )
        .optional()?;
    Ok(row)
}

fn strip_internal_public_keys(map: &mut Map<String, Value>) {
    map.remove("writer");
    map.remove("_stream");
    map.remove("seq");
    map.remove("line");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::encode_segment;
    use crate::store::LocalTrackingStore;
    use serde_json::json;

    #[tokio::test]
    async fn test_scan_pool_and_corrupt_isolation() {
        let dir =
            std::env::temp_dir().join(format!("eyvan-tracker-idx-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store_dir = dir.join("store");
        let db_path = dir.join("index.sqlite3");
        std::fs::create_dir_all(store_dir.join("org/project/run/meta")).unwrap();
        std::fs::create_dir_all(store_dir.join("org/project/run/scalars")).unwrap();

        let seg0 = SegmentName::new(1, 0, "bbbbbbbbbbbb".into(), 0)
            .unwrap()
            .filename();
        let seg1 = SegmentName::new(1, 0, "bbbbbbbbbbbb".into(), 1)
            .unwrap()
            .filename();
        std::fs::write(
            store_dir.join("org/project/run/meta").join(&seg0),
            encode_segment(&[
                json!({"op": "start", "t": 100.0, "name": "PPO", "owner": "alice", "visibility": "private"}),
                json!({"op": "config", "t": 101.0, "config": {"lr": 0.01}}),
            ])
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            store_dir.join("org/project/run/scalars").join(&seg0),
            b"not gzip",
        )
        .unwrap();
        std::fs::write(
            store_dir.join("org/project/run/scalars").join(&seg1),
            encode_segment(&[json!({"step": 1, "t": 102.0, "v": {"loss": 0.25}})]).unwrap(),
        )
        .unwrap();

        let store = TrackingStore::Local(LocalTrackingStore::new(&store_dir).unwrap());
        let index = Arc::new(TrackingIndex::open_with_pool_size(&db_path, 4).unwrap());
        let res = index.scan(&store).await.unwrap();
        assert_eq!(res.ingested_segments, 3);
        assert_eq!(res.errors, 1);

        let detail = index.run_detail("org", "project", "run").unwrap().unwrap();
        assert_eq!(detail["name"], "PPO");
        assert_eq!(detail["owner"], "alice");
        assert_eq!(detail["visibility"], "private");
        assert_eq!(detail["errors"].as_array().unwrap().len(), 1);
        assert_eq!(detail["keys"], json!(["loss"]));

        // Read pool reuses connections and closes cleanly.
        if let Some(ref pool) = index.read_pool {
            let (idle, checked) = pool.stats();
            assert_eq!(checked, 0);
            assert!((1..=4).contains(&idle));
        }
        index.close();
        if let Some(ref pool) = index.read_pool {
            let (idle, checked) = pool.stats();
            assert_eq!((idle, checked), (0, 0));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
