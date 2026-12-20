// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Rebuildable SQLite WAL tracking index with bounded read pooling and parallel segment ingest.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::{self, Write as _};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use eyvan_common::auth::sha256_hex;
use eyvan_common::path::expand_tilde;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, Row};
use serde_json::{json, Map, Number, Value};

use crate::aggregates::{
    self, completion_stats_buckets, completion_summary, f64_value, opt_f64_value, round_3,
    AxisValue, EpisodeRow, HistColumnInput,
};
use crate::format::{
    blob_key, decode_segment, is_allowed_media_type, segment_identity, validate_metric_key,
    validate_run_id, validate_sha256, FormatError, SegmentIdentity, SegmentName,
    STREAM_COMPLETIONS, STREAM_EPISODES, STREAM_HIST, STREAM_MEDIA, STREAM_ROLLOUTS,
    STREAM_SCALARS, STREAM_TABLES,
};
use crate::records::{
    decode_and_validate_scalar_segment, is_phase3_stream, validate_records, DecodedScalarSegment,
    ScalarMetricSeries, ValidatedRecord, DROP_KEYS, MAX_BLOB_BYTES,
};
use crate::store::{StoreError, TrackingStore};

const MAX_LATEST_METRICS: usize = 256;
const DEFAULT_READ_POOL_SIZE: usize = 8;
const SCAN_CONCURRENCY: usize = 16;
const SCAN_CHANNEL_BOUND: usize = 32;
const BATCH_TIERS: [usize; 4] = [500, 100, 20, 1];

#[derive(Clone, Copy)]
pub struct RunScope<'a>(pub &'a str, pub &'a str, pub &'a str);

#[derive(Clone, Copy)]
pub struct Page {
    pub limit: usize,
    pub offset: u64,
    pub include_replayed: bool,
}

impl Page {
    fn sql_args(self, max_limit: usize, msg: &str) -> Result<(i64, i64, i64), IndexError> {
        ensure((1..=max_limit).contains(&self.limit), msg)?;
        Ok((
            i64::from(self.include_replayed),
            self.limit as i64,
            self.offset.min(i64::MAX as u64) as i64,
        ))
    }
}

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS segments (
    segment TEXT PRIMARY KEY, org TEXT NOT NULL, project TEXT NOT NULL, run TEXT NOT NULL,
    stream TEXT NOT NULL, attempt INTEGER NOT NULL, rank INTEGER NOT NULL,
    writer TEXT NOT NULL, seq INTEGER NOT NULL, error TEXT
);
CREATE INDEX IF NOT EXISTS segments_scope ON segments(org, project, run);
CREATE TABLE IF NOT EXISTS metadata (
    segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    t REAL NOT NULL, op TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(segment, line)
);
CREATE TABLE IF NOT EXISTS scalar_records (
    segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    step INTEGER NOT NULL, t REAL NOT NULL, axes TEXT NOT NULL, PRIMARY KEY(segment, line)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS scalars (
    segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    metric TEXT NOT NULL, step INTEGER NOT NULL, t REAL NOT NULL, value REAL,
    axes TEXT NOT NULL, PRIMARY KEY(segment, metric, line)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS latest_scalars (
    org TEXT NOT NULL, project TEXT NOT NULL, run TEXT NOT NULL, metric TEXT NOT NULL,
    rank INTEGER NOT NULL, step INTEGER NOT NULL, attempt INTEGER NOT NULL, seq INTEGER NOT NULL,
    line INTEGER NOT NULL, writer TEXT NOT NULL, value REAL NOT NULL,
    PRIMARY KEY(org, project, run, metric, rank)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS run_metrics (
    org TEXT NOT NULL, project TEXT NOT NULL, run TEXT NOT NULL, metric TEXT NOT NULL,
    PRIMARY KEY(org, project, run, metric)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS segment_record_stats (
    segment TEXT PRIMARY KEY REFERENCES segments(segment) ON DELETE CASCADE,
    first_t REAL, last_t REAL, first_step INTEGER, last_step INTEGER, axes_keys TEXT
);
CREATE TABLE IF NOT EXISTS scan_state (id INTEGER PRIMARY KEY CHECK(id = 1), last_scan_at REAL);
CREATE TABLE IF NOT EXISTS histogram_records (
    segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    metric TEXT NOT NULL, step INTEGER NOT NULL, t REAL NOT NULL, axes TEXT NOT NULL,
    payload TEXT NOT NULL, PRIMARY KEY(segment, line)
);
CREATE INDEX IF NOT EXISTS histogram_metric ON histogram_records(metric, segment, step);
CREATE TABLE IF NOT EXISTS episode_records (
    segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    step INTEGER, t REAL NOT NULL, axes TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(segment, line)
);
CREATE TABLE IF NOT EXISTS content_records (
    segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    step INTEGER, t REAL NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(segment, line)
);
CREATE TABLE IF NOT EXISTS content_summaries (
    segment TEXT NOT NULL, line INTEGER NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(segment, line),
    FOREIGN KEY(segment, line) REFERENCES content_records(segment, line) ON DELETE CASCADE
);
CREATE TRIGGER IF NOT EXISTS invalidate_content_summary AFTER UPDATE ON content_records
BEGIN DELETE FROM content_summaries WHERE segment = OLD.segment AND line = OLD.line; END;
"#;

const SAMPLE_SEGMENTS_SQL: &str =
    "SELECT segment FROM segments WHERE org = ?1 AND project = ?2 AND run = ?3 \
     AND stream = 'scalars' AND error IS NULL";
const RUN_RECORD_STATS_SQL: &str =
    "SELECT s.attempt, MIN(st.first_t), MAX(st.last_t), MIN(st.first_step), MAX(st.last_step) \
     FROM segments s JOIN segment_record_stats st USING(segment) \
     WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3 GROUP BY s.attempt";
const PROJECT_RECORD_STATS_SQL: &str =
    "SELECT s.run, s.attempt, MIN(st.first_t), MAX(st.last_t), MIN(st.first_step), MAX(st.last_step) \
     FROM segments s JOIN segment_record_stats st USING(segment) \
     WHERE s.org = ?1 AND s.project = ?2 GROUP BY s.run, s.attempt";

const RICH_CTE: &str = "WITH scoped AS (
    SELECT * FROM segments WHERE org = ?1 AND project = ?2 AND run = ?3 AND error IS NULL
), frontiers AS (
    SELECT s.attempt, MIN(r.step) frontier FROM (
        SELECT segment, step FROM episode_records UNION ALL SELECT segment, step FROM content_records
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
) ";
const RICH_ORDER: &str = "t DESC, attempt DESC, seq DESC, line DESC, writer DESC, rank DESC";
const EP_SEL: &str = ", episode_selection AS (
    SELECT e.*, s.attempt, s.rank, s.writer, s.seq, COALESCE(e.step >= later.frontier, 0) replayed
    FROM episode_records e JOIN scoped s USING(segment) LEFT JOIN later USING(attempt)
)";
const EP_WHERE: &str = "WHERE (?4 OR NOT replayed) AND (?5 IS NULL OR json_extract(payload, '$.kind') = ?5) \
    AND (?6 IS NULL OR json_extract(payload, '$.actor') = ?6) AND (?7 IS NULL OR json_extract(payload, '$.env') = ?7)";
const RL_WHERE: &str = "WHERE stream = 'rollouts' AND (?4 OR NOT replayed) \
    AND (?5 IS NULL OR json_extract(summary, '$.kind') = ?5) AND (?6 IS NULL OR json_extract(summary, '$.actor') = ?6)";
const MD_WHERE: &str =
    "WHERE stream = 'media' AND NOT replayed AND (?4 IS NULL OR json_extract(summary, '$.key') = ?4)";

macro_rules! rich_sql {
    ($($name:ident => $body:expr;)*) => {
        $(fn $name() -> &'static str {
            static SQL: OnceLock<String> = OnceLock::new();
            SQL.get_or_init(|| format!("{RICH_CTE}{}", $body))
        })*
    };
}

rich_sql! {
    p3_counts_sql => "SELECT stream, COUNT(*) FROM records WHERE NOT replayed GROUP BY stream";
    p3_keys_sql => "SELECT DISTINCT json_extract(summary, '$.key') name FROM records WHERE NOT replayed AND stream = ?4 ORDER BY name";
    episodes_count_sql => format!("{EP_SEL} SELECT COUNT(*) FROM episode_selection {EP_WHERE}");
    episodes_page_sql => format!("{EP_SEL} SELECT payload, attempt, rank, replayed FROM episode_selection {EP_WHERE} ORDER BY {RICH_ORDER} LIMIT ?8 OFFSET ?9");
    rollouts_count_sql => format!("SELECT COUNT(*) FROM records {RL_WHERE}");
    rollouts_page_sql => format!("SELECT summary, attempt, rank, writer, seq, line, replayed FROM records {RL_WHERE} ORDER BY {RICH_ORDER} LIMIT ?7 OFFSET ?8");
    completions_count_sql => "SELECT COUNT(*) FROM records WHERE stream = 'completions' AND (?4 OR NOT replayed) AND (?5 IS NULL OR step = ?5)";
    completion_prompt_sql => "SELECT json_extract(payload, '$.prompt') FROM records WHERE stream = 'completions' AND attempt = ?4 AND rank = ?5 AND writer = ?6 AND seq = ?7 AND line = ?8 LIMIT 1";
    completions_steps_sql => "SELECT DISTINCT step FROM records WHERE stream = 'completions' AND (?4 OR NOT replayed) AND step IS NOT NULL ORDER BY step LIMIT 2000";
    completion_stats_sql => "SELECT summary, attempt, rank, writer, seq, line, replayed FROM records WHERE stream = 'completions' AND NOT replayed AND step IS NOT NULL";
    tables_keys_sql => "SELECT json_extract(summary, '$.key') name, COUNT(*), MAX(step) FROM records WHERE stream = 'tables' AND NOT replayed GROUP BY name ORDER BY name";
    tables_select_sql => "SELECT payload, attempt, rank, writer, seq, line, replayed FROM records WHERE stream = 'tables' AND NOT replayed AND json_extract(summary, '$.key') = ?4 AND (?5 IS NULL OR step = ?5) ORDER BY step IS NOT NULL DESC, step DESC, attempt DESC, seq DESC, line DESC, writer DESC, rank DESC LIMIT 1";
    tables_steps_sql => "SELECT DISTINCT step FROM records WHERE stream = 'tables' AND NOT replayed AND json_extract(summary, '$.key') = ?4 AND step IS NOT NULL ORDER BY step";
    media_count_sql => format!("SELECT COUNT(*) FROM records {MD_WHERE}");
    media_page_sql => format!("SELECT payload, attempt, rank, writer, seq, line, replayed FROM records {MD_WHERE} ORDER BY {RICH_ORDER} LIMIT ?5 OFFSET ?6");
    rich_detail_sql => "SELECT payload, attempt, rank, writer, seq, line, replayed FROM records WHERE stream = ?4 AND attempt = ?5 AND rank = ?6 AND writer = ?7 AND seq = ?8 AND line = ?9 LIMIT 1";
}

fn completions_page_sql(sort: &str) -> &'static str {
    static CACHE: [OnceLock<String>; 3] = [const { OnceLock::new() }; 3];
    let (slot, ord) = match sort {
        "zero_variance" => (1, format!("json_extract(summary, '$.zero_variance') DESC, {RICH_ORDER}")),
        "reward" => (2, format!("json_extract(summary, '$.mean_reward') IS NULL, json_extract(summary, '$.mean_reward') DESC, {RICH_ORDER}")),
        _ => (0, RICH_ORDER.to_owned()),
    };
    CACHE[slot].get_or_init(|| {
        format!(
            "{RICH_CTE}SELECT summary, attempt, rank, writer, seq, line, replayed FROM records \
             WHERE stream = 'completions' AND (?4 OR NOT replayed) AND (?5 IS NULL OR step = ?5) \
             ORDER BY {ord} LIMIT ?6 OFFSET ?7"
        )
    })
}

fn like_prefix(s: &str, pat: &str) -> bool {
    let mut sc = s.chars();
    for pc in pat.chars() {
        if !sc
            .next()
            .is_some_and(|c| pc == '_' || c.eq_ignore_ascii_case(&pc))
        {
            return false;
        }
    }
    true
}

fn metric_priority(m: &str) -> i8 {
    // Match workflow_routes score precedence and the Python index's _LATEST_PRI.
    if let Some((_, key)) = m
        .strip_prefix("eval/")
        .and_then(|s| s.split_once('/'))
        .filter(|(bench, _)| !bench.is_empty())
    {
        return match key {
            "score" => -7,
            "avg_at_k" => -6,
            "pass_rate" => -5,
            "pass_at_k" => -4,
            "acc_norm" => -3,
            "acc" => -2,
            "exact_match" => -1,
            _ => 0,
        };
    }
    if [
        "grad_norm/parameters/",
        "parameters/",
        "weights/",
        "activations/",
    ]
    .iter()
    .any(|p| like_prefix(m, p))
    {
        3
    } else if like_prefix(m, "grad_norm/") {
        2
    } else if ["train/", "eval/", "val/", "rl/", "reward", "loss"]
        .iter()
        .any(|p| like_prefix(m, p))
    {
        0
    } else {
        1
    }
}

fn sort_and_cap_latest(rows: &mut Vec<(String, f64)>) {
    rows.sort_by(|a, b| {
        metric_priority(&a.0)
            .cmp(&metric_priority(&b.0))
            .then_with(|| a.0.cmp(&b.0))
    });
    // Only an overflowing score prefix can crowd out another benchmark.
    if rows.len() > MAX_LATEST_METRICS && metric_priority(&rows[MAX_LATEST_METRICS].0) < 0 {
        let mut seen = HashSet::new();
        let mut winners = Vec::new();
        let mut extras = Vec::new();
        for row in rows.drain(..) {
            if metric_priority(&row.0) >= 0 {
                break;
            }
            // Negative priorities are exclusively eval/<benchmark>/<score key>.
            let bench = row.0.rsplit_once('/').unwrap().0;
            if seen.insert(bench.to_owned()) {
                winners.push(row);
                if winners.len() == MAX_LATEST_METRICS {
                    break;
                }
            } else if extras.len() < MAX_LATEST_METRICS {
                extras.push(row);
            }
        }
        winners.extend(extras.into_iter().take(MAX_LATEST_METRICS - winners.len()));
        *rows = winners;
    } else {
        rows.truncate(MAX_LATEST_METRICS);
    }
    rows.retain(|(_, v)| v.is_finite());
}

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
            IndexError::Validation(m) | IndexError::BlobIntegrity(m) | IndexError::Db(m) => {
                f.write_str(m)
            }
            IndexError::Store(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for IndexError {}
impl From<FormatError> for IndexError {
    fn from(e: FormatError) -> Self {
        IndexError::Validation(e.0)
    }
}
impl From<rusqlite::Error> for IndexError {
    fn from(e: rusqlite::Error) -> Self {
        IndexError::Db(e.to_string())
    }
}

fn ensure(ok: bool, msg: &str) -> Result<(), IndexError> {
    if ok {
        Ok(())
    } else {
        Err(IndexError::Validation(msg.into()))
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
        .map_or(0.0, |d| d.as_secs_f64())
}

fn validate_scope(s: RunScope<'_>) -> Result<(), IndexError> {
    validate_run_id(s.0)?;
    validate_run_id(s.1)?;
    validate_run_id(s.2)?;
    Ok(())
}

fn strip_keys(map: &mut Map<String, Value>, keys: &[&str]) {
    for k in keys {
        map.remove(*k);
    }
}

fn set_unavail(v: &mut Value) {
    if let Value::Object(m) = v {
        m.insert("available".into(), Value::Bool(false));
    }
}

fn update_f64_min(dst: &mut Option<f64>, val: f64) {
    if dst.is_none_or(|c| c.total_cmp(&val) == Ordering::Greater) {
        *dst = Some(val);
    }
}

fn update_f64_max(dst: &mut Option<f64>, val: f64) {
    if dst.is_none_or(|c| c.total_cmp(&val) == Ordering::Less) {
        *dst = Some(val);
    }
}

fn query_vec<T, P, F>(db: &Connection, sql: &str, p: P, mut f: F) -> Result<Vec<T>, IndexError>
where
    P: rusqlite::Params,
    F: FnMut(&Row<'_>) -> rusqlite::Result<T>,
{
    let mut stmt = db.prepare_cached(sql)?;
    let mut rows = stmt.query(p)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        out.push(f(row)?);
    }
    Ok(out)
}

fn for_each_row<P, F>(db: &Connection, sql: &str, p: P, mut f: F) -> Result<(), IndexError>
where
    P: rusqlite::Params,
    F: FnMut(&Row<'_>) -> rusqlite::Result<()>,
{
    let mut stmt = db.prepare_cached(sql)?;
    let mut rows = stmt.query(p)?;
    while let Some(row) = rows.next()? {
        f(row)?;
    }
    Ok(())
}

fn query_opt<T, P, F>(db: &Connection, sql: &str, p: P, f: F) -> Result<Option<T>, IndexError>
where
    P: rusqlite::Params,
    F: FnOnce(&Row<'_>) -> rusqlite::Result<T>,
{
    Ok(db.prepare_cached(sql)?.query_row(p, f).optional()?)
}

fn query_i64<P: rusqlite::Params>(db: &Connection, sql: &str, p: P) -> Result<i64, IndexError> {
    Ok(db.prepare_cached(sql)?.query_row(p, |r| r.get(0))?)
}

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

impl Deref for PooledReadConn<'_> {
    type Target = Connection;
    fn deref(&self) -> &Connection {
        self.conn.as_ref().expect("connection present")
    }
}

impl Drop for PooledReadConn<'_> {
    fn drop(&mut self) {
        if let Some(conn) = self.conn.take() {
            let _ = conn.execute_batch("ROLLBACK");
            let mut g = self.pool.state.lock().unwrap();
            g.checked_out = g.checked_out.saturating_sub(1);
            if !g.closed && self.generation == g.generation && g.idle.len() < self.pool.max_size {
                g.idle.push(conn);
            }
            self.pool.available.notify_one();
        }
    }
}

enum ReadGuard<'a> {
    Pooled(PooledReadConn<'a>),
    Writer(MutexGuard<'a, Connection>),
}

impl Deref for ReadGuard<'_> {
    type Target = Connection;
    fn deref(&self) -> &Connection {
        match self {
            ReadGuard::Pooled(c) => c,
            ReadGuard::Writer(c) => c,
        }
    }
}

impl ReadPool {
    fn new(db_path: PathBuf, max_size: usize) -> Self {
        let state = ReadPoolState {
            idle: Vec::new(),
            checked_out: 0,
            generation: 0,
            closed: false,
        };
        Self {
            db_path,
            max_size: max_size.max(1),
            state: Mutex::new(state),
            available: Condvar::new(),
        }
    }

    fn open_readonly(path: &Path) -> Result<Connection, rusqlite::Error> {
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(path, flags)?;
        conn.set_prepared_statement_cache_capacity(64);
        conn.execute_batch("PRAGMA busy_timeout = 30000; PRAGMA query_only = ON; PRAGMA cache_size = -2000; PRAGMA temp_store = MEMORY;")?;
        Ok(conn)
    }

    fn drain_idle_if_unused(&self) -> bool {
        let mut g = self.state.lock().unwrap();
        if g.checked_out == 0 {
            g.idle.clear();
            true
        } else {
            false
        }
    }

    fn acquire(&self) -> Result<PooledReadConn<'_>, IndexError> {
        let mut g = self.state.lock().unwrap();
        loop {
            if g.closed {
                return Err(IndexError::Db("tracking index pool is closed".into()));
            }
            let reused = g.idle.pop();
            let was_reused = reused.is_some();
            if was_reused || g.checked_out < self.max_size {
                let generation = g.generation;
                g.checked_out += 1;
                drop(g);
                let res = match reused {
                    Some(c) => c.execute_batch("BEGIN").map(|()| c),
                    None => Self::open_readonly(&self.db_path)
                        .and_then(|c| c.execute_batch("BEGIN").map(|()| c)),
                };
                match res {
                    Ok(conn) => {
                        return Ok(PooledReadConn {
                            pool: self,
                            conn: Some(conn),
                            generation,
                        })
                    }
                    Err(err) => {
                        g = self.state.lock().unwrap();
                        g.checked_out = g.checked_out.saturating_sub(1);
                        self.available.notify_one();
                        if was_reused {
                            continue;
                        }
                        return Err(err.into());
                    }
                }
            }
            g = self.available.wait(g).unwrap();
        }
    }

    fn close(&self) {
        let mut g = self.state.lock().unwrap();
        g.closed = true;
        g.generation = g.generation.wrapping_add(1);
        g.idle.clear();
        self.available.notify_all();
    }
}

/// A single run and a single WAL transaction (or the in-memory writer lock).
/// Queries on this view cannot check out another connection or re-lock the writer.
pub(crate) struct RunSnapshot<'a> {
    scope: RunScope<'a>,
    db: ReadGuard<'a>,
}

pub struct TrackingIndex {
    db_path: PathBuf,
    writer: Mutex<Connection>,
    read_pool: Option<ReadPool>,
    scan_lock: tokio::sync::Mutex<()>,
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
            if let Some(p) = expanded.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(p)
                    .map_err(|e| IndexError::Db(format!("cannot create db dir: {e}")))?;
            }
            expanded
        };
        let mut conn = if is_memory {
            Connection::open_in_memory()?
        } else {
            let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_NO_MUTEX;
            Connection::open_with_flags(&resolved_path, flags)?
        };
        conn.set_prepared_statement_cache_capacity(64);
        conn.execute_batch(if is_memory {
            "PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 30000; PRAGMA temp_store = MEMORY;"
        } else {
            "PRAGMA page_size = 16384; PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 30000; PRAGMA foreign_keys = ON; PRAGMA cache_size = -4000; PRAGMA temp_store = MEMORY;"
        })?;
        conn.execute_batch(SCHEMA_SQL)?;
        ensure_axes_keys_column(&conn)?;
        if query_opt(&conn, "SELECT 1 FROM segments LIMIT 1", [], |r| {
            r.get::<_, i64>(0)
        })?
        .is_some()
        {
            let tx = conn.transaction()?;
            populate_backfills(&tx)?;
            tx.commit()?;
        }
        let _ = conn.execute_batch("PRAGMA shrink_memory;");
        let read_pool = (!is_memory).then(|| ReadPool::new(resolved_path.clone(), read_pool_size));
        Ok(Self {
            db_path: resolved_path,
            writer: Mutex::new(conn),
            read_pool,
            scan_lock: tokio::sync::Mutex::new(()),
        })
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn close(&self) {
        if let Some(ref pool) = self.read_pool {
            pool.close();
        }
    }

    fn reader(&self) -> Result<ReadGuard<'_>, IndexError> {
        match self.read_pool {
            Some(ref pool) => Ok(ReadGuard::Pooled(pool.acquire()?)),
            None => Ok(ReadGuard::Writer(self.writer.lock().unwrap())),
        }
    }

    fn snapshot<'a>(&'a self, scope: RunScope<'a>) -> Result<RunSnapshot<'a>, IndexError> {
        validate_scope(scope)?;
        Ok(RunSnapshot {
            scope,
            db: self.reader()?,
        })
    }

    pub(crate) fn with_run_access<T>(
        &self,
        scope: RunScope<'_>,
        query: impl FnOnce(&RunSnapshot<'_>) -> Result<Option<T>, IndexError>,
    ) -> Result<Option<(T, RunAccessMetadata)>, IndexError> {
        let snapshot = self.snapshot(scope)?;
        let Some(value) = query(&snapshot)? else {
            return Ok(None);
        };
        Ok(Some((value, snapshot.access_metadata()?)))
    }

    pub fn scan_state(&self) -> Result<(i64, Option<f64>), IndexError> {
        let db = self.reader()?;
        let sql = "SELECT last_scan_at FROM scan_state WHERE id = 1";
        let last_scan_at = query_opt(&db, sql, [], |r| r.get(0))?.flatten();
        Ok((
            query_i64(&db, "SELECT COUNT(*) FROM segments", [])?,
            last_scan_at,
        ))
    }

    pub async fn scan(self: &Arc<Self>, store: &TrackingStore) -> Result<ScanResult, IndexError> {
        let _scan_guard = self.scan_lock.lock().await;
        let this = Arc::clone(self);
        let seen: HashSet<String> =
            tokio::task::spawn_blocking(move || -> Result<_, IndexError> {
                let db = this.writer.lock().unwrap();
                let mut set = HashSet::new();
                for_each_row(&db, "SELECT segment FROM segments", [], |r| {
                    set.insert(r.get::<_, String>(0)?);
                    Ok(())
                })?;
                Ok(set)
            })
            .await
            .map_err(|_| IndexError::Db("scan seen-set task failed".into()))??;

        let listed = store.list("").await.map_err(IndexError::Store)?;
        let mut pending: Vec<(String, SegmentIdentity)> = listed
            .into_iter()
            .filter(|k| !seen.contains(k))
            .filter_map(|k| segment_identity(&k).map(|id| (k, id)))
            .collect();
        pending.sort_by(|a, b| a.0.cmp(&b.0));

        let is_cold_bulk = seen.is_empty() && pending.len() >= 16;
        let (ingested, errors) = if pending.is_empty() {
            (0, 0)
        } else {
            let (tx, rx) = tokio::sync::mpsc::channel(SCAN_CHANNEL_BOUND);
            let producer = tokio::spawn(produce_segments(store.clone(), pending, tx));
            let this = Arc::clone(self);
            let wres = tokio::task::spawn_blocking(move || this.write_scanned(rx, is_cold_bulk))
                .await
                .map_err(|_| IndexError::Db("scan writer task failed".into()))?;
            let _ = producer.await;
            wres?
        };

        let now = unix_now();
        let this = Arc::clone(self);
        let total = tokio::task::spawn_blocking(move || -> Result<i64, IndexError> {
            let mut conn = this.writer.lock().unwrap();
            let tx = conn.transaction()?;
            tx.execute(
                "INSERT OR REPLACE INTO scan_state VALUES (1, ?1)",
                params![now],
            )?;
            let count = query_i64(&tx, "SELECT COUNT(*) FROM segments", [])?;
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

    fn write_scanned(
        &self,
        mut rx: tokio::sync::mpsc::Receiver<PreparedSegment>,
        is_cold_bulk: bool,
    ) -> Result<(usize, usize), IndexError> {
        let mut conn = self.writer.lock().unwrap();
        let mut ingested = 0usize;
        let mut errors = 0usize;
        if is_cold_bulk {
            let can_excl = self
                .read_pool
                .as_ref()
                .is_some_and(ReadPool::drain_idle_if_unused);
            let idx_sql = "SELECT 1 FROM sqlite_master WHERE type='index' AND name='scalar_metric'";
            let had_idx = query_opt(&conn, idx_sql, [], |r| r.get::<_, i64>(0))?.is_some();
            if can_excl {
                let _ = conn.execute_batch("PRAGMA journal_mode = MEMORY; PRAGMA synchronous = OFF; PRAGMA locking_mode = EXCLUSIVE;");
            }
            let _ = conn.execute_batch("PRAGMA foreign_keys = OFF; PRAGMA cache_size = -131072;");
            let bulk_res = (|| -> Result<(), IndexError> {
                let tx = conn.transaction()?;
                if had_idx {
                    tx.execute_batch("DROP INDEX IF EXISTS scalar_metric;")?;
                }
                let mut bulk = BulkScalarAgg::default();
                while let Some(seg) = rx.blocking_recv() {
                    insert_one_segment(&tx, seg, Some(&mut bulk), &mut ingested, &mut errors)?;
                }
                bulk.flush(&tx)?;
                if had_idx {
                    tx.execute_batch("CREATE INDEX IF NOT EXISTS scalar_metric ON scalars(metric, segment, step);")?;
                }
                tx.commit()?;
                Ok(())
            })();
            if can_excl {
                let _ = conn.execute_batch("PRAGMA locking_mode = NORMAL; PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;");
            }
            let _ = conn.execute_batch(
                "PRAGMA foreign_keys = ON; PRAGMA cache_size = -4000; PRAGMA shrink_memory;",
            );
            bulk_res?;
        } else {
            let _ = conn.execute_batch("PRAGMA foreign_keys = OFF;");
            let inc_res = (|| -> Result<(), IndexError> {
                while let Some(first) = rx.blocking_recv() {
                    let tx = conn.transaction()?;
                    insert_one_segment(&tx, first, None, &mut ingested, &mut errors)?;
                    for _ in 1..64 {
                        match rx.try_recv() {
                            Ok(seg) => {
                                insert_one_segment(&tx, seg, None, &mut ingested, &mut errors)?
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
    }

    pub fn run_access_metadata(
        &self,
        s: RunScope<'_>,
    ) -> Result<Option<RunAccessMetadata>, IndexError> {
        let snapshot = self.snapshot(s)?;
        if !run_exists(&snapshot.db, s)? {
            return Ok(None);
        }
        snapshot.access_metadata().map(Some)
    }

    pub fn list_runs(
        &self,
        org: &str,
        project: &str,
        status_filter: Option<&str>,
        limit: usize,
        workload_id: Option<&str>,
    ) -> Result<Vec<Value>, IndexError> {
        validate_run_id(org)?;
        validate_run_id(project)?;
        ensure(limit > 0, "limit must be a positive integer")?;
        let now = unix_now();
        let db = self.reader()?;
        let p = params![org, project];

        let mut segments_by_run: HashMap<String, RunSegments> = HashMap::new();
        let sql = "SELECT DISTINCT run, attempt, rank, writer, stream = 'scalars' AND error IS NULL
            FROM segments WHERE org = ?1 AND project = ?2";
        for_each_row(&db, sql, p, |r| {
            let segments = segments_by_run.entry(r.get(0)?).or_default();
            let attempt = r.get(1)?;
            segments.attempts.insert(attempt);
            if r.get::<_, bool>(4)? {
                segments
                    .scalar_writers
                    .insert((attempt, r.get(2)?, r.get(3)?));
            }
            Ok(())
        })?;
        if segments_by_run.is_empty() {
            return Ok(Vec::new());
        }

        let mut meta_by_run: HashMap<String, Vec<MetaRow>> = HashMap::new();
        let sql = "SELECT s.run, m.t, m.line, m.op, m.payload, s.attempt, s.rank, s.writer, s.seq
            FROM segments s JOIN metadata m USING(segment) WHERE s.org = ?1 AND s.project = ?2 AND s.error IS NULL
            ORDER BY s.run, m.t, s.attempt, s.seq, m.line, s.rank, s.writer";
        for_each_row(&db, sql, p, |r| {
            meta_by_run
                .entry(r.get(0)?)
                .or_default()
                .push(MetaRow::from_row(r, 1)?);
            Ok(())
        })?;

        let mut stats_by_run: HashMap<String, Vec<RecordStatRow>> = HashMap::new();
        for_each_row(&db, PROJECT_RECORD_STATS_SQL, p, |r| {
            stats_by_run
                .entry(r.get(0)?)
                .or_default()
                .push(RecordStatRow::from_row(r, 1)?);
            Ok(())
        })?;

        let mut keys_count_by_run: HashMap<String, i64> = HashMap::new();
        let sql =
            "SELECT run, COUNT(*) FROM run_metrics WHERE org = ?1 AND project = ?2 GROUP BY run";
        for_each_row(&db, sql, p, |r| {
            keys_count_by_run.insert(r.get(0)?, r.get(1)?);
            Ok(())
        })?;

        let mut latest_by_run: HashMap<String, Vec<(String, f64)>> =
            HashMap::with_capacity(segments_by_run.len());
        let mut last_run = String::new();
        let mut last_metric = String::new();
        let sql = "SELECT run, metric, value FROM latest_scalars WHERE org = ?1 AND project = ?2 ORDER BY run, metric, rank";
        for_each_row(&db, sql, p, |r| {
            let run = r.get_ref(0)?.as_str()?;
            let metric = r.get_ref(1)?.as_str()?;
            if run == last_run && metric == last_metric {
                return Ok(());
            }
            last_run.clear();
            last_run.push_str(run);
            last_metric.clear();
            last_metric.push_str(metric);
            if let Some(v) = r.get::<_, Option<f64>>(2)? {
                if let Some(slot) = latest_by_run.get_mut(run) {
                    slot.push((metric.to_owned(), v));
                } else {
                    latest_by_run.insert(run.to_owned(), vec![(metric.to_owned(), v)]);
                }
            }
            Ok(())
        })?;
        latest_by_run.values_mut().for_each(sort_and_cap_latest);

        let mut summaries = Vec::with_capacity(segments_by_run.len());
        for (run, segments) in segments_by_run {
            let built = build_run_summary(
                RunScope(org, project, &run),
                segments,
                meta_by_run.get(&run).map_or(&[], Vec::as_slice),
                stats_by_run.get(&run).map_or(&[], Vec::as_slice),
                keys_count_by_run.get(&run).copied().unwrap_or(0),
                latest_by_run.get(&run).map_or(&[], Vec::as_slice),
                now,
            )?;
            if let Some(want) = workload_id {
                let effective = built
                    .workload_id
                    .as_deref()
                    .filter(|id| !id.is_empty())
                    .unwrap_or(&run);
                if effective != want {
                    continue;
                }
            }
            if status_filter.is_none_or(|want| built.status == want) {
                summaries.push((built.updated_at, run, Value::Object(built.summary_map)));
            }
        }
        summaries.sort_by(|a, b| {
            let ka = a.0.unwrap_or(f64::NEG_INFINITY);
            let kb = b.0.unwrap_or(f64::NEG_INFINITY);
            kb.total_cmp(&ka).then_with(|| a.1.cmp(&b.1))
        });
        summaries.truncate(limit);
        Ok(summaries.into_iter().map(|(_, _, v)| v).collect())
    }

    pub fn run_detail(&self, s: RunScope<'_>) -> Result<Option<Value>, IndexError> {
        self.snapshot(s)?.run_detail()
    }

    pub fn series(
        &self,
        s: RunScope<'_>,
        keys: &[String],
        x: &str,
        points: usize,
        rank: Option<i64>,
        include_replayed: bool,
    ) -> Result<Option<Value>, IndexError> {
        self.snapshot(s)?
            .series(keys, x, points, rank, include_replayed)
    }

    pub fn samples(
        &self,
        s: RunScope<'_>,
        key: &str,
        limit: usize,
        offset: u64,
    ) -> Result<Option<Value>, IndexError> {
        self.snapshot(s)?.samples(key, limit, offset)
    }

    pub fn histograms(
        &self,
        s: RunScope<'_>,
        key: &str,
        x: &str,
        points: usize,
        bins: usize,
        rank: Option<i64>,
    ) -> Result<Option<Value>, IndexError> {
        self.snapshot(s)?.histograms(key, x, points, bins, rank)
    }

    pub fn episodes(
        &self,
        s: RunScope<'_>,
        kind: Option<&str>,
        actor: Option<&str>,
        env: Option<&str>,
        page: Page,
    ) -> Result<Option<Value>, IndexError> {
        self.snapshot(s)?.episodes(kind, actor, env, page)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn episode_curve(
        &self,
        s: RunScope<'_>,
        metric: &str,
        kind: &str,
        x: &str,
        points: usize,
        env: Option<&str>,
        actor: Option<&str>,
    ) -> Result<Option<Value>, IndexError> {
        self.snapshot(s)?
            .episode_curve(metric, kind, x, points, env, actor)
    }

    pub fn episode_breakdown(
        &self,
        s: RunScope<'_>,
        kind: &str,
        last: usize,
    ) -> Result<Option<Value>, IndexError> {
        self.snapshot(s)?.episode_breakdown(kind, last)
    }

    pub fn rollouts_db(
        &self,
        s: RunScope<'_>,
        kind: Option<&str>,
        actor: Option<&str>,
        page: Page,
    ) -> Result<Option<Value>, IndexError> {
        self.snapshot(s)?.rollouts_db(kind, actor, page)
    }

    pub fn rollout_detail_db(
        &self,
        s: RunScope<'_>,
        rollout_id: &str,
    ) -> Result<Option<Value>, IndexError> {
        self.snapshot(s)?.rollout_detail_db(rollout_id)
    }

    pub fn completions(
        &self,
        s: RunScope<'_>,
        step: Option<i64>,
        sort: &str,
        page: Page,
    ) -> Result<Option<Value>, IndexError> {
        self.snapshot(s)?.completions(step, sort, page)
    }

    pub fn completion_detail(
        &self,
        s: RunScope<'_>,
        cid: &str,
    ) -> Result<Option<Value>, IndexError> {
        self.snapshot(s)?.completion_detail(cid)
    }

    pub fn completion_stats(
        &self,
        s: RunScope<'_>,
        points: usize,
    ) -> Result<Option<Value>, IndexError> {
        self.snapshot(s)?.completion_stats(points)
    }

    pub fn tables_db(
        &self,
        s: RunScope<'_>,
        key: Option<&str>,
        step: Option<i64>,
    ) -> Result<Option<Value>, IndexError> {
        self.snapshot(s)?.tables_db(key, step)
    }

    pub fn media_db(
        &self,
        s: RunScope<'_>,
        key: Option<&str>,
        page: Page,
    ) -> Result<Option<Value>, IndexError> {
        self.snapshot(s)?.media_db(key, page)
    }

    pub fn blob_reference(
        &self,
        s: RunScope<'_>,
        digest: &str,
    ) -> Result<Option<BlobReference>, IndexError> {
        self.snapshot(s)?.blob_reference(digest)
    }
}

impl RunSnapshot<'_> {
    fn existing_run(&self) -> Result<Option<(RunScope<'_>, &Connection)>, IndexError> {
        let db: &Connection = &self.db;
        Ok(run_exists(db, self.scope)?.then_some((self.scope, db)))
    }

    fn access_metadata(&self) -> Result<RunAccessMetadata, IndexError> {
        let s = self.scope;
        let mut id = RunIdentityState::new(s.2);
        let sql = "SELECT m.t, m.line, m.payload, s.attempt, s.rank, s.writer, s.seq
            FROM metadata m JOIN segments s USING(segment)
            WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3 AND s.error IS NULL AND m.op = 'start'
            ORDER BY m.t, s.attempt, s.seq, m.line, s.rank, s.writer";
        for_each_row(&self.db, sql, params![s.0, s.1, s.2], |r| {
            let rec = serde_json::from_str::<Map<String, Value>>(&r.get::<_, String>(2)?)
                .map_err(|err| {
                    rusqlite::Error::FromSqlConversionFailure(
                        2,
                        rusqlite::types::Type::Text,
                        Box::new(err),
                    )
                })?;
            let o = MetaOrder(
                r.get(3)?,
                r.get(0)?,
                r.get(6)?,
                r.get(1)?,
                r.get(4)?,
                r.get(5)?,
            );
            id.apply_start(&rec, &o);
            Ok(())
        })?;
        Ok(RunAccessMetadata {
            owner: id.owner,
            visibility: id.visibility,
            workload_id: id.workload_id,
        })
    }

    pub(crate) fn run_detail(&self) -> Result<Option<Value>, IndexError> {
        let s = self.scope;
        let now = unix_now();
        let db = &self.db;
        let p = params![s.0, s.1, s.2];
        let mut segments = RunSegments::default();
        let mut seg_errors = Vec::new();
        let mut has_scalars = false;
        let mut has_hist = false;
        let mut has_ep = false;
        let mut has_p3 = false;
        let sql = "SELECT segment, stream, attempt, error, rank, writer FROM segments \
            WHERE org = ?1 AND project = ?2 AND run = ?3 ORDER BY segment";
        for_each_row(db, sql, p, |r| {
            let seg: String = r.get(0)?;
            let stream: String = r.get(1)?;
            let att: i64 = r.get(2)?;
            let err: Option<String> = r.get(3)?;
            segments.attempts.insert(att);
            match stream.as_str() {
                STREAM_SCALARS => {
                    has_scalars = true;
                    if err.is_none() {
                        segments.scalar_writers.insert((att, r.get(4)?, r.get(5)?));
                    }
                }
                STREAM_HIST => has_hist = true,
                STREAM_EPISODES => has_ep = true,
                st if is_phase3_stream(st) => has_p3 = true,
                _ => {}
            }
            if let Some(e) = err {
                seg_errors.push(json!({ "segment": seg, "error": e }));
            }
            Ok(())
        })?;
        if segments.attempts.is_empty() {
            return Ok(None);
        }

        let meta_sql = "SELECT m.t, m.line, m.op, m.payload, s.attempt, s.rank, s.writer, s.seq \
            FROM metadata m JOIN segments s USING(segment) \
            WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3 AND s.error IS NULL \
            ORDER BY m.t, s.attempt, s.seq, m.line, s.rank, s.writer";
        let meta = query_vec(db, meta_sql, p, |r| MetaRow::from_row(r, 0))?;
        let stats = query_vec(db, RUN_RECORD_STATS_SQL, p, |r| {
            RecordStatRow::from_row(r, 0)
        })?;
        let (keys, latest, axes_set) = if has_scalars {
            load_run_scalar_meta(db, s)?
        } else {
            Default::default()
        };
        let built = build_run_summary(s, segments, &meta, &stats, keys.len() as i64, &latest, now)?;

        let hist_keys = if has_hist {
            let sql = "SELECT DISTINCT metric FROM histogram_records JOIN segments USING(segment) \
                WHERE org = ?1 AND project = ?2 AND run = ?3 ORDER BY metric";
            query_vec(db, sql, p, |r| Ok(Value::String(r.get(0)?)))?
        } else {
            Vec::new()
        };

        let mut train_eps = 0i64;
        let mut eval_eps = 0i64;
        let mut ep_axes = BTreeSet::new();
        let mut envs = BTreeSet::new();
        let mut actors = HashSet::new();
        if has_ep {
            for row in load_episode_rows(db, s)?
                .into_iter()
                .filter(|r| !r.replayed)
            {
                if row.kind == "train" {
                    train_eps += 1;
                } else if row.kind == "eval" {
                    eval_eps += 1;
                }
                ep_axes.extend(row.x.into_iter().map(|(k, _)| k));
                if let Some(e) = row.env {
                    envs.insert(e);
                }
                if let Some(a) = row.actor {
                    actors.insert(a);
                }
            }
        }

        let mut p3_counts: HashMap<String, i64> = HashMap::new();
        let mut table_keys = Vec::new();
        let mut media_keys = Vec::new();
        if has_p3 {
            for_each_row(db, p3_counts_sql(), p, |r| {
                p3_counts.insert(r.get(0)?, r.get(1)?);
                Ok(())
            })?;
            let fetch_p3 = |st: &str| -> Result<Vec<Value>, IndexError> {
                let rows = query_vec(db, p3_keys_sql(), params![s.0, s.1, s.2, st], |r| {
                    r.get::<_, Option<String>>(0)
                })?;
                Ok(rows.into_iter().flatten().map(Value::String).collect())
            };
            if p3_counts.contains_key("tables") {
                table_keys = fetch_p3("tables")?;
            }
            if p3_counts.contains_key("media") {
                media_keys = fetch_p3("media")?;
            }
        }

        let mut total_records = 0i64;
        let mut total_spilled = 0i64;
        let mut dropped = [0i64; 4];
        for rec in built.writer_stats.values() {
            total_records += rec.get("records").and_then(Value::as_i64).unwrap_or(0);
            total_spilled += rec.get("spilled").and_then(Value::as_i64).unwrap_or(0);
            if let Some(drops) = rec.get("dropped").and_then(Value::as_object) {
                for (i, &dk) in DROP_KEYS.iter().enumerate() {
                    dropped[i] += drops.get(dk).and_then(Value::as_i64).unwrap_or(0);
                }
            }
        }
        let dropped_map: Map<String, Value> = DROP_KEYS
            .iter()
            .zip(dropped)
            .map(|(&k, v)| (k.into(), Value::Number(Number::from(v))))
            .collect();

        let mut out = built.summary_map;
        if let Value::Object(m) = json!({
            "rollouts": p3_counts.get("rollouts").copied().unwrap_or(0),
            "completion_groups": p3_counts.get("completions").copied().unwrap_or(0),
            "table_keys": table_keys, "media_keys": media_keys, "hist_keys": hist_keys,
            "episodes": { "train": train_eps, "eval": eval_eps },
            "episode_axes": ep_axes.into_iter().collect::<Vec<_>>(),
            "envs": envs.into_iter().collect::<Vec<_>>(), "actors": actors.len(),
            "config": built.config, "keys": keys, "axes": axes_set.into_iter().collect::<Vec<_>>(),
            "attempt_list": built.attempt_list,
            "stats": { "records": total_records, "dropped": dropped_map, "spilled": total_spilled },
            "errors": seg_errors,
        }) {
            out.extend(m);
        }
        Ok(Some(Value::Object(out)))
    }

    pub(crate) fn series(
        &self,
        keys: &[String],
        x: &str,
        points: usize,
        rank: Option<i64>,
        include_replayed: bool,
    ) -> Result<Option<Value>, IndexError> {
        ensure(
            (1..=5000).contains(&points),
            "points must be an integer from 1 through 5000",
        )?;
        ensure(
            (1..=32).contains(&keys.len()),
            "request between 1 and 32 metric keys",
        )?;
        for k in keys {
            validate_metric_key(k)?;
        }
        validate_metric_key(x)?;
        ensure(rank.is_none_or(|r| (0..=9999).contains(&r)), "invalid rank")?;
        let Some((s, db)) = self.existing_run()? else {
            return Ok(None);
        };
        let list = keys
            .iter()
            .map(|k| query_one_series(db, s, k, x, points, rank, include_replayed))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Some(json!({ "run_id": s.2, "x": x, "series": list })))
    }

    fn sample_revision(&self) -> Result<String, IndexError> {
        let s = self.scope;
        let ordered = format!("{SAMPLE_SEGMENTS_SQL} ORDER BY segment COLLATE BINARY ASC");
        let mut names = Vec::new();
        for_each_row(&self.db, &ordered, params![s.0, s.1, s.2], |r| {
            names.extend_from_slice(r.get::<_, String>(0)?.as_bytes());
            names.push(b'\n');
            Ok(())
        })?;
        Ok(sha256_hex(&names))
    }

    pub(crate) fn samples(
        &self,
        key: &str,
        limit: usize,
        offset: u64,
    ) -> Result<Option<Value>, IndexError> {
        validate_metric_key(key)?;
        ensure((1..=100).contains(&limit), "invalid sample limit")?;
        ensure(offset < (1_u64 << 53), "invalid sample offset")?;

        // Hold the pooled snapshot (or in-memory writer lock) across revision and page.
        let Some((s, db)) = self.existing_run()? else {
            return Ok(None);
        };
        let revision = self.sample_revision()?;

        // Keep scalars as the outer loop so SQLite can page in (segment, metric, line)
        // primary-key order without sorting all matching samples for a deep offset.
        let sql = format!(
            "SELECT s.attempt, s.rank, v.step, v.t, v.value \
             FROM scalars v CROSS JOIN segments s USING(segment) \
             WHERE v.segment IN ({SAMPLE_SEGMENTS_SQL}) AND v.metric = ?4 \
             ORDER BY v.segment COLLATE BINARY ASC, v.line ASC LIMIT ?5 OFFSET ?6"
        );
        let mut samples = query_vec(
            db,
            &sql,
            params![s.0, s.1, s.2, key, limit + 1, offset],
            |r| {
                Ok(json!([
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, f64>(3)?,
                    opt_f64_value(r.get(4)?)
                ]))
            },
        )?;
        let has_more = samples.len() > limit;
        samples.truncate(limit);
        Ok(Some(json!({
            "run_id": s.2, "key": key, "offset": offset, "samples": samples,
            "has_more": has_more, "revision": revision,
        })))
    }

    pub(crate) fn histograms(
        &self,
        key: &str,
        x: &str,
        points: usize,
        bins: usize,
        rank: Option<i64>,
    ) -> Result<Option<Value>, IndexError> {
        validate_metric_key(key)?;
        validate_metric_key(x)?;
        ensure(
            (1..=1000).contains(&points) && (1..=256).contains(&bins),
            "invalid histogram query",
        )?;
        ensure(rank.is_none_or(|r| (0..=9999).contains(&r)), "invalid rank")?;
        let Some((s, db)) = self.existing_run()? else {
            return Ok(None);
        };
        let sel_rank: i64 = match rank {
            Some(r) => r,
            None => {
                let sql = "SELECT MIN(rank) FROM histogram_records JOIN segments USING(segment) \
                    WHERE org = ?1 AND project = ?2 AND run = ?3 AND metric = ?4";
                query_opt(db, sql, params![s.0, s.1, s.2, key], |r| r.get(0))?
                    .flatten()
                    .unwrap_or(0)
            }
        };
        let mut display: BTreeMap<i64, (i64, String)> = BTreeMap::new();
        let sql = "SELECT h.payload, h.step, s.attempt FROM histogram_records h JOIN segments s USING(segment) \
            WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3 AND h.metric = ?4 AND s.rank = ?5 \
            ORDER BY s.attempt, s.seq, h.line, s.writer";
        for_each_row(db, sql, params![s.0, s.1, s.2, key, sel_rank], |r| {
            display.insert(r.get(1)?, (r.get(2)?, r.get(0)?));
            Ok(())
        })?;
        let mut columns: Vec<HistColumnInput> = display
            .into_iter()
            .filter_map(|(step, (attempt, payload))| {
                let obj = serde_json::from_str::<Map<String, Value>>(&payload).ok()?;
                let empty = Map::new();
                let t = obj.get("t").and_then(Value::as_f64).unwrap_or(0.0);
                let ax = obj.get("x").and_then(Value::as_object).unwrap_or(&empty);
                let display_x = aggregates::resolve_axis(Some(step), t, ax, x)?;
                let f64_vec = |f: &str| {
                    obj.get(f)
                        .and_then(Value::as_array)
                        .map(|a| a.iter().filter_map(Value::as_f64).collect())
                        .unwrap_or_default()
                };
                let val = |f: &str| obj.get(f).cloned().unwrap_or(Value::Null);
                let meta = [
                    "n",
                    "under",
                    "over",
                    "nonfinite",
                    "min",
                    "max",
                    "mean",
                    "std",
                ]
                .map(val);
                Some(HistColumnInput {
                    step,
                    attempt,
                    display_x,
                    edges: f64_vec("edges"),
                    counts: f64_vec("counts"),
                    meta,
                })
            })
            .collect();
        let total = columns.len();
        let downsampled = total > points;
        if downsampled {
            let idxs: Vec<usize> = if points == 1 {
                vec![total - 1]
            } else {
                let d = (points - 1) as f64;
                let set: BTreeSet<_> = (0..points)
                    .map(|i| (((i * (total - 1)) as f64) / d).round_ties_even() as usize)
                    .collect();
                set.into_iter().collect()
            };
            columns = idxs.into_iter().map(|i| columns[i].clone()).collect();
        }
        let (edges, grid_columns) = aggregates::histogram_grid(&columns, bins);
        let edges_v: Vec<Value> = edges.into_iter().map(f64_value).collect();
        Ok(Some(json!({
            "run_id": s.2, "key": key, "rank": sel_rank, "x": x,
            "edges": edges_v, "columns": grid_columns, "total": total, "downsampled": downsampled,
        })))
    }

    pub(crate) fn episodes(
        &self,
        kind: Option<&str>,
        actor: Option<&str>,
        env: Option<&str>,
        page: Page,
    ) -> Result<Option<Value>, IndexError> {
        validate_episode_filters(kind, actor, env)?;
        let (inc, lim, off) = page.sql_args(1000, "invalid episode limit")?;
        let Some((s, db)) = self.existing_run()? else {
            return Ok(None);
        };
        let total = query_i64(
            db,
            episodes_count_sql(),
            params![s.0, s.1, s.2, inc, kind, actor, env],
        )?;
        let p = params![s.0, s.1, s.2, inc, kind, actor, env, lim, off];
        let items = query_vec(db, episodes_page_sql(), p, |r| {
            let mut m: Map<String, Value> =
                serde_json::from_str(&r.get::<_, String>(0)?).unwrap_or_default();
            m.insert(
                "attempt".into(),
                Value::Number(Number::from(r.get::<_, i64>(1)?)),
            );
            m.insert(
                "rank".into(),
                Value::Number(Number::from(r.get::<_, i64>(2)?)),
            );
            m.insert("replayed".into(), Value::Bool(r.get::<_, i64>(3)? != 0));
            Ok(Value::Object(m))
        })?;
        Ok(Some(json!({ "episodes": items, "total": total })))
    }

    pub(crate) fn episode_curve(
        &self,
        metric: &str,
        kind: &str,
        x: &str,
        points: usize,
        env: Option<&str>,
        actor: Option<&str>,
    ) -> Result<Option<Value>, IndexError> {
        validate_episode_filters(Some(kind), actor, env)?;
        ensure(
            matches!(metric, "return" | "length"),
            "invalid episode curve metric",
        )?;
        validate_metric_key(x)?;
        ensure((1..=2000).contains(&points), "invalid points")?;
        let Some((s, db)) = self.existing_run()? else {
            return Ok(None);
        };
        let all = load_episode_rows(db, s)?;
        let filtered: Vec<&EpisodeRow> = all
            .iter()
            .filter(|r| {
                r.kind == kind
                    && actor.is_none_or(|a| r.actor.as_deref() == Some(a))
                    && env.is_none_or(|e| r.env.as_deref() == Some(e))
            })
            .collect();
        let excluded = filtered.iter().filter(|r| r.replayed).count();
        let vis: Vec<&EpisodeRow> = filtered
            .into_iter()
            .filter(|r| !r.replayed && aggregates::resolve_axis(r.step, r.t, &r.x, x).is_some())
            .collect();
        let nonfinite = if metric == "return" {
            vis.iter().filter(|r| r.ret_is_str).count()
        } else {
            0
        };
        Ok(Some(json!({
            "run_id": s.2, "metric": metric, "kind": kind, "x": x,
            "buckets": aggregates::curve_buckets(&vis, metric, x, points),
            "total": vis.len(), "nonfinite": nonfinite, "replayed_excluded": excluded,
        })))
    }

    pub(crate) fn episode_breakdown(
        &self,
        kind: &str,
        last: usize,
    ) -> Result<Option<Value>, IndexError> {
        validate_episode_filters(Some(kind), None, None)?;
        ensure((1..=5000).contains(&last), "invalid last window")?;
        let Some((s, db)) = self.existing_run()? else {
            return Ok(None);
        };
        let all = load_episode_rows(db, s)?;
        let excluded = all.iter().filter(|r| r.replayed).count();
        let vis: Vec<&EpisodeRow> = all.iter().filter(|r| !r.replayed).collect();
        let mut out = aggregates::breakdown(&vis, kind, last);
        out.insert(
            "replayed_excluded".into(),
            Value::Number(Number::from(excluded)),
        );
        Ok(Some(Value::Object(out)))
    }

    pub(crate) fn rollouts_db(
        &self,
        kind: Option<&str>,
        actor: Option<&str>,
        page: Page,
    ) -> Result<Option<Value>, IndexError> {
        validate_episode_filters(kind, actor, None)?;
        let (inc, lim, off) = page.sql_args(500, "invalid rollouts limit")?;
        let Some((s, db)) = self.existing_run()? else {
            return Ok(None);
        };
        let total = query_i64(
            db,
            rollouts_count_sql(),
            params![s.0, s.1, s.2, inc, kind, actor],
        )?;
        let p = params![s.0, s.1, s.2, inc, kind, actor, lim, off];
        let items = query_vec(db, rollouts_page_sql(), p, |row| {
            let mut m = decode_rich_row(row)?;
            strip_keys(&mut m, &["writer", "_stream", "_refs"]);
            if let Some(v) = m.get_mut("video") {
                set_unavail(v);
            }
            Ok(Value::Object(m))
        })?;
        Ok(Some(json!({ "rollouts": items, "total": total })))
    }

    pub(crate) fn rollout_detail_db(
        &self,
        rollout_id: &str,
    ) -> Result<Option<Value>, IndexError> {
        let parsed = parse_rich_id(rollout_id)?;
        let Some((s, db)) = self.existing_run()? else {
            return Ok(None);
        };
        let Some(mut m) = fetch_rich_detail(db, s, "rollouts", &parsed)? else {
            return Ok(None);
        };
        strip_keys(&mut m, &["writer", "_stream", "seq", "line"]);
        if let Some(v) = m.get_mut("video") {
            set_unavail(v);
        }
        Ok(Some(Value::Object(m)))
    }

    pub(crate) fn completions(
        &self,
        step: Option<i64>,
        sort: &str,
        page: Page,
    ) -> Result<Option<Value>, IndexError> {
        ensure(step.is_none_or(|v| v >= 0), "invalid step")?;
        ensure(
            matches!(sort, "recent" | "zero_variance" | "reward"),
            "invalid completion sort",
        )?;
        let (inc, lim, off) = page.sql_args(500, "invalid completions limit")?;
        let Some((s, db)) = self.existing_run()? else {
            return Ok(None);
        };
        let total = query_i64(
            db,
            completions_count_sql(),
            params![s.0, s.1, s.2, inc, step],
        )?;
        let p = params![s.0, s.1, s.2, inc, step, lim, off];
        let raw = query_vec(db, completions_page_sql(sort), p, decode_rich_row)?;
        let mut groups = Vec::with_capacity(raw.len());
        for mut m in raw {
            let needs = m
                .get("prompt_preview")
                .and_then(Value::as_str)
                .is_none_or(str::is_empty);
            let coords = needs.then(|| {
                (
                    m.get("attempt").and_then(Value::as_i64).unwrap_or(0),
                    m.get("rank").and_then(Value::as_i64).unwrap_or(0),
                    m.get("writer")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    m.get("seq").and_then(Value::as_i64).unwrap_or(0),
                    m.get("line").and_then(Value::as_i64).unwrap_or(0),
                )
            });
            strip_keys(
                &mut m,
                &["writer", "seq", "line", "_stream", "_refs", "_stats"],
            );
            if let Some((att, rk, wr, seq, ln)) = coords {
                let qp = params![s.0, s.1, s.2, att, rk, wr, seq, ln];
                let full: Option<String> =
                    query_opt(db, completion_prompt_sql(), qp, |r| r.get(0))?.flatten();
                let fb = m.get("prompt").and_then(Value::as_str).unwrap_or("");
                let prev = aggregates::extract_prompt_preview(full.as_deref().unwrap_or(fb), 240);
                m.insert("prompt_preview".into(), Value::String(prev));
            }
            groups.push(Value::Object(m));
        }
        let steps = query_vec(
            db,
            completions_steps_sql(),
            params![s.0, s.1, s.2, inc],
            |r| r.get::<_, i64>(0),
        )?;
        Ok(Some(
            json!({ "groups": groups, "total": total, "steps": steps }),
        ))
    }

    pub(crate) fn completion_detail(&self, cid: &str) -> Result<Option<Value>, IndexError> {
        let parsed = parse_rich_id(cid)?;
        let Some((s, db)) = self.existing_run()? else {
            return Ok(None);
        };
        let Some(mut row) = fetch_rich_detail(db, s, "completions", &parsed)? else {
            return Ok(None);
        };
        let id = row
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let att = row.get("attempt").and_then(Value::as_i64).unwrap_or(0);
        let rk = row.get("rank").and_then(Value::as_i64).unwrap_or(0);
        let rep = row
            .get("replayed")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let mut merged = completion_summary(&row, &id, att, rk, rep);
        strip_keys(&mut row, &["writer", "_stream", "seq", "line"]);
        merged.extend(row);
        Ok(Some(Value::Object(merged)))
    }

    pub(crate) fn completion_stats(&self, points: usize) -> Result<Option<Value>, IndexError> {
        ensure((1..=2000).contains(&points), "invalid points")?;
        let Some((s, db)) = self.existing_run()? else {
            return Ok(None);
        };
        let mut by_step: BTreeMap<i64, Vec<Map<String, Value>>> = BTreeMap::new();
        for_each_row(db, completion_stats_sql(), params![s.0, s.1, s.2], |r| {
            let m = decode_rich_row(r)?;
            if let Some(st) = m.get("step").and_then(Value::as_i64) {
                by_step.entry(st).or_default().push(m);
            }
            Ok(())
        })?;
        Ok(Some(
            json!({ "steps": completion_stats_buckets(&by_step, points) }),
        ))
    }

    pub(crate) fn tables_db(
        &self,
        key: Option<&str>,
        step: Option<i64>,
    ) -> Result<Option<Value>, IndexError> {
        if let Some(k) = key {
            validate_metric_key(k)?;
        }
        ensure(step.is_none_or(|v| v >= 0), "invalid step")?;
        let Some((s, db)) = self.existing_run()? else {
            return Ok(None);
        };
        let Some(tkey) = key else {
            let keys = query_vec(db, tables_keys_sql(), params![s.0, s.1, s.2], |r| {
                let k: String = r.get(0)?;
                let cnt: i64 = r.get(1)?;
                let last: Option<i64> = r.get(2)?;
                Ok(json!({ "key": k, "count": cnt, "last_step": last }))
            })?;
            return Ok(Some(json!({ "keys": keys })));
        };
        let Some(m) = query_opt(
            db,
            tables_select_sql(),
            params![s.0, s.1, s.2, tkey, step],
            decode_rich_row,
        )?
        else {
            return Ok(None);
        };
        let steps = query_vec(db, tables_steps_sql(), params![s.0, s.1, s.2, tkey], |r| {
            r.get::<_, i64>(0)
        })?;
        let rows: Vec<Value> = m
            .get("rows")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_array)
            .map(|cells| {
                Value::Array(
                    cells
                        .iter()
                        .map(|c| {
                            let mut out = c.clone();
                            set_unavail(&mut out);
                            out
                        })
                        .collect(),
                )
            })
            .collect();
        let f = |k: &str| m.get(k).cloned().unwrap_or(Value::Null);
        Ok(Some(
            json!({ "key": f("key"), "step": f("step"), "t": f("t"), "columns": f("columns"), "rows": rows, "steps": steps }),
        ))
    }

    pub(crate) fn media_db(
        &self,
        key: Option<&str>,
        page: Page,
    ) -> Result<Option<Value>, IndexError> {
        if let Some(k) = key {
            validate_metric_key(k)?;
        }
        let (_, lim, off) = page.sql_args(1000, "invalid media limit")?;
        let Some((s, db)) = self.existing_run()? else {
            return Ok(None);
        };
        let total = query_i64(db, media_count_sql(), params![s.0, s.1, s.2, key])?;
        let items = query_vec(
            db,
            media_page_sql(),
            params![s.0, s.1, s.2, key, lim, off],
            |row| {
                let m = decode_rich_row(row)?;
                let mut blob = m.get("blob").cloned().unwrap_or(Value::Null);
                set_unavail(&mut blob);
                let f = |k: &str| m.get(k).cloned().unwrap_or(Value::Null);
                Ok(
                    json!({ "key": f("key"), "step": f("step"), "t": f("t"), "caption": f("caption"), "blob": blob }),
                )
            },
        )?;
        Ok(Some(json!({ "media": items, "total": total })))
    }

    pub(crate) fn blob_reference(
        &self,
        digest: &str,
    ) -> Result<Option<BlobReference>, IndexError> {
        validate_sha256(digest)?;
        let Some((s, db)) = self.existing_run()? else {
            return Ok(None);
        };
        let sql =
            "SELECT json_extract(ref.value, '$.content_type'), json_extract(ref.value, '$.bytes') \
            FROM content_summaries q JOIN content_records c USING(segment, line) \
            JOIN segments s USING(segment), json_each(q.payload, '$._refs') ref \
            WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3 AND s.error IS NULL \
              AND json_extract(ref.value, '$.sha256') = ?4 \
            ORDER BY s.attempt, s.seq, c.line, s.writer, s.rank, s.stream LIMIT 1";
        query_opt(db, sql, params![s.0, s.1, s.2, digest], |r| {
            Ok(BlobReference {
                content_type: r.get(0)?,
                bytes: r.get(1)?,
            })
        })
    }
}

async fn produce_segments(
    store: TrackingStore,
    pending: Vec<(String, SegmentIdentity)>,
    tx: tokio::sync::mpsc::Sender<PreparedSegment>,
) {
    let mut in_flight: VecDeque<tokio::task::JoinHandle<Option<PreparedSegment>>> =
        VecDeque::with_capacity(SCAN_CONCURRENCY);
    for (key, identity) in pending {
        let handle = match store.clone() {
            TrackingStore::Local(local) => tokio::task::spawn_blocking(move || {
                Some(parse_segment_bytes(
                    key.clone(),
                    identity,
                    &local.get(&key).ok()?,
                ))
            }),
            TrackingStore::Gcs(gcs) => tokio::spawn(async move {
                let data = gcs.get(&key).await.ok()?;
                tokio::task::spawn_blocking(move || parse_segment_bytes(key, identity, &data))
                    .await
                    .ok()
            }),
        };
        in_flight.push_back(handle);
        while in_flight.len() >= SCAN_CONCURRENCY {
            if let Some(Ok(Some(seg))) = in_flight.pop_front().unwrap().await.ok().map(Ok::<_, ()>)
            {
                if tx.send(seg).await.is_err() {
                    return;
                }
            }
        }
    }
    while let Some(h) = in_flight.pop_front() {
        if let Ok(Some(seg)) = h.await {
            if tx.send(seg).await.is_err() {
                break;
            }
        }
    }
}

#[allow(clippy::type_complexity)]
fn load_run_scalar_meta(
    db: &Connection,
    s: RunScope<'_>,
) -> Result<(Vec<String>, Vec<(String, f64)>, BTreeSet<String>), IndexError> {
    let p = params![s.0, s.1, s.2];
    let sql = "SELECT metric FROM run_metrics WHERE org = ?1 AND project = ?2 AND run = ?3 ORDER BY metric";
    let keys = query_vec(db, sql, p, |r| r.get::<_, String>(0))?;
    let mut latest = Vec::new();
    let mut prev: Option<String> = None;
    let sql = "SELECT metric, value FROM latest_scalars WHERE org = ?1 AND project = ?2 AND run = ?3 ORDER BY metric, rank";
    for_each_row(db, sql, p, |r| {
        let metric: String = r.get(0)?;
        let val: Option<f64> = r.get(1)?;
        if prev.as_deref() == Some(metric.as_str()) {
            return Ok(());
        }
        prev = Some(metric.clone());
        if let Some(f) = val {
            latest.push((metric, f));
        }
        Ok(())
    })?;
    sort_and_cap_latest(&mut latest);

    let mut axes_set = BTreeSet::new();
    let mut missing = false;
    let sql = "SELECT st.axes_keys FROM segments s LEFT JOIN segment_record_stats st USING(segment) \
        WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3 AND s.stream = 'scalars' AND s.error IS NULL";
    for_each_row(db, sql, p, |r| {
        match r.get::<_, Option<String>>(0)? {
            Some(raw) => {
                if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&raw) {
                    axes_set.extend(items.into_iter().filter_map(|v| match v {
                        Value::String(k) => Some(k),
                        _ => None,
                    }));
                }
            }
            None => missing = true,
        }
        Ok(())
    })?;
    if missing {
        let sql = "SELECT DISTINCT sr.axes FROM scalar_records sr JOIN segments s USING(segment) \
            LEFT JOIN segment_record_stats st USING(segment) \
            WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3 AND (st.segment IS NULL OR st.axes_keys IS NULL)";
        for_each_row(db, sql, p, |r| {
            if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(&r.get::<_, String>(0)?) {
                axes_set.extend(m.into_iter().map(|(k, _)| k));
            }
            Ok(())
        })?;
    }
    Ok((keys, latest, axes_set))
}

pub async fn annotate_availability(value: &mut Value, store: &TrackingStore, s: RunScope<'_>) {
    if !contains_blob_ref(value) {
        return;
    }
    let prefix = format!("{}/{}/{}/blobs/", s.0, s.1, s.2);
    let keys: HashSet<String> = store
        .list(&prefix)
        .await
        .map(|v| v.into_iter().collect())
        .unwrap_or_default();
    mark_availability(value, &prefix, &keys);
}

fn contains_blob_ref(value: &Value) -> bool {
    match value {
        Value::Object(m) => {
            (m.contains_key("available") && m.contains_key("sha256"))
                || m.values().any(contains_blob_ref)
        }
        Value::Array(items) => items.iter().any(contains_blob_ref),
        _ => false,
    }
}

fn mark_availability(value: &mut Value, prefix: &str, keys: &HashSet<String>) {
    match value {
        Value::Object(m) => {
            if m.contains_key("available") && m.contains_key("sha256") {
                let ok = m
                    .get("sha256")
                    .and_then(Value::as_str)
                    .is_some_and(|s| keys.contains(&format!("{prefix}{s}")));
                m.insert("available".into(), Value::Bool(ok));
                return;
            }
            m.values_mut()
                .for_each(|v| mark_availability(v, prefix, keys));
        }
        Value::Array(items) => items
            .iter_mut()
            .for_each(|i| mark_availability(i, prefix, keys)),
        _ => {}
    }
}

pub async fn fetch_verified_blob(
    reference: Option<BlobReference>,
    s: RunScope<'_>,
    digest: &str,
    store: &TrackingStore,
) -> Result<Option<(Vec<u8>, String)>, IndexError> {
    validate_sha256(digest)?;
    let Some(r) = reference else { return Ok(None) };
    let Some(ct) = r.content_type.filter(|c| is_allowed_media_type(c)) else {
        return Ok(None);
    };
    let bad = || IndexError::BlobIntegrity("blob integrity check failed".into());
    if !r
        .bytes
        .is_some_and(|n| n >= 0 && (n as u64) <= MAX_BLOB_BYTES)
    {
        return Err(bad());
    }
    let key = format!("{}/{}/{}", s.0, s.1, blob_key(s.2, digest)?);
    let data = match store.get_bounded(&key, (MAX_BLOB_BYTES as usize) + 1).await {
        Ok(b) => b,
        Err(StoreError::NotFound) => return Ok(None),
        Err(StoreError::SizeLimit) => return Err(bad()),
        Err(err) => return Err(IndexError::Store(err)),
    };
    if (data.len() as u64) > MAX_BLOB_BYTES || sha256_hex(&data) != digest {
        return Err(bad());
    }
    Ok(Some((data, ct)))
}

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

fn parse_segment_bytes(key: String, identity: SegmentIdentity, data: &[u8]) -> PreparedSegment {
    let parsed = if identity.stream == STREAM_SCALARS {
        decode_and_validate_scalar_segment(data).map(PreparedPayload::Scalars)
    } else {
        decode_segment(data)
            .and_then(|raw| validate_records(&identity.stream, raw))
            .map(PreparedPayload::Other)
    };
    match parsed {
        Ok(payload) => PreparedSegment {
            key,
            identity,
            payload,
            error: None,
        },
        Err(_) => PreparedSegment {
            key,
            identity,
            payload: PreparedPayload::Empty,
            error: Some("corrupt or invalid tracking segment"),
        },
    }
}

type LatestKey = (String, String, String, String, i64);
type LatestVal = (i64, i64, i64, i64, String, f64);

#[derive(Default)]
struct BulkScalarAgg {
    run_metrics: HashSet<(String, String, String, String)>,
    latest: HashMap<LatestKey, LatestVal>,
}

impl BulkScalarAgg {
    fn observe(&mut self, id: &SegmentIdentity, ser: &ScalarMetricSeries) {
        self.run_metrics.insert((
            id.org.clone(),
            id.project.clone(),
            id.run.clone(),
            ser.metric.clone(),
        ));
        if let Some((step, line, val)) = ser.latest_finite {
            let k = (
                id.org.clone(),
                id.project.clone(),
                id.run.clone(),
                ser.metric.clone(),
                i64::from(id.name.rank),
            );
            let c = (
                step,
                i64::from(id.name.attempt),
                i64::from(id.name.seq),
                line,
                id.name.writer.clone(),
                val,
            );
            match self.latest.get_mut(&k) {
                Some(p) if (&c.0, &c.1, &c.2, &c.3, &c.4) >= (&p.0, &p.1, &p.2, &p.3, &p.4) => {
                    *p = c
                }
                Some(_) => {}
                None => {
                    self.latest.insert(k, c);
                }
            }
        }
    }

    fn flush(self, db: &Connection) -> Result<(), IndexError> {
        let mut ins_rm = db.prepare_cached(
            "INSERT OR IGNORE INTO run_metrics (org, project, run, metric) VALUES (?1, ?2, ?3, ?4)",
        )?;
        for (o, p, r, m) in self.run_metrics {
            ins_rm.execute(params![o, p, r, m])?;
        }
        let mut ins_ls = db.prepare_cached(
            "INSERT OR REPLACE INTO latest_scalars (org, project, run, metric, rank, step, attempt, seq, line, writer, value) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        )?;
        for ((o, p, r, m, rk), (st, att, seq, ln, wr, v)) in self.latest {
            ins_ls.execute(params![o, p, r, m, rk, st, att, seq, ln, wr, v])?;
        }
        Ok(())
    }
}

fn ensure_axes_keys_column(db: &Connection) -> Result<(), IndexError> {
    let cols = query_vec(db, "PRAGMA table_info(segment_record_stats)", [], |r| {
        r.get::<_, String>(1)
    })?;
    if !cols.iter().any(|c| c == "axes_keys") {
        db.execute_batch("ALTER TABLE segment_record_stats ADD COLUMN axes_keys TEXT;")?;
    }
    Ok(())
}

fn populate_backfills(db: &Connection) -> Result<(), IndexError> {
    let sql = "SELECT c.segment, c.line, c.payload, s.stream FROM content_records c \
        JOIN segments s USING(segment) LEFT JOIN content_summaries q USING(segment, line) WHERE q.segment IS NULL";
    for (seg, ln, payload, st) in query_vec(db, sql, [], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, i64>(1)?,
            r.get::<_, String>(2)?,
            r.get::<_, String>(3)?,
        ))
    })? {
        if let Ok(Value::Object(rec)) = serde_json::from_str::<Value>(&payload) {
            insert_content_summary(db, &seg, ln, &st, &rec)?;
        }
    }
    let ls_check = "SELECT 1 FROM scalars v JOIN segments s USING(segment) WHERE v.value IS NOT NULL \
        AND NOT EXISTS (SELECT 1 FROM latest_scalars ls WHERE ls.org = s.org AND ls.project = s.project AND ls.run = s.run AND ls.metric = v.metric AND ls.rank = s.rank) LIMIT 1";
    if query_opt(db, ls_check, [], |r| r.get::<_, i64>(0))?.is_some() {
        db.execute(
            "INSERT OR REPLACE INTO latest_scalars (org, project, run, metric, rank, step, attempt, seq, line, writer, value)
             SELECT org, project, run, metric, rank, step, attempt, seq, line, writer, value FROM (
                 SELECT s.org, s.project, s.run, v.metric, s.rank, v.step, s.attempt, s.seq, v.line, s.writer, v.value,
                        ROW_NUMBER() OVER (PARTITION BY s.org, s.project, s.run, v.metric, s.rank ORDER BY v.step DESC, s.attempt DESC, s.seq DESC, v.line DESC, s.writer DESC) rn
                 FROM scalars v JOIN segments s USING(segment)
                 WHERE v.value IS NOT NULL AND NOT EXISTS (SELECT 1 FROM latest_scalars ls WHERE ls.org = s.org AND ls.project = s.project AND ls.run = s.run AND ls.metric = v.metric AND ls.rank = s.rank)
             ) WHERE rn = 1",
            [],
        )?;
    }
    let rm_check = "SELECT 1 FROM (SELECT DISTINCT metric, segment FROM scalars) v JOIN segments s USING(segment) \
        WHERE NOT EXISTS (SELECT 1 FROM run_metrics rm WHERE rm.org = s.org AND rm.project = s.project AND rm.run = s.run AND rm.metric = v.metric) LIMIT 1";
    if query_opt(db, rm_check, [], |r| r.get::<_, i64>(0))?.is_some() {
        db.execute(
            "INSERT OR IGNORE INTO run_metrics (org, project, run, metric)
             SELECT DISTINCT s.org, s.project, s.run, v.metric FROM (SELECT DISTINCT metric, segment FROM scalars) v JOIN segments s USING(segment)
             WHERE NOT EXISTS (SELECT 1 FROM run_metrics rm WHERE rm.org = s.org AND rm.project = s.project AND rm.run = s.run AND rm.metric = v.metric)",
            [],
        )?;
    }
    let st_check = "SELECT 1 FROM segments s WHERE s.error IS NULL AND s.stream != 'meta' \
        AND NOT EXISTS (SELECT 1 FROM segment_record_stats st WHERE st.segment = s.segment) \
        AND (EXISTS (SELECT 1 FROM scalar_records r WHERE r.segment = s.segment) \
          OR EXISTS (SELECT 1 FROM histogram_records r WHERE r.segment = s.segment) \
          OR EXISTS (SELECT 1 FROM episode_records r WHERE r.segment = s.segment) \
          OR EXISTS (SELECT 1 FROM content_records r WHERE r.segment = s.segment)) LIMIT 1";
    if query_opt(db, st_check, [], |r| r.get::<_, i64>(0))?.is_some() {
        for tbl in [
            "scalar_records",
            "histogram_records",
            "episode_records",
            "content_records",
        ] {
            let q = format!(
                "INSERT OR IGNORE INTO segment_record_stats (segment, first_t, last_t, first_step, last_step) \
                 SELECT segment, MIN(t), MAX(t), MIN(step), MAX(step) FROM {tbl} GROUP BY segment"
            );
            db.execute(&q, [])?;
        }
    }
    let ax_sql = "SELECT s.segment FROM segments s JOIN segment_record_stats st USING(segment) \
        WHERE s.stream = 'scalars' AND s.error IS NULL AND st.axes_keys IS NULL";
    for seg in query_vec(db, ax_sql, [], |r| r.get::<_, String>(0))? {
        let mut ks = BTreeSet::new();
        for_each_row(
            db,
            "SELECT DISTINCT axes FROM scalar_records WHERE segment = ?1",
            params![&seg],
            |r| {
                if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(&r.get::<_, String>(0)?)
                {
                    ks.extend(m.into_iter().map(|(k, _)| k));
                }
                Ok(())
            },
        )?;
        let json = serde_json::to_string(&ks.into_iter().collect::<Vec<_>>())
            .unwrap_or_else(|_| "[]".into());
        let mut upd =
            db.prepare_cached("UPDATE segment_record_stats SET axes_keys = ?2 WHERE segment = ?1")?;
        upd.execute(params![&seg, &json])?;
    }
    Ok(())
}

fn insert_one_segment(
    tx: &Connection,
    seg: PreparedSegment,
    bulk: Option<&mut BulkScalarAgg>,
    ingested: &mut usize,
    errors: &mut usize,
) -> Result<(), IndexError> {
    let mut stmt = tx.prepare_cached(
        "INSERT OR IGNORE INTO segments VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
    )?;
    let id = &seg.identity;
    let p = params![
        &seg.key,
        &id.org,
        &id.project,
        &id.run,
        &id.stream,
        i64::from(id.name.attempt),
        i64::from(id.name.rank),
        &id.name.writer,
        i64::from(id.name.seq),
        seg.error,
    ];
    if stmt.execute(p)? == 0 {
        return Ok(());
    }
    *errors += usize::from(seg.error.is_some());
    match seg.payload {
        PreparedPayload::Empty => {}
        PreparedPayload::Scalars(dec) => {
            insert_scalar_segment(tx, &seg.key, &seg.identity, &dec, bulk)?
        }
        PreparedPayload::Other(recs) => insert_segment_records(tx, &seg.key, &seg.identity, &recs)?,
    }
    *ingested += 1;
    Ok(())
}

fn multi_insert_sql(is_scalars: bool, with_axes: bool, tier: usize) -> &'static str {
    static CACHE: [OnceLock<String>; 16] = [const { OnceLock::new() }; 16];
    let slot = (usize::from(is_scalars) * 2 + usize::from(with_axes)) * 4 + tier;
    CACHE[slot].get_or_init(|| {
        let mut sql = String::from(if is_scalars {
            "INSERT INTO scalars VALUES "
        } else {
            "INSERT INTO scalar_records VALUES "
        });
        let mut p = if is_scalars { 3usize } else { 2usize };
        for r in 0..BATCH_TIERS[tier] {
            if r > 0 {
                sql.push(',');
            }
            let ax = if with_axes {
                format!("?{}", p + if is_scalars { 4 } else { 3 })
            } else {
                "'{}'".into()
            };
            if is_scalars {
                let _ = write!(
                    &mut sql,
                    "(?1,?{},?2,?{},?{},?{},{ax})",
                    p,
                    p + 1,
                    p + 2,
                    p + 3
                );
                p += 4 + usize::from(with_axes);
            } else {
                let _ = write!(&mut sql, "(?1,?{},?{},?{},{ax})", p, p + 1, p + 2);
                p += 3 + usize::from(with_axes);
            }
        }
        sql
    })
}

fn insert_scalar_segment(
    db: &Connection,
    key: &str,
    id: &SegmentIdentity,
    dec: &DecodedScalarSegment,
    bulk: Option<&mut BulkScalarAgg>,
) -> Result<(), IndexError> {
    if dec.records.is_empty() {
        return Ok(());
    }
    let with_axes = !dec.axes_keys.is_empty();
    let mut off = 0usize;
    for (tier, &sz) in BATCH_TIERS.iter().enumerate() {
        if dec.records.len() - off < sz {
            continue;
        }
        let mut stmt = db.prepare_cached(multi_insert_sql(false, with_axes, tier))?;
        stmt.raw_bind_parameter(1, key)?;
        while dec.records.len() - off >= sz {
            let mut p = 2usize;
            for i in 0..sz {
                let rec = &dec.records[off + i];
                stmt.raw_bind_parameter(p, (off + i) as i64)?;
                stmt.raw_bind_parameter(p + 1, rec.step)?;
                stmt.raw_bind_parameter(p + 2, rec.t)?;
                if with_axes {
                    stmt.raw_bind_parameter(p + 3, rec.axes_str())?;
                }
                p += 3 + usize::from(with_axes);
            }
            stmt.raw_execute()?;
            off += sz;
        }
    }

    if !dec.series.is_empty() {
        let mut stmts = [
            db.prepare_cached(multi_insert_sql(true, with_axes, 0))?,
            db.prepare_cached(multi_insert_sql(true, with_axes, 1))?,
            db.prepare_cached(multi_insert_sql(true, with_axes, 2))?,
            db.prepare_cached(multi_insert_sql(true, with_axes, 3))?,
        ];
        for s in &mut stmts {
            s.raw_bind_parameter(1, key)?;
        }
        for ser in &dec.series {
            let mut pts = ser.points.as_slice();
            for (tier, &sz) in BATCH_TIERS.iter().enumerate() {
                if pts.len() < sz {
                    continue;
                }
                let stmt = &mut stmts[tier];
                stmt.raw_bind_parameter(2, ser.metric.as_str())?;
                while pts.len() >= sz {
                    let (chunk, rest) = pts.split_at(sz);
                    let mut p = 3usize;
                    for &(line_u32, val_opt) in chunk {
                        let rec = &dec.records[line_u32 as usize];
                        stmt.raw_bind_parameter(p, i64::from(line_u32))?;
                        stmt.raw_bind_parameter(p + 1, rec.step)?;
                        stmt.raw_bind_parameter(p + 2, rec.t)?;
                        stmt.raw_bind_parameter(p + 3, val_opt)?;
                        if with_axes {
                            stmt.raw_bind_parameter(p + 4, rec.axes_str())?;
                        }
                        p += 4 + usize::from(with_axes);
                    }
                    stmt.raw_execute()?;
                    pts = rest;
                }
            }
        }
        if let Some(agg) = bulk {
            for ser in &dec.series {
                agg.observe(id, ser);
            }
        } else {
            let mut ins_rm = db.prepare_cached("INSERT OR IGNORE INTO run_metrics (org, project, run, metric) VALUES (?1, ?2, ?3, ?4)")?;
            let mut ins_ls = db.prepare_cached(
                "INSERT INTO latest_scalars (org, project, run, metric, rank, step, attempt, seq, line, writer, value) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11) \
                 ON CONFLICT(org, project, run, metric, rank) DO UPDATE SET \
                     step = excluded.step, attempt = excluded.attempt, seq = excluded.seq, \
                     line = excluded.line, writer = excluded.writer, value = excluded.value \
                 WHERE (excluded.step, excluded.attempt, excluded.seq, excluded.line, excluded.writer) \
                     >= (latest_scalars.step, latest_scalars.attempt, latest_scalars.seq, latest_scalars.line, latest_scalars.writer)",
            )?;
            let rk = i64::from(id.name.rank);
            let att = i64::from(id.name.attempt);
            let seq = i64::from(id.name.seq);
            for ser in &dec.series {
                ins_rm.execute(params![&id.org, &id.project, &id.run, ser.metric.as_str()])?;
                if let Some((step, line, val)) = ser.latest_finite {
                    let p = params![
                        &id.org,
                        &id.project,
                        &id.run,
                        ser.metric.as_str(),
                        rk,
                        step,
                        att,
                        seq,
                        line,
                        &id.name.writer,
                        val
                    ];
                    ins_ls.execute(p)?;
                }
            }
        }
    }

    let axes_json = if with_axes {
        serde_json::to_string(&dec.axes_keys).unwrap_or_else(|_| "[]".into())
    } else {
        "[]".into()
    };
    let mut st = db.prepare_cached("INSERT OR REPLACE INTO segment_record_stats (segment, first_t, last_t, first_step, last_step, axes_keys) VALUES (?1, ?2, ?3, ?4, ?5, ?6)")?;
    st.execute(params![
        key,
        dec.min_t,
        dec.max_t,
        dec.min_step,
        dec.max_step,
        &axes_json
    ])?;
    Ok(())
}

fn insert_segment_records(
    db: &Connection,
    key: &str,
    id: &SegmentIdentity,
    recs: &[ValidatedRecord],
) -> Result<(), IndexError> {
    if recs.is_empty() {
        return Ok(());
    }
    let mut min_t = None;
    let mut max_t = None;
    let mut min_step = None;
    let mut max_step = None;
    let mut has_stats = false;
    let mut track = |t: f64, step: Option<i64>| {
        has_stats = true;
        min_t = Some(min_t.map_or(t, |c: f64| c.min(t)));
        max_t = Some(max_t.map_or(t, |c: f64| c.max(t)));
        if let Some(s) = step {
            min_step = Some(min_step.map_or(s, |c: i64| c.min(s)));
            max_step = Some(max_step.map_or(s, |c: i64| c.max(s)));
        }
    };
    for (line, rec) in recs.iter().enumerate() {
        let ln = line as i64;
        match rec {
            ValidatedRecord::Meta {
                t,
                op,
                payload_json,
            } => {
                db.prepare_cached("INSERT INTO metadata VALUES (?1, ?2, ?3, ?4, ?5)")?
                    .execute(params![key, ln, t, op, payload_json])?;
            }
            ValidatedRecord::Histogram {
                key: mk,
                step,
                t,
                axes_json,
                payload_json,
            } => {
                track(*t, Some(*step));
                let sql = "INSERT INTO histogram_records VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)";
                db.prepare_cached(sql)?.execute(params![
                    key,
                    ln,
                    mk,
                    step,
                    t,
                    axes_json,
                    payload_json
                ])?;
            }
            ValidatedRecord::Episode {
                step,
                t,
                axes_json,
                payload_json,
            } => {
                track(*t, *step);
                let sql = "INSERT INTO episode_records VALUES (?1, ?2, ?3, ?4, ?5, ?6)";
                db.prepare_cached(sql)?.execute(params![
                    key,
                    ln,
                    step,
                    t,
                    axes_json,
                    payload_json
                ])?;
            }
            ValidatedRecord::Content {
                step,
                t,
                record,
                payload_json,
            } => {
                track(*t, *step);
                db.prepare_cached("INSERT INTO content_records VALUES (?1, ?2, ?3, ?4, ?5)")?
                    .execute(params![key, ln, step, t, payload_json])?;
                insert_content_summary(db, key, ln, &id.stream, record)?;
            }
        }
    }
    if has_stats {
        let sql = "INSERT OR REPLACE INTO segment_record_stats (segment, first_t, last_t, first_step, last_step) VALUES (?1, ?2, ?3, ?4, ?5)";
        db.prepare_cached(sql)?
            .execute(params![key, min_t, max_t, min_step, max_step])?;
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
        STREAM_TABLES => record
            .get("rows")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_array)
            .flatten()
            .filter(|c| c.is_object())
            .cloned()
            .collect(),
        _ => Vec::new(),
    }
}

fn insert_content_summary(
    db: &Connection,
    seg: &str,
    line: i64,
    stream: &str,
    record: &Map<String, Value>,
) -> Result<(), IndexError> {
    let mut summary = match stream {
        STREAM_COMPLETIONS => {
            let mut s = completion_summary(record, "", 0, 0, false);
            let resps = record
                .get("responses")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_object);
            let stats: Vec<Value> = resps.map(|obj| {
                let f = |k: &str| obj.get(k).cloned().unwrap_or(Value::Null);
                json!({ "reward": f("reward"), "rewards": f("rewards"), "tokens": f("tokens"), "truncated": f("truncated") })
            }).collect();
            s.insert("_stats".into(), Value::Array(stats));
            s
        }
        STREAM_ROLLOUTS => {
            let mut s: Map<String, Value> = record
                .iter()
                .filter(|(k, _)| !matches!(k.as_str(), "tracks" | "actions"))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let mut tn: Vec<String> = record
                .get("tracks")
                .and_then(Value::as_object)
                .map(|m| m.keys().cloned().collect())
                .unwrap_or_default();
            tn.sort();
            s.insert("track_names".into(), json!(tn));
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
    db.prepare_cached("INSERT INTO content_summaries VALUES (?1, ?2, ?3)")?
        .execute(params![seg, line, json])?;
    Ok(())
}

fn run_exists(db: &Connection, s: RunScope<'_>) -> Result<bool, IndexError> {
    let sql = "SELECT 1 FROM segments WHERE org = ?1 AND project = ?2 AND run = ?3 LIMIT 1";
    Ok(query_opt(db, sql, params![s.0, s.1, s.2], |r| r.get::<_, i64>(0))?.is_some())
}

#[derive(Clone, Debug, PartialEq)]
struct MetaOrder(i64, f64, i64, i64, i64, String);

impl MetaOrder {
    fn cmp_order(&self, o: &Self) -> Ordering {
        self.0
            .cmp(&o.0)
            .then_with(|| self.1.total_cmp(&o.1))
            .then_with(|| (self.2, self.3, self.4, &self.5).cmp(&(o.2, o.3, o.4, &o.5)))
    }
}

struct RunIdentityState {
    name: Value,
    group: Value,
    tags: Value,
    workload_id: Option<String>,
    workload_conflict: bool,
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
            workload_conflict: false,
            owner: None,
            visibility: "team".to_owned(),
            experiment: None,
            orders: HashMap::new(),
        }
    }

    fn apply_start(&mut self, rec: &Map<String, Value>, ord: &MetaOrder) {
        let ok = |m: &HashMap<&'static str, MetaOrder>, k: &'static str, w: Ordering| {
            m.get(k).is_none_or(|prev| ord.cmp_order(prev) == w)
        };
        // Run-wide aggregates belong to the first logical start, including
        // an unscoped start whose workload lookup falls back to the run ID.
        let workload_id = rec.get("workload_id").and_then(Value::as_str);
        if self.orders.contains_key("workload_id") && self.workload_id.as_deref() != workload_id {
            self.workload_conflict = true;
        }
        if ok(&self.orders, "workload_id", Ordering::Less) {
            self.workload_id = workload_id.map(str::to_owned);
            self.orders.insert("workload_id", ord.clone());
        }
        for (k, w, dst) in [
            ("owner", Ordering::Less, &mut self.owner),
            ("experiment", Ordering::Greater, &mut self.experiment),
        ] {
            if let Some(Value::String(s)) = rec.get(k) {
                if ok(&self.orders, k, w) {
                    *dst = Some(s.clone());
                    self.orders.insert(k, ord.clone());
                }
            }
        }
        if let Some(Value::String(s)) = rec.get("visibility") {
            if ok(&self.orders, "visibility", Ordering::Less) {
                self.visibility = s.clone();
                self.orders.insert("visibility", ord.clone());
            }
        }
        for (k, dst) in [
            ("name", &mut self.name),
            ("group", &mut self.group),
            ("tags", &mut self.tags),
        ] {
            if let Some(v) = rec.get(k) {
                if ok(&self.orders, k, Ordering::Greater) {
                    *dst = v.clone();
                    self.orders.insert(k, ord.clone());
                }
            }
        }
    }
}

#[derive(Default)]
struct RunSegments {
    attempts: BTreeSet<i64>,
    scalar_writers: HashSet<(i64, i64, String)>,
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
impl MetaRow {
    fn writer_id(&self) -> (i64, i64, String) {
        (self.attempt, self.rank, self.writer.clone())
    }

    fn from_row(r: &Row<'_>, o: usize) -> rusqlite::Result<Self> {
        Ok(Self {
            t: r.get(o)?,
            line: r.get(o + 1)?,
            op: r.get(o + 2)?,
            payload: r.get(o + 3)?,
            attempt: r.get(o + 4)?,
            rank: r.get(o + 5)?,
            writer: r.get(o + 6)?,
            seq: r.get(o + 7)?,
        })
    }
}

struct RecordStatRow {
    attempt: i64,
    first_t: Option<f64>,
    last_t: Option<f64>,
    first_step: Option<i64>,
    last_step: Option<i64>,
}
impl RecordStatRow {
    fn from_row(r: &Row<'_>, o: usize) -> rusqlite::Result<Self> {
        Ok(Self {
            attempt: r.get(o)?,
            first_t: r.get(o + 1)?,
            last_t: r.get(o + 2)?,
            first_step: r.get(o + 3)?,
            last_step: r.get(o + 4)?,
        })
    }
}

struct BuiltRunSummary {
    summary_map: Map<String, Value>,
    workload_id: Option<String>,
    status: String,
    updated_at: Option<f64>,
    attempt_list: Vec<Value>,
    config: Map<String, Value>,
    writer_stats: HashMap<(i64, i64, String), Map<String, Value>>,
}

#[derive(Default)]
struct AttemptEntry {
    attempt: i64,
    first_step: Option<i64>,
    last_step: Option<i64>,
    status: Option<String>,
    min_t: Option<f64>,
    max_t: Option<f64>,
}

impl AttemptEntry {
    fn observe_time(&mut self, t: f64) {
        update_f64_min(&mut self.min_t, t);
        update_f64_max(&mut self.max_t, t);
    }
}

fn build_run_summary(
    s: RunScope<'_>,
    segments: RunSegments,
    meta: &[MetaRow],
    scalar_stats: &[RecordStatRow],
    keys_count: i64,
    latest_rows: &[(String, f64)],
    now: f64,
) -> Result<BuiltRunSummary, IndexError> {
    let mut attempts: BTreeMap<i64, AttemptEntry> = BTreeMap::new();
    for a in segments.attempts {
        attempts.entry(a).or_insert_with(|| AttemptEntry {
            attempt: a,
            ..Default::default()
        });
    }
    for row in scalar_stats {
        let e = attempts.entry(row.attempt).or_insert_with(|| AttemptEntry {
            attempt: row.attempt,
            ..Default::default()
        });
        if let Some(ft) = row.first_t {
            e.observe_time(ft);
        }
        if let Some(lt) = row.last_t {
            e.observe_time(lt);
        }
        e.first_step = row.first_step;
        e.last_step = row.last_step;
    }

    let mut config = Map::new();
    let mut summary = Map::new();
    let mut cfg_ord: Option<MetaOrder> = None;
    let mut id = RunIdentityState::new(s.2);
    let mut wstats = HashMap::new();
    // Collect evidence before applying starts: a writer may start after its data arrives.
    let mut unbound = segments.scalar_writers;
    unbound.extend(
        meta.iter()
            .filter(|row| matches!(row.op.as_str(), "summary" | "finish" | "config"))
            .map(MetaRow::writer_id),
    );
    for row in meta {
        let rec = serde_json::from_str::<Map<String, Value>>(&row.payload)
            .map_err(|err| IndexError::Db(err.to_string()))?;
        if let Some(e) = attempts.get_mut(&row.attempt) {
            e.observe_time(row.t);
        }
        let ord = MetaOrder(
            row.attempt,
            row.t,
            row.seq,
            row.line,
            row.rank,
            row.writer.clone(),
        );
        match row.op.as_str() {
            "start" => {
                unbound.remove(&row.writer_id());
                id.apply_start(&rec, &ord);
            }
            "config"
                if cfg_ord
                    .as_ref()
                    .is_none_or(|p| ord.cmp_order(p) == Ordering::Greater) =>
            {
                if let Some(Value::Object(c)) = rec.get("config") {
                    config = c.clone();
                    cfg_ord = Some(ord);
                }
            }
            "summary" => {
                if let Some(Value::Object(m)) = rec.get("summary") {
                    summary.extend(m.iter().map(|(k, v)| (k.clone(), v.clone())));
                }
            }
            "finish" => {
                if let Some(st) = rec.get("status").and_then(Value::as_str) {
                    if let Some(e) = attempts.get_mut(&row.attempt) {
                        e.status = Some(st.to_owned());
                    }
                }
                if let Some(Value::Object(m)) = rec.get("summary") {
                    summary.extend(m.iter().map(|(k, v)| (k.clone(), v.clone())));
                }
            }
            "stats" => {
                wstats.insert(row.writer_id(), rec);
            }
            _ => {}
        }
    }

    let mut started_at = None;
    let mut updated_at = None;
    let mut last_step: Option<i64> = None;
    let mut attempt_list = Vec::with_capacity(attempts.len());
    for e in attempts.values() {
        if let Some(t) = e.min_t {
            update_f64_min(&mut started_at, t);
        }
        if let Some(t) = e.max_t {
            update_f64_max(&mut updated_at, t);
        }
        if let Some(ls) = e.last_step {
            last_step = Some(last_step.map_or(ls, |c| c.max(ls)));
        }
        attempt_list.push(json!({
            "attempt": e.attempt, "started_at": opt_f64_value(e.min_t),
            "first_step": e.first_step, "last_step": e.last_step, "status": e.status,
        }));
    }

    let status = attempts.values().next_back().map_or_else(
        || "unknown".to_owned(),
        |e| {
            e.status.clone().unwrap_or_else(|| {
                if e.max_t
                    .is_some_and(|lt| (0.0..=300.0).contains(&(now - lt)))
                {
                    "running".into()
                } else {
                    "unknown".into()
                }
            })
        },
    );
    let duration_s = started_at.zip(updated_at).map(|(a, b)| round_3(b - a));
    let latest_metrics: Map<String, Value> = latest_rows
        .iter()
        .map(|(m, v)| (m.clone(), f64_value(*v)))
        .collect();
    let mut summary_map = match json!({
        "run_id": s.2, "org_id": s.0, "project_id": s.1,
        "name": id.name, "group": id.group, "tags": id.tags,
        "workload_id": id.workload_id, "owner": id.owner, "visibility": id.visibility, "experiment": id.experiment,
        "status": status, "attempts": attempts.len(),
        "started_at": opt_f64_value(started_at), "updated_at": opt_f64_value(updated_at), "duration_s": opt_f64_value(duration_s),
        "last_step": last_step, "keys_count": keys_count, "summary": summary, "latest_metrics": latest_metrics,
    }) {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    if id.workload_conflict || !unbound.is_empty() {
        summary_map.insert("workload_conflict".into(), Value::Bool(true));
    }
    Ok(BuiltRunSummary {
        summary_map,
        workload_id: id.workload_id,
        status,
        updated_at,
        attempt_list,
        config,
        writer_stats: wstats,
    })
}

fn query_one_series(
    db: &Connection,
    s: RunScope<'_>,
    key: &str,
    x: &str,
    points: usize,
    rank_opt: Option<i64>,
    include_replayed: bool,
) -> Result<Value, IndexError> {
    let rank: i64 = match rank_opt {
        Some(r) => r,
        None => {
            let p = params![s.0, s.1, s.2, key];
            let q1 = "SELECT MIN(rank) FROM latest_scalars WHERE org = ?1 AND project = ?2 AND run = ?3 AND metric = ?4";
            let q2 = "SELECT MIN(rank) FROM scalars JOIN segments USING(segment) WHERE org = ?1 AND project = ?2 AND run = ?3 AND metric = ?4";
            match query_opt(db, q1, p, |r| r.get(0))?.flatten() {
                Some(r) => r,
                None => query_opt(db, q2, p, |r| r.get(0))?.flatten().unwrap_or(0),
            }
        }
    };

    let mut segs = Vec::new();
    let mut distinct_att = BTreeSet::new();
    let sql = "SELECT segment, attempt FROM segments \
        WHERE org = ?1 AND project = ?2 AND run = ?3 AND stream = 'scalars' AND rank = ?4 AND error IS NULL \
        ORDER BY attempt, seq, writer";
    for_each_row(db, sql, params![s.0, s.1, s.2, rank], |r| {
        let att: i64 = r.get(1)?;
        distinct_att.insert(att);
        segs.push((r.get::<_, String>(0)?, att));
        Ok(())
    })?;

    let need_axes = x != "step" && x != "time";
    let (values, boundaries, replayed) = if distinct_att.len() == 1 && !need_axes {
        let single_att = *distinct_att.iter().next().unwrap();
        let x_is_step = x == "step";
        let mut vals = Vec::with_capacity(segs.len().saturating_mul(512));
        let mut mono = true;
        let mut prev_step: Option<i64> = None;
        let sql = if x_is_step {
            "SELECT step, value FROM scalars WHERE segment = ?1 AND metric = ?2"
        } else {
            "SELECT step, value, t FROM scalars WHERE segment = ?1 AND metric = ?2"
        };
        let mut stmt = db.prepare_cached(sql)?;
        for (seg, _) in &segs {
            let mut rows = stmt.query(params![seg, key])?;
            while let Some(row) = rows.next()? {
                let step: i64 = row.get(0)?;
                if prev_step.is_some_and(|ps| step <= ps) {
                    mono = false;
                    break;
                }
                prev_step = Some(step);
                let ax = if x_is_step {
                    AxisValue::Int(step)
                } else {
                    AxisValue::Float(row.get(2)?)
                };
                vals.push((ax, row.get(1)?));
            }
            if !mono {
                break;
            }
        }
        if mono {
            let b = vals
                .first()
                .map(|&(fx, _)| vec![json!({ "attempt": single_att, "first_x": fx.to_json() })])
                .unwrap_or_default();
            (vals, b, Vec::new())
        } else {
            query_one_series_general(db, &segs, key, x, include_replayed)?
        }
    } else {
        query_one_series_general(db, &segs, key, x, include_replayed)?
    };

    let n = values.len();
    let downsampled = n > points;
    let mut nonfinite = 0usize;
    let buckets: Vec<Value> = if !downsampled {
        values
            .iter()
            .map(|&(ax, val)| {
                nonfinite += usize::from(val.is_none());
                let v = opt_f64_value(val);
                Value::Array(vec![ax.to_json(), v.clone(), v.clone(), v])
            })
            .collect()
    } else {
        let mut out = Vec::with_capacity(points);
        let mut finite = Vec::with_capacity(n / points + 2);
        for i in 0..points {
            let bucket = &values[i * n / points..(i + 1) * n / points];
            finite.clear();
            let (mut mn, mut mx) = (None, None);
            for &(_, v) in bucket {
                match v {
                    Some(fv) => {
                        finite.push(fv);
                        update_f64_min(&mut mn, fv);
                        update_f64_max(&mut mx, fv);
                    }
                    None => nonfinite += 1,
                }
            }
            let row = vec![
                bucket[0].0.to_json(),
                opt_f64_value(aggregates::mean(&finite)),
                opt_f64_value(mn),
                opt_f64_value(mx),
            ];
            out.push(Value::Array(row));
        }
        out
    };
    Ok(json!({
        "key": key, "rank": rank, "points": buckets, "downsampled": downsampled,
        "total": n, "nonfinite": nonfinite, "attempts": boundaries, "replayed": replayed,
    }))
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
    struct Pt {
        step: i64,
        t: f64,
        val: Option<f64>,
        axes: Option<String>,
        att: i64,
        ord: (usize, i64),
    }

    let need_axes = x != "step" && x != "time";
    let mut per_att: BTreeMap<i64, BTreeMap<i64, Pt>> = BTreeMap::new();
    let sql = if need_axes {
        "SELECT step, t, value, line, axes FROM scalars WHERE segment = ?1 AND metric = ?2"
    } else {
        "SELECT step, t, value, line FROM scalars WHERE segment = ?1 AND metric = ?2"
    };
    let mut stmt = db.prepare_cached(sql)?;
    for (seg_idx, (seg, att)) in segs.iter().enumerate() {
        let by_step = per_att.entry(*att).or_default();
        let mut rows = stmt.query(params![seg, key])?;
        while let Some(r) = rows.next()? {
            let step: i64 = r.get(0)?;
            let ord = (seg_idx, r.get::<_, i64>(3)?);
            if by_step.get(&step).is_none_or(|p| ord >= p.ord) {
                let axes = if need_axes { Some(r.get(4)?) } else { None };
                by_step.insert(
                    step,
                    Pt {
                        step,
                        t: r.get(1)?,
                        val: r.get(2)?,
                        axes,
                        att: *att,
                        ord,
                    },
                );
            }
        }
    }

    let mut display: BTreeMap<i64, Pt> = BTreeMap::new();
    for by_step in per_att.values() {
        for (&step, pt) in by_step {
            display.insert(step, pt.clone());
        }
    }
    let x_val = |pt: &Pt| match x {
        "step" => Some(AxisValue::Int(pt.step)),
        "time" => Some(AxisValue::Float(pt.t)),
        _ => serde_json::from_str::<Map<String, Value>>(pt.axes.as_deref()?)
            .ok()?
            .get(x)
            .and_then(Value::as_f64)
            .map(AxisValue::Float),
    };
    let values = display
        .values()
        .filter_map(|pt| x_val(pt).map(|ax| (ax, pt.val)))
        .collect();
    let mut bounds = Vec::new();
    let mut replayed = Vec::new();
    for (&att, by_step) in &per_att {
        let mut first_x = None;
        let mut old = Vec::new();
        for pt in by_step.values() {
            let Some(ax) = x_val(pt) else { continue };
            first_x.get_or_insert(ax);
            if include_replayed && display.get(&pt.step).is_some_and(|w| w.att > att) {
                old.push(Value::Array(vec![ax.to_json(), opt_f64_value(pt.val)]));
            }
        }
        if let Some(fx) = first_x {
            bounds.push(json!({ "attempt": att, "first_x": fx.to_json() }));
        }
        if include_replayed && !old.is_empty() {
            replayed.push(json!({ "attempt": att, "points": old }));
        }
    }
    Ok((values, bounds, replayed))
}

fn load_episode_rows(db: &Connection, s: RunScope<'_>) -> Result<Vec<EpisodeRow>, IndexError> {
    let p = params![s.0, s.1, s.2];
    let mut later = HashMap::new();
    let mut frontier: Option<i64> = None;
    let f_sql = "SELECT s.attempt, MIN(r.step) FROM (SELECT segment, step FROM episode_records UNION ALL SELECT segment, step FROM content_records) r \
        JOIN segments s USING(segment) WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3 GROUP BY s.attempt ORDER BY s.attempt DESC";
    for_each_row(db, f_sql, p, |r| {
        let att: i64 = r.get(0)?;
        let cur: Option<i64> = r.get(1)?;
        later.insert(att, frontier);
        if let Some(c) = cur {
            frontier = Some(frontier.map_or(c, |f| f.min(c)));
        }
        Ok(())
    })?;
    let mut out = Vec::new();
    let e_sql = "SELECT e.payload, e.step, e.line, s.attempt, s.rank, s.writer, s.seq FROM episode_records e \
        JOIN segments s USING(segment) WHERE s.org = ?1 AND s.project = ?2 AND s.run = ?3 \
        ORDER BY s.attempt, s.seq, e.line, s.writer, s.rank";
    for_each_row(db, e_sql, p, |r| {
        let payload: String = r.get(0)?;
        let step: Option<i64> = r.get(1)?;
        let att: i64 = r.get(3)?;
        let rep =
            matches!((step, later.get(&att).copied().flatten()), (Some(st), Some(fr)) if st >= fr);
        if let Some(ep) = EpisodeRow::from_json_row(
            &payload,
            att,
            r.get(4)?,
            r.get(5)?,
            r.get(6)?,
            r.get(2)?,
            rep,
        ) {
            out.push(ep);
        }
        Ok(())
    })?;
    Ok(out)
}

fn validate_episode_filters(
    kind: Option<&str>,
    actor: Option<&str>,
    env: Option<&str>,
) -> Result<(), IndexError> {
    ensure(
        kind.is_none_or(|k| matches!(k, "train" | "eval")),
        "invalid episode kind",
    )?;
    ensure(
        actor.is_none_or(|a| a.chars().count() <= 64),
        "invalid actor",
    )?;
    ensure(env.is_none_or(|e| e.chars().count() <= 128), "invalid env")
}

struct ParsedRichId {
    attempt: i64,
    rank: i64,
    writer: String,
    seq: i64,
    line: Option<i64>,
}

pub fn validate_rich_id(value: &str) -> Result<(), IndexError> {
    parse_rich_id(value).map(|_| ())
}

fn parse_rich_id(value: &str) -> Result<ParsedRichId, IndexError> {
    let invalid = || IndexError::Validation("invalid tracking record id".into());
    let parts: Vec<&str> = value.split('-').collect();
    if parts.len() != 5 {
        return Err(invalid());
    }
    let att_s = parts[0].strip_prefix('a').ok_or_else(invalid)?;
    let rk_s = parts[1].strip_prefix('r').ok_or_else(invalid)?;
    let writer = parts[2];
    let seq_s = parts[3];
    let line_s = parts[4];
    if [att_s, rk_s, seq_s, line_s]
        .iter()
        .any(|s| s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()))
    {
        return Err(invalid());
    }
    let att = att_s.parse().map_err(|_| invalid())?;
    let rk = rk_s.parse().map_err(|_| invalid())?;
    let seq = seq_s.parse().map_err(|_| invalid())?;
    let name = SegmentName::new(att, rk, writer.to_owned(), seq)?;
    let line_bi = crate::bigint::BigInt::parse_json_int(line_s).ok_or_else(invalid)?;
    let canon = format!(
        "a{}-r{}-{}-{}-{}",
        name.attempt, name.rank, name.writer, name.seq, line_bi
    );
    ensure(value == canon, "non-canonical tracking record id")?;
    Ok(ParsedRichId {
        attempt: i64::from(name.attempt),
        rank: i64::from(name.rank),
        writer: name.writer,
        seq: i64::from(name.seq),
        line: line_bi.to_i64(),
    })
}

fn decode_rich_row(r: &Row<'_>) -> Result<Map<String, Value>, rusqlite::Error> {
    let payload: String = r.get(0)?;
    let att: i64 = r.get(1)?;
    let rk: i64 = r.get(2)?;
    let wr: String = r.get(3)?;
    let seq: i64 = r.get(4)?;
    let ln: i64 = r.get(5)?;
    let rep: i64 = r.get(6)?;
    let mut m: Map<String, Value> = serde_json::from_str(&payload).unwrap_or_default();
    m.insert("attempt".into(), Value::Number(Number::from(att)));
    m.insert("rank".into(), Value::Number(Number::from(rk)));
    m.insert(
        "id".into(),
        Value::String(format!("a{att}-r{rk}-{wr}-{seq}-{ln}")),
    );
    m.insert("writer".into(), Value::String(wr));
    m.insert("seq".into(), Value::Number(Number::from(seq)));
    m.insert("line".into(), Value::Number(Number::from(ln)));
    m.insert("replayed".into(), Value::Bool(rep != 0));
    Ok(m)
}

fn fetch_rich_detail(
    db: &Connection,
    s: RunScope<'_>,
    stream: &str,
    p: &ParsedRichId,
) -> Result<Option<Map<String, Value>>, IndexError> {
    let Some(line) = p.line else { return Ok(None) };
    let qp = params![s.0, s.1, s.2, stream, p.attempt, p.rank, &p.writer, p.seq, line];
    query_opt(db, rich_detail_sql(), qp, decode_rich_row)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::encode_segment;
    use crate::store::LocalTrackingStore;
    use serde_json::json;

    impl ReadPool {
        fn stats(&self) -> (usize, usize) {
            let guard = self.state.lock().unwrap();
            (guard.idle.len(), guard.checked_out)
        }
    }

    #[test]
    fn wal_commit_cannot_split_sample_revision_rows_and_access() {
        let dir =
            std::env::temp_dir().join(format!("eyvan-tracker-snapshot-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let index = TrackingIndex::open_with_pool_size(dir.join("index.sqlite3"), 1).unwrap();
        let scope = RunScope("org", "project", "run");
        let write = |sql| index.writer.lock().unwrap().execute_batch(sql).unwrap();
        write(
            "INSERT INTO segments VALUES ('b','org','project','run','scalars',1,0,'w',1,NULL);
             INSERT INTO scalars VALUES ('b',0,'loss',2,2.0,0.5,'{}');",
        );

        let (page, access) = index
            .with_run_access(scope, |snapshot| {
                let revision = snapshot.sample_revision()?;
                assert_eq!(revision, sha256_hex(b"b\n"));
                // Commit on the other connection after pinning the WAL snapshot. A
                // fresh page would now start with 'a' and have private access.
                write(
                    r#"BEGIN;
                       INSERT INTO segments VALUES
                         ('a','org','project','run','scalars',1,0,'w',0,NULL),
                         ('m','org','project','run','meta',1,0,'w',0,NULL);
                       INSERT INTO scalars VALUES ('a',0,'loss',1,1.0,0.75,'{}');
                       INSERT INTO metadata VALUES
                         ('m',0,0,'start','{"visibility":"private","owner":"alice"}');
                       COMMIT;"#,
                );
                snapshot.samples("loss", 1, 0)
            })
            .unwrap()
            .unwrap();
        assert_eq!(page["revision"], sha256_hex(b"b\n"));
        assert_eq!(page["samples"], json!([[1, 0, 2, 2.0, 0.5]]));
        assert_eq!(page["has_more"], false);
        assert_eq!(access.visibility, "team");
        assert_eq!(access.owner, None);

        let next = index.samples(scope, "loss", 1, 0).unwrap().unwrap();
        assert_eq!(next["revision"], sha256_hex(b"a\nb\n"));
        assert_eq!(next["samples"], json!([[1, 0, 1, 1.0, 0.75]]));
        assert_eq!(next["has_more"], true);
        let access = index.run_access_metadata(scope).unwrap().unwrap();
        assert_eq!(access.visibility, "private");
        assert_eq!(access.owner.as_deref(), Some("alice"));
        drop(index);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn samples_page_raw_lines_and_revision_within_run_scope() {
        let index = TrackingIndex::open(":memory:").unwrap();
        let scope = RunScope("org", "project", "run");
        let fixture = "INSERT INTO segments VALUES
                ('b','org','project','run','scalars',2,0,'w',0,NULL),
                ('Z','org','project','run','scalars',1,3,'w',0,NULL),
                ('a','org','project','run','scalars',1,4,'w',0,NULL),
                ('bad','org','project','run','scalars',1,0,'w',1,'bad'),
                ('meta','org','project','run','meta',1,0,'w',0,NULL),
                ('org2','other','project','run','scalars',1,0,'w',0,NULL),
                ('proj2','org','other','run','scalars',1,0,'w',0,NULL),
                ('run2','org','project','other','scalars',1,0,'w',0,NULL);
             INSERT INTO scalars VALUES
                ('Z',1,'loss',7,9.0,NULL,'{}'), ('Z',0,'loss',7,10.25,0.125,'{}'),
                ('Z',0,'acc',7,10.25,1,'{}'), ('a',0,'loss',7,8.0,2.5,'{}'),
                ('b',0,'loss',1,3.0,0.5,'{}');
             INSERT INTO scalars SELECT segment,0,'loss',0,0,999,'{}' FROM segments
                WHERE segment NOT IN ('Z','a','b');";
        index.writer.lock().unwrap().execute_batch(fixture).unwrap();
        let page = |offset| index.samples(scope, "loss", 2, offset).unwrap().unwrap();
        // SHA-256 of b"Z\na\nb\n", including the final newline.
        let revision = "056ca2d5c976245e6600bb7b71a5988f2ab67969b7ac64b05ccac3cbab5f09ef";
        assert_eq!(
            page(0),
            json!({"run_id":"run", "key":"loss", "offset":0, "has_more":true,
                "samples":[[1,3,7,10.25,0.125],[1,3,7,9.0,null]], "revision":revision})
        );
        assert_eq!(
            page(2),
            json!({"run_id":"run", "key":"loss", "offset":2, "has_more":false,
                "samples":[[1,4,7,8.0,2.5],[2,0,1,3.0,0.5]], "revision":revision})
        );
        let end = page(9_007_199_254_740_991);
        assert_eq!(end["samples"], json!([]));
        assert_eq!(end["has_more"], false);
        assert_eq!(end["revision"], revision);
        // Even a new segment without the requested metric invalidates the cursor.
        let add = "INSERT INTO segments VALUES ('c','org','project','run','scalars',2,0,'w',1,NULL);
                   INSERT INTO scalars VALUES ('c',0,'acc',1,12.0,0.9,'{}');";
        index.writer.lock().unwrap().execute_batch(add).unwrap();
        assert_eq!(page(0)["revision"], sha256_hex(b"Z\na\nb\nc\n"));
    }

    #[test]
    fn workload_conflict_checks_each_contributor_in_its_own_run() {
        let index = TrackingIndex::open(":memory:").unwrap();
        let fixture = r#"INSERT INTO segments VALUES
            ('scalar','org','project','scalar','scalars',1,0,'w',0,NULL),
            ('summary','org','project','summary','meta',1,0,'w',0,NULL),
            ('config','org','project','config','meta',1,0,'w',0,NULL),
            ('finish','org','project','finish','meta',1,0,'w',0,NULL),
            ('different-attempt','org','project','summary','meta',2,0,'w',0,NULL),
            ('different-rank','org','project','config','meta',1,1,'w',0,NULL),
            ('different-writer','org','project','finish','meta',1,0,'x',0,NULL),
            ('start','org','project','clean','meta',1,0,'w',0,NULL),
            ('good','org','project','clean','scalars',1,0,'w',1,NULL),
            ('bad','org','project','clean','scalars',1,0,'x',0,'bad'),
            ('episode','org','project','clean','episodes',1,1,'w',0,NULL),
            ('stats','org','project','clean','meta',2,0,'w',0,NULL);
            INSERT INTO metadata VALUES
            ('summary',0,2,'summary','{"summary":{"score":1}}'),
            ('config',0,2,'config','{"config":{"lr":1}}'),
            ('finish',0,2,'finish','{"status":"finished"}'),
            ('stats',0,2,'stats','{"records":1,"spilled":0,"dropped":{}}');
            INSERT INTO metadata SELECT segment,0,1,'start','{"workload_id":"job"}'
            FROM segments WHERE segment LIKE 'different-%' OR segment = 'start';"#;
        index.writer.lock().unwrap().execute_batch(fixture).unwrap();
        let runs = index.list_runs("org", "project", None, 10, None).unwrap();
        assert_eq!(runs.len(), 5);
        for row in runs {
            let run = row["run_id"].as_str().unwrap();
            let detail = index
                .run_detail(RunScope("org", "project", run))
                .unwrap()
                .unwrap();
            for view in [&row, &detail] {
                if run == "clean" {
                    assert!(view.get("workload_conflict").is_none());
                } else {
                    assert_eq!(view["workload_conflict"], true, "{run}");
                }
            }
            match run {
                "summary" => assert_eq!(detail["summary"]["score"], 1),
                "config" => assert_eq!(detail["config"]["lr"], 1),
                "finish" => assert_eq!(detail["status"], "finished"),
                _ => {}
            }
        }
    }

    #[test]
    fn workload_binding_follows_first_start_even_when_rebuilt_out_of_order() {
        for original in [Some("workload-a"), None] {
            let mut id = RunIdentityState::new("run");
            let first = json!({"workload_id": original, "name": "first"});
            let other = json!({"workload_id": "workload-b"});
            let retry = json!({"workload_id": original, "name": "retry"});
            let earlier = MetaOrder(1, 100.0, 0, 0, 0, "bbbbbbbbbbbb".into());
            let later = MetaOrder(1, 200.0, 0, 0, 0, "aaaaaaaaaaaa".into());
            id.apply_start(other.as_object().unwrap(), &later);
            assert!(!id.workload_conflict);
            id.apply_start(first.as_object().unwrap(), &earlier);
            assert!(id.workload_conflict);
            assert_eq!(id.workload_id.as_deref(), original);
            let resumed = MetaOrder(2, 50.0, 0, 0, 0, "cccccccccccc".into());
            id.apply_start(retry.as_object().unwrap(), &resumed);
            assert!(id.workload_conflict);
            assert_eq!(id.workload_id.as_deref(), original);
            assert_eq!(id.name, "retry");
        }
    }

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
                json!({"op": "start", "t": 100.0, "name": "PPO", "owner": "alice", "visibility": "private", "workload_id": "job"}),
                json!({"op": "config", "t": 101.0, "config": {"lr": 0.01}}),
            ]).unwrap(),
        ).unwrap();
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

        let detail = index
            .run_detail(RunScope("org", "project", "run"))
            .unwrap()
            .unwrap();
        assert_eq!(detail["name"], "PPO");
        assert_eq!(detail["owner"], "alice");
        assert_eq!(detail["visibility"], "private");
        assert_eq!(detail["errors"].as_array().unwrap().len(), 1);
        assert_eq!(detail["keys"], json!(["loss"]));
        assert!(detail.get("workload_conflict").is_none());

        let scope = RunScope("org", "project", "run");
        let page = index.samples(scope, "loss", 1, 0).unwrap().unwrap();
        assert_eq!(page["samples"], json!([[1, 0, 1, 102.0, 0.25]]));
        assert_eq!(page["has_more"], false);

        // A corrupt start cannot vouch for a second writer's successful scalar.
        let other = SegmentName::new(1, 0, "aaaaaaaaaaaa".into(), 0)
            .unwrap()
            .filename();
        std::fs::write(store_dir.join("org/project/run/meta").join(&other), b"bad").unwrap();
        std::fs::write(
            store_dir.join("org/project/run/scalars").join(&other),
            encode_segment(&[json!({"step": 2, "t": 103.0, "v": {"loss": 0.5}})]).unwrap(),
        )
        .unwrap();
        assert_eq!(index.scan(&store).await.unwrap().errors, 1);
        let check_views = |conflict: bool| {
            let runs = index
                .list_runs("org", "project", None, 10, Some("job"))
                .unwrap();
            assert_eq!(runs.len(), 1);
            let detail = index.run_detail(scope).unwrap().unwrap();
            for view in [&runs[0], &detail] {
                assert_eq!(
                    view.get("workload_conflict"),
                    conflict.then_some(&Value::Bool(true))
                );
                assert_eq!(view["workload_id"], "job");
                assert_eq!(view["owner"], "alice");
                assert_eq!(view["visibility"], "private");
                assert_eq!(view["latest_metrics"]["loss"], 0.5);
            }
        };
        check_views(true);
        let late = SegmentName::new(1, 0, "aaaaaaaaaaaa".into(), 1)
            .unwrap()
            .filename();
        std::fs::write(
            store_dir.join("org/project/run/meta").join(late),
            encode_segment(&[json!({"op": "start", "t": 104.0, "workload_id": "job"})]).unwrap(),
        )
        .unwrap();
        assert_eq!(index.scan(&store).await.unwrap().ingested_segments, 1);
        check_views(false);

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
